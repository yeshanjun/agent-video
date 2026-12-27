// SPDX-License-Identifier: Apache-2.0
//! Direct http(s) source.
//!
//! Probes direct media links in-process (the demuxer reads the container
//! header over http without downloading the payload) and streams downloads
//! to a staging file. Only a completed transfer is published at its final path.
//!
//! Stall discipline: ureq's per-phase timeouts cannot express "abort when
//! the peer goes silent" (see `agent`), so every connection is wrapped in
//! a `StallGuard` transport that bounds each receive wait to a short
//! tick. Sends are not guarded — request heads fit the socket buffer and
//! the whole-call ceiling still bounds them. The guard aborts a transfer
//! whose peer sent nothing for `IDLE_LIMIT`
//! and observes the job's [`CancelSignal`] every tick, so a download whose
//! tracker slot was abandoned stops promptly instead of pinning its thread,
//! socket and `.part` file.

use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, DefaultConnector, NextTimeout, Transport,
    time::Duration as UreqDuration,
};

use super::{
    Attempt, CancelSignal, DownloadIo, Downloaded, ProgressFn, Recipe, Rendition, Shortfall,
    SizeLimit, SourceInfo, check_opens, move_to_free_name,
};
use crate::config::Config;
use crate::fault::Fault;
use crate::netguard::{GuardedResolver, VettedUrl};
use crate::plan::size_label;
use crate::probe::{container_label, is_ext_shaped, probe_media_url};
use crate::relay::PolicyRelay;
use crate::schema::ProbeSummary;
use agent_video_core::types::format_ts;

/// Minimum interval between progress callbacks.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

/// Connection establishment bound for HEAD/GET.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// A peer that sends nothing for this long is presumed dead and the
/// transfer is aborted — the direct client's stall bound, enforced by
/// `StallGuard` on every receive wait (headers and body alike). Kept
/// inside the tracker's abandon limit by a compile-time assertion in
/// `crate::mcp::download`, so a stalled read always unblocks before the
/// slot it reports to is given up.
pub(crate) const IDLE_LIMIT: Duration = Duration::from_secs(60);

/// Granularity of `StallGuard`'s waits: the longest a blocked socket
/// read can go without re-checking the job's [`CancelSignal`], and thus
/// the bound on how long a cancelled transfer keeps waiting on the peer.
const CANCEL_TICK: Duration = Duration::from_secs(2);

/// Whole-call ceiling for a download (connect through last body byte). A
/// termination guarantee against a peer that dribbles forever, not stall
/// detection — `IDLE_LIMIT` handles silence.
const BODY_CEILING: Duration = Duration::from_secs(4 * 60 * 60);

/// Error note for a transfer whose job was given up.
const CANCELLED_NOTE: &str = "download cancelled: its tracker slot was abandoned";

/// Agent wired for one download job: explicit deadlines, the
/// egress-screening resolver (every connection this client makes —
/// redirect targets included — passes the host policy), no proxy, and a
/// `StallGuard` wrapping every transport.
///
/// `.proxy(None)` must stay: ureq otherwise adopts `HTTP_PROXY` from the
/// environment and dials the proxy in place of every target, so the
/// resolver would screen only the proxy's address.
///
/// Deadlines are only `connect` + `global`. ureq 3 has no idle timeout, and
/// its phase timeouts cannot stand in: `recv_body` bounds each read, not the
/// body, and a configured `recv_response` leaks a stale deadline into the
/// body phase (verified against ureq 3.3.0). The `StallGuard` owns stall
/// detection instead: no receive wait outlives `IDLE_LIMIT` of silence.
pub(super) fn agent(cfg: &Config, cancel: &CancelSignal) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_global(Some(BODY_CEILING))
        // See the contract above: overrides the env-proxy default so the
        // GuardedResolver screens the real target of every connection.
        .proxy(None)
        .build();
    let connector = DefaultConnector::default().chain(StallGuardConnector(cancel.clone()));
    ureq::Agent::with_parts(config, connector, GuardedResolver::new(cfg))
}

/// Terminal link of the connector chain: wraps whatever transport the
/// default chain produced (TCP or TLS) in a `StallGuard` sharing the
/// job's cancel signal.
#[derive(Debug)]
struct StallGuardConnector(CancelSignal);

impl Connector<Box<dyn Transport>> for StallGuardConnector {
    type Out = StallGuard<Box<dyn Transport>>;

    fn connect(
        &self,
        _details: &ConnectionDetails,
        chained: Option<Box<dyn Transport>>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        Ok(chained.map(|inner| StallGuard::new(inner, self.0.clone(), CANCEL_TICK, IDLE_LIMIT)))
    }
}

/// Transport wrapper that chops every receive wait into `tick`-sized
/// slices: each slice re-checks the cancel signal, and slices accumulate
/// into at most `idle_limit` of peer silence before the wait fails. Sends
/// pass through unguarded — see the module doc. Data flowing resets
/// nothing here — a wait that yields bytes returns immediately, and
/// the next wait starts a fresh idle budget — which is exactly an idle
/// timeout. The caller's own deadline (the global ceiling) still applies
/// as an upper bound on every slice.
struct StallGuard<T> {
    inner: T,
    cancel: CancelSignal,
    tick: Duration,
    idle_limit: Duration,
}

impl<T: Transport> StallGuard<T> {
    fn new(inner: T, cancel: CancelSignal, tick: Duration, idle_limit: Duration) -> Self {
        StallGuard {
            inner,
            cancel,
            tick,
            idle_limit,
        }
    }
}

impl<T> std::fmt::Debug for StallGuard<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StallGuard").finish_non_exhaustive()
    }
}

impl<T: Transport> Transport for StallGuard<T> {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.inner.buffers()
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        self.inner.transmit_output(amount, timeout)
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        let started = Instant::now();
        // `NotHappening` derefs to an effectively-infinite duration.
        let ceiling = *timeout.after;
        loop {
            if self.cancel.is_cancelled() {
                return Err(ureq::Error::Io(std::io::Error::other(CANCELLED_NOTE)));
            }
            let idle_left = self.idle_limit.saturating_sub(started.elapsed());
            if idle_left.is_zero() {
                return Err(ureq::Error::Io(std::io::Error::other(format!(
                    "no data from the peer for {}s — presuming the transfer dead",
                    self.idle_limit.as_secs()
                ))));
            }
            let ceiling_left = ceiling.saturating_sub(started.elapsed());
            if ceiling_left.is_zero() {
                return Err(ureq::Error::Timeout(timeout.reason));
            }
            let slice = self.tick.min(idle_left).min(ceiling_left);
            let slice_timeout = NextTimeout {
                after: UreqDuration::Exact(slice),
                ..timeout
            };
            match self.inner.await_input(slice_timeout) {
                Ok(made_progress) => return Ok(made_progress),
                // A slice expiring is our tick, not a failure: loop back to
                // the cancel and idle checks.
                Err(ureq::Error::Timeout(_)) => {}
                Err(ureq::Error::Io(e)) if e.kind() == std::io::ErrorKind::TimedOut => {}
                Err(e) => return Err(e),
            }
        }
    }

    fn is_open(&mut self) -> bool {
        self.inner.is_open()
    }

    fn is_tls(&self) -> bool {
        self.inner.is_tls()
    }
}

/// Recipe carried by direct-link download plans.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectRecipe {
    /// File extension for the cache path.
    pub ext: String,
    /// Name of a file for the user.
    pub filename: String,
}

/// Probe a URL as a direct media link.
///
/// Any failure — an HTML page the demuxer rejects, a DNS error, a timeout —
/// is returned with its real reason; libav cannot reliably tell "not media"
/// from "network trouble", so this source never claims that distinction.
/// The chain in [`super::probe_url`] falls through to yt-dlp either way and
/// only surfaces this error when yt-dlp fails too.
///
/// `None` = a live stream: neither a duration nor a length.
pub fn probe(
    url: &VettedUrl,
    cfg: &Config,
    relay: &PolicyRelay,
) -> Result<Option<SourceInfo>, Fault> {
    let probe = probe_media_url(url.as_str(), relay)?;
    let size_bytes = head_content_length(url, cfg);
    match probe {
        Some(probe) => Ok(Some(direct_info(
            url.as_str(),
            &ProbeSummary {
                size_bytes,
                ..probe
            },
        ))),
        None if size_bytes.is_none() => Ok(None),
        None => Err(Fault::bad_input("the media reports no duration")),
    }
}

/// Build the source info of a direct media link: one file, which is its own
/// analysis copy.
pub fn direct_info(url: &str, probe: &ProbeSummary) -> SourceInfo {
    let file = Rendition {
        height: Some(probe.height),
        bytes: probe.size_bytes,
        recipe: Recipe::Direct(direct_identity(url, probe)),
    };
    SourceInfo {
        headline: format!(
            "Direct media link: {}x{}, {}, {}",
            probe.width,
            probe.height,
            format_ts(probe.duration as f32),
            size_label(probe.size_bytes)
        ),
        title: None,
        note: None,
        analysis: file.clone(),
        files: vec![file],
    }
}

/// Class a failed GET of `what`.
pub(super) fn request_fault(what: &str, e: ureq::Error) -> Fault {
    match e {
        // A definitive 4xx is the URL's fault; everything else — 5xx,
        // transport, DNS — may pass.
        ureq::Error::StatusCode(code) if (400..500).contains(&code) => {
            Fault::bad_input(format!("download failed: GET {what} → HTTP {code}"))
        }
        ureq::Error::StatusCode(code) => {
            Fault::transient(format!("download failed: GET {what} → HTTP {code}"))
        }
        other => Fault::transient(format!("download failed: GET {what} → {other}")),
    }
}

/// Execute a direct download: stream to a staging file in the cache and
/// publish it only when every byte arrived. The staging file outlives no
/// failure, no short body and no refusal. A truncated file must never reach
/// the cache under the name of a complete one.
pub fn download(
    url: &VettedUrl,
    recipe: &DirectRecipe,
    io: DownloadIo<'_>,
    limit: Option<&SizeLimit>,
    cfg: &Config,
    cancel: &CancelSignal,
    progress: ProgressFn<'_>,
) -> Result<Attempt, Fault> {
    let mut res = agent(cfg, cancel)
        .get(url.as_str())
        .call()
        .map_err(|e| request_fault(url.as_str(), e))?;
    let total = res.body().content_length().filter(|&len| len > 0);
    let dest = match io {
        DownloadIo::Cache { dir, key } => dir.join(format!("{key}.{}", recipe.ext)),
        DownloadIo::File { dir, .. } => dir.join(&recipe.filename),
    };
    let part = crate::cache::naming::part_path(&match io {
        DownloadIo::Cache { .. } => dest.clone(),
        DownloadIo::File { staging, .. } => staging.join("file"),
    });
    let mut body = res.body_mut().as_reader();
    let result =
        stream_to_part(&mut body, &part, total, limit, cancel, progress).and_then(|streamed| {
            match streamed {
                Streamed::Short(evidence) => Ok(Attempt::Short {
                    evidence,
                    landed: None,
                }),
                Streamed::Complete(file) => {
                    // Synced before the rename, so a crash never publishes bytes
                    // still in the page cache.
                    file.sync_all().map_err(|e| {
                        Fault::environment(format!("cannot sync {}: {e}", part.display()))
                    })?;
                    if cancel.is_cancelled() {
                        return Err(Fault::transient(CANCELLED_NOTE));
                    }
                    check_opens(&part)?;
                    let path = match io {
                        // Last writer wins: equal keys mean equal recipes.
                        DownloadIo::Cache { .. } => {
                            std::fs::rename(&part, &dest).map(|()| dest).map_err(|e| {
                                Fault::environment(format!(
                                    "cannot finalize {}: {e}",
                                    part.display()
                                ))
                            })?
                        }
                        DownloadIo::File { .. } => move_to_free_name(&part, &dest)?,
                    };
                    Ok(Attempt::Complete(Downloaded {
                        path,
                        warning: None,
                    }))
                }
            }
        });
    let _ = std::fs::remove_file(&part);
    result
}

// ── link identity ──

/// Extension plus a filename for a direct media link.
pub fn direct_identity(url: &str, probe: &ProbeSummary) -> DirectRecipe {
    let base = url_basename(url)
        .map(|b| sanitize_filename(&b))
        .unwrap_or_default();
    let url_ext = Path::new(&base)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_lowercase)
        .unwrap_or_default();
    let ext = if is_ext_shaped(&url_ext) {
        url_ext.clone()
    } else {
        // The probe canonicalizes container to an ext-shaped label already;
        // the mapping also swallows raw demuxer names from older callers.
        container_label(probe.container.as_deref().unwrap_or(""))
    };
    let filename = if base.is_empty() || base == format!(".{url_ext}") {
        format!("download.{ext}")
    } else if url_ext.is_empty() {
        format!("{base}.{ext}")
    } else {
        base
    };
    DirectRecipe { ext, filename }
}

/// Last path segment of a URL, percent-decoded; `None` when the URL does
/// not parse as a `Uri` (ureq would reject it at download time anyway).
/// Malformed escapes pass through verbatim and invalid UTF-8 decodes
/// lossily — the result is a best-effort filename, and `sanitize_filename`
/// guards it downstream.
fn url_basename(url: &str) -> Option<String> {
    let uri: ureq::http::Uri = url.parse().ok()?;
    let segment = uri.path().rsplit('/').next().unwrap_or("");
    Some(
        percent_encoding::percent_decode_str(segment)
            .decode_utf8_lossy()
            .into_owned(),
    )
}

/// Strip path separators, reserved punctuation, and control characters.
pub(crate) fn sanitize_filename(name: &str) -> String {
    name.chars()
        .filter(|c| !matches!(c, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*'))
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .to_string()
}

// ── plumbing ──

/// Content-Length via HEAD, or `None` when the server hides it. Probes
/// have no tracker job, so the agent gets a signal nobody can trip; the
/// stall guard's idle bound still applies.
pub fn head_content_length(url: &VettedUrl, cfg: &Config) -> Option<u64> {
    let res = agent(cfg, &CancelSignal::new())
        .head(url.as_str())
        .call()
        .ok()?;
    // The header, not `body().content_length()`: a HEAD answer has no body,
    // so ureq reports zero for it.
    let length = res.headers().get("content-length")?;
    length.to_str().ok()?.parse().ok().filter(|&len| len > 0)
}

/// What streaming the body into `part` produced.
#[derive(Debug)]
enum Streamed {
    /// Every advertised byte arrived; the handle is still to be synced.
    Complete(std::fs::File),
    /// The body ended before its advertised length, whether the peer
    /// closed cleanly or hung up mid-read. The reason it stopped is not
    /// the point: what the caller needs is that the rip is short and a
    /// fresh request may land on a healthier backend.
    Short(Shortfall),
}

/// Stream the body into `part`. The cancel signal is checked before every
/// read: while data flows, that is at least once per received chunk, and a
/// read blocked on a silent peer is unblocked by the stall guard within
/// [`CANCEL_TICK`].
fn stream_to_part(
    reader: &mut dyn Read,
    part: &Path,
    total: Option<u64>,
    limit: Option<&SizeLimit>,
    cancel: &CancelSignal,
    progress: ProgressFn<'_>,
) -> Result<Streamed, Fault> {
    if let (Some(limit), Some(total)) = (limit, total) {
        limit.check(total, "announced")?;
    }
    let mut file = std::fs::File::create(part)
        .map_err(|e| Fault::environment(format!("cannot write {}: {e}", part.display())))?;
    let mut buf = [0u8; 64 * 1024];
    let mut bytes: u64 = 0;
    let mut last_report = Instant::now();
    // A stream that ends short of what the server promised is short
    // however it ended; only an unpromised length leaves the transport
    // error as the whole story.
    let short = |bytes: u64| match total {
        Some(expected) if bytes < expected => Some(Shortfall::Transfer {
            got: bytes,
            expected,
        }),
        _ => None,
    };
    loop {
        if cancel.is_cancelled() {
            return Err(Fault::transient(CANCELLED_NOTE));
        }
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) => {
                return match short(bytes) {
                    Some(evidence) => Ok(Streamed::Short(evidence)),
                    None => Err(Fault::transient(format!("download failed mid-stream: {e}"))),
                };
            }
        };
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if let Some(limit) = limit {
            limit.check(bytes, "received")?;
        }
        file.write_all(&buf[..n])
            .map_err(|e| Fault::environment(format!("cannot write {}: {e}", part.display())))?;
        if last_report.elapsed() >= PROGRESS_INTERVAL {
            last_report = Instant::now();
            progress(bytes, total);
        }
    }
    progress(bytes, total.or(Some(bytes)));
    Ok(match short(bytes) {
        Some(evidence) => Streamed::Short(evidence),
        None => Streamed::Complete(file),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::fetch::tests::VIDEO;

    fn probe_with(container: Option<&str>, height: u32, size: u64) -> ProbeSummary {
        ProbeSummary {
            duration: 90.0,
            width: 1280,
            height,
            size_bytes: (size > 0).then_some(size),
            container: container.map(String::from),
            subtitles: vec![],
        }
    }

    #[test]
    fn takes_extension_from_url_path() {
        let r = direct_identity(
            "https://cdn.example.com/videos/talk.MKV?sig=abc",
            &probe_with(Some("matroska,webm"), 720, 0),
        );
        assert_eq!(r.ext, "mkv");
        assert_eq!(r.filename, "talk.MKV");
    }

    #[test]
    fn decodes_percent_escapes_in_filename() {
        let r = direct_identity(
            "https://ex.com/My%20Talk.mp4",
            &probe_with(Some("mov,mp4"), 720, 0),
        );
        assert_eq!(r.filename, "My Talk.mp4");
    }

    #[test]
    fn falls_back_to_container_extension() {
        let r = direct_identity(
            "https://ex.com/stream",
            &probe_with(Some("matroska,webm"), 720, 0),
        );
        assert_eq!(r.ext, "mkv");
        assert_eq!(r.filename, "stream.mkv");
    }

    #[test]
    fn names_pathless_urls_download() {
        let r = direct_identity("https://ex.com/", &probe_with(Some("mov,mp4"), 720, 0));
        assert_eq!(r.filename, "download.mp4");
    }

    #[test]
    fn sanitizes_reserved_characters() {
        let r = direct_identity(
            "https://ex.com/a%3Cb%3Ec.mp4",
            &probe_with(Some("mov,mp4"), 720, 0),
        );
        assert_eq!(r.filename, "abc.mp4");
    }

    #[test]
    fn pins_the_agent_proxy_to_none() {
        // ureq's Config::default() adopts HTTP(S)_PROXY from the process
        // environment, which would route every connection past the
        // GuardedResolver's screen. The env vars are not set here —
        // `std::env::set_var` is unsafe and racy under the parallel test
        // harness — so this pins the override itself: the screened agent
        // must never carry a proxy, whatever the environment says.
        let cfg = crate::config::default_config(&crate::config::test_dirs(Path::new("/home/u")));
        let agent = agent(&cfg, &CancelSignal::new());
        assert!(
            agent.config().proxy().is_none(),
            "the screened agent must dial targets directly, never an env proxy"
        );
    }

    #[test]
    fn refuses_loopback_at_the_resolver() {
        // The resolver rejects before any connect; no packet leaves.
        let cfg = crate::config::default_config(&crate::config::test_dirs(Path::new("/home/u")));
        let err = agent(&cfg, &CancelSignal::new())
            .get("http://127.0.0.1:9/x")
            .call()
            .expect_err("loopback must be refused");

        assert!(err.to_string().contains("loopback"), "{err}");
    }

    /// Endless data source that trips the shared cancel signal after a set
    /// number of reads — the tracker abandoning the slot mid-stream.
    struct TrippingReader {
        cancel: CancelSignal,
        reads: u32,
        trip_after: u32,
    }

    impl Read for TrippingReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            if self.reads > self.trip_after {
                self.cancel.cancel();
            }
            buf[0] = b'x';
            Ok(1)
        }
    }

    #[test]
    fn cancellation_stops_the_stream_between_reads() {
        let dir = crate::tempdir::TempDir::new("av-direct-stop");
        let cancel = CancelSignal::new();
        let mut reader = TrippingReader {
            cancel: cancel.clone(),
            reads: 0,
            trip_after: 3,
        };
        let part = dir.join("v.mp4.part");

        let err = stream_to_part(&mut reader, &part, None, None, &cancel, &mut |_, _| {})
            .expect_err("a cancelled stream must not complete");

        assert!(err.message.contains("cancelled"), "{err}");
        assert_eq!(
            reader.reads, 4,
            "the check after the tripping read must be the last"
        );
    }

    /// Peer that never sends a byte: every wait sleeps out its slice and
    /// reports a timeout, like a socket read hitting `SO_RCVTIMEO`.
    #[derive(Debug)]
    struct SilentPeer {
        buffers: ureq::unversioned::transport::LazyBuffers,
    }

    impl SilentPeer {
        fn new() -> Self {
            SilentPeer {
                buffers: ureq::unversioned::transport::LazyBuffers::new(1024, 1024),
            }
        }
    }

    impl Transport for SilentPeer {
        fn buffers(&mut self) -> &mut dyn Buffers {
            &mut self.buffers
        }

        fn transmit_output(&mut self, _: usize, _: NextTimeout) -> Result<(), ureq::Error> {
            Ok(())
        }

        fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
            std::thread::sleep(*timeout.after);
            Err(ureq::Error::Timeout(timeout.reason))
        }

        fn is_open(&mut self) -> bool {
            true
        }
    }

    /// A caller deadline that never fires, isolating the guard's own bounds.
    fn no_deadline() -> NextTimeout {
        NextTimeout {
            after: UreqDuration::NotHappening,
            reason: ureq::Timeout::RecvBody,
            ..NextTimeout::default()
        }
    }

    #[test]
    fn guard_unblocks_a_silent_peer_at_the_idle_limit() {
        let mut guard = StallGuard::new(
            SilentPeer::new(),
            CancelSignal::new(),
            Duration::from_millis(5),
            Duration::from_millis(40),
        );
        let started = Instant::now();
        let err = guard
            .await_input(no_deadline())
            .expect_err("a silent peer must not pin the wait");
        assert!(
            started.elapsed() >= Duration::from_millis(40),
            "the idle budget must be spent first"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the wait must end at the idle limit, not the caller deadline"
        );
        assert!(
            err.to_string().contains("presuming the transfer dead"),
            "{err}"
        );
    }

    #[test]
    fn guard_refuses_to_wait_for_a_cancelled_job() {
        let cancel = CancelSignal::new();
        cancel.cancel();
        let mut guard = StallGuard::new(
            SilentPeer::new(),
            cancel,
            Duration::from_millis(5),
            Duration::from_secs(3600),
        );
        let err = guard
            .await_input(no_deadline())
            .expect_err("a disowned job must not wait at all");
        assert!(err.to_string().contains("cancelled"), "{err}");
    }

    #[test]
    fn guard_observes_cancellation_within_a_tick() {
        let cancel = CancelSignal::new();
        let tripper = cancel.clone();
        let mut guard = StallGuard::new(
            SilentPeer::new(),
            cancel,
            Duration::from_millis(5),
            Duration::from_secs(3600),
        );
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            tripper.cancel();
        });
        let started = Instant::now();
        let err = guard
            .await_input(no_deadline())
            .expect_err("cancellation must end the wait");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "observed within ticks, not at the idle limit"
        );
        assert!(err.to_string().contains("cancelled"), "{err}");
    }

    /// Serve one GET: `head` after the status line, then `body`.
    pub(crate) fn serve_once(head: &str, body: &'static [u8]) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let response = format!("HTTP/1.1 200 OK\r\n{head}\r\n");
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().expect("accept");
            let _ = socket.read(&mut [0u8; 1024]);
            let _ = socket.write_all(response.as_bytes());
            let _ = socket.write_all(body);
        });
        format!("http://{addr}/v.mp4")
    }

    /// Download `url` as a file for the user, into `dir`.
    fn fetch(
        url: &str,
        dir: &Path,
        limit: Option<u64>,
        cancel: &CancelSignal,
        progress: ProgressFn<'_>,
    ) -> Result<Attempt, Fault> {
        let mut cfg = crate::config::default_config(&crate::config::test_dirs(dir));
        cfg.network.allow_private_hosts = true;
        let url = crate::netguard::vet(url, &cfg).expect("vetted");
        let recipe = DirectRecipe {
            ext: "mp4".to_string(),
            filename: "v.mp4".to_string(),
        };
        let limit = limit.map(|max_bytes| SizeLimit {
            max_bytes,
            smaller: String::new(),
        });
        let io = DownloadIo::File { staging: dir, dir };
        download(&url, &recipe, io, limit.as_ref(), &cfg, cancel, progress)
    }

    fn assert_empty(dir: &Path) {
        let left: Vec<_> = std::fs::read_dir(dir).expect("dir").collect();
        assert!(left.is_empty(), "nothing may stay: {left:?}");
    }

    #[test]
    fn a_head_answer_tells_the_length_without_a_body() {
        for (head, length) in [("Content-Length: 128\r\n", Some(128)), ("", None)] {
            let mut cfg = crate::config::default_config(&crate::config::test_dirs(Path::new("/")));
            cfg.network.allow_private_hosts = true;
            let url = crate::netguard::vet(&serve_once(head, &[]), &cfg).expect("vetted");
            assert_eq!(head_content_length(&url, &cfg), length);
        }
    }

    #[test]
    fn completes_known_and_unknown_length_bodies() {
        let size = VIDEO.len() as u64;
        let length = format!("Content-Length: {size}\r\n");
        for head in [length.as_str(), "Connection: close\r\n"] {
            let dir = crate::tempdir::TempDir::new("av-direct-complete");
            let mut reports = Vec::new();
            let attempt = fetch(
                &serve_once(head, VIDEO),
                &dir,
                Some(size),
                &CancelSignal::new(),
                &mut |bytes, total| reports.push((bytes, total)),
            )
            .expect("the limit itself is allowed");
            let Attempt::Complete(done) = attempt else {
                panic!("expected a complete file, got {attempt:?}");
            };
            assert_eq!(std::fs::read(done.path).expect("published"), VIDEO);
            assert_eq!(reports.last(), Some(&(size, Some(size))));
        }
    }

    #[test]
    fn the_size_limit_stops_a_running_transfer() {
        let dir = crate::tempdir::TempDir::new("av-direct-limit");
        let url = serve_once("Connection: close\r\n", &[42; 4096]);
        let fault = fetch(&url, &dir, Some(1024), &CancelSignal::new(), &mut |_, _| {})
            .expect_err("4 KiB are past 1 KiB");
        assert_eq!(fault.kind, crate::fault::FaultKind::BadInput);
        for part in ["received", "1 KiB limit", "allow_large: true"] {
            assert!(fault.message.contains(part), "{part:?} in {fault}");
        }
        assert_empty(&dir);
    }

    #[test]
    fn a_body_shorter_than_content_length_publishes_nothing() {
        let dir = crate::tempdir::TempDir::new("av-direct-short");
        let url = serve_once("Content-Length: 100\r\n", &[42; 40]);
        let attempt = fetch(&url, &dir, None, &CancelSignal::new(), &mut |_, _| {})
            .expect("a short body is not a failure, it is a short attempt");
        assert!(
            matches!(
                attempt,
                Attempt::Short {
                    evidence: Shortfall::Transfer {
                        got: 40,
                        expected: 100
                    },
                    landed: None
                }
            ),
            "{attempt:?}"
        );
        assert_empty(&dir);
    }

    #[test]
    fn a_cancelled_download_leaves_nothing() {
        let dir = crate::tempdir::TempDir::new("av-direct-cancel");
        let cancel = CancelSignal::new();
        cancel.cancel();
        let url = serve_once("Content-Length: 128\r\n", &[42; 128]);
        let err = fetch(&url, &dir, None, &cancel, &mut |_, _| {})
            .expect_err("a cancelled download must fail");
        assert!(err.message.contains("cancelled"), "{err}");
        assert_empty(&dir);
    }
}
