// SPDX-License-Identifier: Apache-2.0
//! URL sources: report what a URL holds and execute the chosen recipe.
//!
//! Two sources of recordings exist — direct http(s) media links and yt-dlp site pages —
//! walked in that order; the first probe claim wins. [`crate::plan`] chooses,
//! the server owns paths and cache; a source only knows how to probe and how
//! to fetch exactly what its recipe describes. What the probe finds to be live
//! goes to [`live`].
//!
//! Every entry point that touches the network takes a
//! [`VettedUrl`]: the egress policy has run
//! before any byte leaves, by construction.

pub mod direct;
pub mod live;
pub mod ytdlp;

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use agent_video_core::media::Stop;

use super::cache::source::SourceId;
use super::config::{Config, CookiesCfg, DownloadCfg, NetworkCfg};
use super::fault::{Fault, FaultKind};
use super::netguard::VettedUrl;
use super::plan::format_bytes;
use super::relay::PolicyRelay;
use super::schema::Quality;

/// Version of the download recipe logic. Bump when the bytes a download
/// produces change for reasons outside the config — e.g. the yt-dlp format
/// selector template in [`ytdlp`] — so old cache entries miss instead of
/// impersonating the new recipe's output. Key-*input* changes need no
/// bump: when [`SourceId`] normalization converges spellings, a canonical
/// key still means exactly the bytes it always meant, and keys that
/// existed only under non-canonical spellings orphan into natural misses
/// the LRU ages out.
const RECIPE_VERSION: u32 = 3;

/// Disk identity of an analysis rip, derived from its source and download recipe.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RipKey(String);

impl std::fmt::Display for RipKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
impl RipKey {
    /// A fixed disk spelling for cache and publication fixtures.
    pub(crate) fn fixture(key: &str) -> Self {
        Self(key.to_owned())
    }
}

/// Cache identity of one analysis rip: the canonical source plus every
/// config knob that shapes the downloaded bytes. "Every" is enforced by
/// construction, not by review: [`RipId::derive`] is the only constructor,
/// and it destructures the whole [`Config`] without `..`.
#[derive(Debug, PartialEq, Eq)]
struct RipId {
    source: SourceId,
    /// `download.analysis_max_height`: the frame-height cap both fetchers
    /// select formats under.
    max_height: NonZeroU32,
    /// Whether any cookie source is configured — a member-only stream and
    /// the anonymous fallback are different bytes, so an authenticated rip
    /// must never answer for an anonymous one (or vice versa).
    authenticated: bool,
    /// `network.allow_private_hosts`: under split-horizon DNS the same URL
    /// serves different bytes from the private vantage than from the
    /// public one, so a rip fetched under the permissive policy must never
    /// answer for the strict one (or vice versa) — isomorphic to
    /// `authenticated` (intranet view vs public view ⇔ member view vs
    /// anonymous view).
    private_hosts_allowed: bool,
}

impl RipId {
    /// Classify the whole config into byte-shaping identity inputs and
    /// explicit discards. No `..` in any pattern: a field added to the
    /// config — in any section — fails to compile here until it is either
    /// folded into the identity or bound to a discard with the reason it
    /// cannot shape the downloaded bytes.
    fn derive(source: SourceId, cfg: &Config) -> RipId {
        let Config {
            // Where artifacts land, never which bytes land there.
            paths: _,
            // When cache entries die, not what they contain.
            cache: _,
            // Shapes transcripts, which carry their own recipe identity
            // ([`crate::transcribe::transcript_id`]), not downloads.
            whisper: _,
            download:
                DownloadCfg {
                    analysis_max_height,
                    // When a download is refused, not what it fetches.
                    max_bytes: _,
                    // Response latency, invisible to the fetched bytes.
                    sync_wait_seconds: _,
                },
            // Ceilings of a render, downstream of the rip.
            budget: _,
            // Not just "whether a host may be reached": under
            // split-horizon DNS the vantage shapes the bytes served
            // ([`RipId::private_hosts_allowed`]).
            network: NetworkCfg {
                allow_private_hosts,
            },
            cookies:
                cookies @ CookiesCfg {
                    from_browser: _,
                    jar: _,
                },
            // The subtitle language changes only the sidecar, not the
            // media bytes that identify the rip.
            subtitles: _,
        } = cfg;
        // Both cookie fields feed `mode`: any credential source flips the
        // marker, which is why the whole struct — not one field — is the
        // classified input.
        let authenticated = !matches!(
            crate::cookies::mode(cookies),
            crate::cookies::CookieMode::Anonymous
        );
        RipId {
            source,
            max_height: *analysis_max_height,
            authenticated,
            private_hosts_allowed: *allow_private_hosts,
        }
    }

    /// Render the on-disk key. Destructures `self` exhaustively, so an
    /// identity field cannot exist without entering the key; the spelling
    /// keeps the pre-`RipId` format, so existing cache entries stay valid.
    fn key(&self) -> RipKey {
        let RipId {
            source,
            max_height,
            authenticated,
            private_hosts_allowed,
        } = self;
        let auth = if *authenticated { "-auth" } else { "" };
        let net = if *private_hosts_allowed { "-priv" } else { "" };
        RipKey(format!(
            "{}-h{max_height}r{RECIPE_VERSION}{auth}{net}",
            source.cache_key()
        ))
    }
}

/// Cache key of the analysis rip for `url` under `cfg`: the rendered
/// `RipId`. Same source, different recipe ⇒ different cache entry, so a
/// config change can never serve stale bytes as a hit; different spelling,
/// same source ⇒ the same entry, by [`SourceId`] construction.
///
/// Not the in-flight job key: the tracker dedupes by
/// canonical source and destination — "a download for this URL is running"
/// is source identity, not byte identity.
pub fn rip_key(url: &str, cfg: &Config) -> RipKey {
    RipId::derive(SourceId::from_spelling(url), cfg).key()
}

/// A source-typed download recipe; the variant names the source that issued
/// (and will execute) the plan, so a plan can never be handed to the wrong
/// downloader.
#[derive(Debug, Clone, PartialEq)]
pub enum Recipe {
    Direct(direct::DirectRecipe),
    Ytdlp(ytdlp::YtdlpRecipe),
}

/// One thing a source can deliver, and the recipe `R` that gets it.
#[derive(Debug, Clone)]
pub struct Rendition<R = Recipe> {
    /// `None` = the source reports no height.
    pub height: Option<u32>,
    /// Best-effort size; `None` = unknown.
    pub bytes: Option<u64>,
    pub recipe: R,
}

impl<R> Rendition<R> {
    /// The `quality` argument that picks this file.
    pub fn quality(&self) -> String {
        self.height
            .map_or_else(|| "best".to_string(), |h| format!("{h}p"))
    }
}

/// What a URL is.
#[derive(Debug, Clone)]
pub enum Probed {
    Recording(SourceInfo),
    Live(live::LiveInfo),
}

/// Probe outcome of one source.
#[derive(Debug, Clone)]
pub struct SourceInfo {
    /// What the video is, in one line.
    pub headline: String,
    /// The media title as the site reports it (yt-dlp sources); `None`
    /// for direct links, whose only "title" would be a filename — noise,
    /// not vocabulary. Rides into every [`DownloadPlan`] so the download
    /// can record it by content ([`crate::cache::Cache::put_title`]).
    pub title: Option<String>,
    /// Which video this is, when its page has several. Every answer from it
    /// says so.
    pub note: Option<String>,
    /// The low-resolution copy that views read.
    pub analysis: Rendition,
    /// The files a user can have, best first.
    pub files: Vec<Rendition>,
}

/// Where a download lands.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dest {
    /// The analysis copy, in the evictable cache.
    Cache,
    /// A file that belongs to the user, in `dir`.
    File { quality: Quality, dir: PathBuf },
}

/// A decided download; nothing is probed again to carry it out.
#[derive(Debug, Clone, PartialEq)]
pub struct DownloadPlan {
    pub url: String,
    pub recipe: Recipe,
    pub title: Option<String>,
    /// [`SourceInfo::note`].
    pub note: Option<String>,
    /// `None` = the call allowed any size.
    pub limit: Option<SizeLimit>,
}

/// `download.max_bytes`, as it holds for one download.
#[derive(Debug, Clone, PartialEq)]
pub struct SizeLimit {
    pub max_bytes: u64,
    /// What else the caller can pick; ends the refusal.
    pub smaller: String,
}

impl SizeLimit {
    /// Refuse `bytes` past the limit; `how` says how they are known.
    pub fn check(&self, bytes: u64, how: &str) -> Result<(), Fault> {
        if bytes <= self.max_bytes {
            return Ok(());
        }
        Err(Fault::bad_input(format!(
            "this download is past the {} limit ({} {how}), so it was not made and nothing was \
             kept. Call again with allow_large: true to download it anyway.{}",
            format_bytes(self.max_bytes),
            format_bytes(bytes),
            self.smaller
        )))
    }
}

/// Byte-level progress callback; total is set when the server reveals it.
pub type ProgressFn<'a> = &'a mut (dyn FnMut(u64, Option<u64>) + Send);

/// Cooperative cancellation for one in-flight download. Clones share a
/// flag whose one writer is the job's tracker slot. The direct client checks
/// it between reads and inside its stall guard; yt-dlp does not need it — its
/// watchdog kills the child on its own stall bound.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal(Stop);

impl CancelSignal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Trip the signal; every clone observes it. Irreversible.
    pub fn cancel(&self) {
        self.0.trip();
    }

    /// Whether the job this signal belongs to was given up.
    pub fn is_cancelled(&self) -> bool {
        self.0.is_tripped()
    }
}

/// A completed download: the final media path plus an optional degradation
/// note. The note reports best-effort side work that failed without
/// invalidating the media — e.g. subtitles that could not be fetched or
/// converted — and which video of its page this is, so the caller can inform
/// the model instead of failing.
#[derive(Debug, Clone)]
pub struct Downloaded {
    pub path: PathBuf,
    pub warning: Option<String>,
}

/// Evidence that a fetch delivered less than the source promised.
///
/// The two arms are one fact seen by two observers — the downloader
/// counting bytes against the advertised length, and the demuxer reading
/// the landed container — and they share one cure: run extraction again,
/// so a fresh signed URL (and, on a multi-tier CDN, a different backend)
/// serves the bytes. Resuming cannot help; a resumed range is pinned to
/// the backend that already served short.
///
/// Deliberately not a [`Fault`]: a short rip is the retry loop's input,
/// never the caller's verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum Shortfall {
    /// The transfer ended before the advertised length.
    Transfer { got: u64, expected: u64 },
    /// The container's tracks stop before its declared extent, named as
    /// [`crate::probe::coverage_shortfall`] phrases it.
    Coverage(crate::probe::CoverageShortfall),
}

impl Shortfall {
    /// One clause naming the evidence, for warnings and faults.
    pub fn describe(&self) -> String {
        match self {
            Shortfall::Transfer { got, expected } => format!(
                "the transfer stopped at {} of the {} the source advertised",
                format_bytes(*got),
                format_bytes(*expected)
            ),
            Shortfall::Coverage(issue) => issue.to_string(),
        }
    }
}

/// What one fetch attempt produced. Completeness is the axis, not
/// success: a short rip is neither `Ok` for the caller nor a `Fault`.
#[derive(Debug)]
pub enum Attempt {
    /// Complete media, ready to publish.
    Complete(Downloaded),
    /// The source served short. `landed` carries the incomplete media when
    /// it reached its final path anyway — a truncated container is still a
    /// file — and is `None` when nothing publishable exists.
    Short {
        evidence: Shortfall,
        landed: Option<Downloaded>,
    },
}

/// Walk the source chain: a direct media link claims the URL first,
/// anything it cannot open goes to yt-dlp.
///
/// A direct-probe failure is never fully classified (libav cannot tell an
/// HTML page from a flaky network) and never discarded: it rides along, and
/// if yt-dlp fails too the caller sees both reasons — a transient network
/// error on a real media link must not be misdiagnosed as "install yt-dlp".
/// The combined kind is the join of both faults (`combine_kinds`).
///
/// A refusal of [`ytdlp::site_info`] is the answer about the source, so the
/// failure of the direct probe does not blur it.
pub fn probe_url(url: &VettedUrl, cfg: &Config, relay: &PolicyRelay) -> Result<Probed, Fault> {
    let direct = match direct::probe(url, cfg, relay) {
        Ok(Some(info)) => return Ok(Probed::Recording(info)),
        Ok(None) => {
            return Err(Fault::bad_input(
                "this link is one endless stream of bytes. Live streams are supported only as HLS \
                 (an .m3u8 playlist). Nothing was downloaded.",
            ));
        }
        Err(direct) => direct,
    };
    let doc = ytdlp::probe(url, cfg, relay).map_err(|yt| {
        Fault::new(
            combine_kinds(yt.kind, direct.kind),
            format!("{yt}\nProbing it as a direct media link also failed: {direct}"),
        )
    })?;
    ytdlp::site_info(&doc, cfg.download.analysis_max_height.get())
}

/// When both sources fail, pick the class of the cheapest fruitful next
/// step: if either failure is plausibly transient, a retry may open either
/// path, so the pair is transient; otherwise if either side names a missing
/// capability, installing it is the actionable move; otherwise the URL
/// itself is the problem.
fn combine_kinds(ytdlp: FaultKind, direct: FaultKind) -> FaultKind {
    use FaultKind::*;
    match (ytdlp, direct) {
        (Transient, _) | (_, Transient) => Transient,
        (Environment, _) | (_, Environment) => Environment,
        (Internal, _) | (_, Internal) => Internal,
        (BadInput, BadInput) => BadInput,
    }
}

/// Filesystem surface handed to a download: cache entries are keyed, files
/// for the user are named after the video. Both are staged in the cache, whose
/// sweep removes what a killed process leaves.
#[derive(Debug, Clone, Copy)]
pub enum DownloadIo<'a> {
    Cache { dir: &'a Path, key: &'a RipKey },
    File { staging: &'a Path, dir: &'a Path },
}

/// Execute a download plan; dispatches on the recipe's source. Returns the
/// final media path plus any degradation note.
pub fn download(
    url: &VettedUrl,
    plan: &DownloadPlan,
    io: DownloadIo<'_>,
    cfg: &Config,
    relay: &PolicyRelay,
    cancel: &CancelSignal,
    progress: ProgressFn<'_>,
) -> Result<Attempt, Fault> {
    let limit = plan.limit.as_ref();
    let attempt = match &plan.recipe {
        // The direct client owns its own per-connection screen via
        // `GuardedResolver`, so it needs no relay; only the subprocess path
        // does.
        Recipe::Direct(recipe) => direct::download(url, recipe, io, limit, cfg, cancel, progress)?,
        // yt-dlp takes no cancel signal: its watchdog kills a stalled child
        // within `ytdlp::NO_PROGRESS_LIMIT`, which a compile-time assertion
        // in `mcp::download` keeps inside the tracker's abandon limit.
        Recipe::Ytdlp(recipe) => {
            let note = plan.note.clone();
            ytdlp::download(url, recipe, note, io, limit, cfg, relay, progress)?
        }
    };
    Ok(verify_coverage(attempt))
}

/// The second observer: a rip whose tracks stop before the container's
/// declared extent is short even when every advertised byte arrived — a
/// fragment fetch that gave up mid-stream still muxes a well-formed file.
/// Applied once, above both sources, so every downloader and every retry
/// is judged by the same evidence.
fn verify_coverage(attempt: Attempt) -> Attempt {
    judge_coverage(attempt, crate::probe::coverage_shortfall)
}

/// Which observer to ask is production's business; what its answer *means*
/// is a state transition, and it is spelled here so it can be exercised
/// without a truncated container on disk. An attempt already known to be
/// short is never re-judged: the first evidence is the specific one, and a
/// second opinion could only blur it.
fn judge_coverage(
    attempt: Attempt,
    observe: impl Fn(&Path) -> Option<crate::probe::CoverageShortfall>,
) -> Attempt {
    let Attempt::Complete(landed) = attempt else {
        return attempt;
    };
    match observe(&landed.path) {
        Some(issue) => Attempt::Short {
            evidence: Shortfall::Coverage(issue),
            landed: Some(landed),
        },
        None => Attempt::Complete(landed),
    }
}

/// Refuse a finished download that is no video, such as an error page behind
/// a media link. It runs before the file leaves staging, so neither the cache
/// nor the user's directory ever holds one.
fn check_opens(staged: &Path) -> Result<(), Fault> {
    crate::probe::probe_local_file(staged)
        .map(drop)
        .map_err(|e| {
            Fault::new(
                e.kind,
                format!(
                    "the source delivered a file that does not open as a video, so nothing was \
                     kept: {}",
                    e.message
                ),
            )
        })
}

/// A per-writer staging directory in the cache: two jobs on
/// the same URL would otherwise share yt-dlp's output template and interleave
/// writes into one `.part`, and a stopped job would leave its pieces. Named
/// by the cache's staging grammar ([`crate::cache::naming::staging_dir_name`]).
/// Removed on drop; a crash leaves it for
/// [`crate::cache::Cache::evict`]'s stale-staging sweep.
struct StagingDir {
    path: PathBuf,
}

impl StagingDir {
    fn create(parent: &Path, key: &str) -> Result<Self, Fault> {
        let path = parent.join(super::cache::naming::staging_dir_name(key));
        std::fs::create_dir_all(&path)
            .map_err(|e| Fault::environment(format!("cannot create a staging directory: {e}")))?;
        Ok(StagingDir { path })
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Sync a staged file before its rename: neither yt-dlp nor libav does, and a
/// crash could publish a name whose bytes are still in the page cache.
/// Best-effort: a refused fsync is not worth failing a finished download over.
fn sync(path: &Path) {
    let _ = std::fs::File::open(path).and_then(|file| file.sync_all());
}

/// `dest` and its variants (`name.ext`, `name (1).ext`, …), to take the first
/// free one of.
pub(crate) fn free_names(dest: &Path) -> impl Iterator<Item = PathBuf> {
    let ext = dest.extension().and_then(|e| e.to_str());
    let stem = dest.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
    (0..100).map(move |n| match (n, ext) {
        (0, _) => dest.to_path_buf(),
        (n, Some(ext)) => dest.with_file_name(format!("{stem} ({n}).{ext}")),
        (n, None) => dest.with_file_name(format!("{stem} ({n})")),
    })
}

/// Move a finished download to `dest`, or to the first free variant of it
/// ([`free_names`]): a file of the user is never overwritten.
///
/// The name is claimed with `create_new`, so two downloads cannot both take
/// it; the move then replaces the empty claim. A target on
/// another filesystem gets a copy, and the caller removes `from`.
pub(crate) fn move_to_free_name(from: &Path, dest: &Path) -> Result<PathBuf, Fault> {
    let refused = |verb: &str, path: &Path, e: std::io::Error| {
        Fault::environment(format!("cannot {verb} {}: {e}", path.display()))
    };
    for candidate in free_names(dest) {
        match std::fs::File::create_new(&candidate) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(refused("create", &candidate, e)),
        }
        let copy = |_| {
            std::fs::copy(from, &candidate)?;
            std::fs::File::open(&candidate)?.sync_all()
        };
        return match std::fs::rename(from, &candidate).or_else(copy) {
            Ok(()) => Ok(candidate),
            Err(e) => {
                let _ = std::fs::remove_file(&candidate);
                Err(refused("finalize", &candidate, e))
            }
        };
    }
    Err(Fault::environment(format!(
        "no free filename is left for {}",
        dest.display()
    )))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::{default_config, test_dirs};
    use std::path::Path;

    // One 2x2 frame, recognized by libav even under a staging filename.
    pub(crate) const VIDEO: &[u8] = b"YUV4MPEG2 W2 H2 F1:1 Ip A1:1 C420\nFRAME\n123456";

    fn complete(name: &str) -> Attempt {
        Attempt::Complete(Downloaded {
            path: PathBuf::from(name),
            warning: None,
        })
    }

    #[test]
    fn a_rip_whose_tracks_stop_early_is_short_but_still_served() {
        let judged = judge_coverage(complete("v.mp4"), |_| {
            Some(crate::probe::CoverageShortfall {
                track: crate::probe::TrackKind::Audio,
                actual_seconds: 31.0,
                expected_seconds: 531.0,
            })
        });

        match judged {
            Attempt::Short {
                evidence: Shortfall::Coverage(issue),
                landed,
            } => {
                assert_eq!(issue.track, crate::probe::TrackKind::Audio);
                assert_eq!(
                    issue.to_string(),
                    "the audio track covers only 00:31 of the 08:51 timeline"
                );
                assert_eq!(
                    (issue.actual_seconds, issue.expected_seconds),
                    (31.0, 531.0)
                );
                assert_eq!(
                    landed.expect("a truncated container is still a file").path,
                    PathBuf::from("v.mp4"),
                    "the file must ride along, or a spent ladder has nothing to serve"
                );
            }
            other => panic!("expected a coverage shortfall, got {other:?}"),
        }
    }

    #[test]
    fn a_clean_rip_passes_the_coverage_observer_untouched() {
        let judged = judge_coverage(complete("v.mp4"), |_| None);

        assert!(matches!(judged, Attempt::Complete(_)), "{judged:?}");
    }

    #[test]
    fn a_transfer_shortfall_is_never_relabelled_as_a_coverage_one() {
        // The downloader's evidence carries the two byte counts; the
        // container observer's carries a timeline. Re-judging an attempt
        // that is already short would trade the specific for the vague.
        let short = Attempt::Short {
            evidence: Shortfall::Transfer {
                got: 10,
                expected: 100,
            },
            landed: None,
        };

        let judged = judge_coverage(short, |_| panic!("a short attempt must not be re-observed"));

        assert!(
            matches!(
                judged,
                Attempt::Short {
                    evidence: Shortfall::Transfer { .. },
                    ..
                }
            ),
            "{judged:?}"
        );
    }

    #[test]
    fn a_taken_name_is_kept_and_the_next_one_used() {
        let dir = crate::tempdir::TempDir::new("av-free-name");
        let dest = dir.join("v.mp4");
        for name in ["v.mp4", "v (1).mp4", "v (2).mp4"] {
            let staged = dir.join("staged");
            std::fs::write(&staged, name).expect("write");
            let path = move_to_free_name(&staged, &dest).expect("a free name");
            assert_eq!(path, dir.join(name));
        }
        assert_eq!(std::fs::read(&dest).expect("untouched"), b"v.mp4");
    }

    #[test]
    fn rip_key_changes_with_analysis_height() {
        let dirs = test_dirs(Path::new("/home/u"));
        let mut cfg = default_config(&dirs);
        let url = "https://example.com/v";
        let before = rip_key(url, &cfg);
        assert_eq!(before, rip_key(url, &cfg), "stable for the same config");

        cfg.download.analysis_max_height =
            std::num::NonZeroU32::new(1080).expect("non-zero literal");
        assert_ne!(
            before,
            rip_key(url, &cfg),
            "a different recipe must be a different cache entry"
        );
    }

    #[test]
    fn rip_key_converges_spellings_of_one_source() {
        let dirs = test_dirs(Path::new("/home/u"));
        let cfg = default_config(&dirs);
        let canonical = rip_key("https://example.com/v.mp4", &cfg);
        assert_eq!(
            canonical,
            rip_key("HTTPS://Example.COM/v.mp4", &cfg),
            "scheme and host case never split the cache"
        );
        assert_ne!(
            canonical,
            rip_key("https://example.com/V.mp4", &cfg),
            "path case names a different resource"
        );
    }

    #[test]
    fn rip_key_changes_when_private_hosts_are_allowed() {
        let dirs = test_dirs(Path::new("/home/u"));
        let mut cfg = default_config(&dirs);
        let url = "https://example.com/v";
        let strict = rip_key(url, &cfg);

        cfg.network.allow_private_hosts = true;
        assert_ne!(
            strict,
            rip_key(url, &cfg),
            "a permissive-network rip must never answer for a strict one"
        );
    }

    #[test]
    fn default_policy_rip_keys_keep_their_spelling() {
        let dirs = test_dirs(Path::new("/home/u"));
        let cfg = default_config(&dirs);
        let key = rip_key("https://example.com/v", &cfg);
        assert!(
            !key.to_string().contains("-priv") && !key.to_string().contains("-auth"),
            "default-policy keys keep the pre-field spelling, so existing \
             cache entries stay valid: {key}"
        );
    }

    #[test]
    fn rip_key_changes_when_cookies_are_in_play() {
        let dirs = test_dirs(Path::new("/home/u"));
        let mut cfg = default_config(&dirs);
        let url = "https://example.com/v";
        let anonymous = rip_key(url, &cfg);

        cfg.cookies.from_browser = Some("firefox".to_string());
        assert_ne!(
            anonymous,
            rip_key(url, &cfg),
            "an authenticated rip must never answer for an anonymous one"
        );
    }
}
