// SPDX-License-Identifier: Apache-2.0
//! Live streams: one finite part of an HLS stream, captured as an mp4 file.
//!
//! The harness reads the playlists itself and fetches the segments with the
//! client of direct links, so every connection passes the egress policy, and
//! libav never sees a playlist. Each run of segments without a break is staged
//! as one file; core puts these pieces into one mp4 without decoding.
//!
//! All places are seconds from now, the end of the newest segment of the first
//! reading ([`Edge`]). A window becomes a [`Part`] before the first segment is
//! fetched. 00:00 of the file is the start of the part, or its first picture if
//! that comes later.

mod playlist;

pub use self::playlist::seconds;

use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_video_core::media::splice::{Piece, Spliced, Track, splice};
use chrono::{DateTime, TimeDelta, Utc};
use ureq::ResponseExt;
use url::Url;

use self::playlist::{ByteRange, Clock, Placed, Playlist, Resource, newest_date};
use super::direct::{agent, request_fault};
use super::{CancelSignal, ProgressFn, Rendition, StagingDir, move_to_free_name, sync};
use crate::config::Config;
use crate::fault::{Fault, FaultKind};
use crate::netguard::vet;
use crate::plan::format_bytes;

/// The part that a call gets when it names none.
pub const DEFAULT_SECONDS: f64 = 30.0;

/// The longest part of one capture.
pub const MAX_SECONDS: f64 = 30.0 * 60.0;

/// A stream that sends no new segment for this long is over for the capture.
const SILENCE: Duration = Duration::from_secs(if cfg!(test) { 2 } else { 60 });

/// What a capture may take beyond the future it waits for. Real streams stop
/// on [`SILENCE`]; this ends one that sends segments without a length.
const GRACE: Duration = Duration::from_secs(30 * 60);

const ATTEMPTS: u32 = 3;
const RETRY_PAUSE: Duration = Duration::from_millis(if cfg!(test) { 0 } else { 500 });

/// Four hours of YouTube's list are 3.5 MB.
const PLAYLIST_LIMIT: u64 = 16 * 1024 * 1024;

/// A list this many times longer than its poll interval cannot drop a segment
/// between two readings. The list of YouTube has 0.9 MB, so reading it as often
/// as a short one would spend the byte limit on playlists.
const LIST_PER_POLL: f64 = 8.0;
const LONGEST_POLL: f64 = 20.0;

/// The tag in front of packed audio is some dozen bytes, unless it has a picture.
const TAG_LIMIT: u64 = 64 * 1024;

/// Segments that miss each other by more start a new piece.
const JOIN_TOLERANCE: f64 = 1.0;

/// Sound and picture frames have different lengths, so two playlists of one moment
/// end up to this far apart. The sound may lack that much at the end of the window.
const FRAME: f64 = 0.1;

/// Durations are written in milliseconds at best.
const ROUNDING: f64 = 0.01;

/// A date-time further from the local clock than this is no clock time.
const CLOCK_AHEAD: f64 = 60.0;
const CLOCK_BEHIND: f64 = 3600.0;

/// One media playlist and the request headers that its site wants.
#[derive(Debug, Clone, PartialEq)]
pub struct Feed {
    pub url: String,
    pub headers: Vec<(String, String)>,
}

/// How to capture one rendition.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveRecipe {
    /// Bytes per second of all feeds; `None` = the site does not say.
    pub rate: Option<f64>,
    /// Whether the site lists a sound for it.
    pub sound: bool,
    /// The playlist with the picture, then the one with the sound if it has
    /// its own.
    pub feeds: Vec<Feed>,
}

/// Probe outcome of a source that is live now.
#[derive(Debug, Clone)]
pub struct LiveInfo {
    pub title: String,
    /// As in [`super::SourceInfo`].
    pub note: Option<String>,
    /// The low-resolution rendition that views read.
    pub analysis: Rendition<LiveRecipe>,
    /// The renditions a user can have, best first.
    pub files: Vec<Rendition<LiveRecipe>>,
}

impl LiveInfo {
    /// Size every rendition for a part of this many seconds.
    pub fn sized(mut self, seconds: f64) -> Self {
        for r in self.files.iter_mut().chain([&mut self.analysis]) {
            r.bytes = r.recipe.rate.map(|rate| (rate * seconds) as u64);
        }
        self
    }
}

// ── requests ──

/// The client of one capture. It counts what arrives against the limit, and no
/// request goes on past the moment when the stream counts as silent.
struct Client<'a> {
    cfg: &'a Config,
    agent: ureq::Agent,
    received: u64,
    silent_at: Instant,
}

/// A body that reports its bytes, and ends in an error past the limit.
struct Metered<'a, R> {
    inner: R,
    received: &'a mut u64,
    limit: u64,
}

impl<R: Read> Read for Metered<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        *self.received += n as u64;
        if *self.received > self.limit {
            return Err(std::io::Error::other("past download.max_bytes"));
        }
        Ok(n)
    }
}

impl<'a> Client<'a> {
    fn new(cfg: &'a Config, cancel: &CancelSignal) -> Self {
        Client {
            cfg,
            agent: agent(cfg, cancel),
            received: 0,
            silent_at: Instant::now() + SILENCE,
        }
    }

    /// The stream sent something new.
    fn heard(&mut self) {
        self.silent_at = Instant::now() + SILENCE;
    }

    fn silent(&self) -> bool {
        Instant::now() >= self.silent_at
    }

    fn full(&self) -> bool {
        self.received > self.cfg.download.max_bytes.get()
    }

    /// Ask for `url` and hand its body to `take`, with the address that
    /// answered.
    fn get<T>(
        &mut self,
        feed: &Feed,
        url: &Url,
        range: Option<ByteRange>,
        take: impl FnOnce(&mut dyn Read, &Url) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        let vetted = vet(url.as_str(), self.cfg)?;
        let mut request = self.agent.get(vetted.as_str());
        for (name, value) in &feed.headers {
            if goes_along(name, &feed.url, url) {
                request = request.header(name, value);
            }
        }
        if let Some((start, length)) = range {
            let end = start.saturating_add(length).saturating_sub(1);
            request = request.header("Range", format!("bytes={start}-{end}"));
        }
        let left = self.silent_at.saturating_duration_since(Instant::now());
        // Zero would mean no limit.
        let left = left.max(Duration::from_millis(1));
        let request = request.config().timeout_global(Some(left)).build();
        // The path of a signed address can have a thousand characters.
        let host = url.host_str().unwrap_or_default();
        let mut response = request
            .call()
            .map_err(|e| request_fault(&format!("a part of the stream from {host}"), e))?;
        if range.is_some() && response.status() != 206 {
            return Err(Fault::transient(format!("{host} ignores byte ranges")));
        }
        let answered = response.get_uri().to_string();
        let answered = Url::parse(&answered).unwrap_or_else(|_| url.clone());
        let mut body = Metered {
            inner: response.body_mut().as_reader(),
            received: &mut self.received,
            limit: self.cfg.download.max_bytes.get(),
        };
        take(&mut body, &answered)
    }

    fn playlist(&mut self, feed: &Feed) -> Result<Playlist, Fault> {
        let unreadable =
            |why: &str| Fault::transient(format!("cannot read the playlist of the stream: {why}"));
        let url = Url::parse(&feed.url).map_err(|e| unreadable(&e.to_string()))?;
        self.get(feed, &url, None, |body, base| {
            let mut text = Vec::new();
            body.take(PLAYLIST_LIMIT + 1)
                .read_to_end(&mut text)
                .map_err(|e| unreadable(&e.to_string()))?;
            if text.len() as u64 > PLAYLIST_LIMIT {
                return Err(unreadable("it is too large"));
            }
            playlist::parse(&text, base).map_err(|why| unreadable(&why))
        })
    }

    /// Append `resource` to `file`. A failure leaves the file as it was.
    /// Returns the timestamp that packed audio tells in front of its samples.
    fn append(
        &mut self,
        feed: &Feed,
        resource: &Resource,
        file: &mut File,
        cancel: &CancelSignal,
    ) -> Result<Option<f64>, Fault> {
        let url = resource.url().map_err(|e| {
            Fault::transient(format!("the playlist names an address that is none ({e})"))
        })?;
        let before = file.stream_position().map_err(unwritable)?;
        let mut attempt = 1;
        loop {
            let fault = match self.get(feed, &url, resource.range, |body, _| copy_media(body, file))
            {
                Ok(timestamp) => return Ok(timestamp),
                Err(fault) => fault,
            };
            file.set_len(before)
                .and_then(|()| file.seek(SeekFrom::Start(before)))
                .map_err(unwritable)?;
            if attempt == ATTEMPTS
                || fault.kind == FaultKind::Environment
                || self.full()
                || self.silent()
                || cancel.is_cancelled()
            {
                return Err(fault);
            }
            attempt += 1;
            std::thread::sleep(RETRY_PAUSE);
        }
    }
}

fn unwritable(e: std::io::Error) -> Fault {
    Fault::environment(format!("cannot write a segment: {e}"))
}

/// Whether a header that the site wants on its playlist also goes with a
/// request to `target`. As in any client, credentials stay with their host.
/// The client negotiates the encoding itself.
fn goes_along(name: &str, playlist: &str, target: &Url) -> bool {
    let is = |other: &str| name.eq_ignore_ascii_case(other);
    if is("Accept-Encoding") {
        return false;
    }
    let same_host = || Url::parse(playlist).is_ok_and(|url| url.origin() == target.origin());
    !(is("Cookie") || is("Authorization")) || same_host()
}

/// Copy one segment, without the ID3 tag that packed audio has in front.
fn copy_media(body: &mut dyn Read, file: &mut File) -> Result<Option<f64>, Fault> {
    let broken = |e: std::io::Error| Fault::transient(format!("a segment broke off: {e}"));
    let mut head = Vec::new();
    body.take(10).read_to_end(&mut head).map_err(broken)?;
    let mut timestamp = None;
    if let [b'I', b'D', b'3', _, _, _, size @ ..] = &head[..]
        && size.len() == 4
    {
        // Seven bits of each byte count, so the tag has 256 MiB at most.
        let size = size.iter().fold(0, |n, b| n << 7 | u64::from(b & 0x7f));
        let kept = size.min(TAG_LIMIT);
        let mut tag = Vec::new();
        body.take(kept).read_to_end(&mut tag).map_err(broken)?;
        std::io::copy(&mut body.take(size - kept), &mut std::io::sink()).map_err(broken)?;
        timestamp = tag_timestamp(&tag);
        head.clear();
    }
    file.write_all(&head).map_err(unwritable)?;
    let mut buf = [0u8; 64 * 1024];
    let mut copied = head.len();
    loop {
        match body.read(&mut buf).map_err(broken)? {
            0 if copied == 0 => return Err(Fault::transient("a segment has no bytes")),
            0 => return Ok(timestamp),
            n => {
                file.write_all(&buf[..n]).map_err(unwritable)?;
                copied += n;
            }
        }
    }
}

/// The time of the first sample in seconds, from the private frame that packed
/// audio carries it in: 33 bits of a 90 kHz clock, as in MPEG-TS.
fn tag_timestamp(tag: &[u8]) -> Option<f64> {
    const OWNER: &[u8] = b"com.apple.streaming.transportStreamTimestamp\0";
    let found = tag.windows(OWNER.len()).position(|w| w == OWNER)?;
    let bytes = tag[found + OWNER.len()..].first_chunk::<8>()?;
    Some((u64::from_be_bytes(*bytes) & ((1 << 33) - 1)) as f64 / 90_000.0)
}

// ── the window ──

/// One playlist as the last reading left it.
#[derive(Debug)]
struct Reel {
    feed: Feed,
    clock: Clock,
    target: f64,
    listed: f64,
    ended: bool,
    /// Segments to fetch, oldest first.
    queue: VecDeque<Placed>,
}

impl Reel {
    fn new(feed: Feed, clock: Clock, playlist: Playlist) -> Self {
        let mut reel = Reel {
            feed,
            clock,
            target: 0.0,
            listed: 0.0,
            ended: false,
            queue: VecDeque::new(),
        };
        reel.queue = reel.take_in(playlist).into();
        reel
    }

    fn take_in(&mut self, playlist: Playlist) -> Vec<Placed> {
        self.target = playlist.target;
        self.listed = playlist.segments.iter().map(|s| s.duration).sum();
        self.ended = playlist.ended;
        self.clock.place(playlist)
    }
}

/// The first reading of a rendition, which says what now is.
#[derive(Debug)]
pub struct Edge {
    reels: Vec<Reel>,
    /// The UTC time of now.
    pub now: DateTime<Utc>,
    /// `now` comes from the local clock: the stream tells no usable time.
    pub about: bool,
    /// Seconds of the past that the stream keeps.
    pub kept: f64,
    sound: bool,
}

/// Read the playlists of a rendition for the first time.
pub fn open(recipe: &LiveRecipe, cfg: &Config) -> Result<Edge, Fault> {
    let mut client = Client::new(cfg, &CancelSignal::new());
    let mut playlists = Vec::new();
    for feed in &recipe.feeds {
        playlists.push((feed.clone(), client.playlist(feed)?));
    }
    Edge::new(playlists, Utc::now(), recipe.sound)
}

impl Edge {
    fn new(
        playlists: Vec<(Feed, Playlist)>,
        clock: DateTime<Utc>,
        sound: bool,
    ) -> Result<Edge, Fault> {
        let listed = playlists.first().and_then(|(_, list)| newest_date(list));
        // The stream itself goes on after the advertisement, so that is now.
        let ad_end = playlists.first().and_then(|(_, list)| list.ad_end);
        let zero = ad_end.or(listed);
        let reels: Vec<Reel> = playlists
            .into_iter()
            .map(|(feed, list)| Reel::new(feed, Clock::new(zero), list))
            .collect();
        let Some(queue) = reels.first().map(|r| &r.queue).filter(|q| !q.is_empty()) else {
            return Err(Fault::transient(
                "the stream lists no segment now: it starts or stops at this moment",
            ));
        };
        let past = queue.iter().rev().take_while(|p| !p.segment.ad).last();
        let kept = past.map_or(0.0, |oldest| -oldest.at);
        let trusted = listed
            .filter(|now| (-CLOCK_BEHIND..=CLOCK_AHEAD).contains(&(*now - clock).as_seconds_f64()));
        let wait = zero
            .zip(listed)
            .map_or(TimeDelta::zero(), |(zero, listed)| zero - listed);
        Ok(Edge {
            reels,
            now: trusted.unwrap_or(clock) + wait,
            about: trusted.is_none(),
            kept,
            sound,
        })
    }

    /// Fix the part to capture, in seconds from now; `None` = the last
    /// [`DEFAULT_SECONDS`], and what is missing of them from the future.
    pub fn part(mut self, window: Option<(f64, f64)>) -> Result<Part, Fault> {
        let (from, until) = window.unwrap_or_else(|| {
            let from = -self.kept.clamp(0.0, DEFAULT_SECONDS);
            (from, from + DEFAULT_SECONDS)
        });
        // The list moves on between two calls, so the length that a refusal
        // names has to pass one segment later.
        let gone = until <= -self.kept + ROUNDING;
        if gone || from < -(self.kept + self.reels[0].target + ROUNDING) {
            let (keeps, take) = match self.kept.floor() {
                0.0 => (
                    "nothing of its past now".to_string(),
                    "0, with an until".to_string(),
                ),
                kept => (
                    format!("only the last {kept} s"),
                    format!("-{kept} or later"),
                ),
            };
            return Err(Fault::bad_input(format!(
                "this stream keeps {keeps}, so the part from {from} is gone. Nothing was \
                 captured. Take a from of {take}."
            )));
        }
        // A capture takes whole segments, so the first one that has the
        // picture moves the start; the sound has to reach back to it.
        let mut from = from.max(-self.kept).min(0.0);
        for (n, reel) in self.reels.iter_mut().enumerate() {
            let encrypted = reel.queue.back().is_some_and(|p| p.segment.encrypted);
            reel.queue.retain(|p| overlaps(p, from, until));
            if let (0, Some(first)) = (n, reel.queue.front()) {
                from = from.min(first.at);
            }
            if encrypted || reel.queue.iter().any(|p| p.segment.encrypted) {
                return Err(Fault::bad_input(
                    "the segments of this stream are encrypted, and encrypted streams are not \
                     supported. Nothing was captured.",
                ));
            }
        }
        Ok(Part {
            start: self.now + seconds(from),
            about: self.about,
            sound: self.sound,
            zero: from,
            end: until,
            reels: self.reels,
        })
    }
}

fn overlaps(placed: &Placed, from: f64, until: f64) -> bool {
    placed.end() > from + ROUNDING && placed.at < until - ROUNDING
}

/// A part of a stream, fixed before its first segment is fetched.
#[derive(Debug)]
pub struct Part {
    /// The UTC time of `zero`.
    pub start: DateTime<Utc>,
    pub about: bool,
    sound: bool,
    /// Where the first segment starts and where the window ends, in seconds from
    /// now.
    zero: f64,
    end: f64,
    reels: Vec<Reel>,
}

impl Part {
    /// Seconds from the start of the part to the end of the window.
    pub fn seconds(&self) -> f64 {
        self.end - self.zero
    }
}

// ── the capture ──

/// A finished capture.
pub struct Captured {
    pub path: PathBuf,
    /// Its sound is `None` only when the site lists none.
    pub spliced: Spliced,
    /// Why it is shorter than its window.
    pub cut: Option<String>,
    /// An advertisement came in between, which is left out.
    pub ads: bool,
}

/// Capture `part` and publish it as `dest`, or as the first free variant of
/// that name. `staging` is on the disk of the cache; nothing stays there.
/// Reports the seconds captured of the seconds to capture.
pub fn capture(
    part: Part,
    staging: &Path,
    dest: &Path,
    cfg: &Config,
    cancel: &CancelSignal,
    progress: ProgressFn<'_>,
) -> Result<Captured, Fault> {
    let dir = StagingDir::create(staging, "live")?;
    let sound = part.sound;
    let (tracks, cut, ads) = fetch(part, &dir.path, cfg, cancel, progress)?;
    let out = dir.path.join("snapshot.mp4");
    let spliced = splice(&tracks, &out, &cancel.0);
    if cancel.is_cancelled() {
        return Err(gone());
    }
    let mut spliced = spliced?;
    if sound {
        // Nothing of the sound arrived, or none of it can be read: one hole.
        spliced.sound.get_or_insert_default();
    }
    sync(&out);
    Ok(Captured {
        path: move_to_free_name(&out, dest)?,
        spliced,
        cut,
        ads,
    })
}

fn gone() -> Fault {
    Fault::transient("capture cancelled: its tracker slot was abandoned")
}

/// Fetch the segments of `part` into pieces, the past first, then what the
/// stream sends. Returns the pieces of each playlist, why they stop early, and
/// whether an advertisement is missing in them.
fn fetch(
    part: Part,
    dir: &Path,
    cfg: &Config,
    cancel: &CancelSignal,
    progress: ProgressFn<'_>,
) -> Result<(Vec<Track>, Option<String>, bool), Fault> {
    let mut client = Client::new(cfg, cancel);
    let whole = part.seconds();
    let (zero, end) = (part.zero, part.end);
    let mut runs: Vec<Run> = part
        .reels
        .into_iter()
        .enumerate()
        .map(|(n, reel)| {
            let end = if n == 0 { end } else { end - FRAME };
            Run::new(reel, dir.join(format!("{n}")), zero, end)
        })
        .collect();
    let deadline = Instant::now() + GRACE + Duration::from_secs_f64(end.max(0.0));
    let mut last_fault = None;
    let cut = loop {
        if cancel.is_cancelled() {
            return Err(gone());
        }
        for run in &mut runs {
            if !run.complete && Instant::now() >= run.next_reading {
                match run.read_on(&mut client) {
                    Ok(true) => client.heard(),
                    Ok(false) => {}
                    Err(fault) => last_fault = Some(fault),
                }
            }
        }
        // Both playlists advance together, so neither drops what the other
        // one still waits for.
        let waiting = runs.iter_mut().filter(|run| !run.reel.queue.is_empty());
        match waiting.min_by(|a, b| a.reel.queue[0].at.total_cmp(&b.reel.queue[0].at)) {
            Some(run) => match run.store_next(&mut client, cancel) {
                Ok(true) => client.heard(),
                Ok(false) => {}
                Err(fault) if fault.kind == FaultKind::Environment => return Err(fault),
                Err(fault) => last_fault = Some(fault),
            },
            None => {
                let next = runs.iter().filter(|run| !run.complete);
                let Some(at) = next.map(|run| run.next_reading).min() else {
                    let over = runs
                        .iter()
                        .any(|run| run.reel.ended && run.newest() < run.end - ROUNDING);
                    break over.then(|| "the stream ended".to_string());
                };
                let wait = at - Instant::now();
                std::thread::sleep(wait.min(Duration::from_secs(1)));
            }
        }
        if client.full() {
            break Some(format!(
                "the {} limit (download.max_bytes) was reached",
                format_bytes(cfg.download.max_bytes.get())
            ));
        }
        if client.silent() {
            break Some(format!(
                "the stream sent nothing new for {} s",
                SILENCE.as_secs()
            ));
        }
        if Instant::now() >= deadline {
            break Some("the stream does not move forward".to_string());
        }
        let captured = (runs[0].stored - zero).clamp(0.0, whole);
        progress(captured as u64, Some(whole.ceil() as u64));
    };
    if runs[0].pieces.is_empty() {
        let why = cut.unwrap_or_else(|| "no segment could be fetched".to_string());
        let detail = last_fault.map_or_else(String::new, |f| format!(" (last failure: {f})"));
        let kind = if client.full() {
            FaultKind::BadInput
        } else {
            FaultKind::Transient
        };
        return Err(Fault::new(
            kind,
            format!("nothing was captured from this live stream: {why}{detail}"),
        ));
    }
    let ads = runs[0].ads;
    let tracks = runs.into_iter().map(|run| Track { pieces: run.pieces });
    let tracks = tracks.filter(|track| !track.pieces.is_empty()).collect();
    Ok((tracks, cut, ads))
}

/// The capture of one playlist.
struct Run {
    reel: Reel,
    next_reading: Instant,
    /// The end of the last segment stored.
    stored: f64,
    /// No segment that is still to come belongs to the window.
    complete: bool,
    /// The window has advertisements.
    ads: bool,
    /// Name of the staged files, before their number.
    name: PathBuf,
    zero: f64,
    end: f64,
    pieces: Vec<Piece>,
    /// The file of the last piece, while the next segment can continue it.
    open: Option<Open>,
}

struct Open {
    file: File,
    init: Option<Arc<Resource>>,
    sequence: u64,
    end: f64,
}

impl Run {
    fn new(reel: Reel, name: PathBuf, zero: f64, end: f64) -> Self {
        let mut run = Run {
            reel,
            next_reading: Instant::now(),
            stored: zero,
            complete: false,
            ads: false,
            name,
            zero,
            end,
            pieces: Vec::new(),
            open: None,
        };
        run.settle();
        run
    }

    /// The end of the newest segment listed.
    fn newest(&self) -> f64 {
        self.reel.clock.newest().unwrap_or(self.zero)
    }

    /// Schedule the next poll even after a failed reading.
    fn settle(&mut self) {
        let newest = self.newest();
        self.complete = self.reel.ended || newest >= self.end - ROUNDING;
        let relaxed = (self.reel.listed / LIST_PER_POLL)
            .min(LONGEST_POLL)
            .min(self.end - newest);
        let wait = relaxed.max(self.reel.target / 2.0).max(0.5);
        self.next_reading = Instant::now() + Duration::from_secs_f64(wait);
    }

    /// Read the playlist again and queue what is new in the window. True = an
    /// advertisement goes on, so the stream is not silent.
    fn read_on(&mut self, client: &mut Client<'_>) -> Result<bool, Fault> {
        let result = client.playlist(&self.reel.feed).map(|playlist| {
            let news = self.reel.take_in(playlist);
            let ad = news.iter().any(|p| p.segment.ad);
            self.reel.queue.extend(
                news.into_iter()
                    .filter(|p| overlaps(p, self.zero, self.end)),
            );
            ad
        });
        self.settle();
        result
    }

    /// Fetch the oldest segment that waits. False = the server has none.
    fn store_next(
        &mut self,
        client: &mut Client<'_>,
        cancel: &CancelSignal,
    ) -> Result<bool, Fault> {
        let Some(next) = self.reel.queue.pop_front() else {
            return Ok(false);
        };
        let open = self.open.take();
        self.ads |= next.segment.ad;
        if next.segment.gap || next.segment.ad {
            return Ok(false);
        }
        if next.segment.encrypted {
            return Err(Fault::transient("the stream sends encrypted segments now"));
        }
        let continued = open.filter(|open| open.continues_with(&next));
        let (mut file, staged) = match continued {
            Some(open) => (open.file, None),
            None => {
                let name = format!("{}-{}", self.name.display(), self.pieces.len());
                let file = File::create(&name)
                    .map_err(|e| Fault::environment(format!("cannot write {name}: {e}")))?;
                (file, Some(PathBuf::from(name)))
            }
        };
        if let (Some(_), Some(init)) = (&staged, &next.segment.init) {
            client.append(&self.reel.feed, init, &mut file, cancel)?;
        }
        let first_pts = client.append(&self.reel.feed, &next.segment.media, &mut file, cancel)?;
        if let Some(file) = staged {
            self.pieces.push(Piece {
                file,
                at: next.at - self.zero,
                first_pts,
            });
        }
        self.stored = next.end();
        self.open = Some(Open {
            file,
            sequence: next.segment.sequence,
            end: self.stored,
            init: next.segment.init,
        });
        Ok(true)
    }
}

impl Open {
    fn continues_with(&self, next: &Placed) -> bool {
        let segment = &next.segment;
        !segment.discontinuity
            && segment.sequence == self.sequence + 1
            && segment.init == self.init
            && (next.at - self.end).abs() <= JOIN_TOLERANCE
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tempdir::TempDir;
    use std::io::{BufRead, BufReader};

    fn now() -> DateTime<Utc> {
        "2026-12-26T12:00:00Z".parse().expect("a date")
    }

    /// A list of 2 s segments that ends at `newest`.
    fn list(segments: u32, newest: Option<DateTime<Utc>>) -> Playlist {
        let mut text = "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:5\n".to_string();
        if let Some(newest) = newest {
            let date = newest - seconds(f64::from(segments) * 2.0);
            text += &format!("#EXT-X-PROGRAM-DATE-TIME:{}\n", date.to_rfc3339());
        }
        for n in 0..segments {
            text += &format!("#EXTINF:2.0,\n{n}.ts\n");
        }
        playlist::tests::read(&text)
    }

    fn feed(url: &str) -> Feed {
        Feed {
            url: url.to_string(),
            headers: Vec::new(),
        }
    }

    /// Two-second segments ending at noon UTC on 2026-12-26.
    pub(crate) fn edge(segments: u32) -> Edge {
        let lists = vec![(feed("https://e.com"), list(segments, Some(now())))];
        Edge::new(lists, now(), false).expect("an edge")
    }

    #[test]
    fn a_window_takes_whole_segments_and_starts_with_the_first() {
        let part = edge(20).part(Some((-7.0, -3.0))).expect("kept");
        let starts: Vec<_> = part.reels[0].queue.iter().map(|p| p.at).collect();
        assert_eq!(starts, [-8.0, -6.0, -4.0]);
        assert_eq!(part.start, now() - seconds(8.0));
    }

    #[test]
    fn the_default_part_borrows_from_the_future_what_the_stream_forgot() {
        let part = edge(20).part(None).expect("40 s are kept");
        assert_eq!((part.zero, part.end), (-30.0, 0.0));
        let part = edge(3).part(None).expect("6 s are kept");
        assert_eq!((part.zero, part.end), (-6.0, 24.0));
    }

    #[test]
    fn now_is_after_the_advertisement_that_opens_a_session() {
        let started = now() - seconds(20.0);
        let mut text = format!(
            "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:0\n\
             #EXT-X-DATERANGE:ID=\"a\",CLASS=\"twitch-stitched-ad\",START-DATE=\"{}\",\
             DURATION=30.235,X-TV-TWITCH-AD-URL=\"https://e.com/?a,b\"\n",
            started.to_rfc3339()
        );
        for n in 0..3 {
            let date = started + seconds(f64::from(n) * 2.0);
            text += &format!(
                "#EXT-X-PROGRAM-DATE-TIME:{}\n#EXTINF:2.0,Amazon|1\n{n}.ts\n",
                date.to_rfc3339()
            );
        }
        let edge = || {
            let lists = vec![(feed("https://e.com"), playlist::tests::read(&text))];
            Edge::new(lists, now(), true).expect("an edge")
        };
        assert_eq!((edge().kept, edge().about), (0.0, false));
        let part = edge().part(None).expect("the next 30 s");
        assert_eq!(part.start, started + seconds(30.235));
        assert!(part.reels[0].queue.is_empty(), "no advertisement");
        assert_eq!(part.seconds(), 30.0);
        let fault = edge().part(Some((-5.0, 0.0))).expect_err("no past");
        assert!(fault.message.contains("nothing of its past"), "{fault}");
    }

    #[test]
    fn a_date_time_far_from_the_local_clock_is_no_clock_time() {
        for (ahead, about) in [
            (0.0, false),
            (90.0, true),
            (-3000.0, false),
            (-3700.0, true),
        ] {
            let lists = vec![(feed("https://e.com"), list(3, Some(now() + seconds(ahead))))];
            let edge = Edge::new(lists, now(), false).expect("an edge");
            assert_eq!(edge.about, about, "{ahead}");
            let told = if about { now() } else { now() + seconds(ahead) };
            assert_eq!(edge.now, told, "{ahead}");
        }
        let lists = vec![(feed("https://e.com"), list(3, None))];
        assert!(Edge::new(lists, now(), false).expect("an edge").about);
    }

    #[test]
    fn encrypted_segments_are_refused_before_the_capture() {
        let list = playlist::tests::read(
            "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-KEY:METHOD=AES-128,URI=\"key\"\n\
             #EXTINF:2,\na.ts\n#EXTINF:2,\nb.ts\n",
        );
        let edge = Edge::new(vec![(feed("https://e.com"), list)], now(), false).expect("an edge");
        let fault = edge.part(Some((0.0, 10.0))).expect_err("encrypted");
        assert_eq!(fault.kind, FaultKind::BadInput);
        assert!(fault.message.contains("encrypted"), "{fault}");
    }

    #[test]
    fn credentials_stay_with_their_host() {
        let target = |url: &str| Url::parse(url).expect("url");
        let (list, near, far) = (
            "https://a.com/live.m3u8",
            target("https://a.com/1.ts"),
            target("https://b.com/1.ts"),
        );
        assert!(goes_along("cookie", list, &near) && !goes_along("Cookie", list, &far));
        assert!(!goes_along("Authorization", list, &far));
        assert!(goes_along("Referer", list, &far));
        assert!(!goes_along("accept-encoding", list, &near));
    }

    /// Answer by path; `None` = 404. No Content-Length, as for a live feed.
    fn serve(mut answer: impl FnMut(&str) -> Option<Vec<u8>> + Send + 'static) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let mut socket = socket.expect("accept");
                let mut lines = BufReader::new(&socket).lines();
                let request = lines.next().expect("a request").expect("a line");
                while lines.next().is_some_and(|l| l.is_ok_and(|l| !l.is_empty())) {}
                let path = request.split(' ').nth(1).expect("a path");
                let (status, body) = match answer(path) {
                    Some(body) => ("200 OK", body),
                    None => ("404 Not Found", Vec::new()),
                };
                let _ = write!(socket, "HTTP/1.1 {status}\r\nConnection: close\r\n\r\n");
                let _ = socket.write_all(&body);
            }
        });
        format!("http://{address}")
    }

    fn config(dir: &Path) -> Config {
        let mut cfg = crate::config::default_config(&crate::config::test_dirs(dir));
        cfg.network.allow_private_hosts = true;
        cfg
    }

    #[test]
    fn a_direct_feed_without_a_length_or_duration_is_refused() {
        let cfg = config(&TempDir::new("av-live"));
        let host = serve(|_| Some(crate::fetch::tests::VIDEO.to_vec()));
        let url = vet(&host, &cfg).expect("vetted");
        let relay = crate::relay::PolicyRelay::start(true).expect("relay");
        let fault = crate::fetch::probe_url(&url, &cfg, &relay).expect_err("endless stream");
        assert_eq!(fault.kind, FaultKind::BadInput);
        assert!(fault.message.contains("endless"), "{fault}");
    }

    fn fetch_from(
        host: &str,
        names: &[&str],
        window: (f64, f64),
        cfg: &Config,
        dir: &Path,
    ) -> Result<(Vec<Track>, Option<String>), Fault> {
        let recipe = LiveRecipe {
            rate: None,
            sound: false,
            feeds: names.iter().map(|n| feed(&format!("{host}/{n}"))).collect(),
        };
        let part = open(&recipe, cfg)?.part(Some(window))?;
        let (tracks, cut, _) = fetch(part, dir, cfg, &CancelSignal::new(), &mut |_, _| {})?;
        Ok((tracks, cut))
    }

    fn staged(track: &Track) -> Vec<(f64, String, Option<f64>)> {
        let pieces = track.pieces.iter();
        pieces
            .map(|p| {
                let media = std::fs::read(&p.file).expect("staged");
                let text = String::from_utf8_lossy(&media).into_owned();
                (p.at, text, p.first_pts)
            })
            .collect()
    }

    #[test]
    fn a_break_starts_a_new_piece_at_its_own_place() {
        let dir = TempDir::new("av-live");
        let cfg = config(&dir);
        let (attempt, attempts) = std::sync::mpsc::channel();
        let host = serve(move |path| match path {
            // The fourth segment is lost, and the server says so of the sixth.
            "/live.m3u8" => Some(
                "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:0\n\
                 #EXTINF:1,\na\n#EXTINF:1,\nb\n#EXT-X-DISCONTINUITY\n#EXTINF:1,\nc\n\
                 #EXTINF:1,\nlost\n#EXTINF:1,\ne\n#EXT-X-GAP\n#EXTINF:1,\nf\n\
                 #EXT-X-MAP:URI=\"init\"\n#EXTINF:1,\ng\n#EXTINF:1,\nh\n"
                    .into(),
            ),
            "/lost" => {
                attempt.send(()).expect("count request");
                None
            }
            path => Some(path.trim_start_matches('/').into()),
        });
        let (tracks, cut) =
            fetch_from(&host, &["live.m3u8"], (-8.0, 0.0), &cfg, &dir).expect("captured");
        assert_eq!(attempts.try_iter().count(), 3);
        let of = |at: f64, text: &str| (at, text.to_string(), None);
        assert_eq!(
            staged(&tracks[0]),
            [of(0.0, "ab"), of(2.0, "c"), of(4.0, "e"), of(6.0, "initgh")]
        );
        assert_eq!(cut, None);
    }

    #[test]
    fn an_advertisement_in_the_window_is_a_hole() {
        let dir = TempDir::new("av-live");
        let cfg = config(&dir);
        let host = serve(|path| match path {
            "/live.m3u8" => {
                let mut text = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n\
                     #EXT-X-DATERANGE:CLASS=\"twitch-stitched-ad\",\
                     START-DATE=\"2026-12-26T12:00:01Z\",DURATION=2.0\n"
                    .to_string();
                for n in 0..4 {
                    text += &format!(
                        "#EXT-X-PROGRAM-DATE-TIME:2026-12-26T12:00:0{n}Z\n#EXTINF:1,\n{n}\n"
                    );
                }
                Some(text.into())
            }
            path => Some(path.trim_start_matches('/').into()),
        });
        let recipe = LiveRecipe {
            rate: None,
            sound: false,
            feeds: vec![feed(&format!("{host}/live.m3u8"))],
        };
        // Only what follows the last advertisement counts as kept.
        let mut edge = open(&recipe, &cfg).expect("an edge");
        assert_eq!(edge.kept, 1.0);
        edge.kept = 4.0;
        let part = edge.part(Some((-4.0, 0.0))).expect("a part");
        let (tracks, cut, ads) =
            fetch(part, &dir, &cfg, &CancelSignal::new(), &mut |_, _| {}).expect("captured");
        let of = |at: f64, text: &str| (at, text.to_string(), None);
        assert_eq!(staged(&tracks[0]), [of(0.0, "0"), of(3.0, "3")]);
        assert_eq!((cut, ads), (None, true));
    }

    #[test]
    fn a_long_audio_tag_is_skipped_but_its_front_still_tells_the_time() {
        let dir = TempDir::new("av-live");
        let path = dir.join("sound");
        for (offset, expected) in [(0, Some(10.0)), (TAG_LIMIT as usize, None)] {
            // ID3 sizes use seven bits per byte: 8 << 14 = 128 KiB.
            let mut segment = b"ID3\x04\0\0\0\x08\0\0".to_vec();
            segment.resize(10 + offset, 0);
            segment.extend(b"PRIV\0\0\0\x35\0\0com.apple.streaming.transportStreamTimestamp\0");
            segment.extend(900_000_u64.to_be_bytes());
            segment.resize(10 + 128 * 1024, 0);
            segment.extend(b"media");
            let mut file = File::create(&path).expect("piece");
            let timestamp = copy_media(&mut &segment[..], &mut file).expect("copied");
            assert_eq!(timestamp, expected);
            assert_eq!(std::fs::read(&path).expect("piece"), b"media");
        }
    }

    #[test]
    fn the_future_is_polled_for_both_playlists() {
        let dir = TempDir::new("av-live");
        let cfg = config(&dir);
        let mut readings = [0, 0];
        let host = serve(move |path| {
            let n = match path {
                "/picture.m3u8" => 0,
                "/sound.m3u8" => 1,
                "/s4" => {
                    let mut tagged = b"ID3\x04\0\0\0\0\0\x3fPRIV\0\0\0\x35\0\0".to_vec();
                    tagged.extend(b"com.apple.streaming.transportStreamTimestamp\0");
                    tagged.extend(900_000_u64.to_be_bytes());
                    tagged.extend(b"s4");
                    return Some(tagged);
                }
                path => return Some(path.trim_start_matches('/').into()),
            };
            // Each reading lists the next one second.
            let first = readings[n];
            readings[n] += 1;
            let name = ["p", "s"][n];
            let mut text =
                format!("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{first}\n");
            for n in first..first + 4 {
                text += &format!("#EXTINF:1,\n{name}{n}\n");
            }
            Some(text.into())
        });
        let names = ["picture.m3u8", "sound.m3u8"];
        let (tracks, _) = fetch_from(&host, &names, (0.0, 2.0), &cfg, &dir).expect("captured");
        assert_eq!(staged(&tracks[0]), [(0.0, "p4p5".to_string(), None)]);
        assert_eq!(staged(&tracks[1]), [(0.0, "s4s5".to_string(), Some(10.0))]);
    }

    const TWO: &str = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\na\n#EXTINF:1,\nb\n";

    #[test]
    fn sound_catches_up_to_the_last_picture_even_when_until_is_zero() {
        let dir = TempDir::new("av-live");
        let first = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-PROGRAM-DATE-TIME:2026-12-26T12:00:00Z\n\
                     #EXTINF:1,\na\n";
        let mut sound = first;
        let host = serve(move |path| match path {
            "/picture" => Some(format!("{first}#EXTINF:1,\nb\n").into()),
            "/sound" => Some(std::mem::replace(&mut sound, TWO).into()),
            path => Some(path.trim_start_matches('/').into()),
        });
        let names = ["picture", "sound"];
        let (tracks, cut) =
            fetch_from(&host, &names, (-2.0, 0.0), &config(&dir), &dir).expect("captured");
        assert_eq!(cut, None);
        assert_eq!(staged(&tracks[1]), [(0.0, "ab".to_string(), None)]);
    }

    #[test]
    fn a_stalled_segment_gets_one_silence_and_keeps_the_earlier_segment() {
        let dir = TempDir::new("av-live");
        let (release, wait) = std::sync::mpsc::channel();
        let host = serve(move |path| match path {
            "/live" => Some(TWO.into()),
            "/a" => Some(b"a".to_vec()),
            _ => wait.recv().ok(),
        });
        let start = Instant::now();
        let (tracks, cut) =
            fetch_from(&host, &["live"], (-2.0, 0.0), &config(&dir), &dir).expect("captured");
        let elapsed = start.elapsed();
        drop(release);
        assert!((SILENCE / 2..SILENCE * 2).contains(&elapsed), "{elapsed:?}");
        assert!(cut.expect("cut").contains("nothing new"));
        assert_eq!(staged(&tracks[0]), [(0.0, "a".to_string(), None)]);
    }

    #[test]
    fn the_byte_limit_keeps_what_there_is() {
        let dir = TempDir::new("av-live");
        let mut cfg = config(&dir);
        let host = serve(|path| match path {
            "/live.m3u8" => Some(TWO.into()),
            path => Some(path.trim_start_matches('/').repeat(600).into()),
        });
        let limited = |max: u64, cfg: &mut Config| {
            cfg.download.max_bytes = std::num::NonZeroU64::new(max).expect("non-zero");
            fetch_from(&host, &["live.m3u8"], (-2.0, 0.0), cfg, &dir)
        };
        let (tracks, cut) = limited(1000, &mut cfg).expect("the first segment fits");
        assert_eq!(staged(&tracks[0]), [(0.0, "a".repeat(600), None)]);
        assert!(cut.expect("cut").contains("download.max_bytes"));
        let fault = limited(500, &mut cfg).err().expect("nothing fits");
        assert_eq!(fault.kind, FaultKind::BadInput);
    }

    #[test]
    fn a_stream_that_ends_first_keeps_what_there_is() {
        let dir = TempDir::new("av-live");
        let cfg = config(&dir);
        let host = serve(|path| match path {
            "/live.m3u8" => Some(format!("{TWO}#EXT-X-ENDLIST\n").into()),
            path => Some(path.trim_start_matches('/').into()),
        });
        let get = |window| fetch_from(&host, &["live.m3u8"], window, &cfg, &dir);
        let (tracks, cut) = get((-2.0, 60.0)).expect("two seconds");
        assert_eq!(staged(&tracks[0]), [(0.0, "ab".to_string(), None)]);
        assert_eq!(cut.as_deref(), Some("the stream ended"));
        let fault = get((0.0, 60.0)).err().expect("nothing is left");
        assert_eq!(fault.kind, FaultKind::Transient);
    }

    #[test]
    fn a_failed_capture_leaves_nothing() {
        let dir = TempDir::new("av-live");
        let cfg = config(&dir);
        let host = serve(|path| (path == "/live.m3u8").then(|| TWO.into()));
        let recipe = LiveRecipe {
            rate: None,
            sound: false,
            feeds: vec![feed(&format!("{host}/live.m3u8"))],
        };
        let part = open(&recipe, &cfg)
            .and_then(|edge| edge.part(Some((-2.0, 0.0))))
            .expect("a part");
        let dest = dir.join("v.mp4");
        let cancel = CancelSignal::new();
        let fault = capture(part, &dir, &dest, &cfg, &cancel, &mut |_, _| {});
        let fault = fault.err().expect("no segment can be had");
        assert!(fault.message.contains("HTTP 404"), "{fault}");
        assert_eq!(std::fs::read_dir(&*dir).expect("dir").count(), 0);
    }
}
