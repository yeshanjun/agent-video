// SPDX-License-Identifier: Apache-2.0
//! Calls on a live stream: fix the part and its limits, start the capture, and
//! tell what the snapshot holds.
//!
//! A capture is a job on the path of its snapshot, and that path is fixed
//! before the job starts. So a call gets a capture with its path, and a call
//! with the URL always starts another one.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use chrono::{DateTime, Utc};

use super::deps::ServerDeps;
use super::download::{DOWNLOAD_ABANDON_LIMIT, record_title};
use super::tracker::{DownloadKey, JobReporter};
use crate::cache::naming::{snapshot_name, utc_stamp};
use crate::cache::source::SourceId;
use crate::fault::Fault;
use crate::fetch::direct::sanitize_filename;
use crate::fetch::live::{Captured, DEFAULT_SECONDS, LiveInfo, MAX_SECONDS, Part, seconds};
use crate::fetch::{Dest, Downloaded, free_names};
use crate::identity::{ContentId, fingerprint_file};
use crate::plan::{format_bytes, lower_qualities, pick_file};
use crate::schema::{Quality, VideoArgs};
use crate::time::resolve_live;
use agent_video_core::types::format_ts;

/// Bytes of a title in a file name. The clock time, a number and the extension
/// fit behind it in the 255 bytes that file systems allow.
const TITLE_BYTES: usize = 200;

/// Shorter holes, in seconds, are not worth a word.
const SMALLEST_HOLE: f64 = 1.0;

/// What this process knows of a finished capture.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub path: PathBuf,
    /// Tells the snapshot from another file that took its name later.
    id: ContentId,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
    /// The times come from the local clock.
    about: bool,
    /// Which video of its page the stream is, and what is missing in the file.
    pub faults: Vec<String>,
    /// The file belongs to the user.
    pub saved: bool,
}

impl Snapshot {
    fn new(part: Head, captured: Captured, id: ContentId, saved: bool) -> Self {
        let Captured {
            path,
            spliced,
            cut,
            ads,
        } = captured;
        // 00:00 of the file, and what of the part is behind it.
        let start = part.start + seconds(spliced.lead);
        let length = part.seconds - spliced.lead;
        let time = |at: f64| start + seconds(at);
        // Past a cut everything is missing, which the cut says once.
        let end = match cut {
            Some(_) => spliced.duration,
            None => length,
        };
        let missing = |what: &'static str, spans: &[(f64, f64)]| {
            holes(spans, end).into_iter().map(move |(from, to)| {
                format!(
                    "no {what} from {} to {} ({} to {} in the file)",
                    rfc3339(time(from)),
                    rfc3339(time(to)),
                    format_ts(from as f32),
                    format_ts(to as f32)
                )
            })
        };
        let mut faults: Vec<String> = part.note.into_iter().collect();
        if spliced.lead > SMALLEST_HOLE {
            faults.push(format!(
                "nothing from {} to {}: the file starts after it",
                rfc3339(part.start),
                rfc3339(start)
            ));
        }
        faults.extend(missing("picture", &spliced.picture));
        if let Some(sound) = &spliced.sound {
            faults.extend(missing("sound", sound));
        }
        if ads {
            faults.push(
                "the site played an advertisement in place of the stream, which is left out"
                    .to_string(),
            );
        }
        faults.extend(cut.map(|why| {
            format!(
                "the capture stopped early, after {} of {}: {why}",
                format_ts(spliced.duration as f32),
                format_ts(length as f32)
            )
        }));
        Snapshot {
            path,
            id,
            start,
            end: time(spliced.duration),
            about: part.about,
            faults,
            saved,
        }
    }

    pub fn started_at(&self) -> String {
        rfc3339(self.start)
    }

    pub fn ended_at(&self) -> String {
        rfc3339(self.end)
    }

    /// Why the times are not exact, if they are not.
    pub fn estimate(&self) -> Option<&'static str> {
        self.about.then_some(
            "these times are about right: the stream tells none, so they come from the local clock",
        )
    }

    /// What every view of the file says.
    pub fn notices(&self) -> Vec<String> {
        let about = if self.about { "about " } else { "" };
        let note = format!(
            "live snapshot {}: {about}{} to {about}{}; 00:00 is its start. To look at this part \
             again, call with this path as source. The URL captures a new part",
            self.path.display(),
            self.started_at(),
            self.ended_at()
        );
        std::iter::once(note)
            .chain(self.estimate().map(String::from))
            .chain(self.faults.iter().cloned())
            .collect()
    }
}

/// The holes in `spans` before `end`.
fn holes(spans: &[(f64, f64)], end: f64) -> Vec<(f64, f64)> {
    let mut covered = 0.0;
    let mut holes = Vec::new();
    for &(from, to) in spans.iter().chain(&[(end, end)]) {
        if from - covered > SMALLEST_HOLE {
            holes.push((covered, from));
        }
        covered = to.max(covered);
    }
    holes
}

fn rfc3339(time: DateTime<Utc>) -> String {
    time.format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

/// The job of a capture is known by the path of its snapshot.
pub(super) fn key(path: &str) -> DownloadKey {
    DownloadKey {
        source: SourceId::from_spelling(path),
        dest: Dest::Cache,
    }
}

/// The finished capture that `path` names, if this process made it. Refuses a
/// path whose file is gone or another one by now: the call is about the
/// capture, and must not show or upload something else.
pub(super) fn known(path: &str, deps: &ServerDeps) -> Result<Option<Snapshot>, Fault> {
    let snapshots = deps.snapshots.lock().expect("snapshots poisoned");
    let Some(snapshot) = snapshots.get(&SourceId::from_spelling(path)).cloned() else {
        return Ok(None);
    };
    drop(snapshots);
    let why = match fingerprint_file(&snapshot.path) {
        Ok(now) if now.id == snapshot.id => return Ok(Some(snapshot)),
        Ok(_) => "another file has taken its place since. To look at that file, copy it to \
                  another path and call with that"
            .to_string(),
        Err(e) => format!("it was evicted from the cache, moved or deleted, or it is locked: {e}"),
    };
    Err(Fault::bad_input(format!(
        "a part of a live stream was captured to {}, but {why}. To capture a new part, call with \
         the URL of the stream",
        snapshot.path.display()
    )))
}

/// Start the capture that `args` asks of a live URL. Everything that can be
/// refused is refused here. Returns the call that gets the capture; `file` is
/// the quality and the directory of a file for the user.
pub(super) fn start(
    args: &VideoArgs,
    file: Option<(Quality, PathBuf)>,
    info: LiveInfo,
    deps: &Arc<ServerDeps>,
) -> Result<VideoArgs, Fault> {
    if args.allow_large {
        return Err(Fault::bad_input(
            "allow_large is not for live streams: a capture always has a limit. Leave it out, and \
             ask for a shorter part if it does not fit.",
        ));
    }
    let window = resolve_live(args.from.as_ref(), args.until.as_ref())?;
    let length = window.map_or(DEFAULT_SECONDS, |(from, until)| until - from);
    if length > MAX_SECONDS {
        return Err(Fault::bad_input(format!(
            "one call captures at most {} of a live stream, and this window has {}. Nothing was \
             captured. Narrow it with from and until.",
            format_ts(MAX_SECONDS as f32),
            format_ts(length as f32)
        )));
    }
    let info = info.sized(length);
    let (rendition, smaller) = match &file {
        None => (&info.analysis, String::new()),
        Some((quality, _)) => {
            let at = pick_file(&info.files, *quality)?;
            (&info.files[at], lower_qualities(&info.files[at + 1..]))
        }
    };
    let max_bytes = deps.config.download.max_bytes.get();
    if let Some(bytes) = rendition.bytes.filter(|&bytes| bytes > max_bytes) {
        return Err(Fault::bad_input(format!(
            "{} of this live stream have about {}, past the {} limit (download.max_bytes). Nothing \
             was captured. Ask for a shorter part.{smaller}",
            format_ts(length as f32),
            format_bytes(bytes),
            format_bytes(max_bytes)
        )));
    }
    let edge = deps.fetcher.open_live(&rendition.recipe, &deps.config)?;
    let part = edge.part(window)?;

    let saved = file.is_some();
    let dest = match file {
        None => downloads(deps)?.join(snapshot_name(part.start)),
        Some((_, dir)) => {
            std::fs::create_dir_all(&dir)
                .map_err(|e| Fault::environment(format!("cannot create {}: {e}", dir.display())))?;
            let (title, start) = (file_title(&info.title), utc_stamp(part.start));
            dir.join(format!("{title} {start}.mp4"))
        }
    };
    // A name that another capture still works on is taken too.
    let claimed = free_names(&dest)
        .filter(|path| !path.exists())
        .find_map(|path| {
            let source = path.to_string_lossy().into_owned();
            let reporter = deps
                .downloads
                .admit(&key(&source), DOWNLOAD_ABANDON_LIMIT)?;
            Some((path, source, reporter))
        });
    let Some((path, source, reporter)) = claimed else {
        return Err(Fault::environment(format!(
            "no free filename is left for {}",
            dest.display()
        )));
    };
    let deps = Arc::clone(deps);
    std::thread::spawn(move || {
        let result = perform(part, &path, info, saved, &deps, &reporter);
        reporter.settle(result);
    });
    // The snapshot is the window, so the call that gets it has none.
    Ok(VideoArgs {
        want: args.want,
        look: args.look,
        strategy: args.strategy,
        raw: args.raw.clone(),
        ..VideoArgs::bare(&source)
    })
}

fn downloads(deps: &ServerDeps) -> Result<&Path, Fault> {
    deps.cache
        .ensure_downloads_dir()
        .map_err(|e| Fault::environment(format!("cannot create the downloads directory: {e}")))
}

/// What a part says about the file that it becomes.
struct Head {
    start: DateTime<Utc>,
    about: bool,
    seconds: f64,
    /// [`LiveInfo::note`].
    note: Option<String>,
}

/// The blocking flow of a capture's thread: capture, sweep, record.
fn perform(
    part: Part,
    dest: &Path,
    info: LiveInfo,
    saved: bool,
    deps: &ServerDeps,
    reporter: &JobReporter,
) -> Result<Downloaded, Fault> {
    let head = Head {
        start: part.start,
        about: part.about,
        seconds: part.seconds(),
        note: info.note,
    };
    let captured = deps.fetcher.capture(
        part,
        downloads(deps)?,
        dest,
        &deps.config,
        &reporter.cancel_signal(),
        &mut |done, total| reporter.progress(done, total),
    )?;
    let _ = deps.cache.evict(SystemTime::now());
    let Some(id) = record_title(&captured.path, Some(&info.title), deps) else {
        return Err(Fault::environment(format!(
            "the capture is done, but its file is already gone or cannot be read: {}",
            captured.path.display()
        )));
    };
    let snapshot = Snapshot::new(head, captured, id, saved);
    let path = snapshot.path.clone();
    // Another program can have taken the promised name in the meantime. The
    // call that was given out names the promised one.
    let mut snapshots = deps.snapshots.lock().expect("snapshots poisoned");
    let id = |name: &Path| SourceId::from_spelling(&name.to_string_lossy());
    if path != dest {
        snapshots.insert(id(dest), snapshot.clone());
    }
    snapshots.insert(id(&path), snapshot);
    Ok(Downloaded {
        path,
        warning: None,
    })
}

/// A title as the start of a file name.
fn file_title(title: &str) -> String {
    let title = sanitize_filename(title);
    let title = title.trim_start_matches('.');
    let cut = title.floor_char_boundary(TITLE_BYTES);
    match title[..cut].trim() {
        "" => "live".to_string(),
        title => title.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_video_core::media::splice::Spliced;

    fn snapshot(spliced: Spliced, cut: Option<String>, about: bool) -> Snapshot {
        let head = Head {
            start: "2026-12-26T12:31:41Z".parse().expect("a date"),
            about,
            seconds: 30.0,
            note: None,
        };
        let captured = Captured {
            path: "/c/live.mp4".into(),
            spliced,
            cut,
            ads: false,
        };
        Snapshot::new(head, captured, ContentId::new("id"), false)
    }

    #[test]
    fn holes_keep_their_utc_times_but_file_time_counts_from_the_first_picture() {
        let late = Spliced {
            lead: 4.0,
            duration: 26.0,
            picture: vec![(0.0, 5.0), (8.0, 26.0)],
            sound: Some(vec![(1.0, 21.0)]), // exactly one second late: no hole
        };
        let notes = snapshot(late, None, false).notices();
        assert!(notes[0].contains("2026-12-26T12:31:45Z to 2026-12-26T12:32:11Z"));
        assert_eq!(
            notes[1..],
            [
                "nothing from 2026-12-26T12:31:41Z to 2026-12-26T12:31:45Z: the file starts after \
                 it",
                "no picture from 2026-12-26T12:31:50Z to 2026-12-26T12:31:53Z (00:05 to 00:08 in \
                 the file)",
                "no sound from 2026-12-26T12:32:06Z to 2026-12-26T12:32:11Z (00:21 to 00:26 in \
                 the file)",
            ]
        );
    }

    #[test]
    fn a_cut_capture_says_so_once() {
        let short = Spliced {
            lead: 0.0,
            duration: 12.0,
            picture: vec![(0.0, 12.0)],
            sound: None,
        };
        let snapshot = snapshot(short, Some("the stream ended".into()), true);
        assert_eq!(snapshot.ended_at(), "2026-12-26T12:31:53Z");
        assert_eq!(
            snapshot.faults,
            ["the capture stopped early, after 00:12 of 00:30: the stream ended"],
            "and a stream without sound misses none"
        );
        assert!(snapshot.notices()[0].contains(": about 2026-12-26T12:31:41Z to about "));
    }

    #[test]
    fn a_title_makes_a_file_name_that_fits() {
        for (title, name) in [
            ("..News: 24/7", "News 247"),
            ("???", "live"),
            (&"\u{76f4}".repeat(300), &"\u{76f4}".repeat(66)),
        ] {
            assert_eq!(file_title(title), name);
        }
    }
}
