// SPDX-License-Identifier: Apache-2.0
//! Output writing: the per-run output session, staged-commit file lifecycle,
//! and metadata assembly.

use std::collections::HashSet;
use std::fs::{self, File, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::config::Config;
use crate::error::{Context as _, Error, ErrorCode, ErrorContext, Result};
use crate::event::{Event, EventSink};
use crate::source::Source;
use crate::subtitle::Subtitles;
use crate::types::{GridImage, GridMeta, GridSubtitles, TimeRange};
use crate::wire;
use crate::wire::METADATA_FILENAME;

use super::OutputSink;

/// Staging stays inside the output directory so publication uses same-filesystem renames.
const STAGING_DIR: &str = ".agent-video.staging";

/// Locked for as long as a session is open. The file itself stays: removing
/// it would let two runs hold locks on two different files of this name.
const LOCK_FILE: &str = ".agent-video.lock";

const SUBTITLES_FILENAME: &str = "subtitles.txt";

/// One run's output-directory lifecycle, with a staged commit.
///
/// Grids and statics are written into staging as they finish; the previous
/// run's artifacts are destroyed only inside [`OutputSession::commit`], once
/// the new run is complete in staging. At every instant the directory holds
/// either the previous completed run or the new one mid-promotion. Leftover
/// staging is removed on drop (unless it is the new run's only copy) and
/// at the next `open`.
///
/// A file is removed or replaced only when the `metadata.json` of an earlier
/// run lists it; any other file under one of the tool's names refuses the
/// run (see [`own_files`]). An exclusive lock keeps a second run out of the
/// directory for the whole session. In JSON mode the session touches no
/// files at all.
pub struct OutputSession<'a> {
    sink: Sink<'a>,
    /// Set just before the commit's sweep: from then on the staging directory
    /// holds the only complete copy of the new run, and [`Drop`] must
    /// preserve it instead of cleaning it up.
    preserve_staging: bool,
}

/// Where emitted images go: a staging directory awaiting promotion into its
/// output directory, or base64 blobs in the JSON payload. The one-of is
/// structural: a JSON session has no directory or staging path to misuse.
enum Sink<'a> {
    Files {
        dir: &'a Path,
        staging: PathBuf,
        /// Released on close, which comes after the session's [`Drop`].
        _lock: File,
    },
    Json,
}

impl<'a> OutputSession<'a> {
    /// Open the session, before any probe or decode: create the output
    /// directory, lock it, and refuse it when it holds files this run could
    /// not replace. `inputs` are the files the run reads; one that sits where
    /// the run would write refuses too, even if an earlier run made it.
    ///
    /// Staging left behind by a crashed run is discarded here, with the files
    /// an interrupted commit had already moved out of it.
    pub fn open(sink: OutputSink<'a>, inputs: &[&Path]) -> Result<Self> {
        let sink = match sink {
            OutputSink::JsonStdout => Sink::Json,
            OutputSink::Files(dir) => {
                let staging = dir.join(STAGING_DIR);
                fs::create_dir_all(dir).map_err(|e| dir_error(dir, "creating", e))?;
                let lock = lock(dir)?;
                refuse_own_inputs(dir, inputs)?;
                own_files(dir, &staging)?;
                for name in moved_out(&staging) {
                    remove_if_present(dir, &name)?;
                }
                clear_staging(&staging)?;
                fs::create_dir(&staging).map_err(|e| dir_error(dir, "creating staging in", e))?;
                Sink::Files {
                    dir,
                    staging,
                    _lock: lock,
                }
            }
        };
        Ok(Self {
            sink,
            preserve_staging: false,
        })
    }

    /// Emit one image artifact (grid or static entry) and return its metadata
    /// payload. In file mode the JPEG is written into the staging directory
    /// and referenced by name; in JSON mode nothing touches the filesystem
    /// and the bytes travel base64-inline. This is the only constructor of
    /// [`GridImage`] in the pipeline: the file-vs-base64 one-of invariant
    /// lives here, so no worker needs to know the output mode exists.
    pub fn emit_image(&self, name: &str, jpeg: &[u8]) -> Result<GridImage> {
        match &self.sink {
            Sink::Files { staging, .. } => {
                write_file(staging, name, jpeg)?;
                Ok(GridImage::File(name.to_string()))
            }
            Sink::Json => {
                use base64::{Engine, engine::general_purpose::STANDARD};
                Ok(GridImage::Base64(STANDARD.encode(jpeg)))
            }
        }
    }

    /// Commit the run. JSON mode prints the metadata to stdout instead.
    ///
    /// File mode orders the steps so every abort window is safe:
    /// 1. `subtitles.txt` (when given) and `metadata.json` land in staging —
    ///    the new run is now complete on disk;
    /// 2. the artifacts of the previous run are swept, its `metadata.json`
    ///    last — the only destructive step, gated on step 1 and on a second
    ///    look for files that are not ours;
    /// 3. staged files are renamed into place, `metadata.json` last — its
    ///    presence keeps marking a completed run;
    /// 4. the staging directory is removed.
    ///
    /// From step 2 on a failure preserves staging (the error names the
    /// location) instead of letting drop-cleanup destroy it: once the sweep
    /// has begun it is the only complete copy of a run.
    ///
    /// `events` receives a [`Event::GridsWritten`] once file-mode promotion
    /// succeeds; JSON mode emits none. Pass [`crate::event::Discard`] for
    /// silence.
    pub fn commit(
        mut self,
        mut meta: wire::Metadata,
        subtitles_txt: Option<&str>,
        events: &dyn EventSink,
    ) -> Result<()> {
        if matches!(self.sink, Sink::Files { .. }) {
            meta.subtitles_file = subtitles_txt.map(|_| SUBTITLES_FILENAME.to_string());
        }
        let json = serde_json::to_string_pretty(&meta).map_err(|e| {
            Error::new(
                ErrorCode::OutputWriteFailed,
                format!("serializing metadata: {e}"),
            )
            .with_source(e)
        })?;
        match &self.sink {
            Sink::Files { dir, staging, .. } => {
                if let Some(text) = subtitles_txt {
                    write_file(staging, SUBTITLES_FILENAME, text.as_bytes())?;
                }
                write_file(staging, METADATA_FILENAME, json.as_bytes())?;
                // The new run is complete, and the sweep makes staging its
                // only copy. Drop must preserve it from here on.
                self.preserve_staging = true;
                let preserved = format!(
                    "the completed run is preserved in {}; re-running rebuilds it",
                    staging.display()
                );
                sweep_previous(dir, staging).context(&preserved)?;
                promote(dir, staging).context(&preserved)?;
                events.event(Event::GridsWritten {
                    count: meta.grids.len(),
                    dir,
                });
            }
            Sink::Json => println!("{json}"),
        }
        Ok(())
    }
}

/// Take the directory's exclusive lock, or fail at once.
fn lock(dir: &Path) -> Result<File> {
    let file = File::options()
        .create(true)
        .write(true)
        .truncate(false)
        .open(dir.join(LOCK_FILE))
        .map_err(|e| dir_error(dir, "locking", e))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => Err(Error::new(
            ErrorCode::OutputDirRefused,
            format!(
                "another agent-video run is writing to {}; wait for it to end or choose another \
                 output directory",
                dir.display()
            ),
        )
        .with_context(ErrorContext::default().with_output(dir))),
        Err(TryLockError::Error(e)) => Err(dir_error(dir, "locking", e)),
    }
}

/// Refuse a run that would remove or replace one of its own inputs.
fn refuse_own_inputs(dir: &Path, inputs: &[&Path]) -> Result<()> {
    let root = fs::canonicalize(dir).map_err(|e| dir_error(dir, "resolving", e))?;
    for input in inputs {
        // An input that does not resolve is a URL, or fails later as missing.
        let Ok(path) = fs::canonicalize(input) else {
            continue;
        };
        let name = path.file_name().and_then(|n| n.to_str());
        if path.parent() == Some(root.as_path())
            && let Some(name) = name.filter(|n| is_own_artifact(n))
        {
            return Err(refused(dir, name, "is an input of this run"));
        }
    }
    Ok(())
}

/// The files in `dir` that earlier runs made and this one may remove, with
/// `metadata.json` last. A file under one of the tool's names that no record
/// covers is somebody else's and refuses the directory.
///
/// Records only ever confirm a name found in the directory, so a crafted
/// `metadata.json` cannot point at anything outside the tool's own names.
fn own_files(dir: &Path, staging: &Path) -> Result<Vec<String>> {
    let mut recorded = recorded_files(dir);
    recorded.extend(moved_out(staging));
    let mut own = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| dir_error(dir, "listing", e))? {
        let entry = entry.map_err(|e| dir_error(dir, "listing", e))?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        // Where names ignore case, `Subtitles.txt` is the file a run replaces.
        let is_ours = if cfg!(any(windows, target_os = "macos")) {
            is_own_artifact(&name.to_ascii_lowercase())
        } else {
            is_own_artifact(&name)
        };
        if !is_ours {
            continue;
        }
        if !recorded.contains(&name) || !entry.file_type().is_ok_and(|t| t.is_file()) {
            return Err(refused(
                dir,
                &name,
                "is not on record as made by an earlier run",
            ));
        }
        own.push(name);
    }
    own.sort_unstable_by_key(|n| n == METADATA_FILENAME);
    Ok(own)
}

/// What the `metadata.json` in `dir` says its run wrote, itself included;
/// empty when there is none, or when a file-mode run did not write it.
fn recorded_files(dir: &Path) -> HashSet<String> {
    let Some(meta) = fs::read(dir.join(METADATA_FILENAME))
        .ok()
        .and_then(|json| serde_json::from_slice::<wire::Metadata>(&json).ok())
    else {
        return HashSet::new();
    };
    let images: Option<HashSet<String>> = meta
        .grids
        .into_iter()
        .map(|grid| match grid.image {
            GridImage::File(name) => Some(name),
            GridImage::Base64(_) => None,
        })
        .collect();
    let Some(mut names) = images else {
        return HashSet::new();
    };
    names.extend(meta.subtitles_file);
    names.insert(METADATA_FILENAME.to_string());
    names
}

/// The files an interrupted commit had already renamed into the output
/// directory: staging still holds the document that lists them, but not them.
fn moved_out(staging: &Path) -> HashSet<String> {
    let mut names = recorded_files(staging);
    names.retain(|name| is_own_artifact(name) && !staging.join(name).exists());
    names
}

/// Remove a staging directory if there is one. It holds nothing but artifacts,
/// so anything else in it, or a link in its place, stops the removal.
fn clear_staging(staging: &Path) -> Result<()> {
    match fs::symlink_metadata(staging) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => {
            return Err(dir_error(
                staging,
                "clearing",
                ErrorKind::NotADirectory.into(),
            ));
        }
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(dir_error(staging, "clearing", e)),
    }
    for entry in fs::read_dir(staging).map_err(|e| dir_error(staging, "listing", e))? {
        let entry = entry.map_err(|e| dir_error(staging, "listing", e))?;
        if entry.file_name().to_str().is_some_and(is_own_artifact) {
            fs::remove_file(entry.path()).map_err(|e| dir_error(staging, "clearing", e))?;
        }
    }
    fs::remove_dir(staging).map_err(|e| dir_error(staging, "clearing", e))
}

/// Remove the previous run's files. Without the sweep, re-running with
/// settings that produce fewer grids leaves stale `grid_*.jpg` files that the
/// new `metadata.json` no longer lists.
fn sweep_previous(dir: &Path, staging: &Path) -> Result<()> {
    for name in own_files(dir, staging)? {
        remove_if_present(dir, &name)?;
    }
    Ok(())
}

fn remove_if_present(dir: &Path, name: &str) -> Result<()> {
    match fs::remove_file(dir.join(name)) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(dir_error(dir, "cleaning", e)),
        _ => Ok(()),
    }
}

/// `name` in `dir` is in the way of this run; `why` completes the sentence.
fn refused(dir: &Path, name: &str, why: &str) -> Error {
    Error::new(
        ErrorCode::OutputDirRefused,
        format!(
            "{name} {why}, and agent-video does not replace such a file; choose another output \
             directory or move the file"
        ),
    )
    .with_context(ErrorContext::default().with_output(dir.join(name)))
}

/// Rename every staged file into the output directory, `metadata.json`
/// strictly last, then remove the (now empty) staging directory.
fn promote(dir: &Path, staging: &Path) -> Result<()> {
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(staging).map_err(|e| dir_error(dir, "listing staging in", e))? {
        let entry = entry.map_err(|e| dir_error(dir, "listing staging in", e))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        names.push(name);
    }
    // Completion-marker ordering: metadata.json must be the last rename.
    names.sort_unstable_by_key(|n| n == METADATA_FILENAME);
    for name in &names {
        let from = staging.join(name);
        let to = dir.join(name);
        fs::rename(&from, &to).map_err(|e| {
            Error::new(
                ErrorCode::OutputWriteFailed,
                format!("finalizing {name}: {e}"),
            )
            .with_context(ErrorContext::default().with_output(&to))
            .with_source(e)
        })?;
    }
    fs::remove_dir(staging).map_err(|e| dir_error(dir, "removing staging in", e))?;
    Ok(())
}

fn dir_error(dir: &Path, what: &str, e: std::io::Error) -> Error {
    Error::new(
        ErrorCode::OutputDirCreate,
        format!("{what} output dir {}: {e}", dir.display()),
    )
    .with_context(ErrorContext::default().with_output(dir))
    .with_source(e)
}

impl Drop for OutputSession<'_> {
    /// Best-effort cleanup of the staging directory when the run aborts
    /// before `commit` (which removes it itself; this remove then finds
    /// nothing). The previous run's artifacts are untouched either way.
    /// Once the commit passed its point of no return, staging is the only
    /// complete copy of the new run and is preserved instead.
    fn drop(&mut self) {
        if self.preserve_staging {
            return;
        }
        if let Sink::Files { staging, .. } = &self.sink {
            let _ = clear_staging(staging);
        }
    }
}

/// Whether `name` is a file this tool writes into the output directory:
/// grids, static entries, metadata or subtitles.
fn is_own_artifact(name: &str) -> bool {
    let numbered_jpg = |prefix: &str| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(".jpg"))
            .is_some_and(|digits| digits.len() >= 3 && digits.bytes().all(|b| b.is_ascii_digit()))
    };
    matches!(
        name,
        METADATA_FILENAME | SUBTITLES_FILENAME | "grid_extract.jpg"
    ) || numbered_jpg("grid_")
        || numbered_jpg("static_")
}

/// One run's time facts, assembled by the caller and consumed whole at the
/// output boundary.
pub struct Timeline {
    /// What `metadata.json` reports: the probed total duration, floored by
    /// the frame-derived estimate.
    pub duration: f32,
    /// The range the run attended to (the `--from/--until` window, else the
    /// whole video) — the subtitle-ownership boundary for
    /// [`Subtitles::assign`].
    pub processed: TimeRange,
}

/// Assign per-grid subtitles, assemble [`Metadata`], and commit the session.
///
/// `subs` is already resolved by the caller — resolution can fail (ambiguous
/// sources, unreadable files) and must happen before any grid hits the disk,
/// not here at the tail of the run. Every cue inside `timeline.processed`
/// lands on exactly one grid ([`Subtitles::assign`]), so the unsampled
/// head/tail and inter-grid gaps cannot swallow text. This is where each
/// [`GridMeta`] is paired with its [`GridSubtitles`] outcome — the pairing
/// [`wire::Grid::new`] requires, so no grid can reach the wire unresolved.
/// `events` receives the commit's [`Event::GridsWritten`] in file mode.
///
/// [`Metadata`]: wire::Metadata
pub fn write_outputs(
    session: OutputSession<'_>,
    input: &Source,
    cfg: &Config,
    timeline: Timeline,
    grid_metas: Vec<GridMeta>,
    subs: Option<&Subtitles>,
    events: &dyn EventSink,
) -> Result<()> {
    let subtitles: Vec<GridSubtitles> = match subs {
        Some(subs) => {
            let spans: Vec<TimeRange> = grid_metas.iter().map(|g| g.time_range).collect();
            subs.assign(timeline.processed, &spans)
        }
        None => vec![GridSubtitles::NoSource; grid_metas.len()],
    };

    let meta = wire::Metadata::process(
        input.to_string(),
        timeline.duration,
        cfg.settings(),
        grid_metas
            .into_iter()
            .zip(subtitles)
            .map(|(meta, subtitles)| wire::Grid::new(meta, subtitles))
            .collect(),
    );

    // The SRT payload materializes only for the commit: verbatim sources
    // borrow, embedded cues serialize here and drop with `srt`.
    let srt = subs.map(Subtitles::srt_text);
    session.commit(meta, srt.as_deref(), events)
}

/// Write a staged file, mapping failures into the output error decade.
fn write_file(dir: &Path, name: &str, data: &[u8]) -> Result<()> {
    let path = dir.join(name);
    fs::write(&path, data).map_err(|e| {
        Error::new(ErrorCode::OutputWriteFailed, format!("writing {name}: {e}"))
            .with_context(ErrorContext::default().with_output(&path))
            .with_source(e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::Discard;

    /// A fresh temp output dir per test, cleaned up by the caller.
    fn test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("agent-video-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    /// The document of a run that wrote `images`.
    fn committed_meta(images: &[&str]) -> wire::Metadata {
        wire::Metadata::process(
            "test.mp4".into(),
            1.0,
            crate::types::Settings {
                max_edge: 2048,
                quality: crate::types::Quality::High,
                detail: crate::types::Detail::Standard,
            },
            images
                .iter()
                .map(|name| wire::Grid {
                    image: GridImage::File(name.to_string()),
                    time_range: TimeRange::new(0.0, 1.0).expect("valid range"),
                    total_frames: 1,
                    key_frames: Vec::new(),
                    layout: crate::types::LayoutKind::Uniform,
                    subtitles: None,
                })
                .collect(),
        )
    }

    fn write_record(dir: &Path, images: &[&str]) {
        let json = serde_json::to_vec(&committed_meta(images)).expect("serialize");
        fs::write(dir.join(METADATA_FILENAME), json).expect("write record");
    }

    #[test]
    fn recognizes_own_artifacts_and_spares_foreign_files() {
        for own in [
            "grid_001.jpg",
            "grid_1000.jpg",
            "static_007.jpg",
            "grid_extract.jpg",
            "metadata.json",
            "subtitles.txt",
        ] {
            assert!(is_own_artifact(own), "{own} is ours");
        }
        for foreign in [
            "grid_01.jpg",
            "grid_abc.jpg",
            "grid_001.png",
            "notes.txt",
            "video.mp4",
            ".hidden",
            STAGING_DIR,
        ] {
            assert!(!is_own_artifact(foreign), "{foreign} is not ours");
        }
    }

    #[test]
    fn destroys_previous_run_only_at_commit() {
        let dir = test_dir("commit");
        fs::create_dir_all(&dir).expect("create test dir");
        let stale = dir.join("grid_007.jpg");
        let foreign = dir.join("keep.me");
        fs::write(&stale, b"old").expect("write stale grid");
        write_record(&dir, &["grid_007.jpg"]);
        fs::write(&foreign, b"user data").expect("write foreign file");

        let session = OutputSession::open(OutputSink::Files(&dir), &[]).expect("open session");
        let image = session.emit_image("grid_001.jpg", b"new").expect("write");
        assert!(
            matches!(image, GridImage::File(name) if name == "grid_001.jpg"),
            "file mode emits a file reference"
        );
        assert!(
            stale.exists(),
            "incremental writes are staged: nothing is destroyed before commit"
        );
        assert!(
            !dir.join("grid_001.jpg").exists(),
            "the new grid stays in staging until commit"
        );

        session
            .commit(committed_meta(&["grid_001.jpg"]), Some("cues"), &Discard)
            .expect("commit");

        assert!(!stale.exists(), "stale grid swept at commit");
        assert!(foreign.exists(), "foreign file untouched");
        assert!(dir.join("grid_001.jpg").exists(), "new grid promoted");
        assert!(dir.join("metadata.json").exists(), "metadata promoted");
        assert!(dir.join("subtitles.txt").exists(), "subtitles promoted");
        assert!(!dir.join(STAGING_DIR).exists(), "staging dir removed");
        fs::remove_dir_all(&dir).expect("cleanup test dir");
    }

    #[test]
    fn abort_after_partial_output_leaves_previous_run_intact() {
        let dir = test_dir("abort");
        fs::create_dir_all(&dir).expect("create test dir");
        let old_grid = dir.join("grid_007.jpg");
        let old_meta = dir.join("metadata.json");
        fs::write(&old_grid, b"old").expect("write old grid");
        write_record(&dir, &["grid_007.jpg"]);

        {
            let session = OutputSession::open(OutputSink::Files(&dir), &[]).expect("open session");
            session.emit_image("grid_001.jpg", b"new").expect("write");
            // Dropped without commit: the run aborted mid-flight.
        }

        assert!(old_grid.exists(), "old grid survives the abort");
        assert!(old_meta.exists(), "old metadata survives the abort");
        assert!(
            !dir.join("grid_001.jpg").exists(),
            "partial new output never reaches the directory"
        );
        assert!(!dir.join(STAGING_DIR).exists(), "staging cleaned on drop");
        fs::remove_dir_all(&dir).expect("cleanup test dir");
    }

    /// Force the promotion renames to fail (read-only output dir) after the
    /// staged writes succeeded: the sweep has already run, so staging is the
    /// only complete copy and must survive both the error and the drop.
    #[cfg(unix)]
    #[test]
    fn failed_promotion_preserves_the_staged_run() {
        use std::os::unix::fs::PermissionsExt;

        let dir = test_dir("promote-fail");
        fs::create_dir_all(&dir).expect("create test dir");
        let session = OutputSession::open(OutputSink::Files(&dir), &[]).expect("open session");
        session.emit_image("grid_001.jpg", b"new").expect("write");

        // Staging keeps its own permissions, so writes into it still work;
        // only renames into the read-only parent fail.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).expect("make dir read-only");
        let result = session.commit(committed_meta(&["grid_001.jpg"]), None, &Discard);
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).expect("restore permissions");

        let Err(err) = result else {
            // Running as root bypasses the permission gate; nothing to observe.
            fs::remove_dir_all(&dir).expect("cleanup test dir");
            return;
        };
        assert!(
            dir.join(STAGING_DIR).join("metadata.json").exists(),
            "staging survives as the only complete copy of the run"
        );
        assert!(
            dir.join(STAGING_DIR).join("grid_001.jpg").exists(),
            "unpromoted grids stay in staging"
        );
        assert!(
            format!("{err:#}").contains("preserved"),
            "error points at the preserved staging: {err:#}"
        );
        fs::remove_dir_all(&dir).expect("cleanup test dir");
    }

    /// A crash between two renames leaves grids in the directory that only
    /// the staged document lists. The next run still knows them as its own,
    /// and a user's file beside them is still refused.
    #[test]
    fn a_run_after_an_interrupted_commit_recovers() {
        let dir = test_dir("interrupted");
        let staging = dir.join(STAGING_DIR);
        fs::create_dir_all(&staging).expect("create staging");
        write_record(&staging, &["grid_001.jpg", "grid_002.jpg"]);
        fs::write(dir.join("grid_001.jpg"), b"moved").expect("write moved grid");
        fs::write(staging.join("grid_002.jpg"), b"staged").expect("write staged grid");

        let users = dir.join("grid_002.jpg");
        fs::write(&users, b"user data").expect("write user file");
        let refused = OutputSession::open(OutputSink::Files(&dir), &[])
            .err()
            .expect("the user's file is not the staged one");
        assert_eq!(refused.code, ErrorCode::OutputDirRefused);
        assert!(refused.reason.contains("grid_002.jpg"), "{refused}");
        fs::remove_file(&users).expect("the user moves the file");

        drop(OutputSession::open(OutputSink::Files(&dir), &[]).expect("open session"));
        assert!(!dir.join("grid_001.jpg").exists(), "no orphan is left");
        assert!(!staging.exists(), "staging cleaned");
        fs::remove_dir_all(&dir).expect("cleanup test dir");
    }

    /// The user's file arrives while the run decodes: the commit leaves it
    /// and the previous run alone, and keeps the new run in staging.
    #[test]
    fn commit_refuses_a_file_that_appeared_during_the_run() {
        let dir = test_dir("appeared");
        fs::create_dir_all(&dir).expect("create test dir");
        fs::write(dir.join("grid_007.jpg"), b"old").expect("write old grid");
        write_record(&dir, &["grid_007.jpg"]);
        let session = OutputSession::open(OutputSink::Files(&dir), &[]).expect("open session");
        session.emit_image("grid_001.jpg", b"new").expect("write");
        fs::write(dir.join("grid_001.jpg"), b"user data").expect("write user file");

        let refused = session
            .commit(committed_meta(&["grid_001.jpg"]), None, &Discard)
            .expect_err("the user's file is in the way");

        assert_eq!(refused.code, ErrorCode::OutputDirRefused);
        assert_eq!(
            fs::read(dir.join("grid_001.jpg")).expect("user file"),
            b"user data"
        );
        assert!(dir.join("grid_007.jpg").exists(), "previous run untouched");
        assert!(dir.join(STAGING_DIR).join("grid_001.jpg").exists());
        fs::remove_dir_all(&dir).expect("cleanup test dir");
    }

    #[test]
    fn open_discards_staging_left_by_a_crashed_run() {
        let dir = test_dir("crash");
        let leftover = dir.join(STAGING_DIR).join("grid_001.jpg");
        fs::create_dir_all(leftover.parent().expect("staging path has parent"))
            .expect("create leftover staging");
        fs::write(&leftover, b"half-written").expect("write leftover");

        let session = OutputSession::open(OutputSink::Files(&dir), &[]).expect("open session");

        assert!(
            !leftover.exists(),
            "a crashed run's staging is discarded at open"
        );
        drop(session);
        fs::remove_dir_all(&dir).expect("cleanup test dir");
    }

    #[test]
    fn json_session_touches_no_files() {
        let dir = test_dir("json");
        // The directory is never created: open, emit_image, and commit must
        // all stay off the filesystem in JSON mode.
        let session = OutputSession::open(OutputSink::JsonStdout, &[]).expect("open session");
        let image = session
            .emit_image("grid_001.jpg", b"jpeg")
            .expect("emit touches no files");
        assert!(
            matches!(image, GridImage::Base64(_)),
            "json mode embeds the payload"
        );
        drop(session);
        assert!(!dir.exists(), "json session created the output dir");
    }
}
