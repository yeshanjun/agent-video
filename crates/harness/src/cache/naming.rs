// SPDX-License-Identifier: Apache-2.0
//! The shared cache's staging-name grammar: the one owner of every
//! transient spelling that rests directly under the cache directories, and
//! of the predicates the eviction sweep recognizes them by. Names inside a
//! per-writer staging directory are that writer's business; the sweep
//! classifies only the directory.
//!
//! Writers ([`crate::fetch::direct`], [`crate::fetch::ytdlp`],
//! [`crate::transcribe`], and [`crate::install`] for the models directory)
//! construct names here; [`crate::cache::Cache::evict`] classifies them
//! here, so live work is never evicted and crashed work is never missed.
//!
//! Current staging names:
//! `<dest>.<pid>-<seq>.part` for files, `.staging-<key>-<pid>-<seq>` for
//! directories.
//!
//! One published name is made here too, because it needs the same writer id:
//! `live-<YYYYMMDDTHHMMSSZ>-<pid>-<seq>.mp4`, the snapshot of a live stream.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};

/// Suffix of every staging file. Never a published extension: finished
/// downloads carry a media extension and transcripts `.srt`, so the
/// [`is_part_file`] predicate cannot claim a published entry.
const PART_SUFFIX: &str = ".part";

/// Prefix of every staging directory. Published cache names are
/// `<key>.<ext>` with a hex key, so no published name starts with it.
const STAGING_PREFIX: &str = ".staging-";

/// Writer-unique `pid-seq` token. Uniqueness is per writer, not per
/// process: a pid alone would let two threads of one server share a
/// staging name and interleave their bytes.
pub(crate) fn writer_id() -> String {
    static WRITER_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = WRITER_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}-{seq}", std::process::id())
}

/// Writer-unique staging path for `dest`: `<dest>.<pid>-<seq>.part`,
/// always a sibling of `dest` so the final rename stays on one filesystem
/// (docs/shared-cache.md, Pattern 2). Recognized by [`is_part_file`].
pub fn part_path(dest: &Path) -> PathBuf {
    PathBuf::from(format!("{}.{}{PART_SUFFIX}", dest.display(), writer_id()))
}

/// Writer-unique staging directory name:
/// `.staging-<key>-<pid>-<seq>` (docs/shared-cache.md, Pattern 2).
/// Recognized by [`is_staging_dir`].
pub fn staging_dir_name(key: &str) -> String {
    format!("{STAGING_PREFIX}{key}-{}", writer_id())
}

/// The name of a live stream's snapshot, which starts at `start`. Two captures
/// of the same second are two snapshots.
pub fn snapshot_name(start: DateTime<Utc>) -> String {
    format!("live-{}-{}.mp4", utc_stamp(start), writer_id())
}

/// A clock time without the characters that file names cannot have.
pub fn utc_stamp(time: DateTime<Utc>) -> String {
    time.format("%Y%m%dT%H%M%SZ").to_string()
}

/// Sweeper predicate: `name` is a staging file — in flight or crashed —
/// and never an LRU entry. Matches every [`part_path`] product and no
/// published cache name.
pub fn is_part_file(name: &str) -> bool {
    name.ends_with(PART_SUFFIX)
}

/// Sweeper predicate: `name` is a per-writer staging directory. Matches
/// every [`staging_dir_name`] product and no published cache name.
pub fn is_staging_dir(name: &str) -> bool {
    name.starts_with(STAGING_PREFIX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_names_match_no_staging_predicate() {
        // The names writers actually publish: media rips, sidecars,
        // transcripts, probe documents.
        let snapshot = snapshot_name(DateTime::UNIX_EPOCH);
        assert!(snapshot.starts_with("live-19700101T000000Z-"), "{snapshot}");
        for name in [
            "k.mp4",
            "k.mkv",
            "k.srt",
            "fp.large-v3.srt",
            "fp.json",
            &snapshot,
        ] {
            assert!(!is_part_file(name), "{name} must stay an LRU entry");
            assert!(!is_staging_dir(name), "{name} must stay an LRU entry");
        }
    }

    #[test]
    fn part_paths_are_writer_unique() {
        let dest = Path::new("/cache/downloads/k.mp4");
        let a = part_path(dest);
        assert_eq!(
            a.parent(),
            dest.parent(),
            "atomic rename stays on one filesystem"
        );
        assert!(is_part_file(
            a.file_name()
                .expect("staging name")
                .to_str()
                .expect("UTF-8")
        ));
        // Two writers (even two threads of one process) must not share a
        // staging file.
        assert_ne!(a, part_path(dest));
    }

    #[test]
    fn staging_dir_names_are_writer_unique() {
        let name = staging_dir_name("k");
        assert!(is_staging_dir(&name));
        assert_ne!(name, staging_dir_name("k"));
    }
}
