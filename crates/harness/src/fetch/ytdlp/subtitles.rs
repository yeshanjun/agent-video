// SPDX-License-Identifier: Apache-2.0
//! The subtitle sidecar of an analysis copy.
//!
//! A yt-dlp run of its own fetches it, once the media is complete: yt-dlp
//! writes subtitles before media, and a track that it cannot parse ends the
//! whole run. The media run only says which languages there are, so one
//! language is fetched and not all of them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use agent_video_core::subtitle::parse_srt;

use super::{YtdlpJson, acquire_cookies, commit_cookies, set_proxy_env, stderr_tail};
use crate::config::Config;
use crate::fetch::RipKey;
use crate::relay::PolicyRelay;

/// How long the run may take. The media waits for it, and a caller for both.
const DEADLINE: Duration = Duration::from_secs(120);

/// Chat logs that sites list among their subtitles; core cannot read them.
const CHATS: [&str; 2] = ["live_chat", "danmaku"];

/// Where the media run writes `--write-info-json`.
fn listing(staging: &Path, key: &RipKey) -> PathBuf {
    staging.join(format!("{key}.info.json"))
}

/// Fetch the one sidecar of the media that a run left in `staging`, as
/// `<key>.srt` beside it. No subtitles is no error; an error says, for the
/// caller of the tool, what is missing and why.
pub fn fetch(
    staging: &Path,
    key: &RipKey,
    cfg: &Config,
    relay: &PolicyRelay,
) -> Result<(), String> {
    let doc: YtdlpJson = std::fs::read(listing(staging, key))
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(std::io::Error::from))
        .map_err(|e| format!("yt-dlp did not say whether this video has subtitles: {e}"))?;
    let listed = doc.subtitles.unwrap_or_default();
    let Some(lang) = elect(&listed, &cfg.subtitles.preferred_langs) else {
        return Ok(());
    };
    fetch_lang(staging, key, lang, cfg, relay).map_err(|why| {
        format!(
            "this video has subtitles, but the ones picked (\"{lang}\") could not be fetched, \
             so its views come without them: {why}"
        )
    })
}

/// Pick the language to fetch: the first of `preferred` that a listed one
/// starts with, else the first one listed. A name becomes part of a file name,
/// so one with a path separator is passed over; yt-dlp refuses it as well.
fn elect<'a, T>(listed: &'a BTreeMap<String, T>, preferred: &[String]) -> Option<&'a str> {
    let langs = || {
        listed
            .keys()
            .map(String::as_str)
            .filter(|lang| !CHATS.contains(lang) && !lang.contains(['/', '\\']))
    };
    preferred
        .iter()
        .find_map(|want| langs().find(|lang| lang.starts_with(want.as_str())))
        .or_else(|| langs().next())
}

fn fetch_lang(
    staging: &Path,
    key: &RipKey,
    lang: &str,
    cfg: &Config,
    relay: &PolicyRelay,
) -> Result<(), String> {
    let cookies = acquire_cookies(cfg).map_err(|fault| fault.message)?;
    let mut cmd = Command::new("yt-dlp");
    cmd.args(fetch_args(staging, key, lang, relay));
    cmd.args(cookies.args());
    set_proxy_env(&mut cmd, relay);
    let out = crate::proc::output_with_deadline(&mut cmd, DEADLINE);
    if let Some(warning) = commit_cookies(cookies) {
        tracing::warn!("{warning}");
    }
    let out = out.map_err(|e| format!("could not spawn yt-dlp: {e}"))?;

    // The file decides, not the exit code. Core refuses a video whose sidecar
    // it cannot read, so one without a cue must not get out of here.
    let fetched = staging.join(format!("{key}.{lang}.srt"));
    match std::fs::read_to_string(&fetched) {
        Ok(text) if !parse_srt(&text).is_empty() => {
            std::fs::rename(&fetched, staging.join(format!("{key}.srt"))).map_err(|e| e.to_string())
        }
        Ok(_) => Err("the file holds no subtitle text".to_string()),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
        Err(_) if out.status.is_none() => {
            Err(format!("yt-dlp took longer than {}s", DEADLINE.as_secs()))
        }
        Err(_) => Err(reason(&String::from_utf8_lossy(&out.stderr.bytes))),
    }
}

/// The one line that names the error, also when it ends a traceback: every
/// call that views the video repeats it.
fn reason(stderr: &str) -> String {
    stderr
        .lines()
        .rev()
        .find(|line| line.starts_with("ERROR: ") || line.contains("Error: "))
        .map_or_else(|| stderr_tail(stderr), str::to_string)
}

/// yt-dlp splits on commas before matching Python regexes. Hex escapes keep
/// both commas and regex punctuation literal. `-all` clears configured tracks.
fn sub_langs(lang: &str) -> String {
    let mut pattern = String::from("-all,");
    for c in lang.chars() {
        if !c.is_ascii() || c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
            pattern.push(c);
        } else {
            pattern.push_str(&format!("\\x{:02x}", c as u8));
        }
    }
    pattern
}

/// Assemble the arguments that fetch `lang` from what the media run
/// extracted, without another extraction: yt-dlp falls back to one unless it
/// ignores errors. The user's configuration has done its part in the media run,
/// and could skip this one (`--download-archive`) or move its file.
fn fetch_args(staging: &Path, key: &RipKey, lang: &str, relay: &PolicyRelay) -> Vec<String> {
    [
        "--ignore-config",
        "--ignore-errors",
        "--load-info-json",
        &listing(staging, key).to_string_lossy(),
        "--no-playlist",
        "--skip-download",
        "--write-subs",
        "--sub-langs",
        &sub_langs(lang),
        "--convert-subs",
        "srt",
        "--proxy",
        &relay.url(),
        "-o",
        &staging.join(format!("{key}.%(ext)s")).to_string_lossy(),
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elect_tries_prefixes_in_order_then_falls_back_alphabetically() {
        let listed = [
            "zh-Hans",
            "en-US",
            "danmaku",
            "live_chat",
            "a/../fr",
            r"b\..\fr",
        ]
        .map(|lang| (lang.to_string(), ()))
        .into();
        let preferred = ["live_chat", "fr", "zh", "en"].map(String::from);
        assert_eq!(elect(&listed, &preferred), Some("zh-Hans"));
        assert_eq!(elect(&listed, &["fr".into()]), Some("en-US"));
    }

    #[test]
    fn chat_alone_means_no_subtitles() {
        let listed = BTreeMap::from([("danmaku".into(), ()), ("live_chat".into(), ())]);
        assert_eq!(elect(&listed, &["en".into()]), None);
    }

    #[test]
    fn sub_langs_keeps_a_site_label_one_literal_pattern() {
        assert_eq!(sub_langs("en.X"), r"-all,en\x2eX");
        assert_eq!(sub_langs("zh-HK_1,(粵)"), r"-all,zh-HK_1\x2c\x28粵\x29");
    }

    #[test]
    fn reason_picks_the_exception_from_a_traceback() {
        let stderr = "Traceback (most recent call last):\n\
                      File \"webvtt.py\", line 52\n\
                      yt_dlp.webvtt.ParseError: invalid cue\n\
                      WARNING: skipping subtitles";
        assert_eq!(reason(stderr), "yt_dlp.webvtt.ParseError: invalid cue");
    }
}
