// SPDX-License-Identifier: Apache-2.0
//! The `yt-dlp -J` probe document: its wire model, and the pure reduction to
//! source facts ([`site_info`]). Nothing here spawns a process — the parent
//! module owns yt-dlp itself.

use std::collections::BTreeMap;

use chrono::DateTime;
use serde::Deserialize;

use super::super::live::{Feed, LiveInfo, LiveRecipe};
use super::super::{Probed, Recipe, Rendition, SourceInfo};
use super::YtdlpRecipe;
use crate::fault::Fault;
use agent_video_core::types::format_ts;

#[derive(Debug, Deserialize)]
pub struct YtdlpFormat {
    /// `Some` = the rendition's pixel height. Some HLS variants report none
    /// (`null`); a non-positive value dies at this boundary too, so no
    /// consumer ever compares against 0.
    #[serde(default, deserialize_with = "positive_height")]
    pub height: Option<u32>,
    /// The codec of each stream; `None` = the document does not name it.
    #[serde(default)]
    pub vcodec: Option<String>,
    #[serde(default)]
    pub acodec: Option<String>,
    #[serde(default)]
    pub filesize: Option<f64>,
    #[serde(default)]
    pub filesize_approx: Option<f64>,
    /// The address of a live playlist, when `protocol` says that it is one.
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub protocol: Option<String>,
    #[serde(default)]
    pub ext: Option<String>,
    /// Kilobits per second, picture and sound together.
    #[serde(default)]
    pub tbr: Option<f64>,
    #[serde(default)]
    pub http_headers: Option<BTreeMap<String, String>>,
}

impl YtdlpFormat {
    /// Whether the format carries video. As in yt-dlp's own selectors, only
    /// the codec `"none"` says no: a page's bare media link names no codec.
    fn video(&self) -> bool {
        self.vcodec.as_deref() != Some("none")
    }

    /// Whether the format carries audio; same rule as `video`.
    fn audio(&self) -> bool {
        self.acodec.as_deref() != Some("none")
    }
}

/// Map an absent, `null`, or non-positive height to a plain absent value;
/// it dies at the wire boundary.
fn positive_height<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f64>::deserialize(deserializer)?;
    Ok(value.filter(|&h| h >= 1.0).map(|h| h as u32))
}

#[derive(Debug, Default, Deserialize)]
pub struct YtdlpJson {
    /// There only when the document is a playlist: the entries that were asked
    /// for, `null` for one that could not be read. An entry can be a playlist.
    #[serde(default)]
    pub entries: Option<Vec<Option<YtdlpJson>>>,
    /// How many entries the playlist has, asked for or not; `None` = a site
    /// that lists them page by page does not say.
    #[serde(default)]
    pub playlist_count: Option<u64>,
    #[serde(default)]
    pub title: Option<String>,
    /// The title without the clock time that yt-dlp puts behind a live one.
    #[serde(default)]
    pub fulltitle: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default)]
    pub subtitles: Option<BTreeMap<String, serde_json::Value>>,
    #[serde(default)]
    pub formats: Option<Vec<YtdlpFormat>>,
    #[serde(default)]
    pub is_live: Option<bool>,
    #[serde(default)]
    pub live_status: Option<String>,
    /// When the stream started, or will start, in Unix time.
    #[serde(default)]
    pub release_timestamp: Option<f64>,
    /// What yt-dlp itself picks as the analysis copy: its height, and the
    /// size of all its streams.
    #[serde(default, deserialize_with = "positive_height")]
    pub height: Option<u32>,
    #[serde(default)]
    pub filesize: Option<f64>,
    #[serde(default)]
    pub filesize_approx: Option<f64>,
}

fn size(exact: Option<f64>, approx: Option<f64>) -> Option<u64> {
    exact.or(approx).filter(|&n| n > 0.0).map(|n| n as u64)
}

fn size_of(f: &YtdlpFormat) -> Option<u64> {
    size(f.filesize, f.filesize_approx)
}

/// Largest known size among `fmts`, or `None` when none reports one.
fn max_size<'a>(fmts: impl Iterator<Item = &'a YtdlpFormat>) -> Option<u64> {
    fmts.filter_map(size_of).max()
}

/// Estimate a rendition pool the way the download selector picks from it:
/// elect one representative row — the largest known size, the closest
/// observable proxy for yt-dlp's "best" — and read size and audio-ness off
/// that single row, adding best audio only when the electee lacks it.
/// `None` when no row in the pool reports a size.
fn estimate<'a>(
    pool: impl Iterator<Item = &'a YtdlpFormat>,
    audio_size: Option<u64>,
) -> Option<u64> {
    let (size, muxed) = pool
        .filter_map(|f| size_of(f).map(|s| (s, f.audio())))
        .max_by_key(|&(s, _)| s)?;
    Some(size + if muxed { 0 } else { audio_size.unwrap_or(0) })
}

/// The recipe of the analysis copy: the best rendition at or under
/// `max_height`, else the smallest one there is. The probe passes it too, so
/// what the document says about the pick is what the download fetches.
pub fn analysis_recipe(max_height: u32) -> YtdlpRecipe {
    YtdlpRecipe {
        format: "bv*+ba/b".to_string(),
        sort: Some(format!("height:{max_height}")),
    }
}

/// Every distinct height of `video`, best first. Renditions that report no
/// height cannot be told apart, so they count only when no other exists.
fn heights(video: &[&YtdlpFormat]) -> Vec<Option<u32>> {
    let mut heights: Vec<Option<u32>> = video.iter().map(|f| f.height).collect();
    heights.sort_unstable_by_key(|&h| std::cmp::Reverse(h));
    heights.dedup();
    if heights.len() > 1 {
        heights.retain(Option::is_some);
    }
    heights
}

fn title(doc: &YtdlpJson) -> String {
    let title = doc.title.as_deref().or(doc.id.as_deref());
    title.unwrap_or("untitled").to_string()
}

/// The first video of a document, and what to say about it when its page has
/// more than one. Playlists of one entry are only wrappers.
fn first_video(doc: &YtdlpJson) -> Result<(&YtdlpJson, Option<String>), Fault> {
    let mut video = doc;
    let mut counts = Vec::new();
    while let Some(entries) = &video.entries {
        counts.push(video.playlist_count);
        video = entries.iter().flatten().next().ok_or_else(|| {
            Fault::bad_input("yt-dlp finds no video on this page. Nothing was downloaded.")
        })?;
    }
    counts.retain(|&count| count != Some(1));
    let others = "to see another one, call with a direct link to it";
    let note = match counts[..] {
        [] => None,
        [Some(count)] => Some(format!(
            "the page has {count} videos, and this is the first one (\"{}\"); {others}",
            title(video)
        )),
        // Not told, or a playlist in a playlist, where no count is that of the
        // page.
        _ => Some(format!(
            "the page can have more videos than this one (\"{}\"), which is the first; how many \
             is not known; {others}",
            title(video)
        )),
    };
    Ok((video, note))
}

/// What a live stream offers. Only HLS has a list of the past, and segments
/// that can be fetched one by one.
fn live_info(
    doc: &YtdlpJson,
    note: Option<String>,
    analysis_max_height: u32,
) -> Result<LiveInfo, Fault> {
    let formats = doc.formats.as_deref().unwrap_or_default();
    let is_hls = |f: &&YtdlpFormat| f.protocol.as_deref().is_some_and(|p| p.starts_with("m3u8"));
    let hls = || formats.iter().filter(is_hls).filter(|f| f.url.is_some());
    // yt-dlp lists the worst format first, and `max_by` takes the last of
    // equals, so the order decides where no rate is known.
    let rate = |f: &YtdlpFormat| f.tbr.unwrap_or(0.0);
    let best = |a: &&YtdlpFormat, b: &&YtdlpFormat| rate(a).total_cmp(&rate(b));
    let sound = hls().filter(|f| f.audio() && !f.video()).max_by(best);
    let rendition = |picture: &YtdlpFormat| {
        // A list that names no codec does not say that the picture has sound; the
        // separate one is there for sure.
        let own = sound.filter(|_| !picture.audio() || picture.acodec.is_none());
        let parts = || std::iter::once(picture).chain(own);
        Rendition {
            height: picture.height,
            bytes: None,
            recipe: LiveRecipe {
                rate: (picture.tbr).map(|_| parts().map(rate).sum::<f64>() * 1000.0 / 8.0),
                sound: parts().any(YtdlpFormat::audio),
                feeds: parts().map(feed).collect(),
            },
        }
    };
    let video: Vec<&YtdlpFormat> = hls().filter(|f| f.video()).collect();
    let files: Vec<Rendition<LiveRecipe>> = heights(&video)
        .into_iter()
        .filter_map(|height| {
            let same = video.iter().copied().filter(|f| f.height == height);
            same.max_by(best).map(rendition)
        })
        .collect();
    let small = |r: &&Rendition<_>| r.height.is_some_and(|h| h <= analysis_max_height);
    let analysis = match files.iter().find(small).or(files.last()) {
        // One without a height is the best of all; a view takes the worst.
        Some(Rendition { height: None, .. }) => rendition(video[0]),
        Some(found) => found.clone(),
        None => {
            let mut kinds: Vec<String> = formats
                .iter()
                .map(|f| match (f.ext.as_deref(), f.protocol.as_deref()) {
                    (_, Some(p)) if p.contains("dash") => "DASH".to_string(),
                    (Some("flv"), _) => "FLV".to_string(),
                    (ext, protocol) => protocol.or(ext).unwrap_or("unknown").to_string(),
                })
                .collect();
            kinds.sort_unstable();
            kinds.dedup();
            let kinds = if kinds.is_empty() {
                "no formats".to_string()
            } else {
                kinds.join(", ")
            };
            return Err(Fault::bad_input(format!(
                "this live stream has no HLS video, the only kind that is supported; it has: \
                 {kinds}. Nothing was captured."
            )));
        }
    };
    Ok(LiveInfo {
        title: doc.fulltitle.clone().unwrap_or_else(|| title(doc)),
        note,
        analysis,
        files,
    })
}

fn feed(f: &YtdlpFormat) -> Feed {
    let headers = f.http_headers.clone().unwrap_or_default();
    Feed {
        url: f.url.clone().unwrap_or_default(),
        headers: headers.into_iter().collect(),
    }
}

/// Reduce a `-J` document to what the source holds; pure. Of a page with
/// several videos that is the first one, as the download fetches it. Refuses a
/// stream that is only announced, and one that cannot be captured. The size of
/// a file mirrors its format selector: best video at its height + best audio.
pub fn site_info(doc: &YtdlpJson, analysis_max_height: u32) -> Result<Probed, Fault> {
    let (doc, note) = first_video(doc)?;
    let live_status = doc.live_status.as_deref();
    if live_status == Some("is_upcoming") {
        let start = doc.release_timestamp;
        let start = start.and_then(|at| DateTime::from_timestamp(at as i64, 0));
        let start = start.map_or_else(String::new, |at| {
            format!(" It starts at {}.", at.format("%Y-%m-%dT%H:%M:%SZ"))
        });
        return Err(Fault::bad_input(format!(
            "this live stream has not started.{start} Nothing was captured."
        )));
    }
    if doc.is_live == Some(true) || live_status == Some("is_live") {
        return live_info(doc, note, analysis_max_height).map(Probed::Live);
    }
    let formats = doc.formats.as_deref().unwrap_or_default();
    let video: Vec<&YtdlpFormat> = formats.iter().filter(|f| f.video()).collect();
    let audio_size = max_size(formats.iter().filter(|f| f.audio() && !f.video()));

    let files = heights(&video)
        .into_iter()
        .map(|height| Rendition {
            height,
            bytes: estimate(
                video.iter().copied().filter(|f| f.height == height),
                audio_size,
            ),
            recipe: Recipe::Ytdlp(YtdlpRecipe {
                format: match height {
                    Some(h) => format!("bv*[height<={h}]+ba/b[height<={h}]/bv*[height<={h}]"),
                    None => "bv*+ba/b".to_string(),
                },
                sort: None,
            }),
        })
        .collect();

    let title = title(doc);
    let duration = doc
        .duration
        .filter(|&d| d > 0.0)
        .map_or("unknown duration".to_string(), |d| format_ts(d as f32));
    let langs: Vec<&str> = doc
        .subtitles
        .iter()
        .flat_map(|s| s.keys().map(String::as_str))
        .collect();
    let subtitles = if langs.is_empty() {
        "no subtitles listed".to_string()
    } else {
        format!("subtitles: {}", langs.join(", "))
    };
    Ok(Probed::Recording(SourceInfo {
        headline: format!("\"{title}\" — {duration}, {subtitles}"),
        title: Some(title),
        note,
        analysis: Rendition {
            height: doc.height,
            bytes: size(doc.filesize, doc.filesize_approx),
            recipe: Recipe::Ytdlp(analysis_recipe(analysis_max_height)),
        },
        files,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(doc: &YtdlpJson) -> SourceInfo {
        match site_info(doc, 480) {
            Ok(Probed::Recording(info)) => info,
            other => panic!("not a recording: {other:?}"),
        }
    }

    fn heights(info: &SourceInfo) -> Vec<Option<u32>> {
        info.files.iter().map(|f| f.height).collect()
    }

    fn file_recipe(format: &str) -> Recipe {
        Recipe::Ytdlp(YtdlpRecipe {
            format: format.into(),
            sort: None,
        })
    }

    fn fmt(height: Option<u32>, vcodec: &str, acodec: &str, size: Option<f64>) -> YtdlpFormat {
        YtdlpFormat {
            height,
            vcodec: Some(vcodec.to_string()),
            acodec: Some(acodec.to_string()),
            filesize: size,
            ..serde_json::from_str("{}").expect("every field has a default")
        }
    }

    #[test]
    fn only_the_codec_none_means_no_stream() {
        let f: YtdlpFormat =
            serde_json::from_str(r#"{"vcodec":"none","acodec":"opus"}"#).expect("valid json");
        assert!(!f.video() && f.audio());
        // What the generic extractor reports for a page's bare media link.
        let doc = serde_json::from_str(r#"{"formats":[{"vcodec":null,"ext":"mp4"}]}"#);
        assert_eq!(heights(&info(&doc.expect("valid json"))), [None]);
    }

    /// Cut down from `yt-dlp -J --playlist-items 1` 2026.10.26.
    #[test]
    fn a_playlist_is_its_first_video_and_says_when_there_are_more() {
        let video = r#"{"title":"One","formats":[{"vcodec":null,"ext":"mp4"}],"playlist_count":2}"#;
        let list = |count: &str, entry: &str| {
            format!(
                r#"{{"_type":"playlist","title":"Page","playlist_count":{count},"entries":[{entry}]}}"#
            )
        };
        let two = list("2", video);
        for (json, part) in [
            (video.to_string(), None),
            (list("1", video), None),
            (two.clone(), Some("has 2 videos")),
            (list("1", &two), Some("has 2 videos")),
            (list("null", video), Some("can have more videos")),
            (list("3", &two), Some("can have more videos")),
        ] {
            let info = info(&serde_json::from_str(&json).expect("valid json"));
            assert_eq!(info.title.as_deref(), Some("One"), "{json}");
            assert_eq!(heights(&info), [None], "{json}");
            let note = info.note.as_deref();
            assert_eq!(note.is_some(), part.is_some(), "{json}: {note:?}");
            assert!(part.is_none_or(|part| note.is_some_and(|n| n.contains(part))));
        }
        for entry in ["", "null"] {
            let doc = serde_json::from_str(&list("0", entry)).expect("valid json");
            let fault = site_info(&doc, 480).expect_err("no video");
            assert!(fault.message.contains("no video on this page"), "{fault}");
        }
        let stream = r#"{"title":"Cam","is_live":true,"formats":[{"url":"u","protocol":"m3u8"}]}"#;
        let note = live(&list("4", stream)).expect("live").note;
        assert!(note.is_some_and(|note| note.contains("4 videos")));
    }

    #[test]
    fn non_positive_height_deserializes_to_absent() {
        let f: YtdlpFormat =
            serde_json::from_str(r#"{"height":0,"vcodec":"avc1"}"#).expect("valid json");
        assert_eq!(f.height, None, "0-as-missing dies at the wire");
        let f: YtdlpFormat =
            serde_json::from_str(r#"{"height":720,"vcodec":"avc1"}"#).expect("valid json");
        assert_eq!(f.height, Some(720));
    }

    #[test]
    fn lists_every_height_as_a_file_best_first() {
        let doc = YtdlpJson {
            title: Some("T".into()),
            formats: Some(vec![
                fmt(Some(360), "avc1", "none", Some(10.0)),
                fmt(Some(720), "avc1", "none", Some(50.0)),
                fmt(Some(1080), "avc1", "none", Some(100.0)),
                fmt(Some(1440), "avc1", "none", Some(200.0)),
                fmt(None, "none", "opus", Some(5.0)),
            ]),
            ..Default::default()
        };
        let info = info(&doc);
        assert_eq!(
            heights(&info),
            [Some(1440), Some(1080), Some(720), Some(360)]
        );
        // Video-only tiers add best audio.
        assert_eq!(info.files[0].bytes, Some(205));
    }

    #[test]
    fn a_heightless_rendition_is_a_file_only_when_no_other_exists() {
        let bare = || fmt(None, "avc1", "mp4a", Some(50.0));
        let mut doc = YtdlpJson {
            formats: Some(vec![bare()]),
            ..Default::default()
        };
        let only = info(&doc);
        assert_eq!(heights(&only), [None]);
        assert_eq!(only.files[0].bytes, Some(50));
        assert_eq!(only.files[0].quality(), "best");
        assert_eq!(only.files[0].recipe, file_recipe("bv*+ba/b"));

        let sized = fmt(Some(720), "avc1", "none", Some(50.0));
        doc.formats = Some(vec![bare(), sized]);
        assert_eq!(heights(&info(&doc)), [Some(720)]);
    }

    fn live(json: &str) -> Result<LiveInfo, Fault> {
        match site_info(&serde_json::from_str(json).expect("valid json"), 480)? {
            Probed::Live(info) => Ok(info),
            Probed::Recording(info) => panic!("not live: {info:?}"),
        }
    }

    fn urls(rendition: &Rendition<LiveRecipe>) -> Vec<&str> {
        let feeds = rendition.recipe.feeds.iter();
        feeds.map(|f| f.url.as_str()).collect()
    }

    #[test]
    fn a_live_stream_offers_its_best_hls_format_of_each_height() {
        let info = live(
            r#"{"is_live":true,"title":"News 2026-12-26 13:40","fulltitle":"News","formats":[
                {"url":"sound","protocol":"m3u8_native","vcodec":"none","tbr":160,"height":null},
                {"url":"160","protocol":"m3u8_native","height":160,"tbr":230,"acodec":"mp4a"},
                {"url":"480","protocol":"m3u8_native","height":480,"tbr":1400,"acodec":"mp4a",
                 "http_headers":{"Referer":"https://e.com"}},
                {"url":"720a","protocol":"m3u8_native","height":720,"tbr":2400,"acodec":"mp4a"},
                {"url":"720b","protocol":"m3u8_native","height":720,"tbr":2100,"acodec":"mp4a"},
                {"url":"1080","protocol":"https","ext":"flv","height":1080,"tbr":4000}]}"#,
        )
        .expect("live");
        assert_eq!(info.title, "News", "without yt-dlp's clock time");
        let files: Vec<_> = info.files.iter().map(urls).collect();
        assert_eq!(files, [["720a"], ["480"], ["160"]]);
        assert_eq!(info.files[1].recipe.rate, Some(175_000.0));
        assert_eq!(urls(&info.analysis), ["480"]);
        let header = ("Referer".to_string(), "https://e.com".to_string());
        assert_eq!(info.analysis.recipe.feeds[0].headers, [header]);
    }

    #[test]
    fn a_silent_live_format_takes_the_best_sound_along() {
        let info = live(
            r#"{"live_status":"is_live","formats":[
                {"url":"low","protocol":"m3u8_native","vcodec":"none","acodec":null},
                {"url":"high","protocol":"m3u8_native","vcodec":"none","acodec":null},
                {"url":"1080","protocol":"m3u8_native","height":1080},
                {"url":"720","protocol":"m3u8_native","height":720,"tbr":800,"acodec":"none"}]}"#,
        )
        .expect("live");
        assert_eq!(urls(&info.files[0]), ["1080", "high"], "no acodec named");
        assert_eq!(urls(&info.files[1]), ["720", "high"]);
        assert_eq!(urls(&info.analysis), ["720", "high"], "nothing is smaller");
    }

    #[test]
    fn live_formats_without_a_height_go_by_their_order() {
        let info = live(
            r#"{"is_live":true,"formats":[
                {"url":"worst","protocol":"m3u8_native","vcodec":"avc"},
                {"url":"best","protocol":"m3u8_native","vcodec":"avc"}]}"#,
        )
        .expect("live");
        assert_eq!(info.files.len(), 1);
        assert_eq!(urls(&info.files[0]), ["best"]);
        assert_eq!(urls(&info.analysis), ["worst"]);
    }

    #[test]
    fn a_stream_that_cannot_be_captured_is_refused_with_the_reason() {
        for (json, part) in [
            (
                r#"{"live_status":"is_upcoming","release_timestamp":1798290000}"#,
                "It starts at 2026-12-26T13:00:00Z",
            ),
            (r#"{"live_status":"is_upcoming"}"#, "has not started"),
            (
                r#"{"is_live":true,"formats":[{"url":"a","protocol":"https","ext":"flv"},
                    {"url":"b","protocol":"http_dash_segments","ext":"mp4"}]}"#,
                "it has: DASH, FLV",
            ),
        ] {
            let fault = live(json).expect_err("refused");
            assert_eq!(fault.kind, crate::fault::FaultKind::BadInput);
            assert!(fault.message.contains(part), "{part:?} in {fault}");
        }
        let doc = serde_json::from_str(r#"{"is_live":false,"live_status":"was_live"}"#);
        info(&doc.expect("valid json"));
    }

    #[test]
    fn tier_estimate_takes_size_and_audio_from_one_row() {
        // Muxed and video-only coexist at 720p and the video-only row is
        // larger: stitching "largest size" with "any row muxed" would
        // claim 100 and silently omit audio. The representative row is the
        // video-only 100, so best audio (5) must ride along.
        let doc = YtdlpJson {
            formats: Some(vec![
                fmt(Some(720), "avc1", "mp4a", Some(80.0)),
                fmt(Some(720), "avc1", "none", Some(100.0)),
                fmt(None, "none", "opus", Some(5.0)),
            ]),
            ..Default::default()
        };
        let info = info(&doc);
        assert_eq!(info.files[0].bytes, Some(105));
    }

    #[test]
    fn muxed_tier_does_not_add_audio() {
        let doc = YtdlpJson {
            formats: Some(vec![
                fmt(Some(720), "avc1", "mp4a", Some(80.0)),
                fmt(None, "none", "opus", Some(5.0)),
            ]),
            ..Default::default()
        };
        let info = info(&doc);
        assert_eq!(info.files[0].bytes, Some(80));
    }

    #[test]
    fn untitled_falls_back_to_id_then_placeholder() {
        let doc = YtdlpJson {
            id: Some("abc123".into()),
            ..Default::default()
        };
        assert_eq!(info(&doc).title.as_deref(), Some("abc123"));
        let bare = info(&YtdlpJson::default());
        assert_eq!(bare.title.as_deref(), Some("untitled"));
    }

    #[test]
    fn describes_the_video_and_uses_yt_dlps_analysis_pick() {
        let doc: YtdlpJson = serde_json::from_str(
            r#"{"title":"Talk","duration":90,"subtitles":{"en":[]},
                "height":720,"filesize_approx":85,
                "formats":[{"height":1080,"filesize":120},
                           {"height":720,"filesize":80,"acodec":"none"},
                           {"vcodec":"none","filesize":5}]}"#,
        )
        .expect("valid json");
        let info = info(&doc);
        assert_eq!(info.headline, "\"Talk\" — 01:30, subtitles: en");
        assert_eq!(info.analysis.height, Some(720));
        assert_eq!(info.analysis.bytes, Some(85));
        assert_eq!(info.files[0].bytes, Some(120), "assumes muxed");
        assert_eq!(
            info.files[0].recipe,
            file_recipe("bv*[height<=1080]+ba/b[height<=1080]/bv*[height<=1080]")
        );
    }
}
