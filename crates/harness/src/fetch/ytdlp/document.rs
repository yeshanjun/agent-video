// SPDX-License-Identifier: Apache-2.0
//! The `yt-dlp -J` probe document: its wire model, and the pure reduction to
//! source facts ([`site_info`]). Nothing here spawns a process — the parent
//! module owns yt-dlp itself.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::super::{Recipe, Rendition, SourceInfo};
use super::YtdlpRecipe;
use agent_video_core::types::format_ts;

#[derive(Debug, Deserialize)]
pub struct YtdlpFormat {
    /// `Some` = the rendition's pixel height. Some HLS variants report none
    /// (`null`); a non-positive value dies at this boundary too, so no
    /// consumer ever compares against 0.
    #[serde(default, deserialize_with = "positive_height")]
    pub height: Option<u32>,
    /// Whether the format carries video. As in yt-dlp's own selectors, only
    /// the codec `"none"` says no: a page's bare media link names no codec.
    #[serde(default = "unnamed", rename = "vcodec", deserialize_with = "carried")]
    pub video: bool,
    /// Whether the format carries audio; same rule as `video`.
    #[serde(default = "unnamed", rename = "acodec", deserialize_with = "carried")]
    pub audio: bool,
    #[serde(default)]
    pub filesize: Option<f64>,
    #[serde(default)]
    pub filesize_approx: Option<f64>,
}

/// A codec the document leaves out counts as carried.
fn unnamed() -> bool {
    true
}

/// Reduce a codec to whether its stream exists, so no in-memory consumer
/// ever compares against the magic string `"none"`.
fn carried<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<String>::deserialize(deserializer)?;
    Ok(value.as_deref() != Some("none"))
}

/// Map an absent, `null`, or non-positive height to a plain absent value;
/// like the codec sentinel above, that dies at the wire boundary.
fn positive_height<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f64>::deserialize(deserializer)?;
    Ok(value.filter(|&h| h >= 1.0).map(|h| h as u32))
}

#[derive(Debug, Default, Deserialize)]
pub struct YtdlpJson {
    #[serde(default)]
    pub title: Option<String>,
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
}

fn size_of(f: &YtdlpFormat) -> Option<u64> {
    f.filesize
        .or(f.filesize_approx)
        .filter(|&n| n > 0.0)
        .map(|n| n as u64)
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
        .filter_map(|f| size_of(f).map(|s| (s, f.audio)))
        .max_by_key(|&(s, _)| s)?;
    Some(size + if muxed { 0 } else { audio_size.unwrap_or(0) })
}

fn recipe(format: String) -> Recipe {
    Recipe::Ytdlp(YtdlpRecipe { format })
}

/// Reduce a `-J` document to what the source holds; pure. `None` = a live
/// stream, now or announced. Size estimates mirror the format selectors: a
/// file = best video at its height + best audio, analysis = best video-only
/// rendition at or under `analysis_max_height`, plus audio.
pub fn site_info(doc: &YtdlpJson, analysis_max_height: u32) -> Option<SourceInfo> {
    let live_status = doc.live_status.as_deref();
    if doc.is_live == Some(true) || matches!(live_status, Some("is_live" | "is_upcoming")) {
        return None;
    }
    let formats = doc.formats.as_deref().unwrap_or_default();
    let video: Vec<&YtdlpFormat> = formats.iter().filter(|f| f.video).collect();
    let audio_size = max_size(formats.iter().filter(|f| f.audio && !f.video));

    // One file per distinct height, best first. Renditions that report no
    // height cannot be told apart, so they count only when no other exists.
    let mut heights: Vec<Option<u32>> = video.iter().map(|f| f.height).collect();
    heights.sort_unstable_by_key(|&h| std::cmp::Reverse(h));
    heights.dedup();
    if heights.len() > 1 {
        heights.retain(Option::is_some);
    }
    let files = heights
        .into_iter()
        .map(|height| Rendition {
            height,
            bytes: estimate(
                video.iter().copied().filter(|f| f.height == height),
                audio_size,
            ),
            recipe: recipe(match height {
                Some(h) => format!("bv*[height<={h}]+ba/b[height<={h}]/bv*[height<={h}]"),
                None => "bv*+ba/b".to_string(),
            }),
        })
        .collect();

    // A rendition that reports no height cannot be excluded by the height
    // cap; the analysis selector's final `/b` fallback would take it anyway.
    let under_cap = |f: &&YtdlpFormat| f.height.is_none_or(|h| h <= analysis_max_height);
    let video_only: Vec<&YtdlpFormat> = video
        .iter()
        .copied()
        .filter(|f| under_cap(f) && !f.audio)
        .collect();
    let pool: Vec<&YtdlpFormat> = if video_only.is_empty() {
        video.iter().copied().filter(under_cap).collect()
    } else {
        video_only
    };
    // The selector takes the highest rendition under the cap first, so the
    // estimate reads the same slice; all-unknown heights leave the whole
    // pool in play.
    let best_height = pool.iter().filter_map(|f| f.height).max();
    let analysis_bytes = estimate(
        pool.iter()
            .copied()
            .filter(|f| best_height.is_none() || f.height == best_height),
        audio_size,
    );

    let h = analysis_max_height;
    let title = doc.title.as_deref().or(doc.id.as_deref());
    let title = title.unwrap_or("untitled").to_string();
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
    Some(SourceInfo {
        headline: format!("\"{title}\" — {duration}, {subtitles}"),
        title: Some(title),
        analysis: Rendition {
            height: best_height,
            bytes: analysis_bytes,
            recipe: recipe(format!(
                "bv[height<={h}]+ba/bv*[height<={h}]+ba/b[height<={h}]/b"
            )),
        },
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(doc: &YtdlpJson) -> SourceInfo {
        site_info(doc, 480).expect("not live")
    }

    fn heights(info: &SourceInfo) -> Vec<Option<u32>> {
        info.files.iter().map(|f| f.height).collect()
    }

    fn fmt(height: Option<u32>, vcodec: &str, acodec: &str, size: Option<f64>) -> YtdlpFormat {
        YtdlpFormat {
            height,
            video: vcodec != "none",
            audio: acodec != "none",
            filesize: size,
            filesize_approx: None,
        }
    }

    #[test]
    fn only_the_codec_none_means_no_stream() {
        let f: YtdlpFormat =
            serde_json::from_str(r#"{"vcodec":"none","acodec":"opus"}"#).expect("valid json");
        assert!(!f.video && f.audio);
        // What the generic extractor reports for a page's bare media link.
        let doc = serde_json::from_str(r#"{"formats":[{"vcodec":null,"ext":"mp4"}]}"#);
        assert_eq!(heights(&info(&doc.expect("valid json"))), [None]);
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
        assert_eq!(only.files[0].recipe, recipe("bv*+ba/b".to_string()));

        let sized = fmt(Some(720), "avc1", "none", Some(50.0));
        doc.formats = Some(vec![bare(), sized]);
        assert_eq!(heights(&info(&doc)), [Some(720)]);
    }

    #[test]
    fn a_live_stream_is_no_source() {
        for json in [
            r#"{"is_live":true}"#,
            r#"{"live_status":"is_live"}"#,
            r#"{"live_status":"is_upcoming"}"#,
        ] {
            let doc = serde_json::from_str(json).expect("valid json");
            assert!(site_info(&doc, 480).is_none(), "{json}");
        }
        let doc = serde_json::from_str(r#"{"is_live":false,"live_status":"was_live"}"#);
        assert!(site_info(&doc.expect("valid json"), 480).is_some());
    }

    #[test]
    fn analysis_pool_admits_heightless_renditions() {
        // A height cap cannot exclude a rendition that reports no height;
        // the selector's `/b` fallback would fetch it, so the estimate
        // must count it too.
        let doc = YtdlpJson {
            formats: Some(vec![
                fmt(None, "avc1", "none", Some(40.0)),
                fmt(None, "none", "opus", Some(5.0)),
            ]),
            ..Default::default()
        };
        let info = info(&doc);
        assert_eq!(info.analysis.bytes, Some(45));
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
    fn analysis_estimate_prefers_video_only_under_cap_plus_audio() {
        let doc = YtdlpJson {
            formats: Some(vec![
                fmt(Some(480), "avc1", "none", Some(30.0)),
                fmt(Some(360), "avc1", "none", Some(20.0)),
                fmt(Some(480), "avc1", "mp4a", Some(60.0)),
                fmt(None, "none", "opus", Some(5.0)),
            ]),
            ..Default::default()
        };
        let info = info(&doc);
        assert_eq!(info.analysis.bytes, Some(35));
    }

    #[test]
    fn falls_back_to_muxed_when_no_video_only() {
        let doc = YtdlpJson {
            formats: Some(vec![fmt(Some(480), "avc1", "mp4a", Some(60.0))]),
            ..Default::default()
        };
        let info = info(&doc);
        assert_eq!(info.analysis.bytes, Some(60));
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
    fn describes_the_video_and_caps_the_analysis_copy() {
        let doc: YtdlpJson = serde_json::from_str(
            r#"{"title":"Talk","duration":90,"subtitles":{"en":[]},
                "formats":[{"height":1080,"vcodec":"avc1","acodec":"none"}]}"#,
        )
        .expect("valid json");
        let info = info(&doc);
        assert_eq!(info.headline, "\"Talk\" — 01:30, subtitles: en");
        assert_eq!(
            info.analysis.recipe,
            recipe("bv[height<=480]+ba/bv*[height<=480]+ba/b[height<=480]/b".to_string())
        );
        assert_eq!(
            info.files[0].recipe,
            recipe("bv*[height<=1080]+ba/b[height<=1080]/bv*[height<=1080]".to_string())
        );
    }
}
