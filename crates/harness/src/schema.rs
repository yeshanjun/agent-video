// SPDX-License-Identifier: Apache-2.0
//! Single source of truth for the `video` tool.
//!
//! Defines the argument types, the input schema handed to MCP `tools/list`,
//! and the result family serialized back to the model.

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::raw::{RawInvocation, parse_raw};
use super::time::{ArgError, check_window};

/// Which view of the source a call asks for. The discriminant of the
/// argument sum type: `from`/`until` window every view, `look`/`strategy`
/// belong to [`Want::Grids`] alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Want {
    /// Frame grids over the window.
    #[default]
    Grids,
    /// The spoken text over the window, as `MM:SS text` cue lines.
    Transcript,
    /// The original sound over the window, as an audio block.
    Audio,
    /// Metadata and follow-up calls; decodes nothing, and downloads nothing.
    Plan,
    /// The video file itself, saved for the user.
    File,
}

impl Want {
    /// Variant count, witnessed by an exhaustive match; same drift guard as
    /// [`Look::COUNT`].
    const COUNT: usize = match Want::Grids {
        Want::Grids | Want::Transcript | Want::Audio | Want::Plan | Want::File => 5,
    };

    /// Every view, in the order the schema advertises them.
    pub const ALL: [Want; Self::COUNT] = [
        Want::Grids,
        Want::Transcript,
        Want::Audio,
        Want::Plan,
        Want::File,
    ];
}

/// Which rendition a file for the user takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Quality {
    Best,
    /// The best one at or under this height.
    AtMost(NonZeroU32),
}

impl Quality {
    fn parse(text: &str) -> Result<Quality, ArgError> {
        if text == "best" {
            return Ok(Quality::Best);
        }
        match text.strip_suffix('p').unwrap_or(text).parse() {
            Ok(height) => Ok(Quality::AtMost(height)),
            Err(_) => Err(ArgError(format!(
                "quality must be \"best\" or the largest height to accept, such as \"720p\" \
                 \u{2014} got \"{text}\""
            ))),
        }
    }
}

/// Intent-level presets; mapped to core parameters in `look.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(
    feature = "clap",
    derive(clap::ValueEnum),
    value(rename_all = "snake_case")
)]
pub enum Look {
    Overview,
    Detailed,
    ReadText,
    TrackMotion,
}

impl Look {
    /// Variant count, witnessed by an exhaustive match: a new look fails to
    /// compile here until it is counted, and [`Look::ALL`]'s array type then
    /// refuses to build until the variant joins it — the advertised schema
    /// cannot silently fork from the accepted values.
    const COUNT: usize = match Look::Overview {
        Look::Overview | Look::Detailed | Look::ReadText | Look::TrackMotion => 4,
    };

    /// Every look, in the order the schema advertises them.
    pub const ALL: [Look; Self::COUNT] = [
        Look::Overview,
        Look::Detailed,
        Look::ReadText,
        Look::TrackMotion,
    ];
}

/// The serde wire names of `all`, read back through serialization: the
/// `rename_all` attribute stays the single truth for what is advertised
/// (`tools/list`), what is accepted (deserialization), and what error
/// messages list.
pub fn wire_names<T: Serialize>(all: &[T]) -> Vec<String> {
    all.iter()
        .map(|v| {
            serde_json::to_value(v)
                .expect("wire enums serialize")
                .as_str()
                .expect("wire enums serialize to strings")
                .to_string()
        })
        .collect()
}

/// Temporal sampling choice: which moments become frames. Orthogonal to
/// [`Look`], which controls frame size/density within the chosen moments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(
    feature = "clap",
    derive(clap::ValueEnum),
    value(rename_all = "snake_case")
)]
pub enum Strategy {
    /// Keyframes plus fill in sparse stretches; the default.
    #[cfg_attr(feature = "clap", value(help = None))]
    Adaptive,
    /// Only I-frames: cheapest scan, blind inside static shots.
    #[cfg_attr(feature = "clap", value(help = None))]
    Keyframes,
    /// Evenly spaced in time; for content where keyframes mislead.
    #[cfg_attr(feature = "clap", value(help = None))]
    Uniform,
}

impl Strategy {
    /// Variant count, witnessed by an exhaustive match — see [`Look::COUNT`].
    const COUNT: usize = match Strategy::Adaptive {
        Strategy::Adaptive | Strategy::Keyframes | Strategy::Uniform => 3,
    };

    /// Every strategy, in the order the schema advertises them.
    pub const ALL: [Strategy; Self::COUNT] =
        [Strategy::Adaptive, Strategy::Keyframes, Strategy::Uniform];
}

impl Strategy {
    /// The core `--strategy` value, or `None` for the lenient default.
    ///
    /// `Adaptive` deliberately maps to no flag: core honors an explicit
    /// `--strategy` strictly (too few keyframes becomes an error), while an
    /// omitted one degrades gracefully. A model saying "adaptive" means "the
    /// default is fine", not "fail rather than degrade" — strictness belongs
    /// to `raw`. `Uniform` is the model-facing name for core's `fixed-fps`:
    /// the fps knob itself is not exposed here.
    pub fn core_flag(self) -> Option<&'static str> {
        match self {
            Strategy::Adaptive => None,
            Strategy::Keyframes => Some("keyframes"),
            Strategy::Uniform => Some("fixed-fps"),
        }
    }
}

/// A timestamp argument as the model sends it: seconds or `"MM:SS"` text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TimeValue {
    Number(f64),
    Text(String),
}

/// Arguments for the `video` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoArgs {
    /// Local file path or URL.
    pub source: String,
    /// Window start, negative = from the end; omit = start of video. For a
    /// live stream 0 is now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<TimeValue>,
    /// Window end; omit = end of video.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<TimeValue>,
    /// How to look at the window; omit = balanced default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<Look>,
    /// Which moments to sample; omit = lenient adaptive default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy: Option<Strategy>,
    /// Which view to return; omit = grids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub want: Option<Want>,
    /// Which rendition `want: "file"` takes; omit = best.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    /// Download past `download.max_bytes`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_large: bool,
    /// Expert escape hatch: verbatim core CLI arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
}

impl VideoArgs {
    /// A bare invocation carrying only the source.
    pub fn bare(source: &str) -> Self {
        VideoArgs {
            source: source.to_string(),
            from: None,
            until: None,
            look: None,
            strategy: None,
            want: None,
            quality: None,
            allow_large: false,
            raw: None,
        }
    }

    /// Refine the loose wire struct into its one valid reading. Everything that
    /// can be refused without the video is refused here, before a download. The
    /// error message goes to the model verbatim.
    pub fn intent(&self) -> Result<Intent<'_>, ArgError> {
        let window = WindowSpec {
            from: self.from.as_ref(),
            until: self.until.as_ref(),
        };
        let shaped = self.look.is_some() || self.strategy.is_some();
        if let Some(raw) = &self.raw {
            if self.want.is_some() || self.quality.is_some() || shaped || !window.is_bare() {
                return Err(ArgError(RAW_EXCLUSIVE.to_string()));
            }
            return parse_raw(raw).map(Intent::Raw);
        }
        // The real end is not known yet; every other fault of a window is.
        check_window(window.from, window.until)?;
        Ok(match self.want.unwrap_or_default() {
            Want::File => {
                if shaped {
                    return Err(ArgError(
                        "want: \"file\" saves the video as it is, so it takes no look or strategy; \
                         leave them out"
                            .to_string(),
                    ));
                }
                let quality = Quality::parse(self.quality.as_deref().unwrap_or("best"))?;
                Intent::File { quality, window }
            }
            _ if self.quality.is_some() => {
                return Err(ArgError(
                    "quality belongs to want: \"file\"; a view always reads the analysis copy"
                        .to_string(),
                ));
            }
            Want::Transcript => Intent::Transcript(window),
            Want::Audio => Intent::Audio(window),
            Want::Plan => Intent::Plan,
            Want::Grids => Intent::Grid(GridSpec {
                window,
                look: self.look,
                strategy: self.strategy,
            }),
        })
    }
}

/// Rejection for `raw` combined with an argument that picks a view.
pub const RAW_EXCLUSIVE: &str = "raw is mutually exclusive with want/from/until/look/strategy/quality: \
                                 raw callers own core's arguments entirely";

/// Rejection for a window on the file of a recording.
pub const FILE_IS_WHOLE: &str = "want: \"file\" saves the whole video, so it takes no from, until, \
                                 look or strategy; leave them out";

/// The one valid reading of a `video` call, refined from [`VideoArgs`] by
/// [`VideoArgs::intent`] — a combination that mixes views is not
/// constructible here.
#[derive(Debug, Clone, PartialEq)]
pub enum Intent<'a> {
    /// Frame grids over the window.
    Grid(GridSpec<'a>),
    /// The spoken text over the window.
    Transcript(WindowSpec<'a>),
    /// The original sound over the window.
    Audio(WindowSpec<'a>),
    /// Metadata only; decodes nothing.
    Plan,
    /// The video file, for the user. Only a live stream takes a window, and
    /// only the probe knows what is live.
    File {
        quality: Quality,
        window: WindowSpec<'a>,
    },
    /// Verbatim core CLI passthrough.
    Raw(RawInvocation),
}

/// The window every view shares; absent bounds mean the whole source.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WindowSpec<'a> {
    pub from: Option<&'a TimeValue>,
    pub until: Option<&'a TimeValue>,
}

impl WindowSpec<'_> {
    /// Whether the window is the whole source.
    pub fn is_bare(&self) -> bool {
        self.from.is_none() && self.until.is_none()
    }
}

/// The grid view's arguments; all optional.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GridSpec<'a> {
    pub window: WindowSpec<'a>,
    pub look: Option<Look>,
    pub strategy: Option<Strategy>,
}

/// Single-line tool description shown in the tool list.
pub const VIDEO_TOOL_DESCRIPTION: &str = "Watch a video or a live stream (local path or URL): `want` picks the view \u{2014} grids of timestamped frames (default), the spoken transcript, the original sound, or metadata alone. `from`/`until` window any of them. A URL is fetched on the first call as a low-resolution analysis copy; a live URL captures a new part on every call, by default the last 30 seconds. `want: \"file\"` saves the video for the user instead.";

/// JSON Schema for MCP `tools/list`, kept in sync with [`VideoArgs`].
pub fn video_input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": "Local video file path or URL. A live URL always captures anew; to look at the same part again, pass the snapshot path from the answer."
            },
            "from": {
                "anyOf": [{ "type": "string" }, { "type": "number" }],
                "description": "Window start: seconds (83) or timestamp (\"1:23\", \"1:02:03\"). A negative time counts from the end: \"-5:00\" is the last 5 minutes. Omit to start from the beginning. Live stream: 0 is now, negative is the past that the stream still keeps; without from and until, the last 30 seconds."
            },
            "until": {
                "anyOf": [{ "type": "string" }, { "type": "number" }],
                "description": "Window end, same formats as `from`. Omit to go to the end of the video. Live stream: `from: 0, until: 60` records the next minute."
            },
            "look": {
                "type": "string",
                "enum": Look::ALL,
                "description": "How to look: overview (fast triage), detailed (denser sampling), read_text (few large frames to read on-screen text/UI), track_motion (dense small frames for fast action). Every look drops frames that look alike, so a small change of text can be missing. Subtitles ride along regardless. Omit for a balanced default."
            },
            "strategy": {
                "type": "string",
                "enum": Strategy::ALL,
                "description": "Which moments become frames: adaptive (default: keyframes plus fill in sparse stretches, right for most footage), keyframes (cheapest scan, frames land on cuts — triage for edited footage, blind to changes inside static shots), uniform (evenly spaced samples — use when keyframes mislead: screen recordings, slides, long static takes). Orthogonal to look."
            },
            "want": {
                "type": "string",
                "enum": Want::ALL,
                "description": "Which view to return over the window: grids (default \u{2014} frame grids you read directly), transcript (the spoken text as \"MM:SS text\" lines; whisper runs once and the result then rides along with every grid), audio (the original sound itself on the grids' clock, for what a transcript drops: tone, music, effects, who is speaking; AAC; a window too long for one response answers with its beginning and the `from` for the rest), plan (metadata and follow-up calls, decoding nothing; for a URL, the qualities a file can have with their sizes, downloading nothing), file (save the video file for the user and return its path; URL only; the whole video, or of a live stream the part that from/until name; never hand the user the analysis copy). For a long video, transcript first is the cheapest way to find what is worth looking at."
            },
            "quality": {
                "type": "string",
                "description": "For `want: \"file\"`: \"best\" (default), or the largest height to accept, such as \"720p\"."
            },
            "allow_large": {
                "type": "boolean",
                "description": "Download a file past the size limit. Set it only after an answer named the size. Not for a live stream."
            },
            "raw": {
                "type": "string",
                "description": "Expert escape hatch: verbatim agent-video core CLI arguments starting with the subcommand, e.g. \"process --strategy keyframes --base-fps 0.2\". Mutually exclusive with every other argument except `allow_large`. Input/output plumbing is injected by the server."
            }
        },
        "required": ["source"],
        "additionalProperties": false
    })
}

// ── result family ──

/// Probe summary shown to the model in a `plan` response. Field names are the
/// wire contract (`sizeBytes` stays camelCase for TS-harness compatibility).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeSummary {
    /// Seconds, centisecond precision — probes round before emitting so
    /// f32-widening noise never reaches the model.
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    /// `None` = unknown (URL probes without Content-Length, stat failures);
    /// absent on the wire, never a fake `0`.
    #[serde(rename = "sizeBytes", default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Short container label (`mp4`, `mkv`), never libav's demuxer alias
    /// list; see `crate::probe::container_label`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    /// Human-readable descriptions, e.g. `embedded #0 (eng, subrip)`.
    pub subtitles: Vec<String>,
}

/// Argument object the model can copy verbatim, with a rationale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendedCall {
    pub call: VideoArgs,
    pub note: String,
}

/// What the model learns before anything is decoded, and the calls worth
/// making next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Absent for a URL: only a downloaded file is probed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeSummary>,
    pub guidance: String,
    pub recommended_calls: Vec<RecommendedCall>,
}

/// JSON-body responses of the `video` tool (grids are rendered separately).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum VideoBody {
    Plan(Plan),
    /// The product of `want: "transcript"`: the lines of the window, as
    /// `MM:SS text`. All of it is cached and rides along with every grid
    /// afterwards, sliced per grid. A video without speech gives no lines, and
    /// the guidance says so.
    Transcript {
        transcript: String,
        guidance: String,
        recommended_calls: Vec<RecommendedCall>,
    },
    /// The product of `want: "file"`: a video file that belongs to the user.
    Saved {
        path: String,
        probe: ProbeSummary,
        /// When the first and the last picture of a live stream were sent:
        /// RFC 3339, UTC, whole seconds.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        started_at: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ended_at: Option<String>,
        guidance: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        warning: Option<String>,
    },
    /// A download or a capture continues in the background.
    Pending {
        message: String,
        /// The call that gets this capture, to copy verbatim; absent for a
        /// download, where the same call repeated gets it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call: Option<VideoArgs>,
    },
    /// The call failed; `error` is the prose, `kind` the machine-readable
    /// class (`bad_input`: fix the arguments; `environment`: this
    /// installation lacks something — tell the user; `transient`: retrying
    /// may succeed; `internal`: an agent-video bug).
    Failed {
        error: String,
        kind: crate::fault::FaultKind,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_minimal_args() {
        let args: VideoArgs = serde_json::from_str(r#"{"source":"/v.mp4"}"#).expect("valid");
        assert_eq!(args.source, "/v.mp4");
        assert!(
            matches!(args.intent(), Ok(Intent::Grid(g)) if g == GridSpec::default()),
            "a bare source refines to a bare grid"
        );
    }

    #[test]
    fn accepts_number_and_text_timestamps() {
        let args: VideoArgs =
            serde_json::from_str(r#"{"source":"v","from":83,"until":"1:23"}"#).expect("valid");
        assert_eq!(args.from, Some(TimeValue::Number(83.0)));
        assert_eq!(args.until, Some(TimeValue::Text("1:23".into())));
    }

    #[test]
    fn rejects_unknown_look() {
        assert!(serde_json::from_str::<VideoArgs>(r#"{"source":"v","look":"zoom"}"#).is_err());
    }

    #[test]
    fn rejects_unknown_strategy() {
        assert!(
            serde_json::from_str::<VideoArgs>(r#"{"source":"v","strategy":"fixed-fps"}"#).is_err(),
            "core spelling is not the wire spelling"
        );
    }

    fn expect_rejection(args: &VideoArgs, message: &str) {
        assert_eq!(args.intent(), Err(ArgError(message.to_string())));
    }

    #[test]
    fn rejects_raw_combined_with_grid_intent() {
        let args = VideoArgs {
            raw: Some("process".into()),
            strategy: Some(Strategy::Uniform),
            ..VideoArgs::bare("v")
        };
        expect_rejection(&args, RAW_EXCLUSIVE);
    }

    #[test]
    fn want_picks_the_view() {
        let args = |want| VideoArgs {
            want: Some(want),
            ..VideoArgs::bare("v")
        };
        assert_eq!(args(Want::Plan).intent(), Ok(Intent::Plan));
        assert!(matches!(
            args(Want::Transcript).intent(),
            Ok(Intent::Transcript(_))
        ));
        assert!(matches!(args(Want::Audio).intent(), Ok(Intent::Audio(_))));
        assert!(matches!(args(Want::Grids).intent(), Ok(Intent::Grid(_))));
    }

    #[test]
    fn a_file_takes_a_quality_and_nothing_else() {
        let file = |quality: Option<&str>| VideoArgs {
            want: Some(Want::File),
            quality: quality.map(String::from),
            ..VideoArgs::bare("v")
        };
        let at_most = |h| Quality::AtMost(NonZeroU32::new(h).expect("non-zero"));
        for (text, quality) in [
            (None, Quality::Best),
            (Some("best"), Quality::Best),
            (Some("720p"), at_most(720)),
            (Some("720"), at_most(720)),
        ] {
            let window = WindowSpec::default();
            let intent = Intent::File { quality, window };
            assert_eq!(file(text).intent(), Ok(intent), "{text:?}");
        }
        for junk in ["", "0p", "hd", "720pp"] {
            assert!(file(Some(junk)).intent().is_err(), "{junk:?}");
        }
        let shaped = VideoArgs {
            look: Some(Look::Overview),
            ..file(None)
        };
        assert!(shaped.intent().is_err(), "nothing is rendered");
        let view = VideoArgs {
            want: Some(Want::Grids),
            ..file(Some("720p"))
        };
        assert!(view.intent().is_err(), "a view has no quality");
    }

    #[test]
    fn transcript_carries_the_window() {
        let args = VideoArgs {
            want: Some(Want::Transcript),
            from: Some(TimeValue::Text("1:00".into())),
            until: Some(TimeValue::Number(120.0)),
            ..VideoArgs::bare("v")
        };
        let Ok(Intent::Transcript(window)) = args.intent() else {
            panic!("expected a transcript view, got {:?}", args.intent());
        };
        assert_eq!(window.from, Some(&TimeValue::Text("1:00".into())));
        assert_eq!(window.until, Some(&TimeValue::Number(120.0)));
    }

    #[test]
    fn raw_refines_to_a_passthrough() {
        let raw = VideoArgs {
            raw: Some("extract --range 1-2".into()),
            ..VideoArgs::bare("v")
        };
        assert!(matches!(raw.intent(), Ok(Intent::Raw(_))));
    }

    #[test]
    fn adaptive_maps_to_no_flag() {
        assert_eq!(Strategy::Adaptive.core_flag(), None, "lenient default");
        assert_eq!(Strategy::Keyframes.core_flag(), Some("keyframes"));
        assert_eq!(Strategy::Uniform.core_flag(), Some("fixed-fps"));
    }

    #[test]
    fn serializes_status_tags_snake_case() {
        let body = VideoBody::Pending {
            message: "downloading".into(),
            call: None,
        };
        let v = serde_json::to_value(&body).expect("serializable");
        assert_eq!(v["status"], "pending");
    }

    #[test]
    fn probe_summary_keeps_ts_wire_names() {
        let p = ProbeSummary {
            duration: 1.0,
            width: 2,
            height: 3,
            size_bytes: Some(4),
            container: None,
            subtitles: vec![],
        };
        let v = serde_json::to_value(&p).expect("serializable");
        assert!(v.get("sizeBytes").is_some(), "camelCase on the wire");

        let unknown = ProbeSummary {
            size_bytes: None,
            ..p
        };
        let v = serde_json::to_value(&unknown).expect("serializable");
        assert!(
            v.get("sizeBytes").is_none(),
            "unknown size is absent, never a fake 0"
        );
    }

    /// Golden file: `surfaces/video.schema.json` feeds the surface generator
    /// (`scripts/gen-surfaces.ts`), which runs without a Rust toolchain. This
    /// test keeps the pinned copy in lockstep with the schema here; the
    /// failure names the two commands that regenerate everything.
    #[test]
    fn pinned_surface_schema_is_current() {
        const REGENERATE: &str = "regenerate with `UPDATE_SURFACES=1 cargo test -p agent-video-harness --lib \
             pinned_surface_schema_is_current`, then `bun run gen:surfaces`";
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../surfaces/video.schema.json");
        let expected = json!({
            "description": VIDEO_TOOL_DESCRIPTION,
            "inputSchema": video_input_schema(),
        });
        if std::env::var_os("UPDATE_SURFACES").is_some() {
            let doc = serde_json::to_string_pretty(&expected).expect("serializable");
            std::fs::write(&path, doc + "\n").expect("write surfaces/video.schema.json");
        }
        let pinned: Value = serde_json::from_str(
            &std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("cannot read {}: {e}; {REGENERATE}", path.display())),
        )
        .expect("pinned schema is valid JSON");
        assert_eq!(
            pinned, expected,
            "surfaces/video.schema.json is stale; {REGENERATE}"
        );
    }

    #[test]
    fn schema_lists_all_looks() {
        let schema = video_input_schema();
        assert_eq!(
            schema["properties"]["look"]["enum"],
            json!(["overview", "detailed", "read_text", "track_motion"])
        );
        assert_eq!(schema["required"], json!(["source"]));
    }

    #[test]
    fn schema_lists_all_strategies() {
        let schema = video_input_schema();
        assert_eq!(
            schema["properties"]["strategy"]["enum"],
            json!(["adaptive", "keyframes", "uniform"])
        );
    }
}
