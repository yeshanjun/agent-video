// SPDX-License-Identifier: Apache-2.0
//! Decision engine: pure `(arguments, facts, config) → action`.
//!
//! Chunk count picks extract vs process and widens what is past the ceiling;
//! a download is picked, and held against the size limit, from what its
//! source reports. Invalid input becomes a model-presentable error.

use super::config::Config;
use super::fault::Fault;
use super::fetch::live::LiveInfo;
use super::fetch::{Dest, DownloadPlan, Rendition, SizeLimit, SourceInfo};
use super::look::{LookKnobs, preset_for};
use super::raw::{RawInvocation, RawSubcommand, SanitizedFlags};
use super::schema::{
    GridSpec, Look, Plan, ProbeSummary, Quality, RecommendedCall, Strategy, VideoArgs, Want,
};
use super::time::{ArgError, Window, resolve_window};
use agent_video_core::pipeline::chunk_count;
use agent_video_core::types::{LayoutKind, format_ts};

/// Output sink for a core run.
#[derive(Debug, Clone, PartialEq)]
pub enum Sink {
    /// Base64 on stdout.
    Json,
    /// Files under a directory.
    Dir(std::path::PathBuf),
}

impl Sink {
    /// The core flags selecting this sink. `--json` and `-o` are the two
    /// spellings core accepts, and they are mutually exclusive there.
    fn render_into(&self, argv: &mut Vec<String>) {
        match self {
            Sink::Json => argv.push("--json".to_string()),
            Sink::Dir(dir) => {
                argv.extend(["-o".to_string(), dir.to_string_lossy().into_owned()]);
            }
        }
    }

    /// Recover the run's document from this sink.
    ///
    /// `--json` writes it to stdout; `-o` writes it beside the grids, so a
    /// caller cannot pair file output with a stdout read by mistake.
    pub fn document(&self, stdout: &str) -> Result<CoreDocument, std::io::Error> {
        let json = match self {
            Sink::Json => std::borrow::Cow::Borrowed(stdout),
            Sink::Dir(dir) => std::borrow::Cow::Owned(std::fs::read_to_string(
                dir.join(agent_video_core::wire::METADATA_FILENAME),
            )?),
        };
        serde_json::from_str(&json).map_err(std::io::Error::other)
    }
}

/// The document core emits about one run; one definition for both sides.
pub use agent_video_core::wire::Metadata as CoreDocument;

/// A fully-decided core run; the server injects source and I/O flags.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreInvocation {
    /// The subcommand and its typed strategy surface.
    pub args: CoreArgs,
    /// Explicit subtitle choice; `None` lets the server attach a cached
    /// whisper transcript.
    pub subtitle: Option<std::path::PathBuf>,
}

impl CoreInvocation {
    /// The complete child argv: subcommand, input, window clamp, subtitle,
    /// typed strategy tail, and sink. The single render site — server
    /// plumbing joins the vector here and nowhere else, and no
    /// [`CoreArgs`] field can carry it, so an invocation smuggling the
    /// input path or an output flag is unrepresentable rather than
    /// reviewed.
    pub fn argv(
        &self,
        media: &std::path::Path,
        subtitle: Option<&std::path::Path>,
        sink: &Sink,
    ) -> Vec<String> {
        let mut argv = vec![
            self.args.subcommand().as_str().to_string(),
            media.to_string_lossy().into_owned(),
        ];
        if let Some(window) = self.args.window() {
            argv.extend([
                "--from".to_string(),
                window.start().to_string(),
                "--until".to_string(),
                window.end().to_string(),
            ]);
        }
        if let Some(subtitle) = subtitle {
            argv.extend([
                "--subtitle".to_string(),
                subtitle.to_string_lossy().into_owned(),
            ]);
        }
        self.args.render_tail(&mut argv);
        sink.render_into(&mut argv);
        argv
    }
}

/// The strategy surface of one core run: every argument the harness sends
/// beyond source and I/O plumbing, held typed until spawn. Each variant
/// carries only the knobs its subcommand's clap accepts — an `extract`
/// with a strategy flag, which core would reject, cannot be built.
#[derive(Debug, Clone, PartialEq)]
pub enum CoreArgs {
    /// `process`: chunked pass over the (optionally windowed) video.
    Process {
        look: LookKnobs,
        /// Rendered via [`Strategy::core_flag`]; `Adaptive` (like `None`)
        /// renders no flag, keeping core's lenient default.
        strategy: Option<Strategy>,
        /// Widened chunk length in whole seconds (>= 1) once the cadence's
        /// chunk count exceeds the ceiling; `None` keeps the look's cadence.
        chunk_seconds: Option<u32>,
        /// Attention window (core clamp); `None` = whole video. A
        /// [`Window`] is a valid sub-range of the video by construction,
        /// so an inverted or NaN window cannot ride here.
        window: Option<Window>,
    },
    /// `extract`: one dense grid over an integral second range.
    Extract {
        look: LookKnobs,
        range: ExtractRange,
    },
    /// The `raw` escape hatch: user-authored tokens, proven plumbing-free
    /// at the parse boundary ([`SanitizedFlags`]).
    Raw {
        subcommand: RawSubcommand,
        flags: SanitizedFlags,
    },
}

impl CoreArgs {
    /// The core subcommand this run spawns.
    pub fn subcommand(&self) -> RawSubcommand {
        match self {
            CoreArgs::Process { .. } => RawSubcommand::Process,
            CoreArgs::Extract { .. } => RawSubcommand::Extract,
            CoreArgs::Raw { subcommand, .. } => *subcommand,
        }
    }

    /// The window clamp, if this run has one. Raw runs spell any window
    /// inside their own flags; extract encodes its range instead.
    fn window(&self) -> Option<Window> {
        match self {
            CoreArgs::Process { window, .. } => *window,
            CoreArgs::Extract { .. } | CoreArgs::Raw { .. } => None,
        }
    }

    /// Render the strategy tail — everything after the server-owned
    /// plumbing, before `--json`.
    fn render_tail(&self, argv: &mut Vec<String>) {
        match self {
            CoreArgs::Process {
                look,
                strategy,
                chunk_seconds,
                ..
            } => {
                look.render_into(argv);
                if let Some(flag) = strategy.and_then(Strategy::core_flag) {
                    argv.extend(["--strategy".to_string(), flag.to_string()]);
                }
                if let Some(secs) = chunk_seconds {
                    argv.extend(["--chunk-seconds".to_string(), secs.to_string()]);
                }
            }
            CoreArgs::Extract { look, range } => {
                look.render_into(argv);
                argv.extend(["--range".to_string(), range.to_string()]);
            }
            CoreArgs::Raw { flags, .. } => argv.extend(flags.as_slice().iter().cloned()),
        }
    }
}

/// Integral-second extract range; `start < end` by construction — the only
/// door is a [`Window`], whose span is positive, and flooring the start
/// while ceiling the end can only widen it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractRange {
    start: u64,
    end: u64,
}

impl From<Window> for ExtractRange {
    fn from(window: Window) -> Self {
        Self {
            start: window.start().floor() as u64,
            end: window.end().ceil() as u64,
        }
    }
}

impl std::fmt::Display for ExtractRange {
    /// Core's `--range` spelling, accepted by its `parse_range`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{}", self.start, self.end)
    }
}

/// A core run, and what its answer has to say about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    pub invocation: CoreInvocation,
    /// The window the grids cover; `None` for a raw `extract`, whose range
    /// stays in its own flags.
    pub window: Option<Window>,
    pub notices: Vec<String>,
}

/// Decide the core run of a grid view.
pub fn decide(grid: &GridSpec<'_>, probe: &ProbeSummary, cfg: &Config) -> Result<Run, ArgError> {
    let (window, mut notices) =
        resolve_window(grid.window.from, grid.window.until, probe.duration)?;
    let look = preset_for(grid.look);

    // An explicit strategy is a temporal-selection request extract's dense
    // range sampling would ignore, so it stays on the process path.
    if window.span() <= look.chunk_seconds() && grid.strategy.is_none() {
        return Ok(Run {
            invocation: CoreInvocation {
                args: CoreArgs::Extract {
                    look,
                    range: window.into(),
                },
                subtitle: None,
            },
            window: Some(window),
            notices,
        });
    }

    let max = cfg.budget.max.get();
    let chunks = chunks_in(window, look.chunk_seconds());
    let widened = (chunks > max).then(|| fitting_chunk_seconds(window, max));
    if let Some(seconds) = widened {
        notices.push(format!(
            "budget: the requested density would cut this window into {chunks} chunks, past \
             the {max}-grid ceiling; chunks are widened to ~{seconds}s each, so the frames \
             below are spread thinner in time. Zoom into a range with from/until for full \
             density."
        ));
    }
    Ok(Run {
        invocation: process_invocation(look, grid.strategy, widened, window),
        window: Some(window),
        notices,
    })
}

/// The most grids a process run over `window` can give, by core's own count:
/// sparse chunks merge forward there.
fn chunks_in(window: Window, chunk_seconds: f64) -> u32 {
    let (start, end) = (window.start() as f32, window.end() as f32);
    let chunks = chunk_count(start, end, chunk_seconds as f32);
    u32::try_from(chunks).unwrap_or(u32::MAX)
}

/// The shortest chunk length in whole seconds that keeps a run over `window`
/// inside `max` grids. A window that starts inside a chunk can need more than
/// its span divided by `max`.
fn fitting_chunk_seconds(window: Window, max: u32) -> u32 {
    let least = (window.span() / f64::from(max)).ceil() as u32;
    (least.max(1)..)
        .find(|&seconds| chunks_in(window, f64::from(seconds)) <= max)
        .expect("a chunk as long as the video holds any window")
}

/// Hold a raw run against the chunk ceiling. Its own flags decide its shape,
/// so one past the ceiling is refused instead of widened.
pub fn decide_raw(raw: RawInvocation, probe: &ProbeSummary, cfg: &Config) -> Result<Run, ArgError> {
    let window = match raw.subcommand {
        RawSubcommand::Process => {
            Some(resolve_window(raw.from.as_ref(), raw.until.as_ref(), probe.duration)?.0)
        }
        RawSubcommand::Extract => None,
    };
    if let Some(window) = window {
        let chunks = chunks_in(window, raw.chunk_seconds);
        let max = cfg.budget.max.get();
        if chunks > max {
            return Err(ArgError(format!(
                "this raw run cuts {} into {chunks} chunks, past the ceiling of {max}. Narrow it \
                 with --from/--until, or pass --chunk-seconds {}",
                format_ts(window.span() as f32),
                fitting_chunk_seconds(window, max)
            )));
        }
    }
    Ok(Run {
        invocation: CoreInvocation {
            args: CoreArgs::Raw {
                subcommand: raw.subcommand,
                flags: raw.flags,
            },
            subtitle: raw.subtitle,
        },
        window,
        notices: Vec::new(),
    })
}

/// An end without a frame up to this long, in seconds, is the spacing of the
/// samples: adaptive sampling leaves as much between two keyframes.
const QUIET_SECONDS: f64 = 5.0;

/// How much of the end [`quiet_end`] has the caller look at, in seconds. The
/// first frame of a window is always shown, so a short one shows the end.
const END_SECONDS: f64 = 2.0;

/// What to say when the last frame shown is far before the end of `window`:
/// a still end gives no frames, and the grids alone do not tell it from an end
/// that nobody looked at.
///
/// Far is more than a third of the window. A grid without room for every new
/// frame still takes one from each time slot, and the grid with the fewest
/// cells (large ones, wide picture) has three slots, so a video that keeps
/// changing always shows something later than that.
///
/// The note gives the rule that leaves frames out, not a finding about these:
/// a strategy can also have no sample there, or only black ones.
pub fn quiet_end(window: Window, meta: &CoreDocument) -> Option<String> {
    // A static entry covers its whole stretch with the first frame of it.
    let shown = meta.grids.iter().map(|grid| match grid.layout {
        LayoutKind::Static => grid.time_range.start(),
        _ => grid.time_range.end(),
    });
    let last = f64::from(shown.reduce(f32::max)?);
    let end = window.end();
    if end - last <= (window.span() / 3.0).max(QUIET_SECONDS) {
        return None;
    }
    let look = if window.reaches_end() {
        format!("from: -{END_SECONDS}")
    } else {
        let from = format_ts((end - END_SECONDS) as f32);
        format!("from: {from}, until: {}", format_ts(end as f32))
    };
    Some(format!(
        "the last frame shown is at {}, and this window goes on to {}. Frames that look like \
         earlier ones are left out, so a small change after it, such as new text, can be \
         missing. To check the end, call again with only {look}.",
        format_ts(last as f32),
        format_ts(end as f32)
    ))
}

/// Pick what to download for `dest`, or refuse with the choices there are.
pub fn plan_download(
    url: &str,
    dest: &Dest,
    allow_large: bool,
    info: SourceInfo,
    cfg: &Config,
) -> Result<DownloadPlan, Fault> {
    let mut smaller = String::new();
    let rendition = match dest {
        Dest::Cache => info.analysis,
        Dest::File { quality, .. } => {
            let at = pick_file(&info.files, *quality)?;
            smaller = lower_qualities(&info.files[at + 1..]);
            info.files[at].clone()
        }
    };
    let limit = (!allow_large).then_some(SizeLimit {
        max_bytes: cfg.download.max_bytes.get(),
        smaller,
    });
    if let (Some(limit), Some(bytes)) = (&limit, rendition.bytes) {
        limit.check(bytes, "estimated")?;
    }
    Ok(DownloadPlan {
        url: url.to_string(),
        recipe: rendition.recipe,
        title: info.title,
        note: info.note,
        limit,
    })
}

/// The first of `files`, best first, that `quality` allows, or a refusal with
/// the choices there are.
pub fn pick_file<R>(files: &[Rendition<R>], quality: Quality) -> Result<usize, Fault> {
    let fits = |r: &Rendition<R>| match quality {
        Quality::Best => true,
        Quality::AtMost(max) => r.height.is_some_and(|h| h <= max.get()),
    };
    files.iter().position(fits).ok_or_else(|| {
        let available = match files {
            [] => "no video formats".to_string(),
            files => list(files),
        };
        Fault::bad_input(format!(
            "no rendition fits this quality. The source has: {available}. Nothing was downloaded."
        ))
    })
}

/// The end of a refusal for the size: the renditions below the refused one.
pub fn lower_qualities<R>(files: &[Rendition<R>]) -> String {
    match files {
        [] => String::new(),
        files => format!(" A lower quality is smaller: {}.", list(files)),
    }
}

fn list<R>(files: &[Rendition<R>]) -> String {
    let each: Vec<String> = files
        .iter()
        .map(|r| format!("{} ({})", r.quality(), size_label(r.bytes)))
        .collect();
    each.join(", ")
}

/// The plan of a URL: what a view would fetch, and the files there are.
pub fn url_plan(source: &str, info: &SourceInfo, cfg: &Config) -> Plan {
    let max_bytes = cfg.download.max_bytes.get();
    let size = |bytes: Option<u64>| match bytes {
        Some(n) if n > max_bytes => {
            format!(
                "~{}, past the limit: needs allow_large: true",
                format_bytes(n)
            )
        }
        n => size_label(n),
    };
    let watch = RecommendedCall {
        call: VideoArgs::bare(source),
        note: format!(
            "watch it: fetches the analysis copy ({}{}) and answers with grids; add want, from, \
             until or look for another view",
            info.analysis
                .height
                .map_or_else(String::new, |h| format!("{h}p, ")),
            size(info.analysis.bytes)
        ),
    };
    let files = info.files.iter().map(|file| RecommendedCall {
        call: VideoArgs {
            want: Some(Want::File),
            quality: Some(file.quality()),
            ..VideoArgs::bare(source)
        },
        note: format!("save the file for the user ({})", size(file.bytes)),
    });
    Plan {
        probe: None,
        guidance: format!(
            "{}. Nothing was downloaded. Pick a call below (copy the args verbatim).",
            info.headline
        ),
        recommended_calls: std::iter::once(watch).chain(files).collect(),
    }
}

/// The plan of a live URL: how much of the past there is, and the qualities.
/// The renditions of `info` are sized for the default part.
pub fn live_plan(source: &str, info: &LiveInfo, kept: f64) -> Plan {
    let watch = RecommendedCall {
        call: VideoArgs::bare(source),
        note: format!(
            "watch the last 30 seconds ({}); add want, from, until or look for another part or \
             view",
            size_label(info.analysis.bytes)
        ),
    };
    let files = info.files.iter().map(|file| RecommendedCall {
        call: VideoArgs {
            want: Some(Want::File),
            quality: Some(file.quality()),
            ..VideoArgs::bare(source)
        },
        note: format!(
            "save the last 30 seconds for the user ({}), or the part that from and until name",
            size_label(file.bytes)
        ),
    });
    Plan {
        probe: None,
        guidance: format!(
            "\"{}\" is live now, and the stream keeps the last {} s of its past. Nothing was \
             captured. In from and until 0 is now and a negative time is the past: from: 0, \
             until: 60 records the next minute. One call captures at most 30 minutes, and each \
             call on the URL captures anew. Pick a call below (copy the args verbatim).",
            info.title,
            kept.floor()
        ),
        recommended_calls: std::iter::once(watch).chain(files).collect(),
    }
}

fn process_invocation(
    look: LookKnobs,
    strategy: Option<Strategy>,
    chunk_seconds: Option<u32>,
    window: Window,
) -> CoreInvocation {
    CoreInvocation {
        args: CoreArgs::Process {
            look,
            strategy,
            chunk_seconds,
            window: (!window.is_full()).then_some(window),
        },
        subtitle: None,
    }
}

/// The plan of a local file: probe summary plus verbatim next calls.
pub fn plan_response(source: &str, probe: &ProbeSummary, cfg: &Config) -> Plan {
    let max = cfg.budget.max.get();
    let chunks = (probe.duration / preset_for(Some(Look::Overview)).chunk_seconds()).ceil() as u32;

    let subs = if probe.subtitles.is_empty() {
        String::new()
    } else {
        format!(
            " Subtitles available ({}) — they ride along with every grid.",
            probe.subtitles.join("; ")
        )
    };

    let overview_note = if chunks > max {
        format!(
            "full pass; chunks widened to ~{}s so the run stays inside the {max}-grid ceiling",
            (probe.duration / f64::from(max)).ceil()
        )
    } else {
        "full pass over the whole video".to_string()
    };

    // `recommended_calls` is copied verbatim, so a windowing template has no
    // place in it: a fabricated range gets run and reported as if it meant
    // something. The schema teaches `from`/`until`.
    let recommended_calls = vec![RecommendedCall {
        call: VideoArgs {
            look: Some(Look::Overview),
            ..VideoArgs::bare(source)
        },
        note: overview_note,
    }];

    Plan {
        probe: Some(probe.clone()),
        guidance: format!(
            "{} video, {}x{}, {}.{subs} Pick a call below (copy the args verbatim), or answer \
             from metadata alone if that already satisfies the user.",
            format_ts(probe.duration as f32),
            probe.width,
            probe.height,
            size_label(probe.size_bytes)
        ),
        recommended_calls,
    }
}

/// [`format_bytes`] for a size that may be unknown.
pub fn size_label(n: Option<u64>) -> String {
    match n {
        Some(n) => format_bytes(n),
        None => "size unknown".to_string(),
    }
}

/// Human-readable byte sizes: `1.2 GiB`, `34 MiB`,
/// `12 KiB`.
pub fn format_bytes(n: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let n = n as f64;
    if n >= GIB {
        format!("{:.1} GiB", n / GIB)
    } else if n >= MIB {
        format!("{:.0} MiB", n / MIB)
    } else {
        format!("{} KiB", (n / KIB).ceil())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{default_config, test_dirs};
    use crate::fetch::{Recipe, ytdlp::YtdlpRecipe};
    use crate::schema::{Intent, TimeValue};
    use std::path::Path;

    fn cfg() -> Config {
        default_config(&test_dirs(Path::new("/home/u")))
    }

    fn probe(duration: f64) -> ProbeSummary {
        ProbeSummary {
            duration,
            width: 1920,
            height: 1080,
            size_bytes: Some(100 * 1024 * 1024),
            container: Some("mp4".to_string()),
            subtitles: vec![],
        }
    }

    fn run(duration: f64, args: VideoArgs) -> Result<Run, ArgError> {
        match args.intent()? {
            Intent::Grid(grid) => decide(&grid, &probe(duration), &cfg()),
            Intent::Raw(raw) => decide_raw(raw, &probe(duration), &cfg()),
            other => panic!("{other:?} runs no core"),
        }
    }

    fn invocation(duration: f64, args: VideoArgs) -> CoreInvocation {
        run(duration, args).expect("runs").invocation
    }

    fn raw(text: &str) -> VideoArgs {
        VideoArgs {
            raw: Some(text.to_string()),
            ..VideoArgs::bare("/v.mp4")
        }
    }

    #[test]
    fn bare_short_video_runs_immediately() {
        let invocation = invocation(90.0, VideoArgs::bare("/v.mp4"));
        let CoreArgs::Process { window, .. } = invocation.args else {
            panic!("expected a process run, got {:?}", invocation.args);
        };
        assert_eq!(window, None, "full window is implicit");
    }

    #[test]
    fn bare_long_video_runs_stretched_rather_than_answering_with_a_menu() {
        let Run {
            invocation,
            notices,
            ..
        } = run(3600.0, VideoArgs::bare("/v.mp4")).expect("runs");
        let CoreArgs::Process { chunk_seconds, .. } = invocation.args else {
            panic!("expected a process run, got {:?}", invocation.args);
        };
        assert_eq!(
            chunk_seconds,
            Some(450),
            "an hour stretched into the 8-grid ceiling"
        );
        assert!(notices.iter().any(|n| n.contains("budget")), "{notices:?}");
    }

    #[test]
    fn plan_recommends_only_calls_worth_copying_verbatim() {
        let plan = plan_response("/v.mp4", &probe(3600.0), &cfg());
        assert_eq!(plan.recommended_calls.len(), 1);
        let call = &plan.recommended_calls[0].call;
        assert_eq!(call.look, Some(Look::Overview));
        assert!(
            call.from.is_none() && call.until.is_none(),
            "no fabricated window rides a copy-verbatim channel"
        );
        assert!(
            plan.recommended_calls[0].note.contains("450s"),
            "the note names the widened chunk, not a grid count: {}",
            plan.recommended_calls[0].note
        );
    }

    #[test]
    fn sub_minute_window_extracts_single_grid() {
        let args = VideoArgs {
            from: Some(TimeValue::Text("1:00".into())),
            until: Some(TimeValue::Text("1:30".into())),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        let CoreArgs::Extract { range, .. } = invocation.args else {
            panic!("expected an extract run, got {:?}", invocation.args);
        };
        assert_eq!(range.to_string(), "60-90", "integral-second core range");
    }

    #[test]
    fn intent_within_budget_runs_with_window() {
        let args = VideoArgs {
            from: Some(TimeValue::Number(0.0)),
            until: Some(TimeValue::Number(300.0)),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        let CoreArgs::Process { window, .. } = invocation.args else {
            panic!("expected a process run, got {:?}", invocation.args);
        };
        let window = window.expect("explicit sub-range rides as a window");
        assert_eq!((window.start(), window.end()), (0.0, 300.0));
    }

    #[test]
    fn a_very_long_video_still_runs_inside_the_ceiling() {
        let invocation = invocation(48000.0, VideoArgs::bare("/v.mp4"));
        let CoreArgs::Process { chunk_seconds, .. } = invocation.args else {
            panic!("expected a process run, got {:?}", invocation.args);
        };
        assert_eq!(chunk_seconds, Some(6000), "8 chunks, however thin");
    }

    #[test]
    fn raw_extract_runs_unbudgeted() {
        run(48000.0, raw("extract --range 10-20")).expect("no ceiling applies");
    }

    #[test]
    fn a_dir_sink_spells_the_output_flag_and_never_json() {
        let invocation = invocation(90.0, VideoArgs::bare("/v.mp4"));
        let dir = std::path::PathBuf::from("/out");
        let argv = invocation.argv(Path::new("/v.mp4"), None, &Sink::Dir(dir));
        assert!(
            argv.windows(2)
                .any(|w| w == ["-o".to_string(), "/out".to_string()]),
            "{argv:?}"
        );
        assert!(
            !argv.iter().any(|a| a == "--json"),
            "core rejects both sinks at once: {argv:?}"
        );
    }

    #[test]
    fn a_dir_sink_reads_the_document_beside_the_grids() {
        let dir = crate::tempdir::TempDir::new("sink-doc");
        let doc = r#"{"source":"v.mp4","duration":9.0,"settings":{"max_edge":2048,
            "quality":"low","detail":"standard"},"grids":[]}"#;
        std::fs::write(dir.join(agent_video_core::wire::METADATA_FILENAME), doc)
            .expect("write metadata");
        let sink = Sink::Dir(dir.to_path_buf());
        let meta = sink
            .document("")
            .expect("a dir sink ignores stdout and reads the file");
        assert_eq!(meta.source, "v.mp4");
    }

    #[test]
    fn raw_over_the_ceiling_names_the_ways_to_fit() {
        // The first and last five seconds each occupy a separate chunk.
        let window = "process --from 5 --until 85";
        let ArgError(message) =
            run(90.0, raw(&format!("{window} --chunk-seconds 10"))).expect_err("9 chunks");
        for part in [
            "9 chunks",
            "ceiling of 8",
            "--from/--until",
            "--chunk-seconds 11",
        ] {
            assert!(message.contains(part), "{part:?} in {message}");
        }
        run(90.0, raw(&format!("{window} --chunk-seconds 11"))).expect("the named length fits");
        run(90.0, raw("process --chunk-seconds 1e-20")).expect_err("too many chunks to count");
    }

    #[test]
    fn raw_is_budgeted_over_its_own_window() {
        run(3600.0, raw("process --from 600 --until 900")).expect("5 chunks");
        run(3600.0, raw("process --from 3300 --until 9000")).expect("clamped to the end");
        run(3600.0, raw("process --from 600 --until 1800")).expect_err("20 chunks");
        run(3600.0, raw("process --from 4000")).expect_err("past the end");
    }

    fn rendition(height: u32, bytes: Option<u64>) -> Rendition {
        Rendition {
            height: Some(height),
            bytes,
            recipe: Recipe::Ytdlp(YtdlpRecipe {
                format: format!("{height}"),
                sort: None,
            }),
        }
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    fn info() -> SourceInfo {
        SourceInfo {
            headline: "\"Talk\" \u{2014} 10:00".to_string(),
            title: None,
            note: None,
            analysis: rendition(480, Some(GIB / 8)),
            files: vec![
                rendition(1080, Some(2 * GIB)),
                rendition(720, Some(GIB / 2)),
                rendition(360, None),
            ],
        }
    }

    fn pick(quality: &str, allow_large: bool) -> Result<DownloadPlan, Fault> {
        let args = VideoArgs {
            want: Some(Want::File),
            quality: Some(quality.to_string()),
            ..VideoArgs::bare("https://ex.com/v")
        };
        let Ok(Intent::File { quality, .. }) = args.intent() else {
            panic!("a file call");
        };
        let dir = "/keep".into();
        plan_download(
            &args.source,
            &Dest::File { quality, dir },
            allow_large,
            info(),
            &cfg(),
        )
    }

    #[test]
    fn a_file_is_the_best_rendition_at_or_under_the_height() {
        for (quality, height) in [("1000p", 720), ("720", 720), ("500p", 360)] {
            let plan = pick(quality, false).expect("a rendition fits");
            assert_eq!(plan.recipe, rendition(height, None).recipe, "{quality}");
        }
        let fault = pick("240p", true).expect_err("nothing is that small");
        assert_eq!(fault.kind, crate::fault::FaultKind::BadInput);
        for part in [
            "1080p (2.0 GiB)",
            "720p (512 MiB)",
            "Nothing was downloaded",
        ] {
            assert!(fault.message.contains(part), "{part:?} in {fault}");
        }
    }

    #[test]
    fn a_large_estimate_needs_allow_large() {
        let fault = pick("best", false).expect_err("2 GiB is past 1 GiB");
        assert_eq!(fault.kind, crate::fault::FaultKind::BadInput);
        for part in ["2.0 GiB", "1.0 GiB", "allow_large: true", "720p (512 MiB)"] {
            assert!(fault.message.contains(part), "{part:?} in {fault}");
        }
        let plan = pick("best", true).expect("allowed");
        assert_eq!(plan.limit, None, "nor does the limit stop the transfer");
    }

    #[test]
    fn a_url_plan_offers_the_view_and_every_file() {
        let plan = url_plan("https://ex.com/v", &info(), &cfg());
        assert_eq!(plan.probe, None);
        let qualities: Vec<_> = plan
            .recommended_calls
            .iter()
            .map(|c| c.call.quality.as_deref())
            .collect();
        assert_eq!(qualities, [None, Some("1080p"), Some("720p"), Some("360p")]);
        assert!(plan.recommended_calls[1].note.contains("allow_large"));
        assert!(plan.recommended_calls[2].note.contains("512 MiB"));
    }

    #[test]
    fn uniform_strategy_rides_as_fixed_fps_flag() {
        let args = VideoArgs {
            strategy: Some(Strategy::Uniform),
            until: Some(TimeValue::Number(300.0)),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        assert_eq!(invocation.args.subcommand(), RawSubcommand::Process);
        let argv = invocation.argv(Path::new("/v.mp4"), None, &Sink::Json);
        assert!(
            argv.windows(2)
                .any(|w| w == ["--strategy".to_string(), "fixed-fps".to_string()]),
            "uniform renders as core's fixed-fps: {argv:?}"
        );
    }

    #[test]
    fn adaptive_strategy_adds_no_flag() {
        // Core honors an explicit --strategy strictly, so it stays unspoken.
        let args = VideoArgs {
            strategy: Some(Strategy::Adaptive),
            until: Some(TimeValue::Number(300.0)),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        let argv = invocation.argv(Path::new("/v.mp4"), None, &Sink::Json);
        assert!(
            !argv.contains(&"--strategy".to_string()),
            "adaptive must render no flag: {argv:?}"
        );
    }

    #[test]
    fn explicit_strategy_forces_process_on_single_grid_window() {
        let args = VideoArgs {
            from: Some(TimeValue::Text("1:00".into())),
            until: Some(TimeValue::Text("1:30".into())),
            strategy: Some(Strategy::Keyframes),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        let CoreArgs::Process {
            strategy, window, ..
        } = invocation.args
        else {
            panic!(
                "extract would silently ignore the strategy, got {:?}",
                invocation.args
            );
        };
        assert_eq!(strategy, Some(Strategy::Keyframes));
        let window = window.expect("explicit sub-range rides as a window");
        assert_eq!((window.start(), window.end()), (60.0, 90.0));
    }

    #[test]
    fn renders_process_argv_in_wire_order() {
        // The rendered argv is the wire contract with the self-spawned
        // core binary: pin it token for token.
        let args = VideoArgs {
            from: Some(TimeValue::Number(0.0)),
            until: Some(TimeValue::Number(300.0)),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        assert_eq!(
            invocation.argv(Path::new("/v.mp4"), Some(Path::new("/t.srt")), &Sink::Json),
            [
                "process",
                "/v.mp4",
                "--from",
                "0",
                "--until",
                "300",
                "--subtitle",
                "/t.srt",
                "--detail",
                "standard",
                "--quality",
                "low",
                "--json",
            ]
        );
    }

    #[test]
    fn renders_extract_argv_in_wire_order() {
        let args = VideoArgs {
            from: Some(TimeValue::Text("1:00".into())),
            until: Some(TimeValue::Text("1:30".into())),
            ..VideoArgs::bare("/v.mp4")
        };
        let invocation = invocation(3600.0, args);
        assert_eq!(
            invocation.argv(Path::new("/v.mp4"), None, &Sink::Json),
            [
                "extract",
                "/v.mp4",
                "--detail",
                "standard",
                "--quality",
                "low",
                "--range",
                "60-90",
                "--json",
            ]
        );
    }

    #[test]
    fn renders_raw_argv_with_vetted_tail_verbatim() {
        let args = raw("process --strategy keyframes --min-gap 0.2");
        let invocation = invocation(60.0, args);
        assert_eq!(
            invocation.argv(Path::new("/v.mp4"), None, &Sink::Json),
            [
                "process",
                "/v.mp4",
                "--strategy",
                "keyframes",
                "--min-gap",
                "0.2",
                "--json",
            ]
        );
    }

    #[test]
    fn plan_mentions_subtitles_when_present() {
        let mut p = probe(3600.0);
        p.subtitles = vec!["embedded #0 (eng, subrip)".to_string()];
        let plan = plan_response("/v.mp4", &p, &cfg());
        assert!(plan.guidance.contains("Subtitles available"));
    }

    #[test]
    fn formats_bytes_in_ts_tiers() {
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
        assert_eq!(format_bytes(1288490189), "1.2 GiB");
        assert_eq!(format_bytes(34 * 1024 * 1024), "34 MiB");
        assert_eq!(format_bytes(1), "1 KiB");
    }
}
