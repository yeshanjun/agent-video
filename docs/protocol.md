# The `video` tool wire contract

The MCP server exposes one tool, `video`. This document is the contract its
maintainer owns: the argument shape, the response states, downloads, and the
fault taxonomy. The source of truth is `crate::schema` (argument and body
types), `crate::plan` (decision engine), `crate::mcp::wire` (body →
`CallToolResult`), and `crate::fault` (fault kinds).

## Arguments

`VideoArgs` (see `crate::schema`). Only `source` is required; everything else is
optional and, when omitted, lets the server pick a lenient default.

| Field | Type | Meaning |
|-------|------|---------|
| `source` | string | Local file path or URL. Non-empty. |
| `from` | seconds (number) or `"MM:SS"` / `"H:MM:SS"` string | Window start; omit = start of video. A negative time counts from the end: `"-5:00"` is the last 5 minutes. For a [live stream](#live-streams) 0 is now. |
| `until` | same as `from` | Window end; omit = end of video. |
| `look` | `overview` \| `detailed` \| `read_text` \| `track_motion` | How to look at the window (frame size/density); omit = balanced default. |
| `strategy` | `adaptive` \| `keyframes` \| `uniform` | Which moments become frames; omit = lenient adaptive. Orthogonal to `look`. |
| `raw` | string | Expert escape hatch: verbatim core CLI arguments (`process ...` / `extract ...`). Mutually exclusive with every other argument except `allow_large`. |
| `want` | `grids` \| `transcript` \| `audio` \| `plan` \| `file` | Which view of the window to return; omit = grids. `file` saves the video of a URL for the user instead, and takes no `look` or `strategy`, and a window only for a live stream. |
| `quality` | `"best"` or a height such as `"720p"` / `"720"` | For `want: "file"` alone: the best rendition, or the best one at or under this height; omit = best. |
| `allow_large` | boolean | Download past `download.max_bytes`. Refused for a live stream. |

A `from` before the start of the video moves to the start, with a notice; an
`until` before the start is `bad_input`. `raw` takes no negative time.

The published JSON Schema advertises `additionalProperties: false`, but clients
do not reliably enforce it, so the server re-checks the argument whitelist
defensively and rejects any unknown key as `bad_input`. The whitelist *is* the
schema's property set — it cannot drift.

## Response states

Every non-grid answer serializes as a `VideoBody`, tagged by a `status` field
(snake_case). Two successes are exceptions: a grid render and an audio clip
return a text block followed by media blocks, not a tagged body.

| `status` | Shape | Meaning | What the caller does |
|----------|-------|---------|----------------------|
| `plan` | `probe`, `guidance`, `recommended_calls` | The product of `want: "plan"`: metadata plus ready-to-paste follow-up calls. For a URL, `probe` is absent, nothing is downloaded, and the calls are the watch call and one `want: "file"` call for each rendition, with its size in the note. | Pick a recommended call and copy its args verbatim, or answer from the metadata alone. |
| `transcript` | `transcript`, `guidance`, `recommended_calls` | The product of `want: "transcript"`: the lines of the window as `MM:SS text`. The first call transcribes the whole track; the result is cached and rides along with every grid afterwards, sliced per grid. See [the transcript](#the-transcript) for a video without speech. | Read the text; render grids to pair it with frames. |
| `saved` | `path`, `probe`, `started_at`, `ended_at`, `guidance`, `warning` | The product of `want: "file"`: a video file that belongs to the user. `started_at` and `ended_at` (RFC 3339, UTC, whole seconds) are there for a part of a live stream. `warning` is there when something is wrong with it, or when its page has more videos. | Hand the path over. |
| `pending` | `message`, `call` | A download or a capture continues in the background after the sync grace window elapsed. `call` is there for a capture. | For a download, repeat the same call; it answers with its own view once the download is there. For a capture, make the call in `call`: the URL would start another capture. |
| `failed` | `error`, `kind` | The call failed. `error` is model-presentable prose; `kind` is the machine-readable class (see fault taxonomy). This is the one body rendered as an MCP *error* result. | Branch on `kind`: fix arguments, tell the user, retry, or report a bug. |

A ready grid response (not a `VideoBody`) carries one text block — ranges, key
frames, subtitles, and any notices — followed by one image block per grid.

Two notices are about time:

- **More grids than fit** in `budget.max_response_bytes`: the last ones are
  dropped, and the notice names the `from` of the next page. That is one second
  before the first dropped picture, because times are given to the nearest
  second. It is always later than the `from` of this page, so the pages come to
  an end, and two pages can repeat a frame or a subtitle. What the next page
  cannot show is in this answer:
  - A subtitle of a dropped grid that begins before the next page is in the
    text, under `[dropped grids]`.
  - A dropped picture that begins where this page begins can be on no later
    page. The notice says so and names the `from` and `until` that show it.
  - A dropped STATIC grid does not move the next page, which can lack it: black
    frames are left out beside other pictures. The notice says from when to when
    the sampled frames looked alike, which does not rule out a small change, and
    names a `from` and `until` of at most 5 s inside that time that show one. A span under 3 s has no such window, because
    its times are rounded; the notice then gives the span alone.

  When nothing else was dropped, there is no next page.
- **A quiet end:** the last frame shown is more than a third of the window, and
  more than 5 s, before the end of it. Frames that look like earlier ones are
  left out under every `look` and `strategy`, so a small change, such as new
  text, can be missing there. The notice names the call that shows the last 2 s.
  It is there for a `raw` run too, `extract` included, whose `--range` is held
  against the length of the video like `from` and `until`.

A view of a URL says that it comes from the analysis copy, and how large that
copy is. Grids and audio carry that as a notice; `transcript` carries it in
`guidance`. So does what is wrong with the download: a truncated track is read
from the file, and missing subtitles are noted beside it, so every call says
them; a problem of the transfer alone (the cookie jar) is told once.

The subtitles of a site come in a yt-dlp run of their own, after the video:
one language, picked by `subtitles.preferred_langs`. When that run fails, the
video is served without them.

Grids over a window, with `strategy: "uniform"`, or of a video with few
keyframes decode every second they cover, so one call covers at most an hour.
A longer one is `bad_input` and names that limit.

### The transcript

A transcription has three results, and only the first two are cached:

- **Speech:** `transcript` holds the lines of the window. The transcript is
  listed as a subtitle source and rides along with every grid. A window without
  a line gives an empty `transcript`.
- **No speech:** `transcript` is empty and `guidance` says "No speech found". It
  is no subtitle source, and no answer recommends another transcription. An
  empty transcript file, also one of an older version, is this and nothing else
  is.
- **Failure:** the call is `failed`. This includes a reply of the API with text
  but without one segment whose times leave a subtitle after clipping to the
  sound and rounding. That is `environment`: the endpoint does not support
  `verbose_json`.

A cached transcript that is there but cannot be read is `environment` and names
the file; the sound is not sent again. A grid or plan answer goes on without it
and says so. A file with content but without a subtitle is damaged, and the next
call transcribes again. Nothing is sent when the media was replaced during the
call: that is `bad_input`.

### The audio clip

`want: "audio"` answers with one text block, then one `audio` block:
`audio/aac`, AAC-LC at 16 kHz mono in ADTS framing. It is the window's original
sound, not a rendering of the transcript.

- **Clock.** Second 0 of the clip is `from`. A gap in the track becomes silence,
  so `from` plus a time in the clip is the time in the video, and the text block
  says so with the number. The clip ends early when the sound does, and the text
  says where.
- **Length.** `budget.max_response_bytes` is the only limit. A window past it
  returns the beginning that fits, and the text names the `from` for the rest.
  `agent-video audio` writes a file instead and has no such ceiling.
- **Refusals.** Both are `bad_input`: the source has no audio track; the window
  holds no sound (the message names the nearest sound).

### The probe summary

`plan` (of a local file) and `saved` embed a `ProbeSummary`. Its
field names are the wire contract and stay camelCase where the TS harness set
the precedent (`sizeBytes`). An unknown size is *absent* on the wire, never a
fake `0`. `subtitles` lists human-readable descriptions (e.g.
`embedded #0 (eng, subrip)`, or `transcript (whisper)` once one is cached).

## Downloads

The first call on a URL downloads what it needs and answers with the view of its
own arguments. A call waits on the job that already runs for the same source and
destination, else it takes the copy an earlier one left, else it probes the URL
and starts a job. Two calls that wait on one job both get their view.

- **Size.** `download.max_bytes` says when an answer stops to name the size. An
  estimate over it starts nothing; an unknown or wrong estimate is caught while
  the bytes arrive, all streams counted together, and every partial file is
  removed. Both refusals are `bad_input` and name `allow_large: true`, which
  passes the limit.
- **Files for the user** land in `paths.keep`. A download is staged in the cache and
  renamed when it is complete; an existing file is never overwritten. The same
  call repeated answers with the same file while it exists unchanged, for as
  long as the server runs. A file that was replaced counts as gone, also for the
  first call after `pending`.
- **A page with several videos** is its first video, for every view and for a
  file. Each answer says so, also one from the cached copy: how many videos the
  page has, which one this is, and that a direct link to another one shows that
  one. yt-dlp is asked for item 1 alone, so for a site that lists its videos page
  by page the number is not known, and the answer says that there can be more. A
  playlist that holds one video is that video.
- **A file that does not open as a video**, such as an error page behind a media
  link, is `bad_input`, and nothing is kept.

### The host's directory

A host whose one server process serves many conversations can name another
directory for one call, in the `_meta` of the `tools/call` request:

```json
{ "name": "video", "arguments": { "source": "https://…", "want": "file" },
  "_meta": { "agent-video/keep_dir": "/srv/conversations/42/media" } }
```

It must be an absolute path, else the call is `bad_input`. It is not in the tool
schema, so a model cannot set it. Two directories, like two qualities, are two
downloads.

## Live streams

A call on a live URL captures one part of the stream as an mp4 file, the
snapshot, and then answers as for a call with the path of that file. Every call
on the URL captures anew. A call with the path always reads the same snapshot.

- **Time.** 0 is now, a negative time is the past, a positive `until` is the
  future. Now is the end of the newest segment that the stream lists, some
  seconds behind the real time. Without a window the part is the last 30 s; a
  stream that lists less goes on until there are 30 s. `until` alone starts at
  now. These are `bad_input`: `from: 0` without `until`, a `from` more than 0,
  and a negative `until` without `from`.
- **Advertisements.** Twitch opens every session with an advertisement of about
  30 s, whose segments show a placeholder. Now is then the end of the
  advertisement, and the capture waits for it. One that comes later is left out as a
  hole, and the answer says so.
- **The past** is what the stream lists. An earlier `from` is `bad_input`, names
  how much the stream keeps, and captures nothing. A `from` less than one segment
  too early starts at the oldest one, because the list moves on between two calls.
- **The answer** names the snapshot path and its UTC start and end, in a note of
  each view, or in `started_at` and `ended_at` of `saved`. A capture takes whole
  segments, so it can be some seconds longer than the window. In the snapshot
  `from` and `until` count from its start. Every call on the path tells the
  times again while the server runs. Once the file is gone or another one has
  taken the path, every call on it is `bad_input` with the reason, whatever it
  wants, before anything is shown, sent or captured. A view that fails after the
  capture, such as `want: "audio"` on a stream without sound, names the path and
  the times too.
- **Holes.** 00:00 of the file is its UTC start, and a time in the file added to
  it is the UTC time. The file starts with its first picture; sound before it is
  left out. A part that is missing stays a hole, so nothing behind it
  moves; the answer names each one of more than a second. A stream without a
  date-time, or with one more than a minute ahead of the local clock or an hour
  behind it, gets its times from the local clock, and the answer says "about".
- **`pending`** carries `call`, the complete arguments that get this capture. A
  call on the path of a running capture waits for it, as for a download.
- **Limits.** One capture has at most 30 minutes. A part whose bit rate does not
  fit `download.max_bytes` is refused; one that passes it on the way stops there
  and keeps what it has, because the past cannot be fetched again. So does a
  stream that ends or sends nothing new for 60 s.
- **Where it lands.** The snapshot of a view is in the cache (`downloads/`),
  under its size limit; the path of an evicted one is `bad_input`. A part for the
  user (`want: "file"`) lands where files for the user do.
- **`want: "plan"`** says how much of the past the stream keeps, and lists the
  qualities. It captures nothing.
- **What works.** HLS without encryption. FLV, DASH and endless direct links are
  `bad_input`, and so is a stream that has not started.

The harness reads the playlist and fetches the segments itself, through the
egress policy of direct links. libav never opens a playlist.

## Fault classification

`crate::fault::FaultKind` is the failure class every adapter boundary (probe,
fetch, transcribe, the self-spawned core child) converges on. It is
deliberately coarser than core's `ErrorCode`: anything finer is prose in the
`error` field. Each kind names *who can fix the failure*.

| `kind` | Who fixes it | Semantics | Caller's move |
|--------|--------------|-----------|---------------|
| `bad_input` | the caller | The source or arguments are wrong — a missing file, a bad range, a download past the size limit, corrupt or out-of-bounds input. Retrying the identical call cannot succeed. | Fix the arguments or the source and call again. |
| `environment` | the user | This installation lacks a capability (a protocol not compiled in, a missing decoder, absent yt-dlp or whisper weights) or the machine refuses (permissions, disk). | Tell the user; do not blindly retry. |
| `transient` | nobody | Plausibly a passing condition — network, a remote server, a stalled child. Retrying may succeed. This is the only retriable kind. | Retry, possibly after a delay. A download reports this only after retrying itself (see below), so the delay it names is the advice, not a formality. |
| `internal` | us | A bug in agent-video: the harness built core's arguments wrong, core output failed to parse, an uncoded child exit or a signal. | Report it; retrying is unlikely to help. |

### Downloads retry themselves before they fail

A retry that the model makes costs a full round trip, so downloads spend their
own retries first. A flaky CDN backend that serves a
truncated object is the motivating case: the shortfall — whether the transfer
stopped before its advertised length or the landed container's tracks stop
early — is the same fact under one type, and its only cure is re-running
extraction, since a resumed range is pinned to the backend that already served
short.

The job re-fetches on its own thread, spaced, inside a wall-clock budget, and
heartbeats the tracker while it waits, so a caller that has detached keeps
seeing honest `pending` bodies. What reaches the caller is the *outcome of the
ladder*: a complete rip, or a `transient` fault naming how many attempts were
spent over how long and what the shortfall was. An incomplete rip that landed
anyway is served with a warning rather than withheld — and a file for the user
is not fetched a second time, which would put another one beside it.

### How core errors cross the boundary

A structured core error does not melt into prose when it enters the harness. Its
`ErrorCode` picks the `FaultKind` in exactly one place (`FaultKind::of`), the
`[CODE]`-prefixed rendering becomes the `error` message, and the typed error
survives intact in the source chain. The mapping:

- `DecoderMissing`, `EncodeFailed`, `ProtocolUnsupported` → `environment` (this build cannot do
  it; retrying cannot help).
- `DecodeFailed`, `InputNotFound`, `InputUnreadable`, `InputCorrupt`,
  `InputTooLong`, `InsufficientKeyframes`, `NoFramesExtracted`,
  `AmbiguousSubtitle` → `bad_input` (the source itself is unusable or out of
  bounds).
- `InvalidProfile`, `InvalidRange`, `InvalidConfig` → `internal` (the harness
  builds core's arguments; if core rejects them, the harness built them wrong).
- `OutputDirCreate`, `OutputWriteFailed` → `environment` (filesystem refusals on
  the output side).

When the core child is a subprocess, its exit-code decades are the same
published contract, so the subprocess seam loses no classification the in-process
one keeps; uncoded exits (bugs, panics, clap usage) and signals are `internal`.

When both URL sources (direct link, then yt-dlp) fail, the combined kind is the
join of the two failures — a plausibly transient side makes the pair transient,
else a missing capability makes it environment, so the caller is pointed at the
cheapest fruitful next step rather than being misdiagnosed.
