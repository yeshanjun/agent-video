# The `video` tool wire contract

The MCP server exposes two tools: `video`, and `video_confirm`, which redeems a
consent token. This document is the contract
its maintainer owns: the argument shape, the response states, the consent-token
lifecycle, and the fault taxonomy. The source of truth is `crate::schema`
(argument and body types), `crate::tokens` (consent registry), `crate::plan`
(decision engine), `crate::mcp::wire` (body → `CallToolResult`), and
`crate::fault` (fault kinds).

## Arguments

`VideoArgs` (see `crate::schema`). Only `source` is required; everything else is
optional and, when omitted, lets the server pick a lenient default.

| Field | Type | Meaning |
|-------|------|---------|
| `source` | string | Local file path or URL. Non-empty. |
| `from` | seconds (number) or `"MM:SS"` / `"H:MM:SS"` string | Window start; omit = start of video. |
| `until` | same as `from` | Window end; omit = end of video. |
| `look` | `overview` \| `detailed` \| `read_text` \| `track_motion` | How to look at the window (frame size/density); omit = balanced default. |
| `strategy` | `adaptive` \| `keyframes` \| `uniform` | Which moments become frames; omit = lenient adaptive. Orthogonal to `look`. |
| `raw` | string | Expert escape hatch: verbatim core CLI arguments (`process ...` / `extract ...`). Mutually exclusive with every other argument. |
| `want` | `grids` \| `transcript` \| `audio` \| `plan` | Which view of the window to return; omit = grids. |

`video_confirm` takes `source` and one `token`, both required.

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
| `plan` | `probe`, `guidance`, `recommended_calls` | Probe-only summary plus ready-to-paste follow-up calls. Returned after an analysis download completes — never in front of a local file, which is decoded on the spot. | Pick a recommended call and copy its args verbatim, or answer from the metadata alone. |
| `transcript` | `transcript`, `guidance`, `recommended_calls` | The product of `want: "transcript"`: the whole transcript as `MM:SS text` cue lines. It is also cached and rides along with every grid afterwards, sliced per grid. | Read the text; render grids to pair it with frames. |
| `confirm_required` | `consequence`, `tokens` | The request needs explicit consent: an over-budget render, a large download. Each token carries an `effect` line spelling out what redeeming it does. | Call `video_confirm` with the same `source` and one token. |
| `pending` | `message` | A download continues in the background after the sync grace window elapsed. | Call again with just the same source to poll; the result is served once it finishes. |
| `failed` | `error`, `kind` | The call failed. `error` is model-presentable prose; `kind` is the machine-readable class (see fault taxonomy). This is the one body rendered as an MCP *error* result. | Branch on `kind`: fix arguments, tell the user, retry, or report a bug. |

A ready grid response (not a `VideoBody`) carries one text block — ranges, key
frames, subtitles, and any notices — followed by one image block per grid.

### The audio clip

`want: "audio"` answers with one text block, then one `audio` block:
`audio/aac`, AAC-LC at 16 kHz mono in ADTS framing. It is the window's original
sound, not a rendering of the transcript.

- **Clock.** Second 0 of the clip is `from`. A gap in the track becomes silence,
  so `from` plus a time in the clip is the time in the video, and the text block
  says so with the number. The clip ends early when the sound does, and the text
  says where.
- **Length.** One call carries at most 170 seconds, which keeps the base64 under
  1 MB for any content. A longer window returns its first 170 seconds, and the
  text quotes the call for the rest. `agent-video audio` writes a file instead
  and has no limit.
- **Refusals.** All are `bad_input`: the source has no audio track; the window
  holds no sound (the message names the nearest sound); the clip is past
  `budget.max_response_bytes` (the message names a length that fits).

### The probe summary

`plan` and the download follow-ups embed a `ProbeSummary`. Its
field names are the wire contract and stay camelCase where the TS harness set
the precedent (`sizeBytes`). An unknown size is *absent* on the wire, never a
fake `0`. `subtitles` lists human-readable descriptions (e.g.
`embedded #0 (eng, subrip)`, or `transcript (whisper)` once one is cached).

## Consent-token lifecycle

Consent tokens live in an in-memory registry (`crate::tokens::Tokens`) scoped
to one MCP stdio session. The design is three invariants:

1. **Commit on offer.** When policy decides a call needs consent, it emits
   token-less offer drafts; committing them to the registry mints each token
   and returns the completed offers that render into the `confirm_required`
   body — "the model saw it" and "it is redeemable" are one event, from one
   commit, so the wire rendering and the registry entry cannot drift apart.
   Offers are keyed by `source`; one live offer set per source.

2. **Idempotent redemption.** Redeeming a token returns the authorized action
   but does not consume the offer. A token stays valid until a newer plan for
   the same source replaces it, so a failed or repeated confirmation never strands
   the model with a stale token, and sibling tokens in the same offer set
   survive when one is picked. This is safe because the executed actions are
   themselves idempotent: a re-confirmed analysis download serves the rip that
   already landed instead of fetching it again.

3. **A new plan supersedes.** Committing a fresh offer set for a source
   wholesale replaces the prior one. A token from the superseded plan is then
   unknown, and redeeming it is rejected with a hint to call `video` again for
   the current plan and its tokens.

A token authorizes exactly the plan and source it was issued for. Redeeming a
token against a different source fails. Tokens are opaque: the registry mints
them from a session-local counter (so distinct plans can never alias), it keys
on them, and nothing parses them.

Consent is a tool of its own because redeeming a token is a different act from
asking for a view: the tool name carries the difference, so no combination of
arguments can mix the two.

## Fault classification

`crate::fault::FaultKind` is the failure class every adapter boundary (probe,
fetch, transcribe, the self-spawned core child) converges on. It is
deliberately coarser than core's `ErrorCode`: anything finer is prose in the
`error` field. Each kind names *who can fix the failure*.

| `kind` | Who fixes it | Semantics | Caller's move |
|--------|--------------|-----------|---------------|
| `bad_input` | the caller | The source or arguments are wrong — a missing file, a bad range, a stale token, corrupt or out-of-bounds input. Retrying the identical call cannot succeed. | Fix the arguments or the source and call again. |
| `environment` | the user | This installation lacks a capability (a protocol not compiled in, a missing decoder, absent yt-dlp or whisper weights) or the machine refuses (permissions, disk). | Tell the user; do not blindly retry. |
| `transient` | nobody | Plausibly a passing condition — network, a remote server, a stalled child. Retrying may succeed. This is the only retriable kind. | Retry, possibly after a delay. A download reports this only after retrying itself (see below), so the delay it names is the advice, not a formality. |
| `internal` | us | A bug in agent-video: the harness built core's arguments wrong, core output failed to parse, an uncoded child exit or a signal. | Report it; retrying is unlikely to help. |

### Downloads retry themselves before they fail

A retry that costs the model a fresh `video_confirm` costs a full consent round-trip,
so downloads spend their own retries first. A flaky CDN backend that serves a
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
anyway is served with a warning rather than withheld — and a `keep` download is
never silently re-fetched, since that file belongs to the user.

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
