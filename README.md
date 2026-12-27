# agent-video

Video understanding toolkit for AI agents: one Rust binary that turns videos
into VLM-readable grid images and exposes them to agents as a CLI and an MCP
`video` tool, with URL downloads and whisper transcription built in.

Instead of feeding a model one frame at a time, agent-video samples frames,
drops black and near-duplicate ones, scores the rest, and packs them into grid
images sized to a single pixel budget — key frames get larger cells so
important moments keep their detail. The harness adds a policy layer: a budget
ladder that bounds what a render emits, a size limit on downloads, URL
sources (direct links, yt-dlp and live streams), a shared disk cache, and whisper
transcription that rides along with every grid.

## Layout

- `crates/core` — media kernel: decode, sample, score, compose grids.
- `crates/harness` — policy layer over the kernel: budget ladder,
  URL sources, disk cache, original sound, whisper transcription; `mcp` module owns
  the stdio server.
- `crates/cli` — the `agent-video` binary. Harness-backed: `watch`, `audio`,
  `transcript`, `probe`, `mcp`. Raw core: `process`, `extract`. Plus `install-asr`, `cookie`.
  See [crates/README.md](crates/README.md).
- `packages/harness` — npm distribution shell (`@agent-video/cli`): resolves
  the platform binary and passes through; no logic of its own.
- `surfaces` — discovery artifacts derived from the Rust tool schema: skill,
  Codex plugin, and the pi extension (`@agent-video/pi`, a thin MCP client
  over the binary).
- `scripts` — release and maintenance helpers.

## Install

### npm (prebuilt binary)

The npm package `@agent-video/cli` is a thin shell that resolves an
exact-pinned `@agent-video/<platform>` binary (fully-static musl on Linux,
dynamic elsewhere) and hands over. Supported platforms: `linux-x64`,
`linux-arm64`, `darwin-arm64`, `win32-x64`.

```bash
npm install -g @agent-video/cli
agent-video --help
```

Binary resolution order is `$AGENT_VIDEO_BIN`, then the platform package — no
`PATH` fallback.

### Prebuilt binaries

Archives for every platform (dynamic without a suffix, `-static` for the
self-contained variant) are attached to each tag at
<https://github.com/yeshanjun/agent-video/releases>. The static Linux build is a
single file with no dynamic dependencies. The dynamic builds are GPU-capable; on
Linux and macOS they expect a matching system FFmpeg, and the Windows ZIP brings
its FFmpeg DLLs.

### Build from source

Requires Rust (edition 2024) and FFmpeg shared libraries + headers. See
[crates/README.md](crates/README.md) for the full build matrix (dynamic,
static, musl).

```bash
cargo build --release
# binary at target/release/agent-video
```

## CLI quickstart

```bash
# The harness path: same decisions as the `video` tool, grids as files
agent-video watch video.mp4 -o out/
agent-video probe video.mp4                      # metadata + next calls
agent-video watch video.mp4 -o out/ --from 1:23 --until 2:00 --look detailed
agent-video watch video.mp4 -o out/ --from -5:00  # the last 5 minutes

# The original sound of a window, on the grids' clock
agent-video audio video.mp4 -o clip.aac --from 1:23 --until 2:00

# Raw core: no budget ladder, no cached transcript
agent-video process video.mp4 -o out/

# Straight from the URL of a media file (any protocol the build's FFmpeg has)
agent-video process https://example.com/talk.mp4 -o out/

# High-density sampling of one time range into a single grid
agent-video extract video.mp4 --range 01:23-01:35 -o out/

# JSON with base64 images to stdout, no files written
agent-video process video.mp4 --json
```

Output is one or more `grid_*.jpg` images plus `metadata.json` describing each
grid, its time range, and its key frames. `--from`/`--until`/`--range` seek by
timestamp. Run `agent-video process --help` for the full override set.

The input has to hold the media itself: mp4, mkv, webm, mov, ts and the like.
A playlist or manifest (HLS `.m3u8`, DASH `.mpd`), an RTSP address and a still
image such as a jpg or png do not open. Save a stream as one file first and
pass that file:

```bash
yt-dlp -o talk.mp4 https://example.com/live/index.m3u8
agent-video watch talk.mp4 -o out/
```

The MCP `video` tool needs no such step for a playlist URL: it downloads a
recording with yt-dlp, or captures a part of a live stream, and reads the file
that lands.

## MCP quickstart

The `mcp` subcommand serves the `video` tool over stdio. Point any MCP client
at the binary:

```json
{
  "mcpServers": {
    "agent-video": {
      "command": "agent-video",
      "args": ["mcp"]
    }
  }
}
```

If you installed via npm, use the npm shim as the command instead:

```json
{
  "mcpServers": {
    "agent-video": {
      "command": "npx",
      "args": ["-y", "@agent-video/cli", "mcp"]
    }
  }
}
```

Call `video` with a `source`, a local path or a URL, and it answers with grids of
frames; `from`, `until` and `look` choose which. A URL is downloaded on the way,
as a low-resolution copy. `want: "file"` saves the video itself for the user, in
the `quality` you name, and `want: "plan"` lists the qualities and their sizes
without a download. A download past `download.max_bytes` (1 GiB) stops to name
its size and goes on with `allow_large: true`. Set `want: "transcript"` to get a transcript back as timestamped lines; it is cached and rides along
with every grid afterwards.

A live URL works too, if the stream has HLS (YouTube, Twitch, Bilibili and most
news sites). Every call on it captures a new part: the last 30 seconds, or what
`from` and `until` name, where 0 is now and a negative time is the past that the
stream still keeps. `from: 0, until: 60` with `want: "file"` records the next
minute for the user. The answer names the UTC times and the path of the
snapshot; call with that path to look at the same part again. See
[docs/protocol.md](docs/protocol.md#live-streams).

Set `want: "audio"` to get the original sound of `from`/`until` as an MCP
`audio` block, for a model that can listen: AAC, 16 kHz mono. The text in front
of it says how to turn a time in the clip into a time in the video. A window
past `budget.max_response_bytes` returns its beginning and the `from` for the
rest; the CLI writes the same sound to a file and has no such ceiling.

Transcription takes one of two routes. `WHISPER_API_KEY` sends audio to an
OpenAI-compatible endpoint (Groq's `whisper-large-v3-turbo` by default) —
the accurate, wide-language tier. Without a key, `agent-video install-asr`
provisions SenseVoice (~240 MB) and recognition runs locally on the CPU:
no GPU, no network, no key. It is the cheap tier, not the equal one — it
covers zh/en/ja/ko/yue only, and trails the endpoint slightly on accuracy.

**The fully-static builds have no local tier** — that is every `-static`
release tarball and the Linux npm packages, which have no `install-asr` and
transcribe through the API only. The recognizer links a prebuilt
onnxruntime that crashes under musl, and a self-contained single file is
what those builds are for. Use a dynamic build if you want local
recognition.

For login-gated sources, manage cookies with `agent-video cookie import`,
`cookie status`, and `cookie clear`.

## Documentation

- [AGENTS.md](AGENTS.md) — how to work in this repository: build, test, where a
  change goes, release.
- [docs/config.md](docs/config.md) — `config.toml` reference: every key, its
  default, validation rule, and what it controls.
- [docs/protocol.md](docs/protocol.md) — the `video` tool wire contract:
  response states, downloads, and fault classification.
- [docs/shared-cache.md](docs/shared-cache.md) — the three legal cross-process
  sharing patterns for cache and cookie-jar artifacts.

## License

Apache-2.0. See [crates/README.md](crates/README.md) for embedded-font and
FFmpeg licensing details.
