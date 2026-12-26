# config.toml reference

The harness reads one optional TOML file. Every key overrides a built-in
default; an absent file (or an empty document) yields the defaults verbatim.
Validation runs at load time and is strict: an unknown key, a zero where a
positive integer is required, an empty path, or
an unknown browser all fail the load, and a misconfigured server refuses to
start rather than run on a half-valid config. A key that this version does not
have (`budget.max_stretch_seconds` was one) is named with its line; delete that
line.

## Location

The file lives at `<config_dir>/agent-video/config.toml`, where `<config_dir>`
comes from the `dirs` crate (`$XDG_CONFIG_HOME` or `~/.config` on Linux,
`~/Library/Application Support` on macOS, `%APPDATA%` on Windows). Set
`$AGENT_VIDEO_CONFIG` to point at an explicit path instead.

`agent-video config init` writes a fully-commented template there,
sshd_config-style: every key at its resolved default for the machine,
disabled with `#` — the file changes nothing until a line is uncommented.
It refuses to overwrite an existing file unless given `--force`.

Defaults that name a directory hang off the platform's base dirs (cache, data,
download, config), so the concrete default paths below are the Linux/XDG
spelling; on other platforms the same roles resolve to that platform's
conventions.

## Path handling

Every path value is tilde-expanded: a leading `~/` (or a bare `~`) resolves
against `$HOME`; anything else is taken as-is. An empty path string is a load
error.

## Sections

### `[paths]`

The three path roles, kept distinct. Each is an optional string; the default is
platform-derived.

| Key | Type | Default | Controls |
|-----|------|---------|----------|
| `cache` | path | `<cache_dir>/agent-video` | Evictable analysis artifacts: download rips and live snapshots (`downloads/`), probe documents (`probe/`), whisper transcripts (`transcripts/`). Subject to the `[cache]` LRU budget and age sweeps. |
| `models` | path | `<data_dir>/agent-video/models` | Local ASR weights (SenseVoice + tokens + Silero VAD) provisioned by `install-asr`. Persistent and LRU-exempt — never evicted. |
| `keep` | path | `<download_dir>` | Landing directory for `want: "file"`, unless the host names another one ([protocol](protocol.md#the-hosts-directory)). Files here belong to the user; the harness never evicts or rewrites them. |

### `[cache]`

| Key | Type | Default | Validation | Controls |
|-----|------|---------|-----------|----------|
| `max_bytes` | integer | `10737418240` (10 GiB) | must be > 0 | LRU eviction threshold over `downloads/` only (probe docs and transcripts are evicted by age, not size). A soft target: entries younger than the 5-minute grace window and in-flight `.part` files are never evicted, so the cache may briefly exceed this. |

### `[whisper]`

| Key | Type | Default | Validation | Controls |
|-----|------|---------|-----------|----------|
| `api_key` | string | unset | — | API key for remote transcription (Groq / OpenAI-compatible endpoint). The `WHISPER_API_KEY` environment variable overrides this at load time; past load, nothing reads the environment again. |
| `api_url` | string | `https://api.groq.com/openai/v1/audio/transcriptions` | — | Remote transcription endpoint. |
| `prompt` | string | unset (derived) | non-empty | Conditioning text for whisper (its *initial prompt*). A continuation bias, not an instruction channel: write text that reads like preceding transcript — domain vocabulary, proper nouns, the desired script (简体 vs 繁体) — never directives, which the model does not obey. Budget is ~224 tokens; the harness truncates at 800 bytes. When unset, URL downloads derive a prompt from the media title reported by the site; local files get none. Part of the transcript cache key (hashed), so changing it produces a fresh transcript rather than serving a differently-conditioned one. |
| `language` | string | unset (auto-detect) | two lowercase ASCII letters (ISO 639-1), e.g. `zh`; `auto` is invalid — auto-detection is the key's absence | Language hint for transcription. Sent to the API as the `language` field and pinned in local inference. Part of the transcript cache key. |

### `[download]`

| Key | Type | Default | Validation | Controls |
|-----|------|---------|-----------|----------|
| `analysis_max_height` | integer | `480` | must be > 0 | Frame-height ceiling for analysis rips (the grid-quality ceiling). A source with nothing at or under it gives its smallest rendition. Part of the rip's cache key, so changing it produces a distinct cache entry rather than serving stale bytes. |
| `max_bytes` | integer | `1073741824` (1 GiB) | must be > 0 | Size past which a download is refused, or stopped when the size was not known, with the size named. The call repeated with `allow_large: true` goes past it. For a part of a live stream it always holds: the capture is refused when the bit rate says that it will not fit, and else stops at the limit and keeps what it has. |
| `sync_wait_seconds` | integer | `300` | must be > 0 | How long a download or a live capture may block the `video` call before detaching into the background tracker. Generous by design: for an agent one blocked call is cheaper than a chain of pending polls, each of which costs a full model round trip. |

### `[budget]`

The ceilings on what one render makes and on what one MCP result may carry.

| Key | Type | Default | Validation | Controls |
|-----|------|---------|-----------|----------|
| `max` | integer | `8` | must be > 0 | Chunk-count ceiling. Above it the run's chunks are widened to fit, and a `raw` run is refused with the ways to fit. A bound on grids, never a prediction: dedup decides the real count after decode. |
| `max_response_bytes` | integer | `8388608` (8 MiB) | must be > 0 | Bytes one MCP tool result may carry, text, images and sound together. Grids past it are dropped from the tail, a sound clip past it is cut, and the reply names the `from` that resumes there. Set it to your client's limit if you know it; the CLI writes files and is not affected. |

That last key is a property of your *client*, not of this tool: nothing in
MCP bounds a message and nothing negotiates a bound. The official
TypeScript SDK gives a stdio client a 10 MiB read buffer, and an overflow
there clears the whole buffer rather than the one oversized message, so
every message after it is misparsed. That failure cannot be reported over
the stream it just broke, which is why the ceiling is enforced before a
reply is built rather than diagnosed after.

### `[network]`

| Key | Type | Default | Controls |
|-----|------|---------|----------|
| `allow_private_hosts` | boolean | `false` | Permit URL sources whose hosts resolve to private, loopback, or otherwise non-global addresses. Off by default so a model-supplied URL cannot reach internal services (SSRF). Enforcement lives in `crate::netguard`. |

### `[cookies]`

Cookie forwarding for login-gated sites, consumed only by the yt-dlp source.
Acquisition is always explicit — this key or `agent-video cookie import` —
never an implicit browser read during a tool call.

| Key | Type | Default | Validation | Controls |
|-----|------|---------|-----------|----------|
| `from_browser` | string | unset | base name (before any `:profile` / `+keyring` suffix) must be a lowercase alphanumeric word; the browser set itself is yt-dlp's, checked at spawn time | yt-dlp's `--cookies-from-browser` value (e.g. `"firefox"`, `"chrome:Profile 1"`): read cookies live from the browser store at every spawn. When set, it wins over the jar. |

The canonical Netscape jar lives at `<config_dir>/agent-video/cookies.txt` and
is **not** file-configurable — it is managed by `agent-video cookie import`
and used automatically when the file exists and `from_browser` is unset.

### `[subtitles]`

| Key | Type | Default | Validation | Controls |
|-----|------|---------|-----------|----------|
| `preferred_langs` | array of strings | `["en", "zh"]` | non-empty list of non-empty prefixes | Which one of the subtitle languages that a site lists is downloaded. Prefix-matched (`"en"` claims `"en-US"`), first hit wins; no hit falls back to the first one listed, in alphabetical order. |

## Complete example

Every key set to its default value. Keys that default to *unset* (whisper
`api_key`, cookies `from_browser`) are shown commented out —
their default is absence. Path values use the Linux/XDG spelling; on other
platforms the same roles resolve to that platform's base directories.

```toml
[paths]
cache = "~/.cache/agent-video"
models = "~/.local/share/agent-video/models"
keep = "~/Downloads"

[cache]
max_bytes = 10737418240  # 10 GiB

[whisper]
# api_key unset by default; WHISPER_API_KEY overrides it at load time.
# api_key = "gsk_..."
api_url = "https://api.groq.com/openai/v1/audio/transcriptions"
# prompt unset by default: URL downloads derive one from the media title.
# Continuation-style vocabulary bias, not instructions.
# prompt = "本期课程讲解 Rust 的所有权、借用检查器与生命周期。"
# language unset by default: whisper auto-detects.
# language = "zh"

[download]
analysis_max_height = 480
max_bytes = 1073741824  # 1 GiB
sync_wait_seconds = 300

[budget]
max = 8
max_response_bytes = 8388608  # 8 MiB

[network]
allow_private_hosts = false

[cookies]
# from_browser unset by default (anonymous); the canonical jar under the
# config dir is used automatically when it exists.
# from_browser = "firefox"

[subtitles]
preferred_langs = ["en", "zh"]
```
