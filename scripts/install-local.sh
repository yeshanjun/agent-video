#!/usr/bin/env bash
# Local test installer for agent-video.
#
# Unlike the public installer (which pulls a prebuilt binary from npm /
# GitHub releases), this script builds agent-video from THIS checkout with
# `cargo` and installs the result — the binary is our own local artifact.
#
# Runs interactively by default (prompts for each choice); pass --yes or set
# the matching env vars for a fully non-interactive run (CI, re-installs).
#
# Choices:
#   * local ASR weights — off by default (a ~240 MB download). Recognition
#                         runs on the CPU, so there is no backend to pick
#                         and no GPU for the build to match. A static build
#                         has no local recognition.
#   * yt-dlp            — the site-URL source adapter; checked on PATH, offered.
#
# Env overrides (each also has a flag; flag wins):
#   AV_ASR=yes|no              AV_BIN_DIR=<dir>
#   AV_YTDLP=yes|no
#   AV_BUILD=dynamic|static    AV_ASSUME_YES=1
#   AV_INTEGRATE=yes|no        (copy skill + register the video MCP server,
#                               pointing every entry at the LOCAL binary)
#
# Other tools' config is changed only when you agree at a prompt, or with
# --integrate / AV_INTEGRATE=yes. An entry of the same name is never replaced.
#
# A file is replaced only when the record of an earlier install
# (~/.local/share/agent-video/local-install.sha256) proves that this installer
# wrote it and nobody changed it since. Any other file stays and is reported.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"

# ── defaults (env → flag can override) ───────────────────────────────────────
ASSUME_YES="${AV_ASSUME_YES:-0}"          # 1 = never prompt, take resolved values
INSTALL_ASR="${AV_ASR:-}"                  # yes|no|"" (ask)
INSTALL_YTDLP="${AV_YTDLP:-}"             # yes|no|"" (ask)
BIN_DIR="${AV_BIN_DIR:-$HOME/.local/bin}"
BUILD_MODE="${AV_BUILD:-dynamic}"          # dynamic|static
DATA="$HOME/.local/share/agent-video"      # the record and the pi package
REUSE_BINARY=""                            # --binary <path>: skip build
DO_BUILD=1                                 # --no-build: reuse the last build
DO_INTEGRATE="${AV_INTEGRATE:-}"           # yes|no|"" (ask): skill + MCP wiring

usage() {
  # The header block, however long it grows: every line up to the first
  # non-comment. A line range would silently spill into code the next time
  # the header is edited.
  sed -n '2,/^[^#]/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'
  cat <<'EOF'

Usage: scripts/install-local.sh [options]
  -y, --yes, --non-interactive
                            Never prompt; accept resolved defaults.
      --asr[=yes|no]        Install local ASR weights (default: ask / no).
      --yt-dlp[=yes|no]     Install yt-dlp (site URLs) if it is not on PATH.
      --bin-dir <dir>       Install directory (default: ~/.local/bin).
      --static | --dynamic  FFmpeg linkage (default: dynamic). Static is a
                            fully static Linux binary built in a container
                            (podman or docker).
      --no-build            Reuse the existing build for the chosen linkage.
      --binary <path>       Install this prebuilt local binary (no build).
      --integrate[=yes|no]  Copy the skill + register the `video` MCP server
                            into detected agents (pi/Claude/Codex/Cursor),
                            each pointed at the local binary (default: ask;
                            off without a person to ask).
  -h, --help                Show this help.
EOF
}

# ── arg parsing ──────────────────────────────────────────────────────────────
optval() { # split "--flag=value"; echo value or empty
  case "$1" in *=*) printf '%s' "${1#*=}";; *) printf '';; esac
}
while [ $# -gt 0 ]; do
  case "$1" in
    -y|--yes|--non-interactive) ASSUME_YES=1 ;;
    --asr|--asr=*) INSTALL_ASR="$(optval "$1")"; INSTALL_ASR="${INSTALL_ASR:-yes}" ;;
    --no-asr) INSTALL_ASR=no ;;
    --yt-dlp|--yt-dlp=*) INSTALL_YTDLP="$(optval "$1")"; INSTALL_YTDLP="${INSTALL_YTDLP:-yes}" ;;
    --no-yt-dlp) INSTALL_YTDLP=no ;;
    --bin-dir) BIN_DIR="$2"; shift ;;
    --bin-dir=*) BIN_DIR="$(optval "$1")" ;;
    --static) BUILD_MODE=static ;;
    --dynamic) BUILD_MODE=dynamic ;;
    --no-build) DO_BUILD=0 ;;
    --binary) REUSE_BINARY="$2"; DO_BUILD=0; shift ;;
    --binary=*) REUSE_BINARY="$(optval "$1")"; DO_BUILD=0 ;;
    --integrate|--integrate=*) DO_INTEGRATE="$(optval "$1")"; DO_INTEGRATE="${DO_INTEGRATE:-yes}" ;;
    --no-integrate) DO_INTEGRATE=no ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# ── ui helpers ───────────────────────────────────────────────────────────────
bold() { printf '\033[1m%s\033[0m\n' "$*"; }
info() { printf '  %s\n' "$*"; }
warn() { printf '\033[33mwarn:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# Whether a person is there to answer.
interactive() { [ "$ASSUME_YES" != 1 ] && [ -t 0 ]; }

# ask <prompt> <default yes|no> → returns 0 for yes; the default when nobody answers.
ask() {
  local prompt="$1" default="$2" reply
  interactive || { [ "$default" = yes ]; return; }
  local hint="[y/N]"; [ "$default" = yes ] && hint="[Y/n]"
  read -r -p "$prompt $hint " reply || { echo; return 1; }  # end of input is no answer
  reply="${reply:-$default}"
  case "$reply" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

# ── config file location (mirrors the `dirs` crate the binary uses) ──────────
config_file() {
  if [ -n "${AGENT_VIDEO_CONFIG:-}" ]; then
    printf '%s' "$AGENT_VIDEO_CONFIG"; return
  fi
  case "$OS" in
    Darwin) printf '%s' "$HOME/Library/Application Support/agent-video/config.toml" ;;
    *)      printf '%s' "${XDG_CONFIG_HOME:-$HOME/.config}/agent-video/config.toml" ;;
  esac
}

# ── what this installer may write ────────────────────────────────────────────
RECORD="$DATA/local-install.sha256"
NOT_OURS="which this installer did not write or which changed since"
RECORD_HEAD="# SHA-256 and path of each file that agent-video's scripts/install-local.sh wrote"

sha() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | cut -c1-64
}

# own <top> <rest>: whether the file <top><rest> may be written. It is missing,
# or it is as the record says. From <top> down, nothing may be a link.
own() {
  local p="$1$2"
  if [ -e "$p" ] || [ -L "$p" ]; then
    [ -f "$p" ] && [ ! -L "$p" ] && [ "$(sha "$p")  $p" = "$(
      P="$p" awk 'substr($0, 67) == ENVIRON["P"] { last = $0 } END { print last }' "$RECORD" 2>/dev/null
    )" ] || return 1
  fi
  while [ "$p" != "$1" ]; do
    p="${p%/*}"
    [ ! -L "$p" ] && { [ -d "$p" ] || [ ! -e "$p" ]; } || return 1
  done
}

# same <from> <to>: whether <to> needs no write, its right to run included.
same() { cmp -s "$1" "$2" && { [ ! -x "$1" ] || [ -x "$2" ]; }; }

# place <label> <from> <to>: install a file, or a directory with all its files.
# One file that is not ours, and nothing is written.
place() {
  local label="$1" from="$2" to="$3" files="" rest p tmp sum
  [ ! -d "$from" ] || files="$(cd "$from" && find . -type f | sed 's/^\.//')"
  while IFS= read -r rest; do
    if ! same "$from$rest" "$to$rest" && ! own "$to" "$rest"; then
      kept "$label" "$to$rest, $NOT_OURS" "$to"
      return 1
    fi
  done <<<"$files"
  while IFS= read -r rest; do
    p="$to$rest"
    same "$from$rest" "$p" && continue
    tmp=""
    sum="$(sha "$from$rest")" && mkdir -p "${p%/*}" && tmp="$(mktemp "$p.XXXXXX")" \
      && cp -p "$from$rest" "$tmp" && mv -f "$tmp" "$p" \
      && printf '%s  %s\n' "$sum" "$p" >> "$RECORD" \
      || { [ -z "$tmp" ] || rm -f "$tmp"; warn "$label: could not write $p"; return 1; }
  done <<<"$files"
}

# Report what is not this installer's to change.
kept() { # <label> <what> <what to remove>
  warn "$1: kept $2; to use this build, move or delete $3 and run the installer again"
}

# ── resolve choices ──────────────────────────────────────────────────────────
case "$BUILD_MODE" in
  static)
    [ "$OS" = Linux ] || die "--static builds a Linux binary; use --dynamic on $OS"
    BUILT_BIN="$ROOT/target/static/agent-video" ;;
  *) BUILT_BIN="$ROOT/target/release/agent-video" ;;
esac

bold "agent-video local installer  (${OS}/${ARCH}, build: ${BUILD_MODE})"
echo

# 1. local ASR weights. What a --binary can do, the build mode does not tell.
if [ "$BUILD_MODE" = static ] && [ -z "$REUSE_BINARY" ]; then
  [ "$INSTALL_ASR" != yes ] || die "a static build has no local recognition: use --dynamic, or drop --asr (AV_ASR)"
  INSTALL_ASR=unavailable
elif [ -z "$INSTALL_ASR" ]; then
  if ask "Install local ASR weights? (~240 MB, CPU recognition without an API key)" no; then
    INSTALL_ASR=yes
  else
    INSTALL_ASR=no
  fi
fi

# 2. yt-dlp
if command -v yt-dlp >/dev/null 2>&1; then
  INSTALL_YTDLP=no  # already present; nothing to do
elif [ -z "$INSTALL_YTDLP" ]; then
  INSTALL_YTDLP=no
  if ask "yt-dlp not found — install it (needed for site URLs)?" yes; then INSTALL_YTDLP=yes; fi
fi

# 3. platform integrations
if [ -z "$DO_INTEGRATE" ]; then
  if interactive && ask "Wire the skill + MCP server into your agents (pi/Claude/Codex/Cursor)?" yes; then
    DO_INTEGRATE=yes
  else
    DO_INTEGRATE=no
  fi
fi

echo
bold "Plan"
info "binary       : build from source (${BUILD_MODE})${REUSE_BINARY:+  [reuse: $REUSE_BINARY]}${DO_BUILD:+}"
[ "$DO_BUILD" = 0 ] && [ -z "$REUSE_BINARY" ] && info "binary       : reuse target/release/agent-video (--no-build)"
info "install to   : $BIN_DIR/agent-video"
info "local ASR    : $INSTALL_ASR"
info "yt-dlp       : $([ "$INSTALL_YTDLP" = yes ] && echo 'install' || (command -v yt-dlp >/dev/null 2>&1 && echo 'present' || echo 'skip'))"
info "integrations : $DO_INTEGRATE  (skill + MCP → local binary)"
info "config       : $(config_file)"
echo
ask "Proceed?" yes || { echo "aborted."; exit 0; }

# Everything that ends the install is checked before the build.
mkdir -p "$BIN_DIR" "$DATA"
BIN_DIR="$(cd "$BIN_DIR" && pwd)"  # other tools run it from their own directory
BIN="$BIN_DIR/agent-video"
case "$BIN" in *[\"\\]*|*$'\n'*) die "cannot write this path into a config: $BIN" ;; esac
if [ -e "$RECORD" ] || [ -L "$RECORD" ]; then
  [ -f "$RECORD" ] && [ ! -L "$RECORD" ] && [ "$(head -n 1 "$RECORD")" = "$RECORD_HEAD" ] \
    || die "$RECORD is not the record of this installer; move it away and run the installer again"
fi
own "$BIN" "" || { kept agent-video "$BIN, $NOT_OURS" "$BIN"; exit 1; }
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# ── build ────────────────────────────────────────────────────────────────────
BIN_SRC=""
if [ -n "$REUSE_BINARY" ]; then
  [ -x "$REUSE_BINARY" ] || die "not an executable: $REUSE_BINARY"
  BIN_SRC="$REUSE_BINARY"
elif [ "$DO_BUILD" = 0 ]; then
  BIN_SRC="$BUILT_BIN"
  [ -x "$BIN_SRC" ] || die "no prebuilt binary at $BIN_SRC — drop --no-build to build it"
else
  command -v cargo >/dev/null 2>&1 || die "cargo not found — install the Rust toolchain (https://rustup.rs)"
  bold "Building agent-video (${BUILD_MODE})..."
  if [ "$BUILD_MODE" = static ]; then
    ( cd "$ROOT" && ./scripts/build-static.sh )
  else
    ( cd "$ROOT" && cargo build --release -p agent-video )
  fi
  BIN_SRC="$BUILT_BIN"
  [ -x "$BIN_SRC" ] || die "build reported success but $BIN_SRC is missing"
fi

# ── install ──────────────────────────────────────────────────────────────────
{ [ -s "$RECORD" ] || echo "$RECORD_HEAD"; } >> "$RECORD"
install -m 0755 "$BIN_SRC" "$STAGE/agent-video"
place agent-video "$STAGE/agent-video" "$BIN" || exit 1
bold "Installed $BIN"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) warn "$BIN_DIR is not on PATH — add it, e.g.  export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac

# ── config.toml ──────────────────────────────────────────────────────────────
# Nothing to write. Which engine runs is discovered, not configured: a key
# in the environment selects the API, installed weights select local
# recognition, and neither is a decision this installer has to persist.
# The file stays the operator's to write.

# ── yt-dlp ───────────────────────────────────────────────────────────────────
# uv, pipx and brew keep their own environment and refuse to replace a yt-dlp
# that they did not install. pip would overwrite it, so it is not used.
# uv and pipx do replace a link whose target is missing, so a link stops them.
install_ytdlp() {
  local dir
  if command -v uv >/dev/null 2>&1; then
    dir="$(uv tool dir --bin)" && [ ! -L "$dir/yt-dlp" ] && uv tool install yt-dlp
  elif command -v pipx >/dev/null 2>&1; then
    dir="$(pipx environment --value PIPX_BIN_DIR)" && [ ! -L "$dir/yt-dlp" ] && pipx install yt-dlp
  elif command -v brew >/dev/null 2>&1; then brew install yt-dlp
  else return 1; fi
}
if [ "$INSTALL_YTDLP" = yes ]; then
  bold "Installing yt-dlp..."
  if ! install_ytdlp; then
    warn "could not install yt-dlp with uv, pipx or brew — install it yourself: https://github.com/yt-dlp/yt-dlp"
  elif ! command -v yt-dlp >/dev/null 2>&1; then
    warn "yt-dlp is not on PATH, the only place where agent-video looks; add its directory (usually ~/.local/bin)"
  fi
fi

# ── whisper weights ──────────────────────────────────────────────────────────
if [ "$INSTALL_ASR" = yes ]; then
  bold "Downloading local ASR weights..."
  "$BIN" install-asr
fi

# ── platform integrations (skill + MCP + pi extension) ───────────────────────
# Every wired surface points at the LOCAL binary ($BIN), not npm.

snippet() { # <label> <where> <text>
  warn "$1: not registered; if it has no MCP server \"video\" yet, add to $2:"
  printf '\n%s\n\n' "$3"
}

# swap <from> <to>: replace plain text in a stream.
swap() {
  FROM="$1" TO="$2" awk '{
    done = ""
    while ((at = index($0, ENVIRON["FROM"])) > 0) {
      done = done substr($0, 1, at - 1) ENVIRON["TO"]
      $0 = substr($0, at + length(ENVIRON["FROM"]))
    }
    print done $0
  }'
}

# The committed skill names the npm package; the installed one names $BIN.
copy_skill() { # <dest-skills-dir> <label>
  mkdir -p "$STAGE/skill"
  swap "npx -y @agent-video/cli" "$(printf %q "$BIN")" < "$ROOT/surfaces/skill/agent-video/SKILL.md" \
    | swap '"npx", "args": ["-y", "@agent-video/cli", ' "\"$BIN\", \"args\": [" > "$STAGE/skill/SKILL.md"
  ! place "$2" "$STAGE/skill" "$1/agent-video" || info "skill → $1/agent-video  ($2)"
}

# Add a `video` server (→ $BIN mcp) to a JSON mcpServers config. A config that
# is a link keeps the link. jq must give the file back as it was, apart from
# white space; else a rewrite would lose something (a comment, a double key).
mcp_merge_json() { # <config-file> <label>
  local cfg="$1" label="$2" file tmp=""
  [ -e "$cfg" ] || [ -L "$cfg" ] || ! command -v jq >/dev/null 2>&1 || echo '{}' > "$cfg" || true
  file="$(readlink -f "$cfg" 2>/dev/null)" || file=""
  if [ -f "$file" ] && jq -es 'length == 1 and (.[0] | type == "object")' "$file" >/dev/null 2>&1 \
     && [ "$(jq . "$file" | tr -d '[:space:]')" = "$(tr -d '[:space:]' < "$file")" ]; then
    if jq -e --arg bin "$BIN" '.mcpServers.video | .command == $bin and .args == ["mcp"]' "$file" >/dev/null 2>&1; then
      info "mcp: already in $cfg  ($label)"; return
    elif jq -e '.mcpServers | has("video")' "$file" >/dev/null 2>&1; then
      kept "$label" "the MCP server \"video\" in $cfg" "that entry"; return
    elif tmp="$(mktemp "$file.XXXXXX" 2>/dev/null)" && cp -p "$file" "$tmp" \
      && jq --arg bin "$BIN" '.mcpServers.video = {command: $bin, args: ["mcp"]}' "$file" 2>/dev/null > "$tmp" \
      && mv -f "$tmp" "$file"; then
      info "mcp → $cfg  ($label)"; return
    fi
    [ -z "$tmp" ] || rm -f "$tmp"
  fi
  snippet "$label" "$cfg under \"mcpServers\"" "  \"video\": { \"command\": \"$BIN\", \"args\": [\"mcp\"] }"
}

# Claude Code and Codex own their config files, so their commands are asked.
# `codex mcp add` replaces an entry: add only after the clear answer that there is none.
# claude keeps servers per directory too. The user scope serves every directory, and
# from / an entry of the current project does not hide that it is missing. codex is
# asked from here: a relative CODEX_HOME must name the same config for get and add.
mcp_add_cli() { # <claude|codex> <where to add by hand> <what>
  local out scope="" from=.
  [ "$1" != claude ] || { scope=user; from=/; }
  if out="$(cd "$from" && "$1" mcp get video 2>&1 </dev/null)"; then
    if [ "$(sed -n 's/^ *[Cc]ommand: *//p' <<<"$out")" = "$BIN" ]; then
      info "mcp: already registered  ($1)"
    else
      kept "$1" "the MCP server \"video\" in its config" "that entry"
    fi
  elif grep -q 'No MCP server' <<<"$out" && "$1" mcp add ${scope:+--scope "$scope"} video -- "$BIN" mcp </dev/null; then
    info "$1 mcp add video ✓"
  else
    snippet "$1" "$2" "$3"
  fi
}

# Build a LOCAL pi package whose video tool runs $BIN, with no npm and no
# network. Its path must stay: pi records it and loads the package in place.
install_pi_extension() {
  local pkg="$DATA/pi" settings="$HOME/.pi/agent/settings.json"
  if grep -qF 'npm:@agent-video/pi' "$settings" 2>/dev/null; then
    kept pi "the npm package @agent-video/pi in $settings, which has the same tool" "that entry"; return
  fi
  mkdir -p "$STAGE/pi/extensions"
  cp -R "$ROOT/surfaces/pi/lib" "$STAGE/pi/"
  swap 'process.env["AGENT_VIDEO_BIN"]' "process.env[\"AGENT_VIDEO_BIN\"] || \"$BIN\"" \
    < "$ROOT/surfaces/pi/extensions/video.ts" > "$STAGE/pi/extensions/video.ts"
  # No dependency: nothing for pi to fetch. It finds extensions/ by convention.
  echo '{ "name": "@agent-video/pi-local", "version": "0.0.0-local", "private": true }' > "$STAGE/pi/package.json"
  place pi "$STAGE/pi" "$pkg" || return 0
  if pi install "$pkg" </dev/null; then
    info "pi extension → $pkg  (binary: $BIN)"
  else
    warn "pi install $pkg failed; the skill path still works"
  fi
}

if [ "$DO_INTEGRATE" = yes ]; then
  echo
  bold "Platform integrations (all pointed at $BIN)"

  # pi — skill dir + a self-contained local extension wired to $BIN.
  if command -v pi >/dev/null 2>&1 || [ -d "$HOME/.pi" ]; then
    ask "pi: copy the skill?" yes && copy_skill "$HOME/.pi/agent/skills" pi
    if command -v pi >/dev/null 2>&1 \
       && ask "pi: install the video extension (wired to the local binary)?" yes; then
      install_pi_extension
    fi
  fi

  # Claude — skill dir + Claude Code MCP via the official CLI + Desktop config.
  if command -v claude >/dev/null 2>&1 || [ -d "$HOME/.claude" ]; then
    ask "Claude: copy the skill?" yes && copy_skill "$HOME/.claude/skills" claude
    if command -v claude >/dev/null 2>&1 \
       && ask "Claude Code: register MCP via 'claude mcp add'?" yes; then
      mcp_add_cli claude "Claude Code, with this command" "claude mcp add --scope user video -- $(printf %q "$BIN") mcp"
    fi
  fi
  case "$OS" in
    Darwin) CD_DESKTOP="$HOME/Library/Application Support/Claude/claude_desktop_config.json" ;;
    *)      CD_DESKTOP="${XDG_CONFIG_HOME:-$HOME/.config}/Claude/claude_desktop_config.json" ;;
  esac
  [ -d "$(dirname "$CD_DESKTOP")" ] && ask "Claude Desktop: register MCP server?" yes \
    && mcp_merge_json "$CD_DESKTOP" "Claude Desktop"

  # Cursor — JSON mcpServers.
  [ -d "$HOME/.cursor" ] && ask "Cursor: register MCP server?" yes \
    && mcp_merge_json "$HOME/.cursor/mcp.json" Cursor

  # Codex — skill dir + MCP via its own command.
  if [ -d "$HOME/.codex" ]; then
    ask "Codex: copy the skill?" yes && copy_skill "$HOME/.codex/skills" codex
    ask "Codex: register MCP server?" yes && mcp_add_cli codex "$HOME/.codex/config.toml" \
      "$(printf '[mcp_servers.video]\ncommand = "%s"\nargs = ["mcp"]' "$BIN")"
  fi
fi

echo
bold "Done."
info "Try:  $BIN process <video> -o out/"
if [ "$INSTALL_ASR" = yes ]; then
  info "Local transcription ready (SenseVoice on the CPU). Set WHISPER_API_KEY to prefer the API instead."
elif [ "$INSTALL_ASR" = unavailable ]; then
  info "Transcription: set WHISPER_API_KEY (Groq-compatible endpoint by default)."
else
  info "Transcription: API route — set WHISPER_API_KEY (Groq-compatible endpoint by default), or run 'agent-video install-asr' for local recognition."
fi
