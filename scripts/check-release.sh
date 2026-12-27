#!/usr/bin/env bash
# What a release needs beyond green CI: one version everywhere, and discovery
# surfaces that match the Rust tool schema. The first job of release.yml, and
# scripts/bump.sh before it commits. Changes nothing.
#
# Usage: scripts/check-release.sh [vX.Y.Z]    the tag to compare with, if any
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

crate="$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n1)"
[ -n "$crate" ] || { echo "error: no version in Cargo.toml" >&2; exit 1; }
status=0
same() { # <what> <version found>
    [ "$2" = "$crate" ] && return
    echo "error: $1 has version $2, Cargo.toml has $crate" >&2
    status=1
}
same "Cargo.lock" "$(sed -n '/^name = "agent-video"$/{n;s/^version = "\(.*\)"$/\1/p;}' Cargo.lock)"
same "packages/harness/package.json" "$(bun -p 'require("./packages/harness/package.json").version')"
same "bun.lock" "$(sed -n '/"name": "@agent-video\/cli"/{n;s/.*"version": "\(.*\)".*/\1/p;}' bun.lock)"
same "surfaces/pi/package.json" "$(bun -p 'require("./surfaces/pi/package.json").version')"
same "@agent-video/cli in surfaces/pi/package.json" \
    "$(bun -p 'require("./surfaces/pi/package.json").dependencies["@agent-video/cli"]')"
[ $# -eq 0 ] || same "the tag $1" "${1#v}"
[ "$status" = 0 ] || exit 1

out="$(env -u UPDATE_SURFACES cargo test --locked -p agent-video-harness --no-default-features --lib \
    pinned_surface_schema_is_current)" || { echo "$out" >&2; exit 1; }
# A filter that matches no test passes too.
grep -q '^test result: ok. 1 passed' <<<"$out" || {
    echo "error: the test pinned_surface_schema_is_current did not run" >&2
    exit 1
}
bun scripts/gen-surfaces.ts --check
echo "release check passed: $crate"
