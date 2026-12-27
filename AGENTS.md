# Working on agent-video

`README.md` says what this is and which crate holds what. This page is what the code does not tell you.

## Build and test
Needs Rust stable, a linker, pkg-config, libclang, the FFmpeg dev libraries and the `ffmpeg` command (package names: `.github/workflows/ci.yml`), and Bun for the generated files. The first build also downloads sherpa-onnx.

One test, then the whole check that CI runs (`cargo test` takes about 7 minutes on 4 cores):

    AV_REQUIRE_MEDIA_TESTS=1 cargo test --test real_media black_lead_in_and_tail_take_no_cells
    cargo test -p agent-video-harness --lib schema::

    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
    AV_REQUIRE_MEDIA_TESTS=1 cargo test
    bun run gen:surfaces --check
    bun test ./scripts ./surfaces

- Without `AV_REQUIRE_MEDIA_TESTS`, a media test passes without running when `ffmpeg` is missing. A filter that matches nothing passes too: look at the `running N tests` lines.
- A new combination of `-p` and features builds many dependencies again, for some minutes.
- Tests need no key, model or website. They listen on localhost and keep synthesized videos in the temp directory.
- To try a change, `cargo build`, then run `target/debug/agent-video` with `HOME` set to a temporary directory: it reads the user's config and writes the user's cache. `npx @agent-video/cli` runs the published version, not yours.

## Add or change an argument of the `video` tool
In `crates/harness/src`, in this order:
1. `schema.rs`: `VideoArgs` and `bare`, the combinations that `intent` refuses (`RAW_EXCLUSIVE` too), the `Intent` or `GridSpec` that carries the value, and `video_input_schema`, whose texts the model reads. The messages that list arguments by name are written by hand.
2. `mcp/wire.rs`: `coerce_args` parses by hand and names the right form in its error. It must also refuse a value that core would refuse: `minimum` in the schema checks nothing, and an error of core about its arguments reaches the model as `internal`, a bug of ours.
3. `plan.rs`: `decide` picks core's `extract` for a short window without an explicit `strategy`, and `process` for everything else. An argument for grids must reach both. `look.rs` holds the core flags that both take.
4. `mcp/live.rs`: `start` builds the call that gets a live capture. `..VideoArgs::bare(..)` there drops a new argument without an error; extend the test `a_pending_capture_is_had_by_the_call_that_it_names`.
5. `crates/cli/src/main.rs`: `watch` offers the same choice as a flag and builds a `GridSpec`.
6. `docs/protocol.md`, then the generated files.

Unit tests replace core with a fake that records arguments and accepts any. Run `watch` once over a short and once over a long window: only a real run shows that core takes the flag.

## Generated files
The Rust schema gives `surfaces/video.schema.json`; that and the version in `packages/harness/package.json` give both `SKILL.md` files, the plugin manifests, and `lib/schema.ts` and `package.json` in `surfaces/pi`. Change the source, run both, and commit the result:

    UPDATE_SURFACES=1 cargo test -p agent-video-harness --lib pinned_surface_schema_is_current
    bun run gen:surfaces

Text of the skill outside the parameters is in `scripts/gen-surfaces.ts`. The rest of `surfaces/pi` is written by hand.

## Media, downloads, cache
- Two rules look alike: in `crates/core/src`, `pipeline/blank.rs` drops black frames; `score.rs` and `pipeline/chunk.rs` only keep a dark frame out of a large cell. Test a change through `process` and `extract`. Sample videos come from `crates/core/tests/support/fixtures.rs`.
- For a site, yt-dlp runs once for the probe and once for the video; an analysis copy whose video lists a usable subtitle track takes a third run for that track. When the same URL must give another file than before, raise `RECIPE_VERSION` in `crates/harness/src/fetch.rs`; else the cache goes on with the old one. The same goes for a cached probe and `PROBE_DOC_VERSION` in `mcp/probe_cache.rs`.
- Before you write a file that processes share, read `docs/shared-cache.md` and name the pattern in the module doc.

## Commit and release
- `bun install` turns on the hooks in `.githooks`. They check formatting and doc links, and change nothing.
- `scripts/install-local.sh` installs into the real home directory. Use it only when the user wants that.
- A release is `scripts/bump.sh`, which commits and tags, then a push of the tag. Before the tag, start the `release` workflow by hand on `main`: it builds every platform and publishes nothing. Only the maintainer releases.
