// SPDX-License-Identifier: Apache-2.0
//! Calls through the built program, where the answer to one call decides what
//! the next one gets. The transcription API is a peer on localhost.

#[allow(dead_code)]
#[path = "../../core/tests/support/fixtures.rs"]
mod fixtures;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

const SILENCE: &str = r#"{"text":"","segments":[]}"#;
const SPEECH: &str = r#"{"text":"hello","segments":[{"start":1,"end":2,"text":"hello"}]}"#;

/// A home of its own, with a transcription API that answers what a test says.
struct Host {
    home: PathBuf,
    api: Arc<Mutex<(&'static str, usize)>>,
}

impl Host {
    /// `config` is added to the configuration file.
    fn new(tag: &str, config: &str) -> Self {
        let home = std::env::temp_dir().join(format!("av-calls-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).expect("home");
        let listener = TcpListener::bind("127.0.0.1:0").expect("local API");
        let url = format!("http://{}/", listener.local_addr().expect("address"));
        std::fs::write(
            home.join("config.toml"),
            format!("[whisper]\napi_key = \"test\"\napi_url = \"{url}\"\n{config}"),
        )
        .expect("config");
        let host = Host {
            home,
            api: Arc::new(Mutex::new((SILENCE, 0))),
        };
        let api = Arc::clone(&host.api);
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let mut api = api.lock().expect("API");
                api.1 += 1;
                transcription(socket.expect("connection"), api.0);
            }
        });
        host
    }

    fn answer_with(&self, reply: &'static str) {
        self.api.lock().expect("API").0 = reply;
    }

    fn uploads(&self) -> usize {
        self.api.lock().expect("API").1
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_agent-video"));
        command
            .env("HOME", &self.home)
            .env("XDG_CACHE_HOME", self.home.join("cache"))
            .env("XDG_CONFIG_HOME", self.home.join("config"))
            .env("XDG_DATA_HOME", self.home.join("data"))
            .env("AGENT_VIDEO_CONFIG", self.home.join("config.toml"))
            .env_remove("WHISPER_API_KEY");
        command
    }

    fn cli(&self, args: &[&str], media: &Path) -> Output {
        let mut command = self.command();
        command.arg(args[0]).arg(media).args(&args[1..]);
        command.output().expect("the program runs")
    }

    fn server(&self) -> Server {
        let mut child = self
            .command()
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the server starts");
        let replies = BufReader::new(child.stdout.take().expect("stdout"));
        let mut server = Server { child, replies };
        server.send(
            json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
                "protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            }}),
        );
        server.receive();
        server.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        server
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

/// Read one upload, answer it with `reply`.
fn transcription(mut socket: TcpStream, reply: &str) {
    let mut reader = BufReader::new(&mut socket);
    let mut length = 0;
    for line in reader.by_ref().lines() {
        let line = line.expect("header");
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().expect("length");
        }
    }
    reader.read_exact(&mut vec![0; length]).expect("upload");
    write!(
        socket,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    )
    .expect("reply");
}

/// `agent-video mcp` on stdio.
struct Server {
    child: Child,
    replies: BufReader<std::process::ChildStdout>,
}

impl Server {
    fn send(&mut self, message: Value) {
        let stdin = self.child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{message}").expect("send");
    }

    fn receive(&mut self) -> Value {
        let mut line = String::new();
        self.replies.read_line(&mut line).expect("reply");
        serde_json::from_str(&line).expect("one JSON message per line")
    }

    /// The text of a successful `video` call, or that of a failed one as `Err`.
    fn video(&mut self, media: &Path, args: Value) -> Result<String, String> {
        self.view(media, args).map(|(text, _)| text)
    }

    /// As [`Server::video`], with the pictures of the answer in base64.
    fn view(&mut self, media: &Path, mut args: Value) -> Result<(String, Vec<String>), String> {
        args["source"] = json!(media);
        self.send(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "video", "arguments": args}}));
        let result = self.receive()["result"].take();
        let text = result["content"][0]["text"].as_str().expect("text").into();
        match result["isError"].as_bool() {
            Some(true) => Err(text),
            _ => {
                let blocks = result["content"].as_array().expect("content").iter();
                let pictures = blocks.filter(|block| block["type"] == "image");
                let data = pictures.map(|block| block["data"].as_str().expect("base64").into());
                Ok((text, data.collect()))
            }
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn a_grid_offers_a_transcription_that_watch_can_use() {
    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("watch", "");
    host.answer_with(SPEECH);
    let mut server = host.server();
    let (text, grids) = server
        .view(&talk.media, json!({"from": 1, "until": 3}))
        .expect("a window");
    assert_eq!(grids.len(), 1);
    assert!(text.contains("segment 00:01-00:03"), "{text}");
    let (_, hint) = text
        .split_once("call again with ")
        .expect("transcription hint");
    let call: Value = serde_json::Deserializer::from_str(hint)
        .into_iter()
        .next()
        .expect("a call")
        .expect("JSON");
    assert_eq!(call["source"], json!(talk.media));
    let reply = server
        .video(&talk.media, call)
        .expect("the suggested call works");
    let body: Value = serde_json::from_str(&reply).expect("transcript");
    assert_eq!(body["transcript"], "00:01 hello");

    let watch = |args: &[&str]| {
        let out = host.home.join("out");
        host.cli(
            &[&["watch", "-o", out.to_str().expect("utf-8")], args].concat(),
            &talk.media,
        )
    };
    let all = watch(&["--strategy", "adaptive"]);
    assert!(all.status.success(), "{all:?}");
    let whole: Value = serde_json::from_slice(&all.stdout).expect("metadata");
    assert_eq!(whole["duration"], 4.0);
    assert_eq!(whole["grids"][0]["subtitles"], "00:01 hello");
    let clip = watch(&["--from", "-2", "--look", "read_text"]);
    assert!(clip.status.success(), "{clip:?}");
    let window: Value = serde_json::from_slice(&clip.stdout).expect("metadata");
    assert_eq!(window["range"], json!([2.0, 4.0]));
    assert_eq!(window["settings"]["quality"], "high");
    assert_eq!(host.uploads(), 1);

    let invalid = watch(&["--from", "-2", "--strategy", "keyframes"]);
    assert!(!invalid.status.success(), "{invalid:?}");
    assert!(
        String::from_utf8_lossy(&invalid.stderr).contains("strategy"),
        "{invalid:?}"
    );
}

#[test]
fn a_video_without_speech_stays_viewable_and_is_transcribed_once() {
    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("silent", "");
    let mut server = host.server();
    for _ in 0..2 {
        let answer = server.video(&talk.media, json!({"want": "transcript"}));
        let body: Value = serde_json::from_str(&answer.expect("an answer")).expect("a body");
        assert_eq!(body["transcript"], "");
        let guidance = body["guidance"].as_str().expect("guidance");
        assert!(guidance.contains("No speech found"), "{guidance}");
        assert!(!guidance.contains("rides along"), "{guidance}");
    }
    assert_eq!(host.uploads(), 1, "the second answer comes from the cache");

    let grids = server
        .video(
            &talk.media,
            json!({"raw":"extract --range 0-4 --max-edge 512"}),
        )
        .expect("grids");
    assert!(!grids.contains("whisper"), "{grids}");
    let plan = server.video(&talk.media, json!({"want": "plan"}));
    let plan: Value = serde_json::from_str(&plan.expect("a plan")).expect("a body");
    assert_eq!(plan["probe"]["subtitles"], json!([]));
    assert!(!plan.to_string().contains("\"want\":\"transcript\""));

    let out = host.home.join("out");
    let watch = host.cli(&["watch", "-o", out.to_str().expect("utf-8")], &talk.media);
    assert!(watch.status.success(), "{watch:?}");
}

#[test]
fn a_transcription_that_failed_is_not_cached() {
    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("no-segments", "");
    let mut server = host.server();
    let replies = [
        r#"{"text":"real speech"}"#,
        r#"{"text":"real speech","segments":[]}"#,
        "{}",
        // Times that leave nothing after rounding, or lie past the sound.
        r#"{"text":"hello","segments":[{"text":"hello","start":1,"end":1}]}"#,
        r#"{"segments":[{"text":"hello","start":1.001,"end":1.004}]}"#,
        r#"{"text":"hello","segments":[{"text":"hello","start":100,"end":101}]}"#,
    ];
    for reply in replies {
        host.answer_with(reply);
        let error = server.video(&talk.media, json!({"want": "transcript"}));
        let error = error.expect_err("text without times is no transcript");
        assert!(error.contains("verbose_json"), "{error}");
    }
    host.answer_with(SPEECH);
    let answer = server.video(&talk.media, json!({"want": "transcript"}));
    assert!(answer.expect("a transcript").contains("00:01 hello"));
    let uploads = replies.len() + 1;
    assert_eq!(host.uploads(), uploads, "no failure left a transcript");
    let grids = server
        .video(
            &talk.media,
            json!({"raw":"extract --range 0-4 --max-edge 512"}),
        )
        .expect("grids");
    assert!(grids.contains("00:01 hello"), "{grids}");
}

#[test]
fn a_cached_transcript_is_sent_again_only_when_it_is_damaged() {
    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("cached", "");
    host.answer_with(SPEECH);
    let mut server = host.server();
    let ask = json!({"want": "transcript"});
    server.video(&talk.media, ask.clone()).expect("speech");
    let dir = host.home.join("cache/agent-video/transcripts");
    let entries = std::fs::read_dir(dir).expect("transcripts");
    let cached: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    let [cached] = &cached[..] else {
        panic!("one transcript: {cached:?}");
    };
    let name = cached.file_name().and_then(|n| n.to_str()).expect("name");

    // A directory in its place cannot be read, whoever runs the test.
    std::fs::remove_file(cached).expect("clear");
    std::fs::create_dir(cached).expect("unreadable entry");
    let error = server.video(&talk.media, ask.clone());
    let error = error.expect_err("it cannot be read");
    assert!(
        error.contains(name) && error.contains("environment"),
        "{error}"
    );
    let run = host.cli(&["transcript"], &talk.media);
    assert!(!run.status.success(), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains(name));
    for args in [
        json!({"raw": "extract --range 0-4 --max-edge 512"}),
        json!({"want": "plan"}),
    ] {
        let view = server.video(&talk.media, args).expect("a view goes on");
        assert!(view.contains(name), "{view}");
        assert!(
            !view.contains("generate a whisper"),
            "no such offer: {view}"
        );
    }
    assert_eq!(host.uploads(), 1, "what cannot be read is not sent again");
    std::fs::remove_dir(cached).expect("clear");

    std::fs::write(cached, "1\n00:00:01,0").expect("damage it");
    let answer = server.video(&talk.media, ask.clone());
    assert!(answer.expect("speech").contains("00:01 hello"));
    assert_eq!(host.uploads(), 2);

    // What an older version wrote for silence.
    std::fs::write(cached, "").expect("silence");
    let answer = server.video(&talk.media, ask);
    assert!(answer.expect("an answer").contains("No speech found"));
    let run = host.cli(&["transcript"], &talk.media);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(host.uploads(), 2);
}

#[test]
fn the_cli_checks_the_window_before_it_uploads() {
    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("window", "");
    host.answer_with(SPEECH);
    for window in [
        &["--from", "100"][..],
        &["--from", "1m2s"],
        &["--from", "3", "--until", "1"],
    ] {
        let run = host.cli(&[&["transcript"], window].concat(), &talk.media);
        assert_eq!(run.status.code(), Some(1), "{run:?}");
    }
    let mut server = host.server();
    for window in [json!({"from": 100}), json!({"from": 3, "until": 1})] {
        let mut args = window.clone();
        args["want"] = json!("transcript");
        let error = server.video(&talk.media, args);
        assert!(error.expect_err("a bad window").contains("bad_input"));
    }
    assert_eq!(
        host.uploads(),
        0,
        "nothing leaves the host for a bad window"
    );

    let run = host.cli(&["transcript", "--until", "99"], &talk.media);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "00:01 hello\n");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("note: until clamped"), "{stderr}");
}

#[test]
fn the_pages_of_a_long_answer_hold_every_subtitle() {
    let Some(talk) = fixtures::fixed_gop(16.0, 2, 2) else {
        return;
    };
    // One grid per answer, whatever its size.
    let host = Host::new("pages", "[budget]\nmax_response_bytes = 1\n");
    let media = host.home.join("v.mp4");
    std::fs::copy(talk.media, &media).expect("copy beside subtitles");
    // Three a second, so that some lie wholly between two sampled frames.
    let srt: String = (0..48)
        .map(|i| {
            let at = |ms: u32| format!("00:00:{:02},{:03}", ms / 1000, ms % 1000);
            format!(
                "{}\n{} --> {}\ncue {i};\n\n",
                i + 1,
                at(i * 333),
                at(i * 333 + 300)
            )
        })
        .collect();
    std::fs::write(media.with_extension("srt"), srt).expect("subtitles");

    let mut server = host.server();
    let args = json!({"raw":"process --chunk-seconds 8 --max-edge 768 --base-fps 1"});
    let first = server.video(&media, args).expect("two grids, one fits");
    assert!(!first.contains("last frame shown"), "{first}");
    assert!(!first.contains("no later page"), "{first}");
    let from = first
        .split_once("Call again with from: ")
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .expect("a next page");
    let last = server
        .video(&media, json!({"from": from}))
        .expect("the rest");
    assert!(!last.contains("Call again with from: "), "{last}");
    let both = format!("{first}\n{last}");
    for i in 0..48 {
        assert!(both.contains(&format!("cue {i};")), "lost cue {i}: {both}");
    }
}

/// Mean brightness of a JPEG in base64, 0 to 255.
fn brightness(jpeg: &str, host: &Host) -> f64 {
    use base64::Engine as _;
    let file = host.home.join("picture.jpg");
    let jpeg = base64::engine::general_purpose::STANDARD.decode(jpeg);
    std::fs::write(&file, jpeg.expect("base64")).expect("picture");
    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg.args(["-v", "error", "-i"]).arg(file);
    ffmpeg.args(["-f", "rawvideo", "-pix_fmt", "gray", "-"]);
    let pixels = ffmpeg.output().expect("ffmpeg").stdout;
    assert!(!pixels.is_empty(), "no picture");
    pixels.iter().map(|&p| f64::from(p)).sum::<f64>() / pixels.len() as f64
}

#[test]
fn a_still_that_did_not_fit_is_named_with_a_window_that_shows_it() {
    let host = Host::new("stills", "[budget]\nmax_response_bytes = 1\n");
    let mut server = host.server();
    let raw = "process --chunk-seconds 5 --max-edge 512";
    let quick = "process --chunk-seconds 0.6 --base-fps 10 --max-edge 512";
    for (parts, raw, span, window) in [
        ((2.0, 12.0, 4.0), raw, "00:02 to 00:13", Some((3, 8))),
        ((1.0, 12.0, 4.0), raw, "00:01 to 00:12", Some((2, 7))),
        ((4.0, 8.0, 0.0), raw, "00:04 to 00:11", Some((5, 10))),
        ((1.6, 0.8, 1.6), quick, "00:02 to 00:02", None),
    ] {
        let Some(film) = fixtures::black_between(parts.0, parts.1, parts.2) else {
            return;
        };
        let (text, pictures) = server
            .view(&film.media, json!({ "raw": raw }))
            .expect("one grid");
        assert!(
            brightness(&pictures[0], &host) > 50.0,
            "the still was dropped"
        );
        let named = format!("The sampled frames looked alike from {span}");
        let Some((from, until)) = window else {
            assert!(text.contains(&(named + ". ")), "{text}");
            continue;
        };
        let call =
            format!("; to see one, call with only from: 00:{from:02}, until: 00:{until:02}.");
        assert!(text.contains(&(named + &call)), "{text}");
        let (text, pictures) = server
            .view(&film.media, json!({"from": from, "until": until}))
            .expect("the still");
        assert_eq!(pictures.len(), 1, "{text}");
        assert!(brightness(&pictures[0], &host) < 5.0, "it is black: {text}");
    }
}

/// How often a transcript in `dir` was looked up since the last call: each hit
/// opens it once to write, for its age, and nothing else does.
#[cfg(target_os = "linux")]
fn lookups(watch: &mut std::fs::File) -> usize {
    let mut events = [0; 65536];
    let length = watch.read(&mut events).unwrap_or(0);
    let mut rest = &events[..length];
    let mut count = 0;
    while !rest.is_empty() {
        let field = |at: usize| u32::from_ne_bytes(rest[at..at + 4].try_into().expect("4 bytes"));
        count += usize::from(field(4) & libc::IN_CLOSE_WRITE != 0);
        rest = &rest[16 + field(12) as usize..];
    }
    count
}

#[cfg(target_os = "linux")]
#[test]
fn a_call_reads_a_cached_transcript_once() {
    use std::os::fd::FromRawFd;
    use std::os::unix::ffi::OsStrExt;

    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("reads", "");
    host.answer_with(SPEECH);
    let mut server = host.server();
    server
        .video(&talk.media, json!({"want": "transcript"}))
        .expect("speech");
    let dir = host.home.join("cache/agent-video/transcripts");
    let dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).expect("no NUL");
    // Reads and writes are both watched: equal events in a row count as one.
    let events = libc::IN_CLOSE_WRITE | libc::IN_CLOSE_NOWRITE;
    // SAFETY: `dir` is a C string that outlives the call, and the descriptor,
    // which is checked, goes to `File` alone.
    let mut watch = unsafe {
        let fd = libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC);
        assert!(fd >= 0 && libc::inotify_add_watch(fd, dir.as_ptr(), events) >= 0);
        std::fs::File::from_raw_fd(fd)
    };
    for want in ["plan", "transcript", "grids", "audio"] {
        server
            .video(&talk.media, json!({"want": want}))
            .expect(want);
        assert_eq!(lookups(&mut watch), 1, "{want}");
    }
    assert_eq!(host.uploads(), 1);
}

#[test]
fn an_answer_that_ends_early_says_how_to_check_the_end() {
    let (Some(still), Some(held), Some(talk)) = (
        fixtures::small_late_change(),
        fixtures::revisited_static_scene(false),
        fixtures::h264_talk(6.0),
    ) else {
        return;
    };
    let host = Host::new("end", "");
    let mut server = host.server();
    let mut grids = |media: &Path, args: Value| server.video(media, args).expect("grids");
    let quiet = |text: &str| text.contains("the last frame shown is at ");

    let text = grids(&still.media, json!({"raw":"process --max-edge 512"}));
    assert!(text.contains("call again with only from: -2."), "{text}");
    let part = grids(&still.media, json!({"until": 17}));
    assert!(part.contains("only from: 00:15, until: 00:17."), "{part}");

    // `extract` names its own window; one past the end stops at the end.
    let whole = grids(
        &still.media,
        json!({"raw":"extract --range 0-18 --max-edge 512"}),
    );
    assert!(whole.contains("only from: -2."), "{whole}");
    let past = grids(
        &still.media,
        json!({"raw":"extract --range 0-99 --max-edge 512"}),
    );
    assert!(past.contains("this window goes on to 00:18"), "{past}");
    let part = grids(
        &still.media,
        json!({"raw":"extract --range 0-17 --max-edge 512"}),
    );
    assert!(part.contains("only from: 00:15, until: 00:17."), "{part}");

    // The held picture is one entry for its whole stretch.
    let stretch = grids(&held.media, json!({}));
    assert!(stretch.contains("layout STATIC"), "{stretch}");
    assert!(quiet(&stretch), "{stretch}");

    let text = grids(&talk.media, json!({"raw":"process --max-edge 768"}));
    assert!(!quiet(&text), "{text}");

    let out = host.home.join("out");
    let watch = host.cli(&["watch", "-o", out.to_str().expect("utf-8")], &still.media);
    let stderr = String::from_utf8_lossy(&watch.stderr);
    assert!(quiet(&stderr), "{stderr}");
}
