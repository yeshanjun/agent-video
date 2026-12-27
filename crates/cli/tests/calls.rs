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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

const SILENCE: &str = r#"{"text":"","segments":[]}"#;
const SPEECH: &str = r#"{"text":"hello","segments":[{"start":1,"end":2,"text":"hello"}]}"#;

/// A home of its own, with a transcription API that answers what a test says.
struct Host {
    home: PathBuf,
    reply: Arc<Mutex<&'static str>>,
    uploads: Arc<AtomicUsize>,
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
            reply: Arc::new(Mutex::new(SILENCE)),
            uploads: Arc::default(),
        };
        let (reply, uploads) = (Arc::clone(&host.reply), Arc::clone(&host.uploads));
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let body = *reply.lock().expect("reply");
                transcription(socket.expect("connection"), body);
                uploads.fetch_add(1, Ordering::SeqCst);
            }
        });
        host
    }

    fn answer_with(&self, reply: &'static str) {
        *self.reply.lock().expect("reply") = reply;
    }

    fn uploads(&self) -> usize {
        self.uploads.load(Ordering::SeqCst)
    }

    /// A copy of `media` that a test can put a subtitle file beside.
    fn copy(&self, media: &Path) -> PathBuf {
        let copy = self.home.join("v.mp4");
        std::fs::copy(media, &copy).expect("copy");
        copy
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
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("header");
        match line.trim_end().split_once(':') {
            Some((name, value)) if name.eq_ignore_ascii_case("content-length") => {
                length = value.trim().parse().expect("length");
            }
            Some(_) => {}
            None if line.trim_end().is_empty() => break,
            None => {}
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
    fn video(&mut self, media: &Path, mut args: Value) -> Result<String, String> {
        args["source"] = json!(media);
        self.send(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "video", "arguments": args}}));
        let result = self.receive()["result"].take();
        let text = result["content"][0]["text"].as_str().expect("text").into();
        match result["isError"].as_bool() {
            Some(true) => Err(text),
            _ => Ok(text),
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

    let grids = server.video(&talk.media, json!({})).expect("grids");
    assert!(!grids.contains("whisper"), "{grids}");
    let plan = server.video(&talk.media, json!({"want": "plan"}));
    let plan: Value = serde_json::from_str(&plan.expect("a plan")).expect("a body");
    assert_eq!(plan["probe"]["subtitles"], json!([]));
    assert!(!plan.to_string().contains("\"want\":\"transcript\""));

    let watch = host.cli(
        &[
            "watch",
            "-o",
            host.home.join("out").to_str().expect("utf-8"),
        ],
        &talk.media,
    );
    assert!(watch.status.success(), "{watch:?}");
}

#[test]
fn a_transcription_that_failed_is_not_cached() {
    let Some(talk) = fixtures::h264_talk(4.0) else {
        return;
    };
    let host = Host::new("no-segments", "");
    let mut server = host.server();
    for reply in [
        r#"{"text":"real speech"}"#,
        r#"{"text":"real speech","segments":[]}"#,
        "{}",
    ] {
        host.answer_with(reply);
        let error = server.video(&talk.media, json!({"want": "transcript"}));
        let error = error.expect_err("text without times is no transcript");
        assert!(error.contains("verbose_json"), "{error}");
    }
    host.answer_with(SPEECH);
    let answer = server.video(&talk.media, json!({"want": "transcript"}));
    assert!(answer.expect("a transcript").contains("00:01 hello"));
    assert_eq!(host.uploads(), 4, "no failure left a transcript behind");
    let grids = server.video(&talk.media, json!({})).expect("grids");
    assert!(grids.contains("00:01 hello"), "{grids}");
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
    let Some(talk) = fixtures::fixed_gop(80.0, 2, 2) else {
        return;
    };
    // One grid per answer, whatever its size.
    let host = Host::new("pages", "[budget]\nmax_response_bytes = 1\n");
    let media = host.copy(&talk.media);
    // Three a second, so that some lie wholly between two sampled frames.
    let srt: String = (0..240)
        .map(|i| {
            let at = |ms: u32| {
                format!(
                    "00:{:02}:{:02},{:03}",
                    ms / 60_000,
                    ms / 1000 % 60,
                    ms % 1000
                )
            };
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
    let mut pages = Vec::new();
    let mut args = json!({});
    loop {
        let page = server.video(&media, args).expect("a page");
        let next = page
            .split_once("Call again with from: ")
            .and_then(|(_, rest)| rest.split(' ').next().map(str::to_owned));
        assert!(!page.contains("last frame shown"), "{page}");
        pages.push(page);
        match next {
            Some(from) => args = json!({ "from": from }),
            None => break,
        }
        assert!(pages.len() < 6, "the pages move forward: {pages:?}");
    }
    assert!(pages.len() > 1, "the first answer drops a grid");
    let missing: Vec<u32> = (0..240)
        .filter(|i| !pages.iter().any(|page| page.contains(&format!("cue {i};"))))
        .collect();
    assert!(missing.is_empty(), "cues on no page: {missing:?}");
}

#[test]
fn an_answer_that_ends_early_says_how_to_check_the_end() {
    let (Some(still), Some(held), Some(talk)) = (
        fixtures::small_late_change(),
        fixtures::revisited_static_scene(false),
        fixtures::h264_talk(12.0),
    ) else {
        return;
    };
    let host = Host::new("end", "");
    let mut server = host.server();
    let mut grids = |media: &Path, args: Value| server.video(media, args).expect("grids");
    let quiet = |text: &str| text.contains("the last frame shown is at ");

    for args in [json!({}), json!({"strategy": "uniform"})] {
        let text = grids(&still.media, args);
        assert!(text.contains("call again with only from: -2."), "{text}");
    }
    let part = grids(&still.media, json!({"until": 17}));
    assert!(part.contains("only from: 00:15, until: 00:17."), "{part}");

    // The held picture is one entry for its whole stretch.
    let stretch = grids(&held.media, json!({}));
    assert!(stretch.contains("layout STATIC"), "{stretch}");
    assert!(quiet(&stretch), "{stretch}");

    for args in [
        json!({"look": "read_text"}),
        json!({"strategy": "keyframes"}),
    ] {
        let text = grids(&talk.media, args);
        assert!(!quiet(&text), "{text}");
    }

    let out = host.home.join("out");
    let watch = host.cli(&["watch", "-o", out.to_str().expect("utf-8")], &still.media);
    let stderr = String::from_utf8_lossy(&watch.stderr);
    assert!(quiet(&stderr), "{stderr}");
}
