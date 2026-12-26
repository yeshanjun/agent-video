// SPDX-License-Identifier: Apache-2.0
//! [`media::open_input`] opens files that hold their own media and nothing
//! else. A playlist, a manifest or a stream description names media stored
//! somewhere else; it must fail to open, and nothing it names may be
//! touched on the way.

// The support module is shared between test binaries; each uses its own
// subset, so unused items are expected here.
#[allow(dead_code)]
mod support;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use agent_video_core::error::{Error, ErrorCode};
use agent_video_core::media::{self, Stop};
use agent_video_core::source::Source;

macro_rules! require_fixture {
    ($e:expr) => {
        match $e {
            Some(fx) => fx,
            None => {
                eprintln!("skipping: no ffmpeg CLI on PATH");
                return;
            }
        }
    };
}

fn open(source: &str) -> Result<(), Error> {
    media::open_input(&Source::classify(source), &Stop::new(), &[]).map(|_| ())
}

fn open_file(path: &Path) -> Result<(), Error> {
    open(path.to_str().expect("test path is utf-8"))
}

/// Assert `result` is the refusal of an input that is not a media file,
/// with the way out.
fn assert_refused(result: Result<(), Error>, what: &str) {
    let err = result.expect_err(&format!("{what} must not open"));
    assert_eq!(err.code, ErrorCode::InputCorrupt, "{what}: {err}");
    assert!(
        err.reason
            .contains("still images such as jpg and png, do not"),
        "{what}: says what does not open: {err}"
    );
    assert!(
        err.reason.contains("Save a stream as one file first"),
        "{what}: says what to do instead: {err}"
    );
}

/// A one-segment HLS playlist whose segment is `segment`.
fn hls_playlist(segment: &str) -> String {
    format!(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:6\n#EXT-X-MEDIA-SEQUENCE:0\n\
         #EXTINF:6.0,\n{segment}\n#EXT-X-ENDLIST\n"
    )
}

#[test]
fn an_hls_playlist_does_not_open_the_file_it_names() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let media = fx.media.to_str().expect("fixture path is utf-8");
    let dir = support::fresh_output_dir("playlist-hls");
    std::fs::create_dir_all(&*dir).expect("scratch dir");
    for (name, segment) in [
        ("path.m3u8", media.to_string()),
        ("url.m3u8", format!("file://{media}")),
        ("short.m3u", media.to_string()),
    ] {
        let playlist = dir.join(name);
        std::fs::write(&playlist, hls_playlist(&segment)).expect("writing the playlist");
        assert_refused(open_file(&playlist), name);
    }
}

#[test]
fn a_dash_manifest_does_not_open_its_segments() {
    let fx = require_fixture!(support::fixtures::dash_manifest(6.0));
    // Only the code: a libav built without libxml2 has no DASH demuxer, and
    // there the manifest fails as an unknown format, with another message.
    let err = open_file(&fx.media).expect_err("manifest.mpd must not open");
    assert_eq!(err.code, ErrorCode::InputCorrupt, "manifest.mpd: {err}");
}

#[test]
fn a_concat_script_does_not_open_the_file_beside_it() {
    let fx = require_fixture!(support::fixtures::h264_talk(6.0));
    let dir = support::fresh_output_dir("playlist-concat");
    std::fs::create_dir_all(&*dir).expect("scratch dir");
    std::fs::copy(&fx.media, dir.join("talk.mp4")).expect("copying the fixture");
    let script = dir.join("list.mp4");
    std::fs::write(&script, "ffconcat version 1.0\nfile 'talk.mp4'\n").expect("writing the script");
    assert_refused(open_file(&script), "list.mp4");
}

#[test]
fn a_session_description_does_not_open() {
    let dir = support::fresh_output_dir("playlist-sdp");
    std::fs::create_dir_all(&*dir).expect("scratch dir");
    let sdp = dir.join("cam.sdp");
    std::fs::write(
        &sdp,
        "v=0\no=- 0 0 IN IP4 127.0.0.1\ns=cam\nc=IN IP4 127.0.0.1\nt=0 0\n\
         m=video 5004 RTP/AVP 96\na=rtpmap:96 H264/90000\n",
    )
    .expect("writing the description");
    assert_refused(open_file(&sdp), "cam.sdp");
}

/// A loopback HTTP server that answers every request with `body` and
/// records each request line. Dropping the handle stops it.
struct Origin {
    port: u16,
    stop: Arc<AtomicBool>,
    requests: Option<std::thread::JoinHandle<Vec<String>>>,
}

impl Origin {
    /// `body` is built from the port, so it can name URLs on this server.
    fn serve(body: impl FnOnce(u16) -> String) -> Origin {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the origin");
        let port = listener.local_addr().expect("local addr").port();
        listener.set_nonblocking(true).expect("nonblocking accept");
        let body = body(port);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let requests = std::thread::spawn(move || {
            let mut lines = Vec::new();
            while !stopped.load(Ordering::Relaxed) {
                let Ok((mut peer, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                };
                peer.set_nonblocking(false).ok();
                peer.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut buf = [0u8; 1024];
                let n = peer.read(&mut buf).unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]);
                lines.push(head.lines().next().unwrap_or("").to_string());
                let _ = write!(
                    peer,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.apple.mpegurl\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
            lines
        });
        Origin {
            port,
            stop,
            requests: Some(requests),
        }
    }

    /// Stop serving and return the request lines received, in order.
    fn requests(mut self) -> Vec<String> {
        // Leave time for a request that libav sent just before returning.
        std::thread::sleep(Duration::from_millis(200));
        self.stop.store(true, Ordering::Relaxed);
        self.requests
            .take()
            .expect("joined once")
            .join()
            .expect("origin thread")
    }
}

#[test]
fn a_playlist_url_is_read_and_nothing_it_names_is_fetched() {
    let origin =
        Origin::serve(|port| hls_playlist(&format!("http://127.0.0.1:{port}/segment0.ts")));
    let url = format!("http://127.0.0.1:{}/live.m3u8", origin.port);
    assert_refused(open(&url), "live.m3u8");
    let requests = origin.requests();
    assert!(
        requests.iter().any(|line| line.contains("/live.m3u8")),
        "the playlist itself was read: {requests:?}"
    );
    assert!(
        requests.iter().all(|line| !line.contains("segment0.ts")),
        "no segment was requested: {requests:?}"
    );
}

#[test]
fn an_rtsp_url_is_refused_without_a_connection() {
    let origin = Origin::serve(|_| String::new());
    let url = format!("rtsp://127.0.0.1:{}/cam", origin.port);
    let err = open(&url).expect_err("an RTSP URL must not open");
    // A build without RTSP has no such protocol to refuse a format of.
    if err.code != ErrorCode::ProtocolUnsupported {
        assert_refused(Err(err), "rtsp url");
    }
    let requests = origin.requests();
    assert!(requests.is_empty(), "nothing was sent: {requests:?}");
}

#[test]
fn opens_every_kind_of_file_that_holds_its_own_media() {
    for (name, tracks) in [
        ("talk.mkv", &["-c", "copy"][..]),
        ("talk.mov", &["-c", "copy"]),
        ("talk.ts", &["-c", "copy"]),
        ("talk.avi", &["-c", "copy"]),
        ("talk.flv", &["-c", "copy"]),
        ("talk.nut", &["-c", "copy"]),
        ("talk.mpg", &["-c:v", "mpeg2video", "-c:a", "mp2"]),
        ("talk.wmv", &["-c:v", "wmv2", "-c:a", "wmav2"]),
        ("sound.m4a", &["-vn", "-c", "copy"]),
        ("sound.aac", &["-vn", "-c", "copy"]),
        ("sound.wav", &["-vn", "-c:a", "pcm_s16le"]),
        ("sound.flac", &["-vn", "-c:a", "flac"]),
    ] {
        let fx = require_fixture!(support::fixtures::repacked(3.0, name, tracks));
        if let Err(e) = open_file(&fx.media) {
            panic!("{name} holds its own media and must open: {e}");
        }
    }
}
