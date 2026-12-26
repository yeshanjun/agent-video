// SPDX-License-Identifier: Apache-2.0
//! A media playlist reduced to its segments, and the clock that places them.

use std::sync::Arc;

use chrono::{DateTime, Datelike, TimeDelta, Utc};
use m3u8_rs::{KeyMethod, MediaSegment};
use url::Url;

/// A longer segment is a broken number. It keeps every sum of durations far
/// from the range where dates overflow.
const LONGEST_SEGMENT: f64 = 3600.0;

/// A part of a file: its first byte and its length.
pub type ByteRange = (u64, u64);

/// A list of this many lines has a day of short segments. The parser takes some
/// hundred bytes for each line, however short it is.
const MOST_LINES: usize = 200_000;

/// The parser also takes some hundred bytes for each attribute of a tag.
const LONGEST_LINE: usize = 64 * 1024;

/// Each segment is compared with every advertisement. Twitch lists a few.
const MOST_ADS: usize = 100;

/// Something that a playlist names, as it is written there. The address of the
/// playlist can be long and the segments many, so they share it.
#[derive(Debug)]
pub struct Resource {
    base: Arc<Url>,
    uri: String,
    pub range: Option<ByteRange>,
}

impl Resource {
    pub fn url(&self) -> Result<Url, url::ParseError> {
        self.base.join(&self.uri)
    }
}

impl PartialEq for Resource {
    fn eq(&self, other: &Self) -> bool {
        self.range == other.range && self.url() == other.url()
    }
}

#[derive(Debug)]
pub struct Segment {
    pub sequence: u64,
    pub media: Resource,
    /// The header that the segments of a fragmented mp4 share.
    pub init: Option<Arc<Resource>>,
    pub duration: f64,
    pub date: Option<DateTime<Utc>>,
    /// Its timestamps do not continue those of the segment before it.
    pub discontinuity: bool,
    /// The server says itself that it does not have this one.
    pub gap: bool,
    pub encrypted: bool,
    /// The site plays an advertisement in place of the stream.
    pub ad: bool,
}

#[derive(Debug)]
pub struct Playlist {
    pub target: f64,
    /// The stream is over: no segment follows.
    pub ended: bool,
    /// When the advertisement that the newest segment belongs to ends.
    pub ad_end: Option<DateTime<Utc>>,
    pub segments: Vec<Segment>,
}

/// Parse a media playlist that was read from `base`.
pub fn parse(text: &[u8], base: &Url) -> Result<Playlist, String> {
    let text = plain_lines(text);
    let long = |line: &str| line.len() > LONGEST_LINE;
    if text.lines().nth(MOST_LINES).is_some() || text.lines().any(long) {
        return Err("it is too long".to_string());
    }
    let base = Arc::new(base.clone());
    let ads = text.lines().filter_map(advertisement);
    let ads: Vec<_> = ads.take(MOST_ADS).collect();
    let ad_at = |date: Option<DateTime<Utc>>| {
        let date = date?;
        ads.iter()
            .find(|(from, until)| (*from..*until).contains(&date))
    };
    let parsed = match m3u8_rs::parse_playlist_res(text.as_bytes()) {
        Ok(m3u8_rs::Playlist::MediaPlaylist(parsed)) => parsed,
        Ok(m3u8_rs::Playlist::MasterPlaylist(_)) => {
            return Err("it lists other playlists instead of segments".to_string());
        }
        Err(_) => return Err("it is not an m3u8 playlist".to_string()),
    };
    // The parser gives a key and a map to the first segment after the tag
    // only; both hold until the next tag. A byte range without an offset
    // continues the one before it.
    let mut encrypted = false;
    let mut init = None;
    let mut segments: Vec<Segment> = Vec::with_capacity(parsed.segments.len());
    // Far from the end of the range, so that a number can be added.
    let first = parsed.media_sequence.min(u64::MAX / 2);
    for (sequence, segment) in (first..).zip(parsed.segments) {
        if let Some(key) = &segment.key {
            encrypted = key.method != KeyMethod::None;
        } else if let Some(key) = unknown_tag(&segment, "X-KEY") {
            // The parser refuses `METHOD=NONE` without an IV, which is how
            // every stream writes it.
            encrypted = !key.contains("METHOD=NONE");
        }
        if let Some(map) = &segment.map {
            init = Some(Arc::new(Resource {
                base: Arc::clone(&base),
                uri: map.uri.clone(),
                range: map
                    .byte_range
                    .as_ref()
                    .map(|r| (r.offset.unwrap_or(0), r.length)),
            }));
        }
        let range = segment.byte_range.as_ref().map(|r| {
            let follows = || match segments.last().map(|s| &s.media) {
                Some(Resource {
                    uri,
                    range: Some((start, length)),
                    ..
                }) if *uri == segment.uri => start.saturating_add(*length),
                _ => 0,
            };
            (r.offset.unwrap_or_else(follows), r.length)
        });
        let date = date_of(&segment);
        let gap = unknown_tag(&segment, "X-GAP").is_some();
        segments.push(Segment {
            sequence,
            media: Resource {
                base: Arc::clone(&base),
                uri: segment.uri,
                range,
            },
            init: init.clone(),
            duration: f64::from(segment.duration).clamp(0.0, LONGEST_SEGMENT),
            date,
            discontinuity: segment.discontinuity,
            gap,
            encrypted,
            ad: ad_at(date).is_some(),
        });
    }
    Ok(Playlist {
        target: (parsed.target_duration as f64).clamp(1.0, LONGEST_SEGMENT),
        ended: parsed.end_list,
        ad_end: ad_at(segments.last().and_then(|s| s.date)).map(|&(_, end)| end),
        segments,
    })
}

/// The time that an advertisement of Twitch takes. Twitch opens every session
/// with one of about 30 s, whose segments show a placeholder. The parser keeps
/// one date range for each segment, and Twitch writes several.
fn advertisement(line: &str) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
    let range = line.strip_prefix("#EXT-X-DATERANGE:")?;
    if !range.contains("CLASS=\"twitch-stitched-ad\"") {
        return None;
    }
    let value = |name: &str| {
        let (_, rest) = range.split_once(name)?;
        rest.split(['"', ',']).next()
    };
    let start = calendar(value("START-DATE=\"")?.parse().ok()?)?;
    let length: f64 = value(",DURATION=")?.parse().ok()?;
    Some((start, start + seconds(length.clamp(0.0, LONGEST_SEGMENT))))
}

/// The playlist without what trips the parser: it reads the rest of a title
/// after a second comma as the address of a segment.
fn plain_lines(text: &[u8]) -> String {
    let text = String::from_utf8_lossy(text);
    let mut plain = String::with_capacity(text.len());
    for line in text.lines().map(str::trim) {
        let title = line.find(',').filter(|_| line.starts_with("#EXTINF:"));
        let kept = title.map_or(line, |comma| &line[..=comma]);
        plain.push_str(kept);
        plain.push('\n');
    }
    plain
}

/// The value of a tag that the parser left as it was.
fn unknown_tag<'a>(segment: &'a MediaSegment, name: &str) -> Option<&'a str> {
    let tag = segment.unknown_tags.iter().find(|tag| tag.tag == name)?;
    Some(tag.rest.as_deref().unwrap_or_default())
}

/// The date-time of a segment. The parser wants the offset as `+01:00`; ffmpeg
/// writes `+0100`, which it leaves among the unknown tags.
fn date_of(segment: &MediaSegment) -> Option<DateTime<Utc>> {
    let loose = || {
        let date = unknown_tag(segment, "X-PROGRAM-DATE-TIME")?;
        DateTime::parse_from_str(date.trim(), "%Y-%m-%dT%H:%M:%S%.f%z").ok()
    };
    let date = segment.program_date_time.or_else(loose)?;
    calendar(date.to_utc())
}

/// A date whose year has four digits, as RFC 3339 wants it. The parsers also take
/// years where adding a duration overflows, which panics.
fn calendar(date: DateTime<Utc>) -> Option<DateTime<Utc>> {
    (0..=9999).contains(&date.year()).then_some(date)
}

/// A segment and where it starts, in seconds from now: from the end of the
/// newest segment of the first reading.
#[derive(Debug)]
pub struct Placed {
    pub at: f64,
    pub segment: Segment,
}

impl Placed {
    pub fn end(&self) -> f64 {
        self.at + self.segment.duration
    }
}

/// Places the segments of one playlist, reading after reading.
#[derive(Debug)]
pub struct Clock {
    /// The date-time of now, when the stream tells date-times.
    zero: Option<DateTime<Utc>>,
    /// The number and the end of the newest segment placed.
    newest: Option<(u64, f64)>,
}

impl Clock {
    /// `zero` = the date-time of now by the playlist that leads.
    pub fn new(zero: Option<DateTime<Utc>>) -> Self {
        Clock { zero, newest: None }
    }

    /// The end of the newest segment listed.
    pub fn newest(&self) -> Option<f64> {
        self.newest.map(|(_, end)| end)
    }

    /// Place the segments that no earlier reading had.
    pub fn place(&mut self, playlist: Playlist) -> Vec<Placed> {
        let mut placed = Vec::new();
        // Until a date-time or an earlier reading fixes them, the places of
        // the first reading are only right against each other.
        let mut floating = self.newest.is_none();
        for segment in playlist.segments {
            let follows = match self.newest {
                None => 0.0,
                Some((sequence, _)) if segment.sequence <= sequence => continue,
                Some((sequence, end)) => {
                    end + (segment.sequence - sequence - 1) as f64 * playlist.target
                }
            };
            let dated = segment
                .date
                .zip(self.zero)
                .map(|(date, zero)| (date - zero).as_seconds_f64());
            if let (Some(at), true) = (dated, floating) {
                floating = false;
                shift(&mut placed, at - follows);
            }
            let next = Placed {
                at: dated.unwrap_or(follows),
                segment,
            };
            self.newest = Some((next.segment.sequence, next.end()));
            placed.push(next);
        }
        if let (Some((_, end)), true) = (&mut self.newest, floating) {
            shift(&mut placed, -*end);
            *end = 0.0;
        }
        placed
    }
}

fn shift(placed: &mut [Placed], by: f64) {
    for p in placed {
        p.at += by;
    }
}

/// The date-time at the end of the newest segment.
pub fn newest_date(playlist: &Playlist) -> Option<DateTime<Utc>> {
    let segments = &playlist.segments;
    let dated = segments.iter().rposition(|s| s.date.is_some())?;
    let since: f64 = segments[dated..].iter().map(|s| s.duration).sum();
    segments[dated].date.map(|date| date + seconds(since))
}

pub fn seconds(seconds: f64) -> TimeDelta {
    TimeDelta::microseconds((seconds * 1e6).round() as i64)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn read(text: &str) -> Playlist {
        let base = Url::parse("https://cdn.example.com/live/a/index.m3u8?sig=1").expect("url");
        parse(text.as_bytes(), &base).expect("a playlist")
    }

    fn date(text: &str) -> Option<DateTime<Utc>> {
        Some(text.parse().expect("a date"))
    }

    #[test]
    fn reads_the_forms_that_real_streams_use() {
        // Date-times: Unified Streaming, YouTube, DW, ffmpeg, and one that is none.
        for (written, meant) in [
            (
                "2026-12-26T12:21:26.400000Z",
                date("2026-12-26T12:21:26.4Z"),
            ),
            (
                "2026-12-26T11:31:51.421+00:00",
                date("2026-12-26T11:31:51.421Z"),
            ),
            ("2026-12-26T13:31:51+01:00", date("2026-12-26T12:31:51Z")),
            (
                "2026-12-26T13:31:51.400+0100",
                date("2026-12-26T12:31:51.4Z"),
            ),
            ("yesterday", None),
        ] {
            let list = read(&format!(
                "#EXTM3U\r\n#EXT-X-VERSION:3\r\n#EXT-X-TARGETDURATION:6\r\n\
                 #EXT-X-MEDIA-SEQUENCE:7\r\n#EXT-X-PROGRAM-DATE-TIME:{written}\r\n\
                 #EXTINF:6.000,\r\nts/7.ts\r\n#EXTINF:5.5,\r\n/8.ts?t=2\r\n"
            ));
            assert_eq!(list.target, 6.0);
            let [first, second] = &list.segments[..] else {
                panic!("expected two segments for {written}");
            };
            assert_eq!(first.date, meant, "{written}");
            assert_eq!((first.sequence, second.sequence), (7, 8));
            assert_eq!(
                first.media.url().expect("url").as_str(),
                "https://cdn.example.com/live/a/ts/7.ts"
            );
            assert_eq!(
                second.media.url().expect("url").as_str(),
                "https://cdn.example.com/8.ts?t=2"
            );
            assert!(!list.ended);
        }
    }

    #[test]
    fn a_tag_holds_until_the_next_one_of_its_kind() {
        let list = read(
            "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:0\n\
             #EXT-BILI-AUX:239575|K|43edb|f8154291\n#EXT-X-MAP:URI=\"h1.m4s\"\n\
             #EXT-X-KEY:METHOD=NONE\n\
             #EXTINF:1.00,43edb|f8154291,and, more\n1.m4s\n#EXTINF:1.00,\n2.m4s\n\
             #EXT-X-KEY:METHOD=AES-128,URI=\"k\"\n#EXT-X-MAP:URI=\"h2.m4s\",BYTERANGE=\"20@4\"\n\
             #EXTINF:1.00,\n#EXT-X-BYTERANGE:100@50\nall.m4s\n\
             #EXT-X-GAP\n#EXTINF:1.00,\n#EXT-X-BYTERANGE:30\nall.m4s\n\
             #EXT-X-DISCONTINUITY\n#EXT-X-KEY:METHOD=NONE\n#EXTINF:1.00,\n5.m4s\n#EXT-X-ENDLIST\n",
        );
        assert_eq!(list.segments.len(), 5, "no title passes for a segment");
        let inits: Vec<_> = list
            .segments
            .iter()
            .map(|s| {
                s.init
                    .as_ref()
                    .expect("a map")
                    .url()
                    .expect("url")
                    .path()
                    .to_string()
            })
            .collect();
        assert_eq!(inits[1], "/live/a/h1.m4s");
        assert_eq!(inits[2..], ["/live/a/h2.m4s"; 3]);
        let of = |f: fn(&Segment) -> bool| list.segments.iter().map(f).collect::<Vec<_>>();
        assert_eq!(of(|s| s.encrypted), [false, false, true, true, false]);
        assert_eq!(of(|s| s.gap), [false, false, false, true, false]);
        assert_eq!(of(|s| s.discontinuity), [false, false, false, false, true]);
        let ranges: Vec<_> = list.segments.iter().map(|s| s.media.range).collect();
        assert_eq!(ranges[1..4], [None, Some((50, 100)), Some((150, 30))]);
        assert_eq!(
            list.segments[2].init.as_ref().expect("a map").range,
            Some((4, 20))
        );
        assert!(list.ended);
    }

    #[test]
    fn refuses_master_playlists_pages_and_overlong_lists() {
        let base = Url::parse("https://e.com/").expect("url");
        let master = b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nlow.m3u8\n";
        assert!(parse(master, &base).is_err());
        assert!(parse(b"<html></html>", &base).is_err());
        for rest in ["\n".repeat(MOST_LINES), "a".repeat(LONGEST_LINE + 1)] {
            let long = format!("#EXTM3U\n#EXTINF:1,\na.ts\n{rest}");
            assert!(parse(long.as_bytes(), &base).is_err());
        }
    }

    /// Segments of two seconds, numbered from `first`; a body line goes in
    /// front of the segment.
    fn list(first: u64, before: &[&str]) -> Playlist {
        let mut text = format!("#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:{first}\n");
        for tag in before {
            text += &format!("{tag}\n#EXTINF:2.0,\ns.ts\n");
        }
        read(&text)
    }

    fn places(placed: &[Placed]) -> Vec<(u64, f64)> {
        placed.iter().map(|p| (p.segment.sequence, p.at)).collect()
    }

    #[test]
    fn extreme_dates_and_sequence_numbers_still_leave_the_segments_in_order() {
        let date = "#EXT-X-PROGRAM-DATE-TIME:+262142-12-31T23:59:59.0+0000";
        let ad = "#EXT-X-DATERANGE:ID=\"a\",CLASS=\"twitch-stitched-ad\",\
                  START-DATE=\"+262142-12-31T23:59:59Z\",DURATION=30";
        for (first, tag) in [(1, date), (1, ad), (u64::MAX, "")] {
            let playlist = list(first, &[tag, ""]);
            assert_eq!(newest_date(&playlist), None);
            let placed = Clock::new(None).place(playlist);
            assert_eq!([placed[0].at, placed[1].at], [-4.0, -2.0]);
        }
    }

    #[test]
    fn without_date_times_the_numbers_place_the_segments() {
        let mut clock = Clock::new(None);
        let first = clock.place(list(10, &["", "", ""]));
        assert_eq!(places(&first), [(10, -6.0), (11, -4.0), (12, -2.0)]);
        // One reading overlaps the other; 12 is not placed twice.
        assert_eq!(places(&clock.place(list(12, &["", ""]))), [(13, 0.0)]);
        assert_eq!(places(&clock.place(list(16, &[""]))), [(16, 6.0)]);
    }

    #[test]
    fn date_times_place_the_segments_and_show_a_gap() {
        let at = |s: u32| format!("#EXT-X-PROGRAM-DATE-TIME:2026-12-26T12:00:{s:02}Z");
        let playlist = list(1, &["", &at(12), "", &at(26)]);
        let zero = newest_date(&playlist);
        assert_eq!(zero, date("2026-12-26T12:00:28Z"));
        let mut clock = Clock::new(zero);
        assert_eq!(
            places(&clock.place(playlist)),
            [(1, -18.0), (2, -16.0), (3, -14.0), (4, -2.0)],
            "one without a date-time follows, or leads, the next that has one"
        );
        assert_eq!(places(&clock.place(list(5, &[&at(33)]))), [(5, 5.0)]);
    }
}
