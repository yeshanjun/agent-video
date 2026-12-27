// SPDX-License-Identifier: Apache-2.0
//! Timestamp parsing and window resolution.
//!
//! Lenient on format, strict on validity within the video bounds. Rejection
//! messages are model-presentable and carry a literal example of valid input.
//!
//! A negative time counts from the end of a video. For a live stream 0 is now,
//! so the same sign reaches into the past ([`resolve_live`]).

use super::schema::TimeValue;
use crate::fault::Fault;
use agent_video_core::types::format_ts;

/// Argument-level rejection; the message goes to the model verbatim.
#[derive(Debug, PartialEq)]
pub struct ArgError(pub String);

impl From<ArgError> for Fault {
    fn from(ArgError(message): ArgError) -> Self {
        Fault::bad_input(message)
    }
}

/// Parse a user-provided timestamp into seconds: bare seconds (`83`, `"83.5"`),
/// `"MM:SS"`, or `"H:MM:SS"`, each with an optional minus in front. `param`
/// names the argument in errors.
pub fn parse_timestamp(value: &TimeValue, param: &str) -> Result<f64, ArgError> {
    match value {
        TimeValue::Number(n) if n.is_finite() => Ok(*n),
        TimeValue::Number(n) => Err(ArgError(format!(
            "{param} must be a number of seconds, got {n}"
        ))),
        TimeValue::Text(s) => {
            let s = s.trim();
            let parsed = match s.strip_prefix('-') {
                Some(size) => parse_text_timestamp(size).map(|t| -t),
                None => parse_text_timestamp(s),
            };
            parsed.ok_or_else(|| {
                ArgError(format!(
                    "{param} must be seconds or a timestamp — e.g. 83, \"1:23\", \"1:02:03\", or \"-5:00\" — got \"{s}\""
                ))
            })
        }
    }
}

/// `format_ts` with the sign that it drops.
fn signed_ts(seconds: f64) -> String {
    let sign = if seconds < 0.0 { "-" } else { "" };
    format!("{sign}{}", format_ts(seconds.abs() as f32))
}

fn ordered(from: f64, until: f64) -> Result<(), ArgError> {
    if until > from {
        return Ok(());
    }
    Err(ArgError(format!(
        "until ({}) must be after from ({})",
        signed_ts(until),
        signed_ts(from)
    )))
}

/// Refuse what is wrong with a window whatever the source turns out to be, so
/// that nothing is downloaded for it. Bounds of different signs count from
/// different ends, so their order waits for the duration.
pub fn check_window(from: Option<&TimeValue>, until: Option<&TimeValue>) -> Result<(), ArgError> {
    let from = from.map(|v| parse_timestamp(v, "from")).transpose()?;
    let until = until.map(|v| parse_timestamp(v, "until")).transpose()?;
    match (from, until) {
        (Some(from), Some(until)) if (from < 0.0) == (until < 0.0) => ordered(from, until),
        (None, Some(0.0)) => ordered(0.0, 0.0),
        _ => Ok(()),
    }
}

/// The part of a live stream that a call names, in seconds from now; `None` =
/// it names none.
pub fn resolve_live(
    from: Option<&TimeValue>,
    until: Option<&TimeValue>,
) -> Result<Option<(f64, f64)>, ArgError> {
    let from = from.map(|v| parse_timestamp(v, "from")).transpose()?;
    let until = until.map(|v| parse_timestamp(v, "until")).transpose()?;
    let refused = |why: &str| {
        Err(ArgError(format!(
            "this source is a live stream, where 0 is now and a negative time is the past: {why}"
        )))
    };
    let (from, until) = match (from, until) {
        (None, None) => return Ok(None),
        (Some(from), _) if from > 0.0 => {
            return refused("from cannot be more than 0. For the next minute: from 0, until 60");
        }
        (Some(0.0), None) => {
            return refused("from 0 needs an until. For the next minute: from 0, until 60");
        }
        (None, Some(until)) if until < 0.0 => {
            return refused("a negative until needs a from, such as from -300, until -240");
        }
        (from, until) => (from.unwrap_or(0.0), until.unwrap_or(0.0)),
    };
    ordered(from, until)?;
    Ok(Some((from, until)))
}

fn parse_text_timestamp(s: &str) -> Option<f64> {
    let parts: Vec<&str> = s.split(':').collect();
    match parts.as_slice() {
        [secs] => parse_seconds(secs, false),
        [m, s] => Some(parse_int(m)? * 60.0 + parse_seconds(s, true)?),
        [h, m, s] => {
            Some(parse_int(h)? * 3600.0 + parse_sexagesimal(m)? * 60.0 + parse_seconds(s, true)?)
        }
        _ => None,
    }
}

/// `\d+` as f64.
fn parse_int(s: &str) -> Option<f64> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok())?
}

/// `\d+(\.\d+)?`, optionally constrained under 60 (`[0-5]?\d`).
fn parse_seconds(s: &str, under_60: bool) -> Option<f64> {
    let (int_part, frac) = match s.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (s, None),
    };
    parse_int(int_part)?;
    if let Some(f) = frac {
        parse_int(f)?;
    }
    if under_60 && (int_part.len() > 2 || int_part.parse::<u32>().ok()? > 59) {
        return None;
    }
    s.parse().ok()
}

/// `[0-5]?\d` — an integer under 60.
fn parse_sexagesimal(s: &str) -> Option<f64> {
    let v = parse_int(s)?;
    (s.len() <= 2 && v < 60.0).then_some(v)
}

/// A resolved window of interest — a valid sub-range of the video by
/// construction ([`resolve_window`] is the only door):
/// `0 <= start < end <= duration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    start: f64,
    end: f64,
    /// The video duration the bounds were validated against; carried so
    /// fullness is derived on demand instead of cached.
    duration: f64,
}

impl Window {
    /// Start in seconds; `< end` by construction.
    pub fn start(&self) -> f64 {
        self.start
    }

    /// End in seconds; `<= duration` by construction.
    pub fn end(&self) -> f64 {
        self.end
    }

    /// Seconds covered; positive by construction.
    pub fn span(&self) -> f64 {
        self.end - self.start
    }

    /// Whether the window goes to the end of the video.
    pub fn reaches_end(&self) -> bool {
        self.end == self.duration
    }

    /// Whether the window covers the entire video.
    pub fn is_full(&self) -> bool {
        self.start == 0.0 && self.end == self.duration
    }
}

/// Resolve `[from ?? 0, until ?? duration]` against the video duration into
/// a [`Window`] plus resolution notices. A bound that is outside on its own
/// side is clamped with a notice; `from` past the end and `until` before the
/// start are errors. A zero (or negative)
/// `duration` is the probe reporting a zero-length video — rejected naming
/// the file, not the arguments, as the problem.
pub fn resolve_window(
    from: Option<&TimeValue>,
    until: Option<&TimeValue>,
    duration: f64,
) -> Result<(Window, Vec<String>), ArgError> {
    if duration <= 0.0 {
        return Err(ArgError(
            "the probe reports a zero-length video — the file has no playable duration, \
             so no window can be resolved (the file, not from/until, is the problem)"
                .to_string(),
        ));
    }
    let mut notices = Vec::new();
    let place = |value, param| -> Result<f64, ArgError> {
        let t = parse_timestamp(value, param)?;
        Ok(if t < 0.0 { duration + t } else { t })
    };
    let mut start = from.map_or(Ok(0.0), |v| place(v, "from"))?;
    let mut end = until.map_or(Ok(duration), |v| place(v, "until"))?;

    if start >= duration {
        return Err(ArgError(format!(
            "from ({}) is past the end of the video ({})",
            format_ts(start as f32),
            format_ts(duration as f32)
        )));
    }
    if start < 0.0 {
        notices.push(format!(
            "from moved to the start: the video is only {} long",
            format_ts(duration as f32)
        ));
        start = 0.0;
    }
    if end < 0.0 {
        return Err(ArgError(format!(
            "until is before the start of the video, which is {} long",
            format_ts(duration as f32)
        )));
    }
    if end > duration {
        notices.push(format!(
            "until clamped to video end ({})",
            format_ts(duration as f32)
        ));
        end = duration;
    }
    ordered(start, end)?;
    Ok((
        Window {
            start,
            end,
            duration,
        },
        notices,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> TimeValue {
        TimeValue::Text(s.to_string())
    }

    #[test]
    fn parses_bare_seconds() {
        assert_eq!(parse_timestamp(&TimeValue::Number(83.0), "from"), Ok(83.0));
        assert_eq!(parse_timestamp(&text("83"), "from"), Ok(83.0));
        assert_eq!(parse_timestamp(&text("83.5"), "from"), Ok(83.5));
    }

    #[test]
    fn parses_mm_ss() {
        assert_eq!(parse_timestamp(&text("1:23"), "from"), Ok(83.0));
        assert_eq!(parse_timestamp(&text("00:05"), "from"), Ok(5.0));
        assert_eq!(parse_timestamp(&text("90:00"), "from"), Ok(5400.0));
        assert_eq!(parse_timestamp(&text("0:59.5"), "from"), Ok(59.5));
    }

    #[test]
    fn parses_h_mm_ss() {
        assert_eq!(parse_timestamp(&text("1:02:03"), "from"), Ok(3723.0));
        assert_eq!(parse_timestamp(&text("10:00:00"), "from"), Ok(36000.0));
    }

    #[test]
    fn rejects_out_of_range_sexagesimal() {
        assert!(parse_timestamp(&text("1:60"), "from").is_err());
        assert!(parse_timestamp(&text("1:61:00"), "from").is_err());
    }

    #[test]
    fn rejects_garbage_with_examples() {
        let err = parse_timestamp(&text("half past"), "from").expect_err("invalid");
        assert!(err.0.contains("from"), "names the param: {}", err.0);
        assert!(err.0.contains("1:23"), "shows an example: {}", err.0);
    }

    #[test]
    fn a_minus_negates_both_spellings() {
        let from = |v| parse_timestamp(&v, "from");
        assert_eq!(from(TimeValue::Number(-300.0)), Ok(-300.0));
        assert_eq!(from(text("-5:00")), Ok(-300.0));
        assert_eq!(from(text("-83.5")), Ok(-83.5));
        for junk in [TimeValue::Number(f64::NAN), text("--5"), text("5:-1")] {
            assert!(from(junk.clone()).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn a_negative_bound_counts_from_the_end() {
        for (from, until, window) in [
            (Some("-0:30"), None, (90.0, 120.0)),
            (Some("-30"), Some("-10"), (90.0, 110.0)),
            (Some("60"), Some("-10"), (60.0, 110.0)),
            (None, Some("-60"), (0.0, 60.0)),
        ] {
            let (from, until) = (from.map(text), until.map(text));
            let (w, notices) = resolve_window(from.as_ref(), until.as_ref(), 120.0).expect("valid");
            assert_eq!((w.start(), w.end()), window);
            assert!(notices.is_empty(), "{notices:?}");
        }
        let (w, notices) = resolve_window(Some(&text("-5:00")), None, 120.0).expect("moved");
        assert!(w.is_full());
        assert!(notices[0].contains("only 02:00 long"), "{notices:?}");
        let err = resolve_window(None, Some(&text("-5:00")), 120.0).expect_err("before the start");
        assert!(err.0.contains("before the start"), "{}", err.0);
    }

    #[test]
    fn only_bounds_of_one_sign_are_ordered_without_a_duration() {
        let check = |from: &str, until: &str| check_window(Some(&text(from)), Some(&text(until)));
        for (from, until) in [("60", "30"), ("-30", "-60"), ("0", "0")] {
            assert!(check(from, until).is_err(), "{from} to {until}");
        }
        for (from, until) in [("60", "-30"), ("-30", "0"), ("-30", "60"), ("0", "60")] {
            assert_eq!(check(from, until), Ok(()), "{from} to {until}");
        }
    }

    #[test]
    fn a_live_window_counts_from_now() {
        let live = |from: Option<&str>, until: Option<&str>| {
            resolve_live(from.map(text).as_ref(), until.map(text).as_ref())
        };
        assert_eq!(live(None, None), Ok(None));
        for (from, until, window) in [
            (Some("-5:00"), None, (-300.0, 0.0)),
            (Some("-300"), Some("-240"), (-300.0, -240.0)),
            (Some("-10"), Some("50"), (-10.0, 50.0)),
            (Some("0"), Some("60"), (0.0, 60.0)),
            (None, Some("60"), (0.0, 60.0)),
        ] {
            assert_eq!(live(from, until), Ok(Some(window)));
        }
    }

    #[test]
    fn resolves_full_window_when_unbounded() {
        let (w, notices) = resolve_window(None, None, 120.0).expect("valid");
        assert_eq!((w.start(), w.end(), w.is_full()), (0.0, 120.0, true));
        assert_eq!(w.span(), 120.0);
        assert!(notices.is_empty());
    }

    #[test]
    fn derives_partial_window_as_not_full() {
        let (w, _) = resolve_window(Some(&text("0:10")), None, 120.0).expect("valid");
        assert!(!w.is_full(), "a window starting past 0 is not full");
    }

    #[test]
    fn clamps_overlong_until_with_notice() {
        let (w, notices) = resolve_window(None, Some(&text("10:00")), 120.0).expect("valid");
        assert_eq!(w.end(), 120.0);
        assert!(w.is_full(), "clamped-to-end window covers the whole video");
        assert_eq!(notices.len(), 1);
    }

    #[test]
    fn rejects_from_past_video_end() {
        let err = resolve_window(Some(&text("3:00")), None, 120.0).expect_err("past end");
        assert!(err.0.contains("past the end"), "{}", err.0);
    }

    #[test]
    fn names_zero_duration_as_the_culprit() {
        let err = resolve_window(None, None, 0.0).expect_err("zero-length video");
        assert!(err.0.contains("zero-length"), "names the file: {}", err.0);
        assert!(
            !err.0.contains("past the end"),
            "must not blame the arguments: {}",
            err.0
        );
    }

    #[test]
    fn rejects_inverted_window() {
        let err =
            resolve_window(Some(&text("1:00")), Some(&text("0:30")), 120.0).expect_err("inverted");
        assert!(err.0.contains("must be after"), "{}", err.0);
    }
}
