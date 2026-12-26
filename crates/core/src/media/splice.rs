// SPDX-License-Identifier: Apache-2.0
//! Joins the staged pieces of a stream into one mp4, by copying packets.
//!
//! Second 0 of the file is its first picture, as for every reader of a file. Each
//! piece goes where the playlist puts it, so a part that is missing stays a hole in
//! the timestamps.
//! Picture and sound of two playlists meet through the clock they share, not
//! through the playlists, whose segments start at different times.
//!
//! Every piece is read twice. The first pass finds what is in it and when: the
//! container cannot tell, because fragments of a live mp4 count from the start of
//! the stream, and packed audio has no clock at all.

use std::path::{Path, PathBuf};

use ffmpeg::codec::{Id, Parameters};
use ffmpeg::packet::Mut;
use ffmpeg::{Packet, ffi, media};
use ffmpeg_next as ffmpeg;

use super::{InterruptibleInput, MAX_READ_ERRORS, Stop, decode_error, open_input};
use crate::error::{Error, ErrorCode, ErrorContext, Result};
use crate::source::Source;

/// Two packets of one stream that are further apart than this, in seconds, are
/// not on the same clock: a piece has no holes, so one of them is corrupt.
const CLOCK_JUMP: f64 = 10.0;

/// How far sound may land from where its playlist puts it, in seconds, before the
/// clock it shares with the picture is not believed.
const SYNC_SLACK: f64 = 5.0;

/// Holes up to this many seconds are not reported.
const CLOSED_HOLE: f64 = 1.0;

/// The output may have this many times the bytes of the pieces, and the slack on
/// top. Copied packets keep their size, but [`AnnexB`] adds the parameter sets to
/// each keyframe, and a hostile header can make those a million times larger.
const LARGEST_GROWTH: u64 = 2;
const SLACK: u64 = 16 * 1024 * 1024;

/// What the tables of an mp4 take for one packet, in bytes, at most.
const TABLE_ENTRY: u64 = 48;

/// MPEG timestamps have 33 bits at 90 kHz and start again at 0.
const CLOCK_WRAP: f64 = (1u64 << 33) as f64 / 90_000.0;

/// The place of a stream in [`Lanes`], and its index in the output.
const PICTURE: usize = 0;
const SOUND: usize = 1;

/// One unbroken run of segments of one track, staged as one file.
pub struct Piece {
    pub file: PathBuf,
    /// Seconds from the start of the snapshot to where the playlist puts this piece.
    pub at: f64,
    /// The timestamp of the first sample in seconds, for packed audio, whose container
    /// has none.
    pub first_pts: Option<f64>,
}

/// The pieces of one playlist, in order. A muxed playlist has picture and sound in
/// each piece.
pub struct Track {
    pub pieces: Vec<Piece>,
}

/// What [`splice`] wrote.
#[derive(Debug)]
pub struct Spliced {
    /// Seconds from the start of the snapshot to the first picture, which is second
    /// 0 of the file. Sound before it is left out.
    pub lead: f64,
    /// End of the last picture or sound, in seconds of the file.
    pub duration: f64,
    /// Where the file has packets, in seconds; holes of 1 s or less are closed.
    pub picture: Vec<(f64, f64)>,
    /// `None` = the inputs have no sound at all.
    pub sound: Option<Vec<(f64, f64)>>,
}

/// Copy the pieces into one mp4 at `out`, without decoding.
///
/// The first track has the picture; the last one has the sound. A piece that is
/// not readable as media becomes a hole. So does one whose codec, sound rate or
/// channel count is not that of the longest piece, because an mp4 track has one.
///
/// Fails when no picture is written, when `out` cannot be written or grows far past
/// the size of the pieces, and when `stop` trips; `out` is removed then.
pub fn splice(tracks: &[Track], out: &Path, stop: &Stop) -> Result<Spliced> {
    let pieces = tracks.iter().flat_map(|track| &track.pieces);
    let sizes = pieces.filter_map(|p| std::fs::metadata(&p.file).ok());
    let limit = sizes.map(|m| m.len()).sum::<u64>() * LARGEST_GROWTH + SLACK;
    let mut tracks = tracks
        .iter()
        .map(|track| track.pieces.iter().map(|p| Part::scan(p, stop)).collect())
        .collect::<Result<Vec<Vec<Part>>>>()?;
    let last = tracks.len().saturating_sub(1);
    for (i, parts) in tracks.iter_mut().enumerate() {
        for part in parts {
            part.lanes[PICTURE].take_if(|_| i != 0);
            part.lanes[SOUND].take_if(|_| i != last);
        }
    }
    let picture = keep_alike(&mut tracks, PICTURE).ok_or_else(no_picture)?;
    let sound = keep_alike(&mut tracks, SOUND);
    place(&mut tracks);

    let written = Output::create(out, picture, sound, limit).and_then(|mut output| {
        copy(tracks, &mut output, stop)?;
        output.finish()
    });
    if written.is_err() {
        let _ = std::fs::remove_file(out);
    }
    written
}

/// Write the packets of all tracks in the order of their decode times.
fn copy(tracks: Vec<Vec<Part>>, output: &mut Output, stop: &Stop) -> Result<()> {
    let mut feeds = Vec::new();
    for parts in tracks {
        let mut feed = Feed {
            parts: parts.into_iter(),
            open: None,
            stop,
        };
        if let Some(head) = feed.next()? {
            feeds.push((head, feed));
        }
    }
    while let Some(i) =
        (0..feeds.len()).min_by(|&a, &b| feeds[a].0.stamp.dts.total_cmp(&feeds[b].0.stamp.dts))
    {
        let (head, feed) = &mut feeds[i];
        match feed.next()? {
            Some(next) => output.write(std::mem::replace(head, next))?,
            None => output.write(feeds.swap_remove(i).0)?,
        }
    }
    Ok(())
}

/// The times of one packet, in seconds.
struct Stamp {
    pts: f64,
    dts: f64,
    duration: f64,
}

/// A run of packets on one clock.
#[derive(Clone, Copy, Default)]
struct Run {
    /// Decode time of the first packet, and its presentation time.
    first: f64,
    origin: f64,
    /// Where the last picture or sound of the run ends.
    end: f64,
    /// The decode time that the next packet should have.
    next: f64,
    packets: u64,
    /// Seconds of media in the piece before this run.
    before: f64,
}

impl Run {
    fn fits(&self, stamp: &Stamp) -> bool {
        self.packets == 0 || (stamp.dts - self.next).abs() <= CLOCK_JUMP
    }

    fn push(&mut self, stamp: &Stamp) {
        if self.packets == 0 {
            (self.first, self.origin, self.end) = (stamp.dts, stamp.pts, stamp.pts);
        }
        self.end = self.end.max(stamp.pts + stamp.duration);
        self.next = stamp.dts + stamp.duration;
        self.packets += 1;
    }

    fn seconds(&self) -> f64 {
        self.end - self.origin
    }
}

/// One stream of a piece.
struct Lane {
    index: usize,
    /// Seconds per timestamp unit.
    time_base: f64,
    /// Seconds of one packet that does not tell its duration.
    step: f64,
    parameters: Parameters,
    annex_b: Option<AnnexB>,
    /// The longest run in the stream: the packets that are copied. The second pass
    /// follows it again from its start.
    run: Run,
    /// Output time minus time in the piece.
    shift: f64,
}

/// The picture and the sound of a piece.
type Lanes = [Option<Lane>; 2];

impl Lane {
    /// The best stream of `kind`, or `None` when there is none that can be copied.
    fn of(input: &InterruptibleInput, kind: media::Type) -> Option<Lane> {
        let stream = input.streams().best(kind)?;
        let parameters = stream.parameters().clone();
        // SAFETY: `parameters` owns a valid AVCodecParameters; plain field reads.
        let (width, rate, samples) = unsafe {
            let raw = &*parameters.as_ptr();
            (raw.width, raw.sample_rate, raw.frame_size)
        };
        // A header that no packet confirmed: the muxer would refuse the file.
        if width.max(rate) <= 0 {
            return None;
        }
        let step = if rate > 0 {
            f64::from(samples) / f64::from(rate)
        } else {
            1.0 / f64::from(stream.avg_frame_rate())
        };
        Some(Lane {
            index: stream.index(),
            time_base: f64::from(stream.time_base()),
            step: if step.is_finite() { step } else { 0.0 },
            annex_b: AnnexB::open(&parameters).ok()?,
            parameters,
            run: Run::default(),
            shift: 0.0,
        })
    }

    /// The times of `packet`. What it does not say follows from the packet before.
    fn stamp(&self, packet: &Packet, next: f64) -> Stamp {
        let seconds = |ticks: i64| ticks as f64 * self.time_base;
        let dts = packet.dts().or(packet.pts()).map_or(next, seconds);
        let pts = packet.pts().map_or(dts, seconds);
        let duration = seconds(packet.duration());
        Stamp {
            pts: if (pts - dts).abs() <= CLOCK_JUMP {
                pts
            } else {
                dts
            },
            dts,
            duration: if duration > 0.0 && duration <= CLOCK_JUMP {
                duration
            } else {
                self.step
            },
        }
    }

    /// What the output header must say about this stream.
    fn output_parameters(&self) -> Parameters {
        let mut parameters = match &self.annex_b {
            Some(filter) => filter.parameters(),
            None => self.parameters.clone(),
        };
        // SAFETY: `parameters` owns a valid AVCodecParameters. The tag is that of
        // the input container; 0 lets the muxer choose its own.
        unsafe { (*parameters.as_mut_ptr()).codec_tag = 0 };
        parameters
    }

    /// AAC comes with its setup in each packet (TS) or in the header (mp4),
    /// and the muxer takes one of the two.
    fn format(&self) -> (ffi::AVCodecID, i32, i32, bool) {
        // SAFETY: `parameters` owns a valid AVCodecParameters; plain field reads.
        let raw = unsafe { &*self.parameters.as_ptr() };
        (
            raw.codec_id,
            raw.sample_rate,
            raw.ch_layout.nb_channels,
            raw.sample_rate > 0 && raw.extradata_size > 0,
        )
    }
}

/// One piece after the first pass.
struct Part {
    file: PathBuf,
    at: f64,
    first_pts: Option<f64>,
    lanes: Lanes,
}

impl Part {
    /// Read a piece once to find its streams and their clocks.
    fn scan(piece: &Piece, stop: &Stop) -> Result<Part> {
        let mut lanes: Lanes = [None, None];
        if let Some(mut input) = open(&piece.file, stop)? {
            lanes = [media::Type::Video, media::Type::Audio].map(|kind| Lane::of(&input, kind));
            // The run that the last packet belongs to; the longest one is in the lane.
            let mut current = [Run::default(); 2];
            while let Some(packet) = read(&mut input, stop)? {
                let Some((kind, lane)) = lane_of(&mut lanes, &packet) else {
                    continue;
                };
                let run = &mut current[kind];
                let stamp = lane.stamp(&packet, run.next);
                if !run.fits(&stamp) {
                    *run = if lane.run.fits(&stamp) {
                        lane.run
                    } else {
                        Run {
                            before: lane.run.before + lane.run.seconds(),
                            ..Run::default()
                        }
                    };
                }
                run.push(&stamp);
                if run.packets > lane.run.packets {
                    lane.run = *run;
                }
            }
        }
        for lane in &mut lanes {
            lane.take_if(|lane| lane.run.packets == 0);
            if let Some(lane) = lane {
                lane.run.next = lane.run.first;
            }
        }
        Ok(Part {
            file: piece.file.clone(),
            at: piece.at,
            first_pts: piece.first_pts,
            lanes,
        })
    }
}

/// The lane that `packet` belongs to, and which of the two it is.
fn lane_of<'a>(lanes: &'a mut Lanes, packet: &Packet) -> Option<(usize, &'a mut Lane)> {
    lanes.iter_mut().enumerate().find_map(|(kind, lane)| {
        let lane = lane.as_mut()?;
        (lane.index == packet.stream()).then_some((kind, lane))
    })
}

/// Open a piece; `None` when it is not readable as media.
fn open(file: &Path, stop: &Stop) -> Result<Option<InterruptibleInput>> {
    match open_input(&Source::Local(file.to_path_buf()), stop, &[]) {
        Err(e) if stop.is_tripped() => Err(e),
        input => Ok(input.ok()),
    }
}

/// The next packet; `None` at the end, or where the piece stops being readable.
fn read(input: &mut InterruptibleInput, stop: &Stop) -> Result<Option<Packet>> {
    let mut packet = Packet::empty();
    for _ in 0..MAX_READ_ERRORS {
        if stop.is_tripped() {
            return Err(decode_error("joining the pieces", ffmpeg::Error::Exit));
        }
        match input.read_packet(&mut packet) {
            Ok(()) => return Ok(Some(packet)),
            Err(ffmpeg::Error::Eof) => return Ok(None),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// Drop the lanes that do not fit in one mp4 track with the longest one. Returns
/// what the output header must say, or `None` when no piece has this kind.
fn keep_alike(tracks: &mut [Vec<Part>], kind: usize) -> Option<Parameters> {
    let longest = tracks
        .iter()
        .flatten()
        .filter_map(|part| part.lanes[kind].as_ref())
        .max_by(|a, b| a.run.seconds().total_cmp(&b.run.seconds()))?;
    let format = longest.format();
    let parameters = longest.output_parameters();
    for part in tracks.iter_mut().flatten() {
        part.lanes[kind].take_if(|lane| lane.format() != format);
    }
    Some(parameters)
}

/// Decide the output time of every lane.
fn place(tracks: &mut [Vec<Part>]) {
    /// A picture lane: where the playlist puts it, and where it went.
    struct Placed {
        part: usize,
        at: f64,
        seconds: f64,
        late: f64,
        shift: f64,
    }
    let muxed = tracks.len() == 1;
    let mut pictures: Vec<Placed> = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for (i, part) in tracks.iter_mut().flatten().enumerate() {
        let Some(lane) = &mut part.lanes[PICTURE] else {
            continue;
        };
        let at = part.at + lane.run.before;
        let start = at.max(end);
        lane.shift = start - lane.run.origin;
        end = start + lane.run.seconds();
        pictures.push(Placed {
            part: i,
            at,
            seconds: lane.run.seconds(),
            late: start - at,
            shift: lane.shift,
        });
    }
    for (i, part) in tracks.iter_mut().flatten().enumerate() {
        let Some(lane) = &mut part.lanes[SOUND] else {
            continue;
        };
        let at = part.at + lane.run.before;
        let overlap = |p: &Placed| (p.at + p.seconds).min(at + lane.run.seconds()) - p.at.max(at);
        let own = pictures.iter().find(|p| muxed && p.part == i);
        let nearest = || {
            let near = pictures.iter().filter(|p| overlap(p) > 0.0);
            near.max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
        };
        let start = own.or_else(nearest).map_or(at, |picture| {
            let at = at + picture.late;
            // Sound in the file of its picture can start anywhere in it. A sound
            // file starts where its playlist says.
            let latest = at + own.map_or(0.0, |p| p.seconds) + SYNC_SLACK;
            let synced = part.first_pts.unwrap_or(lane.run.origin) + picture.shift;
            [synced - CLOCK_WRAP, synced, synced + CLOCK_WRAP]
                .into_iter()
                .find(|start| (at - SYNC_SLACK..=latest).contains(start))
                .unwrap_or(at)
        });
        lane.shift = start - lane.run.origin;
    }
}

/// The packets of one track, piece after piece.
struct Feed<'a> {
    parts: std::vec::IntoIter<Part>,
    open: Option<Open>,
    stop: &'a Stop,
}

/// A piece in its second pass.
struct Open {
    input: InterruptibleInput,
    lanes: Lanes,
    /// Output time of the keyframe that the picture of this piece starts at.
    keyframe: Option<f64>,
}

/// A packet for the output, with its times there.
struct Copied {
    packet: Packet,
    kind: usize,
    stamp: Stamp,
}

impl Feed<'_> {
    fn next(&mut self) -> Result<Option<Copied>> {
        loop {
            let Some(piece) = &mut self.open else {
                let Some(part) = self.parts.next() else {
                    return Ok(None);
                };
                if part.lanes.iter().any(Option::is_some) {
                    self.open = open(&part.file, self.stop)?.map(|input| Open {
                        input,
                        lanes: part.lanes,
                        keyframe: None,
                    });
                }
                continue;
            };
            match read(&mut piece.input, self.stop)? {
                None => self.open = None,
                Some(packet) => {
                    if let Some(copied) = piece.convert(packet) {
                        return Ok(Some(copied));
                    }
                }
            }
        }
    }
}

impl Open {
    /// Put a packet on the output clock; `None` when it is not copied.
    fn convert(&mut self, packet: Packet) -> Option<Copied> {
        let (kind, lane) = lane_of(&mut self.lanes, &packet)?;
        let mut stamp = lane.stamp(&packet, lane.run.next);
        if !lane.run.fits(&stamp) {
            return None;
        }
        lane.run.next = stamp.dts + stamp.duration;
        stamp.pts += lane.shift;
        // Pictures are never decoded after they are shown; mp4 refuses it.
        stamp.dts = (stamp.dts + lane.shift).min(stamp.pts);
        if kind == PICTURE {
            // Pictures shown before the first keyframe refer to pictures that are
            // not in the piece.
            if self.keyframe.is_none() && packet.is_key() {
                self.keyframe = Some(stamp.pts);
            }
            if self.keyframe.is_none_or(|start| stamp.pts < start) {
                return None;
            }
        }
        let packet = match &mut lane.annex_b {
            Some(filter) => filter.apply(packet)?,
            None => packet,
        };
        Some(Copied {
            packet,
            kind,
            stamp,
        })
    }
}

/// The mp4 being written.
struct Output {
    path: PathBuf,
    context: ffmpeg::format::context::Output,
    lanes: Vec<OutputLane>,
    /// Where the first picture went: second 0 of the file.
    zero: Option<f64>,
    /// How many more bytes may be written.
    left: u64,
}

struct OutputLane {
    /// Seconds per timestamp unit.
    time_base: f64,
    /// The decode time before the next one, in timestamp units.
    last: i64,
    spans: Vec<(f64, f64)>,
}

impl Output {
    fn create(
        out: &Path,
        picture: Parameters,
        sound: Option<Parameters>,
        limit: u64,
    ) -> Result<Output> {
        super::init();
        let source = Source::Local(out.to_path_buf());
        // The wrapper panics on a path that is no C string.
        let path = source.ffmpeg_path();
        let path = path
            .to_str()
            .filter(|path| !path.contains('\0'))
            .ok_or_else(|| output_error(out, "the path is not valid UTF-8 or holds a NUL"))?;
        let write = || {
            let mut context = ffmpeg::format::output_as(path, "mp4")?;
            for parameters in std::iter::once(picture).chain(sound) {
                // SAFETY: `parameters` owns a valid AVCodecParameters; field read.
                let rate = unsafe { (*parameters.as_ptr()).sample_rate };
                let mut stream = context.add_stream(ffmpeg::encoder::find(Id::None))?;
                stream.set_time_base((1, if rate > 0 { rate } else { 90_000 }));
                stream.set_parameters(parameters);
            }
            let mut options = ffmpeg::Dictionary::new();
            options.set("movflags", "+faststart");
            context.write_header_with(options)?;
            Ok(context)
        };
        let context = write().map_err(|e: ffmpeg::Error| output_error(out, e))?;
        let lanes = context
            .streams()
            .map(|stream| OutputLane {
                time_base: f64::from(stream.time_base()),
                last: i64::MIN,
                spans: Vec::new(),
            })
            .collect();
        Ok(Output {
            path: out.to_path_buf(),
            context,
            lanes,
            zero: None,
            left: limit,
        })
    }

    fn write(&mut self, copied: Copied) -> Result<()> {
        let Copied {
            mut packet,
            kind,
            mut stamp,
        } = copied;
        // Packets come in decode order, so sound that comes before the first
        // picture is also heard before it.
        let zero = match self.zero {
            None if kind == SOUND => return Ok(()),
            zero => zero.unwrap_or(stamp.pts),
        };
        stamp.pts -= zero;
        stamp.dts -= zero;
        if stamp.pts < 0.0 {
            return Ok(());
        }
        let bytes = packet.size() as u64 + TABLE_ENTRY;
        self.left = self.left.checked_sub(bytes).ok_or_else(|| {
            Error::new(
                ErrorCode::InputCorrupt,
                "the pieces of the stream grow far past their size when they are joined",
            )
        })?;
        let lane = &mut self.lanes[kind];
        // Sound of a piece that starts inside the sound before it.
        let sound_end = lane.spans.last().map_or(0.0, |span| span.1);
        if kind == SOUND && stamp.pts < sound_end - stamp.duration / 2.0 {
            return Ok(());
        }
        let ticks = |seconds: f64| (seconds / lane.time_base).round() as i64;
        let dts = ticks(stamp.dts).max(lane.last.saturating_add(1));
        let pts = ticks(stamp.pts).max(dts);
        packet.set_dts(Some(dts));
        packet.set_pts(Some(pts));
        packet.set_duration(ticks(stamp.duration));
        packet.set_position(-1);
        packet.set_stream(kind);
        match packet.write_interleaved(&mut self.context) {
            Ok(()) => {}
            // One packet that is not valid in its codec, not a failure to write.
            Err(ffmpeg::Error::InvalidData | ffmpeg::Error::PatchWelcome) => return Ok(()),
            Err(e) => return Err(output_error(&self.path, e)),
        }
        self.zero = Some(zero);
        lane.last = dts;
        let start = pts as f64 * lane.time_base;
        let end = start + stamp.duration;
        match lane.spans.last_mut() {
            Some(span) if start - span.1 <= CLOSED_HOLE => span.1 = span.1.max(end),
            _ => lane.spans.push((start, end)),
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Spliced> {
        if self.lanes[PICTURE].spans.is_empty() {
            return Err(no_picture());
        }
        self.context
            .write_trailer()
            .map_err(|e| output_error(&self.path, e))?;
        let ends = self.lanes.iter().filter_map(|lane| lane.spans.last());
        let duration = ends.map(|span| span.1).fold(0.0, f64::max);
        let mut lanes = self.lanes.into_iter().map(|lane| lane.spans);
        Ok(Spliced {
            lead: self.zero.unwrap_or_default(),
            duration,
            picture: lanes.next().unwrap_or_default(),
            sound: lanes.next(),
        })
    }
}

/// The filter that puts the parameter sets of h264 and hevc into each keyframe.
///
/// The header of an mp4 track has the sets of one piece only; an advertisement has
/// others. A stream that has them in its keyframes already passes unchanged.
/// `ffmpeg-next` has no wrapper for bitstream filters.
struct AnnexB(*mut ffi::AVBSFContext);

impl AnnexB {
    /// `None` = the codec needs no filter.
    fn open(parameters: &Parameters) -> std::result::Result<Option<AnnexB>, ffmpeg::Error> {
        let name = match parameters.id() {
            Id::H264 => c"h264_mp4toannexb",
            Id::HEVC => c"hevc_mp4toannexb",
            _ => return Ok(None),
        };
        // SAFETY: `name` is a C string, and a null filter is handled before use.
        // `av_bsf_alloc` sets `context` only on success; from there `AnnexB` owns it
        // and frees it on every return. `par_in` is allocated by `av_bsf_alloc`, and
        // `parameters` is valid for the copy.
        unsafe {
            let filter = ffi::av_bsf_get_by_name(name.as_ptr());
            if filter.is_null() {
                return Err(ffmpeg::Error::BsfNotFound);
            }
            let mut context = std::ptr::null_mut();
            check(ffi::av_bsf_alloc(filter, &mut context))?;
            let filter = AnnexB(context);
            check(ffi::avcodec_parameters_copy(
                (*context).par_in,
                parameters.as_ptr(),
            ))?;
            check(ffi::av_bsf_init(context))?;
            Ok(Some(filter))
        }
    }

    /// The parameters of the stream that leaves the filter.
    fn parameters(&self) -> Parameters {
        let mut parameters = Parameters::new();
        // SAFETY: `par_out` is valid as long as the context, and the copy owns
        // everything it holds.
        unsafe { ffi::avcodec_parameters_copy(parameters.as_mut_ptr(), (*self.0).par_out) };
        parameters
    }

    /// `None` when the packet is not valid in its codec.
    fn apply(&mut self, mut packet: Packet) -> Option<Packet> {
        let mut filtered = Packet::empty();
        // SAFETY: the context is initialized. `av_bsf_send_packet` moves the
        // reference out of `packet` on success and leaves it alone on failure;
        // `filtered` is blank, as `av_bsf_receive_packet` needs. These filters give
        // one packet for each one they take.
        unsafe {
            check(ffi::av_bsf_send_packet(self.0, packet.as_mut_ptr())).ok()?;
            check(ffi::av_bsf_receive_packet(self.0, filtered.as_mut_ptr())).ok()?;
        }
        Some(filtered)
    }
}

impl Drop for AnnexB {
    fn drop(&mut self) {
        // SAFETY: the context came from `av_bsf_alloc` and is freed only here.
        unsafe { ffi::av_bsf_free(&mut self.0) };
    }
}

fn check(status: std::ffi::c_int) -> std::result::Result<(), ffmpeg::Error> {
    if status < 0 {
        Err(ffmpeg::Error::from(status))
    } else {
        Ok(())
    }
}

fn no_picture() -> Error {
    Error::new(
        ErrorCode::InputCorrupt,
        "no piece of the stream has a readable picture",
    )
}

fn output_error(out: &Path, e: impl std::fmt::Display) -> Error {
    Error::new(
        ErrorCode::OutputWriteFailed,
        format!("cannot write the joined video: {e}"),
    )
    .with_context(ErrorContext::default().with_output(out))
}
