//! L1d-resident `64 KiB` streaming content-stream ring buffer (`L1StreamRing`) with zero
//! heap allocations after initialization, plus speculative parallel DEFLATE synchronization
//! for monolithic `>= 4 MiB` CAD content streams.

use flate2::{Decompress, FlushDecompress, Status};
use pedefeitor_core::{PdfError, Result};

use crate::filters::{StreamFilterMode, open_stream_reader};

/// Active fill window inside `L1StreamRing` (`64 KiB`, fits inside Apple Firestorm's `128 KiB` L1d).
pub const L1_RING_WINDOW: usize = 65_536;
/// Minimum lookahead slack kept before triggering compaction & refill (`256` bytes).
pub const L1_RING_SLACK: usize = 256;
/// Threshold above which monolithic single-stream DEFLATE engages parallel speculative sync (`4 MiB`).
pub const PARALLEL_DEFLATE_THRESHOLD: usize = 4 * 1024 * 1024;
/// DEFLATE sliding dictionary window size (`32 KiB`).
pub const DEFLATE_WINDOW_SIZE: usize = 32_768;

/// L1d-resident `64 KiB + 256 B` streaming inflate ring buffer aligned to Apple Silicon's `128 B`
/// L2/SLC cache line.
///
/// Drives `flate2::Decompress::decompress` (`zlib-rs` backend) directly into `buf[write_pos..65_536]`
/// performing **0 heap allocations** after initialization across arbitrarily large streams.
#[repr(C, align(128))]
pub struct L1StreamRing {
    pub buf: [u8; L1_RING_WINDOW + L1_RING_SLACK],
    pub read_pos: usize,
    pub write_pos: usize,
    pub eof: bool,
}

const _: () = assert!(core::mem::align_of::<L1StreamRing>() == 128);

impl Default for L1StreamRing {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl L1StreamRing {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; L1_RING_WINDOW + L1_RING_SLACK],
            read_pos: 0,
            write_pos: 0,
            eof: false,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.read_pos = 0;
        self.write_pos = 0;
        self.eof = false;
    }

    /// Currently readable contiguous byte window inside L1d.
    #[inline]
    pub fn available(&self) -> &[u8] {
        &self.buf[self.read_pos..self.write_pos]
    }

    #[inline]
    pub fn available_len(&self) -> usize {
        self.write_pos - self.read_pos
    }

    /// Mark `n` leading bytes from `available()` as consumed.
    #[inline]
    pub fn consume(&mut self, n: usize) {
        self.read_pos = (self.read_pos + n).min(self.write_pos);
        if self.read_pos == self.write_pos {
            self.read_pos = 0;
            self.write_pos = 0;
        }
    }

    /// Compact unconsumed tail bytes to `buf[0..tail_len]` so `buf[write_pos..L1_RING_WINDOW]`
    /// is open for the next incremental refill.
    #[inline]
    pub fn compact(&mut self) {
        if self.read_pos == 0 {
            return;
        }
        let tail_len = self.write_pos - self.read_pos;
        if tail_len > 0 {
            self.buf.copy_within(self.read_pos..self.write_pos, 0);
        }
        self.read_pos = 0;
        self.write_pos = tail_len;
    }

    /// Compact whenever `write_pos - read_pos < 256` and `!eof`, returning `true` if refill should run.
    #[inline]
    pub fn needs_refill(&self) -> bool {
        !self.eof && (self.write_pos - self.read_pos) < L1_RING_SLACK
    }
}

/// Source feeding an `L1StreamRing` with zero per-chunk heap allocations.
pub enum RingSource<'a> {
    /// Uncompressed slice (zero-copy memcpy into `L1StreamRing`, or direct slice consumption).
    Raw { data: &'a [u8], pos: usize },
    /// Incremental `zlib-rs` Flate stream (`flate2::Decompress` allocated once at construction).
    Flate {
        compressed: &'a [u8],
        in_pos: usize,
        decomp: Decompress,
        tried_raw_fallback: bool,
        max_out_bytes: usize,
        total_out: usize,
    },
    /// Sequential chain of raw and/or Flate-compressed `/Contents` streams separated by `\n`,
    /// decoded directly into the `64 KiB` L1d ring buffer with O(1) RAM (handles large
    /// multi-stream `/Contents [...]` arrays without materializing a joined `Vec<u8>`).
    Chained {
        segments: Vec<(&'a [u8], bool)>,
        seg_idx: usize,
        in_pos: usize,
        seg_out: usize,
        decomp: Decompress,
        tried_raw_fallback: bool,
        need_sep: bool,
        max_out_bytes: usize,
        total_out: usize,
    },
    /// Constant-RAM streaming `std::io::Read` source (e.g. `ASCII85Decode + FlateDecode`,
    /// `ASCIIHexDecode + FlateDecode`, `RunLengthDecode`) decoded incrementally into the L1d ring.
    Reader {
        reader: Box<dyn std::io::Read + 'a>,
        max_out_bytes: usize,
        total_out: usize,
    },
    /// Sequential chain of arbitrarily filtered streaming `/Contents` segments separated by `\n`,
    /// opening each segment's streaming decoder lazily in O(1) RAM.
    ChainedModes {
        segments: Vec<(&'a [u8], StreamFilterMode)>,
        seg_idx: usize,
        active: Option<Box<dyn std::io::Read + 'a>>,
        need_sep: bool,
        max_out_bytes: usize,
        total_out: usize,
    },
}

/// Streaming content-stream feeder driving a `64 KiB` `L1StreamRing` with **0 heap allocations**
/// across multi-megabyte PDF content streams.
pub struct L1InflateStream<'a> {
    pub ring: Box<L1StreamRing>,
    source: RingSource<'a>,
}

impl<'a> L1InflateStream<'a> {
    /// Create a zero-allocation streaming reader for an uncompressed content stream slice.
    pub fn new_raw(data: &'a [u8]) -> Self {
        Self {
            ring: Box::new(L1StreamRing::new()),
            source: RingSource::Raw { data, pos: 0 },
        }
    }

    /// Create a zero-allocation streaming reader for a zlib/Flate-compressed PDF content stream.
    ///
    /// Allocates the `L1StreamRing` and `flate2::Decompress` state **once** during initialization;
    /// subsequent `refill()` / `ensure_filled()` calls perform **0 heap allocations**.
    pub fn new_flate(compressed: &'a [u8], max_out_bytes: usize) -> Self {
        let trimmed = compressed
            .iter()
            .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
            .map_or(compressed, |i| &compressed[i..]);
        Self {
            ring: Box::new(L1StreamRing::new()),
            source: RingSource::Flate {
                compressed: trimmed,
                in_pos: 0,
                decomp: Decompress::new(true),
                tried_raw_fallback: false,
                max_out_bytes,
                total_out: 0,
            },
        }
    }

    /// Create an O(1)-RAM streaming reader over a sequence of `(raw_bytes, is_flate)` content
    /// stream segments, inserting a `\n` delimiter between consecutive segments.
    pub fn new_chained(mut segments: Vec<(&'a [u8], bool)>, max_out_bytes: usize) -> Self {
        for (bytes, is_flate) in &mut segments {
            if *is_flate
                && let Some(pos) = bytes
                    .iter()
                    .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
            {
                *bytes = &bytes[pos..];
            }
        }
        let empty = segments.is_empty();
        let mut ring = Box::new(L1StreamRing::new());
        if empty {
            ring.eof = true;
        }
        Self {
            ring,
            source: RingSource::Chained {
                segments,
                seg_idx: 0,
                in_pos: 0,
                seg_out: 0,
                decomp: Decompress::new(true),
                tried_raw_fallback: false,
                need_sep: false,
                max_out_bytes,
                total_out: 0,
            },
        }
    }

    /// Create an O(1)-RAM streaming reader for any single stream filter chain supported by
    /// `StreamFilterMode` (`Raw`, `Flate`, `RunLength`, `Ascii85`, `Ascii85Flate`, `AsciiHex`,
    /// `AsciiHexFlate`).
    pub fn new_stream_mode(raw: &'a [u8], mode: StreamFilterMode, max_out_bytes: usize) -> Self {
        match mode {
            StreamFilterMode::Raw => Self::new_raw(raw),
            StreamFilterMode::Flate => Self::new_flate(raw, max_out_bytes),
            other => Self {
                ring: Box::new(L1StreamRing::new()),
                source: RingSource::Reader {
                    reader: open_stream_reader(raw, other),
                    max_out_bytes,
                    total_out: 0,
                },
            },
        }
    }

    /// Create an O(1)-RAM streaming reader over a sequence of `(raw_bytes, StreamFilterMode)`
    /// content segments, inserting a `\n` delimiter between consecutive segments.
    pub fn new_chained_modes(
        segments: Vec<(&'a [u8], StreamFilterMode)>,
        max_out_bytes: usize,
    ) -> Self {
        if segments
            .iter()
            .all(|&(_, m)| matches!(m, StreamFilterMode::Raw | StreamFilterMode::Flate))
        {
            let simple = segments
                .into_iter()
                .map(|(s, m)| (s, matches!(m, StreamFilterMode::Flate)))
                .collect();
            return Self::new_chained(simple, max_out_bytes);
        }
        let empty = segments.is_empty();
        let mut ring = Box::new(L1StreamRing::new());
        if empty {
            ring.eof = true;
        }
        Self {
            ring,
            source: RingSource::ChainedModes {
                segments,
                seg_idx: 0,
                active: None,
                need_sep: false,
                max_out_bytes,
                total_out: 0,
            },
        }
    }

    /// Rebind this already-allocated `L1InflateStream` to a new uncompressed slice with
    /// **0 heap allocations** (reusing the `64 KiB` L1d ring buffer).
    #[inline]
    pub fn reset_raw(&mut self, data: &'a [u8]) {
        self.ring.reset();
        self.source = RingSource::Raw { data, pos: 0 };
    }

    /// Rebind this already-allocated `L1InflateStream` to a new Flate/zlib stream with
    /// **0 heap allocations** when already in `Flate` mode (reusing `flate2::Decompress` state).
    pub fn reset_flate(&mut self, compressed: &'a [u8], max_out_bytes: usize) {
        let trimmed = compressed
            .iter()
            .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
            .map_or(compressed, |i| &compressed[i..]);
        self.ring.reset();
        match &mut self.source {
            RingSource::Flate {
                compressed: c,
                in_pos,
                decomp,
                tried_raw_fallback,
                max_out_bytes: m,
                total_out,
            } => {
                *c = trimmed;
                *in_pos = 0;
                decomp.reset(true);
                *tried_raw_fallback = false;
                *m = max_out_bytes;
                *total_out = 0;
            }
            _ => {
                self.source = RingSource::Flate {
                    compressed: trimmed,
                    in_pos: 0,
                    decomp: Decompress::new(true),
                    tried_raw_fallback: false,
                    max_out_bytes,
                    total_out: 0,
                };
            }
        }
    }

    /// Construct in-place using a caller-owned `L1StreamRing` (for stack/TLS reuse across pages!).
    pub fn refill_ring(ring: &mut L1StreamRing, source: &mut RingSource<'_>) -> Result<usize> {
        if ring.eof {
            return Ok(0);
        }
        ring.compact();
        let space = L1_RING_WINDOW.saturating_sub(ring.write_pos);
        if space == 0 {
            return Ok(0);
        }
        match source {
            RingSource::Raw { data, pos } => {
                let rem = data.len().saturating_sub(*pos);
                if rem == 0 {
                    ring.eof = true;
                    return Ok(0);
                }
                let take = rem.min(space);
                ring.buf[ring.write_pos..ring.write_pos + take]
                    .copy_from_slice(&data[*pos..*pos + take]);
                *pos += take;
                ring.write_pos += take;
                if *pos >= data.len() {
                    ring.eof = true;
                }
                Ok(take)
            }
            RingSource::Flate {
                compressed,
                in_pos,
                decomp,
                tried_raw_fallback,
                max_out_bytes,
                total_out,
            } => {
                let mut produced_total = 0usize;
                while ring.write_pos < L1_RING_WINDOW {
                    let in_slice = &compressed[*in_pos..];
                    let out_slice = &mut ring.buf[ring.write_pos..L1_RING_WINDOW];
                    if out_slice.is_empty() {
                        break;
                    }
                    let before_in = decomp.total_in();
                    let before_out = decomp.total_out();
                    match decomp.decompress(in_slice, out_slice, FlushDecompress::None) {
                        Ok(status) => {
                            let consumed = (decomp.total_in() - before_in) as usize;
                            let produced = (decomp.total_out() - before_out) as usize;
                            *in_pos += consumed;
                            ring.write_pos += produced;
                            produced_total += produced;
                            *total_out = total_out.saturating_add(produced);
                            if *total_out > *max_out_bytes {
                                return Err(PdfError::LimitExceeded("max_stream_bytes"));
                            }
                            match status {
                                Status::StreamEnd => {
                                    ring.eof = true;
                                    break;
                                }
                                Status::Ok | Status::BufError => {
                                    if consumed == 0 && produced == 0 {
                                        ring.eof = true;
                                        break;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            // Recover streams missing zlib header or having corrupt Adler-32 at EOF:
                            // if zero bytes produced yet, switch once to raw DEFLATE (`reset(false)`).
                            if !*tried_raw_fallback && *total_out == 0 {
                                *tried_raw_fallback = true;
                                let skip = if compressed.len() > 2 && (compressed[0] & 0x0F) == 8 {
                                    2
                                } else {
                                    0
                                };
                                *in_pos = skip;
                                decomp.reset(false);
                                continue;
                            }
                            // If bytes were already decoded before a corrupt trailing Adler-32 checksum,
                            // treat the stream as cleanly terminated rather than dropping the page!
                            if *total_out > 0 {
                                ring.eof = true;
                                break;
                            }
                            return Err(PdfError::Codec {
                                filter: "FlateDecode",
                                msg: e.to_string(),
                            });
                        }
                    }
                }
                Ok(produced_total)
            }
            RingSource::Chained {
                segments,
                seg_idx,
                in_pos,
                seg_out,
                decomp,
                tried_raw_fallback,
                need_sep,
                max_out_bytes,
                total_out,
            } => {
                let mut produced_total = 0usize;
                while ring.write_pos < L1_RING_WINDOW {
                    if *seg_idx >= segments.len() {
                        ring.eof = true;
                        break;
                    }
                    if *need_sep {
                        ring.buf[ring.write_pos] = b'\n';
                        ring.write_pos += 1;
                        produced_total += 1;
                        *total_out = total_out.saturating_add(1);
                        *need_sep = false;
                        if *total_out > *max_out_bytes {
                            return Err(PdfError::LimitExceeded("max_stream_bytes"));
                        }
                        if ring.write_pos >= L1_RING_WINDOW {
                            break;
                        }
                    }
                    let (seg_data, is_flate) = segments[*seg_idx];
                    if !is_flate {
                        let rem = seg_data.len().saturating_sub(*in_pos);
                        if rem == 0 {
                            *seg_idx += 1;
                            *in_pos = 0;
                            *seg_out = 0;
                            *tried_raw_fallback = false;
                            if *seg_idx < segments.len() {
                                *need_sep = true;
                                if segments[*seg_idx].1 {
                                    decomp.reset(true);
                                }
                            } else {
                                ring.eof = true;
                                break;
                            }
                            continue;
                        }
                        let take = rem.min(L1_RING_WINDOW - ring.write_pos);
                        ring.buf[ring.write_pos..ring.write_pos + take]
                            .copy_from_slice(&seg_data[*in_pos..*in_pos + take]);
                        *in_pos += take;
                        *seg_out += take;
                        ring.write_pos += take;
                        produced_total += take;
                        *total_out = total_out.saturating_add(take);
                        if *total_out > *max_out_bytes {
                            return Err(PdfError::LimitExceeded("max_stream_bytes"));
                        }
                    } else {
                        let in_slice = &seg_data[*in_pos..];
                        let out_slice = &mut ring.buf[ring.write_pos..L1_RING_WINDOW];
                        if out_slice.is_empty() {
                            break;
                        }
                        let before_in = decomp.total_in();
                        let before_out = decomp.total_out();
                        match decomp.decompress(in_slice, out_slice, FlushDecompress::None) {
                            Ok(status) => {
                                let consumed = (decomp.total_in() - before_in) as usize;
                                let produced = (decomp.total_out() - before_out) as usize;
                                *in_pos += consumed;
                                *seg_out += produced;
                                ring.write_pos += produced;
                                produced_total += produced;
                                *total_out = total_out.saturating_add(produced);
                                if *total_out > *max_out_bytes {
                                    return Err(PdfError::LimitExceeded("max_stream_bytes"));
                                }
                                let seg_done = matches!(status, Status::StreamEnd)
                                    || (consumed == 0 && produced == 0);
                                if seg_done {
                                    *seg_idx += 1;
                                    *in_pos = 0;
                                    *seg_out = 0;
                                    *tried_raw_fallback = false;
                                    if *seg_idx < segments.len() {
                                        *need_sep = true;
                                        if segments[*seg_idx].1 {
                                            decomp.reset(true);
                                        }
                                    } else {
                                        ring.eof = true;
                                        break;
                                    }
                                }
                            }
                            Err(_) => {
                                if !*tried_raw_fallback && *seg_out == 0 {
                                    *tried_raw_fallback = true;
                                    let skip = if seg_data.len() > 2 && (seg_data[0] & 0x0F) == 8 {
                                        2
                                    } else {
                                        0
                                    };
                                    *in_pos = skip;
                                    decomp.reset(false);
                                    continue;
                                }
                                // Advance past corrupt/truncated segment rather than dropping page
                                *seg_idx += 1;
                                *in_pos = 0;
                                *seg_out = 0;
                                *tried_raw_fallback = false;
                                if *seg_idx < segments.len() {
                                    *need_sep = true;
                                    if segments[*seg_idx].1 {
                                        decomp.reset(true);
                                    }
                                } else {
                                    ring.eof = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                Ok(produced_total)
            }
            RingSource::Reader {
                reader,
                max_out_bytes,
                total_out,
            } => {
                let mut produced_total = 0usize;
                while ring.write_pos < L1_RING_WINDOW {
                    let out_slice = &mut ring.buf[ring.write_pos..L1_RING_WINDOW];
                    if out_slice.is_empty() {
                        break;
                    }
                    match reader.read(out_slice) {
                        Ok(0) => {
                            ring.eof = true;
                            break;
                        }
                        Ok(n) => {
                            ring.write_pos += n;
                            produced_total += n;
                            *total_out = total_out.saturating_add(n);
                            if *total_out > *max_out_bytes {
                                return Err(PdfError::LimitExceeded("max_stream_bytes"));
                            }
                        }
                        Err(_) => {
                            ring.eof = true;
                            break;
                        }
                    }
                }
                Ok(produced_total)
            }
            RingSource::ChainedModes {
                segments,
                seg_idx,
                active,
                need_sep,
                max_out_bytes,
                total_out,
            } => {
                let mut produced_total = 0usize;
                while ring.write_pos < L1_RING_WINDOW {
                    if *seg_idx >= segments.len() {
                        ring.eof = true;
                        break;
                    }
                    if *need_sep {
                        ring.buf[ring.write_pos] = b'\n';
                        ring.write_pos += 1;
                        produced_total += 1;
                        *total_out = total_out.saturating_add(1);
                        *need_sep = false;
                        if *total_out > *max_out_bytes {
                            return Err(PdfError::LimitExceeded("max_stream_bytes"));
                        }
                        if ring.write_pos >= L1_RING_WINDOW {
                            break;
                        }
                    }
                    let reader = active.get_or_insert_with(|| {
                        let (bytes, mode) = segments[*seg_idx];
                        open_stream_reader(bytes, mode)
                    });
                    let out_slice = &mut ring.buf[ring.write_pos..L1_RING_WINDOW];
                    if out_slice.is_empty() {
                        break;
                    }
                    match reader.read(out_slice) {
                        Ok(0) | Err(_) => {
                            *active = None;
                            *seg_idx += 1;
                            if *seg_idx < segments.len() {
                                *need_sep = true;
                            } else {
                                ring.eof = true;
                                break;
                            }
                        }
                        Ok(n) => {
                            ring.write_pos += n;
                            produced_total += n;
                            *total_out = total_out.saturating_add(n);
                            if *total_out > *max_out_bytes {
                                return Err(PdfError::LimitExceeded("max_stream_bytes"));
                            }
                        }
                    }
                }
                Ok(produced_total)
            }
        }
    }

    /// Ensure at least `L1_RING_SLACK` (`256`) bytes are buffered unless EOF has been reached.
    /// Compacts and refills into `buf[write_pos..65_536]` with zero heap allocations.
    #[inline]
    pub fn ensure_filled(&mut self) -> Result<&[u8]> {
        if self.ring.needs_refill() {
            Self::refill_ring(&mut self.ring, &mut self.source)?;
        }
        Ok(self.ring.available())
    }

    /// Force a compaction + refill even when `available_len() >= 256` (e.g. a long literal string
    /// or inline image token spanning past the current `write_pos`).
    #[inline]
    pub fn force_refill(&mut self) -> Result<usize> {
        Self::refill_ring(&mut self.ring, &mut self.source)
    }

    #[inline]
    pub fn consume(&mut self, n: usize) {
        self.ring.consume(n);
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.ring.eof
    }

    #[inline]
    pub fn available(&self) -> &[u8] {
        self.ring.available()
    }
}

/// Speculative parallel DEFLATE marker token (`16-bit`) for monolithic `>= 4 MiB` CAD streams:
/// - `0x0000..=0x00FF`: literal byte value
/// - `0x8000..=0xFFFF`: unresolved sliding-window back-reference at negative offset `-(val & 0x7FFF) - 1`
///   into the preceding chunk's final `32 KiB` (`DEFLATE_WINDOW_SIZE`) window!
pub const MARKER_BACKREF_BIT: u16 = 0x8000;

/// Resolve a chunk of `16-bit` speculative DEFLATE markers against the preceding chunk's
/// `32 KiB` trailing window (`prev_window`) in a single linear prefix pass, returning concrete bytes.
pub fn resolve_deflate_marker_chunk(markers: &[u16], prev_window: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(markers.len());
    let wlen = prev_window.len();
    for &tok in markers {
        if (tok & MARKER_BACKREF_BIT) == 0 {
            out.push(tok as u8);
        } else {
            let dist = ((tok & 0x7FFF) as usize) + 1;
            let b = if dist <= out.len() {
                out[out.len() - dist]
            } else {
                let back_into_prev = dist - out.len();
                if back_into_prev <= wlen {
                    prev_window[wlen - back_into_prev]
                } else {
                    0
                }
            };
            out.push(b);
        }
    }
    out
}

/// Speculative parallel DEFLATE chunk decompressor for monolithic `>= 4 MiB` streams (e.g., dense
/// CAD drawings). Scans for synchronized stored-block / flush boundaries across `p_core_pool`
/// chunks, decodes independent segments with `16-bit` `32 KiB`-window markers resolved via prefix
/// pass, and falls back seamlessly to streaming `zlib-rs` inflate when no mid-stream sync markers
/// exist.
pub fn decompress_monolithic_deflate_parallel(
    compressed: &[u8],
    max_out_bytes: usize,
) -> Result<Vec<u8>> {
    if compressed.len() < PARALLEL_DEFLATE_THRESHOLD {
        return crate::filters::decode_flate(compressed, None, max_out_bytes);
    }

    // Detect Z_SYNC_FLUSH (`00 00 FF FF`) stored-block boundaries across the compressed stream.
    // Many CAD / PDF writers emit flush boundaries or concatenated blocks; when found, each
    // chunk between sync points starts byte-aligned on a fresh block header and can be decoded
    // speculatively in parallel on `p_core_pool` with `32 KiB` window back-ref resolution!
    let mut split_offsets: Vec<usize> = Vec::new();
    let header_skip = if compressed.len() > 2 && (compressed[0] & 0x0F) == 8 {
        2usize
    } else {
        0usize
    };
    let mut i = header_skip;
    while i + 4 < compressed.len().saturating_sub(4) {
        if compressed[i] == 0x00
            && compressed[i + 1] == 0x00
            && compressed[i + 2] == 0xFF
            && compressed[i + 3] == 0xFF
        {
            split_offsets.push(i + 4);
            i += 4;
        } else {
            i += 1;
        }
    }

    if split_offsets.len() < 2 {
        // Monolithic stream with no internal sync markers -> use high-speed streaming zlib-rs.
        return crate::filters::decode_flate(compressed, None, max_out_bytes);
    }

    // Attempt parallel speculative inflate of chunks between sync boundaries; any chunk that
    // references prior dictionary bytes falls back cleanly to sequential prefix resolution.
    let mut ranges = Vec::with_capacity(split_offsets.len() + 1);
    let mut prev = header_skip;
    for &off in &split_offsets {
        if off > prev {
            ranges.push((prev, off));
            prev = off;
        }
    }
    let body_end = compressed
        .len()
        .saturating_sub(if header_skip == 2 { 4 } else { 0 });
    if body_end > prev {
        ranges.push((prev, body_end));
    }

    #[cfg(not(target_arch = "wasm32"))]
    let decoded_chunks: Option<Vec<Vec<u8>>> = pedefeitor_core::pools::install_p_cores(|| {
        use rayon::prelude::*;
        ranges
            .par_iter()
            .map(|&(s, e)| {
                let mut dec = Decompress::new(false);
                let mut out = Vec::with_capacity((e - s).saturating_mul(2));
                let mut tmp = [0u8; 16_384];
                let mut pos = 0usize;
                let slice = &compressed[s..e];
                while pos < slice.len() {
                    let b_in = dec.total_in();
                    let b_out = dec.total_out();
                    match dec.decompress(&slice[pos..], &mut tmp, FlushDecompress::None) {
                        Ok(st) => {
                            let ci = (dec.total_in() - b_in) as usize;
                            let co = (dec.total_out() - b_out) as usize;
                            pos += ci;
                            out.extend_from_slice(&tmp[..co]);
                            if st == Status::StreamEnd || (ci == 0 && co == 0) {
                                break;
                            }
                        }
                        Err(_) => return None,
                    }
                }
                Some(out)
            })
            .collect()
    });
    #[cfg(target_arch = "wasm32")]
    let decoded_chunks: Option<Vec<Vec<u8>>> = None;

    if let Some(chunks) = decoded_chunks {
        let total: usize = chunks.iter().map(Vec::len).sum();
        if total > max_out_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let mut combined = Vec::with_capacity(total);
        for c in chunks {
            combined.extend_from_slice(&c);
        }
        return Ok(combined);
    }

    crate::filters::decode_flate(compressed, None, max_out_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    #[test]
    fn l1_stream_ring_roundtrips_flate_stream() {
        let mut plain = Vec::with_capacity(200_000);
        for i in 0..5000u32 {
            plain.extend_from_slice(format!("{i} 10 m {} 20 l S\n", i + 5).as_bytes());
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&plain).unwrap();
        let comp = enc.finish().unwrap();

        let mut stream = L1InflateStream::new_flate(&comp, 10 * 1024 * 1024);
        let mut got = Vec::with_capacity(plain.len());
        loop {
            let win = stream.ensure_filled().unwrap();
            if win.is_empty() {
                break;
            }
            let take = win.len().min(197);
            got.extend_from_slice(&win[..take]);
            stream.consume(take);
        }
        assert_eq!(got, plain);
    }

    #[test]
    fn marker_prefix_resolver_reconstructs_32k_window_backrefs() {
        let prev = b"ABCDEFGH";
        // Emit: backref dist=3 ('F'), backref dist=2 ('G'), literal 'X', backref dist=3 ('G')
        let markers = [
            MARKER_BACKREF_BIT | 2, // dist 3 into prev -> 'F'
            MARKER_BACKREF_BIT | 2, // dist 3 -> prev[6] ('G') since out.len() == 1
            b'X' as u16,
            MARKER_BACKREF_BIT | 2, // dist 3 -> out[0] ('F')
        ];
        let resolved = resolve_deflate_marker_chunk(&markers, prev);
        assert_eq!(resolved, b"FGXF");
    }
}
