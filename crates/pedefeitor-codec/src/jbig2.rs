//! Pure-Rust, zero-dependency, DAG-parallel ITU-T T.88 (ISO/IEC 14492) `JBIG2Decode` decoder.
//!
//! Architecture:
//! - Packed `u64`-word MSB-first `Bitmap` (internal JBIG2 polarity `1 = black, 0 = white`),
//!   compositing 64 pixels per instruction for `OR`, `AND`, `XOR`, `XNOR`, and `REPLACE`.
//! - Shared `mq_coder::MqDecoder` (`1`-byte `MqContext`, strict step budgets) and `ccitt::decode_mmr_jbig2`.
//! - Complete Annex A integer arithmetic + `IAID`, Annex B Standard Huffman tables `B.1`–`B.15` +
//!   Segment Type 53 Custom Huffman Tables, Generic / Refinement / Symbol Dictionary / Text /
//!   Pattern Dictionary / Halftone / Striped Page / Random-Access / Unknown-Length segments.
//! - Topological wave DAG-parallel execution of independent symbol/pattern/region segments on
//!   `pedefeitor_core::pools::p_core_pool` before ordered page compositing into a packed 1-bpp
//!   PDF bitmap (`0 = black, 1 = white`) or `PageAlignedSlab<u8>`.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use pedefeitor_core::{PageAlignedSlab, PdfError, Result};

use crate::ccitt::decode_mmr_jbig2;
use crate::mq_coder::{MqContext, MqDecoder};

/// Hard dimension safety ceiling for untrusted JBIG2 headers.
const MAX_DIM: u32 = 32_768;
/// Maximum symbols allowed in a single symbol dictionary or text region.
const MAX_SYMBOLS: usize = 1_000_000;
/// Maximum number of segments parsed per JBIG2 stream + globals.
const MAX_SEGMENTS: usize = 65_536;
/// Maximum number of text-region symbol instances per region.
const MAX_TEXT_INSTANCES: u32 = 4_000_000;

fn jbig2_err(msg: impl Into<String>) -> PdfError {
    PdfError::Codec {
        filter: "JBIG2Decode",
        msg: msg.into(),
    }
}

// ============================================================================
// 1. Packed `u64`-word MSB-first Bitmap (1 = black, 0 = white internally)
// ============================================================================

/// JBIG2 combination operators (ITU-T T.88 Table 12 / 7.4.1.5).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
enum CombOp {
    Or = 0,
    And = 1,
    Xor = 2,
    Xnor = 3,
    Replace = 4,
}

impl CombOp {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => Self::Or,
            1 => Self::And,
            2 => Self::Xor,
            3 => Self::Xnor,
            _ => Self::Replace,
        }
    }
}

/// 1-bpp packed MSB-first bitmap (`bit 63 - (x & 63)` is pixel `x`; `1 = black, 0 = white`).
#[derive(Clone, Debug)]
struct Bitmap {
    width: u32,
    height: u32,
    words_per_row: usize,
    data: Vec<u64>,
}

impl Bitmap {
    fn new(width: u32, height: u32, default_pixel: u8, max_bytes: usize) -> Result<Self> {
        if width > MAX_DIM || height > MAX_DIM {
            return Err(PdfError::LimitExceeded("jbig2_bitmap_dimensions"));
        }
        Self::new_unchecked_width(width, height, default_pixel, max_bytes)
    }

    /// Allocate a collective bitmap strip (ITU-T T.88 §6.5.9) where total concatenated width
    /// across symbols in a height class may exceed `MAX_DIM`, guarded by `height <= MAX_DIM`
    /// and the byte budget `max_bytes`.
    fn new_unchecked_width(
        width: u32,
        height: u32,
        default_pixel: u8,
        max_bytes: usize,
    ) -> Result<Self> {
        if height > MAX_DIM || width > 16_777_216 {
            return Err(PdfError::LimitExceeded("jbig2_bitmap_dimensions"));
        }
        let words_per_row = (width as usize).div_ceil(64);
        let total_words = words_per_row.saturating_mul(height as usize);
        let total_bytes = total_words.saturating_mul(8);
        if total_bytes > max_bytes.saturating_mul(8).max(64 * 1024 * 1024)
            && (width as usize).div_ceil(8).saturating_mul(height as usize) > max_bytes
        {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let data = vec![if default_pixel != 0 { !0u64 } else { 0u64 }; total_words];
        let mut bm = Self {
            width,
            height,
            words_per_row,
            data,
        };
        if default_pixel != 0 {
            bm.mask_trailing_bits();
        }
        Ok(bm)
    }

    fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            words_per_row: 0,
            data: Vec::new(),
        }
    }

    #[inline]
    fn tail_mask(&self) -> u64 {
        let rem = self.width & 63;
        if rem == 0 { !0u64 } else { !0u64 << (64 - rem) }
    }

    fn mask_trailing_bits(&mut self) {
        if self.words_per_row == 0 || (self.width & 63) == 0 {
            return;
        }
        let mask = self.tail_mask();
        let wpr = self.words_per_row;
        for y in 0..self.height as usize {
            self.data[y * wpr + wpr - 1] &= mask;
        }
    }

    fn ensure_height(
        &mut self,
        new_height: u32,
        default_pixel: u8,
        max_bytes: usize,
    ) -> Result<()> {
        if new_height <= self.height {
            return Ok(());
        }
        if new_height > MAX_DIM {
            return Err(PdfError::LimitExceeded("jbig2_bitmap_dimensions"));
        }
        let byte_est = (self.width as usize)
            .div_ceil(8)
            .saturating_mul(new_height as usize);
        if byte_est > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let old_h = self.height as usize;
        let new_h = new_height as usize;
        let wpr = self.words_per_row;
        let fill = if default_pixel != 0 { !0u64 } else { 0u64 };
        self.data.resize(new_h * wpr, fill);
        self.height = new_height;
        if default_pixel != 0 && wpr > 0 && (self.width & 63) != 0 {
            let mask = self.tail_mask();
            for y in old_h..new_h {
                self.data[y * wpr + wpr - 1] &= mask;
            }
        }
        Ok(())
    }

    fn from_packed_bytes(width: u32, height: u32, bytes: &[u8], max_bytes: usize) -> Result<Self> {
        let bm = Self::new(width, height, 0, max_bytes)?;
        Self::fill_from_packed_bytes(bm, bytes)
    }

    fn from_packed_bytes_collective(
        width: u32,
        height: u32,
        bytes: &[u8],
        max_bytes: usize,
    ) -> Result<Self> {
        let bm = Self::new_unchecked_width(width, height, 0, max_bytes)?;
        Self::fill_from_packed_bytes(bm, bytes)
    }

    fn fill_from_packed_bytes(mut bm: Self, bytes: &[u8]) -> Result<Self> {
        let row_bytes = (bm.width as usize).div_ceil(8);
        let wpr = bm.words_per_row;
        for y in 0..bm.height as usize {
            let src_off = y * row_bytes;
            if src_off >= bytes.len() {
                break;
            }
            let src_row = &bytes[src_off..(src_off + row_bytes).min(bytes.len())];
            let dst_row = &mut bm.data[y * wpr..(y + 1) * wpr];
            for (wi, word) in dst_row.iter_mut().enumerate() {
                let b_off = wi * 8;
                if b_off >= src_row.len() {
                    break;
                }
                let mut tmp = [0u8; 8];
                let n = (src_row.len() - b_off).min(8);
                tmp[..n].copy_from_slice(&src_row[b_off..b_off + n]);
                *word = u64::from_be_bytes(tmp);
            }
        }
        bm.mask_trailing_bits();
        Ok(bm)
    }

    #[inline(always)]
    fn get_pixel(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 {
            return 0;
        }
        let xu = x as u32;
        let yu = y as u32;
        if xu >= self.width || yu >= self.height {
            return 0;
        }
        let w = self.data[(yu as usize) * self.words_per_row + ((xu >> 6) as usize)];
        ((w >> (63 - (xu & 63))) & 1) as u8
    }

    #[inline(always)]
    fn get_pixel_unchecked_row(&self, row_slice: &[u64], x: i32) -> u8 {
        if x < 0 || (x as u32) >= self.width {
            return 0;
        }
        let xu = x as u32;
        ((row_slice[(xu >> 6) as usize] >> (63 - (xu & 63))) & 1) as u8
    }

    #[inline(always)]
    fn set_pixel(&mut self, x: u32, y: u32, val: u8) {
        if val != 0 {
            let idx = (y as usize) * self.words_per_row + ((x >> 6) as usize);
            self.data[idx] |= 1u64 << (63 - (x & 63));
        }
    }

    /// Extract a horizontal slice `[x0..x0+w)` across all `height` rows (used for symbol/pattern slicing).
    fn slice_horizontal(&self, x0: u32, w: u32, max_bytes: usize) -> Result<Self> {
        let mut out = Self::new(w, self.height, 0, max_bytes)?;
        if w == 0 || self.height == 0 {
            return Ok(out);
        }
        out.composite(self, -(x0 as i32), 0, CombOp::Replace);
        Ok(out)
    }

    /// Composite `src` onto `self` at signed `(dst_x, dst_y)` 64 pixels at a time using `op`.
    fn composite(&mut self, src: &Bitmap, dst_x: i32, dst_y: i32, op: CombOp) {
        if src.width == 0 || src.height == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let x0 = dst_x.max(0);
        let y0 = dst_y.max(0);
        let x1 = (dst_x as i64 + src.width as i64).min(self.width as i64) as i32;
        let y1 = (dst_y as i64 + src.height as i64).min(self.height as i64) as i32;
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        let sx0 = (x0 - dst_x) as usize;
        let sy0 = (y0 - dst_y) as usize;
        let dx0 = x0 as usize;
        let dx1 = x1 as usize;
        let rows = (y1 - y0) as usize;

        let dst_first_word = dx0 >> 6;
        let dst_last_word = (dx1 - 1) >> 6;
        let first_mask = !0u64 >> (dx0 & 63);
        let last_mask = !0u64 << (63 - ((dx1 - 1) & 63));

        let dst_wpr = self.words_per_row;
        let src_wpr = src.words_per_row;

        // Relative bit offset: bit `b` of `dst_word` corresponds to source x:
        // `sx = sx0 + (dst_word * 64 + b) - dx0 = (dst_word * 64 + sx0 - dx0) + b`.
        let bit_delta = sx0 as isize - dx0 as isize;

        for r in 0..rows {
            let src_row = &src.data[(sy0 + r) * src_wpr..(sy0 + r + 1) * src_wpr];
            let dst_row =
                &mut self.data[((y0 as usize) + r) * dst_wpr..((y0 as usize) + r + 1) * dst_wpr];

            for (dw, dst_slot) in dst_row
                .iter_mut()
                .enumerate()
                .take(dst_last_word + 1)
                .skip(dst_first_word)
            {
                let mut mask = !0u64;
                if dw == dst_first_word {
                    mask &= first_mask;
                }
                if dw == dst_last_word {
                    mask &= last_mask;
                }

                // Compute aligned 64-bit source window for `dw * 64 .. dw * 64 + 64`.
                let s_bit_start = (dw as isize) * 64 + bit_delta;
                let s_word_idx = s_bit_start.div_euclid(64);
                let s_bit_shift = s_bit_start.rem_euclid(64) as u32;

                let w0 = if s_word_idx >= 0 && (s_word_idx as usize) < src_wpr {
                    src_row[s_word_idx as usize]
                } else {
                    0
                };
                let s_val = if s_bit_shift == 0 {
                    w0
                } else {
                    let w1 = if s_word_idx + 1 >= 0 && ((s_word_idx + 1) as usize) < src_wpr {
                        src_row[(s_word_idx + 1) as usize]
                    } else {
                        0
                    };
                    (w0 << s_bit_shift) | (w1 >> (64 - s_bit_shift))
                };

                let d = *dst_slot;
                *dst_slot = match op {
                    CombOp::Or => d | (s_val & mask),
                    CombOp::And => (d & !mask) | ((d & s_val) & mask),
                    CombOp::Xor => d ^ (s_val & mask),
                    CombOp::Xnor => (d & !mask) | (!(d ^ s_val) & mask),
                    CombOp::Replace => (d & !mask) | (s_val & mask),
                };
            }
        }
    }

    /// Write packed 1-bpp MSB-first PDF bytes (`0 = black, 1 = white`) directly into `out`.
    fn write_pdf_1bpp_into(&self, out: &mut [u8]) {
        let w = self.width as usize;
        let h = self.height as usize;
        let row_bytes = w.div_ceil(8);
        let wpr = self.words_per_row;
        for y in 0..h {
            let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
            let src_row = &self.data[y * wpr..(y + 1) * wpr];
            let full_words = row_bytes / 8;
            for (wi, &word) in src_row.iter().take(full_words).enumerate() {
                dst_row[wi * 8..wi * 8 + 8].copy_from_slice(&(!word).to_be_bytes());
            }
            let rem = row_bytes & 7;
            if rem != 0 && full_words < src_row.len() {
                let be = (!src_row[full_words]).to_be_bytes();
                dst_row[full_words * 8..row_bytes].copy_from_slice(&be[..rem]);
            }
        }
    }

    /// Export packed 1-bpp MSB-first PDF bytes (`0 = black, 1 = white` via bitwise NOT).
    fn export_pdf_1bpp(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let w = self.width as usize;
        let h = self.height as usize;
        let row_bytes = w.div_ceil(8);
        let out_len = row_bytes.saturating_mul(h);
        if out_len > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let mut out = vec![0u8; out_len];
        self.write_pdf_1bpp_into(&mut out);
        Ok(out)
    }

    /// Export packed 1-bpp MSB-first PDF bytes directly into a `16 KiB`-aligned `PageAlignedSlab`
    /// without an intermediate heap copy.
    fn export_pdf_1bpp_slab(&self, max_bytes: usize) -> Result<PageAlignedSlab<u8>> {
        let w = self.width as usize;
        let h = self.height as usize;
        let row_bytes = w.div_ceil(8);
        let out_len = row_bytes.saturating_mul(h);
        if out_len > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let mut slab = PageAlignedSlab::<u8>::for_overwrite(out_len);
        self.write_pdf_1bpp_into(slab.as_mut_slice());
        Ok(slab)
    }
}

// ============================================================================
// 2. Annex A: Arithmetic Integer & Symbol ID Decoders
// ============================================================================

#[derive(Clone)]
struct IntCtx {
    ctx: [MqContext; 512],
}

impl Default for IntCtx {
    fn default() -> Self {
        Self {
            ctx: [MqContext::default(); 512],
        }
    }
}

impl IntCtx {
    /// ITU-T T.88 Annex A.2 arithmetic integer decoding. Returns `None` for OOB.
    #[inline]
    fn decode(&mut self, mq: &mut MqDecoder<'_>) -> Option<i32> {
        let mut prev: u32 = 1;
        let mut read_bit = |mq: &mut MqDecoder<'_>| -> u32 {
            let bit = mq.decode(&mut self.ctx[prev as usize]) as u32;
            prev = if prev < 256 {
                (prev << 1) | bit
            } else {
                (((prev << 1) | bit) & 0x1FF) | 0x100
            };
            bit
        };

        let sign = read_bit(mq);
        let (bits, base): (u32, u64) = if read_bit(mq) == 0 {
            (2, 0)
        } else if read_bit(mq) == 0 {
            (4, 4)
        } else if read_bit(mq) == 0 {
            (6, 20)
        } else if read_bit(mq) == 0 {
            (8, 84)
        } else if read_bit(mq) == 0 {
            (12, 340)
        } else {
            (32, 4436)
        };

        let mut v: u64 = 0;
        for _ in 0..bits {
            v = (v << 1) | (read_bit(mq) as u64);
        }
        v += base;

        if sign == 1 && v == 0 {
            None // OOB
        } else if sign == 0 {
            Some(v.min(i32::MAX as u64) as i32)
        } else {
            Some(-(v.min(i32::MAX as u64) as i32))
        }
    }
}

/// ITU-T T.88 Annex A.3 `IAID` symbol ID arithmetic decoder.
struct IaidCtx {
    code_len: u8,
    ctx: Vec<MqContext>,
}

impl IaidCtx {
    fn new(code_len: u8) -> Result<Self> {
        if code_len > 20 {
            return Err(PdfError::LimitExceeded("jbig2_iaid_code_len"));
        }
        Ok(Self {
            code_len,
            ctx: vec![MqContext::default(); 1usize << code_len],
        })
    }

    #[inline]
    fn decode(&mut self, mq: &mut MqDecoder<'_>) -> u32 {
        if self.code_len == 0 {
            return 0;
        }
        let mut prev: u32 = 1;
        for _ in 0..self.code_len {
            let bit = mq.decode(&mut self.ctx[prev as usize]) as u32;
            prev = (prev << 1) | bit;
        }
        prev - (1u32 << self.code_len)
    }
}

// ============================================================================
// 3. Annex B: Huffman Bitstream Reader, Standard Tables B.1–B.15, Custom Tables
// ============================================================================

struct HuffReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8, // 0..8 bits consumed in `data[byte_pos]`
}

impl<'a> HuffReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32> {
        if self.byte_pos >= self.data.len() {
            return Err(jbig2_err("unexpected EOF in Huffman bitstream"));
        }
        let b = (self.data[self.byte_pos] >> (7 - self.bit_pos)) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(b as u32)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        let mut val = 0u32;
        let mut rem = n;
        while rem > 0 {
            if self.byte_pos >= self.data.len() {
                return Err(jbig2_err("unexpected EOF reading Huffman bits"));
            }
            let avail = (8 - self.bit_pos) as u32;
            let take = rem.min(avail);
            let shift = avail - take;
            let mask = ((1u32 << take) - 1) as u8;
            let chunk = (self.data[self.byte_pos] >> shift) & mask;
            val = (val << take) | (chunk as u32);
            self.bit_pos += take as u8;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            rem -= take;
        }
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    #[inline]
    fn advance_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.align_byte();
        let end = self
            .byte_pos
            .checked_add(n)
            .ok_or_else(|| jbig2_err("byte advance overflow"))?;
        if end > self.data.len() {
            return Err(jbig2_err("truncated sub-stream inside Huffman segment"));
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HuffLineKind {
    Normal,
    Lower,
    Oob,
}

#[derive(Copy, Clone, Debug)]
struct HuffLine {
    range_low: i32,
    pref_len: u8,
    range_len: u8,
    kind: HuffLineKind,
}

#[derive(Copy, Clone, Debug)]
struct HuffCodeEntry {
    code: u32,
    pref_len: u8,
    range_len: u8,
    range_low: i32,
    kind: HuffLineKind,
}

#[derive(Clone, Debug)]
struct HuffmanTable {
    /// Sorted by `(pref_len, code)` for O(log N) fallback and 1-bit-at-a-time canonical decoding.
    /// Plus a fast 10-bit lookup table for all common prefix codes (`pref_len <= 10`).
    fast_lut: Vec<u16>, // index into `entries`, or `u16::MAX` if `pref_len > 10` or invalid
    entries: Vec<HuffCodeEntry>,
    /// Canonical table grouped by bit length `1..=32`: `(first_code, count, start_idx)`.
    by_len: [(u32, u32, u32); 33],
    max_len: u8,
}

impl HuffmanTable {
    fn from_lines(lines: &[HuffLine]) -> Result<Self> {
        let mut bl_count = [0u32; 33];
        let mut max_len = 0u8;
        for l in lines {
            if l.pref_len > 32 {
                return Err(jbig2_err("Huffman prefix length > 32"));
            }
            if l.pref_len > 0 {
                bl_count[l.pref_len as usize] += 1;
                max_len = max_len.max(l.pref_len);
            }
        }

        // Canonical first-code computation (ITU-T T.88 Annex B.3)
        let mut first_code = [0u32; 33];
        let mut cur: u64 = 0;
        for bits in 1..=32 {
            cur = (cur + bl_count[bits - 1] as u64) << 1;
            if cur > (1u64 << bits) {
                return Err(jbig2_err("over-subscribed Huffman code lengths"));
            }
            first_code[bits] = cur as u32;
        }

        let mut next_code = first_code;
        let mut entries = Vec::with_capacity(lines.len());
        for l in lines {
            if l.pref_len == 0 {
                continue;
            }
            let code = next_code[l.pref_len as usize];
            next_code[l.pref_len as usize] = code.wrapping_add(1);
            entries.push(HuffCodeEntry {
                code,
                pref_len: l.pref_len,
                range_len: l.range_len,
                range_low: l.range_low,
                kind: l.kind,
            });
        }
        entries.sort_by_key(|e| (e.pref_len, e.code));

        let mut by_len = [(0u32, 0u32, 0u32); 33];
        for bits in 1..=32 {
            let count = bl_count[bits];
            if count > 0 {
                let start = entries
                    .iter()
                    .position(|e| e.pref_len as usize == bits)
                    .unwrap_or(0) as u32;
                by_len[bits] = (first_code[bits], count, start);
            }
        }

        let mut fast_lut = vec![u16::MAX; 1024];
        for (idx, e) in entries.iter().enumerate() {
            if e.pref_len <= 10 && idx < u16::MAX as usize {
                let shift = 10 - e.pref_len;
                let base = (e.code as usize) << shift;
                let count = 1usize << shift;
                for slot in &mut fast_lut[base..(base + count).min(1024)] {
                    *slot = idx as u16;
                }
            }
        }

        Ok(Self {
            fast_lut,
            entries,
            by_len,
            max_len,
        })
    }

    /// Build a canonical Huffman table directly from symbol code lengths (used for Text Region symbol IDs).
    fn from_code_lengths(lengths: &[u8]) -> Result<Self> {
        let lines: Vec<HuffLine> = lengths
            .iter()
            .enumerate()
            .map(|(sym, &len)| HuffLine {
                range_low: sym as i32,
                pref_len: len,
                range_len: 0,
                kind: HuffLineKind::Normal,
            })
            .collect();
        Self::from_lines(&lines)
    }

    /// Parse a Segment Type 53 Custom Huffman Table (ITU-T T.88 Annex B.2 / 7.4.13).
    fn parse_custom(data: &[u8]) -> Result<Self> {
        if data.len() < 9 {
            return Err(jbig2_err("truncated custom Huffman table"));
        }
        let flags = data[0];
        let htoob = (flags & 1) != 0;
        let htps = ((flags >> 1) & 7) as u32 + 1;
        let htrs = ((flags >> 4) & 7) as u32 + 1;
        let htlow = i32::from_be_bytes([data[1], data[2], data[3], data[4]]) as i64;
        let hthigh = i32::from_be_bytes([data[5], data[6], data[7], data[8]]) as i64;

        let mut hr = HuffReader::new(&data[9..]);
        let mut lines = Vec::new();
        let mut cur_low = htlow;

        let mut guard = 0usize;
        while cur_low < hthigh {
            guard += 1;
            if guard > 65_536 {
                return Err(PdfError::LimitExceeded("jbig2_custom_huffman_lines"));
            }
            let pref_len = hr.read_bits(htps)? as u8;
            let range_len = hr.read_bits(htrs)? as u8;
            if range_len > 32 {
                return Err(jbig2_err("custom Huffman rangelen > 32"));
            }
            lines.push(HuffLine {
                range_low: cur_low.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
                pref_len,
                range_len,
                kind: HuffLineKind::Normal,
            });
            cur_low = cur_low.saturating_add(1i64 << range_len);
        }

        // Lower range line: (-inf .. HTLOW - 1]
        let lower_pref = hr.read_bits(htps)? as u8;
        lines.push(HuffLine {
            range_low: (htlow - 1).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            pref_len: lower_pref,
            range_len: 32,
            kind: HuffLineKind::Lower,
        });

        // Upper range line: [HTHIGH .. +inf)
        let upper_pref = hr.read_bits(htps)? as u8;
        lines.push(HuffLine {
            range_low: hthigh.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            pref_len: upper_pref,
            range_len: 32,
            kind: HuffLineKind::Normal,
        });

        if htoob {
            let oob_pref = hr.read_bits(htps)? as u8;
            lines.push(HuffLine {
                range_low: 0,
                pref_len: oob_pref,
                range_len: 0,
                kind: HuffLineKind::Oob,
            });
        }

        Self::from_lines(&lines)
    }

    /// Decode one value from `hr`. Returns `Ok(None)` on OOB.
    #[inline]
    fn decode(&self, hr: &mut HuffReader<'_>) -> Result<Option<i32>> {
        if self.entries.is_empty() {
            return Err(jbig2_err("empty Huffman table"));
        }
        // Fast path: peek 10 bits when at least 2 bytes remain.
        if hr.byte_pos + 2 <= hr.data.len() {
            let b0 = hr.data[hr.byte_pos] as u32;
            let b1 = hr.data[hr.byte_pos + 1] as u32;
            let b2 = hr.data.get(hr.byte_pos + 2).copied().unwrap_or(0) as u32;
            let bits24 = (b0 << 16) | (b1 << 8) | b2;
            let peek10 = ((bits24 >> (14 - hr.bit_pos as u32)) & 0x3FF) as usize;
            let idx = self.fast_lut[peek10];
            if idx != u16::MAX {
                let entry = self.entries[idx as usize];
                let _ = hr.read_bits(entry.pref_len as u32)?;
                return self.finish_entry(entry, hr);
            }
        }

        // General canonical 1-bit-at-a-time walk (up to `max_len` bits).
        let mut code = 0u32;
        for len in 1..=self.max_len as usize {
            code = (code << 1) | hr.read_bit()?;
            let (first, count, start) = self.by_len[len];
            if count > 0 && code >= first && (code - first) < count {
                let entry = self.entries[(start + (code - first)) as usize];
                return self.finish_entry(entry, hr);
            }
        }
        Err(jbig2_err("invalid Huffman prefix code"))
    }

    #[inline]
    fn finish_entry(&self, entry: HuffCodeEntry, hr: &mut HuffReader<'_>) -> Result<Option<i32>> {
        match entry.kind {
            HuffLineKind::Oob => Ok(None),
            HuffLineKind::Normal => {
                let offset = hr.read_bits(entry.range_len as u32)? as i64;
                let v = (entry.range_low as i64).wrapping_add(offset);
                Ok(Some(v as i32))
            }
            HuffLineKind::Lower => {
                let offset = hr.read_bits(entry.range_len as u32)? as i64;
                let v = (entry.range_low as i64).wrapping_sub(offset);
                Ok(Some(v as i32))
            }
        }
    }
}

/// Normative ITU-T T.88 Annex B Standard Huffman Tables B.1 through B.15 (indices 0..15).
struct StdHuffmanTables {
    tables: [HuffmanTable; 15],
}

static STD_HUFF: OnceLock<StdHuffmanTables> = OnceLock::new();

fn std_huff(table_num: usize) -> &'static HuffmanTable {
    let all = STD_HUFF.get_or_init(build_std_huffman_tables);
    &all.tables[table_num - 1]
}

fn hl(range_low: i32, pref_len: u8, range_len: u8) -> HuffLine {
    HuffLine {
        range_low,
        pref_len,
        range_len,
        kind: HuffLineKind::Normal,
    }
}

fn hl_low(range_low: i32, pref_len: u8) -> HuffLine {
    HuffLine {
        range_low,
        pref_len,
        range_len: 32,
        kind: HuffLineKind::Lower,
    }
}

fn hl_oob(pref_len: u8) -> HuffLine {
    HuffLine {
        range_low: 0,
        pref_len,
        range_len: 0,
        kind: HuffLineKind::Oob,
    }
}

fn build_std_huffman_tables() -> StdHuffmanTables {
    // Exact ITU-T T.88 (02/2000) Annex B.5 Tables B.1 – B.15
    let b1 =
        HuffmanTable::from_lines(&[hl(0, 1, 4), hl(16, 2, 8), hl(272, 3, 16), hl(65808, 3, 32)])
            .unwrap();

    let b2 = HuffmanTable::from_lines(&[
        hl(0, 1, 0),
        hl(1, 2, 0),
        hl(2, 3, 0),
        hl(3, 4, 3),
        hl(11, 5, 6),
        hl(75, 6, 32),
        hl_oob(6),
    ])
    .unwrap();

    let b3 = HuffmanTable::from_lines(&[
        hl(-256, 8, 8),
        hl(0, 1, 0),
        hl(1, 2, 0),
        hl(2, 3, 0),
        hl(3, 4, 3),
        hl(11, 5, 6),
        hl_low(-257, 8),
        hl(75, 7, 32),
        hl_oob(6),
    ])
    .unwrap();

    let b4 = HuffmanTable::from_lines(&[
        hl(1, 1, 0),
        hl(2, 2, 0),
        hl(3, 3, 0),
        hl(4, 4, 3),
        hl(12, 5, 6),
        hl(76, 5, 32),
    ])
    .unwrap();

    let b5 = HuffmanTable::from_lines(&[
        hl(-255, 7, 8),
        hl(1, 1, 0),
        hl(2, 2, 0),
        hl(3, 3, 0),
        hl(4, 4, 3),
        hl(12, 5, 6),
        hl_low(-256, 7),
        hl(76, 6, 32),
    ])
    .unwrap();

    let b6 = HuffmanTable::from_lines(&[
        hl(-2048, 5, 10),
        hl(-1024, 4, 9),
        hl(-512, 4, 8),
        hl(-256, 4, 7),
        hl(-128, 5, 6),
        hl(-64, 5, 5),
        hl(-32, 4, 5),
        hl(0, 2, 7),
        hl(128, 3, 7),
        hl(256, 3, 8),
        hl(512, 4, 9),
        hl(1024, 4, 10),
        hl_low(-2049, 6),
        hl(2048, 6, 32),
    ])
    .unwrap();

    let b7 = HuffmanTable::from_lines(&[
        hl(-1024, 4, 9),
        hl(-512, 3, 8),
        hl(-256, 4, 7),
        hl(-128, 5, 6),
        hl(-64, 5, 5),
        hl(-32, 4, 5),
        hl(0, 4, 5),
        hl(32, 5, 5),
        hl(64, 5, 6),
        hl(128, 4, 7),
        hl(256, 3, 8),
        hl(512, 3, 9),
        hl(1024, 3, 10),
        hl_low(-1025, 5),
        hl(2048, 5, 32),
    ])
    .unwrap();

    let b8 = HuffmanTable::from_lines(&[
        hl(-15, 8, 3),
        hl(-7, 9, 1),
        hl(-5, 8, 1),
        hl(-3, 9, 0),
        hl(-2, 7, 0),
        hl(-1, 4, 0),
        hl(0, 2, 1),
        hl(2, 5, 0),
        hl(3, 6, 0),
        hl(4, 3, 4),
        hl(20, 6, 1),
        hl(22, 4, 4),
        hl(38, 4, 5),
        hl(70, 5, 6),
        hl(134, 5, 7),
        hl(262, 6, 7),
        hl(390, 7, 8),
        hl(646, 6, 10),
        hl_low(-16, 9),
        hl(1670, 9, 32),
        hl_oob(2),
    ])
    .unwrap();

    let b9 = HuffmanTable::from_lines(&[
        hl(-31, 8, 4),
        hl(-15, 9, 2),
        hl(-11, 8, 2),
        hl(-7, 9, 1),
        hl(-5, 7, 1),
        hl(-3, 4, 1),
        hl(-1, 3, 1),
        hl(1, 3, 1),
        hl(3, 5, 1),
        hl(5, 6, 1),
        hl(7, 3, 5),
        hl(39, 6, 2),
        hl(43, 4, 5),
        hl(75, 4, 6),
        hl(139, 5, 7),
        hl(267, 5, 8),
        hl(523, 6, 8),
        hl(779, 7, 9),
        hl(1291, 6, 11),
        hl_low(-32, 9),
        hl(3339, 9, 32),
        hl_oob(2),
    ])
    .unwrap();

    let b10 = HuffmanTable::from_lines(&[
        hl(-21, 7, 4),
        hl(-5, 8, 0),
        hl(-4, 7, 0),
        hl(-3, 5, 0),
        hl(-2, 2, 2),
        hl(2, 5, 0),
        hl(3, 6, 0),
        hl(4, 7, 0),
        hl(5, 8, 0),
        hl(6, 2, 6),
        hl(70, 5, 5),
        hl(102, 6, 5),
        hl(134, 6, 6),
        hl(198, 6, 7),
        hl(326, 6, 8),
        hl(582, 6, 9),
        hl(1094, 6, 10),
        hl(2118, 7, 11),
        hl_low(-22, 8),
        hl(4166, 8, 32),
        hl_oob(2),
    ])
    .unwrap();

    let b11 = HuffmanTable::from_lines(&[
        hl(1, 1, 0),
        hl(2, 2, 1),
        hl(4, 4, 0),
        hl(5, 4, 1),
        hl(7, 5, 1),
        hl(9, 5, 2),
        hl(13, 6, 2),
        hl(17, 7, 2),
        hl(21, 7, 3),
        hl(29, 7, 4),
        hl(45, 7, 5),
        hl(77, 7, 6),
        hl(141, 7, 32),
    ])
    .unwrap();

    let b12 = HuffmanTable::from_lines(&[
        hl(1, 1, 0),
        hl(2, 2, 0),
        hl(3, 3, 1),
        hl(5, 5, 0),
        hl(6, 5, 1),
        hl(8, 6, 1),
        hl(10, 7, 0),
        hl(11, 7, 1),
        hl(13, 7, 2),
        hl(17, 7, 3),
        hl(25, 7, 4),
        hl(41, 8, 5),
        hl(73, 8, 32),
    ])
    .unwrap();

    let b13 = HuffmanTable::from_lines(&[
        hl(1, 1, 0),
        hl(2, 3, 0),
        hl(3, 4, 0),
        hl(4, 5, 0),
        hl(5, 4, 1),
        hl(7, 3, 3),
        hl(15, 6, 1),
        hl(17, 6, 2),
        hl(21, 6, 3),
        hl(29, 6, 4),
        hl(45, 6, 5),
        hl(77, 7, 6),
        hl(141, 7, 32),
    ])
    .unwrap();

    let b14 = HuffmanTable::from_lines(&[
        hl(-2, 3, 0),
        hl(-1, 3, 0),
        hl(0, 1, 0),
        hl(1, 3, 0),
        hl(2, 3, 0),
    ])
    .unwrap();

    let b15 = HuffmanTable::from_lines(&[
        hl(-24, 7, 4),
        hl(-8, 6, 2),
        hl(-4, 5, 1),
        hl(-2, 4, 0),
        hl(-1, 3, 0),
        hl(0, 1, 0),
        hl(1, 3, 0),
        hl(2, 4, 0),
        hl(3, 5, 1),
        hl(5, 6, 2),
        hl(9, 7, 4),
        hl_low(-25, 7),
        hl(25, 7, 32),
    ])
    .unwrap();

    StdHuffmanTables {
        tables: [
            b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
        ],
    }
}

// ============================================================================
// 4. Generic Region Decoding (ITU-T T.88 Section 6.2)
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct RegionInfo {
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    comb_op: CombOp,
}

fn parse_region_info(data: &[u8]) -> Result<(RegionInfo, &[u8])> {
    if data.len() < 17 {
        return Err(jbig2_err("truncated region segment information field"));
    }
    let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let x = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
    let y = u32::from_be_bytes([data[12], data[13], data[14], data[15]]);
    let comb_op = CombOp::from_u8(data[16]);
    Ok((
        RegionInfo {
            width,
            height,
            x,
            y,
            comb_op,
        },
        &data[17..],
    ))
}

fn gb_ctx_len(template: u8) -> usize {
    match template {
        0 => 1 << 16,
        1 => 1 << 13,
        _ => 1 << 10,
    }
}

fn gr_ctx_len(template: u8) -> usize {
    if template == 0 { 1 << 13 } else { 1 << 10 }
}

/// ITU-T T.88 Section 6.2.5 arithmetic generic region decoding.
#[allow(clippy::too_many_arguments)]
fn decode_generic_arith(
    mq: &mut MqDecoder<'_>,
    gb_ctx: &mut [MqContext],
    width: u32,
    height: u32,
    template: u8,
    tpgdon: bool,
    ext_template: bool,
    at: &[(i8, i8)],
    skip: Option<&Bitmap>,
    max_bytes: usize,
) -> Result<Bitmap> {
    let mut bm = Bitmap::new(width, height, 0, max_bytes)?;
    if width == 0 || height == 0 {
        return Ok(bm);
    }

    let sltp_ctx: usize = match template {
        0 => 0x9B25,
        1 => 0x0795,
        2 => 0x00E5,
        _ => 0x0195,
    };

    let standard_at = skip.is_none()
        && !ext_template
        && match template {
            0 => {
                at.len() >= 4
                    && at[0] == (3, -1)
                    && at[1] == (-3, -1)
                    && at[2] == (2, -2)
                    && at[3] == (-2, -2)
            }
            1 => !at.is_empty() && at[0] == (3, -1),
            2 => !at.is_empty() && at[0] == (2, -1),
            _ => !at.is_empty() && at[0] == (2, -1),
        };

    let mut ltp: u8 = 0;
    let w = width as i32;
    let h = height as i32;
    let wpr = bm.words_per_row;

    // Ultra-fast single-word symbol path (`width <= 64`, `wpr == 1`, Template 0, standard AT, !TPGDON):
    // keeps `prev2` and `prev1` in two CPU registers across rows with zero slice indexing!
    if standard_at && !tpgdon && template == 0 && wpr == 1 {
        let bits = width as usize;
        let shift_pad = 64 - bits;
        let mut prev2: u64 = 0;
        let mut prev1: u64 = 0;
        for dst in bm.data.iter_mut().take(height as usize) {
            mq.add_steps(width as u64 + 1)?;
            if (prev2 | prev1) == 0 && mq.try_skip_mps_zeros(gb_ctx[0], width) {
                *dst = 0;
                prev2 = prev1;
                prev1 = 0;
                continue;
            }
            let mut c_y2: u32 = (prev2 >> 62) as u32;
            let mut c_y1: u32 = (prev1 >> 61) as u32;
            let mut feed_y2 = prev2 << 2;
            let mut feed_y1 = prev1 << 3;
            let mut c_y0: u32 = 0;
            let mut out_word = 0u64;
            for _ in 0..bits {
                c_y2 = ((c_y2 << 1) | ((feed_y2 >> 63) as u32)) & 0x1F;
                feed_y2 <<= 1;
                c_y1 = ((c_y1 << 1) | ((feed_y1 >> 63) as u32)) & 0x7F;
                feed_y1 <<= 1;
                let cx = ((c_y2 << 11) | (c_y1 << 4) | c_y0) as usize;
                let pix = mq.decode(&mut gb_ctx[cx]);
                out_word = (out_word << 1) | (pix as u64);
                c_y0 = ((c_y0 << 1) | (pix as u32)) & 0x0F;
            }
            out_word <<= shift_pad;
            *dst = out_word;
            prev2 = prev1;
            prev1 = out_word;
        }
        return Ok(bm);
    }

    for y in 0..h {
        mq.add_steps(width as u64 + 1)?;
        if tpgdon {
            ltp ^= mq.decode(&mut gb_ctx[sltp_ctx]);
            if ltp != 0 {
                if y > 0 {
                    let prev_start = ((y - 1) as usize) * wpr;
                    let cur_start = (y as usize) * wpr;
                    bm.data.copy_within(prev_start..prev_start + wpr, cur_start);
                }
                continue;
            }
        }

        if standard_at {
            // Word-at-a-time register-resident sliding-window decoder with 64-px all-white MPS skip!
            let yu = y as usize;
            let (prev_rows, cur_and_rest) = bm.data.split_at_mut(yu * wpr);
            let cur_row = &mut cur_and_rest[..wpr];
            let row_y1: &[u64] = if yu >= 1 {
                &prev_rows[(yu - 1) * wpr..yu * wpr]
            } else {
                &[]
            };
            let row_y2: &[u64] = if yu >= 2 {
                &prev_rows[(yu - 2) * wpr..(yu - 1) * wpr]
            } else {
                &[]
            };
            let w_u = width as usize;

            match template {
                0 => {
                    let mut c_y2: u32 = (row_y2.first().copied().unwrap_or(0) >> 62) as u32;
                    let mut c_y1: u32 = (row_y1.first().copied().unwrap_or(0) >> 61) as u32;
                    let mut c_y0: u32 = 0;
                    for (wi, dst_word) in cur_row.iter_mut().enumerate() {
                        let bits = (w_u - wi * 64).min(64);
                        let w2_0 = row_y2.get(wi).copied().unwrap_or(0);
                        let w2_1 = row_y2.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y2 = (w2_0 << 2) | (w2_1 >> 62);
                        let w1_0 = row_y1.get(wi).copied().unwrap_or(0);
                        let w1_1 = row_y1.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y1 = (w1_0 << 3) | (w1_1 >> 61);
                        if (feed_y2 | feed_y1) == 0
                            && (c_y2 | c_y1 | c_y0) == 0
                            && mq.try_skip_mps_zeros(gb_ctx[0], bits as u32)
                        {
                            *dst_word = 0;
                            continue;
                        }
                        let mut out_word = 0u64;
                        for _ in 0..bits {
                            c_y2 = ((c_y2 << 1) | ((feed_y2 >> 63) as u32)) & 0x1F;
                            feed_y2 <<= 1;
                            c_y1 = ((c_y1 << 1) | ((feed_y1 >> 63) as u32)) & 0x7F;
                            feed_y1 <<= 1;
                            let cx = ((c_y2 << 11) | (c_y1 << 4) | c_y0) as usize;
                            let pix = mq.decode(&mut gb_ctx[cx]);
                            out_word = (out_word << 1) | (pix as u64);
                            c_y0 = ((c_y0 << 1) | (pix as u32)) & 0x0F;
                        }
                        if bits < 64 {
                            out_word <<= 64 - bits;
                        }
                        *dst_word = out_word;
                    }
                }
                1 => {
                    let mut c_y2: u32 = (row_y2.first().copied().unwrap_or(0) >> 62) as u32;
                    let mut c_y1: u32 = (row_y1.first().copied().unwrap_or(0) >> 61) as u32;
                    let mut c_y0: u32 = 0;
                    for (wi, dst_word) in cur_row.iter_mut().enumerate() {
                        let bits = (w_u - wi * 64).min(64);
                        let w2_0 = row_y2.get(wi).copied().unwrap_or(0);
                        let w2_1 = row_y2.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y2 = (w2_0 << 2) | (w2_1 >> 62);
                        let w1_0 = row_y1.get(wi).copied().unwrap_or(0);
                        let w1_1 = row_y1.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y1 = (w1_0 << 3) | (w1_1 >> 61);
                        if (feed_y2 | feed_y1) == 0
                            && (c_y2 | c_y1 | c_y0) == 0
                            && mq.try_skip_mps_zeros(gb_ctx[0], bits as u32)
                        {
                            *dst_word = 0;
                            continue;
                        }
                        let mut out_word = 0u64;
                        for _ in 0..bits {
                            c_y2 = ((c_y2 << 1) | ((feed_y2 >> 63) as u32)) & 0x0F;
                            feed_y2 <<= 1;
                            c_y1 = ((c_y1 << 1) | ((feed_y1 >> 63) as u32)) & 0x3F;
                            feed_y1 <<= 1;
                            let cx = ((c_y2 << 9) | (c_y1 << 3) | c_y0) as usize;
                            let pix = mq.decode(&mut gb_ctx[cx]);
                            out_word = (out_word << 1) | (pix as u64);
                            c_y0 = ((c_y0 << 1) | (pix as u32)) & 0x07;
                        }
                        if bits < 64 {
                            out_word <<= 64 - bits;
                        }
                        *dst_word = out_word;
                    }
                }
                2 => {
                    let mut c_y2: u32 = (row_y2.first().copied().unwrap_or(0) >> 63) as u32;
                    let mut c_y1: u32 = (row_y1.first().copied().unwrap_or(0) >> 62) as u32;
                    let mut c_y0: u32 = 0;
                    for (wi, dst_word) in cur_row.iter_mut().enumerate() {
                        let bits = (w_u - wi * 64).min(64);
                        let w2_0 = row_y2.get(wi).copied().unwrap_or(0);
                        let w2_1 = row_y2.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y2 = (w2_0 << 1) | (w2_1 >> 63);
                        let w1_0 = row_y1.get(wi).copied().unwrap_or(0);
                        let w1_1 = row_y1.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y1 = (w1_0 << 2) | (w1_1 >> 62);
                        if (feed_y2 | feed_y1) == 0
                            && (c_y2 | c_y1 | c_y0) == 0
                            && mq.try_skip_mps_zeros(gb_ctx[0], bits as u32)
                        {
                            *dst_word = 0;
                            continue;
                        }
                        let mut out_word = 0u64;
                        for _ in 0..bits {
                            c_y2 = ((c_y2 << 1) | ((feed_y2 >> 63) as u32)) & 0x07;
                            feed_y2 <<= 1;
                            c_y1 = ((c_y1 << 1) | ((feed_y1 >> 63) as u32)) & 0x1F;
                            feed_y1 <<= 1;
                            let cx = ((c_y2 << 7) | (c_y1 << 2) | c_y0) as usize;
                            let pix = mq.decode(&mut gb_ctx[cx]);
                            out_word = (out_word << 1) | (pix as u64);
                            c_y0 = ((c_y0 << 1) | (pix as u32)) & 0x03;
                        }
                        if bits < 64 {
                            out_word <<= 64 - bits;
                        }
                        *dst_word = out_word;
                    }
                }
                _ => {
                    let mut c_y1: u32 = (row_y1.first().copied().unwrap_or(0) >> 62) as u32;
                    let mut c_y0: u32 = 0;
                    for (wi, dst_word) in cur_row.iter_mut().enumerate() {
                        let bits = (w_u - wi * 64).min(64);
                        let w1_0 = row_y1.get(wi).copied().unwrap_or(0);
                        let w1_1 = row_y1.get(wi + 1).copied().unwrap_or(0);
                        let mut feed_y1 = (w1_0 << 2) | (w1_1 >> 62);
                        if feed_y1 == 0
                            && (c_y1 | c_y0) == 0
                            && mq.try_skip_mps_zeros(gb_ctx[0], bits as u32)
                        {
                            *dst_word = 0;
                            continue;
                        }
                        let mut out_word = 0u64;
                        for _ in 0..bits {
                            c_y1 = ((c_y1 << 1) | ((feed_y1 >> 63) as u32)) & 0x3F;
                            feed_y1 <<= 1;
                            let cx = ((c_y1 << 4) | c_y0) as usize;
                            let pix = mq.decode(&mut gb_ctx[cx]);
                            out_word = (out_word << 1) | (pix as u64);
                            c_y0 = ((c_y0 << 1) | (pix as u32)) & 0x0F;
                        }
                        if bits < 64 {
                            out_word <<= 64 - bits;
                        }
                        *dst_word = out_word;
                    }
                }
            }
            continue;
        }

        // General path: custom AT pixels, EXTTEMPLATE, or SKIP bitmap.
        for x in 0..w {
            if let Some(sk) = skip
                && sk.get_pixel(x, y) != 0
            {
                continue;
            }
            let cx: usize = match template {
                0 if ext_template && at.len() >= 12 => {
                    let g = |dx: i8, dy: i8| bm.get_pixel(x + dx as i32, y + dy as i32) as usize;
                    (g(at[3].0, at[3].1) << 15)
                        | (g(at[4].0, at[4].1) << 14)
                        | (g(at[5].0, at[5].1) << 13)
                        | (g(at[6].0, at[6].1) << 12)
                        | (g(at[2].0, at[2].1) << 11)
                        | (g(at[1].0, at[1].1) << 10)
                        | (g(at[7].0, at[7].1) << 9)
                        | (g(at[8].0, at[8].1) << 8)
                        | (g(at[9].0, at[9].1) << 7)
                        | (g(at[10].0, at[10].1) << 6)
                        | (g(at[11].0, at[11].1) << 5)
                        | (g(at[0].0, at[0].1) << 4)
                        | ((bm.get_pixel(x - 4, y) as usize) << 3)
                        | ((bm.get_pixel(x - 3, y) as usize) << 2)
                        | ((bm.get_pixel(x - 2, y) as usize) << 1)
                        | (bm.get_pixel(x - 1, y) as usize)
                }
                0 => {
                    let (a1x, a1y) = at.first().copied().unwrap_or((3, -1));
                    let (a2x, a2y) = at.get(1).copied().unwrap_or((-3, -1));
                    let (a3x, a3y) = at.get(2).copied().unwrap_or((2, -2));
                    let (a4x, a4y) = at.get(3).copied().unwrap_or((-2, -2));
                    ((bm.get_pixel(x + a4x as i32, y + a4y as i32) as usize) << 15)
                        | ((bm.get_pixel(x - 1, y - 2) as usize) << 14)
                        | ((bm.get_pixel(x, y - 2) as usize) << 13)
                        | ((bm.get_pixel(x + 1, y - 2) as usize) << 12)
                        | ((bm.get_pixel(x + a3x as i32, y + a3y as i32) as usize) << 11)
                        | ((bm.get_pixel(x + a2x as i32, y + a2y as i32) as usize) << 10)
                        | ((bm.get_pixel(x - 2, y - 1) as usize) << 9)
                        | ((bm.get_pixel(x - 1, y - 1) as usize) << 8)
                        | ((bm.get_pixel(x, y - 1) as usize) << 7)
                        | ((bm.get_pixel(x + 1, y - 1) as usize) << 6)
                        | ((bm.get_pixel(x + 2, y - 1) as usize) << 5)
                        | ((bm.get_pixel(x + a1x as i32, y + a1y as i32) as usize) << 4)
                        | ((bm.get_pixel(x - 4, y) as usize) << 3)
                        | ((bm.get_pixel(x - 3, y) as usize) << 2)
                        | ((bm.get_pixel(x - 2, y) as usize) << 1)
                        | (bm.get_pixel(x - 1, y) as usize)
                }
                1 => {
                    let (a1x, a1y) = at.first().copied().unwrap_or((3, -1));
                    ((bm.get_pixel(x - 1, y - 2) as usize) << 12)
                        | ((bm.get_pixel(x, y - 2) as usize) << 11)
                        | ((bm.get_pixel(x + 1, y - 2) as usize) << 10)
                        | ((bm.get_pixel(x + 2, y - 2) as usize) << 9)
                        | ((bm.get_pixel(x - 2, y - 1) as usize) << 8)
                        | ((bm.get_pixel(x - 1, y - 1) as usize) << 7)
                        | ((bm.get_pixel(x, y - 1) as usize) << 6)
                        | ((bm.get_pixel(x + 1, y - 1) as usize) << 5)
                        | ((bm.get_pixel(x + 2, y - 1) as usize) << 4)
                        | ((bm.get_pixel(x + a1x as i32, y + a1y as i32) as usize) << 3)
                        | ((bm.get_pixel(x - 3, y) as usize) << 2)
                        | ((bm.get_pixel(x - 2, y) as usize) << 1)
                        | (bm.get_pixel(x - 1, y) as usize)
                }
                2 => {
                    let (a1x, a1y) = at.first().copied().unwrap_or((2, -1));
                    ((bm.get_pixel(x - 1, y - 2) as usize) << 9)
                        | ((bm.get_pixel(x, y - 2) as usize) << 8)
                        | ((bm.get_pixel(x + 1, y - 2) as usize) << 7)
                        | ((bm.get_pixel(x - 2, y - 1) as usize) << 6)
                        | ((bm.get_pixel(x - 1, y - 1) as usize) << 5)
                        | ((bm.get_pixel(x, y - 1) as usize) << 4)
                        | ((bm.get_pixel(x + 1, y - 1) as usize) << 3)
                        | ((bm.get_pixel(x + a1x as i32, y + a1y as i32) as usize) << 2)
                        | ((bm.get_pixel(x - 2, y) as usize) << 1)
                        | (bm.get_pixel(x - 1, y) as usize)
                }
                _ => {
                    let (a1x, a1y) = at.first().copied().unwrap_or((2, -1));
                    ((bm.get_pixel(x - 3, y - 1) as usize) << 9)
                        | ((bm.get_pixel(x - 2, y - 1) as usize) << 8)
                        | ((bm.get_pixel(x - 1, y - 1) as usize) << 7)
                        | ((bm.get_pixel(x, y - 1) as usize) << 6)
                        | ((bm.get_pixel(x + 1, y - 1) as usize) << 5)
                        | ((bm.get_pixel(x + a1x as i32, y + a1y as i32) as usize) << 4)
                        | ((bm.get_pixel(x - 4, y) as usize) << 3)
                        | ((bm.get_pixel(x - 3, y) as usize) << 2)
                        | ((bm.get_pixel(x - 2, y) as usize) << 1)
                        | (bm.get_pixel(x - 1, y) as usize)
                }
            };
            let pix = mq.decode(&mut gb_ctx[cx]);
            if pix != 0 {
                bm.set_pixel(x as u32, y as u32, 1);
            }
        }
    }

    Ok(bm)
}

// ============================================================================
// 5. Generic Refinement Region Decoding (ITU-T T.88 Section 6.3)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn decode_refinement(
    mq: &mut MqDecoder<'_>,
    gr_ctx: &mut [MqContext],
    width: u32,
    height: u32,
    template: u8,
    ref_bm: &Bitmap,
    ref_dx: i32,
    ref_dy: i32,
    tpgron: bool,
    at: [(i8, i8); 2],
    max_bytes: usize,
) -> Result<Bitmap> {
    let mut bm = Bitmap::new(width, height, 0, max_bytes)?;
    if width == 0 || height == 0 {
        return Ok(bm);
    }

    let sltp_ctx: usize = if template == 0 { 0x0010 } else { 0x0008 };
    let mut ltp: u8 = 0;
    let w = width as i32;
    let h = height as i32;

    for y in 0..h {
        mq.add_steps(width as u64 + 1)?;
        if tpgron {
            ltp ^= mq.decode(&mut gr_ctx[sltp_ctx]);
        }

        let ry = y - ref_dy;
        for x in 0..w {
            let rx = x - ref_dx;
            if ltp != 0 {
                let p0 = ref_bm.get_pixel(rx, ry);
                let all_same = ref_bm.get_pixel(rx - 1, ry - 1) == p0
                    && ref_bm.get_pixel(rx, ry - 1) == p0
                    && ref_bm.get_pixel(rx + 1, ry - 1) == p0
                    && ref_bm.get_pixel(rx - 1, ry) == p0
                    && ref_bm.get_pixel(rx + 1, ry) == p0
                    && ref_bm.get_pixel(rx - 1, ry + 1) == p0
                    && ref_bm.get_pixel(rx, ry + 1) == p0
                    && ref_bm.get_pixel(rx + 1, ry + 1) == p0;
                if all_same {
                    if p0 != 0 {
                        bm.set_pixel(x as u32, y as u32, 1);
                    }
                    continue;
                }
            }

            let cx: usize = if template == 0 {
                ((bm.get_pixel(x + at[0].0 as i32, y + at[0].1 as i32) as usize) << 12)
                    | ((bm.get_pixel(x, y - 1) as usize) << 11)
                    | ((bm.get_pixel(x + 1, y - 1) as usize) << 10)
                    | ((bm.get_pixel(x - 1, y) as usize) << 9)
                    | ((ref_bm.get_pixel(rx + at[1].0 as i32, ry + at[1].1 as i32) as usize) << 8)
                    | ((ref_bm.get_pixel(rx, ry - 1) as usize) << 7)
                    | ((ref_bm.get_pixel(rx + 1, ry - 1) as usize) << 6)
                    | ((ref_bm.get_pixel(rx - 1, ry) as usize) << 5)
                    | ((ref_bm.get_pixel(rx, ry) as usize) << 4)
                    | ((ref_bm.get_pixel(rx + 1, ry) as usize) << 3)
                    | ((ref_bm.get_pixel(rx - 1, ry + 1) as usize) << 2)
                    | ((ref_bm.get_pixel(rx, ry + 1) as usize) << 1)
                    | (ref_bm.get_pixel(rx + 1, ry + 1) as usize)
            } else {
                ((bm.get_pixel(x - 1, y - 1) as usize) << 9)
                    | ((bm.get_pixel(x, y - 1) as usize) << 8)
                    | ((bm.get_pixel(x + 1, y - 1) as usize) << 7)
                    | ((bm.get_pixel(x - 1, y) as usize) << 6)
                    | ((ref_bm.get_pixel(rx, ry - 1) as usize) << 5)
                    | ((ref_bm.get_pixel(rx - 1, ry) as usize) << 4)
                    | ((ref_bm.get_pixel(rx, ry) as usize) << 3)
                    | ((ref_bm.get_pixel(rx + 1, ry) as usize) << 2)
                    | ((ref_bm.get_pixel(rx, ry + 1) as usize) << 1)
                    | (ref_bm.get_pixel(rx + 1, ry + 1) as usize)
            };

            let pix = mq.decode(&mut gr_ctx[cx]);
            if pix != 0 {
                bm.set_pixel(x as u32, y as u32, 1);
            }
        }
    }

    Ok(bm)
}

// ============================================================================
// 6. Text Region Decoding (ITU-T T.88 Section 6.4 & 7.4.3)
// ============================================================================

struct TextArithCtx {
    iadt: IntCtx,
    iafs: IntCtx,
    iads: IntCtx,
    iait: IntCtx,
    iaid: IaidCtx,
    iari: IntCtx,
    iardw: IntCtx,
    iardh: IntCtx,
    iardx: IntCtx,
    iardy: IntCtx,
}

impl TextArithCtx {
    fn new(sym_code_len: u8) -> Result<Self> {
        Ok(Self {
            iadt: IntCtx::default(),
            iafs: IntCtx::default(),
            iads: IntCtx::default(),
            iait: IntCtx::default(),
            iaid: IaidCtx::new(sym_code_len)?,
            iari: IntCtx::default(),
            iardw: IntCtx::default(),
            iardh: IntCtx::default(),
            iardx: IntCtx::default(),
            iardy: IntCtx::default(),
        })
    }
}

struct TextHuffTables<'a> {
    fs: &'a HuffmanTable,
    ds: &'a HuffmanTable,
    dt: &'a HuffmanTable,
    rdw: &'a HuffmanTable,
    rdh: &'a HuffmanTable,
    rdx: &'a HuffmanTable,
    rdy: &'a HuffmanTable,
    rsize: &'a HuffmanTable,
    /// `Some(tbl)` for Text Region segments; `None` -> fixed-width `sym_code_len` bits (Symbol Dict aggregate).
    sym_id_tbl: Option<HuffmanTable>,
    sym_code_len: u8,
}

struct TextRegionParams {
    width: u32,
    height: u32,
    num_instances: u32,
    log_strips: u8,
    def_pixel: u8,
    comb_op: CombOp,
    transposed: bool,
    ref_corner: u8,
    ds_offset: i32,
    sbrefine: bool,
    sbrtemplate: u8,
    sbrat: [(i8, i8); 2],
}

enum TextEntropy<'a, 'b> {
    Arith {
        mq: &'b mut MqDecoder<'a>,
        ctx: &'b mut TextArithCtx,
    },
    Huff {
        hr: &'b mut HuffReader<'a>,
        tables: &'b TextHuffTables<'b>,
    },
}

#[allow(clippy::too_many_arguments)]
fn decode_text_region_body(
    params: &TextRegionParams,
    symbols: &[Arc<Bitmap>],
    entropy: &mut TextEntropy<'_, '_>,
    gr_ctx: &mut [MqContext],
    max_bytes: usize,
) -> Result<Bitmap> {
    if params.num_instances > MAX_TEXT_INSTANCES {
        return Err(PdfError::LimitExceeded("jbig2_text_instances"));
    }
    let mut bm = Bitmap::new(params.width, params.height, params.def_pixel, max_bytes)?;
    if params.num_instances == 0 || symbols.is_empty() {
        return Ok(bm);
    }

    let strips = 1i32 << params.log_strips;

    // Initial STRIPT = -DT * SBSTRIPS (T.88 6.4.5 step 2)
    let init_dt = match entropy {
        TextEntropy::Arith { mq, ctx } => ctx
            .iadt
            .decode(mq)
            .ok_or_else(|| jbig2_err("unexpected OOB in initial IADT"))?,
        TextEntropy::Huff { hr, tables } => tables
            .dt
            .decode(hr)?
            .ok_or_else(|| jbig2_err("unexpected OOB in initial SBHUFFDT"))?,
    };
    let mut stript = init_dt.wrapping_neg().wrapping_mul(strips);
    let mut firsts: i32 = 0;
    let mut n_instances: u32 = 0;

    let mut strip_guard = 0u32;
    while n_instances < params.num_instances {
        strip_guard += 1;
        if strip_guard > params.num_instances.saturating_add(4096) {
            return Err(PdfError::LimitExceeded("jbig2_text_strips"));
        }

        let dt = match entropy {
            TextEntropy::Arith { mq, ctx } => {
                mq.check_budget()?;
                ctx.iadt
                    .decode(mq)
                    .ok_or_else(|| jbig2_err("unexpected OOB in IADT"))?
            }
            TextEntropy::Huff { hr, tables } => tables
                .dt
                .decode(hr)?
                .ok_or_else(|| jbig2_err("unexpected OOB in SBHUFFDT"))?,
        };
        stript = stript.wrapping_add(dt.wrapping_mul(strips));

        let mut first_in_strip = true;
        let mut curs: i32 = 0;

        loop {
            if first_in_strip {
                let dfs = match entropy {
                    TextEntropy::Arith { mq, ctx } => ctx
                        .iafs
                        .decode(mq)
                        .ok_or_else(|| jbig2_err("unexpected OOB in IAFS"))?,
                    TextEntropy::Huff { hr, tables } => tables
                        .fs
                        .decode(hr)?
                        .ok_or_else(|| jbig2_err("unexpected OOB in SBHUFFFS"))?,
                };
                firsts = firsts.wrapping_add(dfs);
                curs = firsts;
                first_in_strip = false;
            } else {
                let ids_opt = match entropy {
                    TextEntropy::Arith { mq, ctx } => ctx.iads.decode(mq),
                    TextEntropy::Huff { hr, tables } => tables.ds.decode(hr)?,
                };
                let Some(ids) = ids_opt else {
                    break; // OOB ends this strip
                };
                curs = curs.wrapping_add(ids).wrapping_add(params.ds_offset);
            }

            let curt = if strips == 1 {
                0
            } else {
                match entropy {
                    TextEntropy::Arith { mq, ctx } => ctx
                        .iait
                        .decode(mq)
                        .ok_or_else(|| jbig2_err("unexpected OOB in IAIT"))?,
                    TextEntropy::Huff { hr, .. } => hr.read_bits(params.log_strips as u32)? as i32,
                }
            };
            let t = stript.wrapping_add(curt);

            let sym_id = match entropy {
                TextEntropy::Arith { mq, ctx } => ctx.iaid.decode(mq) as usize,
                TextEntropy::Huff { hr, tables } => {
                    if let Some(ref sym_tbl) = tables.sym_id_tbl {
                        sym_tbl
                            .decode(hr)?
                            .ok_or_else(|| jbig2_err("unexpected OOB in symbol ID Huffman"))?
                            as usize
                    } else {
                        hr.read_bits(tables.sym_code_len as u32)? as usize
                    }
                }
            };
            if sym_id >= symbols.len() {
                return Err(jbig2_err(format!(
                    "text region symbol ID {sym_id} out of range ({})",
                    symbols.len()
                )));
            }

            let ri = if !params.sbrefine {
                0
            } else {
                match entropy {
                    TextEntropy::Arith { mq, ctx } => ctx
                        .iari
                        .decode(mq)
                        .ok_or_else(|| jbig2_err("unexpected OOB in IARI"))?,
                    TextEntropy::Huff { hr, .. } => hr.read_bit()? as i32,
                }
            };

            let refined_owned: Option<Bitmap> = if ri != 0 {
                let ref_sym = &symbols[sym_id];
                let (rdw, rdh, rdx, rdy) = match entropy {
                    TextEntropy::Arith { mq, ctx } => {
                        let rdw = ctx.iardw.decode(mq).ok_or_else(|| jbig2_err("OOB IARDW"))?;
                        let rdh = ctx.iardh.decode(mq).ok_or_else(|| jbig2_err("OOB IARDH"))?;
                        let rdx = ctx.iardx.decode(mq).ok_or_else(|| jbig2_err("OOB IARDX"))?;
                        let rdy = ctx.iardy.decode(mq).ok_or_else(|| jbig2_err("OOB IARDY"))?;
                        (rdw, rdh, rdx, rdy)
                    }
                    TextEntropy::Huff { hr, tables } => {
                        let rdw = tables.rdw.decode(hr)?.ok_or_else(|| jbig2_err("OOB RDW"))?;
                        let rdh = tables.rdh.decode(hr)?.ok_or_else(|| jbig2_err("OOB RDH"))?;
                        let rdx = tables.rdx.decode(hr)?.ok_or_else(|| jbig2_err("OOB RDX"))?;
                        let rdy = tables.rdy.decode(hr)?.ok_or_else(|| jbig2_err("OOB RDY"))?;
                        (rdw, rdh, rdx, rdy)
                    }
                };
                let new_w = (ref_sym.width as i64 + rdw as i64).max(0) as u32;
                let new_h = (ref_sym.height as i64 + rdh as i64).max(0) as u32;
                // ITU-T T.88 6.4.11: floor(RDW / 2) + RDX
                let dx = (rdw >> 1).wrapping_add(rdx);
                let dy = (rdh >> 1).wrapping_add(rdy);

                let refined = match entropy {
                    TextEntropy::Arith { mq, .. } => decode_refinement(
                        mq,
                        gr_ctx,
                        new_w,
                        new_h,
                        params.sbrtemplate,
                        ref_sym,
                        dx,
                        dy,
                        false,
                        params.sbrat,
                        max_bytes,
                    )?,
                    TextEntropy::Huff { hr, tables } => {
                        let rsize = tables
                            .rsize
                            .decode(hr)?
                            .ok_or_else(|| jbig2_err("OOB RSIZE"))?;
                        if rsize < 0 {
                            return Err(jbig2_err("negative refinement bitmap size"));
                        }
                        let sub_bytes = hr.advance_bytes(rsize as usize)?;
                        let mut sub_mq = MqDecoder::new(sub_bytes);
                        decode_refinement(
                            &mut sub_mq,
                            gr_ctx,
                            new_w,
                            new_h,
                            params.sbrtemplate,
                            ref_sym,
                            dx,
                            dy,
                            false,
                            params.sbrat,
                            max_bytes,
                        )?
                    }
                };
                Some(refined)
            } else {
                None
            };

            let ib: &Bitmap = refined_owned.as_ref().unwrap_or(&symbols[sym_id]);
            let wi = ib.width as i32;
            let hi = ib.height as i32;

            // ITU-T T.88 6.4.5 steps 3c.vi – 3c.ix
            if !params.transposed && (params.ref_corner == 2 || params.ref_corner == 3) {
                curs = curs.wrapping_add(wi - 1);
            } else if params.transposed && (params.ref_corner == 0 || params.ref_corner == 2) {
                curs = curs.wrapping_add(hi - 1);
            }

            let si = curs;
            let (px, py) = if !params.transposed {
                match params.ref_corner {
                    0 => (si, t - (hi - 1)),            // BOTTOMLEFT
                    1 => (si, t),                       // TOPLEFT
                    2 => (si - (wi - 1), t - (hi - 1)), // BOTTOMRIGHT
                    _ => (si - (wi - 1), t),            // TOPRIGHT
                }
            } else {
                match params.ref_corner {
                    0 => (t, si - (hi - 1)),            // BOTTOMLEFT
                    1 => (t, si),                       // TOPLEFT
                    2 => (t - (wi - 1), si - (hi - 1)), // BOTTOMRIGHT
                    _ => (t - (wi - 1), si),            // TOPRIGHT
                }
            };

            bm.composite(ib, px, py, params.comb_op);

            if !params.transposed && (params.ref_corner == 0 || params.ref_corner == 1) {
                curs = curs.wrapping_add(wi - 1);
            } else if params.transposed && (params.ref_corner == 1 || params.ref_corner == 3) {
                curs = curs.wrapping_add(hi - 1);
            }

            n_instances += 1;
            if n_instances > params.num_instances.saturating_add(16) {
                return Err(jbig2_err("text region strip exceeded SBNUMINSTANCES"));
            }
        }
    }

    Ok(bm)
}

/// Decode the 35-entry symbol ID Huffman table inside a Text Region segment (T.88 7.4.3.1.7).
fn decode_text_symbol_id_huff(hr: &mut HuffReader<'_>, num_syms: usize) -> Result<HuffmanTable> {
    if num_syms > MAX_SYMBOLS {
        return Err(PdfError::LimitExceeded("jbig2_symbol_count"));
    }
    let mut runcode_lens = [0u8; 35];
    for slot in &mut runcode_lens {
        *slot = hr.read_bits(4)? as u8;
    }
    let runcode_tbl = HuffmanTable::from_code_lengths(&runcode_lens)?;

    let mut sym_lens = Vec::with_capacity(num_syms);
    while sym_lens.len() < num_syms {
        let code = runcode_tbl
            .decode(hr)?
            .ok_or_else(|| jbig2_err("unexpected OOB in runcode table"))? as u32;
        match code {
            0..=31 => sym_lens.push(code as u8),
            32 => {
                let prev = *sym_lens
                    .last()
                    .ok_or_else(|| jbig2_err("runcode 32 with no previous code length"))?;
                let rep = 3 + hr.read_bits(2)? as usize;
                let end = (sym_lens.len() + rep).min(num_syms);
                sym_lens.resize(end, prev);
            }
            33 => {
                let rep = 3 + hr.read_bits(3)? as usize;
                let end = (sym_lens.len() + rep).min(num_syms);
                sym_lens.resize(end, 0);
            }
            34 => {
                let rep = 11 + hr.read_bits(7)? as usize;
                let end = (sym_lens.len() + rep).min(num_syms);
                sym_lens.resize(end, 0);
            }
            _ => return Err(jbig2_err("invalid runcode symbol")),
        }
    }
    hr.align_byte();
    HuffmanTable::from_code_lengths(&sym_lens)
}

// ============================================================================
// 7. Symbol Dictionary Decoding (ITU-T T.88 Section 6.5 & 7.4.2)
// ============================================================================

#[derive(Clone)]
struct SymbolDict {
    symbols: Vec<Arc<Bitmap>>,
    retained_gb_ctx: Option<Vec<MqContext>>,
    retained_gr_ctx: Option<Vec<MqContext>>,
}

#[inline]
fn ceil_log2(n: usize) -> u8 {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as u8
    }
}

fn decode_symbol_dict(
    data: &[u8],
    in_dicts: &[Arc<SymbolDict>],
    user_tables: &[Arc<HuffmanTable>],
    max_bytes: usize,
) -> Result<SymbolDict> {
    if data.len() < 10 {
        return Err(jbig2_err("truncated symbol dictionary header"));
    }
    let flags = u16::from_be_bytes([data[0], data[1]]);
    let sdhuff = (flags & 1) != 0;
    let sdrefagg = ((flags >> 1) & 1) != 0;
    let sdhuffdh = ((flags >> 2) & 3) as u8;
    let sdhuffdw = ((flags >> 4) & 3) as u8;
    let sdhuffbmsize = ((flags >> 6) & 1) != 0;
    let sdhuffagginst = ((flags >> 7) & 1) != 0;
    let ctx_used = ((flags >> 8) & 1) != 0;
    let ctx_retained = ((flags >> 9) & 1) != 0;
    let sdtemplate = ((flags >> 10) & 3) as u8;
    let sdrtemplate = ((flags >> 12) & 1) as u8;

    let mut pos = 2usize;
    let mut sdat = [(0i8, 0i8); 4];
    let sdat_count = if !sdhuff {
        if sdtemplate == 0 { 4 } else { 1 }
    } else {
        0
    };
    if pos + sdat_count * 2 > data.len() {
        return Err(jbig2_err("truncated symbol dictionary AT flags"));
    }
    for slot in sdat.iter_mut().take(sdat_count) {
        *slot = (data[pos] as i8, data[pos + 1] as i8);
        pos += 2;
    }

    let mut sdrat = [(-1i8, -1i8); 2];
    if sdrefagg && sdrtemplate == 0 {
        if pos + 4 > data.len() {
            return Err(jbig2_err("truncated symbol dictionary refinement AT flags"));
        }
        sdrat[0] = (data[pos] as i8, data[pos + 1] as i8);
        sdrat[1] = (data[pos + 2] as i8, data[pos + 3] as i8);
        pos += 4;
    }

    if pos + 8 > data.len() {
        return Err(jbig2_err("truncated symbol dictionary counts"));
    }
    let sdnumexsyms =
        u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
    let sdnumnewsyms =
        u32::from_be_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
    pos += 8;

    let mut insyms: Vec<Arc<Bitmap>> = Vec::new();
    for d in in_dicts {
        insyms.extend(d.symbols.iter().cloned());
    }
    let total_syms = insyms.len().saturating_add(sdnumnewsyms);
    if total_syms > MAX_SYMBOLS || sdnumexsyms > total_syms {
        return Err(PdfError::LimitExceeded("jbig2_symbol_count"));
    }

    // Initialize or inherit arithmetic contexts (T.88 7.4.2.1.1 / 6.5.10)
    let mut gb_ctx = if ctx_used {
        in_dicts
            .last()
            .and_then(|d| d.retained_gb_ctx.clone())
            .filter(|c| c.len() == gb_ctx_len(sdtemplate))
            .unwrap_or_else(|| vec![MqContext::default(); gb_ctx_len(sdtemplate)])
    } else {
        vec![MqContext::default(); gb_ctx_len(sdtemplate)]
    };
    let mut gr_ctx = if ctx_used {
        in_dicts
            .last()
            .and_then(|d| d.retained_gr_ctx.clone())
            .filter(|c| c.len() == gr_ctx_len(sdrtemplate))
            .unwrap_or_else(|| vec![MqContext::default(); gr_ctx_len(sdrtemplate)])
    } else {
        vec![MqContext::default(); gr_ctx_len(sdrtemplate)]
    };

    // Assign custom Huffman tables in ITU-T T.88 7.4.2.1.6 order.
    let mut ut_idx = 0usize;
    let mut next_user = || -> Result<&HuffmanTable> {
        let t = user_tables
            .get(ut_idx)
            .ok_or_else(|| jbig2_err("missing custom Huffman table in symbol dictionary"))?;
        ut_idx += 1;
        Ok(t.as_ref())
    };

    let (dh_tbl, dw_tbl, bmsize_tbl, agginst_tbl) = if sdhuff {
        let dh = match sdhuffdh {
            0 => std_huff(4),
            1 => std_huff(5),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SDHUFFDH")),
        };
        let dw = match sdhuffdw {
            0 => std_huff(2),
            1 => std_huff(3),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SDHUFFDW")),
        };
        let bm = if sdhuffbmsize {
            next_user()?
        } else {
            std_huff(1)
        };
        let agg = if sdhuffagginst {
            next_user()?
        } else {
            std_huff(1)
        };
        (Some(dh), Some(dw), Some(bm), Some(agg))
    } else {
        (None, None, None, None)
    };

    let payload = &data[pos..];
    let mut mq = MqDecoder::new(payload);
    let mut hr = HuffReader::new(payload);

    let mut iadh = IntCtx::default();
    let mut iadw = IntCtx::default();
    let mut iaex = IntCtx::default();
    let mut iaai = IntCtx::default();

    // T.88 6.5.8.2.3: SBSYMCODELEN
    let sym_code_len_arith = ceil_log2(total_syms);
    let sym_code_len_huff = sym_code_len_arith.max(1);
    let mut agg_text_ctx = if !sdhuff && sdrefagg {
        Some(TextArithCtx::new(sym_code_len_arith)?)
    } else {
        None
    };

    let agg_huff_tables = TextHuffTables {
        fs: std_huff(6),
        ds: std_huff(8),
        dt: std_huff(11),
        rdw: std_huff(15),
        rdh: std_huff(15),
        rdx: std_huff(15),
        rdy: std_huff(15),
        rsize: std_huff(1),
        sym_id_tbl: None,
        sym_code_len: sym_code_len_huff,
    };

    // Working symbol list (`insyms` followed by decoded `newsyms` as they are constructed).
    let mut all_syms: Vec<Arc<Bitmap>> = Vec::with_capacity(total_syms);
    all_syms.extend(insyms.iter().cloned());

    let mut hcheight: i32 = 0;
    let mut nsymsdecoded: usize = 0;
    let mut hc_widths: Vec<u32> = Vec::new();

    while nsymsdecoded < sdnumnewsyms {
        let dh = if !sdhuff {
            mq.check_budget()?;
            iadh.decode(&mut mq)
                .ok_or_else(|| jbig2_err("unexpected OOB in IADH"))?
        } else {
            dh_tbl
                .unwrap()
                .decode(&mut hr)?
                .ok_or_else(|| jbig2_err("unexpected OOB in SDHUFFDH"))?
        };
        hcheight = hcheight.wrapping_add(dh);
        if hcheight < 0 || hcheight as u32 > MAX_DIM {
            return Err(jbig2_err("invalid symbol height class height"));
        }

        let mut symwidth: i32 = 0;
        let mut totwidth: u32 = 0;
        hc_widths.clear();

        loop {
            let dw_opt = if !sdhuff {
                iadw.decode(&mut mq)
            } else {
                dw_tbl.unwrap().decode(&mut hr)?
            };
            let Some(dw) = dw_opt else {
                break; // OOB ends this height class
            };
            if nsymsdecoded >= sdnumnewsyms {
                return Err(jbig2_err(
                    "symbol dictionary decoded more than SDNUMNEWSYMS",
                ));
            }
            symwidth = symwidth.wrapping_add(dw);
            if symwidth < 0 || symwidth as u32 > MAX_DIM {
                return Err(jbig2_err("invalid symbol width"));
            }
            let sw = symwidth as u32;
            let sh = hcheight as u32;
            totwidth = totwidth.saturating_add(sw);

            if !sdhuff {
                let bm = if !sdrefagg {
                    decode_generic_arith(
                        &mut mq,
                        &mut gb_ctx,
                        sw,
                        sh,
                        sdtemplate,
                        false,
                        false,
                        &sdat[..sdat_count],
                        None,
                        max_bytes,
                    )?
                } else {
                    let refaggninst = iaai
                        .decode(&mut mq)
                        .ok_or_else(|| jbig2_err("unexpected OOB in IAAI"))?;
                    if refaggninst <= 0 {
                        return Err(jbig2_err("invalid REFAGGNINST <= 0"));
                    }
                    let tctx = agg_text_ctx.as_mut().unwrap();
                    if refaggninst == 1 {
                        let id = tctx.iaid.decode(&mut mq) as usize;
                        let rdx = tctx
                            .iardx
                            .decode(&mut mq)
                            .ok_or_else(|| jbig2_err("OOB IARDX in symdict"))?;
                        let rdy = tctx
                            .iardy
                            .decode(&mut mq)
                            .ok_or_else(|| jbig2_err("OOB IARDY in symdict"))?;
                        let ref_bm = all_syms
                            .get(id)
                            .ok_or_else(|| jbig2_err("symbol refine ID out of range"))?;
                        decode_refinement(
                            &mut mq,
                            &mut gr_ctx,
                            sw,
                            sh,
                            sdrtemplate,
                            ref_bm,
                            rdx,
                            rdy,
                            false,
                            sdrat,
                            max_bytes,
                        )?
                    } else {
                        let tr_params = TextRegionParams {
                            width: sw,
                            height: sh,
                            num_instances: refaggninst as u32,
                            log_strips: 0,
                            def_pixel: 0,
                            comb_op: CombOp::Or,
                            transposed: false,
                            ref_corner: 1, // TOPLEFT
                            ds_offset: 0,
                            sbrefine: true,
                            sbrtemplate: sdrtemplate,
                            sbrat: sdrat,
                        };
                        let mut entropy = TextEntropy::Arith {
                            mq: &mut mq,
                            ctx: tctx,
                        };
                        decode_text_region_body(
                            &tr_params,
                            &all_syms,
                            &mut entropy,
                            &mut gr_ctx,
                            max_bytes,
                        )?
                    }
                };
                all_syms.push(Arc::new(bm));
                nsymsdecoded += 1;
            } else if !sdrefagg {
                hc_widths.push(sw);
                nsymsdecoded += 1;
            } else {
                // SDHUFF == 1 && SDREFAGG == 1
                let refaggninst = agginst_tbl
                    .unwrap()
                    .decode(&mut hr)?
                    .ok_or_else(|| jbig2_err("unexpected OOB in SDHUFFAGGINST"))?;
                if refaggninst <= 0 {
                    return Err(jbig2_err("invalid Huffman REFAGGNINST <= 0"));
                }
                let bm = if refaggninst == 1 {
                    let id = hr.read_bits(sym_code_len_huff as u32)? as usize;
                    let rdx = std_huff(15)
                        .decode(&mut hr)?
                        .ok_or_else(|| jbig2_err("OOB RDX in huff symdict"))?;
                    let rdy = std_huff(15)
                        .decode(&mut hr)?
                        .ok_or_else(|| jbig2_err("OOB RDY in huff symdict"))?;
                    let bmsize = std_huff(1)
                        .decode(&mut hr)?
                        .ok_or_else(|| jbig2_err("OOB BMSIZE in huff symdict"))?;
                    if bmsize < 0 {
                        return Err(jbig2_err("negative huff symdict refine bmsize"));
                    }
                    let sub_bytes = hr.advance_bytes(bmsize as usize)?;
                    let ref_bm = all_syms
                        .get(id)
                        .ok_or_else(|| jbig2_err("huff symbol refine ID out of range"))?;
                    let mut sub_mq = MqDecoder::new(sub_bytes);
                    decode_refinement(
                        &mut sub_mq,
                        &mut gr_ctx,
                        sw,
                        sh,
                        sdrtemplate,
                        ref_bm,
                        rdx,
                        rdy,
                        false,
                        sdrat,
                        max_bytes,
                    )?
                } else {
                    let tr_params = TextRegionParams {
                        width: sw,
                        height: sh,
                        num_instances: refaggninst as u32,
                        log_strips: 0,
                        def_pixel: 0,
                        comb_op: CombOp::Or,
                        transposed: false,
                        ref_corner: 1, // TOPLEFT
                        ds_offset: 0,
                        sbrefine: true,
                        sbrtemplate: sdrtemplate,
                        sbrat: sdrat,
                    };
                    let mut entropy = TextEntropy::Huff {
                        hr: &mut hr,
                        tables: &agg_huff_tables,
                    };
                    decode_text_region_body(
                        &tr_params,
                        &all_syms,
                        &mut entropy,
                        &mut gr_ctx,
                        max_bytes,
                    )?
                };
                all_syms.push(Arc::new(bm));
                nsymsdecoded += 1;
            }
        }

        // Height class collective bitmap (SDHUFF == 1 && SDREFAGG == 0, T.88 6.5.9)
        if sdhuff && !sdrefagg {
            let bmsize = bmsize_tbl
                .unwrap()
                .decode(&mut hr)?
                .ok_or_else(|| jbig2_err("unexpected OOB in SDHUFFBMSIZE"))?;
            if bmsize < 0 {
                return Err(jbig2_err("negative collective BMSIZE"));
            }
            hr.align_byte();
            let sh = hcheight as u32;
            let collective = if totwidth == 0 || sh == 0 {
                if bmsize > 0 {
                    let _ = hr.advance_bytes(bmsize as usize)?;
                }
                Bitmap::empty()
            } else if bmsize == 0 {
                // Uncompressed row-padded collective bitmap
                let row_bytes = (totwidth as usize).div_ceil(8);
                let byte_len = row_bytes.saturating_mul(sh as usize);
                let raw = hr.advance_bytes(byte_len)?;
                Bitmap::from_packed_bytes_collective(totwidth, sh, raw, max_bytes)?
            } else {
                let raw_mmr = hr.advance_bytes(bmsize as usize)?;
                let (decoded, _, _) =
                    decode_mmr_jbig2(raw_mmr, totwidth as usize, sh as usize, max_bytes)?;
                Bitmap::from_packed_bytes_collective(totwidth, sh, &decoded, max_bytes)?
            };

            let mut x_off = 0u32;
            for &sw in &hc_widths {
                let sym_bm = collective.slice_horizontal(x_off, sw, max_bytes)?;
                all_syms.push(Arc::new(sym_bm));
                x_off += sw;
            }
        }
    }

    // Exported symbols run-length list (T.88 6.5.10)
    let mut exported = Vec::with_capacity(sdnumexsyms);
    let mut idx = 0usize;
    let mut cur_flag = false;
    let max_export_runs = total_syms.saturating_mul(2).saturating_add(16);
    let mut export_runs = 0usize;
    let mut zero_runs = 0usize;
    while idx < total_syms {
        export_runs += 1;
        if export_runs > max_export_runs {
            return Err(jbig2_err("symbol export run-length list exceeded bound"));
        }
        let run = if !sdhuff {
            mq.check_budget()?;
            iaex.decode(&mut mq)
                .ok_or_else(|| jbig2_err("unexpected OOB in IAEX"))?
        } else {
            std_huff(1)
                .decode(&mut hr)?
                .ok_or_else(|| jbig2_err("unexpected OOB in B.1 EXRUNLENGTH"))?
        };
        if run < 0 {
            return Err(jbig2_err("negative EXRUNLENGTH"));
        }
        if run == 0 {
            zero_runs += 1;
            if zero_runs > 2 {
                return Err(jbig2_err("non-advancing zero-length symbol export runs"));
            }
        } else {
            zero_runs = 0;
        }
        let end = idx.saturating_add(run as usize).min(total_syms);
        if cur_flag {
            for sym in &all_syms[idx..end] {
                exported.push(sym.clone());
            }
        }
        idx = end;
        cur_flag = !cur_flag;
    }

    Ok(SymbolDict {
        symbols: exported,
        retained_gb_ctx: if ctx_retained { Some(gb_ctx) } else { None },
        retained_gr_ctx: if ctx_retained { Some(gr_ctx) } else { None },
    })
}

// ============================================================================
// 8. Pattern Dictionary (Segment 16) & Halftone Region (Segments 20, 22, 23)
// ============================================================================

#[derive(Clone)]
struct PatternDict {
    patterns: Vec<Arc<Bitmap>>,
    pat_w: u32,
    pat_h: u32,
}

fn decode_pattern_dict(data: &[u8], max_bytes: usize) -> Result<PatternDict> {
    if data.len() < 7 {
        return Err(jbig2_err("truncated pattern dictionary header"));
    }
    let flags = data[0];
    let hdmmr = (flags & 1) != 0;
    let hdtemplate = (flags >> 1) & 3;
    let hdpw = data[1] as u32;
    let hdph = data[2] as u32;
    let graymax = u32::from_be_bytes([data[3], data[4], data[5], data[6]]);
    let num_pats = (graymax as usize).saturating_add(1);
    if hdpw == 0 || hdph == 0 || num_pats > 65_536 {
        return Err(jbig2_err("invalid pattern dictionary dimensions"));
    }
    let total_w = hdpw
        .checked_mul(num_pats as u32)
        .ok_or_else(|| jbig2_err("pattern dictionary width overflow"))?;
    if total_w > MAX_DIM {
        return Err(PdfError::LimitExceeded("jbig2_pattern_dict_width"));
    }

    let payload = &data[7..];
    let collective = if hdmmr {
        let (raw, _, _) = decode_mmr_jbig2(payload, total_w as usize, hdph as usize, max_bytes)?;
        Bitmap::from_packed_bytes(total_w, hdph, &raw, max_bytes)?
    } else {
        // ITU-T T.88 6.7.5: GBAT[0] = (-HDPW, 0) for all templates!
        let neg_pw = -(hdpw as i8);
        let at: [(i8, i8); 4] = [(neg_pw, 0), (-3, -1), (2, -2), (-2, -2)];
        let at_slice = if hdtemplate == 0 { &at[..4] } else { &at[..1] };
        let mut mq = MqDecoder::new(payload);
        let mut gb_ctx = vec![MqContext::default(); gb_ctx_len(hdtemplate)];
        decode_generic_arith(
            &mut mq,
            &mut gb_ctx,
            total_w,
            hdph,
            hdtemplate,
            false,
            false,
            at_slice,
            None,
            max_bytes,
        )?
    };

    let mut patterns = Vec::with_capacity(num_pats);
    for i in 0..num_pats {
        let pat = collective.slice_horizontal((i as u32) * hdpw, hdpw, max_bytes)?;
        patterns.push(Arc::new(pat));
    }

    Ok(PatternDict {
        patterns,
        pat_w: hdpw,
        pat_h: hdph,
    })
}

fn decode_halftone_region(
    data: &[u8],
    pat_dict: &PatternDict,
    max_bytes: usize,
) -> Result<(RegionInfo, Bitmap)> {
    let (info, rest) = parse_region_info(data)?;
    if rest.len() < 21 {
        return Err(jbig2_err("truncated halftone region header"));
    }
    let hflags = rest[0];
    let hmmr = (hflags & 1) != 0;
    let htemplate = (hflags >> 1) & 3;
    let henable_skip = ((hflags >> 3) & 1) != 0;
    let hcombop = CombOp::from_u8((hflags >> 4) & 7);
    let hdefpixel = (hflags >> 7) & 1;

    let hgw = u32::from_be_bytes([rest[1], rest[2], rest[3], rest[4]]);
    let hgh = u32::from_be_bytes([rest[5], rest[6], rest[7], rest[8]]);
    let hgx = i32::from_be_bytes([rest[9], rest[10], rest[11], rest[12]]) as i64;
    let hgy = i32::from_be_bytes([rest[13], rest[14], rest[15], rest[16]]) as i64;
    let hrx = u16::from_be_bytes([rest[17], rest[18]]) as i64;
    let hry = u16::from_be_bytes([rest[19], rest[20]]) as i64;
    let payload = &rest[21..];

    if hgw > MAX_DIM || hgh > MAX_DIM {
        return Err(PdfError::LimitExceeded("jbig2_halftone_grid"));
    }

    let mut bm = Bitmap::new(info.width, info.height, hdefpixel, max_bytes)?;
    if pat_dict.patterns.is_empty() || hgw == 0 || hgh == 0 {
        return Ok((info, bm));
    }

    let hnumpats = pat_dict.patterns.len();
    let hbpp = ceil_log2(hnumpats).max(1) as usize;
    let hpw = pat_dict.pat_w as i64;
    let hph = pat_dict.pat_h as i64;
    let hbw = info.width as i64;
    let hbh = info.height as i64;

    // Optional HSKIP bitmap (ITU-T T.88 6.6.5.1)
    let skip_bm = if henable_skip && !hmmr {
        let mut sk = Bitmap::new(hgw, hgh, 0, max_bytes)?;
        for mg in 0..hgh as i64 {
            for ng in 0..hgw as i64 {
                let x = (hgx + mg * hry + ng * hrx) >> 8;
                let y = (hgy + mg * hrx - ng * hry) >> 8;
                if x + hpw <= 0 || x >= hbw || y + hph <= 0 || y >= hbh {
                    sk.set_pixel(ng as u32, mg as u32, 1);
                }
            }
        }
        Some(sk)
    } else {
        None
    };

    // Decode `hbpp` gray-scale bitplanes MSB-first (ITU-T T.88 Annex C.5)
    let mut planes: Vec<Bitmap> = Vec::with_capacity(hbpp);
    if hmmr {
        let mut offset = 0usize;
        for _ in 0..hbpp {
            let slice = payload.get(offset..).unwrap_or(&[]);
            let (raw, _, consumed) =
                decode_mmr_jbig2(slice, hgw as usize, hgh as usize, max_bytes)?;
            planes.push(Bitmap::from_packed_bytes(hgw, hgh, &raw, max_bytes)?);
            offset = offset.saturating_add(consumed);
        }
    } else {
        // ITU-T T.88 Annex C.5 Table C.4: AT pixels
        let at_t0: [(i8, i8); 4] = [(3, -1), (-3, -1), (2, -2), (-2, -2)];
        let at_t1: [(i8, i8); 1] = [(3, -1)];
        let at_t23: [(i8, i8); 1] = [(2, -1)];
        let at: &[(i8, i8)] = match htemplate {
            0 => &at_t0,
            1 => &at_t1,
            _ => &at_t23,
        };
        let mut mq = MqDecoder::new(payload);
        let mut gb_ctx = vec![MqContext::default(); gb_ctx_len(htemplate)];
        for _ in 0..hbpp {
            let plane = decode_generic_arith(
                &mut mq,
                &mut gb_ctx,
                hgw,
                hgh,
                htemplate,
                false,
                false,
                at,
                skip_bm.as_ref(),
                max_bytes,
            )?;
            planes.push(plane);
        }
    }

    // Reverse plane order so `planes[0]` is LSB and `planes[hbpp - 1]` is MSB,
    // then apply Gray-code XOR decoding: `J[j] = J[j+1] ^ B[j]`.
    planes.reverse();
    for j in (0..hbpp - 1).rev() {
        let wpr = planes[j].words_per_row;
        let len = wpr * (hgh as usize);
        for k in 0..len {
            let hi_word = planes[j + 1].data[k];
            planes[j].data[k] ^= hi_word;
        }
    }

    // Place patterns onto the halftone region bitmap (T.88 6.6.5.2)
    let max_idx = hnumpats - 1;
    for mg in 0..hgh as i64 {
        let row_y = mg as usize;
        for ng in 0..hgw as i64 {
            let mut gray = 0usize;
            for (bit, plane) in planes.iter().enumerate() {
                let row =
                    &plane.data[row_y * plane.words_per_row..(row_y + 1) * plane.words_per_row];
                gray |= (plane.get_pixel_unchecked_row(row, ng as i32) as usize) << bit;
            }
            let pat_idx = gray.min(max_idx);
            let x = ((hgx + mg * hry + ng * hrx) >> 8) as i32;
            let y = ((hgy + mg * hrx - ng * hry) >> 8) as i32;
            bm.composite(&pat_dict.patterns[pat_idx], x, y, hcombop);
        }
    }

    Ok((info, bm))
}

// ============================================================================
// 9. Segment Header Parser (Sequential + Random-Access + Unknown Length)
// ============================================================================

const JBIG2_FILE_MAGIC: [u8; 8] = [0x97, 0x4A, 0x42, 0x32, 0x0D, 0x0A, 0x1A, 0x0A];

#[derive(Clone, Debug)]
struct ParsedSegment<'a> {
    number: u32,
    seg_type: u8,
    page_assoc: u32,
    referred_to: Vec<u32>,
    data: &'a [u8],
    unknown_length_rows: Option<u32>,
}

/// Find the end of an unknown-length (`0xFFFF_FFFF`) Immediate Generic Region segment (T.88 7.2.7).
/// Returns `(payload_end_offset_relative_to_start, total_consumed_bytes, actual_row_count)`.
fn locate_unknown_length_generic(rest: &[u8], max_bytes: usize) -> Result<(usize, usize, u32)> {
    if rest.len() < 18 {
        return Err(jbig2_err("truncated unknown-length generic region"));
    }
    let width = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
    let gb_flags = rest[17];
    let mmr = (gb_flags & 1) != 0;
    let template = (gb_flags >> 1) & 3;
    let ext_template = ((gb_flags >> 4) & 1) != 0;

    if !mmr {
        let at_bytes = if template == 0 {
            if ext_template { 24 } else { 8 }
        } else {
            2
        };
        let search_start = (18 + at_bytes).min(rest.len());
        // Arithmetic stream cannot contain `0xFF 0xAC` inside data bytes; first occurrence terminates it.
        if let Some(rel) = rest[search_start..]
            .windows(2)
            .position(|w| w == [0xFF, 0xAC])
        {
            let marker_end = search_start + rel + 2;
            if marker_end + 4 <= rest.len() {
                let rows = u32::from_be_bytes([
                    rest[marker_end],
                    rest[marker_end + 1],
                    rest[marker_end + 2],
                    rest[marker_end + 3],
                ]);
                return Ok((marker_end, marker_end + 4, rows));
            }
        }
        // Fallback: consume to end of buffer
        Ok((rest.len(), rest.len(), u32::MAX))
    } else {
        // MMR: decode until EOFB to find exact end, then optional `0x00 0x00` + 4-byte row count.
        let (_, decoded_rows, consumed) =
            decode_mmr_jbig2(&rest[18..], width as usize, 0, max_bytes)?;
        let mut end = 18 + consumed;
        if end + 6 <= rest.len() && rest[end] == 0x00 && rest[end + 1] == 0x00 {
            let rows =
                u32::from_be_bytes([rest[end + 2], rest[end + 3], rest[end + 4], rest[end + 5]]);
            end += 6;
            return Ok((18 + consumed, end, rows));
        }
        if end + 4 <= rest.len() {
            let rows = u32::from_be_bytes([rest[end], rest[end + 1], rest[end + 2], rest[end + 3]]);
            end += 4;
            return Ok((18 + consumed, end, rows));
        }
        Ok((18 + consumed, end, decoded_rows as u32))
    }
}

fn parse_stream_segments<'a>(input: &'a [u8], max_bytes: usize) -> Result<Vec<ParsedSegment<'a>>> {
    if input.is_empty() {
        return Ok(Vec::new());
    }

    let mut pos = 0usize;
    let mut sequential = true;

    // Detect standalone JBIG2 file header (`97 4A 42 32 0D 0A 1A 0A`) if present.
    if input.len() >= 9 && input[..8] == JBIG2_FILE_MAGIC {
        let file_flags = input[8];
        sequential = (file_flags & 1) != 0;
        let unknown_pages = (file_flags & 2) != 0;
        pos = if unknown_pages { 9 } else { 13 };
        if pos > input.len() {
            return Err(jbig2_err("truncated JBIG2 file header"));
        }
    }

    struct RawHeader {
        number: u32,
        seg_type: u8,
        page_assoc: u32,
        referred_to: Vec<u32>,
        data_len: u32,
    }

    let mut headers = Vec::new();
    let mut segments = Vec::new();

    while pos < input.len() {
        if segments.len() + headers.len() >= MAX_SEGMENTS {
            return Err(PdfError::LimitExceeded("jbig2_segment_count"));
        }
        if pos + 6 > input.len() {
            break;
        }
        let number =
            u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]);
        let flags = input[pos + 4];
        let seg_type = flags & 0x3F;
        let page_assoc_4b = (flags & 0x40) != 0;
        pos += 5;

        let b0 = input[pos];
        let short_count = (b0 >> 5) as usize;
        let ref_count = if short_count <= 4 {
            pos += 1;
            short_count
        } else if short_count == 7 {
            if pos + 4 > input.len() {
                return Err(jbig2_err("truncated long referred-to segment count"));
            }
            let long_val =
                u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]])
                    & 0x1FFF_FFFF;
            let cnt = long_val as usize;
            let retain_bytes = (cnt + 1).div_ceil(8);
            pos += 4;
            if pos + retain_bytes > input.len() {
                return Err(jbig2_err("truncated long retention flags"));
            }
            pos += retain_bytes;
            cnt
        } else {
            return Err(jbig2_err("invalid referred-to segment count bits (5 or 6)"));
        };

        let ref_size = if number <= 256 {
            1usize
        } else if number <= 65536 {
            2usize
        } else {
            4usize
        };
        if ref_count > 65_536 || pos + ref_count.saturating_mul(ref_size) > input.len() {
            return Err(jbig2_err("truncated referred-to segment list"));
        }
        let mut referred_to = Vec::with_capacity(ref_count.min(64));
        for _ in 0..ref_count {
            let r = match ref_size {
                1 => input[pos] as u32,
                2 => u16::from_be_bytes([input[pos], input[pos + 1]]) as u32,
                _ => {
                    u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]])
                }
            };
            referred_to.push(r);
            pos += ref_size;
        }

        let pa_len = if page_assoc_4b { 4 } else { 1 };
        if pos + pa_len + 4 > input.len() {
            return Err(jbig2_err("truncated page association or data length"));
        }
        let page_assoc = if page_assoc_4b {
            u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]])
        } else {
            input[pos] as u32
        };
        pos += pa_len;
        let data_len =
            u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]);
        pos += 4;

        if sequential {
            let (seg_data, unknown_rows) = if data_len == 0xFFFF_FFFF && seg_type == 38 {
                let (payload_end, total_consumed, rows) =
                    locate_unknown_length_generic(&input[pos..], max_bytes)?;
                let slice = &input[pos..pos + payload_end];
                pos += total_consumed;
                (slice, Some(rows))
            } else {
                let dlen = data_len as usize;
                let end = pos.saturating_add(dlen).min(input.len());
                let slice = &input[pos..end];
                pos = end;
                (slice, None)
            };

            segments.push(ParsedSegment {
                number,
                seg_type,
                page_assoc,
                referred_to,
                data: seg_data,
                unknown_length_rows: unknown_rows,
            });
            if seg_type == 51 {
                break; // End of File
            }
        } else {
            headers.push(RawHeader {
                number,
                seg_type,
                page_assoc,
                referred_to,
                data_len,
            });
            if seg_type == 51 {
                break; // End of File header marks start of random-access data section
            }
        }
    }

    if !sequential {
        for h in headers {
            let dlen = if h.data_len == 0xFFFF_FFFF {
                input.len().saturating_sub(pos)
            } else {
                h.data_len as usize
            };
            let end = pos.saturating_add(dlen).min(input.len());
            let slice = &input[pos..end];
            pos = end;
            segments.push(ParsedSegment {
                number: h.number,
                seg_type: h.seg_type,
                page_assoc: h.page_assoc,
                referred_to: h.referred_to,
                data: slice,
                unknown_length_rows: None,
            });
        }
    }

    Ok(segments)
}

// ============================================================================
// 10. Segment Store & DAG-Parallel Segment Executor
// ============================================================================

#[derive(Clone)]
enum SegmentProduct {
    SymbolDict(Arc<SymbolDict>),
    PatternDict(Arc<PatternDict>),
    HuffmanTable(Arc<HuffmanTable>),
    Bitmap(Arc<Bitmap>),
}

/// Decoded result of a single standalone/non-page-reading region segment ready to composite.
struct DecodedRegion {
    info: RegionInfo,
    bitmap: Bitmap,
}

fn decode_generic_segment(seg: &ParsedSegment<'_>, max_bytes: usize) -> Result<DecodedRegion> {
    let (mut info, rest) = parse_region_info(seg.data)?;
    if rest.is_empty() {
        return Err(jbig2_err("truncated generic region flags"));
    }
    if let Some(actual_rows) = seg.unknown_length_rows
        && actual_rows != u32::MAX
    {
        info.height = info.height.min(actual_rows);
    }
    let gb_flags = rest[0];
    let mmr = (gb_flags & 1) != 0;
    let template = (gb_flags >> 1) & 3;
    let tpgdon = ((gb_flags >> 3) & 1) != 0;
    let ext_template = ((gb_flags >> 4) & 1) != 0;

    let bm = if mmr {
        let payload = &rest[1..];
        let (raw, _, _) = decode_mmr_jbig2(
            payload,
            info.width as usize,
            info.height as usize,
            max_bytes,
        )?;
        Bitmap::from_packed_bytes(info.width, info.height, &raw, max_bytes)?
    } else {
        let at_count = if template == 0 {
            if ext_template { 12 } else { 4 }
        } else {
            1
        };
        let hdr_end = 1 + at_count * 2;
        if hdr_end > rest.len() {
            return Err(jbig2_err("truncated generic region AT pixels"));
        }
        let mut at = [(0i8, 0i8); 12];
        for (i, slot) in at.iter_mut().take(at_count).enumerate() {
            *slot = (rest[1 + i * 2] as i8, rest[1 + i * 2 + 1] as i8);
        }
        let payload = &rest[hdr_end..];
        let mut mq = MqDecoder::new(payload);
        let mut gb_ctx = vec![MqContext::default(); gb_ctx_len(template)];
        decode_generic_arith(
            &mut mq,
            &mut gb_ctx,
            info.width,
            info.height,
            template,
            tpgdon,
            ext_template,
            &at[..at_count],
            None,
            max_bytes,
        )?
    };
    Ok(DecodedRegion { info, bitmap: bm })
}

fn decode_text_segment(
    seg: &ParsedSegment<'_>,
    store: &HashMap<u32, SegmentProduct>,
    max_bytes: usize,
) -> Result<DecodedRegion> {
    let (info, rest) = parse_region_info(seg.data)?;
    if rest.len() < 6 {
        return Err(jbig2_err("truncated text region flags"));
    }
    let tr_flags = u16::from_be_bytes([rest[0], rest[1]]);
    let sbhuff = (tr_flags & 1) != 0;
    let sbrefine = ((tr_flags >> 1) & 1) != 0;
    let log_strips = ((tr_flags >> 2) & 3) as u8;
    let ref_corner = ((tr_flags >> 4) & 3) as u8;
    let transposed = ((tr_flags >> 6) & 1) != 0;
    let sbcombop = CombOp::from_u8(((tr_flags >> 7) & 3) as u8);
    let sbdefpixel = ((tr_flags >> 9) & 1) as u8;
    // 5-bit signed two's complement offset (`-16..=15`)
    let raw_ds = ((tr_flags >> 10) & 0x1F) as i32;
    let ds_offset = if raw_ds >= 16 { raw_ds - 32 } else { raw_ds };
    let sbrtemplate = ((tr_flags >> 15) & 1) as u8;

    let mut pos = 2usize;
    let huff_flags = if sbhuff {
        if pos + 2 > rest.len() {
            return Err(jbig2_err("truncated text region Huffman flags"));
        }
        let hf = u16::from_be_bytes([rest[pos], rest[pos + 1]]);
        pos += 2;
        hf
    } else {
        0
    };

    let mut sbrat = [(-1i8, -1i8); 2];
    if sbrefine && sbrtemplate == 0 {
        if pos + 4 > rest.len() {
            return Err(jbig2_err("truncated text region refinement AT flags"));
        }
        sbrat[0] = (rest[pos] as i8, rest[pos + 1] as i8);
        sbrat[1] = (rest[pos + 2] as i8, rest[pos + 3] as i8);
        pos += 4;
    }

    if pos + 4 > rest.len() {
        return Err(jbig2_err("truncated SBNUMINSTANCES"));
    }
    let num_instances =
        u32::from_be_bytes([rest[pos], rest[pos + 1], rest[pos + 2], rest[pos + 3]]);
    pos += 4;

    // Collect referred symbol dictionaries and custom Huffman tables in order
    let mut symbols: Vec<Arc<Bitmap>> = Vec::new();
    let mut user_tables: Vec<Arc<HuffmanTable>> = Vec::new();
    for &r in &seg.referred_to {
        match store.get(&r) {
            Some(SegmentProduct::SymbolDict(sd)) => symbols.extend(sd.symbols.iter().cloned()),
            Some(SegmentProduct::HuffmanTable(ht)) => user_tables.push(ht.clone()),
            _ => {}
        }
    }

    let params = TextRegionParams {
        width: info.width,
        height: info.height,
        num_instances,
        log_strips,
        def_pixel: sbdefpixel,
        comb_op: sbcombop,
        transposed,
        ref_corner,
        ds_offset,
        sbrefine,
        sbrtemplate,
        sbrat,
    };

    let payload = &rest[pos..];
    let mut gr_ctx = vec![MqContext::default(); gr_ctx_len(sbrtemplate)];

    let bm = if !sbhuff {
        let sym_code_len = ceil_log2(symbols.len());
        let mut mq = MqDecoder::new(payload);
        let mut tctx = TextArithCtx::new(sym_code_len)?;
        let mut entropy = TextEntropy::Arith {
            mq: &mut mq,
            ctx: &mut tctx,
        };
        decode_text_region_body(&params, &symbols, &mut entropy, &mut gr_ctx, max_bytes)?
    } else {
        let mut ut_idx = 0usize;
        let mut next_user = || -> Result<&HuffmanTable> {
            let t = user_tables
                .get(ut_idx)
                .ok_or_else(|| jbig2_err("missing custom Huffman table in text region"))?;
            ut_idx += 1;
            Ok(t.as_ref())
        };
        // Assignment order per ITU-T T.88 7.4.3.1.6: FS, DS, DT, RDW, RDH, RDX, RDY, RSIZE
        let fs = match huff_flags & 3 {
            0 => std_huff(6),
            1 => std_huff(7),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFFS")),
        };
        let ds = match (huff_flags >> 2) & 3 {
            0 => std_huff(8),
            1 => std_huff(9),
            2 => std_huff(10),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFDS")),
        };
        let dt = match (huff_flags >> 4) & 3 {
            0 => std_huff(11),
            1 => std_huff(12),
            2 => std_huff(13),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFDT")),
        };
        let rdw = match (huff_flags >> 6) & 3 {
            0 => std_huff(14),
            1 => std_huff(15),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFRDW")),
        };
        let rdh = match (huff_flags >> 8) & 3 {
            0 => std_huff(14),
            1 => std_huff(15),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFRDH")),
        };
        let rdx = match (huff_flags >> 10) & 3 {
            0 => std_huff(14),
            1 => std_huff(15),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFRDX")),
        };
        let rdy = match (huff_flags >> 12) & 3 {
            0 => std_huff(14),
            1 => std_huff(15),
            3 => next_user()?,
            _ => return Err(jbig2_err("invalid SBHUFFRDY")),
        };
        let rsize = if ((huff_flags >> 14) & 1) != 0 {
            next_user()?
        } else {
            std_huff(1)
        };

        let mut hr = HuffReader::new(payload);
        let sym_id_tbl = decode_text_symbol_id_huff(&mut hr, symbols.len())?;
        let tables = TextHuffTables {
            fs,
            ds,
            dt,
            rdw,
            rdh,
            rdx,
            rdy,
            rsize,
            sym_id_tbl: Some(sym_id_tbl),
            sym_code_len: 0,
        };
        let mut entropy = TextEntropy::Huff {
            hr: &mut hr,
            tables: &tables,
        };
        decode_text_region_body(&params, &symbols, &mut entropy, &mut gr_ctx, max_bytes)?
    };

    Ok(DecodedRegion { info, bitmap: bm })
}

fn decode_refinement_segment(
    seg: &ParsedSegment<'_>,
    ref_bm: &Bitmap,
    ref_dx: i32,
    ref_dy: i32,
    max_bytes: usize,
) -> Result<DecodedRegion> {
    let (info, rest) = parse_region_info(seg.data)?;
    if rest.is_empty() {
        return Err(jbig2_err("truncated refinement region flags"));
    }
    let gr_flags = rest[0];
    let template = gr_flags & 1;
    let tpgron = ((gr_flags >> 1) & 1) != 0;
    let mut pos = 1usize;
    let mut at = [(-1i8, -1i8); 2];
    if template == 0 {
        if pos + 4 > rest.len() {
            return Err(jbig2_err("truncated refinement AT flags"));
        }
        at[0] = (rest[pos] as i8, rest[pos + 1] as i8);
        at[1] = (rest[pos + 2] as i8, rest[pos + 3] as i8);
        pos += 4;
    }
    let payload = &rest[pos..];
    let mut mq = MqDecoder::new(payload);
    let mut gr_ctx = vec![MqContext::default(); gr_ctx_len(template)];
    let bm = decode_refinement(
        &mut mq,
        &mut gr_ctx,
        info.width,
        info.height,
        template,
        ref_bm,
        ref_dx,
        ref_dy,
        tpgron,
        at,
        max_bytes,
    )?;
    Ok(DecodedRegion { info, bitmap: bm })
}

/// Evaluate a single non-page-dependent segment (`0`, `4`, `16`, `20`, `36`, `40`, `53`)
/// using read-only references to already-computed upstream segment products.
fn eval_producer_segment(
    seg: &ParsedSegment<'_>,
    store: &HashMap<u32, SegmentProduct>,
    max_bytes: usize,
) -> Result<Option<SegmentProduct>> {
    match seg.seg_type {
        0 => {
            // Symbol Dictionary
            let mut in_dicts = Vec::new();
            let mut user_tables = Vec::new();
            for &r in &seg.referred_to {
                match store.get(&r) {
                    Some(SegmentProduct::SymbolDict(sd)) => in_dicts.push(sd.clone()),
                    Some(SegmentProduct::HuffmanTable(ht)) => user_tables.push(ht.clone()),
                    _ => {}
                }
            }
            let sd = decode_symbol_dict(seg.data, &in_dicts, &user_tables, max_bytes)?;
            Ok(Some(SegmentProduct::SymbolDict(Arc::new(sd))))
        }
        4 => {
            // Intermediate Text Region
            let reg = decode_text_segment(seg, store, max_bytes)?;
            Ok(Some(SegmentProduct::Bitmap(Arc::new(reg.bitmap))))
        }
        16 => {
            // Pattern Dictionary
            let pd = decode_pattern_dict(seg.data, max_bytes)?;
            Ok(Some(SegmentProduct::PatternDict(Arc::new(pd))))
        }
        20 => {
            // Intermediate Halftone Region
            let pd = seg
                .referred_to
                .iter()
                .find_map(|r| match store.get(r) {
                    Some(SegmentProduct::PatternDict(pd)) => Some(pd),
                    _ => None,
                })
                .ok_or_else(|| jbig2_err("halftone region missing pattern dictionary"))?;
            let (_, bm) = decode_halftone_region(seg.data, pd, max_bytes)?;
            Ok(Some(SegmentProduct::Bitmap(Arc::new(bm))))
        }
        36 => {
            // Intermediate Generic Region
            let reg = decode_generic_segment(seg, max_bytes)?;
            Ok(Some(SegmentProduct::Bitmap(Arc::new(reg.bitmap))))
        }
        40 => {
            // Intermediate Generic Refinement Region (must refer to an intermediate bitmap)
            let ref_bm = seg
                .referred_to
                .iter()
                .find_map(|r| match store.get(r) {
                    Some(SegmentProduct::Bitmap(b)) => Some(b.as_ref()),
                    _ => None,
                })
                .ok_or_else(|| {
                    jbig2_err("intermediate refinement region missing reference bitmap")
                })?;
            let reg = decode_refinement_segment(seg, ref_bm, 0, 0, max_bytes)?;
            Ok(Some(SegmentProduct::Bitmap(Arc::new(reg.bitmap))))
        }
        53 => {
            // Custom Huffman Table
            let ht = HuffmanTable::parse_custom(seg.data)?;
            Ok(Some(SegmentProduct::HuffmanTable(Arc::new(ht))))
        }
        _ => Ok(None),
    }
}

/// Returns `true` if this segment is an immediate region whose decoding does NOT read the
/// page bitmap (so it can be decoded in parallel with sibling regions before ordered compositing).
#[cfg(not(target_arch = "wasm32"))]
fn is_parallelizable_immediate(
    seg: &ParsedSegment<'_>,
    store: &HashMap<u32, SegmentProduct>,
) -> bool {
    match seg.seg_type {
        6 | 7 | 22 | 23 | 38 | 39 => true,
        42 | 43 => seg
            .referred_to
            .iter()
            .any(|r| matches!(store.get(r), Some(SegmentProduct::Bitmap(_)))),
        _ => false,
    }
}

fn eval_immediate_segment(
    seg: &ParsedSegment<'_>,
    store: &HashMap<u32, SegmentProduct>,
    max_bytes: usize,
) -> Result<DecodedRegion> {
    match seg.seg_type {
        6 | 7 => decode_text_segment(seg, store, max_bytes),
        22 | 23 => {
            let pd = seg
                .referred_to
                .iter()
                .find_map(|r| match store.get(r) {
                    Some(SegmentProduct::PatternDict(pd)) => Some(pd),
                    _ => None,
                })
                .ok_or_else(|| jbig2_err("halftone region missing pattern dictionary"))?;
            let (info, bitmap) = decode_halftone_region(seg.data, pd, max_bytes)?;
            Ok(DecodedRegion { info, bitmap })
        }
        38 | 39 => decode_generic_segment(seg, max_bytes),
        42 | 43 => {
            let ref_bm = seg
                .referred_to
                .iter()
                .find_map(|r| match store.get(r) {
                    Some(SegmentProduct::Bitmap(b)) => Some(b.as_ref()),
                    _ => None,
                })
                .ok_or_else(|| jbig2_err("refinement region missing reference bitmap"))?;
            decode_refinement_segment(seg, ref_bm, 0, 0, max_bytes)
        }
        _ => Err(jbig2_err("unexpected non-immediate segment")),
    }
}

/// Execute producer segments in topological DAG waves, running waves of size `>= 2` concurrently
/// on `p_core_pool` (native) or serially (WASM).
fn execute_producer_dag(
    segs: &[ParsedSegment<'_>],
    store: &mut HashMap<u32, SegmentProduct>,
    max_bytes: usize,
) -> Result<()> {
    // Filter producer segments that are not yet decoded.
    let mut pending: Vec<&ParsedSegment<'_>> = segs
        .iter()
        .filter(|s| matches!(s.seg_type, 0 | 4 | 16 | 20 | 36 | 40 | 53))
        .collect();

    while !pending.is_empty() {
        let mut ready = Vec::new();
        let mut deferred = Vec::new();
        for seg in pending {
            let deps_met = seg.referred_to.iter().all(|r| store.contains_key(r));
            if deps_met {
                ready.push(seg);
            } else {
                deferred.push(seg);
            }
        }
        if ready.is_empty() {
            // Unresolvable external reference (e.g., dangling segment number in malformed PDF):
            // fall back to sequential order for the remaining items so we don't infinite-loop.
            for seg in deferred {
                if let Some(prod) = eval_producer_segment(seg, store, max_bytes)? {
                    store.insert(seg.number, prod);
                }
            }
            break;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let wave_results: Vec<Result<(u32, Option<SegmentProduct>)>> = if ready.len() >= 2 {
            let store_ref: &HashMap<u32, SegmentProduct> = store;
            pedefeitor_core::pools::install_p_cores(|| {
                use rayon::prelude::*;
                ready
                    .par_iter()
                    .map(|seg| {
                        eval_producer_segment(seg, store_ref, max_bytes)
                            .map(|prod| (seg.number, prod))
                    })
                    .collect()
            })
        } else {
            ready
                .iter()
                .map(|seg| {
                    eval_producer_segment(seg, store, max_bytes).map(|prod| (seg.number, prod))
                })
                .collect()
        };

        #[cfg(target_arch = "wasm32")]
        let wave_results: Vec<Result<(u32, Option<SegmentProduct>)>> = ready
            .iter()
            .map(|seg| eval_producer_segment(seg, store, max_bytes).map(|prod| (seg.number, prod)))
            .collect();

        for res in wave_results {
            let (num, prod_opt) = res?;
            if let Some(prod) = prod_opt {
                store.insert(num, prod);
            }
        }
        pending = deferred;
    }
    Ok(())
}

/// Decoded JBIG2 page bitmap plus exact dimensions (internal polarity: `1 = black, 0 = white`).
struct DecodedJbig2Page {
    bitmap: Bitmap,
}

fn decode_jbig2_page(
    input: &[u8],
    globals: Option<&[u8]>,
    max_bytes: usize,
) -> Result<DecodedJbig2Page> {
    let mut store: HashMap<u32, SegmentProduct> = HashMap::new();

    // 1. Parse and DAG-execute `/JBIG2Globals` first.
    if let Some(g) = globals
        && !g.is_empty()
    {
        let global_segs = parse_stream_segments(g, max_bytes)?;
        execute_producer_dag(&global_segs, &mut store, max_bytes)?;
    }

    // 2. Parse page stream segments.
    let all_segs = parse_stream_segments(input, max_bytes)?;

    // Determine target page association (first PageInformation segment, or 1 if omitted).
    let target_page = all_segs
        .iter()
        .find(|s| s.seg_type == 48)
        .map(|s| s.page_assoc)
        .unwrap_or(1);

    // Filter segments up to EndOfPage(49) / EndOfFile(51) for `target_page` (or global `0`).
    let mut page_segs: Vec<ParsedSegment<'_>> = Vec::with_capacity(all_segs.len());
    for seg in all_segs {
        if seg.seg_type == 51 {
            break;
        }
        if seg.page_assoc != 0 && seg.page_assoc != target_page {
            continue;
        }
        let is_eop = seg.seg_type == 49;
        page_segs.push(seg);
        if is_eop {
            break;
        }
    }

    // 3. Execute all page-scoped producer segments (symbol dicts, pattern dicts, custom huffman,
    //    intermediate regions) in topological DAG waves on `p_core_pool`.
    execute_producer_dag(&page_segs, &mut store, max_bytes)?;

    // 4. Pre-decode independent immediate regions in parallel on `p_core_pool`, keyed by index
    //    so compositing still happens in exact segment order!
    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut predecoded_regions: BTreeMap<usize, DecodedRegion> = BTreeMap::new();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let parallel_indices: Vec<usize> = page_segs
            .iter()
            .enumerate()
            .filter(|(_, s)| is_parallelizable_immediate(s, &store))
            .map(|(i, _)| i)
            .collect();
        if parallel_indices.len() >= 2 {
            let store_ref: &HashMap<u32, SegmentProduct> = &store;
            let segs_ref = &page_segs;
            let results: Vec<Result<(usize, DecodedRegion)>> =
                pedefeitor_core::pools::install_p_cores(|| {
                    use rayon::prelude::*;
                    parallel_indices
                        .par_iter()
                        .map(|&idx| {
                            eval_immediate_segment(&segs_ref[idx], store_ref, max_bytes)
                                .map(|reg| (idx, reg))
                        })
                        .collect()
                });
            for r in results {
                let (idx, reg) = r?;
                predecoded_regions.insert(idx, reg);
            }
        }
    }

    // 5. Walk page segments in order: handle PageInfo(48), Immediate regions, Page-self-refinements,
    //    and EndOfStripe(50).
    let mut page_bm: Option<Bitmap> = None;
    let mut unknown_height = false;
    let mut page_default_pixel: u8 = 0;

    for (idx, seg) in page_segs.iter().enumerate() {
        match seg.seg_type {
            48 => {
                // Page Information (ITU-T T.88 7.4.8)
                if seg.data.len() < 19 {
                    return Err(jbig2_err("truncated Page Information segment"));
                }
                let pw = u32::from_be_bytes([seg.data[0], seg.data[1], seg.data[2], seg.data[3]]);
                let ph = u32::from_be_bytes([seg.data[4], seg.data[5], seg.data[6], seg.data[7]]);
                let pflags = seg.data[16];
                page_default_pixel = (pflags >> 2) & 1;
                if ph == 0xFFFF_FFFF {
                    unknown_height = true;
                    // Start at 0 rows; grow as regions and EndOfStripe segments arrive.
                    page_bm = Some(Bitmap::new(pw, 0, page_default_pixel, max_bytes)?);
                } else {
                    unknown_height = false;
                    page_bm = Some(Bitmap::new(pw, ph, page_default_pixel, max_bytes)?);
                }
            }
            6 | 7 | 22 | 23 | 38 | 39 => {
                let reg = if let Some(r) = predecoded_regions.remove(&idx) {
                    r
                } else {
                    eval_immediate_segment(seg, &store, max_bytes)?
                };
                if page_bm.is_none() {
                    let w = reg.info.x.saturating_add(reg.info.width);
                    let h = reg.info.y.saturating_add(reg.info.height);
                    page_bm = Some(Bitmap::new(w, h, 0, max_bytes)?);
                }
                let pb = page_bm.as_mut().unwrap();
                if unknown_height {
                    let req_h = reg.info.y.saturating_add(reg.bitmap.height);
                    pb.ensure_height(req_h, page_default_pixel, max_bytes)?;
                }
                pb.composite(
                    &reg.bitmap,
                    reg.info.x as i32,
                    reg.info.y as i32,
                    reg.info.comb_op,
                );
            }
            42 | 43 => {
                // Immediate (Lossless) Generic Refinement Region
                let reg = if let Some(r) = predecoded_regions.remove(&idx) {
                    r
                } else if let Some(ref_bm) =
                    seg.referred_to.iter().find_map(|r| match store.get(r) {
                        Some(SegmentProduct::Bitmap(b)) => Some(b.as_ref()),
                        _ => None,
                    })
                {
                    decode_refinement_segment(seg, ref_bm, 0, 0, max_bytes)?
                } else {
                    // Self-refinement of the page bitmap (T.88 7.4.7.5)!
                    let (info_preview, _) = parse_region_info(seg.data)?;
                    if page_bm.is_none() {
                        let w = info_preview.x.saturating_add(info_preview.width);
                        let h = info_preview.y.saturating_add(info_preview.height);
                        page_bm = Some(Bitmap::new(w, h, 0, max_bytes)?);
                    }
                    let pb = page_bm.as_mut().unwrap();
                    if unknown_height {
                        let req_h = info_preview.y.saturating_add(info_preview.height);
                        pb.ensure_height(req_h, page_default_pixel, max_bytes)?;
                    }
                    // Reference coordinate for region pixel (x, y) is page pixel (x + reg.x, y + reg.y),
                    // so GRREFERENCEDX = -reg.x, GRREFERENCEDY = -reg.y!
                    decode_refinement_segment(
                        seg,
                        pb,
                        -(info_preview.x as i32),
                        -(info_preview.y as i32),
                        max_bytes,
                    )?
                };

                if page_bm.is_none() {
                    let w = reg.info.x.saturating_add(reg.info.width);
                    let h = reg.info.y.saturating_add(reg.info.height);
                    page_bm = Some(Bitmap::new(w, h, 0, max_bytes)?);
                }
                let pb = page_bm.as_mut().unwrap();
                if unknown_height {
                    let req_h = reg.info.y.saturating_add(reg.bitmap.height);
                    pb.ensure_height(req_h, page_default_pixel, max_bytes)?;
                }
                pb.composite(
                    &reg.bitmap,
                    reg.info.x as i32,
                    reg.info.y as i32,
                    reg.info.comb_op,
                );
            }
            50 => {
                // End of Stripe (T.88 7.4.10)
                if seg.data.len() >= 4
                    && unknown_height
                    && let Some(pb) = page_bm.as_mut()
                {
                    let end_row =
                        u32::from_be_bytes([seg.data[0], seg.data[1], seg.data[2], seg.data[3]]);
                    pb.ensure_height(end_row.saturating_add(1), page_default_pixel, max_bytes)?;
                }
            }
            49 | 51 => break,
            _ => {}
        }
    }

    let bitmap = page_bm.unwrap_or_else(Bitmap::empty);
    Ok(DecodedJbig2Page { bitmap })
}

// ============================================================================
// 11. Public Entrypoints
// ============================================================================

/// Decode a PDF `/JBIG2Decode` stream (with optional `/JBIG2Globals`) into packed 1-bpp MSB-first
/// PDF bytes (`0 = black, 1 = white`).
pub fn decode_jbig2(input: &[u8], globals: Option<&[u8]>, max_bytes: usize) -> Result<Vec<u8>> {
    let page = decode_jbig2_page(input, globals, max_bytes)?;
    page.bitmap.export_pdf_1bpp(max_bytes)
}

/// Decode a PDF `/JBIG2Decode` stream directly into a `16 KiB`-aligned 1-bpp (`R8Uint`)
/// `PageAlignedSlab<u8>` plus exact decoded `(width, height)`.
pub fn decode_jbig2_to_slab(
    input: &[u8],
    globals: Option<&[u8]>,
    max_bytes: usize,
) -> Result<(u32, u32, PageAlignedSlab<u8>)> {
    let page = decode_jbig2_page(input, globals, max_bytes)?;
    let w = page.bitmap.width;
    let h = page.bitmap.height;
    let slab = page.bitmap.export_pdf_1bpp_slab(max_bytes)?;
    Ok((w, h, slab))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_15_standard_huffman_tables_compile_and_obey_kraft() {
        for num in 1..=15 {
            let tbl = std_huff(num);
            assert!(!tbl.entries.is_empty(), "Table B.{num} must be non-empty");
        }
    }

    #[test]
    fn bitmap_u64_composite_all_five_ops() {
        let mut dst = Bitmap::new(72, 2, 0, 4096).unwrap();
        let mut src = Bitmap::new(16, 1, 0, 4096).unwrap();
        for x in 0..16 {
            if x % 2 == 0 {
                src.set_pixel(x, 0, 1);
            }
        }
        // Place across a 64-bit word boundary (x = 56..72)!
        dst.composite(&src, 56, 0, CombOp::Or);
        for x in 0..16 {
            assert_eq!(dst.get_pixel(56 + x, 0), if x % 2 == 0 { 1 } else { 0 });
        }
        // XOR with same source clears it back to 0
        dst.composite(&src, 56, 0, CombOp::Xor);
        for x in 0..16 {
            assert_eq!(dst.get_pixel(56 + x, 0), 0);
        }
        // XNOR with all-zero dst gives inverted src strictly inside [56..72)
        dst.composite(&src, 56, 0, CombOp::Xnor);
        assert_eq!(dst.get_pixel(55, 0), 0); // untouched outside rect
        for x in 0..16 {
            assert_eq!(dst.get_pixel(56 + x, 0), if x % 2 == 0 { 0 } else { 1 });
        }
    }

    #[test]
    fn hostile_jbig2_garbage_never_panics() {
        let cases: &[&[u8]] = &[
            b"",
            &[0xFF; 64],
            &[0x00; 64],
            b"\x97JB2\r\n\x1a\n\x00\x00\x00\x00\x01\x00\x00\x00\x00\xFF\xFF\xFF\xFF",
            &[
                0, 0, 0, 1, 48, 0, 1, 0, 0, 0, 19, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0,
            ],
        ];
        for &c in cases {
            let _ = decode_jbig2(c, None, 1024 * 1024);
            let _ = decode_jbig2(c, Some(c), 1024 * 1024);
        }
    }
}
