//! High-speed CCITTFaxDecode (ITU-T T.4 Group 3 1D/2D & T.6 Group 4 MMR) decoder
//! using 12-bit prefix lookup tables + `u64` bit-run writing, plus fused SIMD box-filter
//! downsampling from 1-bpp scans to 8-bit luma/alpha.

use std::sync::OnceLock;

use pedefeitor_core::{PdfError, Result};

/// Parameters from PDF `/DecodeParms` for `/CCITTFaxDecode`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CcittParams {
    /// `< 0`: Group 4 (2D MMR); `0`: Group 3 1D; `> 0`: Group 3 mixed 1D/2D.
    pub k: i32,
    pub end_of_line: bool,
    pub encoded_byte_align: bool,
    pub columns: usize,
    pub rows: usize,
    pub end_of_block: bool,
    pub black_is_1: bool,
}

impl Default for CcittParams {
    fn default() -> Self {
        Self {
            k: 0,
            end_of_line: false,
            encoded_byte_align: false,
            columns: 1728,
            rows: 0,
            end_of_block: true,
            black_is_1: false,
        }
    }
}

/// Packed 12-bit prefix table entry.
#[derive(Copy, Clone, Default)]
struct RunEntry {
    /// Run length (`0..=2560`), or `u16::MAX` for invalid/needs-13-bit-slow-path.
    run: u16,
    /// Code bit length (`0` = invalid, `1..=12` = direct match, `13` = check 13-bit extension).
    bits: u8,
    /// `1` if makeup code (more runs follow), `0` if terminating code.
    is_makeup: u8,
}

struct CcittTables {
    white: [RunEntry; 4096],
    black: [RunEntry; 4096],
}

static CCITT_TABLES: OnceLock<CcittTables> = OnceLock::new();

fn tables() -> &'static CcittTables {
    CCITT_TABLES.get_or_init(build_tables)
}

// ITU-T T.4 White terminating codes (0..=63): (code, bit_len)
const WHITE_TERM: [(u16, u8); 64] = [
    (0x35, 8),
    (0x07, 6),
    (0x07, 4),
    (0x08, 4),
    (0x0B, 4),
    (0x0C, 4),
    (0x0E, 4),
    (0x0F, 4),
    (0x13, 5),
    (0x14, 5),
    (0x07, 5),
    (0x08, 5),
    (0x08, 6),
    (0x03, 6),
    (0x34, 6),
    (0x35, 6),
    (0x2A, 6),
    (0x2B, 6),
    (0x27, 7),
    (0x0C, 7),
    (0x08, 7),
    (0x17, 7),
    (0x03, 7),
    (0x04, 7),
    (0x28, 7),
    (0x2B, 7),
    (0x13, 7),
    (0x24, 7),
    (0x18, 7),
    (0x02, 8),
    (0x03, 8),
    (0x1A, 8),
    (0x1B, 8),
    (0x12, 8),
    (0x13, 8),
    (0x14, 8),
    (0x15, 8),
    (0x16, 8),
    (0x17, 8),
    (0x28, 8),
    (0x29, 8),
    (0x2A, 8),
    (0x2B, 8),
    (0x2C, 8),
    (0x2D, 8),
    (0x04, 8),
    (0x05, 8),
    (0x0A, 8),
    (0x0B, 8),
    (0x52, 8),
    (0x53, 8),
    (0x54, 8),
    (0x55, 8),
    (0x24, 8),
    (0x25, 8),
    (0x58, 8),
    (0x59, 8),
    (0x5A, 8),
    (0x5B, 8),
    (0x4A, 8),
    (0x4B, 8),
    (0x32, 8),
    (0x33, 8),
    (0x34, 8),
];

// ITU-T T.4 White makeup codes (64..=1728 step 64)
const WHITE_MAKEUP: [(u16, u8, u16); 27] = [
    (0x1B, 5, 64),
    (0x12, 5, 128),
    (0x17, 6, 192),
    (0x37, 7, 256),
    (0x36, 8, 320),
    (0x37, 8, 384),
    (0x64, 8, 448),
    (0x65, 8, 512),
    (0x68, 8, 576),
    (0x67, 8, 640),
    (0xCC, 9, 704),
    (0xCD, 9, 768),
    (0xD2, 9, 832),
    (0xD3, 9, 896),
    (0xD4, 9, 960),
    (0xD5, 9, 1024),
    (0xD6, 9, 1088),
    (0xD7, 9, 1152),
    (0xD8, 9, 1216),
    (0xD9, 9, 1280),
    (0xDA, 9, 1344),
    (0xDB, 9, 1408),
    (0x98, 9, 1472),
    (0x99, 9, 1536),
    (0x9A, 9, 1600),
    (0x18, 6, 1664),
    (0x9B, 9, 1728),
];

// ITU-T T.4 Black terminating codes (0..=63)
const BLACK_TERM: [(u16, u8); 64] = [
    (0x37, 10),
    (0x02, 3),
    (0x03, 2),
    (0x02, 2),
    (0x03, 3),
    (0x03, 4),
    (0x02, 4),
    (0x03, 5),
    (0x05, 6),
    (0x04, 6),
    (0x04, 7),
    (0x05, 7),
    (0x07, 7),
    (0x04, 8),
    (0x07, 8),
    (0x18, 9),
    (0x17, 10),
    (0x18, 10),
    (0x08, 10),
    (0x67, 11),
    (0x68, 11),
    (0x6C, 11),
    (0x37, 11),
    (0x28, 11),
    (0x17, 11),
    (0x18, 11),
    (0xCA, 12),
    (0xCB, 12),
    (0xCC, 12),
    (0xCD, 12),
    (0x68, 12),
    (0x69, 12),
    (0x6A, 12),
    (0x6B, 12),
    (0xD2, 12),
    (0xD3, 12),
    (0xD4, 12),
    (0xD5, 12),
    (0xD6, 12),
    (0xD7, 12),
    (0x6C, 12),
    (0x6D, 12),
    (0xDA, 12),
    (0xDB, 12),
    (0x54, 12),
    (0x55, 12),
    (0x56, 12),
    (0x57, 12),
    (0x64, 12),
    (0x65, 12),
    (0x52, 12),
    (0x53, 12),
    (0x24, 12),
    (0x37, 12),
    (0x38, 12),
    (0x27, 12),
    (0x28, 12),
    (0x58, 12),
    (0x59, 12),
    (0x2B, 12),
    (0x2C, 12),
    (0x5A, 12),
    (0x66, 12),
    (0x67, 12),
];

// ITU-T T.4 Black makeup codes (64..=1728 step 64)
const BLACK_MAKEUP: [(u16, u8, u16); 27] = [
    (0x0F, 10, 64),
    (0xC8, 12, 128),
    (0xC9, 12, 192),
    (0x5B, 12, 256),
    (0x33, 12, 320),
    (0x34, 12, 384),
    (0x35, 12, 448),
    (0x6C, 13, 512),
    (0x6D, 13, 576),
    (0x4A, 13, 640),
    (0x4B, 13, 704),
    (0x4C, 13, 768),
    (0x4D, 13, 832),
    (0x72, 13, 896),
    (0x73, 13, 960),
    (0x74, 13, 1024),
    (0x75, 13, 1088),
    (0x76, 13, 1152),
    (0x77, 13, 1216),
    (0x52, 13, 1280),
    (0x53, 13, 1344),
    (0x54, 13, 1408),
    (0x55, 13, 1472),
    (0x5A, 13, 1536),
    (0x5B, 13, 1600),
    (0x64, 13, 1664),
    (0x65, 13, 1728),
];

// Common extended makeup codes (1792..=2560) shared by white & black (all 11 or 12 bits)
const COMMON_MAKEUP: [(u16, u8, u16); 13] = [
    (0x08, 11, 1792),
    (0x0C, 11, 1856),
    (0x0D, 11, 1920),
    (0x12, 12, 1984),
    (0x13, 12, 2048),
    (0x14, 12, 2112),
    (0x15, 12, 2176),
    (0x16, 12, 2240),
    (0x17, 12, 2304),
    (0x1C, 12, 2368),
    (0x1D, 12, 2432),
    (0x1E, 12, 2496),
    (0x1F, 12, 2560),
];

fn fill_lut(lut: &mut [RunEntry; 4096], code: u16, bits: u8, run: u16, is_makeup: u8) {
    if bits <= 12 {
        let shift = 12 - bits;
        let base = (code as usize) << shift;
        let count = 1usize << shift;
        let entry = RunEntry {
            run,
            bits,
            is_makeup,
        };
        for slot in &mut lut[base..base + count] {
            *slot = entry;
        }
    } else if bits == 13 {
        // Mark 12-bit prefix as 13-bit extension lookup
        let prefix = (code >> 1) as usize;
        lut[prefix] = RunEntry {
            run: u16::MAX,
            bits: 13,
            is_makeup: 1,
        };
    }
}

fn build_tables() -> CcittTables {
    let mut white = [RunEntry::default(); 4096];
    let mut black = [RunEntry::default(); 4096];
    for (run, &(code, bits)) in WHITE_TERM.iter().enumerate() {
        fill_lut(&mut white, code, bits, run as u16, 0);
    }
    for &(code, bits, run) in &WHITE_MAKEUP {
        fill_lut(&mut white, code, bits, run, 1);
    }
    for &(code, bits, run) in &COMMON_MAKEUP {
        fill_lut(&mut white, code, bits, run, 1);
        fill_lut(&mut black, code, bits, run, 1);
    }
    for (run, &(code, bits)) in BLACK_TERM.iter().enumerate() {
        fill_lut(&mut black, code, bits, run as u16, 0);
    }
    for &(code, bits, run) in &BLACK_MAKEUP {
        fill_lut(&mut black, code, bits, run, 1);
    }
    CcittTables { white, black }
}

/// MSB-first bit reader with 64-bit sliding cache.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    buf: u64,
    bits_in_buf: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            byte_pos: 0,
            buf: 0,
            bits_in_buf: 0,
        };
        r.refill();
        r
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.bits_in_buf <= 56 && self.byte_pos < self.data.len() {
            let shift = 56 - self.bits_in_buf;
            self.buf |= (self.data[self.byte_pos] as u64) << shift;
            self.byte_pos += 1;
            self.bits_in_buf += 8;
        }
    }

    #[inline(always)]
    fn is_eof(&self) -> bool {
        self.bits_in_buf == 0 && self.byte_pos >= self.data.len()
    }

    #[inline(always)]
    fn peek(&mut self, n: u32) -> u32 {
        if self.bits_in_buf < n {
            self.refill();
        }
        (self.buf >> (64 - n)) as u32
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) {
        let c = n.min(self.bits_in_buf);
        self.buf = self.buf.wrapping_shl(c);
        self.bits_in_buf -= c;
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bits_in_buf & 7;
        if rem != 0 {
            self.consume(rem);
        }
    }

    #[inline]
    fn bytes_consumed(&self) -> usize {
        self.byte_pos
            .saturating_sub((self.bits_in_buf / 8) as usize)
    }

    fn read_run(&mut self, is_white: bool) -> Option<usize> {
        let tbl = tables();
        let lut = if is_white { &tbl.white } else { &tbl.black };
        let mut total = 0usize;
        loop {
            if self.is_eof() {
                return if total > 0 { Some(total) } else { None };
            }
            let p12 = self.peek(12) as usize;
            let entry = lut[p12];
            if entry.bits == 0 {
                return None;
            }
            if entry.bits <= 12 {
                self.consume(entry.bits as u32);
                total += entry.run as usize;
                if entry.is_makeup == 0 {
                    return Some(total);
                }
            } else {
                // 13-bit black makeup code
                let p13 = self.peek(13) as u16;
                let found = BLACK_MAKEUP
                    .iter()
                    .find(|&&(c, b, _)| b == 13 && c == p13)
                    .map(|&(_, _, run)| run)?;
                self.consume(13);
                total += found as usize;
            }
        }
    }

    /// Skip fill zero bits and consume a 12-bit EOL (`000000000001`). Returns true if EOL found.
    fn skip_eol(&mut self) -> bool {
        let mut zeros = 0u32;
        while !self.is_eof() {
            let b = self.peek(1);
            self.consume(1);
            if b == 0 {
                zeros += 1;
            } else {
                return zeros >= 11;
            }
        }
        false
    }
}

/// Fast `u64`-wide bit-run writer for a 1-bpp scanline row (`MSB = leftmost pixel`).
#[inline]
fn write_bit_run(row: &mut [u8], start: usize, len: usize, set_ones: bool) {
    if len == 0 || !set_ones {
        return;
    }
    let end = start + len;
    let first_byte = start >> 3;
    let last_byte = (end - 1) >> 3;
    if first_byte >= row.len() {
        return;
    }
    let last_clamped = last_byte.min(row.len() - 1);
    let first_mask = 0xFFu8 >> (start & 7);
    let last_mask = if last_byte < row.len() {
        0xFFu8 << (7 - ((end - 1) & 7))
    } else {
        0xFF
    };

    if first_byte == last_clamped {
        row[first_byte] |= first_mask & last_mask;
        return;
    }

    row[first_byte] |= first_mask;
    let mid_start = first_byte + 1;
    let mid_end = last_clamped;
    if mid_end > mid_start {
        // Fill middle bytes 8 bytes (`u64`) at a time!
        let mid = &mut row[mid_start..mid_end];
        let (chunks, rem) = mid.as_chunks_mut::<8>();
        for c in chunks {
            *c = [0xFF; 8];
        }
        rem.fill(0xFF);
    }
    row[last_clamped] |= last_mask;
}

/// Decode a PDF `/CCITTFaxDecode` stream into packed 1-bpp rows (`row_bytes = ceil(columns / 8)`).
pub fn decode_ccitt(input: &[u8], params: &CcittParams, max_bytes: usize) -> Result<Vec<u8>> {
    let cols = params.columns;
    if cols == 0 || cols > 65_536 {
        return Err(PdfError::Codec {
            filter: "CCITTFaxDecode",
            msg: "invalid /Columns".to_string(),
        });
    }
    let row_bytes = cols.div_ceil(8);
    let max_rows = if params.rows > 0 {
        params.rows
    } else {
        (max_bytes / row_bytes).min(65_536)
    };
    let mut out = Vec::with_capacity(
        (params.rows.max(64).min(max_rows))
            .saturating_mul(row_bytes)
            .min(max_bytes.min(4 * 1024 * 1024)),
    );

    let mut br = BitReader::new(input);
    // Changing-element lists for 2D decoding: alternating white->black->white... positions.
    let mut ref_line: Vec<usize> = vec![cols];
    let mut cur_line: Vec<usize> = Vec::with_capacity(128);
    let mut row_buf = vec![0u8; row_bytes];

    let white_bit = !params.black_is_1;
    let black_bit = params.black_is_1;

    if params.k < 0 {
        // Group 4 (T.6 2D MMR)
        for _ in 0..max_rows {
            if br.is_eof() {
                break;
            }
            // Check 24-bit EOFB (`000000000001 000000000001`)
            if params.end_of_block && br.peek(24) == 0x001001 {
                break;
            }
            if params.encoded_byte_align {
                br.align_byte();
            }
            cur_line.clear();
            let ok = decode_2d_line(&mut br, cols, &ref_line, &mut cur_line);
            if !ok && cur_line.is_empty() {
                break;
            }
            if out.len().saturating_add(row_bytes) > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            render_changing_elements(&cur_line, cols, white_bit, black_bit, &mut row_buf);
            out.extend_from_slice(&row_buf);
            core::mem::swap(&mut ref_line, &mut cur_line);
        }
    } else {
        // Group 3 (1D when K == 0, mixed 1D/2D when K > 0)
        // Optional initial fill+EOL (many real-world K=0 streams omit /EndOfLine=true yet still
        // emit leading fill zeros + 12-bit EOL `000000000001`; no valid T.4 code starts with 11 zeros!)
        if params.end_of_line || br.peek(11) == 0 {
            let _ = br.skip_eol();
        }
        for _ in 0..max_rows {
            if br.is_eof() {
                break;
            }
            // Skip any unexpected fill+EOL markers even when EndOfLine=false
            if !params.end_of_line && br.peek(11) == 0 {
                let _ = br.skip_eol();
                if params.end_of_block && br.peek(11) == 0 {
                    break;
                }
            }
            if params.encoded_byte_align {
                br.align_byte();
            }
            let is_1d = if params.k == 0 {
                true
            } else {
                let tag = br.peek(1);
                br.consume(1);
                tag == 1
            };
            cur_line.clear();
            let ok = if is_1d {
                decode_1d_line(&mut br, cols, &mut cur_line)
            } else {
                decode_2d_line(&mut br, cols, &ref_line, &mut cur_line)
            };
            if !ok && cur_line.is_empty() {
                // Recover past unexpected EOL/fill bits rather than aborting prematurely
                if br.peek(11) == 0 && br.skip_eol() {
                    if params.end_of_block && br.peek(11) == 0 {
                        break;
                    }
                    continue;
                }
                break;
            }
            if out.len().saturating_add(row_bytes) > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            render_changing_elements(&cur_line, cols, white_bit, black_bit, &mut row_buf);
            out.extend_from_slice(&row_buf);
            core::mem::swap(&mut ref_line, &mut cur_line);

            if params.end_of_line || params.k > 0 {
                if !br.skip_eol() {
                    break;
                }
                // Consecutive EOLs signal RTC (Return To Control / EOB)
                if params.end_of_block && br.peek(11) == 0 {
                    break;
                }
            } else if br.peek(11) == 0 {
                // Trailing fill+EOL between K=0 rows when /EndOfLine was omitted
                let _ = br.skip_eol();
                if params.end_of_block && br.peek(11) == 0 {
                    break;
                }
            }
        }
    }

    Ok(out)
}

/// Decode a JBIG2 MMR (ITU-T T.6 / T.88 Section 6.2.6) bitmap into packed 1-bpp MSB-first rows
/// with JBIG2 internal polarity (`1 = black, 0 = white`), returning `(rows_data, bytes_consumed)`.
///
/// When `rows == 0`, decodes until the 24-bit T.6 `EOFB` (`0x001001`) marker or EOF, returning
/// however many rows were decoded. Otherwise decodes exactly `rows` lines, optionally consumes a
/// trailing 24-bit `EOFB` marker if immediately present, and aligns to the next byte boundary.
pub(crate) fn decode_mmr_jbig2(
    input: &[u8],
    cols: usize,
    rows: usize,
    max_bytes: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    if cols == 0 || cols > 16_777_216 {
        return Err(PdfError::Codec {
            filter: "JBIG2Decode",
            msg: "invalid MMR width".to_string(),
        });
    }
    let row_bytes = cols.div_ceil(8);
    if row_bytes > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }
    let max_rows = if rows > 0 {
        rows
    } else {
        (max_bytes / row_bytes).min(65_536)
    };
    let expected_bytes = row_bytes.saturating_mul(rows);
    if rows > 0 && expected_bytes > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }

    let mut out = Vec::with_capacity(
        if rows > 0 {
            expected_bytes
        } else {
            row_bytes.saturating_mul(64).min(max_bytes)
        }
        .min(4 * 1024 * 1024),
    );

    let mut br = BitReader::new(input);
    let mut ref_line: Vec<usize> = vec![cols];
    let mut cur_line: Vec<usize> = Vec::with_capacity(128);
    let mut row_buf = vec![0u8; row_bytes];
    let mut decoded_rows = 0usize;

    for _ in 0..max_rows {
        if rows == 0 && (br.is_eof() || br.peek(24) == 0x001001) {
            break;
        }
        if br.is_eof() {
            break;
        }
        cur_line.clear();
        let ok = decode_2d_line(&mut br, cols, &ref_line, &mut cur_line);
        if !ok && cur_line.is_empty() {
            break;
        }
        if out.len().saturating_add(row_bytes) > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        // JBIG2 internal polarity: white = 0, black = 1
        render_changing_elements(&cur_line, cols, false, true, &mut row_buf);
        out.extend_from_slice(&row_buf);
        core::mem::swap(&mut ref_line, &mut cur_line);
        decoded_rows += 1;
    }

    // Pad any truncated rows to requested height (non-strict PDF resilience)
    while decoded_rows < rows {
        if out.len().saturating_add(row_bytes) > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        out.resize(out.len() + row_bytes, 0);
        decoded_rows += 1;
    }

    // Per ITU-T T.88 6.2.6, consume optional trailing 24-bit EOFB (`0x001001`), then byte-align.
    if br.peek(24) == 0x001001 {
        br.consume(24);
    }
    br.align_byte();
    let consumed = br.bytes_consumed().min(input.len());
    Ok((out, decoded_rows, consumed))
}

fn decode_1d_line(br: &mut BitReader<'_>, cols: usize, out_changes: &mut Vec<usize>) -> bool {
    let mut x = 0usize;
    let mut is_white = true;
    while x < cols {
        let Some(run) = br.read_run(is_white) else {
            return x > 0;
        };
        x = (x + run).min(cols);
        out_changes.push(x);
        is_white = !is_white;
    }
    if out_changes.last().copied() != Some(cols) {
        out_changes.push(cols);
    }
    true
}

fn decode_2d_line(
    br: &mut BitReader<'_>,
    cols: usize,
    ref_line: &[usize],
    cur_line: &mut Vec<usize>,
) -> bool {
    let mut a0: isize = -1;
    let mut color_white = true; // true = white, false = black
    let mut ref_idx = 0usize;

    while a0 < cols as isize {
        if br.is_eof() {
            break;
        }
        // Locate b1 (first changing element in ref_line strictly > a0 with opposite color of a0)
        // In ref_line, even indices are white->black (black starts), odd indices are black->white (white starts).
        while ref_idx < ref_line.len() && (ref_line[ref_idx] as isize) <= a0 {
            ref_idx += 1;
        }
        // Adjust parity so ref_line[b1_idx] starts opposite color of `color_white`:
        // If color_white is true, opposite is black -> even index.
        // If color_white is false, opposite is white -> odd index.
        let mut b1_idx = ref_idx;
        let want_odd = !color_white;
        if b1_idx < ref_line.len() && ((b1_idx & 1) == 1) != want_odd {
            b1_idx += 1;
        }
        let b1 = ref_line.get(b1_idx).copied().unwrap_or(cols);
        let b2 = ref_line.get(b1_idx + 1).copied().unwrap_or(cols);

        // Decode 2D mode prefix
        let p = br.peek(7);
        if (p & 0b100_0000) != 0 {
            // V(0): `1`
            br.consume(1);
            let a1 = b1.min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else if (p & 0b111_0000) == 0b011_0000 {
            // VR(1): `011`
            br.consume(3);
            let a1 = (b1 + 1).min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else if (p & 0b111_0000) == 0b010_0000 {
            // VL(1): `010`
            br.consume(3);
            let a1 = b1.saturating_sub(1).min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else if (p & 0b111_0000) == 0b001_0000 {
            // Horizontal mode: `001` + run(a0a1) + run(a1a2)
            br.consume(3);
            let start_x = a0.max(0) as usize;
            let Some(r1) = br.read_run(color_white) else {
                return false;
            };
            let a1 = (start_x + r1).min(cols);
            cur_line.push(a1);
            let Some(r2) = br.read_run(!color_white) else {
                return false;
            };
            let a2 = (a1 + r2).min(cols);
            if a1 < cols {
                cur_line.push(a2);
            }
            a0 = a2 as isize;
        } else if (p & 0b111_1000) == 0b000_1000 {
            // Pass mode: `0001`
            br.consume(4);
            a0 = b2 as isize;
            if a0 >= cols as isize {
                break;
            }
        } else if (p & 0b111_1110) == 0b000_0110 {
            // VR(2): `000011`
            br.consume(6);
            let a1 = (b1 + 2).min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else if (p & 0b111_1110) == 0b000_0100 {
            // VL(2): `000010`
            br.consume(6);
            let a1 = b1.saturating_sub(2).min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else if p == 0b000_0011 {
            // VR(3): `0000011`
            br.consume(7);
            let a1 = (b1 + 3).min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else if p == 0b000_0010 {
            // VL(3): `0000010`
            br.consume(7);
            let a1 = b1.saturating_sub(3).min(cols);
            cur_line.push(a1);
            a0 = a1 as isize;
            color_white = !color_white;
        } else {
            // EOFB / EOL / error
            return !cur_line.is_empty();
        }
        // Keep ref_idx synchronized when VL shifts backwards across multiple narrow transitions
        while ref_idx > 0 && a0 >= 0 && (ref_line[ref_idx - 1] as isize) > a0 {
            ref_idx -= 1;
        }
    }
    if cur_line.last().copied() != Some(cols) {
        cur_line.push(cols);
    }
    true
}

fn render_changing_elements(
    changes: &[usize],
    cols: usize,
    white_bit: bool,
    black_bit: bool,
    row_buf: &mut [u8],
) {
    row_buf.fill(0);
    let mut prev = 0usize;
    let mut is_white = true;
    for &pos in changes {
        let end = pos.min(cols);
        if end > prev {
            let bit = if is_white { white_bit } else { black_bit };
            write_bit_run(row_buf, prev, end - prev, bit);
            prev = end;
        }
        is_white = !is_white;
    }
    if prev < cols {
        let bit = if is_white { white_bit } else { black_bit };
        write_bit_run(row_buf, prev, cols - prev, bit);
    }
}

/// Fused box-filter downsampling from packed 1-bpp fax bitmap to 8-bit luma/alpha
/// using `u64::count_ones()` (`popcnt`) when rendering high-DPI scans to lower target DPI.
pub fn downsample_1bpp_to_luma8(
    src_1bpp: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    invert: bool,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    let row_bytes = src_w.div_ceil(8);
    let mut out = vec![0u8; dst_w * dst_h];

    for dy in 0..dst_h {
        let sy0 = (dy * src_h) / dst_h;
        let sy1 = (((dy + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w) / dst_w;
            let sx1 = (((dx + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);
            let mut ones = 0u32;
            let area = ((sy1 - sy0) * (sx1 - sx0)) as u32;
            for sy in sy0..sy1 {
                let row_off = sy * row_bytes;
                if row_off + row_bytes > src_1bpp.len() {
                    break;
                }
                let row = &src_1bpp[row_off..row_off + row_bytes];
                ones += count_bits_in_range(row, sx0, sx1);
            }
            let luma = ((ones * 255 + area / 2) / area) as u8;
            out[dy * dst_w + dx] = if invert { 255 - luma } else { luma };
        }
    }
    out
}

#[inline]
fn count_bits_in_range(row: &[u8], start: usize, end: usize) -> u32 {
    if start >= end {
        return 0;
    }
    let b0 = start >> 3;
    let b1 = (end - 1) >> 3;
    let m0 = 0xFFu8 >> (start & 7);
    let m1 = 0xFFu8 << (7 - ((end - 1) & 7));
    if b0 == b1 {
        return (row[b0] & m0 & m1).count_ones();
    }
    let mut sum = (row[b0] & m0).count_ones() + (row[b1] & m1).count_ones();
    let mid = &row[b0 + 1..b1];
    let (chunks, rem) = mid.as_chunks::<8>();
    for c in chunks {
        sum += u64::from_ne_bytes(*c).count_ones();
    }
    for &b in rem {
        sum += b.count_ones();
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ccitt_g4_empty_white_lines_and_downsampler() {
        // Two Group 4 lines of 16 white pixels: V(0)='1' + V(0)='1' + EOFB
        let encoded = [0b1100_0000u8, 0x00, 0x04, 0x00, 0x10];
        let params = CcittParams {
            k: -1,
            columns: 16,
            rows: 2,
            black_is_1: false,
            ..Default::default()
        };
        let dec = decode_ccitt(&encoded, &params, 1024).unwrap();
        assert_eq!(dec, vec![0xFF, 0xFF, 0xFF, 0xFF]);

        let down = downsample_1bpp_to_luma8(&dec, 16, 2, 4, 1, false);
        assert_eq!(down, vec![255, 255, 255, 255]);
    }
}
