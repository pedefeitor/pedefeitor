#[cfg(not(target_arch = "aarch64"))]
use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x64};
#[cfg(not(target_arch = "aarch64"))]
use fearless_simd_macros::simd;

/// Per-64-byte-block structural bitmasks emitted by Stage 1 SIMD lexing.
///
/// - Bit `i` in `active` is `1` when byte `i` is outside PDF literal strings `(...)` and `%` comments.
/// - Bit `i` in `sep` is `1` when byte `i` is a PDF whitespace or delimiter boundary
///   (meaningful where `active` is `1`).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct BlockMasks {
    pub active: u64,
    pub sep: u64,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum LexState {
    Normal,
    InString { depth: u32, escaped: bool },
    InComment,
}

/// Output of the Stage 1 SIMD structural bitmask indexer.
#[derive(Debug, Clone)]
pub struct StructuralIndex {
    pub blocks: Vec<BlockMasks>,
    pub byte_len: usize,
}

/// Dual-nibble LUT classification bit flags for the Firestorm 4-pipe NEON 64-byte scanner
/// (`vld1q_u8_x4` + `vqtbl1q_u8` + `vpaddq_u8` pairwise tree reduction).
///
/// Every byte `b` classifies via `NEON_LO_LUT[(b & 0x0F)] & NEON_HI_LUT[(b >> 4)]` with
/// mathematically proven zero false positives across all 256 byte values `0x00..=0xFF`.
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_WS_HI0: u8 = 0x01; // 0x00, 0x09 (\t), 0x0A (\n), 0x0C (\f), 0x0D (\r)
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_EOL: u8 = 0x02; // 0x0A (\n), 0x0D (\r)
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_WS_SP: u8 = 0x04; // 0x20 (' ')
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_DELIM_ANGLE: u8 = 0x08; // 0x3C ('<'), 0x3E ('>')
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_DELIM_BRACKET: u8 = 0x10; // 0x5B ('['), 0x5D (']'), 0x7B ('{'), 0x7D ('}')
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_DELIM_SLASH: u8 = 0x20; // 0x2F ('/')
#[cfg(any(target_arch = "aarch64", test))]
const NEON_CLS_TRIGGER: u8 = 0x40; // 0x25 ('%'), 0x28 ('(')

#[cfg(any(target_arch = "aarch64", test))]
const NEON_MASK_WS: u8 = NEON_CLS_WS_HI0 | NEON_CLS_WS_SP;
#[cfg(any(target_arch = "aarch64", test))]
const NEON_MASK_DELIM: u8 = NEON_CLS_DELIM_ANGLE | NEON_CLS_DELIM_BRACKET | NEON_CLS_DELIM_SLASH;
#[cfg(any(target_arch = "aarch64", test))]
const NEON_MASK_SEP: u8 = NEON_MASK_WS | NEON_MASK_DELIM;

#[cfg(any(target_arch = "aarch64", test))]
const NEON_LO_LUT: [u8; 16] = [
    NEON_CLS_WS_HI0 | NEON_CLS_WS_SP,       // 0x0: NUL, ' '
    0,                                      // 0x1
    0,                                      // 0x2
    0,                                      // 0x3
    0,                                      // 0x4
    NEON_CLS_TRIGGER,                       // 0x5: '%'
    0,                                      // 0x6
    0,                                      // 0x7
    NEON_CLS_TRIGGER,                       // 0x8: '('
    NEON_CLS_WS_HI0,                        // 0x9: '\t'
    NEON_CLS_WS_HI0 | NEON_CLS_EOL,         // 0xA: '\n'
    NEON_CLS_DELIM_BRACKET,                 // 0xB: '[', '{'
    NEON_CLS_WS_HI0 | NEON_CLS_DELIM_ANGLE, // 0xC: '\f', '<'
    NEON_CLS_WS_HI0 | NEON_CLS_EOL | NEON_CLS_DELIM_BRACKET, // 0xD: '\r', ']', '}'
    NEON_CLS_DELIM_ANGLE,                   // 0xE: '>'
    NEON_CLS_DELIM_SLASH,                   // 0xF: '/'
];

#[cfg(any(target_arch = "aarch64", test))]
const NEON_HI_LUT: [u8; 16] = [
    NEON_CLS_WS_HI0 | NEON_CLS_EOL, // 0x0_: NUL, \t, \n, \f, \r
    0,                              // 0x1_
    NEON_CLS_WS_SP | NEON_CLS_DELIM_SLASH | NEON_CLS_TRIGGER, // 0x2_: ' ', '%', '(', '/'
    NEON_CLS_DELIM_ANGLE,           // 0x3_: '<', '>'
    0,                              // 0x4_
    NEON_CLS_DELIM_BRACKET,         // 0x5_: '[', ']'
    0,                              // 0x6_
    NEON_CLS_DELIM_BRACKET,         // 0x7_: '{', '}'
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

#[cfg(target_arch = "aarch64")]
mod neon_lex {
    use core::arch::aarch64::*;

    use super::{
        BlockMasks, LexState, NEON_CLS_EOL, NEON_CLS_TRIGGER, NEON_HI_LUT, NEON_LO_LUT,
        NEON_MASK_DELIM, NEON_MASK_SEP, NEON_MASK_WS, resolve_block_sparse, try_match_obj_header,
    };

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    /// Collapse four 16-byte boolean masks (`0xFF` / `0x00`) covering 64 bytes into a single `u64`
    /// using a 3-stage `vpaddq_u8` pairwise tree reduction + single `vgetq_lane_u64` extraction!
    #[inline(always)]
    unsafe fn movemask_64(
        m0: uint8x16_t,
        m1: uint8x16_t,
        m2: uint8x16_t,
        m3: uint8x16_t,
        weights: uint8x16_t,
    ) -> u64 {
        unsafe {
            let b0 = vandq_u8(m0, weights);
            let b1 = vandq_u8(m1, weights);
            let b2 = vandq_u8(m2, weights);
            let b3 = vandq_u8(m3, weights);
            let p0 = vpaddq_u8(b0, b1);
            let p1 = vpaddq_u8(b2, b3);
            let p2 = vpaddq_u8(p0, p1);
            let p3 = vpaddq_u8(p2, p2);
            vgetq_lane_u64(vreinterpretq_u64_u8(p3), 0)
        }
    }

    /// Classified 64-byte NEON bitmask bundle produced by `classify_64b_neon`.
    #[derive(Copy, Clone, Debug)]
    pub(crate) struct NeonBlockClasses {
        pub m_open: u64,
        pub m_close: u64,
        pub m_bs: u64,
        pub m_pct: u64,
        pub m_eol: u64,
        pub m_delim: u64,
        pub m_ws: u64,
        pub m_sep: u64,
        pub has_trigger: bool,
    }

    /// 4-pipe Firestorm NEON 64-byte nibble-LUT classifier (`vld1q_u8_x4` + `vqtbl1q_u8` + `vpaddq_u8`).
    ///
    /// Computes `(m_ws | m_delim)` in a single `u64` extraction when `fast_only` and no `(`/`%`
    /// triggers exist, falling back to full 7-class extraction only on trigger blocks or non-Normal state.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(crate) unsafe fn classify_64b_neon(
        chunk: &[u8; 64],
        in_normal_state: bool,
    ) -> NeonBlockClasses {
        let lo_lut = unsafe { vld1q_u8(NEON_LO_LUT.as_ptr()) };
        let hi_lut = unsafe { vld1q_u8(NEON_HI_LUT.as_ptr()) };
        let weights = unsafe { vld1q_u8(BIT_WEIGHTS.as_ptr()) };
        let mask_0f = vdupq_n_u8(0x0F);
        let mask_sep = vdupq_n_u8(NEON_MASK_SEP);
        let mask_trig = vdupq_n_u8(NEON_CLS_TRIGGER);

        let q = unsafe { vld1q_u8_x4(chunk.as_ptr()) };
        let c0 = vandq_u8(
            vqtbl1q_u8(lo_lut, vandq_u8(q.0, mask_0f)),
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(q.0)),
        );
        let c1 = vandq_u8(
            vqtbl1q_u8(lo_lut, vandq_u8(q.1, mask_0f)),
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(q.1)),
        );
        let c2 = vandq_u8(
            vqtbl1q_u8(lo_lut, vandq_u8(q.2, mask_0f)),
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(q.2)),
        );
        let c3 = vandq_u8(
            vqtbl1q_u8(lo_lut, vandq_u8(q.3, mask_0f)),
            vqtbl1q_u8(hi_lut, vshrq_n_u8::<4>(q.3)),
        );

        let any_cls = vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3));
        let has_trigger = vmaxvq_u8(vandq_u8(any_cls, mask_trig)) != 0;

        if in_normal_state && !has_trigger {
            let m_sep = unsafe {
                movemask_64(
                    vtstq_u8(c0, mask_sep),
                    vtstq_u8(c1, mask_sep),
                    vtstq_u8(c2, mask_sep),
                    vtstq_u8(c3, mask_sep),
                    weights,
                )
            };
            return NeonBlockClasses {
                m_open: 0,
                m_close: 0,
                m_bs: 0,
                m_pct: 0,
                m_eol: 0,
                m_delim: 0,
                m_ws: 0,
                m_sep,
                has_trigger: false,
            };
        }

        let mask_eol = vdupq_n_u8(NEON_CLS_EOL);
        let mask_ws = vdupq_n_u8(NEON_MASK_WS);
        let mask_delim = vdupq_n_u8(NEON_MASK_DELIM);
        let v_open = vdupq_n_u8(b'(');
        let v_close = vdupq_n_u8(b')');
        let v_bs = vdupq_n_u8(b'\\');
        let v_pct = vdupq_n_u8(b'%');

        let m_open = unsafe {
            movemask_64(
                vceqq_u8(q.0, v_open),
                vceqq_u8(q.1, v_open),
                vceqq_u8(q.2, v_open),
                vceqq_u8(q.3, v_open),
                weights,
            )
        };
        let m_close = unsafe {
            movemask_64(
                vceqq_u8(q.0, v_close),
                vceqq_u8(q.1, v_close),
                vceqq_u8(q.2, v_close),
                vceqq_u8(q.3, v_close),
                weights,
            )
        };
        let m_bs = unsafe {
            movemask_64(
                vceqq_u8(q.0, v_bs),
                vceqq_u8(q.1, v_bs),
                vceqq_u8(q.2, v_bs),
                vceqq_u8(q.3, v_bs),
                weights,
            )
        };
        let m_pct = unsafe {
            movemask_64(
                vceqq_u8(q.0, v_pct),
                vceqq_u8(q.1, v_pct),
                vceqq_u8(q.2, v_pct),
                vceqq_u8(q.3, v_pct),
                weights,
            )
        };
        let m_eol = unsafe {
            movemask_64(
                vtstq_u8(c0, mask_eol),
                vtstq_u8(c1, mask_eol),
                vtstq_u8(c2, mask_eol),
                vtstq_u8(c3, mask_eol),
                weights,
            )
        };
        let m_delim = unsafe {
            movemask_64(
                vtstq_u8(c0, mask_delim),
                vtstq_u8(c1, mask_delim),
                vtstq_u8(c2, mask_delim),
                vtstq_u8(c3, mask_delim),
                weights,
            )
        };
        let m_ws = unsafe {
            movemask_64(
                vtstq_u8(c0, mask_ws),
                vtstq_u8(c1, mask_ws),
                vtstq_u8(c2, mask_ws),
                vtstq_u8(c3, mask_ws),
                weights,
            )
        };
        NeonBlockClasses {
            m_open,
            m_close,
            m_bs,
            m_pct,
            m_eol,
            m_delim,
            m_ws,
            m_sep: m_ws | m_delim,
            has_trigger,
        }
    }

    /// Firestorm 4-pipe NEON 64-byte structural indexer:
    /// - Single `vld1q_u8_x4` 64-byte load feeding all 4 NEON pipes concurrently
    /// - Dual `vqtbl1q_u8` nibble LUT classification (`classify_64b_neon`)
    /// - Zero-branch fast path extracting `(m_ws | m_delim)` as a single `u64` via `vpaddq_u8`
    pub(super) fn index_blocks_neon(data: &[u8], out: &mut Vec<BlockMasks>) {
        // SAFETY: NEON is mandatory on all AArch64 targets (including `aarch64-apple-darwin` M1).
        unsafe { index_blocks_neon_inner(data, out) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn index_blocks_neon_inner(data: &[u8], out: &mut Vec<BlockMasks>) {
        let mut state = LexState::Normal;
        let (chunks, tail) = data.as_chunks::<64>();
        for chunk in chunks {
            let cls = unsafe { classify_64b_neon(chunk, state == LexState::Normal) };
            if state == LexState::Normal && !cls.has_trigger {
                out.push(BlockMasks {
                    active: u64::MAX,
                    sep: cls.m_sep,
                });
            } else {
                out.push(resolve_block_sparse(
                    &mut state,
                    cls.m_open,
                    cls.m_close,
                    cls.m_bs,
                    cls.m_pct,
                    cls.m_eol,
                    cls.m_delim,
                    cls.m_ws,
                    u64::MAX,
                ));
            }
        }

        if !tail.is_empty() {
            let mut padded = [0u8; 64];
            padded[..tail.len()].copy_from_slice(tail);
            let valid_mask = (1u64 << tail.len()) - 1;
            let cls = unsafe { classify_64b_neon(&padded, false) };
            if state == LexState::Normal && ((cls.m_open | cls.m_pct) & valid_mask) == 0 {
                out.push(BlockMasks {
                    active: valid_mask,
                    sep: cls.m_sep & valid_mask,
                });
            } else {
                out.push(resolve_block_sparse(
                    &mut state,
                    cls.m_open,
                    cls.m_close,
                    cls.m_bs,
                    cls.m_pct,
                    cls.m_eol,
                    cls.m_delim,
                    cls.m_ws,
                    valid_mask,
                ));
            }
        }
    }

    /// Firestorm 4-pipe NEON linear `<id> <gen> obj` scanner using `vld1q_u8_x4` + `vpaddq_u8`.
    pub(super) fn scan_obj_headers_neon(
        data: &[u8],
        max_entries: usize,
        out: &mut Vec<(u32, u16, u64)>,
    ) {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe { scan_obj_headers_neon_inner(data, max_entries, out) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn scan_obj_headers_neon_inner(
        data: &[u8],
        max_entries: usize,
        out: &mut Vec<(u32, u16, u64)>,
    ) {
        if data.len() < 7 {
            return;
        }
        let weights = unsafe { vld1q_u8(BIT_WEIGHTS.as_ptr()) };
        let v_o = vdupq_n_u8(b'o');
        let (chunks, _) = data.as_chunks::<64>();
        let mut base = 0usize;

        for chunk in chunks {
            let q = unsafe { vld1q_u8_x4(chunk.as_ptr()) };
            let m0 = vceqq_u8(q.0, v_o);
            let m1 = vceqq_u8(q.1, v_o);
            let m2 = vceqq_u8(q.2, v_o);
            let m3 = vceqq_u8(q.3, v_o);
            let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
            if vmaxvq_u8(any) != 0 {
                let mut mask_o = unsafe { movemask_64(m0, m1, m2, m3, weights) };
                while mask_o != 0 {
                    let bit = mask_o.trailing_zeros() as usize;
                    mask_o &= mask_o - 1;
                    let pos = base + bit;
                    if pos + 3 <= data.len()
                        && data[pos + 1] == b'b'
                        && data[pos + 2] == b'j'
                        && let Some(found) = try_match_obj_header(data, pos)
                    {
                        out.push(found);
                        if out.len() >= max_entries {
                            return;
                        }
                    }
                }
            }
            base += 64;
        }

        for pos in base..data.len().saturating_sub(2) {
            if data[pos] == b'o'
                && data[pos + 1] == b'b'
                && data[pos + 2] == b'j'
                && let Some(found) = try_match_obj_header(data, pos)
            {
                out.push(found);
                if out.len() >= max_entries {
                    return;
                }
            }
        }
    }
}

impl StructuralIndex {
    /// Index the entire byte buffer in 64-byte SIMD blocks (Firestorm 4-pipe NEON nibble LUTs on
    /// `aarch64`, portable `fearless_simd` elsewhere).
    pub fn build(data: &[u8]) -> Self {
        let num_blocks = data.len().div_ceil(64);
        let mut blocks = Vec::with_capacity(num_blocks);
        Self::build_into(data, &mut blocks);
        Self {
            blocks,
            byte_len: data.len(),
        }
    }

    /// Zero-allocation variant writing structural masks directly into a pre-sized `Vec<BlockMasks>`.
    #[profiling::function]
    pub fn build_into(data: &[u8], blocks: &mut Vec<BlockMasks>) {
        blocks.clear();
        #[cfg(target_arch = "aarch64")]
        neon_lex::index_blocks_neon(data, blocks);
        #[cfg(not(target_arch = "aarch64"))]
        {
            let level = Level::new();
            dispatch!(level, simd => index_blocks_simd(simd, data, blocks));
        }
    }

    /// True if byte `pos` lies outside literal strings and comments.
    #[inline]
    pub fn is_active(&self, pos: usize) -> bool {
        let blk = pos >> 6;
        let bit = pos & 63;
        self.blocks
            .get(blk)
            .is_some_and(|b| ((b.active >> bit) & 1) != 0)
    }

    /// True if byte `pos` is an active PDF whitespace or delimiter separator.
    #[inline]
    pub fn is_sep(&self, pos: usize) -> bool {
        let blk = pos >> 6;
        let bit = pos & 63;
        self.blocks
            .get(blk)
            .is_some_and(|b| (((b.active & b.sep) >> bit) & 1) != 0)
    }
}

/// Compute 64-bit classification masks for a 64-byte block using portable `fearless_simd`.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn classify_block_64<S: Simd>(v: u8x64<S>) -> (u64, u64, u64, u64, u64, u64, u64) {
    let m_open = v.simd_eq(b'(').to_bitmask();
    let m_close = v.simd_eq(b')').to_bitmask();
    let m_bs = v.simd_eq(b'\\').to_bitmask();
    let m_pct = v.simd_eq(b'%').to_bitmask();

    let eq_cr = v.simd_eq(b'\r');
    let eq_lf = v.simd_eq(b'\n');
    let m_eol = (eq_cr | eq_lf).to_bitmask();

    // PDF whitespace: 0x00, 0x09 (\t), 0x0A (\n), 0x0C (\x0c), 0x0D (\r), 0x20 (' ')
    let m_ws =
        (v.simd_eq(b' ') | eq_lf | eq_cr | v.simd_eq(b'\t') | v.simd_eq(0x0C) | v.simd_eq(0x00))
            .to_bitmask();

    // PDF delimiters (excluding '(' ')' '%' handled separately): '/', '<', '>', '[', ']', '{', '}'
    let m_delim = (v.simd_eq(b'/')
        | v.simd_eq(b'<')
        | v.simd_eq(b'>')
        | v.simd_eq(b'[')
        | v.simd_eq(b']')
        | v.simd_eq(b'{')
        | v.simd_eq(b'}'))
    .to_bitmask();

    (m_open, m_close, m_bs, m_pct, m_eol, m_delim, m_ws)
}

/// Sparse bit-walk fallback executed ONLY when inside a string/comment or when `(` or `%` appears in the block.
/// Properly tracks PDF balanced nested parentheses `(foo (bar) baz)`, consecutive backslash escapes, and `%...\n` comments.
#[inline]
#[allow(clippy::too_many_arguments)]
fn resolve_block_sparse(
    state: &mut LexState,
    m_open: u64,
    m_close: u64,
    m_bs: u64,
    m_pct: u64,
    m_eol: u64,
    m_delim: u64,
    m_ws: u64,
    valid_mask: u64,
) -> BlockMasks {
    let mut active: u64 = 0;
    let mut sep_extra: u64 = 0;
    let mut pos: u32 = 0;

    // Only bytes that can alter state are interesting.
    let mut interesting = (m_open | m_close | m_bs | m_pct | m_eol) & valid_mask;

    while pos < 64 {
        let rem_mask = u64::MAX.wrapping_shl(pos) & valid_mask;
        if rem_mask == 0 {
            break;
        }
        match *state {
            LexState::Normal => {
                // Only '(' and '%' can leave Normal state.
                let triggers = (m_open | m_pct) & rem_mask;
                if triggers == 0 {
                    active |= rem_mask;
                    break;
                }
                let next = triggers.trailing_zeros();
                // Bytes [pos .. next) are Normal (active).
                let span = ((1u64 << next) - 1) & rem_mask;
                active |= span;
                let bit = 1u64 << next;
                if (m_open & bit) != 0 {
                    // The opening '(' itself is a token delimiter in active space!
                    active |= bit;
                    sep_extra |= bit;
                    *state = LexState::InString {
                        depth: 1,
                        escaped: false,
                    };
                } else {
                    // '%' starts a comment; comment bytes are inactive, '%' ends any preceding token.
                    sep_extra |= bit;
                    *state = LexState::InComment;
                }
                pos = next + 1;
            }
            LexState::InComment => {
                // Skip straight to the next '\r' or '\n'.
                let eols = m_eol & rem_mask;
                if eols == 0 {
                    break;
                }
                let next = eols.trailing_zeros();
                // EOL ends the comment and acts as whitespace boundary.
                let bit = 1u64 << next;
                active |= bit;
                *state = LexState::Normal;
                pos = next + 1;
            }
            LexState::InString {
                mut depth,
                mut escaped,
            } => {
                // Walk only special bits (`(`, `)`, `\`) inside the literal string.
                let str_events = (m_open | m_close | m_bs) & rem_mask;
                if escaped {
                    // The byte at `pos` is unconditionally escaped (even if it's `(`, `)`, or `\`).
                    escaped = false;
                    pos += 1;
                    *state = LexState::InString { depth, escaped };
                    continue;
                }
                if str_events == 0 {
                    break;
                }
                let next = str_events.trailing_zeros();
                let bit = 1u64 << next;
                if (m_bs & bit) != 0 {
                    escaped = true;
                    pos = next + 1;
                    *state = LexState::InString { depth, escaped };
                } else if (m_open & bit) != 0 {
                    depth = depth.saturating_add(1);
                    pos = next + 1;
                    *state = LexState::InString { depth, escaped };
                } else {
                    // Unescaped ')'
                    depth -= 1;
                    if depth == 0 {
                        // Closing ')' terminates literal string and acts as token boundary.
                        active |= bit;
                        sep_extra |= bit;
                        *state = LexState::Normal;
                    } else {
                        *state = LexState::InString { depth, escaped };
                    }
                    pos = next + 1;
                }
            }
        }
        interesting &= u64::MAX.wrapping_shl(pos.min(63));
        let _ = interesting;
    }

    BlockMasks {
        active: active & valid_mask,
        sep: (m_ws | m_delim | sep_extra) & valid_mask,
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[simd]
fn index_blocks_simd<S: Simd>(simd: S, data: &[u8], out: &mut Vec<BlockMasks>) {
    let mut state = LexState::Normal;
    let (chunks, tail) = data.as_chunks::<64>();

    for chunk in chunks {
        let v = u8x64::from_slice(simd, chunk);
        let (m_open, m_close, m_bs, m_pct, m_eol, m_delim, m_ws) = classify_block_64(v);

        // ZERO-BRANCH FAST PATH: Normal state with no '(' or '%' in this 64-byte block.
        if state == LexState::Normal && (m_open | m_pct) == 0 {
            out.push(BlockMasks {
                active: u64::MAX,
                sep: m_ws | m_delim,
            });
        } else {
            out.push(resolve_block_sparse(
                &mut state,
                m_open,
                m_close,
                m_bs,
                m_pct,
                m_eol,
                m_delim,
                m_ws,
                u64::MAX,
            ));
        }
    }

    if !tail.is_empty() {
        let mut padded = [0u8; 64];
        padded[..tail.len()].copy_from_slice(tail);
        let valid_mask = (1u64 << tail.len()) - 1;
        let v = u8x64::from_slice(simd, &padded);
        let (m_open, m_close, m_bs, m_pct, m_eol, m_delim, m_ws) = classify_block_64(v);
        if state == LexState::Normal && ((m_open | m_pct) & valid_mask) == 0 {
            out.push(BlockMasks {
                active: valid_mask,
                sep: (m_ws | m_delim) & valid_mask,
            });
        } else {
            out.push(resolve_block_sparse(
                &mut state, m_open, m_close, m_bs, m_pct, m_eol, m_delim, m_ws, valid_mask,
            ));
        }
    }
}

/// Fast-path SIMD linear scanner locating indirect object headers (`<id> <gen> obj`)
/// across an entire PDF buffer at multi-GB/s for damaged, linearized, or cyclic-`/Prev` files.
///
/// Returns `(obj_id, generation, byte_offset_of_header)`.
pub fn scan_obj_headers_simd(data: &[u8], max_entries: usize) -> Vec<(u32, u16, u64)> {
    let mut results = Vec::new();
    #[cfg(target_arch = "aarch64")]
    neon_lex::scan_obj_headers_neon(data, max_entries, &mut results);
    #[cfg(not(target_arch = "aarch64"))]
    {
        let level = Level::new();
        dispatch!(level, simd => scan_obj_headers_inner(simd, data, max_entries, &mut results));
    }
    results
}

#[inline]
pub const fn is_pdf_ws(b: u8) -> bool {
    matches!(b, 0x00 | b'\t' | b'\n' | 0x0C | b'\r' | b' ')
}

#[inline]
pub const fn is_pdf_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

#[inline]
pub const fn is_pdf_sep(b: u8) -> bool {
    is_pdf_ws(b) || is_pdf_delim(b)
}

#[cfg(not(target_arch = "aarch64"))]
#[simd]
fn scan_obj_headers_inner<S: Simd>(
    simd: S,
    data: &[u8],
    max_entries: usize,
    out: &mut Vec<(u32, u16, u64)>,
) {
    if data.len() < 7 {
        return;
    }
    let (chunks, _) = data.as_chunks::<64>();
    let mut base = 0usize;

    // Scan 64 bytes at a time for 'o' followed by 'b' and 'j'.
    for chunk in chunks {
        let v = u8x64::from_slice(simd, chunk);
        let mut mask_o = v.simd_eq(b'o').to_bitmask();
        while mask_o != 0 {
            let bit = mask_o.trailing_zeros() as usize;
            mask_o &= mask_o - 1;
            let pos = base + bit;
            if pos + 3 <= data.len()
                && data[pos + 1] == b'b'
                && data[pos + 2] == b'j'
                && let Some(found) = try_match_obj_header(data, pos)
            {
                out.push(found);
                if out.len() >= max_entries {
                    return;
                }
            }
        }
        base += 64;
    }

    // Scalar tail.
    for pos in base..data.len().saturating_sub(2) {
        if data[pos] == b'o'
            && data[pos + 1] == b'b'
            && data[pos + 2] == b'j'
            && let Some(found) = try_match_obj_header(data, pos)
        {
            out.push(found);
            if out.len() >= max_entries {
                return;
            }
        }
    }
}

/// Given `data[pos..pos+3] == b"obj"`, verify it is immediately preceded by `<id> <gen> `
/// at a token boundary and followed by a PDF separator (or EOF).
#[inline]
fn try_match_obj_header(data: &[u8], pos: usize) -> Option<(u32, u16, u64)> {
    // Must be followed by whitespace/delimiter or EOF.
    if pos + 3 < data.len() && !is_pdf_sep(data[pos + 3]) {
        return None;
    }
    // Must be preceded by at least one whitespace byte.
    if pos == 0 || !is_pdf_ws(data[pos - 1]) {
        return None;
    }
    let mut i = pos - 1;
    while i > 0 && is_pdf_ws(data[i]) {
        i -= 1;
    }
    // Parse generation backwards.
    let gen_end = i + 1;
    if !data[i].is_ascii_digit() {
        return None;
    }
    while i > 0 && data[i].is_ascii_digit() {
        i -= 1;
    }
    let gen_start = if data[i].is_ascii_digit() { i } else { i + 1 };
    if gen_start == 0 || !is_pdf_ws(data[gen_start - 1]) {
        return None;
    }
    let generation = parse_u16_ascii(&data[gen_start..gen_end])?;

    // Skip whitespace between id and gen.
    i = gen_start - 1;
    while i > 0 && is_pdf_ws(data[i]) {
        i -= 1;
    }
    let id_end = i + 1;
    if !data[i].is_ascii_digit() {
        return None;
    }
    while i > 0 && data[i].is_ascii_digit() {
        i -= 1;
    }
    let id_start = if data[i].is_ascii_digit() { i } else { i + 1 };
    // Must be preceded by start-of-file or whitespace/delimiter (e.g. newline after endobj).
    if id_start > 0 && !is_pdf_sep(data[id_start - 1]) {
        return None;
    }
    let obj_id = parse_u32_ascii(&data[id_start..id_end])?;
    if obj_id == 0 {
        return None;
    }
    Some((obj_id, generation, id_start as u64))
}

#[inline]
fn parse_u32_ascii(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || bytes.len() > 10 {
        return None;
    }
    let mut val: u64 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (b - b'0') as u64;
    }
    u32::try_from(val).ok()
}

#[inline]
fn parse_u16_ascii(bytes: &[u8]) -> Option<u16> {
    if bytes.is_empty() || bytes.len() > 5 {
        return None;
    }
    let mut val: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (b - b'0') as u32;
    }
    u16::try_from(val).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_parens_and_escapes_are_masked() {
        let src = b"/Key (foo (bar \\) \\\\ (baz)) end) /Next % comment (with paren\n/After";
        let idx = StructuralIndex::build(src);
        let key_pos = 0;
        let open_pos = src.iter().position(|&b| b == b'(').unwrap();
        let next_pos = src.windows(5).position(|w| w == b"/Next").unwrap();
        let pct_pos = src.iter().position(|&b| b == b'%').unwrap();
        let after_pos = src.windows(6).position(|w| w == b"/After").unwrap();

        assert!(idx.is_active(key_pos));
        assert!(idx.is_active(open_pos));
        // Inside literal string should be inactive
        assert!(!idx.is_active(open_pos + 1));
        assert!(!idx.is_active(open_pos + 10));
        // Closing ')' of outer string is active
        assert!(idx.is_active(next_pos - 2));
        assert!(idx.is_active(next_pos));
        // Inside comment is inactive
        assert!(!idx.is_active(pct_pos));
        assert!(!idx.is_active(pct_pos + 5));
        // After newline comment ends -> active again
        assert!(idx.is_active(after_pos));
    }

    #[test]
    fn fast_path_matches_normal_blocks() {
        let mut buf = Vec::new();
        for _ in 0..16 {
            buf.extend_from_slice(
                b"142.85 -0.5 m 720 400 l S 10 20 30 40 re f                      ",
            );
        }
        assert_eq!(buf.len(), 1024);
        let idx = StructuralIndex::build(&buf);
        assert_eq!(idx.blocks.len(), 16);
        for blk in &idx.blocks {
            assert_eq!(blk.active, u64::MAX);
        }
        assert!(idx.is_sep(6)); // space after 142.85
        assert!(!idx.is_sep(0)); // '1'
    }

    #[test]
    fn simd_obj_header_scanner_finds_headers() {
        let src = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n42 3 obj\n[1 2 3]\nendobj\n";
        let found = scan_obj_headers_simd(src, 1024);
        assert_eq!(found, vec![(1, 0, 9), (42, 3, 45)]);
    }

    #[test]
    fn neon_nibble_luts_match_exact_pdf_character_classes_for_all_256_bytes() {
        for b in 0u8..=255u8 {
            let cls = NEON_LO_LUT[(b & 0x0F) as usize] & NEON_HI_LUT[(b >> 4) as usize];
            let got_ws = (cls & NEON_MASK_WS) != 0;
            let got_eol = (cls & NEON_CLS_EOL) != 0;
            let got_delim = (cls & NEON_MASK_DELIM) != 0;
            let got_trig = (cls & NEON_CLS_TRIGGER) != 0;
            let got_sep = (cls & NEON_MASK_SEP) != 0;

            let exp_ws = is_pdf_ws(b);
            let exp_eol = matches!(b, b'\r' | b'\n');
            let exp_delim = matches!(b, b'/' | b'<' | b'>' | b'[' | b']' | b'{' | b'}');
            let exp_trig = matches!(b, b'(' | b'%');

            assert_eq!(got_ws, exp_ws, "WS mismatch at byte 0x{b:02X}");
            assert_eq!(got_eol, exp_eol, "EOL mismatch at byte 0x{b:02X}");
            assert_eq!(got_delim, exp_delim, "DELIM mismatch at byte 0x{b:02X}");
            assert_eq!(got_trig, exp_trig, "TRIGGER mismatch at byte 0x{b:02X}");
            assert_eq!(
                got_sep,
                exp_ws || exp_delim,
                "SEP mismatch at byte 0x{b:02X}"
            );
        }
    }
}
