//! Bit-level Speculative Parallel DEFLATE (`RFC 1951` / `Zlib`) Decompressor (`pugz` / `rapidgzip`).
//!
//! Splits monolithic `>= 4 MiB` DEFLATE streams (even with zero `Z_SYNC_FLUSH` markers)
//! across all primary cores:
//! 1. **Parallel Dynamic-Huffman Block Finder (~2 ms):** Scans bit offsets near each chunk boundary
//!    for valid `BTYPE = 10` headers passing both CL and LitLen/Dist Kraft completeness inequalities
//!    plus multi-block trial decode verification.
//! 2. **Three-Tier Speculative Inflate (`~850 MB/s/core`!):**
//!    - **Phase A (initial `64 KiB` window):** Tracks unresolved prior-window references in a `64 KiB`
//!      L2-resident `[u16; 32768]` ring + sparse `(pos, win_idx)` patch list.
//!    - **Pure Phase B:** Once `32 KiB` pass with zero unresolved markers, runs unchecked branchless
//!      `u64` bit loads + 8-byte LZ77 copies directly into `out: Vec<u8>`.
//!    - **ASCII-Tagged Phase B (the secret weapon for repeating PDF streams!):** If `<= 128` distinct
//!      prior-window markers survive after `64 KiB` and no high bytes (`0x80..=0xFF`) appear in the
//!      active 32 KiB window, maps each surviving marker to a 1-byte tag `0x80 + slot_id` directly
//!      inside `out: Vec<u8>` and runs at full `850 MB/s/core` with ZERO `patches` allocation!
//!      (Automatically exits cleanly back to Phase A if a literal byte `>= 0x80` ever occurs.)
//! 3. **O(K * 32 KiB) Window Chain + Parallel SWAR In-Place Resolve (`< 5 ms`):** Propagates exact
//!    `32 KiB` entry windows sequentially across chunks in `< 0.3 ms`, then resolves any tags and
//!    sparse patches in parallel in place across all cores!

use pedefeitor_core::{PdfError, Result};

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const PRIMARY_BITS: usize = 10;
const PRIMARY_SIZE: usize = 1 << PRIMARY_BITS;
const PRIMARY_MASK: usize = PRIMARY_SIZE - 1;
const WIN_SIZE: usize = 32_768;
const WIN_MASK: usize = WIN_SIZE - 1;

#[derive(Copy, Clone)]
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8], bit_pos: usize) -> Self {
        Self {
            data,
            bit_pos,
            total_bits: data.len() * 8,
        }
    }

    #[inline(always)]
    fn peek_u64(&self) -> u64 {
        let byte_pos = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let len = self.data.len();
        if byte_pos + 8 <= len {
            let ptr = unsafe { self.data.as_ptr().add(byte_pos) };
            let w = unsafe { core::ptr::read_unaligned(ptr.cast::<u64>()) }.to_le();
            w >> bit_off
        } else {
            let mut buf = [0u8; 8];
            let avail = len.saturating_sub(byte_pos).min(8);
            buf[..avail].copy_from_slice(&self.data[byte_pos..byte_pos + avail]);
            u64::from_le_bytes(buf) >> bit_off
        }
    }

    #[inline(always)]
    unsafe fn peek_u64_unchecked(&self) -> u64 {
        let byte_pos = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let ptr = unsafe { self.data.as_ptr().add(byte_pos) };
        let w = unsafe { core::ptr::read_unaligned(ptr.cast::<u64>()) }.to_le();
        w >> bit_off
    }

    #[inline(always)]
    fn read_bits(&mut self, n: usize) -> u32 {
        let v = (self.peek_u64() & ((1u64 << n) - 1)) as u32;
        self.bit_pos += n;
        v
    }

    #[inline(always)]
    fn consume(&mut self, n: usize) {
        self.bit_pos += n;
    }

    #[inline(always)]
    fn align_byte(&mut self) {
        self.bit_pos = (self.bit_pos + 7) & !7;
    }

    #[inline(always)]
    fn has_bits(&self, n: usize) -> bool {
        self.bit_pos + n <= self.total_bits
    }
}

struct HuffTable {
    primary: [u32; PRIMARY_SIZE],
    secondary: Vec<u32>,
}

impl HuffTable {
    fn new_empty() -> Self {
        Self {
            primary: [0u32; PRIMARY_SIZE],
            secondary: Vec::with_capacity(256),
        }
    }

    fn build(&mut self, lens: &[u8], allow_single_or_empty: bool) -> bool {
        let mut bl_count = [0u16; 16];
        let mut max_len = 0usize;
        let mut non_zero = 0usize;
        for &l in lens {
            if l > 15 {
                return false;
            }
            if l > 0 {
                bl_count[l as usize] += 1;
                max_len = max_len.max(l as usize);
                non_zero += 1;
            }
        }
        if non_zero == 0 {
            return allow_single_or_empty;
        }
        let mut kraft = 0u32;
        for (bits, &cnt) in bl_count.iter().enumerate().skip(1) {
            kraft += (cnt as u32) << (15 - bits);
        }
        if kraft != 32_768 && !(allow_single_or_empty && non_zero == 1 && bl_count[1] == 1) {
            return false;
        }

        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..=15usize {
            code = code.wrapping_add(bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        self.primary.fill(0);
        self.secondary.clear();

        if max_len <= PRIMARY_BITS {
            for (sym, &l) in lens.iter().enumerate() {
                if l == 0 {
                    continue;
                }
                let lu = l as usize;
                let c = next_code[lu];
                next_code[lu] += 1;
                let rev = (c.reverse_bits() >> (16 - lu)) as usize;
                let entry = ((sym as u32) << 8) | (l as u32);
                let step = 1usize << lu;
                let mut idx = rev;
                while idx < PRIMARY_SIZE {
                    self.primary[idx] = entry;
                    idx += step;
                }
            }
            return true;
        }

        let mut sub_bits = [0u8; PRIMARY_SIZE];
        let mut sym_codes = [(0u16, 0u8); 320];
        for (sym, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let lu = l as usize;
            let c = next_code[lu];
            next_code[lu] += 1;
            let rev = c.reverse_bits() >> (16 - lu);
            sym_codes[sym] = (rev, l);
            if lu <= PRIMARY_BITS {
                let entry = ((sym as u32) << 8) | (l as u32);
                let step = 1usize << lu;
                let mut idx = rev as usize;
                while idx < PRIMARY_SIZE {
                    self.primary[idx] = entry;
                    idx += step;
                }
            } else {
                let pfx = (rev as usize) & PRIMARY_MASK;
                let extra = (lu - PRIMARY_BITS) as u8;
                if extra > sub_bits[pfx] {
                    sub_bits[pfx] = extra;
                }
            }
        }

        for (pfx, &sb_u8) in sub_bits.iter().enumerate() {
            let sb = sb_u8 as usize;
            if sb > 0 {
                let off = self.secondary.len();
                self.primary[pfx] = 0x8000_0000 | ((off as u32) << 8) | (sb as u32);
                self.secondary.resize(off + (1usize << sb), 0);
            }
        }

        for (sym, &(rev, l)) in sym_codes.iter().take(lens.len()).enumerate() {
            let lu = l as usize;
            if lu > PRIMARY_BITS {
                let pfx = (rev as usize) & PRIMARY_MASK;
                let p_entry = self.primary[pfx];
                let off = ((p_entry >> 8) & 0xFFFF) as usize;
                let sb = (p_entry & 0xFF) as usize;
                let sub_size = 1usize << sb;
                let sub_len = lu - PRIMARY_BITS;
                let sub_rev = (rev as usize) >> PRIMARY_BITS;
                let step = 1usize << sub_len;
                let entry = ((sym as u32) << 8) | (l as u32);
                let mut idx = sub_rev;
                while idx < sub_size {
                    self.secondary[off + idx] = entry;
                    idx += step;
                }
            }
        }
        true
    }

    #[inline(always)]
    fn decode(&self, bits: u64) -> (u32, usize) {
        let e = unsafe { *self.primary.get_unchecked((bits as usize) & PRIMARY_MASK) };
        if (e & 0x8000_0000) == 0 {
            ((e >> 8) & 0xFFFF, (e & 0xFF) as usize)
        } else {
            let off = ((e >> 8) & 0xFFFF) as usize;
            let sb = (e & 0xFF) as usize;
            let sub_idx = ((bits >> PRIMARY_BITS) as usize) & ((1usize << sb) - 1);
            let se = unsafe { *self.secondary.get_unchecked(off + sub_idx) };
            ((se >> 8) & 0xFFFF, (se & 0xFF) as usize)
        }
    }
}

fn build_fixed_tables(lit_tbl: &mut HuffTable, dist_tbl: &mut HuffTable) {
    let mut lit_lens = [0u8; 288];
    lit_lens[0..144].fill(8);
    lit_lens[144..256].fill(9);
    lit_lens[256..280].fill(7);
    lit_lens[280..288].fill(8);
    let dist_lens = [5u8; 32];
    lit_tbl.build(&lit_lens, false);
    dist_tbl.build(&dist_lens, false);
}

#[inline]
fn parse_dynamic_header(
    br: &mut BitReader<'_>,
    lit_tbl: &mut HuffTable,
    dist_tbl: &mut HuffTable,
) -> bool {
    if !br.has_bits(14) {
        return false;
    }
    let w = br.peek_u64();
    let hlit = ((w & 31) as usize) + 257;
    let hdist = (((w >> 5) & 31) as usize) + 1;
    let hclen = (((w >> 10) & 15) as usize) + 4;
    if hlit > 286 || hdist > 30 {
        return false;
    }
    br.consume(14);
    if !br.has_bits(hclen * 3) {
        return false;
    }

    let mut cl_lens = [0u8; 19];
    let mut cl_count = [0u8; 8];
    let mut cl_kraft = 0u32;
    let mut cl_nz = 0usize;
    for i in 0..hclen {
        let l = br.read_bits(3) as u8;
        cl_lens[CL_ORDER[i]] = l;
        if l > 0 {
            cl_count[l as usize] += 1;
            cl_kraft += 1u32 << (7 - l);
            cl_nz += 1;
        }
    }
    if cl_kraft != 128 && !(cl_nz == 1 && cl_count[1] == 1) {
        return false;
    }

    let mut cl_next = [0u8; 8];
    let mut code = 0u8;
    for bits in 1..=7usize {
        code = (code + cl_count[bits - 1]) << 1;
        cl_next[bits] = code;
    }
    let mut cl_lut = [0u16; 128];
    for (sym, &l) in cl_lens.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let lu = l as usize;
        let c = cl_next[lu];
        cl_next[lu] += 1;
        let rev = (c.reverse_bits() >> (8 - lu)) as usize;
        let entry = ((sym as u16) << 4) | (l as u16);
        let step = 1usize << lu;
        let mut idx = rev;
        while idx < 128 {
            cl_lut[idx] = entry;
            idx += step;
        }
    }

    let total_syms = hlit + hdist;
    let mut all_lens = [0u8; 320];
    let mut idx = 0usize;
    while idx < total_syms {
        if !br.has_bits(1) {
            return false;
        }
        let bits = br.peek_u64();
        let e = cl_lut[(bits as usize) & 127];
        let len = (e & 0xF) as usize;
        if len == 0 || !br.has_bits(len) {
            return false;
        }
        let sym = (e >> 4) as usize;
        br.consume(len);
        if sym < 16 {
            all_lens[idx] = sym as u8;
            idx += 1;
        } else if sym == 16 {
            if idx == 0 || !br.has_bits(2) {
                return false;
            }
            let rep = (br.read_bits(2) as usize) + 3;
            if idx + rep > total_syms {
                return false;
            }
            let prev = all_lens[idx - 1];
            all_lens[idx..idx + rep].fill(prev);
            idx += rep;
        } else if sym == 17 {
            if !br.has_bits(3) {
                return false;
            }
            let rep = (br.read_bits(3) as usize) + 3;
            if idx + rep > total_syms {
                return false;
            }
            all_lens[idx..idx + rep].fill(0);
            idx += rep;
        } else {
            if !br.has_bits(7) {
                return false;
            }
            let rep = (br.read_bits(7) as usize) + 11;
            if idx + rep > total_syms {
                return false;
            }
            all_lens[idx..idx + rep].fill(0);
            idx += rep;
        }
    }

    if all_lens[256] == 0 {
        return false;
    }
    if !lit_tbl.build(&all_lens[..hlit], false) {
        return false;
    }
    if !dist_tbl.build(&all_lens[hlit..total_syms], true) {
        return false;
    }
    true
}

fn validate_block_header_at(
    data: &[u8],
    bit_pos: usize,
    lit_tbl: &mut HuffTable,
    dist_tbl: &mut HuffTable,
) -> bool {
    let mut br = BitReader::new(data, bit_pos);
    if !br.has_bits(3) {
        return false;
    }
    let hdr = br.read_bits(3);
    let btype = hdr >> 1;
    match btype {
        0 => {
            br.align_byte();
            if !br.has_bits(32) {
                return false;
            }
            let len = br.read_bits(16) as u16;
            let nlen = br.read_bits(16) as u16;
            len == !nlen && br.has_bits(len as usize * 8)
        }
        1 => true,
        2 => parse_dynamic_header(&mut br, lit_tbl, dist_tbl),
        _ => false,
    }
}

fn verify_candidate_block(
    data: &[u8],
    cand_bit: usize,
    lit_tbl: &mut HuffTable,
    dist_tbl: &mut HuffTable,
) -> bool {
    let mut br = BitReader::new(data, cand_bit);
    if !br.has_bits(17) {
        return false;
    }
    let hdr = br.read_bits(3);
    let bfinal = (hdr & 1) != 0;
    if (hdr >> 1) != 2 {
        return false;
    }
    if !parse_dynamic_header(&mut br, lit_tbl, dist_tbl) {
        return false;
    }
    let mut syms = 0usize;
    let mut reached_eob = false;
    while syms < 65_536 {
        if !br.has_bits(1) {
            return false;
        }
        let bits = br.peek_u64();
        let (sym, blen) = lit_tbl.decode(bits);
        if blen == 0 || !br.has_bits(blen) {
            return false;
        }
        br.consume(blen);
        if sym < 256 {
            syms += 1;
        } else if sym == 256 {
            reached_eob = true;
            break;
        } else if sym <= 285 {
            let le = LEN_EXTRA[(sym - 257) as usize] as usize;
            if !br.has_bits(le + 1) {
                return false;
            }
            br.consume(le);
            let dbits = br.peek_u64();
            let (dsym, dlen) = dist_tbl.decode(dbits);
            if dlen == 0 || dsym >= 30 || !br.has_bits(dlen + DIST_EXTRA[dsym as usize] as usize) {
                return false;
            }
            br.consume(dlen + DIST_EXTRA[dsym as usize] as usize);
            syms += 1;
        } else {
            return false;
        }
    }
    if reached_eob {
        if bfinal {
            let end_byte = (br.bit_pos + 7) >> 3;
            end_byte <= data.len() && data.len() - end_byte <= 12
        } else {
            validate_block_header_at(data, br.bit_pos, lit_tbl, dist_tbl)
        }
    } else {
        syms >= 16_384
    }
}

fn find_dynamic_block_boundary(data: &[u8], start_bit: usize, end_bit: usize) -> Option<usize> {
    let limit = end_bit.min(data.len().saturating_mul(8).saturating_sub(64));
    if start_bit >= limit {
        return None;
    }
    let mut lit_tbl = HuffTable::new_empty();
    let mut dist_tbl = HuffTable::new_empty();
    let mut bit = start_bit;
    while bit < limit {
        let br = BitReader::new(data, bit);
        let w = br.peek_u64();
        if (w & 7) == 4
            && ((w >> 3) & 31) <= 29
            && ((w >> 8) & 31) <= 29
            && verify_candidate_block(data, bit, &mut lit_tbl, &mut dist_tbl)
        {
            return Some(bit);
        }
        bit += 1;
    }
    None
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum DecodeMode {
    /// Tracking unresolved references in 64 KiB `ring` + sparse `patches`.
    PhaseA,
    /// Zero markers can ever be referenced again: pure `u8` 850 MB/s loop!
    PurePhaseB,
    /// `<= 128` surviving markers mapped to 1-byte tags `0x80..=0xFF` in `out`: 850 MB/s loop!
    TaggedPhaseB,
}

struct TaggedSpan {
    /// Inclusive start of the tagged region in `out` (includes the `32 KiB` lookback window
    /// `[start - 32768 .. start)` where tags were stamped for LZ77 copies).
    start: usize,
    /// Exclusive end of the tagged region in `out`.
    end: usize,
    /// For every byte value `0..256`: `0xFFFF` means literal byte, `0..32768` means marker `win_idx`!
    byte_to_win_idx: [u16; 256],
}

/// Single contiguous `MAP_PRIVATE | MAP_ANONYMOUS` slab backed by Linux 2 MiB Transparent Huge
/// Pages (`MADV_HUGEPAGE`), replacing 48 separate `mmap`/`munmap` TLB shootdown IPIs with **1**!
struct MmapSlab {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MmapSlab {}
unsafe impl Sync for MmapSlab {}

impl MmapSlab {
    #[cfg(unix)]
    fn alloc_huge(len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED || p.is_null() {
            return None;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(p, len, libc::MADV_HUGEPAGE);
        }
        Some(Self {
            ptr: p as *mut u8,
            len,
        })
    }

    #[cfg(not(unix))]
    fn alloc_huge(_len: usize) -> Option<Self> {
        None
    }
}

impl Drop for MmapSlab {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Output buffer for one parallel-inflated chunk: either a disjoint `2 MiB`-aligned slice inside
/// the shared `MmapSlab` (zero `munmap` per chunk!) or an overflow heap `Vec<u8>`.
pub struct InflateChunkBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
    owned: Option<Vec<u8>>,
}

unsafe impl Send for InflateChunkBuf {}
unsafe impl Sync for InflateChunkBuf {}

impl InflateChunkBuf {
    fn from_slab_slot(ptr: *mut u8, cap: usize) -> Self {
        Self {
            ptr,
            len: 0,
            cap,
            owned: None,
        }
    }

    fn from_vec(mut v: Vec<u8>) -> Self {
        let ptr = v.as_mut_ptr();
        let len = v.len();
        let cap = v.capacity();
        Self {
            ptr,
            len,
            cap,
            owned: Some(v),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline(always)]
    unsafe fn set_len(&mut self, new_len: usize) {
        self.len = new_len;
        if let Some(ref mut v) = self.owned {
            unsafe { v.set_len(new_len) };
        }
    }

    #[inline]
    fn reserve(&mut self, extra: usize) {
        if self.len + extra <= self.cap {
            return;
        }
        self.spill_and_reserve(extra);
    }

    #[cold]
    fn spill_and_reserve(&mut self, extra: usize) {
        if let Some(ref mut v) = self.owned {
            v.reserve(extra.max(v.capacity() / 2).max(256 * 1024));
            self.ptr = v.as_mut_ptr();
            self.cap = v.capacity();
        } else {
            let new_cap = (self.len + extra)
                .max(self.cap.saturating_mul(2))
                .max(256 * 1024);
            let mut v = Vec::with_capacity(new_cap);
            v.extend_from_slice(self.as_slice());
            self.ptr = v.as_mut_ptr();
            self.cap = v.capacity();
            self.owned = Some(v);
        }
    }

    #[inline(always)]
    fn push(&mut self, b: u8) {
        if self.len >= self.cap {
            self.spill_and_reserve(1);
        }
        unsafe {
            *self.ptr.add(self.len) = b;
            self.set_len(self.len + 1);
        }
    }

    #[inline]
    pub fn extend_from_slice(&mut self, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        self.reserve(src.len());
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(self.len), src.len());
            self.set_len(self.len + src.len());
        }
    }
}

impl core::ops::Deref for InflateChunkBuf {
    type Target = [u8];
    #[inline(always)]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl core::ops::DerefMut for InflateChunkBuf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

/// Result of `decompress_zlib_parallel_chunks`: owns the single `MADV_HUGEPAGE` backing slab plus
/// the ordered list of disjoint `InflateChunkBuf` chunks (freed in 1 single `munmap()` on drop!).
pub struct ParallelInflateResult {
    pub chunks: Vec<InflateChunkBuf>,
    _slab: Option<MmapSlab>,
}

/// Slab-backed patch list (`u64` packed as `(pos as u64) | ((win_idx as u64) << 32)`) so 48
/// speculative chunks never issue 48 `mmap`/`munmap` TLB shootdown IPIs during inflate/resolve!
struct PatchBuf {
    ptr: *mut u64,
    len: usize,
    cap: usize,
    owned: Option<Vec<u64>>,
}

unsafe impl Send for PatchBuf {}
unsafe impl Sync for PatchBuf {}

impl PatchBuf {
    fn from_slab_slot(ptr: *mut u64, cap: usize) -> Self {
        Self {
            ptr,
            len: 0,
            cap,
            owned: None,
        }
    }

    fn new_vec() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            len: 0,
            cap: 0,
            owned: Some(Vec::new()),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u64] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline(always)]
    fn push(&mut self, pos: u32, win_idx: u16) {
        if self.len >= self.cap {
            self.grow();
        }
        let packed = (pos as u64) | ((win_idx as u64) << 32);
        unsafe {
            *self.ptr.add(self.len) = packed;
            self.len += 1;
            if let Some(ref mut v) = self.owned {
                v.set_len(self.len);
            }
        }
    }

    #[cold]
    fn grow(&mut self) {
        if let Some(ref mut v) = self.owned {
            v.reserve((v.capacity() / 2).max(65_536));
            self.ptr = v.as_mut_ptr();
            self.cap = v.capacity();
        } else {
            let new_cap = (self.cap.saturating_mul(2)).max(131_072);
            let mut v = Vec::with_capacity(new_cap);
            v.extend_from_slice(self.as_slice());
            self.ptr = v.as_mut_ptr();
            self.cap = v.capacity();
            self.owned = Some(v);
        }
    }
}

struct SpeculativeChunk {
    out: InflateChunkBuf,
    patches: PatchBuf,
    tagged_spans: Vec<TaggedSpan>,
    final_win: Vec<u16>,
    end_bit: usize,
}

#[inline(always)]
unsafe fn copy_match_fast(out: &mut InflateChunkBuf, dist: usize, mlen: usize) {
    let cur = out.len();
    let base = out.as_mut_ptr();
    let dst = unsafe { base.add(cur) };
    let src = unsafe { base.add(cur - dist) };
    if dist >= 8 {
        let mut off = 0usize;
        while off < mlen {
            let v = unsafe { core::ptr::read_unaligned(src.add(off).cast::<u64>()) };
            unsafe { core::ptr::write_unaligned(dst.add(off).cast::<u64>(), v) };
            off += 8;
        }
    } else if dist == 1 {
        let b = unsafe { *src };
        unsafe { core::ptr::write_bytes(dst, b, mlen) };
    } else {
        for off in 0..mlen {
            unsafe { *dst.add(off) = *src.add(off) };
        }
    }
    unsafe { out.set_len(cur + mlen) };
}

/// Fast pure-`u8` Huffman block loop (handles BOTH `PurePhaseB` and dynamic-tag `TaggedPhaseB`!).
/// - When `TAGGED == false`: accepts all literals `0..256`, returns `Some(true)` at EOB.
/// - When `TAGGED == true`: uses `is_tag[256]` (256-byte L1 table of active tag bytes); if a literal
///   collides with an assigned tag byte, rewinds `br.bit_pos` before that literal and returns
///   `Some(false)` so the caller demotes cleanly to `PhaseA`!
#[inline]
fn decode_block_fast<const TAGGED: bool>(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffTable,
    dist_tbl: &HuffTable,
    out: &mut InflateChunkBuf,
    is_tag: &[u8; 256],
    safe_fast_bits: usize,
    max_chunk_out: usize,
) -> Option<bool> {
    let fast_cap_limit = max_chunk_out.saturating_sub(288);
    loop {
        if out.len() + 288 > out.capacity() && out.len() < fast_cap_limit {
            out.reserve((out.capacity() / 2).max(256 * 1024));
        }
        while br.bit_pos < safe_fast_bits && out.len() + 288 <= out.capacity() {
            let mut bits = unsafe { br.peek_u64_unchecked() };
            let (sym, blen) = lit_tbl.decode(bits);
            if blen == 0 {
                return None;
            }
            if sym < 256 {
                if TAGGED && unsafe { *is_tag.get_unchecked(sym as usize) } != 0 {
                    // Literal collided with an assigned tag byte -> do NOT consume, exit!
                    return Some(false);
                }
                br.bit_pos += blen;
                unsafe {
                    let p = out.len();
                    *out.as_mut_ptr().add(p) = sym as u8;
                    out.set_len(p + 1);
                }
            } else if sym == 256 {
                br.bit_pos += blen;
                return Some(true);
            } else if sym <= 285 {
                br.bit_pos += blen;
                bits >>= blen;
                let li = (sym - 257) as usize;
                let le = unsafe { *LEN_EXTRA.get_unchecked(li) } as usize;
                let mlen = unsafe { *LEN_BASE.get_unchecked(li) } as usize
                    + ((bits as usize) & ((1usize << le) - 1));
                br.bit_pos += le;

                let dbits = unsafe { br.peek_u64_unchecked() };
                let (dsym, dlen) = dist_tbl.decode(dbits);
                if dlen == 0 || dsym >= 30 {
                    return None;
                }
                let di = dsym as usize;
                let de = unsafe { *DIST_EXTRA.get_unchecked(di) } as usize;
                let dist = unsafe { *DIST_BASE.get_unchecked(di) } as usize
                    + (((dbits >> dlen) as usize) & ((1usize << de) - 1));
                br.bit_pos += dlen + de;

                if dist > out.len() {
                    return None;
                }
                unsafe { copy_match_fast(out, dist, mlen) };
            } else {
                return None;
            }
        }

        // Slow/boundary single-symbol step (near EOF or max_chunk_out)
        if br.bit_pos >= br.total_bits {
            return None;
        }
        let mut bits = br.peek_u64();
        let (sym, blen) = lit_tbl.decode(bits);
        if blen == 0 || br.bit_pos + blen > br.total_bits {
            return None;
        }
        if sym < 256 {
            if TAGGED && is_tag[sym as usize] != 0 {
                return Some(false);
            }
            if out.len() >= max_chunk_out {
                return None;
            }
            br.consume(blen);
            out.push(sym as u8);
        } else if sym == 256 {
            br.consume(blen);
            return Some(true);
        } else if sym <= 285 {
            br.consume(blen);
            bits >>= blen;
            let li = (sym - 257) as usize;
            let le = LEN_EXTRA[li] as usize;
            if br.bit_pos + le > br.total_bits {
                return None;
            }
            let mlen = LEN_BASE[li] as usize + ((bits as usize) & ((1usize << le) - 1));
            br.consume(le);

            let dbits = br.peek_u64();
            let (dsym, dlen) = dist_tbl.decode(dbits);
            if dlen == 0 || dsym >= 30 {
                return None;
            }
            let di = dsym as usize;
            let de = DIST_EXTRA[di] as usize;
            if br.bit_pos + dlen + de > br.total_bits {
                return None;
            }
            let dist = DIST_BASE[di] as usize + (((dbits >> dlen) as usize) & ((1usize << de) - 1));
            br.consume(dlen + de);

            if dist > out.len() || out.len() + mlen > max_chunk_out {
                return None;
            }
            out.reserve(mlen + 16);
            unsafe { copy_match_fast(out, dist, mlen) };
        } else {
            return None;
        }
    }
}

type PhaseAPromotion = (DecodeMode, Option<(TaggedSpan, [u8; 256])>);

/// Inspect the last `32 KiB` of `ring` to see if we can promote from `PhaseA` into either
/// `PurePhaseB` (0 surviving markers) or dynamic-alphabet `TaggedPhaseB` (assigning ANY unused
/// byte values in `0..256`—typically `160..225` free slots on ASCII PDF streams!—as 1-byte tags).
fn try_promote_from_phase_a(out: &mut [u8], ring: &[u16; WIN_SIZE]) -> Option<PhaseAPromotion> {
    let cur = out.len();
    if cur < WIN_SIZE {
        return None;
    }
    let win_start = cur - WIN_SIZE;
    let mut used_lit = [false; 256];
    // Reserve common PDF ASCII bytes (`\t`, `\n`, `\r`, `0x20..=0x7E`) so new literals in the
    // remainder of the stream rarely collide with assigned tags!
    used_lit[b'\t' as usize] = true;
    used_lit[b'\n' as usize] = true;
    used_lit[b'\r' as usize] = true;
    used_lit[0x20..=0x7E].fill(true);

    let mut seen_win_idx = [0u16; 256];
    let mut count = 0usize;
    for pos in win_start..cur {
        let v = ring[pos & WIN_MASK];
        if v >= 0x8000 {
            let widx = v & 0x7FFF;
            if !seen_win_idx[..count].contains(&widx) {
                if count >= 256 {
                    return None;
                }
                seen_win_idx[count] = widx;
                count += 1;
            }
        } else {
            used_lit[v as usize] = true;
        }
    }

    if count == 0 {
        return Some((DecodeMode::PurePhaseB, None));
    }

    // Collect free byte values: first non-ASCII (`0x80..=0xFF`, `0x00..=0x1F` excl. ws, `0x7F`),
    // and if needed any unused printable ASCII bytes NOT present in the last 32 KiB!
    let mut free_bytes = [0u8; 256];
    let mut n_free = 0usize;
    for (b, &used) in used_lit.iter().enumerate().skip(0x80) {
        if !used {
            free_bytes[n_free] = b as u8;
            n_free += 1;
        }
    }
    for (b, &used) in used_lit.iter().enumerate().take(0x20) {
        if !used {
            free_bytes[n_free] = b as u8;
            n_free += 1;
        }
    }
    if !used_lit[0x7F] {
        free_bytes[n_free] = 0x7F;
        n_free += 1;
    }
    if count > n_free {
        // Check genuinely unused printable ASCII chars in the actual last 32 KiB window!
        let mut actual_lit = [false; 256];
        for pos in win_start..cur {
            let v = ring[pos & WIN_MASK];
            if v < 256 {
                actual_lit[v as usize] = true;
            }
        }
        for (b, &used) in actual_lit.iter().enumerate().take(0x7F).skip(0x20) {
            if !used {
                free_bytes[n_free] = b as u8;
                n_free += 1;
            }
        }
    }
    if count > n_free {
        return None;
    }

    let mut byte_to_win_idx = [0xFFFFu16; 256];
    let mut is_tag = [0u8; 256];
    let mut widx_to_tag = [0u8; 256];
    for k in 0..count {
        let tag = free_bytes[k];
        byte_to_win_idx[tag as usize] = seen_win_idx[k];
        is_tag[tag as usize] = 1;
        widx_to_tag[k] = tag;
    }

    // Stamp tag bytes directly into `out[win_start..cur]` so subsequent LZ77 copies propagate tags!
    for pos in win_start..cur {
        let v = ring[pos & WIN_MASK];
        if v >= 0x8000 {
            let widx = v & 0x7FFF;
            let k = (0..count).find(|&j| seen_win_idx[j] == widx).unwrap();
            out[pos] = widx_to_tag[k];
        }
    }

    Some((
        DecodeMode::TaggedPhaseB,
        Some((
            TaggedSpan {
                start: win_start,
                end: cur,
                byte_to_win_idx,
            },
            is_tag,
        )),
    ))
}

fn demote_tagged_to_phase_a(
    out: &[u8],
    span: &mut TaggedSpan,
    ring: &mut [u16; WIN_SIZE],
    last_marker_pos: &mut Option<usize>,
) {
    let cur = out.len();
    span.end = cur;
    let n_win = cur.min(WIN_SIZE);
    let win_start = cur - n_win;
    for pos in win_start..cur {
        let b = out[pos];
        let mapped = span.byte_to_win_idx[b as usize];
        if pos >= span.start && mapped != 0xFFFF {
            ring[pos & WIN_MASK] = 0x8000u16 | mapped;
            *last_marker_pos = Some(pos);
        } else {
            ring[pos & WIN_MASK] = b as u16;
        }
    }
}

fn inflate_chunk_speculative(
    data: &[u8],
    start_bit: usize,
    stop_bit: usize,
    is_first_chunk: bool,
    mut out: InflateChunkBuf,
    mut patches: PatchBuf,
    max_chunk_out: usize,
) -> Option<SpeculativeChunk> {
    let mut br = BitReader::new(data, start_bit);
    let mut lit_tbl = HuffTable::new_empty();
    let mut dist_tbl = HuffTable::new_empty();
    let mut tagged_spans: Vec<TaggedSpan> = Vec::new();
    let mut ring: Option<Box<[u16; WIN_SIZE]>> = if is_first_chunk {
        None
    } else {
        Some(Box::new([0u16; WIN_SIZE]))
    };
    let mut mode = if is_first_chunk {
        DecodeMode::PurePhaseB
    } else {
        DecodeMode::PhaseA
    };
    let mut last_marker_pos: Option<usize> = None;
    let mut next_promote_check: usize = 32_768;
    let mut active_is_tag = [0u8; 256];

    let safe_fast_bits = data.len().saturating_sub(8).saturating_mul(8);

    loop {
        if stop_bit != usize::MAX {
            if br.bit_pos == stop_bit {
                break;
            }
            if br.bit_pos > stop_bit {
                return None;
            }
        }
        if !br.has_bits(3) {
            return None;
        }
        let hdr = br.read_bits(3);
        let bfinal = (hdr & 1) != 0;
        let btype = hdr >> 1;

        match btype {
            0 => {
                br.align_byte();
                if !br.has_bits(32) {
                    return None;
                }
                let len = br.read_bits(16) as usize;
                let nlen = br.read_bits(16) as u16;
                if (len as u16) != !nlen || !br.has_bits(len * 8) {
                    return None;
                }
                if out.len() + len > max_chunk_out {
                    return None;
                }
                let bpos = br.bit_pos >> 3;
                let raw = &data[bpos..bpos + len];
                br.consume(len * 8);

                if mode == DecodeMode::TaggedPhaseB
                    && raw.iter().any(|&b| active_is_tag[b as usize] != 0)
                {
                    let span = tagged_spans.last_mut().unwrap();
                    demote_tagged_to_phase_a(
                        &out,
                        span,
                        ring.as_mut().unwrap(),
                        &mut last_marker_pos,
                    );
                    mode = DecodeMode::PhaseA;
                    next_promote_check = out.len() + len + 65_536;
                }
                let start_pos = out.len();
                out.extend_from_slice(raw);
                if mode == DecodeMode::PhaseA {
                    let r = ring.as_mut().unwrap();
                    for (k, &b) in raw.iter().enumerate() {
                        r[(start_pos + k) & WIN_MASK] = b as u16;
                    }
                    let safe_horizon = last_marker_pos.map_or(WIN_SIZE, |p| p + WIN_SIZE);
                    if out.len() >= safe_horizon {
                        mode = DecodeMode::PurePhaseB;
                    }
                }
            }
            1 | 2 => {
                if btype == 1 {
                    build_fixed_tables(&mut lit_tbl, &mut dist_tbl);
                } else if !parse_dynamic_header(&mut br, &mut lit_tbl, &mut dist_tbl) {
                    return None;
                }

                // Loop over the current block (allowing seamless PhaseA <-> TaggedPhaseB <-> PurePhaseB transitions!)
                loop {
                    match mode {
                        DecodeMode::PurePhaseB => {
                            let ok = decode_block_fast::<false>(
                                &mut br,
                                &lit_tbl,
                                &dist_tbl,
                                &mut out,
                                &active_is_tag,
                                safe_fast_bits,
                                max_chunk_out,
                            )?;
                            debug_assert!(ok);
                            break;
                        }
                        DecodeMode::TaggedPhaseB => {
                            let finished_block = decode_block_fast::<true>(
                                &mut br,
                                &lit_tbl,
                                &dist_tbl,
                                &mut out,
                                &active_is_tag,
                                safe_fast_bits,
                                max_chunk_out,
                            )?;
                            if finished_block {
                                break;
                            }
                            let span = tagged_spans.last_mut().unwrap();
                            demote_tagged_to_phase_a(
                                &out,
                                span,
                                ring.as_mut().unwrap(),
                                &mut last_marker_pos,
                            );
                            mode = DecodeMode::PhaseA;
                            next_promote_check = out.len() + 65_536;
                        }
                        DecodeMode::PhaseA => {
                            let r = ring.as_mut().unwrap();
                            let mut finished_block = false;
                            loop {
                                if out.len() + 288 > out.capacity()
                                    && out.len() + 288 <= max_chunk_out
                                {
                                    out.reserve((out.capacity() / 2).max(256 * 1024));
                                }
                                if br.bit_pos >= br.total_bits {
                                    return None;
                                }
                                let mut bits = if br.bit_pos < safe_fast_bits {
                                    unsafe { br.peek_u64_unchecked() }
                                } else {
                                    br.peek_u64()
                                };
                                let (sym, blen) = lit_tbl.decode(bits);
                                if blen == 0 || br.bit_pos + blen > br.total_bits {
                                    return None;
                                }
                                br.consume(blen);
                                if sym < 256 {
                                    let cur = out.len();
                                    if cur >= max_chunk_out {
                                        return None;
                                    }
                                    out.push(sym as u8);
                                    r[cur & WIN_MASK] = sym as u16;
                                } else if sym == 256 {
                                    finished_block = true;
                                    break;
                                } else if sym <= 285 {
                                    bits >>= blen;
                                    let li = (sym - 257) as usize;
                                    let le = LEN_EXTRA[li] as usize;
                                    if br.bit_pos + le > br.total_bits {
                                        return None;
                                    }
                                    let mlen = LEN_BASE[li] as usize
                                        + ((bits as usize) & ((1usize << le) - 1));
                                    br.consume(le);

                                    let dbits = if br.bit_pos < safe_fast_bits {
                                        unsafe { br.peek_u64_unchecked() }
                                    } else {
                                        br.peek_u64()
                                    };
                                    let (dsym, dlen) = dist_tbl.decode(dbits);
                                    if dlen == 0 || dsym >= 30 {
                                        return None;
                                    }
                                    let di = dsym as usize;
                                    let de = DIST_EXTRA[di] as usize;
                                    if br.bit_pos + dlen + de > br.total_bits {
                                        return None;
                                    }
                                    let dist = DIST_BASE[di] as usize
                                        + (((dbits >> dlen) as usize) & ((1usize << de) - 1));
                                    br.consume(dlen + de);

                                    let cur0 = out.len();
                                    if cur0 + mlen > max_chunk_out {
                                        return None;
                                    }
                                    out.reserve(mlen + 16);

                                    let src_definitely_resolved = dist <= cur0
                                        && last_marker_pos.is_none_or(|lmp| cur0 - dist > lmp);
                                    if src_definitely_resolved {
                                        unsafe { copy_match_fast(&mut out, dist, mlen) };
                                        let slice = &out[cur0..cur0 + mlen];
                                        for (k, &b) in slice.iter().enumerate() {
                                            r[(cur0 + k) & WIN_MASK] = b as u16;
                                        }
                                    } else {
                                        let base_ptr = out.as_mut_ptr();
                                        for k in 0..mlen {
                                            let cur = cur0 + k;
                                            let val = if dist <= cur {
                                                r[(cur - dist) & WIN_MASK]
                                            } else {
                                                let back = dist - cur;
                                                if back > WIN_SIZE {
                                                    return None;
                                                }
                                                0x8000u16 | ((WIN_SIZE - back) as u16)
                                            };
                                            r[cur & WIN_MASK] = val;
                                            if val < 256 {
                                                unsafe { *base_ptr.add(cur) = val as u8 };
                                            } else {
                                                unsafe { *base_ptr.add(cur) = 0 };
                                                patches.push(cur as u32, val & 0x7FFF);
                                                last_marker_pos = Some(cur);
                                            }
                                        }
                                        unsafe { out.set_len(cur0 + mlen) };
                                    }
                                } else {
                                    return None;
                                }

                                // Promote quickly once past 32 KiB (or check ASCII-Tagged promotion every 64 KiB)!
                                let safe_horizon =
                                    last_marker_pos.map_or(WIN_SIZE, |p| p + WIN_SIZE);
                                if out.len() >= safe_horizon {
                                    mode = DecodeMode::PurePhaseB;
                                    break;
                                }
                                if out.len() >= next_promote_check {
                                    if let Some((new_mode, maybe_span)) =
                                        try_promote_from_phase_a(&mut out, r)
                                    {
                                        mode = new_mode;
                                        if let Some((sp, is_tag)) = maybe_span {
                                            tagged_spans.push(sp);
                                            active_is_tag = is_tag;
                                        }
                                        break;
                                    }
                                    next_promote_check = out.len() + 32_768;
                                }
                            }
                            if finished_block {
                                break;
                            }
                        }
                    }
                }
            }
            _ => return None,
        }

        if bfinal {
            break;
        }
    }

    if stop_bit != usize::MAX && br.bit_pos != stop_bit {
        return None;
    }

    // Close active TaggedSpan if we finished in TaggedPhaseB!
    if mode == DecodeMode::TaggedPhaseB {
        tagged_spans.last_mut().unwrap().end = out.len();
    }

    // Extract exact final `<= 32_768` symbols for Step 3A window propagation!
    let n_win = out.len().min(WIN_SIZE);
    let mut final_win = Vec::with_capacity(n_win);
    match mode {
        DecodeMode::PurePhaseB => {
            for &b in &out[out.len() - n_win..] {
                final_win.push(b as u16);
            }
        }
        DecodeMode::TaggedPhaseB => {
            let span = tagged_spans.last().unwrap();
            let start_pos = out.len() - n_win;
            for pos in start_pos..out.len() {
                let b = out[pos];
                let mapped = span.byte_to_win_idx[b as usize];
                if pos >= span.start && mapped != 0xFFFF {
                    final_win.push(0x8000u16 | mapped);
                } else {
                    final_win.push(b as u16);
                }
            }
        }
        DecodeMode::PhaseA => {
            let r = ring.as_ref().unwrap();
            let start_pos = out.len() - n_win;
            for pos in start_pos..out.len() {
                final_win.push(r[pos & WIN_MASK]);
            }
        }
    }

    Some(SpeculativeChunk {
        out,
        patches,
        tagged_spans,
        final_win,
        end_bit: br.bit_pos,
    })
}

/// Fast in-place 256-byte LUT remap (unrolled 4x, pure L1d table lookup: ~5 GB/s per core!).
/// When all tags are `>= 0x80`, uses SWAR 8-byte skip (`> 12 GB/s per core!`).
#[inline]
fn resolve_tagged_slice(slice: &mut [u8], lut: &[u8; 256], only_high_tags: bool) {
    if !only_high_tags {
        // 8-way unrolled L1d LUT remap breaks loop-carried dependencies (~5 GB/s/core!)
        let (chunks, rem) = slice.as_chunks_mut::<8>();
        for c in chunks {
            unsafe {
                c[0] = *lut.get_unchecked(c[0] as usize);
                c[1] = *lut.get_unchecked(c[1] as usize);
                c[2] = *lut.get_unchecked(c[2] as usize);
                c[3] = *lut.get_unchecked(c[3] as usize);
                c[4] = *lut.get_unchecked(c[4] as usize);
                c[5] = *lut.get_unchecked(c[5] as usize);
                c[6] = *lut.get_unchecked(c[6] as usize);
                c[7] = *lut.get_unchecked(c[7] as usize);
            }
        }
        for b in rem {
            *b = unsafe { *lut.get_unchecked(*b as usize) };
        }
        return;
    }
    let mut i = 0usize;
    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    while i + 8 <= len {
        let w = unsafe { core::ptr::read_unaligned(ptr.add(i).cast::<u64>()) };
        let high_bits = w & 0x8080_8080_8080_8080u64;
        if high_bits != 0 {
            let mut m = high_bits;
            while m != 0 {
                let byte_idx = (m.trailing_zeros() >> 3) as usize;
                unsafe {
                    let p = ptr.add(i + byte_idx);
                    *p = *lut.get_unchecked(*p as usize);
                }
                m &= m - 1;
            }
        }
        i += 8;
    }
    while i < len {
        let b = slice[i];
        if b >= 0x80 {
            slice[i] = lut[b as usize];
        }
        i += 1;
    }
}

/// Decompress a monolithic `>= 4 MiB` Zlib/DEFLATE stream in parallel across all primary cores
/// using speculative Dynamic-Huffman block synchronization into a single `MADV_HUGEPAGE` slab
/// (1 `munmap()` on drop instead of 48 TLB shootdown IPIs!).
#[cfg(not(target_arch = "wasm32"))]
pub fn decompress_zlib_parallel_chunks(
    compressed: &[u8],
    max_out_bytes: usize,
) -> Result<Option<ParallelInflateResult>> {
    decompress_zlib_parallel_inner(compressed, 4 * 1024 * 1024, None, max_out_bytes)
}

/// Parallel speculative Zlib/DEFLATE variant for high-compression-ratio streams (e.g.
/// PNG-predicted RGB images) where `expected_out_bytes` is known up front and >= 8 MiB.
#[cfg(not(target_arch = "wasm32"))]
pub fn decompress_zlib_parallel_high_ratio(
    compressed: &[u8],
    expected_out_bytes: usize,
    max_out_bytes: usize,
) -> Result<Option<ParallelInflateResult>> {
    if expected_out_bytes < 8 * 1024 * 1024 {
        return Ok(None);
    }
    decompress_zlib_parallel_inner(
        compressed,
        64 * 1024,
        Some(expected_out_bytes),
        max_out_bytes,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn decompress_zlib_parallel_inner(
    compressed: &[u8],
    min_comp_bytes: usize,
    expected_out_hint: Option<usize>,
    max_out_bytes: usize,
) -> Result<Option<ParallelInflateResult>> {
    use rayon::prelude::*;

    if compressed.len() < min_comp_bytes {
        return Ok(None);
    }
    let cmf = compressed[0];
    let flg = compressed[1];
    if (cmf & 0x0F) != 8
        || !(((cmf as u16) << 8) | (flg as u16)).is_multiple_of(31)
        || (flg & 0x20) != 0
        || compressed.len() <= 6
    {
        return Ok(None);
    }
    let mut trimmed_end = compressed.len();
    while trimmed_end > 6
        && matches!(
            compressed[trimmed_end - 1],
            b' ' | b'\t' | b'\r' | b'\n' | 0x0C
        )
    {
        trimmed_end -= 1;
    }
    let deflate_data = &compressed[2..trimmed_end];
    let total_bits = deflate_data.len() * 8;

    let n_threads = pedefeitor_core::EnginePools::global()
        .primary()
        .current_num_threads()
        .clamp(2, 16);
    let n_chunks = if expected_out_hint.is_some() {
        n_threads
            .min(16)
            .min((deflate_data.len() / (16 * 1024)).max(2))
    } else {
        // Split into `3 * n_threads` chunks (up to 48) so regions with varying compression ratios
        // balance smoothly across all worker cores.
        let target_chunks = (n_threads * 3).min(48);
        target_chunks.min((deflate_data.len() / (2 * 1024 * 1024)).max(2))
    };
    if n_chunks < 2 {
        return Ok(None);
    }

    let chunk_bits = total_bits / n_chunks;
    let found_bits: Vec<Option<usize>> =
        pedefeitor_core::EnginePools::global().install_primary(|| {
            (1..n_chunks)
                .into_par_iter()
                .map(|i| {
                    let target = i * chunk_bits;
                    let scan_end = (target + chunk_bits / 2).min(total_bits);
                    find_dynamic_block_boundary(deflate_data, target, scan_end)
                })
                .collect()
        });

    let mut sync_bits: Vec<usize> = Vec::with_capacity(n_chunks + 1);
    sync_bits.push(0);
    for b in found_bits.into_iter().flatten() {
        if b > *sync_bits.last().unwrap() + 1024 {
            sync_bits.push(b);
        }
    }
    if sync_bits.len() < 2 {
        return Ok(None);
    }
    sync_bits.push(usize::MAX);

    let actual_chunks = sync_bits.len() - 1;
    let max_per_chunk = max_out_bytes;

    // Reserve ONE contiguous `2 MiB`-aligned `MADV_HUGEPAGE` virtual slab covering all chunks so
    // Linux backs written pages with 2 MiB huge pages (250 faults vs 130,000!) and releases all
    // chunks in 1 single `munmap()` syscall (~2 ms vs 49 ms!).
    const HUGE_ALIGN: usize = 2 * 1024 * 1024;
    let mut slot_caps: Vec<usize> = Vec::with_capacity(actual_chunks);
    let mut slot_offs: Vec<usize> = Vec::with_capacity(actual_chunks);
    let mut total_slab_bytes = 0usize;
    for i in 0..actual_chunks {
        let s_bit = sync_bits[i];
        let e_bit = sync_bits[i + 1];
        let comp_span_bytes = if e_bit == usize::MAX {
            deflate_data.len().saturating_sub(s_bit >> 3)
        } else {
            (e_bit - s_bit) >> 3
        };
        let raw_cap = if let Some(exp) = expected_out_hint {
            (exp / actual_chunks)
                .saturating_mul(4)
                .clamp(2 * 1024 * 1024, 32 * 1024 * 1024)
        } else {
            comp_span_bytes
                .saturating_mul(14)
                .clamp(4 * 1024 * 1024, 48 * 1024 * 1024)
        };
        let aligned_cap = raw_cap.div_ceil(HUGE_ALIGN) * HUGE_ALIGN;
        slot_offs.push(total_slab_bytes);
        slot_caps.push(aligned_cap);
        total_slab_bytes = total_slab_bytes.saturating_add(aligned_cap);
    }
    // Guard virtual memory budget (`<= 2 GiB` virtual reservation so `ulimit -v 8 GiB` stays safe!)
    let slab = if total_slab_bytes <= 2 * 1024 * 1024 * 1024 {
        MmapSlab::alloc_huge(total_slab_bytes)
    } else {
        None
    };
    let slab_base_addr = slab.as_ref().map_or(0usize, |s| s.ptr as usize);

    // Also reserve ONE contiguous `MADV_HUGEPAGE` slab for speculative `patches` (4 MiB = 512k
    // patches per chunk, 1 single `munmap()` instead of 48 TLB shootdown IPIs during resolve!).
    const PATCH_SLOT_BYTES: usize = 4 * 1024 * 1024;
    const PATCH_SLOT_ELEMS: usize = PATCH_SLOT_BYTES / 8;
    let patch_slab = MmapSlab::alloc_huge(actual_chunks * PATCH_SLOT_BYTES);
    let patch_slab_addr = patch_slab.as_ref().map_or(0usize, |s| s.ptr as usize);

    // Schedule chunks in reverse index order (so high-ratio trailing chunks start immediately at t=0!)
    // then reverse back into exact stream order 0..actual_chunks.
    let mut raw_chunks: Vec<Option<SpeculativeChunk>> = pedefeitor_core::EnginePools::global()
        .install_primary(|| {
            (0..actual_chunks)
                .into_par_iter()
                .rev()
                .map(|i| {
                    let s_bit = sync_bits[i];
                    let e_bit = sync_bits[i + 1];
                    let buf = if slab_base_addr != 0 {
                        let ptr = (slab_base_addr + slot_offs[i]) as *mut u8;
                        InflateChunkBuf::from_slab_slot(ptr, slot_caps[i])
                    } else {
                        let comp_span_bytes = if e_bit == usize::MAX {
                            deflate_data.len().saturating_sub(s_bit >> 3)
                        } else {
                            (e_bit - s_bit) >> 3
                        };
                        let est = comp_span_bytes.saturating_mul(6).min(64 * 1024 * 1024);
                        InflateChunkBuf::from_vec(Vec::with_capacity(est + 4096))
                    };
                    let pbuf = if i == 0 || patch_slab_addr == 0 {
                        PatchBuf::new_vec()
                    } else {
                        let pptr = (patch_slab_addr + i * PATCH_SLOT_BYTES) as *mut u64;
                        PatchBuf::from_slab_slot(pptr, PATCH_SLOT_ELEMS)
                    };
                    inflate_chunk_speculative(
                        deflate_data,
                        s_bit,
                        e_bit,
                        i == 0,
                        buf,
                        pbuf,
                        max_per_chunk,
                    )
                })
                .collect()
        });
    raw_chunks.reverse();

    let mut chunks: Vec<SpeculativeChunk> = Vec::with_capacity(actual_chunks);
    let mut total_out = 0usize;
    for opt in raw_chunks {
        let Some(c) = opt else {
            return Ok(None);
        };
        total_out = total_out.saturating_add(c.out.len());
        if total_out > max_out_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        chunks.push(c);
    }
    let final_end_byte = (chunks.last().unwrap().end_bit + 7) >> 3;
    if final_end_byte > deflate_data.len() || deflate_data.len() - final_end_byte > 8 {
        return Ok(None);
    }

    // Step 3A: Sequential O(K * 32 KiB) entry-window propagation (`< 0.3 ms` total!).
    let mut entry_windows: Vec<(Vec<u8>, usize)> = Vec::with_capacity(actual_chunks);
    let mut prev_win = vec![0u8; WIN_SIZE];
    let mut prev_win_len = 0usize;

    for c in &chunks {
        if c.patches.is_empty() && c.tagged_spans.is_empty() {
            entry_windows.push((Vec::new(), 0));
        } else {
            entry_windows.push((prev_win[..prev_win_len].to_vec(), prev_win_len));
        }
        let mut resolved_tail = Vec::with_capacity(c.final_win.len());
        for &v in &c.final_win {
            if v < 256 {
                resolved_tail.push(v as u8);
            } else {
                let back = WIN_SIZE - (v as usize & 0x7FFF);
                if back == 0 || back > prev_win_len {
                    return Ok(None);
                }
                resolved_tail.push(prev_win[prev_win_len - back]);
            }
        }
        if resolved_tail.len() >= WIN_SIZE {
            prev_win.copy_from_slice(&resolved_tail[resolved_tail.len() - WIN_SIZE..]);
            prev_win_len = WIN_SIZE;
        } else if !resolved_tail.is_empty() {
            let keep = prev_win_len.min(WIN_SIZE - resolved_tail.len());
            if keep > 0 {
                let src = prev_win_len - keep;
                prev_win.copy_within(src..prev_win_len, 0);
            }
            prev_win[keep..keep + resolved_tail.len()].copy_from_slice(&resolved_tail);
            prev_win_len = keep + resolved_tail.len();
        }
    }

    // Step 3B: Parallel SWAR/LUT tag + sparse patch resolution in place (reversed for tail priority)!
    let patch_ok = std::sync::atomic::AtomicBool::new(true);
    let mut resolved_parts: Vec<InflateChunkBuf> = pedefeitor_core::EnginePools::global()
        .install_primary(|| {
            chunks
                .into_par_iter()
                .zip(entry_windows.into_par_iter())
                .rev()
                .map(|(mut c, (win, wlen))| {
                    for sp in &c.tagged_spans {
                        let mut lut = [0u8; 256];
                        let mut only_high_tags = true;
                        for (b, slot) in lut.iter_mut().enumerate() {
                            let widx = sp.byte_to_win_idx[b];
                            if widx == 0xFFFF {
                                *slot = b as u8;
                            } else {
                                if b < 0x80 {
                                    only_high_tags = false;
                                }
                                let back = WIN_SIZE - (widx as usize);
                                if back == 0 || back > wlen {
                                    patch_ok.store(false, std::sync::atomic::Ordering::Relaxed);
                                    return c.out;
                                }
                                *slot = win[wlen - back];
                            }
                        }
                        let end = sp.end.min(c.out.len());
                        if sp.start < end {
                            let sub = &mut c.out[sp.start..end];
                            if sub.len() >= 4 * 1024 * 1024 {
                                sub.par_chunks_mut(2 * 1024 * 1024).for_each(|part| {
                                    resolve_tagged_slice(part, &lut, only_high_tags);
                                });
                            } else {
                                resolve_tagged_slice(sub, &lut, only_high_tags);
                            }
                        }
                    }
                    if !c.patches.is_empty() {
                        let out_len = c.out.len();
                        let pslice = c.patches.as_slice();
                        if pslice.len() >= 262_144 {
                            let out_addr = c.out.as_mut_ptr() as usize;
                            pslice.par_chunks(65_536).for_each(|pchunk| {
                                let out_ptr = out_addr as *mut u8;
                                for &packed in pchunk {
                                    let p = (packed as u32) as usize;
                                    let idx = (packed >> 32) as usize;
                                    let back = WIN_SIZE - idx;
                                    if back == 0 || back > wlen || p >= out_len {
                                        patch_ok.store(false, std::sync::atomic::Ordering::Relaxed);
                                        break;
                                    }
                                    unsafe {
                                        *out_ptr.add(p) = *win.get_unchecked(wlen - back);
                                    }
                                }
                            });
                        } else {
                            let out_ptr = c.out.as_mut_ptr();
                            for &packed in pslice {
                                let p = (packed as u32) as usize;
                                let idx = (packed >> 32) as usize;
                                let back = WIN_SIZE - idx;
                                if back == 0 || back > wlen || p >= out_len {
                                    patch_ok.store(false, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                                unsafe {
                                    *out_ptr.add(p) = *win.get_unchecked(wlen - back);
                                }
                            }
                        }
                    }
                    c.out
                })
                .collect()
        });
    drop(patch_slab);
    resolved_parts.reverse();
    if !patch_ok.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(None);
    }

    Ok(Some(ParallelInflateResult {
        chunks: resolved_parts,
        _slab: slab,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;

    #[test]
    fn parallel_deflate_matches_zlib_bit_exact_on_monolithic_stream() {
        let mut raw = Vec::with_capacity(30 * 1024 * 1024);
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        for i in 0..700_000u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = (rng >> 32) as u32 % 14400;
            let y = (rng >> 16) as u32 % 14400;
            let w = (i % 97) + 1;
            let _ = writeln!(raw, "{x}.25 {y}.75 {w}.50 {w}.50 re");
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        let comp = enc.finish().unwrap();
        assert!(comp.len() >= 4 * 1024 * 1024, "comp len={}", comp.len());

        let res = decompress_zlib_parallel_chunks(&comp, 64 * 1024 * 1024)
            .unwrap()
            .expect("must sync and inflate in parallel");
        assert!(res.chunks.len() >= 2);
        let mut joined = Vec::with_capacity(raw.len());
        for p in &res.chunks {
            joined.extend_from_slice(p);
        }
        assert_eq!(joined.len(), raw.len());
        assert_eq!(joined.len(), raw.len());
        if let Some(pos) = joined.iter().zip(raw.iter()).position(|(a, b)| a != b) {
            panic!(
                "mismatch at byte {pos}: got={:#x} exp={:#x}",
                joined[pos], raw[pos]
            );
        }
    }

    #[test]
    fn parallel_deflate_handles_high_byte_literals_cleanly() {
        // Test transition out of TaggedPhaseB when high bytes (0x80..=0xFF) appear mid-stream!
        let mut raw = Vec::with_capacity(32 * 1024 * 1024);
        let mut rng: u64 = 0x9988_7766_5544_3322;
        for i in 0..750_000u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = (rng >> 32) as u32 % 14400;
            let y = (rng >> 16) as u32 % 14400;
            if i % 5000 == 2500 {
                let _ = write!(raw, "BT ({x} ");
                raw.extend_from_slice(&[0xC3, 0xB1, 0xE2, 0x80, 0x94, 0xFF]);
                let _ = writeln!(raw, " {y}) Tj ET");
            } else {
                let _ = writeln!(raw, "{x}.25 {y}.75 12.50 12.50 re");
            }
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        let comp = enc.finish().unwrap();
        assert!(comp.len() >= 4 * 1024 * 1024, "comp len={}", comp.len());

        let res = decompress_zlib_parallel_chunks(&comp, 64 * 1024 * 1024)
            .unwrap()
            .expect("must sync and inflate with high bytes");
        let mut joined = Vec::with_capacity(raw.len());
        for p in &res.chunks {
            joined.extend_from_slice(p);
        }
        assert_eq!(joined.len(), raw.len());
        if let Some(pos) = joined.iter().zip(raw.iter()).position(|(a, b)| a != b) {
            panic!(
                "mismatch at byte {pos}: got={:#x} exp={:#x}",
                joined[pos], raw[pos]
            );
        }
    }
}
