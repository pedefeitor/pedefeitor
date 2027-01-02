use bytemuck::{Pod, Zeroable};
use flate2::read::ZlibDecoder;
use pedefeitor_core::{Atom, ObjId, PdfError, RenderLimits, RepairFlags, Result};
use std::io::Read;
use std::sync::Arc;

/// Flat 64-bit packed XRef entry (zero hash tables, indexed directly by `ObjId`).
///
/// Layout:
/// - Bits 63..62 (2 bits): Kind (`00` = Free, `01` = UncompressedOffset, `10` = InObjStm, `11` = Reserved)
/// - Bits 61..16 (46 bits): Byte offset in file (up to 64 TiB) OR container `/ObjStm` `ObjId`
/// - Bits 15..0  (16 bits): Generation number (for Kind `01`) OR object index inside `/ObjStm` (for Kind `10`)
#[repr(transparent)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct XRefEntry(pub u64);

#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum XRefKind {
    Free = 0,
    Uncompressed = 1,
    InObjStm = 2,
    Reserved = 3,
}

impl XRefEntry {
    pub const FREE: Self = Self(0);
    const KIND_SHIFT: u32 = 62;
    const PAYLOAD_SHIFT: u32 = 16;
    const PAYLOAD_MASK: u64 = (1u64 << 46) - 1;
    const AUX_MASK: u64 = 0xFFFF;

    #[inline]
    pub const fn uncompressed(offset: u64, generation: u16) -> Self {
        Self(
            ((XRefKind::Uncompressed as u64) << Self::KIND_SHIFT)
                | ((offset & Self::PAYLOAD_MASK) << Self::PAYLOAD_SHIFT)
                | (generation as u64),
        )
    }

    #[inline]
    pub const fn in_obj_stm(obj_stm_id: u32, index_in_stm: u16) -> Self {
        Self(
            ((XRefKind::InObjStm as u64) << Self::KIND_SHIFT)
                | (((obj_stm_id as u64) & Self::PAYLOAD_MASK) << Self::PAYLOAD_SHIFT)
                | (index_in_stm as u64),
        )
    }

    /// Explicitly deleted/free entry (`f` or XRef stream type `0`) recorded in a newer revision.
    /// Uses `XRefKind::Reserved` (`0b11`) so `is_unset()` stays `false` (blocking older `/Prev`
    /// revisions from resurrecting deleted objects) while `is_free()` returns `true`!
    #[inline]
    pub const fn explicit_free(next_free_obj: u64, generation: u16) -> Self {
        Self(
            ((XRefKind::Reserved as u64) << Self::KIND_SHIFT)
                | ((next_free_obj & Self::PAYLOAD_MASK) << Self::PAYLOAD_SHIFT)
                | (generation as u64),
        )
    }

    #[inline]
    pub const fn kind(self) -> XRefKind {
        match (self.0 >> Self::KIND_SHIFT) & 0b11 {
            0 => XRefKind::Free,
            1 => XRefKind::Uncompressed,
            2 => XRefKind::InObjStm,
            _ => XRefKind::Reserved,
        }
    }

    /// True ONLY when no revision has populated this slot yet (`Kind == 00`).
    #[inline]
    pub const fn is_unset(self) -> bool {
        (self.0 >> Self::KIND_SHIFT) == 0
    }

    /// True when this slot is unset (`Kind == 00`) OR explicitly marked free (`Kind == 11`).
    #[inline]
    pub const fn is_free(self) -> bool {
        let k = (self.0 >> Self::KIND_SHIFT) & 0b11;
        k == 0 || k == 3
    }

    /// Byte offset in file (Kind 01) or `/ObjStm` object ID (Kind 10).
    #[inline]
    pub const fn payload(self) -> u64 {
        (self.0 >> Self::PAYLOAD_SHIFT) & Self::PAYLOAD_MASK
    }

    /// Generation number (Kind 01) or index inside `/ObjStm` (Kind 10).
    #[inline]
    pub const fn aux(self) -> u16 {
        (self.0 & Self::AUX_MASK) as u16
    }
}

/// Zero-expansion on-demand `/XRef` stream lookup table for massive PDFs (> 256k objects,
/// e.g. 1,000,000-page documents). Performs O(log subsections) / O(1) direct byte-slice decoding
/// without materializing millions of `XRefEntry` structs upfront!
#[derive(Debug, Clone)]
pub struct LazyXRefStream {
    pub data: Arc<Vec<u8>>,
    pub w: [u8; 3],
    pub entry_size: u8,
    /// Sorted list of `(first_id, count, byte_offset_in_data)` subsections.
    pub subsections: Vec<(u32, u32, usize)>,
}

impl LazyXRefStream {
    #[inline]
    pub fn lookup(&self, id: ObjId) -> Option<XRefEntry> {
        let target = id.0;
        // Binary search or tiny linear scan over subsections (usually 1-4 subsections).
        let sub = if self.subsections.len() <= 8 {
            self.subsections
                .iter()
                .find(|&&(first, count, _)| target >= first && target < first.saturating_add(count))
        } else {
            let idx = self
                .subsections
                .partition_point(|&(first, _, _)| first <= target);
            if idx == 0 {
                None
            } else {
                let cand = &self.subsections[idx - 1];
                if target < cand.0.saturating_add(cand.1) {
                    Some(cand)
                } else {
                    None
                }
            }
        }?;
        let es = self.entry_size as usize;
        let pos = sub.2.checked_add((target - sub.0) as usize * es)?;
        if pos + es > self.data.len() {
            return None;
        }
        let w0 = self.w[0] as usize;
        let w1 = self.w[1] as usize;
        let w2 = self.w[2] as usize;
        let slice = &self.data[pos..pos + es];
        let f0 = if w0 == 0 {
            1u64
        } else {
            read_be_u64_inline(&slice[..w0])
        };
        let f1 = read_be_u64_inline(&slice[w0..w0 + w1]);
        let f2 = read_be_u64_inline(&slice[w0 + w1..w0 + w1 + w2]);
        match f0 {
            1 if f1 > 0 => Some(XRefEntry::uncompressed(f1, f2 as u16)),
            2 => u32::try_from(f1)
                .ok()
                .map(|stm_id| XRefEntry::in_obj_stm(stm_id, f2 as u16)),
            _ => Some(XRefEntry::explicit_free(f1, f2 as u16)),
        }
    }
}

#[inline(always)]
fn read_be_u64_inline(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes {
        v = (v << 8) | (b as u64);
    }
    v
}

/// Flat contiguous XRef table indexed directly by `ObjId(u32)` — zero hash maps,
/// plus optional `LazyXRefStream` tiers for multi-million-object PDFs.
#[derive(Debug, Clone)]
pub struct XRefTable {
    pub entries: Vec<XRefEntry>,
    /// Lazy `/XRef` streams ordered newest-first (checked when `entries` has no entry).
    pub lazy_streams: Vec<LazyXRefStream>,
    pub root_id: Option<ObjId>,
    pub encrypt_id: Option<ObjId>,
    pub info_id: Option<ObjId>,
    /// First element of trailer `/ID [ <id0> <id1> ]` (needed for Standard PDF encryption).
    pub file_id_0: Option<Vec<u8>>,
    pub used_linear_fallback: bool,
    /// Bitmask of lenient repair heuristics triggered during opening/parsing.
    pub repair_flags: RepairFlags,
    /// Whether any classic `xref` trailer contained a hybrid `/XRefStm` pointer (deprecated in PDF 2.0).
    pub has_hybrid_xref_stm: bool,
}

impl XRefTable {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            lazy_streams: Vec::new(),
            root_id: None,
            encrypt_id: None,
            info_id: None,
            file_id_0: None,
            used_linear_fallback: false,
            repair_flags: RepairFlags::NONE,
            has_hybrid_xref_stm: false,
        }
    }

    #[inline]
    pub fn get(&self, id: ObjId) -> Option<XRefEntry> {
        if let Some(&e) = self.entries.get(id.0 as usize)
            && !e.is_unset()
        {
            return if e.is_free() { None } else { Some(e) };
        }
        for ls in &self.lazy_streams {
            if let Some(e) = ls.lookup(id) {
                return if e.is_free() { None } else { Some(e) };
            }
        }
        None
    }

    /// Return all active (`Uncompressed` / `InObjStm`) entries sorted ascending by `ObjId`
    /// (for canonical `oracle-ir/v1` `active_xref` export).
    pub fn active_entries_sorted(&self) -> Vec<(u32, XRefEntry)> {
        let mut out = Vec::new();
        if self.lazy_streams.is_empty() {
            for (id, &e) in self.entries.iter().enumerate() {
                if !e.is_free() {
                    out.push((id as u32, e));
                }
            }
            return out;
        }
        let max_id = self.total_entries_len();
        for id in 0..max_id {
            if let Some(e) = self.get(ObjId(id as u32)) {
                out.push((id as u32, e));
            }
        }
        out
    }

    /// Approximate total indexed object IDs across eager and lazy XRef tables.
    pub fn total_entries_len(&self) -> usize {
        let mut max_id = self.entries.len();
        for ls in &self.lazy_streams {
            for &(first, count, _) in &ls.subsections {
                max_id = max_id.max((first as usize).saturating_add(count as usize));
            }
        }
        max_id
    }

    /// Insert entry only if no newer revision has populated this slot (preserving both newer
    /// in-use definitions and newer explicit free deletions).
    #[inline]
    pub fn set_if_empty(&mut self, id: u32, entry: XRefEntry, limits: &RenderLimits) -> Result<()> {
        let idx = id as usize;
        if idx >= limits.max_xref_entries {
            return Err(PdfError::LimitExceeded("max_xref_entries"));
        }
        if idx >= self.entries.len() {
            self.entries.resize(idx + 1, XRefEntry::FREE);
        }
        if self.entries[idx].is_unset() {
            self.entries[idx] = entry;
        }
        Ok(())
    }

    /// Overwrite entry unconditionally (used by forward linear SIMD scan where later objects override earlier).
    #[inline]
    pub fn set_overwrite(
        &mut self,
        id: u32,
        entry: XRefEntry,
        limits: &RenderLimits,
    ) -> Result<()> {
        let idx = id as usize;
        if idx >= limits.max_xref_entries {
            return Err(PdfError::LimitExceeded("max_xref_entries"));
        }
        if idx >= self.entries.len() {
            self.entries.resize(idx + 1, XRefEntry::FREE);
        }
        self.entries[idx] = entry;
        Ok(())
    }
}

impl Default for XRefTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Minimal filter parameters needed to decompress `/XRef` streams and `/ObjStm` streams in Stage 1.
#[derive(Debug, Copy, Clone, Default)]
pub struct PredictorParams {
    pub predictor: u32,
    pub colors: u32,
    pub bits_per_component: u32,
    pub columns: u32,
}

/// Pluggable stream decompressor for `/XRef` and `/ObjStm` streams.
/// Stage 1 ships `BasicFlateDecompressor`; Stage 2 (`pedefeitor-codec`) implements full filter chains.
pub trait StreamDecompressor: Sync {
    fn decode_stream(
        &self,
        filters: &[Atom],
        parms: &PredictorParams,
        raw: &[u8],
        max_bytes: usize,
    ) -> Result<Vec<u8>>;
}

/// Built-in Stage 1 decompressor handling raw, `FlateDecode` (`zlib-rs`), and PNG/TIFF predictors
/// required to read PDF 1.5+ `/XRef` streams and `/ObjStm` object streams.
#[derive(Debug, Copy, Clone, Default)]
pub struct BasicFlateDecompressor;

impl StreamDecompressor for BasicFlateDecompressor {
    fn decode_stream(
        &self,
        filters: &[Atom],
        parms: &PredictorParams,
        raw: &[u8],
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        if filters.is_empty() {
            if raw.len() > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            return Ok(raw.to_vec());
        }
        let mut cur = raw.to_vec();
        for &f in filters {
            match f {
                Atom::FLATE_DECODE | Atom::FL => {
                    cur = decompress_flate_bounded(&cur, max_bytes)?;
                    if parms.predictor >= 2 {
                        cur = apply_predictor_scalar(&cur, parms, max_bytes)?;
                    }
                }
                Atom::ASCII_HEX_DECODE | Atom::AHX => {
                    cur = crate::arena::decode_hex_string(&cur);
                }
                other => {
                    return Err(PdfError::Codec {
                        filter: other
                            .static_name()
                            .and_then(|s| core::str::from_utf8(s).ok())
                            .unwrap_or("unknown"),
                        msg: "filter requires Stage 2 pedefeitor-codec".to_string(),
                    });
                }
            }
        }
        Ok(cur)
    }
}

/// Strict RFC 1950 zlib decompressor (zero whitespace stripping, zero truncated-trailer or
/// raw-DEFLATE recovery) used by `--strict-iso` / `oracle-ir/v1`.
pub fn decompress_flate_bounded_strict(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    if input.len() < 6 {
        return Err(PdfError::Codec {
            filter: "FlateDecode",
            msg: "truncated RFC 1950 zlib stream".to_string(),
        });
    }
    let cmf = input[0] as u16;
    let flg = input[1] as u16;
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 || ((cmf * 256 + flg) % 31) != 0 || (flg & 0x20) != 0 {
        return Err(PdfError::Codec {
            filter: "FlateDecode",
            msg: "invalid RFC 1950 zlib header".to_string(),
        });
    }
    let mut decoder = ZlibDecoder::new(input);
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(max_bytes.min(1 << 20)));
    let mut buf = [0u8; 8192];
    loop {
        match decoder.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    return Err(PdfError::LimitExceeded("max_stream_bytes"));
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(e) => {
                return Err(PdfError::Codec {
                    filter: "FlateDecode",
                    msg: e.to_string(),
                });
            }
        }
    }
    Ok(out)
}

pub fn decompress_flate_bounded(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    // Strip leading whitespace that occasionally precedes zlib headers in real PDFs.
    let trimmed = input
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
        .map_or(input, |i| &input[i..]);
    let mut decoder = ZlibDecoder::new(trimmed);
    let mut out = Vec::with_capacity(trimmed.len().saturating_mul(2).min(max_bytes.min(1 << 20)));
    let mut buf = [0u8; 8192];
    loop {
        match decoder.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    return Err(PdfError::LimitExceeded("max_stream_bytes"));
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(_) if !out.is_empty() => {
                // Tolerate truncated zlib trailer if payload already decoded (common in real PDFs).
                break;
            }
            Err(e) => {
                // Try raw deflate fallback if zlib wrapper was malformed.
                let mut raw_dec = flate2::read::DeflateDecoder::new(trimmed);
                let mut raw_out = Vec::new();
                let mut ok = true;
                loop {
                    match raw_dec.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            if raw_out.len().saturating_add(n) > max_bytes {
                                return Err(PdfError::LimitExceeded("max_stream_bytes"));
                            }
                            raw_out.extend_from_slice(&buf[..n]);
                        }
                        Err(_) => {
                            if raw_out.is_empty() {
                                ok = false;
                            }
                            break;
                        }
                    }
                }
                if ok && !raw_out.is_empty() {
                    return Ok(raw_out);
                }
                return Err(PdfError::Codec {
                    filter: "FlateDecode",
                    msg: e.to_string(),
                });
            }
        }
    }
    Ok(out)
}

/// Scalar PNG (10..=15) & TIFF (2) predictor reversal used for Stage 1 XRef/ObjStm streams.
pub fn apply_predictor_scalar(
    data: &[u8],
    parms: &PredictorParams,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let pred = parms.predictor;
    if pred <= 1 {
        return Ok(data.to_vec());
    }
    let colors = parms.colors.max(1) as usize;
    let bpc = parms.bits_per_component.max(1) as usize;
    let columns = parms.columns.max(1) as usize;
    let bpp = (colors * bpc).div_ceil(8).max(1);
    let row_bytes = (columns * colors * bpc).div_ceil(8);
    if row_bytes == 0 {
        return Ok(Vec::new());
    }

    if pred == 2 {
        // TIFF Predictor 2 (horizontal differencing, 8-bit fast path)
        if bpc != 8 {
            return Ok(data.to_vec());
        }
        let mut out = data.to_vec();
        for row in out.chunks_mut(row_bytes) {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        return Ok(out);
    }

    if (10..=15).contains(&pred) {
        let stride = row_bytes + 1;
        let rows = data.len() / stride;
        let out_len = rows.saturating_mul(row_bytes);
        if out_len > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let mut out = vec![0u8; out_len];
        for r in 0..rows {
            let src_row = &data[r * stride..(r + 1) * stride];
            let filter = src_row[0];
            let src = &src_row[1..];
            let (prev_slice, cur_slice) = out.split_at_mut(r * row_bytes);
            let cur = &mut cur_slice[..row_bytes];
            let prev: &[u8] = if r > 0 {
                &prev_slice[(r - 1) * row_bytes..r * row_bytes]
            } else {
                &[]
            };
            match filter {
                0 => cur.copy_from_slice(src),
                1 => {
                    for i in 0..row_bytes {
                        let left = if i >= bpp { cur[i - bpp] } else { 0 };
                        cur[i] = src[i].wrapping_add(left);
                    }
                }
                2 => {
                    for i in 0..row_bytes {
                        let up = prev.get(i).copied().unwrap_or(0);
                        cur[i] = src[i].wrapping_add(up);
                    }
                }
                3 => {
                    for i in 0..row_bytes {
                        let left = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                        let up = prev.get(i).copied().unwrap_or(0) as u16;
                        cur[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
                    }
                }
                4 => {
                    for i in 0..row_bytes {
                        let a = if i >= bpp { cur[i - bpp] as i32 } else { 0 };
                        let b = prev.get(i).copied().unwrap_or(0) as i32;
                        let c = if i >= bpp {
                            prev.get(i - bpp).copied().unwrap_or(0) as i32
                        } else {
                            0
                        };
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        let pr = if pa <= pb && pa <= pc {
                            a
                        } else if pb <= pc {
                            b
                        } else {
                            c
                        };
                        cur[i] = src[i].wrapping_add(pr as u8);
                    }
                }
                _ => cur.copy_from_slice(src),
            }
        }
        return Ok(out);
    }

    Ok(data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xref_entry_bit_packing() {
        let u = XRefEntry::uncompressed(0x1234_5678_9ABC, 42);
        assert_eq!(u.kind(), XRefKind::Uncompressed);
        assert_eq!(u.payload(), 0x1234_5678_9ABC);
        assert_eq!(u.aux(), 42);

        let s = XRefEntry::in_obj_stm(987_654, 123);
        assert_eq!(s.kind(), XRefKind::InObjStm);
        assert_eq!(s.payload(), 987_654);
        assert_eq!(s.aux(), 123);

        assert!(XRefEntry::FREE.is_free());
        assert_eq!(core::mem::size_of::<XRefEntry>(), 8);
    }

    #[test]
    fn lazy_xref_stream_lookup_matches_packed_entries() {
        // W = [1, 4, 2], entry_size = 7: id 10 = Uncompressed(0x12345, gen=2), id 11 = InObjStm(99, idx=7)
        let mut raw = Vec::new();
        raw.extend_from_slice(&[1, 0x00, 0x01, 0x23, 0x45, 0x00, 0x02]);
        raw.extend_from_slice(&[2, 0x00, 0x00, 0x00, 99, 0x00, 0x07]);
        let mut tbl = XRefTable::new();
        tbl.lazy_streams.push(LazyXRefStream {
            data: Arc::new(raw),
            w: [1, 4, 2],
            entry_size: 7,
            subsections: vec![(10, 2, 0)],
        });
        assert_eq!(tbl.get(ObjId(9)), None);
        assert_eq!(
            tbl.get(ObjId(10)),
            Some(XRefEntry::uncompressed(0x12345, 2))
        );
        assert_eq!(tbl.get(ObjId(11)), Some(XRefEntry::in_obj_stm(99, 7)));
        assert_eq!(tbl.get(ObjId(12)), None);
    }
}
