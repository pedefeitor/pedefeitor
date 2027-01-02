use std::sync::Arc;

use bumpalo::Bump;
use pedefeitor_core::{Atom, AtomInterner, ObjRef, PdfError, Result, Span};

/// Tag discriminating a zero-copy arena `RawVal`.
#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ValTag {
    Null = 0,
    Bool = 1,
    Int = 2,
    Real = 3,
    Name = 4,
    LitStr = 5,
    HexStr = 6,
    Ref = 7,
    Array = 8,
    Dict = 9,
    Stream = 10,
    /// Already-decoded raw byte string (e.g. decrypted PDF string stored in arena buffer).
    RawStr = 11,
}

/// Compact 12-byte, `Copy`, zero-heap-allocation PDF value stored inside a `ParseArena`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RawVal {
    pub tag: ValTag,
    pub flags: u8,
    pub aux: u16,
    pub p0: u32,
    pub p1: u32,
}

/// Sorted dictionary key-value pair: **strictly 16 bytes** so 4 entries fit in one 64-byte L1 cache line.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DictEntry {
    pub key: Atom,
    pub val: RawVal,
}

const _: () = {
    assert!(core::mem::size_of::<RawVal>() == 12);
    assert!(core::mem::size_of::<DictEntry>() == 16);
};

/// Handle to a sorted slice of `DictEntry` stored in `ParseArena`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct DictRef {
    pub start: u32,
    pub len: u32,
}

/// Handle to a slice of `RawVal` stored in `ParseArena`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct ArrayRef {
    pub start: u32,
    pub len: u32,
}

/// Metadata for a PDF stream stored in `ParseArena` (64-bit zero-copy byte range into source or arena buffer).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct StreamMeta {
    pub dict: DictRef,
    pub data_offset: u64,
    pub data_len: u64,
    pub buf_id: u16,
}

impl StreamMeta {
    #[inline]
    pub fn from_range(dict: DictRef, start: usize, end: usize, buf_id: u16) -> Result<Self> {
        if end < start {
            return Err(PdfError::Syntax {
                offset: start,
                msg: "inverted stream byte range",
            });
        }
        Ok(Self {
            dict,
            data_offset: start as u64,
            data_len: (end - start) as u64,
            buf_id,
        })
    }
}

impl RawVal {
    pub const NULL: Self = Self {
        tag: ValTag::Null,
        flags: 0,
        aux: 0,
        p0: 0,
        p1: 0,
    };

    #[inline]
    pub const fn bool(v: bool) -> Self {
        Self {
            tag: ValTag::Bool,
            flags: 0,
            aux: 0,
            p0: v as u32,
            p1: 0,
        }
    }

    #[inline]
    pub const fn int(v: i64) -> Self {
        let bits = v as u64;
        Self {
            tag: ValTag::Int,
            flags: 0,
            aux: 0,
            p0: bits as u32,
            p1: (bits >> 32) as u32,
        }
    }

    #[inline]
    pub fn real(v: f64) -> Self {
        let bits = v.to_bits();
        Self {
            tag: ValTag::Real,
            flags: 0,
            aux: 0,
            p0: bits as u32,
            p1: (bits >> 32) as u32,
        }
    }

    #[inline]
    pub const fn name(atom: Atom, span: Span) -> Self {
        Self {
            tag: ValTag::Name,
            flags: 0,
            aux: atom.0,
            p0: span.offset,
            p1: span.len,
        }
    }

    #[inline]
    pub const fn lit_str(buf_id: u16, span: Span) -> Self {
        Self {
            tag: ValTag::LitStr,
            flags: 0,
            aux: buf_id,
            p0: span.offset,
            p1: span.len,
        }
    }

    #[inline]
    pub const fn hex_str(buf_id: u16, span: Span) -> Self {
        Self {
            tag: ValTag::HexStr,
            flags: 0,
            aux: buf_id,
            p0: span.offset,
            p1: span.len,
        }
    }

    #[inline]
    pub const fn raw_str(buf_id: u16, span: Span) -> Self {
        Self {
            tag: ValTag::RawStr,
            flags: 0,
            aux: buf_id,
            p0: span.offset,
            p1: span.len,
        }
    }

    #[inline]
    pub const fn reference(r: ObjRef) -> Self {
        Self {
            tag: ValTag::Ref,
            flags: 0,
            aux: r.generation,
            p0: r.id,
            p1: 0,
        }
    }

    #[inline]
    pub const fn array(a: ArrayRef) -> Self {
        Self {
            tag: ValTag::Array,
            flags: 0,
            aux: 0,
            p0: a.start,
            p1: a.len,
        }
    }

    #[inline]
    pub const fn dict(d: DictRef) -> Self {
        Self {
            tag: ValTag::Dict,
            flags: 0,
            aux: 0,
            p0: d.start,
            p1: d.len,
        }
    }

    #[inline]
    pub const fn stream(idx: u32) -> Self {
        Self {
            tag: ValTag::Stream,
            flags: 0,
            aux: 0,
            p0: idx,
            p1: 0,
        }
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        if matches!(self.tag, ValTag::Bool) {
            Some(self.p0 != 0)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_i64(self) -> Option<i64> {
        if matches!(self.tag, ValTag::Int) {
            Some(((self.p1 as u64) << 32 | (self.p0 as u64)) as i64)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_f64(self) -> Option<f64> {
        match self.tag {
            ValTag::Int => self.as_i64().map(|v| v as f64),
            ValTag::Real => Some(f64::from_bits(((self.p1 as u64) << 32) | (self.p0 as u64))),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32(self) -> Option<f32> {
        self.as_f64().map(|v| v as f32)
    }

    #[inline]
    pub const fn as_atom(self) -> Option<Atom> {
        if matches!(self.tag, ValTag::Name) {
            Some(Atom(self.aux))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_ref(self) -> Option<ObjRef> {
        if matches!(self.tag, ValTag::Ref) {
            Some(ObjRef::new(self.p0, self.aux))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_array(self) -> Option<ArrayRef> {
        if matches!(self.tag, ValTag::Array) {
            Some(ArrayRef {
                start: self.p0,
                len: self.p1,
            })
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_dict(self) -> Option<DictRef> {
        if matches!(self.tag, ValTag::Dict) {
            Some(DictRef {
                start: self.p0,
                len: self.p1,
            })
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_stream_idx(self) -> Option<u32> {
        if matches!(self.tag, ValTag::Stream) {
            Some(self.p0)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_str_span(self) -> Option<(u16, Span, bool)> {
        match self.tag {
            ValTag::LitStr => Some((self.aux, Span::new(self.p0, self.p1), false)),
            ValTag::HexStr => Some((self.aux, Span::new(self.p0, self.p1), true)),
            _ => None,
        }
    }
}

/// Per-task arena storing all zero-copy PDF values, sorted dictionaries, arrays,
/// dynamic atoms, and unpacked `/ObjStm` buffers inside a single `bumpalo::Bump`.
pub struct ParseArena<'bump> {
    pub bump: &'bump Bump,
    pub interner: AtomInterner<'bump>,
    dict_entries: bumpalo::collections::Vec<'bump, DictEntry>,
    array_items: bumpalo::collections::Vec<'bump, RawVal>,
    streams: bumpalo::collections::Vec<'bump, StreamMeta>,
    /// Buffer 0 is always the main PDF slice (not stored here); buffer `k >= 1` is at `extra_buffers[k - 1]`.
    extra_buffers: bumpalo::collections::Vec<'bump, &'bump [u8]>,
    /// Zero-copy shared `Arc<Vec<u8>>` buffers (e.g. persistent LRU `/ObjStm` payloads) indexed via
    /// `buf_id >= SHARED_BUF_BASE`. Avoids memcpy when reusing unpacked `/ObjStm`s across arenas!
    shared_buffers: Vec<Arc<Vec<u8>>>,
}

const SHARED_BUF_BASE: u16 = 0x8000;

impl<'bump> ParseArena<'bump> {
    pub fn new(bump: &'bump Bump) -> Self {
        Self {
            bump,
            interner: AtomInterner::new(bump),
            dict_entries: bumpalo::collections::Vec::with_capacity_in(512, bump),
            array_items: bumpalo::collections::Vec::with_capacity_in(512, bump),
            streams: bumpalo::collections::Vec::with_capacity_in(64, bump),
            extra_buffers: bumpalo::collections::Vec::with_capacity_in(8, bump),
            shared_buffers: Vec::new(),
        }
    }

    #[inline]
    pub fn intern(&mut self, name: &[u8]) -> Atom {
        self.interner.intern(name)
    }

    #[inline]
    pub fn atom_name(&self, atom: Atom) -> Option<&[u8]> {
        self.interner.resolve(atom)
    }

    /// Register a decompressed byte buffer inside the bump arena and return its `buf_id` (`1..0x8000`).
    pub fn alloc_buffer(&mut self, bytes: &[u8]) -> Result<u16> {
        let idx = self.extra_buffers.len() + 1;
        if idx >= SHARED_BUF_BASE as usize {
            return Err(PdfError::LimitExceeded(
                "too many unpacked ObjStm buffers in arena",
            ));
        }
        let slice = self.bump.alloc_slice_copy(bytes);
        self.extra_buffers.push(slice);
        Ok(idx as u16)
    }

    /// Attach a shared `Arc<Vec<u8>>` buffer in O(1) without copying its bytes.
    /// Reuses an existing `buf_id` if the same `Arc` pointer is already registered.
    pub fn attach_shared_buffer(&mut self, buf: Arc<Vec<u8>>) -> Result<u16> {
        let ptr = Arc::as_ptr(&buf);
        if let Some(pos) = self
            .shared_buffers
            .iter()
            .position(|b| Arc::as_ptr(b) == ptr)
        {
            return Ok(SHARED_BUF_BASE + pos as u16);
        }
        let pos = self.shared_buffers.len();
        if pos >= 0x7FFE {
            return Err(PdfError::LimitExceeded(
                "too many shared ObjStm buffers in arena",
            ));
        }
        self.shared_buffers.push(buf);
        Ok(SHARED_BUF_BASE + pos as u16)
    }

    #[inline]
    pub fn buffer_slice<'a>(&'a self, main_pdf: &'a [u8], buf_id: u16) -> Result<&'a [u8]> {
        if buf_id == 0 {
            Ok(main_pdf)
        } else if buf_id >= SHARED_BUF_BASE {
            self.shared_buffers
                .get((buf_id - SHARED_BUF_BASE) as usize)
                .map(|v| v.as_slice())
                .ok_or(PdfError::Syntax {
                    offset: 0,
                    msg: "invalid shared arena buffer id",
                })
        } else {
            self.extra_buffers
                .get((buf_id - 1) as usize)
                .copied()
                .ok_or(PdfError::Syntax {
                    offset: 0,
                    msg: "invalid arena buffer id",
                })
        }
    }

    /// Resolve a `(buf_id, Span)` into a zero-copy byte slice.
    #[inline]
    pub fn resolve_span<'a>(
        &'a self,
        main_pdf: &'a [u8],
        buf_id: u16,
        span: Span,
    ) -> Result<&'a [u8]> {
        let buf = self.buffer_slice(main_pdf, buf_id)?;
        span.slice(buf)
    }

    /// Resolve a 64-bit `StreamMeta` byte range into a zero-copy byte slice (supports > 4 GiB files).
    #[inline]
    pub fn resolve_stream<'a>(&'a self, main_pdf: &'a [u8], meta: StreamMeta) -> Result<&'a [u8]> {
        let buf = self.buffer_slice(main_pdf, meta.buf_id)?;
        let start = usize::try_from(meta.data_offset).map_err(|_| PdfError::Syntax {
            offset: usize::MAX,
            msg: "stream offset exceeds address space",
        })?;
        let len = usize::try_from(meta.data_len).map_err(|_| PdfError::Syntax {
            offset: start,
            msg: "stream len exceeds address space",
        })?;
        let end = start.checked_add(len).ok_or(PdfError::Syntax {
            offset: start,
            msg: "stream range overflow",
        })?;
        buf.get(start..end).ok_or(PdfError::Syntax {
            offset: start,
            msg: "stream range out of bounds",
        })
    }

    #[inline]
    pub(crate) fn extra_buffer_raw(&self, idx: usize) -> Option<&'bump [u8]> {
        self.extra_buffers.get(idx).copied()
    }

    #[inline]
    pub fn push_array(&mut self, items: &[RawVal]) -> Result<ArrayRef> {
        const MAX_ARENA_ARRAY_ITEMS: usize = 8_000_000;
        if self.array_items.len().saturating_add(items.len()) > MAX_ARENA_ARRAY_ITEMS {
            return Err(PdfError::LimitExceeded("arena array pool budget exceeded"));
        }
        let start = u32::try_from(self.array_items.len())
            .map_err(|_| PdfError::LimitExceeded("arena array pool overflow"))?;
        let len = u32::try_from(items.len())
            .map_err(|_| PdfError::LimitExceeded("array len overflow"))?;
        self.array_items.extend_from_slice(items);
        Ok(ArrayRef { start, len })
    }

    /// Store a dictionary as a sorted `&[DictEntry]` slice (16 bytes per entry).
    /// Duplicate keys follow PDF spec convention (last entry wins).
    pub fn push_dict(&mut self, entries: &mut [DictEntry]) -> Result<DictRef> {
        // Stable sort by Atom so later duplicate keys stay after earlier ones.
        if entries.len() > 1 {
            // Insertion sort for small dicts (<= 16 entries, fits in 4 cache lines); std sort for larger.
            if entries.len() <= 16 {
                for i in 1..entries.len() {
                    let cur = entries[i];
                    let mut j = i;
                    while j > 0 && entries[j - 1].key > cur.key {
                        entries[j] = entries[j - 1];
                        j -= 1;
                    }
                    entries[j] = cur;
                }
            } else {
                entries.sort_by_key(|e| e.key);
            }
        }

        // Deduplicate in-place, keeping the last value for duplicate keys.
        let mut unique_len = 0usize;
        for i in 0..entries.len() {
            if unique_len > 0 && entries[unique_len - 1].key == entries[i].key {
                entries[unique_len - 1] = entries[i];
            } else {
                entries[unique_len] = entries[i];
                unique_len += 1;
            }
        }

        const MAX_ARENA_DICT_ENTRIES: usize = 4_000_000;
        if self.dict_entries.len().saturating_add(unique_len) > MAX_ARENA_DICT_ENTRIES {
            return Err(PdfError::LimitExceeded("arena dict pool budget exceeded"));
        }
        let start = u32::try_from(self.dict_entries.len())
            .map_err(|_| PdfError::LimitExceeded("arena dict pool overflow"))?;
        let len =
            u32::try_from(unique_len).map_err(|_| PdfError::LimitExceeded("dict len overflow"))?;
        self.dict_entries.extend_from_slice(&entries[..unique_len]);
        Ok(DictRef { start, len })
    }

    #[inline]
    pub fn push_stream(&mut self, meta: StreamMeta) -> Result<u32> {
        let idx = u32::try_from(self.streams.len())
            .map_err(|_| PdfError::LimitExceeded("arena stream pool overflow"))?;
        self.streams.push(meta);
        Ok(idx)
    }

    #[inline]
    pub fn array_slice(&self, a: ArrayRef) -> &[RawVal] {
        let s = a.start as usize;
        let e = s.saturating_add(a.len as usize);
        self.array_items.get(s..e).unwrap_or(&[])
    }

    #[inline]
    pub fn array_set(&mut self, a: ArrayRef, idx: usize, val: RawVal) {
        let pos = (a.start as usize).saturating_add(idx);
        if idx < a.len as usize && pos < self.array_items.len() {
            self.array_items[pos] = val;
        }
    }

    #[inline]
    pub fn dict_slice(&self, d: DictRef) -> &[DictEntry] {
        let s = d.start as usize;
        let e = s.saturating_add(d.len as usize);
        self.dict_entries.get(s..e).unwrap_or(&[])
    }

    #[inline]
    pub fn dict_set_val(&mut self, d: DictRef, idx: usize, val: RawVal) {
        let pos = (d.start as usize).saturating_add(idx);
        if idx < d.len as usize && pos < self.dict_entries.len() {
            self.dict_entries[pos].val = val;
        }
    }

    #[inline]
    pub fn stream_meta(&self, idx: u32) -> Option<StreamMeta> {
        self.streams.get(idx as usize).copied()
    }

    /// L1-friendly dictionary lookup: linear scan for `len <= 16`, binary search for `len > 16`.
    #[inline]
    pub fn dict_get(&self, d: DictRef, key: Atom) -> Option<RawVal> {
        let slice = self.dict_slice(d);
        if slice.len() <= 16 {
            for e in slice {
                if e.key == key {
                    return Some(e.val);
                }
            }
            None
        } else {
            slice
                .binary_search_by_key(&key, |e| e.key)
                .ok()
                .map(|idx| slice[idx].val)
        }
    }

    /// Decode a PDF literal, hex, or already-decrypted raw string `RawVal` into raw bytes.
    pub fn decode_string<'a>(&'a self, main_pdf: &'a [u8], val: RawVal) -> Result<Vec<u8>> {
        if matches!(val.tag, ValTag::RawStr) {
            let raw = self.resolve_span(main_pdf, val.aux, Span::new(val.p0, val.p1))?;
            return Ok(raw.to_vec());
        }
        let (buf_id, span, is_hex) = val.as_str_span().ok_or(PdfError::Syntax {
            offset: 0,
            msg: "expected PDF string",
        })?;
        let raw = self.resolve_span(main_pdf, buf_id, span)?;
        if is_hex {
            Ok(decode_hex_string(raw))
        } else {
            Ok(decode_lit_string(raw))
        }
    }
}

/// Unescape a PDF name (`#XX` hex escape sequences) into a scratch buffer.
pub fn decode_pdf_name<'a>(raw: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    if !raw.contains(&b'#') {
        return raw;
    }
    scratch.clear();
    scratch.reserve(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'#'
            && i + 2 < raw.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(raw[i + 1]), hex_nibble(raw[i + 2]))
        {
            scratch.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        scratch.push(raw[i]);
        i += 1;
    }
    scratch.as_slice()
}

/// Strict ISO 32000-1/2 §7.3.5 PDF name unescaper: every `#` MUST be followed by two hex
/// digits and `#00` (NUL) is forbidden.
pub fn decode_pdf_name_strict<'a>(raw: &'a [u8], scratch: &'a mut Vec<u8>) -> Result<&'a [u8]> {
    if !raw.contains(&b'#') {
        return Ok(raw);
    }
    scratch.clear();
    scratch.reserve(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'#' {
            if i + 2 >= raw.len() {
                return Err(PdfError::Syntax {
                    offset: i,
                    msg: "truncated #XX hex escape in PDF name",
                });
            }
            let (Some(hi), Some(lo)) = (hex_nibble(raw[i + 1]), hex_nibble(raw[i + 2])) else {
                return Err(PdfError::Syntax {
                    offset: i,
                    msg: "invalid #XX hex escape in PDF name",
                });
            };
            let byte = (hi << 4) | lo;
            if byte == 0 {
                return Err(PdfError::Syntax {
                    offset: i,
                    msg: "NUL byte (#00) forbidden in PDF name",
                });
            }
            scratch.push(byte);
            i += 3;
            continue;
        }
        scratch.push(raw[i]);
        i += 1;
    }
    Ok(scratch.as_slice())
}

/// Decode the interior bytes of a PDF literal string `(...)` (excluding outer parens).
pub fn decode_lit_string(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        if b == b'\\' {
            i += 1;
            if i >= raw.len() {
                break;
            }
            match raw[i] {
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'(' => out.push(b'('),
                b')' => out.push(b')'),
                b'\\' => out.push(b'\\'),
                b'\r' => {
                    if i + 1 < raw.len() && raw[i + 1] == b'\n' {
                        i += 1;
                    }
                }
                b'\n' => {}
                c @ b'0'..=b'7' => {
                    let mut val = (c - b'0') as u16;
                    if i + 1 < raw.len() && matches!(raw[i + 1], b'0'..=b'7') {
                        i += 1;
                        val = (val << 3) | (raw[i] - b'0') as u16;
                        if i + 1 < raw.len() && matches!(raw[i + 1], b'0'..=b'7') {
                            i += 1;
                            val = (val << 3) | (raw[i] - b'0') as u16;
                        }
                    }
                    out.push((val & 0xFF) as u8);
                }
                other => out.push(other),
            }
            i += 1;
        } else if b == b'\r' {
            // PDF spec 7.3.4.2: unescaped CR or CRLF normalized to LF.
            out.push(b'\n');
            if i + 1 < raw.len() && raw[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    out
}

/// Decode the interior bytes of a PDF hex string `<...>` (excluding `<` and `>`).
pub fn decode_hex_string(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2 + 1);
    let mut hi: Option<u8> = None;
    for &b in raw {
        if let Some(n) = hex_nibble(b) {
            if let Some(h) = hi.take() {
                out.push((h << 4) | n);
            } else {
                hi = Some(n);
            }
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
    out
}

#[inline]
pub const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// ISO 32000-2 Annex D.2 `PDFDocEncoding` mapping for bytes `0x80..=0x9F` (and `0x18..=0x1F`).
/// Bytes `0x00..=0x17`, `0x20..=0x7E`, `0xA1..=0xFF` map directly to their Unicode scalar value
/// (except `0x7F` undefined and `0xAD` U+00AD soft hyphen).
pub fn pdf_doc_encoding_char(b: u8) -> Option<char> {
    let cp: u32 = match b {
        0x18 => 0x02D8, // breve
        0x19 => 0x02C7, // caron
        0x1A => 0x02C6, // circumflex
        0x1B => 0x02D9, // dotaccent
        0x1C => 0x02DD, // hungarumlaut
        0x1D => 0x02DB, // ogonek
        0x1E => 0x02DA, // ring
        0x1F => 0x02DC, // tilde
        0x7F => return None,
        0x80 => 0x2022, // bullet
        0x81 => 0x2020, // dagger
        0x82 => 0x2021, // daggerdbl
        0x83 => 0x2026, // ellipsis
        0x84 => 0x2014, // emdash
        0x85 => 0x2013, // endash
        0x86 => 0x0192, // florin
        0x87 => 0x2044, // fraction
        0x88 => 0x2039, // guilsinglleft
        0x89 => 0x203A, // guilsinglright
        0x8A => 0x2212, // minus
        0x8B => 0x2030, // perthousand
        0x8C => 0x201E, // quotedblbase
        0x8D => 0x201C, // quotedblleft
        0x8E => 0x201D, // quotedblright
        0x8F => 0x2018, // quoteleft
        0x90 => 0x2019, // quoteright
        0x91 => 0x201A, // quotesinglbase
        0x92 => 0x2122, // trademark
        0x93 => 0xFB01, // fi
        0x94 => 0xFB02, // fl
        0x95 => 0x0141, // Lslash
        0x96 => 0x0152, // OE
        0x97 => 0x0160, // Scaron
        0x98 => 0x0178, // Ydieresis
        0x99 => 0x017D, // Zcaron
        0x9A => 0x0131, // dotlessi
        0x9B => 0x0142, // lslash
        0x9C => 0x0153, // oe
        0x9D => 0x0161, // scaron
        0x9E => 0x017E, // zcaron
        0x9F => return None,
        0xA0 => 0x20AC, // Euro
        _ => b as u32,
    };
    char::from_u32(cp)
}

/// ISO 32000-2 §7.9.2.2 3-way PDF text string decoder:
/// - `0xFE 0xFF` prefix -> UTF-16BE (all versions `1.0..=2.0`)
/// - `0xEF 0xBB 0xBF` prefix when `ver >= PdfVersion::V2_0` -> UTF-8
/// - Otherwise -> `PDFDocEncoding` (including `0xEF 0xBB 0xBF` in PDF `<= 1.7`!).
pub fn decode_pdf_text_string(
    ver: pedefeitor_core::PdfVersion,
    raw: &[u8],
    strict: bool,
) -> Result<String> {
    if raw.len() >= 2 && raw[0] == 0xFE && raw[1] == 0xFF {
        let payload = &raw[2..];
        if strict && (payload.len() & 1) != 0 {
            return Err(PdfError::Syntax {
                offset: 0,
                msg: "odd-length UTF-16BE text string",
            });
        }
        let mut units = Vec::with_capacity(payload.len() / 2);
        for &chunk in payload.as_chunks::<2>().0 {
            units.push(u16::from_be_bytes(chunk));
        }
        let mut out = String::with_capacity(units.len());
        for res in char::decode_utf16(units) {
            match res {
                Ok(c) => out.push(c),
                Err(_) if strict => {
                    return Err(PdfError::Syntax {
                        offset: 0,
                        msg: "invalid UTF-16BE surrogate pair in text string",
                    });
                }
                Err(_) => out.push('\u{FFFD}'),
            }
        }
        return Ok(out);
    }

    if ver >= pedefeitor_core::PdfVersion::V2_0
        && raw.len() >= 3
        && raw[0] == 0xEF
        && raw[1] == 0xBB
        && raw[2] == 0xBF
    {
        return match core::str::from_utf8(&raw[3..]) {
            Ok(s) => Ok(s.to_string()),
            Err(_) if strict => Err(PdfError::Syntax {
                offset: 0,
                msg: "invalid UTF-8 sequence in PDF 2.0 text string",
            }),
            Err(_) => Ok(String::from_utf8_lossy(&raw[3..]).into_owned()),
        };
    }

    let mut out = String::with_capacity(raw.len());
    for &b in raw {
        match pdf_doc_encoding_char(b) {
            Some(c) => out.push(c),
            None if strict => {
                return Err(PdfError::Syntax {
                    offset: 0,
                    msg: "undefined byte in PDFDocEncoding text string",
                });
            }
            None => out.push('\u{FFFD}'),
        }
    }
    Ok(out)
}
