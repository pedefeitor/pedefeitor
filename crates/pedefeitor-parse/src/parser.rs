use std::collections::HashMap;
use std::sync::Arc;

use bumpalo::Bump;
use pedefeitor_core::{
    Atom, ObjId, ObjRef, PdfError, PdfStandardPolicy, PdfVersion, RectF32, RenderLimits,
    RepairFlags, Result, Span, StrictnessMode,
};
use smallvec::SmallVec;

use crate::arena::{
    DictEntry, DictRef, ParseArena, RawVal, StreamMeta, ValTag, decode_pdf_name,
    decode_pdf_name_strict, hex_nibble,
};
use crate::crypto::{CryptAlg, SecurityHandler};
use crate::num::{parse_decimal_um_strict, parse_f64_fast, parse_i64_fast};
use crate::simd_lex::{is_pdf_sep, is_pdf_ws, scan_obj_headers_simd};
use crate::xref::{
    BasicFlateDecompressor, LazyXRefStream, PredictorParams, StreamDecompressor, XRefEntry,
    XRefKind, XRefTable,
};

/// Zero-copy cursor over a PDF byte slice (either main file `buf_id == 0` or an unpacked `/ObjStm` buffer).
pub struct Cursor<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    pub buf_id: u16,
}

impl<'a> Cursor<'a> {
    #[inline]
    pub const fn new(data: &'a [u8], pos: usize, buf_id: u16) -> Self {
        Self { data, pos, buf_id }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    /// Skip PDF whitespace and `%...\r?\n` comments.
    #[inline]
    pub fn skip_ws_and_comments(&mut self) {
        let len = self.data.len();
        while self.pos < len {
            let b = self.data[self.pos];
            if is_pdf_ws(b) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while self.pos < len && self.data[self.pos] != b'\n' && self.data[self.pos] != b'\r'
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    /// Read a regular (non-delimiter, non-whitespace) token span.
    #[inline]
    pub fn read_word(&mut self) -> &'a [u8] {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.data.len() && !is_pdf_sep(self.data[self.pos]) {
            self.pos += 1;
        }
        &self.data[start..self.pos]
    }

    /// Parse a single PDF object directly into `arena` without heap AST allocation.
    pub fn parse_value(
        &mut self,
        arena: &mut ParseArena<'_>,
        limits: &RenderLimits,
        depth: u32,
    ) -> Result<RawVal> {
        limits.check_depth(depth, "pdf object nesting")?;
        self.skip_ws_and_comments();
        let Some(b) = self.peek() else {
            return Err(PdfError::Syntax {
                offset: self.pos,
                msg: "unexpected EOF while parsing PDF value",
            });
        };

        match b {
            b'/' => self.parse_name(arena, limits.strictness.is_strict()),
            b'(' => self.parse_lit_string(limits.strictness.is_strict()),
            b'<' => {
                if self.data.get(self.pos + 1) == Some(&b'<') {
                    self.parse_dict(arena, limits, depth + 1)
                } else {
                    self.parse_hex_string(limits.strictness.is_strict())
                }
            }
            b'[' => self.parse_array(arena, limits, depth + 1),
            b'>' | b']' | b')' => Err(PdfError::Syntax {
                offset: self.pos,
                msg: "unexpected closing delimiter",
            }),
            _ => self.parse_primitive_or_ref(limits.strictness.is_strict()),
        }
    }

    fn parse_name(&mut self, arena: &mut ParseArena<'_>, strict: bool) -> Result<RawVal> {
        self.pos += 1; // consume '/'
        let start = self.pos;
        while self.pos < self.data.len() && !is_pdf_sep(self.data[self.pos]) {
            self.pos += 1;
        }
        let raw = &self.data[start..self.pos];
        let mut scratch = Vec::new();
        let decoded = if strict {
            decode_pdf_name_strict(raw, &mut scratch)?
        } else {
            decode_pdf_name(raw, &mut scratch)
        };
        let atom = arena.intern(decoded);
        let span = Span::from_range(start, self.pos)?;
        Ok(RawVal::name(atom, span))
    }

    fn parse_lit_string(&mut self, strict: bool) -> Result<RawVal> {
        self.pos += 1; // consume '('
        let start = self.pos;
        let mut depth: u32 = 1;
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == b'\\' {
                if strict && self.pos + 1 >= self.data.len() {
                    return Err(PdfError::Syntax {
                        offset: self.pos,
                        msg: "unterminated escape in literal string",
                    });
                }
                self.pos = (self.pos + 2).min(self.data.len());
                continue;
            } else if b == b'(' {
                depth = depth.saturating_add(1);
            } else if b == b')' {
                depth -= 1;
                if depth == 0 {
                    let end = self.pos;
                    self.pos += 1;
                    let span = Span::from_range(start, end)?;
                    return Ok(RawVal::lit_str(self.buf_id, span));
                }
            }
            self.pos += 1;
        }
        if strict {
            return Err(PdfError::Syntax {
                offset: start,
                msg: "unterminated literal string",
            });
        }
        // Tolerate unterminated literal string at EOF in lenient mode
        let span = Span::from_range(start, self.pos)?;
        Ok(RawVal::lit_str(self.buf_id, span))
    }

    fn parse_hex_string(&mut self, strict: bool) -> Result<RawVal> {
        self.pos += 1; // consume '<'
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'>' {
            let b = self.data[self.pos];
            if strict && hex_nibble(b).is_none() && !is_pdf_ws(b) {
                return Err(PdfError::Syntax {
                    offset: self.pos,
                    msg: "invalid character in hex string",
                });
            }
            self.pos += 1;
        }
        let end = self.pos;
        if self.pos < self.data.len() {
            self.pos += 1; // consume '>'
        } else if strict {
            return Err(PdfError::Syntax {
                offset: start,
                msg: "unterminated hex string",
            });
        }
        let span = Span::from_range(start, end)?;
        Ok(RawVal::hex_str(self.buf_id, span))
    }

    fn parse_array(
        &mut self,
        arena: &mut ParseArena<'_>,
        limits: &RenderLimits,
        depth: u32,
    ) -> Result<RawVal> {
        let strict = limits.strictness.is_strict();
        let arr_start = self.pos;
        self.pos += 1; // consume '['
        let mut items: SmallVec<[RawVal; 16]> = SmallVec::new();
        loop {
            self.skip_ws_and_comments();
            let iter_start = self.pos;
            match self.peek() {
                None => {
                    if strict {
                        return Err(PdfError::Syntax {
                            offset: arr_start,
                            msg: "unterminated PDF array",
                        });
                    }
                    break;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => {
                    if items.len() >= limits.max_array_len {
                        return Err(PdfError::LimitExceeded("max_array_len"));
                    }
                    match self.parse_value(arena, limits, depth) {
                        Ok(v) => items.push(v),
                        Err(e) => {
                            if strict {
                                return Err(e);
                            }
                            if self.pos <= iter_start {
                                self.pos += 1;
                            }
                            break;
                        }
                    }
                    if self.pos <= iter_start {
                        self.pos += 1;
                    }
                }
            }
        }
        let arr = arena.push_array(&items)?;
        Ok(RawVal::array(arr))
    }

    fn parse_dict(
        &mut self,
        arena: &mut ParseArena<'_>,
        limits: &RenderLimits,
        depth: u32,
    ) -> Result<RawVal> {
        let strict = limits.strictness.is_strict();
        let dict_start = self.pos;
        self.pos += 2; // consume "<<"
        let mut entries: SmallVec<[DictEntry; 16]> = SmallVec::new();
        let mut stray_tokens = 0usize;
        loop {
            self.skip_ws_and_comments();
            let iter_start = self.pos;
            if self.pos + 1 < self.data.len()
                && self.data[self.pos] == b'>'
                && self.data[self.pos + 1] == b'>'
            {
                self.pos += 2;
                break;
            }
            let Some(b) = self.peek() else {
                if strict {
                    return Err(PdfError::Syntax {
                        offset: dict_start,
                        msg: "unterminated PDF dictionary",
                    });
                }
                break;
            };
            if b != b'/' {
                if strict {
                    return Err(PdfError::Syntax {
                        offset: self.pos,
                        msg: "expected dictionary key name starting with '/'",
                    });
                }
                stray_tokens += 1;
                if stray_tokens > limits.max_dict_entries {
                    return Err(PdfError::Syntax {
                        offset: self.pos,
                        msg: "too many stray tokens in malformed dictionary",
                    });
                }
                // Recover from stray tokens inside broken dictionaries, guaranteeing forward progress.
                let w = self.read_word();
                if w.is_empty() || self.pos <= iter_start {
                    self.pos = iter_start + 1;
                }
                continue;
            }
            if entries.len() >= limits.max_dict_entries {
                return Err(PdfError::LimitExceeded("max_dict_entries"));
            }
            let key_val = self.parse_name(arena, limits.strictness.is_strict())?;
            let key = key_val.as_atom().unwrap_or(Atom::UNKNOWN);
            self.skip_ws_and_comments();
            // Handle missing value right before '>>' in malformed PDFs.
            if self.pos + 1 < self.data.len()
                && self.data[self.pos] == b'>'
                && self.data[self.pos + 1] == b'>'
            {
                if strict {
                    return Err(PdfError::Syntax {
                        offset: self.pos,
                        msg: "missing dictionary value before '>>'",
                    });
                }
                entries.push(DictEntry {
                    key,
                    val: RawVal::NULL,
                });
                self.pos += 2;
                break;
            }
            let val = self.parse_value(arena, limits, depth)?;
            entries.push(DictEntry { key, val });
            if self.pos <= iter_start {
                self.pos = iter_start + 1;
            }
        }
        let dict_ref = arena.push_dict(&mut entries)?;
        Ok(RawVal::dict(dict_ref))
    }

    fn parse_primitive_or_ref(&mut self, strict: bool) -> Result<RawVal> {
        let start = self.pos;
        let word = self.read_word();
        if word.is_empty() {
            return Err(PdfError::Syntax {
                offset: start,
                msg: "empty token",
            });
        }
        match word {
            b"null" => return Ok(RawVal::NULL),
            b"true" => return Ok(RawVal::bool(true)),
            b"false" => return Ok(RawVal::bool(false)),
            _ => {}
        }

        // Fast integer check + indirect reference (`id gen R`) 2-token lookahead.
        if let Some(iv) = parse_i64_fast(word) {
            if iv > 0 && iv <= u32::MAX as i64 {
                let save = self.pos;
                let w2 = self.read_word();
                if let Some(gen_i) = parse_i64_fast(w2)
                    && (0..=u16::MAX as i64).contains(&gen_i)
                {
                    let w3 = self.read_word();
                    if w3 == b"R" {
                        return Ok(RawVal::reference(ObjRef::new(iv as u32, gen_i as u16)));
                    }
                }
                self.pos = save;
            }
            return Ok(RawVal::int(iv));
        }

        if strict {
            // ISO 32000-1/2 §7.3.3 forbids scientific notation (`1e5`).
            if parse_decimal_um_strict(word).is_none() {
                return Err(PdfError::Syntax {
                    offset: start,
                    msg: "invalid strict PDF numeric token",
                });
            }
        }

        if let Some(fv) = parse_f64_fast(word) {
            return Ok(RawVal::real(fv));
        }

        Err(PdfError::Syntax {
            offset: start,
            msg: "unrecognized PDF token",
        })
    }
}

/// Parsed page descriptor resolved from the PDF page tree with inherited attributes.
#[derive(Debug, Clone)]
pub struct PageEntry {
    pub obj_id: ObjId,
    pub media_box: RectF32,
    pub crop_box: Option<RectF32>,
    pub rotate: i32,
    pub resources_owner: Option<ObjId>,
}

/// Cached unpacked `/ObjStm` header directory + shared decoded buffer reusable across arenas & pages.
#[derive(Debug, Clone)]
struct UnpackedObjStm {
    stm_id: u32,
    first: usize,
    raw: Arc<Vec<u8>>,
    /// Pairs of `(obj_id, relative_offset)` parsed from the ObjStm header.
    offsets: Vec<(u32, u32)>,
}

/// Strict ISO 32000-1/2 §7.5.2 header parser at byte offset 0: `%PDF-M.m` + EOL (`\n` or `\r`).
pub fn parse_pdf_header_strict(data: &[u8]) -> Option<PdfVersion> {
    if data.len() < 9 || &data[0..5] != b"%PDF-" {
        return None;
    }
    if data[8] != b'\n' && data[8] != b'\r' {
        return None;
    }
    PdfVersion::from_bytes(&data[5..8])
}

/// Zero-copy PDF document handle built on top of `XRefTable`.
pub struct PdfDocument<'a> {
    pub data: &'a [u8],
    pub xref: XRefTable,
    pub limits: RenderLimits,
    /// Header PDF version parsed from `%PDF-M.m` (ISO 32000-1/2 §7.5.2).
    pub header_version: PdfVersion,
    /// Active PDF Standard Security Handler when trailer contains `/Encrypt`.
    pub security: Option<SecurityHandler>,
}

impl<'a> PdfDocument<'a> {
    /// Parse the PDF cross-reference table and trailer using the default Stage 1 Flate decompressor.
    pub fn open(data: &'a [u8], limits: RenderLimits) -> Result<Self> {
        Self::open_with_decompressor(data, limits, &BasicFlateDecompressor)
    }

    /// Parse the PDF cross-reference table and trailer using a custom `StreamDecompressor`
    /// (e.g., Stage 2 `pedefeitor-codec` supporting Brotli/LZW/SIMD predictors).
    pub fn open_with_decompressor(
        data: &'a [u8],
        limits: RenderLimits,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<Self> {
        if data.len() > limits.max_file_bytes {
            return Err(PdfError::LimitExceeded("max_file_bytes"));
        }
        if data.is_empty() {
            return Err(PdfError::InvalidXRef("empty PDF buffer"));
        }

        let strict = limits.strictness.is_strict();
        let (slice, header_version, missing_header) = if strict {
            let hdr_ver = parse_pdf_header_strict(data).ok_or(PdfError::Syntax {
                offset: 0,
                msg: "missing or malformed %PDF-M.m header at byte offset 0",
            })?;
            if let StrictnessMode::StrictIso {
                standard: PdfStandardPolicy::Force(max_ver),
                ..
            } = limits.strictness
                && hdr_ver > max_ver
            {
                return Err(PdfError::VersionViolation(
                    "PDF header version exceeds forced standard",
                ));
            }
            (data, hdr_ver, false)
        } else {
            // Locate `%PDF-` header (some real files have up to 1024 leading garbage bytes).
            match find_subslice(&data[..data.len().min(1024)], b"%PDF-") {
                Some(off) => {
                    let s = &data[off..];
                    let ver = s
                        .get(5..8)
                        .and_then(PdfVersion::from_bytes)
                        .unwrap_or(PdfVersion::V1_7);
                    (s, ver, false)
                }
                None => (data, PdfVersion::V1_7, true),
            }
        };

        let mut xref = XRefTable::new();
        if missing_header {
            xref.repair_flags.set(RepairFlags::MISSING_HEADER);
        }

        if strict {
            parse_xref_from_eof(slice, &mut xref, &limits, decompressor)?;
            if xref.root_id.is_none() {
                return Err(PdfError::InvalidXRef("missing /Root catalog in trailer"));
            }
            if let Some(rid) = xref.root_id {
                let Some(e) = xref.get(rid) else {
                    return Err(PdfError::InvalidXRef(
                        "/Root object missing or free in XRef",
                    ));
                };
                if e.kind() == XRefKind::Uncompressed && (e.payload() as usize) >= slice.len() {
                    return Err(PdfError::InvalidXRef("/Root XRef offset past EOF"));
                }
            }
            let doc = Self {
                data: slice,
                xref,
                limits,
                header_version,
                security: None,
            };
            return Ok(doc);
        }

        let parsed_ok = parse_xref_from_eof(slice, &mut xref, &limits, decompressor).is_ok()
            && xref.root_id.is_some()
            && xref.root_id.is_some_and(|rid| {
                xref.get(rid).is_some_and(|e| match e.kind() {
                    XRefKind::Uncompressed => (e.payload() as usize) < slice.len(),
                    XRefKind::InObjStm => true,
                    XRefKind::Free | XRefKind::Reserved => false,
                })
            });

        // Also detect damaged XRef tables where an active object offset is past EOF or fails to
        // point to `<id> <gen> obj` and repair via linear SIMD fallback scan.
        let is_valid_uncompressed = |id: u32, e: XRefEntry| -> bool {
            if e.kind() != XRefKind::Uncompressed {
                return true;
            }
            let off = e.payload() as usize;
            if off >= slice.len() {
                return false;
            }
            let mut c = Cursor::new(slice, off, 0);
            let w_id = c.read_word();
            let w_gen = c.read_word();
            let w_kw = c.read_word();
            w_kw == b"obj"
                && parse_i64_fast(w_id) == Some(id as i64)
                && parse_i64_fast(w_gen).is_some()
        };
        let has_corrupt_offset = xref.root_id.is_some_and(|rid| {
            xref.get(rid)
                .is_none_or(|e| !is_valid_uncompressed(rid.0, e))
        }) || if xref.entries.len() <= 4096 {
            xref.entries
                .iter()
                .enumerate()
                .any(|(id, &e)| !e.is_free() && !is_valid_uncompressed(id as u32, e))
        } else {
            xref.entries.iter().any(|e| {
                e.kind() == XRefKind::Uncompressed && (e.payload() as usize) >= slice.len()
            })
        };

        if !parsed_ok || has_corrupt_offset {
            // Mode 2: Multi-GB/s linear SIMD `obj` header fallback scan!
            let mut fallback_xref = XRefTable::new();
            fallback_xref.used_linear_fallback = true;
            fallback_xref.repair_flags = xref.repair_flags;
            fallback_xref
                .repair_flags
                .set(RepairFlags::LINEAR_XREF_SCAN);
            build_linear_fallback_xref(slice, &mut fallback_xref, &limits, decompressor)?;
            if !parsed_ok {
                if fallback_xref.root_id.is_some() || xref.root_id.is_none() {
                    xref = fallback_xref;
                }
            } else {
                xref.repair_flags.set(RepairFlags::LINEAR_XREF_SCAN);
                // Repair broken/missing entries while keeping valid XRef / ObjStm / trailer metadata
                for (id, &fb_entry) in fallback_xref.entries.iter().enumerate() {
                    if !fb_entry.is_free() {
                        let cur = xref.entries.get(id).copied().unwrap_or(XRefEntry::FREE);
                        if cur.is_free() || !is_valid_uncompressed(id as u32, cur) {
                            let _ = xref.set_overwrite(id as u32, fb_entry, &limits);
                        }
                    }
                }
            }
        }

        let mut doc = Self {
            data: slice,
            xref,
            limits,
            header_version,
            security: None,
        };

        // Initialize pure-Rust PDF Standard Security Handler if `/Encrypt` is present in trailer.
        if let Some(enc_id) = doc.xref.encrypt_id {
            let enc_bump = Bump::new();
            let mut enc_arena = ParseArena::new(&enc_bump);
            let mut enc_cache = ObjStmCache::new();
            if let Ok(enc_val) =
                doc.load_object(enc_id, &mut enc_arena, &mut enc_cache, decompressor)
                && let Some(enc_dict) = enc_val.as_dict()
            {
                let fid0 = doc.xref.file_id_0.as_deref().unwrap_or(&[]);
                let sec = SecurityHandler::from_encrypt_dict(
                    &doc,
                    Some(enc_id),
                    enc_dict,
                    fid0,
                    &mut enc_arena,
                    &mut enc_cache,
                    decompressor,
                )?;
                doc.security = Some(sec);
            }
        }

        // Final damaged-XRef recovery: if an XRef stream corrupted `/Pages` or page nodes into
        // Free/invalid entries so `page_count == 0`, rebuild the XRef table via our linear SIMD
        // `obj` scan while keeping the active security handler.
        if !doc.xref.used_linear_fallback {
            let mut pc_cache = ObjStmCache::new();
            let pages_ok = doc
                .page_count(&mut pc_cache, decompressor)
                .map(|n| n > 0)
                .unwrap_or(false);
            if !pages_ok {
                let mut fb_xref = XRefTable::new();
                fb_xref.used_linear_fallback = true;
                fb_xref.repair_flags = doc.xref.repair_flags;
                fb_xref.repair_flags.set(RepairFlags::LINEAR_XREF_SCAN);
                if build_linear_fallback_xref(slice, &mut fb_xref, &doc.limits, decompressor)
                    .is_ok()
                    && fb_xref.root_id.is_some()
                {
                    fb_xref.encrypt_id = doc.xref.encrypt_id.or(fb_xref.encrypt_id);
                    fb_xref.file_id_0 = doc.xref.file_id_0.clone().or(fb_xref.file_id_0);
                    doc.xref = fb_xref;
                }
            }
        }

        Ok(doc)
    }

    /// Resolve effective PDF version (`max(header_version, /Catalog /Version)`) per ISO 32000-2
    /// §7.5.2 & §7.7.2, validating against `PdfStandardPolicy::Force(max_ver)` in strict mode.
    pub fn effective_version(
        &self,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<PdfVersion> {
        let mut catalog_ver = None;
        if let Some(root_id) = self.xref.root_id {
            let bump = Bump::new();
            let mut arena = ParseArena::new(&bump);
            let cat = self.load_object(root_id, &mut arena, cache, decompressor)?;
            let cat_dict = cat.as_dict().ok_or(PdfError::MissingObject {
                id: root_id.0,
                context: "catalog is not a dict",
            })?;
            if let Some(ver_val) =
                self.dict_get_resolved(cat_dict, Atom::VERSION, &mut arena, cache, decompressor)?
            {
                if let Some(atom) = ver_val.as_atom() {
                    if let Some(bytes) = arena.atom_name(atom) {
                        if let Some(v) = PdfVersion::from_bytes(bytes) {
                            catalog_ver = Some(v);
                        } else if self.limits.strictness.is_strict() {
                            return Err(PdfError::ArlingtonViolation(
                                "invalid /Catalog /Version name",
                            ));
                        }
                    }
                } else if self.limits.strictness.is_strict() {
                    return Err(PdfError::ArlingtonViolation(
                        "/Catalog /Version must be a name",
                    ));
                }
            }
        }
        let eff = PdfVersion::effective(self.header_version, catalog_ver);
        if let StrictnessMode::StrictIso {
            standard: PdfStandardPolicy::Force(max_ver),
            ..
        } = self.limits.strictness
            && eff > max_ver
        {
            return Err(PdfError::VersionViolation(
                "effective PDF version exceeds forced standard",
            ));
        }
        Ok(eff)
    }

    /// Parse and resolve an indirect object `ObjId` directly into `arena` (handling `/ObjStm` unpacking).
    pub fn load_object<'bump>(
        &self,
        id: ObjId,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<RawVal> {
        self.load_object_inner(id, arena, objstm_cache, decompressor, 0)
    }

    fn load_object_inner<'bump>(
        &self,
        id: ObjId,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
        depth: u32,
    ) -> Result<RawVal> {
        self.limits
            .check_depth(depth, "indirect object recursion")?;
        let entry = self.xref.get(id).ok_or(PdfError::MissingObject {
            id: id.0,
            context: "xref lookup",
        })?;
        match entry.kind() {
            XRefKind::Uncompressed => {
                let offset = entry.payload() as usize;
                self.parse_indirect_at(id, offset, arena, objstm_cache, decompressor, depth)
            }
            XRefKind::InObjStm => {
                let stm_id = entry.payload() as u32;
                let idx_hint = entry.aux() as usize;
                self.load_from_obj_stm(id.0, stm_id, idx_hint, arena, objstm_cache, decompressor)
            }
            XRefKind::Free | XRefKind::Reserved => Ok(RawVal::NULL),
        }
    }

    /// If `val` is an indirect `Ref`, resolve it (following chains up to `max_nesting_depth`);
    /// otherwise return `val` unchanged.
    pub fn resolve<'bump>(
        &self,
        val: RawVal,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<RawVal> {
        self.resolve_inner(val, arena, objstm_cache, decompressor, 0)
    }

    fn resolve_inner<'bump>(
        &self,
        mut val: RawVal,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
        depth: u32,
    ) -> Result<RawVal> {
        let mut hops = 0u32;
        let mut visited: SmallVec<[ObjId; 16]> = SmallVec::new();
        while let Some(r) = val.as_ref() {
            let oid = r.obj_id();
            if self.limits.strictness.is_strict() {
                if visited.contains(&oid) {
                    return Err(PdfError::IndirectRefCycle("indirect reference chain"));
                }
                visited.push(oid);
            }
            hops += 1;
            self.limits
                .check_depth(depth + hops, "indirect reference chain")?;
            val = self.load_object_inner(oid, arena, objstm_cache, decompressor, depth + hops)?;
        }
        Ok(val)
    }

    /// Resolve a dictionary value by key, automatically following indirect references.
    pub fn dict_get_resolved<'bump>(
        &self,
        dict: DictRef,
        key: Atom,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<Option<RawVal>> {
        match arena.dict_get(dict, key) {
            Some(v) => Ok(Some(self.resolve(v, arena, objstm_cache, decompressor)?)),
            None => Ok(None),
        }
    }

    fn parse_indirect_at<'bump>(
        &self,
        self_id: ObjId,
        offset: usize,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
        depth: u32,
    ) -> Result<RawVal> {
        if offset >= self.data.len() {
            return Err(PdfError::Syntax {
                offset,
                msg: "object offset past EOF",
            });
        }
        let mut cur = Cursor::new(self.data, offset, 0);
        // Consume `<id> <gen> obj` header.
        let id_w = cur.read_word();
        let gen_w = cur.read_word();
        let parsed_id = parse_i64_fast(id_w);
        let parsed_gen = parse_i64_fast(gen_w).and_then(|g| u16::try_from(g).ok());
        let expected_gen = self.xref.get(self_id).map(|e| e.aux()).unwrap_or(0);
        let gen_num = parsed_gen.unwrap_or(expected_gen);
        let obj_w = cur.read_word();
        if self.limits.strictness.is_strict() {
            if obj_w != b"obj"
                || parsed_id != Some(self_id.0 as i64)
                || parsed_gen != Some(expected_gen)
            {
                return Err(PdfError::Syntax {
                    offset,
                    msg: "strict indirect object header mismatch at XRef offset",
                });
            }
        } else if obj_w != b"obj" {
            // Tolerate slight offset drift (e.g., off-by-1 CRLF) by checking nearby `obj`.
            cur.pos = offset;
            let search_end = (offset + 64).min(self.data.len());
            if let Some(rel) = find_subslice(&self.data[offset..search_end], b"obj") {
                cur.pos = offset + rel + 3;
            } else {
                return Err(PdfError::Syntax {
                    offset,
                    msg: "expected 'obj' keyword at XRef offset",
                });
            }
        }
        let mut val = cur.parse_value(arena, &self.limits, 0)?;
        let active_sec = self
            .security
            .as_ref()
            .filter(|s| s.encrypt_obj_id != Some(self_id));

        if let Some(sec) = active_sec
            && sec.str_alg != CryptAlg::None
        {
            val = decrypt_val_strings(sec, self_id.0, gen_num, val, self.data, arena, 0)?;
        }

        if let Some(dict_ref) = val.as_dict() {
            let next_word = cur.read_word();
            if next_word == b"stream" {
                let strict = self.limits.strictness.is_strict();
                let data_start = if strict {
                    skip_stream_eol_strict(self.data, cur.pos)?
                } else {
                    skip_stream_eol(self.data, cur.pos)
                };
                let declared_len = match arena.dict_get(dict_ref, Atom::LENGTH) {
                    Some(lv) => {
                        if let Some(n) = lv.as_i64() {
                            if strict && n < 0 {
                                return Err(PdfError::StreamBounds("negative /Length"));
                            }
                            usize::try_from(n).ok()
                        } else if depth < 8 && lv.as_ref().map(|r| r.obj_id()) != Some(self_id) {
                            let resolved = if strict {
                                self.resolve_inner(
                                    lv,
                                    arena,
                                    objstm_cache,
                                    decompressor,
                                    depth + 1,
                                )?
                            } else {
                                self.resolve_inner(lv, arena, objstm_cache, decompressor, depth + 1)
                                    .unwrap_or(RawVal::NULL)
                            };
                            if strict {
                                let n = resolved
                                    .as_i64()
                                    .ok_or(PdfError::StreamBounds("/Length is not an integer"))?;
                                if n < 0 {
                                    return Err(PdfError::StreamBounds("negative /Length"));
                                }
                                usize::try_from(n).ok()
                            } else {
                                resolved.as_i64().and_then(|n| usize::try_from(n).ok())
                            }
                        } else if strict {
                            return Err(PdfError::IndirectRefCycle(
                                "stream /Length self-reference",
                            ));
                        } else {
                            None
                        }
                    }
                    None => {
                        if strict {
                            return Err(PdfError::StreamBounds("stream missing required /Length"));
                        }
                        None
                    }
                };
                let data_end = if strict {
                    locate_stream_end_strict(self.data, data_start, declared_len)?
                } else {
                    locate_stream_end(self.data, data_start, declared_len)
                };

                // Decrypt stream payload inside the arena when document is encrypted (skipping `/XRef`,
                // unencrypted `/Metadata`, and `/Filter /Crypt` with `/Name /Identity`).
                if let Some(sec) = active_sec
                    && sec.stm_alg != CryptAlg::None
                {
                    let obj_type = arena
                        .dict_get(dict_ref, Atom::TYPE)
                        .and_then(RawVal::as_atom);
                    let skip_xref = obj_type == Some(Atom::XREF);
                    let skip_meta = !sec.encrypt_metadata && obj_type == Some(Atom::METADATA);
                    let mut skip_crypt_identity = false;
                    if let Some(fv) = arena.dict_get(dict_ref, Atom::FILTER) {
                        let first_is_crypt = fv.as_atom() == Some(Atom::CRYPT)
                            || fv
                                .as_array()
                                .and_then(|a| arena.array_slice(a).first().copied())
                                .and_then(RawVal::as_atom)
                                == Some(Atom::CRYPT);
                        if first_is_crypt {
                            let dp = arena.dict_get(dict_ref, Atom::DECODE_PARMS).and_then(|v| {
                                v.as_dict().or_else(|| {
                                    v.as_array()
                                        .and_then(|a| arena.array_slice(a).first().copied())
                                        .and_then(RawVal::as_dict)
                                })
                            });
                            let cname = dp
                                .and_then(|d| arena.dict_get(d, Atom::NAME))
                                .and_then(RawVal::as_atom);
                            if cname.is_none() || cname == Some(Atom::IDENTITY) {
                                skip_crypt_identity = true;
                            }
                        }
                    }
                    if !skip_xref && !skip_meta && !skip_crypt_identity {
                        let raw_enc = &self.data[data_start..data_end];
                        let plain = sec.decrypt_stream(self_id.0, gen_num, raw_enc);
                        let plain_len = plain.len();
                        let buf_id = arena.alloc_buffer(&plain)?;
                        let idx = arena
                            .push_stream(StreamMeta::from_range(dict_ref, 0, plain_len, buf_id)?)?;
                        return Ok(RawVal::stream(idx));
                    }
                }

                let idx = arena
                    .push_stream(StreamMeta::from_range(dict_ref, data_start, data_end, 0)?)?;
                return Ok(RawVal::stream(idx));
            }
        }
        Ok(val)
    }

    fn load_from_obj_stm<'bump>(
        &self,
        target_id: u32,
        stm_id: u32,
        idx_hint: usize,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<RawVal> {
        if objstm_cache.active_stack.contains(&stm_id) {
            return Err(PdfError::RecursionLimit("cyclic ObjStm"));
        }
        let cache_idx = if let Some(&idx) = objstm_cache.by_id.get(&stm_id) {
            idx
        } else {
            objstm_cache.active_stack.push(stm_id);
            let res = self.unpack_obj_stm(stm_id, arena, objstm_cache, decompressor);
            objstm_cache.active_stack.pop();
            let unpacked = res?;
            objstm_cache.insert(unpacked)
        };

        let unpacked = &objstm_cache.items[cache_idx];
        let rel_offset = unpacked
            .offsets
            .get(idx_hint)
            .filter(|&&(oid, _)| oid == target_id)
            .map(|&(_, off)| off as usize)
            .or_else(|| {
                unpacked
                    .offsets
                    .iter()
                    .find(|&&(oid, _)| oid == target_id)
                    .map(|&(_, off)| off as usize)
            })
            .ok_or(PdfError::MissingObject {
                id: target_id,
                context: "object not found in ObjStm",
            })?;

        let raw_arc = Arc::clone(&unpacked.raw);
        let abs_pos = unpacked.first.saturating_add(rel_offset);
        if abs_pos >= raw_arc.len() {
            return Err(PdfError::Syntax {
                offset: abs_pos,
                msg: "ObjStm object offset out of bounds",
            });
        }
        let buf_id = arena.attach_shared_buffer(Arc::clone(&raw_arc))?;
        let mut cur = Cursor::new(raw_arc.as_slice(), abs_pos, buf_id);
        cur.parse_value(arena, &self.limits, 0)
    }

    fn unpack_obj_stm<'bump>(
        &self,
        stm_id: u32,
        arena: &mut ParseArena<'bump>,
        objstm_cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<UnpackedObjStm> {
        let stm_val = self.load_object(ObjId(stm_id), arena, objstm_cache, decompressor)?;
        let stm_idx = stm_val.as_stream_idx().ok_or(PdfError::MissingObject {
            id: stm_id,
            context: "ObjStm is not a stream",
        })?;
        let meta = arena.stream_meta(stm_idx).ok_or(PdfError::MissingObject {
            id: stm_id,
            context: "missing ObjStm metadata",
        })?;
        let n = self
            .dict_get_resolved(meta.dict, Atom::N, arena, objstm_cache, decompressor)?
            .and_then(RawVal::as_i64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(PdfError::Syntax {
                offset: 0,
                msg: "ObjStm missing /N",
            })?;
        let first = self
            .dict_get_resolved(meta.dict, Atom::FIRST, arena, objstm_cache, decompressor)?
            .and_then(RawVal::as_i64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(PdfError::Syntax {
                offset: 0,
                msg: "ObjStm missing /First",
            })?;
        if n > self.limits.max_xref_entries {
            return Err(PdfError::LimitExceeded("ObjStm /N exceeds limit"));
        }

        let (filters, parms) =
            extract_filters_and_parms(self, meta.dict, arena, objstm_cache, decompressor)?;
        validate_syntax_container_filters(&filters)?;
        let raw = arena.resolve_stream(self.data, meta)?;
        const MAX_SINGLE_OBJSTM_BYTES: usize = 64 * 1024 * 1024;
        let max_stm = self.limits.max_stream_bytes.min(MAX_SINGLE_OBJSTM_BYTES);
        let budget_rem = self
            .limits
            .max_page_decompressed_bytes
            .saturating_sub(objstm_cache.total_unpacked_bytes);
        if budget_rem == 0 {
            return Err(PdfError::LimitExceeded("max_objstm_bytes"));
        }
        let decoded = decompressor.decode_stream(&filters, &parms, raw, max_stm.min(budget_rem))?;
        objstm_cache.total_unpacked_bytes = objstm_cache
            .total_unpacked_bytes
            .saturating_add(decoded.len());
        if first > decoded.len() {
            return Err(PdfError::Syntax {
                offset: first,
                msg: "ObjStm /First past end of decoded stream",
            });
        }

        // Parse header `N` pairs of `(obj_num, rel_offset)`.
        let mut hdr_cur = Cursor::new(&decoded[..first], 0, 0);
        let mut offsets = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            let oid_w = hdr_cur.read_word();
            let off_w = hdr_cur.read_word();
            if oid_w.is_empty() || off_w.is_empty() {
                break;
            }
            if let (Some(oid), Some(off)) = (parse_i64_fast(oid_w), parse_i64_fast(off_w))
                && oid >= 0
                && off >= 0
                && let (Ok(oid_u32), Ok(off_u32)) = (u32::try_from(oid), u32::try_from(off))
            {
                offsets.push((oid_u32, off_u32));
            }
        }

        Ok(UnpackedObjStm {
            stm_id,
            first,
            raw: Arc::new(decoded),
            offsets,
        })
    }

    fn root_pages_id(
        &self,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<ObjId> {
        let root_id = self
            .xref
            .root_id
            .ok_or(PdfError::InvalidXRef("missing /Root catalog"))?;
        let bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        let catalog = self.load_object(root_id, &mut arena, cache, decompressor)?;
        let cat_dict = catalog.as_dict().ok_or(PdfError::MissingObject {
            id: root_id.0,
            context: "catalog is not a dict",
        })?;
        let pages_val = arena
            .dict_get(cat_dict, Atom::PAGES)
            .ok_or(PdfError::MissingObject {
                id: root_id.0,
                context: "catalog missing /Pages",
            })?;
        pages_val
            .as_ref()
            .map(ObjRef::obj_id)
            .ok_or(PdfError::MissingObject {
                id: root_id.0,
                context: "/Pages is not an indirect reference",
            })
    }

    /// O(1) total page count via `/Catalog -> /Pages -> /Count` (falls back to tree walk or
    /// linear `/Type /Page` scan only if `/Count` is missing/zero/corrupt).
    pub fn page_count(
        &self,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<usize> {
        if let Ok(pages_id) = self.root_pages_id(cache, decompressor) {
            let bump = Bump::new();
            let mut arena = ParseArena::new(&bump);
            if let Ok(obj) = self.load_object(pages_id, &mut arena, cache, decompressor)
                && let Some(dict) = obj.as_dict()
                && let Ok(Some(cnt_v)) =
                    self.dict_get_resolved(dict, Atom::COUNT, &mut arena, cache, decompressor)
                && let Some(cnt) = cnt_v.as_i64()
                && cnt > 0
                && (cnt as usize) <= self.limits.max_page_tree_nodes
            {
                // Verify `/Kids` is present and non-empty so corrupt `/Count 999` without kids falls back.
                if let Ok(Some(kv)) =
                    self.dict_get_resolved(dict, Atom::KIDS, &mut arena, cache, decompressor)
                    && let Some(arr) = kv.as_array()
                    && !arena.array_slice(arr).is_empty()
                {
                    return Ok(cnt as usize);
                }
            }
        }
        Ok(self.collect_pages(decompressor)?.len())
    }

    /// Iterative, zero-recursion `/Count`-guided random-access page lookup (0-indexed `page_idx`).
    ///
    /// Supports arbitrarily deep degenerate `/Pages` trees (e.g., 1,000,000-level chains) in
    /// bounded RAM by resetting the temporary bump arena periodically, probing kids bidirectionally
    /// (skipping untouched leaf `/Page` objects in skewed chains), and applying Brent's cycle
    /// detection to guard against cyclic hostile page trees.
    pub fn get_page(
        &self,
        page_idx: usize,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<PageEntry> {
        if let Ok(entry) = self.get_page_fast(page_idx, cache, decompressor) {
            return Ok(entry);
        }
        // Fallback for malformed `/Count` or damaged `/Pages` trees
        let pages = self.collect_pages(decompressor)?;
        pages
            .into_iter()
            .nth(page_idx)
            .ok_or(PdfError::MissingObject {
                id: page_idx as u32,
                context: "page out of range",
            })
    }

    fn get_page_fast(
        &self,
        page_idx: usize,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<PageEntry> {
        let mut cur_id = self.root_pages_id(cache, decompressor)?;
        let mut remaining = page_idx;
        let mut inh_media: Option<RectF32> = None;
        let mut inh_crop: Option<RectF32> = None;
        let mut inh_rotate: i32 = 0;
        let mut inh_resources: Option<ObjId> = None;

        // Brent's cycle detection (zero heap allocation, O(1) memory across 1,000,000 hops!).
        let mut power = 1usize;
        let mut lam = 0usize;
        let mut tortoise = ObjId(u32::MAX);
        let mut hops = 0usize;

        let mut bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        loop {
            if hops >= self.limits.max_page_tree_nodes {
                return Err(PdfError::LimitExceeded("max_page_tree_nodes"));
            }
            if hops > 0 {
                if cur_id == tortoise {
                    return Err(PdfError::RecursionLimit("cyclic page tree"));
                }
                if lam == power {
                    tortoise = cur_id;
                    power *= 2;
                    lam = 0;
                }
                lam += 1;
            } else {
                tortoise = cur_id;
            }
            hops += 1;

            // Reset bump + arena periodically (every 256 hops) so 1,000,000 hops stay in ~2 MiB
            // scratch RAM with 256x fewer arena allocations!
            if (hops & 0xFF) == 0 {
                drop(arena);
                bump.reset();
                arena = ParseArena::new(&bump);
            }

            let obj = self.load_object(cur_id, &mut arena, cache, decompressor)?;
            let dict = obj.as_dict().ok_or(PdfError::MissingObject {
                id: cur_id.0,
                context: "page tree node is not a dict",
            })?;

            inh_media = self
                .extract_rect(dict, Atom::MEDIA_BOX, &mut arena, cache, decompressor)?
                .or(inh_media);
            inh_crop = self
                .extract_rect(dict, Atom::CROP_BOX, &mut arena, cache, decompressor)?
                .or(inh_crop);
            if let Some(r) = self
                .dict_get_resolved(dict, Atom::ROTATE, &mut arena, cache, decompressor)?
                .and_then(RawVal::as_i64)
            {
                inh_rotate = r as i32;
            }
            if arena.dict_get(dict, Atom::RESOURCES).is_some() {
                inh_resources = Some(cur_id);
            }

            let typ = self
                .dict_get_resolved(dict, Atom::TYPE, &mut arena, cache, decompressor)?
                .and_then(RawVal::as_atom);
            let has_kids = arena.dict_get(dict, Atom::KIDS).is_some();

            if typ == Some(Atom::PAGE) || (!has_kids && typ != Some(Atom::PAGES)) {
                if remaining != 0 {
                    return Err(PdfError::MissingObject {
                        id: cur_id.0,
                        context: "page index past leaf",
                    });
                }
                let mb = inh_media
                    .map(RectF32::normalized)
                    .filter(|r| !r.is_empty())
                    .unwrap_or(RectF32::new(0.0, 0.0, 612.0, 792.0));
                return Ok(PageEntry {
                    obj_id: cur_id,
                    media_box: mb,
                    crop_box: inh_crop.map(RectF32::normalized),
                    rotate: inh_rotate.rem_euclid(360),
                    resources_owner: inh_resources,
                });
            }

            let node_count = self
                .dict_get_resolved(dict, Atom::COUNT, &mut arena, cache, decompressor)?
                .and_then(RawVal::as_i64)
                .and_then(|c| usize::try_from(c).ok());
            if let Some(nc) = node_count
                && remaining >= nc
            {
                return Err(PdfError::MissingObject {
                    id: cur_id.0,
                    context: "page out of range",
                });
            }

            let kids_val = self
                .dict_get_resolved(dict, Atom::KIDS, &mut arena, cache, decompressor)?
                .ok_or(PdfError::MissingObject {
                    id: cur_id.0,
                    context: "/Pages missing /Kids",
                })?;
            let arr = kids_val.as_array().ok_or(PdfError::MissingObject {
                id: cur_id.0,
                context: "/Kids not array",
            })?;
            let kids: SmallVec<[ObjId; 32]> = arena
                .array_slice(arr)
                .iter()
                .filter_map(|v| v.as_ref().map(ObjRef::obj_id))
                .collect();
            if kids.is_empty() {
                return Err(PdfError::MissingObject {
                    id: cur_id.0,
                    context: "empty /Kids",
                });
            }

            // Single-child fast path (zero extra lookup!)
            if kids.len() == 1 {
                cur_id = kids[0];
                continue;
            }

            // Bidirectional `/Count`-guided child selection:
            // When `remaining >= node_count / 2` (or in a 2-child right-skewed chain with `remaining > 0`),
            // probe from the back so skipped leaf `/Page` objects are NEVER even loaded!
            let probe_from_back = node_count.is_some_and(|nc| remaining >= nc / 2 && nc > 0);
            let mut next_node: Option<(ObjId, usize)> = None;

            if probe_from_back {
                let nc = node_count.unwrap();
                let mut tail_end = nc;
                for &kid in kids.iter().rev() {
                    // Check if we can infer the very first kid without loading it when we've narrowed to 1 left!
                    let (is_pages, kid_cnt) =
                        self.peek_kid_count(kid, &mut arena, cache, decompressor)?;
                    if kid_cnt == 0 {
                        continue;
                    }
                    let kid_start = tail_end.saturating_sub(kid_cnt);
                    if remaining >= kid_start {
                        next_node = Some((kid, remaining - kid_start));
                        let _ = is_pages;
                        break;
                    }
                    tail_end = kid_start;
                }
            } else {
                let mut cursor_idx = 0usize;
                for &kid in &kids {
                    // If remaining == cursor_idx and it's a leaf, we'll inspect it directly!
                    let (_, kid_cnt) = self.peek_kid_count(kid, &mut arena, cache, decompressor)?;
                    if kid_cnt == 0 {
                        continue;
                    }
                    if remaining < cursor_idx.saturating_add(kid_cnt) {
                        next_node = Some((kid, remaining - cursor_idx));
                        break;
                    }
                    cursor_idx += kid_cnt;
                }
            }

            let Some((chosen_id, next_rem)) = next_node else {
                return Err(PdfError::MissingObject {
                    id: cur_id.0,
                    context: "page not found in /Kids",
                });
            };
            cur_id = chosen_id;
            remaining = next_rem;
        }
    }

    #[inline]
    fn peek_kid_count<'bump>(
        &self,
        kid: ObjId,
        arena: &mut ParseArena<'bump>,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<(bool, usize)> {
        let obj = self.load_object(kid, arena, cache, decompressor)?;
        let Some(d) = obj.as_dict() else {
            return Ok((false, 0));
        };
        let typ = self
            .dict_get_resolved(d, Atom::TYPE, arena, cache, decompressor)?
            .and_then(RawVal::as_atom);
        let has_kids = arena.dict_get(d, Atom::KIDS).is_some();
        if typ == Some(Atom::PAGES) || (typ.is_none() && has_kids) {
            let cnt = self
                .dict_get_resolved(d, Atom::COUNT, arena, cache, decompressor)?
                .and_then(RawVal::as_i64)
                .and_then(|c| usize::try_from(c).ok())
                .ok_or(PdfError::Syntax {
                    offset: 0,
                    msg: "intermediate /Pages missing /Count",
                })?;
            Ok((true, cnt))
        } else {
            Ok((false, 1))
        }
    }

    /// Walk the `/Catalog -> /Pages` tree with cycle detection and inherited `/MediaBox`/`/CropBox`/`/Rotate`.
    pub fn collect_pages(&self, decompressor: &dyn StreamDecompressor) -> Result<Vec<PageEntry>> {
        let root_id = self
            .xref
            .root_id
            .ok_or(PdfError::InvalidXRef("missing /Root catalog"))?;
        let bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        let mut cache = ObjStmCache::new();

        let catalog = self.load_object(root_id, &mut arena, &mut cache, decompressor)?;
        let cat_dict = catalog.as_dict().ok_or(PdfError::MissingObject {
            id: root_id.0,
            context: "catalog is not a dict",
        })?;
        let pages_val = arena
            .dict_get(cat_dict, Atom::PAGES)
            .ok_or(PdfError::MissingObject {
                id: root_id.0,
                context: "catalog missing /Pages",
            })?;
        let pages_id = pages_val
            .as_ref()
            .map(ObjRef::obj_id)
            .ok_or(PdfError::MissingObject {
                id: root_id.0,
                context: "/Pages is not an indirect reference",
            })?;

        let mut pages = Vec::new();
        let mut active_stack = Vec::new();
        let mut visited_count = 0usize;
        self.walk_page_tree(
            pages_id,
            None,
            None,
            0,
            None,
            0,
            &mut active_stack,
            &mut visited_count,
            &mut pages,
            &mut arena,
            &mut cache,
            decompressor,
        )?;
        Ok(pages)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_page_tree<'bump>(
        &self,
        node_id: ObjId,
        inh_media: Option<RectF32>,
        inh_crop: Option<RectF32>,
        inh_rotate: i32,
        inh_resources: Option<ObjId>,
        depth: u32,
        active_stack: &mut Vec<ObjId>,
        visited_count: &mut usize,
        out: &mut Vec<PageEntry>,
        arena: &mut ParseArena<'bump>,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<()> {
        self.limits.check_depth(depth, "page tree recursion")?;
        if *visited_count >= self.limits.max_page_tree_nodes {
            return Err(PdfError::LimitExceeded("max_page_tree_nodes"));
        }
        // Skip cyclic ancestor references gracefully in lenient mode; reject strictly in StrictIso.
        if active_stack.contains(&node_id) {
            if self.limits.strictness.is_strict() {
                return Err(PdfError::IndirectRefCycle("page tree"));
            }
            return Ok(());
        }
        *visited_count += 1;
        active_stack.push(node_id);

        let obj = match self.load_object(node_id, arena, cache, decompressor) {
            Ok(v) => v,
            Err(e) => {
                active_stack.pop();
                if self.limits.strictness.is_strict() {
                    return Err(e);
                }
                return Ok(());
            }
        };
        let Some(dict) = obj.as_dict() else {
            active_stack.pop();
            if self.limits.strictness.is_strict() {
                return Err(PdfError::ArlingtonViolation("page tree node is not a dict"));
            }
            return Ok(());
        };

        let media_box = self
            .extract_rect(dict, Atom::MEDIA_BOX, arena, cache, decompressor)?
            .or(inh_media);
        let crop_box = self
            .extract_rect(dict, Atom::CROP_BOX, arena, cache, decompressor)?
            .or(inh_crop);
        let rotate = self
            .dict_get_resolved(dict, Atom::ROTATE, arena, cache, decompressor)?
            .and_then(RawVal::as_i64)
            .map(|r| r as i32)
            .unwrap_or(inh_rotate);
        let resources_owner = if arena.dict_get(dict, Atom::RESOURCES).is_some() {
            Some(node_id)
        } else {
            inh_resources
        };

        let typ = self
            .dict_get_resolved(dict, Atom::TYPE, arena, cache, decompressor)?
            .and_then(RawVal::as_atom);

        let has_kids = arena.dict_get(dict, Atom::KIDS).is_some();
        if typ == Some(Atom::PAGES) || (typ.is_none() && has_kids) {
            if let Some(kids_val) =
                self.dict_get_resolved(dict, Atom::KIDS, arena, cache, decompressor)?
                && let Some(arr) = kids_val.as_array()
            {
                let kid_ids: Vec<ObjId> = arena
                    .array_slice(arr)
                    .iter()
                    .filter_map(|v| v.as_ref().map(ObjRef::obj_id))
                    .collect();
                for kid in kid_ids {
                    self.walk_page_tree(
                        kid,
                        media_box,
                        crop_box,
                        rotate,
                        resources_owner,
                        depth + 1,
                        active_stack,
                        visited_count,
                        out,
                        arena,
                        cache,
                        decompressor,
                    )?;
                }
            }
        } else if typ == Some(Atom::PAGE) || (!self.limits.strictness.is_strict() && !has_kids) {
            if self.limits.strictness.is_strict() {
                if media_box.is_none() {
                    active_stack.pop();
                    return Err(PdfError::ArlingtonViolation(
                        "/Page missing required inheritable /MediaBox",
                    ));
                }
                if rotate % 90 != 0 {
                    active_stack.pop();
                    return Err(PdfError::ArlingtonViolation(
                        "/Page /Rotate must be a multiple of 90",
                    ));
                }
            }
            // Empty/invalid `/MediaBox [0 0 0 0]` falls back to US Letter (`boundingBox_invalid`)!
            let mb = media_box
                .map(RectF32::normalized)
                .filter(|r| !r.is_empty())
                .unwrap_or(RectF32::new(0.0, 0.0, 612.0, 792.0));
            out.push(PageEntry {
                obj_id: node_id,
                media_box: mb,
                crop_box: crop_box.map(RectF32::normalized),
                rotate: rotate.rem_euclid(360),
                resources_owner,
            });
        } else if self.limits.strictness.is_strict() {
            active_stack.pop();
            return Err(PdfError::ArlingtonViolation(
                "page tree node missing valid /Type (/Pages or /Page)",
            ));
        }

        active_stack.pop();
        Ok(())
    }

    pub fn extract_rect<'bump>(
        &self,
        dict: DictRef,
        key: Atom,
        arena: &mut ParseArena<'bump>,
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> Result<Option<RectF32>> {
        let Some(v) = self.dict_get_resolved(dict, key, arena, cache, decompressor)? else {
            return Ok(None);
        };
        let Some(arr) = v.as_array() else {
            return Ok(None);
        };
        let items = arena.array_slice(arr);
        if items.len() < 4 {
            return Ok(None);
        }
        let raw_items = [items[0], items[1], items[2], items[3]];
        let mut nums = [0.0f32; 4];
        for (i, item) in raw_items.into_iter().enumerate() {
            let rv = self.resolve(item, arena, cache, decompressor)?;
            let Some(n) = rv.as_f32() else {
                return Ok(None);
            };
            nums[i] = n;
        }
        Ok(Some(RectF32::new(nums[0], nums[1], nums[2], nums[3])))
    }

    /// Resolve `XRefEntry` byte spans `(offset, len)` for a slice of indirect `ObjId`s
    /// (following `Kind 10` `/ObjStm` entries to their container stream offset) for APFS / OS VM
    /// prefetching via `PdfBuffer::prefetch_spans` (`madvise(MADV_WILLNEED)`).
    pub fn collect_object_vm_spans(&self, obj_ids: &[ObjId]) -> Vec<(u64, u64)> {
        let mut spans = Vec::with_capacity(obj_ids.len());
        let file_len = self.data.len() as u64;
        for &id in obj_ids {
            let Some(entry) = self.xref.get(id) else {
                continue;
            };
            let off = match entry.kind() {
                XRefKind::Uncompressed => entry.payload(),
                XRefKind::InObjStm => {
                    let container_id = ObjId(entry.payload() as u32);
                    match self.xref.get(container_id) {
                        Some(ce) if ce.kind() == XRefKind::Uncompressed => ce.payload(),
                        _ => continue,
                    }
                }
                _ => continue,
            };
            if off >= file_len {
                continue;
            }
            // Fast header peek (<= 512 bytes) to extract direct `/Length N` if present, avoiding
            // full object parsing before `madvise(MADV_WILLNEED)`.
            let peek_end = (off as usize).saturating_add(512).min(self.data.len());
            let peek = &self.data[off as usize..peek_end];
            let est_len = extract_direct_stream_len_hint(peek)
                .map(|l| l.saturating_add(512))
                .unwrap_or(65_536)
                .min(file_len.saturating_sub(off));
            if est_len > 0 {
                spans.push((off, est_len));
            }
        }
        spans
    }

    /// Walk `/Contents` and `/Resources` indirect references across a batch of pages, merge
    /// adjacent `XRefEntry` spans outward to `16 KiB` (`DARWIN_VM_PAGE_SIZE`), and invoke
    /// `buf.prefetch_spans(...)` (`libc::madvise(..., MADV_WILLNEED)`) before decompression.
    pub fn prefetch_page_batch_vm(
        &self,
        buf: &pedefeitor_core::PdfBuffer<'_>,
        pages: &[PageEntry],
        cache: &mut ObjStmCache,
        decompressor: &dyn StreamDecompressor,
    ) -> usize {
        if pages.is_empty() {
            return 0;
        }
        let bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        let mut obj_ids: Vec<ObjId> = Vec::with_capacity(pages.len() * 8);

        for page in pages {
            obj_ids.push(page.obj_id);
            let Ok(obj) = self.load_object(page.obj_id, &mut arena, cache, decompressor) else {
                continue;
            };
            let Some(pdict) = obj.as_dict() else {
                continue;
            };
            if let Some(cv) = arena.dict_get(pdict, Atom::CONTENTS) {
                if let Some(r) = cv.as_ref() {
                    obj_ids.push(r.obj_id());
                } else if let Ok(resolved) = self.resolve(cv, &mut arena, cache, decompressor)
                    && let Some(arr) = resolved.as_array()
                {
                    for item in arena.array_slice(arr) {
                        if let Some(r) = item.as_ref() {
                            obj_ids.push(r.obj_id());
                        }
                    }
                }
            }
            let res_dict = arena
                .dict_get(pdict, Atom::RESOURCES)
                .and_then(|rv| self.resolve(rv, &mut arena, cache, decompressor).ok())
                .and_then(RawVal::as_dict)
                .or_else(|| {
                    page.resources_owner
                        .and_then(|oid| self.load_object(oid, &mut arena, cache, decompressor).ok())
                        .and_then(RawVal::as_dict)
                        .and_then(|d| arena.dict_get(d, Atom::RESOURCES))
                        .and_then(|rv| self.resolve(rv, &mut arena, cache, decompressor).ok())
                        .and_then(RawVal::as_dict)
                });
            if let Some(rd) = res_dict {
                for cat in [Atom::XOBJECT, Atom::FONT, Atom::SHADING, Atom::PATTERN] {
                    if let Some(sub) = arena
                        .dict_get(rd, cat)
                        .and_then(|v| self.resolve(v, &mut arena, cache, decompressor).ok())
                        .and_then(RawVal::as_dict)
                    {
                        for entry in arena.dict_slice(sub) {
                            if let Some(r) = entry.val.as_ref() {
                                obj_ids.push(r.obj_id());
                            }
                        }
                    }
                }
            }
        }

        let spans = self.collect_object_vm_spans(&obj_ids);
        buf.prefetch_spans(&spans)
    }
}

/// Fast zero-allocation peek for a direct `/Length <int>` integer inside an indirect stream header.
#[inline]
fn extract_direct_stream_len_hint(header: &[u8]) -> Option<u64> {
    let pos = find_subslice(header, b"/Length")?;
    let mut i = pos + 7;
    while i < header.len() && is_pdf_ws(header[i]) {
        i += 1;
    }
    let start = i;
    while i < header.len() && header[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    // Reject indirect reference (`/Length 5 0 R`): check if next non-ws token is digit + `R`.
    let mut j = i;
    while j < header.len() && is_pdf_ws(header[j]) {
        j += 1;
    }
    if j < header.len() && header[j].is_ascii_digit() {
        return None;
    }
    let mut val: u64 = 0;
    for &b in &header[start..i] {
        val = val.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(val)
}

/// O(1) hash-indexed bounded cache of unpacked `/ObjStm` header tables + decoded `Arc<Vec<u8>>`
/// payloads, safely reusable across bump resets and across pages within a `PdfDocument` session!
/// Sized generously (`4096` streams / `1 GiB` cap) so documents with randomly shuffled `/ObjStm`
/// objects (e.g. 1,000,000-page PDFs) decompress each `/ObjStm` at most ONCE!
#[derive(Debug, Default)]
pub struct ObjStmCache {
    items: Vec<UnpackedObjStm>,
    by_id: HashMap<u32, usize>,
    total_bytes: usize,
    total_unpacked_bytes: usize,
    evict_cursor: usize,
    active_stack: SmallVec<[u32; 8]>,
}

const MAX_OBJSTM_CACHE_ITEMS: usize = 4096;
const MAX_OBJSTM_CACHE_BYTES: usize = 1024 * 1024 * 1024;

impl ObjStmCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn insert(&mut self, item: UnpackedObjStm) -> usize {
        let stm_id = item.stm_id;
        let sz = item.raw.len();
        if let Some(&existing) = self.by_id.get(&stm_id) {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(self.items[existing].raw.len())
                .saturating_add(sz);
            self.items[existing] = item;
            return existing;
        }
        if !self.items.is_empty()
            && (self.items.len() >= MAX_OBJSTM_CACHE_ITEMS
                || self.total_bytes.saturating_add(sz) > MAX_OBJSTM_CACHE_BYTES)
        {
            // O(1) ring-slot replacement instead of O(N) Vec::remove(0)!
            let slot = self.evict_cursor % self.items.len();
            self.evict_cursor = self.evict_cursor.wrapping_add(1);
            let old_id = self.items[slot].stm_id;
            self.by_id.remove(&old_id);
            self.total_bytes = self
                .total_bytes
                .saturating_sub(self.items[slot].raw.len())
                .saturating_add(sz);
            self.items[slot] = item;
            self.by_id.insert(stm_id, slot);
            return slot;
        }
        let idx = self.items.len();
        self.total_bytes = self.total_bytes.saturating_add(sz);
        self.items.push(item);
        self.by_id.insert(stm_id, idx);
        idx
    }
}

impl<'bump> ParseArena<'bump> {
    #[inline]
    pub fn extra_buffer_slice(&self, buf_id: u16) -> Option<&'bump [u8]> {
        if buf_id == 0 {
            None
        } else {
            self.extra_buffer_raw((buf_id - 1) as usize)
        }
    }
}

// Helper to expose extra_buffers cleanly without leaking internals.
// Wait: let's add `extra_buffer_raw` directly inside arena.rs via a small impl or edit!
// Let's keep it clean by adding the method in arena.rs right after creating parser.rs.

pub fn extract_filters_and_parms<'bump>(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<(SmallVec<[Atom; 4]>, PredictorParams)> {
    let mut filters = SmallVec::new();
    if let Some(fv) = doc.dict_get_resolved(dict, Atom::FILTER, arena, cache, decompressor)? {
        if let Some(a) = fv.as_atom() {
            filters.push(a);
        } else if let Some(arr) = fv.as_array() {
            let elems: SmallVec<[RawVal; 4]> = arena.array_slice(arr).iter().copied().collect();
            for e in elems {
                let r = doc.resolve(e, arena, cache, decompressor)?;
                if let Some(a) = r.as_atom() {
                    filters.push(a);
                }
            }
        }
    }

    let mut parms = PredictorParams {
        predictor: 1,
        colors: 1,
        bits_per_component: 8,
        columns: 1,
    };
    if let Some(pv) = doc.dict_get_resolved(dict, Atom::DECODE_PARMS, arena, cache, decompressor)? {
        let pdict = if let Some(d) = pv.as_dict() {
            Some(d)
        } else if let Some(arr) = pv.as_array() {
            let elems: SmallVec<[RawVal; 4]> = arena.array_slice(arr).iter().copied().collect();
            let mut found = None;
            for v in elems {
                if let Some(d) = doc.resolve(v, arena, cache, decompressor)?.as_dict() {
                    found = Some(d);
                    if arena.dict_get(d, Atom::PREDICTOR).is_some() {
                        break;
                    }
                }
            }
            found
        } else {
            None
        };
        if let Some(d) = pdict {
            if let Some(v) =
                doc.dict_get_resolved(d, Atom::PREDICTOR, arena, cache, decompressor)?
                && let Some(n) = v.as_i64()
                && n >= 1
            {
                parms.predictor = n as u32;
            }
            if let Some(v) = doc.dict_get_resolved(d, Atom::COLORS, arena, cache, decompressor)?
                && let Some(n) = v.as_i64()
                && n >= 1
            {
                parms.colors = n as u32;
            }
            if let Some(v) =
                doc.dict_get_resolved(d, Atom::BITS_PER_COMPONENT, arena, cache, decompressor)?
                && let Some(n) = v.as_i64()
                && n >= 1
            {
                parms.bits_per_component = n as u32;
            }
            if let Some(v) = doc.dict_get_resolved(d, Atom::COLUMNS, arena, cache, decompressor)?
                && let Some(n) = v.as_i64()
                && n >= 1
            {
                parms.columns = n as u32;
            }
        }
    }

    Ok((filters, parms))
}

/// Strict ISO 32000-1/2 §7.3.8.1 EOL immediately after `stream`: ONLY `\r\n` or `\n`
/// (bare `\r` not followed by `\n` is strictly forbidden!).
#[inline]
pub fn skip_stream_eol_strict(data: &[u8], pos: usize) -> Result<usize> {
    if pos >= data.len() {
        return Err(PdfError::StreamBounds(
            "EOF immediately after stream keyword",
        ));
    }
    match data[pos] {
        b'\n' => Ok(pos + 1),
        b'\r' => {
            if data.get(pos + 1) == Some(&b'\n') {
                Ok(pos + 2)
            } else {
                Err(PdfError::StreamBounds(
                    "bare CR after stream keyword forbidden by ISO 32000-1/2 §7.3.8.1",
                ))
            }
        }
        _ => Err(PdfError::StreamBounds(
            "expected CRLF or LF immediately after stream keyword",
        )),
    }
}

/// Strict ISO 32000-1/2 §7.3.8.1 stream end locator: enforces exact `/Length` bounds and
/// verifies `endstream` follows immediately after an optional single EOL.
pub fn locate_stream_end_strict(
    data: &[u8],
    start: usize,
    declared_len: Option<usize>,
) -> Result<usize> {
    let len = declared_len.ok_or(PdfError::StreamBounds("stream missing /Length"))?;
    let end = start
        .checked_add(len)
        .filter(|&e| e <= data.len())
        .ok_or(PdfError::StreamBounds("stream /Length exceeds file bounds"))?;
    let mut after = end;
    if data.get(after) == Some(&b'\r') {
        after += 1;
        if data.get(after) == Some(&b'\n') {
            after += 1;
        }
    } else if data.get(after) == Some(&b'\n') {
        after += 1;
    }
    if !data[after..].starts_with(b"endstream") {
        return Err(PdfError::StreamBounds(
            "expected 'endstream' immediately after /Length bytes",
        ));
    }
    let after_kw = after + b"endstream".len();
    if after_kw < data.len() && !is_pdf_sep(data[after_kw]) {
        return Err(PdfError::StreamBounds(
            "trailing non-delimiter after 'endstream'",
        ));
    }
    Ok(end)
}

/// Skip the single EOL (`\r\n` or `\n` or `\r`) mandated immediately after `stream`.
#[inline]
pub fn skip_stream_eol(data: &[u8], mut pos: usize) -> usize {
    // Some producers emit trailing spaces before EOL after `stream`.
    while pos < data.len() && data[pos] == b' ' {
        pos += 1;
    }
    if pos < data.len() && data[pos] == b'\r' {
        pos += 1;
        if pos < data.len() && data[pos] == b'\n' {
            pos += 1;
        }
    } else if pos < data.len() && data[pos] == b'\n' {
        pos += 1;
    }
    pos
}

/// Locate the end of stream data using declared `/Length` with safe `endstream` fallback.
pub fn locate_stream_end(data: &[u8], start: usize, declared_len: Option<usize>) -> usize {
    if let Some(len) = declared_len
        && let Some(end) = start.checked_add(len)
        && end <= data.len()
    {
        // Confirm `endstream` appears near `end` (allowing trailing whitespace/CRLF).
        let probe_end = (end + 32).min(data.len());
        if find_subslice(&data[end..probe_end], b"endstream").is_some() {
            return end;
        }
        // Some PDFs include an extra byte or two; still trust declared_len if non-zero
        // unless `endstream` is found earlier/later nearby.
        if let Some(rel) = find_subslice(&data[start..], b"endstream") {
            let es = start + rel;
            return trim_stream_trailing_eol(data, start, es);
        }
        return end;
    }
    if let Some(rel) = find_subslice(&data[start..], b"endstream") {
        trim_stream_trailing_eol(data, start, start + rel)
    } else {
        data.len()
    }
}

#[inline]
fn trim_stream_trailing_eol(data: &[u8], start: usize, mut end: usize) -> usize {
    if end > start && data[end - 1] == b'\n' {
        end -= 1;
        if end > start && data[end - 1] == b'\r' {
            end -= 1;
        }
    } else if end > start && data[end - 1] == b'\r' {
        end -= 1;
    }
    end
}

fn parse_xref_from_eof(
    data: &[u8],
    xref: &mut XRefTable,
    limits: &RenderLimits,
    decompressor: &dyn StreamDecompressor,
) -> Result<()> {
    let tail_start = data.len().saturating_sub(4096);
    let tail = &data[tail_start..];
    let rel = rfind_subslice(tail, b"startxref")
        .ok_or(PdfError::InvalidXRef("missing startxref near EOF"))?;
    let mut cur = Cursor::new(data, tail_start + rel + b"startxref".len(), 0);
    let off_w = cur.read_word();
    let start_offset = parse_i64_fast(off_w)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or(PdfError::InvalidXRef("invalid startxref offset"))?;

    let mut visited_offsets: SmallVec<[usize; 16]> = SmallVec::new();
    let mut pending: SmallVec<[usize; 16]> = SmallVec::new();
    pending.push(start_offset);

    let bump = Bump::new();
    let mut arena = ParseArena::new(&bump);

    let mut hops = 0usize;
    let strict = limits.strictness.is_strict();
    while let Some(offset) = pending.pop() {
        if visited_offsets.contains(&offset) {
            if strict {
                return Err(PdfError::XrefCycle);
            }
            xref.repair_flags.set(RepairFlags::CYCLIC_XREF_SKIPPED);
            continue;
        }
        hops += 1;
        if hops > limits.max_xref_chain {
            return Err(PdfError::RecursionLimit("XRef /Prev chain"));
        }
        visited_offsets.push(offset);
        if offset >= data.len() {
            return Err(PdfError::InvalidXRef("XRef offset past EOF"));
        }

        let mut c = Cursor::new(data, offset, 0);
        c.skip_ws_and_comments();
        if data[c.pos..].starts_with(b"xref")
            && (c.pos + 4 >= data.len() || is_pdf_sep(data[c.pos + 4]))
        {
            c.pos += 4;
            parse_classic_xref_section(&mut c, xref, limits)?;
            // Expect `trailer << ... >>`
            let tw = c.read_word();
            if tw != b"trailer" {
                return Err(PdfError::InvalidXRef("expected trailer after xref"));
            }
            let tv = c.parse_value(&mut arena, limits, 0)?;
            let td = tv
                .as_dict()
                .ok_or(PdfError::InvalidXRef("trailer is not a dictionary"))?;
            if arena.dict_get(td, Atom::XREF_STM).is_some() {
                xref.has_hybrid_xref_stm = true;
            }
            apply_trailer_fields(data, &arena, td, xref, &mut pending);
        } else {
            // PDF 1.5+ Cross-Reference Stream (`<id> <gen> obj << /Type /XRef ... >> stream ...`)
            let _id = c.read_word();
            let _gen = c.read_word();
            let kw = c.read_word();
            if kw != b"obj" {
                return Err(PdfError::InvalidXRef("expected xref or XRef stream obj"));
            }
            let dv = c.parse_value(&mut arena, limits, 0)?;
            let dict = dv
                .as_dict()
                .ok_or(PdfError::InvalidXRef("XRef stream missing dict"))?;
            let sw = c.read_word();
            if sw != b"stream" {
                return Err(PdfError::InvalidXRef("XRef stream missing stream keyword"));
            }
            let data_start = if strict {
                skip_stream_eol_strict(data, c.pos)?
            } else {
                skip_stream_eol(data, c.pos)
            };
            let declared_len = arena
                .dict_get(dict, Atom::LENGTH)
                .and_then(RawVal::as_i64)
                .and_then(|v| usize::try_from(v).ok());
            let data_end = if strict {
                locate_stream_end_strict(data, data_start, declared_len)?
            } else {
                locate_stream_end(data, data_start, declared_len)
            };
            let raw = &data[data_start..data_end];
            parse_xref_stream(&arena, dict, raw, xref, limits, decompressor)?;
            apply_trailer_fields(data, &arena, dict, xref, &mut pending);
        }
    }

    Ok(())
}

/// Recursively decrypt all literal & hex strings contained directly inside an indirect object
/// without following indirect `Ref`s (per ISO 32000-1 §7.6.1).
fn decrypt_val_strings(
    sec: &SecurityHandler,
    obj_num: u32,
    gen_num: u16,
    val: RawVal,
    main_pdf: &[u8],
    arena: &mut ParseArena<'_>,
    depth: u32,
) -> Result<RawVal> {
    if depth > 32 {
        return Ok(val);
    }
    match val.tag {
        ValTag::LitStr | ValTag::HexStr => {
            let raw_bytes = arena.decode_string(main_pdf, val)?;
            let plain = sec.decrypt_string(obj_num, gen_num, &raw_bytes);
            let buf_id = arena.alloc_buffer(&plain)?;
            let span = Span::from_range(0, plain.len())?;
            Ok(RawVal::raw_str(buf_id, span))
        }
        ValTag::Array => {
            if let Some(arr) = val.as_array() {
                for i in 0..(arr.len as usize) {
                    let elem = arena.array_slice(arr)[i];
                    let dec = decrypt_val_strings(
                        sec,
                        obj_num,
                        gen_num,
                        elem,
                        main_pdf,
                        arena,
                        depth + 1,
                    )?;
                    if dec != elem {
                        arena.array_set(arr, i, dec);
                    }
                }
            }
            Ok(val)
        }
        ValTag::Dict => {
            if let Some(dict) = val.as_dict() {
                for i in 0..(dict.len as usize) {
                    let elem = arena.dict_slice(dict)[i].val;
                    let dec = decrypt_val_strings(
                        sec,
                        obj_num,
                        gen_num,
                        elem,
                        main_pdf,
                        arena,
                        depth + 1,
                    )?;
                    if dec != elem {
                        arena.dict_set_val(dict, i, dec);
                    }
                }
            }
            Ok(val)
        }
        _ => Ok(val),
    }
}

fn apply_trailer_fields(
    data: &[u8],
    arena: &ParseArena<'_>,
    dict: DictRef,
    xref: &mut XRefTable,
    pending: &mut SmallVec<[usize; 16]>,
) {
    if xref.root_id.is_none()
        && let Some(r) = arena.dict_get(dict, Atom::ROOT).and_then(RawVal::as_ref)
    {
        xref.root_id = Some(r.obj_id());
    }
    if xref.encrypt_id.is_none()
        && let Some(r) = arena.dict_get(dict, Atom::ENCRYPT).and_then(RawVal::as_ref)
    {
        xref.encrypt_id = Some(r.obj_id());
    }
    if xref.info_id.is_none()
        && let Some(r) = arena.dict_get(dict, Atom::INFO).and_then(RawVal::as_ref)
    {
        xref.info_id = Some(r.obj_id());
    }
    if xref.file_id_0.is_none()
        && let Some(id_arr) = arena.dict_get(dict, Atom::ID).and_then(RawVal::as_array)
        && let Some(&first) = arena.array_slice(id_arr).first()
        && let Ok(bytes) = arena.decode_string(data, first)
    {
        xref.file_id_0 = Some(bytes);
    }
    // Push /Prev first, then /XRefStm so /XRefStm (same revision, higher priority) pops first!
    if let Some(prev) = arena
        .dict_get(dict, Atom::PREV)
        .and_then(RawVal::as_i64)
        .and_then(|v| usize::try_from(v).ok())
    {
        pending.push(prev);
    }
    if let Some(xstm) = arena
        .dict_get(dict, Atom::XREF_STM)
        .and_then(RawVal::as_i64)
        .and_then(|v| usize::try_from(v).ok())
    {
        pending.push(xstm);
    }
}

fn parse_classic_xref_section(
    c: &mut Cursor<'_>,
    xref: &mut XRefTable,
    limits: &RenderLimits,
) -> Result<()> {
    loop {
        c.skip_ws_and_comments();
        if c.pos >= c.data.len() || c.data[c.pos..].starts_with(b"trailer") {
            break;
        }
        let first_w = c.read_word();
        let count_w = c.read_word();
        let Some(first_id) = parse_i64_fast(first_w).and_then(|v| u32::try_from(v).ok()) else {
            return Err(PdfError::InvalidXRef(
                "invalid classic xref subsection start",
            ));
        };
        let Some(count) = parse_i64_fast(count_w).and_then(|v| u32::try_from(v).ok()) else {
            return Err(PdfError::InvalidXRef(
                "invalid classic xref subsection count",
            ));
        };
        if (first_id as usize).saturating_add(count as usize) > limits.max_xref_entries {
            return Err(PdfError::LimitExceeded("max_xref_entries"));
        }
        let strict = limits.strictness.is_strict();
        let mut base_id = first_id;
        for i in 0..count {
            let off_w = c.read_word();
            let gen_w = c.read_word();
            let flag_w = c.read_word();
            // Repair off-by-one broken PDF writers emitting `xref 1 N` starting with
            // `0000000000 65535 f` where object 0 was misnumbered as 1 (lenient only).
            if !strict
                && i == 0
                && base_id == 1
                && flag_w == b"f"
                && parse_i64_fast(off_w) == Some(0)
                && parse_i64_fast(gen_w) == Some(65535)
            {
                xref.repair_flags.set(RepairFlags::XREF_OFF_BY_ONE_BASE);
                base_id = 0;
                continue;
            }
            let id = base_id.saturating_add(i);
            match flag_w {
                b"n" => {
                    let Some(off) = parse_i64_fast(off_w).and_then(|v| u64::try_from(v).ok())
                    else {
                        if strict {
                            return Err(PdfError::InvalidXRef("invalid classic xref offset"));
                        }
                        continue;
                    };
                    let Some(g) = parse_i64_fast(gen_w).and_then(|v| u16::try_from(v).ok()) else {
                        if strict {
                            return Err(PdfError::InvalidXRef("invalid classic xref generation"));
                        }
                        continue;
                    };
                    if off > 0 {
                        xref.set_if_empty(id, XRefEntry::uncompressed(off, g), limits)?;
                    } else if strict {
                        return Err(PdfError::InvalidXRef("zero offset on in-use xref entry"));
                    }
                }
                b"f" => {
                    let off = match parse_i64_fast(off_w).and_then(|v| u64::try_from(v).ok()) {
                        Some(v) => v,
                        None if strict => {
                            return Err(PdfError::InvalidXRef("invalid classic xref free offset"));
                        }
                        None => 0,
                    };
                    let g = match parse_i64_fast(gen_w).and_then(|v| u16::try_from(v).ok()) {
                        Some(v) => v,
                        None if strict => {
                            return Err(PdfError::InvalidXRef(
                                "invalid classic xref free generation",
                            ));
                        }
                        None => 65535,
                    };
                    xref.set_if_empty(id, XRefEntry::explicit_free(off, g), limits)?;
                }
                _ => {
                    if strict {
                        return Err(PdfError::InvalidXRef("expected 'n' or 'f' in classic xref"));
                    }
                }
            }
        }
    }
    Ok(())
}

fn parse_xref_stream(
    arena: &ParseArena<'_>,
    dict: DictRef,
    raw: &[u8],
    xref: &mut XRefTable,
    limits: &RenderLimits,
    decompressor: &dyn StreamDecompressor,
) -> Result<()> {
    // Extract /W [w0 w1 w2]
    let w_arr = arena
        .dict_get(dict, Atom::W)
        .and_then(RawVal::as_array)
        .ok_or(PdfError::InvalidXRef("XRef stream missing /W"))?;
    let w_items = arena.array_slice(w_arr);
    if w_items.len() != 3 {
        return Err(PdfError::InvalidXRef("XRef stream /W must have 3 elements"));
    }
    let w0 = w_items[0].as_i64().unwrap_or(0).clamp(0, 8) as usize;
    let w1 = w_items[1].as_i64().unwrap_or(0).clamp(0, 8) as usize;
    let w2 = w_items[2].as_i64().unwrap_or(0).clamp(0, 8) as usize;
    let entry_size = w0 + w1 + w2;
    if entry_size == 0 {
        return Err(PdfError::InvalidXRef("XRef stream /W sums to zero"));
    }

    let size = arena
        .dict_get(dict, Atom::SIZE)
        .and_then(RawVal::as_i64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);

    // Extract /Filter & /DecodeParms (direct values only for XRef stream per PDF spec)
    let mut filters: SmallVec<[Atom; 4]> = SmallVec::new();
    if let Some(fv) = arena.dict_get(dict, Atom::FILTER) {
        if let Some(a) = fv.as_atom() {
            filters.push(a);
        } else if let Some(arr) = fv.as_array() {
            for e in arena.array_slice(arr) {
                if let Some(a) = e.as_atom() {
                    filters.push(a);
                }
            }
        }
    }
    let mut parms = PredictorParams {
        predictor: 1,
        colors: 1,
        bits_per_component: 8,
        columns: 1,
    };
    if let Some(pv) = arena.dict_get(dict, Atom::DECODE_PARMS) {
        let pdict = pv.as_dict().or_else(|| {
            pv.as_array()
                .and_then(|a| arena.array_slice(a).first().copied())
                .and_then(RawVal::as_dict)
        });
        if let Some(d) = pdict {
            if let Some(v) = arena.dict_get(d, Atom::PREDICTOR).and_then(RawVal::as_i64)
                && v >= 1
            {
                parms.predictor = v as u32;
            }
            if let Some(v) = arena.dict_get(d, Atom::COLORS).and_then(RawVal::as_i64)
                && v >= 1
            {
                parms.colors = v as u32;
            }
            if let Some(v) = arena
                .dict_get(d, Atom::BITS_PER_COMPONENT)
                .and_then(RawVal::as_i64)
                && v >= 1
            {
                parms.bits_per_component = v as u32;
            }
            if let Some(v) = arena.dict_get(d, Atom::COLUMNS).and_then(RawVal::as_i64)
                && v >= 1
            {
                parms.columns = v as u32;
            }
        }
    }

    validate_syntax_container_filters(&filters)?;
    let decoded = decompressor.decode_stream(&filters, &parms, raw, limits.max_stream_bytes)?;

    // Build /Index subsection pairs; defaults to [0, Size].
    let mut subsections: SmallVec<[(u32, u32); 8]> = SmallVec::new();
    if let Some(idx_arr) = arena.dict_get(dict, Atom::INDEX).and_then(RawVal::as_array) {
        let items = arena.array_slice(idx_arr);
        for pair in items.as_chunks::<2>().0 {
            if let (Some(s), Some(c)) = (
                pair[0].as_i64().and_then(|v| u32::try_from(v).ok()),
                pair[1].as_i64().and_then(|v| u32::try_from(v).ok()),
            ) {
                subsections.push((s, c));
            }
        }
    } else {
        subsections.push((0, size));
    }

    // Compute actual entry counts bounded by decoded stream size (prevents hostile /Index OOM!)
    let total_decoded_entries = decoded.len() / entry_size;
    let total_declared: usize = subsections
        .iter()
        .map(|&(_, c)| c as usize)
        .fold(0usize, usize::saturating_add);
    let actual_entries = total_declared.min(total_decoded_entries);

    // Fast lazy path for large XRef streams (> 256,000 entries, e.g. 1,000,000-page PDFs):
    // Keep decoded bytes as a `LazyXRefStream` for O(1) on-demand lookups without expanding millions of structs!
    if actual_entries > 256_000 {
        let mut lazy_subs = Vec::with_capacity(subsections.len());
        let mut byte_pos = 0usize;
        for (first_id, count) in subsections {
            let rem = decoded.len().saturating_sub(byte_pos) / entry_size;
            let eff_count = (count as usize).min(rem) as u32;
            if eff_count == 0 {
                break;
            }
            if (first_id as usize).saturating_add(eff_count as usize) > limits.max_xref_entries {
                return Err(PdfError::LimitExceeded("max_xref_entries"));
            }
            lazy_subs.push((first_id, eff_count, byte_pos));
            byte_pos += eff_count as usize * entry_size;
        }
        lazy_subs.sort_unstable_by_key(|&(first, _, _)| first);
        xref.lazy_streams.push(LazyXRefStream {
            data: Arc::new(decoded),
            w: [w0 as u8, w1 as u8, w2 as u8],
            entry_size: entry_size as u8,
            subsections: lazy_subs,
        });
        return Ok(());
    }

    let mut pos = 0usize;
    for (first_id, count) in subsections {
        for i in 0..count {
            if pos + entry_size > decoded.len() {
                break;
            }
            let f0 = if w0 == 0 {
                1u64
            } else {
                read_be_u64(&decoded[pos..pos + w0])
            };
            let f1 = read_be_u64(&decoded[pos + w0..pos + w0 + w1]);
            let f2 = read_be_u64(&decoded[pos + w0 + w1..pos + entry_size]);
            pos += entry_size;

            let id = first_id.saturating_add(i);
            match f0 {
                0 => {
                    xref.set_if_empty(id, XRefEntry::explicit_free(f1, f2 as u16), limits)?;
                }
                1 => {
                    if f1 > 0 {
                        xref.set_if_empty(id, XRefEntry::uncompressed(f1, f2 as u16), limits)?;
                    } else if limits.strictness.is_strict() {
                        return Err(PdfError::InvalidXRef("zero offset on XRef stream type 1"));
                    }
                }
                2 => {
                    if let Ok(stm_id) = u32::try_from(f1) {
                        xref.set_if_empty(id, XRefEntry::in_obj_stm(stm_id, f2 as u16), limits)?;
                    } else if limits.strictness.is_strict() {
                        return Err(PdfError::InvalidXRef("invalid ObjStm ID in XRef stream"));
                    }
                }
                _ => {
                    if limits.strictness.is_strict() {
                        return Err(PdfError::InvalidXRef("invalid entry type in XRef stream"));
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn read_be_u64(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes {
        v = (v << 8) | (b as u64);
    }
    v
}

/// Linear SIMD fallback recovery: scans entire file for `<id> <gen> obj` headers,
/// locates `/Type /Catalog` (and any `trailer` dict), and even indexes objects inside `/ObjStm`s.
fn build_linear_fallback_xref(
    data: &[u8],
    xref: &mut XRefTable,
    limits: &RenderLimits,
    decompressor: &dyn StreamDecompressor,
) -> Result<()> {
    let headers = scan_obj_headers_simd(data, limits.max_xref_entries);
    for (id, generation, offset) in &headers {
        xref.set_overwrite(*id, XRefEntry::uncompressed(*offset, *generation), limits)?;
    }

    // Try recovering `/Root` and `/Encrypt` from the last `trailer << ... >>` in the file.
    let bump = Bump::new();
    let mut arena = ParseArena::new(&bump);
    if let Some(pos) = rfind_subslice(data, b"trailer") {
        let mut c = Cursor::new(data, pos + b"trailer".len(), 0);
        if let Ok(tv) = c.parse_value(&mut arena, limits, 0)
            && let Some(td) = tv.as_dict()
        {
            let mut dummy = SmallVec::new();
            apply_trailer_fields(data, &arena, td, xref, &mut dummy);
        }
    }

    // Also scan discovered objects for `/Type /Catalog` and `/Type /ObjStm` if needed.
    // Fast-skip any object whose body does not begin with `<<` to prevent O(N^2) scans on hostile
    // files containing hundreds of thousands of unclosed `(` literal strings!
    let mut obj_stms = Vec::new();
    let mut parsed_dicts = 0usize;
    for &(id, _, offset) in &headers {
        let mut c = Cursor::new(data, offset as usize, 0);
        let _ = c.read_word();
        let _ = c.read_word();
        if c.read_word() != b"obj" {
            continue;
        }
        c.skip_ws_and_comments();
        if c.data.get(c.pos..c.pos + 2) != Some(b"<<") {
            continue;
        }
        parsed_dicts += 1;
        if parsed_dicts > 65_536 && xref.root_id.is_some() {
            break;
        }
        if let Ok(v) = c.parse_value(&mut arena, limits, 0)
            && let Some(d) = v.as_dict()
        {
            let typ = arena.dict_get(d, Atom::TYPE).and_then(RawVal::as_atom);
            if xref.root_id.is_none() && typ == Some(Atom::CATALOG) {
                xref.root_id = Some(ObjId(id));
            }
            if typ == Some(Atom::OBJ_STM) {
                obj_stms.push(id);
            }
            if xref.root_id.is_none() && typ == Some(Atom::XREF) {
                let mut dummy = SmallVec::new();
                apply_trailer_fields(data, &arena, d, xref, &mut dummy);
            }
        }
    }

    // If any ObjStms were found during linear recovery, index their members into `xref`!
    if !obj_stms.is_empty() {
        let temp_doc = PdfDocument {
            data,
            xref: xref.clone(),
            limits: *limits,
            header_version: PdfVersion::V1_7,
            security: None,
        };
        let mut cache = ObjStmCache::new();
        for stm_id in obj_stms {
            if cache.total_unpacked_bytes >= limits.max_page_decompressed_bytes / 2 {
                break;
            }
            match temp_doc.unpack_obj_stm(stm_id, &mut arena, &mut cache, decompressor) {
                Ok(unpacked) => {
                    for (idx, &(oid, _)) in unpacked.offsets.iter().enumerate() {
                        if let Ok(idx16) = u16::try_from(idx) {
                            let _ = xref.set_if_empty(
                                oid,
                                XRefEntry::in_obj_stm(stm_id, idx16),
                                limits,
                            );
                        }
                    }
                }
                Err(PdfError::LimitExceeded(_)) => break,
                Err(_) => {}
            }
        }
    }

    Ok(())
}

#[inline]
pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[inline]
pub fn rfind_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

/// Fuzz entry point exercising Stage 1 structural indexing, XRef parsing, page tree walking,
/// and object resolution on arbitrary untrusted byte slices under strict `RenderLimits::fuzz()`.
/// Must NEVER panic!
pub fn fuzz_parse(data: &[u8]) {
    let limits = RenderLimits::fuzz();
    let _idx = crate::simd_lex::StructuralIndex::build(data);
    let _hdrs = scan_obj_headers_simd(data, limits.max_xref_entries);
    if let Ok(doc) = PdfDocument::open(data, limits) {
        let _ = doc.collect_pages(&BasicFlateDecompressor);
        let bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        let mut cache = ObjStmCache::new();
        let mut loaded = 0usize;
        for (id, e) in doc.xref.entries.iter().enumerate() {
            if !e.is_free() {
                let _ = doc.load_object(
                    ObjId(id as u32),
                    &mut arena,
                    &mut cache,
                    &BasicFlateDecompressor,
                );
                loaded += 1;
                if loaded >= 128 {
                    break;
                }
            }
        }
    }
}

#[allow(dead_code)]
fn _check_val_tag_used(t: ValTag) -> u8 {
    t as u8
}

/// Enforce strict filter allowlist on PDF syntax container streams (`/ObjStm` and `/XRef`).
///
/// Permits only lossless byte/encoding filters (`FlateDecode`, `BrotliDecode`, `LZWDecode`,
/// `ASCII85Decode`, `ASCIIHexDecode`, `RunLengthDecode`, plus standard abbreviations) and
/// explicitly rejects image codecs (`JBIG2Decode`, `JPXDecode`, `DCTDecode`, `CCITTFaxDecode`)
/// or unknown filters with [`PdfError::InvalidObjectStreamFilter`].
pub fn validate_syntax_container_filters(filters: &[Atom]) -> Result<()> {
    for &f in filters {
        match f {
            Atom::FLATE_DECODE
            | Atom::FL
            | Atom::BROTLI_DECODE
            | Atom::LZW_DECODE
            | Atom::LZW
            | Atom::ASCII85_DECODE
            | Atom::A85
            | Atom::ASCII_HEX_DECODE
            | Atom::AHX
            | Atom::RUN_LENGTH_DECODE
            | Atom::RL => {}
            Atom::JBIG2_DECODE => return Err(PdfError::InvalidObjectStreamFilter("JBIG2Decode")),
            Atom::JPX_DECODE => return Err(PdfError::InvalidObjectStreamFilter("JPXDecode")),
            Atom::DCT_DECODE | Atom::DCT => {
                return Err(PdfError::InvalidObjectStreamFilter("DCTDecode"));
            }
            Atom::CCITT_FAX_DECODE | Atom::CCF => {
                return Err(PdfError::InvalidObjectStreamFilter("CCITTFaxDecode"));
            }
            _ => return Err(PdfError::InvalidObjectStreamFilter("unsupported_filter")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod objstm_filter_tests {
    use super::*;

    #[test]
    fn syntax_container_filter_allowlist_rejects_image_codecs() {
        assert!(validate_syntax_container_filters(&[]).is_ok());
        assert!(
            validate_syntax_container_filters(&[
                Atom::ASCII85_DECODE,
                Atom::FLATE_DECODE,
                Atom::BROTLI_DECODE,
                Atom::LZW_DECODE,
                Atom::ASCII_HEX_DECODE,
                Atom::RUN_LENGTH_DECODE,
            ])
            .is_ok()
        );
        assert_eq!(
            validate_syntax_container_filters(&[Atom::JBIG2_DECODE]),
            Err(PdfError::InvalidObjectStreamFilter("JBIG2Decode"))
        );
        assert_eq!(
            validate_syntax_container_filters(&[Atom::JPX_DECODE]),
            Err(PdfError::InvalidObjectStreamFilter("JPXDecode"))
        );
        assert_eq!(
            validate_syntax_container_filters(&[Atom::DCT_DECODE]),
            Err(PdfError::InvalidObjectStreamFilter("DCTDecode"))
        );
        assert_eq!(
            validate_syntax_container_filters(&[Atom::CCITT_FAX_DECODE]),
            Err(PdfError::InvalidObjectStreamFilter("CCITTFaxDecode"))
        );
    }

    #[test]
    fn objstm_with_jbig2_filter_is_rejected() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");
        let o1 = pdf.len();
        pdf.extend_from_slice(
            b"1 0 obj\n<< /Type /ObjStm /N 1 /First 4 /Filter /JBIG2Decode /Length 4 >>\nstream\n0000\nendstream\nendobj\n",
        );
        let xref_off = pdf.len();
        pdf.extend_from_slice(
            format!(
                "xref\n0 2\n0000000000 65535 f \n{o1:010} 00000 n \ntrailer\n<< /Size 2 >>\nstartxref\n{xref_off}\n%%EOF\n"
            )
            .as_bytes(),
        );
        let doc = PdfDocument::open(&pdf, RenderLimits::default()).unwrap();
        let bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        let mut cache = ObjStmCache::new();
        let err = doc
            .unpack_obj_stm(1, &mut arena, &mut cache, &BasicFlateDecompressor)
            .unwrap_err();
        assert_eq!(err, PdfError::InvalidObjectStreamFilter("JBIG2Decode"));
    }
}
