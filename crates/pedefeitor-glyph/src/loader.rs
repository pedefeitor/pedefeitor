//! Zero-copy font outline loader backed strictly by `skrifa 0.50` + `read-fonts 0.47`
//! (TrueType, OpenType, CFF, CIDFontType0/2, Type 1 PFA/PFB, and Standard 14 fallbacks).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use read_fonts::TableProvider;
use read_fonts::ps::cff::CffFontRef;
use read_fonts::ps::type1::Type1Font;
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, Engine, HintingInstance, HintingOptions, OutlinePen, Target};
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::cmap::{
    CMapLut, SimpleEncodingKind, encoding_code_to_name, encoding_code_to_unicode,
    glyph_name_to_char, parse_to_unicode_cmap,
};
use crate::outline::GlyphOutline;
use crate::standard14::{
    CjkFallbackOrdering, Standard14, load_cjk_fallback, load_named_system_font, load_standard14,
    load_standard14_unicode,
};
use crate::type1_cs::Type1CharStringTable;

/// Input specification for preparing a `LoadedFont` from a PDF font dictionary.
#[derive(Debug, Clone)]
pub struct FontLoadSpec<'a> {
    pub base_font: &'a str,
    pub font_data: Option<&'a [u8]>,
    pub is_cff: bool,
    pub is_cid: bool,
    pub encoding: SimpleEncodingKind,
    pub differences: &'a [(u8, String)],
    pub cid_to_gid_map: Option<&'a [u8]>,
    pub to_unicode: Option<&'a [u8]>,
    pub flags: u32,
    /// True when `char_code` in `GlyphInstance` is already a BMP Unicode codepoint decoded by a
    /// predefined Adobe CJK CMap (`UniJIS-UTF16-H`, `UniKS-UCS2-H`, `90ms-RKSJ-H/V`, `EUC-H`, `GBK-EUC-H`).
    pub cid_is_unicode: bool,
    pub cjk_ordering: CjkFallbackOrdering,
    /// Optional predefined `Adobe CID -> Unicode` fallback table for non-embedded CJK CID fonts
    /// using `/Identity-H`/`V` or Adobe CID CMaps (inverted from `UniJIS/GB/CNS/KS-UTF16-H`).
    pub cid_to_unicode: Option<&'a [(u16, char)]>,
}

enum FontBackend {
    Sfnt {
        bytes: Arc<Vec<u8>>,
        upem: f32,
        /// Populated for "tricky" TrueType fonts (e.g. `DFKai-SB`, `MingLiU`, `HuaTianKaiTi`)
        /// whose composite glyph outlines require TrueType bytecode interpretation.
        hint_instance: Option<Arc<HintingInstance>>,
        hint_scale: f32,
    },
    BareCff {
        bytes: Arc<Vec<u8>>,
        upem: f32,
    },
    Type1 {
        font: Option<Arc<Type1Font>>,
        upem: f32,
        cs_table: Option<Arc<Type1CharStringTable>>,
        gid_names: Arc<[Option<String>]>,
    },
    Empty,
}

const HASH_UNSET: u64 = 0;
const HASH_EMPTY: u64 = u64::MAX;

#[inline]
fn encode_contour_hash(h: Option<u64>) -> u64 {
    match h {
        None => HASH_EMPTY,
        Some(v) if v == HASH_UNSET || v == HASH_EMPTY => 1,
        Some(v) => v,
    }
}

/// Compiled font handle with a flat `CMapLut`, lock-free contour-hash cache, and zero-copy outline extractor.
pub struct LoadedFont {
    backend: FontBackend,
    pub cmap: CMapLut,
    /// Optional secondary CJK fallback font for non-embedded Adobe CJK CID fonts whose primary
    /// Unicode fallback (Liberation Serif/Sans) lacks CJK ideographs.
    cjk_fallback: Option<Arc<Vec<u8>>>,
    cjk_is_unicode: bool,
    /// True when this font is a substituted system fallback for a non-embedded CID/CJK font
    /// (suppresses `.notdef` tofu boxes when no system CJK font is installed, matching PDFium/Poppler).
    suppress_notdef_fallback: bool,
    /// True when this font fell back to a system/Standard14 substitute (missing or corrupt embed).
    is_fallback: bool,
    /// Lock-free `gid -> contour_hash` cache for simple GIDs (`0..256`), enabling direct
    /// `GlyphAtlas::get` hits across pages without re-running `skrifa`/`CffFontRef` outline extraction!
    simple_hashes: Box<[AtomicU64; 256]>,
    /// Concurrent `gid -> contour_hash` cache for CID/CJK GIDs (`>= 256` or tagged CJK fallback).
    cid_hashes: RwLock<HashMap<u32, u64>>,
}

static FONT_CACHE: OnceLock<Mutex<HashMap<u64, Arc<LoadedFont>>>> = OnceLock::new();

/// Clear cached `LoadedFont` entries (invoked when runtime Standard 14 fallback fonts are registered).
pub(crate) fn clear_font_cache() {
    if let Some(cache) = FONT_CACHE.get()
        && let Ok(mut g) = cache.lock()
    {
        g.clear();
    }
}

fn make_simple_hashes() -> Box<[AtomicU64; 256]> {
    let v: Vec<AtomicU64> = (0..256).map(|_| AtomicU64::new(HASH_UNSET)).collect();
    v.try_into().unwrap_or_else(|_| unreachable!())
}

fn spec_cache_key(spec: &FontLoadSpec<'_>) -> u64 {
    use xxhash_rust::xxh3::Xxh3;
    let mut h = Xxh3::new();
    h.update(spec.base_font.as_bytes());
    h.update(&[
        spec.is_cff as u8,
        spec.is_cid as u8,
        spec.encoding as u8,
        spec.cid_is_unicode as u8,
        spec.cjk_ordering as u8,
    ]);
    h.update(&spec.flags.to_le_bytes());
    if let Some(d) = spec.font_data {
        h.update(&(d.len() as u64).to_le_bytes());
        h.update(d);
    } else {
        h.update(&[0xFF]);
    }
    h.update(&(spec.differences.len() as u32).to_le_bytes());
    for (c, name) in spec.differences {
        h.update(&[*c]);
        h.update(name.as_bytes());
        h.update(&[0]);
    }
    if let Some(m) = spec.cid_to_gid_map {
        h.update(&(m.len() as u64).to_le_bytes());
        h.update(m);
    } else {
        h.update(&[0xFE]);
    }
    if let Some(t) = spec.to_unicode {
        h.update(&(t.len() as u64).to_le_bytes());
        h.update(t);
    } else {
        h.update(&[0xFD]);
    }
    if let Some(c2u) = spec.cid_to_unicode {
        h.update(&(c2u.len() as u64).to_le_bytes());
    } else {
        h.update(&[0xFC]);
    }
    h.digest()
}

impl LoadedFont {
    /// Returns true if this font used a system/Standard14 substitute rather than embedded bytes.
    #[inline]
    pub fn is_fallback(&self) -> bool {
        self.is_fallback
    }

    /// Load a PDF font from the process-wide content-addressed cache (`512` fonts max), avoiding
    /// redundant font stream cloning, CFF/SFNT parsing, and CMap table compilation across pages!
    pub fn load_cached(spec: &FontLoadSpec<'_>) -> Arc<Self> {
        Self::load_cached_arc(spec, None)
    }

    /// Like `load_cached`, but takes an existing `Arc<Vec<u8>>` for `spec.font_data` so cache
    /// misses avoid cloning multi-megabyte embedded SFNT/CFF buffers.
    pub fn load_cached_arc(spec: &FontLoadSpec<'_>, font_arc: Option<Arc<Vec<u8>>>) -> Arc<Self> {
        let key = spec_cache_key(spec);
        let cache = FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(g) = cache.lock()
            && let Some(hit) = g.get(&key)
        {
            return Arc::clone(hit);
        }
        let built = Arc::new(Self::load_with_arc(spec, font_arc));
        // Never cache `FontBackend::Empty` so lazy runtime font registration (e.g. wasm32
        // Standard 14 fetches) is observed immediately on re-render.
        if !matches!(built.backend, FontBackend::Empty)
            && let Ok(mut g) = cache.lock()
        {
            if g.len() >= 512 {
                g.clear();
            }
            g.insert(key, Arc::clone(&built));
        }
        built
    }

    /// Look up a cached `(contour_hash)` for `gid`:
    /// - `None`: outline not yet extracted
    /// - `Some(None)`: outline is empty (skip without extraction)
    /// - `Some(Some(hash))`: exact normalized `contour_hash` for direct `GlyphAtlas::get`!
    #[inline]
    pub fn cached_contour_hash(&self, gid: u32) -> Option<Option<u64>> {
        let raw = if gid < 256 {
            self.simple_hashes[gid as usize].load(Ordering::Relaxed)
        } else {
            self.cid_hashes
                .read()
                .ok()?
                .get(&gid)
                .copied()
                .unwrap_or(HASH_UNSET)
        };
        match raw {
            HASH_UNSET => None,
            HASH_EMPTY => Some(None),
            h => Some(Some(h)),
        }
    }

    /// Record the extracted outline's `contour_hash` (or `None` if empty) into this font's cache.
    #[inline]
    pub fn store_contour_hash(&self, gid: u32, hash: Option<u64>) {
        let enc = encode_contour_hash(hash);
        if gid < 256 {
            self.simple_hashes[gid as usize].store(enc, Ordering::Relaxed);
        } else if let Ok(mut g) = self.cid_hashes.write()
            && g.len() < 16_384
        {
            g.insert(gid, enc);
        }
    }
    /// Load a PDF font (embedded TrueType/OpenType/CFF/Type 1, or Standard 14 / CJK fallback)
    /// and pre-compile its flat `CMapLut`.
    pub fn load(spec: &FontLoadSpec<'_>) -> Self {
        Self::load_with_arc(spec, None)
    }

    fn load_with_arc(spec: &FontLoadSpec<'_>, font_arc: Option<Arc<Vec<u8>>>) -> Self {
        // 1. Try embedded font bytes first (reusing caller's `Arc<Vec<u8>>` zero-copy when given!)
        let embedded = font_arc.filter(|a| !a.is_empty()).or_else(|| {
            spec.font_data
                .filter(|r| !r.is_empty())
                .map(|r| Arc::new(r.to_vec()))
        });
        if let Some(bytes) = embedded
            && let Some(loaded) = Self::try_load_bytes(bytes, spec.is_cff, false, None, spec)
        {
            return loaded;
        }

        // 2. Fallback to metric-compatible PDF Standard 14 font (+ optional CJK fallback font)!
        let cjk_fb = if spec.is_cid && spec.cjk_ordering != CjkFallbackOrdering::None {
            load_cjk_fallback(spec.cjk_ordering).map(|f| f.bytes)
        } else {
            None
        };
        let std14 = Standard14::match_font(spec.base_font, spec.flags);
        let prefer_ttf = spec.is_cid || !Standard14::is_standard14_name(spec.base_font);
        let fb_opt = if !spec.is_cid {
            load_named_system_font(spec.base_font, spec.flags).or_else(|| {
                if prefer_ttf {
                    load_standard14_unicode(std14).or_else(|| load_standard14(std14))
                } else {
                    load_standard14(std14)
                }
            })
        } else if prefer_ttf {
            load_standard14_unicode(std14).or_else(|| load_standard14(std14))
        } else {
            load_standard14(std14)
        };
        let mut fallback_spec = spec.clone();
        if matches!(fallback_spec.encoding, SimpleEncodingKind::BuiltIn) {
            match std14 {
                Standard14::ZapfDingbats => {
                    fallback_spec.encoding = SimpleEncodingKind::ZapfDingbats;
                }
                Standard14::Symbol => {
                    fallback_spec.encoding = SimpleEncodingKind::Symbol;
                }
                _ => {}
            }
        }
        if let Some(fb) = fb_opt
            && let Some(mut loaded) = Self::try_load_bytes(
                fb.bytes,
                false,
                true,
                cjk_fb.as_deref().map(Vec::as_slice),
                &fallback_spec,
            )
        {
            loaded.cjk_fallback = cjk_fb;
            loaded.cjk_is_unicode = spec.cid_is_unicode;
            loaded.suppress_notdef_fallback = true;
            return loaded;
        }
        if let Some(cjk_bytes) = cjk_fb
            && let Some(mut loaded) = Self::try_load_bytes(cjk_bytes, false, true, None, spec)
        {
            loaded.cjk_is_unicode = spec.cid_is_unicode;
            loaded.suppress_notdef_fallback = true;
            return loaded;
        }

        Self {
            backend: FontBackend::Empty,
            cmap: CMapLut::simple([0u32; 256]),
            cjk_fallback: None,
            cjk_is_unicode: false,
            suppress_notdef_fallback: false,
            is_fallback: true,
            simple_hashes: make_simple_hashes(),
            cid_hashes: RwLock::new(HashMap::new()),
        }
    }

    fn try_load_bytes(
        mut bytes: Arc<Vec<u8>>,
        hint_cff: bool,
        is_fallback: bool,
        cjk_fallback: Option<&[u8]>,
        spec: &FontLoadSpec<'_>,
    ) -> Option<Self> {
        // A. Try SFNT (TrueType / OpenType / OpenType-CFF / TTC Collection) via `skrifa::FontRef`
        if !hint_cff && FontRef::from_index(&bytes, 0).is_ok() {
            // Repair broken embedded TrueType `loca` tables (truncated or non-monotonic `loca`
            // entries emitted by legacy generators) before passing to skrifa.
            if !is_fallback && let Some(repaired) = repair_broken_ttf_loca(&bytes) {
                bytes = Arc::new(repaired);
            }
            if let Ok(font_ref) = FontRef::from_index(&bytes, 0) {
                // Reject blatantly corrupt SFNT fonts (shifted `head` table with wrong
                // magicNumber / `upem == 0`, or corrupt `cmap` table) so we fall back cleanly
                // to the metric-compatible Standard 14 outline font.
                let has_corrupt_head = font_ref
                    .head()
                    .map(|h| h.magic_number() != 0x5F0F_3CF5 || h.units_per_em() < 16)
                    .unwrap_or(true);
                let has_corrupt_cmap = !spec.is_cid
                    && font_ref
                        .table_data(read_fonts::types::Tag::new(b"cmap"))
                        .is_some()
                    && font_ref.cmap().is_err();
                if !has_corrupt_head && !has_corrupt_cmap {
                    let upem = font_ref
                        .head()
                        .map(|h| h.units_per_em().max(1) as f32)
                        .unwrap_or(1000.0);
                    let (hint_instance, hint_scale) =
                        build_tricky_hint_instance(&font_ref, upem, is_fallback, spec.base_font);
                    let cmap = build_sfnt_cmap(&font_ref, cjk_fallback, is_fallback, spec);
                    return Some(Self {
                        backend: FontBackend::Sfnt {
                            bytes,
                            upem,
                            hint_instance,
                            hint_scale,
                        },
                        cmap,
                        cjk_fallback: None,
                        cjk_is_unicode: false,
                        suppress_notdef_fallback: false,
                        is_fallback,
                        simple_hashes: make_simple_hashes(),
                        cid_hashes: RwLock::new(HashMap::new()),
                    });
                }
            }
        }

        // B. Try Bare CFF (`Type1C` / `CIDFontType0C`) via `read_fonts::ps::cff::CffFontRef`
        if let Ok(cff) = CffFontRef::new_cff(&bytes, 0, None) {
            let cmap = build_cff_cmap(&cff, spec);
            return Some(Self {
                backend: FontBackend::BareCff {
                    bytes,
                    upem: 1000.0,
                },
                cmap,
                cjk_fallback: None,
                cjk_is_unicode: false,
                suppress_notdef_fallback: false,
                is_fallback,
                simple_hashes: make_simple_hashes(),
                cid_hashes: RwLock::new(HashMap::new()),
            });
        }

        // C. Try PostScript Type 1 (`PFA` / `PFB`) via `read_fonts::ps::type1::Type1Font`
        if let Ok(t1) = Type1Font::new(&bytes) {
            let upem = t1.upem().max(1) as f32;
            let cmap = build_type1_cmap(&t1, is_fallback, spec);
            let cs_table = if !t1.is_cid_keyed() {
                Type1CharStringTable::parse(&bytes).map(Arc::new)
            } else {
                None
            };
            let gid_names: Arc<[Option<String>]> = if cs_table.is_some() {
                let mut max_gid = 0usize;
                for (gid, _) in t1.glyph_names() {
                    max_gid = max_gid.max(gid.to_u32() as usize + 1);
                }
                let mut names = vec![None; max_gid.min(65_536)];
                for (gid, name) in t1.glyph_names() {
                    let idx = gid.to_u32() as usize;
                    if idx < names.len() {
                        names[idx] = Some(name.to_string());
                    }
                }
                names.into()
            } else {
                Arc::from([])
            };
            return Some(Self {
                backend: FontBackend::Type1 {
                    font: Some(Arc::new(t1)),
                    upem,
                    cs_table,
                    gid_names,
                },
                cmap,
                cjk_fallback: None,
                cjk_is_unicode: false,
                suppress_notdef_fallback: false,
                is_fallback,
                simple_hashes: make_simple_hashes(),
                cid_hashes: RwLock::new(HashMap::new()),
            });
        }

        // C2. Pure-Rust PostScript Type 1 fallback for fonts whose eexec prologue contains
        // arbitrary PostScript expressions (e.g. conditionals before `/Subrs` / `/CharStrings`).
        if let Some(cs_table) = Type1CharStringTable::parse(&bytes) {
            let (cmap, gid_names) = build_native_type1_cmap(&cs_table, spec);
            return Some(Self {
                backend: FontBackend::Type1 {
                    font: None,
                    upem: 1000.0,
                    cs_table: Some(Arc::new(cs_table)),
                    gid_names,
                },
                cmap,
                cjk_fallback: None,
                cjk_is_unicode: false,
                suppress_notdef_fallback: false,
                is_fallback,
                simple_hashes: make_simple_hashes(),
                cid_hashes: RwLock::new(HashMap::new()),
            });
        }

        // D. Final retry as SFNT even if hint_cff was true (some PDFs tag OTF as FontFile3)
        if hint_cff && let Ok(font_ref) = FontRef::from_index(&bytes, 0) {
            let upem = font_ref
                .head()
                .map(|h| h.units_per_em().max(1) as f32)
                .unwrap_or(1000.0);
            let (hint_instance, hint_scale) =
                build_tricky_hint_instance(&font_ref, upem, is_fallback, spec.base_font);
            let cmap = build_sfnt_cmap(&font_ref, cjk_fallback, is_fallback, spec);
            return Some(Self {
                backend: FontBackend::Sfnt {
                    bytes,
                    upem,
                    hint_instance,
                    hint_scale,
                },
                cmap,
                cjk_fallback: None,
                cjk_is_unicode: false,
                suppress_notdef_fallback: false,
                is_fallback,
                simple_hashes: make_simple_hashes(),
                cid_hashes: RwLock::new(HashMap::new()),
            });
        }

        None
    }

    /// Map a PDF character code to its font `GlyphId` in O(1) time via the flat `CMapLut`.
    /// When the primary fallback lacks a CJK Unicode glyph and a secondary CJK fallback font is
    /// loaded, returns a tagged GID (`0x8000_0000 | cjk_gid`).
    #[inline]
    pub fn map_char_code(&self, code: u16) -> u32 {
        let gid = self.cmap.map(code);
        if gid == 0
            && self.cjk_is_unicode
            && code >= 0x80
            && let Some(ref cjk_bytes) = self.cjk_fallback
            && let Ok(font_ref) = FontRef::from_index(cjk_bytes, 0)
            && let Some(cjk_gid) = font_ref.charmap().map(code as u32)
            && cjk_gid.to_u32() != 0
        {
            return 0x8000_0000 | cjk_gid.to_u32();
        }
        gid
    }

    /// Return the font's native horizontal advance width in 1/1000 em units (used to horizontally
    /// fit substituted non-embedded fonts to explicit PDF `/Widths`).
    pub fn glyph_advance_1000(&self, gid: u32) -> Option<f32> {
        if (gid & 0x8000_0000) != 0 {
            let cjk_bytes = self.cjk_fallback.as_ref()?;
            let font_ref = FontRef::from_index(cjk_bytes, 0).ok()?;
            let upem = font_ref
                .head()
                .map(|h| h.units_per_em().max(1) as f32)
                .unwrap_or(1000.0);
            let adv = font_ref
                .glyph_metrics(Size::unscaled(), LocationRef::default())
                .advance_width(GlyphId::new(gid & 0x7FFF_FFFF))?;
            return Some(adv * (1000.0 / upem));
        }
        let glyph_id = GlyphId::new(gid);
        match &self.backend {
            FontBackend::Sfnt { bytes, upem, .. } => {
                let font_ref = FontRef::from_index(bytes, 0).ok()?;
                let adv = font_ref
                    .glyph_metrics(Size::unscaled(), LocationRef::default())
                    .advance_width(glyph_id)?;
                Some(adv * (1000.0 / *upem))
            }
            FontBackend::Type1 {
                font,
                upem,
                cs_table,
                gid_names,
            } => {
                if let Some(ref f) = *font {
                    let adv = f.advance(glyph_id, None).ok()??;
                    return Some(adv * (1000.0 / *upem));
                }
                let tbl = cs_table.as_ref()?;
                let name = gid_names.get(gid as usize)?.as_deref()?;
                tbl.glyph_advance_1000(name)
            }
            FontBackend::BareCff { bytes, upem } => {
                let cff = CffFontRef::new_cff(bytes, 0, Some(*upem as i32)).ok()?;
                let subfont_idx = cff.subfont_index(glyph_id).unwrap_or(0);
                let subfont = cff.subfont(subfont_idx, &[]).ok()?;
                let adv = cff.advance(&subfont, glyph_id, &[], None).ok()??;
                Some(adv * (1000.0 / *upem))
            }
            FontBackend::Empty => None,
        }
    }

    /// Extract normalized unhinted outline commands (1.0 = 1 em, Y-up) and compute `xxh3_64`
    /// contour hash. PDF renderers (MuPDF, PDFium, Poppler, CoreGraphics) intentionally extract
    /// unhinted outlines (`FT_LOAD_NO_HINTING`) so TrueType bytecode hints (`prep`/`fpgm`) do not
    /// snap thin serifs or CJK strokes to distorted full-pixel bars at small sizes (`8..16 ppem`).
    pub fn extract_outline(&self, gid: u32, _ppem: f32, _axis_aligned: bool) -> GlyphOutline {
        let mut outline = GlyphOutline::default();
        if (gid & 0x8000_0000) != 0 {
            if let Some(ref cjk_bytes) = self.cjk_fallback
                && let Ok(font_ref) = FontRef::from_index(cjk_bytes, 0)
            {
                let upem = font_ref
                    .head()
                    .map(|h| h.units_per_em().max(1) as f32)
                    .unwrap_or(1000.0);
                if let Some(glyph) = font_ref
                    .outline_glyphs()
                    .get(GlyphId::new(gid & 0x7FFF_FFFF))
                {
                    let mut pen = ScaledPen {
                        inv_scale: 1.0 / upem,
                        out: &mut outline,
                    };
                    let _ = glyph.draw(
                        DrawSettings::unhinted(Size::unscaled(), LocationRef::default()),
                        &mut pen,
                    );
                }
            }
            if !outline.is_empty() {
                outline.compute_hash();
            }
            return outline;
        }
        if gid == 0 && (self.suppress_notdef_fallback || matches!(self.backend, FontBackend::Empty))
        {
            return outline;
        }
        let glyph_id = GlyphId::new(gid);

        match &self.backend {
            FontBackend::Sfnt {
                bytes,
                upem,
                hint_instance,
                hint_scale,
            } => {
                if let Ok(font_ref) = FontRef::from_index(bytes, 0) {
                    let outlines = font_ref.outline_glyphs();
                    if let Some(glyph) = outlines.get(glyph_id) {
                        if let Some(ref hi) = *hint_instance {
                            let mut pen = ScaledPen {
                                inv_scale: 1.0 / *hint_scale,
                                out: &mut outline,
                            };
                            let _ = glyph.draw(DrawSettings::hinted(hi, false), &mut pen);
                        } else {
                            let mut pen = ScaledPen {
                                inv_scale: 1.0 / *upem,
                                out: &mut outline,
                            };
                            let _ = glyph.draw(
                                DrawSettings::unhinted(Size::unscaled(), LocationRef::default()),
                                &mut pen,
                            );
                        }
                    }
                }
            }
            FontBackend::BareCff { bytes, upem } => {
                if let Ok(cff) = CffFontRef::new_cff(bytes, 0, Some(*upem as i32)) {
                    let subfont_idx = cff.subfont_index(glyph_id).unwrap_or(0);
                    if let Ok(subfont) = cff.subfont(subfont_idx, &[]) {
                        let mut sink = ScaledPen {
                            inv_scale: 1.0 / *upem,
                            out: &mut outline,
                        };
                        let _ = cff.draw(&subfont, glyph_id, &[], None, &mut sink);
                    }
                }
            }
            FontBackend::Type1 {
                font,
                upem,
                cs_table,
                gid_names,
            } => {
                let drew_custom = cs_table
                    .as_ref()
                    .and_then(|tbl| {
                        gid_names
                            .get(gid as usize)
                            .and_then(|n| n.as_deref())
                            .map(|name| tbl.draw_glyph(name, &mut outline))
                    })
                    .unwrap_or(false);
                if !drew_custom && let Some(ref f) = *font {
                    let mut sink = ScaledPen {
                        inv_scale: 1.0 / *upem,
                        out: &mut outline,
                    };
                    let _ = f.default_instance().draw(glyph_id, None, &mut sink);
                }
            }
            FontBackend::Empty => {}
        }

        if !outline.is_empty() {
            outline.compute_hash();
            if outline.contour_hash == HASH_UNSET || outline.contour_hash == HASH_EMPTY {
                outline.contour_hash = 1;
            }
            self.store_contour_hash(gid, Some(outline.contour_hash));
        } else {
            self.store_contour_hash(gid, None);
        }
        outline
    }

    /// Batch-extract normalized unhinted outlines for a slice of GIDs, parsing `CffFontRef` /
    /// `FontRef` / `Type1Instance` once per font (avoids O(N) CFF header + subfont re-parsing
    /// on dense Type1C / CIDFontType0C pages).
    pub fn extract_outlines_batch(&self, gids: &[u32]) -> Vec<(u32, GlyphOutline)> {
        let mut out = Vec::with_capacity(gids.len());
        match &self.backend {
            FontBackend::BareCff { bytes, upem } => {
                let cff_opt = CffFontRef::new_cff(bytes, 0, Some(*upem as i32)).ok();
                let mut subfont_cache: Vec<(u16, read_fonts::ps::cff::Subfont)> = Vec::new();
                for &gid in gids {
                    if (gid & 0x8000_0000) != 0 {
                        out.push((gid, self.extract_outline(gid, 0.0, true)));
                        continue;
                    }
                    let mut outline = GlyphOutline::default();
                    if !(gid == 0 && self.suppress_notdef_fallback)
                        && let Some(ref cff) = cff_opt
                    {
                        let glyph_id = GlyphId::new(gid);
                        let subfont_idx = cff.subfont_index(glyph_id).unwrap_or(0);
                        let sf_pos = subfont_cache
                            .iter()
                            .position(|(idx, _)| *idx == subfont_idx);
                        let sf_ref = if let Some(pos) = sf_pos {
                            Some(&subfont_cache[pos].1)
                        } else if let Ok(sf) = cff.subfont(subfont_idx, &[]) {
                            subfont_cache.push((subfont_idx, sf));
                            Some(&subfont_cache.last().unwrap().1)
                        } else {
                            None
                        };
                        if let Some(subfont) = sf_ref {
                            let mut sink = ScaledPen {
                                inv_scale: 1.0 / *upem,
                                out: &mut outline,
                            };
                            let _ = cff.draw(subfont, glyph_id, &[], None, &mut sink);
                        }
                    }
                    if !outline.is_empty() {
                        outline.compute_hash();
                        if outline.contour_hash == HASH_UNSET || outline.contour_hash == HASH_EMPTY
                        {
                            outline.contour_hash = 1;
                        }
                        self.store_contour_hash(gid, Some(outline.contour_hash));
                    } else {
                        self.store_contour_hash(gid, None);
                    }
                    out.push((gid, outline));
                }
            }
            FontBackend::Sfnt {
                bytes,
                upem,
                hint_instance,
                hint_scale,
            } => {
                let font_opt = FontRef::from_index(bytes, 0).ok();
                let outlines_opt = font_opt.as_ref().map(|f| f.outline_glyphs());
                for &gid in gids {
                    if (gid & 0x8000_0000) != 0 {
                        out.push((gid, self.extract_outline(gid, 0.0, true)));
                        continue;
                    }
                    let mut outline = GlyphOutline::default();
                    if !(gid == 0 && self.suppress_notdef_fallback)
                        && let Some(ref outlines) = outlines_opt
                        && let Some(glyph) = outlines.get(GlyphId::new(gid))
                    {
                        if let Some(ref hi) = *hint_instance {
                            let mut pen = ScaledPen {
                                inv_scale: 1.0 / *hint_scale,
                                out: &mut outline,
                            };
                            let _ = glyph.draw(DrawSettings::hinted(hi, false), &mut pen);
                        } else {
                            let mut pen = ScaledPen {
                                inv_scale: 1.0 / *upem,
                                out: &mut outline,
                            };
                            let _ = glyph.draw(
                                DrawSettings::unhinted(Size::unscaled(), LocationRef::default()),
                                &mut pen,
                            );
                        }
                    }
                    if !outline.is_empty() {
                        outline.compute_hash();
                        if outline.contour_hash == HASH_UNSET || outline.contour_hash == HASH_EMPTY
                        {
                            outline.contour_hash = 1;
                        }
                        self.store_contour_hash(gid, Some(outline.contour_hash));
                    } else {
                        self.store_contour_hash(gid, None);
                    }
                    out.push((gid, outline));
                }
            }
            FontBackend::Type1 {
                font,
                upem,
                cs_table,
                gid_names,
            } => {
                let inst = font.as_ref().map(|f| f.default_instance());
                for &gid in gids {
                    if (gid & 0x8000_0000) != 0 {
                        out.push((gid, self.extract_outline(gid, 0.0, true)));
                        continue;
                    }
                    let mut outline = GlyphOutline::default();
                    if !(gid == 0 && self.suppress_notdef_fallback) {
                        let drew_custom = cs_table
                            .as_ref()
                            .and_then(|tbl| {
                                gid_names
                                    .get(gid as usize)
                                    .and_then(|n| n.as_deref())
                                    .map(|name| tbl.draw_glyph(name, &mut outline))
                            })
                            .unwrap_or(false);
                        if !drew_custom && let Some(ref inst) = inst {
                            let mut sink = ScaledPen {
                                inv_scale: 1.0 / *upem,
                                out: &mut outline,
                            };
                            let _ = inst.draw(GlyphId::new(gid), None, &mut sink);
                        }
                    }
                    if !outline.is_empty() {
                        outline.compute_hash();
                        if outline.contour_hash == HASH_UNSET || outline.contour_hash == HASH_EMPTY
                        {
                            outline.contour_hash = 1;
                        }
                        self.store_contour_hash(gid, Some(outline.contour_hash));
                    } else {
                        self.store_contour_hash(gid, None);
                    }
                    out.push((gid, outline));
                }
            }
            FontBackend::Empty => {
                for &gid in gids {
                    self.store_contour_hash(gid, None);
                    out.push((gid, GlyphOutline::default()));
                }
            }
        }
        out
    }
}

struct ScaledPen<'a> {
    inv_scale: f32,
    out: &'a mut GlyphOutline,
}

impl OutlinePen for ScaledPen<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.out.verbs.push(0);
        self.out.coords.push(x * self.inv_scale);
        self.out.coords.push(y * self.inv_scale);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.out.verbs.push(1);
        self.out.coords.push(x * self.inv_scale);
        self.out.coords.push(y * self.inv_scale);
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.out.verbs.push(2);
        self.out.coords.push(cx0 * self.inv_scale);
        self.out.coords.push(cy0 * self.inv_scale);
        self.out.coords.push(x * self.inv_scale);
        self.out.coords.push(y * self.inv_scale);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.out.verbs.push(3);
        self.out.coords.push(cx0 * self.inv_scale);
        self.out.coords.push(cy0 * self.inv_scale);
        self.out.coords.push(cx1 * self.inv_scale);
        self.out.coords.push(cy1 * self.inv_scale);
        self.out.coords.push(x * self.inv_scale);
        self.out.coords.push(y * self.inv_scale);
    }

    fn close(&mut self) {
        self.out.verbs.push(4);
    }
}

/// Repair two real-world broken TrueType `loca` table patterns found in embedded PDF subsets:
/// 1. Truncated `loca` where `maxp.numGlyphs` exceeds the entries present in `loca`:
///    clamp `maxp.numGlyphs` to `(loca_len / entry_size) - 1`.
/// 2. Non-monotonic `loca` where `loca[i] > loca[i + 1]` (e.g. legacy FOP subsets):
///    repack `glyf` and `loca` in strictly monotonic GID order using each glyph's
///    `[off, next_larger_unique_off]` range.
fn repair_broken_ttf_loca(bytes: &[u8]) -> Option<Vec<u8>> {
    // Only operate on single SFNT (`00010000` / `true`) with glyf/loca/head/maxp tables
    if bytes.len() < 12 || !(bytes.starts_with(&[0, 1, 0, 0]) || bytes.starts_with(b"true")) {
        return None;
    }
    let num_tables = u16::from_be_bytes([bytes[4], bytes[5]]) as usize;
    if 12 + num_tables * 16 > bytes.len() {
        return None;
    }
    let mut head_rec: Option<(usize, usize)> = None;
    let mut maxp_rec: Option<(usize, usize)> = None;
    let mut loca_rec: Option<(usize, usize, usize)> = None; // (dir_idx, off, len)
    let mut glyf_rec: Option<(usize, usize, usize)> = None;
    for i in 0..num_tables {
        let base = 12 + i * 16;
        let tag = &bytes[base..base + 4];
        let off = u32::from_be_bytes([
            bytes[base + 8],
            bytes[base + 9],
            bytes[base + 10],
            bytes[base + 11],
        ]) as usize;
        let len = u32::from_be_bytes([
            bytes[base + 12],
            bytes[base + 13],
            bytes[base + 14],
            bytes[base + 15],
        ]) as usize;
        if off.saturating_add(len) > bytes.len() {
            continue;
        }
        match tag {
            b"head" => head_rec = Some((off, len)),
            b"maxp" => maxp_rec = Some((off, len)),
            b"loca" => loca_rec = Some((i, off, len)),
            b"glyf" => glyf_rec = Some((i, off, len)),
            _ => {}
        }
    }
    let (head_off, head_len) = head_rec?;
    let (maxp_off, maxp_len) = maxp_rec?;
    let (loca_idx, loca_off, loca_len) = loca_rec?;
    let (glyf_idx, glyf_off, glyf_len) = glyf_rec?;
    if head_len < 54 || maxp_len < 6 {
        return None;
    }
    let index_to_loc_format = i16::from_be_bytes([bytes[head_off + 50], bytes[head_off + 51]]);
    let num_glyphs = u16::from_be_bytes([bytes[maxp_off + 4], bytes[maxp_off + 5]]) as usize;

    // Case 0: Corrupted/byte-swapped `head.indexToLocFormat` (e.g. `256 = 0x0100`):
    // infer format `0` (u16) or `1` (u32) from `loca_len` vs `(num_glyphs + 1)` and patch `head[50..52]`.
    let (entry_size, bad_loca_fmt) = match index_to_loc_format {
        0 => (2usize, None),
        1 => (4usize, None),
        _ => {
            if num_glyphs > 0 && loca_len >= (num_glyphs + 1) * 4 {
                (4usize, Some(1i16))
            } else if num_glyphs > 0 && loca_len >= (num_glyphs + 1) * 2 {
                (2usize, Some(0i16))
            } else {
                return None;
            }
        }
    };
    if let Some(fixed_fmt) = bad_loca_fmt {
        let mut out = bytes.to_vec();
        let fb = fixed_fmt.to_be_bytes();
        out[head_off + 50] = fb[0];
        out[head_off + 51] = fb[1];
        return Some(out);
    }

    let max_loca_glyphs = (loca_len / entry_size).saturating_sub(1);

    // Case 1: Truncated `loca` table -> clamp `maxp.numGlyphs` in-place
    if max_loca_glyphs < num_glyphs && max_loca_glyphs >= 1 {
        let mut out = bytes.to_vec();
        let clamped = (max_loca_glyphs as u16).to_be_bytes();
        out[maxp_off + 4] = clamped[0];
        out[maxp_off + 5] = clamped[1];
        return Some(out);
    }

    // Read all `num_glyphs + 1` loca offsets and check monotonicity
    if (num_glyphs + 1) * entry_size > loca_len || num_glyphs == 0 {
        return None;
    }
    let mut offs = Vec::with_capacity(num_glyphs + 1);
    for g in 0..=num_glyphs {
        let p = loca_off + g * entry_size;
        let o = if entry_size == 2 {
            (u16::from_be_bytes([bytes[p], bytes[p + 1]]) as usize) * 2
        } else {
            u32::from_be_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]) as usize
        };
        offs.push(o.min(glyf_len));
    }
    let is_monotonic = offs.windows(2).all(|w| w[0] <= w[1]);
    if is_monotonic {
        return None;
    }

    // Case 2: Non-monotonic `loca` -> repack `glyf` + 32-bit `loca` cleanly.
    let mut sorted_unique: Vec<usize> = offs.iter().copied().filter(|&o| o <= glyf_len).collect();
    sorted_unique.push(glyf_len);
    sorted_unique.sort_unstable();
    sorted_unique.dedup();

    let glyf_src = &bytes[glyf_off..glyf_off + glyf_len];
    let mut new_glyf = Vec::with_capacity(glyf_len + num_glyphs * 4);
    let mut new_loca = Vec::with_capacity((num_glyphs + 1) * 4);
    for g in 0..num_glyphs {
        let start = offs[g];
        let next_raw = offs[g + 1];
        let end = if next_raw >= start && next_raw <= glyf_len {
            next_raw
        } else {
            // Find the smallest sorted boundary strictly greater than `start`
            let idx = sorted_unique.partition_point(|&x| x <= start);
            sorted_unique.get(idx).copied().unwrap_or(glyf_len)
        };
        new_loca.extend_from_slice(&(new_glyf.len() as u32).to_be_bytes());
        if end > start && end <= glyf_src.len() {
            new_glyf.extend_from_slice(&glyf_src[start..end]);
            while !new_glyf.len().is_multiple_of(4) {
                new_glyf.push(0);
            }
        }
    }
    new_loca.extend_from_slice(&(new_glyf.len() as u32).to_be_bytes());

    let mut out = bytes.to_vec();
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    let new_glyf_off = out.len() as u32;
    let new_glyf_len = new_glyf.len() as u32;
    out.extend_from_slice(&new_glyf);
    let new_loca_off = out.len() as u32;
    let new_loca_len = new_loca.len() as u32;
    out.extend_from_slice(&new_loca);

    // Force `head.indexToLocFormat = 1` (32-bit loca offsets) and update table directory entries
    out[head_off + 50] = 0;
    out[head_off + 51] = 1;
    let g_dir = 12 + glyf_idx * 16;
    out[g_dir + 8..g_dir + 12].copy_from_slice(&new_glyf_off.to_be_bytes());
    out[g_dir + 12..g_dir + 16].copy_from_slice(&new_glyf_len.to_be_bytes());
    let l_dir = 12 + loca_idx * 16;
    out[l_dir + 8..l_dir + 12].copy_from_slice(&new_loca_off.to_be_bytes());
    out[l_dir + 12..l_dir + 16].copy_from_slice(&new_loca_len.to_be_bytes());
    Some(out)
}

fn parse_direct_gid_name(name: &str, num_glyphs: u32) -> Option<u32> {
    // Handle `/gNNN`, `/GNNN`, `/gidNNN`, `/GIDNNN` synthetic subset glyph names:
    // - 4-hex-digit names starting with `0` or containing `a-f`/`A-F` (e.g. `/g0024`, `/g003a`)
    //   encode hexadecimal GIDs.
    // - Pure decimal names without leading zero (e.g. `/g5167`, `/g982`) encode decimal GIDs.
    let rest = name
        .strip_prefix("gid")
        .or_else(|| name.strip_prefix("GID"))
        .or_else(|| name.strip_prefix('g'))
        .or_else(|| name.strip_prefix('G'))?;
    if rest.is_empty() {
        return None;
    }
    let has_hex_letter = rest.bytes().any(|b| matches!(b, b'a'..=b'f' | b'A'..=b'F'));
    let is_hex_gid = rest.bytes().all(|b| b.is_ascii_hexdigit())
        && (has_hex_letter || (rest.len() == 4 && rest.starts_with('0')));
    let gid = if is_hex_gid {
        u32::from_str_radix(rest, 16).ok()?
    } else if rest.bytes().all(|b| b.is_ascii_digit()) {
        rest.parse::<u32>().ok()?
    } else {
        return None;
    };
    if num_glyphs == 0 || gid < num_glyphs {
        return Some(gid);
    }
    None
}

/// Parse an SFNT `post` v1.0 / v2.0 table in a single `O(N)` linear pass (avoiding
/// `read-fonts`'s `O(N^2)` Pascal-string scan on `post.glyph_name(gid)` for large CJK subsets).
fn extract_sfnt_post_names<'a>(font_ref: &FontRef<'a>, num_glyphs: u32) -> Vec<(&'a str, u32)> {
    let Some(data) = font_ref.table_data(read_fonts::types::Tag::new(b"post")) else {
        return Vec::new();
    };
    let bytes = data.as_bytes();
    if bytes.len() < 32 {
        return Vec::new();
    }
    let version = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let mut names: Vec<(&'a str, u32)> = Vec::new();
    if version == 0x0001_0000 {
        let limit = (num_glyphs as usize).min(read_fonts::tables::post::DEFAULT_GLYPH_NAMES.len());
        names.reserve(limit);
        for (gid, &n) in read_fonts::tables::post::DEFAULT_GLYPH_NAMES
            .iter()
            .enumerate()
            .take(limit)
        {
            names.push((n, gid as u32));
        }
    } else if version == 0x0002_0000 && bytes.len() >= 34 {
        let table_n = u16::from_be_bytes([bytes[32], bytes[33]]) as usize;
        let limit = table_n.min(num_glyphs as usize).min(65_535);
        let idx_end = 34usize.saturating_add(table_n.saturating_mul(2));
        if idx_end > bytes.len() {
            return Vec::new();
        }
        // Single linear pass over Pascal string pool `[len, utf8...]`
        let mut extra: Vec<&'a str> = Vec::new();
        let mut pos = idx_end;
        while pos < bytes.len() && extra.len() < 65_535 {
            let slen = bytes[pos] as usize;
            pos += 1;
            if pos + slen > bytes.len() {
                break;
            }
            let s = core::str::from_utf8(&bytes[pos..pos + slen]).unwrap_or("");
            extra.push(s);
            pos += slen;
        }
        names.reserve(limit);
        let std_names = read_fonts::tables::post::DEFAULT_GLYPH_NAMES;
        for gid in 0..limit {
            let p = 34 + gid * 2;
            let idx = u16::from_be_bytes([bytes[p], bytes[p + 1]]) as usize;
            if idx < std_names.len() {
                names.push((std_names[idx], gid as u32));
            } else if let Some(&s) = extra.get(idx - std_names.len())
                && !s.is_empty()
            {
                names.push((s, gid as u32));
            }
        }
    }
    names.sort_unstable_by_key(|&(n, _)| n);
    names
}

fn is_tricky_base_font_name(base_font: &str) -> bool {
    let stripped = base_font
        .split_once('+')
        .map_or(base_font, |(_, rest)| rest);
    let low = stripped.to_ascii_lowercase();
    const TRICKY_SUBSTRS: &[&str] = &[
        "dfkaishu",
        "dfkai-sb",
        "dfkaisho-sb",
        "mingliu",
        "pmingliu",
        "mingli43",
        "ming(for iso10646)",
        "huatiankaiti",
        "huatiansongti",
        "huatianfangsong",
        "dlclishu",
        "cpop",
    ];
    TRICKY_SUBSTRS.iter().any(|pat| low.contains(pat))
}

fn build_tricky_hint_instance(
    font_ref: &FontRef<'_>,
    upem: f32,
    is_fallback: bool,
    base_font: &str,
) -> (Option<Arc<HintingInstance>>, f32) {
    if is_fallback {
        return (None, upem);
    }
    let outlines = font_ref.outline_glyphs();
    let requires_interp = outlines.require_interpreter()
        || (font_ref.glyf().is_ok()
            && font_ref.fpgm().is_ok()
            && is_tricky_base_font_name(base_font));
    if !requires_interp {
        return (None, upem);
    }
    let hint_scale = upem.clamp(64.0, 256.0);
    let opts = HintingOptions {
        engine: Engine::Interpreter,
        target: Target::Mono,
    };
    let inst = HintingInstance::new(
        &outlines,
        Size::new(hint_scale),
        LocationRef::default(),
        opts,
    )
    .ok()
    .map(Arc::new);
    (inst, hint_scale)
}

fn build_native_type1_cmap(
    tbl: &Type1CharStringTable,
    spec: &FontLoadSpec<'_>,
) -> (CMapLut, Arc<[Option<String>]>) {
    let mut names: Vec<Option<String>> = vec![Some(".notdef".to_string())];
    let mut name_to_gid: HashMap<String, u32> = HashMap::new();
    name_to_gid.insert(".notdef".to_string(), 0);
    let mut uni_to_gid: HashMap<char, u32> = HashMap::new();
    let mut all_names: Vec<&str> = tbl.glyph_names().collect();
    all_names.sort_unstable();
    for gname in all_names {
        if gname == ".notdef" {
            continue;
        }
        let gid = names.len() as u32;
        names.push(Some(gname.to_string()));
        name_to_gid.insert(gname.to_string(), gid);
        if let Some(ch) = glyph_name_to_char(gname) {
            uni_to_gid.entry(ch).or_insert(gid);
        }
    }
    let builtin = tbl.builtin_encoding();
    let to_uni = spec
        .to_unicode
        .map(parse_to_unicode_cmap)
        .unwrap_or_default();
    let mut table = [0u32; 256];
    for code in 0..=255u8 {
        if let Some((_, raw_gname)) = spec.differences.iter().find(|(c, _)| *c == code) {
            let gname = raw_gname.strip_prefix('/').unwrap_or(raw_gname);
            if gname == ".notdef" {
                table[code as usize] = 0;
                continue;
            }
            if let Some(&gid) = name_to_gid.get(gname) {
                table[code as usize] = gid;
                continue;
            }
            if let Some(ch) = glyph_name_to_char(gname)
                && let Some(&gid) = uni_to_gid.get(&ch)
            {
                table[code as usize] = gid;
                continue;
            }
        }
        if matches!(
            spec.encoding,
            SimpleEncodingKind::BuiltIn
                | SimpleEncodingKind::Symbol
                | SimpleEncodingKind::ZapfDingbats
        ) {
            if let Some(ref bname) = builtin[code as usize]
                && let Some(&gid) = name_to_gid.get(bname.as_str())
            {
                table[code as usize] = gid;
            }
            continue;
        }
        if let Some(name) = encoding_code_to_name(spec.encoding, code)
            && let Some(&gid) = name_to_gid.get(name)
        {
            table[code as usize] = gid;
            continue;
        }
        if let Some(ch) = encoding_code_to_unicode(spec.encoding, code)
            && let Some(&gid) = uni_to_gid.get(&ch)
        {
            table[code as usize] = gid;
            continue;
        }
        if let Some(&(_, ch)) = to_uni.iter().find(|&&(c, _)| c == code as u16)
            && let Some(&gid) = uni_to_gid.get(&ch)
        {
            table[code as usize] = gid;
            continue;
        }
        if let Some(ref bname) = builtin[code as usize]
            && let Some(&gid) = name_to_gid.get(bname.as_str())
        {
            table[code as usize] = gid;
        }
    }
    (CMapLut::simple(table), names.into())
}

fn build_sfnt_cmap<'a>(
    font_ref: &FontRef<'a>,
    cjk_fallback: Option<&[u8]>,
    is_fallback: bool,
    spec: &FontLoadSpec<'_>,
) -> CMapLut {
    if spec.is_cid {
        // Non-embedded CID font using fallback TTF:
        // map CIDs via `/ToUnicode` or predefined Adobe CID-to-Unicode -> primary / CJK fallback cmap.
        if is_fallback {
            let charmap = font_ref.charmap();
            let cjk_font = cjk_fallback.and_then(|b| FontRef::from_index(b, 0).ok());
            let cjk_charmap = cjk_font.as_ref().map(|f| f.charmap());
            let prefer_cjk_wide = spec.cjk_ordering != CjkFallbackOrdering::None;
            let map_unicode = |ch: char| -> Option<u32> {
                if prefer_cjk_wide
                    && (ch as u32) >= 0x2000
                    && let Some(ref cm) = cjk_charmap
                    && let Some(g) = cm.map(ch)
                    && g.to_u32() != 0
                {
                    return Some(0x8000_0000 | g.to_u32());
                }
                if let Some(g) = charmap.map(ch)
                    && g.to_u32() != 0
                {
                    return Some(g.to_u32());
                }
                if let Some(ref cm) = cjk_charmap
                    && let Some(g) = cm.map(ch)
                    && g.to_u32() != 0
                {
                    return Some(0x8000_0000 | g.to_u32());
                }
                None
            };
            if spec.cid_is_unicode {
                // Predefined Adobe CJK CMap already decoded character codes to BMP Unicode (`u16`)!
                let pairs: Vec<(u16, u32)> = charmap
                    .mappings()
                    .filter_map(|(cp, gid)| {
                        let g = gid.to_u32();
                        if cp <= 0xFFFF && g != 0 {
                            Some((cp as u16, g))
                        } else {
                            None
                        }
                    })
                    .collect();
                if !pairs.is_empty() {
                    return CMapLut::cid_from_pairs(&pairs);
                }
            }
            if spec.to_unicode.is_some() || spec.cid_to_unicode.is_some() {
                let mut pairs: Vec<(u16, u32)> = Vec::new();
                if let Some(c2u) = spec.cid_to_unicode {
                    pairs.reserve(c2u.len());
                    for &(cid, ch) in c2u {
                        if let Some(gid) = map_unicode(ch) {
                            pairs.push((cid, gid));
                        }
                    }
                }
                if let Some(tu_bytes) = spec.to_unicode {
                    let to_uni = parse_to_unicode_cmap(tu_bytes);
                    for (cid, ch) in to_uni {
                        if let Some(gid) = map_unicode(ch) {
                            pairs.push((cid, gid));
                        }
                    }
                }
                if !pairs.is_empty() {
                    return CMapLut::cid_from_pairs(&pairs);
                }
            }
            // Without `/ToUnicode` or a predefined CJK ordering, fall through to `/CIDToGIDMap`
            // (or default `/Identity` CID -> GID mapping per ISO 32000-1 §9.7.4.2).
        }
        if let Some(map_bytes) = spec.cid_to_gid_map {
            return CMapLut::cid_from_gid_map(map_bytes);
        }
        // OpenType-CFF (`OTTO` with `CFF ` table) CID-keyed fonts map CID -> GID via CFF charset!
        if let Ok(cff_tbl) = font_ref.cff()
            && let Ok(cff) = CffFontRef::new_cff(cff_tbl.offset_data().as_bytes(), 0, None)
            && cff.is_cid()
            && let Some(cs) = cff.charset()
        {
            let pairs: Vec<(u16, u32)> = cs
                .iter()
                .map(|(gid, cid)| (cid.to_u16(), gid.to_u32()))
                .collect();
            if !pairs.is_empty() {
                return CMapLut::cid_from_pairs(&pairs);
            }
        }
        return CMapLut::cid_identity();
    }

    let charmap = font_ref.charmap();
    let num_glyphs = font_ref.maxp().map(|m| m.num_glyphs() as u32).unwrap_or(0);
    let to_uni = spec
        .to_unicode
        .map(parse_to_unicode_cmap)
        .unwrap_or_default();
    // ISO 32000-1 §9.6.6.4: Symbolic TrueType font (`Flags & 4 != 0`) with no `/Encoding`
    // MUST map character codes directly through `(3, 0)` Symbol PUA or `(1, 0)` Mac Roman cmap,
    // NEVER via `/ToUnicode` (which is strictly for text extraction)!
    let is_symbolic_builtin = (spec.flags & 4) != 0
        && matches!(spec.encoding, SimpleEncodingKind::BuiltIn)
        && spec.differences.is_empty();

    // Check cmap subtables to distinguish genuine Unicode TrueType fonts from embedded
    // MS-Symbol-only `(3, 0)` subset fonts (which often also include a raw-code `(1, 0)` subtable
    // and `/Encoding /Differences` without `post` names).
    let cmap_tbl = font_ref.cmap().ok();
    let mut has_unicode_cmap = false;
    let mut has_ms_symbol_cmap = false;
    if let Some(ref ct) = cmap_tbl {
        for rec in ct.encoding_records() {
            let pid = rec.platform_id();
            let eid = rec.encoding_id();
            if pid == read_fonts::tables::cmap::PlatformId::Unicode
                || (pid == read_fonts::tables::cmap::PlatformId::Windows && (eid == 1 || eid == 10))
            {
                has_unicode_cmap = true;
            } else if pid == read_fonts::tables::cmap::PlatformId::Windows && eid == 0 {
                has_ms_symbol_cmap = true;
            }
        }
    }
    let prefer_ms_symbol_direct = !is_fallback && has_ms_symbol_cmap && !has_unicode_cmap;

    // Lazily parse O(N) `post` v2.0 names ONLY when needed (either `/Differences` is non-empty
    // or the font has no usable Unicode cmap — skips `post` completely for standard fallback TTFs!).
    let mut post_names: Option<Vec<(&'a str, u32)>> =
        if !spec.differences.is_empty() || !has_unicode_cmap {
            Some(extract_sfnt_post_names(font_ref, num_glyphs))
        } else {
            None
        };
    let mut post_uni_to_gid: Option<Vec<(char, u32)>> = None;
    let find_post_name = |post_names: &mut Option<Vec<(&'a str, u32)>>,
                          target: &str|
     -> Option<u32> {
        let slice = post_names.get_or_insert_with(|| extract_sfnt_post_names(font_ref, num_glyphs));
        slice
            .binary_search_by_key(&target, |&(n, _)| n)
            .ok()
            .map(|idx| slice[idx].1)
    };
    let find_post_char = |post_names: &mut Option<Vec<(&'a str, u32)>>,
                          post_uni: &mut Option<Vec<(char, u32)>>,
                          ch: char|
     -> Option<u32> {
        let uni = post_uni.get_or_insert_with(|| {
            let slice =
                post_names.get_or_insert_with(|| extract_sfnt_post_names(font_ref, num_glyphs));
            let mut m: Vec<(char, u32)> = Vec::with_capacity(slice.len().min(4096));
            for &(name, gid) in slice.iter() {
                if let Some(c) = glyph_name_to_char(name) {
                    m.push((c, gid));
                }
            }
            m.sort_unstable_by_key(|&(c, _)| c);
            m
        });
        uni.binary_search_by_key(&ch, |&(c, _)| c)
            .ok()
            .map(|idx| uni[idx].1)
    };

    let lookup_mac_roman = |code: u8| -> Option<u32> {
        let ct = cmap_tbl.as_ref()?;
        for rec in ct.encoding_records() {
            if rec.platform_id() == read_fonts::tables::cmap::PlatformId::Macintosh
                && rec.encoding_id() == 0
                && let Ok(sub) = rec.subtable(ct.offset_data())
                && let Some(gid) = sub.map_codepoint(code as u32)
            {
                return Some(gid.to_u32());
            }
        }
        None
    };

    let mut table = [0u32; 256];
    for code in 0..=255u8 {
        if is_symbolic_builtin || prefer_ms_symbol_direct {
            // If `post` v2.0 has an explicit `/Differences` glyph name, honor it first
            if !is_symbolic_builtin
                && let Some((_, raw_gname)) = spec.differences.iter().find(|(c, _)| *c == code)
            {
                let gname = raw_gname.strip_prefix('/').unwrap_or(raw_gname);
                if let Some(gid) = find_post_name(&mut post_names, gname) {
                    table[code as usize] = gid;
                    continue;
                }
            }
            // 1. Microsoft Symbol (3, 0) PUA `0xF000 + code`
            if let Some(gid) = charmap.map(0xF000u32 + code as u32)
                && gid.to_u32() != 0
            {
                table[code as usize] = gid.to_u32();
                continue;
            }
            // 2. Macintosh (1, 0) single-byte direct cmap
            if let Some(gid) = lookup_mac_roman(code)
                && gid != 0
            {
                table[code as usize] = gid;
                continue;
            }
            // 3. Direct codepoint in cmap
            if let Some(gid) = charmap.map(code as u32)
                && gid.to_u32() != 0
            {
                table[code as usize] = gid.to_u32();
                continue;
            }
            if is_symbolic_builtin && (code as u32) < num_glyphs {
                table[code as usize] = code as u32;
            }
            continue;
        }

        // 1. Check /Encoding /Differences override by glyph name -> post table OR AGL -> cmap/MacRoman OR `/gNNN`
        if let Some((_, raw_gname)) = spec.differences.iter().find(|(c, _)| *c == code) {
            let gname = raw_gname.strip_prefix('/').unwrap_or(raw_gname);
            if gname == ".notdef" {
                table[code as usize] = 0;
                continue;
            }
            if let Some(gid) = find_post_name(&mut post_names, gname) {
                table[code as usize] = gid;
                continue;
            }
            if let Some(ch) = glyph_name_to_char(gname) {
                if let Some(gid) = charmap.map(ch) {
                    table[code as usize] = gid.to_u32();
                    continue;
                }
                if let Some(mac_b) = unicode_to_mac_roman(ch)
                    && let Some(gid) = lookup_mac_roman(mac_b)
                    && gid != 0
                {
                    table[code as usize] = gid;
                    continue;
                }
            }
            if let Some(gid) = parse_direct_gid_name(gname, num_glyphs) {
                table[code as usize] = gid;
                continue;
            }
        }

        // 2. Check standard encoding -> Unicode -> cmap (or Macintosh (1, 0) or `post` table for
        // TrueType fonts without a `cmap` table).
        if let Some(ch) = encoding_code_to_unicode(spec.encoding, code) {
            if let Some(gid) = charmap.map(ch) {
                table[code as usize] = gid.to_u32();
                continue;
            }
            if let Some(mac_b) = unicode_to_mac_roman(ch)
                && let Some(gid) = lookup_mac_roman(mac_b)
                && gid != 0
            {
                table[code as usize] = gid;
                continue;
            }
            if let Some(name) = encoding_code_to_name(spec.encoding, code)
                && let Some(gid) = find_post_name(&mut post_names, name)
            {
                table[code as usize] = gid;
                continue;
            }
            if let Some(gid) = find_post_char(&mut post_names, &mut post_uni_to_gid, ch) {
                table[code as usize] = gid;
                continue;
            }
            if ch.is_ascii_alphabetic() {
                let s = [ch as u8];
                if let Ok(ascii_str) = core::str::from_utf8(&s)
                    && let Some(gid) = find_post_name(&mut post_names, ascii_str)
                {
                    table[code as usize] = gid;
                    continue;
                }
            }
        }

        // 2b. ISO 32000-1 Annex D Table D.2 Note 1: in WinAnsiEncoding, unused byte codes
        // `0x7F, 0x81, 0x8D, 0x8F, 0x90, 0x9D` render as `bullet` (`U+2022`).
        if matches!(spec.encoding, SimpleEncodingKind::WinAnsi)
            && matches!(code, 0x7F | 0x81 | 0x8D | 0x8F | 0x90 | 0x9D)
        {
            if let Some(gid) = charmap.map('\u{2022}') {
                table[code as usize] = gid.to_u32();
                continue;
            }
            if let Some(gid) = find_post_name(&mut post_names, "bullet") {
                table[code as usize] = gid;
                continue;
            }
        }

        // 3. Symbolic TrueType PUA (0xF000 + code) or Mac (1, 0) fallback before ToUnicode
        if let Some(gid) = charmap.map(0xF000u32 + code as u32)
            && gid.to_u32() != 0
        {
            table[code as usize] = gid.to_u32();
            continue;
        }
        if matches!(
            spec.encoding,
            SimpleEncodingKind::BuiltIn
                | SimpleEncodingKind::MacRoman
                | SimpleEncodingKind::Symbol
                | SimpleEncodingKind::ZapfDingbats
        ) && let Some(gid) = lookup_mac_roman(code)
            && gid != 0
        {
            table[code as usize] = gid;
            continue;
        }

        // 4. Check /ToUnicode -> cmap
        if let Some(&(_, ch)) = to_uni.iter().find(|&&(c, _)| c == code as u16)
            && let Some(gid) = charmap.map(ch)
        {
            table[code as usize] = gid.to_u32();
            continue;
        }

        // 5. Direct codepoint or raw GID fallback strictly for embedded TrueType fonts that
        // lack an explicit PDF encoding or Unicode `cmap` (ISO 32000-1 §9.6.6.4). When a font
        // uses a known PDF encoding (`WinAnsi`, `MacRoman`, `Standard`, `Symbol`, `ZapfDingbats`)
        // or is a system fallback font with a Unicode `cmap`, unmapped codes (such as `0x00..0x1F`
        // control bytes) MUST stay `.notdef` (`GID 0`) rather than aliasing random GIDs!
        let explicit_pdf_encoding = !matches!(spec.encoding, SimpleEncodingKind::BuiltIn);
        if !is_fallback && !(explicit_pdf_encoding && has_unicode_cmap) {
            if let Some(gid) = charmap.map(code as u32) {
                table[code as usize] = gid.to_u32();
            } else if !has_unicode_cmap && (code as u32) < num_glyphs {
                table[code as usize] = code as u32;
            }
        }
    }
    CMapLut::simple(table)
}

/// Reverse-map Unicode scalar to Macintosh Roman byte (`0x20..=0xFF`) for embedded TrueType
/// fonts that only contain a `(1, 0)` Mac Roman cmap subtable.
fn unicode_to_mac_roman(ch: char) -> Option<u8> {
    let cp = ch as u32;
    if (0x20..=0x7E).contains(&cp) {
        return Some(cp as u8);
    }
    (0x80u8..=0xFF).find(|&b| encoding_code_to_unicode(SimpleEncodingKind::MacRoman, b) == Some(ch))
}

fn build_cff_cmap(cff: &CffFontRef<'_>, spec: &FontLoadSpec<'_>) -> CMapLut {
    if spec.is_cid || cff.is_cid() {
        if let Some(map_bytes) = spec.cid_to_gid_map {
            return CMapLut::cid_from_gid_map(map_bytes);
        }
        // CRITICAL: In CID-keyed CFF (`CIDFontType0C`, e.g. Acrobat/InDesign subsets),
        // `cff.charset()` maps each `gid` in the subset to its actual `CID` — NOT `gid == cid`!
        if cff.is_cid()
            && let Some(cs) = cff.charset()
        {
            let pairs: Vec<(u16, u32)> = cs
                .iter()
                .map(|(gid, cid)| (cid.to_u16(), gid.to_u32()))
                .collect();
            if !pairs.is_empty() {
                return CMapLut::cid_from_pairs(&pairs);
            }
        }
        return CMapLut::cid_identity();
    }

    let charset = cff.charset();
    let enc = cff.encoding();
    let mut table = [0u32; 256];

    // Pre-build sorted `name -> gid` and `char -> gid` tables from the CFF charset in O(G log G)
    // (eliminates `read_fonts::ps::agl::char_to_name`'s 4,281-entry linear scan × 256 codes = 4.0ms/font!).
    let mut name_to_gid: Vec<(&[u8], u32)> = Vec::new();
    let mut uni_to_gid: Vec<(char, u32)> = Vec::new();
    if let Some(ref cs) = charset {
        for (gid, sid) in cs.iter() {
            if let Some(name) = cff.string(sid) {
                let g = gid.to_u32();
                name_to_gid.push((name, g));
                if let Ok(s) = core::str::from_utf8(name)
                    && let Some(ch) = glyph_name_to_char(s)
                {
                    uni_to_gid.push((ch, g));
                }
            }
        }
        name_to_gid.sort_unstable_by_key(|&(n, _)| n);
        uni_to_gid.sort_unstable_by_key(|&(c, _)| c);
    }
    let find_cff_name = |target: &[u8]| -> Option<u32> {
        name_to_gid
            .binary_search_by_key(&target, |&(n, _)| n)
            .ok()
            .map(|idx| name_to_gid[idx].1)
    };
    let find_cff_char = |ch: char| -> Option<u32> {
        uni_to_gid
            .binary_search_by_key(&ch, |&(c, _)| c)
            .ok()
            .map(|idx| uni_to_gid[idx].1)
    };

    for code in 0..=255u8 {
        // 1. /Differences override (strip erroneous leading `/` from `/#2Fgrave`-style names)
        if let Some((_, raw_gname)) = spec.differences.iter().find(|(c, _)| *c == code) {
            let gname = raw_gname.strip_prefix('/').unwrap_or(raw_gname);
            if gname == ".notdef" {
                table[code as usize] = 0;
                continue;
            }
            if let Some(gid) = find_cff_name(gname.as_bytes()) {
                table[code as usize] = gid;
                continue;
            }
        }
        // 2. ISO 32000-1 §9.6.6.2: When the PDF font omits `/Encoding` (`BuiltIn`), honor the
        //    CFF font program's own built-in encoding before falling back to StandardEncoding
        //    (needed for custom-encoded Type1C subsets with ISOAdobe charset).
        if spec.encoding == SimpleEncodingKind::BuiltIn
            && let Some(ref e) = enc
            && let Some(gid) = e.map(code)
            && gid.to_u32() != 0
        {
            table[code as usize] = gid.to_u32();
            continue;
        }
        // 3. Explicit Standard/WinAnsi/MacRoman name & Unicode lookup (O(log G) binary search!)
        if let Some(name) = encoding_code_to_name(spec.encoding, code)
            && let Some(gid) = find_cff_name(name.as_bytes())
        {
            table[code as usize] = gid;
            continue;
        }
        if let Some(ch) = encoding_code_to_unicode(spec.encoding, code)
            && let Some(gid) = find_cff_char(ch)
        {
            table[code as usize] = gid;
            continue;
        }
        // 4. Fallback to CFF built-in encoding
        if let Some(ref e) = enc
            && let Some(gid) = e.map(code)
        {
            table[code as usize] = gid.to_u32();
        }
    }
    CMapLut::simple(table)
}

fn build_type1_cmap(t1: &Type1Font, is_fallback: bool, spec: &FontLoadSpec<'_>) -> CMapLut {
    if spec.is_cid {
        if is_fallback && let Some(tu_bytes) = spec.to_unicode {
            let uni_map = t1.unicode_charmap();
            let to_uni = parse_to_unicode_cmap(tu_bytes);
            let pairs: Vec<(u16, u32)> = to_uni
                .into_iter()
                .filter_map(|(cid, ch)| {
                    let gid = uni_map.map(ch)?.to_u32();
                    (gid != 0).then_some((cid, gid))
                })
                .collect();
            if !pairs.is_empty() {
                return CMapLut::cid_from_pairs(&pairs);
            }
        }
        if let Some(map_bytes) = spec.cid_to_gid_map {
            return CMapLut::cid_from_gid_map(map_bytes);
        }
        return CMapLut::cid_identity();
    }

    let mut name_to_gid: Vec<(&str, u32)> = t1
        .glyph_names()
        .map(|(gid, name)| (name, gid.to_u32()))
        .collect();
    name_to_gid.sort_unstable_by_key(|&(n, _)| n);

    let find_name = |target: &str| -> Option<u32> {
        name_to_gid
            .binary_search_by_key(&target, |&(n, _)| n)
            .ok()
            .map(|idx| name_to_gid[idx].1)
    };

    let enc = t1.encoding();
    let uni_map = t1.unicode_charmap();
    let to_uni = spec
        .to_unicode
        .map(parse_to_unicode_cmap)
        .unwrap_or_default();
    let mut table = [0u32; 256];

    for code in 0..=255u8 {
        // 1. /Differences override (strip erroneous leading `/` from `/#2Fgrave` names!)
        if let Some((_, raw_gname)) = spec.differences.iter().find(|(c, _)| *c == code) {
            let gname = raw_gname.strip_prefix('/').unwrap_or(raw_gname);
            if gname == ".notdef" {
                table[code as usize] = 0;
                continue;
            }
            if let Some(gid) = find_name(gname) {
                table[code as usize] = gid;
                continue;
            }
            if let Some(ch) = glyph_name_to_char(gname)
                && let Some(gid) = uni_map.map(ch)
            {
                table[code as usize] = gid.to_u32();
                continue;
            }
        }

        // 2. ISO 32000-1 §9.6.6.2: When a Type 1 font omits `/Encoding` (`BuiltIn`), or uses
        // `Symbol` / `ZapfDingbats`, the font's own native Type 1 Encoding is authoritative —
        // unencoded codes must remain `.notdef` (0), not fall back to WinAnsi or `/ToUnicode`.
        if matches!(
            spec.encoding,
            SimpleEncodingKind::BuiltIn
                | SimpleEncodingKind::Symbol
                | SimpleEncodingKind::ZapfDingbats
        ) && let Some(ref e) = enc
        {
            if let Some(gid) = e.map(code) {
                table[code as usize] = gid.to_u32();
            }
            continue;
        }

        // 3. Explicit PDF encoding -> Unicode -> Type 1 unicode_charmap / ASCII name
        if let Some(ch) = encoding_code_to_unicode(spec.encoding, code) {
            if let Some(gid) = uni_map.map(ch)
                && gid.to_u32() != 0
            {
                table[code as usize] = gid.to_u32();
                continue;
            }
            if let Some(name) = encoding_code_to_name(spec.encoding, code)
                && let Some(gid) = find_name(name)
            {
                table[code as usize] = gid;
                continue;
            }
        }

        // 4. /ToUnicode fallback
        if let Some(&(_, ch)) = to_uni.iter().find(|&&(c, _)| c == code as u16)
            && let Some(gid) = uni_map.map(ch)
        {
            table[code as usize] = gid.to_u32();
            continue;
        }

        // 5. Font's built-in encoding fallback
        if let Some(ref e) = enc
            && let Some(gid) = e.map(code)
        {
            table[code as usize] = gid.to_u32();
        }
    }
    CMapLut::simple(table)
}
