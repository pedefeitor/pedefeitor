//! Zero-IR `TransducedPage` output slabs (`PageAlignedSlab<PrimitiveInstance>`,
//! `PageAlignedSlab<TransformEntry>`, `PaintShadingRecord`, and `TransducedImage`).
//!
//! Consumed zero-copy by `pedefeitor-metal` (`Apple7` TBDR) and `pedefeitor-wgpu` (Hybrid
//! Instanced WGSL) with ZERO intermediate IR and ZERO CPU Bézier flattening.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock, RwLock};

use pedefeitor_codec::{FilterKind, FilterSpec, PredictorConfig, decode_filter_chain};
use pedefeitor_core::{
    Affine2D, Atom, PageAlignedSlab, PaintShadingRecord, PdfBlendMode, PdfError, PrimKind,
    PrimitiveInstance, RectF32, Result, ScissorRect, ShadingColorEntry, TransformEntry,
    ViewportUniforms, prim_flags,
};
use pedefeitor_parse::{PredictorParams, StreamDecompressor};
use xxhash_rust::xxh3::xxh3_64;

/// Full Stage 2 `pedefeitor-codec` implementation of Stage 1's `StreamDecompressor` trait.
#[derive(Debug, Copy, Clone, Default)]
pub struct CodecStreamDecompressor;

impl StreamDecompressor for CodecStreamDecompressor {
    fn decode_stream(
        &self,
        filters: &[Atom],
        parms: &PredictorParams,
        raw: &[u8],
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut specs = Vec::with_capacity(filters.len());
        for &a in filters {
            let Some(kind) = FilterKind::from_atom(a) else {
                return Err(PdfError::Codec {
                    filter: "unknown",
                    msg: "unsupported stream filter".to_string(),
                });
            };
            let mut s = FilterSpec::simple(kind);
            s.predictor = PredictorConfig {
                predictor: parms.predictor.max(1),
                colors: parms.colors.max(1),
                bits_per_component: parms.bits_per_component.max(1),
                columns: parms.columns.max(1),
            };
            specs.push(s);
        }
        decode_filter_chain(raw, &specs, None, max_bytes)
    }
}

/// GPU-ready `16 KiB`-aligned image payload attached to a `TransducedPage`.
///
/// Backed by `Arc<PageAlignedSlab<u8>>` with a **lazy** `xxh3_64` `content_hash` so CPU-only
/// rendering pays **0 ns** hashing multi-megabyte image buffers while GPU bindless texture
/// caches still deduplicate shared document `/Image` XObjects in O(1)!
#[derive(Debug, Clone)]
pub enum TransducedImage {
    /// Premultiplied `RGBA8` image (`width * height * 4` bytes) in `16 KiB`-aligned slab memory.
    Rgba8 {
        width: u32,
        height: u32,
        content_hash: Arc<OnceLock<u64>>,
        data: Arc<PageAlignedSlab<u8>>,
        /// Optional `16×16`-tile non-transparent bitset (1 bit per tile) computed for cached Form
        /// XObject bitmaps, letting CPU tile binning skip empty transparent tiles.
        nonempty_tiles: Option<Arc<Vec<u64>>>,
    },
    /// Straight (unpremultiplied) 16-bit `RGBA16` image (`width * height * 4` `u16`s, `0..=65535`)
    /// used for multi-level cached recursive transparency-blend Form DAGs so intermediate levels
    /// avoid 8-bit premul quantization and `1/alpha` amplification.
    Rgba16Straight {
        width: u32,
        height: u32,
        content_hash: Arc<OnceLock<u64>>,
        data: Arc<PageAlignedSlab<u16>>,
    },
    /// Packed 1-bpp (`R8Uint`) bi-level bitplane (`height * row_stride_bytes` bytes) unpacked and
    /// box-filtered directly in fragment shader registers when `prim_flags::ONE_BPP_BITPLANE` is set.
    Bilevel1Bpp {
        width: u32,
        height: u32,
        row_stride_bytes: u32,
        black_is_1: bool,
        content_hash: Arc<OnceLock<u64>>,
        data: Arc<PageAlignedSlab<u8>>,
    },
}

impl TransducedImage {
    /// Construct a shared `RGBA8` image slab with a lazy `xxh3_64` content hash.
    pub fn rgba8(width: u32, height: u32, data: PageAlignedSlab<u8>) -> Self {
        Self::Rgba8 {
            width,
            height,
            content_hash: Arc::new(OnceLock::new()),
            data: Arc::new(data),
            nonempty_tiles: None,
        }
    }

    /// Construct a shared `RGBA8` image slab with a `16×16`-tile non-zero alpha bitset so tile
    /// binning skips empty transparent tiles of cached Form XObject bitmaps in O(1).
    pub fn rgba8_with_tile_mask(width: u32, height: u32, data: PageAlignedSlab<u8>) -> Self {
        let w = width as usize;
        let h = height as usize;
        let tx_n = w.div_ceil(16);
        let ty_n = h.div_ceil(16);
        let total_tiles = tx_n * ty_n;
        let sl = data.as_slice();
        let mut bits = vec![0u64; total_tiles.div_ceil(64)];
        if w > 0 && h > 0 && sl.len() >= w * h * 4 {
            let mut empty_count = 0usize;
            for ty in 0..ty_n {
                let y0 = ty * 16;
                let y1 = (y0 + 16).min(h);
                for tx in 0..tx_n {
                    let x0 = tx * 16;
                    let x1 = (x0 + 16).min(w);
                    let mut any_nz = false;
                    'scan: for y in y0..y1 {
                        let row = &sl[(y * w + x0) * 4..(y * w + x1) * 4];
                        for px in row.as_chunks::<4>().0 {
                            if px[3] != 0 {
                                any_nz = true;
                                break 'scan;
                            }
                        }
                    }
                    if any_nz {
                        let tid = ty * tx_n + tx;
                        bits[tid >> 6] |= 1u64 << (tid & 63);
                    } else {
                        empty_count += 1;
                    }
                }
            }
            // Only attach the bitmask when at least 15% of tiles are transparent
            let mask = if empty_count * 7 >= total_tiles {
                Some(Arc::new(bits))
            } else {
                None
            };
            return Self::Rgba8 {
                width,
                height,
                content_hash: Arc::new(OnceLock::new()),
                data: Arc::new(data),
                nonempty_tiles: mask,
            };
        }
        Self::rgba8(width, height, data)
    }

    /// Construct a shared straight 16-bit `RGBA16` image slab with a lazy `xxh3_64` hash.
    pub fn rgba16_straight(width: u32, height: u32, data: PageAlignedSlab<u16>) -> Self {
        Self::Rgba16Straight {
            width,
            height,
            content_hash: Arc::new(OnceLock::new()),
            data: Arc::new(data),
        }
    }

    /// Construct a shared 1-bpp (`R8Uint`) bi-level bitplane slab with a lazy `xxh3_64` hash.
    pub fn bilevel_1bpp(
        width: u32,
        height: u32,
        row_stride_bytes: u32,
        black_is_1: bool,
        data: PageAlignedSlab<u8>,
    ) -> Self {
        Self::Bilevel1Bpp {
            width,
            height,
            row_stride_bytes,
            black_is_1,
            content_hash: Arc::new(OnceLock::new()),
            data: Arc::new(data),
        }
    }

    #[inline]
    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Rgba8 { width, height, .. }
            | Self::Rgba16Straight { width, height, .. }
            | Self::Bilevel1Bpp { width, height, .. } => (*width, *height),
        }
    }

    #[inline]
    pub fn content_hash(&self) -> u64 {
        match self {
            Self::Rgba8 {
                content_hash, data, ..
            }
            | Self::Bilevel1Bpp {
                content_hash, data, ..
            } => *content_hash.get_or_init(|| xxh3_64(data.as_slice())),
            Self::Rgba16Straight {
                content_hash, data, ..
            } => *content_hash.get_or_init(|| xxh3_64(bytemuck::cast_slice(data.as_slice()))),
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Rgba8 { data, .. } | Self::Bilevel1Bpp { data, .. } => data.len(),
            Self::Rgba16Straight { data, .. } => data.len() * 2,
        }
    }

    #[inline]
    pub fn is_one_bpp(&self) -> bool {
        matches!(self, Self::Bilevel1Bpp { .. })
    }
}

type MediaCacheMap = HashMap<(u32, u32, u32, u64), (TransducedImage, bool, bool)>;
type FormBitmapKey = (u32, u16, u16, u64);
type DocTilingCacheKey = (u32, [u8; 3], [i64; 6], u32);

/// Compiled uncolored (`d1`) Type 3 `/CharProc` glyph outline cached in object space so repeat
/// Type 3 characters skip `Bump` allocation, stream inflation, and `BandCurveAtlas` recompilation
/// and hit `GlyphMaskCache` automatically.
#[derive(Debug, Clone)]
pub struct Type3CachedGlyph {
    pub contour_hash: u64,
    pub verbs: Arc<[u8]>,
    pub coords: Arc<[f32]>,
    pub even_odd: bool,
}

/// Thread-safe per-document decoded asset cache keyed by `ObjId`:
/// - Decoded `/Image` XObjects `(ObjId, req_w_bucket, req_h_bucket)` (zero pixel copies via `Arc`)
/// - Mip-cached `/Form` XObject DAG bitmaps `(ObjId, tex_w, tex_h, state_sig)`
/// - Sub-pixel Type 1 Tiling Pattern area-weighted average colors `(ObjId, rgb_sig)`
/// - Compiled Type 1 Tiling Pattern cells `(ObjId, rgb, ctm_q)` (shared across pages)
/// - Compiled uncolored (`d1`) Type 3 `/CharProc` glyph outlines (shared across pages)
#[derive(Debug, Default)]
pub struct DocumentMediaCache {
    inner: RwLock<MediaCacheMap>,
    form_visits: RwLock<HashMap<u32, u32>>,
    form_bitmaps: RwLock<HashMap<FormBitmapKey, TransducedImage>>,
    form_bitmaps_bytes: RwLock<usize>,
    form_bitmap_stats: RwLock<HashMap<u32, (u32, u32)>>,
    form_normal_only: RwLock<HashMap<u32, bool>>,
    form_has_hairline: RwLock<std::collections::HashSet<u32>>,
    pattern_avg_colors: RwLock<HashMap<(u32, u64), [u8; 4]>>,
    tiling_patterns: RwLock<HashMap<DocTilingCacheKey, TilingPatternData>>,
    predecoded_images: RwLock<HashMap<u32, (u32, u32, TransducedImage, bool)>>,
    type3_glyphs: RwLock<HashMap<u32, Option<Type3CachedGlyph>>>,
    icc_profiles: RwLock<HashMap<u32, crate::color::ColorSpace>>,
    font_streams: RwLock<HashMap<u32, Arc<Vec<u8>>>>,
    failed_font_streams: RwLock<std::collections::HashSet<u32>>,
    font_stream_bytes: RwLock<usize>,
    dash_arrays: RwLock<HashMap<u32, smallvec::SmallVec<[f32; 8]>>>,
}

impl DocumentMediaCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn get(
        &self,
        obj_id: u32,
        req_w_bucket: u32,
        req_h_bucket: u32,
        default_cs_sig: u64,
    ) -> Option<(TransducedImage, bool, bool)> {
        self.inner
            .read()
            .unwrap()
            .get(&(obj_id, req_w_bucket, req_h_bucket, default_cs_sig))
            .cloned()
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn insert(
        &self,
        obj_id: u32,
        req_w_bucket: u32,
        req_h_bucket: u32,
        default_cs_sig: u64,
        img: TransducedImage,
        is_one_bpp: bool,
        has_own_smask: bool,
    ) {
        self.inner.write().unwrap().insert(
            (obj_id, req_w_bucket, req_h_bucket, default_cs_sig),
            (img, is_one_bpp, has_own_smask),
        );
    }

    #[inline]
    pub fn form_has_hairline(&self, form_id: u32) -> bool {
        self.form_has_hairline.read().unwrap().contains(&form_id)
    }

    #[inline]
    pub fn mark_form_has_hairline(&self, form_id: u32) {
        self.form_has_hairline.write().unwrap().insert(form_id);
    }

    #[inline]
    pub fn record_form_visit(&self, form_id: u32) -> u32 {
        let mut map = self.form_visits.write().unwrap();
        let c = map.entry(form_id).or_insert(0);
        *c = c.saturating_add(1);
        *c
    }

    #[inline]
    pub fn should_cache_form_bitmap(&self, form_id: u32) -> bool {
        const MAX_NEW_FORM_BITMAP_BYTES: usize = 256 * 1024 * 1024;
        if *self.form_bitmaps_bytes.read().unwrap() >= MAX_NEW_FORM_BITMAP_BYTES {
            return false;
        }
        let map = self.form_bitmap_stats.read().unwrap();
        if let Some(&(hits, misses)) = map.get(&form_id)
            && ((misses >= 8 && hits == 0) || (misses >= 32 && hits < misses.saturating_mul(2)))
        {
            return false;
        }
        true
    }

    #[inline]
    pub fn record_form_bitmap_hit(&self, form_id: u32) {
        let mut map = self.form_bitmap_stats.write().unwrap();
        let entry = map.entry(form_id).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(1);
    }

    #[inline]
    pub fn record_form_bitmap_miss(&self, form_id: u32) {
        let mut map = self.form_bitmap_stats.write().unwrap();
        let entry = map.entry(form_id).or_insert((0, 0));
        entry.1 = entry.1.saturating_add(1);
    }

    #[inline]
    pub fn get_form_bitmap(&self, key: &FormBitmapKey) -> Option<TransducedImage> {
        self.form_bitmaps.read().unwrap().get(key).cloned()
    }

    #[inline]
    pub fn insert_form_bitmap(&self, key: FormBitmapKey, img: TransducedImage) {
        const MAX_FORM_CACHE_BYTES: usize = 768 * 1024 * 1024;
        let bytes = img.byte_len();
        let mut map = self.form_bitmaps.write().unwrap();
        let mut total = self.form_bitmaps_bytes.write().unwrap();
        if map.len() < 512 && (*total + bytes <= MAX_FORM_CACHE_BYTES || map.is_empty()) {
            if let Some(old) = map.insert(key, img) {
                *total = total.saturating_sub(old.byte_len());
            }
            *total = total.saturating_add(bytes);
        }
    }

    #[inline]
    pub fn get_form_normal_only(&self, form_id: u32) -> Option<bool> {
        self.form_normal_only.read().unwrap().get(&form_id).copied()
    }

    #[inline]
    pub fn get_dash_array(&self, obj_id: u32) -> Option<smallvec::SmallVec<[f32; 8]>> {
        self.dash_arrays.read().unwrap().get(&obj_id).cloned()
    }

    #[inline]
    pub fn insert_dash_array(&self, obj_id: u32, dashes: smallvec::SmallVec<[f32; 8]>) {
        let mut map = self.dash_arrays.write().unwrap();
        if map.len() < 4096 {
            map.insert(obj_id, dashes);
        }
    }

    #[inline]
    pub fn insert_form_normal_only(&self, form_id: u32, normal_only: bool) {
        let mut map = self.form_normal_only.write().unwrap();
        if map.len() < 4096 {
            map.insert(form_id, normal_only);
        }
    }

    #[inline]
    pub fn get_pattern_avg_color(&self, pat_id: u32, rgb_sig: u64) -> Option<[u8; 4]> {
        self.pattern_avg_colors
            .read()
            .unwrap()
            .get(&(pat_id, rgb_sig))
            .copied()
    }

    #[inline]
    pub fn insert_pattern_avg_color(&self, pat_id: u32, rgb_sig: u64, rgba: [u8; 4]) {
        let mut map = self.pattern_avg_colors.write().unwrap();
        if map.len() < 4096 {
            map.insert((pat_id, rgb_sig), rgba);
        }
    }

    #[inline]
    pub fn get_tiling_pattern(&self, key: &DocTilingCacheKey) -> Option<TilingPatternData> {
        self.tiling_patterns.read().unwrap().get(key).cloned()
    }

    #[inline]
    pub fn insert_tiling_pattern(&self, key: DocTilingCacheKey, data: TilingPatternData) {
        let mut map = self.tiling_patterns.write().unwrap();
        if map.len() < 256 {
            map.insert(key, data);
        }
    }

    #[inline]
    pub fn get_predecoded_image(&self, obj_id: u32) -> Option<(u32, u32, TransducedImage, bool)> {
        self.predecoded_images.read().unwrap().get(&obj_id).cloned()
    }

    #[inline]
    pub fn insert_predecoded_image(
        &self,
        obj_id: u32,
        coded_w: u32,
        coded_h: u32,
        img: TransducedImage,
        has_own_smask: bool,
    ) {
        let mut map = self.predecoded_images.write().unwrap();
        if map.len() < 512 {
            map.insert(obj_id, (coded_w, coded_h, img, has_own_smask));
        }
    }

    #[inline]
    pub fn get_type3_glyph(&self, proc_obj_id: u32) -> Option<Option<Type3CachedGlyph>> {
        self.type3_glyphs.read().unwrap().get(&proc_obj_id).cloned()
    }

    #[inline]
    pub fn insert_type3_glyph(&self, proc_obj_id: u32, glyph: Option<Type3CachedGlyph>) {
        let mut map = self.type3_glyphs.write().unwrap();
        if map.len() < 8192 {
            map.insert(proc_obj_id, glyph);
        }
    }

    #[inline]
    pub fn get_icc_profile(&self, stream_obj_id: u32) -> Option<crate::color::ColorSpace> {
        self.icc_profiles
            .read()
            .unwrap()
            .get(&stream_obj_id)
            .cloned()
    }

    #[inline]
    pub fn insert_icc_profile(&self, stream_obj_id: u32, cs: crate::color::ColorSpace) {
        let mut map = self.icc_profiles.write().unwrap();
        if map.len() < 256 {
            map.insert(stream_obj_id, cs);
        }
    }

    #[inline]
    pub fn get_font_stream(&self, stream_obj_id: u32) -> Option<Arc<Vec<u8>>> {
        self.font_streams
            .read()
            .unwrap()
            .get(&stream_obj_id)
            .cloned()
    }

    #[inline]
    pub fn insert_font_stream(&self, stream_obj_id: u32, bytes: Arc<Vec<u8>>) {
        let mut map = self.font_streams.write().unwrap();
        if map.len() < 256 {
            map.insert(stream_obj_id, bytes);
        }
    }

    #[inline]
    pub fn is_font_stream_failed(&self, stream_obj_id: u32) -> bool {
        self.failed_font_streams
            .read()
            .unwrap()
            .contains(&stream_obj_id)
    }

    #[inline]
    pub fn mark_font_stream_failed(&self, stream_obj_id: u32) {
        let mut set = self.failed_font_streams.write().unwrap();
        if set.len() < 4096 {
            set.insert(stream_obj_id);
        }
    }

    #[inline]
    pub fn add_font_stream_bytes(&self, added: usize, max_total: usize) -> bool {
        let mut total = self.font_stream_bytes.write().unwrap();
        if *total >= max_total {
            return false;
        }
        *total = total.saturating_add(added);
        *total <= max_total
    }
}

/// Cached `/Form` XObject template storing its emitted `PrimitiveInstance` range so repeat
/// `/FmX Do` invocations instantiate via composed `TransformEntry` offsets without re-parsing!
#[derive(Debug, Clone)]
pub struct FormTemplate {
    pub obj_id: u32,
    /// Instance range inside `TransducedPage::instances` captured on first transduction.
    pub instance_range: Range<u32>,
    /// Forward CTM under which the template was originally recorded (`T_rec`).
    /// On replay under a new CTM `T_new`, each instance's transform is left-composed with `T_new * T_rec^-1`!
    pub recorded_ctm: Affine2D,
}

/// Tight-bbox pre-rendered soft mask (`R8` alpha/luminosity values `[0..=255]`) for
/// `/ExtGState /SMask` (`Alpha` or `Luminosity`, with `/BC` backdrop and `/TR` transfer curve).
#[derive(Debug, Clone)]
pub struct SoftMaskBuffer {
    pub x0: i32,
    pub y0: i32,
    pub width: u32,
    pub height: u32,
    pub alpha: Vec<u8>,
    /// Mask value (`0..=255`) outside `[x0..x0+width, y0..y0+height)` (derived from `/BC` + `/TR`).
    pub default_outside: u8,
}

impl SoftMaskBuffer {
    #[inline]
    pub fn sample_u8(&self, px: i32, py: i32) -> u8 {
        let lx = px - self.x0;
        let ly = py - self.y0;
        if lx >= 0 && ly >= 0 && (lx as u32) < self.width && (ly as u32) < self.height {
            let idx = (ly as usize) * (self.width as usize) + (lx as usize);
            self.alpha.get(idx).copied().unwrap_or(self.default_outside)
        } else {
            self.default_outside
        }
    }

    #[inline]
    pub fn sample(&self, px: i32, py: i32) -> f32 {
        self.sample_u8(px, py) as f32 * (1.0 / 255.0)
    }
}

/// Exact ISO 32000-1 §11.4 transparency group metadata paired with `GroupPush` / `GroupPop`.
#[derive(Debug, Copy, Clone)]
pub struct GroupPushMeta {
    pub isolated: bool,
    pub knockout: bool,
    pub alpha_is_shape: bool,
    pub smask_idx: Option<u16>,
}

/// One exact `f32` device-space line segment or quadratic Bézier curve inside a `ClipShapeF32`.
#[derive(Debug, Copy, Clone)]
pub struct ClipSegF32 {
    pub p0x: f32,
    pub p0y: f32,
    pub p1x: f32,
    pub p1y: f32,
    pub p2x: f32,
    pub p2y: f32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub is_line: bool,
}

/// Exact `f32` device-space clip shape referencing a descending-`max_x` slice of `clip_segs_f32`.
/// Eliminates `f16` quantization on large shapes and skips `BandCurveAtlas` hashing, band
/// building, `f16` unpacking, and `inv_m` transforms per tile.
#[derive(Debug, Copy, Clone)]
pub struct ClipShapeF32 {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub seg_start: u32,
    pub seg_len: u32,
}

/// Device-space path verbs + coords for large paths (`> 65535` curves) and exact union clips.
#[derive(Debug, Clone)]
pub struct DirectPathData {
    /// Verbs: 0=MoveTo, 1=LineTo, 2=QuadTo, 3=CubicTo, 4=ClosePath.
    pub verbs: Vec<u8>,
    /// Flat device-space coordinates `[x0, y0, ...]`.
    pub coords: Vec<f32>,
    pub even_odd: bool,
}

/// Periodic `PatternType 1` Tiling Pattern painted by repeating a fundamental `[0, x_step) × [0, y_step)`
/// cell tile in pattern space (supports arbitrary cell counts, off-origin `/BBox`, overlapping cells,
/// translucency, nested patterns, and pattern-filled text).
#[derive(Debug, Clone)]
pub struct TilingPatternData {
    /// Inverse affine mapping device pixel `(px, py)` -> pattern space `(u, v)`.
    pub dev_to_pat: [f64; 6],
    pub x_step: f64,
    pub y_step: f64,
    pub tile_w: u32,
    pub tile_h: u32,
    /// Premultiplied RGBA8 of the fundamental `[0, x_step) × [0, y_step)` periodic cell.
    pub tile_rgba: Arc<Vec<u8>>,
    /// Area-averaged premultiplied RGBA `[r, g, b, a]` used when a cell is smaller than ~1 px.
    pub avg_rgba: [f32; 4],
    /// Approximate device-pixel extent of one cell `(dx, dy)`.
    pub cell_px_x: f32,
    pub cell_px_y: f32,
}

/// Optional sidecar payload keyed by `PrimitiveInstance` index (0 bytes/allocs on normal pages).
#[derive(Debug, Clone)]
pub enum InstanceExtra {
    DirectPath(u32),
    ClipDirectPath(u32),
    TilingPattern {
        pat_idx: u32,
        slug_header: Option<u32>,
        slug_even_odd: bool,
        direct_path: Option<u32>,
    },
    GroupPush(u32),
    GroupPop(u32),
}

/// Complete Zero-IR analytical GPU scene produced directly from streaming PDF content streams.
///
/// Every buffer slab (`instances`, `transforms`, `paints`, `shading_colors`) is `16 KiB`-aligned
/// (`PageAlignedSlab`) for zero-copy Metal `newBufferWithBytesNoCopy` and direct WebGPU upload.
#[derive(Debug)]
pub struct TransducedPage {
    pub viewport: ViewportUniforms,
    pub bbox_scale_x: f32,
    pub bbox_scale_y: f32,
    pub instances: PageAlignedSlab<PrimitiveInstance>,
    pub transforms: PageAlignedSlab<TransformEntry>,
    pub paints: PageAlignedSlab<PaintShadingRecord>,
    pub shading_colors: PageAlignedSlab<ShadingColorEntry>,
    pub images: Vec<TransducedImage>,
    /// Pre-rendered `/ExtGState /SMask` buffers referenced by `instance_smasks` & `group_metas`.
    pub soft_masks: Vec<Arc<SoftMaskBuffer>>,
    /// Per-instance soft-mask index (`u16::MAX` = none). Kept empty when `soft_masks.is_empty()`!
    pub instance_smasks: Vec<u16>,
    /// Active soft-mask index attached automatically to newly pushed draw primitives.
    pub active_smask_idx: Option<u16>,
    /// Exact ISO 32000-1 group metadata for `GroupPush` / `GroupPop` instances.
    pub group_metas: Vec<GroupPushMeta>,
    /// Sidecar direct device-space paths for mega-paths (`> 65535` curves) and text-clip unions.
    pub direct_paths: Vec<DirectPathData>,
    /// Flat exact `f32` device-space clip shapes indexed directly by `payload_a` when `CLIP_F32` is set.
    pub clip_shapes_f32: Vec<ClipShapeF32>,
    /// Flat contiguous segment pool referenced by `clip_shapes_f32` (sorted descending by `max_x`).
    pub clip_segs_f32: Vec<ClipSegF32>,
    /// Sidecar periodic `PatternType 1` tiling patterns.
    pub tiling_patterns: Vec<TilingPatternData>,
    /// Sparse sidecar bindings keyed by `PrimitiveInstance` index (empty on normal pages).
    pub instance_extras: HashMap<u32, InstanceExtra>,
    /// Peak concurrent nested transparency group depth (guides Apple7 memoryless vs spill).
    pub max_concurrent_group_depth: u16,
    /// Peak concurrent non-rectilinear clip depth.
    pub max_clip_depth: u16,
    /// True if any instance requires non-separable HSL blend mode (`Hue`/`Sat`/`Color`/`Lum`).
    pub has_non_separable_blend: bool,
    /// True if any instance or group uses a soft mask (`/SMask`).
    pub has_smask: bool,
    /// Number of `/Form` XObject invocations served directly from template instancing.
    pub form_template_hits: u32,
    /// Host CPU nanoseconds spent in L1StreamRing inflate + lex + PrimitiveInstance emission.
    pub ring_inflate_transduce_ns: u64,
    /// Host CPU nanoseconds spent compiling Slug curve bands on atlas misses for this page.
    pub slug_band_compile_ns: u64,
    /// Host CPU nanoseconds spent decoding embedded/inline images for this page.
    pub media_decode_ns: u64,
    /// `BandCurveAtlas` hits recorded while transducing this page.
    pub slug_atlas_hits: u64,
    /// `BandCurveAtlas` misses recorded while transducing this page.
    pub slug_atlas_misses: u64,
    /// When true (CPU rasterizer target), route large vector paths directly to exact `f32`
    /// analytical `DirectPathData` (`SparseTileCov`) instead of compiling into `BandCurveAtlas`.
    pub prefer_cpu_direct_paths: bool,
    /// Host memory budget (bytes) enforced against unbounded scene growth (e.g. Form DAG bombs).
    pub max_page_scene_bytes: usize,
    /// O(1) `Arc`-pointer deduplication cache `(data_ptr, width, height, tag) -> images[idx]`.
    image_ptr_dedup: HashMap<(usize, u32, u32, u8), u32>,
}

impl TransducedPage {
    pub fn new(page_w: u32, page_h: u32) -> Self {
        let viewport = ViewportUniforms::new(page_w, page_h);
        let (bbox_scale_x, bbox_scale_y) = ViewportUniforms::bbox_quant_scales(page_w, page_h);
        let mut transforms = PageAlignedSlab::with_capacity(256);
        transforms.push(TransformEntry::IDENTITY);
        Self {
            viewport,
            bbox_scale_x,
            bbox_scale_y,
            instances: PageAlignedSlab::with_capacity(512),
            transforms,
            paints: PageAlignedSlab::with_capacity(64),
            shading_colors: PageAlignedSlab::with_capacity(256),
            images: Vec::new(),
            soft_masks: Vec::new(),
            instance_smasks: Vec::new(),
            active_smask_idx: None,
            group_metas: Vec::new(),
            direct_paths: Vec::new(),
            clip_shapes_f32: Vec::new(),
            clip_segs_f32: Vec::new(),
            tiling_patterns: Vec::new(),
            instance_extras: HashMap::new(),
            max_concurrent_group_depth: 0,
            max_clip_depth: 0,
            has_non_separable_blend: false,
            has_smask: false,
            form_template_hits: 0,
            ring_inflate_transduce_ns: 0,
            slug_band_compile_ns: 0,
            media_decode_ns: 0,
            slug_atlas_hits: 0,
            slug_atlas_misses: 0,
            prefer_cpu_direct_paths: false,
            max_page_scene_bytes: usize::MAX,
            image_ptr_dedup: HashMap::new(),
        }
    }

    /// Fast O(1) estimate of host memory (bytes) currently occupied by this page's scene slabs.
    #[inline]
    pub fn estimated_scene_bytes(&self) -> usize {
        self.instances
            .len()
            .saturating_mul(core::mem::size_of::<PrimitiveInstance>())
            .saturating_add(
                self.transforms
                    .len()
                    .saturating_mul(core::mem::size_of::<TransformEntry>()),
            )
            .saturating_add(
                self.paints
                    .len()
                    .saturating_mul(core::mem::size_of::<PaintShadingRecord>()),
            )
            .saturating_add(
                self.shading_colors
                    .len()
                    .saturating_mul(core::mem::size_of::<ShadingColorEntry>()),
            )
            .saturating_add(
                self.clip_segs_f32
                    .len()
                    .saturating_mul(core::mem::size_of::<ClipSegF32>()),
            )
            .saturating_add(self.instance_smasks.len().saturating_mul(2))
    }

    /// Enforce `max_page_scene_bytes` (plus an optional prospective batch of `extra_instances`).
    #[inline]
    pub fn check_scene_budget(&self, extra_instances: usize) -> Result<()> {
        if self.max_page_scene_bytes == usize::MAX {
            return Ok(());
        }
        let extra = extra_instances.saturating_mul(
            core::mem::size_of::<PrimitiveInstance>() + core::mem::size_of::<TransformEntry>(),
        );
        if self.estimated_scene_bytes().saturating_add(extra) > self.max_page_scene_bytes {
            Err(PdfError::LimitExceeded("max_page_scene_bytes"))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn page_width_px(&self) -> u32 {
        self.viewport.page_size_px[0]
    }

    #[inline]
    pub fn page_height_px(&self) -> u32 {
        self.viewport.page_size_px[1]
    }

    /// Clear all emitted primitives and metadata while retaining `16 KiB`-aligned slab backing
    /// allocations so subsequent pages transduce with **0 heap allocations**.
    pub fn reset_retaining_capacity(&mut self, page_w: u32, page_h: u32) {
        self.viewport = ViewportUniforms::new(page_w, page_h);
        let (sx, sy) = ViewportUniforms::bbox_quant_scales(page_w, page_h);
        self.bbox_scale_x = sx;
        self.bbox_scale_y = sy;
        self.instances.clear();
        self.transforms.clear();
        self.transforms.push(TransformEntry::IDENTITY);
        self.paints.clear();
        self.shading_colors.clear();
        self.images.clear();
        self.image_ptr_dedup.clear();
        self.soft_masks.clear();
        self.instance_smasks.clear();
        self.active_smask_idx = None;
        self.group_metas.clear();
        self.direct_paths.clear();
        self.clip_shapes_f32.clear();
        self.clip_segs_f32.clear();
        self.tiling_patterns.clear();
        self.instance_extras.clear();
        self.max_concurrent_group_depth = 0;
        self.max_clip_depth = 0;
        self.has_non_separable_blend = false;
        self.has_smask = false;
        self.form_template_hits = 0;
        self.ring_inflate_transduce_ns = 0;
        self.slug_band_compile_ns = 0;
        self.media_decode_ns = 0;
        self.slug_atlas_hits = 0;
        self.slug_atlas_misses = 0;
    }

    /// Merge all primitives and sidecar tables from `other` into `self` in exact painter's order,
    /// rebasing every internal index cleanly (used by parallel multi-chunk transduction).
    pub fn merge_from(&mut self, mut other: TransducedPage) {
        if other.instances.is_empty() {
            return;
        }
        let inst_base = self.instances.len() as u32;
        let xform_base = self.transforms.len() as u32;
        let paint_base = self.paints.len() as u32;
        let sh_col_base = self.shading_colors.len() as u32;
        let img_base = self.images.len() as u32;
        let smask_base = self.soft_masks.len() as u16;
        let grp_base = self.group_metas.len() as u32;
        let dp_base = self.direct_paths.len() as u32;
        let clip_f32_base = self.clip_shapes_f32.len() as u32;
        let clip_seg_base = self.clip_segs_f32.len() as u32;
        let til_base = self.tiling_patterns.len() as u32;

        self.transforms
            .extend_from_slice(other.transforms.as_slice());
        for mut p in other.paints.as_slice().iter().copied() {
            match p.header[0] {
                pedefeitor_core::paint_kind::IMAGE => {
                    p.header[1] = p.header[1].saturating_add(img_base);
                }
                pedefeitor_core::paint_kind::AXIAL | pedefeitor_core::paint_kind::RADIAL
                    if p.header[2] > 0 =>
                {
                    p.header[1] = p.header[1].saturating_add(sh_col_base);
                }
                _ => {}
            }
            self.paints.push(p);
        }
        self.shading_colors
            .extend_from_slice(other.shading_colors.as_slice());
        self.images.append(&mut other.images);
        self.image_ptr_dedup.clear();
        self.soft_masks.append(&mut other.soft_masks);
        self.group_metas.append(&mut other.group_metas);
        self.direct_paths.append(&mut other.direct_paths);
        for mut cs in other.clip_shapes_f32.drain(..) {
            cs.seg_start = cs.seg_start.saturating_add(clip_seg_base);
            self.clip_shapes_f32.push(cs);
        }
        self.clip_segs_f32.append(&mut other.clip_segs_f32);
        self.tiling_patterns.append(&mut other.tiling_patterns);

        // Preserve sparse soft-mask bindings aligned with `self.instances` (`u16::MAX` = none)
        if !self.instance_smasks.is_empty() || !other.instance_smasks.is_empty() {
            self.instance_smasks.resize(inst_base as usize, u16::MAX);
            let other_len = other.instances.len();
            other.instance_smasks.resize(other_len, u16::MAX);
            for sm in other.instance_smasks.drain(..) {
                self.instance_smasks.push(if sm == u16::MAX {
                    u16::MAX
                } else {
                    sm.saturating_add(smask_base)
                });
            }
        }

        for (k, extra) in other.instance_extras.drain() {
            let rebased = match extra {
                InstanceExtra::DirectPath(d) => InstanceExtra::DirectPath(d + dp_base),
                InstanceExtra::ClipDirectPath(d) => InstanceExtra::ClipDirectPath(d + dp_base),
                InstanceExtra::TilingPattern {
                    pat_idx,
                    slug_header,
                    slug_even_odd,
                    direct_path,
                } => InstanceExtra::TilingPattern {
                    pat_idx: pat_idx + til_base,
                    slug_header,
                    slug_even_odd,
                    direct_path: direct_path.map(|d| d + dp_base),
                },
                InstanceExtra::GroupPush(g) => InstanceExtra::GroupPush(g + grp_base),
                InstanceExtra::GroupPop(g) => InstanceExtra::GroupPop(g + grp_base),
            };
            self.instance_extras.insert(k + inst_base, rebased);
        }

        self.instances.reserve(other.instances.len());
        for mut inst in other.instances.as_slice().iter().copied() {
            inst.inv_ctm_idx = inst.inv_ctm_idx.saturating_add(xform_base);
            match inst.kind() {
                Some(PrimKind::ImageQuad) => {
                    inst.payload_a = inst.payload_a.saturating_add(img_base);
                    inst.paint_or_color = inst.paint_or_color.saturating_add(paint_base);
                }
                Some(PrimKind::ShadingQuad) => {
                    inst.paint_or_color = inst.paint_or_color.saturating_add(paint_base);
                }
                Some(PrimKind::ClipPush) if (inst.flags() & prim_flags::CLIP_F32) != 0 => {
                    inst.payload_a = inst.payload_a.saturating_add(clip_f32_base);
                }
                _ => {}
            }
            self.instances.push(inst);
        }

        self.max_concurrent_group_depth = self
            .max_concurrent_group_depth
            .max(other.max_concurrent_group_depth);
        self.max_clip_depth = self.max_clip_depth.max(other.max_clip_depth);
        self.has_non_separable_blend |= other.has_non_separable_blend;
        self.has_smask |= other.has_smask;
        self.form_template_hits = self
            .form_template_hits
            .saturating_add(other.form_template_hits);
    }

    /// Update live interactive zoom & pan (e.g. `100% -> 800%` at 120 Hz) in `< 0.001 ms` without
    /// re-transducing the PDF content stream or touching `instances` / `transforms`!
    #[inline]
    pub fn set_viewport_zoom_pan(
        &mut self,
        zoom_x: f32,
        zoom_y: f32,
        pan_x_px: f32,
        pan_y_px: f32,
    ) {
        self.viewport
            .set_zoom_pan(zoom_x, zoom_y, pan_x_px, pan_y_px);
    }

    /// Quantize a device-space rect clipped by the active rectilinear `scissor` into `Q12.4` `[u16; 4]`.
    #[inline]
    pub fn quantize_clipped_bbox(&self, r: RectF32, scissor: ScissorRect) -> Option<[u16; 4]> {
        if scissor.is_empty() || r.is_empty() || !r.x0.is_finite() || !r.y0.is_finite() {
            return None;
        }
        let clipped = r.intersect(RectF32::new(
            scissor.x0 as f32,
            scissor.y0 as f32,
            scissor.x1 as f32,
            scissor.y1 as f32,
        ));
        if clipped.is_empty() {
            return None;
        }
        let q = PrimitiveInstance::quantize_bbox_q12_4(
            clipped.x0,
            clipped.y0,
            clipped.x1,
            clipped.y1,
            self.page_width_px(),
            self.page_height_px(),
            self.bbox_scale_x,
            self.bbox_scale_y,
        );
        if q[2] <= q[0] || q[3] <= q[1] {
            None
        } else {
            Some(q)
        }
    }

    /// Append a `TransformEntry` and return its index.
    #[inline]
    pub fn push_transform(&mut self, entry: TransformEntry) -> u32 {
        let idx = self.transforms.len() as u32;
        self.transforms.push(entry);
        idx
    }

    /// Append a `PaintShadingRecord` and return its index.
    #[inline]
    pub fn push_paint(&mut self, rec: PaintShadingRecord) -> u32 {
        let idx = self.paints.len() as u32;
        self.paints.push(rec);
        idx
    }

    /// Append a `TransducedImage` (deduplicating repeated clones backed by the same `Arc` buffer
    /// in O(1)) and return its image table index.
    #[inline]
    pub fn push_image(&mut self, img: TransducedImage) -> u32 {
        let key = match &img {
            TransducedImage::Rgba8 {
                width,
                height,
                data,
                ..
            } => (Arc::as_ptr(data) as usize, *width, *height, 0u8),
            TransducedImage::Rgba16Straight {
                width,
                height,
                data,
                ..
            } => (Arc::as_ptr(data) as usize, *width, *height, 1u8),
            TransducedImage::Bilevel1Bpp {
                width,
                height,
                black_is_1,
                data,
                ..
            } => (
                Arc::as_ptr(data) as usize,
                *width,
                *height,
                2u8 + u8::from(*black_is_1),
            ),
        };
        if let Some(&existing) = self.image_ptr_dedup.get(&key)
            && (existing as usize) < self.images.len()
        {
            return existing;
        }
        let idx = self.images.len() as u32;
        self.images.push(img);
        self.image_ptr_dedup.insert(key, idx);
        idx
    }

    /// Append a `PrimitiveInstance` and update scene telemetry flags (`O(1)`).
    #[inline]
    pub fn push_instance(&mut self, inst: PrimitiveInstance) {
        let bm = inst.blend_mode();
        if bm.is_non_separable() {
            self.has_non_separable_blend = true;
        }
        if (inst.flags() & prim_flags::HAS_SMASK) != 0 {
            self.has_smask = true;
        }
        let idx = self.instances.len();
        self.instances.push(inst);
        if let Some(sm_idx) = self.active_smask_idx {
            let kind = inst.kind();
            let attaches_smask = !matches!(
                kind,
                Some(
                    PrimKind::ClipPush
                        | PrimKind::ClipPop
                        | PrimKind::GroupPush
                        | PrimKind::GroupPop
                )
            );
            if attaches_smask {
                self.has_smask = true;
                if self.instance_smasks.len() <= idx {
                    self.instance_smasks.resize(idx + 1, u16::MAX);
                }
                self.instance_smasks[idx] = sm_idx;
            }
        }
    }

    /// Register a pre-rendered `SoftMaskBuffer` and return its `u16` index.
    pub fn push_soft_mask(&mut self, mask: Arc<SoftMaskBuffer>) -> Option<u16> {
        let idx = self.soft_masks.len();
        if idx >= (u16::MAX as usize) {
            return None;
        }
        self.soft_masks.push(mask);
        Some(idx as u16)
    }

    /// Emit a mega-path or exact scanline direct path (`DirectPathData`) into `page`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_direct_path(
        &mut self,
        verbs: Vec<u8>,
        coords: Vec<f32>,
        dev_box: RectF32,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        paint_or_color: u32,
        even_odd: bool,
        opacity: f32,
    ) {
        let mut padded = dev_box;
        padded.x0 -= 1.0;
        padded.y0 -= 1.0;
        padded.x1 += 1.0;
        padded.y1 += 1.0;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(padded, scissor) else {
            return;
        };
        let dp_idx = self.direct_paths.len() as u32;
        self.direct_paths.push(DirectPathData {
            verbs,
            coords,
            even_odd,
        });
        let inst_idx = self.instances.len() as u32;
        let flags = if even_odd { prim_flags::EVEN_ODD } else { 0 };
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::SlugShape, blend, slot, flags),
            inv_ctm_idx: 0,
            payload_a: u32::MAX,
            paint_or_color,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
        self.instance_extras
            .insert(inst_idx, InstanceExtra::DirectPath(dp_idx));
    }

    /// Emit a `ClipPush` backed by a `DirectPathData` (used for mega clips and text-clip unions!).
    pub fn emit_clip_direct_path(
        &mut self,
        verbs: Vec<u8>,
        coords: Vec<f32>,
        dev_box: RectF32,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
    ) -> bool {
        self.emit_clip_direct_path_inner(
            verbs, coords, dev_box, scissor, even_odd, clip_depth, false,
        )
    }

    pub fn emit_clip_direct_path_intersect(
        &mut self,
        verbs: Vec<u8>,
        coords: Vec<f32>,
        dev_box: RectF32,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
    ) -> bool {
        self.emit_clip_direct_path_inner(
            verbs, coords, dev_box, scissor, even_odd, clip_depth, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_clip_direct_path_inner(
        &mut self,
        verbs: Vec<u8>,
        coords: Vec<f32>,
        dev_box: RectF32,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
        intersect: bool,
    ) -> bool {
        let mut padded = dev_box;
        padded.x0 -= 1.0;
        padded.y0 -= 1.0;
        padded.x1 += 1.0;
        padded.y1 += 1.0;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(padded, scissor) else {
            return false;
        };
        let dp_idx = self.direct_paths.len() as u32;
        self.direct_paths.push(DirectPathData {
            verbs,
            coords,
            even_odd,
        });
        let inst_idx = self.instances.len() as u32;
        let mut flags = if even_odd { prim_flags::EVEN_ODD } else { 0 };
        if intersect {
            flags |= prim_flags::CLIP_INTERSECT;
        }
        self.max_clip_depth = self.max_clip_depth.max(clip_depth);
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::ClipPush,
                PdfBlendMode::Normal,
                clip_depth.min(255) as u8,
                flags,
            ),
            inv_ctm_idx: 0,
            payload_a: u32::MAX,
            paint_or_color: 0,
            aux_f16: [0; 4],
        });
        self.instance_extras
            .insert(inst_idx, InstanceExtra::ClipDirectPath(dp_idx));
        true
    }

    /// Emit a periodic `PatternType 1` tiling pattern over `dev_box`, optionally masked by a
    /// `SlugShape` (`slug_header`) or `DirectPathData` (`direct_path`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_tiling_pattern(
        &mut self,
        pat: TilingPatternData,
        dev_box: RectF32,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        opacity: f32,
        slug_mask: Option<(u32, Affine2D, bool)>,
        direct_mask: Option<(Vec<u8>, Vec<f32>, bool)>,
    ) {
        let mut padded = dev_box;
        padded.x0 -= 1.0;
        padded.y0 -= 1.0;
        padded.x1 += 1.0;
        padded.y1 += 1.0;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(padded, scissor) else {
            return;
        };
        let pat_idx = self.tiling_patterns.len() as u32;
        self.tiling_patterns.push(pat);

        let (inv_ctm_idx, slug_header, slug_even_odd) = if let Some((hdr, fwd, eo)) = slug_mask {
            if let Some(inv) = TransformEntry::from_forward_affine(fwd) {
                (self.push_transform(inv), Some(hdr), eo)
            } else {
                return;
            }
        } else {
            (0, None, false)
        };

        let direct_path = direct_mask.map(|(verbs, coords, even_odd)| {
            let idx = self.direct_paths.len() as u32;
            self.direct_paths.push(DirectPathData {
                verbs,
                coords,
                even_odd,
            });
            idx
        });

        let inst_idx = self.instances.len() as u32;
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::ShadingQuad, blend, slot, 0),
            inv_ctm_idx,
            payload_a: u32::MAX,
            paint_or_color: 0,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
        self.instance_extras.insert(
            inst_idx,
            InstanceExtra::TilingPattern {
                pat_idx,
                slug_header,
                slug_even_odd,
                direct_path,
            },
        );
    }

    /// Emit 1 `PrimKind::SdfRect` analytical rectangle (filled or isotropic stroked; 0 curve bands!).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_sdf_rect(
        &mut self,
        fwd_unit_to_dev: Affine2D,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        paint_or_color: u32,
        paint_indirect: bool,
        opacity: f32,
        stroke_half_w_px: f32,
        is_stroked: bool,
    ) {
        let Some(inv) = TransformEntry::from_forward_affine(fwd_unit_to_dev) else {
            return;
        };
        let pad = if is_stroked {
            stroke_half_w_px + 1.5
        } else {
            1.0
        };
        let mut dev_box = fwd_unit_to_dev.transform_rect(RectF32::new(0.0, 0.0, 1.0, 1.0));
        dev_box.x0 -= pad;
        dev_box.y0 -= pad;
        dev_box.x1 += pad;
        dev_box.y1 += pad;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(dev_box, scissor) else {
            return;
        };
        let inv_ctm_idx = self.push_transform(inv);
        let mut flags = if is_stroked {
            prim_flags::STROKED_OR_MASK
        } else {
            0
        };
        if paint_indirect {
            flags |= prim_flags::PAINT_INDIRECT;
        }
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::SdfRect, blend, slot, flags),
            inv_ctm_idx,
            payload_a: 0,
            paint_or_color,
            aux_f16: PrimitiveInstance::pack_aux_f16(stroke_half_w_px, opacity, 0.0, 0.0),
        });
    }

    /// Emit 1 `PrimKind::SdfLineCapsule` analytical stroked line segment (0 curve bands!).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_sdf_line_capsule(
        &mut self,
        p0_dev: [f32; 2],
        p1_dev: [f32; 2],
        half_w_px: f32,
        cap_style: u8,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        paint_or_color: u32,
        paint_indirect: bool,
        opacity: f32,
    ) {
        let dx = p1_dev[0] - p0_dev[0];
        let dy = p1_dev[1] - p0_dev[1];
        let len = dx.hypot(dy);
        let (ux, uy) = if len > 1e-5 {
            (dx / len, dy / len)
        } else {
            (1.0, 0.0)
        };
        // Inverse device -> segment-aligned local pixel space:
        // lx =  ux*(px - p0.x) + uy*(py - p0.y)
        // ly = -uy*(px - p0.x) + ux*(py - p0.y)
        let tx = -(ux * p0_dev[0] + uy * p0_dev[1]);
        let ty = uy * p0_dev[0] - ux * p0_dev[1];
        let entry = TransformEntry {
            m: [ux, -uy, uy, ux, tx, ty],
            px_scale: [len, half_w_px.max(1e-4)],
        };
        let pad = half_w_px + 1.5;
        let dev_box = RectF32::new(
            p0_dev[0].min(p1_dev[0]) - pad,
            p0_dev[1].min(p1_dev[1]) - pad,
            p0_dev[0].max(p1_dev[0]) + pad,
            p0_dev[1].max(p1_dev[1]) + pad,
        );
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(dev_box, scissor) else {
            return;
        };
        let inv_ctm_idx = self.push_transform(entry);
        let mut flags = if paint_indirect {
            prim_flags::PAINT_INDIRECT
        } else {
            0
        };
        if cap_style == 1 {
            flags |= prim_flags::STROKED_OR_MASK;
        }
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::SdfLineCapsule,
                blend,
                slot,
                flags,
            ),
            inv_ctm_idx,
            payload_a: cap_style as u32,
            paint_or_color,
            aux_f16: PrimitiveInstance::pack_aux_f16(half_w_px, opacity, cap_style as f32, 0.0),
        });
    }

    /// Emit 1 `PrimKind::SlugShape` (for glyphs OR curved vector paths).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_slug_shape(
        &mut self,
        header_idx: u32,
        bbox_em: [f32; 4],
        fwd_em_to_dev: Affine2D,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        paint_or_color: u32,
        paint_indirect: bool,
        even_odd: bool,
        opacity: f32,
    ) {
        let Some(inv) = TransformEntry::from_forward_affine(fwd_em_to_dev) else {
            return;
        };
        let mut dev_box = fwd_em_to_dev
            .transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3]));
        dev_box.x0 -= 1.0;
        dev_box.y0 -= 1.0;
        dev_box.x1 += 1.0;
        dev_box.y1 += 1.0;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(dev_box, scissor) else {
            return;
        };
        let inv_ctm_idx = self.push_transform(inv);
        let mut flags = 0u8;
        if even_odd {
            flags |= prim_flags::EVEN_ODD;
        }
        if paint_indirect {
            flags |= prim_flags::PAINT_INDIRECT;
        }
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::SlugShape, blend, slot, flags),
            inv_ctm_idx,
            payload_a: header_idx,
            paint_or_color,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
    }

    /// Override `aux_f16[2]` (`shape_scale`) on the most recently emitted `SlugShape`/`DirectPath`
    /// instance so subpixel dash duty cycles modulate geometric shape `f` separately from opacity `q`
    /// (preserving exact ISO 32000-1 §11.4.6 knockout semantics for `B`/`b`).
    #[inline]
    pub fn set_last_instance_shape_scale(&mut self, shape_scale: f32) {
        if shape_scale < 0.9999
            && let Some(last) = self.instances.as_mut_slice().last_mut()
        {
            last.aux_f16[2] = half::f16::from_f32(shape_scale.clamp(1e-4, 1.0)).to_bits();
        }
    }

    /// Emit 1 `PrimKind::ImageQuad` (supports `RGBA8` textures, stencil `/ImageMask`, and 1-bpp bitplanes).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_image_quad(
        &mut self,
        image_idx: u32,
        paint_idx: u32,
        fwd_unit_to_dev: Affine2D,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        one_bpp: bool,
        is_stencil_mask: bool,
        opacity: f32,
    ) {
        let Some(inv) = TransformEntry::from_forward_affine(fwd_unit_to_dev) else {
            return;
        };
        let mut dev_box = fwd_unit_to_dev.transform_rect(RectF32::new(0.0, 0.0, 1.0, 1.0));
        dev_box.x0 -= 0.5;
        dev_box.y0 -= 0.5;
        dev_box.x1 += 0.5;
        dev_box.y1 += 0.5;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(dev_box, scissor) else {
            return;
        };
        let inv_ctm_idx = self.push_transform(inv);
        let mut flags = prim_flags::PAINT_INDIRECT;
        if one_bpp {
            flags |= prim_flags::ONE_BPP_BITPLANE;
        }
        if is_stencil_mask {
            flags |= prim_flags::STROKED_OR_MASK;
        }
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::ImageQuad, blend, slot, flags),
            inv_ctm_idx,
            payload_a: image_idx,
            paint_or_color: paint_idx,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
    }

    /// Emit 1 `PrimKind::ShadingQuad` (Axial/Radial/Mesh shading over clipped device AABB).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_shading_quad(
        &mut self,
        paint_idx: u32,
        fwd_shading_to_dev: Affine2D,
        dev_box: RectF32,
        scissor: ScissorRect,
        blend: PdfBlendMode,
        slot: u8,
        opacity: f32,
    ) {
        // Delegate rasterized Type 1 / Type 4-7 mesh shading patterns stored as `paint_kind::IMAGE`!
        if let Some(rec) = self.paints.as_slice().get(paint_idx as usize)
            && rec.header[0] == pedefeitor_core::paint_kind::IMAGE
        {
            let img_idx = rec.header[1];
            let b = dev_box.to_device_bbox(self.page_width_px(), self.page_height_px());
            let sub_scissor = scissor.intersect(ScissorRect {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            });
            self.emit_image_quad(
                img_idx,
                paint_idx,
                fwd_shading_to_dev,
                sub_scissor,
                blend,
                slot,
                false,
                false,
                opacity,
            );
            return;
        }
        let Some(inv) = TransformEntry::from_forward_affine(fwd_shading_to_dev) else {
            return;
        };
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(dev_box, scissor) else {
            return;
        };
        let inv_ctm_idx = self.push_transform(inv);
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::ShadingQuad,
                blend,
                slot,
                prim_flags::PAINT_INDIRECT,
            ),
            inv_ctm_idx,
            payload_a: paint_idx,
            paint_or_color: paint_idx,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
    }

    /// Emit a non-rectilinear arbitrary clip (`ClipPush`), returning `true` if pushed.
    pub fn emit_clip_push(
        &mut self,
        header_idx: u32,
        bbox_em: [f32; 4],
        fwd_em_to_dev: Affine2D,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
    ) -> bool {
        self.emit_clip_push_inner(
            header_idx,
            bbox_em,
            fwd_em_to_dev,
            scissor,
            even_odd,
            clip_depth,
            false,
        )
    }

    /// Emit an in-place clip intersection (`CLIP_INTERSECT`) that narrows the active top clip slot
    /// without increasing clip stack depth.
    pub fn emit_clip_intersect(
        &mut self,
        header_idx: u32,
        bbox_em: [f32; 4],
        fwd_em_to_dev: Affine2D,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
    ) -> bool {
        self.emit_clip_push_inner(
            header_idx,
            bbox_em,
            fwd_em_to_dev,
            scissor,
            even_odd,
            clip_depth,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_clip_push_inner(
        &mut self,
        header_idx: u32,
        bbox_em: [f32; 4],
        fwd_em_to_dev: Affine2D,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
        intersect: bool,
    ) -> bool {
        let Some(inv) = TransformEntry::from_forward_affine(fwd_em_to_dev) else {
            return false;
        };
        let mut dev_box = fwd_em_to_dev
            .transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3]));
        dev_box.x0 -= 1.0;
        dev_box.y0 -= 1.0;
        dev_box.x1 += 1.0;
        dev_box.y1 += 1.0;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(dev_box, scissor) else {
            return false;
        };
        let inv_ctm_idx = self.push_transform(inv);
        let mut flags = if even_odd { prim_flags::EVEN_ODD } else { 0 };
        if intersect {
            flags |= prim_flags::CLIP_INTERSECT;
        }
        self.max_clip_depth = self.max_clip_depth.max(clip_depth);
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::ClipPush,
                PdfBlendMode::Normal,
                clip_depth.min(255) as u8,
                flags,
            ),
            inv_ctm_idx,
            payload_a: header_idx,
            paint_or_color: 0,
            aux_f16: [0; 4],
        });
        true
    }

    /// Emit an exact `f32` device-space clip (`PrimKind::ClipPush` with `prim_flags::CLIP_F32`)
    /// directly indexed by `payload_a` (zero `f16` quantization, zero `HashMap` lookup!).
    pub fn emit_clip_f32(
        &mut self,
        segs: &[ClipSegF32],
        dev_box: RectF32,
        scissor: ScissorRect,
        even_odd: bool,
        clip_depth: u16,
        intersect: bool,
    ) -> bool {
        if segs.is_empty() {
            return false;
        }
        let mut padded = dev_box;
        padded.x0 -= 1.0;
        padded.y0 -= 1.0;
        padded.x1 += 1.0;
        padded.y1 += 1.0;
        let Some(bbox_q12_4) = self.quantize_clipped_bbox(padded, scissor) else {
            return false;
        };
        let seg_start = self.clip_segs_f32.len() as u32;
        self.clip_segs_f32.extend_from_slice(segs);
        let shape_idx = self.clip_shapes_f32.len() as u32;
        self.clip_shapes_f32.push(ClipShapeF32 {
            min_x: dev_box.x0,
            min_y: dev_box.y0,
            max_x: dev_box.x1,
            max_y: dev_box.y1,
            seg_start,
            seg_len: segs.len() as u32,
        });
        let mut flags = prim_flags::CLIP_F32;
        if even_odd {
            flags |= prim_flags::EVEN_ODD;
        }
        if intersect {
            flags |= prim_flags::CLIP_INTERSECT;
        }
        self.max_clip_depth = self.max_clip_depth.max(clip_depth);
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::ClipPush,
                PdfBlendMode::Normal,
                clip_depth.min(255) as u8,
                flags,
            ),
            inv_ctm_idx: 0,
            payload_a: shape_idx,
            paint_or_color: 0,
            aux_f16: [0; 4],
        });
        true
    }

    /// Emit `ClipPop` closing a non-rectilinear clip pushed in the current `q` frame.
    pub fn emit_clip_pop(&mut self, scissor: ScissorRect, clip_depth: u16) {
        let bbox_q12_4 = PrimitiveInstance::quantize_bbox_q12_4(
            scissor.x0 as f32,
            scissor.y0 as f32,
            scissor.x1 as f32,
            scissor.y1 as f32,
            self.page_width_px(),
            self.page_height_px(),
            self.bbox_scale_x,
            self.bbox_scale_y,
        );
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::ClipPop,
                PdfBlendMode::Normal,
                clip_depth.min(255) as u8,
                0,
            ),
            inv_ctm_idx: 0,
            payload_a: 0,
            paint_or_color: 0,
            aux_f16: [0; 4],
        });
    }

    /// Emit `GroupPush` starting a PDF 1.4 isolated/knockout transparency group, returning
    /// `(bbox_q12_4, group_meta_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_group_push_with_meta(
        &mut self,
        dev_box: RectF32,
        scissor: ScissorRect,
        slot: u8,
        parent_slot: u8,
        isolated: bool,
        knockout: bool,
        alpha_is_shape: bool,
        smask_idx: Option<u16>,
        smask_luminosity: bool,
    ) -> Option<([u16; 4], u32)> {
        let bbox_q12_4 = self.quantize_clipped_bbox(dev_box, scissor)?;
        let mut flags = 0u8;
        if isolated {
            flags |= prim_flags::ISOLATED_GROUP;
        }
        if knockout {
            flags |= prim_flags::KNOCKOUT_GROUP;
        }
        if smask_idx.is_some() {
            flags |= prim_flags::HAS_SMASK;
        }
        if smask_luminosity {
            flags |= prim_flags::SMASK_LUMINOSITY;
        }
        self.max_concurrent_group_depth = self.max_concurrent_group_depth.max(slot as u16);
        let gm_idx = self.group_metas.len() as u32;
        self.group_metas.push(GroupPushMeta {
            isolated,
            knockout,
            alpha_is_shape,
            smask_idx,
        });
        let inst_idx = self.instances.len() as u32;
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::GroupPush,
                PdfBlendMode::Normal,
                slot,
                flags,
            ),
            inv_ctm_idx: 0,
            payload_a: parent_slot as u32,
            paint_or_color: 0,
            aux_f16: [0; 4],
        });
        self.instance_extras
            .insert(inst_idx, InstanceExtra::GroupPush(gm_idx));
        Some((bbox_q12_4, gm_idx))
    }

    /// Retroactively wrap plain draw primitives starting at `start_idx` into a new transparency
    /// group, inserting `GroupPush` at `start_idx` and re-assigning their group slot to `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_group_push_before(
        &mut self,
        start_idx: usize,
        dev_box: RectF32,
        scissor: ScissorRect,
        slot: u8,
        parent_slot: u8,
        isolated: bool,
        knockout: bool,
        alpha_is_shape: bool,
        smask_idx: Option<u16>,
        smask_luminosity: bool,
    ) -> Option<([u16; 4], u32, usize)> {
        let cur_len = self.instances.len();
        if start_idx >= cur_len {
            let (gbbox, gm_idx) = self.emit_group_push_with_meta(
                dev_box,
                scissor,
                slot,
                parent_slot,
                isolated,
                knockout,
                alpha_is_shape,
                smask_idx,
                smask_luminosity,
            )?;
            return Some((gbbox, gm_idx, cur_len));
        }
        // Only retroactively wrap when all prior instances in the text object are plain draw
        // primitives belonging to `parent_slot` (no nested groups or clip stack mutations).
        let can_wrap = self.instances.as_slice()[start_idx..].iter().all(|inst| {
            inst.slot() == parent_slot
                && !matches!(
                    inst.kind(),
                    Some(
                        PrimKind::ClipPush
                            | PrimKind::ClipPop
                            | PrimKind::GroupPush
                            | PrimKind::GroupPop
                    )
                )
        });
        if !can_wrap {
            let (gbbox, gm_idx) = self.emit_group_push_with_meta(
                dev_box,
                scissor,
                slot,
                parent_slot,
                isolated,
                knockout,
                alpha_is_shape,
                smask_idx,
                smask_luminosity,
            )?;
            return Some((gbbox, gm_idx, cur_len));
        }

        let bbox_q12_4 = self.quantize_clipped_bbox(dev_box, scissor)?;
        let mut flags = 0u8;
        if isolated {
            flags |= prim_flags::ISOLATED_GROUP;
        }
        if knockout {
            flags |= prim_flags::KNOCKOUT_GROUP;
        }
        if smask_idx.is_some() {
            flags |= prim_flags::HAS_SMASK;
            self.has_smask = true;
        }
        if smask_luminosity {
            flags |= prim_flags::SMASK_LUMINOSITY;
        }
        self.max_concurrent_group_depth = self.max_concurrent_group_depth.max(slot as u16);
        let gm_idx = self.group_metas.len() as u32;
        self.group_metas.push(GroupPushMeta {
            isolated,
            knockout,
            alpha_is_shape,
            smask_idx,
        });
        let push_inst = PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::GroupPush,
                PdfBlendMode::Normal,
                slot,
                flags,
            ),
            inv_ctm_idx: 0,
            payload_a: parent_slot as u32,
            paint_or_color: 0,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, 1.0, 0.0, 0.0),
        };
        self.instances.push(push_inst);
        let slice = self.instances.as_mut_slice();
        slice[start_idx..].rotate_right(1);
        for inst in &mut slice[start_idx + 1..] {
            inst.set_slot(slot);
        }
        if !self.instance_smasks.is_empty() && start_idx < self.instance_smasks.len() {
            self.instance_smasks.insert(start_idx, u16::MAX);
        }
        if !self.instance_extras.is_empty() {
            let shifted: Vec<(u32, InstanceExtra)> = self
                .instance_extras
                .drain()
                .map(|(k, v)| {
                    if (k as usize) >= start_idx {
                        (k + 1, v)
                    } else {
                        (k, v)
                    }
                })
                .collect();
            for (k, v) in shifted {
                self.instance_extras.insert(k, v);
            }
        }
        self.instance_extras
            .insert(start_idx as u32, InstanceExtra::GroupPush(gm_idx));
        Some((bbox_q12_4, gm_idx, start_idx))
    }

    /// Tighten a `GroupPush`'s bounding box to the exact union of its emitted child instances,
    /// clamped to `max_bbox`, returning the tight `[u16; 4]` bbox for the matching `GroupPop`.
    pub fn tighten_group_bbox(&mut self, push_inst_idx: usize, max_bbox: [u16; 4]) -> [u16; 4] {
        let sl = self.instances.as_slice();
        if push_inst_idx >= sl.len() {
            return max_bbox;
        }
        let mut min_x0 = u16::MAX;
        let mut min_y0 = u16::MAX;
        let mut max_x1 = 0u16;
        let mut max_y1 = 0u16;
        for inst in &sl[push_inst_idx + 1..] {
            let b = inst.bbox_q12_4;
            if b[2] > b[0] && b[3] > b[1] {
                min_x0 = min_x0.min(b[0]);
                min_y0 = min_y0.min(b[1]);
                max_x1 = max_x1.max(b[2]);
                max_y1 = max_y1.max(b[3]);
            }
        }
        let tight = if min_x0 < max_x1 && min_y0 < max_y1 {
            let x0 = min_x0.max(max_bbox[0]);
            let y0 = min_y0.max(max_bbox[1]);
            let x1 = max_x1.min(max_bbox[2]);
            let y1 = max_y1.min(max_bbox[3]);
            if x1 > x0 && y1 > y0 {
                [x0, y0, x1, y1]
            } else {
                [0, 0, 0, 0]
            }
        } else {
            [0, 0, 0, 0]
        };
        self.instances.as_mut_slice()[push_inst_idx].bbox_q12_4 = tight;
        tight
    }

    /// Emit `GroupPush` starting a PDF 1.4 isolated/knockout transparency group.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_group_push(
        &mut self,
        dev_box: RectF32,
        scissor: ScissorRect,
        slot: u8,
        parent_slot: u8,
        isolated: bool,
        knockout: bool,
        has_smask: bool,
        smask_luminosity: bool,
    ) -> Option<[u16; 4]> {
        let bbox_q12_4 = self.quantize_clipped_bbox(dev_box, scissor)?;
        let mut flags = 0u8;
        if isolated {
            flags |= prim_flags::ISOLATED_GROUP;
        }
        if knockout {
            flags |= prim_flags::KNOCKOUT_GROUP;
        }
        if has_smask {
            flags |= prim_flags::HAS_SMASK;
        }
        if smask_luminosity {
            flags |= prim_flags::SMASK_LUMINOSITY;
        }
        self.max_concurrent_group_depth = self.max_concurrent_group_depth.max(slot as u16);
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(
                PrimKind::GroupPush,
                PdfBlendMode::Normal,
                slot,
                flags,
            ),
            inv_ctm_idx: 0,
            payload_a: parent_slot as u32,
            paint_or_color: 0,
            aux_f16: [0; 4],
        });
        Some(bbox_q12_4)
    }

    /// Emit `GroupPop` compositing group `slot` back into `parent_slot` with `(blend, opacity)`
    /// and matching `group_meta_idx`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_group_pop_with_meta(
        &mut self,
        bbox_q12_4: [u16; 4],
        slot: u8,
        parent_slot: u8,
        blend: PdfBlendMode,
        opacity: f32,
        gm_idx: u32,
        has_smask: bool,
        smask_luminosity: bool,
    ) {
        let mut flags = 0u8;
        if has_smask {
            flags |= prim_flags::HAS_SMASK;
        }
        if smask_luminosity {
            flags |= prim_flags::SMASK_LUMINOSITY;
        }
        let inst_idx = self.instances.len() as u32;
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::GroupPop, blend, slot, flags),
            inv_ctm_idx: 0,
            payload_a: parent_slot as u32,
            paint_or_color: 0,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
        self.instance_extras
            .insert(inst_idx, InstanceExtra::GroupPop(gm_idx));
    }

    /// Emit `GroupPop` compositing group `slot` back into `parent_slot` with `(blend, opacity)`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_group_pop(
        &mut self,
        bbox_q12_4: [u16; 4],
        slot: u8,
        parent_slot: u8,
        blend: PdfBlendMode,
        opacity: f32,
        has_smask: bool,
        smask_luminosity: bool,
    ) {
        let mut flags = 0u8;
        if has_smask {
            flags |= prim_flags::HAS_SMASK;
        }
        if smask_luminosity {
            flags |= prim_flags::SMASK_LUMINOSITY;
        }
        self.push_instance(PrimitiveInstance {
            bbox_q12_4,
            kind_blend_meta: PrimitiveInstance::pack_meta(PrimKind::GroupPop, blend, slot, flags),
            inv_ctm_idx: 0,
            payload_a: parent_slot as u32,
            paint_or_color: 0,
            aux_f16: PrimitiveInstance::pack_aux_f16(0.0, opacity, 0.0, 0.0),
        });
    }

    /// Instantiate a cached `/Form` XObject template under `new_ctm` by replaying its recorded
    /// `PrimitiveInstance` range with composed `TransformEntry` offsets and re-projected tight
    /// `bbox_q12_4` (zero stream re-inflation or re-parsing!).
    pub fn instantiate_form_template(
        &mut self,
        template: &FormTemplate,
        new_ctm: Affine2D,
        scissor: ScissorRect,
    ) -> bool {
        let Some(inv_rec) = template.recorded_ctm.inverse() else {
            return false;
        };
        // Delta transform mapping original recorded device px -> new device px:
        // p_new = new_ctm * inv_rec * p_rec
        let delta_fwd = new_ctm.pre_concat(inv_rec);
        let Some(delta_inv) = delta_fwd.inverse() else {
            return false;
        };

        let start = template.instance_range.start as usize;
        let end = (template.instance_range.end as usize).min(self.instances.len());
        if start >= end {
            return true;
        }
        if self.check_scene_budget(end - start).is_err() {
            return false;
        }
        // Do not replay templates that contain sidecar extras (DirectPath, TilingPattern, GroupPush/Pop)
        // or per-instance soft masks, since those reference absolute coordinates / sidecar tables.
        if !self.instance_extras.is_empty() {
            for idx in start..end {
                if self.instance_extras.contains_key(&(idx as u32)) {
                    return false;
                }
            }
        }
        if !self.instance_smasks.is_empty() {
            for idx in start..end {
                if self.instance_smasks.get(idx).copied().unwrap_or(u16::MAX) != u16::MAX {
                    return false;
                }
            }
        }

        // Snapshot source instances and transforms before appending so indices remain immutable.
        let src_insts: Vec<PrimitiveInstance> = self.instances.as_slice()[start..end].to_vec();
        let inv_sx = self.viewport.bbox_inv_scale[0];
        let inv_sy = self.viewport.bbox_inv_scale[1];

        for mut inst in src_insts {
            // Re-project tight device AABB by delta_fwd
            let r_old = RectF32::new(
                inst.bbox_q12_4[0] as f32 * inv_sx,
                inst.bbox_q12_4[1] as f32 * inv_sy,
                inst.bbox_q12_4[2] as f32 * inv_sx,
                inst.bbox_q12_4[3] as f32 * inv_sy,
            );
            let r_new = delta_fwd.transform_rect(r_old);
            let Some(new_bbox) = self.quantize_clipped_bbox(r_new, scissor) else {
                continue;
            };
            inst.bbox_q12_4 = new_bbox;

            // Compose TransformEntry: local = orig_inv * delta_inv * p_new
            if let Some(&orig_t) = self.transforms.as_slice().get(inst.inv_ctm_idx as usize) {
                if inst.kind() == Some(PrimKind::SdfLineCapsule) {
                    // Preserve segment length & half-width scale under isotropic delta
                    let orig_aff = Affine2D(orig_t.m);
                    let composed = orig_aff.pre_concat(delta_inv);
                    let s = delta_fwd.isotropic_scale().max(1e-5);
                    let new_idx = self.push_transform(TransformEntry {
                        m: composed.0,
                        px_scale: [orig_t.px_scale[0] * s, orig_t.px_scale[1] * s],
                    });
                    inst.inv_ctm_idx = new_idx;
                } else {
                    let orig_aff = Affine2D(orig_t.m);
                    let composed = orig_aff.pre_concat(delta_inv);
                    let new_idx = self.push_transform(TransformEntry::from_inv_affine(composed));
                    inst.inv_ctm_idx = new_idx;
                }
            }
            self.push_instance(inst);
        }
        self.form_template_hits += 1;
        true
    }
}
