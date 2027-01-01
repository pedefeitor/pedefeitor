//! Full PDF Page -> `TransducedPage` Zero-IR Transducer (`pedefeitor_transduce::page`).
//!
//! Streams `/Contents` directly through `64 KiB` `L1InflateStream` (zero full-stream heap
//! materialization!) after issuing Darwin `MADV_WILLNEED` stream extent prefetching, resolving:
//! - `/Font` (TrueType, OpenType, CFF, Type 1, CIDFontType0/2, Type 3 `/CharProcs`, Standard 14)
//! - `/XObject` (`/Form` with template instancing & cycle/depth guards + `/Group` transparency,
//!   `/Image` with target-DPI `decode_jpeg_scaled` & 1-bpp `decode_bilevel_bitplane`)
//! - `/ExtGState` (`ca`, `CA`, `BM`, `/SMask`, `/LW`, `/LC`, `/LJ`, `/ML`, `/D`)
//! - `/ColorSpace` (`Device*`, `CalGray`, `CalRGB`, `Lab`, `ICCBased`, `Indexed`, `Separation`, `DeviceN`)
//! - `/Shading` (Axial / Radial LUTs + Type 2 Shading Patterns) and `/Pattern` (Type 1 Tiling)
//! - `/Annots` (`/AP /N` normal appearance streams) and `/OCProperties`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use bumpalo::Bump;
use pedefeitor_codec::{
    BilevelSource, CcittParams, FilterKind, FilterSpec, L1InflateStream, PredictorConfig,
    StreamFilterMode, StreamingImageRowReader, decode_bilevel_bitplane, decode_filter_chain,
    decode_jpeg_scaled_with_transform, decode_jpx_with_options,
};
#[cfg(not(target_arch = "wasm32"))]
use pedefeitor_codec::{
    PARALLEL_DEFLATE_THRESHOLD, decode_ascii_hex, decode_ascii85, decode_flate,
    decompress_zlib_parallel_chunks, decompress_zlib_parallel_high_ratio, png_sub_row_into,
};
use pedefeitor_core::{
    Affine2D, Affine2DF64, Atom, ObjId, PageAlignedSlab, PaintShadingRecord, PdfBlendMode,
    PdfError, RectF32, Result, ScissorRect, ShadingColorEntry, TransformEntry, lookup_static_atom,
    paint_kind,
};
use pedefeitor_glyph::{
    BandCurveAtlas, CjkFallbackOrdering, FontLoadSpec, LoadedFont, SimpleEncodingKind, Type0CMap,
    parse_type0_cmap_stream,
};
use pedefeitor_parse::{
    DictRef, ObjStmCache, PageEntry, ParseArena, PdfDocument, RawVal, StreamDecompressor,
    StreamMeta, extract_filters_and_parms, prefetch_stream_extents,
};
use smallvec::SmallVec;

use crate::cjk_cmap::{
    CjkOrdering, PredefinedCMap, adobe_cid_to_unicode, infer_cjk_ordering_from_cmap_name,
    infer_cjk_ordering_from_font_name, load_predefined_adobe_cmap,
};
use crate::color::{
    ColorSpace, cmyk_to_srgb, cmyk_to_srgb_u8, cmyk8_slice_to_rgba8, srgb_f32_to_u8,
};
use crate::cpu_render::render_transduced_page_cpu;
use crate::function::{PdfFunction, PsProgram, unpack_sampled_table};
use crate::mesh::{
    MeshColorMap, decode_gouraud_type4, decode_gouraud_type5, rasterize_mesh_triangles,
    rasterize_wide_gouraud_type4, rasterize_wide_gouraud_type5, stream_rasterize_gouraud_type5,
    stream_rasterize_patch_mesh_type6_7,
};
use crate::path_emit::{pack_fill_color, pack_stroke_color};
use crate::scene::{
    CodecStreamDecompressor, DocumentMediaCache, FormTemplate, SoftMaskBuffer, TilingPatternData,
    TransducedImage, TransducedPage, Type3CachedGlyph,
};
use crate::state::{
    ActivePattern, GraphicsState, LineCap, LineJoin, blend_mode_from_atom, is_none_color_space,
};
use crate::std14_widths::standard14_width_encoded;
#[cfg(not(target_arch = "wasm32"))]
use crate::stream::transduce_content_slice;
use crate::stream::{
    StreamTransduceState, TextClipAccum, TransduceOperand, TransduceResources, transduce_l1_stream,
};

/// Compute output page pixel dimensions `(width_px, height_px)` for a `PageEntry` at `dpi`.
pub fn page_pixel_dimensions(doc: &PdfDocument<'_>, page: &PageEntry, dpi: f32) -> (u32, u32) {
    let dec = CodecStreamDecompressor;
    let bump = Bump::new();
    let mut arena = ParseArena::new(&bump);
    let mut cache = ObjStmCache::new();
    let box_rect = page
        .crop_box
        .map(|cb| cb.intersect(page.media_box))
        .filter(|r| !r.is_empty())
        .unwrap_or(page.media_box);
    let user_unit = doc
        .load_object(page.obj_id, &mut arena, &mut cache, &dec)
        .ok()
        .and_then(RawVal::as_dict)
        .and_then(|d| {
            doc.dict_get_resolved(d, Atom::USER_UNIT, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
        })
        .and_then(RawVal::as_f64)
        .filter(|&u| u.is_finite() && u > 0.0)
        .unwrap_or(1.0);
    let zoom = ((dpi as f64 / 72.0) * user_unit).max(1e-9);
    let rot = page.rotate.rem_euclid(360);
    let (raw_w, raw_h) = if rot == 90 || rot == 270 {
        (box_rect.height() as f64, box_rect.width() as f64)
    } else {
        (box_rect.width() as f64, box_rect.height() as f64)
    };
    (
        (raw_w * zoom).ceil().max(1.0) as u32,
        (raw_h * zoom).ceil().max(1.0) as u32,
    )
}

enum AxialRadialPaint {
    Analytical {
        paint_idx: u32,
        sh_bbox: Option<[f32; 4]>,
    },
    ExactImage {
        paint_idx: u32,
        fwd_img: Affine2D,
        dev_box: RectF32,
    },
}

/// Build the initial PDF user-space -> top-down device-pixel CTM honoring `/CropBox` & `/Rotate`.
pub fn build_page_ctm(box_rect: RectF32, rotate_deg: i32, zoom: f64) -> Affine2DF64 {
    let x0 = box_rect.x0 as f64;
    let y0 = box_rect.y0 as f64;
    let x1 = box_rect.x1 as f64;
    let y1 = box_rect.y1 as f64;
    let w = (x1 - x0).max(1e-6);
    let h = (y1 - y0).max(1e-6);
    match rotate_deg.rem_euclid(360) {
        90 => Affine2DF64::new(0.0, zoom, zoom, 0.0, -y0 * zoom, -x0 * zoom),
        180 => Affine2DF64::new(-zoom, 0.0, 0.0, zoom, (x0 + w) * zoom, -y0 * zoom),
        270 => Affine2DF64::new(0.0, -zoom, -zoom, 0.0, (y0 + h) * zoom, (x0 + w) * zoom),
        _ => Affine2DF64::new(zoom, 0.0, 0.0, -zoom, -x0 * zoom, (y0 + h) * zoom),
    }
}

/// Transduce PDF page `page_idx` (`0`-indexed) at `dpi` directly into `TransducedPage` (`Zero-IR`!).
pub fn transduce_page(
    doc: &PdfDocument<'_>,
    page_idx: usize,
    dpi: f32,
    atlas: &BandCurveAtlas,
) -> Result<TransducedPage> {
    let dec = CodecStreamDecompressor;
    let pages = doc.collect_pages(&dec)?;
    let page = pages.get(page_idx).ok_or(PdfError::PageOutOfRange {
        page: page_idx,
        count: pages.len(),
    })?;
    transduce_page_entry(doc, page, dpi, atlas)
}

/// Transduce an already-collected `PageEntry` at `dpi` directly into `TransducedPage`.
#[profiling::function]
pub fn transduce_page_entry(
    doc: &PdfDocument<'_>,
    page: &PageEntry,
    dpi: f32,
    atlas: &BandCurveAtlas,
) -> Result<TransducedPage> {
    transduce_page_entry_with_cache(doc, page, dpi, atlas, None)
}

/// Transduce an already-collected `PageEntry` at `dpi` directly into `TransducedPage`,
/// optionally sharing decoded `/Image` XObjects across pages of the same document via
/// `media_cache` (zero pixel copies via `Arc<PageAlignedSlab<u8>>`).
#[profiling::function]
pub fn transduce_page_entry_with_cache(
    doc: &PdfDocument<'_>,
    page: &PageEntry,
    dpi: f32,
    atlas: &BandCurveAtlas,
    media_cache: Option<&DocumentMediaCache>,
) -> Result<TransducedPage> {
    let mut pt_out = (0.0f64, 0.0f64);
    transduce_page_entry_inner(
        doc,
        page,
        Some(dpi),
        None,
        &mut pt_out,
        atlas,
        media_cache,
        false,
    )
}

/// Transduce an already-collected `PageEntry` scaled in exact `f64` so its longest side equals
/// `side_px` pixels (avoiding `f32` DPI drift or `.ceil()` off-by-1 rounding mismatches),
/// returning `(TransducedPage, w_pt, h_pt)`.
#[profiling::function]
pub fn transduce_page_entry_for_side_px_with_cache(
    doc: &PdfDocument<'_>,
    page: &PageEntry,
    side_px: u32,
    atlas: &BandCurveAtlas,
    media_cache: Option<&DocumentMediaCache>,
) -> Result<(TransducedPage, f64, f64)> {
    transduce_page_entry_for_side_px_with_cache_target(
        doc,
        page,
        side_px,
        atlas,
        media_cache,
        false,
    )
}

/// Like [`transduce_page_entry_for_side_px_with_cache`], with an explicit `prefer_cpu_direct_paths`
/// hint for CPU-rasterized scenes so large vector paths route directly to exact `f32` `SparseTileCov`.
#[profiling::function]
pub fn transduce_page_entry_for_side_px_with_cache_target(
    doc: &PdfDocument<'_>,
    page: &PageEntry,
    side_px: u32,
    atlas: &BandCurveAtlas,
    media_cache: Option<&DocumentMediaCache>,
    prefer_cpu_direct_paths: bool,
) -> Result<(TransducedPage, f64, f64)> {
    let mut pt_out = (0.0f64, 0.0f64);
    let tp = transduce_page_entry_inner(
        doc,
        page,
        None,
        Some(side_px.max(1)),
        &mut pt_out,
        atlas,
        media_cache,
        prefer_cpu_direct_paths,
    )?;
    Ok((tp, pt_out.0, pt_out.1))
}

#[allow(clippy::too_many_arguments)]
fn transduce_page_entry_inner(
    doc: &PdfDocument<'_>,
    page: &PageEntry,
    dpi_opt: Option<f32>,
    side_px_opt: Option<u32>,
    pt_out: &mut (f64, f64),
    atlas: &BandCurveAtlas,
    media_cache: Option<&DocumentMediaCache>,
    prefer_cpu_direct_paths: bool,
) -> Result<TransducedPage> {
    #[cfg(not(target_arch = "wasm32"))]
    let t_page_start = std::time::Instant::now();
    let hits_before = atlas.hits();
    let misses_before = atlas.misses();
    let compile_ns_before = atlas.compile_ns();

    let local_media_cache;
    let effective_media_cache: &DocumentMediaCache = if let Some(mc) = media_cache {
        mc
    } else {
        local_media_cache = DocumentMediaCache::new();
        &local_media_cache
    };

    let dec = CodecStreamDecompressor;
    let bump = Bump::new();
    let mut arena = ParseArena::new(&bump);
    let mut cache = ObjStmCache::new();

    let box_rect = page
        .crop_box
        .map(|cb| cb.intersect(page.media_box))
        .filter(|r| !r.is_empty())
        .unwrap_or(page.media_box);

    let page_obj = doc.load_object(page.obj_id, &mut arena, &mut cache, &dec)?;
    let page_dict = page_obj.as_dict().ok_or(PdfError::MissingObject {
        id: page.obj_id.0,
        context: "page object is not a dict",
    })?;

    let user_unit = doc
        .dict_get_resolved(page_dict, Atom::USER_UNIT, &mut arena, &mut cache, &dec)?
        .and_then(RawVal::as_f64)
        .filter(|&u| u.is_finite() && u > 0.0)
        .unwrap_or(1.0);

    let rot = page.rotate.rem_euclid(360);
    let (raw_w, raw_h) = if rot == 90 || rot == 270 {
        (box_rect.height() as f64, box_rect.width() as f64)
    } else {
        (box_rect.width() as f64, box_rect.height() as f64)
    };
    let (zoom, page_w, page_h) = if let Some(side_px) = side_px_opt {
        let w_pt = (raw_w * user_unit).max(1e-3);
        let h_pt = (raw_h * user_unit).max(1e-3);
        *pt_out = (w_pt.max(1.0), h_pt.max(1.0));
        let max_raw = raw_w.max(raw_h).max(1e-3);
        let z = (side_px as f64) / max_raw;
        let pw = (raw_w * z).round().max(1.0) as u32;
        let ph = (raw_h * z).round().max(1.0) as u32;
        (z, pw, ph)
    } else {
        let dpi = dpi_opt.unwrap_or(72.0) as f64;
        let z = ((dpi / 72.0) * user_unit).max(1e-9);
        *pt_out = ((raw_w * user_unit).max(1.0), (raw_h * user_unit).max(1.0));
        let pw = (raw_w * z).ceil().max(1.0) as u32;
        let ph = (raw_h * z).ceil().max(1.0) as u32;
        (z, pw, ph)
    };
    doc.limits.check_page_pixels(page_w, page_h)?;

    let base_ctm = build_page_ctm(box_rect, rot, zoom);
    let res_dict = resolve_resources_dict(
        doc,
        page_dict,
        page.resources_owner,
        &mut arena,
        &mut cache,
        &dec,
    )?;

    // Collect content stream descriptors + raw file extents for Darwin `MADV_WILLNEED` prefetching!
    let content_metas = collect_content_stream_metas(doc, page_dict, &mut arena, &mut cache, &dec)?;
    if !content_metas.is_empty() {
        let extents: Vec<(u64, u64)> = content_metas
            .iter()
            .filter(|(m, _)| m.buf_id == 0)
            .map(|(m, _)| (m.data_offset, m.data_len))
            .collect();
        if !extents.is_empty() {
            let _ = prefetch_stream_extents(doc.data, &extents);
        }
    }

    let annots = collect_page_annotations(doc, page_dict, &mut arena, &mut cache, &dec);
    let oc = Arc::new(parse_oc_properties(doc, &mut arena, &mut cache, &dec));
    let fallback_res_owner = Some((page.resources_owner.unwrap_or(page.obj_id), false));

    let mut out_page = TransducedPage::new(page_w, page_h);
    out_page.prefer_cpu_direct_paths = prefer_cpu_direct_paths;
    out_page.max_page_scene_bytes = doc.limits.max_page_scene_bytes;
    let initial_gs = GraphicsState::initial(base_ctm, page_w, page_h);

    let ctx = PageTransducerCtx {
        doc,
        arena: RefCell::new(arena),
        cache: RefCell::new(cache),
        resources: res_dict,
        fallback_res_owner,
        page_base_ctm: Cell::new(base_ctm),
        depth: 0,
        active_forms: SmallVec::new(),
        active_type3: SmallVec::new(),
        pattern_for_avg: false,
        pattern_screen_scale: 1.0,
        exact_blend_dag: false,
        oc,
        fonts: RefCell::new(Vec::new()),
        font_name_map: RefCell::new(HashMap::new()),
        form_templates: RefCell::new(HashMap::new()),
        form_meta_cache: RefCell::new(HashMap::new()),
        image_cache: RefCell::new(HashMap::new()),
        doc_media_cache: Some(effective_media_cache),
        cs_cache: RefCell::new(HashMap::new()),
        default_device_cs: RefCell::new(None),
        xobject_kind_cache: RefCell::new(HashMap::new()),
        smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
        tiling_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
        form_calls: std::rc::Rc::new(Cell::new(0)),
        ops_executed: std::rc::Rc::new(Cell::new(0)),
        inline_tiling_visits: std::rc::Rc::new(RefCell::new(HashMap::new())),
    };

    // Stage 2 Parallel Asset Decompression DAG: when a page references `>= 2` uncached `/Image`
    // XObjects, decode them concurrently across `EnginePools` before streaming.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let media_area = (page.media_box.width() as f64 * page.media_box.height() as f64).max(1e-3);
        let crop_area = (box_rect.width() as f64 * box_rect.height() as f64).max(0.0);
        let is_strict_cropped = crop_area < media_area * 0.75;
        ctx.prefetch_page_images_parallel(page_w, page_h, is_strict_cropped);
        ctx.prefetch_page_fonts_parallel();
    }

    // Stream `/Contents` directly through `L1InflateStream` (`64 KiB` L1d ring buffer —
    // ZERO full-stream `Vec<u8>` allocation for single Flate/uncompressed streams!).
    // When `/Contents` is an array of multiple streams, concatenate them with `\n` separators
    // so tokens/operands split across stream boundaries parse seamlessly.
    let mut stream_state = StreamTransduceState::new(initial_gs.clone());
    if content_metas.len() == 1 {
        let (meta, obj_id) = content_metas[0];
        stream_content_meta_into_page(
            doc,
            meta,
            obj_id,
            &mut stream_state,
            &ctx,
            atlas,
            &mut out_page,
        )?;
    } else if content_metas.len() > 1 {
        // O(1)-RAM chained L1d streaming path for multi-stream `/Contents [...]` arrays,
        // supporting Raw, Flate, RunLength, ASCII85(+Flate), and ASCIIHex(+Flate) segments,
        // while dispatching individual `>= PARALLEL_DEFLATE_THRESHOLD` segments through the
        // multi-core parallel content transducer whenever the state boundary is clean.
        let mut chain_segs: Vec<(&[u8], StreamFilterMode, usize)> =
            Vec::with_capacity(content_metas.len());
        let mut total_raw_bytes = 0usize;
        let mut can_chain = true;
        {
            let mut arena = ctx.arena.borrow_mut();
            let mut cache = ctx.cache.borrow_mut();
            let dec = CodecStreamDecompressor;
            let mut filter_cache: HashMap<u32, Option<StreamFilterMode>> = HashMap::new();
            for (seg_idx, &(meta, oid)) in content_metas.iter().enumerate() {
                if meta.buf_id != 0 {
                    can_chain = false;
                    break;
                }
                let mode_opt = if let Some(id) = oid
                    && let Some(&cached) = filter_cache.get(&id.0)
                {
                    cached
                } else {
                    let res =
                        extract_filters_and_parms(doc, meta.dict, &mut arena, &mut cache, &dec)
                            .ok()
                            .and_then(|(filters, parms)| {
                                classify_stream_filter_mode(&filters, &parms)
                            });
                    if let Some(id) = oid {
                        filter_cache.insert(id.0, res);
                    }
                    res
                };
                let Some(mode) = mode_opt else {
                    can_chain = false;
                    break;
                };
                let start = meta.data_offset as usize;
                let Some(end) = start.checked_add(meta.data_len as usize) else {
                    can_chain = false;
                    break;
                };
                let Some(slice) = doc.data.get(start..end) else {
                    can_chain = false;
                    break;
                };
                total_raw_bytes = total_raw_bytes.saturating_add(slice.len());
                chain_segs.push((slice, mode, seg_idx));
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let has_giant_seg = can_chain
            && chain_segs.iter().any(|&(slice, mode, _)| {
                slice.len() >= PARALLEL_DEFLATE_THRESHOLD
                    && matches!(
                        mode,
                        StreamFilterMode::Flate
                            | StreamFilterMode::Ascii85Flate
                            | StreamFilterMode::AsciiHexFlate
                    )
            });
        #[cfg(target_arch = "wasm32")]
        let has_giant_seg = false;

        if has_giant_seg {
            #[cfg(target_pointer_width = "64")]
            const MAX_STREAMING_RING_BYTES: usize = 4 * 1024 * 1024 * 1024;
            #[cfg(not(target_pointer_width = "64"))]
            const MAX_STREAMING_RING_BYTES: usize = 512 * 1024 * 1024;
            let mut batch_start = 0usize;
            for i in 0..chain_segs.len() {
                let orig_idx = chain_segs[i].2;
                #[cfg(not(target_arch = "wasm32"))]
                let (slice, mode, _) = chain_segs[i];
                #[cfg(not(target_arch = "wasm32"))]
                let is_giant = slice.len() >= PARALLEL_DEFLATE_THRESHOLD
                    && matches!(
                        mode,
                        StreamFilterMode::Flate
                            | StreamFilterMode::Ascii85Flate
                            | StreamFilterMode::AsciiHexFlate
                    );
                #[cfg(target_arch = "wasm32")]
                let is_giant = false;

                if is_giant {
                    if batch_start < i {
                        let sub: Vec<(&[u8], StreamFilterMode)> = chain_segs[batch_start..i]
                            .iter()
                            .map(|&(s, m, _)| (s, m))
                            .collect();
                        let sub_raw: usize = sub.iter().map(|(s, _)| s.len()).sum();
                        let cap = (sub_raw.saturating_mul(1032))
                            .max(doc.limits.max_stream_bytes)
                            .min(MAX_STREAMING_RING_BYTES);
                        let mut ring = L1InflateStream::new_chained_modes(sub, cap);
                        match transduce_l1_stream(
                            &mut ring,
                            &mut stream_state,
                            &ctx,
                            atlas,
                            &mut out_page,
                            &doc.limits,
                        ) {
                            Ok(()) | Err(PdfError::Codec { .. }) => {}
                            Err(e) => return Err(e),
                        }
                    }
                    let (meta, obj_id) = content_metas[orig_idx];
                    stream_content_meta_into_page(
                        doc,
                        meta,
                        obj_id,
                        &mut stream_state,
                        &ctx,
                        atlas,
                        &mut out_page,
                    )?;
                    batch_start = i + 1;
                }
            }
            if batch_start < chain_segs.len() {
                let sub: Vec<(&[u8], StreamFilterMode)> = chain_segs[batch_start..]
                    .iter()
                    .map(|&(s, m, _)| (s, m))
                    .collect();
                let sub_raw: usize = sub.iter().map(|(s, _)| s.len()).sum();
                let cap = (sub_raw.saturating_mul(1032))
                    .max(doc.limits.max_stream_bytes)
                    .min(MAX_STREAMING_RING_BYTES);
                let mut ring = L1InflateStream::new_chained_modes(sub, cap);
                match transduce_l1_stream(
                    &mut ring,
                    &mut stream_state,
                    &ctx,
                    atlas,
                    &mut out_page,
                    &doc.limits,
                ) {
                    Ok(()) | Err(PdfError::Codec { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
        } else if can_chain && (total_raw_bytes >= 65_536 || content_metas.len() >= 16) {
            // Streaming L1d ring uses O(1) RAM (64 KiB): allow up to 4 GiB on 64-bit targets
            // (512 MiB on 32-bit targets like wasm32), bounded by DEFLATE's 1032× max ratio.
            #[cfg(target_pointer_width = "64")]
            const MAX_STREAMING_RING_BYTES: usize = 4 * 1024 * 1024 * 1024;
            #[cfg(not(target_pointer_width = "64"))]
            const MAX_STREAMING_RING_BYTES: usize = 512 * 1024 * 1024;
            let stream_cap = (total_raw_bytes.saturating_mul(1032))
                .max(doc.limits.max_stream_bytes)
                .min(MAX_STREAMING_RING_BYTES);
            let segs = chain_segs.into_iter().map(|(s, m, _)| (s, m)).collect();
            let mut ring = L1InflateStream::new_chained_modes(segs, stream_cap);
            match transduce_l1_stream(
                &mut ring,
                &mut stream_state,
                &ctx,
                atlas,
                &mut out_page,
                &doc.limits,
            ) {
                Ok(()) | Err(PdfError::Codec { .. }) => {}
                Err(e) => return Err(e),
            }
        } else {
            let max_total = doc.limits.max_stream_bytes;
            let mut joined = Vec::new();
            for (i, (meta, obj_id)) in content_metas.iter().enumerate() {
                if let Ok(chunk) = ctx.decode_stream_obj(*meta, *obj_id) {
                    if joined.len().saturating_add(chunk.len()).saturating_add(1) > max_total {
                        return Err(PdfError::LimitExceeded("max_stream_bytes"));
                    }
                    if i > 0 {
                        joined.push(b'\n');
                    }
                    joined.extend_from_slice(&chunk);
                }
            }
            let mut ring = L1InflateStream::new_raw(&joined);
            transduce_l1_stream(
                &mut ring,
                &mut stream_state,
                &ctx,
                atlas,
                &mut out_page,
                &doc.limits,
            )?;
        }
    }
    stream_state.finish(&mut out_page);

    // Transduce normal annotation appearances (`/Annots -> /AP /N`) on top of page content
    for (annot_rect, ap_form_id) in annots {
        let _ = ctx.render_form_obj(
            ap_form_id,
            Some(annot_rect),
            &initial_gs,
            atlas,
            &mut out_page,
        );
    }

    out_page.slug_atlas_hits = atlas.hits().saturating_sub(hits_before);
    out_page.slug_atlas_misses = atlas.misses().saturating_sub(misses_before);
    out_page.slug_band_compile_ns = atlas.compile_ns().saturating_sub(compile_ns_before);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let total_ns = t_page_start.elapsed().as_nanos() as u64;
        out_page.ring_inflate_transduce_ns = total_ns.saturating_sub(
            out_page
                .slug_band_compile_ns
                .saturating_add(out_page.media_decode_ns),
        );
    }

    Ok(out_page)
}

/// True when `state` is at a clean statement boundary compatible with multi-core parallel
/// giant-stream transduction (including inside outer `q` / clip frames without active groups,
/// soft masks, or patterns).
#[cfg(not(target_arch = "wasm32"))]
fn can_run_parallel_giant(state: &StreamTransduceState) -> bool {
    // A path may continue across /Contents streams. The span executor consumes
    // slices serially until is_state_parallel_clean observes an empty path.
    // Requiring it here would serialize inflation and every subsequent span.
    state.operands.is_empty()
        && state.pending_clip.is_none()
        && state.oc_hidden_depth == 0
        && !state.text_clip.active
        && state.gs.group_slot == 0
        && !state.gs.in_knockout_group
        && state.gs.smask_idx.is_none()
        && state.gs.soft_mask.is_none()
        && state.gs.fill_pattern.is_none()
        && state.gs.stroke_pattern.is_none()
        && state.stack.iter().all(|f| {
            f.group_slot == 0
                && !f.in_knockout_group
                && f.smask_idx.is_none()
                && f.soft_mask.is_none()
                && f.fill_pattern.is_none()
                && f.stroke_pattern.is_none()
        })
}

/// Stream one PDF content stream object directly through `L1InflateStream` (`64 KiB` L1d ring)
/// into `out_page` without allocating a full decompressed `Vec<u8>`!
#[profiling::function]
fn stream_content_meta_into_page(
    doc: &PdfDocument<'_>,
    meta: StreamMeta,
    _obj_id: Option<ObjId>,
    state: &mut StreamTransduceState,
    ctx: &PageTransducerCtx<'_, '_>,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) -> Result<()> {
    let (filters, parms) = {
        let mut arena = ctx.arena.borrow_mut();
        let mut cache = ctx.cache.borrow_mut();
        let dec = CodecStreamDecompressor;
        extract_filters_and_parms(doc, meta.dict, &mut arena, &mut cache, &dec)?
    };

    // Zero-copy slice into main mmap buffer when `meta.buf_id == 0` (the 99.9% case!),
    // avoiding ANY clone of the raw compressed stream before feeding `L1InflateStream`!
    let extra_owned;
    let raw_slice: &[u8] = if meta.buf_id == 0 {
        let start = meta.data_offset as usize;
        let end = start
            .checked_add(meta.data_len as usize)
            .ok_or(PdfError::Syntax {
                offset: start,
                msg: "stream range overflow",
            })?;
        doc.data.get(start..end).ok_or(PdfError::Syntax {
            offset: start,
            msg: "stream range out of bounds",
        })?
    } else {
        let arena = ctx.arena.borrow();
        extra_owned = arena.resolve_stream(doc.data, meta)?.to_vec();
        &extra_owned
    };

    // Note: `pedefeitor-parse` already decrypts encrypted streams into `arena.extra_bufs` (`buf_id != 0`)
    // inside `load_object`, so `raw_slice` is already plaintext — never double-decrypt!
    let effective_raw: &[u8] = raw_slice;

    let stream_mode = classify_stream_filter_mode(&filters, &parms);
    #[cfg(target_pointer_width = "64")]
    const MAX_STREAMING_RING_BYTES: usize = 4 * 1024 * 1024 * 1024;
    #[cfg(not(target_pointer_width = "64"))]
    const MAX_STREAMING_RING_BYTES: usize = 512 * 1024 * 1024;

    let res = match stream_mode {
        Some(StreamFilterMode::Raw) => {
            #[cfg(not(target_arch = "wasm32"))]
            if effective_raw.len() >= 4 * 1024 * 1024 && can_run_parallel_giant(state) {
                match crate::parallel_giant::transduce_parallel_giant_raw(
                    effective_raw,
                    state,
                    ctx,
                    atlas,
                    page,
                    &doc.limits,
                ) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => return Err(e),
                }
            }
            let mut ring = L1InflateStream::new_raw(effective_raw);
            transduce_l1_stream(&mut ring, state, ctx, atlas, page, &doc.limits)
        }
        Some(
            mode @ (StreamFilterMode::Flate
            | StreamFilterMode::Ascii85Flate
            | StreamFilterMode::AsciiHexFlate),
        ) => {
            // For `[/ASCII85Decode /FlateDecode]` or `[/ASCIIHexDecode /FlateDecode]` streams
            // large enough for parallel DEFLATE, peel the outer ASCII layer into compact
            // compressed zlib bytes so the multi-core parallel transducer can run directly.
            #[cfg(not(target_arch = "wasm32"))]
            let decoded_outer_flate: Option<Vec<u8>> = match mode {
                StreamFilterMode::Ascii85Flate
                    if effective_raw.len() >= PARALLEL_DEFLATE_THRESHOLD
                        && can_run_parallel_giant(state) =>
                {
                    decode_ascii85(effective_raw, doc.limits.max_stream_bytes).ok()
                }
                StreamFilterMode::AsciiHexFlate
                    if effective_raw.len() >= PARALLEL_DEFLATE_THRESHOLD
                        && can_run_parallel_giant(state) =>
                {
                    decode_ascii_hex(effective_raw, doc.limits.max_stream_bytes).ok()
                }
                _ => None,
            };
            #[cfg(target_arch = "wasm32")]
            let decoded_outer_flate: Option<Vec<u8>> = None;

            let flate_slice_opt: Option<&[u8]> = if matches!(mode, StreamFilterMode::Flate) {
                Some(effective_raw)
            } else {
                decoded_outer_flate.as_deref()
            };

            #[cfg(not(target_arch = "wasm32"))]
            if let Some(flate_raw) = flate_slice_opt {
                const PARALLEL_PREFIX_SUM_COMPRESSED_MIN: usize = 65_536;
                if flate_raw.len() >= PARALLEL_DEFLATE_THRESHOLD && can_run_parallel_giant(state) {
                    let par_cap = (flate_raw.len().saturating_mul(128))
                        .max(doc.limits.max_stream_bytes)
                        .min(1024 * 1024 * 1024);
                    if let Ok(Some(mut inflated)) =
                        decompress_zlib_parallel_chunks(flate_raw, par_cap)
                    {
                        let res = crate::parallel_giant::transduce_parallel_giant_chunks(
                            &mut inflated.chunks,
                            state,
                            ctx,
                            atlas,
                            page,
                            &doc.limits,
                        );
                        // Single-syscall `munmap()` of the contiguous `MADV_HUGEPAGE` slab.
                        drop(inflated);
                        match res {
                            Ok(true) => return Ok(()),
                            Ok(false) => {}
                            Err(e) => return Err(e),
                        }
                    }
                }
                if matches!(mode, StreamFilterMode::Flate)
                    && flate_raw.len() >= PARALLEL_PREFIX_SUM_COMPRESSED_MIN
                    && flate_raw.len() < PARALLEL_DEFLATE_THRESHOLD
                    && state.operands.is_empty()
                    && state.stack.is_empty()
                    && state.path.is_empty()
                    && state.pending_clip.is_none()
                    && state.oc_hidden_depth == 0
                {
                    // Cap eager parallel-prefix inflate at 64 MiB so very high-ratio streams
                    // flow directly through the O(1)-RAM L1d streaming ring without wasting RAM.
                    let eager_cap = doc.limits.max_stream_bytes.min(64 * 1024 * 1024);
                    let specs = build_filter_specs_simple(&filters, &parms);
                    match decode_filter_chain(flate_raw, &specs, None, eager_cap) {
                        Ok(u) => {
                            return transduce_content_slice(
                                &u,
                                state.gs.clone(),
                                ctx,
                                atlas,
                                page,
                                &doc.limits,
                            );
                        }
                        Err(PdfError::Codec { .. }) => return Ok(()),
                        Err(PdfError::LimitExceeded("max_stream_bytes")) => {}
                        Err(e) => return Err(e),
                    }
                }
            }
            let stream_cap = (effective_raw.len().saturating_mul(1032))
                .max(doc.limits.max_stream_bytes)
                .min(MAX_STREAMING_RING_BYTES);
            if let Some(flate_raw) = flate_slice_opt {
                let mut ring = L1InflateStream::new_flate(flate_raw, stream_cap);
                transduce_l1_stream(&mut ring, state, ctx, atlas, page, &doc.limits)
            } else {
                let mut ring = L1InflateStream::new_stream_mode(effective_raw, mode, stream_cap);
                transduce_l1_stream(&mut ring, state, ctx, atlas, page, &doc.limits)
            }
        }
        Some(
            mode @ (StreamFilterMode::RunLength
            | StreamFilterMode::Ascii85
            | StreamFilterMode::AsciiHex),
        ) => {
            let stream_cap = (effective_raw.len().saturating_mul(128))
                .max(doc.limits.max_stream_bytes)
                .min(MAX_STREAMING_RING_BYTES);
            let mut ring = L1InflateStream::new_stream_mode(effective_raw, mode, stream_cap);
            transduce_l1_stream(&mut ring, state, ctx, atlas, page, &doc.limits)
        }
        None => {
            let specs = build_filter_specs_simple(&filters, &parms);
            match decode_filter_chain(effective_raw, &specs, None, doc.limits.max_stream_bytes) {
                Ok(decoded) => {
                    let mut ring = L1InflateStream::new_raw(&decoded);
                    transduce_l1_stream(&mut ring, state, ctx, atlas, page, &doc.limits)
                }
                Err(PdfError::Codec { .. }) => Ok(()),
                Err(e) => Err(e),
            }
        }
    };
    // Tolerate undecodable/corrupt page content streams while propagating `LimitExceeded` guards.
    match res {
        Ok(()) | Err(PdfError::Codec { .. }) => Ok(()),
        Err(e) => Err(e),
    }
}

fn classify_stream_filter_mode(
    filters: &[Atom],
    parms: &pedefeitor_parse::PredictorParams,
) -> Option<StreamFilterMode> {
    match filters {
        [] => Some(StreamFilterMode::Raw),
        [a] if matches!(*a, Atom::FLATE_DECODE | Atom::FL) && parms.predictor <= 1 => {
            Some(StreamFilterMode::Flate)
        }
        [a] if matches!(*a, Atom::RUN_LENGTH_DECODE | Atom::RL) => {
            Some(StreamFilterMode::RunLength)
        }
        [a] if matches!(*a, Atom::ASCII85_DECODE | Atom::A85) => Some(StreamFilterMode::Ascii85),
        [a] if matches!(*a, Atom::ASCII_HEX_DECODE | Atom::AHX) => Some(StreamFilterMode::AsciiHex),
        [a, b]
            if matches!(*a, Atom::ASCII85_DECODE | Atom::A85)
                && matches!(*b, Atom::FLATE_DECODE | Atom::FL)
                && parms.predictor <= 1 =>
        {
            Some(StreamFilterMode::Ascii85Flate)
        }
        [a, b]
            if matches!(*a, Atom::ASCII_HEX_DECODE | Atom::AHX)
                && matches!(*b, Atom::FLATE_DECODE | Atom::FL)
                && parms.predictor <= 1 =>
        {
            Some(StreamFilterMode::AsciiHexFlate)
        }
        _ => None,
    }
}

fn build_filter_specs_simple(
    filters: &[Atom],
    parms: &pedefeitor_parse::PredictorParams,
) -> Vec<FilterSpec> {
    let mut specs = Vec::with_capacity(filters.len());
    for &a in filters {
        if let Some(kind) = FilterKind::from_atom(a) {
            let mut s = FilterSpec::simple(kind);
            s.predictor = PredictorConfig {
                predictor: parms.predictor.max(1),
                colors: parms.colors.max(1),
                bits_per_component: parms.bits_per_component.max(1),
                columns: parms.columns.max(1),
            };
            specs.push(s);
        }
    }
    specs
}

fn pairs_f32(flat: &[f32]) -> Vec<(f32, f32)> {
    flat.as_chunks::<2>()
        .0
        .iter()
        .map(|c| (c[0], c[1]))
        .collect()
}

/// Resolved font entry owned by `PageTransducerCtx`.
struct ResolvedFont {
    loaded: Arc<LoadedFont>,
    base_font: String,
    is_cid: bool,
    is_2byte: bool,
    is_vertical: bool,
    encoding: SimpleEncodingKind,
    diff_names: HashMap<u8, String>,
    predefined_cmap: PredefinedCMap,
    custom_cmap: Option<Arc<Type0CMap>>,
    first_char: u16,
    widths: Vec<f32>,
    cid_widths: HashMap<u16, f32>,
    /// Compact `/W` ranges `(c_first, c_last, w)` without truncation.
    cid_width_ranges: Vec<(u16, u16, f32)>,
    default_width: f32,
    missing_width: f32,
    has_missing_width: bool,
    /// CIDFont vertical defaults `/DW2 [vy, w1y]` (default `[880.0, -1000.0]`).
    dw2: [f32; 2],
    /// CIDFont vertical per-CID metrics `/W2`: `(c_first, c_last, w1y, vx, vy)`.
    cid_w2: Vec<(u16, u16, f32, f32, f32)>,
    type3: Option<Type3Data>,
}

struct Type3Data {
    font_matrix: Affine2DF64,
    char_procs: HashMap<u8, ObjId>,
    resources_obj: Option<ObjId>,
    /// Inline `/Resources` dictionary on an indirect Type 3 font object.
    font_obj_id: Option<ObjId>,
    /// `/Font` resource key name when the Type 3 font dictionary itself is inline in parent `/Resources`.
    parent_font_name: Option<Vec<u8>>,
}

impl ResolvedFont {
    /// Lookup vertical writing metrics `(w1y, vx, vy)` in 1/1000 em units (ISO 32000-1 §9.7.4.3).
    fn lookup_w2(&self, cid: u16) -> (f32, f32, f32) {
        for &(c0, c1, w1y, vx, vy) in &self.cid_w2 {
            if cid >= c0 && cid <= c1 {
                return (w1y, vx, vy);
            }
        }
        let w0 = self.glyph_advance_1000(cid);
        (self.dw2[1], w0 * 0.5, self.dw2[0])
    }

    fn glyph_advance_1000(&self, code: u16) -> f32 {
        if let Some(ref t3) = self.type3 {
            let raw_w = if code >= self.first_char {
                self.widths
                    .get((code - self.first_char) as usize)
                    .copied()
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            // Type 3 widths are in glyph space transformed by FontMatrix (NOT always 1/1000!).
            return raw_w * (t3.font_matrix.0[0] as f32 * 1000.0);
        }
        if self.is_cid {
            if let Some(&w) = self.cid_widths.get(&code) {
                return w;
            }
            for &(c0, c1, w) in &self.cid_width_ranges {
                if code >= c0 && code <= c1 {
                    return w;
                }
            }
            return self.default_width;
        }
        if code >= self.first_char {
            let idx = (code - self.first_char) as usize;
            if let Some(&w) = self.widths.get(idx) {
                return w;
            }
        }
        // ISO 32000-1 Table 122: When `/Widths` is present on a simple font, codes outside
        // `[FirstChar..LastChar]` use `/MissingWidth` whose spec default is `0`.
        if self.has_missing_width {
            return self.missing_width;
        }
        if !self.widths.is_empty() {
            return 0.0;
        }
        let diff_name = self.diff_names.get(&(code as u8)).map(String::as_str);
        if let Some(w) =
            standard14_width_encoded(&self.base_font, self.encoding, diff_name, code as u8)
        {
            return w;
        }
        let gid = self.loaded.map_char_code(code);
        self.loaded.glyph_advance_1000(gid).unwrap_or(500.0)
    }
}

type ImageCacheMap = HashMap<(u32, u32, u32, u64), (u32, u32, bool, bool)>;
/// Key for `/Form` template instancing guarding inherited color/stroke/font state and CTM scale.
type FormTemplateKey = (u32, u32, u32, u32, u32, u32, u32, u32, i32, i32, u64);
/// Key for cached `/ExtGState /SMask` rasterizations:
/// `(g_oid, is_lum, bc_rgb_u8, tr_hash, ctm_q_bits)`.
type SmaskCacheKey = (u32, bool, [u8; 3], u64, [i64; 6]);
/// Key for cached `PatternType 1` periodic tiles:
/// `(pat_obj_id, base_rgb_u8, pat_base_ctm_linear_q, screen_scale_q)`.
type TilingCacheKey = (u32, [u8; 3], [i64; 6], u32);

/// Full PDF 1.5–2.0 Optional Content state supporting `/BaseState`, `/ON`, `/OFF`, `/OCMD`
/// policies (`/AllOn`, `/AnyOn`, `/AnyOff`, `/AllOff`), and `/VE` Visibility Expressions.
#[derive(Clone, Debug)]
struct OcState {
    base_on: bool,
    on_ocgs: Vec<ObjId>,
    off_ocgs: Vec<ObjId>,
}

impl Default for OcState {
    fn default() -> Self {
        Self {
            base_on: true,
            on_ocgs: Vec::new(),
            off_ocgs: Vec::new(),
        }
    }
}

impl OcState {
    #[inline]
    fn is_ocg_on(&self, id: ObjId) -> bool {
        if self.off_ocgs.contains(&id) {
            return false;
        }
        if self.on_ocgs.contains(&id) {
            return true;
        }
        self.base_on
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ve(
        &self,
        doc: &PdfDocument<'_>,
        val: RawVal,
        arena: &mut ParseArena<'_>,
        cache: &mut ObjStmCache,
        dec: &dyn StreamDecompressor,
        depth: u32,
        memo: &mut Vec<(ObjId, bool)>,
        budget: &mut u32,
    ) -> bool {
        if depth > 16 || *budget == 0 {
            return true;
        }
        *budget -= 1;
        if let Some(r) = val.as_ref() {
            let oid = r.obj_id();
            if let Some(&(_, cached)) = memo.iter().find(|&&(id, _)| id == oid) {
                return cached;
            }
            let res = if let Ok(obj) = doc.load_object(oid, arena, cache, dec)
                && let Some(arr) = obj.as_array()
            {
                let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
                self.eval_ve_slice(doc, &items, arena, cache, dec, depth + 1, memo, budget)
            } else {
                self.is_ocg_on(oid)
            };
            if memo.len() < 4096 {
                memo.push((oid, res));
            }
            return res;
        }
        if let Some(arr) = val.as_array() {
            let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
            return self.eval_ve_slice(doc, &items, arena, cache, dec, depth + 1, memo, budget);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ve_slice(
        &self,
        doc: &PdfDocument<'_>,
        items: &[RawVal],
        arena: &mut ParseArena<'_>,
        cache: &mut ObjStmCache,
        dec: &dyn StreamDecompressor,
        depth: u32,
        memo: &mut Vec<(ObjId, bool)>,
        budget: &mut u32,
    ) -> bool {
        let Some(&op_raw) = items.first() else {
            return true;
        };
        let op = doc
            .resolve(op_raw, arena, cache, dec)
            .ok()
            .and_then(RawVal::as_atom);
        let args = &items[1..];
        match op {
            Some(Atom::NOT) => args
                .first()
                .is_none_or(|&v| !self.eval_ve(doc, v, arena, cache, dec, depth + 1, memo, budget)),
            Some(Atom::AND) => args
                .iter()
                .all(|&v| self.eval_ve(doc, v, arena, cache, dec, depth + 1, memo, budget)),
            Some(Atom::OR) => args
                .iter()
                .any(|&v| self.eval_ve(doc, v, arena, cache, dec, depth + 1, memo, budget)),
            _ => true,
        }
    }

    fn is_oc_val_visible(
        &self,
        doc: &PdfDocument<'_>,
        val: RawVal,
        arena: &mut ParseArena<'_>,
        cache: &mut ObjStmCache,
        dec: &dyn StreamDecompressor,
    ) -> bool {
        let obj_id = val.as_ref().map(|r| r.obj_id());
        let Ok(resolved) = doc.resolve(val, arena, cache, dec) else {
            return true;
        };
        let Some(dict) = resolved.as_dict() else {
            return true;
        };
        let ty = doc
            .dict_get_resolved(dict, Atom::TYPE, arena, cache, dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_atom);

        if ty == Some(Atom::OCMD)
            || arena.dict_get(dict, Atom::VE).is_some()
            || arena.dict_get(dict, Atom::OCGS).is_some()
        {
            // Visibility Expression (`/VE`) takes precedence over `/OCGs` + `/P` (ISO 32000-1 §8.11.2.2)
            if let Some(ve_raw) = arena.dict_get(dict, Atom::VE) {
                let mut memo = Vec::new();
                let mut budget = 4096u32;
                return self.eval_ve(doc, ve_raw, arena, cache, dec, 0, &mut memo, &mut budget);
            }
            let policy = doc
                .dict_get_resolved(dict, Atom::P, arena, cache, dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_atom)
                .unwrap_or(Atom::ANY_ON);

            let mut states: SmallVec<[bool; 8]> = SmallVec::new();
            if let Some(ocgs_raw) = arena.dict_get(dict, Atom::OCGS) {
                if let Some(r) = ocgs_raw.as_ref() {
                    if let Ok(o) = doc.load_object(r.obj_id(), arena, cache, dec)
                        && let Some(arr) = o.as_array()
                    {
                        let elems: Vec<RawVal> = arena.array_slice(arr).to_vec();
                        for e in elems {
                            if let Some(er) = e.as_ref() {
                                states.push(self.is_ocg_on(er.obj_id()));
                            }
                        }
                    } else {
                        states.push(self.is_ocg_on(r.obj_id()));
                    }
                } else if let Some(arr) = ocgs_raw.as_array() {
                    let elems: Vec<RawVal> = arena.array_slice(arr).to_vec();
                    for e in elems {
                        if let Some(er) = e.as_ref() {
                            states.push(self.is_ocg_on(er.obj_id()));
                        }
                    }
                }
            }
            if states.is_empty() {
                return true;
            }
            return match policy {
                Atom::ALL_ON => states.iter().all(|&s| s),
                Atom::ANY_ON => states.iter().any(|&s| s),
                Atom::ANY_OFF => states.iter().any(|&s| !s),
                Atom::ALL_OFF => states.iter().all(|&s| !s),
                _ => states.iter().any(|&s| s),
            };
        }

        if let Some(oid) = obj_id {
            return self.is_ocg_on(oid);
        }
        true
    }
}

#[derive(Clone, Copy)]
enum CachedXObjKind {
    Form {
        oid: ObjId,
        oc_visible: bool,
    },
    Image {
        meta: StreamMeta,
        oid: Option<ObjId>,
        oc_visible: bool,
    },
    Missing,
}

#[derive(Clone, Debug)]
struct CachedFormMeta {
    bbox: RectF32,
    matrix: Affine2DF64,
    group_info: Option<(bool, bool)>,
    is_empty: bool,
    oc_visible: bool,
    /// True when the Form declares non-Normal `/ExtGState` blend modes alongside nested
    /// `/Subtype /Form` XObjects (recursive or multi-level transparency-blend Form DAG).
    has_composite_blend_forms: bool,
}

struct PageTransducerCtx<'doc, 'bump> {
    doc: &'doc PdfDocument<'doc>,
    arena: RefCell<ParseArena<'bump>>,
    cache: RefCell<ObjStmCache>,
    resources: Option<DictRef>,
    /// Fallback object used when a nested `/Form` or Type 3 font omits `/Resources`:
    /// `(obj_id, is_direct_res_dict)`.
    fallback_res_owner: Option<(ObjId, bool)>,
    page_base_ctm: Cell<Affine2DF64>,
    depth: u32,
    active_forms: SmallVec<[ObjId; 8]>,
    active_type3: SmallVec<[ObjId; 8]>,
    pattern_for_avg: bool,
    /// Scale factor converting local pattern-compile pixel units back to true output-page screen
    /// pixels (`1.0` at page root; reduced by `max_cell_px / tile_dim` on each supersampled tile).
    pattern_screen_scale: f64,
    /// When true, cached Form XObject bitmaps are emitted with point-sampling (`header[3] == 3`)
    /// so intermediate composite blend levels evaluate point-by-point without Jensen box-blur bias.
    exact_blend_dag: bool,
    oc: Arc<OcState>,
    fonts: RefCell<Vec<Arc<ResolvedFont>>>,
    font_name_map: RefCell<HashMap<Vec<u8>, u32>>,
    form_templates: RefCell<HashMap<FormTemplateKey, FormTemplate>>,
    form_meta_cache: RefCell<HashMap<u32, CachedFormMeta>>,
    image_cache: RefCell<ImageCacheMap>,
    doc_media_cache: Option<&'doc DocumentMediaCache>,
    cs_cache: RefCell<HashMap<Vec<u8>, ColorSpace>>,
    default_device_cs: RefCell<Option<([Option<ColorSpace>; 3], u64)>>,
    xobject_kind_cache: RefCell<HashMap<Vec<u8>, CachedXObjKind>>,
    smask_cache: std::rc::Rc<RefCell<HashMap<SmaskCacheKey, Arc<SoftMaskBuffer>>>>,
    tiling_cache: std::rc::Rc<RefCell<HashMap<TilingCacheKey, TilingPatternData>>>,
    form_calls: std::rc::Rc<Cell<usize>>,
    ops_executed: std::rc::Rc<Cell<usize>>,
    inline_tiling_visits: std::rc::Rc<RefCell<HashMap<u32, u32>>>,
}

impl<'doc, 'bump> PageTransducerCtx<'doc, 'bump> {
    fn resolve_stream_meta(&self, val: RawVal) -> Option<StreamMeta> {
        let idx = val.as_stream_idx()?;
        self.arena.borrow().stream_meta(idx)
    }

    fn atom_to_string(&self, atom: Atom) -> Option<String> {
        let arena = self.arena.borrow();
        arena
            .interner
            .resolve(atom)
            .map(|b| String::from_utf8_lossy(b).into_owned())
    }

    fn decode_stream_obj(&self, meta: StreamMeta, _obj_id: Option<ObjId>) -> Result<Vec<u8>> {
        self.decode_stream_obj_with_limit(meta, _obj_id, self.doc.limits.max_stream_bytes)
    }

    fn decode_stream_obj_with_limit(
        &self,
        meta: StreamMeta,
        _obj_id: Option<ObjId>,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        // Borrow raw stream zero-copy directly from `doc.data` when `meta.buf_id == 0` and unencrypted!
        let extra_raw_owned;
        let raw_slice: &[u8] = if meta.buf_id == 0 {
            let start = meta.data_offset as usize;
            let end = start
                .checked_add(meta.data_len as usize)
                .ok_or(PdfError::Syntax {
                    offset: start,
                    msg: "image stream range overflow",
                })?;
            self.doc.data.get(start..end).ok_or(PdfError::Syntax {
                offset: start,
                msg: "image stream range out of bounds",
            })?
        } else {
            let arena = self.arena.borrow();
            extra_raw_owned = arena.resolve_stream(self.doc.data, meta)?.to_vec();
            &extra_raw_owned
        };
        let effective_raw: &[u8] = raw_slice;
        let (filters, parms) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let dec = CodecStreamDecompressor;
            extract_filters_and_parms(self.doc, meta.dict, &mut arena, &mut cache, &dec)?
        };
        if filters.is_empty() {
            if effective_raw.len() > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            return Ok(effective_raw.to_vec());
        }
        let specs = build_filter_specs_simple(&filters, &parms);
        decode_filter_chain(effective_raw, &specs, None, max_bytes)
    }

    fn lookup_resource(&self, subdict_atom: Atom, name: &[u8]) -> Option<(RawVal, Option<ObjId>)> {
        let res = self.resources?;
        let dec = CodecStreamDecompressor;
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let sub = self
            .doc
            .dict_get_resolved(res, subdict_atom, &mut arena, &mut cache, &dec)
            .ok()??
            .as_dict()?;
        let key_atom = arena.intern(name);
        let raw_entry = arena.dict_get(sub, key_atom)?;
        let obj_id = raw_entry.as_ref().map(|r| r.obj_id());
        let resolved = self
            .doc
            .resolve(raw_entry, &mut arena, &mut cache, &dec)
            .ok()?;
        Some((resolved, obj_id))
    }

    fn ensure_default_device_cs(&self) {
        if self.default_device_cs.borrow().is_some() {
            return;
        }
        let names: [&[u8]; 3] = [b"DefaultGray", b"DefaultRGB", b"DefaultCMYK"];
        let mut defaults: [Option<ColorSpace>; 3] = [None, None, None];
        let mut has_any = false;
        let mut sig: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u64 = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let mix_bytes = |h: &mut u64, bs: &[u8]| {
            for &b in bs {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for (slot, name) in names.iter().enumerate() {
            if let Some((val, oid)) = self.lookup_resource(Atom::COLOR_SPACE, name) {
                has_any = true;
                mix_u64(&mut sig, (slot as u64) + 1);
                if let Some(o) = oid {
                    mix_u64(&mut sig, o.0 as u64);
                }
                if let Some(arr_ref) = val.as_array() {
                    let arena = self.arena.borrow();
                    for &el in arena.array_slice(arr_ref) {
                        if let Some(r) = el.as_ref() {
                            mix_u64(&mut sig, r.obj_id().0 as u64);
                        } else if let Some(a) = el.as_atom() {
                            mix_u64(&mut sig, a.0 as u64);
                        } else if let Some(f) = el.as_f32() {
                            mix_u64(&mut sig, f.to_bits() as u64);
                        }
                    }
                } else if let Some(a) = val.as_atom() {
                    mix_u64(&mut sig, a.0 as u64);
                }
                let cs = self.parse_color_space_val_inner(val, 0, false);
                let dbg = format!("{cs:?}");
                mix_bytes(&mut sig, dbg.as_bytes());
                defaults[slot] = Some(cs);
            }
        }
        let final_sig = if has_any {
            if sig == 0 { 1 } else { sig }
        } else {
            0
        };
        *self.default_device_cs.borrow_mut() = Some((defaults, final_sig));
    }

    fn default_cs_sig(&self) -> u64 {
        self.ensure_default_device_cs();
        self.default_device_cs
            .borrow()
            .as_ref()
            .map_or(0, |&(_, sig)| sig)
    }

    fn parse_color_space_val(&self, val: RawVal, depth: u32) -> ColorSpace {
        self.parse_color_space_val_inner(val, depth, true)
    }

    fn parse_color_space_val_inner(
        &self,
        val: RawVal,
        depth: u32,
        remap_defaults: bool,
    ) -> ColorSpace {
        if depth > 6 {
            return ColorSpace::DeviceRGB;
        }
        let resolve_device = |slot: u8, fallback: ColorSpace| -> ColorSpace {
            if remap_defaults {
                self.resolve_default_device_cs(slot).unwrap_or(fallback)
            } else {
                fallback
            }
        };
        if let Some(a) = val.as_atom() {
            return match a {
                Atom::DEVICE_GRAY | Atom::G => resolve_device(0, ColorSpace::DeviceGray),
                Atom::DEVICE_RGB | Atom::RGB => resolve_device(1, ColorSpace::DeviceRGB),
                Atom::DEVICE_CMYK | Atom::CMYK => resolve_device(2, ColorSpace::DeviceCMYK),
                Atom::PATTERN => ColorSpace::Pattern(None),
                _ => ColorSpace::DeviceRGB,
            };
        }
        let Some(arr_ref) = val.as_array() else {
            return ColorSpace::DeviceRGB;
        };
        let items: Vec<RawVal> = self.arena.borrow().array_slice(arr_ref).to_vec();
        let dec = CodecStreamDecompressor;
        let first = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            items
                .first()
                .and_then(|&v| self.doc.resolve(v, &mut arena, &mut cache, &dec).ok())
        };
        let Some(cs_kind) = first.and_then(RawVal::as_atom) else {
            return ColorSpace::DeviceRGB;
        };
        match cs_kind {
            Atom::DEVICE_GRAY | Atom::G => resolve_device(0, ColorSpace::DeviceGray),
            Atom::DEVICE_RGB | Atom::RGB => resolve_device(1, ColorSpace::DeviceRGB),
            Atom::DEVICE_CMYK | Atom::CMYK => resolve_device(2, ColorSpace::DeviceCMYK),
            Atom::CAL_GRAY => {
                let mut gamma = 1.0f32;
                if let Some(&v1) = items.get(1) {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    if let Ok(r1) = self.doc.resolve(v1, &mut arena, &mut cache, &dec)
                        && let Some(d) = r1.as_dict()
                        && let Ok(Some(g)) =
                            self.doc
                                .dict_get_resolved(d, Atom::GAMMA, &mut arena, &mut cache, &dec)
                        && let Some(gv) = g.as_f32()
                    {
                        gamma = gv.clamp(0.1, 10.0);
                    }
                }
                ColorSpace::CalGray { gamma }
            }
            Atom::CAL_RGB => {
                let mut gamma = [1.0f32; 3];
                let mut matrix = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                if let Some(&v1) = items.get(1) {
                    let d_opt = {
                        let mut arena = self.arena.borrow_mut();
                        let mut cache = self.cache.borrow_mut();
                        self.doc
                            .resolve(v1, &mut arena, &mut cache, &dec)
                            .ok()
                            .and_then(RawVal::as_dict)
                    };
                    if let Some(d) = d_opt {
                        let ga = self.read_f32_vec(d, Atom::GAMMA);
                        if ga.len() >= 3 {
                            for i in 0..3 {
                                gamma[i] = ga[i].clamp(0.1, 10.0);
                            }
                        }
                        let ma = self.read_f32_vec(d, Atom::MATRIX);
                        if ma.len() >= 9 {
                            matrix.copy_from_slice(&ma[..9]);
                        }
                    }
                }
                ColorSpace::CalRGB { gamma, matrix }
            }
            Atom::LAB => {
                let mut white_point = [0.9505f32, 1.0, 1.089];
                let mut range = [-100.0f32, 100.0, -100.0, 100.0];
                if let Some(&v1) = items.get(1) {
                    let d_opt = {
                        let mut arena = self.arena.borrow_mut();
                        let mut cache = self.cache.borrow_mut();
                        self.doc
                            .resolve(v1, &mut arena, &mut cache, &dec)
                            .ok()
                            .and_then(RawVal::as_dict)
                    };
                    if let Some(d) = d_opt {
                        let wp = self.read_f32_vec(d, Atom::WHITE_POINT);
                        if wp.len() >= 3 {
                            white_point.copy_from_slice(&wp[..3]);
                        }
                        let rg = self.read_f32_vec(d, Atom::RANGE);
                        if rg.len() >= 4 {
                            range.copy_from_slice(&rg[..4]);
                        }
                    }
                }
                ColorSpace::Lab { white_point, range }
            }
            Atom::ICC_BASED => {
                if let Some(&v1) = items.get(1) {
                    let obj_id = v1.as_ref().map(|r| r.obj_id());
                    if let Some(oid) = obj_id
                        && let Some(dmc) = self.doc_media_cache
                        && let Some(cached_cs) = dmc.get_icc_profile(oid.0)
                    {
                        return cached_cs;
                    }
                    let meta_opt = {
                        let mut arena = self.arena.borrow_mut();
                        let mut cache = self.cache.borrow_mut();
                        self.doc
                            .resolve(v1, &mut arena, &mut cache, &dec)
                            .ok()
                            .and_then(RawVal::as_stream_idx)
                            .and_then(|idx| arena.stream_meta(idx))
                    };
                    if let Some(meta) = meta_opt {
                        let n = {
                            let mut arena = self.arena.borrow_mut();
                            let mut cache = self.cache.borrow_mut();
                            self.doc
                                .dict_get_resolved(meta.dict, Atom::N, &mut arena, &mut cache, &dec)
                                .ok()
                                .flatten()
                                .and_then(RawVal::as_i64)
                                .unwrap_or(3) as u8
                        };
                        let alt = match n {
                            1 => ColorSpace::DeviceGray,
                            4 => ColorSpace::DeviceCMYK,
                            _ => ColorSpace::DeviceRGB,
                        };
                        if let Ok(icc_bytes) = self.decode_stream_obj(meta, obj_id) {
                            let cs = ColorSpace::from_icc_bytes(n, &icc_bytes, alt);
                            if let Some(oid) = obj_id
                                && let Some(dmc) = self.doc_media_cache
                            {
                                dmc.insert_icc_profile(oid.0, cs.clone());
                            }
                            return cs;
                        }
                        return alt;
                    }
                }
                ColorSpace::DeviceRGB
            }
            Atom::INDEXED | Atom::I if items.len() >= 4 => {
                let base_val = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc
                        .resolve(items[1], &mut arena, &mut cache, &dec)
                        .ok()
                };
                let base = base_val
                    .map(|v| self.parse_color_space_val_inner(v, depth + 1, remap_defaults))
                    .unwrap_or_else(|| resolve_device(1, ColorSpace::DeviceRGB));
                let hival = items[2].as_i64().unwrap_or(255).clamp(0, 255) as u8;
                let lut_val = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc
                        .resolve(items[3], &mut arena, &mut cache, &dec)
                        .ok()
                };
                let lookup = if let Some(lv) = lut_val {
                    if let Some(meta) = self.resolve_stream_meta(lv) {
                        self.decode_stream_obj(meta, items[3].as_ref().map(|r| r.obj_id()))
                            .unwrap_or_default()
                    } else {
                        self.arena
                            .borrow()
                            .decode_string(self.doc.data, lv)
                            .unwrap_or_default()
                    }
                } else {
                    Vec::new()
                };
                ColorSpace::Indexed {
                    base: Box::new(base),
                    hival,
                    lookup,
                }
            }
            Atom::SEPARATION | Atom::DEVICE_N if items.len() >= 4 => {
                let alt_val = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc
                        .resolve(items[2], &mut arena, &mut cache, &dec)
                        .ok()
                };
                // ISO 32000-1 §8.6.5.6: Default colour spaces remap device alternate spaces of
                // `Separation`/`DeviceN` unless the space is itself being parsed as a `/Default*`
                // definition (`remap_defaults == false`).
                let alt = alt_val
                    .map(|v| self.parse_color_space_val_inner(v, depth + 1, remap_defaults))
                    .unwrap_or_else(|| resolve_device(1, ColorSpace::DeviceRGB));
                let func_val = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc
                        .resolve(items[3], &mut arena, &mut cache, &dec)
                        .ok()
                };
                let tint_fn = func_val
                    .and_then(|fv| {
                        self.parse_pdf_function(fv, items[3].as_ref().map(|r| r.obj_id()))
                    })
                    .unwrap_or_else(|| PdfFunction::Exponential {
                        domain: (0.0, 1.0),
                        range: Vec::new(),
                        c0: vec![0.0; alt.num_components().max(1)],
                        c1: vec![1.0; alt.num_components().max(1)],
                        n: 1.0,
                    });
                if cs_kind == Atom::SEPARATION {
                    let is_none = items[1].as_atom() == Some(Atom::NONE);
                    ColorSpace::Separation {
                        alternate: Box::new(alt),
                        tint_transform: Box::new(tint_fn),
                        is_none,
                    }
                } else {
                    let (n_ch, all_none) = {
                        let mut arena = self.arena.borrow_mut();
                        let mut cache = self.cache.borrow_mut();
                        let resolved_names = self
                            .doc
                            .resolve(items[1], &mut arena, &mut cache, &dec)
                            .ok()
                            .and_then(RawVal::as_array);
                        if let Some(ar) = resolved_names {
                            let sl = arena.array_slice(ar).to_vec();
                            let count = sl.len().max(1) as u8;
                            let all_n = !sl.is_empty()
                                && sl.iter().all(|&el| {
                                    self.doc
                                        .resolve(el, &mut arena, &mut cache, &dec)
                                        .ok()
                                        .and_then(RawVal::as_atom)
                                        == Some(Atom::NONE)
                                });
                            (count, all_n)
                        } else {
                            (1, false)
                        }
                    };
                    ColorSpace::DeviceN {
                        n: n_ch,
                        alternate: Box::new(alt),
                        tint_transform: Box::new(tint_fn),
                        all_none,
                    }
                }
            }
            Atom::PATTERN => {
                if let Some(&v1) = items.get(1) {
                    let resolved = {
                        let mut arena = self.arena.borrow_mut();
                        let mut cache = self.cache.borrow_mut();
                        self.doc.resolve(v1, &mut arena, &mut cache, &dec).ok()
                    };
                    if let Some(rv) = resolved {
                        return ColorSpace::Pattern(Some(Box::new(
                            self.parse_color_space_val_inner(rv, depth + 1, remap_defaults),
                        )));
                    }
                }
                ColorSpace::Pattern(None)
            }
            _ => ColorSpace::DeviceRGB,
        }
    }

    fn parse_pdf_function(&self, val: RawVal, obj_id: Option<ObjId>) -> Option<PdfFunction> {
        let mut node_budget = 2048u32;
        self.parse_pdf_function_bounded(val, obj_id, 0, &mut node_budget)
    }

    fn parse_pdf_function_bounded(
        &self,
        val: RawVal,
        obj_id: Option<ObjId>,
        depth: u32,
        node_budget: &mut u32,
    ) -> Option<PdfFunction> {
        if self
            .doc
            .limits
            .check_depth(depth, "PDF Function recursion")
            .is_err()
            || *node_budget == 0
        {
            return None;
        }
        *node_budget -= 1;

        let dec = CodecStreamDecompressor;
        // Parse indirect function objects inside a temporary local `Bump` when `obj_id` is known
        // so deep/wide stitched function trees (`funciones_cosidas`) never accumulate gigabytes
        // inside the page-lifetime `self.arena`!
        let local_bump = Bump::new();
        let mut local_arena = ParseArena::new(&local_bump);
        let mut local_cache = ObjStmCache::new();
        let (use_local, dict, stream_meta) = if let Some(oid) = obj_id {
            let loaded = self
                .doc
                .load_object(oid, &mut local_arena, &mut local_cache, &dec)
                .ok()?;
            if let Some(d) = loaded.as_dict() {
                (true, d, None)
            } else {
                let idx = loaded.as_stream_idx()?;
                let m = local_arena.stream_meta(idx)?;
                (true, m.dict, Some(m))
            }
        } else if let Some(d) = val.as_dict() {
            (false, d, None)
        } else {
            let meta = self.resolve_stream_meta(val)?;
            (false, meta.dict, Some(meta))
        };

        let read_vec_here = |key: Atom,
                             max_elems: usize,
                             la: &mut ParseArena<'_>,
                             lc: &mut ObjStmCache|
         -> Vec<f32> {
            if use_local {
                let Ok(Some(v)) = self.doc.dict_get_resolved(dict, key, la, lc, &dec) else {
                    return Vec::new();
                };
                let Some(ar) = v.as_array() else {
                    return Vec::new();
                };
                let items = la.array_slice(ar);
                let lim = items.len().min(max_elems);
                let slice_copy: Vec<RawVal> = items[..lim].to_vec();
                slice_copy
                    .into_iter()
                    .filter_map(|el| {
                        self.doc
                            .resolve(el, la, lc, &dec)
                            .ok()
                            .and_then(RawVal::as_f32)
                    })
                    .collect()
            } else {
                self.read_f32_vec_capped(dict, key, max_elems)
            }
        };

        let ftype = if use_local {
            self.doc
                .dict_get_resolved(
                    dict,
                    Atom::FUNCTION_TYPE,
                    &mut local_arena,
                    &mut local_cache,
                    &dec,
                )
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)?
        } else {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            self.doc
                .dict_get_resolved(dict, Atom::FUNCTION_TYPE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)?
        };
        let domain_flat = read_vec_here(Atom::DOMAIN, 64, &mut local_arena, &mut local_cache);
        let range_flat = read_vec_here(Atom::RANGE, 64, &mut local_arena, &mut local_cache);
        let domain_pairs = pairs_f32(&domain_flat);
        let range_pairs = pairs_f32(&range_flat);
        let dom0 = domain_pairs.first().copied().unwrap_or((0.0, 1.0));

        let decode_fn_stream =
            |meta: StreamMeta, la: &mut ParseArena<'_>, lc: &mut ObjStmCache| -> Option<Vec<u8>> {
                if use_local {
                    let (filters, parms) =
                        extract_filters_and_parms(self.doc, meta.dict, la, lc, &dec).ok()?;
                    let raw_slice = la.resolve_stream(self.doc.data, meta).ok()?;
                    let effective: &[u8] = raw_slice;
                    if filters.is_empty() {
                        return Some(effective.to_vec());
                    }
                    let specs = build_filter_specs_simple(&filters, &parms);
                    decode_filter_chain(effective, &specs, None, self.doc.limits.max_stream_bytes)
                        .ok()
                } else {
                    self.decode_stream_obj(meta, obj_id).ok()
                }
            };

        match ftype {
            0 => {
                let meta = stream_meta?;
                let bytes = decode_fn_stream(meta, &mut local_arena, &mut local_cache)?;
                let size: Vec<u32> =
                    read_vec_here(Atom::SIZE, 32, &mut local_arena, &mut local_cache)
                        .into_iter()
                        .map(|v| (v as u32).max(1))
                        .collect();
                let bps = if use_local {
                    self.doc
                        .dict_get_resolved(
                            dict,
                            Atom::BITS_PER_SAMPLE,
                            &mut local_arena,
                            &mut local_cache,
                            &dec,
                        )
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_i64)
                        .unwrap_or(8)
                        .clamp(1, 32) as u8
                } else {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc
                        .dict_get_resolved(
                            dict,
                            Atom::BITS_PER_SAMPLE,
                            &mut arena,
                            &mut cache,
                            &dec,
                        )
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_i64)
                        .unwrap_or(8)
                        .clamp(1, 32) as u8
                };
                let encode = {
                    let e = pairs_f32(&read_vec_here(
                        Atom::ENCODE,
                        64,
                        &mut local_arena,
                        &mut local_cache,
                    ));
                    if e.is_empty() {
                        size.iter()
                            .map(|&s| (0.0f32, s.saturating_sub(1) as f32))
                            .collect()
                    } else {
                        e
                    }
                };
                let decode = {
                    let d = pairs_f32(&read_vec_here(
                        Atom::DECODE,
                        64,
                        &mut local_arena,
                        &mut local_cache,
                    ));
                    if d.is_empty() { range_pairs.clone() } else { d }
                };
                let total_samples: usize = size
                    .iter()
                    .fold(1usize, |acc, &s| acc.saturating_mul(s as usize))
                    .saturating_mul(decode.len().max(1))
                    .min(32 * 1024 * 1024);
                let samples = unpack_sampled_table(&bytes, bps, total_samples);
                Some(PdfFunction::Sampled {
                    domain: domain_pairs,
                    range: range_pairs,
                    size,
                    encode,
                    decode,
                    bits_per_sample: bps,
                    samples,
                })
            }
            2 => {
                let c0 = {
                    let v = read_vec_here(Atom::C0, 32, &mut local_arena, &mut local_cache);
                    if v.is_empty() { vec![0.0] } else { v }
                };
                let c1 = {
                    let v = read_vec_here(Atom::C1, 32, &mut local_arena, &mut local_cache);
                    if v.is_empty() { vec![1.0] } else { v }
                };
                let n = if use_local {
                    self.doc
                        .dict_get_resolved(dict, Atom::N, &mut local_arena, &mut local_cache, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_f32)
                        .unwrap_or(1.0)
                } else {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc
                        .dict_get_resolved(dict, Atom::N, &mut arena, &mut cache, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_f32)
                        .unwrap_or(1.0)
                };
                Some(PdfFunction::Exponential {
                    domain: dom0,
                    range: range_pairs,
                    c0,
                    c1,
                    n,
                })
            }
            3 => {
                let bounds = read_vec_here(Atom::BOUNDS, 2048, &mut local_arena, &mut local_cache);
                let encode = pairs_f32(&read_vec_here(
                    Atom::ENCODE,
                    4096,
                    &mut local_arena,
                    &mut local_cache,
                ));
                let raw_items: Vec<RawVal> = if use_local {
                    if let Ok(Some(fv)) = self.doc.dict_get_resolved(
                        dict,
                        Atom::FUNCTIONS,
                        &mut local_arena,
                        &mut local_cache,
                        &dec,
                    ) && let Some(arr_ref) = fv.as_array()
                    {
                        let sl = local_arena.array_slice(arr_ref);
                        let cap = sl.len().min((*node_budget as usize).min(2048));
                        sl[..cap].to_vec()
                    } else {
                        Vec::new()
                    }
                } else {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    if let Ok(Some(fv)) = self.doc.dict_get_resolved(
                        dict,
                        Atom::FUNCTIONS,
                        &mut arena,
                        &mut cache,
                        &dec,
                    ) && let Some(arr_ref) = fv.as_array()
                    {
                        let sl = arena.array_slice(arr_ref);
                        let cap = sl.len().min((*node_budget as usize).min(2048));
                        sl[..cap].to_vec()
                    } else {
                        Vec::new()
                    }
                };
                let mut functions = Vec::with_capacity(raw_items.len().min(64));
                for item in raw_items {
                    if *node_budget == 0 {
                        return None;
                    }
                    if let Some(r) = item.as_ref() {
                        let f = self.parse_pdf_function_bounded(
                            item,
                            Some(r.obj_id()),
                            depth + 1,
                            node_budget,
                        )?;
                        functions.push(f);
                    } else if use_local {
                        // Inline dict inside local_arena: only handle inline sub-function directly
                        let sub_f = self.parse_inline_function_in_arena(
                            item,
                            &mut local_arena,
                            &mut local_cache,
                            depth + 1,
                            node_budget,
                        )?;
                        functions.push(sub_f);
                    } else {
                        let f =
                            self.parse_pdf_function_bounded(item, None, depth + 1, node_budget)?;
                        functions.push(f);
                    }
                }
                if functions.is_empty() {
                    return None;
                }
                Some(PdfFunction::Stitching {
                    domain: dom0,
                    range: range_pairs,
                    functions,
                    bounds,
                    encode,
                })
            }
            4 => {
                let meta = stream_meta?;
                let bytes = decode_fn_stream(meta, &mut local_arena, &mut local_cache)?;
                let prog = PsProgram::compile(&bytes, domain_pairs, range_pairs).ok()?;
                Some(PdfFunction::PostScript(prog))
            }
            _ => None,
        }
    }

    fn parse_inline_function_in_arena(
        &self,
        val: RawVal,
        arena: &mut ParseArena<'_>,
        cache: &mut ObjStmCache,
        depth: u32,
        node_budget: &mut u32,
    ) -> Option<PdfFunction> {
        if self
            .doc
            .limits
            .check_depth(depth, "PDF Function recursion")
            .is_err()
            || *node_budget == 0
        {
            return None;
        }
        *node_budget -= 1;
        let dec = CodecStreamDecompressor;
        let resolved = self.doc.resolve(val, arena, cache, &dec).ok()?;
        let dict = resolved.as_dict()?;
        let ftype = self
            .doc
            .dict_get_resolved(dict, Atom::FUNCTION_TYPE, arena, cache, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_i64)?;
        let read_v =
            |k: Atom, lim: usize, a: &mut ParseArena<'_>, c: &mut ObjStmCache| -> Vec<f32> {
                let Ok(Some(v)) = self.doc.dict_get_resolved(dict, k, a, c, &dec) else {
                    return Vec::new();
                };
                let Some(ar) = v.as_array() else {
                    return Vec::new();
                };
                let sl = a.array_slice(ar);
                let copy: Vec<RawVal> = sl[..sl.len().min(lim)].to_vec();
                copy.into_iter()
                    .filter_map(|el| {
                        self.doc
                            .resolve(el, a, c, &dec)
                            .ok()
                            .and_then(RawVal::as_f32)
                    })
                    .collect()
            };
        let domain_pairs = pairs_f32(&read_v(Atom::DOMAIN, 64, arena, cache));
        let range_pairs = pairs_f32(&read_v(Atom::RANGE, 64, arena, cache));
        let dom0 = domain_pairs.first().copied().unwrap_or((0.0, 1.0));
        match ftype {
            2 => {
                let mut c0 = read_v(Atom::C0, 32, arena, cache);
                if c0.is_empty() {
                    c0.push(0.0);
                }
                let mut c1 = read_v(Atom::C1, 32, arena, cache);
                if c1.is_empty() {
                    c1.push(1.0);
                }
                let n = self
                    .doc
                    .dict_get_resolved(dict, Atom::N, arena, cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_f32)
                    .unwrap_or(1.0);
                Some(PdfFunction::Exponential {
                    domain: dom0,
                    range: range_pairs,
                    c0,
                    c1,
                    n,
                })
            }
            3 => {
                let bounds = read_v(Atom::BOUNDS, 2048, arena, cache);
                let encode = pairs_f32(&read_v(Atom::ENCODE, 4096, arena, cache));
                let items: Vec<RawVal> = self
                    .doc
                    .dict_get_resolved(dict, Atom::FUNCTIONS, arena, cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_array)
                    .map(|ar| {
                        let sl = arena.array_slice(ar);
                        sl[..sl.len().min((*node_budget as usize).min(2048))].to_vec()
                    })
                    .unwrap_or_default();
                let mut functions = Vec::new();
                for it in items {
                    if let Some(r) = it.as_ref() {
                        functions.push(self.parse_pdf_function_bounded(
                            it,
                            Some(r.obj_id()),
                            depth + 1,
                            node_budget,
                        )?);
                    } else {
                        functions.push(self.parse_inline_function_in_arena(
                            it,
                            arena,
                            cache,
                            depth + 1,
                            node_budget,
                        )?);
                    }
                }
                Some(PdfFunction::Stitching {
                    domain: dom0,
                    range: range_pairs,
                    functions,
                    bounds,
                    encode,
                })
            }
            _ => None,
        }
    }

    fn read_f32_vec(&self, dict: DictRef, key: Atom) -> Vec<f32> {
        self.read_f32_vec_capped(dict, key, 4096)
    }

    fn read_f64_vec(&self, dict: DictRef, key: Atom, max_elems: usize) -> Vec<f64> {
        let dec = CodecStreamDecompressor;
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let Ok(Some(v)) = self
            .doc
            .dict_get_resolved(dict, key, &mut arena, &mut cache, &dec)
        else {
            return Vec::new();
        };
        let Some(arr_ref) = v.as_array() else {
            return Vec::new();
        };
        let sl = arena.array_slice(arr_ref);
        let lim = sl.len().min(max_elems);
        let items = sl[..lim].to_vec();
        items
            .into_iter()
            .filter_map(|el| {
                self.doc
                    .resolve(el, &mut arena, &mut cache, &dec)
                    .ok()
                    .and_then(RawVal::as_f64)
            })
            .collect()
    }

    fn read_f32_vec_capped(&self, dict: DictRef, key: Atom, max_elems: usize) -> Vec<f32> {
        let dec = CodecStreamDecompressor;
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let Ok(Some(v)) = self
            .doc
            .dict_get_resolved(dict, key, &mut arena, &mut cache, &dec)
        else {
            return Vec::new();
        };
        let Some(arr_ref) = v.as_array() else {
            return Vec::new();
        };
        let sl = arena.array_slice(arr_ref);
        let lim = sl.len().min(max_elems);
        let items = sl[..lim].to_vec();
        items
            .into_iter()
            .filter_map(|el| {
                self.doc
                    .resolve(el, &mut arena, &mut cache, &dec)
                    .ok()
                    .and_then(RawVal::as_f32)
            })
            .collect()
    }

    fn load_or_get_font(&self, name: &[u8]) -> Option<u32> {
        if let Some(&id) = self.font_name_map.borrow().get(name) {
            return Some(id);
        }
        let (font_val, oid) = self.lookup_resource(Atom::FONT, name)?;
        let font_dict = font_val.as_dict()?;
        let id = self.load_font_from_dict(font_dict, oid, Some(name))?;
        self.font_name_map.borrow_mut().insert(name.to_vec(), id);
        Some(id)
    }

    fn load_font_from_dict(
        &self,
        font_dict: DictRef,
        oid: Option<ObjId>,
        parent_font_name: Option<&[u8]>,
    ) -> Option<u32> {
        let dec = CodecStreamDecompressor;

        let (subtype, base_font, is_cid) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let st = self
                .doc
                .dict_get_resolved(font_dict, Atom::SUBTYPE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_atom)
                .unwrap_or(Atom::TYPE1);
            let bf_atom = self
                .doc
                .dict_get_resolved(font_dict, Atom::BASE_FONT, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_atom);
            let bf = bf_atom
                .and_then(|a| arena.interner.resolve(a))
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_else(|| "Helvetica".to_string());
            (st, bf, st == Atom::TYPE0)
        };

        // Type 3 Font (`/CharProcs`)
        if subtype == Atom::TYPE3 {
            let mut fm = Affine2DF64::new(0.001, 0.0, 0.0, 0.001, 0.0, 0.0);
            let fm_v = self.read_f32_vec(font_dict, Atom::FONT_MATRIX);
            if fm_v.len() >= 6 {
                fm = Affine2DF64::new(
                    fm_v[0] as f64,
                    fm_v[1] as f64,
                    fm_v[2] as f64,
                    fm_v[3] as f64,
                    fm_v[4] as f64,
                    fm_v[5] as f64,
                );
            }
            let first_char = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                self.doc
                    .dict_get_resolved(font_dict, Atom::FIRST_CHAR, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0) as u16
            };
            let widths = self.read_f32_vec(font_dict, Atom::WIDTHS);
            let (encoding, differences) = self.parse_font_encoding(font_dict);
            let mut char_procs = HashMap::new();
            let resources_obj = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let cp_dict = self
                    .doc
                    .dict_get_resolved(font_dict, Atom::CHAR_PROCS, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_dict);
                if let Some(cp) = cp_dict {
                    for &(code, ref gname) in &differences {
                        let a = arena.intern(gname.as_bytes());
                        if let Some(entry) = arena.dict_get(cp, a)
                            && let Some(r) = entry.as_ref()
                        {
                            char_procs.insert(code, r.obj_id());
                        }
                    }
                    for code in 0u8..=255u8 {
                        if char_procs.contains_key(&code) {
                            continue;
                        }
                        if let Some(gname) = pedefeitor_glyph::encoding_code_to_name(encoding, code)
                        {
                            let a = arena.intern(gname.as_bytes());
                            if let Some(entry) = arena.dict_get(cp, a)
                                && let Some(r) = entry.as_ref()
                            {
                                char_procs.insert(code, r.obj_id());
                                continue;
                            }
                        }
                        if (0x21..=0x7E).contains(&code) {
                            let single = [code];
                            let a = arena.intern(&single);
                            if let Some(entry) = arena.dict_get(cp, a)
                                && let Some(r) = entry.as_ref()
                            {
                                char_procs.insert(code, r.obj_id());
                            }
                        }
                    }
                }
                arena
                    .dict_get(font_dict, Atom::RESOURCES)
                    .and_then(RawVal::as_ref)
                    .map(|r| r.obj_id())
            };

            let loaded = LoadedFont::load_cached(&FontLoadSpec {
                base_font: "Helvetica",
                font_data: None,
                is_cff: false,
                is_cid: false,
                encoding,
                differences: &differences,
                cid_to_gid_map: None,
                to_unicode: None,
                flags: 0,
                cid_is_unicode: false,
                cjk_ordering: CjkFallbackOrdering::None,
                cid_to_unicode: None,
            });
            let diff_names: HashMap<u8, String> = differences.iter().cloned().collect();
            let rf = Arc::new(ResolvedFont {
                loaded,
                base_font,
                is_cid: false,
                is_2byte: false,
                is_vertical: false,
                encoding,
                diff_names,
                predefined_cmap: PredefinedCMap::None,
                custom_cmap: None,
                first_char,
                widths,
                cid_widths: HashMap::new(),
                cid_width_ranges: Vec::new(),
                default_width: 0.0,
                missing_width: 0.0,
                has_missing_width: false,
                dw2: [880.0, -1000.0],
                cid_w2: Vec::new(),
                type3: Some(Type3Data {
                    font_matrix: fm,
                    char_procs,
                    resources_obj,
                    font_obj_id: oid,
                    parent_font_name: parent_font_name.map(|n| n.to_vec()),
                }),
            });
            let mut fonts = self.fonts.borrow_mut();
            let id = fonts.len() as u32;
            fonts.push(rf);
            return Some(id);
        }

        // Standard simple or Type0 CID font loading via `skrifa 0.50` + `read-fonts 0.47`!
        let (encoding, differences) = self.parse_font_encoding(font_dict);
        let mut predefined_cmap = PredefinedCMap::None;
        let mut custom_cmap: Option<Arc<Type0CMap>> = None;
        let mut is_2byte = false;
        let mut is_vertical = false;
        let mut cid_widths = HashMap::new();
        let mut cid_width_ranges: Vec<(u16, u16, f32)> = Vec::new();
        let mut default_width = 1000.0f32;
        let mut dw2 = [880.0f32, -1000.0];
        let mut cid_w2: Vec<(u16, u16, f32, f32, f32)> = Vec::new();
        let mut cid_to_gid_map: Option<Arc<Vec<u8>>> = None;
        let mut cjk_ordering = CjkFallbackOrdering::None;
        let mut adobe_cjk_ordering = CjkOrdering::None;
        let mut cmap_name_ordering = CjkOrdering::None;

        let mut target_dict = font_dict;
        let mut predefined_adobe_cmap: Option<Arc<Type0CMap>> = None;
        if is_cid {
            is_2byte = true;
            let (enc_val, enc_oid) = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let oid = arena
                    .dict_get(font_dict, Atom::ENCODING)
                    .and_then(RawVal::as_ref)
                    .map(|r| r.obj_id());
                let v = self
                    .doc
                    .dict_get_resolved(font_dict, Atom::ENCODING, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten();
                (v, oid)
            };
            if let Some(ev) = enc_val {
                if let Some(a) = ev.as_atom() {
                    if a == Atom::IDENTITY_V {
                        is_vertical = true;
                    }
                    if let Some(s) = self.atom_to_string(a) {
                        if s.ends_with("-V") || s == "V" {
                            is_vertical = true;
                        }
                        cmap_name_ordering = infer_cjk_ordering_from_cmap_name(s.as_bytes());
                        predefined_cmap = PredefinedCMap::from_name(s.as_bytes());
                        predefined_adobe_cmap = load_predefined_adobe_cmap(s.as_bytes());
                        if let Some(ref acm) = predefined_adobe_cmap
                            && acm.wmode == 1
                        {
                            is_vertical = true;
                        }
                    }
                } else {
                    let mut visited = SmallVec::<[ObjId; 16]>::new();
                    if let Some(cm) = self.load_type0_cmap_chain(ev, enc_oid, 0, &mut visited) {
                        if cm.wmode == 1 {
                            is_vertical = true;
                        }
                        custom_cmap = Some(cm);
                    }
                }
            }

            let desc_dict = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let arr_opt = self
                    .doc
                    .dict_get_resolved(
                        font_dict,
                        Atom::DESCENDANT_FONTS,
                        &mut arena,
                        &mut cache,
                        &dec,
                    )
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_array);
                arr_opt
                    .and_then(|ar| arena.array_slice(ar).first().copied())
                    .and_then(|v| self.doc.resolve(v, &mut arena, &mut cache, &dec).ok())
                    .and_then(RawVal::as_dict)
            };
            if let Some(dd) = desc_dict {
                target_dict = dd;
                {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    if let Ok(Some(dw)) =
                        self.doc
                            .dict_get_resolved(dd, Atom::DW, &mut arena, &mut cache, &dec)
                        && let Some(v) = dw.as_f32()
                    {
                        default_width = v;
                    }
                    if let Ok(Some(csi)) = self.doc.dict_get_resolved(
                        dd,
                        Atom::CID_SYSTEM_INFO,
                        &mut arena,
                        &mut cache,
                        &dec,
                    ) && let Some(csid) = csi.as_dict()
                        && let Ok(Some(ord)) = self.doc.dict_get_resolved(
                            csid,
                            Atom::ORDERING,
                            &mut arena,
                            &mut cache,
                            &dec,
                        )
                        && let Ok(ob) = arena.decode_string(self.doc.data, ord)
                    {
                        let ord_enum = CjkOrdering::from_ordering_bytes(&ob);
                        adobe_cjk_ordering = ord_enum;
                        cjk_ordering = match ord_enum {
                            CjkOrdering::Japan1 => CjkFallbackOrdering::Japan1,
                            CjkOrdering::Gb1 => CjkFallbackOrdering::Gb1,
                            CjkOrdering::Cns1 => CjkFallbackOrdering::Cns1,
                            CjkOrdering::Korea1 => CjkFallbackOrdering::Korea1,
                            CjkOrdering::None => CjkFallbackOrdering::None,
                        };
                    }
                    if let Ok(Some(wval)) =
                        self.doc
                            .dict_get_resolved(dd, Atom::W, &mut arena, &mut cache, &dec)
                        && let Some(war) = wval.as_array()
                    {
                        let warr = arena.array_slice(war).to_vec();
                        let mut i = 0usize;
                        while i + 1 < warr.len() {
                            let c_first = self
                                .doc
                                .resolve(warr[i], &mut arena, &mut cache, &dec)
                                .ok()
                                .and_then(RawVal::as_i64)
                                .unwrap_or(0)
                                .clamp(0, 65535) as u16;
                            if let Ok(next) =
                                self.doc.resolve(warr[i + 1], &mut arena, &mut cache, &dec)
                            {
                                if let Some(sub_ar) = next.as_array() {
                                    let sub = arena.array_slice(sub_ar).to_vec();
                                    for (k, wv) in sub.into_iter().enumerate() {
                                        if let Ok(rw) =
                                            self.doc.resolve(wv, &mut arena, &mut cache, &dec)
                                            && let Some(w) = rw.as_f32()
                                        {
                                            cid_widths.insert(c_first.wrapping_add(k as u16), w);
                                        }
                                    }
                                    i += 2;
                                    continue;
                                } else if let Some(c_last) = next.as_i64()
                                    && i + 2 < warr.len()
                                    && let Ok(rw) =
                                        self.doc.resolve(warr[i + 2], &mut arena, &mut cache, &dec)
                                    && let Some(w) = rw.as_f32()
                                {
                                    let last = c_last.clamp(c_first as i64, 65535) as u16;
                                    cid_width_ranges.push((c_first, last, w));
                                    i += 3;
                                    continue;
                                }
                            }
                            i += 1;
                        }
                    }
                    // Parse CIDFont vertical metrics `/DW2` and `/W2` (ISO 32000-1 §9.7.4.3)
                    if let Ok(Some(dw2_val)) =
                        self.doc
                            .dict_get_resolved(dd, Atom::DW2, &mut arena, &mut cache, &dec)
                        && let Some(ar) = dw2_val.as_array()
                    {
                        let sl = arena.array_slice(ar).to_vec();
                        if sl.len() >= 2
                            && let (Some(vy), Some(w1y)) = (
                                self.doc
                                    .resolve(sl[0], &mut arena, &mut cache, &dec)
                                    .ok()
                                    .and_then(RawVal::as_f32),
                                self.doc
                                    .resolve(sl[1], &mut arena, &mut cache, &dec)
                                    .ok()
                                    .and_then(RawVal::as_f32),
                            )
                        {
                            dw2 = [vy, w1y];
                        }
                    }
                    if let Ok(Some(w2_val)) =
                        self.doc
                            .dict_get_resolved(dd, Atom::W2, &mut arena, &mut cache, &dec)
                        && let Some(w2_ar) = w2_val.as_array()
                    {
                        let items = arena.array_slice(w2_ar).to_vec();
                        let mut i = 0usize;
                        while i + 1 < items.len() {
                            let Some(c_first) = self
                                .doc
                                .resolve(items[i], &mut arena, &mut cache, &dec)
                                .ok()
                                .and_then(RawVal::as_i64)
                            else {
                                i += 1;
                                continue;
                            };
                            let Ok(next) =
                                self.doc.resolve(items[i + 1], &mut arena, &mut cache, &dec)
                            else {
                                break;
                            };
                            if let Some(sub) = next.as_array() {
                                let nums: Vec<f32> = arena
                                    .array_slice(sub)
                                    .iter()
                                    .filter_map(|v| v.as_f32())
                                    .collect();
                                let mut k = 0usize;
                                let mut cid = c_first.clamp(0, 65535) as u16;
                                while k + 2 < nums.len() {
                                    cid_w2.push((cid, cid, nums[k], nums[k + 1], nums[k + 2]));
                                    cid = cid.saturating_add(1);
                                    k += 3;
                                }
                                i += 2;
                            } else if i + 4 < items.len() {
                                let c_last = next.as_i64().unwrap_or(c_first);
                                let w1y = self
                                    .doc
                                    .resolve(items[i + 2], &mut arena, &mut cache, &dec)
                                    .ok()
                                    .and_then(RawVal::as_f32)
                                    .unwrap_or(-1000.0);
                                let vx = self
                                    .doc
                                    .resolve(items[i + 3], &mut arena, &mut cache, &dec)
                                    .ok()
                                    .and_then(RawVal::as_f32)
                                    .unwrap_or(500.0);
                                let vy = self
                                    .doc
                                    .resolve(items[i + 4], &mut arena, &mut cache, &dec)
                                    .ok()
                                    .and_then(RawVal::as_f32)
                                    .unwrap_or(880.0);
                                cid_w2.push((
                                    c_first.clamp(0, 65535) as u16,
                                    c_last.clamp(0, 65535) as u16,
                                    w1y,
                                    vx,
                                    vy,
                                ));
                                i += 5;
                            } else {
                                break;
                            }
                        }
                    }
                }
                let (c2g, c2g_oid) = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    let oid = arena
                        .dict_get(dd, Atom::CID_TO_GID_MAP)
                        .and_then(RawVal::as_ref)
                        .map(|r| r.obj_id());
                    let v = self
                        .doc
                        .dict_get_resolved(dd, Atom::CID_TO_GID_MAP, &mut arena, &mut cache, &dec)
                        .ok()
                        .flatten();
                    (v, oid)
                };
                if let Some(cv) = c2g
                    && let Some(meta) = self.resolve_stream_meta(cv)
                {
                    cid_to_gid_map = self.decode_font_stream_cached(meta, c2g_oid);
                }
            }
        }

        let first_char = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            self.doc
                .dict_get_resolved(font_dict, Atom::FIRST_CHAR, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0) as u16
        };
        let widths = self.read_f32_vec(font_dict, Atom::WIDTHS);

        // Extract FontDescriptor -> embedded FontFile / FontFile2 / FontFile3, Flags, MissingWidth
        let (font_data, is_cff, flags, missing_width, has_missing_width) = {
            let fd = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                self.doc
                    .dict_get_resolved(
                        target_dict,
                        Atom::FONT_DESCRIPTOR,
                        &mut arena,
                        &mut cache,
                        &dec,
                    )
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_dict)
            };
            if let Some(fd) = fd {
                let (fl, mw_opt, f1, f2, f3) = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    let fl = self
                        .doc
                        .dict_get_resolved(fd, Atom::FLAGS, &mut arena, &mut cache, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_i64)
                        .unwrap_or(0) as u32;
                    let mw_opt = self
                        .doc
                        .dict_get_resolved(fd, Atom::MISSING_WIDTH, &mut arena, &mut cache, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_f32);
                    let get_stream = |k: Atom, a: &mut ParseArena<'bump>, c: &mut ObjStmCache| {
                        let oid = a
                            .dict_get(fd, k)
                            .and_then(RawVal::as_ref)
                            .map(|r| r.obj_id());
                        self.doc
                            .dict_get_resolved(fd, k, a, c, &dec)
                            .ok()
                            .flatten()
                            .and_then(RawVal::as_stream_idx)
                            .and_then(|idx| a.stream_meta(idx))
                            .map(|m| (m, oid))
                    };
                    let f2 = get_stream(Atom::FONT_FILE2, &mut arena, &mut cache);
                    let f3 = get_stream(Atom::FONT_FILE3, &mut arena, &mut cache);
                    let f1 = get_stream(Atom::FONT_FILE, &mut arena, &mut cache);
                    (fl, mw_opt, f1, f2, f3)
                };
                let (mw, has_mw) = match mw_opt {
                    Some(v) => (v, true),
                    None => (0.0, false),
                };
                if let Some((m, oid)) = f2 {
                    (
                        self.decode_font_stream_cached(m, oid),
                        false,
                        fl,
                        mw,
                        has_mw,
                    )
                } else if let Some((m, oid)) = f3 {
                    (self.decode_font_stream_cached(m, oid), true, fl, mw, has_mw)
                } else if let Some((m, oid)) = f1 {
                    (
                        self.decode_font_stream_cached(m, oid),
                        false,
                        fl,
                        mw,
                        has_mw,
                    )
                } else {
                    (None, false, fl, mw, has_mw)
                }
            } else {
                (None, false, 0, 0.0, false)
            }
        };

        let decode_to_unicode = || {
            let (tu, tu_oid) = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let oid = arena
                    .dict_get(font_dict, Atom::TO_UNICODE)
                    .and_then(RawVal::as_ref)
                    .map(|r| r.obj_id());
                let v = self
                    .doc
                    .dict_get_resolved(font_dict, Atom::TO_UNICODE, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten();
                (v, oid)
            };
            tu.and_then(|v| self.resolve_stream_meta(v))
                .and_then(|m| self.decode_stream_obj(m, tu_oid).ok())
        };
        // Embedded CID fonts map CID->GID via `/CIDToGIDMap`, CFF charset, or identity without
        // consulting `/ToUnicode` (ISO 32000-1 §9.10.2). Only decode `/ToUnicode` lazily if the
        // embedded CID font turns out corrupt and falls back to a system font.
        let skip_cid_tu = is_cid && font_data.is_some();
        let to_unicode = if skip_cid_tu {
            None
        } else {
            decode_to_unicode()
        };

        // For non-embedded CJK CID fonts, resolve CJK fallback ordering from CIDSystemInfo,
        // predefined CMap name, or `/BaseFont` name, and attach the Adobe CID -> Unicode table
        // whenever CIDs belong to an Adobe CJK character collection.
        if is_cid {
            if adobe_cjk_ordering == CjkOrdering::None && cmap_name_ordering != CjkOrdering::None {
                adobe_cjk_ordering = cmap_name_ordering;
            }
            if cjk_ordering == CjkFallbackOrdering::None {
                let inferred = if adobe_cjk_ordering != CjkOrdering::None {
                    adobe_cjk_ordering
                } else {
                    infer_cjk_ordering_from_font_name(&base_font)
                };
                cjk_ordering = match inferred {
                    CjkOrdering::Japan1 => CjkFallbackOrdering::Japan1,
                    CjkOrdering::Gb1 => CjkFallbackOrdering::Gb1,
                    CjkOrdering::Cns1 => CjkFallbackOrdering::Cns1,
                    CjkOrdering::Korea1 => CjkFallbackOrdering::Korea1,
                    CjkOrdering::None => CjkFallbackOrdering::None,
                };
            }
        }
        let use_adobe_cmap_fallback = is_cid
            && custom_cmap.is_none()
            && !predefined_cmap.is_active()
            && predefined_adobe_cmap.is_some();
        let adobe_c2u =
            if is_cid && adobe_cjk_ordering != CjkOrdering::None && !predefined_cmap.is_active() {
                adobe_cid_to_unicode(adobe_cjk_ordering)
            } else {
                None
            };

        // Embedded CID fonts using predefined Adobe CJK CMaps map character codes directly to
        // Adobe CIDs (for CFF CID charsets and TrueType `/CIDToGIDMap`), NOT Unicode BMP.
        // Only non-embedded system CJK fallback fonts decode predefined CMaps to Unicode!
        let cid_is_unicode_initial = predefined_cmap.is_active()
            && !(font_data.is_some() && predefined_adobe_cmap.is_some());
        let mut loaded = LoadedFont::load_cached_arc(
            &FontLoadSpec {
                base_font: &base_font,
                font_data: font_data.as_deref().map(Vec::as_slice),
                is_cff,
                is_cid,
                encoding,
                differences: &differences,
                cid_to_gid_map: cid_to_gid_map.as_deref().map(Vec::as_slice),
                to_unicode: to_unicode.as_deref(),
                flags,
                cid_is_unicode: cid_is_unicode_initial,
                cjk_ordering,
                cid_to_unicode: adobe_c2u,
            },
            font_data.clone(),
        );
        if skip_cid_tu && loaded.is_fallback() {
            let tu_fb = decode_to_unicode();
            if tu_fb.is_some() || !cid_is_unicode_initial || adobe_c2u.is_some() {
                loaded = LoadedFont::load_cached_arc(
                    &FontLoadSpec {
                        base_font: &base_font,
                        font_data: font_data.as_deref().map(Vec::as_slice),
                        is_cff,
                        is_cid,
                        encoding,
                        differences: &differences,
                        cid_to_gid_map: cid_to_gid_map.as_deref().map(Vec::as_slice),
                        to_unicode: tu_fb.as_deref(),
                        flags,
                        cid_is_unicode: predefined_cmap.is_active(),
                        cjk_ordering,
                        cid_to_unicode: adobe_c2u,
                    },
                    font_data.clone(),
                );
            }
        }
        if (!loaded.is_fallback() || use_adobe_cmap_fallback)
            && custom_cmap.is_none()
            && let Some(acm) = predefined_adobe_cmap
        {
            custom_cmap = Some(acm);
            predefined_cmap = PredefinedCMap::None;
        }

        let diff_names: HashMap<u8, String> = differences.iter().cloned().collect();
        let rf = Arc::new(ResolvedFont {
            loaded,
            base_font,
            is_cid,
            is_2byte,
            is_vertical,
            encoding,
            diff_names,
            predefined_cmap,
            custom_cmap,
            first_char,
            widths,
            cid_widths,
            cid_width_ranges,
            default_width,
            missing_width,
            has_missing_width,
            dw2,
            cid_w2,
            type3: None,
        });
        let mut fonts = self.fonts.borrow_mut();
        let id = fonts.len() as u32;
        fonts.push(rf);
        Some(id)
    }

    /// Recursively load a Type 0 `/Encoding` CMap stream and any `/UseCMap` inheritance chain
    /// (indirect stream ref, inline stream, or predefined Adobe CMap name), up to depth 16.
    fn load_type0_cmap_chain(
        &self,
        enc_val: RawVal,
        enc_oid: Option<ObjId>,
        depth: u32,
        visited: &mut SmallVec<[ObjId; 16]>,
    ) -> Option<Arc<Type0CMap>> {
        if depth >= 16 {
            return None;
        }
        if let Some(oid) = enc_oid {
            if visited.contains(&oid) {
                return None;
            }
            visited.push(oid);
        }
        if let Some(a) = enc_val.as_atom() {
            let s = self.atom_to_string(a)?;
            return load_predefined_adobe_cmap(s.as_bytes());
        }
        let meta = self.resolve_stream_meta(enc_val)?;
        let cm_bytes = self.decode_stream_obj(meta, enc_oid).ok()?;
        let mut parsed = parse_type0_cmap_stream(&cm_bytes);

        let dec = CodecStreamDecompressor;
        let (use_val, use_oid) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let oid = arena
                .dict_get(meta.dict, Atom::USE_CMAP)
                .and_then(RawVal::as_ref)
                .map(|r| r.obj_id());
            let v = self
                .doc
                .dict_get_resolved(meta.dict, Atom::USE_CMAP, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            (v, oid)
        };
        if let Some(uv) = use_val {
            if let Some(parent) = self.load_type0_cmap_chain(uv, use_oid, depth + 1, visited) {
                parsed.set_parent(parent);
            }
        } else if let Some(ref pname) = parsed.use_cmap_name
            && let Some(parent) = load_predefined_adobe_cmap(pname.as_bytes())
        {
            parsed.set_parent(parent);
        }
        Some(Arc::new(parsed))
    }

    fn parse_font_encoding(&self, font_dict: DictRef) -> (SimpleEncodingKind, Vec<(u8, String)>) {
        let dec = CodecStreamDecompressor;
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let Ok(Some(enc)) =
            self.doc
                .dict_get_resolved(font_dict, Atom::ENCODING, &mut arena, &mut cache, &dec)
        else {
            return (SimpleEncodingKind::BuiltIn, Vec::new());
        };
        let atom_to_enc = |a: Atom| match a {
            Atom::WIN_ANSI_ENCODING => SimpleEncodingKind::WinAnsi,
            Atom::MAC_ROMAN_ENCODING => SimpleEncodingKind::MacRoman,
            Atom::STANDARD_ENCODING => SimpleEncodingKind::Standard,
            _ => SimpleEncodingKind::BuiltIn,
        };
        if let Some(a) = enc.as_atom() {
            return (atom_to_enc(a), Vec::new());
        }
        let Some(ed) = enc.as_dict() else {
            return (SimpleEncodingKind::BuiltIn, Vec::new());
        };
        let base = self
            .doc
            .dict_get_resolved(ed, Atom::BASE_ENCODING, &mut arena, &mut cache, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_atom)
            .map(atom_to_enc)
            .unwrap_or(SimpleEncodingKind::BuiltIn);
        let mut diffs = Vec::new();
        if let Ok(Some(dv)) =
            self.doc
                .dict_get_resolved(ed, Atom::DIFFERENCES, &mut arena, &mut cache, &dec)
            && let Some(ar) = dv.as_array()
        {
            let arr = arena.array_slice(ar).to_vec();
            let mut cur_code = 0u32;
            for item in arr {
                if let Some(n) = item.as_i64() {
                    cur_code = n.clamp(0, 255) as u32;
                } else if let Some(a) = item.as_atom()
                    && let Some(nb) = arena.interner.resolve(a)
                {
                    if cur_code <= 255 {
                        diffs.push((cur_code as u8, String::from_utf8_lossy(nb).into_owned()));
                    }
                    cur_code = cur_code.saturating_add(1);
                }
            }
        }
        (base, diffs)
    }

    /// Transduce a `/Form` XObject (or annotation appearance stream), caching unique `/Form`
    /// `ObjId`s as `FormTemplate` ranges and instancing repeat `/FmX Do` calls via composed
    /// `TransformEntry` offsets!
    fn render_form_obj(
        &self,
        form_id: ObjId,
        annot_rect: Option<RectF32>,
        gs: &GraphicsState,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let max_form_depth = if self.doc.limits.max_nesting_depth >= 64 {
            self.doc.limits.max_nesting_depth.max(512)
        } else {
            self.doc.limits.max_nesting_depth
        };
        if self.depth >= max_form_depth || self.active_forms.contains(&form_id) {
            return Ok(());
        }
        let dec = CodecStreamDecompressor;
        let cached_meta = if let Some(m) = self.form_meta_cache.borrow().get(&form_id.0).cloned() {
            m
        } else {
            let tmp_bump = Bump::new();
            let mut ta = ParseArena::new(&tmp_bump);
            let mut tc = ObjStmCache::new();
            let obj = self.doc.load_object(form_id, &mut ta, &mut tc, &dec)?;
            let Some(idx) = obj.as_stream_idx() else {
                return Ok(());
            };
            let Some(m) = ta.stream_meta(idx) else {
                return Ok(());
            };
            let read_small_f32 = |k: Atom,
                                  lim: usize,
                                  a: &mut ParseArena<'_>,
                                  c: &mut ObjStmCache|
             -> SmallVec<[f32; 6]> {
                let mut out = SmallVec::new();
                if let Ok(Some(v)) = self.doc.dict_get_resolved(m.dict, k, a, c, &dec)
                    && let Some(ar) = v.as_array()
                {
                    let sl = a.array_slice(ar);
                    let copy: SmallVec<[RawVal; 6]> =
                        sl[..sl.len().min(lim)].iter().copied().collect();
                    for el in copy {
                        if let Ok(rv) = self.doc.resolve(el, a, c, &dec)
                            && let Some(fv) = rv.as_f32()
                        {
                            out.push(fv);
                        }
                    }
                }
                out
            };
            let bbox_v = read_small_f32(Atom::BBOX, 4, &mut ta, &mut tc);
            let bbox = if bbox_v.len() >= 4 {
                RectF32::new(bbox_v[0], bbox_v[1], bbox_v[2], bbox_v[3]).normalized()
            } else {
                RectF32::new(0.0, 0.0, 1000.0, 1000.0)
            };
            let mat_v = read_small_f32(Atom::MATRIX, 6, &mut ta, &mut tc);
            let matrix = if mat_v.len() >= 6 {
                Affine2DF64::new(
                    mat_v[0] as f64,
                    mat_v[1] as f64,
                    mat_v[2] as f64,
                    mat_v[3] as f64,
                    mat_v[4] as f64,
                    mat_v[5] as f64,
                )
            } else {
                Affine2DF64::IDENTITY
            };
            let group_info = self
                .doc
                .dict_get_resolved(m.dict, Atom::GROUP, &mut ta, &mut tc, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_dict)
                .map(|gd| {
                    let iso = self
                        .doc
                        .dict_get_resolved(gd, Atom::I, &mut ta, &mut tc, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_bool)
                        .unwrap_or(false);
                    let ko = self
                        .doc
                        .dict_get_resolved(gd, Atom::K, &mut ta, &mut tc, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_bool)
                        .unwrap_or(false);
                    (iso, ko)
                });
            let has_composite_blend_forms = self
                .doc
                .dict_get_resolved(m.dict, Atom::RESOURCES, &mut ta, &mut tc, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_dict)
                .is_some_and(|rd| {
                    let has_non_normal_bm = self
                        .doc
                        .dict_get_resolved(rd, Atom::EXT_G_STATE, &mut ta, &mut tc, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_dict)
                        .is_some_and(|gsd| {
                            let entries = ta.dict_slice(gsd).to_vec();
                            entries.into_iter().take(32).any(|e| {
                                let Ok(rv) = self.doc.resolve(e.val, &mut ta, &mut tc, &dec) else {
                                    return false;
                                };
                                let Some(egd) = rv.as_dict() else {
                                    return false;
                                };
                                let Ok(Some(bm_v)) = self.doc.dict_get_resolved(
                                    egd,
                                    Atom::BM,
                                    &mut ta,
                                    &mut tc,
                                    &dec,
                                ) else {
                                    return false;
                                };
                                if let Some(a) = bm_v.as_atom() {
                                    !matches!(a, Atom::NORMAL | Atom::COMPATIBLE)
                                } else if let Some(ar) = bm_v.as_array() {
                                    let items = ta.array_slice(ar).to_vec();
                                    items.into_iter().take(4).any(|it| {
                                        self.doc
                                            .resolve(it, &mut ta, &mut tc, &dec)
                                            .ok()
                                            .and_then(RawVal::as_atom)
                                            .is_some_and(|a| {
                                                !matches!(a, Atom::NORMAL | Atom::COMPATIBLE)
                                            })
                                    })
                                } else {
                                    false
                                }
                            })
                        });
                    if !has_non_normal_bm {
                        return false;
                    }
                    self.doc
                        .dict_get_resolved(rd, Atom::XOBJECT, &mut ta, &mut tc, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_dict)
                        .is_some_and(|xd| {
                            let entries = ta.dict_slice(xd).to_vec();
                            entries.into_iter().take(16).any(|e| {
                                let Ok(rv) = self.doc.resolve(e.val, &mut ta, &mut tc, &dec) else {
                                    return false;
                                };
                                let Some(si) = rv.as_stream_idx() else {
                                    return false;
                                };
                                let Some(cm) = ta.stream_meta(si) else {
                                    return false;
                                };
                                self.doc
                                    .dict_get_resolved(
                                        cm.dict,
                                        Atom::SUBTYPE,
                                        &mut ta,
                                        &mut tc,
                                        &dec,
                                    )
                                    .ok()
                                    .flatten()
                                    .and_then(RawVal::as_atom)
                                    == Some(Atom::FORM)
                            })
                        })
                });
            let oc_visible = ta.dict_get(m.dict, Atom::OC).is_none_or(|oc_raw| {
                self.oc
                    .is_oc_val_visible(self.doc, oc_raw, &mut ta, &mut tc, &dec)
            });
            let parsed = CachedFormMeta {
                bbox,
                matrix,
                group_info,
                is_empty: m.data_len == 0,
                oc_visible,
                has_composite_blend_forms,
            };
            self.form_meta_cache
                .borrow_mut()
                .insert(form_id.0, parsed.clone());
            parsed
        };
        if cached_meta.is_empty || !cached_meta.oc_visible {
            return Ok(());
        }
        // Enforce global scene memory budget at all depths, and cap nested (`depth > 0`) Form
        // invocations unconditionally BEFORE DAG memoization so uncacheable exponential Form
        // DAG bombs can never escape limits, while flat top-level (`depth == 0`) template
        // invocations remain bounded by `ops_executed` and `max_page_scene_bytes`.
        if self.depth > 0 {
            let form_calls = self.form_calls.get().saturating_add(1);
            self.form_calls.set(form_calls);
            if form_calls > 100_000 {
                return Err(PdfError::LimitExceeded("max_form_invocations"));
            }
        }
        page.check_scene_budget(0)?;

        let bbox = cached_meta.bbox;
        let mut form_mat = cached_meta.matrix;
        let group_info = cached_meta.group_info;

        if let Some(ar) = annot_rect {
            let tb = form_mat.transform_rect_f32(bbox);
            let sx = if tb.width() > 1e-4 {
                ar.width() as f64 / tb.width() as f64
            } else {
                1.0
            };
            let sy = if tb.height() > 1e-4 {
                ar.height() as f64 / tb.height() as f64
            } else {
                1.0
            };
            let fit = Affine2DF64::new(
                sx,
                0.0,
                0.0,
                sy,
                ar.x0 as f64 - tb.x0 as f64 * sx,
                ar.y0 as f64 - tb.y0 as f64 * sy,
            );
            form_mat = fit.pre_concat(form_mat);
        }

        let eff_ctm = gs.ctm.pre_concat(form_mat);

        let is_plain_reusable = group_info.is_none()
            && annot_rect.is_none()
            && gs.soft_mask.is_none()
            && gs.smask_idx.is_none()
            && gs.blend_mode == PdfBlendMode::Normal
            && (gs.fill_alpha - 1.0).abs() < 1e-4
            && gs.fill_pattern.is_none()
            && gs.stroke_pattern.is_none()
            && eff_ctm.is_axis_aligned();
        let sx_q = (eff_ctm.0[0].hypot(eff_ctm.0[1]) * 1024.0)
            .round()
            .clamp(0.0, i32::MAX as f64) as i32;
        let sy_q = (eff_ctm.0[2].hypot(eff_ctm.0[3]) * 1024.0)
            .round()
            .clamp(0.0, i32::MAX as f64) as i32;
        let stroke_style_sig = hash_form_stroke_style(gs);
        let tmpl_key: FormTemplateKey = (
            form_id.0,
            pack_fill_color(gs),
            pack_stroke_color(gs),
            gs.line_width.to_bits(),
            gs.fill_alpha.to_bits(),
            gs.stroke_alpha.to_bits(),
            gs.text.font_id.unwrap_or(u32::MAX),
            gs.text.font_size.to_bits(),
            sx_q,
            sy_q,
            stroke_style_sig,
        );

        // Record Form visit count BEFORE template instancing so recursive Form DAGs
        // transition promptly to O(1) bitmap memoization instead of compounding instance copies.
        let dmc_visits = self
            .doc_media_cache
            .map(|dmc| dmc.record_form_visit(form_id.0))
            .unwrap_or(0);

        // Template instancing fast path for flat top-level repeated `/FmX Do` calls with matching
        // inherited state (nested recursive DAG nodes at `depth >= 1` are evaluated by the
        // O(depth) Form DAG bitmap cache below first so 10^N DAGs never copy instances!).
        if self.depth == 0
            && is_plain_reusable
            && let Some(tmpl) = self.form_templates.borrow().get(&tmpl_key).cloned()
            && page.instantiate_form_template(&tmpl, eff_ctm.to_f32(), gs.scissor)
        {
            return Ok(());
        }

        let dev_bbox = eff_ctm.transform_rect_f32(bbox);
        let fw = bbox.width() as f64;
        let fh = bbox.height() as f64;
        let px_w = (eff_ctm.0[0] * fw).hypot(eff_ctm.0[1] * fw);
        let px_h = (eff_ctm.0[2] * fh).hypot(eff_ctm.0[3] * fh);
        if px_w < 1e-4 && px_h < 1e-4 {
            return Ok(());
        }

        let form_scissor = {
            let b = dev_bbox.to_device_bbox(page.page_width_px(), page.page_height_px());
            gs.scissor.intersect(ScissorRect {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            })
        };
        if form_scissor.is_empty() {
            return Ok(());
        }

        // ---- Form XObject DAG & Cross-Page Mip-Cached Raster Memoization ----
        // Quantizes isolated transparency groups to power-of-2 mip buckets (at >=1.5x screen
        // density) so exponential self-similar Form DAGs collapse from O(k^depth) to O(depth).
        if let Some(dmc) = self.doc_media_cache
            && annot_rect.is_none()
            && gs.fill_pattern.is_none()
            && gs.stroke_pattern.is_none()
            && fw > 1e-4
            && fh > 1e-4
        {
            const MAX_INLINE_DAG_DEPTH: u32 = 3;
            const MAX_DAG_SUPERSAMPLE: f64 = 32.0;
            let visits = dmc_visits;
            let is_isolated_non_knockout = matches!(group_info, Some((true, false)));
            let is_root_blend_dag = self.depth == 0
                && !self.exact_blend_dag
                && is_isolated_non_knockout
                && cached_meta.has_composite_blend_forms
                && px_w >= 64.0
                && px_h >= 64.0
                && px_w <= 2048.0
                && px_h <= 2048.0;
            // Inline shallow isolated blend groups directly inside the root DAG so the
            // supersampled evaluator can resolve multi-level non-linear blends point-by-point.
            let inline_nested_blend_dag = self.depth > 0
                && self.depth < MAX_INLINE_DAG_DEPTH
                && self.exact_blend_dag
                && is_isolated_non_knockout
                && cached_meta.has_composite_blend_forms;
            let can_cache_isolated = is_isolated_non_knockout
                && !inline_nested_blend_dag
                && (is_root_blend_dag
                    || (((self.depth >= 1 && self.exact_blend_dag) || visits >= 4)
                        && px_w <= 2048.0
                        && px_h <= 2048.0));
            let can_cache_non_isolated = group_info.is_none()
                && ((self.depth >= 1 && visits >= 2)
                    || (self.depth == 0
                        && eff_ctm.is_axis_aligned()
                        && visits >= 32
                        && (px_w >= 32.0 && px_h >= 32.0 || visits >= 128)))
                && gs.blend_mode == PdfBlendMode::Normal
                && !gs.in_knockout_group
                && gs.smask_idx.is_none()
                && gs.fill_alpha >= 0.999
                && gs.stroke_alpha >= 0.999
                && px_w >= 8.0
                && px_h >= 8.0
                && px_w <= 2048.0
                && px_h <= 2048.0
                && dmc.get_form_normal_only(form_id.0) != Some(false);

            if (can_cache_isolated || can_cache_non_isolated)
                && !dmc.form_has_hairline(form_id.0)
                && (is_root_blend_dag || dmc.should_cache_form_bitmap(form_id.0))
            {
                let page_tag = if gs.text.font_id.is_some() {
                    self.fallback_res_owner.map_or(1, |(id, _)| id.0)
                } else {
                    0
                };
                let state_sig = hash_form_state(gs, page_tag);
                let page_aligned_root = is_root_blend_dag && !eff_ctm.is_axis_aligned();
                let (tex_w, tex_h) = if page_aligned_root {
                    // Render rotated root recursive transparency DAG directly in output
                    // page-scissor pixel space with in-register supersampling and exact
                    // subpixel `/BBox` quad clipping (1-to-1 blit, avoiding rotation box-blur).
                    (
                        (form_scissor.x1 - form_scissor.x0).clamp(1, 2048),
                        (form_scissor.y1 - form_scissor.y0).clamp(1, 2048),
                    )
                } else if is_root_blend_dag {
                    (
                        px_w.round().clamp(1.0, 2048.0) as u16,
                        px_h.round().clamp(1.0, 2048.0) as u16,
                    )
                } else if can_cache_isolated {
                    let mip = |px: f64| -> u16 {
                        if self.exact_blend_dag {
                            let max_cap = if self.depth <= MAX_INLINE_DAG_DEPTH {
                                4096.0
                            } else {
                                2048.0
                            };
                            let target =
                                (px * MAX_DAG_SUPERSAMPLE).ceil().clamp(512.0, max_cap) as u32;
                            target.next_power_of_two().clamp(512, max_cap as u32) as u16
                        } else {
                            quantize_form_mip(px)
                        }
                    };
                    (mip(px_w), mip(px_h))
                } else if self.depth >= 1 {
                    (quantize_form_mip(px_w), quantize_form_mip(px_h))
                } else {
                    let ss = if px_w.max(px_h) < 128.0 {
                        4.0
                    } else if px_w.max(px_h) < 512.0 {
                        2.0
                    } else {
                        1.0
                    };
                    (
                        (px_w * ss).ceil().clamp(64.0, 2048.0) as u16,
                        (px_h * ss).ceil().clamp(64.0, 2048.0) as u16,
                    )
                };
                let bkey = (form_id.0, tex_w, tex_h, state_sig);
                let cached_img = if !page_aligned_root && let Some(hit) = dmc.get_form_bitmap(&bkey)
                {
                    dmc.record_form_bitmap_hit(form_id.0);
                    Some(hit)
                } else {
                    if !page_aligned_root {
                        dmc.record_form_bitmap_miss(form_id.0);
                    }
                    let tw_u32 = tex_w as u32;
                    let th_u32 = tex_h as u32;
                    let (local_ctm, root_clip_quad) = if page_aligned_root {
                        let lc = Affine2DF64::translate(
                            -(form_scissor.x0 as f64),
                            -(form_scissor.y0 as f64),
                        )
                        .pre_concat(eff_ctm);
                        let p0 = lc.transform_point(bbox.x0 as f64, bbox.y0 as f64);
                        let p1 = lc.transform_point(bbox.x1 as f64, bbox.y0 as f64);
                        let p2 = lc.transform_point(bbox.x1 as f64, bbox.y1 as f64);
                        let p3 = lc.transform_point(bbox.x0 as f64, bbox.y1 as f64);
                        let mut pts = [
                            (p0.0 as f32, p0.1 as f32),
                            (p1.0 as f32, p1.1 as f32),
                            (p2.0 as f32, p2.1 as f32),
                            (p3.0 as f32, p3.1 as f32),
                        ];
                        let area2 = (pts[1].0 - pts[0].0) * (pts[2].1 - pts[0].1)
                            - (pts[1].1 - pts[0].1) * (pts[2].0 - pts[0].0);
                        if area2 < 0.0 {
                            pts.swap(1, 3);
                        }
                        (lc, Some(pts))
                    } else {
                        let sx = tw_u32 as f64 / fw;
                        let sy = th_u32 as f64 / fh;
                        (
                            Affine2DF64::new(
                                sx,
                                0.0,
                                0.0,
                                -sy,
                                -(bbox.x0 as f64) * sx,
                                (bbox.y1 as f64) * sy,
                            ),
                            None,
                        )
                    };
                    let mut sub_gs = gs.clone();
                    sub_gs.ctm = local_ctm;
                    sub_gs.scissor = ScissorRect::full(tw_u32, th_u32);
                    sub_gs.clip_pushes_in_frame = 0;
                    sub_gs.group_slot = 0;
                    sub_gs.soft_mask = None;
                    sub_gs.smask_idx = None;
                    sub_gs.in_knockout_group = false;
                    if can_cache_isolated {
                        sub_gs.fill_alpha = 1.0;
                        sub_gs.stroke_alpha = 1.0;
                        sub_gs.blend_mode = PdfBlendMode::Normal;
                    }

                    let sub_bump = Bump::new();
                    let mut sub_arena = ParseArena::new(&sub_bump);
                    let mut sub_cache = ObjStmCache::new();
                    let sub_loaded = self
                        .doc
                        .load_object(form_id, &mut sub_arena, &mut sub_cache, &dec)
                        .ok()
                        .and_then(|o| o.as_stream_idx())
                        .and_then(|idx| sub_arena.stream_meta(idx))
                        .map(|m| {
                            let own_res = self
                                .doc
                                .dict_get_resolved(
                                    m.dict,
                                    Atom::RESOURCES,
                                    &mut sub_arena,
                                    &mut sub_cache,
                                    &dec,
                                )
                                .ok()
                                .flatten()
                                .and_then(RawVal::as_dict);
                            if let Some(r) = own_res {
                                (m, Some(r), Some((form_id, false)))
                            } else {
                                let inh =
                                    self.load_fallback_resources(&mut sub_arena, &mut sub_cache);
                                (m, inh, self.fallback_res_owner)
                            }
                        });
                    if let Some((sub_meta, sub_res, sub_fb)) = sub_loaded {
                        let mut active_forms = self.active_forms.clone();
                        active_forms.push(form_id);
                        let sub_ctx = PageTransducerCtx {
                            doc: self.doc,
                            arena: RefCell::new(sub_arena),
                            cache: RefCell::new(sub_cache),
                            resources: sub_res,
                            fallback_res_owner: sub_fb,
                            page_base_ctm: Cell::new(local_ctm),
                            depth: self.depth + 1,
                            active_forms,
                            active_type3: self.active_type3.clone(),
                            pattern_for_avg: self.pattern_for_avg,
                            pattern_screen_scale: self.pattern_screen_scale,
                            exact_blend_dag: self.exact_blend_dag
                                || is_root_blend_dag
                                || can_cache_isolated,
                            oc: Arc::clone(&self.oc),
                            fonts: RefCell::new(self.fonts.borrow().clone()),
                            font_name_map: RefCell::new(HashMap::new()),
                            form_templates: RefCell::new(HashMap::new()),
                            form_meta_cache: RefCell::new(HashMap::new()),
                            image_cache: RefCell::new(HashMap::new()),
                            doc_media_cache: self.doc_media_cache,
                            cs_cache: RefCell::new(HashMap::new()),
                            default_device_cs: RefCell::new(None),
                            xobject_kind_cache: RefCell::new(HashMap::new()),
                            smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
                            tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
                            form_calls: std::rc::Rc::clone(&self.form_calls),
                            ops_executed: std::rc::Rc::clone(&self.ops_executed),
                            inline_tiling_visits: std::rc::Rc::clone(&self.inline_tiling_visits),
                        };
                        let mut sub_page = TransducedPage::new(tw_u32, th_u32);
                        sub_page.viewport.bg_rgba8 = 0x0000_0000;
                        sub_page.max_page_scene_bytes = self.doc.limits.max_page_scene_bytes;
                        let mut sub_state = StreamTransduceState::new(sub_gs);
                        sub_state.ops_executed = self.ops_executed.get();
                        let sub_res_exec = stream_content_meta_into_page(
                            self.doc,
                            sub_meta,
                            Some(form_id),
                            &mut sub_state,
                            &sub_ctx,
                            atlas,
                            &mut sub_page,
                        );
                        self.ops_executed
                            .set(self.ops_executed.get().max(sub_state.ops_executed));
                        match sub_res_exec {
                            Err(PdfError::LimitExceeded(msg)) => {
                                return Err(PdfError::LimitExceeded(msg));
                            }
                            Err(_) => None,
                            Ok(()) => {
                                sub_state.finish(&mut sub_page);
                                // Device-resolution hairlines (`0 w`, ISO 32000-1 §8.4.3.2) are
                                // invariant to CTM scale and must not be cached in supersampled
                                // mipmap bitmaps where downsampling shrinks them below 1 device px.
                                let resampled_hairline = sub_state.used_hairline_stroke
                                    && !page_aligned_root
                                    && ((tw_u32 as f64 - px_w).abs() > 0.5
                                        || (th_u32 as f64 - px_h).abs() > 0.5);
                                if resampled_hairline {
                                    dmc.mark_form_has_hairline(form_id.0);
                                }
                                let ok_to_cache = if resampled_hairline {
                                    false
                                } else if can_cache_isolated {
                                    true
                                } else {
                                    let normal_only =
                                        sub_page.soft_masks.is_empty()
                                            && sub_page.instances.as_slice().iter().all(|inst| {
                                                inst.blend_mode() == PdfBlendMode::Normal
                                            });
                                    dmc.insert_form_normal_only(form_id.0, normal_only);
                                    normal_only
                                };
                                if ok_to_cache {
                                    let img = if is_root_blend_dag {
                                        // Store root supersampled blend DAG in straight 16-bit RGBA
                                        // so compositing onto the page rounds to `u8` once (eliminating
                                        // double-u8 quantization on light pixels).
                                        let mut slab16 = PageAlignedSlab::<u16>::for_overwrite(
                                            (tw_u32 as usize) * (th_u32 as usize) * 4,
                                        );
                                        if crate::cpu_render::try_render_root_blend_dag_ss_u16(
                                            &sub_page,
                                            slab16.as_mut_slice(),
                                            32,
                                            root_clip_quad,
                                        ) {
                                            TransducedImage::rgba16_straight(tw_u32, th_u32, slab16)
                                        } else {
                                            let mut slab = PageAlignedSlab::<u8>::for_overwrite(
                                                (tw_u32 as usize) * (th_u32 as usize) * 4,
                                            );
                                            atlas.with_snapshot(|snap| {
                                                render_transduced_page_cpu(
                                                    &sub_page,
                                                    snap,
                                                    slab.as_mut_slice(),
                                                );
                                            });
                                            TransducedImage::rgba8_with_tile_mask(
                                                tw_u32, th_u32, slab,
                                            )
                                        }
                                    } else {
                                        let mut slab = PageAlignedSlab::<u8>::for_overwrite(
                                            (tw_u32 as usize) * (th_u32 as usize) * 4,
                                        );
                                        let rendered_ss = self.exact_blend_dag
                                            && crate::cpu_render::try_render_blend_dag_ss_u8(
                                                &sub_page,
                                                slab.as_mut_slice(),
                                                1,
                                                None,
                                            );
                                        if !rendered_ss {
                                            atlas.with_snapshot(|snap| {
                                                render_transduced_page_cpu(
                                                    &sub_page,
                                                    snap,
                                                    slab.as_mut_slice(),
                                                );
                                            });
                                        }
                                        TransducedImage::rgba8_with_tile_mask(tw_u32, th_u32, slab)
                                    };
                                    if !page_aligned_root {
                                        dmc.insert_form_bitmap(bkey, img.clone());
                                    }
                                    Some(img)
                                } else {
                                    None
                                }
                            }
                        }
                    } else {
                        None
                    }
                };

                if let Some(img) = cached_img {
                    let (iw, ih) = img.dimensions();
                    let img_idx = page.push_image(img);
                    // `header[3] == 3` enables exact nearest-neighbor point sampling for intermediate
                    // recursive Form DAG levels and 1-to-1 page-aligned root DAG blits.
                    let mode_flag = if self.exact_blend_dag || page_aligned_root {
                        3
                    } else {
                        0
                    };
                    let paint_idx = page.push_paint(PaintShadingRecord {
                        header: [paint_kind::IMAGE, img_idx, 0, mode_flag],
                        params0: [0.0, 0.0, 1.0, 1.0],
                        params1: [iw as f32, ih as f32, 0.0, 0.0],
                        params2: [1.0, 1.0, 1.0, 1.0],
                    });
                    let unit_to_dev = if page_aligned_root {
                        Affine2D([
                            tex_w as f32,
                            0.0,
                            0.0,
                            -(tex_h as f32),
                            form_scissor.x0 as f32,
                            form_scissor.y1 as f32,
                        ])
                    } else {
                        // Map unit square `(0..1, 0..1)` -> Form BBox `(x0..x1, y0..y1)` so `v = 1 - ly`
                        // maps `v = 0` (top row of bitmap) to `bbox.y1` and `v = 1` (bottom) to `bbox.y0`!
                        let unit_to_form =
                            Affine2DF64::new(fw, 0.0, 0.0, fh, bbox.x0 as f64, bbox.y0 as f64);
                        eff_ctm.pre_concat(unit_to_form).to_f32()
                    };
                    page.emit_image_quad(
                        img_idx,
                        paint_idx,
                        unit_to_dev,
                        form_scissor,
                        gs.blend_mode,
                        gs.group_slot,
                        false,
                        false,
                        gs.fill_alpha,
                    );
                    return Ok(());
                }
            }
        }

        // Fallback template replay for nested forms that weren't bitmap-memoized (e.g. tiny
        // `< 8 px` icons or hairlines), still strictly bounded by `form_calls` and scene budget.
        if self.depth > 0
            && is_plain_reusable
            && let Some(tmpl) = self.form_templates.borrow().get(&tmpl_key).cloned()
            && page.instantiate_form_template(&tmpl, eff_ctm.to_f32(), gs.scissor)
        {
            return Ok(());
        }

        // Clip non-axis-aligned Forms precisely to their transformed `/BBox` quad!
        let mut pushed_bbox_clip = false;
        let bbox_clip_depth = gs.clip_pushes_in_frame.saturating_add(1);
        if !eff_ctm.is_axis_aligned() {
            let p0 = eff_ctm.transform_point(bbox.x0 as f64, bbox.y0 as f64);
            let p1 = eff_ctm.transform_point(bbox.x1 as f64, bbox.y0 as f64);
            let p2 = eff_ctm.transform_point(bbox.x1 as f64, bbox.y1 as f64);
            let p3 = eff_ctm.transform_point(bbox.x0 as f64, bbox.y1 as f64);
            let verbs = vec![0u8, 1, 1, 1, 4];
            let coords = vec![
                p0.0 as f32,
                p0.1 as f32,
                p1.0 as f32,
                p1.1 as f32,
                p2.0 as f32,
                p2.1 as f32,
                p3.0 as f32,
                p3.1 as f32,
            ];
            pushed_bbox_clip = page.emit_clip_direct_path(
                verbs,
                coords,
                dev_bbox,
                form_scissor,
                false,
                bbox_clip_depth,
            );
        }

        let parent_slot = gs.group_slot;
        let mut child_gs = gs.clone();
        child_gs.ctm = eff_ctm;
        child_gs.scissor = form_scissor;
        child_gs.clip_pushes_in_frame = 0;

        let prev_active_smask = page.active_smask_idx;
        let mut pushed_group_meta: Option<([u16; 4], u32)> = None;
        let mut pushed_slot = parent_slot;
        if let Some((isolated, knockout)) = group_info {
            let next_slot = parent_slot.saturating_add(1);
            let smask_lum = gs.soft_mask.is_some_and(|(_, l)| l);
            pushed_group_meta = page.emit_group_push_with_meta(
                dev_bbox,
                form_scissor,
                next_slot,
                parent_slot,
                isolated,
                knockout,
                gs.alpha_is_shape,
                gs.smask_idx,
                smask_lum,
            );
            if pushed_group_meta.is_some() {
                pushed_slot = next_slot;
                child_gs.group_slot = next_slot;
                child_gs.in_knockout_group = knockout;
                child_gs.blend_mode = PdfBlendMode::Normal;
                child_gs.fill_alpha = 1.0;
                child_gs.stroke_alpha = 1.0;
                child_gs.soft_mask = None;
                child_gs.smask_idx = None;
                // ISO 32000-1 §11.6.5.1: soft mask applies ONCE to the transparency group at GroupPop!
                page.active_smask_idx = None;
            }
        }

        let child_bump = Bump::new();
        let mut child_arena = ParseArena::new(&child_bump);
        let mut child_cache = ObjStmCache::new();
        let (child_meta, child_res, child_fallback_owner) = {
            let obj = self
                .doc
                .load_object(form_id, &mut child_arena, &mut child_cache, &dec)?;
            let Some(idx) = obj.as_stream_idx() else {
                page.active_smask_idx = prev_active_smask;
                if pushed_bbox_clip {
                    page.emit_clip_pop(form_scissor, bbox_clip_depth);
                }
                return Ok(());
            };
            let Some(cm) = child_arena.stream_meta(idx) else {
                page.active_smask_idx = prev_active_smask;
                if pushed_bbox_clip {
                    page.emit_clip_pop(form_scissor, bbox_clip_depth);
                }
                return Ok(());
            };
            let own_res = self
                .doc
                .dict_get_resolved(
                    cm.dict,
                    Atom::RESOURCES,
                    &mut child_arena,
                    &mut child_cache,
                    &dec,
                )
                .ok()
                .flatten()
                .and_then(RawVal::as_dict);
            if let Some(r) = own_res {
                (cm, Some(r), Some((form_id, false)))
            } else {
                // ISO 32000-1 §8.10.2: If a Form omits `/Resources`, inherit from its parent stream!
                let inherited = self.load_fallback_resources(&mut child_arena, &mut child_cache);
                (cm, inherited, self.fallback_res_owner)
            }
        };

        let mut active_forms = self.active_forms.clone();
        active_forms.push(form_id);

        let form_start_idx = page.instances.len() as u32;
        let child_ctx = PageTransducerCtx {
            doc: self.doc,
            arena: RefCell::new(child_arena),
            cache: RefCell::new(child_cache),
            resources: child_res,
            fallback_res_owner: child_fallback_owner,
            // ISO 32000-1 §8.7.3.1: Patterns inside a Form XObject use the Form's coordinate system!
            page_base_ctm: Cell::new(eff_ctm),
            depth: self.depth + 1,
            active_forms,
            active_type3: self.active_type3.clone(),
            pattern_for_avg: self.pattern_for_avg,
            pattern_screen_scale: self.pattern_screen_scale,
            exact_blend_dag: self.exact_blend_dag,
            oc: Arc::clone(&self.oc),
            fonts: RefCell::new(self.fonts.borrow().clone()),
            font_name_map: RefCell::new(HashMap::new()),
            form_templates: RefCell::new(HashMap::new()),
            form_meta_cache: RefCell::new(HashMap::new()),
            image_cache: RefCell::new(HashMap::new()),
            doc_media_cache: self.doc_media_cache,
            cs_cache: RefCell::new(HashMap::new()),
            default_device_cs: RefCell::new(None),
            xobject_kind_cache: RefCell::new(HashMap::new()),
            smask_cache: std::rc::Rc::clone(&self.smask_cache),
            tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
            form_calls: std::rc::Rc::clone(&self.form_calls),
            ops_executed: std::rc::Rc::clone(&self.ops_executed),
            inline_tiling_visits: std::rc::Rc::clone(&self.inline_tiling_visits),
        };

        let mut child_state = StreamTransduceState::new(child_gs);
        child_state.ops_executed = self.ops_executed.get();
        let child_res = stream_content_meta_into_page(
            self.doc,
            child_meta,
            Some(form_id),
            &mut child_state,
            &child_ctx,
            atlas,
            page,
        );
        self.ops_executed
            .set(self.ops_executed.get().max(child_state.ops_executed));
        child_res?;
        child_state.finish(page);

        page.active_smask_idx = prev_active_smask;

        let form_end_idx = page.instances.len() as u32;
        if let Some((gbbox, gm_idx)) = pushed_group_meta {
            let (has_smask, smask_lum) = gs.soft_mask.map_or((false, false), |(_, l)| (true, l));
            page.emit_group_pop_with_meta(
                gbbox,
                pushed_slot,
                parent_slot,
                gs.blend_mode,
                gs.fill_alpha,
                gm_idx,
                has_smask || gs.smask_idx.is_some(),
                smask_lum,
            );
        } else if is_plain_reusable
            && form_end_idx >= form_start_idx
            && form_end_idx - form_start_idx <= 4096
            && dev_bbox.x0 >= gs.scissor.x0 as f32 - 1e-3
            && dev_bbox.y0 >= gs.scissor.y0 as f32 - 1e-3
            && dev_bbox.x1 <= gs.scissor.x1 as f32 + 1e-3
            && dev_bbox.y1 <= gs.scissor.y1 as f32 + 1e-3
            && dev_bbox.x0 >= -1e-3
            && dev_bbox.y0 >= -1e-3
            && dev_bbox.x1 <= page.page_width_px() as f32 + 1e-3
            && dev_bbox.y1 <= page.page_height_px() as f32 + 1e-3
        {
            self.form_templates.borrow_mut().insert(
                tmpl_key,
                FormTemplate {
                    obj_id: form_id.0,
                    instance_range: form_start_idx..form_end_idx,
                    recorded_ctm: eff_ctm.to_f32(),
                },
            );
        }

        if pushed_bbox_clip {
            page.emit_clip_pop(form_scissor, bbox_clip_depth);
        }

        Ok(())
    }

    fn load_fallback_resources<'a>(
        &self,
        arena: &mut ParseArena<'a>,
        cache: &mut ObjStmCache,
    ) -> Option<DictRef> {
        let (owner_id, is_direct_res) = self.fallback_res_owner?;
        let dec = CodecStreamDecompressor;
        let obj = self.doc.load_object(owner_id, arena, cache, &dec).ok()?;
        let dict = obj.as_dict().or_else(|| {
            obj.as_stream_idx()
                .and_then(|i| arena.stream_meta(i))
                .map(|m| m.dict)
        })?;
        if is_direct_res {
            return Some(dict);
        }
        self.doc
            .dict_get_resolved(dict, Atom::RESOURCES, arena, cache, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_dict)
    }

    /// Stage 2 Parallel Page Image Pre-Decode: inspects the page's `/Resources /XObject` (plus
    /// 1 level of `/Form` `/Resources /XObject`) and decodes `>= 2` uncached standard 8-bit
    /// `/Image` streams concurrently on `EnginePools::global()`.
    /// Decode a font/CIDToGIDMap stream using `DocumentMediaCache::font_streams` when available
    /// (zero-copy `Arc<Vec<u8>>` populated concurrently by `prefetch_page_fonts_parallel`!).
    fn decode_font_stream_cached(
        &self,
        meta: StreamMeta,
        oid: Option<ObjId>,
    ) -> Option<Arc<Vec<u8>>> {
        const MAX_FONT_STREAM_BYTES: usize = 64 * 1024 * 1024;
        const MAX_DOC_FONT_BYTES: usize = 256 * 1024 * 1024;
        if let (Some(dmc), Some(id)) = (self.doc_media_cache, oid) {
            if dmc.is_font_stream_failed(id.0) {
                return None;
            }
            if let Some(cached) = dmc.get_font_stream(id.0) {
                return Some(cached);
            }
        }
        let max_bytes = self.doc.limits.max_stream_bytes.min(MAX_FONT_STREAM_BYTES);
        let decoded = match self.decode_stream_obj_with_limit(meta, oid, max_bytes) {
            Ok(bytes) => bytes,
            Err(_) => {
                if let (Some(dmc), Some(id)) = (self.doc_media_cache, oid) {
                    dmc.mark_font_stream_failed(id.0);
                }
                return None;
            }
        };
        if let (Some(dmc), Some(id)) = (self.doc_media_cache, oid)
            && !dmc.add_font_stream_bytes(decoded.len(), MAX_DOC_FONT_BYTES)
        {
            dmc.mark_font_stream_failed(id.0);
            return None;
        }
        let dec = Arc::new(decoded);
        if let (Some(dmc), Some(id)) = (self.doc_media_cache, oid)
            && dec.len() >= 16_384
        {
            dmc.insert_font_stream(id.0, Arc::clone(&dec));
        }
        Some(dec)
    }

    /// Parallel Stage-2 decompression of large embedded font streams (`/FontFile`, `/FontFile2`,
    /// `/FontFile3`, `/CIDToGIDMap`) when a page references large uncached font streams.
    #[cfg(not(target_arch = "wasm32"))]
    fn prefetch_page_fonts_parallel(&self) {
        let Some(dmc) = self.doc_media_cache else {
            return;
        };
        let Some(res) = self.resources else {
            return;
        };
        let dec = CodecStreamDecompressor;
        struct FontStreamJob<'d> {
            oid: u32,
            raw: &'d [u8],
            specs: Vec<FilterSpec>,
        }
        let mut jobs: Vec<FontStreamJob<'doc>> = Vec::new();
        let mut seen = std::collections::HashSet::<u32>::new();
        {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let Ok(Some(fv)) =
                self.doc
                    .dict_get_resolved(res, Atom::FONT, &mut arena, &mut cache, &dec)
            else {
                return;
            };
            let Some(fd_root) = fv.as_dict() else {
                return;
            };
            let font_entries = arena.dict_slice(fd_root).to_vec();
            let mut try_push =
                |oid: ObjId,
                 meta: StreamMeta,
                 a: &mut ParseArena<'_>,
                 c: &mut ObjStmCache,
                 jobs: &mut Vec<FontStreamJob<'doc>>| {
                    if meta.buf_id != 0 || (meta.data_len as usize) < 32_768 {
                        return;
                    }
                    if !seen.insert(oid.0)
                        || dmc.is_font_stream_failed(oid.0)
                        || dmc.get_font_stream(oid.0).is_some()
                    {
                        return;
                    }
                    let s = meta.data_offset as usize;
                    let Some(e) = s.checked_add(meta.data_len as usize) else {
                        return;
                    };
                    let Some(raw) = self.doc.data.get(s..e) else {
                        return;
                    };
                    if let Ok((filters, parms)) =
                        extract_filters_and_parms(self.doc, meta.dict, a, c, &dec)
                        && !filters.is_empty()
                    {
                        let specs = build_filter_specs_simple(&filters, &parms);
                        jobs.push(FontStreamJob {
                            oid: oid.0,
                            raw,
                            specs,
                        });
                    }
                };
            for ent in font_entries.iter().take(32) {
                let Ok(fobj) = self.doc.resolve(ent.val, &mut arena, &mut cache, &dec) else {
                    continue;
                };
                let Some(fdict) = fobj.as_dict() else {
                    continue;
                };
                let mut target_dict = fdict;
                if let Ok(Some(df)) = self.doc.dict_get_resolved(
                    fdict,
                    Atom::DESCENDANT_FONTS,
                    &mut arena,
                    &mut cache,
                    &dec,
                ) && let Some(arr) = df.as_array()
                    && let Some(&first) = arena.array_slice(arr).first()
                    && let Ok(dobj) = self.doc.resolve(first, &mut arena, &mut cache, &dec)
                    && let Some(dd) = dobj.as_dict()
                {
                    if let Some(c2g_oid) = arena
                        .dict_get(dd, Atom::CID_TO_GID_MAP)
                        .and_then(RawVal::as_ref)
                        .map(|r| r.obj_id())
                        && let Ok(Some(cv)) = self.doc.dict_get_resolved(
                            dd,
                            Atom::CID_TO_GID_MAP,
                            &mut arena,
                            &mut cache,
                            &dec,
                        )
                        && let Some(si) = cv.as_stream_idx()
                        && let Some(m) = arena.stream_meta(si)
                    {
                        try_push(c2g_oid, m, &mut arena, &mut cache, &mut jobs);
                    }
                    target_dict = dd;
                }
                if let Ok(Some(fdv)) = self.doc.dict_get_resolved(
                    target_dict,
                    Atom::FONT_DESCRIPTOR,
                    &mut arena,
                    &mut cache,
                    &dec,
                ) && let Some(fdesc) = fdv.as_dict()
                {
                    for key in [Atom::FONT_FILE2, Atom::FONT_FILE3, Atom::FONT_FILE] {
                        if let Some(foid) = arena
                            .dict_get(fdesc, key)
                            .and_then(RawVal::as_ref)
                            .map(|r| r.obj_id())
                            && let Ok(Some(sv)) = self
                                .doc
                                .dict_get_resolved(fdesc, key, &mut arena, &mut cache, &dec)
                            && let Some(si) = sv.as_stream_idx()
                            && let Some(m) = arena.stream_meta(si)
                        {
                            try_push(foid, m, &mut arena, &mut cache, &mut jobs);
                            break;
                        }
                    }
                }
            }
        }
        let has_huge_font = jobs.iter().any(|j| j.raw.len() >= 196_608);
        if jobs.len() < 2 && !has_huge_font {
            return;
        }
        const MAX_FONT_STREAM_BYTES: usize = 64 * 1024 * 1024;
        const MAX_DOC_FONT_BYTES: usize = 256 * 1024 * 1024;
        let max_bytes = self.doc.limits.max_stream_bytes.min(MAX_FONT_STREAM_BYTES);
        use rayon::prelude::*;
        let decoded: Vec<(u32, Option<Vec<u8>>)> = pedefeitor_core::EnginePools::global()
            .install_primary(|| {
                jobs.par_iter()
                    .map(|j| {
                        // Use parallel speculative DEFLATE on large embedded TTF/OTF streams.
                        if j.raw.len() >= 196_608
                            && j.specs.len() == 1
                            && j.specs[0].kind == FilterKind::Flate
                            && j.specs[0].predictor.predictor <= 1
                        {
                            match decompress_zlib_parallel_high_ratio(
                                j.raw,
                                j.raw.len().saturating_mul(3),
                                max_bytes,
                            ) {
                                Ok(Some(pi)) => {
                                    let total: usize =
                                        pi.chunks.iter().map(|c| c.as_slice().len()).sum();
                                    let mut out = Vec::with_capacity(total);
                                    for ch in &pi.chunks {
                                        out.extend_from_slice(ch.as_slice());
                                    }
                                    return (j.oid, Some(out));
                                }
                                Err(PdfError::LimitExceeded(_)) => {
                                    return (j.oid, None);
                                }
                                _ => {}
                            }
                        }
                        let res = decode_filter_chain(j.raw, &j.specs, None, max_bytes).ok();
                        (j.oid, res)
                    })
                    .collect()
            });
        for (oid, bytes) in decoded {
            match bytes {
                Some(b) if dmc.add_font_stream_bytes(b.len(), MAX_DOC_FONT_BYTES) => {
                    dmc.insert_font_stream(oid, Arc::new(b));
                }
                _ => {
                    dmc.mark_font_stream_failed(oid);
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn prefetch_page_images_parallel(&self, page_w: u32, page_h: u32, is_strict_cropped: bool) {
        let Some(dmc) = self.doc_media_cache else {
            return;
        };
        let Some(res) = self.resources else {
            return;
        };
        let dec = CodecStreamDecompressor;
        struct SmaskJob<'d> {
            raw: &'d [u8],
            w: u32,
            h: u32,
            mode: u8, // 0 = Flate/Raw, 1 = DCT, 2 = Flate+DCT
            parms: pedefeitor_parse::PredictorParams,
            invert: bool,
            matte_rgb: Option<[f32; 3]>,
        }
        struct ImgJob<'d> {
            oid: u32,
            raw: &'d [u8],
            w: u32,
            h: u32,
            filters: SmallVec<[Atom; 4]>,
            parms: pedefeitor_parse::PredictorParams,
            cs: ColorSpace,
            decode_arr: Vec<f32>,
            ct: Option<i32>,
            smask: Option<SmaskJob<'d>>,
        }

        let mut seen = std::collections::HashSet::<u32>::new();
        let mut xobj_refs: Vec<ObjId> = Vec::new();
        let collect_xobj_dict = |rdict: DictRef,
                                 arena: &mut ParseArena<'_>,
                                 cache: &mut ObjStmCache,
                                 out: &mut Vec<ObjId>| {
            if let Ok(Some(xv)) =
                self.doc
                    .dict_get_resolved(rdict, Atom::XOBJECT, arena, cache, &dec)
                && let Some(xd) = xv.as_dict()
            {
                for e in arena.dict_slice(xd).to_vec().iter().take(256) {
                    if let Some(r) = e.val.as_ref() {
                        out.push(r.obj_id());
                    }
                }
            }
        };
        let collect_gs_smask_forms =
            |rdict: DictRef,
             arena: &mut ParseArena<'_>,
             cache: &mut ObjStmCache,
             out_forms: &mut Vec<ObjId>| {
                if let Ok(Some(gsv)) =
                    self.doc
                        .dict_get_resolved(rdict, Atom::EXT_G_STATE, arena, cache, &dec)
                    && let Some(gsd) = gsv.as_dict()
                {
                    for e in arena.dict_slice(gsd).to_vec().iter().take(32) {
                        if let Ok(gv) = self.doc.resolve(e.val, arena, cache, &dec)
                            && let Some(gd) = gv.as_dict()
                            && let Ok(Some(smv)) =
                                self.doc
                                    .dict_get_resolved(gd, Atom::SMASK, arena, cache, &dec)
                            && let Some(smd) = smv.as_dict()
                            && let Some(gr) = arena.dict_get(smd, Atom::G).and_then(RawVal::as_ref)
                        {
                            out_forms.push(gr.obj_id());
                        }
                    }
                }
            };

        {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            collect_xobj_dict(res, &mut arena, &mut cache, &mut xobj_refs);
            let mut visited_forms = std::collections::HashSet::<u32>::new();
            let mut frontier: Vec<ObjId> = xobj_refs.clone();
            collect_gs_smask_forms(res, &mut arena, &mut cache, &mut frontier);
            // Also scan up to 2 levels of `/Form` XObjects' `/Resources /XObject` & `/ExtGState /SMask`.
            for _depth in 0..2 {
                let mut next_frontier: Vec<ObjId> = Vec::new();
                for oid in frontier.into_iter().take(48) {
                    if !visited_forms.insert(oid.0) {
                        continue;
                    }
                    if let Ok(rv) = self.doc.load_object(oid, &mut arena, &mut cache, &dec)
                        && let Some(si) = rv.as_stream_idx()
                        && let Some(meta) = arena.stream_meta(si)
                        && let Ok(Some(st)) = self.doc.dict_get_resolved(
                            meta.dict,
                            Atom::SUBTYPE,
                            &mut arena,
                            &mut cache,
                            &dec,
                        )
                        && st.as_atom() == Some(Atom::FORM)
                        && let Ok(Some(fr)) = self.doc.dict_get_resolved(
                            meta.dict,
                            Atom::RESOURCES,
                            &mut arena,
                            &mut cache,
                            &dec,
                        )
                        && let Some(frd) = fr.as_dict()
                    {
                        let before = xobj_refs.len();
                        collect_xobj_dict(frd, &mut arena, &mut cache, &mut xobj_refs);
                        next_frontier.extend_from_slice(&xobj_refs[before..]);
                        collect_gs_smask_forms(frd, &mut arena, &mut cache, &mut next_frontier);
                    }
                }
                if next_frontier.is_empty() {
                    break;
                }
                frontier = next_frontier;
            }
        }

        // On pages cropped to a strict sub-region of a wider MediaBox (e.g. 2-page spreads where
        // many XObjects lie on the cropped-out facing page), skip speculative prefetch so
        // `render_image_obj` decodes only the non-culled visible images.
        if xobj_refs.len() < 2 || is_strict_cropped || self.default_cs_sig() != 0 {
            return;
        }

        let mut jobs: Vec<ImgJob<'_>> = Vec::new();
        for oid in xobj_refs {
            if jobs.len() >= 192 {
                break;
            }
            if !seen.insert(oid.0) || dmc.get_predecoded_image(oid.0).is_some() {
                continue;
            }
            let meta = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let Ok(rv) = self.doc.load_object(oid, &mut arena, &mut cache, &dec) else {
                    continue;
                };
                let Some(si) = rv.as_stream_idx() else {
                    continue;
                };
                let Some(m) = arena.stream_meta(si) else {
                    continue;
                };
                let is_img = self
                    .doc
                    .dict_get_resolved(m.dict, Atom::SUBTYPE, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_atom)
                    == Some(Atom::IMAGE);
                if !is_img || m.buf_id != 0 {
                    continue;
                }
                m
            };

            let (w_i64, h_i64, bpc, is_mask, smask_ref, has_mask, cs_val) = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let d = meta.dict;
                let w_i64 = self
                    .doc
                    .dict_get_resolved(d, Atom::WIDTH, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0);
                let h_i64 = self
                    .doc
                    .dict_get_resolved(d, Atom::HEIGHT, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0);
                let bpc = self
                    .doc
                    .dict_get_resolved(d, Atom::BITS_PER_COMPONENT, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(8);
                let is_mask = self
                    .doc
                    .dict_get_resolved(d, Atom::IMAGE_MASK, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_bool)
                    .unwrap_or(false);
                let smask_ref = arena
                    .dict_get(d, Atom::SMASK)
                    .and_then(RawVal::as_ref)
                    .map(|r| r.obj_id());
                let has_mask = arena.dict_get(d, Atom::MASK).is_some();
                let cs_val = self
                    .doc
                    .dict_get_resolved(d, Atom::COLOR_SPACE, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten();
                (w_i64, h_i64, bpc, is_mask, smask_ref, has_mask, cs_val)
            };
            if is_mask || has_mask || bpc != 8 || w_i64 <= 0 || h_i64 <= 0 {
                continue;
            }
            let w = w_i64 as u32;
            let h = h_i64 as u32;
            if (w as u64) * (h as u64) > 16_000_000 {
                continue;
            }
            let start = meta.data_offset as usize;
            let Some(end) = start.checked_add(meta.data_len as usize) else {
                continue;
            };
            let Some(raw) = self.doc.data.get(start..end) else {
                continue;
            };
            let Ok((filters, parms)) = ({
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                extract_filters_and_parms(self.doc, meta.dict, &mut arena, &mut cache, &dec)
            }) else {
                continue;
            };
            // Prefetch common fast filter chains (`DCT`, `Flate+DCT`, `Flate`, `JPX`)
            let supported = matches!(
                filters.as_slice(),
                [Atom::DCT_DECODE | Atom::DCT]
                    | [Atom::FLATE_DECODE | Atom::FL]
                    | [Atom::FLATE_DECODE | Atom::FL, Atom::DCT_DECODE | Atom::DCT]
                    | [Atom::JPX_DECODE]
            );
            if !supported {
                continue;
            }
            let cs = if let Some(v) = cs_val {
                if let Some(a) = v.as_atom()
                    && !matches!(a, Atom::DEVICE_GRAY | Atom::DEVICE_RGB | Atom::DEVICE_CMYK)
                    && let Some(name_str) = self.atom_to_string(a)
                    && let Some(named_cs) = self.resolve_color_space(name_str.as_bytes())
                {
                    named_cs
                } else {
                    self.parse_color_space_val(v, 0)
                }
            } else {
                ColorSpace::DeviceRGB
            };
            // Optionally extract 8-bit Flate/DCT/Flate+DCT `/SMask` (including `/Matte` un-premultiplication).
            let smask_job: Option<SmaskJob<'_>> = if let Some(sm_oid) = smask_ref {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let Ok(rv) = self.doc.load_object(sm_oid, &mut arena, &mut cache, &dec) else {
                    continue;
                };
                let Some(si) = rv.as_stream_idx() else {
                    continue;
                };
                let Some(sm_meta) = arena.stream_meta(si) else {
                    continue;
                };
                if sm_meta.buf_id != 0 {
                    continue;
                }
                let sw = self
                    .doc
                    .dict_get_resolved(sm_meta.dict, Atom::WIDTH, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0);
                let sh = self
                    .doc
                    .dict_get_resolved(sm_meta.dict, Atom::HEIGHT, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0);
                let sbpc = self
                    .doc
                    .dict_get_resolved(
                        sm_meta.dict,
                        Atom::BITS_PER_COMPONENT,
                        &mut arena,
                        &mut cache,
                        &dec,
                    )
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(8);
                if sbpc != 8 || sw <= 0 || sh <= 0 || (sw as u64) * (sh as u64) > 16_000_000 {
                    continue;
                }
                let Ok((sfilt, sparms)) =
                    extract_filters_and_parms(self.doc, sm_meta.dict, &mut arena, &mut cache, &dec)
                else {
                    continue;
                };
                let mode = match sfilt.as_slice() {
                    [Atom::DCT_DECODE | Atom::DCT] => 1u8,
                    [Atom::FLATE_DECODE | Atom::FL, Atom::DCT_DECODE | Atom::DCT] => 2u8,
                    [Atom::FLATE_DECODE | Atom::FL] | [] => 0u8,
                    _ => continue,
                };
                let s0 = sm_meta.data_offset as usize;
                let Some(s1) = s0.checked_add(sm_meta.data_len as usize) else {
                    continue;
                };
                let Some(sraw) = self.doc.data.get(s0..s1) else {
                    continue;
                };
                drop(arena);
                drop(cache);
                let sdec = self.read_f32_vec_capped(sm_meta.dict, Atom::DECODE, 8);
                if sdec.len() >= 2
                    && !((sdec[0] - 0.0).abs() < 1e-5 && (sdec[1] - 1.0).abs() < 1e-5)
                    && !((sdec[0] - 1.0).abs() < 1e-5 && (sdec[1] - 0.0).abs() < 1e-5)
                {
                    continue;
                }
                let invert = sdec.len() >= 2 && sdec[0] > sdec[1];
                let matte_raw = self.read_f32_vec_capped(sm_meta.dict, Atom::MATTE, 8);
                let matte_rgb = if !matte_raw.is_empty() {
                    Some(cs.to_srgb(&matte_raw, self.doc.limits.max_ps_steps))
                } else {
                    None
                };
                Some(SmaskJob {
                    raw: sraw,
                    w: sw as u32,
                    h: sh as u32,
                    mode,
                    parms: sparms,
                    invert,
                    matte_rgb,
                })
            } else {
                None
            };
            let decode_arr = self.read_f32_vec_capped(meta.dict, Atom::DECODE, 32);
            let ct = self.read_dct_color_transform(meta.dict);
            jobs.push(ImgJob {
                oid: oid.0,
                raw,
                w,
                h,
                filters,
                parms,
                cs,
                decode_arr,
                ct,
                smask: smask_job,
            });
        }

        if jobs.len() < 2 {
            return;
        }

        let max_bytes = self.doc.limits.max_stream_bytes;
        let req_cap = page_w.max(page_h).clamp(64, 8192);
        let dummy_gs = GraphicsState::initial(Affine2DF64::IDENTITY, 1, 1);

        let apply_smask = |sm: &SmaskJob<'_>,
                           mut slab: PageAlignedSlab<u8>,
                           iw: u32,
                           ih: u32|
         -> Option<PageAlignedSlab<u8>> {
            let (sw, sh, alpha_buf): (u32, u32, Vec<u8>) = if sm.mode == 1 || sm.mode == 2 {
                let pre_owned;
                let dct_in: &[u8] = if sm.mode == 2 {
                    let spec = FilterSpec::simple(FilterKind::Flate);
                    pre_owned = decode_filter_chain(sm.raw, &[spec], None, max_bytes).ok()?;
                    &pre_owned
                } else {
                    sm.raw
                };
                let j = decode_jpeg_scaled_with_transform(dct_in, iw, ih, None, max_bytes).ok()?;
                let n = (j.width as usize) * (j.height as usize);
                let g: Vec<u8> = if j.components == 1 {
                    j.data.as_slice()[..n.min(j.data.len())].to_vec()
                } else {
                    let step = j.components as usize;
                    j.data.as_slice().chunks_exact(step).map(|c| c[0]).collect()
                };
                (j.width, j.height, g)
            } else {
                let mut spec = FilterSpec::simple(FilterKind::Flate);
                spec.predictor = PredictorConfig {
                    predictor: sm.parms.predictor.max(1),
                    colors: sm.parms.colors.max(1),
                    bits_per_component: sm.parms.bits_per_component.max(1),
                    columns: if sm.parms.predictor >= 2 && sm.parms.columns <= 1 {
                        sm.w
                    } else {
                        sm.parms.columns.max(1)
                    },
                };
                let dec_b = decode_filter_chain(sm.raw, &[spec], None, max_bytes).ok()?;
                (sm.w, sm.h, dec_b)
            };
            let iw_u = iw as usize;
            let ih_u = ih as usize;
            let sw_u = sw as usize;
            let sh_u = sh as usize;
            if sw_u == 0 || sh_u == 0 {
                return Some(slab);
            }
            let dst = slab.as_mut_slice();
            let apply_px = |px: &mut [u8; 4], a_u8: u8| {
                if let Some([mr, mg, mb]) = sm.matte_rgb {
                    if mr <= 1e-6 && mg <= 1e-6 && mb <= 1e-6 {
                        // Black matte `[0,0,0]`: `c'` is already premultiplied -> just clamp `<= a`.
                        px[0] = px[0].min(a_u8);
                        px[1] = px[1].min(a_u8);
                        px[2] = px[2].min(a_u8);
                        px[3] = a_u8;
                    } else {
                        let a_f = a_u8 as f32 * (1.0 / 255.0);
                        let inv_a = 1.0 - a_f;
                        let rp = (px[0] as f32 * (1.0 / 255.0) - inv_a * mr).clamp(0.0, a_f);
                        let gp = (px[1] as f32 * (1.0 / 255.0) - inv_a * mg).clamp(0.0, a_f);
                        let bp = (px[2] as f32 * (1.0 / 255.0) - inv_a * mb).clamp(0.0, a_f);
                        px[0] = (rp * 255.0 + 0.5) as u8;
                        px[1] = (gp * 255.0 + 0.5) as u8;
                        px[2] = (bp * 255.0 + 0.5) as u8;
                        px[3] = a_u8;
                    }
                } else {
                    let a = a_u8 as u16;
                    px[0] = ((px[0] as u16 * a + 127) / 255) as u8;
                    px[1] = ((px[1] as u16 * a + 127) / 255) as u8;
                    px[2] = ((px[2] as u16 * a + 127) / 255) as u8;
                    px[3] = a_u8;
                }
            };
            if sw_u == iw_u && sh_u == ih_u {
                for (&a0, px) in alpha_buf.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                    let a = if sm.invert { 255 - a0 } else { a0 };
                    apply_px(px, a);
                }
            } else {
                for y in 0..ih_u {
                    let sy = (y * sh_u / ih_u).min(sh_u - 1);
                    let srow = &alpha_buf[sy * sw_u..];
                    let drow = &mut dst[y * iw_u * 4..(y + 1) * iw_u * 4];
                    for (x, px) in drow.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let sx = (x * sw_u / iw_u).min(sw_u - 1);
                        let a0 = srow.get(sx).copied().unwrap_or(255);
                        let a = if sm.invert { 255 - a0 } else { a0 };
                        apply_px(px, a);
                    }
                }
            }
            Some(slab)
        };

        use rayon::prelude::*;
        type PredecodedImgEntry = (u32, u32, u32, TransducedImage, bool);
        let results: Vec<Option<PredecodedImgEntry>> = pedefeitor_core::EnginePools::global()
            .install_primary(|| {
                jobs.par_iter()
                    .map(|job| {
                        let is_jpx = job.filters.as_slice() == [Atom::JPX_DECODE];
                        let is_dct = job
                            .filters
                            .last()
                            .is_some_and(|&f| matches!(f, Atom::DCT_DECODE | Atom::DCT));
                        let (out_w, out_h, mut slab) = if is_jpx {
                            let is_pdf_indexed = matches!(job.cs, ColorSpace::Indexed { .. });
                            if is_pdf_indexed {
                                return None;
                            }
                            let jpx = decode_jpx_with_options(
                                job.raw,
                                true,
                                Some((job.w.min(req_cap), job.h.min(req_cap))),
                                max_bytes,
                            )
                            .ok()?;
                            let slab =
                                if jpx.has_alpha && jpx.components == 4 {
                                    let n_px = (jpx.width as usize) * (jpx.height as usize);
                                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                                    for (src, dst) in
                                        jpx.data.as_chunks::<4>().0.iter().zip(
                                            out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut(),
                                        )
                                    {
                                        let a = src[3] as u16;
                                        dst[0] = ((src[0] as u16 * a + 127) / 255) as u8;
                                        dst[1] = ((src[1] as u16 * a + 127) / 255) as u8;
                                        dst[2] = ((src[2] as u16 * a + 127) / 255) as u8;
                                        dst[3] = src[3];
                                    }
                                    out
                                } else if jpx.has_alpha && jpx.components == 2 {
                                    let n_px = (jpx.width as usize) * (jpx.height as usize);
                                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                                    for (src, dst) in
                                        jpx.data.as_chunks::<2>().0.iter().zip(
                                            out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut(),
                                        )
                                    {
                                        let a = src[1] as u16;
                                        let g = ((src[0] as u16 * a + 127) / 255) as u8;
                                        dst[0] = g;
                                        dst[1] = g;
                                        dst[2] = g;
                                        dst[3] = src[1];
                                    }
                                    out
                                } else {
                                    let jpx_cs: &ColorSpace =
                                        if job.cs.num_components() == jpx.components as usize {
                                            &job.cs
                                        } else if jpx.is_cmyk {
                                            &ColorSpace::DeviceCMYK
                                        } else if jpx.components == 1 {
                                            &ColorSpace::DeviceGray
                                        } else {
                                            &ColorSpace::DeviceRGB
                                        };
                                    expand_samples_to_rgba8(
                                        &jpx.data,
                                        jpx.width,
                                        jpx.height,
                                        8,
                                        jpx_cs,
                                        false,
                                        &job.decode_arr,
                                        None,
                                        &dummy_gs,
                                    )
                                };
                            (jpx.width, jpx.height, slab)
                        } else if is_dct {
                            let pre_owned;
                            let jpeg_in: &[u8] = if job.filters.len() == 2 {
                                let spec = FilterSpec::simple(FilterKind::Flate);
                                match decode_filter_chain(job.raw, &[spec], None, max_bytes) {
                                    Ok(v) => {
                                        pre_owned = v;
                                        &pre_owned
                                    }
                                    Err(_) => return None,
                                }
                            } else {
                                job.raw
                            };
                            // Aspect-agnostic reduced-IDCT cap: bound the shorter dimension to the
                            // page's maximum pixel extent so oversized images benefit from reduced
                            // IDCT without under-decoding upright, rotated, or panoramic placements.
                            let min_dim = job.w.min(job.h).max(1);
                            let sc = if min_dim > req_cap {
                                req_cap as f64 / min_dim as f64
                            } else {
                                1.0
                            };
                            let (jreq_w, jreq_h) = if sc < 0.999 {
                                (
                                    ((job.w as f64 * sc).ceil() as u32).max(1),
                                    ((job.h as f64 * sc).ceil() as u32).max(1),
                                )
                            } else {
                                (job.w, job.h)
                            };
                            let jpeg = decode_jpeg_scaled_with_transform(
                                jpeg_in, jreq_w, jreq_h, job.ct, max_bytes,
                            )
                            .ok()?;
                            let raw_nc = if jpeg.components == 4 && !jpeg.is_cmyk {
                                3usize
                            } else {
                                jpeg.components as usize
                            };
                            let eff_cs: &ColorSpace = if job.cs.num_components() == raw_nc
                                && (!jpeg.is_cmyk || job.cs.num_components() == 4)
                            {
                                &job.cs
                            } else if raw_nc == 1 {
                                &ColorSpace::DeviceGray
                            } else if jpeg.is_cmyk || raw_nc == 4 {
                                &ColorSpace::DeviceCMYK
                            } else {
                                &ColorSpace::DeviceRGB
                            };
                            let is_id = job.decode_arr.is_empty()
                                || (job.decode_arr.len() >= raw_nc * 2
                                    && (0..raw_nc).all(|c| {
                                        (job.decode_arr[c * 2] - 0.0).abs() < 1e-5
                                            && (job.decode_arr[c * 2 + 1] - 1.0).abs() < 1e-5
                                    }));
                            let is_inv = job.decode_arr.len() >= raw_nc * 2
                                && (0..raw_nc).all(|c| {
                                    (job.decode_arr[c * 2] - 1.0).abs() < 1e-5
                                        && (job.decode_arr[c * 2 + 1] - 0.0).abs() < 1e-5
                                });
                            let is_simple = match eff_cs {
                                ColorSpace::DeviceRGB
                                | ColorSpace::DeviceGray
                                | ColorSpace::DeviceCMYK => true,
                                ColorSpace::IccBased(icc) => icc.is_srgb_identity,
                                _ => false,
                            };
                            let slab = if is_simple && (is_id || is_inv) {
                                if jpeg.components == 4 && !jpeg.is_cmyk {
                                    let mut d = jpeg.data;
                                    if is_inv {
                                        for px in d.as_mut_slice().as_chunks_mut::<4>().0 {
                                            px[0] = 255 - px[0];
                                            px[1] = 255 - px[1];
                                            px[2] = 255 - px[2];
                                        }
                                    }
                                    d
                                } else if jpeg.is_cmyk && jpeg.components == 4 {
                                    let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                                    if is_inv {
                                        for (src, dst) in
                                            jpeg.data.as_slice().as_chunks::<4>().0.iter().zip(
                                                out.as_mut_slice()
                                                    .as_chunks_mut::<4>()
                                                    .0
                                                    .iter_mut(),
                                            )
                                        {
                                            let [r, g, b] = cmyk_to_srgb_u8(
                                                255 - src[0],
                                                255 - src[1],
                                                255 - src[2],
                                                255 - src[3],
                                            );
                                            *dst = [r, g, b, 255];
                                        }
                                    } else {
                                        cmyk8_slice_to_rgba8(
                                            jpeg.data.as_slice(),
                                            out.as_mut_slice(),
                                        );
                                    }
                                    out
                                } else if jpeg.components == 1 {
                                    let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                                    for (&g0, dst) in
                                        jpeg.data.as_slice().iter().zip(
                                            out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut(),
                                        )
                                    {
                                        let g = if is_inv { 255 - g0 } else { g0 };
                                        *dst = [g, g, g, 255];
                                    }
                                    out
                                } else {
                                    let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                                    for (src, dst) in
                                        jpeg.data.as_slice().as_chunks::<3>().0.iter().zip(
                                            out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut(),
                                        )
                                    {
                                        *dst = if is_inv {
                                            [255 - src[0], 255 - src[1], 255 - src[2], 255]
                                        } else {
                                            [src[0], src[1], src[2], 255]
                                        };
                                    }
                                    out
                                }
                            } else {
                                let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                                let packed_owned: Vec<u8>;
                                let raw_s: &[u8] = if jpeg.components == 4 && !jpeg.is_cmyk {
                                    let mut rgb3 = Vec::with_capacity(n_px * 3);
                                    for px in jpeg.data.as_slice().as_chunks::<4>().0 {
                                        rgb3.push(px[0]);
                                        rgb3.push(px[1]);
                                        rgb3.push(px[2]);
                                    }
                                    packed_owned = rgb3;
                                    &packed_owned
                                } else {
                                    jpeg.data.as_slice()
                                };
                                expand_samples_to_rgba8(
                                    raw_s,
                                    jpeg.width,
                                    jpeg.height,
                                    8,
                                    eff_cs,
                                    false,
                                    &job.decode_arr,
                                    None,
                                    &dummy_gs,
                                )
                            };
                            (jpeg.width, jpeg.height, slab)
                        } else {
                            let mut spec = FilterSpec::simple(FilterKind::Flate);
                            spec.predictor = PredictorConfig {
                                predictor: job.parms.predictor.max(1),
                                colors: job.parms.colors.max(1),
                                bits_per_component: job.parms.bits_per_component.max(1),
                                columns: if job.parms.predictor >= 2 && job.parms.columns <= 1 {
                                    job.w
                                } else {
                                    job.parms.columns.max(1)
                                },
                            };
                            let decoded =
                                decode_filter_chain(job.raw, &[spec], None, max_bytes).ok()?;
                            let slab = expand_samples_to_rgba8(
                                &decoded,
                                job.w,
                                job.h,
                                8,
                                &job.cs,
                                false,
                                &job.decode_arr,
                                None,
                                &dummy_gs,
                            );
                            (job.w, job.h, slab)
                        };
                        if let Some(ref sm) = job.smask {
                            slab = apply_smask(sm, slab, out_w, out_h)?;
                        }
                        Some((
                            job.oid,
                            job.w,
                            job.h,
                            TransducedImage::rgba8(out_w, out_h, slab),
                            job.smask.is_some(),
                        ))
                    })
                    .collect()
            });

        for item in results.into_iter().flatten() {
            dmc.insert_predecoded_image(item.0, item.1, item.2, item.3, item.4);
        }
    }

    /// Transduce an `/Image` XObject directly into `TransducedImage` (`decode_jpeg_scaled` for
    /// DCTDecode, `decode_bilevel_bitplane` for 1-bpp CCITT/JBIG2, or RGBA8 slab) + `ImageQuad`.
    fn render_image_obj(
        &self,
        meta: StreamMeta,
        obj_id: Option<ObjId>,
        gs: &GraphicsState,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        // Early off-page / clipped-out cull before decoding large image streams.
        let dev_box = gs.ctm.transform_rect_f32(RectF32::new(0.0, 0.0, 1.0, 1.0));
        if page.quantize_clipped_bbox(dev_box, gs.scissor).is_none() {
            return Ok(());
        }
        let dec = CodecStreamDecompressor;
        let req_w = gs.ctm.0[0].hypot(gs.ctm.0[1]).ceil().clamp(1.0, 8192.0) as u32;
        let req_h = gs.ctm.0[2].hypot(gs.ctm.0[3]).ceil().clamp(1.0, 8192.0) as u32;

        let req_w_bucket = req_w.next_power_of_two();
        let req_h_bucket = req_h.next_power_of_two();
        let default_cs_sig = self.default_cs_sig();

        if let Some(oid) = obj_id
            && let Some(&(img_idx, paint_idx, one_bpp, has_own_smask)) = self
                .image_cache
                .borrow()
                .get(&(oid.0, req_w_bucket, req_h_bucket, default_cs_sig))
        {
            let prev_sm = page.active_smask_idx;
            if has_own_smask {
                page.active_smask_idx = None;
            }
            page.emit_image_quad(
                img_idx,
                paint_idx,
                gs.ctm.to_f32(),
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                one_bpp,
                false,
                gs.fill_alpha,
            );
            page.active_smask_idx = prev_sm;
            return Ok(());
        }

        // Document-level shared `/Image` XObject cache (deduplicates repeated JPEGs/CMYK scans
        // across pages of the same document with zero pixel copies via `Arc<PageAlignedSlab<u8>>`!)
        if let Some(oid) = obj_id
            && let Some(dmc) = self.doc_media_cache
            && let Some((cached_img, is_one_bpp, has_own_smask)) = dmc
                .get(oid.0, req_w_bucket, req_h_bucket, default_cs_sig)
                .or_else(|| {
                    if default_cs_sig != 0 {
                        return None;
                    }
                    let (cw, ch, img, own_sm) = dmc.get_predecoded_image(oid.0)?;
                    let (iw, ih) = img.dimensions();
                    // Accept reduced-IDCT predecoded images within `select_jpeg_scale`'s
                    // `0.50 / 0.58 = 0.862` tolerance to avoid redundant double-decoding.
                    if (iw.saturating_mul(100) >= req_w.saturating_mul(85) || iw == cw)
                        && (ih.saturating_mul(100) >= req_h.saturating_mul(85) || ih == ch)
                        && (page.prefer_cpu_direct_paths
                            || (iw <= req_w.saturating_mul(2).max(256)
                                && ih <= req_h.saturating_mul(2).max(256)))
                    {
                        Some((img, false, own_sm))
                    } else {
                        None
                    }
                })
        {
            let (img_w, img_h) = cached_img.dimensions();
            let row_stride = match &cached_img {
                TransducedImage::Bilevel1Bpp {
                    row_stride_bytes, ..
                } => *row_stride_bytes as f32,
                _ => 0.0,
            };
            let black_is_1 = match &cached_img {
                TransducedImage::Bilevel1Bpp {
                    black_is_1: true, ..
                } => 1.0,
                _ => 0.0,
            };
            let img_idx = page.push_image(cached_img);
            let tint_rgba = [
                gs.fill_rgb[0] * gs.fill_alpha,
                gs.fill_rgb[1] * gs.fill_alpha,
                gs.fill_rgb[2] * gs.fill_alpha,
                gs.fill_alpha,
            ];
            let paint_idx = page.push_paint(PaintShadingRecord {
                header: [paint_kind::IMAGE, img_idx, u32::from(is_one_bpp), 0],
                params0: [0.0, 0.0, 1.0, 1.0],
                params1: [img_w as f32, img_h as f32, black_is_1, row_stride],
                params2: tint_rgba,
            });
            self.image_cache.borrow_mut().insert(
                (oid.0, req_w_bucket, req_h_bucket, default_cs_sig),
                (img_idx, paint_idx, is_one_bpp, has_own_smask),
            );
            let prev_sm = page.active_smask_idx;
            if has_own_smask {
                page.active_smask_idx = None;
            }
            page.emit_image_quad(
                img_idx,
                paint_idx,
                gs.ctm.to_f32(),
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                is_one_bpp,
                false,
                gs.fill_alpha,
            );
            page.active_smask_idx = prev_sm;
            return Ok(());
        }

        let (
            w_i64,
            h_i64,
            bpc,
            is_mask,
            cs_val,
            decode_arr,
            smask_ref,
            smask_in_data,
            mask_stream_ref,
            color_key_mask,
        ) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let d = meta.dict;
            let w_i64 = self
                .doc
                .dict_get_resolved(d, Atom::WIDTH, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0);
            let h_i64 = self
                .doc
                .dict_get_resolved(d, Atom::HEIGHT, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0);
            let bpc = self
                .doc
                .dict_get_resolved(d, Atom::BITS_PER_COMPONENT, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(8)
                .clamp(1, 16) as u8;
            let is_mask = self
                .doc
                .dict_get_resolved(d, Atom::IMAGE_MASK, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_bool)
                .unwrap_or(false);
            let cs_val = self
                .doc
                .dict_get_resolved(d, Atom::COLOR_SPACE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            let smask_ref = arena
                .dict_get(d, Atom::SMASK)
                .and_then(RawVal::as_ref)
                .map(|r| r.obj_id());
            let smask_in_data = {
                let smid_atom = arena.intern(b"SMaskInData");
                self.doc
                    .dict_get_resolved(d, smid_atom, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0)
            };
            let mut mask_stream_ref: Option<ObjId> = None;
            let mut color_key_mask: Option<Vec<u32>> = None;
            if smask_ref.is_none()
                && let Some(m_raw) = arena.dict_get(d, Atom::MASK)
            {
                let m_oid = m_raw.as_ref().map(|r| r.obj_id());
                if let Ok(mv) = self.doc.resolve(m_raw, &mut arena, &mut cache, &dec) {
                    if let Some(ar) = mv.as_array() {
                        color_key_mask = Some(
                            arena
                                .array_slice(ar)
                                .iter()
                                .take(64)
                                .filter_map(|v| v.as_i64().map(|n| n.max(0) as u32))
                                .collect(),
                        );
                    } else if mv.as_stream_idx().is_some() {
                        mask_stream_ref = m_oid;
                    }
                }
            }
            drop(arena);
            drop(cache);
            let decode_arr = self.read_f32_vec_capped(d, Atom::DECODE, 64);
            (
                w_i64,
                h_i64,
                bpc,
                is_mask,
                cs_val,
                decode_arr,
                smask_ref,
                smask_in_data,
                mask_stream_ref,
                color_key_mask,
            )
        };
        if w_i64 <= 0 || h_i64 <= 0 || w_i64 > 1_000_000 || h_i64 > 1_000_000 {
            return Ok(());
        }
        let w = w_i64 as u32;
        let h = h_i64 as u32;
        let raw_pixels_u64 = (w as u64).saturating_mul(h as u64);
        let max_raw_pixels: u64 = if bpc == 1 {
            1_000_000_000
        } else {
            128 * 1024 * 1024
        };
        let can_stream_giant_8bit = !is_mask
            && bpc == 8
            && w <= 100_000
            && h <= 100_000
            && raw_pixels_u64 > 4 * 1024 * 1024
            && raw_pixels_u64 <= 10_000_000_000
            && color_key_mask.is_none();
        let can_stream_giant_1bit_mask = is_mask
            && bpc == 1
            && w <= 100_000
            && h <= 100_000
            && raw_pixels_u64 > 4 * 1024 * 1024
            && raw_pixels_u64 <= 4_000_000_000;
        if !can_stream_giant_8bit && !can_stream_giant_1bit_mask && raw_pixels_u64 > max_raw_pixels
        {
            return Ok(());
        }
        // ISO 32000-1 §11.6.5.3 / Table 89: An image's own `/SMask` (or JPX `/SMaskInData > 0`)
        // supersedes any soft mask active in the graphics state.
        let has_own_smask = smask_ref.is_some() || smask_in_data > 0;

        let cs = if is_mask {
            ColorSpace::DeviceGray
        } else if let Some(v) = cs_val {
            if let Some(a) = v.as_atom()
                && !matches!(a, Atom::DEVICE_GRAY | Atom::DEVICE_RGB | Atom::DEVICE_CMYK)
                && let Some(name_str) = self.atom_to_string(a)
                && let Some(named_cs) = self.resolve_color_space(name_str.as_bytes())
            {
                named_cs
            } else {
                self.parse_color_space_val(v, 0)
            }
        } else {
            ColorSpace::DeviceRGB
        };

        // Borrow raw stream zero-copy directly from `doc.data` when `meta.buf_id == 0` and unencrypted!
        let extra_raw_owned;
        let raw_slice: &[u8] = if meta.buf_id == 0 {
            let start = meta.data_offset as usize;
            let end = start
                .checked_add(meta.data_len as usize)
                .ok_or(PdfError::Syntax {
                    offset: start,
                    msg: "image stream range overflow",
                })?;
            self.doc.data.get(start..end).ok_or(PdfError::Syntax {
                offset: start,
                msg: "image stream range out of bounds",
            })?
        } else {
            let arena = self.arena.borrow();
            extra_raw_owned = arena.resolve_stream(self.doc.data, meta)?.to_vec();
            &extra_raw_owned
        };
        let effective_raw: &[u8] = raw_slice;

        let (filters, parms) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            extract_filters_and_parms(self.doc, meta.dict, &mut arena, &mut cache, &dec)?
        };

        // Fast Path A: Target-DPI Reduced-IDCT JPEG (`DCTDecode`, including multi-filter chains
        // ending in `DCTDecode`), preserving declared PDF `/ColorSpace` (`ICCBased`, `Separation`,
        // `DeviceN`, `CalRGB`, `CalGray`, `Lab`, `DeviceCMYK`) and per-channel `/Decode`!
        let (img, is_one_bpp): (TransducedImage, bool) = if filters
            .last()
            .is_some_and(|&f| matches!(f, Atom::DCT_DECODE | Atom::DCT))
            && !is_mask
        {
            let jpeg_owned;
            let jpeg_input: &[u8] = if filters.len() > 1 {
                let pre_specs = self.build_full_filter_specs(
                    meta.dict,
                    &filters[..filters.len() - 1],
                    &parms,
                    w as usize,
                    h as usize,
                );
                match decode_filter_chain(
                    effective_raw,
                    &pre_specs,
                    None,
                    self.doc.limits.max_stream_bytes,
                ) {
                    Ok(v) => {
                        jpeg_owned = v;
                        &jpeg_owned
                    }
                    Err(PdfError::Codec { .. }) => return Ok(()),
                    Err(e) => return Err(e),
                }
            } else {
                effective_raw
            };
            let ct = self.read_dct_color_transform(meta.dict);
            let (jreq_w, jreq_h) = if color_key_mask.is_some() {
                (w, h)
            } else {
                (req_w, req_h)
            };
            let jpeg = match decode_jpeg_scaled_with_transform(
                jpeg_input,
                jreq_w,
                jreq_h,
                ct,
                self.doc.limits.max_stream_bytes,
            ) {
                Ok(j) => j,
                Err(PdfError::Codec { .. }) => return Ok(()),
                Err(e) => return Err(e),
            };
            let ck_opt = color_key_mask.as_deref();
            let raw_nc = if jpeg.components == 4 && !jpeg.is_cmyk {
                3usize
            } else {
                jpeg.components as usize
            };
            let eff_cs: &ColorSpace =
                if cs.num_components() == raw_nc && (!jpeg.is_cmyk || cs.num_components() == 4) {
                    &cs
                } else if raw_nc == 1 {
                    &ColorSpace::DeviceGray
                } else if jpeg.is_cmyk || raw_nc == 4 {
                    &ColorSpace::DeviceCMYK
                } else {
                    &ColorSpace::DeviceRGB
                };
            let is_identity_decode = decode_arr.is_empty()
                || (decode_arr.len() >= raw_nc * 2
                    && (0..raw_nc).all(|c| {
                        (decode_arr[c * 2] - 0.0).abs() < 1e-5
                            && (decode_arr[c * 2 + 1] - 1.0).abs() < 1e-5
                    }));
            let is_uniform_invert = decode_arr.len() >= raw_nc * 2
                && (0..raw_nc).all(|c| {
                    (decode_arr[c * 2] - 1.0).abs() < 1e-5
                        && (decode_arr[c * 2 + 1] - 0.0).abs() < 1e-5
                });
            let is_simple_device = match eff_cs {
                ColorSpace::DeviceRGB | ColorSpace::DeviceGray | ColorSpace::DeviceCMYK => true,
                ColorSpace::IccBased(icc) => icc.is_srgb_identity,
                _ => false,
            };

            let rgba_slab = if is_simple_device && (is_identity_decode || is_uniform_invert) {
                if jpeg.components == 4 && !jpeg.is_cmyk {
                    let mut d = jpeg.data;
                    let ck6 = ck_opt.filter(|m| m.len() >= 6);
                    if is_uniform_invert || ck6.is_some() {
                        for px in d.as_mut_slice().as_chunks_mut::<4>().0 {
                            if let Some(ck) = ck6
                                && (ck[0]..=ck[1]).contains(&(px[0] as u32))
                                && (ck[2]..=ck[3]).contains(&(px[1] as u32))
                                && (ck[4]..=ck[5]).contains(&(px[2] as u32))
                            {
                                *px = [0, 0, 0, 0];
                                continue;
                            }
                            if is_uniform_invert {
                                px[0] = 255 - px[0];
                                px[1] = 255 - px[1];
                                px[2] = 255 - px[2];
                            }
                        }
                    }
                    d
                } else if jpeg.is_cmyk && jpeg.components == 4 {
                    let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                    if is_uniform_invert || ck_opt.is_some() {
                        let ck8 = ck_opt.filter(|m| m.len() >= 8);
                        for (src, dst) in jpeg
                            .data
                            .as_slice()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                        {
                            if let Some(ck) = ck8
                                && (ck[0]..=ck[1]).contains(&(src[0] as u32))
                                && (ck[2]..=ck[3]).contains(&(src[1] as u32))
                                && (ck[4]..=ck[5]).contains(&(src[2] as u32))
                                && (ck[6]..=ck[7]).contains(&(src[3] as u32))
                            {
                                *dst = [0, 0, 0, 0];
                                continue;
                            }
                            let [r, g, b] = if is_uniform_invert {
                                cmyk_to_srgb_u8(
                                    255 - src[0],
                                    255 - src[1],
                                    255 - src[2],
                                    255 - src[3],
                                )
                            } else {
                                cmyk_to_srgb_u8(src[0], src[1], src[2], src[3])
                            };
                            dst[0] = r;
                            dst[1] = g;
                            dst[2] = b;
                            dst[3] = 255;
                        }
                    } else {
                        cmyk8_slice_to_rgba8(jpeg.data.as_slice(), out.as_mut_slice());
                    }
                    out
                } else if jpeg.components == 1 {
                    let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                    let ck2 = ck_opt.filter(|m| m.len() >= 2);
                    #[cfg(not(target_arch = "wasm32"))]
                    if ck2.is_none() && n_px >= 262_144 {
                        use rayon::prelude::*;
                        let src_sl = jpeg.data.as_slice();
                        let dst_sl = out.as_mut_slice();
                        pedefeitor_core::EnginePools::global().install_primary(|| {
                            src_sl
                                .par_chunks(65_536)
                                .zip(dst_sl.par_chunks_mut(65_536 * 4))
                                .for_each(|(s_chunk, d_chunk)| {
                                    for (&g_raw, dst) in s_chunk
                                        .iter()
                                        .zip(d_chunk.as_chunks_mut::<4>().0.iter_mut())
                                    {
                                        let g = if is_uniform_invert {
                                            255 - g_raw
                                        } else {
                                            g_raw
                                        };
                                        *dst = [g, g, g, 255];
                                    }
                                });
                        });
                    } else {
                        for (&g_raw, dst) in jpeg
                            .data
                            .as_slice()
                            .iter()
                            .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                        {
                            if let Some(ck) = ck2
                                && (ck[0]..=ck[1]).contains(&(g_raw as u32))
                            {
                                *dst = [0, 0, 0, 0];
                                continue;
                            }
                            let g = if is_uniform_invert {
                                255 - g_raw
                            } else {
                                g_raw
                            };
                            *dst = [g, g, g, 255];
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    for (&g_raw, dst) in jpeg
                        .data
                        .as_slice()
                        .iter()
                        .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                    {
                        if let Some(ck) = ck2
                            && (ck[0]..=ck[1]).contains(&(g_raw as u32))
                        {
                            *dst = [0, 0, 0, 0];
                            continue;
                        }
                        let g = if is_uniform_invert {
                            255 - g_raw
                        } else {
                            g_raw
                        };
                        *dst = [g, g, g, 255];
                    }
                    out
                } else {
                    let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                    let ck6 = ck_opt.filter(|m| m.len() >= 6);
                    for (src, dst) in jpeg
                        .data
                        .as_slice()
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                    {
                        if let Some(ck) = ck6
                            && (ck[0]..=ck[1]).contains(&(src[0] as u32))
                            && (ck[2]..=ck[3]).contains(&(src[1] as u32))
                            && (ck[4]..=ck[5]).contains(&(src[2] as u32))
                        {
                            *dst = [0, 0, 0, 0];
                            continue;
                        }
                        dst[0] = if is_uniform_invert {
                            255 - src[0]
                        } else {
                            src[0]
                        };
                        dst[1] = if is_uniform_invert {
                            255 - src[1]
                        } else {
                            src[1]
                        };
                        dst[2] = if is_uniform_invert {
                            255 - src[2]
                        } else {
                            src[2]
                        };
                        dst[3] = 255;
                    }
                    out
                }
            } else {
                // Full color-managed path (`ICCBased`, `Separation`, `DeviceN`, `CalRGB`, `CalGray`,
                // `Lab`, or custom per-channel `/Decode` on JPEG)!
                let n_px = (jpeg.width as usize) * (jpeg.height as usize);
                // Pack 4-byte RGBA back to 3-byte RGB if `decode_jpeg_scaled` expanded 3->4
                let packed_owned: Vec<u8>;
                let raw_samples: &[u8] = if jpeg.components == 4 && !jpeg.is_cmyk {
                    let mut rgb3 = Vec::with_capacity(n_px * 3);
                    for px in jpeg.data.as_slice().as_chunks::<4>().0 {
                        rgb3.push(px[0]);
                        rgb3.push(px[1]);
                        rgb3.push(px[2]);
                    }
                    packed_owned = rgb3;
                    &packed_owned
                } else {
                    jpeg.data.as_slice()
                };
                // Fast batch `moxcms` 8-bit ICC transform when `eff_cs` is `IccBased` with identity or all-invert decode!
                let mut icc_out: Option<PageAlignedSlab<u8>> = None;
                if matches!(eff_cs, ColorSpace::IccBased(_))
                    && (is_identity_decode || is_uniform_invert)
                    && ck_opt.is_none()
                {
                    let inv_buf;
                    let src_for_icc: &[u8] = if is_uniform_invert {
                        inv_buf = raw_samples.iter().map(|&b| 255 - b).collect::<Vec<u8>>();
                        &inv_buf
                    } else {
                        raw_samples
                    };
                    let mut rgb_out = vec![0u8; n_px * 3];
                    if eff_cs.try_transform_8bit_to_rgb(src_for_icc, &mut rgb_out) {
                        let mut slab = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                        for (src, dst) in rgb_out
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .zip(slab.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                        {
                            dst[0] = src[0];
                            dst[1] = src[1];
                            dst[2] = src[2];
                            dst[3] = 255;
                        }
                        icc_out = Some(slab);
                    }
                }
                if let Some(slab) = icc_out {
                    slab
                } else {
                    expand_samples_to_rgba8(
                        raw_samples,
                        jpeg.width,
                        jpeg.height,
                        8,
                        eff_cs,
                        false,
                        &decode_arr,
                        ck_opt,
                        gs,
                    )
                }
            };
            let (rgba_slab, out_w, out_h) = if let Some(sm_id) = smask_ref {
                self.apply_image_smask(
                    sm_id,
                    rgba_slab,
                    jpeg.width,
                    jpeg.height,
                    eff_cs,
                    false,
                    req_w,
                    req_h,
                )
            } else if let Some(ms_id) = mask_stream_ref {
                self.apply_image_smask(
                    ms_id,
                    rgba_slab,
                    jpeg.width,
                    jpeg.height,
                    eff_cs,
                    true,
                    req_w,
                    req_h,
                )
            } else {
                (rgba_slab, jpeg.width, jpeg.height)
            };
            (TransducedImage::rgba8(out_w, out_h, rgba_slab), false)
        } else if filters.len() == 1
            && matches!(
                filters[0],
                Atom::CCITT_FAX_DECODE | Atom::CCF | Atom::JBIG2_DECODE
            )
            && bpc == 1
            && smask_ref.is_none()
            && mask_stream_ref.is_none()
            && (is_mask || matches!(cs, ColorSpace::DeviceGray))
        {
            // Fast Path B: 1-bpp Bi-Level Bitplane (`R8Uint` — zero 8-bit CPU expansion!)
            let bp = if matches!(filters[0], Atom::JBIG2_DECODE) {
                let globals = self.read_jbig2_globals(meta.dict);
                match decode_bilevel_bitplane(
                    BilevelSource::Jbig2 {
                        data: effective_raw,
                        globals: globals.as_deref(),
                        width_hint: w,
                        height_hint: h,
                    },
                    self.doc.limits.max_stream_bytes,
                ) {
                    Ok(v) => v,
                    Err(PdfError::Codec { .. }) => return Ok(()),
                    Err(e) => return Err(e),
                }
            } else {
                let ccitt = self.read_ccitt_params(meta.dict, w as usize, h as usize);
                match decode_bilevel_bitplane(
                    BilevelSource::Ccitt {
                        data: effective_raw,
                        params: ccitt,
                    },
                    self.doc.limits.max_stream_bytes,
                ) {
                    Ok(v) => v,
                    Err(PdfError::Codec { .. }) => return Ok(()),
                    Err(e) => return Err(e),
                }
            };
            let invert = decode_arr.len() >= 2 && decode_arr[0] > decode_arr[1];
            (
                TransducedImage::bilevel_1bpp(
                    bp.width,
                    bp.height,
                    bp.row_stride_bytes,
                    bp.black_is_1 ^ invert,
                    bp.data,
                ),
                true,
            )
        } else if filters.len() == 1 && filters[0] == Atom::JPX_DECODE {
            let is_pdf_indexed = matches!(cs, ColorSpace::Indexed { .. });
            let jpx = match decode_jpx_with_options(
                effective_raw,
                !is_pdf_indexed,
                Some((req_w, req_h)),
                self.doc.limits.max_stream_bytes,
            ) {
                Ok(v) => v,
                Err(PdfError::Codec { .. }) => return Ok(()),
                Err(e) => return Err(e),
            };
            let rgba = if jpx.has_alpha && jpx.components == 4 {
                let n_px = (jpx.width as usize) * (jpx.height as usize);
                let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                for (src, dst) in jpx
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                {
                    let a = src[3] as u16;
                    dst[0] = ((src[0] as u16 * a + 127) / 255) as u8;
                    dst[1] = ((src[1] as u16 * a + 127) / 255) as u8;
                    dst[2] = ((src[2] as u16 * a + 127) / 255) as u8;
                    dst[3] = src[3];
                }
                out
            } else if jpx.has_alpha && jpx.components == 2 {
                let n_px = (jpx.width as usize) * (jpx.height as usize);
                let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                for (src, dst) in jpx
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                {
                    let a = src[1] as u16;
                    let g = ((src[0] as u16 * a + 127) / 255) as u8;
                    dst[0] = g;
                    dst[1] = g;
                    dst[2] = g;
                    dst[3] = src[1];
                }
                out
            } else {
                // Preserve declared PDF `/ColorSpace` (`Indexed`, `Separation`, `DeviceN(1)`,
                // `CalGray`, `ICCBased`, custom `/Decode`).
                let jpx_cs: &ColorSpace = if (is_pdf_indexed && jpx.components == 1)
                    || (cs_val.is_some() && cs.num_components() == jpx.components as usize)
                {
                    &cs
                } else if jpx.is_cmyk {
                    &ColorSpace::DeviceCMYK
                } else if jpx.components == 1 {
                    &ColorSpace::DeviceGray
                } else {
                    &ColorSpace::DeviceRGB
                };
                if is_pdf_indexed && jpx.components == 1 {
                    let max_sample = jpx.data.iter().copied().max().unwrap_or(0);
                    let hival = match &cs {
                        ColorSpace::Indexed { hival, .. } => *hival,
                        _ => 255,
                    };
                    let scaled_from_bpc = bpc < 8 && max_sample > hival;
                    let max_bpc_val = ((1u32 << bpc.min(8)) - 1).max(1);
                    let mut lut = [[0u8; 3]; 256];
                    for (v, slot) in lut.iter_mut().enumerate() {
                        let comp = if scaled_from_bpc {
                            ((v as u32 * max_bpc_val + 127) / 255) as f32
                        } else {
                            v as f32
                        };
                        let rgb = cs.to_srgb(&[comp], self.doc.limits.max_ps_steps);
                        *slot = [
                            (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ];
                    }
                    let n_px = (jpx.width as usize) * (jpx.height as usize);
                    let mut out = PageAlignedSlab::<u8>::for_overwrite(n_px * 4);
                    for (&idx_b, dst) in jpx
                        .data
                        .iter()
                        .zip(out.as_mut_slice().as_chunks_mut::<4>().0.iter_mut())
                    {
                        let rgb = lut[idx_b as usize];
                        dst[0] = rgb[0];
                        dst[1] = rgb[1];
                        dst[2] = rgb[2];
                        dst[3] = 255;
                    }
                    out
                } else {
                    expand_samples_to_rgba8(
                        &jpx.data,
                        jpx.width,
                        jpx.height,
                        8,
                        jpx_cs,
                        false,
                        &decode_arr,
                        color_key_mask.as_deref(),
                        gs,
                    )
                }
            };
            let (rgba, out_w, out_h) = if let Some(sm_id) = smask_ref {
                self.apply_image_smask(sm_id, rgba, jpx.width, jpx.height, &cs, false, req_w, req_h)
            } else if let Some(ms_id) = mask_stream_ref {
                self.apply_image_smask(ms_id, rgba, jpx.width, jpx.height, &cs, true, req_w, req_h)
            } else {
                (rgba, jpx.width, jpx.height)
            };
            (TransducedImage::rgba8(out_w, out_h, rgba), false)
        } else if can_stream_giant_8bit
            && (filters.is_empty()
                || (filters.len() == 1 && matches!(filters[0], Atom::FLATE_DECODE | Atom::FL)))
            && (filters.is_empty() || effective_raw.len() >= 2048)
        {
            // Fast Path D: O(1)-RAM Streaming Giant 8-bit Image Box-Filter Downsampler.
            // Guard against tiny zip bombs declaring multi-gigapixel dimensions via a 256× ratio cap.
            let nc_est = cs.num_components().max(1) as u64;
            let est_uncompressed = raw_pixels_u64.saturating_mul(nc_est);
            let ratio_cap = (effective_raw.len() as u64)
                .saturating_mul(256)
                .max(self.doc.limits.max_stream_bytes as u64);
            if est_uncompressed > ratio_cap {
                return Ok(());
            }
            let is_flate = !filters.is_empty();
            // Exact destination pixel-grid fast path for upright axis-aligned giant images:
            // integrates exact source area directly onto `[ix0..ix1] x [iy0..iy1]` with exact fractional
            // border coverage (eliminating double-box-filter blur and border aliasing).
            if gs.ctm.is_axis_aligned()
                && gs.ctm.0[0] > 1e-6
                && gs.ctm.0[3] < -1e-6
                && smask_ref.is_none()
                && mask_stream_ref.is_none()
            {
                let dx0 = gs.ctm.0[4];
                let dx1 = gs.ctm.0[4] + gs.ctm.0[0];
                let dy0 = gs.ctm.0[5] + gs.ctm.0[3];
                let dy1 = gs.ctm.0[5];
                let pw = page.page_width_px() as i32;
                let ph = page.page_height_px() as i32;
                let ix0 = (dx0.floor() as i32).max(gs.scissor.x0 as i32).clamp(0, pw);
                let ix1 = (dx1.ceil() as i32).min(gs.scissor.x1 as i32).clamp(ix0, pw);
                let iy0 = (dy0.floor() as i32).max(gs.scissor.y0 as i32).clamp(0, ph);
                let iy1 = (dy1.ceil() as i32).min(gs.scissor.y1 as i32).clamp(iy0, ph);
                if ix1 <= ix0 || iy1 <= iy0 {
                    return Ok(());
                }
                let ow = (ix1 - ix0) as u32;
                let oh = (iy1 - iy0) as u32;
                if ow <= 4096 && oh <= 4096 {
                    let Some(slab) = stream_downsample_giant_8bit_to_grid(
                        effective_raw,
                        is_flate,
                        &parms,
                        w,
                        h,
                        [dx0, dy0, dx1, dy1],
                        [ix0, iy0, ix1, iy1],
                        &cs,
                        &decode_arr,
                        self.doc.limits.max_ps_steps,
                    ) else {
                        return Ok(());
                    };
                    let img_idx = page.push_image(TransducedImage::rgba8(ow, oh, slab));
                    let paint_idx = page.push_paint(PaintShadingRecord {
                        header: [paint_kind::IMAGE, img_idx, 0, 0],
                        params0: [0.0, 0.0, 1.0, 1.0],
                        params1: [ow as f32, oh as f32, 0.0, 0.0],
                        params2: [1.0, 1.0, 1.0, 1.0],
                    });
                    let fwd =
                        Affine2D::new(ow as f32, 0.0, 0.0, -(oh as f32), ix0 as f32, iy1 as f32);
                    page.emit_image_quad(
                        img_idx,
                        paint_idx,
                        fwd,
                        gs.scissor,
                        gs.blend_mode,
                        gs.group_slot,
                        false,
                        false,
                        gs.fill_alpha,
                    );
                    return Ok(());
                }
            }
            let out_w = req_w.clamp(1, w).min(4096);
            let out_h = req_h.clamp(1, h).min(4096);
            let Some(rgba) = stream_downsample_giant_8bit_image(
                effective_raw,
                is_flate,
                &parms,
                w,
                h,
                out_w,
                out_h,
                &cs,
                &decode_arr,
                self.doc.limits.max_ps_steps,
            ) else {
                return Ok(());
            };
            let (rgba, fw, fh) = if let Some(sm_id) = smask_ref {
                self.apply_image_smask(sm_id, rgba, out_w, out_h, &cs, false, req_w, req_h)
            } else if let Some(ms_id) = mask_stream_ref {
                self.apply_image_smask(ms_id, rgba, out_w, out_h, &cs, true, req_w, req_h)
            } else {
                (rgba, out_w, out_h)
            };
            (TransducedImage::rgba8(fw, fh, rgba), false)
        } else if can_stream_giant_1bit_mask
            && let Some(mode) = classify_stream_filter_mode(&filters, &parms)
        {
            // Fast Path D2: O(1)-RAM Streaming Giant 1-bpc Stencil `ImageMask` POPCNT Downsampler.
            let est_uncompressed = (w as u64).div_ceil(8).saturating_mul(h as u64);
            let ratio_cap = (effective_raw.len() as u64)
                .saturating_mul(1032)
                .max(self.doc.limits.max_stream_bytes as u64);
            if est_uncompressed > ratio_cap {
                return Ok(());
            }
            let out_w = req_w.clamp(1, w).min(4096);
            let out_h = req_h.clamp(1, h).min(4096);
            let invert = decode_arr.len() >= 2 && decode_arr[0] > decode_arr[1];
            let mut reader = pedefeitor_codec::open_stream_reader(effective_raw, mode);
            let Some(rgba) = stream_downsample_giant_1bit_mask(
                &mut *reader,
                w,
                h,
                out_w,
                out_h,
                invert,
                gs.fill_rgb,
            ) else {
                return Ok(());
            };
            (TransducedImage::rgba8(out_w, out_h, rgba), false)
        } else {
            let specs =
                self.build_full_filter_specs(meta.dict, &filters, &parms, w as usize, h as usize);
            let decoded = match decode_filter_chain(
                effective_raw,
                &specs,
                None,
                self.doc.limits.max_stream_bytes,
            ) {
                Ok(v) => v,
                Err(PdfError::Codec { .. }) => return Ok(()),
                Err(e) => return Err(e),
            };
            let (rgba, base_w, base_h) = if is_mask
                && bpc == 1
                && raw_pixels_u64 > 4 * 1024 * 1024
                && (req_w < w || req_h < h)
            {
                let ow = req_w.clamp(1, w).min(4096);
                let oh = req_h.clamp(1, h).min(4096);
                let invert = decode_arr.len() >= 2 && decode_arr[0] > decode_arr[1];
                let mut cur = std::io::Cursor::new(decoded.as_slice());
                let Some(slab) =
                    stream_downsample_giant_1bit_mask(&mut cur, w, h, ow, oh, invert, gs.fill_rgb)
                else {
                    return Ok(());
                };
                (slab, ow, oh)
            } else if (w as u64).saturating_mul(h as u64) > 4 * 1024 * 1024
                && (req_w < w || req_h < h)
                && !is_mask
                && color_key_mask.is_none()
                && bpc <= 8
            {
                let ow = req_w.clamp(1, w).min(4096);
                let oh = req_h.clamp(1, h).min(4096);
                (
                    expand_samples_downsampled_to_rgba8(
                        &decoded,
                        w,
                        h,
                        ow,
                        oh,
                        bpc,
                        &cs,
                        &decode_arr,
                        self.doc.limits.max_ps_steps,
                    ),
                    ow,
                    oh,
                )
            } else {
                (
                    expand_samples_to_rgba8(
                        &decoded,
                        w,
                        h,
                        bpc,
                        &cs,
                        is_mask,
                        &decode_arr,
                        color_key_mask.as_deref(),
                        gs,
                    ),
                    w,
                    h,
                )
            };
            let (rgba, out_w, out_h) = if let Some(sm_id) = smask_ref {
                self.apply_image_smask(sm_id, rgba, base_w, base_h, &cs, false, req_w, req_h)
            } else if let Some(ms_id) = mask_stream_ref {
                self.apply_image_smask(ms_id, rgba, base_w, base_h, &cs, true, req_w, req_h)
            } else {
                (rgba, base_w, base_h)
            };
            (TransducedImage::rgba8(out_w, out_h, rgba), false)
        };

        let (img_w, img_h) = img.dimensions();
        let row_stride = match &img {
            TransducedImage::Bilevel1Bpp {
                row_stride_bytes, ..
            } => *row_stride_bytes as f32,
            _ => 0.0,
        };
        let black_is_1 = match &img {
            TransducedImage::Bilevel1Bpp {
                black_is_1: true, ..
            } => 1.0,
            _ => 0.0,
        };
        if let Some(oid) = obj_id
            && !is_mask
            && let Some(dmc) = self.doc_media_cache
        {
            dmc.insert(
                oid.0,
                req_w_bucket,
                req_h_bucket,
                default_cs_sig,
                img.clone(),
                is_one_bpp,
                has_own_smask,
            );
        }
        if is_mask && matches!(gs.fill_pattern, Some(ActivePattern::Empty)) {
            return Ok(());
        }
        // ISO 32000-1 §8.9.6.2: A stencil `/ImageMask true` painted with an active Pattern
        // (`Shading` or `Tiling`) stencils the pattern through the 1-bit mask via a tight-bbox
        // Alpha `SoftMaskBuffer`.
        if is_mask
            && matches!(
                gs.fill_pattern,
                Some(ActivePattern::Shading { .. } | ActivePattern::Tiling { .. })
            )
        {
            let dev_box = gs.ctm.transform_rect_f32(RectF32::new(0.0, 0.0, 1.0, 1.0));
            let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
            let clipped = gs.scissor.intersect(ScissorRect {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            });
            if clipped.is_empty() {
                return Ok(());
            }
            let mw = (clipped.x1 - clipped.x0) as u32;
            let mh = (clipped.y1 - clipped.y0) as u32;
            if mw == 0 || mh == 0 || (mw as u64).saturating_mul(mh as u64) > 32 * 1024 * 1024 {
                return Ok(());
            }
            let shift_ctm = Affine2DF64::translate(-(clipped.x0 as f64), -(clipped.y0 as f64))
                .pre_concat(gs.ctm)
                .to_f32();
            let mut mask_page = TransducedPage::new(mw, mh);
            mask_page.viewport.bg_rgba8 = 0x0000_0000;
            let m_img_idx = mask_page.push_image(img);
            let m_paint_idx = mask_page.push_paint(PaintShadingRecord {
                header: [paint_kind::IMAGE, m_img_idx, u32::from(is_one_bpp), 1],
                params0: [0.0, 0.0, 1.0, 1.0],
                params1: [img_w as f32, img_h as f32, black_is_1, row_stride],
                params2: [1.0, 1.0, 1.0, 1.0],
            });
            mask_page.emit_image_quad(
                m_img_idx,
                m_paint_idx,
                shift_ctm,
                ScissorRect::full(mw, mh),
                PdfBlendMode::Normal,
                0,
                is_one_bpp,
                true,
                1.0,
            );
            let npix = (mw as usize) * (mh as usize);
            let mut m_rgba = vec![0u8; npix * 4];
            atlas.with_snapshot(|snap| {
                render_transduced_page_cpu(&mask_page, snap, &mut m_rgba);
            });
            let mut m_alpha: Vec<u8> = m_rgba.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
            if let Some(outer_sm_idx) = gs.smask_idx
                && let Some(outer_sm) = page.soft_masks.get(outer_sm_idx as usize)
            {
                for ly in 0..(mh as usize) {
                    let py = clipped.y0 as i32 + ly as i32;
                    for lx in 0..(mw as usize) {
                        let px = clipped.x0 as i32 + lx as i32;
                        let i = ly * (mw as usize) + lx;
                        let oa = outer_sm.sample(px, py);
                        m_alpha[i] = ((m_alpha[i] as f32) * oa + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
            let sm_buf = Arc::new(SoftMaskBuffer {
                x0: clipped.x0 as i32,
                y0: clipped.y0 as i32,
                width: mw,
                height: mh,
                alpha: m_alpha,
                default_outside: 0,
            });
            if let Some(sm_idx) = page.push_soft_mask(sm_buf) {
                let prev_sm = page.active_smask_idx;
                page.active_smask_idx = Some(sm_idx);
                let mut unit_pb = crate::path_emit::TransducePathBuilder::default();
                unit_pb.rect(0.0, 0.0, 1.0, 1.0);
                match gs.fill_pattern {
                    Some(ActivePattern::Tiling { obj_id, base_ctm }) => {
                        let _ = self.paint_tiling_pattern(
                            obj_id, base_ctm, &unit_pb, false, gs, atlas, page,
                        );
                    }
                    Some(ActivePattern::Shading { .. }) => {
                        crate::path_emit::transduce_fill_path(&unit_pb, false, gs, atlas, page);
                    }
                    _ => {}
                }
                page.active_smask_idx = prev_sm;
            }
            return Ok(());
        }

        let img_idx = page.push_image(img);
        let tint_rgba = [
            gs.fill_rgb[0] * gs.fill_alpha,
            gs.fill_rgb[1] * gs.fill_alpha,
            gs.fill_rgb[2] * gs.fill_alpha,
            gs.fill_alpha,
        ];
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [
                paint_kind::IMAGE,
                img_idx,
                u32::from(is_one_bpp),
                u32::from(is_mask),
            ],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [img_w as f32, img_h as f32, black_is_1, row_stride],
            params2: tint_rgba,
        });

        if let Some(oid) = obj_id
            && !is_mask
        {
            self.image_cache.borrow_mut().insert(
                (
                    oid.0,
                    req_w.next_power_of_two(),
                    req_h.next_power_of_two(),
                    default_cs_sig,
                ),
                (img_idx, paint_idx, is_one_bpp, has_own_smask),
            );
        }

        let prev_sm = page.active_smask_idx;
        if has_own_smask {
            page.active_smask_idx = None;
        }
        page.emit_image_quad(
            img_idx,
            paint_idx,
            gs.ctm.to_f32(),
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            is_one_bpp,
            is_mask,
            gs.fill_alpha,
        );
        page.active_smask_idx = prev_sm;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_image_smask(
        &self,
        sm_id: ObjId,
        mut base_rgba: PageAlignedSlab<u8>,
        base_w: u32,
        base_h: u32,
        base_cs: &ColorSpace,
        is_stencil_mask: bool,
        req_w: u32,
        req_h: u32,
    ) -> (PageAlignedSlab<u8>, u32, u32) {
        let dec = CodecStreamDecompressor;
        let sm_opt = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            self.doc
                .load_object(sm_id, &mut arena, &mut cache, &dec)
                .ok()
                .and_then(RawVal::as_stream_idx)
                .and_then(|idx| arena.stream_meta(idx))
        };
        let Some(sm) = sm_opt else {
            return (base_rgba, base_w, base_h);
        };
        let (sw_i64, sh_i64, sbpc, sm_has_image_mask, sm_decode, sm_matte_raw) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let sw = self
                .doc
                .dict_get_resolved(sm.dict, Atom::WIDTH, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0);
            let sh = self
                .doc
                .dict_get_resolved(sm.dict, Atom::HEIGHT, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0);
            let sbpc = self
                .doc
                .dict_get_resolved(
                    sm.dict,
                    Atom::BITS_PER_COMPONENT,
                    &mut arena,
                    &mut cache,
                    &dec,
                )
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(if is_stencil_mask { 1 } else { 8 })
                .clamp(1, 16) as u8;
            let sm_im = self
                .doc
                .dict_get_resolved(sm.dict, Atom::IMAGE_MASK, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_bool)
                .unwrap_or(false);
            drop(arena);
            drop(cache);
            let sm_decode = self.read_f32_vec_capped(sm.dict, Atom::DECODE, 8);
            let sm_matte_raw = if !is_stencil_mask {
                self.read_f32_vec_capped(sm.dict, Atom::MATTE, 8)
            } else {
                Vec::new()
            };
            (sw, sh, sbpc, sm_im, sm_decode, sm_matte_raw)
        };
        let max_sm_pixels: u64 = if sbpc == 1 {
            1_000_000_000
        } else {
            128 * 1024 * 1024
        };
        if sw_i64 <= 0
            || sh_i64 <= 0
            || sw_i64 > 1_000_000
            || sh_i64 > 1_000_000
            || (sw_i64 as u64).saturating_mul(sh_i64 as u64) > max_sm_pixels
        {
            return (base_rgba, base_w, base_h);
        }
        let sw = sw_i64 as u32;
        let sh = sh_i64 as u32;
        let matte_rgb: Option<[f32; 3]> = if !sm_matte_raw.is_empty() {
            Some(base_cs.to_srgb(&sm_matte_raw, self.doc.limits.max_ps_steps))
        } else {
            None
        };
        let (sm_filters, sm_parms) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            extract_filters_and_parms(self.doc, sm.dict, &mut arena, &mut cache, &dec)
                .unwrap_or_default()
        };
        let sm_req_w = req_w.max(base_w);
        let sm_req_h = req_h.max(base_h);
        let (raw_sm, eff_sw, eff_sh, eff_bpc): (Vec<u8>, usize, usize, u8) = if sm_filters.len()
            == 1
            && sm_filters[0] == Atom::JPX_DECODE
        {
            let raw_enc = {
                let arena = self.arena.borrow();
                let Ok(s) = arena.resolve_stream(self.doc.data, sm) else {
                    return (base_rgba, base_w, base_h);
                };
                s.to_vec()
            };
            let Ok(jpx) = decode_jpx_with_options(
                &raw_enc,
                true,
                Some((sm_req_w, sm_req_h)),
                self.doc.limits.max_stream_bytes,
            ) else {
                return (base_rgba, base_w, base_h);
            };
            let stride = (jpx.components as usize).max(1);
            let gray: Vec<u8> = if stride == 1 {
                jpx.data
            } else {
                jpx.data.chunks_exact(stride).map(|c| c[0]).collect()
            };
            (gray, jpx.width as usize, jpx.height as usize, 8)
        } else if sm_filters.len() == 1 && matches!(sm_filters[0], Atom::DCT_DECODE | Atom::DCT) {
            let raw_enc = {
                let arena = self.arena.borrow();
                let Ok(s) = arena.resolve_stream(self.doc.data, sm) else {
                    return (base_rgba, base_w, base_h);
                };
                s.to_vec()
            };
            let ct = self.read_dct_color_transform(sm.dict);
            let Ok(jpeg) = decode_jpeg_scaled_with_transform(
                &raw_enc,
                sm_req_w,
                sm_req_h,
                ct,
                self.doc.limits.max_stream_bytes,
            ) else {
                return (base_rgba, base_w, base_h);
            };
            let stride = (jpeg.components as usize).max(1);
            let gray: Vec<u8> = if stride == 1 {
                jpeg.data.as_slice().to_vec()
            } else {
                jpeg.data
                    .as_slice()
                    .chunks_exact(stride)
                    .map(|c| c[0])
                    .collect()
            };
            (gray, jpeg.width as usize, jpeg.height as usize, 8)
        } else {
            let raw_enc = {
                let arena = self.arena.borrow();
                let Ok(s) = arena.resolve_stream(self.doc.data, sm) else {
                    return (base_rgba, base_w, base_h);
                };
                s.to_vec()
            };
            let raw = if sm_filters.is_empty() {
                raw_enc
            } else {
                let specs = self.build_full_filter_specs(
                    sm.dict,
                    &sm_filters,
                    &sm_parms,
                    sw as usize,
                    sh as usize,
                );
                let Ok(dec_buf) =
                    decode_filter_chain(&raw_enc, &specs, None, self.doc.limits.max_stream_bytes)
                else {
                    return (base_rgba, base_w, base_h);
                };
                dec_buf
            };
            (raw, sw as usize, sh as usize, sbpc)
        };

        let sw_u = eff_sw.max(1);
        let sh_u = eff_sh.max(1);
        let sbpc = eff_bpc;
        let (d0, d1) = if sm_decode.len() >= 2 {
            (sm_decode[0], sm_decode[1])
        } else if is_stencil_mask && sm_has_image_mask {
            // Explicit `/Mask` stream marked `/ImageMask true`: 0 = paint, 1 = mask (ISO 32000-1 §8.9.6.3)
            (1.0, 0.0)
        } else {
            // SoftMask `/SMask` or explicit `/Mask` with `/ColorSpace /DeviceGray`: 0 = masked, 1 = paint.
            (0.0, 1.0)
        };
        let is_stencil_invert = is_stencil_mask
            && sm_has_image_mask
            && sm_decode.len() >= 2
            && sm_decode[0] > sm_decode[1];
        let max_bpc_val = ((1u32 << (sbpc.min(16))) - 1).max(1) as f32;
        let row_bytes = (sw_u * sbpc as usize).div_ceil(8);

        let sample_mask_alpha = |sx: usize, sy: usize| -> f32 {
            let v_norm = if sbpc == 8 {
                raw_sm.get(sy * sw_u + sx).copied().unwrap_or(255) as f32 * (1.0 / 255.0)
            } else if sbpc == 16 {
                let off = (sy * sw_u + sx) * 2;
                let b0 = raw_sm.get(off).copied().unwrap_or(255) as u32;
                let b1 = raw_sm.get(off + 1).copied().unwrap_or(255) as u32;
                ((b0 << 8) | b1) as f32 * (1.0 / 65535.0)
            } else {
                let bit = sx * sbpc as usize;
                let byte = raw_sm
                    .get(sy * row_bytes + (bit >> 3))
                    .copied()
                    .unwrap_or(0);
                let shift = 8usize.saturating_sub(sbpc as usize + (bit & 7));
                let mask = ((1u16 << sbpc) - 1) as u8;
                let v = (byte >> shift) & mask;
                v as f32 / max_bpc_val
            };
            if is_stencil_mask && sm_has_image_mask {
                let bit_set = v_norm >= 0.5;
                if is_stencil_invert {
                    if bit_set { 1.0 } else { 0.0 }
                } else if bit_set {
                    0.0
                } else {
                    1.0
                }
            } else {
                (d0 + v_norm * (d1 - d0)).clamp(0.0, 1.0)
            }
        };

        // Preserve fine soft-mask resolution when the mask is higher-resolution than the base image,
        // box-averaging giant 1-bpc masks cleanly into target display resolution.
        let cap_w = req_w.max(base_w).clamp(1, 4096);
        let cap_h = req_h.max(base_h).clamp(1, 4096);
        let out_w = base_w.max((sw_u as u32).min(cap_w)).clamp(1, 4096);
        let out_h = base_h.max((sh_u as u32).min(cap_h)).clamp(1, 4096);
        let bw_u = (base_w as usize).max(1);
        let bh_u = (base_h as usize).max(1);
        let ow_u = out_w as usize;
        let oh_u = out_h as usize;

        // Hardware `popcnt` box-filter downsampling for giant 1-bpc SMasks.
        let downsampled_1bpc_alpha: Option<Vec<f32>> = if sbpc == 1
            && (sw_u > ow_u * 2 || sh_u > oh_u * 2)
        {
            let mut x_edges = Vec::with_capacity(ow_u + 1);
            for dx in 0..=ow_u {
                x_edges.push(((dx as u64 * sw_u as u64) / ow_u as u64) as usize);
            }
            let mut buf = vec![0.0f32; ow_u * oh_u];
            for dy in 0..oh_u {
                let y0 = ((dy as u64 * sh_u as u64) / oh_u as u64) as usize;
                let y1 = ((((dy as u64 + 1) * sh_u as u64) / oh_u as u64) as usize)
                    .max(y0 + 1)
                    .min(sh_u);
                let rows_n = (y1 - y0).max(1) as f64;
                for dx in 0..ow_u {
                    let x0 = x_edges[dx];
                    let x1 = x_edges[dx + 1].max(x0 + 1).min(sw_u);
                    let mut ones = 0u64;
                    for sy in y0..y1 {
                        let row = raw_sm.get(sy * row_bytes..).unwrap_or(&[]);
                        let mut x = x0;
                        while x < x1 && (x & 7) != 0 {
                            let byte = row.get(x >> 3).copied().unwrap_or(0);
                            ones += ((byte >> (7 - (x & 7))) & 1) as u64;
                            x += 1;
                        }
                        let b0 = x >> 3;
                        let b1 = x1 >> 3;
                        if b1 > b0 && b1 <= row.len() {
                            for &byte in &row[b0..b1] {
                                ones += byte.count_ones() as u64;
                            }
                            x = b1 << 3;
                        }
                        while x < x1 {
                            let byte = row.get(x >> 3).copied().unwrap_or(0);
                            ones += ((byte >> (7 - (x & 7))) & 1) as u64;
                            x += 1;
                        }
                    }
                    let frac_1 = (ones as f64 / ((x1 - x0) as f64 * rows_n)).clamp(0.0, 1.0) as f32;
                    let a_val = if is_stencil_mask && sm_has_image_mask {
                        if is_stencil_invert {
                            frac_1
                        } else {
                            1.0 - frac_1
                        }
                    } else {
                        (d0 + frac_1 * (d1 - d0)).clamp(0.0, 1.0)
                    };
                    buf[dy * ow_u + dx] = a_val;
                }
            }
            Some(buf)
        } else {
            None
        };

        if out_w == base_w && out_h == base_h {
            let dst = base_rgba.as_mut_slice();
            for y in 0..oh_u {
                let sy = ((y * sh_u) / oh_u).min(sh_u - 1);
                for x in 0..ow_u {
                    let sx = ((x * sw_u) / ow_u).min(sw_u - 1);
                    let a_f = if let Some(ref ds) = downsampled_1bpc_alpha {
                        ds[y * ow_u + x]
                    } else {
                        sample_mask_alpha(sx, sy)
                    };
                    let idx = (y * ow_u + x) * 4;
                    if idx + 3 < dst.len() {
                        let base_a = dst[idx + 3] as f32 * (1.0 / 255.0);
                        let out_a = (base_a * a_f).clamp(0.0, 1.0);
                        if let Some([mr, mg, mb]) = matte_rgb {
                            // ISO 32000-1 §11.6.5.3: c' = m + a*(c - m) => premul (a*c) = clamp(c' - (1-a)*m, 0, a)
                            let r_p = (dst[idx] as f32 * (1.0 / 255.0) - (1.0 - a_f) * mr)
                                .clamp(0.0, out_a);
                            let g_p = (dst[idx + 1] as f32 * (1.0 / 255.0) - (1.0 - a_f) * mg)
                                .clamp(0.0, out_a);
                            let b_p = (dst[idx + 2] as f32 * (1.0 / 255.0) - (1.0 - a_f) * mb)
                                .clamp(0.0, out_a);
                            dst[idx] = (r_p * 255.0 + 0.5) as u8;
                            dst[idx + 1] = (g_p * 255.0 + 0.5) as u8;
                            dst[idx + 2] = (b_p * 255.0 + 0.5) as u8;
                            dst[idx + 3] = (out_a * 255.0 + 0.5) as u8;
                        } else {
                            let a_u16 = (a_f * 255.0 + 0.5) as u16;
                            dst[idx] = ((dst[idx] as u16 * a_u16 + 127) / 255) as u8;
                            dst[idx + 1] = ((dst[idx + 1] as u16 * a_u16 + 127) / 255) as u8;
                            dst[idx + 2] = ((dst[idx + 2] as u16 * a_u16 + 127) / 255) as u8;
                            dst[idx + 3] = ((dst[idx + 3] as u16 * a_u16 + 127) / 255) as u8;
                        }
                    }
                }
            }
            return (base_rgba, base_w, base_h);
        }

        let src = base_rgba.as_slice();
        let mut out = PageAlignedSlab::<u8>::for_overwrite(ow_u * oh_u * 4);
        let dst = out.as_mut_slice();
        for y in 0..oh_u {
            let by = ((y * bh_u) / oh_u).min(bh_u - 1);
            let sy = ((y * sh_u) / oh_u).min(sh_u - 1);
            for x in 0..ow_u {
                let bx = ((x * bw_u) / ow_u).min(bw_u - 1);
                let sx = ((x * sw_u) / ow_u).min(sw_u - 1);
                let bi = (by * bw_u + bx) * 4;
                let di = (y * ow_u + x) * 4;
                let a_f = if let Some(ref ds) = downsampled_1bpc_alpha {
                    ds[y * ow_u + x]
                } else {
                    sample_mask_alpha(sx, sy)
                };
                let br = src.get(bi).copied().unwrap_or(0) as f32 * (1.0 / 255.0);
                let bg = src.get(bi + 1).copied().unwrap_or(0) as f32 * (1.0 / 255.0);
                let bb = src.get(bi + 2).copied().unwrap_or(0) as f32 * (1.0 / 255.0);
                let ba = src.get(bi + 3).copied().unwrap_or(255) as f32 * (1.0 / 255.0);
                let out_a = (ba * a_f).clamp(0.0, 1.0);
                let (r_p, g_p, b_p) = if let Some([mr, mg, mb]) = matte_rgb {
                    (
                        (br - (1.0 - a_f) * mr).clamp(0.0, out_a),
                        (bg - (1.0 - a_f) * mg).clamp(0.0, out_a),
                        (bb - (1.0 - a_f) * mb).clamp(0.0, out_a),
                    )
                } else {
                    (br * a_f, bg * a_f, bb * a_f)
                };
                dst[di] = (r_p * 255.0 + 0.5) as u8;
                dst[di + 1] = (g_p * 255.0 + 0.5) as u8;
                dst[di + 2] = (b_p * 255.0 + 0.5) as u8;
                dst[di + 3] = (out_a * 255.0 + 0.5) as u8;
            }
        }
        (out, out_w, out_h)
    }

    fn read_dct_color_transform(&self, dict: DictRef) -> Option<i32> {
        let dec = CodecStreamDecompressor;
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        if let Ok(Some(dp)) =
            self.doc
                .dict_get_resolved(dict, Atom::DECODE_PARMS, &mut arena, &mut cache, &dec)
        {
            if let Some(dp_dict) = dp.as_dict() {
                if let Ok(Some(v)) = self.doc.dict_get_resolved(
                    dp_dict,
                    Atom::COLOR_TRANSFORM,
                    &mut arena,
                    &mut cache,
                    &dec,
                ) && let Some(ct) = v.as_i64()
                {
                    return Some(ct as i32);
                }
            } else if let Some(ar) = dp.as_array() {
                let items = arena.array_slice(ar).to_vec();
                for item in items {
                    if let Ok(rv) = self.doc.resolve(item, &mut arena, &mut cache, &dec)
                        && let Some(dp_dict) = rv.as_dict()
                        && let Ok(Some(v)) = self.doc.dict_get_resolved(
                            dp_dict,
                            Atom::COLOR_TRANSFORM,
                            &mut arena,
                            &mut cache,
                            &dec,
                        )
                        && let Some(ct) = v.as_i64()
                    {
                        return Some(ct as i32);
                    }
                }
            }
        }
        // ISO 32000-1 Table 15: `/ColorTransform` is valid only inside `/DecodeParms` (never
        // on the Image dict directly, where stray `/ColorTransform 0` keys can appear on YCbCr JPEGs).
        None
    }

    fn read_jbig2_globals(&self, dict: DictRef) -> Option<Vec<u8>> {
        let dec = CodecStreamDecompressor;
        let (meta, oid) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let dp = self
                .doc
                .dict_get_resolved(dict, Atom::DECODE_PARMS, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()?;
            let dp_dict = if let Some(d) = dp.as_dict() {
                d
            } else {
                let ar = dp.as_array()?;
                let items = arena.array_slice(ar).to_vec();
                let mut found = None;
                for item in items {
                    if let Ok(rv) = self.doc.resolve(item, &mut arena, &mut cache, &dec)
                        && let Some(d) = rv.as_dict()
                        && arena.dict_get(d, Atom::JBIG2_GLOBALS).is_some()
                    {
                        found = Some(d);
                        break;
                    }
                }
                found?
            };
            let oid = arena
                .dict_get(dp_dict, Atom::JBIG2_GLOBALS)
                .and_then(RawVal::as_ref)
                .map(|r| r.obj_id());
            let gv = self
                .doc
                .dict_get_resolved(dp_dict, Atom::JBIG2_GLOBALS, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()?;
            let idx = gv.as_stream_idx()?;
            (arena.stream_meta(idx)?, oid)
        };
        self.decode_stream_obj(meta, oid).ok()
    }

    fn read_ccitt_params(&self, dict: DictRef, w: usize, h: usize) -> CcittParams {
        let dec = CodecStreamDecompressor;
        let mut params = CcittParams {
            columns: w.max(1),
            rows: h,
            ..Default::default()
        };
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let Ok(Some(dp)) =
            self.doc
                .dict_get_resolved(dict, Atom::DECODE_PARMS, &mut arena, &mut cache, &dec)
        else {
            return params;
        };
        let Some(d) = dp.as_dict().or_else(|| {
            let ar = dp.as_array()?;
            let items = arena.array_slice(ar).to_vec();
            let mut fallback_dict = None;
            for item in items {
                if let Ok(rv) = self.doc.resolve(item, &mut arena, &mut cache, &dec)
                    && let Some(dd) = rv.as_dict()
                {
                    if arena.dict_get(dd, Atom::K).is_some()
                        || arena.dict_get(dd, Atom::COLUMNS).is_some()
                        || arena.dict_get(dd, Atom::BLACK_IS_1).is_some()
                    {
                        return Some(dd);
                    }
                    if fallback_dict.is_none() {
                        fallback_dict = Some(dd);
                    }
                }
            }
            fallback_dict
        }) else {
            return params;
        };
        if let Ok(Some(v)) = self
            .doc
            .dict_get_resolved(d, Atom::K, &mut arena, &mut cache, &dec)
            && let Some(k) = v.as_i64()
        {
            params.k = k as i32;
        }
        if let Ok(Some(v)) =
            self.doc
                .dict_get_resolved(d, Atom::COLUMNS, &mut arena, &mut cache, &dec)
            && let Some(c) = v.as_i64()
            && c > 0
        {
            params.columns = c as usize;
        }
        if let Ok(Some(v)) = self
            .doc
            .dict_get_resolved(d, Atom::ROWS, &mut arena, &mut cache, &dec)
            && let Some(r) = v.as_i64()
            && r >= 0
        {
            params.rows = r as usize;
        }
        if let Ok(Some(v)) =
            self.doc
                .dict_get_resolved(d, Atom::BLACK_IS_1, &mut arena, &mut cache, &dec)
            && let Some(b) = v.as_bool()
        {
            params.black_is_1 = b;
        }
        if let Ok(Some(v)) =
            self.doc
                .dict_get_resolved(d, Atom::END_OF_BLOCK, &mut arena, &mut cache, &dec)
            && let Some(b) = v.as_bool()
        {
            params.end_of_block = b;
        }
        if let Ok(Some(v)) =
            self.doc
                .dict_get_resolved(d, Atom::ENCODED_BYTE_ALIGN, &mut arena, &mut cache, &dec)
            && let Some(b) = v.as_bool()
        {
            params.encoded_byte_align = b;
        }
        params
    }

    fn build_full_filter_specs(
        &self,
        dict: DictRef,
        filters: &[Atom],
        parms: &pedefeitor_parse::PredictorParams,
        w: usize,
        h: usize,
    ) -> Vec<FilterSpec> {
        let mut specs = build_filter_specs_simple(filters, parms);
        for s in &mut specs {
            if s.kind == FilterKind::CcittFax {
                s.ccitt = self.read_ccitt_params(dict, w, h);
            } else if s.kind == FilterKind::Jbig2 {
                s.jbig2_globals = self.read_jbig2_globals(dict);
            } else if s.kind == FilterKind::Dct {
                s.color_transform = self.read_dct_color_transform(dict);
            }
        }
        specs
    }

    /// Parse a single `/Function` or an array of 1-output `/Function` objects.
    fn parse_shading_functions(&self, val: RawVal, obj_id: Option<ObjId>) -> Vec<PdfFunction> {
        let dec = CodecStreamDecompressor;
        if let Some(ar) = val.as_array() {
            let items: Vec<RawVal> = self.arena.borrow().array_slice(ar).to_vec();
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let item_oid = item.as_ref().map(|r| r.obj_id());
                let resolved = {
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    self.doc.resolve(item, &mut arena, &mut cache, &dec).ok()
                };
                if let Some(rv) = resolved
                    && let Some(f) = self.parse_pdf_function(rv, item_oid)
                {
                    out.push(f);
                } else {
                    return Vec::new();
                }
            }
            out
        } else if let Some(f) = self.parse_pdf_function(val, obj_id) {
            vec![f]
        } else {
            Vec::new()
        }
    }

    /// Build a PDF `ShadingType 2` (Axial) or `ShadingType 3` (Radial) paint, selecting either the
    /// analytical GPU/CPU record when mathematically exact (single linear RGB/Gray exponential
    /// function with axis-aligned bounds) or exact `f64` per-pixel evaluation otherwise.
    fn build_axial_or_radial_shading(
        &self,
        sh_dict: DictRef,
        ctm: Affine2DF64,
        scissor: ScissorRect,
        allow_background: bool,
        page: &mut TransducedPage,
    ) -> Option<AxialRadialPaint> {
        let dec = CodecStreamDecompressor;
        let (sh_type, cs_val, func_val, func_oid, extend) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let st = self
                .doc
                .dict_get_resolved(sh_dict, Atom::SHADING_TYPE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)?;
            let cs_v = self
                .doc
                .dict_get_resolved(sh_dict, Atom::COLOR_SPACE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            let func_oid = arena
                .dict_get(sh_dict, Atom::FUNCTION)
                .and_then(RawVal::as_ref)
                .map(|r| r.obj_id());
            let func_v = self
                .doc
                .dict_get_resolved(sh_dict, Atom::FUNCTION, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            let ext = self
                .doc
                .dict_get_resolved(sh_dict, Atom::EXTEND, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_array)
                .map(|ar| {
                    let a = arena.array_slice(ar);
                    let e0 = a.first().and_then(|v| v.as_bool()).unwrap_or(false);
                    let e1 = a.get(1).and_then(|v| v.as_bool()).unwrap_or(false);
                    (u32::from(e0)) | (u32::from(e1) << 1)
                })
                .unwrap_or(0);
            (st, cs_v, func_v, func_oid, ext)
        };

        if sh_type != 2 && sh_type != 3 {
            return None;
        }

        let cs = cs_val
            .map(|v| self.parse_color_space_val(v, 0))
            .unwrap_or(ColorSpace::DeviceRGB);
        if is_none_color_space(&cs) {
            return None;
        }
        let coords = self.read_f64_vec(sh_dict, Atom::COORDS, 8);
        if (sh_type == 2 && coords.len() < 4) || (sh_type == 3 && coords.len() < 6) {
            return None;
        }
        let domain = {
            let d = self.read_f64_vec(sh_dict, Atom::DOMAIN, 4);
            if d.len() >= 2 {
                [d[0], d[1]]
            } else {
                [0.0, 1.0]
            }
        };
        let max_steps = self.doc.limits.max_ps_steps;
        let bg_f32: Option<[f32; 3]> = if allow_background {
            let b = self.read_f32_vec_capped(sh_dict, Atom::BACKGROUND, 64);
            if !b.is_empty() {
                Some(cs.to_srgb(&b, max_steps))
            } else {
                None
            }
        } else {
            None
        };
        let bg_rgba_f32 = bg_f32
            .map(|rgb| [rgb[0], rgb[1], rgb[2], 1.0])
            .unwrap_or([0.0; 4]);
        let bg_rgba_u8 = bg_f32.map(|rgb| srgb_f32_to_u8(rgb, 1.0));

        let funcs = func_val
            .map(|fv| self.parse_shading_functions(fv, func_oid))
            .unwrap_or_default();

        // ISO 32000-1 §8.7.4.5.3–4: Axial/Radial shadings require 1-input function(s) whose
        // combined output channels match `/ColorSpace`.
        if funcs.is_empty() || funcs.iter().any(|f| f.in_channels() != 1) {
            return None;
        }
        let total_out: usize = funcs.iter().map(PdfFunction::out_channels).sum();
        if total_out != cs.num_components() {
            return None;
        }

        let sh_bbox_v = self.read_f64_vec(sh_dict, Atom::BBOX, 4);
        let sh_bbox_f64 = if sh_bbox_v.len() >= 4 {
            let x0 = sh_bbox_v[0].min(sh_bbox_v[2]);
            let y0 = sh_bbox_v[1].min(sh_bbox_v[3]);
            let x1 = sh_bbox_v[0].max(sh_bbox_v[2]);
            let y1 = sh_bbox_v[1].max(sh_bbox_v[3]);
            Some([x0, y0, x1, y1])
        } else {
            None
        };
        let sh_bbox_f32 = sh_bbox_f64.map(|b| [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32]);

        let is_linear_simple_fn = funcs.len() == 1
            && matches!(funcs[0], PdfFunction::Exponential { n, .. } if (n - 1.0).abs() < 1e-6);
        let is_linear_srgb_cs = matches!(cs, ColorSpace::DeviceRGB | ColorSpace::DeviceGray);
        let coords_well_conditioned = coords.iter().all(|c| c.is_finite() && c.abs() < 1e5)
            && if sh_type == 2 {
                let dx = coords[2] - coords[0];
                let dy = coords[3] - coords[1];
                (dx * dx + dy * dy) > 1e-6
            } else {
                let dcx = coords[3] - coords[0];
                let dcy = coords[4] - coords[1];
                let dr = coords[5] - coords[2];
                let scale = dcx * dcx + dcy * dcy + dr * dr;
                let a = dcx * dcx + dcy * dcy - dr * dr;
                scale > 1e-6 && (a.abs() < 1e-9 || a.abs() > 1e-3 * scale)
            };
        let bbox_axis_compatible =
            sh_bbox_f64.is_none() || (ctm.is_axis_aligned() && bg_rgba_u8.is_none());

        if is_linear_simple_fn
            && is_linear_srgb_cs
            && coords_well_conditioned
            && bbox_axis_compatible
        {
            const LUT_N: u32 = 128;
            let stop_offset = page.shading_colors.len() as u32;
            for i in 0..LUT_N {
                let u = i as f32 / (LUT_N - 1) as f32;
                let t = (domain[0] + u as f64 * (domain[1] - domain[0])) as f32;
                let out = funcs[0].eval(&[t], max_steps);
                let rgb = cs.to_srgb(&out, max_steps);
                page.shading_colors.push(ShadingColorEntry {
                    rgba: [rgb[0], rgb[1], rgb[2], 1.0],
                });
            }
            let rec = if sh_type == 2 {
                PaintShadingRecord {
                    header: [paint_kind::AXIAL, stop_offset, LUT_N, extend],
                    params0: [
                        coords[0] as f32,
                        coords[1] as f32,
                        coords[2] as f32,
                        coords[3] as f32,
                    ],
                    params1: [domain[0] as f32, domain[1] as f32, 1.0, 0.0],
                    params2: bg_rgba_f32,
                }
            } else {
                PaintShadingRecord {
                    header: [paint_kind::RADIAL, stop_offset, LUT_N, extend],
                    params0: [
                        coords[0] as f32,
                        coords[1] as f32,
                        coords[2] as f32,
                        coords[3] as f32,
                    ],
                    params1: [
                        coords[4] as f32,
                        coords[5] as f32,
                        domain[0] as f32,
                        domain[1] as f32,
                    ],
                    params2: bg_rgba_f32,
                }
            };
            return Some(AxialRadialPaint::Analytical {
                paint_idx: page.push_paint(rec),
                sh_bbox: sh_bbox_f32,
            });
        }

        // Exact `f64` per-pixel evaluation into a tight-bbox premultiplied RGBA8 image.
        let ctm_inv = ctm.inverse()?;
        let mut dest_box = RectF32::new(
            scissor.x0 as f32,
            scissor.y0 as f32,
            scissor.x1 as f32,
            scissor.y1 as f32,
        );
        if bg_rgba_u8.is_none()
            && let Some(sb) = sh_bbox_f32
        {
            let r = RectF32::new(sb[0], sb[1], sb[2], sb[3]);
            dest_box = dest_box.intersect(ctm.transform_rect_f32(r));
        }
        let pw = page.page_width_px() as i32;
        let ph = page.page_height_px() as i32;
        let bx0 = (dest_box.x0.floor() as i32).clamp(0, pw);
        let by0 = (dest_box.y0.floor() as i32).clamp(0, ph);
        let bx1 = (dest_box.x1.ceil() as i32).clamp(bx0, pw);
        let by1 = (dest_box.y1.ceil() as i32).clamp(by0, ph);
        if bx1 <= bx0 || by1 <= by0 {
            return None;
        }
        let dev_w = (bx1 - bx0) as u32;
        let dev_h = (by1 - by0) as u32;
        let est_w = dev_w.min(4096);
        let est_h = dev_h.min(4096);
        let step_x = dev_w as f64 / est_w as f64;
        let step_y = dev_h as f64 / est_h as f64;
        let [ma, mb, mc, md, me, mf] = ctm_inv.0;
        let ext0 = (extend & 1) != 0;
        let ext1 = (extend & 2) != 0;
        let dom0 = domain[0];
        let dom_span = domain[1] - domain[0];
        let out_px = bg_rgba_u8.unwrap_or([0, 0, 0, 0]);

        let eval_t = |t: f64| -> [u8; 4] {
            let mut comps: SmallVec<[f32; 32]> = SmallVec::new();
            let tf = t as f32;
            for f in &funcs {
                comps.extend_from_slice(&f.eval(&[tf], max_steps));
            }
            let rgb = cs.to_srgb(&comps, max_steps);
            srgb_f32_to_u8(rgb, 1.0)
        };

        let mut slab =
            PageAlignedSlab::<u8>::for_overwrite((est_w as usize) * (est_h as usize) * 4);

        if sh_type == 2 {
            let (ax0, ay0, ax1, ay1) = (coords[0], coords[1], coords[2], coords[3]);
            let dx = ax1 - ax0;
            let dy = ay1 - ay0;
            let denom = dx * dx + dy * dy;
            if denom <= 1e-24 {
                bg_rgba_u8?;
                for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
                    *px = out_px;
                }
            } else {
                let inv_denom = 1.0 / denom;
                let s_dx = (ma * step_x * dx + mb * step_x * dy) * inv_denom;
                let s_dy = (mc * step_y * dx + md * step_y * dy) * inv_denom;
                let s_at_origin = ((me - ax0) * dx + (mf - ay0) * dy) * inv_denom;
                let px_base = bx0 as f64 + 0.5 * step_x;
                let py_base = by0 as f64 + 0.5 * step_y;
                let s_base = s_at_origin
                    + ((ma * px_base + mc * py_base) * dx + (mb * px_base + md * py_base) * dy)
                        * inv_denom;
                let eval_s = |s: f64| -> [u8; 4] {
                    if s < 0.0 {
                        if ext0 { eval_t(dom0) } else { out_px }
                    } else if s > 1.0 {
                        if ext1 {
                            eval_t(dom0 + dom_span)
                        } else {
                            out_px
                        }
                    } else {
                        eval_t(dom0 + s * dom_span)
                    }
                };

                if s_dx.abs() <= 1e-12 {
                    // Vertical gradient: exact O(H) evaluations, one per scanline.
                    let row_eval = |row: usize, dst_row: &mut [u8]| {
                        let py = py_base + row as f64 * step_y;
                        let col_px = eval_s(s_base + row as f64 * s_dy);
                        if let Some(sb) = sh_bbox_f64 {
                            let sx0 = ma * px_base + mc * py + me;
                            let sy0 = mb * px_base + md * py + mf;
                            let dsx = ma * step_x;
                            let dsy = mb * step_x;
                            for (col, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                                let sx = sx0 + col as f64 * dsx;
                                let sy = sy0 + col as f64 * dsy;
                                if sx >= sb[0] && sx <= sb[2] && sy >= sb[1] && sy <= sb[3] {
                                    *px = col_px;
                                } else {
                                    *px = out_px;
                                }
                            }
                        } else {
                            for px in dst_row.as_chunks_mut::<4>().0 {
                                *px = col_px;
                            }
                        }
                    };
                    for (row, dst_row) in slab
                        .as_mut_slice()
                        .chunks_exact_mut(est_w as usize * 4)
                        .enumerate()
                    {
                        row_eval(row, dst_row);
                    }
                } else if s_dy.abs() <= 1e-12 {
                    // Horizontal gradient: exact O(W) evaluations, one per column.
                    let mut col_lut = vec![[0u8; 4]; est_w as usize];
                    for (col, slot) in col_lut.iter_mut().enumerate() {
                        *slot = eval_s(s_base + col as f64 * s_dx);
                    }
                    if let Some(sb) = sh_bbox_f64 {
                        for (row, dst_row) in slab
                            .as_mut_slice()
                            .chunks_exact_mut(est_w as usize * 4)
                            .enumerate()
                        {
                            let py = py_base + row as f64 * step_y;
                            let sx0 = ma * px_base + mc * py + me;
                            let sy0 = mb * px_base + md * py + mf;
                            let dsx = ma * step_x;
                            let dsy = mb * step_x;
                            for (col, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                                let sx = sx0 + col as f64 * dsx;
                                let sy = sy0 + col as f64 * dsy;
                                if sx >= sb[0] && sx <= sb[2] && sy >= sb[1] && sy <= sb[3] {
                                    *px = col_lut[col];
                                } else {
                                    *px = out_px;
                                }
                            }
                        }
                    } else {
                        let first_row: Vec<u8> =
                            col_lut.iter().flat_map(|c| c.iter().copied()).collect();
                        for dst_row in slab.as_mut_slice().chunks_exact_mut(est_w as usize * 4) {
                            dst_row.copy_from_slice(&first_row);
                        }
                    }
                } else {
                    // General diagonal axial shading: direct exact evaluation (with viewport-tight
                    // high-resolution sampling only for massive > 2M-px heavy PostScript grids).
                    let has_heavy_ps = funcs
                        .iter()
                        .any(|f| matches!(f, PdfFunction::PostScript(p) if p.ops.len() > 64));
                    let use_vis_lut =
                        has_heavy_ps && (est_w as usize) * (est_h as usize) > 2_000_000;
                    let vis_lut: Option<(f64, f64, Vec<[u8; 4]>)> = if use_vis_lut {
                        let s00 = s_base;
                        let s10 = s_base + (est_w.saturating_sub(1) as f64) * s_dx;
                        let s01 = s_base + (est_h.saturating_sub(1) as f64) * s_dy;
                        let s11 = s10 + (est_h.saturating_sub(1) as f64) * s_dy;
                        let s_lo = s00.min(s10).min(s01).min(s11).clamp(0.0, 1.0);
                        let s_hi = s00.max(s10).max(s01).max(s11).clamp(0.0, 1.0);
                        if s_hi > s_lo + 1e-12 {
                            const VIS_N: usize = 16_384;
                            let mut lut = vec![[0u8; 4]; VIS_N];
                            let span = s_hi - s_lo;
                            for (i, slot) in lut.iter_mut().enumerate() {
                                let s = s_lo + (i as f64 / (VIS_N - 1) as f64) * span;
                                *slot = eval_t(dom0 + s * dom_span);
                            }
                            Some((s_lo, 1.0 / span, lut))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let eval_row = |row: usize, dst_row: &mut [u8]| {
                        let py = py_base + row as f64 * step_y;
                        let s_row = s_base + row as f64 * s_dy;
                        let sx0 = ma * px_base + mc * py + me;
                        let sy0 = mb * px_base + md * py + mf;
                        let dsx = ma * step_x;
                        let dsy = mb * step_x;
                        for (col, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                            if let Some(sb) = sh_bbox_f64 {
                                let sx = sx0 + col as f64 * dsx;
                                let sy = sy0 + col as f64 * dsy;
                                if sx < sb[0] || sx > sb[2] || sy < sb[1] || sy > sb[3] {
                                    *px = out_px;
                                    continue;
                                }
                            }
                            let s = s_row + col as f64 * s_dx;
                            if let Some((s_lo, inv_span, ref lut)) = vis_lut {
                                if s < 0.0 {
                                    *px = if ext0 { eval_t(dom0) } else { out_px };
                                } else if s > 1.0 {
                                    *px = if ext1 {
                                        eval_t(dom0 + dom_span)
                                    } else {
                                        out_px
                                    };
                                } else {
                                    let idx = (((s - s_lo) * inv_span).clamp(0.0, 1.0)
                                        * (lut.len() - 1) as f64
                                        + 0.5)
                                        as usize;
                                    *px = lut[idx.min(lut.len() - 1)];
                                }
                            } else {
                                *px = eval_s(s);
                            }
                        }
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    if (est_w as usize) * (est_h as usize) >= 4096 {
                        use rayon::prelude::*;
                        pedefeitor_core::EnginePools::global().install_primary(|| {
                            slab.as_mut_slice()
                                .par_chunks_exact_mut(est_w as usize * 4)
                                .enumerate()
                                .for_each(|(row, dst_row)| eval_row(row, dst_row));
                        });
                    } else {
                        for (row, dst_row) in slab
                            .as_mut_slice()
                            .chunks_exact_mut(est_w as usize * 4)
                            .enumerate()
                        {
                            eval_row(row, dst_row);
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    for (row, dst_row) in slab
                        .as_mut_slice()
                        .chunks_exact_mut(est_w as usize * 4)
                        .enumerate()
                    {
                        eval_row(row, dst_row);
                    }
                }
            }
        } else {
            // Type 3 Radial shading: exact `f64` quadratic root solver (ISO 32000-1 §8.7.4.5.4).
            let (cx0, cy0, r0) = (coords[0], coords[1], coords[2]);
            let (cx1, cy1, r1) = (coords[3], coords[4], coords[5]);
            let dcx = cx1 - cx0;
            let dcy = cy1 - cy0;
            let dr = r1 - r0;
            let a = dcx * dcx + dcy * dcy - dr * dr;
            let a_scale = (dcx * dcx + dcy * dcy + dr * dr).max(1.0);
            let a_eps = 1e-12 * a_scale;
            let b_eps = 1e-12 * a_scale.sqrt();
            let px_base = bx0 as f64 + 0.5 * step_x;
            let py_base = by0 as f64 + 0.5 * step_y;

            let eval_row = |row: usize, dst_row: &mut [u8]| {
                let py = py_base + row as f64 * step_y;
                let sx0 = ma * px_base + mc * py + me;
                let sy0 = mb * px_base + md * py + mf;
                let dsx = ma * step_x;
                let dsy = mb * step_x;
                for (col, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let sx = sx0 + col as f64 * dsx;
                    let sy = sy0 + col as f64 * dsy;
                    if let Some(sb) = sh_bbox_f64
                        && (sx < sb[0] || sx > sb[2] || sy < sb[1] || sy > sb[3])
                    {
                        *px = out_px;
                        continue;
                    }
                    let dpx = sx - cx0;
                    let dpy = sy - cy0;
                    let b = -2.0 * (dpx * dcx + dpy * dcy + r0 * dr);
                    let c = dpx * dpx + dpy * dpy - r0 * r0;
                    let s_opt = if a.abs() <= a_eps {
                        if b.abs() > b_eps {
                            let s = -c / b;
                            if r0 + s * dr >= -1e-9 && (s >= 0.0 || ext0) && (s <= 1.0 || ext1) {
                                Some(s)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        let disc = b * b - 4.0 * a * c;
                        if disc >= 0.0 {
                            let sq = disc.sqrt();
                            let s0 = (-b - sq) / (2.0 * a);
                            let s1 = (-b + sq) / (2.0 * a);
                            let (lo, hi) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
                            if r0 + hi * dr >= -1e-9 && (hi >= 0.0 || ext0) && (hi <= 1.0 || ext1) {
                                Some(hi)
                            } else if r0 + lo * dr >= -1e-9
                                && (lo >= 0.0 || ext0)
                                && (lo <= 1.0 || ext1)
                            {
                                Some(lo)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(s) = s_opt {
                        let sc = s.clamp(0.0, 1.0);
                        *px = eval_t(dom0 + sc * dom_span);
                    } else {
                        *px = out_px;
                    }
                }
            };

            #[cfg(not(target_arch = "wasm32"))]
            if (est_w as usize) * (est_h as usize) >= 4096 {
                use rayon::prelude::*;
                pedefeitor_core::EnginePools::global().install_primary(|| {
                    slab.as_mut_slice()
                        .par_chunks_exact_mut(est_w as usize * 4)
                        .enumerate()
                        .for_each(|(row, dst_row)| eval_row(row, dst_row));
                });
            } else {
                for (row, dst_row) in slab
                    .as_mut_slice()
                    .chunks_exact_mut(est_w as usize * 4)
                    .enumerate()
                {
                    eval_row(row, dst_row);
                }
            }
            #[cfg(target_arch = "wasm32")]
            for (row, dst_row) in slab
                .as_mut_slice()
                .chunks_exact_mut(est_w as usize * 4)
                .enumerate()
            {
                eval_row(row, dst_row);
            }
        }

        let img_idx = page.push_image(TransducedImage::rgba8(est_w, est_h, slab));
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, 0],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [est_w as f32, est_h as f32, 0.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
        });
        let fwd_unit_to_dev = Affine2D::new(
            dev_w as f32,
            0.0,
            0.0,
            -(dev_h as f32),
            bx0 as f32,
            (by0 + dev_h as i32) as f32,
        );
        let out_box = RectF32::new(
            bx0 as f32,
            by0 as f32,
            (bx0 + dev_w as i32) as f32,
            (by0 + dev_h as i32) as f32,
        );
        Some(AxialRadialPaint::ExactImage {
            paint_idx,
            fwd_img: fwd_unit_to_dev,
            dev_box: out_box,
        })
    }

    /// Render a PDF `ShadingType 1` (Function-Based 2D Shading) at exact device-pixel resolution
    /// using parallel 16-lane `i32x16`/`f64x8` SIMD PostScript evaluation (`ps_simd`)!
    fn build_function_shading_type1_paint(
        &self,
        sh_dict: DictRef,
        ctm: Affine2DF64,
        scissor: ScissorRect,
        allow_background: bool,
        page: &mut TransducedPage,
    ) -> Option<(u32, Affine2D, RectF32)> {
        let dec = CodecStreamDecompressor;
        let (cs_val, func_val, func_oid) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let cs_v = self
                .doc
                .dict_get_resolved(sh_dict, Atom::COLOR_SPACE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            let func_oid = arena
                .dict_get(sh_dict, Atom::FUNCTION)
                .and_then(RawVal::as_ref)
                .map(|r| r.obj_id());
            let func_v = self
                .doc
                .dict_get_resolved(sh_dict, Atom::FUNCTION, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            (cs_v, func_v, func_oid)
        };
        let cs = cs_val
            .map(|v| self.parse_color_space_val(v, 0))
            .unwrap_or(ColorSpace::DeviceRGB);
        if is_none_color_space(&cs) {
            return None;
        }
        let funcs = func_val
            .map(|fv| self.parse_shading_functions(fv, func_oid))
            .unwrap_or_default();
        if funcs.is_empty() || funcs.iter().any(|f| f.in_channels() != 2) {
            return None;
        }
        let dom = self.read_f64_vec(sh_dict, Atom::DOMAIN, 8);
        let xmin = dom.first().copied().unwrap_or(0.0);
        let xmax = dom.get(1).copied().unwrap_or(1.0);
        let ymin = dom.get(2).copied().unwrap_or(0.0);
        let ymax = dom.get(3).copied().unwrap_or(1.0);
        if (xmax - xmin).abs() < 1e-9 || (ymax - ymin).abs() < 1e-9 {
            return None;
        }
        let mat_v = self.read_f64_vec(sh_dict, Atom::MATRIX, 8);
        let mat = if mat_v.len() >= 6 {
            Affine2DF64::new(mat_v[0], mat_v[1], mat_v[2], mat_v[3], mat_v[4], mat_v[5])
        } else {
            Affine2DF64::IDENTITY
        };

        let max_steps = self.doc.limits.max_ps_steps;
        let background_rgba: Option<[u8; 4]> = if allow_background {
            let b = self.read_f32_vec_capped(sh_dict, Atom::BACKGROUND, 64);
            if !b.is_empty() {
                let rgb = cs.to_srgb(&b, max_steps);
                Some(srgb_f32_to_u8(rgb, 1.0))
            } else {
                None
            }
        } else {
            None
        };

        let sh_to_dev = ctm.pre_concat(mat);
        let ctm_inv = ctm.inverse()?;
        let mat_inv = mat.inverse()?;
        let sh_bbox_v = self.read_f32_vec_capped(sh_dict, Atom::BBOX, 8);
        let sh_bbox = if sh_bbox_v.len() >= 4 {
            Some(RectF32::new(sh_bbox_v[0], sh_bbox_v[1], sh_bbox_v[2], sh_bbox_v[3]).normalized())
        } else {
            None
        };

        let mut dest_box = RectF32::new(
            scissor.x0 as f32,
            scissor.y0 as f32,
            scissor.x1 as f32,
            scissor.y1 as f32,
        );
        if background_rgba.is_none() {
            if let Some(sb) = sh_bbox {
                dest_box = dest_box.intersect(ctm.transform_rect_f32(sb));
            }
            let dom_rect =
                RectF32::new(xmin as f32, ymin as f32, xmax as f32, ymax as f32).normalized();
            dest_box = dest_box.intersect(sh_to_dev.transform_rect_f32(dom_rect));
        }
        let pw = page.page_width_px() as i32;
        let ph = page.page_height_px() as i32;
        let bx0 = (dest_box.x0.floor() as i32).clamp(0, pw);
        let by0 = (dest_box.y0.floor() as i32).clamp(0, ph);
        let bx1 = (dest_box.x1.ceil() as i32).clamp(bx0, pw);
        let by1 = (dest_box.y1.ceil() as i32).clamp(by0, ph);
        if bx1 <= bx0 || by1 <= by0 {
            return None;
        }
        let dev_w = (bx1 - bx0) as u32;
        let dev_h = (by1 - by0) as u32;
        let est_w = dev_w.min(4096);
        let est_h = dev_h.min(4096);
        let step_x = dev_w as f64 / est_w as f64;
        let step_y = dev_h as f64 / est_h as f64;

        let [ma, mb, mc, md, me, mf] = ctm_inv.0;
        let [ia, ib, ic, id, _, _] = mat_inv.0;
        let [mat_e, mat_f] = [mat.0[4], mat.0[5]];
        let axis_ctm =
            ctm.0[1] == 0.0 && ctm.0[2] == 0.0 && ctm.0[0].abs() > 1e-12 && ctm.0[3].abs() > 1e-12;
        let axis_y_flip = axis_ctm && ctm.0[3] < 0.0 && (ctm.0[5] - ph as f64).abs() < 1e-9;
        let pw_f = pw as f64;
        let ph_f = ph as f64;
        let page_w_pt = if axis_ctm { pw_f / ctm.0[0] } else { 0.0 };
        let page_h_pt = if axis_ctm { ph_f / (-ctm.0[3]) } else { 0.0 };
        let all_ps = funcs
            .iter()
            .all(|f| matches!(f, PdfFunction::PostScript(_)));
        let total_out_ch: usize = funcs.iter().map(|f| f.out_channels().max(1)).sum();
        let fast_rgb = matches!(cs, ColorSpace::DeviceRGB);
        let fast_gray = matches!(cs, ColorSpace::DeviceGray);
        let fast_cmyk = matches!(cs, ColorSpace::DeviceCMYK);

        let mut slab =
            PageAlignedSlab::<u8>::for_overwrite((est_w as usize) * (est_h as usize) * 4);
        let eval_row = |row: usize, dst_row: &mut [u8]| {
            let py = by0 as f64 + (row as f64 + 0.5) * step_y;
            let mut col0 = 0usize;
            while col0 < est_w as usize {
                let lanes = (est_w as usize - col0).min(16);
                let mut ux_arr = [0.0f64; 16];
                let mut uy_arr = [0.0f64; 16];
                let mut valid_mask = 0u16;
                for lane in 0..lanes {
                    let px = bx0 as f64 + ((col0 + lane) as f64 + 0.5) * step_x;
                    let (sx, sy) = if axis_y_flip {
                        (
                            (px - ctm.0[4]) * page_w_pt / pw_f,
                            page_h_pt - py * page_h_pt / ph_f,
                        )
                    } else if axis_ctm {
                        ((px - ctm.0[4]) / ctm.0[0], (py - ctm.0[5]) / ctm.0[3])
                    } else {
                        (ma * px + mc * py + me, mb * px + md * py + mf)
                    };
                    if let Some(sb) = sh_bbox
                        && ((sx as f32) < sb.x0
                            || (sx as f32) > sb.x1
                            || (sy as f32) < sb.y0
                            || (sy as f32) > sb.y1)
                    {
                        let d = (col0 + lane) * 4;
                        if let Some(bg) = background_rgba {
                            dst_row[d..d + 4].copy_from_slice(&bg);
                        } else {
                            dst_row[d..d + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                        continue;
                    }
                    // Subtract `(mat_e, mat_f)` before multiplying by `mat_inv` linear part to
                    // eliminate catastrophic cancellation on sensitive Type 4 function domains.
                    let dsx = sx - mat_e;
                    let dsy = sy - mat_f;
                    let ux = ia * dsx + ic * dsy;
                    let uy = ib * dsx + id * dsy;
                    if ux < xmin || ux > xmax || uy < ymin || uy > ymax {
                        let d = (col0 + lane) * 4;
                        if let Some(bg) = background_rgba {
                            dst_row[d..d + 4].copy_from_slice(&bg);
                        } else {
                            dst_row[d..d + 4].copy_from_slice(&[0, 0, 0, 0]);
                        }
                        continue;
                    }
                    ux_arr[lane] = ux;
                    uy_arr[lane] = uy;
                    valid_mask |= 1u16 << lane;
                }
                if valid_mask != 0 {
                    if total_out_ch > 4 {
                        for lane in 0..lanes {
                            if ((valid_mask >> lane) & 1) == 0 {
                                continue;
                            }
                            let mut comps: SmallVec<[f32; 32]> = SmallVec::new();
                            for f in &funcs {
                                comps.extend_from_slice(
                                    &f.eval(&[ux_arr[lane] as f32, uy_arr[lane] as f32], max_steps),
                                );
                            }
                            let rgb = cs.to_srgb(&comps, max_steps);
                            let px_u8 = srgb_f32_to_u8(rgb, 1.0);
                            let d = (col0 + lane) * 4;
                            dst_row[d..d + 4].copy_from_slice(&px_u8);
                        }
                        col0 += 16;
                        continue;
                    }
                    let mut out_ch = [[0.0f32; 16]; 4];
                    if all_ps {
                        if funcs.len() == 1 {
                            if let PdfFunction::PostScript(ref prog) = funcs[0] {
                                crate::ps_simd::eval_ps_type4_2d_16(
                                    prog,
                                    &ux_arr,
                                    &uy_arr,
                                    valid_mask,
                                    max_steps,
                                    &mut out_ch,
                                );
                            }
                        } else {
                            let mut dst_c = 0usize;
                            for f in &funcs {
                                if let PdfFunction::PostScript(prog) = f {
                                    let mut tmp = [[0.0f32; 16]; 4];
                                    crate::ps_simd::eval_ps_type4_2d_16(
                                        prog, &ux_arr, &uy_arr, valid_mask, max_steps, &mut tmp,
                                    );
                                    let n_out = prog.range.len().max(1);
                                    for &val in tmp.iter().take(n_out) {
                                        if dst_c < 4 {
                                            out_ch[dst_c] = val;
                                            dst_c += 1;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for lane in 0..lanes {
                            if ((valid_mask >> lane) & 1) == 0 {
                                continue;
                            }
                            let mut dst_c = 0usize;
                            for f in &funcs {
                                let vals =
                                    f.eval(&[ux_arr[lane] as f32, uy_arr[lane] as f32], max_steps);
                                for &v in &vals {
                                    if dst_c < 4 {
                                        out_ch[dst_c][lane] = v;
                                        dst_c += 1;
                                    }
                                }
                            }
                        }
                    }
                    let nc = total_out_ch.min(4);
                    // Indexes 4 SoA channel arrays (`out_ch[0..4][lane]`), `valid_mask`, and `dst_row`.
                    #[allow(clippy::needless_range_loop)]
                    for lane in 0..lanes {
                        if ((valid_mask >> lane) & 1) == 0 {
                            continue;
                        }
                        let rgb = if fast_rgb {
                            [out_ch[0][lane], out_ch[1][lane], out_ch[2][lane]]
                        } else if fast_gray {
                            let g = out_ch[0][lane];
                            [g, g, g]
                        } else if fast_cmyk {
                            cmyk_to_srgb(
                                out_ch[0][lane],
                                out_ch[1][lane],
                                out_ch[2][lane],
                                out_ch[3][lane],
                            )
                        } else {
                            let arr = [
                                out_ch[0][lane],
                                out_ch[1][lane],
                                out_ch[2][lane],
                                out_ch[3][lane],
                            ];
                            cs.to_srgb(&arr[..nc], max_steps)
                        };
                        let px_u8 = srgb_f32_to_u8(rgb, 1.0);
                        let d = (col0 + lane) * 4;
                        dst_row[d..d + 4].copy_from_slice(&px_u8);
                    }
                }
                col0 += 16;
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        if (est_w as usize) * (est_h as usize) >= 4096 {
            use rayon::prelude::*;
            pedefeitor_core::EnginePools::global().install_primary(|| {
                slab.as_mut_slice()
                    .par_chunks_exact_mut(est_w as usize * 4)
                    .enumerate()
                    .for_each(|(row, dst_row)| eval_row(row, dst_row));
            });
        } else {
            for (row, dst_row) in slab
                .as_mut_slice()
                .chunks_exact_mut(est_w as usize * 4)
                .enumerate()
            {
                eval_row(row, dst_row);
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (row, dst_row) in slab
            .as_mut_slice()
            .chunks_exact_mut(est_w as usize * 4)
            .enumerate()
        {
            eval_row(row, dst_row);
        }

        let img_idx = page.push_image(TransducedImage::rgba8(est_w, est_h, slab));
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, 0],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [est_w as f32, est_h as f32, 0.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
        });
        let fwd_unit_to_dev = Affine2D::new(
            dev_w as f32,
            0.0,
            0.0,
            -(dev_h as f32),
            bx0 as f32,
            (by0 + dev_h as i32) as f32,
        );
        let dev_box = RectF32::new(bx0 as f32, by0 as f32, bx1 as f32, by1 as f32);
        Some((paint_idx, fwd_unit_to_dev, dev_box))
    }

    /// Render a PDF `ShadingType 4 / 5 / 6 / 7` Gouraud or Coons/Tensor-Product patch mesh into a
    /// tight-bbox `TransducedImage::Rgba8` + `PaintShadingRecord` (`paint_kind::IMAGE`), streaming
    /// large `FlateDecode` Type 5 lattices in O(1) RAM.
    #[allow(clippy::too_many_arguments)]
    fn build_mesh_shading_paint(
        &self,
        sh_meta: StreamMeta,
        sh_oid: Option<ObjId>,
        sh_type: i64,
        ctm: Affine2DF64,
        scissor: ScissorRect,
        allow_background: bool,
        page: &mut TransducedPage,
    ) -> Option<(u32, Affine2D, RectF32)> {
        let dec = CodecStreamDecompressor;
        let sh_dict = sh_meta.dict;
        let (cs_val, func_val, func_oid, bpc, bpcomp, bpflag, vpr) = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let cs_v = self
                .doc
                .dict_get_resolved(sh_dict, Atom::COLOR_SPACE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            let func_oid = arena
                .dict_get(sh_dict, Atom::FUNCTION)
                .and_then(RawVal::as_ref)
                .map(|r| r.obj_id());
            let func_v = self
                .doc
                .dict_get_resolved(sh_dict, Atom::FUNCTION, &mut arena, &mut cache, &dec)
                .ok()
                .flatten();
            let bpc = self
                .doc
                .dict_get_resolved(
                    sh_dict,
                    Atom::BITS_PER_COORDINATE,
                    &mut arena,
                    &mut cache,
                    &dec,
                )
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(16)
                .clamp(1, 32) as u32;
            let bpcomp = self
                .doc
                .dict_get_resolved(
                    sh_dict,
                    Atom::BITS_PER_COMPONENT,
                    &mut arena,
                    &mut cache,
                    &dec,
                )
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(8)
                .clamp(1, 16) as u32;
            let bpflag = self
                .doc
                .dict_get_resolved(sh_dict, Atom::BITS_PER_FLAG, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(8)
                .clamp(2, 8) as u32;
            let vpr = self
                .doc
                .dict_get_resolved(
                    sh_dict,
                    Atom::VERTICES_PER_ROW,
                    &mut arena,
                    &mut cache,
                    &dec,
                )
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0)
                .max(0) as usize;
            (cs_v, func_v, func_oid, bpc, bpcomp, bpflag, vpr)
        };
        let cs = cs_val
            .map(|v| self.parse_color_space_val(v, 0))
            .unwrap_or(ColorSpace::DeviceRGB);
        if is_none_color_space(&cs) {
            return None;
        }
        let funcs = func_val
            .map(|fv| self.parse_shading_functions(fv, func_oid))
            .unwrap_or_default();
        let decode = self.read_f32_vec_capped(sh_dict, Atom::DECODE, 128);
        let nc = if !funcs.is_empty() {
            1usize
        } else {
            cs.num_components().max(1)
        };
        let background_rgb = if allow_background {
            let b = self.read_f32_vec_capped(sh_dict, Atom::BACKGROUND, 64);
            if !b.is_empty() {
                let rgb = cs.to_srgb(&b, self.doc.limits.max_ps_steps);
                let [r, g, b8, _] = srgb_f32_to_u8(rgb, 1.0);
                Some([r, g, b8])
            } else {
                None
            }
        } else {
            None
        };

        let mut dest_box = RectF32::new(
            scissor.x0 as f32,
            scissor.y0 as f32,
            scissor.x1 as f32,
            scissor.y1 as f32,
        );
        let sh_bbox_v = self.read_f32_vec_capped(sh_dict, Atom::BBOX, 8);
        if sh_bbox_v.len() >= 4 {
            let sb =
                RectF32::new(sh_bbox_v[0], sh_bbox_v[1], sh_bbox_v[2], sh_bbox_v[3]).normalized();
            dest_box = dest_box.intersect(ctm.transform_rect_f32(sb));
        }
        if dest_box.is_empty() {
            return None;
        }

        let color_map = MeshColorMap::build(nc, &decode, &cs, &funcs, self.doc.limits.max_ps_steps);
        let direct_srgb = matches!(color_map, MeshColorMap::DirectSrgb);

        // O(1)-RAM streaming fast path for large `FlateDecode` or uncompressed Type 5 lattice meshes.
        let (slab, x0, y0, cw, ch) = if sh_type == 5 {
            let (filters, parms) = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                extract_filters_and_parms(self.doc, sh_dict, &mut arena, &mut cache, &dec)
                    .unwrap_or_default()
            };
            let can_stream_raw = filters.is_empty();
            let can_stream_flate = filters.len() == 1
                && matches!(filters[0], Atom::FLATE_DECODE | Atom::FL)
                && parms.predictor <= 1;
            if (can_stream_raw || can_stream_flate) && sh_meta.data_len >= 16_384 {
                let extra_owned;
                let raw_slice: &[u8] = if sh_meta.buf_id == 0 {
                    let s = sh_meta.data_offset as usize;
                    let e = s.checked_add(sh_meta.data_len as usize)?;
                    self.doc.data.get(s..e)?
                } else {
                    let arena = self.arena.borrow();
                    extra_owned = arena.resolve_stream(self.doc.data, sh_meta).ok()?.to_vec();
                    &extra_owned
                };
                let max_stream = (self.doc.limits.max_stream_bytes as u64).max(256 * 1024 * 1024);
                if can_stream_flate {
                    let mut dec_rd = flate2::read::ZlibDecoder::new(raw_slice);
                    stream_rasterize_gouraud_type5(
                        &mut dec_rd,
                        bpc,
                        bpcomp,
                        vpr,
                        &decode,
                        nc,
                        &cs,
                        &color_map,
                        ctm,
                        dest_box,
                        scissor,
                        background_rgb,
                        max_stream,
                    )?
                } else {
                    let mut rd = std::io::Cursor::new(raw_slice);
                    stream_rasterize_gouraud_type5(
                        &mut rd,
                        bpc,
                        bpcomp,
                        vpr,
                        &decode,
                        nc,
                        &cs,
                        &color_map,
                        ctm,
                        dest_box,
                        scissor,
                        background_rgb,
                        max_stream,
                    )?
                }
            } else {
                let raw = self.decode_stream_obj(sh_meta, sh_oid).ok()?;
                if nc > 4 {
                    rasterize_wide_gouraud_type5(
                        &raw,
                        bpc,
                        bpcomp,
                        vpr,
                        &decode,
                        nc,
                        &color_map,
                        ctm,
                        dest_box,
                        scissor,
                        background_rgb,
                    )?
                } else {
                    let tris = decode_gouraud_type5(
                        &raw,
                        bpc,
                        bpcomp,
                        vpr,
                        &decode,
                        nc,
                        &cs,
                        direct_srgb,
                        ctm.to_f32(),
                    );
                    if tris.is_empty() && background_rgb.is_none() {
                        return None;
                    }
                    rasterize_mesh_triangles(&tris, &color_map, dest_box, background_rgb)?
                }
            }
        } else if sh_type == 6 || sh_type == 7 {
            let raw = self.decode_stream_obj(sh_meta, sh_oid).ok()?;
            stream_rasterize_patch_mesh_type6_7(
                &raw,
                sh_type == 7,
                bpc,
                bpcomp,
                bpflag,
                &decode,
                nc,
                &cs,
                &color_map,
                ctm.to_f32(),
                dest_box,
                background_rgb,
            )?
        } else if sh_type == 4 {
            let raw = self.decode_stream_obj(sh_meta, sh_oid).ok()?;
            if nc > 4 {
                rasterize_wide_gouraud_type4(
                    &raw,
                    bpc,
                    bpcomp,
                    bpflag,
                    &decode,
                    nc,
                    &color_map,
                    ctm.to_f32(),
                    dest_box,
                    background_rgb,
                )?
            } else {
                let tris = decode_gouraud_type4(
                    &raw,
                    bpc,
                    bpcomp,
                    bpflag,
                    &decode,
                    nc,
                    &cs,
                    direct_srgb,
                    ctm.to_f32(),
                );
                if tris.is_empty() && background_rgb.is_none() {
                    return None;
                }
                rasterize_mesh_triangles(&tris, &color_map, dest_box, background_rgb)?
            }
        } else {
            return None;
        };

        let img_idx = page.push_image(TransducedImage::rgba8(cw, ch, slab));
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, 0],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [cw as f32, ch as f32, 0.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
        });
        let fwd_unit_to_dev = Affine2D::new(
            cw as f32,
            0.0,
            0.0,
            -(ch as f32),
            x0 as f32,
            (y0 + ch as i32) as f32,
        );
        let dev_box = RectF32::new(
            x0 as f32,
            y0 as f32,
            (x0 + cw as i32) as f32,
            (y0 + ch as i32) as f32,
        );
        Some((paint_idx, fwd_unit_to_dev, dev_box))
    }

    /// Pre-render an `/ExtGState /SMask` Form XObject (`/S /Alpha` or `/S /Luminosity` with `/BC`
    /// and `/TR`) into a cached tight-bbox `Arc<SoftMaskBuffer>`.
    #[allow(clippy::too_many_arguments)]
    fn compile_ext_gstate_smask(
        &self,
        g_oid: ObjId,
        is_lum: bool,
        bc_rgb: [f32; 3],
        tr_lut: Option<[u8; 256]>,
        gs: &GraphicsState,
        atlas: &BandCurveAtlas,
        page_w: u32,
        page_h: u32,
    ) -> Option<Arc<SoftMaskBuffer>> {
        if self.depth >= self.doc.limits.max_nesting_depth || self.active_forms.contains(&g_oid) {
            return None;
        }
        let bc_u8 = [
            (bc_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (bc_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (bc_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ];
        let tr_hash = tr_lut
            .as_ref()
            .map(|l| xxhash_rust::xxh3::xxh3_64(l))
            .unwrap_or(0);
        let ctm_q = [
            (gs.ctm.0[0] * 1024.0).round() as i64,
            (gs.ctm.0[1] * 1024.0).round() as i64,
            (gs.ctm.0[2] * 1024.0).round() as i64,
            (gs.ctm.0[3] * 1024.0).round() as i64,
            (gs.ctm.0[4] * 16.0).round() as i64,
            (gs.ctm.0[5] * 16.0).round() as i64,
        ];
        let key: SmaskCacheKey = (g_oid.0, is_lum, bc_u8, tr_hash, ctm_q);
        if let Some(cached) = self.smask_cache.borrow().get(&key).cloned() {
            return Some(cached);
        }

        let dec = CodecStreamDecompressor;
        let sm_bump = Bump::new();
        let mut sa = ParseArena::new(&sm_bump);
        let mut sc = ObjStmCache::new();
        let obj = self.doc.load_object(g_oid, &mut sa, &mut sc, &dec).ok()?;
        let idx = obj.as_stream_idx()?;
        let g_meta = sa.stream_meta(idx)?;

        let read_arr =
            |k: Atom, a: &mut ParseArena<'_>, c: &mut ObjStmCache| -> SmallVec<[f32; 6]> {
                let mut out = SmallVec::new();
                if let Ok(Some(v)) = self.doc.dict_get_resolved(g_meta.dict, k, a, c, &dec)
                    && let Some(ar) = v.as_array()
                {
                    let sl = a.array_slice(ar).to_vec();
                    for el in sl.into_iter().take(6) {
                        if let Ok(rv) = self.doc.resolve(el, a, c, &dec)
                            && let Some(fv) = rv.as_f32()
                        {
                            out.push(fv);
                        }
                    }
                }
                out
            };
        let bbox_v = read_arr(Atom::BBOX, &mut sa, &mut sc);
        let bbox = if bbox_v.len() >= 4 {
            RectF32::new(bbox_v[0], bbox_v[1], bbox_v[2], bbox_v[3]).normalized()
        } else {
            RectF32::new(0.0, 0.0, 1000.0, 1000.0)
        };
        let mat_v = read_arr(Atom::MATRIX, &mut sa, &mut sc);
        let form_mat = if mat_v.len() >= 6 {
            Affine2DF64::new(
                mat_v[0] as f64,
                mat_v[1] as f64,
                mat_v[2] as f64,
                mat_v[3] as f64,
                mat_v[4] as f64,
                mat_v[5] as f64,
            )
        } else {
            Affine2DF64::IDENTITY
        };
        let is_knockout = self
            .doc
            .dict_get_resolved(g_meta.dict, Atom::GROUP, &mut sa, &mut sc, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_dict)
            .and_then(|gd| {
                self.doc
                    .dict_get_resolved(gd, Atom::K, &mut sa, &mut sc, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_bool)
            })
            .unwrap_or(false);
        let g_res = self
            .doc
            .dict_get_resolved(g_meta.dict, Atom::RESOURCES, &mut sa, &mut sc, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_dict)
            .or_else(|| self.load_fallback_resources(&mut sa, &mut sc));

        let eff_ctm = gs.ctm.pre_concat(form_mat);
        let dev_bbox = eff_ctm.transform_rect_f32(bbox);
        let x0 = (dev_bbox.x0.floor() as i32).clamp(0, page_w as i32);
        let y0 = (dev_bbox.y0.floor() as i32).clamp(0, page_h as i32);
        let x1 = (dev_bbox.x1.ceil() as i32).clamp(x0, page_w as i32);
        let y1 = (dev_bbox.y1.ceil() as i32).clamp(y0, page_h as i32);
        let sm_w = (x1 - x0).max(0) as u32;
        let sm_h = (y1 - y0).max(0) as u32;

        let raw_outside = if is_lum {
            (0.30 * bc_u8[0] as f32 + 0.59 * bc_u8[1] as f32 + 0.11 * bc_u8[2] as f32)
                .round()
                .clamp(0.0, 255.0) as u8
        } else {
            0u8
        };
        let default_outside = tr_lut.map_or(raw_outside, |l| l[raw_outside as usize]);

        if sm_w == 0 || sm_h == 0 || (sm_w as u64).saturating_mul(sm_h as u64) > 32 * 1024 * 1024 {
            let buf = Arc::new(SoftMaskBuffer {
                x0,
                y0,
                width: 0,
                height: 0,
                alpha: Vec::new(),
                default_outside,
            });
            self.smask_cache.borrow_mut().insert(key, Arc::clone(&buf));
            return Some(buf);
        }

        let shift_ctm = Affine2DF64::translate(-(x0 as f64), -(y0 as f64)).pre_concat(eff_ctm);
        let mut sm_page = TransducedPage::new(sm_w, sm_h);
        sm_page.viewport.bg_rgba8 = if is_lum {
            u32::from_le_bytes([bc_u8[0], bc_u8[1], bc_u8[2], 255])
        } else {
            0x0000_0000
        };

        let mut sm_gs = GraphicsState::initial(shift_ctm, sm_w, sm_h);
        let mut pushed_ko: Option<([u16; 4], u32)> = None;
        if is_knockout {
            let r = RectF32::new(0.0, 0.0, sm_w as f32, sm_h as f32);
            pushed_ko = sm_page.emit_group_push_with_meta(
                r,
                sm_gs.scissor,
                1,
                0,
                true,
                true,
                false,
                None,
                false,
            );
            if pushed_ko.is_some() {
                sm_gs.group_slot = 1;
                sm_gs.in_knockout_group = true;
            }
        }
        // Clip non-axis-aligned soft mask form to its transformed `/BBox`!
        let mut pushed_clip = false;
        if !shift_ctm.is_axis_aligned() {
            let p0 = shift_ctm.transform_point(bbox.x0 as f64, bbox.y0 as f64);
            let p1 = shift_ctm.transform_point(bbox.x1 as f64, bbox.y0 as f64);
            let p2 = shift_ctm.transform_point(bbox.x1 as f64, bbox.y1 as f64);
            let p3 = shift_ctm.transform_point(bbox.x0 as f64, bbox.y1 as f64);
            let verbs = vec![0u8, 1, 1, 1, 4];
            let coords = vec![
                p0.0 as f32,
                p0.1 as f32,
                p1.0 as f32,
                p1.1 as f32,
                p2.0 as f32,
                p2.1 as f32,
                p3.0 as f32,
                p3.1 as f32,
            ];
            let bb = RectF32::new(0.0, 0.0, sm_w as f32, sm_h as f32);
            pushed_clip = sm_page.emit_clip_direct_path(verbs, coords, bb, sm_gs.scissor, false, 1);
        }

        let mut active_forms = self.active_forms.clone();
        active_forms.push(g_oid);
        let sm_ctx = PageTransducerCtx {
            doc: self.doc,
            arena: RefCell::new(sa),
            cache: RefCell::new(sc),
            resources: g_res,
            fallback_res_owner: Some((g_oid, false)),
            page_base_ctm: Cell::new(shift_ctm),
            depth: self.depth + 1,
            active_forms,
            active_type3: self.active_type3.clone(),
            pattern_for_avg: self.pattern_for_avg,
            pattern_screen_scale: self.pattern_screen_scale,
            exact_blend_dag: false,
            oc: Arc::clone(&self.oc),
            fonts: RefCell::new(self.fonts.borrow().clone()),
            font_name_map: RefCell::new(HashMap::new()),
            form_templates: RefCell::new(HashMap::new()),
            form_meta_cache: RefCell::new(HashMap::new()),
            image_cache: RefCell::new(HashMap::new()),
            doc_media_cache: self.doc_media_cache,
            cs_cache: RefCell::new(HashMap::new()),
            default_device_cs: RefCell::new(None),
            xobject_kind_cache: RefCell::new(HashMap::new()),
            smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
            tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
            form_calls: std::rc::Rc::clone(&self.form_calls),
            ops_executed: std::rc::Rc::clone(&self.ops_executed),
            inline_tiling_visits: std::rc::Rc::clone(&self.inline_tiling_visits),
        };
        let mut st = StreamTransduceState::new(sm_gs);
        let _ = stream_content_meta_into_page(
            self.doc,
            g_meta,
            Some(g_oid),
            &mut st,
            &sm_ctx,
            atlas,
            &mut sm_page,
        );
        st.finish(&mut sm_page);
        if pushed_clip {
            sm_page.emit_clip_pop(ScissorRect::full(sm_w, sm_h), 1);
        }
        if let Some((gb, gm_idx)) = pushed_ko {
            sm_page.emit_group_pop_with_meta(
                gb,
                1,
                0,
                PdfBlendMode::Normal,
                1.0,
                gm_idx,
                false,
                false,
            );
        }

        let npix = (sm_w as usize) * (sm_h as usize);
        let mut rgba = vec![0u8; npix * 4];
        atlas.with_snapshot(|snap| {
            render_transduced_page_cpu(&sm_page, snap, &mut rgba);
        });

        let mut alpha = vec![0u8; npix];
        for (dst, px) in alpha.iter_mut().zip(rgba.as_chunks::<4>().0) {
            let v = if is_lum {
                // ISO 32000-1 §11.6.5.2 luminosity: Y = 0.30*R + 0.59*G + 0.11*B
                (0.30 * px[0] as f32 + 0.59 * px[1] as f32 + 0.11 * px[2] as f32)
                    .round()
                    .clamp(0.0, 255.0) as u8
            } else {
                px[3]
            };
            *dst = tr_lut.map_or(v, |l| l[v as usize]);
        }

        let buf = Arc::new(SoftMaskBuffer {
            x0,
            y0,
            width: sm_w,
            height: sm_h,
            alpha,
            default_outside,
        });
        self.smask_cache.borrow_mut().insert(key, Arc::clone(&buf));
        Some(buf)
    }

    /// Compute the exact area-weighted straight RGBA8 average of a sub-pixel Type 1 Tiling Pattern
    /// cell (memoized bottom-up in `DocumentMediaCache::pattern_avg_colors` so deep recursive
    /// patterns collapse from O(k^d) to O(d)).
    fn compute_pattern_avg_color(
        &self,
        pat_id: ObjId,
        colored: bool,
        x_step: f64,
        y_step: f64,
        bbox: RectF32,
        base_rgb: [f32; 3],
    ) -> Option<[u8; 4]> {
        let rgb_sig: u64 = if colored {
            0
        } else {
            ((base_rgb[0].to_bits() as u64) << 32)
                ^ ((base_rgb[1].to_bits() as u64) << 16)
                ^ (base_rgb[2].to_bits() as u64)
                ^ 1
        };
        if let Some(dmc) = self.doc_media_cache
            && let Some(cached) = dmc.get_pattern_avg_color(pat_id.0, rgb_sig)
        {
            return Some(cached);
        }

        let overlap_x = (bbox.width() as f64 / x_step).clamp(1.0, 4.0);
        let overlap_y = (bbox.height() as f64 / y_step).clamp(1.0, 4.0);
        let sw = 128u32;
        let sh = 128u32;
        let px_per_x = sw as f64 / x_step;
        let px_per_y = sh as f64 / y_step;
        let cw = if (bbox.width() as f64 - x_step).abs() <= x_step * 1e-3 {
            sw
        } else {
            ((bbox.width() as f64).min(x_step * overlap_x) * px_per_x)
                .round()
                .clamp(1.0, 256.0) as u32
        };
        let ch = if (bbox.height() as f64 - y_step).abs() <= y_step * 1e-3 {
            sh
        } else {
            ((bbox.height() as f64).min(y_step * overlap_y) * px_per_y)
                .round()
                .clamp(1.0, 256.0) as u32
        };

        let cell_ctm = Affine2DF64::new(
            px_per_x,
            0.0,
            0.0,
            -px_per_y,
            -(bbox.x0 as f64) * px_per_x,
            ch as f64 + (bbox.y0 as f64) * px_per_y,
        );
        let mut cell_gs = GraphicsState::initial(cell_ctm, cw, ch);
        if !colored {
            cell_gs.fill_rgb = base_rgb;
            cell_gs.stroke_rgb = base_rgb;
            cell_gs.ignore_color_ops = true;
        }

        let dec = CodecStreamDecompressor;
        let pat_bump = Bump::new();
        let mut pat_arena = ParseArena::new(&pat_bump);
        let mut pat_cache = ObjStmCache::new();
        let obj = self
            .doc
            .load_object(pat_id, &mut pat_arena, &mut pat_cache, &dec)
            .ok()?;
        let idx = obj.as_stream_idx()?;
        let pat_meta = pat_arena.stream_meta(idx)?;
        let pat_res = self
            .doc
            .dict_get_resolved(
                pat_meta.dict,
                Atom::RESOURCES,
                &mut pat_arena,
                &mut pat_cache,
                &dec,
            )
            .ok()
            .flatten()
            .and_then(RawVal::as_dict)
            .or_else(|| self.load_fallback_resources(&mut pat_arena, &mut pat_cache));

        let mut active_forms = self.active_forms.clone();
        active_forms.push(pat_id);
        let pat_ctx = PageTransducerCtx {
            doc: self.doc,
            arena: RefCell::new(pat_arena),
            cache: RefCell::new(pat_cache),
            resources: pat_res,
            fallback_res_owner: Some((pat_id, false)),
            page_base_ctm: Cell::new(cell_ctm),
            depth: self.depth + 1,
            active_forms,
            active_type3: self.active_type3.clone(),
            pattern_for_avg: true,
            pattern_screen_scale: self.pattern_screen_scale,
            exact_blend_dag: false,
            oc: Arc::clone(&self.oc),
            fonts: RefCell::new(self.fonts.borrow().clone()),
            font_name_map: RefCell::new(HashMap::new()),
            form_templates: RefCell::new(HashMap::new()),
            form_meta_cache: RefCell::new(HashMap::new()),
            image_cache: RefCell::new(HashMap::new()),
            doc_media_cache: self.doc_media_cache,
            cs_cache: RefCell::new(HashMap::new()),
            default_device_cs: RefCell::new(None),
            xobject_kind_cache: RefCell::new(HashMap::new()),
            smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
            tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
            form_calls: std::rc::Rc::clone(&self.form_calls),
            ops_executed: std::rc::Rc::clone(&self.ops_executed),
            inline_tiling_visits: std::rc::Rc::clone(&self.inline_tiling_visits),
        };

        let mut cell_page = TransducedPage::new(cw, ch);
        cell_page.viewport.bg_rgba8 = 0x0000_0000;
        let atlas = BandCurveAtlas::global();
        let mut st = StreamTransduceState::new(cell_gs);
        let _ = stream_content_meta_into_page(
            self.doc,
            pat_meta,
            Some(pat_id),
            &mut st,
            &pat_ctx,
            atlas,
            &mut cell_page,
        );
        st.finish(&mut cell_page);

        let mut cell_rgba = vec![0u8; (cw as usize) * (ch as usize) * 4];
        atlas.with_snapshot(|snap| {
            render_transduced_page_cpu(&cell_page, snap, &mut cell_rgba);
        });

        // Fold modulo `(sw, sh)` in premultiplied RGBA8 when `cw != sw || ch != sh`.
        let folded = if cw == sw && ch == sh {
            cell_rgba
        } else {
            let sw_u = sw as usize;
            let sh_u = sh as usize;
            let cw_u = cw as usize;
            let ch_u = ch as usize;
            let mut out = vec![0u8; sw_u * sh_u * 4];
            let max_bx = cw_u.div_ceil(sw_u);
            let max_by = ch_u.div_ceil(sh_u);
            for by in (0..max_by).rev() {
                for bx in (0..max_bx).rev() {
                    let x0 = bx * sw_u;
                    let x1 = (x0 + sw_u).min(cw_u);
                    let uy0 = by * sh_u;
                    let uy1 = (uy0 + sh_u).min(ch_u);
                    for uy in uy0..uy1 {
                        let sy = ch_u - 1 - uy;
                        let dy = sh_u - 1 - (uy - uy0);
                        for x in x0..x1 {
                            let si = (sy * cw_u + x) * 4;
                            let sa = cell_rgba[si + 3];
                            if sa == 0 {
                                continue;
                            }
                            let di = (dy * sw_u + (x - x0)) * 4;
                            let da = out[di + 3];
                            if da == 0 || sa == 255 {
                                out[di..di + 4].copy_from_slice(&cell_rgba[si..si + 4]);
                            } else {
                                let inv_a = 255 - sa as u32;
                                for k in 0..4 {
                                    out[di + k] = (cell_rgba[si + k] as u32
                                        + ((out[di + k] as u32 * inv_a + 127) / 255))
                                        .min(255)
                                        as u8;
                                }
                            }
                        }
                    }
                }
            }
            out
        };

        let npix = (sw as usize) * (sh as usize);
        let (mut sr, mut sg, mut sb, mut sa) = (0u64, 0u64, 0u64, 0u64);
        for px in folded.as_chunks::<4>().0 {
            sr += px[0] as u64;
            sg += px[1] as u64;
            sb += px[2] as u64;
            sa += px[3] as u64;
        }
        let avg = if sa == 0 {
            [0, 0, 0, 0]
        } else {
            let a8 = ((sa + (npix as u64 / 2)) / npix as u64).min(255) as u8;
            let r8 = ((sr * 255 + sa / 2) / sa).min(255) as u8;
            let g8 = ((sg * 255 + sa / 2) / sa).min(255) as u8;
            let b8 = ((sb * 255 + sa / 2) / sa).min(255) as u8;
            [r8, g8, b8, a8]
        };
        if let Some(dmc) = self.doc_media_cache {
            dmc.insert_pattern_avg_color(pat_id.0, rgb_sig, avg);
        }
        Some(avg)
    }

    /// Compile a `PatternType 1` Tiling Pattern into a periodic fundamental `[0, x_step) × [0, y_step)`
    /// `TilingPatternData` (handling arbitrary cell counts, off-origin `/BBox`, overlapping cells,
    /// micro-cell supersampling, translucent cells, nested patterns, and uncolored `PaintType 2`).
    fn compile_tiling_pattern_data(
        &self,
        pat_obj_id: u32,
        base_ctm: Affine2DF64,
        gs: &GraphicsState,
        atlas: &BandCurveAtlas,
    ) -> Option<TilingPatternData> {
        if self.depth >= self.doc.limits.max_nesting_depth {
            return None;
        }
        let pid = ObjId(pat_obj_id);
        if self.active_forms.contains(&pid) {
            return None;
        }
        let base_rgb_u8 = [
            (gs.fill_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (gs.fill_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (gs.fill_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ];
        let ctm_q = [
            (base_ctm.0[0] * 1024.0).round() as i64,
            (base_ctm.0[1] * 1024.0).round() as i64,
            (base_ctm.0[2] * 1024.0).round() as i64,
            (base_ctm.0[3] * 1024.0).round() as i64,
            0,
            0,
        ];
        let scale_q = (self.pattern_screen_scale * 1024.0)
            .round()
            .clamp(0.0, u32::MAX as f64) as u32;
        let apply_base_translation = |mut data: TilingPatternData| -> TilingPatternData {
            let tx = base_ctm.0[4];
            let ty = base_ctm.0[5];
            let d = &mut data.dev_to_pat;
            d[4] -= d[0] * tx + d[2] * ty;
            d[5] -= d[1] * tx + d[3] * ty;
            data
        };
        let cache_key: TilingCacheKey = (pat_obj_id, base_rgb_u8, ctm_q, scale_q);
        if let Some(cached) = self.tiling_cache.borrow().get(&cache_key).cloned() {
            return Some(apply_base_translation(cached));
        }
        if let Some(dmc) = self.doc_media_cache
            && let Some(cached) = dmc.get_tiling_pattern(&cache_key)
        {
            self.tiling_cache
                .borrow_mut()
                .insert(cache_key, cached.clone());
            return Some(apply_base_translation(cached));
        }

        let dec = CodecStreamDecompressor;
        let child_bump = Bump::new();
        let mut ca = ParseArena::new(&child_bump);
        let mut cc = ObjStmCache::new();
        let obj = self.doc.load_object(pid, &mut ca, &mut cc, &dec).ok()?;
        let idx = obj.as_stream_idx()?;
        let pat_meta = ca.stream_meta(idx)?;

        let read_f64_arr = |k: Atom, a: &mut ParseArena<'_>, c: &mut ObjStmCache| -> Vec<f64> {
            self.doc
                .dict_get_resolved(pat_meta.dict, k, a, c, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_array)
                .map(|ar| {
                    let sl = a.array_slice(ar).to_vec();
                    sl.into_iter()
                        .filter_map(|v| {
                            self.doc
                                .resolve(v, a, c, &dec)
                                .ok()
                                .and_then(RawVal::as_f64)
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

        let bbox_v = read_f64_arr(Atom::BBOX, &mut ca, &mut cc);
        let bbox = if bbox_v.len() >= 4 {
            RectF32::new(
                bbox_v[0] as f32,
                bbox_v[1] as f32,
                bbox_v[2] as f32,
                bbox_v[3] as f32,
            )
            .normalized()
        } else {
            RectF32::new(0.0, 0.0, 100.0, 100.0)
        };
        let mat_v = read_f64_arr(Atom::MATRIX, &mut ca, &mut cc);
        let pat_mat = if mat_v.len() >= 6 {
            Affine2DF64::new(mat_v[0], mat_v[1], mat_v[2], mat_v[3], mat_v[4], mat_v[5])
        } else {
            Affine2DF64::IDENTITY
        };
        let x_step = self
            .doc
            .dict_get_resolved(pat_meta.dict, Atom::X_STEP, &mut ca, &mut cc, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_f64)
            .map(f64::abs)
            .filter(|&v| v.is_finite() && v > 1e-6)
            .unwrap_or_else(|| (bbox.width() as f64).max(1.0));
        let y_step = self
            .doc
            .dict_get_resolved(pat_meta.dict, Atom::Y_STEP, &mut ca, &mut cc, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_f64)
            .map(f64::abs)
            .filter(|&v| v.is_finite() && v > 1e-6)
            .unwrap_or_else(|| (bbox.height() as f64).max(1.0));
        let paint_type = self
            .doc
            .dict_get_resolved(pat_meta.dict, Atom::PAINT_TYPE, &mut ca, &mut cc, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_i64)
            .unwrap_or(1);
        let pat_res = self
            .doc
            .dict_get_resolved(pat_meta.dict, Atom::RESOURCES, &mut ca, &mut cc, &dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_dict)
            .or_else(|| self.load_fallback_resources(&mut ca, &mut cc));

        // ISO 32000-1 §8.7.3.1: Pattern space is relative to the enclosing content stream's initial CTM!
        // Compute with zero base translation so cached tiles are translation-invariant; `apply_base_translation`
        // shifts `dev_to_pat` to the exact `(base_ctm.0[4], base_ctm.0[5])` on every return.
        let pat_to_dev_lin = Affine2DF64::new(
            base_ctm.0[0],
            base_ctm.0[1],
            base_ctm.0[2],
            base_ctm.0[3],
            0.0,
            0.0,
        )
        .pre_concat(pat_mat);
        let dev_to_pat = pat_to_dev_lin.inverse()?;
        let scale_x = pat_to_dev_lin.0[0].hypot(pat_to_dev_lin.0[1]).max(1e-6);
        let scale_y = pat_to_dev_lin.0[2].hypot(pat_to_dev_lin.0[3]).max(1e-6);
        let cell_px_x = (x_step * scale_x) as f32;
        let cell_px_y = (y_step * scale_y) as f32;
        let max_cell_px = cell_px_x.max(cell_px_y);
        let screen_cell_px = max_cell_px as f64 * self.pattern_screen_scale;

        // Regime 1 fast path: cells below the Nyquist limit (< 0.5 true screen px) collapse
        // directly to their exact memoized area average, avoiding exponential recursion.
        if !self.pattern_for_avg
            && screen_cell_px < 0.5
            && let Some(avg_u8) = self.compute_pattern_avg_color(
                pid,
                paint_type == 1,
                x_step,
                y_step,
                bbox,
                gs.fill_rgb,
            )
        {
            const INV255: f32 = 1.0 / 255.0;
            let a = avg_u8[3] as f32 * INV255;
            let avg_rgba = [
                avg_u8[0] as f32 * INV255 * a,
                avg_u8[1] as f32 * INV255 * a,
                avg_u8[2] as f32 * INV255 * a,
                a,
            ];
            let data = TilingPatternData {
                tile_w: 1,
                tile_h: 1,
                tile_rgba: Arc::new(vec![
                    (avg_rgba[0] * 255.0 + 0.5) as u8,
                    (avg_rgba[1] * 255.0 + 0.5) as u8,
                    (avg_rgba[2] * 255.0 + 0.5) as u8,
                    avg_u8[3],
                ]),
                avg_rgba,
                dev_to_pat: dev_to_pat.0,
                x_step,
                y_step,
                cell_px_x,
                cell_px_y,
            };
            self.tiling_cache
                .borrow_mut()
                .insert(cache_key, data.clone());
            if let Some(dmc) = self.doc_media_cache {
                dmc.insert_tiling_pattern(cache_key, data.clone());
            }
            return Some(apply_base_translation(data));
        }

        // Choose supersampling factor and tile budget:
        // - Recursive nested tiling patterns (whose `/Resources /Pattern` references a child
        //   `/PatternType 1` tiling pattern) use smooth supersampling up to `1600×1600` for
        //   accurate subpixel integration.
        // - Standard non-recursive tiling patterns (including those referencing `/PatternType 2`
        //   shading patterns) use 1×–2× tiles to avoid redundant high-tap resampling.
        let has_nested_tiling_patterns = pat_res.is_some_and(|rd| {
            let Ok(Some(pv)) =
                self.doc
                    .dict_get_resolved(rd, Atom::PATTERN, &mut ca, &mut cc, &dec)
            else {
                return false;
            };
            let Some(pd) = pv.as_dict() else {
                return false;
            };
            let entries = ca.dict_slice(pd).to_vec();
            for e in entries.into_iter().take(16) {
                if let Ok(rv) = self.doc.resolve(e.val, &mut ca, &mut cc, &dec)
                    && let Some(si) = rv.as_stream_idx()
                    && let Some(sm) = ca.stream_meta(si)
                    && self
                        .doc
                        .dict_get_resolved(sm.dict, Atom::PATTERN_TYPE, &mut ca, &mut cc, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_i64)
                        == Some(1)
                {
                    return true;
                }
            }
            false
        });
        let is_recursive_pat = has_nested_tiling_patterns || self.pattern_screen_scale < 0.999;
        let max_tile_dim: f64 = if is_recursive_pat {
            (screen_cell_px * 16.0).clamp(256.0, 1600.0)
        } else {
            (max_cell_px as f64).ceil().clamp(512.0, 2048.0)
        };
        let ss = if is_recursive_pat {
            if screen_cell_px > 256.0 {
                1.0
            } else {
                let target_dim = (screen_cell_px * 16.0).clamp(64.0, 1600.0);
                (target_dim / (max_cell_px as f64).max(0.5)).clamp(1.0, 64.0)
            }
        } else if (max_cell_px as f64) < 16.0 {
            (16.0 / (max_cell_px as f64).max(0.5)).clamp(1.0, 16.0)
        } else {
            1.0
        };
        let bw = bbox.width() as f64;
        let bh = bbox.height() as f64;
        let use_folded_bbox = bw > x_step * 4.0 || bh > y_step * 4.0;
        let single_exact_cell = !use_folded_bbox
            && (bw - x_step).abs() <= x_step * 1e-4
            && (bh - y_step).abs() <= y_step * 1e-4;
        let mut tile_w = ((x_step * scale_x * ss) - 1e-5)
            .ceil()
            .clamp(1.0, max_tile_dim) as u32;
        let mut tile_h = ((y_step * scale_y * ss) - 1e-5)
            .ceil()
            .clamp(1.0, max_tile_dim) as u32;
        if single_exact_cell {
            if tile_w >= 16 && (tile_w & 1) != 0 {
                tile_w = (tile_w + 1).min(max_tile_dim as u32);
            }
            if tile_h >= 16 && (tile_h & 1) != 0 {
                tile_h = (tile_h + 1).min(max_tile_dim as u32);
            }
        }
        if use_folded_bbox {
            // Keep full cell bbox <= 2048 px while keeping integer tile_w/tile_h aligned to step!
            let max_px_x = if bw * (tile_w as f64 / x_step) > 2048.0 {
                2048.0 / bw.max(1e-6)
            } else {
                tile_w as f64 / x_step
            };
            let max_px_y = if bh * (tile_h as f64 / y_step) > 2048.0 {
                2048.0 / bh.max(1e-6)
            } else {
                tile_h as f64 / y_step
            };
            tile_w = (x_step * max_px_x).round().clamp(1.0, 512.0) as u32;
            tile_h = (y_step * max_px_y).round().clamp(1.0, 512.0) as u32;
        }
        let px_per_x = tile_w as f64 / x_step;
        let px_per_y = tile_h as f64 / y_step;
        let cell_base_ctm = Affine2DF64::new(px_per_x, 0.0, 0.0, -px_per_y, 0.0, tile_h as f64);
        let child_screen_scale = self.pattern_screen_scale
            * ((max_cell_px as f64) / (tile_w.max(tile_h) as f64).max(1.0));

        let mut active_forms = self.active_forms.clone();
        active_forms.push(pid);
        let child_ctx = PageTransducerCtx {
            doc: self.doc,
            arena: RefCell::new(ca),
            cache: RefCell::new(cc),
            resources: pat_res,
            fallback_res_owner: Some((pid, false)),
            page_base_ctm: Cell::new(cell_base_ctm),
            depth: self.depth + 1,
            active_forms,
            active_type3: self.active_type3.clone(),
            pattern_for_avg: self.pattern_for_avg,
            pattern_screen_scale: child_screen_scale,
            exact_blend_dag: false,
            oc: Arc::clone(&self.oc),
            fonts: RefCell::new(self.fonts.borrow().clone()),
            font_name_map: RefCell::new(HashMap::new()),
            form_templates: RefCell::new(HashMap::new()),
            form_meta_cache: RefCell::new(HashMap::new()),
            image_cache: RefCell::new(HashMap::new()),
            doc_media_cache: self.doc_media_cache,
            cs_cache: RefCell::new(HashMap::new()),
            default_device_cs: RefCell::new(None),
            xobject_kind_cache: RefCell::new(HashMap::new()),
            smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
            tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
            form_calls: std::rc::Rc::clone(&self.form_calls),
            ops_executed: std::rc::Rc::clone(&self.ops_executed),
            inline_tiling_visits: std::rc::Rc::clone(&self.inline_tiling_visits),
        };

        let npix = (tile_w as usize) * (tile_h as usize);
        let mut tile_rgba = vec![0u8; npix * 4];
        let mut final_dev_to_pat = dev_to_pat.0;

        if single_exact_cell {
            // Seamless single-cell rendering when `/BBox` equals `(x_step, y_step)`:
            // eliminates fractional `(kx, ky)` boundary `SrcOver` cracks and cuts work 4×.
            let single_ctm = Affine2DF64::new(
                px_per_x,
                0.0,
                0.0,
                -px_per_y,
                -(bbox.x0 as f64) * px_per_x,
                tile_h as f64 + (bbox.y0 as f64) * px_per_y,
            );
            let mut tile_page = TransducedPage::new(tile_w, tile_h);
            tile_page.viewport.bg_rgba8 = 0x0000_0000;
            child_ctx.page_base_ctm.set(single_ctm);
            let mut cell_gs = GraphicsState::initial(single_ctm, tile_w, tile_h);
            if paint_type == 2 {
                cell_gs.fill_rgb = gs.fill_rgb;
                cell_gs.stroke_rgb = gs.fill_rgb;
                cell_gs.ignore_color_ops = true;
            }
            let mut st = StreamTransduceState::new(cell_gs);
            let _ = stream_content_meta_into_page(
                self.doc,
                pat_meta,
                Some(pid),
                &mut st,
                &child_ctx,
                atlas,
                &mut tile_page,
            );
            st.finish(&mut tile_page);

            atlas.with_snapshot(|snap| {
                render_transduced_page_cpu(&tile_page, snap, &mut tile_rgba);
            });
            final_dev_to_pat[4] -= bbox.x0 as f64;
            final_dev_to_pat[5] -= bbox.y0 as f64;
        } else if use_folded_bbox {
            // Single-transduction periodic cell-folding for large/off-origin `/BBox` patterns.
            let cw = (bw * px_per_x).ceil().clamp(1.0, 2048.0) as u32;
            let ch = (bh * px_per_y).ceil().clamp(1.0, 2048.0) as u32;
            let full_cell_ctm = Affine2DF64::new(
                px_per_x,
                0.0,
                0.0,
                -px_per_y,
                -(bbox.x0 as f64) * px_per_x,
                ch as f64 + (bbox.y0 as f64) * px_per_y,
            );
            let mut cell_page = TransducedPage::new(cw, ch);
            cell_page.viewport.bg_rgba8 = 0x0000_0000;
            child_ctx.page_base_ctm.set(full_cell_ctm);
            let mut cell_gs = GraphicsState::initial(full_cell_ctm, cw, ch);
            if paint_type == 2 {
                cell_gs.fill_rgb = gs.fill_rgb;
                cell_gs.stroke_rgb = gs.fill_rgb;
                cell_gs.ignore_color_ops = true;
            }
            let mut st = StreamTransduceState::new(cell_gs);
            let _ = stream_content_meta_into_page(
                self.doc,
                pat_meta,
                Some(pid),
                &mut st,
                &child_ctx,
                atlas,
                &mut cell_page,
            );
            st.finish(&mut cell_page);

            let mut cell_rgba = vec![0u8; (cw as usize) * (ch as usize) * 4];
            atlas.with_snapshot(|snap| {
                render_transduced_page_cpu(&cell_page, snap, &mut cell_rgba);
            });

            let tw_i = tile_w as isize;
            let th_i = tile_h as isize;
            let cw_u = cw as usize;
            let ch_u = ch as usize;
            for cy in 0..ch_u {
                let py_pat = bbox.y0 as f64 + (ch as f64 - (cy as f64 + 0.5)) / px_per_y;
                let ty = (((y_step - py_pat.rem_euclid(y_step)) * px_per_y).floor() as isize)
                    .rem_euclid(th_i) as usize;
                let src_row = cy * cw_u;
                let dst_row = ty * (tile_w as usize);
                for cx in 0..cw_u {
                    let si = (src_row + cx) * 4;
                    let sa = cell_rgba[si + 3];
                    if sa == 0 {
                        continue;
                    }
                    let px_pat = bbox.x0 as f64 + (cx as f64 + 0.5) / px_per_x;
                    let tx = ((px_pat.rem_euclid(x_step) * px_per_x).floor() as isize)
                        .rem_euclid(tw_i) as usize;
                    let di = (dst_row + tx) * 4;
                    if sa == 255 || tile_rgba[di + 3] == 0 {
                        tile_rgba[di] = cell_rgba[si];
                        tile_rgba[di + 1] = cell_rgba[si + 1];
                        tile_rgba[di + 2] = cell_rgba[si + 2];
                        tile_rgba[di + 3] = sa;
                    } else {
                        let inv_a = 255u16 - sa as u16;
                        tile_rgba[di] = (cell_rgba[si] as u16
                            + (tile_rgba[di] as u16 * inv_a + 127) / 255)
                            .min(255) as u8;
                        tile_rgba[di + 1] = (cell_rgba[si + 1] as u16
                            + (tile_rgba[di + 1] as u16 * inv_a + 127) / 255)
                            .min(255) as u8;
                        tile_rgba[di + 2] = (cell_rgba[si + 2] as u16
                            + (tile_rgba[di + 2] as u16 * inv_a + 127) / 255)
                            .min(255) as u8;
                        tile_rgba[di + 3] = (sa as u16
                            + (tile_rgba[di + 3] as u16 * inv_a + 127) / 255)
                            .min(255) as u8;
                    }
                }
            }
        } else {
            let mut tile_page = TransducedPage::new(tile_w, tile_h);
            tile_page.viewport.bg_rgba8 = 0x0000_0000;

            // Collect all shifted cell copies `(kx, ky)` whose `/BBox` overlaps `[0, x_step) × [0, y_step)`.
            let kx_min = ((-bbox.x1 as f64) / x_step).floor() as i64;
            let kx_max = ((x_step - bbox.x0 as f64) / x_step).ceil() as i64;
            let ky_min = ((-bbox.y1 as f64) / y_step).floor() as i64;
            let ky_max = ((y_step - bbox.y0 as f64) / y_step).ceil() as i64;

            let mut emitted_copies = 0usize;
            'outer: for ky in ky_min..=ky_max {
                let oy = ky as f64 * y_step;
                if (bbox.y1 as f64 + oy) <= 1e-6 || (bbox.y0 as f64 + oy) >= y_step - 1e-6 {
                    continue;
                }
                for kx in kx_min..=kx_max {
                    let ox = kx as f64 * x_step;
                    if (bbox.x1 as f64 + ox) <= 1e-6 || (bbox.x0 as f64 + ox) >= x_step - 1e-6 {
                        continue;
                    }
                    emitted_copies += 1;
                    if emitted_copies > 64 {
                        break 'outer;
                    }
                    let shift_ctm = cell_base_ctm.pre_concat(Affine2DF64::translate(ox, oy));
                    let shifted_bbox = shift_ctm.transform_rect_f32(bbox);
                    let b = shifted_bbox.to_device_bbox(tile_w, tile_h);
                    let cell_scissor = ScissorRect {
                        x0: b[0],
                        y0: b[1],
                        x1: b[2],
                        y1: b[3],
                    };
                    if cell_scissor.is_empty() {
                        continue;
                    }
                    let mut cell_gs = GraphicsState::initial(shift_ctm, tile_w, tile_h);
                    cell_gs.scissor = cell_scissor;
                    child_ctx.page_base_ctm.set(shift_ctm);
                    if paint_type == 2 {
                        cell_gs.fill_rgb = gs.fill_rgb;
                        cell_gs.stroke_rgb = gs.fill_rgb;
                        cell_gs.ignore_color_ops = true;
                    }
                    let mut st = StreamTransduceState::new(cell_gs);
                    let _ = stream_content_meta_into_page(
                        self.doc,
                        pat_meta,
                        Some(pid),
                        &mut st,
                        &child_ctx,
                        atlas,
                        &mut tile_page,
                    );
                    st.finish(&mut tile_page);
                }
            }

            atlas.with_snapshot(|snap| {
                render_transduced_page_cpu(&tile_page, snap, &mut tile_rgba);
            });
        }

        let mut sum = [0.0f64; 4];
        for px in tile_rgba.as_chunks::<4>().0 {
            sum[0] += px[0] as f64;
            sum[1] += px[1] as f64;
            sum[2] += px[2] as f64;
            sum[3] += px[3] as f64;
        }
        let inv = if npix > 0 {
            1.0 / (npix as f64 * 255.0)
        } else {
            0.0
        };
        let avg_rgba = [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
            (sum[3] * inv) as f32,
        ];

        let pat_data = TilingPatternData {
            dev_to_pat: final_dev_to_pat,
            x_step,
            y_step,
            tile_w,
            tile_h,
            tile_rgba: Arc::new(tile_rgba),
            avg_rgba,
            cell_px_x,
            cell_px_y,
        };
        self.tiling_cache
            .borrow_mut()
            .insert(cache_key, pat_data.clone());
        if let Some(dmc) = self.doc_media_cache {
            dmc.insert_tiling_pattern(cache_key, pat_data.clone());
        }
        Some(apply_base_translation(pat_data))
    }

    /// Attempt to compile an uncolored (`d1`) single-fill Type 3 `/CharProc` stream into a
    /// reusable object-space `Type3CachedGlyph` (avoiding per-glyph inflate/atlas overhead and
    /// enabling `GlyphMaskCache` reuse for Type 3 fonts).
    fn try_compile_type3_d1_glyph(&self, proc_id: ObjId) -> Option<Type3CachedGlyph> {
        let dec = CodecStreamDecompressor;
        let bytes = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            let rv = self
                .doc
                .load_object(proc_id, &mut arena, &mut cache, &dec)
                .ok()?;
            let idx = rv.as_stream_idx()?;
            let meta = arena.stream_meta(idx)?;
            drop(arena);
            drop(cache);
            self.decode_stream_obj(meta, Some(proc_id)).ok()?
        };
        if bytes.is_empty() || bytes.len() > 256 * 1024 {
            return None;
        }
        let mut verbs: Vec<u8> = Vec::with_capacity(64);
        let mut coords: Vec<f32> = Vec::with_capacity(128);
        let mut nums: SmallVec<[f32; 8]> = SmallVec::new();
        let mut saw_d1 = false;
        let mut fill_even_odd: Option<bool> = None;
        let mut cur = (0.0f32, 0.0f32);
        let mut has_cur = false;
        let mut pos = 0usize;
        let n = bytes.len();

        while pos < n {
            // Skip PDF whitespace and `%...` comments
            while pos < n {
                let b = bytes[pos];
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0C) {
                    pos += 1;
                } else if b == b'%' {
                    while pos < n && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                        pos += 1;
                    }
                } else {
                    break;
                }
            }
            if pos >= n {
                break;
            }
            let b0 = bytes[pos];
            // Bail on dicts, arrays, strings, names (complex CharProcs use fallback)
            if matches!(
                b0,
                b'/' | b'[' | b']' | b'(' | b')' | b'<' | b'>' | b'{' | b'}'
            ) {
                return None;
            }
            let start = pos;
            while pos < n {
                let b = bytes[pos];
                if matches!(
                    b,
                    b' ' | b'\t'
                        | b'\r'
                        | b'\n'
                        | 0x00
                        | 0x0C
                        | b'%'
                        | b'/'
                        | b'['
                        | b']'
                        | b'('
                        | b')'
                        | b'<'
                        | b'>'
                        | b'{'
                        | b'}'
                ) {
                    break;
                }
                pos += 1;
            }
            let tok = &bytes[start..pos];
            if tok.is_empty() {
                return None;
            }
            if matches!(tok[0], b'0'..=b'9' | b'+' | b'-' | b'.') {
                let s = std::str::from_utf8(tok).ok()?;
                let v = s.parse::<f32>().ok()?;
                if !v.is_finite() || nums.len() >= 16 {
                    return None;
                }
                nums.push(v);
                continue;
            }
            match tok {
                b"d1" => {
                    if nums.len() != 6 || saw_d1 {
                        return None;
                    }
                    saw_d1 = true;
                    nums.clear();
                }
                b"q" | b"Q" | b"n" => {
                    if !nums.is_empty() {
                        return None;
                    }
                }
                b"m" => {
                    if !saw_d1 || fill_even_odd.is_some() || nums.len() != 2 {
                        return None;
                    }
                    verbs.push(0);
                    coords.push(nums[0]);
                    coords.push(nums[1]);
                    cur = (nums[0], nums[1]);
                    has_cur = true;
                    nums.clear();
                }
                b"l" => {
                    if !saw_d1 || fill_even_odd.is_some() || nums.len() != 2 || !has_cur {
                        return None;
                    }
                    verbs.push(1);
                    coords.push(nums[0]);
                    coords.push(nums[1]);
                    cur = (nums[0], nums[1]);
                    nums.clear();
                }
                b"c" => {
                    if !saw_d1 || fill_even_odd.is_some() || nums.len() != 6 || !has_cur {
                        return None;
                    }
                    verbs.push(3);
                    coords.extend_from_slice(&nums[..6]);
                    cur = (nums[4], nums[5]);
                    nums.clear();
                }
                b"v" => {
                    if !saw_d1 || fill_even_odd.is_some() || nums.len() != 4 || !has_cur {
                        return None;
                    }
                    verbs.push(3);
                    coords.push(cur.0);
                    coords.push(cur.1);
                    coords.extend_from_slice(&nums[..4]);
                    cur = (nums[2], nums[3]);
                    nums.clear();
                }
                b"y" => {
                    if !saw_d1 || fill_even_odd.is_some() || nums.len() != 4 || !has_cur {
                        return None;
                    }
                    verbs.push(3);
                    coords.push(nums[0]);
                    coords.push(nums[1]);
                    coords.push(nums[2]);
                    coords.push(nums[3]);
                    coords.push(nums[2]);
                    coords.push(nums[3]);
                    cur = (nums[2], nums[3]);
                    nums.clear();
                }
                b"re" => {
                    if !saw_d1 || fill_even_odd.is_some() || nums.len() != 4 {
                        return None;
                    }
                    let (x, y, rw, rh) = (nums[0], nums[1], nums[2], nums[3]);
                    verbs.extend_from_slice(&[0, 1, 1, 1, 4]);
                    coords.extend_from_slice(&[x, y, x + rw, y, x + rw, y + rh, x, y + rh]);
                    cur = (x, y);
                    has_cur = true;
                    nums.clear();
                }
                b"h" => {
                    if !saw_d1 || fill_even_odd.is_some() || !nums.is_empty() {
                        return None;
                    }
                    verbs.push(4);
                }
                b"f" | b"F" => {
                    if !saw_d1 || fill_even_odd.is_some() || !nums.is_empty() {
                        return None;
                    }
                    fill_even_odd = Some(false);
                }
                b"f*" => {
                    if !saw_d1 || fill_even_odd.is_some() || !nums.is_empty() {
                        return None;
                    }
                    fill_even_odd = Some(true);
                }
                _ => return None,
            }
            if verbs.len() > 4096 {
                return None;
            }
        }

        let even_odd = fill_even_odd?;
        if verbs.is_empty() || coords.len() < 4 {
            return None;
        }
        let mut hash_buf: Vec<u8> = Vec::with_capacity(8 + verbs.len() + coords.len() * 4);
        hash_buf.extend_from_slice(b"T3D1");
        hash_buf.extend_from_slice(&(verbs.len() as u32).to_le_bytes());
        hash_buf.extend_from_slice(&verbs);
        hash_buf.extend_from_slice(bytemuck::cast_slice(&coords));
        let contour_hash = xxhash_rust::xxh3::xxh3_64(&hash_buf);
        Some(Type3CachedGlyph {
            contour_hash,
            verbs: Arc::from(verbs),
            coords: Arc::from(coords),
            even_odd,
        })
    }
}

impl TransduceResources for PageTransducerCtx<'_, '_> {
    fn resolve_ext_gstate(
        &self,
        name: &[u8],
        gs: &mut GraphicsState,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let Some((val, _)) = self.lookup_resource(Atom::EXT_G_STATE, name) else {
            return Ok(());
        };
        let Some(d) = val.as_dict() else {
            return Ok(());
        };
        let dec = CodecStreamDecompressor;
        type SmaskJob = (ObjId, bool, [f32; 3], Option<(RawVal, Option<ObjId>)>);
        let mut smask_job: Option<SmaskJob> = None;
        let mut font_job: Option<(DictRef, Option<ObjId>, f32)> = None;
        let mut clear_smask = false;
        {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();

            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::FONT, &mut arena, &mut cache, &dec)
                && let Some(ar) = v.as_array()
            {
                let pair = arena.array_slice(ar).to_vec();
                if pair.len() >= 2 {
                    let f_oid = pair[0].as_ref().map(|r| r.obj_id());
                    if let Ok(f_val) = self.doc.resolve(pair[0], &mut arena, &mut cache, &dec)
                        && let Some(f_dict) = f_val.as_dict()
                        && let Ok(sz_val) = self.doc.resolve(pair[1], &mut arena, &mut cache, &dec)
                        && let Some(sz) = sz_val.as_f32()
                    {
                        font_job = Some((f_dict, f_oid, sz));
                    }
                }
            }

            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::CA_LOWER, &mut arena, &mut cache, &dec)
                && let Some(a) = v.as_f32()
            {
                gs.fill_alpha = a.clamp(0.0, 1.0);
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::CA_UPPER, &mut arena, &mut cache, &dec)
                && let Some(a) = v.as_f32()
            {
                gs.stroke_alpha = a.clamp(0.0, 1.0);
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::AIS, &mut arena, &mut cache, &dec)
                && let Some(b) = v.as_bool()
            {
                gs.alpha_is_shape = b;
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::TK, &mut arena, &mut cache, &dec)
                && let Some(b) = v.as_bool()
            {
                gs.text_knockout = b;
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::LW, &mut arena, &mut cache, &dec)
                && let Some(w) = v.as_f32()
            {
                gs.line_width = w.max(0.0);
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::LC, &mut arena, &mut cache, &dec)
                && let Some(c) = v.as_i64()
            {
                gs.line_cap = match c {
                    1 => LineCap::Round,
                    2 => LineCap::Square,
                    _ => LineCap::Butt,
                };
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::LJ, &mut arena, &mut cache, &dec)
                && let Some(j) = v.as_i64()
            {
                gs.line_join = match j {
                    1 => LineJoin::Round,
                    2 => LineJoin::Bevel,
                    _ => LineJoin::Miter,
                };
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::ML, &mut arena, &mut cache, &dec)
                && let Some(m) = v.as_f32()
            {
                gs.miter_limit = m.max(1.0);
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::D, &mut arena, &mut cache, &dec)
                && let Some(ar) = v.as_array()
            {
                let pair = arena.array_slice(ar).to_vec();
                if pair.len() >= 2 {
                    if let Some(da_ref) = pair[0].as_ref() {
                        let oid = da_ref.obj_id().0;
                        if let Some(cached) =
                            self.doc_media_cache.and_then(|dmc| dmc.get_dash_array(oid))
                        {
                            gs.dash_array.clear();
                            gs.dash_array.extend_from_slice(&cached);
                        } else {
                            let tmp_bump = Bump::new();
                            let mut tmp_arena = ParseArena::new(&tmp_bump);
                            if let Ok(da_v) =
                                self.doc.resolve(pair[0], &mut tmp_arena, &mut cache, &dec)
                                && let Some(da_ar) = da_v.as_array()
                            {
                                let mut vals: SmallVec<[f32; 8]> = SmallVec::new();
                                for el in tmp_arena.array_slice(da_ar).iter().take(64) {
                                    if let Some(fv) = el.as_f32() {
                                        vals.push(fv.max(0.0));
                                    }
                                }
                                gs.dash_array.clear();
                                gs.dash_array.extend_from_slice(&vals);
                                if let Some(dmc) = self.doc_media_cache {
                                    dmc.insert_dash_array(oid, vals);
                                }
                            }
                        }
                    } else if let Some(da_ar) = pair[0].as_array() {
                        gs.dash_array.clear();
                        for el in arena.array_slice(da_ar).iter().take(64) {
                            if let Some(fv) = el.as_f32() {
                                gs.dash_array.push(fv.max(0.0));
                            }
                        }
                    }
                    if let Ok(ph_v) = self.doc.resolve(pair[1], &mut arena, &mut cache, &dec)
                        && let Some(ph) = ph_v.as_f32()
                    {
                        gs.dash_phase = ph;
                    }
                }
            }
            if let Ok(Some(v)) =
                self.doc
                    .dict_get_resolved(d, Atom::BM, &mut arena, &mut cache, &dec)
            {
                if let Some(a) = v.as_atom() {
                    if let Some(bm) = blend_mode_from_atom(a) {
                        gs.blend_mode = bm;
                    }
                } else if let Some(ar) = v.as_array() {
                    let items = arena.array_slice(ar).to_vec();
                    for item in items {
                        if let Some(a) = item.as_atom()
                            && let Some(bm) = blend_mode_from_atom(a)
                        {
                            gs.blend_mode = bm;
                            break;
                        }
                    }
                }
            }
            if let Ok(Some(sm)) =
                self.doc
                    .dict_get_resolved(d, Atom::SMASK, &mut arena, &mut cache, &dec)
            {
                if sm.as_atom() == Some(Atom::NONE) {
                    clear_smask = true;
                } else if let Some(smd) = sm.as_dict() {
                    let s_atom = self
                        .doc
                        .dict_get_resolved(smd, Atom::S, &mut arena, &mut cache, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_atom);
                    let is_lum = s_atom != Some(Atom::ALPHA);
                    if let Some(g_oid) = arena
                        .dict_get(smd, Atom::G)
                        .and_then(RawVal::as_ref)
                        .map(|r| r.obj_id())
                    {
                        let mut has_explicit_bc = false;
                        let mut bc = [0.0f32; 3];
                        if let Ok(Some(bc_v)) =
                            self.doc
                                .dict_get_resolved(smd, Atom::BC, &mut arena, &mut cache, &dec)
                            && let Some(arr) = bc_v.as_array()
                        {
                            let nums: SmallVec<[f32; 4]> = arena
                                .array_slice(arr)
                                .iter()
                                .filter_map(|v| v.as_f32())
                                .collect();
                            match nums.len() {
                                1 => {
                                    bc = [nums[0], nums[0], nums[0]];
                                    has_explicit_bc = true;
                                }
                                3 => {
                                    bc = [nums[0], nums[1], nums[2]];
                                    has_explicit_bc = true;
                                }
                                4 => {
                                    bc = cmyk_to_srgb(nums[0], nums[1], nums[2], nums[3]);
                                    has_explicit_bc = true;
                                }
                                _ => {}
                            }
                        }
                        // ISO 32000-1 Table 144: Omitted `/BC` defaults to black in the group's
                        // color space (0.0 Gray, [0,0,0] RGB, [0,0,0,1] CMYK — sRGB [0,0,0]).
                        let _ = has_explicit_bc;
                        let tr_spec = arena.dict_get(smd, Atom::TR).and_then(|tr_raw| {
                            let tr_oid = tr_raw.as_ref().map(|r| r.obj_id());
                            let tr_res = self
                                .doc
                                .resolve(tr_raw, &mut arena, &mut cache, &dec)
                                .ok()?;
                            if tr_res.as_atom() == Some(Atom::IDENTITY) {
                                None
                            } else {
                                Some((tr_res, tr_oid))
                            }
                        });
                        smask_job = Some((g_oid, is_lum, bc, tr_spec));
                    }
                }
            }
        }

        if let Some((f_dict, f_oid, sz)) = font_job {
            let fid = if let Some(oid) = f_oid {
                let key = format!("__gs_font_{}", oid.0).into_bytes();
                let cached = self.font_name_map.borrow().get(&key).copied();
                if let Some(id) = cached {
                    Some(id)
                } else if let Some(id) = self.load_font_from_dict(f_dict, Some(oid), None) {
                    self.font_name_map.borrow_mut().insert(key, id);
                    Some(id)
                } else {
                    None
                }
            } else {
                self.load_font_from_dict(f_dict, None, None)
            };
            if let Some(id) = fid {
                gs.text.font_id = Some(id);
                gs.text.font_size = sz;
            }
        }
        if clear_smask {
            gs.soft_mask = None;
            gs.smask_idx = None;
            page.active_smask_idx = None;
        } else if let Some((g_oid, is_lum, bc, tr_spec)) = smask_job {
            let tr_lut = tr_spec.and_then(|(tr_val, tr_oid)| {
                let func = self.parse_pdf_function(tr_val, tr_oid)?;
                let mut lut = [0u8; 256];
                for (i, slot) in lut.iter_mut().enumerate() {
                    let x = i as f32 * (1.0 / 255.0);
                    let out = func.eval(&[x], self.doc.limits.max_ps_steps);
                    let y = out.first().copied().unwrap_or(x).clamp(0.0, 1.0);
                    *slot = (y * 255.0 + 0.5) as u8;
                }
                Some(lut)
            });
            gs.soft_mask = Some((g_oid.0, is_lum));
            if let Some(sm_buf) = self.compile_ext_gstate_smask(
                g_oid,
                is_lum,
                bc,
                tr_lut,
                gs,
                atlas,
                page.page_width_px(),
                page.page_height_px(),
            ) {
                let sm_idx = page.push_soft_mask(sm_buf);
                gs.smask_idx = sm_idx;
                page.active_smask_idx = sm_idx;
            }
        }
        Ok(())
    }

    fn resolve_default_device_cs(&self, slot: u8) -> Option<ColorSpace> {
        let idx = slot as usize;
        if idx >= 3 {
            return None;
        }
        self.ensure_default_device_cs();
        self.default_device_cs
            .borrow()
            .as_ref()
            .and_then(|(defaults, _)| defaults[idx].clone())
    }

    fn resolve_color_space(&self, name: &[u8]) -> Option<ColorSpace> {
        // ISO 32000-1 §8.6.2 & §8.6.5.6: Device names substitute `/DefaultGray`/`RGB`/`CMYK`
        // when present in `/Resources /ColorSpace`.
        match name {
            b"DeviceGray" => {
                return Some(
                    self.resolve_default_device_cs(0)
                        .unwrap_or(ColorSpace::DeviceGray),
                );
            }
            b"DeviceRGB" => {
                return Some(
                    self.resolve_default_device_cs(1)
                        .unwrap_or(ColorSpace::DeviceRGB),
                );
            }
            b"DeviceCMYK" => {
                return Some(
                    self.resolve_default_device_cs(2)
                        .unwrap_or(ColorSpace::DeviceCMYK),
                );
            }
            b"Pattern" => return Some(ColorSpace::Pattern(None)),
            _ => {}
        }
        if let Some(cached) = self.cs_cache.borrow().get(name) {
            return Some(cached.clone());
        }
        if let Some((val, _)) = self.lookup_resource(Atom::COLOR_SPACE, name) {
            let cs = self.parse_color_space_val(val, 0);
            self.cs_cache.borrow_mut().insert(name.to_vec(), cs.clone());
            return Some(cs);
        }
        match name {
            b"G" => Some(ColorSpace::DeviceGray),
            b"RGB" => Some(ColorSpace::DeviceRGB),
            b"CMYK" => Some(ColorSpace::DeviceCMYK),
            _ => None,
        }
    }

    fn is_oc_visible(&self, prop_name: &[u8]) -> bool {
        let Some(res) = self.resources else {
            return true;
        };
        let dec = CodecStreamDecompressor;
        let mut arena = self.arena.borrow_mut();
        let mut cache = self.cache.borrow_mut();
        let Ok(Some(props)) =
            self.doc
                .dict_get_resolved(res, Atom::PROPERTIES, &mut arena, &mut cache, &dec)
        else {
            return true;
        };
        let Some(props_dict) = props.as_dict() else {
            return true;
        };
        let key_atom = arena.intern(prop_name);
        let Some(raw_entry) = arena.dict_get(props_dict, key_atom) else {
            return true;
        };
        self.oc
            .is_oc_val_visible(self.doc, raw_entry, &mut arena, &mut cache, &dec)
    }

    fn resolve_font(&self, name: &[u8]) -> Option<u32> {
        self.load_or_get_font(name)
    }

    fn is_font_vertical(&self, font_id: u32) -> bool {
        self.fonts
            .borrow()
            .get(font_id as usize)
            .is_some_and(|f| f.is_vertical)
    }

    fn emit_text_bytes(
        &self,
        font_id: u32,
        decoded_bytes: &[u8],
        gs: &mut GraphicsState,
        oc_hidden: bool,
        text_clip: &mut TextClipAccum,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let font = {
            let f = self.fonts.borrow();
            f.get(font_id as usize).cloned()
        };
        let Some(font) = font else {
            return Ok(());
        };

        let render_mode = gs.text.render_mode;
        let invisible = render_mode == 3;
        let fsize = gs.text.font_size as f64;
        let hscale = gs.text.horiz_scale as f64;
        let rise = gs.text.rise as f64;
        let tc = gs.text.char_spacing as f64;
        let tw = gs.text.word_spacing as f64;

        let fill_color = pack_fill_color(gs);
        let fill_is_none = matches!(gs.fill_pattern, Some(ActivePattern::Empty))
            || (gs.fill_pattern.is_none() && is_none_color_space(&gs.fill_cs));
        let stroke_is_none = matches!(gs.stroke_pattern, Some(ActivePattern::Empty))
            || (gs.stroke_pattern.is_none() && is_none_color_space(&gs.stroke_cs));
        let use_fill = matches!(render_mode, 0 | 2 | 4 | 6) && !fill_is_none;
        let use_stroke = matches!(render_mode, 1 | 2 | 5 | 6) && !stroke_is_none;
        let use_clip = matches!(render_mode, 4..=7);
        let eff_font_px = gs.ctm.pre_concat(gs.text.tm).max_singular_value()
            * fsize.abs()
            * hscale.abs().max(1.0);
        let subpixel_skip = !use_clip
            && font.type3.is_none()
            && eff_font_px < 0.12
            && (!use_stroke || (gs.line_width as f64) * gs.ctm.max_singular_value() < 0.12);
        let need_glyph = !oc_hidden && !subpixel_skip && (!invisible || use_clip);

        // Fast advance-only path for invisible/sub-pixel 1-byte horizontal text runs.
        if !need_glyph
            && !font.is_vertical
            && font.custom_cmap.is_none()
            && !font.predefined_cmap.is_active()
            && !font.is_2byte
        {
            let mut total_tx = 0.0f64;
            for &b in decoded_bytes {
                let w0 = font.glyph_advance_1000(b as u16) as f64;
                total_tx +=
                    ((w0 / 1000.0) * fsize + tc + if b == 0x20 { tw } else { 0.0 }) * hscale;
            }
            if total_tx.abs() > 0.0 {
                gs.text.tm = gs.text.tm.pre_concat(Affine2DF64::translate(total_tx, 0.0));
            }
            return Ok(());
        }

        // Compile periodic tiling pattern once per text run when painting text with a tiling pattern.
        let cached_tiling_pat: Option<TilingPatternData> = if need_glyph && use_fill {
            if let Some(ActivePattern::Tiling { obj_id, base_ctm }) = gs.fill_pattern {
                self.compile_tiling_pattern_data(obj_id, base_ctm, gs, atlas)
            } else {
                None
            }
        } else {
            None
        };

        let mut i = 0usize;
        while i < decoded_bytes.len() {
            let (code, width_code, is_space, cmap_vert, step) =
                if let Some(ref cm) = font.custom_cmap {
                    let (cid, consumed) = cm.decode_next(&decoded_bytes[i..]);
                    let st = consumed.max(1);
                    (
                        cid,
                        cid,
                        st == 1 && decoded_bytes[i] == 0x20,
                        cm.wmode == 1,
                        st,
                    )
                } else if font.predefined_cmap.is_active() {
                    let (ch, w_code, consumed, is_sp) =
                        font.predefined_cmap.decode_next(&decoded_bytes[i..]);
                    let st = consumed.max(1);
                    (ch, w_code, is_sp, font.predefined_cmap.is_vertical(), st)
                } else if font.is_2byte {
                    if i + 1 < decoded_bytes.len() {
                        let c = u16::from_be_bytes([decoded_bytes[i], decoded_bytes[i + 1]]);
                        (c, c, false, false, 2)
                    } else {
                        let b = decoded_bytes[i];
                        (b as u16, b as u16, b == 0x20, false, 1)
                    }
                } else {
                    let b = decoded_bytes[i];
                    (b as u16, b as u16, b == 0x20, false, 1)
                };
            i += step;

            let is_vert = font.is_vertical || cmap_vert;
            let text_trm = gs.ctm.pre_concat(gs.text.tm).pre_concat(Affine2DF64::new(
                fsize * hscale,
                0.0,
                0.0,
                fsize,
                0.0,
                rise,
            ));
            let glyph_trm = if is_vert {
                let (_w1y, vx, vy) = font.lookup_w2(width_code);
                text_trm.pre_concat(Affine2DF64::translate(
                    -(vx as f64) / 1000.0,
                    -(vy as f64) / 1000.0,
                ))
            } else {
                text_trm
            };

            if need_glyph {
                if let Some(ref t3) = font.type3 {
                    if let Some(&proc_id) = t3.char_procs.get(&(code as u8))
                        && !self.active_type3.contains(&proc_id)
                        && self.depth < self.doc.limits.max_nesting_depth
                    {
                        // Fast Path: cached uncolored (`d1`) single-fill Type 3 glyph outline in
                        // `DocumentMediaCache` -> emits 1 `SlugShape` directly (skips `Bump`,
                        // stream inflate, and `BandCurveAtlas` recompile AND hits `GlyphMaskCache`!).
                        if use_fill && !use_stroke && !use_clip && gs.fill_pattern.is_none() {
                            let cached_t3: Option<Type3CachedGlyph> =
                                if let Some(dmc) = self.doc_media_cache {
                                    if let Some(entry) = dmc.get_type3_glyph(proc_id.0) {
                                        entry
                                    } else {
                                        let compiled = self.try_compile_type3_d1_glyph(proc_id);
                                        dmc.insert_type3_glyph(proc_id.0, compiled.clone());
                                        compiled
                                    }
                                } else {
                                    None
                                };
                            if let Some(cg) = cached_t3 {
                                let slug_hit = atlas.get(cg.contour_hash).or_else(|| {
                                    atlas.get_or_insert_outline(
                                        cg.contour_hash,
                                        &cg.verbs,
                                        &cg.coords,
                                    )
                                });
                                if let Some((header_idx, bbox_em)) = slug_hit {
                                    let fwd = glyph_trm.pre_concat(t3.font_matrix).to_f32();
                                    page.emit_slug_shape(
                                        header_idx,
                                        bbox_em,
                                        fwd,
                                        gs.scissor,
                                        gs.blend_mode,
                                        gs.group_slot,
                                        fill_color,
                                        false,
                                        cg.even_odd,
                                        gs.fill_alpha,
                                    );
                                    // Advance text matrix just like regular glyphs
                                    let is_vert_t3 = is_vert;
                                    if is_vert_t3 {
                                        let (w1y, _, _) = font.lookup_w2(width_code);
                                        let ty = (w1y as f64 / 1000.0) * fsize
                                            + tc
                                            + if is_space { tw } else { 0.0 };
                                        gs.text.tm =
                                            gs.text.tm.pre_concat(Affine2DF64::translate(0.0, ty));
                                    } else {
                                        let w0 = font.glyph_advance_1000(width_code) as f64;
                                        let tx = ((w0 / 1000.0) * fsize
                                            + tc
                                            + if is_space { tw } else { 0.0 })
                                            * hscale;
                                        gs.text.tm =
                                            gs.text.tm.pre_concat(Affine2DF64::translate(tx, 0.0));
                                    }
                                    continue;
                                }
                            }
                        }

                        let mut g_gs = gs.clone();
                        g_gs.ctm = glyph_trm.pre_concat(t3.font_matrix);
                        g_gs.ignore_color_ops = false;
                        g_gs.clip_pushes_in_frame = 0;
                        let dec = CodecStreamDecompressor;
                        let child_bump = Bump::new();
                        let mut active_t3 = self.active_type3.clone();
                        active_t3.push(proc_id);
                        let mut ca = ParseArena::new(&child_bump);
                        let mut cc = ObjStmCache::new();
                        let t3_res = t3
                            .resources_obj
                            .and_then(|rid| self.doc.load_object(rid, &mut ca, &mut cc, &dec).ok())
                            .and_then(RawVal::as_dict)
                            .or_else(|| {
                                let foid = t3.font_obj_id?;
                                let fobj =
                                    self.doc.load_object(foid, &mut ca, &mut cc, &dec).ok()?;
                                let fd = fobj.as_dict()?;
                                self.doc
                                    .dict_get_resolved(fd, Atom::RESOURCES, &mut ca, &mut cc, &dec)
                                    .ok()
                                    .flatten()
                                    .and_then(RawVal::as_dict)
                            })
                            .or_else(|| {
                                let fname = t3.parent_font_name.as_deref()?;
                                let parent_res = self.load_fallback_resources(&mut ca, &mut cc)?;
                                let font_map = self
                                    .doc
                                    .dict_get_resolved(
                                        parent_res,
                                        Atom::FONT,
                                        &mut ca,
                                        &mut cc,
                                        &dec,
                                    )
                                    .ok()
                                    .flatten()
                                    .and_then(RawVal::as_dict)?;
                                let key = ca.intern(fname);
                                let fobj = self
                                    .doc
                                    .dict_get_resolved(font_map, key, &mut ca, &mut cc, &dec)
                                    .ok()
                                    .flatten()?;
                                let fd = fobj.as_dict()?;
                                self.doc
                                    .dict_get_resolved(fd, Atom::RESOURCES, &mut ca, &mut cc, &dec)
                                    .ok()
                                    .flatten()
                                    .and_then(RawVal::as_dict)
                            })
                            .or_else(|| self.load_fallback_resources(&mut ca, &mut cc));
                        let proc_meta = self
                            .doc
                            .load_object(proc_id, &mut ca, &mut cc, &dec)
                            .ok()
                            .and_then(RawVal::as_stream_idx)
                            .and_then(|idx| ca.stream_meta(idx));
                        if let Some(pm) = proc_meta {
                            let child_ctx = PageTransducerCtx {
                                doc: self.doc,
                                arena: RefCell::new(ca),
                                cache: RefCell::new(cc),
                                resources: t3_res,
                                fallback_res_owner: t3
                                    .resources_obj
                                    .map(|r| (r, true))
                                    .or(t3.font_obj_id.map(|f| (f, false)))
                                    .or(self.fallback_res_owner),
                                page_base_ctm: Cell::new(g_gs.ctm),
                                depth: self.depth + 1,
                                active_forms: self.active_forms.clone(),
                                active_type3: active_t3,
                                pattern_for_avg: self.pattern_for_avg,
                                pattern_screen_scale: self.pattern_screen_scale,
                                exact_blend_dag: self.exact_blend_dag,
                                oc: Arc::clone(&self.oc),
                                fonts: RefCell::new(Vec::new()),
                                font_name_map: RefCell::new(HashMap::new()),
                                form_templates: RefCell::new(HashMap::new()),
                                form_meta_cache: RefCell::new(HashMap::new()),
                                image_cache: RefCell::new(HashMap::new()),
                                doc_media_cache: self.doc_media_cache,
                                cs_cache: RefCell::new(HashMap::new()),
                                default_device_cs: RefCell::new(None),
                                xobject_kind_cache: RefCell::new(HashMap::new()),
                                smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
                                tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
                                form_calls: std::rc::Rc::clone(&self.form_calls),
                                ops_executed: std::rc::Rc::clone(&self.ops_executed),
                                inline_tiling_visits: std::rc::Rc::clone(
                                    &self.inline_tiling_visits,
                                ),
                            };
                            let mut st = StreamTransduceState::new(g_gs);
                            let _ = stream_content_meta_into_page(
                                self.doc,
                                pm,
                                Some(proc_id),
                                &mut st,
                                &child_ctx,
                                atlas,
                                page,
                            );
                            st.finish(page);
                        }
                    }
                } else {
                    let gid = font.loaded.map_char_code(code);
                    if use_clip {
                        text_clip.active = true;
                        let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                        if !outline.is_empty() {
                            text_clip.append_glyph_outline(
                                &outline.verbs,
                                &outline.coords,
                                glyph_trm,
                            );
                        }
                    }
                    let slug_entry: Option<(u32, [f32; 4])> = if use_fill || use_stroke {
                        match font.loaded.cached_contour_hash(gid) {
                            Some(None) => None,
                            Some(Some(h)) => atlas.get(h).or_else(|| {
                                let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                                if outline.is_empty() {
                                    None
                                } else {
                                    atlas.get_or_insert_outline(
                                        outline.contour_hash,
                                        &outline.verbs,
                                        &outline.coords,
                                    )
                                }
                            }),
                            None => {
                                let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                                if outline.is_empty() {
                                    None
                                } else {
                                    atlas.get_or_insert_outline(
                                        outline.contour_hash,
                                        &outline.verbs,
                                        &outline.coords,
                                    )
                                }
                            }
                        }
                    } else {
                        None
                    };

                    if let Some((header_idx, bbox_em)) = slug_entry {
                        let fwd = glyph_trm.to_f32();
                        let same_color_opaque_bold = use_fill
                            && use_stroke
                            && gs.fill_pattern.is_none()
                            && gs.stroke_pattern.is_none()
                            && gs.fill_alpha >= 0.9999
                            && gs.stroke_alpha >= 0.9999
                            && gs.blend_mode == PdfBlendMode::Normal
                            && !gs.in_knockout_group
                            && fill_color == pack_stroke_color(gs);
                        let mut handled_bold = false;
                        if same_color_opaque_bold {
                            let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                            if !outline.is_empty() {
                                let mut pb = crate::path_emit::TransducePathBuilder::default();
                                let mut ci = 0usize;
                                for &v in &outline.verbs {
                                    match v {
                                        0 if ci + 1 < outline.coords.len() => {
                                            pb.move_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                            );
                                            ci += 2;
                                        }
                                        1 if ci + 1 < outline.coords.len() => {
                                            pb.line_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                            );
                                            ci += 2;
                                        }
                                        2 if ci + 3 < outline.coords.len() => {
                                            pb.quad_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                                outline.coords[ci + 2] as f64,
                                                outline.coords[ci + 3] as f64,
                                            );
                                            ci += 4;
                                        }
                                        3 if ci + 5 < outline.coords.len() => {
                                            pb.curve_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                                outline.coords[ci + 2] as f64,
                                                outline.coords[ci + 3] as f64,
                                                outline.coords[ci + 4] as f64,
                                                outline.coords[ci + 5] as f64,
                                            );
                                            ci += 6;
                                        }
                                        4 => pb.close(),
                                        _ => {}
                                    }
                                }
                                let mut stroke_gs = gs.clone();
                                let rel_scale = (gs.ctm.isotropic_scale()
                                    / glyph_trm.isotropic_scale().max(1e-6))
                                    as f32;
                                stroke_gs.ctm = glyph_trm;
                                if stroke_gs.line_width > 0.0 {
                                    stroke_gs.line_width *= rel_scale;
                                }
                                handled_bold = crate::path_emit::transduce_glyph_fill_stroke_union(
                                    &pb, &stroke_gs, fill_color, page,
                                );
                            }
                        }
                        if !handled_bold && use_fill {
                            match gs.fill_pattern {
                                Some(ActivePattern::Shading {
                                    paint_idx,
                                    shading_ctm_idx,
                                    sh_bbox,
                                }) => {
                                    let fwd_sh = page
                                        .transforms
                                        .as_slice()
                                        .get(shading_ctm_idx as usize)
                                        .and_then(|t| Affine2D(t.m).inverse())
                                        .unwrap_or_else(|| gs.ctm.to_f32());
                                    let mut dev_box = fwd.transform_rect(RectF32::new(
                                        bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3],
                                    ));
                                    if let Some(sb) = sh_bbox {
                                        dev_box = dev_box.intersect(fwd_sh.transform_rect(
                                            RectF32::new(sb[0], sb[1], sb[2], sb[3]),
                                        ));
                                    }
                                    let next_clip = gs.clip_pushes_in_frame + 1;
                                    if page.emit_clip_push(
                                        header_idx, bbox_em, fwd, gs.scissor, false, next_clip,
                                    ) {
                                        page.emit_shading_quad(
                                            paint_idx,
                                            fwd_sh,
                                            dev_box,
                                            gs.scissor,
                                            gs.blend_mode,
                                            gs.group_slot,
                                            gs.fill_alpha,
                                        );
                                        page.emit_clip_pop(gs.scissor, next_clip);
                                    }
                                }
                                Some(ActivePattern::Tiling { .. }) => {
                                    if let Some(ref pat_data) = cached_tiling_pat {
                                        let dev_box = fwd.transform_rect(RectF32::new(
                                            bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3],
                                        ));
                                        page.emit_tiling_pattern(
                                            pat_data.clone(),
                                            dev_box,
                                            gs.scissor,
                                            gs.blend_mode,
                                            gs.group_slot,
                                            gs.fill_alpha,
                                            Some((header_idx, fwd, false)),
                                            None,
                                        );
                                    }
                                }
                                _ => {
                                    page.emit_slug_shape(
                                        header_idx,
                                        bbox_em,
                                        fwd,
                                        gs.scissor,
                                        gs.blend_mode,
                                        gs.group_slot,
                                        fill_color,
                                        false,
                                        false,
                                        gs.fill_alpha,
                                    );
                                }
                            }
                        }
                        if !handled_bold && use_stroke {
                            let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                            if !outline.is_empty() {
                                let mut pb = crate::path_emit::TransducePathBuilder::default();
                                let mut ci = 0usize;
                                for &v in &outline.verbs {
                                    match v {
                                        0 if ci + 1 < outline.coords.len() => {
                                            pb.move_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                            );
                                            ci += 2;
                                        }
                                        1 if ci + 1 < outline.coords.len() => {
                                            pb.line_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                            );
                                            ci += 2;
                                        }
                                        2 if ci + 3 < outline.coords.len() => {
                                            pb.quad_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                                outline.coords[ci + 2] as f64,
                                                outline.coords[ci + 3] as f64,
                                            );
                                            ci += 4;
                                        }
                                        3 if ci + 5 < outline.coords.len() => {
                                            pb.curve_to(
                                                outline.coords[ci] as f64,
                                                outline.coords[ci + 1] as f64,
                                                outline.coords[ci + 2] as f64,
                                                outline.coords[ci + 3] as f64,
                                                outline.coords[ci + 4] as f64,
                                                outline.coords[ci + 5] as f64,
                                            );
                                            ci += 6;
                                        }
                                        4 => pb.close(),
                                        _ => {}
                                    }
                                }
                                let mut stroke_gs = gs.clone();
                                // Line width in PDF text stroke is in user space (`gs.ctm`), NOT `glyph_trm`!
                                let rel_scale = (gs.ctm.isotropic_scale()
                                    / glyph_trm.isotropic_scale().max(1e-6))
                                    as f32;
                                stroke_gs.ctm = glyph_trm;
                                if stroke_gs.line_width > 0.0 {
                                    stroke_gs.line_width *= rel_scale;
                                }
                                if let Some(ActivePattern::Tiling { obj_id, base_ctm }) =
                                    stroke_gs.stroke_pattern
                                {
                                    if let Some((expanded, post_fwd, alpha_mul)) =
                                        crate::path_emit::expand_stroke_to_fill_path(
                                            &pb, &stroke_gs, false,
                                        )
                                    {
                                        let mut fill_gs = stroke_gs.clone();
                                        fill_gs.ctm = post_fwd;
                                        fill_gs.fill_rgb = stroke_gs.stroke_rgb;
                                        fill_gs.fill_alpha =
                                            (stroke_gs.stroke_alpha * alpha_mul).clamp(0.0, 1.0);
                                        fill_gs.fill_pattern = stroke_gs.stroke_pattern;
                                        self.paint_tiling_pattern(
                                            obj_id, base_ctm, &expanded, false, &fill_gs, atlas,
                                            page,
                                        )?;
                                    }
                                } else {
                                    crate::path_emit::transduce_stroke_path_opts(
                                        &pb, &stroke_gs, atlas, page, false,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            if is_vert {
                let (w1y, _, _) = font.lookup_w2(width_code);
                let ty = (w1y as f64 / 1000.0) * fsize + tc + if is_space { tw } else { 0.0 };
                gs.text.tm = gs.text.tm.pre_concat(Affine2DF64::translate(0.0, ty));
            } else {
                let w0 = font.glyph_advance_1000(width_code) as f64;
                let tx = ((w0 / 1000.0) * fsize + tc + if is_space { tw } else { 0.0 }) * hscale;
                gs.text.tm = gs.text.tm.pre_concat(Affine2DF64::translate(tx, 0.0));
            }
        }

        Ok(())
    }

    fn draw_xobject(
        &self,
        name: &[u8],
        gs: &GraphicsState,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let cached_kind = self.xobject_kind_cache.borrow().get(name).copied();
        let kind = if let Some(k) = cached_kind {
            k
        } else {
            let resolved = if let Some((val, oid)) = self.lookup_resource(Atom::XOBJECT, name)
                && let Some(meta) = self.resolve_stream_meta(val)
            {
                let (subtype, oc_visible) = {
                    let dec = CodecStreamDecompressor;
                    let mut arena = self.arena.borrow_mut();
                    let mut cache = self.cache.borrow_mut();
                    let vis = arena.dict_get(meta.dict, Atom::OC).is_none_or(|oc_raw| {
                        self.oc
                            .is_oc_val_visible(self.doc, oc_raw, &mut arena, &mut cache, &dec)
                    });
                    let st = self
                        .doc
                        .dict_get_resolved(meta.dict, Atom::SUBTYPE, &mut arena, &mut cache, &dec)
                        .ok()
                        .flatten()
                        .and_then(RawVal::as_atom);
                    (st, vis)
                };
                match subtype {
                    Some(Atom::FORM) => {
                        if let Some(fid) = oid {
                            CachedXObjKind::Form {
                                oid: fid,
                                oc_visible,
                            }
                        } else {
                            CachedXObjKind::Missing
                        }
                    }
                    Some(Atom::IMAGE) => CachedXObjKind::Image {
                        meta,
                        oid,
                        oc_visible,
                    },
                    _ => CachedXObjKind::Missing,
                }
            } else {
                CachedXObjKind::Missing
            };
            self.xobject_kind_cache
                .borrow_mut()
                .insert(name.to_vec(), resolved);
            resolved
        };
        match kind {
            CachedXObjKind::Form { oid, oc_visible } => {
                if oc_visible {
                    self.render_form_obj(oid, None, gs, atlas, page)?;
                }
            }
            CachedXObjKind::Image {
                meta,
                oid,
                oc_visible,
            } => {
                if oc_visible {
                    #[cfg(not(target_arch = "wasm32"))]
                    let t_img = std::time::Instant::now();
                    self.render_image_obj(meta, oid, gs, atlas, page)?;
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        page.media_decode_ns = page
                            .media_decode_ns
                            .saturating_add(t_img.elapsed().as_nanos() as u64);
                    }
                }
            }
            CachedXObjKind::Missing => {}
        }
        Ok(())
    }

    fn draw_shading(
        &self,
        name: &[u8],
        gs: &GraphicsState,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let Some((val, sh_oid)) = self.lookup_resource(Atom::SHADING, name) else {
            return Ok(());
        };
        let sh_meta = self.resolve_stream_meta(val);
        let Some(sh_dict) = val.as_dict().or_else(|| sh_meta.map(|m| m.dict)) else {
            return Ok(());
        };
        let sh_type = {
            let dec = CodecStreamDecompressor;
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            self.doc
                .dict_get_resolved(sh_dict, Atom::SHADING_TYPE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(0)
        };
        if sh_type == 1 {
            // ISO 32000-1 Table 78: `/Background` applies only to shading patterns, never to `sh`.
            if let Some((paint_idx, fwd, dev_box)) =
                self.build_function_shading_type1_paint(sh_dict, gs.ctm, gs.scissor, false, page)
            {
                page.emit_shading_quad(
                    paint_idx,
                    fwd,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                );
            }
            return Ok(());
        }
        if matches!(sh_type, 4..=7) {
            if let Some(meta) = sh_meta
                && let Some((paint_idx, fwd, dev_box)) = self.build_mesh_shading_paint(
                    meta, sh_oid, sh_type, gs.ctm, gs.scissor, false, page,
                )
            {
                page.emit_shading_quad(
                    paint_idx,
                    fwd,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                );
            }
            return Ok(());
        }
        let Some(built) =
            self.build_axial_or_radial_shading(sh_dict, gs.ctm, gs.scissor, false, page)
        else {
            return Ok(());
        };
        match built {
            AxialRadialPaint::ExactImage {
                paint_idx,
                fwd_img,
                dev_box,
            } => {
                page.emit_shading_quad(
                    paint_idx,
                    fwd_img,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                );
            }
            AxialRadialPaint::Analytical { paint_idx, sh_bbox } => {
                let mut dev_box = RectF32::new(
                    gs.scissor.x0 as f32,
                    gs.scissor.y0 as f32,
                    gs.scissor.x1 as f32,
                    gs.scissor.y1 as f32,
                );
                if let Some(sb) = sh_bbox {
                    let r = RectF32::new(sb[0], sb[1], sb[2], sb[3]);
                    dev_box = dev_box.intersect(gs.ctm.transform_rect_f32(r));
                }
                page.emit_shading_quad(
                    paint_idx,
                    gs.ctm.to_f32(),
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                );
            }
        }
        Ok(())
    }

    fn resolve_pattern(
        &self,
        name: &[u8],
        is_stroke: bool,
        gs: &GraphicsState,
        page: &mut TransducedPage,
    ) -> Option<ActivePattern> {
        let (val, oid) = self.lookup_resource(Atom::PATTERN, name)?;
        let dict = val
            .as_dict()
            .or_else(|| self.resolve_stream_meta(val).map(|m| m.dict))?;
        let dec = CodecStreamDecompressor;
        let ptype = {
            let mut arena = self.arena.borrow_mut();
            let mut cache = self.cache.borrow_mut();
            self.doc
                .dict_get_resolved(dict, Atom::PATTERN_TYPE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)?
        };
        if ptype == 2 {
            let (sh_dict, sh_meta, sh_oid, sh_type) = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let sh_oid = arena
                    .dict_get(dict, Atom::SHADING)
                    .and_then(RawVal::as_ref)
                    .map(|r| r.obj_id());
                let sv = self
                    .doc
                    .dict_get_resolved(dict, Atom::SHADING, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()?;
                let meta = sv.as_stream_idx().and_then(|idx| arena.stream_meta(idx));
                let sd = sv.as_dict().or_else(|| meta.map(|m| m.dict))?;
                let st = self
                    .doc
                    .dict_get_resolved(sd, Atom::SHADING_TYPE, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(0);
                (sd, meta, sh_oid, st)
            };
            let mat_v = self.read_f32_vec(dict, Atom::MATRIX);
            let pmat = if mat_v.len() >= 6 {
                Affine2DF64::new(
                    mat_v[0] as f64,
                    mat_v[1] as f64,
                    mat_v[2] as f64,
                    mat_v[3] as f64,
                    mat_v[4] as f64,
                    mat_v[5] as f64,
                )
            } else {
                Affine2DF64::IDENTITY
            };
            let pat_ctm = self.page_base_ctm.get().pre_concat(pmat);

            if sh_type == 1 {
                let full_sc = ScissorRect::full(page.page_width_px(), page.page_height_px());
                let Some((paint_idx, fwd_img, _)) =
                    self.build_function_shading_type1_paint(sh_dict, pat_ctm, full_sc, true, page)
                else {
                    return Some(ActivePattern::Empty);
                };
                let inv = TransformEntry::from_forward_affine(fwd_img)
                    .unwrap_or(TransformEntry::IDENTITY);
                let shading_ctm_idx = page.push_transform(inv);
                return Some(ActivePattern::Shading {
                    paint_idx,
                    shading_ctm_idx,
                    sh_bbox: None,
                });
            }
            if matches!(sh_type, 4..=7) {
                let Some(meta) = sh_meta else {
                    return Some(ActivePattern::Empty);
                };
                let full_sc = ScissorRect::full(page.page_width_px(), page.page_height_px());
                let Some((paint_idx, fwd_img, _)) = self
                    .build_mesh_shading_paint(meta, sh_oid, sh_type, pat_ctm, full_sc, true, page)
                else {
                    return Some(ActivePattern::Empty);
                };
                let inv = TransformEntry::from_forward_affine(fwd_img)
                    .unwrap_or(TransformEntry::IDENTITY);
                let shading_ctm_idx = page.push_transform(inv);
                return Some(ActivePattern::Shading {
                    paint_idx,
                    shading_ctm_idx,
                    sh_bbox: None,
                });
            }

            let full_sc = ScissorRect::full(page.page_width_px(), page.page_height_px());
            let Some(built) =
                self.build_axial_or_radial_shading(sh_dict, pat_ctm, full_sc, true, page)
            else {
                return Some(ActivePattern::Empty);
            };
            match built {
                AxialRadialPaint::ExactImage {
                    paint_idx, fwd_img, ..
                } => {
                    let inv = TransformEntry::from_forward_affine(fwd_img)
                        .unwrap_or(TransformEntry::IDENTITY);
                    let shading_ctm_idx = page.push_transform(inv);
                    return Some(ActivePattern::Shading {
                        paint_idx,
                        shading_ctm_idx,
                        sh_bbox: None,
                    });
                }
                AxialRadialPaint::Analytical { paint_idx, sh_bbox } => {
                    let fwd = pat_ctm.to_f32();
                    let inv = TransformEntry::from_forward_affine(fwd)
                        .or_else(|| TransformEntry::from_forward_affine(gs.ctm.to_f32()))
                        .unwrap_or(TransformEntry::IDENTITY);
                    let shading_ctm_idx = page.push_transform(inv);
                    return Some(ActivePattern::Shading {
                        paint_idx,
                        shading_ctm_idx,
                        sh_bbox,
                    });
                }
            }
        }
        if ptype == 1
            && let Some(pid) = oid
        {
            if self.depth >= self.doc.limits.max_nesting_depth || self.active_forms.contains(&pid) {
                return None;
            }
            let mat_v = self.read_f64_vec(dict, Atom::MATRIX, 6);
            let pat_mat = if mat_v.len() >= 6 {
                Affine2DF64::new(mat_v[0], mat_v[1], mat_v[2], mat_v[3], mat_v[4], mat_v[5])
            } else {
                Affine2DF64::IDENTITY
            };
            let bbox_v = self.read_f32_vec_capped(dict, Atom::BBOX, 4);
            let bbox = if bbox_v.len() >= 4 {
                RectF32::new(bbox_v[0], bbox_v[1], bbox_v[2], bbox_v[3]).normalized()
            } else {
                return Some(ActivePattern::Tiling {
                    obj_id: pid.0,
                    base_ctm: self.page_base_ctm.get(),
                });
            };
            if bbox.is_empty() {
                return Some(ActivePattern::Empty);
            }
            let (x_step, y_step, paint_type) = {
                let mut arena = self.arena.borrow_mut();
                let mut cache = self.cache.borrow_mut();
                let xs = self
                    .doc
                    .dict_get_resolved(dict, Atom::X_STEP, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_f64)
                    .map(f64::abs)
                    .filter(|&v| v.is_finite() && v > 1e-6)
                    .unwrap_or_else(|| (bbox.width() as f64).max(1.0));
                let ys = self
                    .doc
                    .dict_get_resolved(dict, Atom::Y_STEP, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_f64)
                    .map(f64::abs)
                    .filter(|&v| v.is_finite() && v > 1e-6)
                    .unwrap_or_else(|| (bbox.height() as f64).max(1.0));
                let pt = self
                    .doc
                    .dict_get_resolved(dict, Atom::PAINT_TYPE, &mut arena, &mut cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
                    .unwrap_or(1);
                (xs, ys, pt)
            };
            let pat_to_dev = self.page_base_ctm.get().pre_concat(pat_mat);
            let raw_scale = pat_to_dev.max_singular_value();
            if !raw_scale.is_finite() || raw_scale < 1e-18 {
                return None;
            }
            let cell_px_x = (pat_to_dev.0[0] * x_step).hypot(pat_to_dev.0[1] * x_step);
            let cell_px_y = (pat_to_dev.0[2] * y_step).hypot(pat_to_dev.0[3] * y_step);
            let max_cell_px = cell_px_x.max(cell_px_y);

            // Regime 1: Sub-pixel tiling pattern (`<= 0.5` true screen px, or `<= 64 px` during
            // bottom-up recursive cell-average integration): compute exact area-weighted straight
            // RGBA8 average once via 128×128 rasterization and memoize.
            let effective_cell_px = if self.pattern_for_avg {
                max_cell_px
            } else {
                max_cell_px * self.pattern_screen_scale
            };
            let avg_threshold = if self.pattern_for_avg { 64.0 } else { 0.5 };
            if effective_cell_px <= avg_threshold {
                let base_rgb = if is_stroke {
                    gs.stroke_rgb
                } else {
                    gs.fill_rgb
                };
                if let Some(avg_rgba) = self.compute_pattern_avg_color(
                    pid,
                    paint_type == 1,
                    x_step,
                    y_step,
                    bbox,
                    base_rgb,
                ) {
                    return Some(ActivePattern::SolidAvg(avg_rgba));
                }
            }
            return Some(ActivePattern::Tiling {
                obj_id: pid.0,
                base_ctm: self.page_base_ctm.get(),
            });
        }
        None
    }

    fn paint_tiling_pattern(
        &self,
        pat_obj_id: u32,
        pat_base_ctm: Affine2DF64,
        path: &crate::path_emit::TransducePathBuilder,
        even_odd: bool,
        gs: &GraphicsState,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        if path.is_empty() || gs.scissor.is_empty() {
            return Ok(());
        }
        // Regime 2: Oversized tiling pattern (`max_cell_px > 256 px` and `<= 64` visible cells):
        // inline visible cells directly at full vector resolution without rasterizing into a periodic bitmap.
        'inline_tiling: {
            if self.depth >= self.doc.limits.max_nesting_depth {
                break 'inline_tiling;
            }
            let pid = ObjId(pat_obj_id);
            if self.active_forms.contains(&pid) {
                break 'inline_tiling;
            }
            let dec = CodecStreamDecompressor;
            let child_bump = Bump::new();
            let mut ca = ParseArena::new(&child_bump);
            let mut cc = ObjStmCache::new();
            let Ok(obj) = self.doc.load_object(pid, &mut ca, &mut cc, &dec) else {
                break 'inline_tiling;
            };
            let Some(idx) = obj.as_stream_idx() else {
                break 'inline_tiling;
            };
            let Some(pat_meta) = ca.stream_meta(idx) else {
                break 'inline_tiling;
            };
            let read_f64_arr = |k: Atom, a: &mut ParseArena<'_>, c: &mut ObjStmCache| -> Vec<f64> {
                self.doc
                    .dict_get_resolved(pat_meta.dict, k, a, c, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_array)
                    .map(|ar| {
                        let sl = a.array_slice(ar).to_vec();
                        sl.into_iter()
                            .filter_map(|v| {
                                self.doc
                                    .resolve(v, a, c, &dec)
                                    .ok()
                                    .and_then(RawVal::as_f64)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let bbox_v = read_f64_arr(Atom::BBOX, &mut ca, &mut cc);
            let bbox = if bbox_v.len() >= 4 {
                RectF32::new(
                    bbox_v[0] as f32,
                    bbox_v[1] as f32,
                    bbox_v[2] as f32,
                    bbox_v[3] as f32,
                )
                .normalized()
            } else {
                break 'inline_tiling;
            };
            if bbox.is_empty() {
                return Ok(());
            }
            let mat_v = read_f64_arr(Atom::MATRIX, &mut ca, &mut cc);
            let pat_mat = if mat_v.len() >= 6 {
                Affine2DF64::new(mat_v[0], mat_v[1], mat_v[2], mat_v[3], mat_v[4], mat_v[5])
            } else {
                Affine2DF64::IDENTITY
            };
            let x_step = self
                .doc
                .dict_get_resolved(pat_meta.dict, Atom::X_STEP, &mut ca, &mut cc, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_f64)
                .map(f64::abs)
                .filter(|&v| v.is_finite() && v > 1e-6)
                .unwrap_or_else(|| (bbox.width() as f64).max(1.0));
            let y_step = self
                .doc
                .dict_get_resolved(pat_meta.dict, Atom::Y_STEP, &mut ca, &mut cc, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_f64)
                .map(f64::abs)
                .filter(|&v| v.is_finite() && v > 1e-6)
                .unwrap_or_else(|| (bbox.height() as f64).max(1.0));

            let pat_to_dev = pat_base_ctm.pre_concat(pat_mat);
            let Some(dev_to_pat) = pat_to_dev.inverse() else {
                break 'inline_tiling;
            };
            let cell_px_x = (pat_to_dev.0[0] * x_step).hypot(pat_to_dev.0[1] * x_step);
            let cell_px_y = (pat_to_dev.0[2] * y_step).hypot(pat_to_dev.0[3] * y_step);
            let max_cell_px = cell_px_x.max(cell_px_y);
            let min_cell_px = cell_px_x.min(cell_px_y);
            if !(!self.pattern_for_avg && max_cell_px > 256.0 && min_cell_px > 4.0) {
                break 'inline_tiling;
            }

            // Fast path 1: single user-space rectangle covering all 4 corners of `gs.scissor`
            // under any CTM (including deeply rotated/zoomed patterns) requires no clip.
            let covers_full_scissor = if let Some([x, y, w, h]) = path.try_single_rect()
                && let Some(inv_ctm) = gs.ctm.inverse()
            {
                let rx0 = x.min(x + w);
                let rx1 = x.max(x + w);
                let ry0 = y.min(y + h);
                let ry1 = y.max(y + h);
                let sc = gs.scissor;
                let sc_corners = [
                    (sc.x0 as f64, sc.y0 as f64),
                    (sc.x1 as f64, sc.y0 as f64),
                    (sc.x1 as f64, sc.y1 as f64),
                    (sc.x0 as f64, sc.y1 as f64),
                ];
                sc_corners.iter().all(|&(cx, cy)| {
                    let (ux, uy) = inv_ctm.transform_point(cx, cy);
                    ux >= rx0 - 1e-6 && ux <= rx1 + 1e-6 && uy >= ry0 - 1e-6 && uy <= ry1 + 1e-6
                })
            } else {
                false
            };

            let (target_scissor, pushed_target_clip) = if covers_full_scissor {
                (gs.scissor, false)
            } else if let Some([x, y, w, h]) = path.try_single_rect()
                && gs.ctm.is_axis_aligned()
            {
                let p0 = gs.ctm.transform_point(x, y);
                let p1 = gs.ctm.transform_point(x + w, y + h);
                let x0_f = p0.0.min(p1.0);
                let y0_f = p0.1.min(p1.1);
                let x1_f = p0.0.max(p1.0);
                let y1_f = p0.1.max(p1.1);
                let pw = page.page_width_px() as f64;
                let ph = page.page_height_px() as f64;
                let sc = gs.scissor.intersect(ScissorRect {
                    x0: x0_f.floor().clamp(0.0, pw) as u16,
                    y0: y0_f.floor().clamp(0.0, ph) as u16,
                    x1: x1_f.ceil().clamp(0.0, pw) as u16,
                    y1: y1_f.ceil().clamp(0.0, ph) as u16,
                });
                (sc, false)
            } else if !path.has_curves
                && (gs.ctm.max_singular_value() > 1e3 || path.els.len() <= 32)
            {
                // Exact `f64` Sutherland-Hodgman polygon clip against viewport: preserves full
                // precision even at extreme zoom factors without `f32`/`f16` overflow.
                let clip_bounds = [
                    gs.scissor.x0 as f64 - 8.0,
                    gs.scissor.y0 as f64 - 8.0,
                    gs.scissor.x1 as f64 + 8.0,
                    gs.scissor.y1 as f64 + 8.0,
                ];
                let Some((d_verbs, d_coords, dev_box)) =
                    crate::path_emit::elements_to_device_path_clipped_f64(
                        &path.els,
                        gs.ctm,
                        clip_bounds,
                    )
                else {
                    return Ok(());
                };
                let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
                let sc = gs.scissor.intersect(ScissorRect {
                    x0: b[0],
                    y0: b[1],
                    x1: b[2],
                    y1: b[3],
                });
                if sc.is_empty() {
                    return Ok(());
                }
                let next_clip = gs.clip_pushes_in_frame.saturating_add(1);
                if !page.emit_clip_direct_path(
                    d_verbs, d_coords, dev_box, gs.scissor, even_odd, next_clip,
                ) {
                    return Ok(());
                }
                (sc, true)
            } else if let Some((origin, verbs, coords, h)) =
                crate::path_emit::normalize_and_hash_path(&path.els)
                && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
            {
                let fwd = gs
                    .ctm
                    .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
                    .to_f32();
                let dev_box = fwd
                    .transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3]));
                let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
                let sc = gs.scissor.intersect(ScissorRect {
                    x0: b[0],
                    y0: b[1],
                    x1: b[2],
                    y1: b[3],
                });
                if sc.is_empty() {
                    return Ok(());
                }
                let next_clip = gs.clip_pushes_in_frame.saturating_add(1);
                if !page.emit_clip_push(header_idx, bbox_em, fwd, gs.scissor, even_odd, next_clip) {
                    return Ok(());
                }
                (sc, true)
            } else if let Some((d_verbs, d_coords, dev_box)) =
                crate::path_emit::elements_to_device_path(&path.els, gs.ctm)
            {
                let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
                let sc = gs.scissor.intersect(ScissorRect {
                    x0: b[0],
                    y0: b[1],
                    x1: b[2],
                    y1: b[3],
                });
                if sc.is_empty() {
                    return Ok(());
                }
                let next_clip = gs.clip_pushes_in_frame.saturating_add(1);
                if !page.emit_clip_direct_path(
                    d_verbs, d_coords, dev_box, gs.scissor, even_odd, next_clip,
                ) {
                    return Ok(());
                }
                (sc, true)
            } else {
                return Ok(());
            };

            if target_scissor.is_empty() {
                if pushed_target_clip {
                    page.emit_clip_pop(gs.scissor, gs.clip_pushes_in_frame.saturating_add(1));
                }
                return Ok(());
            }
            {
                let mut visits = self.inline_tiling_visits.borrow_mut();
                let count = visits.entry(pat_obj_id).or_insert(0);
                *count = count.saturating_add(1);
                if self.depth >= 1 && *count > 64 {
                    if pushed_target_clip {
                        page.emit_clip_pop(gs.scissor, gs.clip_pushes_in_frame.saturating_add(1));
                    }
                    if max_cell_px > 4096.0 {
                        return Ok(());
                    }
                    break 'inline_tiling;
                }
            }

            let corners = [
                (target_scissor.x0 as f64, target_scissor.y0 as f64),
                (target_scissor.x1 as f64, target_scissor.y0 as f64),
                (target_scissor.x1 as f64, target_scissor.y1 as f64),
                (target_scissor.x0 as f64, target_scissor.y1 as f64),
            ];
            let mut px_min = f64::INFINITY;
            let mut px_max = f64::NEG_INFINITY;
            let mut py_min = f64::INFINITY;
            let mut py_max = f64::NEG_INFINITY;
            for (cx, cy) in corners {
                let (px, py) = dev_to_pat.transform_point(cx, cy);
                px_min = px_min.min(px);
                px_max = px_max.max(px);
                py_min = py_min.min(py);
                py_max = py_max.max(py);
            }
            let kx0 = ((px_min - bbox.x1 as f64) / x_step).floor() as i64;
            let kx1 = ((px_max - bbox.x0 as f64) / x_step).ceil() as i64;
            let ky0 = ((py_min - bbox.y1 as f64) / y_step).floor() as i64;
            let ky1 = ((py_max - bbox.y0 as f64) / y_step).ceil() as i64;
            let n_cells = (kx1 - kx0 + 1)
                .max(0)
                .saturating_mul((ky1 - ky0 + 1).max(0));
            if n_cells > 64 {
                if pushed_target_clip {
                    page.emit_clip_pop(gs.scissor, gs.clip_pushes_in_frame.saturating_add(1));
                }
                break 'inline_tiling;
            }

            let paint_type = self
                .doc
                .dict_get_resolved(pat_meta.dict, Atom::PAINT_TYPE, &mut ca, &mut cc, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_i64)
                .unwrap_or(1);
            let pat_res = self
                .doc
                .dict_get_resolved(pat_meta.dict, Atom::RESOURCES, &mut ca, &mut cc, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_dict)
                .or_else(|| self.load_fallback_resources(&mut ca, &mut cc));

            let mut active_forms = self.active_forms.clone();
            active_forms.push(pid);
            let child_ctx = PageTransducerCtx {
                doc: self.doc,
                arena: RefCell::new(ca),
                cache: RefCell::new(cc),
                resources: pat_res,
                fallback_res_owner: Some((pid, false)),
                page_base_ctm: Cell::new(pat_to_dev),
                depth: self.depth + 1,
                active_forms,
                active_type3: self.active_type3.clone(),
                pattern_for_avg: self.pattern_for_avg,
                pattern_screen_scale: self.pattern_screen_scale,
                exact_blend_dag: self.exact_blend_dag,
                oc: Arc::clone(&self.oc),
                fonts: RefCell::new(self.fonts.borrow().clone()),
                font_name_map: RefCell::new(HashMap::new()),
                form_templates: RefCell::new(HashMap::new()),
                form_meta_cache: RefCell::new(HashMap::new()),
                image_cache: RefCell::new(HashMap::new()),
                doc_media_cache: self.doc_media_cache,
                cs_cache: RefCell::new(HashMap::new()),
                default_device_cs: RefCell::new(None),
                xobject_kind_cache: RefCell::new(HashMap::new()),
                smask_cache: std::rc::Rc::new(RefCell::new(HashMap::new())),
                tiling_cache: std::rc::Rc::clone(&self.tiling_cache),
                form_calls: std::rc::Rc::clone(&self.form_calls),
                ops_executed: std::rc::Rc::clone(&self.ops_executed),
                inline_tiling_visits: std::rc::Rc::clone(&self.inline_tiling_visits),
            };

            // Wrap in an isolated transparency group when outer fill_alpha < 1 or non-Normal blend!
            let need_group = gs.fill_alpha < 0.9999
                || gs.blend_mode != PdfBlendMode::Normal
                || gs.smask_idx.is_some();
            let grp_info = if need_group {
                let next_slot = gs.group_slot.saturating_add(1);
                let sc_rect = RectF32::new(
                    target_scissor.x0 as f32,
                    target_scissor.y0 as f32,
                    target_scissor.x1 as f32,
                    target_scissor.y1 as f32,
                );
                let sm_lum = gs.soft_mask.is_some_and(|(_, is_lum)| is_lum);
                page.emit_group_push_with_meta(
                    sc_rect,
                    target_scissor,
                    next_slot,
                    gs.group_slot,
                    true,
                    false,
                    gs.alpha_is_shape,
                    gs.smask_idx,
                    sm_lum,
                )
                .map(|(bb, gm_idx)| (next_slot, bb, gm_idx, sm_lum))
            } else {
                None
            };

            let effective_slot = grp_info.map(|(s, ..)| s).unwrap_or(gs.group_slot);
            let pw_f64 = page.page_width_px() as f64;
            let ph_f64 = page.page_height_px() as f64;
            let mut limit_err: Option<&'static str> = None;
            'cell_loop: for ky in ky0..=ky1 {
                let oy = ky as f64 * y_step;
                for kx in kx0..=kx1 {
                    let calls = self.form_calls.get().saturating_add(1);
                    self.form_calls.set(calls);
                    if calls > 100_000 {
                        limit_err = Some("max_pattern_invocations");
                        break 'cell_loop;
                    }
                    let ox = kx as f64 * x_step;
                    let cell_ctm = pat_to_dev.pre_concat(Affine2DF64::translate(ox, oy));
                    // Project `/BBox` corners in exact `f64` so deeply zoomed cells never suffer
                    // `f32` precision loss or overflow.
                    let c0 = cell_ctm.transform_point(bbox.x0 as f64, bbox.y0 as f64);
                    let c1 = cell_ctm.transform_point(bbox.x1 as f64, bbox.y0 as f64);
                    let c2 = cell_ctm.transform_point(bbox.x1 as f64, bbox.y1 as f64);
                    let c3 = cell_ctm.transform_point(bbox.x0 as f64, bbox.y1 as f64);
                    let bx0 = c0.0.min(c1.0).min(c2.0).min(c3.0);
                    let by0 = c0.1.min(c1.1).min(c2.1).min(c3.1);
                    let bx1 = c0.0.max(c1.0).max(c2.0).max(c3.0);
                    let by1 = c0.1.max(c1.1).max(c2.1).max(c3.1);
                    if bx1 <= target_scissor.x0 as f64
                        || bx0 >= target_scissor.x1 as f64
                        || by1 <= target_scissor.y0 as f64
                        || by0 >= target_scissor.y1 as f64
                    {
                        continue;
                    }
                    let cell_sc = target_scissor.intersect(ScissorRect {
                        x0: bx0.floor().clamp(0.0, pw_f64) as u16,
                        y0: by0.floor().clamp(0.0, ph_f64) as u16,
                        x1: bx1.ceil().clamp(0.0, pw_f64) as u16,
                        y1: by1.ceil().clamp(0.0, ph_f64) as u16,
                    });
                    if cell_sc.is_empty() {
                        continue;
                    }
                    // ISO 32000-1 §8.7.3.1: Nested patterns inside cell `(kx, ky)` are anchored to
                    // this cell's coordinate system (`cell_ctm`), NOT the untranslated `pat_to_dev`!
                    child_ctx.page_base_ctm.set(cell_ctm);
                    let mut cell_gs = GraphicsState::initial(
                        cell_ctm,
                        page.page_width_px(),
                        page.page_height_px(),
                    );
                    cell_gs.scissor = cell_sc;
                    cell_gs.group_slot = effective_slot;
                    if paint_type == 2 {
                        cell_gs.fill_rgb = gs.fill_rgb;
                        cell_gs.stroke_rgb = gs.fill_rgb;
                        cell_gs.ignore_color_ops = true;
                    }
                    let mut st = StreamTransduceState::new(cell_gs);
                    let cell_res = stream_content_meta_into_page(
                        self.doc,
                        pat_meta,
                        Some(pid),
                        &mut st,
                        &child_ctx,
                        atlas,
                        page,
                    );
                    st.finish(page);
                    if let Err(PdfError::LimitExceeded(msg)) = cell_res {
                        limit_err = Some(msg);
                        break 'cell_loop;
                    }
                }
            }

            if let Some((slot, bb, gm_idx, sm_lum)) = grp_info {
                page.emit_group_pop_with_meta(
                    bb,
                    slot,
                    gs.group_slot,
                    gs.blend_mode,
                    gs.fill_alpha,
                    gm_idx,
                    gs.smask_idx.is_some(),
                    sm_lum,
                );
            }
            if pushed_target_clip {
                page.emit_clip_pop(gs.scissor, gs.clip_pushes_in_frame.saturating_add(1));
            }
            if let Some(msg) = limit_err {
                return Err(PdfError::LimitExceeded(msg));
            }
            return Ok(());
        }
        let Some(pat_data) = self.compile_tiling_pattern_data(pat_obj_id, pat_base_ctm, gs, atlas)
        else {
            return Ok(());
        };
        // Fast path: axis-aligned rectangle clip uses pure rectilinear ScissorRect!
        if let Some([x, y, w, h]) = path.try_single_rect()
            && gs.ctm.is_axis_aligned()
        {
            let p0 = gs.ctm.transform_point(x, y);
            let p1 = gs.ctm.transform_point(x + w, y + h);
            let dev_box = RectF32::new(
                p0.0.min(p1.0) as f32,
                p0.1.min(p1.1) as f32,
                p0.0.max(p1.0) as f32,
                p0.1.max(p1.1) as f32,
            );
            let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
            let sub_scissor = gs.scissor.intersect(ScissorRect {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            });
            if !sub_scissor.is_empty() {
                page.emit_tiling_pattern(
                    pat_data,
                    dev_box,
                    sub_scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                    None,
                    None,
                );
            }
            return Ok(());
        }

        // Exact `f64` Sutherland-Hodgman path mask for straight-line polygons (including holed
        // cutouts and high-zoom rotated cells), avoiding `f16` quantization and `f32` cancellation.
        if !path.has_curves && (gs.ctm.max_singular_value() > 1e3 || path.els.len() <= 32) {
            let clip_bounds = [
                gs.scissor.x0 as f64 - 8.0,
                gs.scissor.y0 as f64 - 8.0,
                gs.scissor.x1 as f64 + 8.0,
                gs.scissor.y1 as f64 + 8.0,
            ];
            if let Some((d_verbs, d_coords, dev_box)) =
                crate::path_emit::elements_to_device_path_clipped_f64(
                    &path.els,
                    gs.ctm,
                    clip_bounds,
                )
            {
                page.emit_tiling_pattern(
                    pat_data,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                    None,
                    Some((d_verbs, d_coords, even_odd)),
                );
            }
            return Ok(());
        }

        // General path: analytical `SlugShape` mask (or `DirectPath` fallback for mega-paths)!
        if let Some((origin, verbs, coords, h)) =
            crate::path_emit::normalize_and_hash_path(&path.els)
            && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
        {
            let fwd = gs
                .ctm
                .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
                .to_f32();
            let dev_box =
                fwd.transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3]));
            page.emit_tiling_pattern(
                pat_data,
                dev_box,
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                gs.fill_alpha,
                Some((header_idx, fwd, even_odd)),
                None,
            );
            return Ok(());
        }
        if let Some((d_verbs, d_coords, dev_box)) =
            crate::path_emit::elements_to_device_path(&path.els, gs.ctm)
        {
            page.emit_tiling_pattern(
                pat_data,
                dev_box,
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                gs.fill_alpha,
                None,
                Some((d_verbs, d_coords, even_odd)),
            );
        }
        Ok(())
    }

    fn draw_inline_image(
        &self,
        dict: &[(SmallVec<[u8; 16]>, TransduceOperand)],
        img_bytes: &[u8],
        gs: &GraphicsState,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let get_op = |k1: &[u8], k2: &[u8]| -> Option<&TransduceOperand> {
            dict.iter()
                .find(|(k, _)| k.as_slice() == k1 || k.as_slice() == k2)
                .map(|(_, v)| v)
        };
        let w_f = get_op(b"W", b"Width")
            .and_then(TransduceOperand::as_f64)
            .unwrap_or(0.0);
        let h_f = get_op(b"H", b"Height")
            .and_then(TransduceOperand::as_f64)
            .unwrap_or(0.0);
        if !w_f.is_finite()
            || !h_f.is_finite()
            || w_f < 1.0
            || h_f < 1.0
            || w_f > 65_536.0
            || h_f > 65_536.0
        {
            return Ok(());
        }
        let w = w_f as u32;
        let h = h_f as u32;
        if (w as u64).saturating_mul(h as u64) > 64 * 1024 * 1024 {
            return Ok(());
        }
        let is_mask = get_op(b"IM", b"ImageMask")
            .and_then(TransduceOperand::as_name)
            .is_some_and(|n| n == b"true");
        let bpc = get_op(b"BPC", b"BitsPerComponent")
            .and_then(TransduceOperand::as_f64)
            .map(|v| v as u8)
            .unwrap_or(if is_mask { 1 } else { 8 });
        let decode_arr: Vec<f32> = get_op(b"D", b"Decode")
            .and_then(|v| match v {
                TransduceOperand::Array(arr) => {
                    Some(arr.iter().filter_map(TransduceOperand::as_f32).collect())
                }
                _ => None,
            })
            .unwrap_or_default();
        let cs = if is_mask {
            ColorSpace::DeviceGray
        } else {
            let resolve_inline_cs = |name: &[u8]| -> ColorSpace {
                match name {
                    b"G" | b"DeviceGray" => self
                        .resolve_default_device_cs(0)
                        .unwrap_or(ColorSpace::DeviceGray),
                    b"CMYK" | b"DeviceCMYK" => self
                        .resolve_default_device_cs(2)
                        .unwrap_or(ColorSpace::DeviceCMYK),
                    b"RGB" | b"DeviceRGB" => self
                        .resolve_default_device_cs(1)
                        .unwrap_or(ColorSpace::DeviceRGB),
                    other => self
                        .resolve_color_space(other)
                        .unwrap_or(ColorSpace::DeviceRGB),
                }
            };
            match get_op(b"CS", b"ColorSpace") {
                Some(TransduceOperand::Name(n)) => resolve_inline_cs(n.as_slice()),
                Some(TransduceOperand::Array(arr)) if !arr.is_empty() => match arr[0].as_name() {
                    Some(b"I" | b"Indexed") if arr.len() >= 4 => {
                        let base = match arr[1].as_name() {
                            Some(other) => resolve_inline_cs(other),
                            None => resolve_inline_cs(b"DeviceRGB"),
                        };
                        let hival = arr[2].as_f64().unwrap_or(255.0).clamp(0.0, 255.0) as u8;
                        let lookup = arr[3].decode_pdf_bytes().unwrap_or_default();
                        ColorSpace::Indexed {
                            base: Box::new(base),
                            hival,
                            lookup,
                        }
                    }
                    Some(other) => resolve_inline_cs(other),
                    None => resolve_inline_cs(b"DeviceRGB"),
                },
                _ => resolve_inline_cs(b"DeviceRGB"),
            }
        };

        // Parse single or chained inline filters + `/DP` (`/DecodeParms`) for CCITT / Flate / LZW!
        let mut filter_names: SmallVec<[&[u8]; 4]> = SmallVec::new();
        if let Some(fop) = get_op(b"F", b"Filter") {
            match fop {
                TransduceOperand::Name(n) => filter_names.push(n.as_slice()),
                TransduceOperand::Array(arr) => {
                    for el in arr {
                        if let Some(n) = el.as_name() {
                            filter_names.push(n);
                        }
                    }
                }
                _ => {}
            }
        }
        type InlineDictEntries<'a> = &'a [(SmallVec<[u8; 16]>, TransduceOperand)];
        let dp_op = get_op(b"DP", b"DecodeParms");
        let dp_dict_for = |idx: usize| -> Option<InlineDictEntries<'_>> {
            match dp_op? {
                TransduceOperand::Dict(d) => Some(d.as_slice()),
                TransduceOperand::Array(arr) => arr.get(idx).and_then(|e| match e {
                    TransduceOperand::Dict(d) => Some(d.as_slice()),
                    _ => None,
                }),
                _ => None,
            }
        };

        let mut specs: Vec<FilterSpec> = Vec::with_capacity(filter_names.len());
        for (f_idx, fname) in filter_names.into_iter().enumerate() {
            let dp_dict = dp_dict_for(f_idx);
            let dp_get = |k1: &[u8], k2: &[u8]| -> Option<&TransduceOperand> {
                dp_dict?
                    .iter()
                    .find(|(dk, _)| dk.as_slice() == k1 || dk.as_slice() == k2)
                    .map(|(_, v)| v)
            };
            let kind = match fname {
                b"Fl" | b"FlateDecode" => Some(FilterKind::Flate),
                b"CCF" | b"CCITTFaxDecode" => Some(FilterKind::CcittFax),
                b"A85" | b"ASCII85Decode" => Some(FilterKind::Ascii85),
                b"AHx" | b"ASCIIHexDecode" => Some(FilterKind::AsciiHex),
                b"RL" | b"RunLengthDecode" => Some(FilterKind::RunLength),
                b"LZW" | b"LZWDecode" => Some(FilterKind::Lzw),
                b"DCT" | b"DCTDecode" => Some(FilterKind::Dct),
                other => lookup_static_atom(other).and_then(FilterKind::from_atom),
            };
            if let Some(k) = kind {
                let mut s = FilterSpec::simple(k);
                match k {
                    FilterKind::CcittFax => {
                        s.ccitt = CcittParams {
                            k: dp_get(b"K", b"K")
                                .and_then(TransduceOperand::as_f64)
                                .unwrap_or(0.0) as i32,
                            columns: dp_get(b"Columns", b"Columns")
                                .and_then(TransduceOperand::as_f64)
                                .map(|v| (v as usize).max(1))
                                .unwrap_or(w as usize),
                            rows: dp_get(b"Rows", b"Rows")
                                .and_then(TransduceOperand::as_f64)
                                .map(|v| v.max(0.0) as usize)
                                .unwrap_or(h as usize),
                            black_is_1: dp_get(b"BlackIs1", b"BlackIs1")
                                .and_then(TransduceOperand::as_name)
                                .is_some_and(|n| n == b"true"),
                            end_of_block: dp_get(b"EndOfBlock", b"EndOfBlock")
                                .and_then(TransduceOperand::as_name)
                                .map(|n| n != b"false")
                                .unwrap_or(true),
                            encoded_byte_align: dp_get(b"EncodedByteAlign", b"EncodedByteAlign")
                                .and_then(TransduceOperand::as_name)
                                .is_some_and(|n| n == b"true"),
                            ..Default::default()
                        };
                    }
                    FilterKind::Flate | FilterKind::Lzw => {
                        let pred = dp_get(b"Predictor", b"Predictor")
                            .and_then(TransduceOperand::as_f64)
                            .map(|v| v.max(0.0) as u32)
                            .unwrap_or(1);
                        if pred > 1 {
                            let colors = dp_get(b"Colors", b"Colors")
                                .and_then(TransduceOperand::as_f64)
                                .map(|v| (v.max(1.0) as u32).max(1))
                                .unwrap_or(cs.num_components().max(1) as u32);
                            let pred_bpc = dp_get(b"BPC", b"BitsPerComponent")
                                .and_then(TransduceOperand::as_f64)
                                .map(|v| (v as u32).clamp(1, 16))
                                .unwrap_or(bpc as u32);
                            let columns = dp_get(b"Columns", b"Columns")
                                .and_then(TransduceOperand::as_f64)
                                .map(|v| (v.max(1.0) as u32).max(1))
                                .unwrap_or(w);
                            s.predictor = PredictorConfig {
                                predictor: pred,
                                colors,
                                bits_per_component: pred_bpc,
                                columns,
                            };
                        }
                        if k == FilterKind::Lzw {
                            let ec = dp_get(b"EarlyChange", b"EarlyChange")
                                .and_then(TransduceOperand::as_f64)
                                .map(|v| v as i32 != 0)
                                .unwrap_or(true);
                            s.early_change = ec;
                        }
                    }
                    _ => {}
                }
                specs.push(s);
            }
        }
        let decoded = if specs.is_empty() {
            img_bytes.to_vec()
        } else {
            decode_filter_chain(img_bytes, &specs, None, self.doc.limits.max_stream_bytes)
                .unwrap_or_else(|_| img_bytes.to_vec())
        };
        let rgba =
            expand_samples_to_rgba8(&decoded, w, h, bpc, &cs, is_mask, &decode_arr, None, gs);
        let img_idx = page.push_image(TransducedImage::rgba8(w, h, rgba));
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, u32::from(is_mask)],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [w as f32, h as f32, 0.0, 0.0],
            params2: [
                gs.fill_rgb[0] * gs.fill_alpha,
                gs.fill_rgb[1] * gs.fill_alpha,
                gs.fill_rgb[2] * gs.fill_alpha,
                gs.fill_alpha,
            ],
        });
        page.emit_image_quad(
            img_idx,
            paint_idx,
            gs.ctm.to_f32(),
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            false,
            is_mask,
            gs.fill_alpha,
        );
        Ok(())
    }

    fn snapshot_parallel_text(&self) -> Option<Box<dyn TransduceResources + Send + Sync>> {
        let fonts = self.fonts.borrow();
        if fonts.iter().any(|f| f.type3.is_some()) {
            return None;
        }
        let map = self.font_name_map.borrow();
        Some(Box::new(ParallelFontTable {
            fonts: fonts.clone(),
            font_name_map: map.clone(),
        }))
    }
}

/// Lock-free `Send + Sync` read-only font snapshot used during parallel multi-chunk transduction.
struct ParallelFontTable {
    fonts: Vec<Arc<ResolvedFont>>,
    font_name_map: HashMap<Vec<u8>, u32>,
}

impl TransduceResources for ParallelFontTable {
    fn resolve_font(&self, name: &[u8]) -> Option<u32> {
        self.font_name_map.get(name).copied()
    }

    fn is_font_vertical(&self, font_id: u32) -> bool {
        self.fonts
            .get(font_id as usize)
            .is_some_and(|f| f.is_vertical)
    }

    fn emit_text_bytes(
        &self,
        font_id: u32,
        decoded_bytes: &[u8],
        gs: &mut GraphicsState,
        oc_hidden: bool,
        text_clip: &mut TextClipAccum,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> Result<()> {
        let Some(font) = self.fonts.get(font_id as usize) else {
            return Ok(());
        };
        let render_mode = gs.text.render_mode;
        let invisible = render_mode == 3;
        let fsize = gs.text.font_size as f64;
        let hscale = gs.text.horiz_scale as f64;
        let rise = gs.text.rise as f64;
        let tc = gs.text.char_spacing as f64;
        let tw = gs.text.word_spacing as f64;

        let fill_color = pack_fill_color(gs);
        let fill_is_none = matches!(gs.fill_pattern, Some(ActivePattern::Empty))
            || (gs.fill_pattern.is_none() && is_none_color_space(&gs.fill_cs));
        let stroke_is_none = matches!(gs.stroke_pattern, Some(ActivePattern::Empty))
            || (gs.stroke_pattern.is_none() && is_none_color_space(&gs.stroke_cs));
        let use_fill = matches!(render_mode, 0 | 2 | 4 | 6) && !fill_is_none;
        let use_stroke = matches!(render_mode, 1 | 2 | 5 | 6) && !stroke_is_none;
        let use_clip = matches!(render_mode, 4..=7);
        let eff_font_px = gs.ctm.pre_concat(gs.text.tm).max_singular_value()
            * fsize.abs()
            * hscale.abs().max(1.0);
        let subpixel_skip = !use_clip
            && eff_font_px < 0.12
            && (!use_stroke || (gs.line_width as f64) * gs.ctm.max_singular_value() < 0.12);
        let need_glyph = !oc_hidden && !subpixel_skip && (!invisible || use_clip);

        if !need_glyph
            && !font.is_vertical
            && font.custom_cmap.is_none()
            && !font.predefined_cmap.is_active()
            && !font.is_2byte
        {
            let mut total_tx = 0.0f64;
            for &b in decoded_bytes {
                let w0 = font.glyph_advance_1000(b as u16) as f64;
                total_tx +=
                    ((w0 / 1000.0) * fsize + tc + if b == 0x20 { tw } else { 0.0 }) * hscale;
            }
            if total_tx.abs() > 0.0 {
                gs.text.tm = gs.text.tm.pre_concat(Affine2DF64::translate(total_tx, 0.0));
            }
            return Ok(());
        }

        let mut i = 0usize;
        while i < decoded_bytes.len() {
            let (code, width_code, is_space, cmap_vert, step) =
                if let Some(ref cm) = font.custom_cmap {
                    let (cid, consumed) = cm.decode_next(&decoded_bytes[i..]);
                    let st = consumed.max(1);
                    (
                        cid,
                        cid,
                        st == 1 && decoded_bytes[i] == 0x20,
                        cm.wmode == 1,
                        st,
                    )
                } else if font.predefined_cmap.is_active() {
                    let (ch, w_code, consumed, is_sp) =
                        font.predefined_cmap.decode_next(&decoded_bytes[i..]);
                    let st = consumed.max(1);
                    (ch, w_code, is_sp, font.predefined_cmap.is_vertical(), st)
                } else if font.is_2byte {
                    if i + 1 < decoded_bytes.len() {
                        let c = u16::from_be_bytes([decoded_bytes[i], decoded_bytes[i + 1]]);
                        (c, c, false, false, 2)
                    } else {
                        let b = decoded_bytes[i];
                        (b as u16, b as u16, b == 0x20, false, 1)
                    }
                } else {
                    let b = decoded_bytes[i];
                    (b as u16, b as u16, b == 0x20, false, 1)
                };
            i += step;

            let is_vert = font.is_vertical || cmap_vert;
            let text_trm = gs.ctm.pre_concat(gs.text.tm).pre_concat(Affine2DF64::new(
                fsize * hscale,
                0.0,
                0.0,
                fsize,
                0.0,
                rise,
            ));
            let glyph_trm = if is_vert {
                let (_w1y, vx, vy) = font.lookup_w2(width_code);
                text_trm.pre_concat(Affine2DF64::translate(
                    -(vx as f64) / 1000.0,
                    -(vy as f64) / 1000.0,
                ))
            } else {
                text_trm
            };

            if need_glyph {
                let gid = font.loaded.map_char_code(code);
                if use_clip {
                    text_clip.active = true;
                    let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                    if !outline.is_empty() {
                        text_clip.append_glyph_outline(&outline.verbs, &outline.coords, glyph_trm);
                    }
                }
                let slug_entry: Option<(u32, [f32; 4])> = if use_fill || use_stroke {
                    match font.loaded.cached_contour_hash(gid) {
                        Some(None) => None,
                        Some(Some(h)) => atlas.get(h).or_else(|| {
                            let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                            if outline.is_empty() {
                                None
                            } else {
                                atlas.get_or_insert_outline(
                                    outline.contour_hash,
                                    &outline.verbs,
                                    &outline.coords,
                                )
                            }
                        }),
                        None => {
                            let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                            if outline.is_empty() {
                                None
                            } else {
                                atlas.get_or_insert_outline(
                                    outline.contour_hash,
                                    &outline.verbs,
                                    &outline.coords,
                                )
                            }
                        }
                    }
                } else {
                    None
                };

                if let Some((header_idx, bbox_em)) = slug_entry {
                    let fwd = glyph_trm.to_f32();
                    let same_color_opaque_bold = use_fill
                        && use_stroke
                        && gs.fill_pattern.is_none()
                        && gs.stroke_pattern.is_none()
                        && gs.fill_alpha >= 0.9999
                        && gs.stroke_alpha >= 0.9999
                        && gs.blend_mode == PdfBlendMode::Normal
                        && !gs.in_knockout_group
                        && fill_color == pack_stroke_color(gs);
                    let mut handled_bold = false;
                    if same_color_opaque_bold {
                        let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                        if !outline.is_empty() {
                            let mut pb = crate::path_emit::TransducePathBuilder::default();
                            let mut ci = 0usize;
                            for &v in &outline.verbs {
                                match v {
                                    0 if ci + 1 < outline.coords.len() => {
                                        pb.move_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                        );
                                        ci += 2;
                                    }
                                    1 if ci + 1 < outline.coords.len() => {
                                        pb.line_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                        );
                                        ci += 2;
                                    }
                                    2 if ci + 3 < outline.coords.len() => {
                                        pb.quad_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                            outline.coords[ci + 2] as f64,
                                            outline.coords[ci + 3] as f64,
                                        );
                                        ci += 4;
                                    }
                                    3 if ci + 5 < outline.coords.len() => {
                                        pb.curve_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                            outline.coords[ci + 2] as f64,
                                            outline.coords[ci + 3] as f64,
                                            outline.coords[ci + 4] as f64,
                                            outline.coords[ci + 5] as f64,
                                        );
                                        ci += 6;
                                    }
                                    4 => pb.close(),
                                    _ => {}
                                }
                            }
                            let mut stroke_gs = gs.clone();
                            let rel_scale = (gs.ctm.isotropic_scale()
                                / glyph_trm.isotropic_scale().max(1e-6))
                                as f32;
                            stroke_gs.ctm = glyph_trm;
                            if stroke_gs.line_width > 0.0 {
                                stroke_gs.line_width *= rel_scale;
                            }
                            handled_bold = crate::path_emit::transduce_glyph_fill_stroke_union(
                                &pb, &stroke_gs, fill_color, page,
                            );
                        }
                    }
                    if !handled_bold && use_fill {
                        page.emit_slug_shape(
                            header_idx,
                            bbox_em,
                            fwd,
                            gs.scissor,
                            gs.blend_mode,
                            gs.group_slot,
                            fill_color,
                            false,
                            false,
                            gs.fill_alpha,
                        );
                    }
                    if !handled_bold && use_stroke {
                        let outline = font.loaded.extract_outline(gid, fsize as f32, true);
                        if !outline.is_empty() {
                            let mut pb = crate::path_emit::TransducePathBuilder::default();
                            let mut ci = 0usize;
                            for &v in &outline.verbs {
                                match v {
                                    0 if ci + 1 < outline.coords.len() => {
                                        pb.move_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                        );
                                        ci += 2;
                                    }
                                    1 if ci + 1 < outline.coords.len() => {
                                        pb.line_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                        );
                                        ci += 2;
                                    }
                                    2 if ci + 3 < outline.coords.len() => {
                                        pb.quad_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                            outline.coords[ci + 2] as f64,
                                            outline.coords[ci + 3] as f64,
                                        );
                                        ci += 4;
                                    }
                                    3 if ci + 5 < outline.coords.len() => {
                                        pb.curve_to(
                                            outline.coords[ci] as f64,
                                            outline.coords[ci + 1] as f64,
                                            outline.coords[ci + 2] as f64,
                                            outline.coords[ci + 3] as f64,
                                            outline.coords[ci + 4] as f64,
                                            outline.coords[ci + 5] as f64,
                                        );
                                        ci += 6;
                                    }
                                    4 => pb.close(),
                                    _ => {}
                                }
                            }
                            let mut stroke_gs = gs.clone();
                            let rel_scale = (gs.ctm.isotropic_scale()
                                / glyph_trm.isotropic_scale().max(1e-6))
                                as f32;
                            stroke_gs.ctm = glyph_trm;
                            if stroke_gs.line_width > 0.0 {
                                stroke_gs.line_width *= rel_scale;
                            }
                            crate::path_emit::transduce_stroke_path_opts(
                                &pb, &stroke_gs, atlas, page, false,
                            );
                        }
                    }
                }
            }

            if is_vert {
                let (w1y, _, _) = font.lookup_w2(width_code);
                let ty = (w1y as f64 / 1000.0) * fsize + tc + if is_space { tw } else { 0.0 };
                gs.text.tm = gs.text.tm.pre_concat(Affine2DF64::translate(0.0, ty));
            } else {
                let w0 = font.glyph_advance_1000(width_code) as f64;
                let tx = ((w0 / 1000.0) * fsize + tc + if is_space { tw } else { 0.0 }) * hscale;
                gs.text.tm = gs.text.tm.pre_concat(Affine2DF64::translate(tx, 0.0));
            }
        }
        Ok(())
    }
}

/// Quantize a Form XObject's target pixel extent to a power-of-2 mip bucket in `[512, 2048]`,
/// ensuring cached isolated transparency groups retain high point-sample density while
/// collapsing exponential self-similar Form DAGs to O(depth).
#[inline]
fn quantize_form_mip(px: f64) -> u16 {
    let clamped = (px * 1.5).ceil().clamp(512.0, 2048.0) as u32;
    clamped.next_power_of_two().clamp(512, 2048) as u16
}

/// Hash caller-inherited stroke style (cap, join, miter, dash array & phase) for `/Form` caching.
#[inline]
fn hash_form_stroke_style(gs: &GraphicsState) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u32| {
        *h ^= v as u64;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, (gs.line_cap as u32) | ((gs.line_join as u32) << 8));
    mix(&mut h, gs.miter_limit.to_bits());
    mix(&mut h, gs.dash_phase.to_bits());
    mix(&mut h, gs.dash_array.len() as u32);
    for &d in &gs.dash_array {
        mix(&mut h, d.to_bits());
    }
    h
}

/// O(1)-RAM streaming POPCNT box-filter downsampler for large 1-bpc stencil `/ImageMask` streams.
fn stream_downsample_giant_1bit_mask(
    reader: &mut dyn std::io::Read,
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    invert: bool,
    fill_rgb: [f32; 3],
) -> Option<PageAlignedSlab<u8>> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let ow = out_w as usize;
    let oh = out_h as usize;
    if sw == 0 || sh == 0 || ow == 0 || oh == 0 {
        return None;
    }
    let row_bytes = sw.div_ceil(8);
    let mut row_buf = vec![0u8; row_bytes];
    let mut x_edges = Vec::with_capacity(ow + 1);
    for dx in 0..=ow {
        x_edges.push(((dx as u64 * sw as u64) / ow as u64) as usize);
    }
    let mut slab = PageAlignedSlab::<u8>::zeroed(ow * oh * 4);
    let dst = slab.as_mut_slice();
    let fr = fill_rgb[0].clamp(0.0, 1.0);
    let fg = fill_rgb[1].clamp(0.0, 1.0);
    let fb = fill_rgb[2].clamp(0.0, 1.0);
    let mut bin_ones = vec![0u64; ow];
    let mut bin_total = vec![0u64; ow];
    let pad_byte = if invert { 0x00 } else { 0xFF };

    let mut cur_sy = 0usize;
    let mut eof = false;
    for dy in 0..oh {
        let y0 = ((dy as u64 * sh as u64) / oh as u64) as usize;
        let y1 = ((((dy as u64 + 1) * sh as u64) / oh as u64) as usize)
            .max(y0 + 1)
            .min(sh);
        bin_ones.fill(0);
        bin_total.fill(0);
        while cur_sy < y1 && !eof {
            let mut filled = 0usize;
            while filled < row_bytes {
                match reader.read(&mut row_buf[filled..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        eof = true;
                        break;
                    }
                }
            }
            if filled < row_bytes {
                row_buf[filled..].fill(pad_byte);
            }
            if cur_sy >= y0 {
                for dx in 0..ow {
                    let x0 = x_edges[dx];
                    let x1 = x_edges[dx + 1].max(x0 + 1).min(sw);
                    let mut ones = 0u64;
                    let mut x = x0;
                    while x < x1 && (x & 7) != 0 {
                        let byte = row_buf[x >> 3];
                        ones += ((byte >> (7 - (x & 7))) & 1) as u64;
                        x += 1;
                    }
                    let b0 = x >> 3;
                    let b1 = x1 >> 3;
                    if b1 > b0 {
                        for &byte in &row_buf[b0..b1] {
                            ones += byte.count_ones() as u64;
                        }
                        x = b1 << 3;
                    }
                    while x < x1 {
                        let byte = row_buf[x >> 3];
                        ones += ((byte >> (7 - (x & 7))) & 1) as u64;
                        x += 1;
                    }
                    bin_ones[dx] += ones;
                    bin_total[dx] += (x1 - x0) as u64;
                }
            }
            cur_sy += 1;
        }
        let dst_row = &mut dst[dy * ow * 4..(dy + 1) * ow * 4];
        for (dx, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let total = bin_total[dx];
            if total == 0 {
                *px = [0, 0, 0, 0];
                continue;
            }
            let painted = if invert {
                bin_ones[dx]
            } else {
                total - bin_ones[dx]
            };
            let cov = (painted as f32) / (total as f32);
            let a = (cov * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            if a == 0 {
                *px = [0, 0, 0, 0];
            } else {
                let r = (fr * cov * 255.0 + 0.5).clamp(0.0, a as f32) as u8;
                let g = (fg * cov * 255.0 + 0.5).clamp(0.0, a as f32) as u8;
                let b = (fb * cov * 255.0 + 0.5).clamp(0.0, a as f32) as u8;
                *px = [r, g, b, a];
            }
        }
    }
    Some(slab)
}

/// Hash caller-inherited fill/stroke/text attributes for Form XObject DAG raster memoization.
#[inline]
fn hash_form_state(gs: &GraphicsState, page_tag: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u32| {
        *h ^= v as u64;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for &c in &gs.fill_rgb {
        mix(&mut h, c.to_bits());
    }
    for &c in &gs.stroke_rgb {
        mix(&mut h, c.to_bits());
    }
    mix(&mut h, gs.line_width.to_bits());
    mix(&mut h, (gs.line_cap as u32) | ((gs.line_join as u32) << 8));
    mix(&mut h, gs.miter_limit.to_bits());
    mix(&mut h, gs.dash_phase.to_bits());
    for &d in &gs.dash_array {
        mix(&mut h, d.to_bits());
    }
    if let Some(fid) = gs.text.font_id {
        mix(&mut h, page_tag);
        mix(&mut h, fid);
        mix(&mut h, gs.text.font_size.to_bits());
        mix(&mut h, gs.text.char_spacing.to_bits());
        mix(&mut h, gs.text.word_spacing.to_bits());
        mix(&mut h, gs.text.horiz_scale.to_bits());
        mix(&mut h, gs.text.rise.to_bits());
        mix(&mut h, gs.text.render_mode as u32);
    }
    if h == 0 { 1 } else { h }
}

/// Exact destination pixel-grid O(1)-RAM streaming box-filter downsampler for upright axis-aligned
/// multi-gigapixel 8-bit images.
///
/// Integrates exact fractional source intervals directly onto integer destination pixels
/// `[ix0..ix1] x [iy0..iy1]` and emits exact fractional edge coverage in premultiplied RGBA8,
/// eliminating double-box-filtering blur and fractional border aliasing!
#[allow(clippy::too_many_arguments)]
fn stream_downsample_giant_8bit_to_grid(
    raw_compressed: &[u8],
    is_flate: bool,
    parms: &pedefeitor_parse::PredictorParams,
    src_w: u32,
    src_h: u32,
    dest_rect: [f64; 4], // [dx0, dy0, dx1, dy1] in device pixels
    int_rect: [i32; 4],  // [ix0, iy0, ix1, iy1] clipped integer pixels
    cs: &ColorSpace,
    decode: &[f32],
    max_ps_steps: u32,
) -> Option<PageAlignedSlab<u8>> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let [dx0, dy0, dx1, dy1] = dest_rect;
    let [ix0, iy0, ix1, iy1] = int_rect;
    let ow = (ix1 - ix0).max(0) as usize;
    let oh = (iy1 - iy0).max(0) as usize;
    if ow == 0 || oh == 0 || sw == 0 || sh == 0 {
        return None;
    }
    let dw = (dx1 - dx0).max(1e-9);
    let dh = (dy1 - dy0).max(1e-9);
    let nc = cs.num_components().max(1);
    let row_bytes = sw.checked_mul(nc)?;
    let pred_cfg = PredictorConfig {
        predictor: parms.predictor.max(1),
        colors: if parms.predictor >= 2 && parms.colors <= 1 {
            nc as u32
        } else {
            parms.colors.max(1)
        },
        bits_per_component: parms.bits_per_component.max(8),
        columns: if parms.predictor >= 2 && parms.columns <= 1 {
            src_w
        } else {
            parms.columns.max(1)
        },
    };
    let mode = if is_flate {
        StreamFilterMode::Flate
    } else {
        StreamFilterMode::Raw
    };
    let max_out_bytes = (sw as u64)
        .saturating_mul(sh as u64)
        .saturating_mul(nc as u64)
        .saturating_add(4096);
    let mut row_reader =
        StreamingImageRowReader::new(raw_compressed, mode, pred_cfg, row_bytes, max_out_bytes);

    let is_identity_decode = decode.is_empty()
        || (decode.len() >= nc * 2
            && (0..nc).all(|c| {
                (decode[c * 2] - 0.0).abs() < 1e-5 && (decode[c * 2 + 1] - 1.0).abs() < 1e-5
            }));
    let indexed_lut: Option<[[f32; 3]; 256]> = if matches!(cs, ColorSpace::Indexed { .. }) {
        let mut lut = [[0.0f32; 3]; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = if decode.len() >= 2 {
                decode[0] + (i as f32 / 255.0) * (decode[1] - decode[0])
            } else {
                i as f32
            };
            let rgb = cs.to_srgb(&[v], max_ps_steps);
            *slot = [rgb[0] * 255.0, rgb[1] * 255.0, rgb[2] * 255.0];
        }
        Some(lut)
    } else {
        None
    };

    struct GridColSpan {
        x_start: usize,
        x_end: usize,
        w_left: f64,
        w_right: f64,
        inv_width: f64,
        cov_x: f64,
    }
    let mut col_spans = Vec::with_capacity(ow);
    for col in 0..ow {
        let px0 = (ix0 + col as i32) as f64;
        let px1 = px0 + 1.0;
        let cov_x = (px1.min(dx1) - px0.max(dx0)).clamp(0.0, 1.0);
        let tx0 = (((px0.max(dx0) - dx0) / dw) * sw as f64).clamp(0.0, sw as f64);
        let tx1 = (((px1.min(dx1) - dx0) / dw) * sw as f64).clamp(tx0, sw as f64);
        let xs = (tx0.floor() as usize).min(sw - 1);
        let xe = (tx1.ceil() as usize).clamp(xs + 1, sw);
        let span_w = (tx1 - tx0).max(1e-12);
        let wl = ((xs + 1) as f64 - tx0).min(span_w).max(0.0);
        let wr = if xe > xs + 1 {
            (tx1 - (xe - 1) as f64).min(span_w).max(0.0)
        } else {
            0.0
        };
        col_spans.push(GridColSpan {
            x_start: xs,
            x_end: xe,
            w_left: wl,
            w_right: wr,
            inv_width: 1.0 / span_w,
            cov_x,
        });
    }

    let mut row_ty0 = Vec::with_capacity(oh);
    let mut row_ty1 = Vec::with_capacity(oh);
    let mut row_cov_y = Vec::with_capacity(oh);
    for row in 0..oh {
        let py0 = (iy0 + row as i32) as f64;
        let py1 = py0 + 1.0;
        let cy = (py1.min(dy1) - py0.max(dy0)).clamp(0.0, 1.0);
        let ty0 = (((py0.max(dy0) - dy0) / dh) * sh as f64).clamp(0.0, sh as f64);
        let ty1 = (((py1.min(dy1) - dy0) / dh) * sh as f64).clamp(ty0, sh as f64);
        row_ty0.push(ty0);
        row_ty1.push(ty1);
        row_cov_y.push(cy);
    }

    let fast_rgb = matches!(cs, ColorSpace::DeviceRGB) && is_identity_decode && nc == 3;
    let fast_gray = matches!(cs, ColorSpace::DeviceGray) && is_identity_decode && nc == 1;
    let fast_cmyk = matches!(cs, ColorSpace::DeviceCMYK) && is_identity_decode && nc == 4;

    // Zero-copy parallel path for medium PNG-predicted (`Sub`/`None`, zero vertical dependency)
    // RGB/Gray images: runs before allocating `StreamingImageRowReader`, indexes parallel DEFLATE
    // chunks directly with zero full-image copy, and reuses per-thread accumulators.
    #[cfg(not(target_arch = "wasm32"))]
    if is_flate
        && (10..=15).contains(&parms.predictor)
        && (fast_rgb || fast_gray)
        && (row_bytes + 1).saturating_mul(sh) <= 64 * 1024 * 1024
        && oh >= 64
    {
        let stride = row_bytes + 1;
        let expected_len = stride * sh;
        let par_inflated = if expected_len >= 8 * 1024 * 1024 && raw_compressed.len() >= 64 * 1024 {
            decompress_zlib_parallel_high_ratio(raw_compressed, expected_len, expected_len + 4096)
                .ok()
                .flatten()
        } else {
            None
        };
        let dec_single: Vec<u8>;
        let mut chunk_slices: SmallVec<[&[u8]; 16]> = SmallVec::new();
        let mut chunk_ends: SmallVec<[usize; 16]> = SmallVec::new();
        let mut total_dec = 0usize;
        if let Some(ref pi) = par_inflated {
            for ch in &pi.chunks {
                let sl = ch.as_slice();
                if !sl.is_empty() {
                    total_dec += sl.len();
                    chunk_slices.push(sl);
                    chunk_ends.push(total_dec);
                }
            }
        } else if let Ok(v) = decode_flate(raw_compressed, Some(expected_len), expected_len + 4096)
        {
            dec_single = v;
            total_dec = dec_single.len();
            if total_dec >= stride {
                chunk_slices.push(dec_single.as_slice());
                chunk_ends.push(total_dec);
            }
        }
        if total_dec >= stride && !chunk_slices.is_empty() {
            let avail_rows = (total_dec / stride).min(sh);
            // Helper to read a single filter byte at byte offset `off` across chunk slices.
            let byte_at = |off: usize| -> u8 {
                let mut prev_end = 0usize;
                for (i, &end) in chunk_ends.iter().enumerate() {
                    if off < end {
                        return chunk_slices[i][off - prev_end];
                    }
                    prev_end = end;
                }
                255
            };
            let all_indep = (0..avail_rows).all(|r| byte_at(r * stride) <= 1);
            if all_indep && avail_rows >= 1 {
                let mut out = PageAlignedSlab::<u8>::for_overwrite(ow * oh * 4);
                let dst = out.as_mut_slice();
                let bpp = nc;
                let cs_ref = chunk_slices.as_slice();
                let ce_ref = chunk_ends.as_slice();
                use rayon::prelude::*;
                pedefeitor_core::EnginePools::global().install_primary(|| {
                    dst.par_chunks_exact_mut(ow * 4).enumerate().for_each_init(
                        || {
                            (
                                vec![0u8; row_bytes],
                                vec![0u8; stride],
                                vec![0.0f32; ow],
                                vec![0.0f32; ow],
                                vec![0.0f32; ow],
                            )
                        },
                        |(cur_row, cross_buf, acc_r, acc_g, acc_b), (dy, dst_row)| {
                            let cov_y = row_cov_y[dy];
                            let ty0 = row_ty0[dy];
                            let ty1 = row_ty1[dy];
                            let sy_lo = (ty0.floor() as usize).min(avail_rows.saturating_sub(1));
                            let sy_hi = (ty1.ceil() as usize).clamp(sy_lo + 1, avail_rows);
                            acc_r.fill(0.0);
                            acc_g.fill(0.0);
                            acc_b.fill(0.0);
                            let mut acc_w = 0.0f32;
                            for sy in sy_lo..sy_hi {
                                let wy = ((sy as f64 + 1.0).min(ty1) - (sy as f64).max(ty0))
                                    .max(0.0) as f32;
                                if wy <= 0.0 {
                                    continue;
                                }
                                let r_off = sy * stride;
                                // Zero-copy slice into chunk for 99.9% of rows; copy only the
                                // ~3 rows that straddle a parallel chunk boundary!
                                let raw_row: &[u8] = {
                                    let mut prev_end = 0usize;
                                    let mut ci = 0usize;
                                    while ci < ce_ref.len() && r_off >= ce_ref[ci] {
                                        prev_end = ce_ref[ci];
                                        ci += 1;
                                    }
                                    let local_off = r_off - prev_end;
                                    if ci < cs_ref.len() && local_off + stride <= cs_ref[ci].len() {
                                        &cs_ref[ci][local_off..local_off + stride]
                                    } else {
                                        let mut copied = 0usize;
                                        let mut cur_ci = ci;
                                        let mut cur_lo = local_off;
                                        while copied < stride && cur_ci < cs_ref.len() {
                                            let avail = cs_ref[cur_ci].len() - cur_lo;
                                            let take = avail.min(stride - copied);
                                            cross_buf[copied..copied + take].copy_from_slice(
                                                &cs_ref[cur_ci][cur_lo..cur_lo + take],
                                            );
                                            copied += take;
                                            cur_ci += 1;
                                            cur_lo = 0;
                                        }
                                        &cross_buf[..stride]
                                    }
                                };
                                let flt = raw_row[0];
                                let src_s = &raw_row[1..stride];
                                let row_px: &[u8] = if flt == 0 {
                                    src_s
                                } else {
                                    png_sub_row_into(src_s, cur_row, bpp);
                                    cur_row.as_slice()
                                };
                                if fast_rgb {
                                    for (dx, sp) in col_spans.iter().enumerate() {
                                        if sp.cov_x <= 0.0 {
                                            continue;
                                        }
                                        let p0 = sp.x_start * 3;
                                        let wl = sp.w_left as f32;
                                        let mut sr = row_px[p0] as f32 * wl;
                                        let mut sg = row_px[p0 + 1] as f32 * wl;
                                        let mut sb = row_px[p0 + 2] as f32 * wl;
                                        if sp.x_end > sp.x_start + 1 {
                                            let (mut ir, mut ig, mut ib) = (0u32, 0u32, 0u32);
                                            for px in row_px
                                                [(sp.x_start + 1) * 3..(sp.x_end - 1) * 3]
                                                .as_chunks::<3>()
                                                .0
                                            {
                                                ir += px[0] as u32;
                                                ig += px[1] as u32;
                                                ib += px[2] as u32;
                                            }
                                            let pe = (sp.x_end - 1) * 3;
                                            let wr = sp.w_right as f32;
                                            sr += ir as f32 + row_px[pe] as f32 * wr;
                                            sg += ig as f32 + row_px[pe + 1] as f32 * wr;
                                            sb += ib as f32 + row_px[pe + 2] as f32 * wr;
                                        }
                                        let k = sp.inv_width as f32 * wy;
                                        acc_r[dx] += sr * k;
                                        acc_g[dx] += sg * k;
                                        acc_b[dx] += sb * k;
                                    }
                                } else {
                                    for (dx, sp) in col_spans.iter().enumerate() {
                                        if sp.cov_x <= 0.0 {
                                            continue;
                                        }
                                        let mut s = row_px[sp.x_start] as f32 * sp.w_left as f32;
                                        if sp.x_end > sp.x_start + 1 {
                                            let mut isum = 0u32;
                                            for &v in &row_px[sp.x_start + 1..sp.x_end - 1] {
                                                isum += v as u32;
                                            }
                                            s += isum as f32
                                                + row_px[sp.x_end - 1] as f32 * sp.w_right as f32;
                                        }
                                        let g = s * (sp.inv_width as f32 * wy);
                                        acc_r[dx] += g;
                                        acc_g[dx] += g;
                                        acc_b[dx] += g;
                                    }
                                }
                                acc_w += wy;
                            }
                            let inv_w = if acc_w > 1e-6 { 1.0 / acc_w } else { 0.0 };
                            for (dx, (sp, px)) in col_spans
                                .iter()
                                .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
                                .enumerate()
                            {
                                let alpha = (sp.cov_x * cov_y).clamp(0.0, 1.0) as f32;
                                if alpha <= 0.0 || acc_w <= 1e-6 {
                                    *px = [0, 0, 0, 0];
                                } else if alpha >= 0.9999 {
                                    px[0] = (acc_r[dx] * inv_w + 0.5).clamp(0.0, 255.0) as u8;
                                    px[1] = (acc_g[dx] * inv_w + 0.5).clamp(0.0, 255.0) as u8;
                                    px[2] = (acc_b[dx] * inv_w + 0.5).clamp(0.0, 255.0) as u8;
                                    px[3] = 255;
                                } else {
                                    px[0] = ((acc_r[dx] * inv_w).clamp(0.0, 255.0) * alpha + 0.5)
                                        .clamp(0.0, 255.0)
                                        as u8;
                                    px[1] = ((acc_g[dx] * inv_w).clamp(0.0, 255.0) * alpha + 0.5)
                                        .clamp(0.0, 255.0)
                                        as u8;
                                    px[2] = ((acc_b[dx] * inv_w).clamp(0.0, 255.0) * alpha + 0.5)
                                        .clamp(0.0, 255.0)
                                        as u8;
                                    px[3] = (255.0 * alpha + 0.5).clamp(0.0, 255.0) as u8;
                                }
                            }
                        },
                    );
                });
                return Some(out);
            }
        }
    }

    let mut out = PageAlignedSlab::<u8>::for_overwrite(ow * oh * 4);
    out.as_mut_slice().fill(0);
    let dst = out.as_mut_slice();

    let mut acc_cur_r = vec![0.0f64; ow];
    let mut acc_cur_g = vec![0.0f64; ow];
    let mut acc_cur_b = vec![0.0f64; ow];
    let mut acc_cur_w = 0.0f64;
    let mut acc_nxt_r = vec![0.0f64; ow];
    let mut acc_nxt_g = vec![0.0f64; ow];
    let mut acc_nxt_b = vec![0.0f64; ow];
    let mut acc_nxt_w = 0.0f64;

    let mut row_r = vec![0.0f64; ow];
    let mut row_g = vec![0.0f64; ow];
    let mut row_b = vec![0.0f64; ow];

    let mut cur_dy = 0usize;
    let mut prev_sample = [0u8; 8];
    let mut prev_rgb_255 = [0.0f64; 3];
    let mut have_prev_sample = false;
    let mut comps = [0.0f32; 8];

    let flush_dst_row = |dy: usize,
                         acc_r: &[f64],
                         acc_g: &[f64],
                         acc_b: &[f64],
                         acc_w: f64,
                         cov_y: f64,
                         col_spans: &[GridColSpan],
                         dst: &mut [u8]| {
        let inv_w = if acc_w > 1e-12 { 1.0 / acc_w } else { 0.0 };
        let dst_off = dy * col_spans.len() * 4;
        for (dx, sp) in col_spans.iter().enumerate() {
            let alpha = (sp.cov_x * cov_y).clamp(0.0, 1.0);
            let o = dst_off + dx * 4;
            if alpha <= 0.0 || acc_w <= 1e-12 {
                dst[o..o + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let r = (acc_r[dx] * inv_w).clamp(0.0, 255.0);
            let g = (acc_g[dx] * inv_w).clamp(0.0, 255.0);
            let b = (acc_b[dx] * inv_w).clamp(0.0, 255.0);
            dst[o] = (r * alpha).clamp(0.0, 255.0).round() as u8;
            dst[o + 1] = (g * alpha).clamp(0.0, 255.0).round() as u8;
            dst[o + 2] = (b * alpha).clamp(0.0, 255.0).round() as u8;
            dst[o + 3] = (255.0 * alpha).clamp(0.0, 255.0).round() as u8;
        }
    };

    for sy in 0..sh {
        if cur_dy >= oh {
            break;
        }
        let cur_row = match row_reader.next_row() {
            Ok(Some(r)) => r,
            _ => break,
        };
        let sy0 = sy as f64;
        let sy1 = (sy + 1) as f64;
        if sy1 <= row_ty0[cur_dy] + 1e-12 {
            continue;
        }

        if fast_rgb {
            for (dx, sp) in col_spans.iter().enumerate() {
                if sp.cov_x <= 0.0 {
                    continue;
                }
                let p0 = sp.x_start * 3;
                let mut sr = cur_row[p0] as f64 * sp.w_left;
                let mut sg = cur_row[p0 + 1] as f64 * sp.w_left;
                let mut sb = cur_row[p0 + 2] as f64 * sp.w_left;
                if sp.x_end > sp.x_start + 1 {
                    let (mut ir, mut ig, mut ib) = (0u64, 0u64, 0u64);
                    for px in cur_row[(sp.x_start + 1) * 3..(sp.x_end - 1) * 3]
                        .as_chunks::<3>()
                        .0
                    {
                        ir += px[0] as u64;
                        ig += px[1] as u64;
                        ib += px[2] as u64;
                    }
                    let pe = (sp.x_end - 1) * 3;
                    sr += ir as f64 + cur_row[pe] as f64 * sp.w_right;
                    sg += ig as f64 + cur_row[pe + 1] as f64 * sp.w_right;
                    sb += ib as f64 + cur_row[pe + 2] as f64 * sp.w_right;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        } else if fast_gray {
            for (dx, sp) in col_spans.iter().enumerate() {
                if sp.cov_x <= 0.0 {
                    continue;
                }
                let mut s = cur_row[sp.x_start] as f64 * sp.w_left;
                if sp.x_end > sp.x_start + 1 {
                    let mut isum = 0u64;
                    for &v in &cur_row[sp.x_start + 1..sp.x_end - 1] {
                        isum += v as u64;
                    }
                    s += isum as f64 + cur_row[sp.x_end - 1] as f64 * sp.w_right;
                }
                let g = s * sp.inv_width;
                row_r[dx] = g;
                row_g[dx] = g;
                row_b[dx] = g;
            }
        } else if let Some(ref lut) = indexed_lut {
            for (dx, sp) in col_spans.iter().enumerate() {
                if sp.cov_x <= 0.0 {
                    continue;
                }
                let c0 = lut[cur_row[sp.x_start] as usize];
                let mut sr = c0[0] as f64 * sp.w_left;
                let mut sg = c0[1] as f64 * sp.w_left;
                let mut sb = c0[2] as f64 * sp.w_left;
                if sp.x_end > sp.x_start + 1 {
                    for &idx in &cur_row[sp.x_start + 1..sp.x_end - 1] {
                        let c = lut[idx as usize];
                        sr += c[0] as f64;
                        sg += c[1] as f64;
                        sb += c[2] as f64;
                    }
                    let ce = lut[cur_row[sp.x_end - 1] as usize];
                    sr += ce[0] as f64 * sp.w_right;
                    sg += ce[1] as f64 * sp.w_right;
                    sb += ce[2] as f64 * sp.w_right;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        } else if fast_cmyk {
            for (dx, sp) in col_spans.iter().enumerate() {
                if sp.cov_x <= 0.0 {
                    continue;
                }
                let mut sr = 0.0f64;
                let mut sg = 0.0f64;
                let mut sb = 0.0f64;
                for x in sp.x_start..sp.x_end {
                    let w = if x == sp.x_start {
                        sp.w_left
                    } else if x == sp.x_end - 1 {
                        sp.w_right
                    } else {
                        1.0
                    };
                    let o = x * 4;
                    let [r, g, b] =
                        cmyk_to_srgb_u8(cur_row[o], cur_row[o + 1], cur_row[o + 2], cur_row[o + 3]);
                    sr += r as f64 * w;
                    sg += g as f64 * w;
                    sb += b as f64 * w;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        } else {
            let nc_c = nc.min(8);
            for (dx, sp) in col_spans.iter().enumerate() {
                if sp.cov_x <= 0.0 {
                    continue;
                }
                let mut sr = 0.0f64;
                let mut sg = 0.0f64;
                let mut sb = 0.0f64;
                for x in sp.x_start..sp.x_end {
                    let w = if x == sp.x_start {
                        sp.w_left
                    } else if x == sp.x_end - 1 {
                        sp.w_right
                    } else {
                        1.0
                    };
                    let o = x * nc;
                    let slice = &cur_row[o..o + nc_c];
                    let rgb = if have_prev_sample && prev_sample[..nc_c] == *slice {
                        prev_rgb_255
                    } else {
                        for c in 0..nc_c {
                            let vn = slice[c] as f32 * (1.0 / 255.0);
                            comps[c] = if decode.len() >= (c + 1) * 2 {
                                decode[c * 2] + vn * (decode[c * 2 + 1] - decode[c * 2])
                            } else if let ColorSpace::Lab { range, .. } = cs {
                                match c {
                                    0 => vn * 100.0,
                                    1 => range[0] + vn * (range[1] - range[0]),
                                    2 => range[2] + vn * (range[3] - range[2]),
                                    _ => vn,
                                }
                            } else {
                                vn
                            };
                        }
                        let r3 = cs.to_srgb(&comps[..nc_c], max_ps_steps);
                        let res = [
                            r3[0] as f64 * 255.0,
                            r3[1] as f64 * 255.0,
                            r3[2] as f64 * 255.0,
                        ];
                        prev_sample[..nc_c].copy_from_slice(slice);
                        prev_rgb_255 = res;
                        have_prev_sample = true;
                        res
                    };
                    sr += rgb[0] * w;
                    sg += rgb[1] * w;
                    sb += rgb[2] * w;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        }

        let w0 = (sy1.min(row_ty1[cur_dy]) - sy0.max(row_ty0[cur_dy])).max(0.0);
        if w0 > 0.0 {
            if (w0 - 1.0).abs() < 1e-12 {
                for dx in 0..ow {
                    acc_cur_r[dx] += row_r[dx];
                    acc_cur_g[dx] += row_g[dx];
                    acc_cur_b[dx] += row_b[dx];
                }
            } else {
                for dx in 0..ow {
                    acc_cur_r[dx] += row_r[dx] * w0;
                    acc_cur_g[dx] += row_g[dx] * w0;
                    acc_cur_b[dx] += row_b[dx] * w0;
                }
            }
            acc_cur_w += w0;
        }
        if cur_dy + 1 < oh {
            let w1 = (sy1.min(row_ty1[cur_dy + 1]) - sy0.max(row_ty0[cur_dy + 1])).max(0.0);
            if w1 > 0.0 {
                for dx in 0..ow {
                    acc_nxt_r[dx] += row_r[dx] * w1;
                    acc_nxt_g[dx] += row_g[dx] * w1;
                    acc_nxt_b[dx] += row_b[dx] * w1;
                }
                acc_nxt_w += w1;
            }
        }

        while cur_dy < oh && sy1 >= row_ty1[cur_dy] - 1e-9 {
            flush_dst_row(
                cur_dy,
                &acc_cur_r,
                &acc_cur_g,
                &acc_cur_b,
                acc_cur_w,
                row_cov_y[cur_dy],
                &col_spans,
                dst,
            );
            cur_dy += 1;
            std::mem::swap(&mut acc_cur_r, &mut acc_nxt_r);
            std::mem::swap(&mut acc_cur_g, &mut acc_nxt_g);
            std::mem::swap(&mut acc_cur_b, &mut acc_nxt_b);
            acc_cur_w = acc_nxt_w;
            acc_nxt_r.fill(0.0);
            acc_nxt_g.fill(0.0);
            acc_nxt_b.fill(0.0);
            acc_nxt_w = 0.0;
            // Handle rare upscaling case where one source row spans > 2 destination rows
            if cur_dy < oh && sy1 >= row_ty1[cur_dy] - 1e-9 && acc_cur_w == 0.0 {
                let wx = (sy1.min(row_ty1[cur_dy]) - sy0.max(row_ty0[cur_dy])).max(0.0);
                if wx > 0.0 {
                    for dx in 0..ow {
                        acc_cur_r[dx] = row_r[dx] * wx;
                        acc_cur_g[dx] = row_g[dx] * wx;
                        acc_cur_b[dx] = row_b[dx] * wx;
                    }
                    acc_cur_w = wx;
                }
            }
        }
    }

    while cur_dy < oh {
        flush_dst_row(
            cur_dy,
            &acc_cur_r,
            &acc_cur_g,
            &acc_cur_b,
            acc_cur_w,
            row_cov_y[cur_dy],
            &col_spans,
            dst,
        );
        cur_dy += 1;
    }

    Some(out)
}

/// O(1)-RAM Streaming Giant 8-bit Image Box-Filter Downsampler.
///
/// Streams multi-gigapixel raw or `FlateDecode` images (with optional TIFF/PNG predictors) row-by-row
/// through a 2-row predictor ring buffer directly into a 2-row exact fractional area accumulator,
/// supporting `DeviceRGB`, `DeviceGray`, `DeviceCMYK`, `Indexed`, `Lab`, `CalRGB`, and `ICCBased`!
#[allow(clippy::too_many_arguments)]
fn stream_downsample_giant_8bit_image(
    raw_compressed: &[u8],
    is_flate: bool,
    parms: &pedefeitor_parse::PredictorParams,
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    cs: &ColorSpace,
    decode: &[f32],
    max_ps_steps: u32,
) -> Option<PageAlignedSlab<u8>> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let ow = (out_w as usize).max(1);
    let oh = (out_h as usize).max(1);
    let nc = cs.num_components().max(1);
    let row_bytes = sw.checked_mul(nc)?;
    let pred_cfg = PredictorConfig {
        predictor: parms.predictor.max(1),
        colors: if parms.predictor >= 2 && parms.colors <= 1 {
            nc as u32
        } else {
            parms.colors.max(1)
        },
        bits_per_component: parms.bits_per_component.max(8),
        columns: if parms.predictor >= 2 && parms.columns <= 1 {
            src_w
        } else {
            parms.columns.max(1)
        },
    };
    let mode = if is_flate {
        StreamFilterMode::Flate
    } else {
        StreamFilterMode::Raw
    };
    let max_out_bytes = (sw as u64)
        .saturating_mul(sh as u64)
        .saturating_mul(nc as u64)
        .saturating_add(4096);
    let mut row_reader =
        StreamingImageRowReader::new(raw_compressed, mode, pred_cfg, row_bytes, max_out_bytes);

    let is_identity_decode = decode.is_empty()
        || (decode.len() >= nc * 2
            && (0..nc).all(|c| {
                (decode[c * 2] - 0.0).abs() < 1e-5 && (decode[c * 2 + 1] - 1.0).abs() < 1e-5
            }));
    let indexed_lut: Option<[[f32; 3]; 256]> = if matches!(cs, ColorSpace::Indexed { .. }) {
        let mut lut = [[0.0f32; 3]; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = if decode.len() >= 2 {
                decode[0] + (i as f32 / 255.0) * (decode[1] - decode[0])
            } else {
                i as f32
            };
            let rgb = cs.to_srgb(&[v], max_ps_steps);
            *slot = [rgb[0] * 255.0, rgb[1] * 255.0, rgb[2] * 255.0];
        }
        Some(lut)
    } else {
        None
    };

    // Precompute exact fractional horizontal spans per output column `dx`
    struct ColSpan {
        x_start: usize,
        x_end: usize, // exclusive
        w_left: f64,
        w_right: f64,
        inv_width: f64,
    }
    let scale_x = sw as f64 / ow as f64;
    let scale_y = sh as f64 / oh as f64;
    let mut col_spans = Vec::with_capacity(ow);
    for dx in 0..ow {
        let x0_f = dx as f64 * scale_x;
        let x1_f = ((dx + 1) as f64 * scale_x).min(sw as f64);
        let xs = (x0_f.floor() as usize).min(sw - 1);
        let xe = (x1_f.ceil() as usize).clamp(xs + 1, sw);
        let span_w = (x1_f - x0_f).max(1e-9);
        let wl = ((xs + 1) as f64 - x0_f).min(span_w).max(0.0);
        let wr = if xe > xs + 1 {
            (x1_f - (xe - 1) as f64).min(span_w).max(0.0)
        } else {
            0.0
        };
        col_spans.push(ColSpan {
            x_start: xs,
            x_end: xe,
            w_left: wl,
            w_right: wr,
            inv_width: 1.0 / span_w,
        });
    }

    let mut out = PageAlignedSlab::<u8>::for_overwrite(ow * oh * 4);
    let dst = out.as_mut_slice();
    // Two destination accumulator rows (current `dy` + spill into `dy + 1`)
    let mut acc_cur_r = vec![0.0f64; ow];
    let mut acc_cur_g = vec![0.0f64; ow];
    let mut acc_cur_b = vec![0.0f64; ow];
    let mut acc_cur_w = 0.0f64;
    let mut acc_nxt_r = vec![0.0f64; ow];
    let mut acc_nxt_g = vec![0.0f64; ow];
    let mut acc_nxt_b = vec![0.0f64; ow];
    let mut acc_nxt_w = 0.0f64;

    // Horizontal scratch for the current source row averaged into `ow` columns
    let mut row_r = vec![0.0f64; ow];
    let mut row_g = vec![0.0f64; ow];
    let mut row_b = vec![0.0f64; ow];

    let mut cur_dy = 0usize;
    let mut dy_y1 = scale_y;
    let mut prev_sample = [0u8; 8];
    let mut prev_rgb_255 = [0.0f64; 3];
    let mut have_prev_sample = false;
    let mut comps = [0.0f32; 8];

    let fast_rgb = matches!(cs, ColorSpace::DeviceRGB) && is_identity_decode && nc == 3;
    let fast_gray = matches!(cs, ColorSpace::DeviceGray) && is_identity_decode && nc == 1;
    let fast_cmyk = matches!(cs, ColorSpace::DeviceCMYK) && is_identity_decode && nc == 4;

    for sy in 0..sh {
        let cur_row = match row_reader.next_row() {
            Ok(Some(r)) => r,
            _ => break,
        };

        // Reduce source row `cur_row` horizontally with exact fractional column weights
        if fast_rgb {
            for (dx, sp) in col_spans.iter().enumerate() {
                let p0 = sp.x_start * 3;
                let mut sr = cur_row[p0] as f64 * sp.w_left;
                let mut sg = cur_row[p0 + 1] as f64 * sp.w_left;
                let mut sb = cur_row[p0 + 2] as f64 * sp.w_left;
                if sp.x_end > sp.x_start + 1 {
                    let (mut ir, mut ig, mut ib) = (0u64, 0u64, 0u64);
                    for px in cur_row[(sp.x_start + 1) * 3..(sp.x_end - 1) * 3]
                        .as_chunks::<3>()
                        .0
                    {
                        ir += px[0] as u64;
                        ig += px[1] as u64;
                        ib += px[2] as u64;
                    }
                    let pe = (sp.x_end - 1) * 3;
                    sr += ir as f64 + cur_row[pe] as f64 * sp.w_right;
                    sg += ig as f64 + cur_row[pe + 1] as f64 * sp.w_right;
                    sb += ib as f64 + cur_row[pe + 2] as f64 * sp.w_right;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        } else if fast_gray {
            for (dx, sp) in col_spans.iter().enumerate() {
                let mut s = cur_row[sp.x_start] as f64 * sp.w_left;
                if sp.x_end > sp.x_start + 1 {
                    let mut isum = 0u64;
                    for &v in &cur_row[sp.x_start + 1..sp.x_end - 1] {
                        isum += v as u64;
                    }
                    s += isum as f64 + cur_row[sp.x_end - 1] as f64 * sp.w_right;
                }
                let g = s * sp.inv_width;
                row_r[dx] = g;
                row_g[dx] = g;
                row_b[dx] = g;
            }
        } else if let Some(ref lut) = indexed_lut {
            for (dx, sp) in col_spans.iter().enumerate() {
                let c0 = lut[cur_row[sp.x_start] as usize];
                let mut sr = c0[0] as f64 * sp.w_left;
                let mut sg = c0[1] as f64 * sp.w_left;
                let mut sb = c0[2] as f64 * sp.w_left;
                if sp.x_end > sp.x_start + 1 {
                    for &idx in &cur_row[sp.x_start + 1..sp.x_end - 1] {
                        let c = lut[idx as usize];
                        sr += c[0] as f64;
                        sg += c[1] as f64;
                        sb += c[2] as f64;
                    }
                    let ce = lut[cur_row[sp.x_end - 1] as usize];
                    sr += ce[0] as f64 * sp.w_right;
                    sg += ce[1] as f64 * sp.w_right;
                    sb += ce[2] as f64 * sp.w_right;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        } else if fast_cmyk {
            for (dx, sp) in col_spans.iter().enumerate() {
                let mut sr = 0.0f64;
                let mut sg = 0.0f64;
                let mut sb = 0.0f64;
                for x in sp.x_start..sp.x_end {
                    let w = if x == sp.x_start {
                        sp.w_left
                    } else if x == sp.x_end - 1 {
                        sp.w_right
                    } else {
                        1.0
                    };
                    let o = x * 4;
                    let [r, g, b] =
                        cmyk_to_srgb_u8(cur_row[o], cur_row[o + 1], cur_row[o + 2], cur_row[o + 3]);
                    sr += r as f64 * w;
                    sg += g as f64 * w;
                    sb += b as f64 * w;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        } else {
            // General color space (`Lab`, `CalRGB`, `ICCBased`, custom `/Decode`) with run-cache!
            let nc_c = nc.min(8);
            for (dx, sp) in col_spans.iter().enumerate() {
                let mut sr = 0.0f64;
                let mut sg = 0.0f64;
                let mut sb = 0.0f64;
                for x in sp.x_start..sp.x_end {
                    let w = if x == sp.x_start {
                        sp.w_left
                    } else if x == sp.x_end - 1 {
                        sp.w_right
                    } else {
                        1.0
                    };
                    let o = x * nc;
                    let slice = &cur_row[o..o + nc_c];
                    let rgb = if have_prev_sample && prev_sample[..nc_c] == *slice {
                        prev_rgb_255
                    } else {
                        for c in 0..nc_c {
                            let vn = slice[c] as f32 * (1.0 / 255.0);
                            comps[c] = if decode.len() >= (c + 1) * 2 {
                                decode[c * 2] + vn * (decode[c * 2 + 1] - decode[c * 2])
                            } else if let ColorSpace::Lab { range, .. } = cs {
                                match c {
                                    0 => vn * 100.0,
                                    1 => range[0] + vn * (range[1] - range[0]),
                                    2 => range[2] + vn * (range[3] - range[2]),
                                    _ => vn,
                                }
                            } else {
                                vn
                            };
                        }
                        let r3 = cs.to_srgb(&comps[..nc_c], max_ps_steps);
                        let res = [
                            r3[0] as f64 * 255.0,
                            r3[1] as f64 * 255.0,
                            r3[2] as f64 * 255.0,
                        ];
                        prev_sample[..nc_c].copy_from_slice(slice);
                        prev_rgb_255 = res;
                        have_prev_sample = true;
                        res
                    };
                    sr += rgb[0] * w;
                    sg += rgb[1] * w;
                    sb += rgb[2] * w;
                }
                row_r[dx] = sr * sp.inv_width;
                row_g[dx] = sg * sp.inv_width;
                row_b[dx] = sb * sp.inv_width;
            }
        }

        // Accumulate source row `sy` (`[sy, sy+1]`) into `cur_dy` (and spill to `cur_dy + 1` if straddling)
        let row_end = (sy + 1) as f64;
        if row_end <= dy_y1 + 1e-9 {
            for dx in 0..ow {
                acc_cur_r[dx] += row_r[dx];
                acc_cur_g[dx] += row_g[dx];
                acc_cur_b[dx] += row_b[dx];
            }
            acc_cur_w += 1.0;
        } else {
            let w0 = (dy_y1 - sy as f64).clamp(0.0, 1.0);
            let w1 = 1.0 - w0;
            if w0 > 0.0 {
                for dx in 0..ow {
                    acc_cur_r[dx] += row_r[dx] * w0;
                    acc_cur_g[dx] += row_g[dx] * w0;
                    acc_cur_b[dx] += row_b[dx] * w0;
                }
                acc_cur_w += w0;
            }
            if cur_dy + 1 < oh && w1 > 0.0 {
                for dx in 0..ow {
                    acc_nxt_r[dx] += row_r[dx] * w1;
                    acc_nxt_g[dx] += row_g[dx] * w1;
                    acc_nxt_b[dx] += row_b[dx] * w1;
                }
                acc_nxt_w += w1;
            }
        }

        if row_end >= dy_y1 - 1e-9 && cur_dy < oh {
            let inv_w = if acc_cur_w > 1e-9 {
                1.0 / acc_cur_w
            } else {
                0.0
            };
            let dst_off = cur_dy * ow * 4;
            for dx in 0..ow {
                let o = dst_off + dx * 4;
                dst[o] = (acc_cur_r[dx] * inv_w).clamp(0.0, 255.0).round() as u8;
                dst[o + 1] = (acc_cur_g[dx] * inv_w).clamp(0.0, 255.0).round() as u8;
                dst[o + 2] = (acc_cur_b[dx] * inv_w).clamp(0.0, 255.0).round() as u8;
                dst[o + 3] = 255;
            }
            cur_dy += 1;
            dy_y1 = ((cur_dy + 1) as f64 * scale_y).min(sh as f64);
            std::mem::swap(&mut acc_cur_r, &mut acc_nxt_r);
            std::mem::swap(&mut acc_cur_g, &mut acc_nxt_g);
            std::mem::swap(&mut acc_cur_b, &mut acc_nxt_b);
            acc_cur_w = acc_nxt_w;
            acc_nxt_r.fill(0.0);
            acc_nxt_g.fill(0.0);
            acc_nxt_b.fill(0.0);
            acc_nxt_w = 0.0;
        }
    }

    // Flush any remaining partial output row (e.g. truncated stream)
    while cur_dy < oh {
        let inv_w = if acc_cur_w > 1e-9 {
            1.0 / acc_cur_w
        } else {
            0.0
        };
        let dst_off = cur_dy * ow * 4;
        for dx in 0..ow {
            let o = dst_off + dx * 4;
            dst[o] = (acc_cur_r[dx] * inv_w).clamp(0.0, 255.0).round() as u8;
            dst[o + 1] = (acc_cur_g[dx] * inv_w).clamp(0.0, 255.0).round() as u8;
            dst[o + 2] = (acc_cur_b[dx] * inv_w).clamp(0.0, 255.0).round() as u8;
            dst[o + 3] = 255;
        }
        cur_dy += 1;
    }

    Some(out)
}

/// Area-box-filter downsample decoded `1/2/4/8`-bpc samples directly into `(out_w, out_h)`
/// premultiplied RGBA8 without allocating a gigantic full-resolution intermediate RGBA8 buffer!
#[allow(clippy::too_many_arguments)]
fn expand_samples_downsampled_to_rgba8(
    raw: &[u8],
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    bpc: u8,
    cs: &ColorSpace,
    decode: &[f32],
    max_ps_steps: u32,
) -> PageAlignedSlab<u8> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let ow = (out_w as usize).max(1);
    let oh = (out_h as usize).max(1);
    let n_comp = cs.num_components().max(1);
    let bpc_u = (bpc as usize).clamp(1, 8);
    let row_bytes = (sw * n_comp * bpc_u).div_ceil(8);
    let max_val = ((1u32 << bpc_u) - 1).max(1) as f32;
    let mask = ((1u16 << bpc_u) - 1) as u8;

    let mut out = PageAlignedSlab::<u8>::for_overwrite(ow * oh * 4);
    let dst = out.as_mut_slice();

    // Fast path for 1-bpc single-channel (`DeviceGray` or `Indexed` 2-color palette like `p330`/`p346`!)
    if bpc_u == 1 && n_comp == 1 {
        let mut c0_rgb = [0.0f32; 3];
        let mut c1_rgb = [255.0f32; 3];
        for bit in 0..=1u8 {
            let v_norm = bit as f32;
            let sample = if decode.len() >= 2 {
                decode[0] + v_norm * (decode[1] - decode[0])
            } else {
                v_norm
            };
            let rgb = cs.to_srgb(&[sample], max_ps_steps);
            let dst_c = if bit == 0 { &mut c0_rgb } else { &mut c1_rgb };
            *dst_c = [rgb[0] * 255.0, rgb[1] * 255.0, rgb[2] * 255.0];
        }
        // Precompute exact column boundaries
        let mut x_edges = Vec::with_capacity(ow + 1);
        for dx in 0..=ow {
            x_edges.push(((dx as u64 * sw as u64) / ow as u64) as usize);
        }
        let mut ones_cnt = vec![0u64; ow];
        for dy in 0..oh {
            let y0 = ((dy as u64 * sh as u64) / oh as u64) as usize;
            let y1 = ((((dy as u64 + 1) * sh as u64) / oh as u64) as usize)
                .max(y0 + 1)
                .min(sh);
            ones_cnt.fill(0);
            for sy in y0..y1 {
                let row = raw.get(sy * row_bytes..).unwrap_or(&[]);
                for dx in 0..ow {
                    let x0 = x_edges[dx];
                    let x1 = x_edges[dx + 1].max(x0 + 1).min(sw);
                    let mut c = 0u64;
                    let mut x = x0;
                    // Align to byte boundary
                    while x < x1 && (x & 7) != 0 {
                        let byte = row.get(x >> 3).copied().unwrap_or(0);
                        c += ((byte >> (7 - (x & 7))) & 1) as u64;
                        x += 1;
                    }
                    // Whole bytes via hardware `count_ones()` (`popcnt`)!
                    let b0 = x >> 3;
                    let b1 = x1 >> 3;
                    if b1 > b0 && b1 <= row.len() {
                        for &byte in &row[b0..b1] {
                            c += byte.count_ones() as u64;
                        }
                        x = b1 << 3;
                    }
                    while x < x1 {
                        let byte = row.get(x >> 3).copied().unwrap_or(0);
                        c += ((byte >> (7 - (x & 7))) & 1) as u64;
                        x += 1;
                    }
                    ones_cnt[dx] += c;
                }
            }
            let rows_n = (y1 - y0).max(1) as f64;
            let dst_off = dy * ow * 4;
            for dx in 0..ow {
                let cols_n = x_edges[dx + 1].max(x_edges[dx] + 1).min(sw) - x_edges[dx];
                let total = (cols_n as f64 * rows_n).max(1.0);
                let f1 = (ones_cnt[dx] as f64 / total).clamp(0.0, 1.0) as f32;
                let f0 = 1.0 - f1;
                let o = dst_off + dx * 4;
                dst[o] = (c0_rgb[0] * f0 + c1_rgb[0] * f1).clamp(0.0, 255.0).round() as u8;
                dst[o + 1] = (c0_rgb[1] * f0 + c1_rgb[1] * f1).clamp(0.0, 255.0).round() as u8;
                dst[o + 2] = (c0_rgb[2] * f0 + c1_rgb[2] * f1).clamp(0.0, 255.0).round() as u8;
                dst[o + 3] = 255;
            }
        }
        return out;
    }

    // General sub-byte (`2/4/8`-bpc) box-filter downsample
    let mut x_edges = Vec::with_capacity(ow + 1);
    for dx in 0..=ow {
        x_edges.push(((dx as u64 * sw as u64) / ow as u64) as usize);
    }
    let mut sample_buf = [0.0f32; 8];
    let mut acc_r = vec![0.0f64; ow];
    let mut acc_g = vec![0.0f64; ow];
    let mut acc_b = vec![0.0f64; ow];
    for dy in 0..oh {
        let y0 = ((dy as u64 * sh as u64) / oh as u64) as usize;
        let y1 = ((((dy as u64 + 1) * sh as u64) / oh as u64) as usize)
            .max(y0 + 1)
            .min(sh);
        acc_r.fill(0.0);
        acc_g.fill(0.0);
        acc_b.fill(0.0);
        for sy in y0..y1 {
            let row = raw.get(sy * row_bytes..).unwrap_or(&[]);
            for dx in 0..ow {
                let x0 = x_edges[dx];
                let x1 = x_edges[dx + 1].max(x0 + 1).min(sw);
                let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
                for x in x0..x1 {
                    for c in 0..n_comp.min(8) {
                        let s_idx = x * n_comp + c;
                        let v_norm = if bpc_u == 8 {
                            row.get(s_idx).copied().unwrap_or(0) as f32 / 255.0
                        } else {
                            let bit = s_idx * bpc_u;
                            let byte = row.get(bit >> 3).copied().unwrap_or(0);
                            let shift = 8usize.saturating_sub(bpc_u + (bit & 7));
                            ((byte >> shift) & mask) as f32 / max_val
                        };
                        sample_buf[c] = if decode.len() >= (c + 1) * 2 {
                            decode[c * 2] + v_norm * (decode[c * 2 + 1] - decode[c * 2])
                        } else if matches!(cs, ColorSpace::Indexed { .. }) {
                            v_norm * max_val
                        } else if let ColorSpace::Lab { range, .. } = cs {
                            match c {
                                0 => v_norm * 100.0,
                                1 => range[0] + v_norm * (range[1] - range[0]),
                                2 => range[2] + v_norm * (range[3] - range[2]),
                                _ => v_norm,
                            }
                        } else {
                            v_norm
                        };
                    }
                    let rgb = cs.to_srgb(&sample_buf[..n_comp.min(8)], max_ps_steps);
                    sr += rgb[0] as f64;
                    sg += rgb[1] as f64;
                    sb += rgb[2] as f64;
                }
                acc_r[dx] += sr;
                acc_g[dx] += sg;
                acc_b[dx] += sb;
            }
        }
        let rows_n = (y1 - y0).max(1) as f64;
        let dst_off = dy * ow * 4;
        for dx in 0..ow {
            let cols_n = x_edges[dx + 1].max(x_edges[dx] + 1).min(sw) - x_edges[dx];
            let inv = 255.0 / (cols_n as f64 * rows_n).max(1.0);
            let o = dst_off + dx * 4;
            dst[o] = (acc_r[dx] * inv).clamp(0.0, 255.0).round() as u8;
            dst[o + 1] = (acc_g[dx] * inv).clamp(0.0, 255.0).round() as u8;
            dst[o + 2] = (acc_b[dx] * inv).clamp(0.0, 255.0).round() as u8;
            dst[o + 3] = 255;
        }
    }
    out
}

/// Expand decoded sample bytes (`1/2/4/8`-bpc Gray/RGB/CMYK/Indexed/ImageMask) into a `16 KiB`
/// `PageAlignedSlab<u8>` of premultiplied `RGBA8`.
#[allow(clippy::too_many_arguments)]
fn expand_samples_to_rgba8(
    raw: &[u8],
    w: u32,
    h: u32,
    bpc: u8,
    cs: &ColorSpace,
    is_mask: bool,
    decode: &[f32],
    color_key_mask: Option<&[u32]>,
    gs: &GraphicsState,
) -> PageAlignedSlab<u8> {
    let w_u = w as usize;
    let h_u = h as usize;
    let mut out = PageAlignedSlab::<u8>::for_overwrite(w_u * h_u * 4);
    let dst = out.as_mut_slice();

    if is_mask {
        let invert = decode.len() >= 2 && decode[0] > decode[1];
        let [fr, fg, fb, _] = srgb_f32_to_u8(gs.fill_rgb, 1.0);
        let row_bytes = w_u.div_ceil(8);
        for y in 0..h_u {
            for x in 0..w_u {
                let byte = raw.get(y * row_bytes + (x >> 3)).copied().unwrap_or(0xFF);
                let bit = (byte >> (7 - (x & 7))) & 1;
                let paint = if invert { bit == 1 } else { bit == 0 };
                let idx = (y * w_u + x) * 4;
                if paint {
                    dst[idx] = fr;
                    dst[idx + 1] = fg;
                    dst[idx + 2] = fb;
                    dst[idx + 3] = 255;
                } else {
                    dst[idx..idx + 4].fill(0);
                }
            }
        }
        return out;
    }

    let n_comp = cs.num_components().max(1);
    let bpc_u = (bpc as usize).clamp(1, 16);
    let row_bytes = (w_u * n_comp * bpc_u).div_ceil(8);
    let max_val = ((1u32 << bpc_u.min(8)) - 1).max(1) as f32;
    let mut sample_buf = [0.0f32; 32];

    let is_identity_decode = decode.is_empty()
        || (decode.len() >= n_comp * 2
            && (0..n_comp).all(|c| {
                (decode[c * 2] - 0.0).abs() < 1e-5 && (decode[c * 2 + 1] - 1.0).abs() < 1e-5
            }));

    // Fast 1-channel (`Indexed`, `Separation`, `DeviceN(1)`, `CalGray`, `IccBased(1)`,
    // `DeviceGray` with custom `/Decode` or color-key mask) palette LUT path (`bpc = 1, 2, 4, 8`):
    // evaluates `cs.to_srgb()` at most `1 << bpc` (<= 256) times instead of once per pixel.
    if n_comp == 1 && matches!(bpc_u, 1 | 2 | 4 | 8) {
        let is_indexed = matches!(cs, ColorSpace::Indexed { .. });
        let entries = 1usize << bpc_u;
        let mut lut = [[0u8; 4]; 256];
        let ck2 = color_key_mask.filter(|m| m.len() >= 2);
        for (i, slot) in lut.iter_mut().take(entries).enumerate() {
            if let Some(ck) = ck2
                && (ck[0]..=ck[1]).contains(&(i as u32))
            {
                *slot = [0, 0, 0, 0];
                continue;
            }
            let v_norm = i as f32 / max_val;
            let comp = if decode.len() >= 2 {
                decode[0] + v_norm * (decode[1] - decode[0])
            } else if is_indexed {
                i as f32
            } else {
                v_norm
            };
            let rgb = cs.to_srgb(&[comp], 4096);
            *slot = srgb_f32_to_u8(rgb, 1.0);
        }
        if bpc_u == 8 {
            let n_px = w_u * h_u;
            let src = &raw[..raw.len().min(n_px)];
            let dst_px = &mut dst[..src.len() * 4];
            #[cfg(not(target_arch = "wasm32"))]
            if src.len() >= 262_144 {
                use rayon::prelude::*;
                pedefeitor_core::EnginePools::global().install_primary(|| {
                    src.par_chunks(65_536)
                        .zip(dst_px.par_chunks_mut(65_536 * 4))
                        .for_each(|(s, d)| {
                            for (&idx, px) in s.iter().zip(d.as_chunks_mut::<4>().0.iter_mut()) {
                                *px = lut[idx as usize];
                            }
                        });
                });
            } else {
                for (&idx, px) in src.iter().zip(dst_px.as_chunks_mut::<4>().0.iter_mut()) {
                    *px = lut[idx as usize];
                }
            }
            #[cfg(target_arch = "wasm32")]
            for (&idx, px) in src.iter().zip(dst_px.as_chunks_mut::<4>().0.iter_mut()) {
                *px = lut[idx as usize];
            }
            if src.len() < n_px {
                let fill = lut[0];
                for px in dst[src.len() * 4..n_px * 4].as_chunks_mut::<4>().0 {
                    *px = fill;
                }
            }
            return out;
        }
        let mask_u8 = ((1u16 << bpc_u) - 1) as u8;
        for y in 0..h_u {
            let row = raw.get(y * row_bytes..).unwrap_or(&[]);
            let dst_row = &mut dst[y * w_u * 4..(y + 1) * w_u * 4];
            for (x, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let bit = x * bpc_u;
                let byte = row.get(bit >> 3).copied().unwrap_or(0);
                let shift = 8usize.saturating_sub(bpc_u + (bit & 7));
                let v = ((byte >> shift) & mask_u8) as usize;
                *px = lut[v];
            }
        }
        return out;
    }

    if bpc_u == 8 && is_identity_decode && color_key_mask.is_none() {
        match cs {
            ColorSpace::DeviceRGB => {
                for (src, px) in raw
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                {
                    px[0] = src[0];
                    px[1] = src[1];
                    px[2] = src[2];
                    px[3] = 255;
                }
                return out;
            }
            ColorSpace::DeviceGray => {
                for (&g, px) in raw.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                    px[0] = g;
                    px[1] = g;
                    px[2] = g;
                    px[3] = 255;
                }
                return out;
            }
            ColorSpace::DeviceCMYK => {
                cmyk8_slice_to_rgba8(raw, dst);
                return out;
            }
            ColorSpace::IccBased(icc) => {
                let n_px = w_u * h_u;
                let need_src = n_px * n_comp;
                if raw.len() >= need_src {
                    if icc.is_srgb_identity && n_comp == 3 {
                        for (src, px) in raw[..need_src]
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                        {
                            px[0] = src[0];
                            px[1] = src[1];
                            px[2] = src[2];
                            px[3] = 255;
                        }
                        return out;
                    }
                    let mut rgb_out = vec![0u8; n_px * 3];
                    if icc.transform_8bit_to_rgb(&raw[..need_src], &mut rgb_out) {
                        for (src, px) in rgb_out
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                        {
                            px[0] = src[0];
                            px[1] = src[1];
                            px[2] = src[2];
                            px[3] = 255;
                        }
                        return out;
                    }
                }
            }
            _ => {}
        }
    }

    for y in 0..h_u {
        let row = raw.get(y * row_bytes..).unwrap_or(&[]);
        for x in 0..w_u {
            let mut masked = color_key_mask.is_some_and(|m| m.len() >= n_comp * 2);
            for c in 0..n_comp.min(32) {
                let s_idx = x * n_comp + c;
                let (raw_int, v_norm) = if bpc_u == 8 {
                    let v = row.get(s_idx).copied().unwrap_or(0) as u32;
                    (v, v as f32 / 255.0)
                } else if bpc_u == 16 {
                    let b0 = row.get(s_idx * 2).copied().unwrap_or(0) as u32;
                    let b1 = row.get(s_idx * 2 + 1).copied().unwrap_or(0) as u32;
                    let v = (b0 << 8) | b1;
                    (v, v as f32 / 65535.0)
                } else {
                    let bit = s_idx * bpc_u;
                    let byte = row.get(bit >> 3).copied().unwrap_or(0);
                    let shift = 8usize.saturating_sub(bpc_u + (bit & 7));
                    let mask = ((1u16 << bpc_u) - 1) as u8;
                    let v = ((byte >> shift) & mask) as u32;
                    (v, v as f32 / max_val)
                };
                if masked
                    && let Some(ck) = color_key_mask
                    && (raw_int < ck[c * 2] || raw_int > ck[c * 2 + 1])
                {
                    masked = false;
                }
                sample_buf[c] = if decode.len() >= (c + 1) * 2 {
                    let d0 = decode[c * 2];
                    let d1 = decode[c * 2 + 1];
                    d0 + v_norm * (d1 - d0)
                } else if matches!(cs, ColorSpace::Indexed { .. }) {
                    v_norm * max_val
                } else if let ColorSpace::Lab { range, .. } = cs {
                    match c {
                        0 => v_norm * 100.0,
                        1 => range[0] + v_norm * (range[1] - range[0]),
                        2 => range[2] + v_norm * (range[3] - range[2]),
                        _ => v_norm,
                    }
                } else {
                    v_norm
                };
            }
            let idx = (y * w_u + x) * 4;
            if masked {
                dst[idx..idx + 4].fill(0);
            } else {
                let rgb = cs.to_srgb(&sample_buf[..n_comp.min(32)], 4096);
                let [r, g, b, a] = srgb_f32_to_u8(rgb, 1.0);
                dst[idx] = r;
                dst[idx + 1] = g;
                dst[idx + 2] = b;
                dst[idx + 3] = a;
            }
        }
    }
    out
}

fn resolve_resources_dict<'a, 'b>(
    doc: &'a PdfDocument<'a>,
    page_dict: DictRef,
    resources_owner: Option<ObjId>,
    arena: &mut ParseArena<'b>,
    cache: &mut ObjStmCache,
    dec: &CodecStreamDecompressor,
) -> Result<Option<DictRef>> {
    if let Some(v) = doc.dict_get_resolved(page_dict, Atom::RESOURCES, arena, cache, dec)?
        && let Some(d) = v.as_dict()
    {
        return Ok(Some(d));
    }
    if let Some(owner) = resources_owner
        && let Ok(obj) = doc.load_object(owner, arena, cache, dec)
        && let Some(od) = obj.as_dict()
        && let Some(v) = doc.dict_get_resolved(od, Atom::RESOURCES, arena, cache, dec)?
    {
        return Ok(v.as_dict());
    }
    Ok(None)
}

fn collect_content_stream_metas<'a, 'b>(
    doc: &'a PdfDocument<'a>,
    page_dict: DictRef,
    arena: &mut ParseArena<'b>,
    cache: &mut ObjStmCache,
    dec: &CodecStreamDecompressor,
) -> Result<Vec<(StreamMeta, Option<ObjId>)>> {
    let mut out = Vec::new();
    let raw_entry = arena.dict_get(page_dict, Atom::CONTENTS);
    let Some(val) = doc.dict_get_resolved(page_dict, Atom::CONTENTS, arena, cache, dec)? else {
        return Ok(out);
    };
    if let Some(idx) = val.as_stream_idx() {
        if let Some(m) = arena.stream_meta(idx) {
            let oid = raw_entry.and_then(RawVal::as_ref).map(|r| r.obj_id());
            out.push((m, oid));
        }
    } else if let Some(ar) = val.as_array() {
        let items = arena.array_slice(ar).to_vec();
        let mut resolved_metas: HashMap<u32, StreamMeta> = HashMap::new();
        for item in items.into_iter().take(262_144) {
            let oid = item.as_ref().map(|r| r.obj_id());
            if let Some(id) = oid
                && let Some(&m) = resolved_metas.get(&id.0)
            {
                out.push((m, oid));
                continue;
            }
            if let Ok(rv) = doc.resolve(item, arena, cache, dec)
                && let Some(idx) = rv.as_stream_idx()
                && let Some(m) = arena.stream_meta(idx)
            {
                if let Some(id) = oid {
                    resolved_metas.insert(id.0, m);
                }
                out.push((m, oid));
            }
        }
    }
    Ok(out)
}

fn collect_page_annotations<'a, 'b>(
    doc: &'a PdfDocument<'a>,
    page_dict: DictRef,
    arena: &mut ParseArena<'b>,
    cache: &mut ObjStmCache,
    dec: &CodecStreamDecompressor,
) -> Vec<(RectF32, ObjId)> {
    let mut out = Vec::new();
    let Ok(Some(av)) = doc.dict_get_resolved(page_dict, Atom::ANNOTS, arena, cache, dec) else {
        return out;
    };
    let Some(ar) = av.as_array() else {
        return out;
    };
    let items = arena.array_slice(ar).to_vec();
    for item in items.into_iter().take(65_536) {
        let Ok(rv) = doc.resolve(item, arena, cache, dec) else {
            continue;
        };
        let Some(ad) = rv.as_dict() else { continue };
        let flags = doc
            .dict_get_resolved(ad, Atom::F, arena, cache, dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_i64)
            .unwrap_or(0);
        if (flags & (2 | 32)) != 0 {
            continue;
        }
        let rect = doc
            .dict_get_resolved(ad, Atom::RECT, arena, cache, dec)
            .ok()
            .flatten()
            .and_then(RawVal::as_array)
            .and_then(|rar| {
                let r = arena.array_slice(rar);
                if r.len() >= 4 {
                    Some(
                        RectF32::new(
                            r[0].as_f32()?,
                            r[1].as_f32()?,
                            r[2].as_f32()?,
                            r[3].as_f32()?,
                        )
                        .normalized(),
                    )
                } else {
                    None
                }
            });
        let Some(rect) = rect else { continue };
        let Ok(Some(ap_v)) = doc.dict_get_resolved(ad, Atom::AP, arena, cache, dec) else {
            continue;
        };
        let Some(ap_d) = ap_v.as_dict() else { continue };
        let Some(n_entry) = arena.dict_get(ap_d, Atom::N) else {
            continue;
        };
        let n_ref_id = n_entry.as_ref().map(|r| r.obj_id());
        if let Ok(rn) = doc.resolve(n_entry, arena, cache, dec) {
            if rn.as_stream_idx().is_some() {
                if let Some(oid) = n_ref_id {
                    out.push((rect, oid));
                }
            } else if let Some(nd) = rn.as_dict() {
                // Appearance state sub-dictionary (`/AP /N << /Off 21 0 R /Yes 22 0 R >>` — inline or indirect!)
                let mut picked = None;
                if let Ok(Some(as_v)) = doc.dict_get_resolved(ad, Atom::AS, arena, cache, dec)
                    && let Some(as_atom) = as_v.as_atom()
                    && let Some(sub) = arena.dict_get(nd, as_atom)
                    && let Some(sr) = sub.as_ref()
                {
                    picked = Some(sr.obj_id());
                }
                if picked.is_none()
                    && let Ok(Some(v_v)) = doc.dict_get_resolved(ad, Atom::V, arena, cache, dec)
                    && let Some(v_atom) = v_v.as_atom()
                    && let Some(sub) = arena.dict_get(nd, v_atom)
                    && let Some(sr) = sub.as_ref()
                {
                    picked = Some(sr.obj_id());
                }
                if let Some(oid) = picked {
                    out.push((rect, oid));
                }
            }
        }
    }
    out
}

fn parse_oc_properties<'a, 'b>(
    doc: &'a PdfDocument<'a>,
    arena: &mut ParseArena<'b>,
    cache: &mut ObjStmCache,
    dec: &CodecStreamDecompressor,
) -> OcState {
    let mut state = OcState::default();
    let Some(root_id) = doc.xref.root_id else {
        return state;
    };
    let Ok(cat_obj) = doc.load_object(root_id, arena, cache, dec) else {
        return state;
    };
    let Some(cat) = cat_obj.as_dict() else {
        return state;
    };
    let Ok(Some(ocp)) = doc.dict_get_resolved(cat, Atom::OC_PROPERTIES, arena, cache, dec) else {
        return state;
    };
    let Some(ocpd) = ocp.as_dict() else {
        return state;
    };
    let Ok(Some(dv)) = doc.dict_get_resolved(ocpd, Atom::D, arena, cache, dec) else {
        return state;
    };
    let Some(dd) = dv.as_dict() else {
        return state;
    };
    if let Ok(Some(bs)) = doc.dict_get_resolved(dd, Atom::BASE_STATE, arena, cache, dec)
        && bs.as_atom() == Some(Atom::OFF)
    {
        state.base_on = false;
    }
    if let Ok(Some(on_v)) = doc.dict_get_resolved(dd, Atom::ON, arena, cache, dec)
        && let Some(ar) = on_v.as_array()
    {
        for &item in arena.array_slice(ar) {
            if let Some(r) = item.as_ref() {
                state.on_ocgs.push(r.obj_id());
            }
        }
    }
    if let Ok(Some(ov)) = doc.dict_get_resolved(dd, Atom::OFF, arena, cache, dec)
        && let Some(ar) = ov.as_array()
    {
        for &item in arena.array_slice(ar) {
            if let Some(r) = item.as_ref() {
                state.off_ocgs.push(r.obj_id());
            }
        }
    }
    state
}
