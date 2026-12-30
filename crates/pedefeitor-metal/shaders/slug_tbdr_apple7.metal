// =================================================================================================
// pedefeitor v2 — Apple7 (M1 / M1 Pro) TBDR Analytical Slug + SDF + Programmable Blending Shader
//
// Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
// (https://jcgt.org/published/0006/02/02/), MIT License / Public Domain Patent Dedication.
//
// Hardware Architecture Invariants:
// - Single-pass TBDR tile memory attachments strictly <= 28.6 KiB per 32x32 tile
//   (well under Apple7's 32,768-byte on-chip shared SRAM ceiling!):
//     color(0) root  : RGBA8Unorm  (4 B/px * 1024 =  4,096 B) StorageModeShared / IOSurface
//     color(1) grp1  : RGBA16Float (8 B/px * 1024 =  8,192 B) MTLStorageModeMemoryless, DontCare
//     color(2) grp2  : RGBA16Float (8 B/px * 1024 =  8,192 B) MTLStorageModeMemoryless, DontCare
//     color(3) masks : RGBA16Float (8 B/px * 1024 =  8,192 B) MTLStorageModeMemoryless, DontCare
//                      r = active clip, g = parent clip, b = /SMask, a = knockout backdrop alpha
//   Total on-chip color tile footprint per 32x32 tile = 28,672 B (28.0 KiB <= 28.6 KiB <= 32 KiB)
// - Fragment shader reads/writes TileAttachments in-register via [[raster_order_group(0)]] with
//   ZERO DRAM round-trips for clips, /SMask, isolated/knockout groups, and all 16 PDF 1.4 blend modes.
// =================================================================================================

#include <metal_stdlib>
using namespace metal;

constant uint APPLE7_TILE_SRAM_LIMIT     = 32768u;
constant uint APPLE7_TBDR_32X32_MAX_B    = 29286u; // 28.6 KiB budget
constant uint APPLE7_TBDR_32X32_BYTES    = (4u + 8u + 8u + 8u) * 32u * 32u; // 28,672 B
static_assert(APPLE7_TBDR_32X32_BYTES == 28672u, "32x32 Apple7 TBDR attachment budget mismatch");
static_assert(APPLE7_TBDR_32X32_BYTES <= APPLE7_TBDR_32X32_MAX_B, "exceeds 28.6 KiB Apple7 TBDR budget");
static_assert(APPLE7_TBDR_32X32_BYTES <= APPLE7_TILE_SRAM_LIMIT, "exceeds 32 KiB Apple7 SRAM limit");

// Primitive kinds (`pedefeitor_core::gpu_abi::PrimKind`)
constant uint PRIM_SDF_RECT         = 0u;
constant uint PRIM_SDF_LINE_CAPSULE = 1u;
constant uint PRIM_SLUG_SHAPE       = 2u;
constant uint PRIM_IMAGE_QUAD       = 3u;
constant uint PRIM_SHADING_QUAD     = 4u;
constant uint PRIM_CLIP_PUSH        = 5u;
constant uint PRIM_CLIP_POP         = 6u;
constant uint PRIM_GROUP_PUSH       = 7u;
constant uint PRIM_GROUP_POP        = 8u;

// Bitflags (`pedefeitor_core::gpu_abi::prim_flags`)
constant uint FLAG_EVEN_ODD         = 1u << 0;
constant uint FLAG_PAINT_INDIRECT   = 1u << 1;
constant uint FLAG_ONE_BPP_BITPLANE = 1u << 2;
constant uint FLAG_ISOLATED_GROUP   = 1u << 3;
constant uint FLAG_KNOCKOUT_GROUP   = 1u << 4;
constant uint FLAG_HAS_SMASK        = 1u << 5;
constant uint FLAG_SMASK_LUMINOSITY = 1u << 6;
constant uint FLAG_STROKED_OR_MASK  = 1u << 7;
constant uint FLAG_CLIP_INTERSECT   = 1u << 7;

// Indirect paint kinds (`pedefeitor_core::gpu_abi::paint_kind`)
constant uint PAINT_SOLID           = 0u;
constant uint PAINT_AXIAL           = 1u;
constant uint PAINT_RADIAL          = 2u;
constant uint PAINT_IMAGE           = 3u;

// Exact byte-for-byte ABI matching `pedefeitor_core::gpu_abi`
struct ViewportUniforms {
    float2 viewport_size_px;
    float2 inv_viewport_size;
    float4 zoom_pan;       // [zoom_x, zoom_y, pan_x_px, pan_y_px]
    float2 bbox_inv_scale; // maps bbox_q12_4 u16 -> page device px
    uint2  page_size_px;
    uint   bg_rgba8;
    uint   flags;
    uint2  _pad;
};
static_assert(sizeof(ViewportUniforms) == 64u, "ViewportUniforms ABI size mismatch");

struct PrimitiveInstance {
    ushort4 bbox_q12_4;      // [x0, y0, x1, y1] in Q12.4 page px
    uint    kind_blend_meta; // [0..7]: kind, [8..15]: blend, [16..23]: slot, [24..31]: flags
    uint    inv_ctm_idx;
    uint    payload_a;
    uint    paint_or_color;
    half4   aux_f16;         // [stroke_half_w, opacity, smask_or_cap, miter]
};
static_assert(sizeof(PrimitiveInstance) == 32u, "PrimitiveInstance ABI size mismatch");

struct TransformEntry {
    float m0;
    float m1;
    float m2;
    float m3;
    float m4;
    float m5;
    float2 px_scale;
};
static_assert(sizeof(TransformEntry) == 32u, "TransformEntry ABI size mismatch");

struct SlugBandHeader {
    float4 bbox_em;       // [min_x, min_y, max_x, max_y]
    uint   h_band_offset;
    uint   band_counts;   // [0..15]: num_h, [16..31]: num_v
    uint   index_base;
    uint   curve_base;
};
static_assert(sizeof(SlugBandHeader) == 32u, "SlugBandHeader ABI size mismatch");

struct PaintShadingRecord {
    uint4  header;  // [kind, stop_offset_or_tex_idx, stop_count_or_flags, extend_or_stride]
    float4 params0;
    float4 params1;
    float4 params2;
};
static_assert(sizeof(PaintShadingRecord) == 64u, "PaintShadingRecord ABI size mismatch");

struct ShadingColorEntry {
    float4 rgba;
};
static_assert(sizeof(ShadingColorEntry) == 16u, "ShadingColorEntry ABI size mismatch");

struct VsOut {
    float4 pos          [[position]];
    uint   instance_idx [[flat]];
};

// On-chip TBDR programmable blending attachments (`[[raster_order_group(0)]]`).
struct TileAttachments {
    half4 root  [[color(0), raster_order_group(0)]];
    half4 grp1  [[color(1), raster_order_group(0)]];
    half4 grp2  [[color(2), raster_order_group(0)]];
    half4 masks [[color(3), raster_order_group(0)]];
};

// =================================================================================================
// Vertex Shader: Expand `vertex_id` (0..3 triangle strip) directly from `bbox_q12_4` (+1 px AA pad)
// =================================================================================================
vertex VsOut slug_tbdr_vs(
    uint vertex_id   [[vertex_id]],
    uint instance_id [[instance_id]],
    constant ViewportUniforms&  vp        [[buffer(0)]],
    device const PrimitiveInstance* insts [[buffer(1)]],
    constant uint& base_instance          [[buffer(7)]]
) {
    uint idx = base_instance + instance_id;
    PrimitiveInstance inst = insts[idx];
    uint kind = inst.kind_blend_meta & 0xFFu;

    // `PRIM_CLIP_PUSH` / `PRIM_CLIP_POP` must update `tile.masks` across the entire viewport so
    // pixels outside the clip shape's `bbox_q12_4` are properly masked to `0.0` (matching Vulkan ROAA).
    if (kind == PRIM_CLIP_PUSH || kind == PRIM_CLIP_POP) {
        float2 ndc = float2(
            (vertex_id & 1u) != 0u ? 1.0f : -1.0f,
            (vertex_id & 2u) != 0u ? -1.0f : 1.0f
        );
        VsOut out;
        out.pos = float4(ndc, 0.0f, 1.0f);
        out.instance_idx = idx;
        return out;
    }

    float2 p0 = float2(float(inst.bbox_q12_4.x), float(inst.bbox_q12_4.y)) * vp.bbox_inv_scale;
    float2 p1 = float2(float(inst.bbox_q12_4.z), float(inst.bbox_q12_4.w)) * vp.bbox_inv_scale;

    // Live interactive zoom & pan in viewport pixel coordinates (bbox_q12_4 is already AA-padded & scissor-clipped)
    float2 v0 = p0 * vp.zoom_pan.xy + vp.zoom_pan.zw;
    float2 v1 = p1 * vp.zoom_pan.xy + vp.zoom_pan.zw;

    float2 corner = float2(
        (vertex_id & 1u) != 0u ? v1.x : v0.x,
        (vertex_id & 2u) != 0u ? v1.y : v0.y
    );

    float2 ndc = float2(
        (corner.x * vp.inv_viewport_size.x) * 2.0f - 1.0f,
        1.0f - (corner.y * vp.inv_viewport_size.y) * 2.0f
    );

    VsOut out;
    out.pos = float4(ndc, 0.0f, 1.0f);
    out.instance_idx = idx;
    return out;
}

// =================================================================================================
// Analytical Helpers: Interval Overlap AA, SDF Rect, SDF Line Capsule
// =================================================================================================
inline float interval_cov_1d(float center, float lo, float hi) {
    return max(0.0f, min(center + 0.5f, hi) - max(center - 0.5f, lo));
}

inline float eval_sdf_rect(
    float2 page_px,
    float2 zoom,
    TransformEntry tr,
    float stroke_half_w_px,
    bool is_stroked
) {
    float lx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    float ly = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    float sx = max(tr.px_scale.x / max(zoom.x, 1e-4f), 1e-6f);
    float sy = max(tr.px_scale.y / max(zoom.y, 1e-4f), 1e-6f);
    float w_out = 1.0f / sx;
    float h_out = 1.0f / sy;
    float x_out = lx * w_out;
    float y_out = ly * h_out;

    if (!is_stroked) {
        return clamp(interval_cov_1d(x_out, 0.0f, w_out) * interval_cov_1d(y_out, 0.0f, h_out), 0.0f, 1.0f);
    }

    float z_iso = sqrt(max(zoom.x * zoom.y, 1e-6f));
    float hw = max(stroke_half_w_px * z_iso, 0.0f);
    float outer = interval_cov_1d(x_out, -hw, w_out + hw) * interval_cov_1d(y_out, -hw, h_out + hw);
    float inner = 0.0f;
    if (w_out > 2.0f * hw && h_out > 2.0f * hw) {
        inner = interval_cov_1d(x_out, hw, w_out - hw) * interval_cov_1d(y_out, hw, h_out - hw);
    }
    return clamp(outer - inner, 0.0f, 1.0f);
}

inline float eval_sdf_line_capsule(
    float2 page_px,
    float2 zoom,
    TransformEntry tr,
    uint cap_style
) {
    float z_iso = sqrt(max(zoom.x * zoom.y, 1e-6f));
    float lx = (tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4) * z_iso;
    float ly = (tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5) * z_iso;
    float len_out = tr.px_scale.x * z_iso;
    float hw = max(tr.px_scale.y * z_iso, 0.0f);

    if (cap_style == 0u) {
        // Butt cap: exact box [0, len] x [-hw, +hw]
        return clamp(interval_cov_1d(lx, 0.0f, len_out) * interval_cov_1d(ly, -hw, hw), 0.0f, 1.0f);
    } else if (cap_style == 2u) {
        // Square cap: exact box [-hw, len + hw] x [-hw, +hw]
        return clamp(interval_cov_1d(lx, -hw, len_out + hw) * interval_cov_1d(ly, -hw, hw), 0.0f, 1.0f);
    } else {
        // Round cap: exact capsule SDF
        float cx = clamp(lx, 0.0f, len_out);
        float d = length(float2(lx - cx, ly));
        float cov = clamp(hw + 0.5f - d, 0.0f, 1.0f);
        if (hw < 0.5f) {
            cov *= clamp(2.0f * hw, 0.0f, 1.0f);
        }
        return cov;
    }
}

// =================================================================================================
// Analytical Slug Quadratic Curve Band Evaluation (Lengyel 2017)
// =================================================================================================
inline uint slug_root_code(float y0, float y1, float y2) {
    uint shift = (y0 > 0.0f ? 2u : 0u) | (y1 > 0.0f ? 4u : 0u) | (y2 > 0.0f ? 8u : 0u);
    return (0x2E74u >> shift) & 3u;
}

inline float eval_slug_single_tap(
    float nx,
    float ny,
    float px_per_norm_x,
    float px_per_norm_y,
    SlugBandHeader hdr,
    device const ushort2* bands,
    device const ushort*  curve_indices,
    device const half4*   curves_f16,
    bool even_odd
) {
    uint num_h = hdr.band_counts & 0xFFFFu;
    uint num_v = (hdr.band_counts >> 16) & 0xFFFFu;
    if (num_h == 0u || num_v == 0u) {
        return 0.0f;
    }

    half x_cut = half(nx - 0.5f / px_per_norm_x - 5e-4f);
    half y_cut = half(ny - 0.5f / px_per_norm_y - 5e-4f);

    // Horizontal ray (+X) coverage (native FP16 curves & coverage/weight accumulators)
    half xcov = 0.0h;
    half xwgt = 0.0h;
    int h_idx = clamp(int(floor(ny * float(num_h))), 0, int(num_h) - 1);
    ushort2 hb = bands[hdr.h_band_offset + uint(h_idx)];
    uint h_count = uint(hb.x);
    uint h_start = hdr.index_base + uint(hb.y);

    for (uint i = 0u; i < h_count; ++i) {
        uint ci = hdr.curve_base + uint(curve_indices[h_start + i]);
        half4 c0 = curves_f16[ci];
        half2 c1 = curves_f16[ci + 1u].xy;
        if (max(max(c0.x, c0.z), c1.x) < x_cut) {
            break;
        }
        float y0 = float(c0.y) - ny;
        float y1 = float(c0.w) - ny;
        float y2 = float(c1.y) - ny;
        uint code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }
        float x0 = float(c0.x) - nx;
        float x1 = float(c0.z) - nx;
        float x2 = float(c1.x) - nx;
        half rx1, rx2;
        if (all(c0.zw == c1)) {
            float denom = y0 - y2;
            float s = abs(denom) > 1e-7f ? (y0 / denom) : 0.0f;
            rx1 = half((x0 + s * (x2 - x0)) * px_per_norm_x);
            rx2 = rx1;
        } else {
            float a = y0 - 2.0f * y1 + y2;
            float b = y0 - y1;
            float t1, t2;
            if (abs(a) < 1e-5f) {
                t1 = abs(b) > 1e-7f ? (y0 / (2.0f * b)) : 0.0f;
                t2 = t1;
            } else {
                float d = sqrt(max(b * b - a * y0, 0.0f));
                float inv_a = 1.0f / a;
                t1 = (b - d) * inv_a;
                t2 = (b + d) * inv_a;
            }
            float ax = x0 - 2.0f * x1 + x2;
            float bx = 2.0f * (x1 - x0);
            rx1 = half(((ax * t1 + bx) * t1 + x0) * px_per_norm_x);
            rx2 = half(((ax * t2 + bx) * t2 + x0) * px_per_norm_x);
        }
        if ((code & 1u) != 0u) {
            xcov += saturate(rx1 + 0.5h);
            xwgt = max(xwgt, saturate(1.0h - abs(rx1) * 2.0h));
        }
        if (code > 1u) {
            xcov -= saturate(rx2 + 0.5h);
            xwgt = max(xwgt, saturate(1.0h - abs(rx2) * 2.0h));
        }
    }

    // Vertical ray (+Y) coverage (native FP16 curves & coverage/weight accumulators)
    half ycov = 0.0h;
    half ywgt = 0.0h;
    int v_idx = clamp(int(floor(nx * float(num_v))), 0, int(num_v) - 1);
    ushort2 vb = bands[hdr.h_band_offset + num_h + uint(v_idx)];
    uint v_count = uint(vb.x);
    uint v_start = hdr.index_base + uint(vb.y);

    for (uint i = 0u; i < v_count; ++i) {
        uint ci = hdr.curve_base + uint(curve_indices[v_start + i]);
        half4 c0 = curves_f16[ci];
        half2 c1 = curves_f16[ci + 1u].xy;
        if (max(max(c0.y, c0.w), c1.y) < y_cut) {
            break;
        }
        float x0 = float(c0.x) - nx;
        float x1 = float(c0.z) - nx;
        float x2 = float(c1.x) - nx;
        uint code = slug_root_code(x0, x1, x2);
        if (code == 0u) {
            continue;
        }
        float y0 = float(c0.y) - ny;
        float y1 = float(c0.w) - ny;
        float y2 = float(c1.y) - ny;
        half ry1, ry2;
        if (all(c0.zw == c1)) {
            float denom = x0 - x2;
            float s = abs(denom) > 1e-7f ? (x0 / denom) : 0.0f;
            ry1 = half((y0 + s * (y2 - y0)) * px_per_norm_y);
            ry2 = ry1;
        } else {
            float a = x0 - 2.0f * x1 + x2;
            float b = x0 - x1;
            float t1, t2;
            if (abs(a) < 1e-5f) {
                t1 = abs(b) > 1e-7f ? (x0 / (2.0f * b)) : 0.0f;
                t2 = t1;
            } else {
                float d = sqrt(max(b * b - a * x0, 0.0f));
                float inv_a = 1.0f / a;
                t1 = (b - d) * inv_a;
                t2 = (b + d) * inv_a;
            }
            float ay = y0 - 2.0f * y1 + y2;
            float by = 2.0f * (y1 - y0);
            ry1 = half(((ay * t1 + by) * t1 + y0) * px_per_norm_y);
            ry2 = half(((ay * t2 + by) * t2 + y0) * px_per_norm_y);
        }
        if ((code & 1u) != 0u) {
            ycov -= saturate(ry1 + 0.5h);
            ywgt = max(ywgt, saturate(1.0h - abs(ry1) * 2.0h));
        }
        if (code > 1u) {
            ycov += saturate(ry2 + 0.5h);
            ywgt = max(ywgt, saturate(1.0h - abs(ry2) * 2.0h));
        }
    }

    // Lengyel Eq. 14 weighted dual-axis combine
    half weighted = (xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, 1.0h / 16384.0h);
    half cov = max(abs(weighted), min(abs(xcov), abs(ycov)));
    if (even_odd) {
        half f = fract(cov * 0.5h);
        cov = 1.0h - abs(1.0h - 2.0h * f);
    }
    return float(saturate(cov));
}

inline float eval_slug_adaptive(
    float2 page_px,
    float2 zoom,
    TransformEntry tr,
    SlugBandHeader hdr,
    device const ushort2* bands,
    device const ushort*  curve_indices,
    device const half4*   curves_f16,
    bool even_odd
) {
    float ext_x = max(hdr.bbox_em.z - hdr.bbox_em.x, 1e-6f);
    float ext_y = max(hdr.bbox_em.w - hdr.bbox_em.y, 1e-6f);
    float em_x = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    float em_y = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    float nx = (em_x - hdr.bbox_em.x) / ext_x;
    float ny = (em_y - hdr.bbox_em.y) / ext_y;

    float em_px_x = max(tr.px_scale.x / max(zoom.x, 1e-4f), 1e-6f);
    float em_px_y = max(tr.px_scale.y / max(zoom.y, 1e-4f), 1e-6f);
    float px_per_norm_x = ext_x / em_px_x;
    float px_per_norm_y = ext_y / em_px_y;

    float margin_x = 1.0f / px_per_norm_x;
    float margin_y = 1.0f / px_per_norm_y;
    if (nx < -margin_x || nx > 1.0f + margin_x || ny < -margin_y || ny > 1.0f + margin_y) {
        return 0.0f;
    }

    float min_proj = min(px_per_norm_x, px_per_norm_y);
    // Campaign 3.2 (`macos_exp_009`): 8.0 px empirical knee — keeps 10pt body text within -0.00018
    // SSIM (exact at 25%/50%/CAD) while eliminating 4x RGSS work on >=8px headings & zoomed glyphs.
    if (min_proj < 8.0f) {
        float inv_zx = 1.0f / max(zoom.x, 1e-4f);
        float inv_zy = 1.0f / max(zoom.y, 1e-4f);
        float dnx_dx = (tr.m0 * inv_zx) / ext_x;
        float dny_dx = (tr.m1 * inv_zx) / ext_y;
        float dnx_dy = (tr.m2 * inv_zy) / ext_x;
        float dny_dy = (tr.m3 * inv_zy) / ext_y;
        // 4-tap Rotated-Grid Supersampling (RGSS) for micro & small body text (< 12 px)
        const float2 rgss[4] = {
            float2(-0.375f, -0.125f),
            float2( 0.125f, -0.375f),
            float2( 0.375f,  0.125f),
            float2(-0.125f,  0.375f)
        };
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            float ox = rgss[k].x;
            float oy = rgss[k].y;
            sum += eval_slug_single_tap(
                nx + ox * dnx_dx + oy * dnx_dy,
                ny + ox * dny_dx + oy * dny_dy,
                px_per_norm_x * 2.0f,
                px_per_norm_y * 2.0f,
                hdr, bands, curve_indices, curves_f16, even_odd
            );
        }
        return clamp(sum * 0.25f, 0.0f, 1.0f);
    }

    return eval_slug_single_tap(
        nx, ny, px_per_norm_x, px_per_norm_y, hdr, bands, curve_indices, curves_f16, even_odd
    );
}

// =================================================================================================
// Shading Evaluation (Axial + Radial LUT with PDF Extend & Background)
// =================================================================================================
inline float4 sample_shading_lut(
    float u,
    uint offset,
    uint count,
    device const ShadingColorEntry* lut
) {
    if (count == 0u) {
        return float4(0.0f);
    }
    float f = clamp(u, 0.0f, 1.0f) * float(count - 1u);
    uint i0 = uint(floor(f));
    uint i1 = min(i0 + 1u, count - 1u);
    float frac = f - float(i0);
    return mix(lut[offset + i0].rgba, lut[offset + i1].rgba, frac);
}

inline float4 eval_shading(
    float2 page_px,
    TransformEntry tr,
    PaintShadingRecord rec,
    device const ShadingColorEntry* lut
) {
    float sx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    float sy = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    uint kind = rec.header.x;
    uint offset = rec.header.y;
    uint count = rec.header.z;
    uint extend = rec.header.w;
    bool ext0 = (extend & 1u) != 0u;
    bool ext1 = (extend & 2u) != 0u;

    float u = 0.0f;
    bool valid = false;

    if (kind == PAINT_AXIAL) {
        float2 p0 = rec.params0.xy;
        float2 p1 = rec.params0.zw;
        float2 d = p1 - p0;
        float denom = dot(d, d);
        if (denom > 1e-9f) {
            u = dot(float2(sx, sy) - p0, d) / denom;
            valid = true;
        }
    } else if (kind == PAINT_RADIAL) {
        float2 c0 = rec.params0.xy;
        float  r0 = rec.params0.z;
        float2 c1 = float2(rec.params0.w, rec.params1.x);
        float  r1 = rec.params1.y;
        float2 dc = c1 - c0;
        float  dr = r1 - r0;
        float2 dp = float2(sx, sy) - c0;
        float a = dot(dc, dc) - dr * dr;
        float b = -2.0f * (dot(dp, dc) + r0 * dr);
        float c = dot(dp, dp) - r0 * r0;
        if (abs(a) < 1e-7f) {
            if (abs(b) > 1e-7f) {
                float s = -c / b;
                if (r0 + s * dr >= 0.0f) {
                    u = s;
                    valid = true;
                }
            }
        } else {
            float disc = b * b - 4.0f * a * c;
            if (disc >= 0.0f) {
                float sq = sqrt(disc);
                float s1 = (-b + sq) / (2.0f * a);
                float s0 = (-b - sq) / (2.0f * a);
                float hi = max(s0, s1);
                float lo = min(s0, s1);
                if (r0 + hi * dr >= 0.0f && (hi >= 0.0f || ext0) && (hi <= 1.0f || ext1)) {
                    u = hi;
                    valid = true;
                } else if (r0 + lo * dr >= 0.0f && (lo >= 0.0f || ext0) && (lo <= 1.0f || ext1)) {
                    u = lo;
                    valid = true;
                }
            }
        }
    }

    if (!valid || (u < 0.0f && !ext0) || (u > 1.0f && !ext1)) {
        return rec.params2; // Background (a == 0 if transparent)
    }
    return sample_shading_lut(u, offset, count, lut);
}

// =================================================================================================
// All 16 PDF 1.4 Blend Modes in `half4` Registers (Separable + Non-Separable HSL)
// =================================================================================================
inline half pdf_lum(half3 c) {
    return 0.30h * c.r + 0.59h * c.g + 0.11h * c.b;
}

inline half3 pdf_clip_color(half3 c) {
    half l = pdf_lum(c);
    half n = min(c.r, min(c.g, c.b));
    half x = max(c.r, max(c.g, c.b));
    if (n < 0.0h) {
        c = l + ((c - l) * l) / max(l - n, 1e-4h);
    }
    if (x > 1.0h) {
        c = l + ((c - l) * (1.0h - l)) / max(x - l, 1e-4h);
    }
    return clamp(c, 0.0h, 1.0h);
}

inline half3 pdf_set_lum(half3 c, half l) {
    return pdf_clip_color(c + (l - pdf_lum(c)));
}

inline half pdf_sat(half3 c) {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

inline half3 pdf_set_sat(half3 c, half s) {
    half mn = min(c.r, min(c.g, c.b));
    half mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {
        return half3(0.0h);
    }
    half3 res = (c - mn) * (s / (mx - mn));
    return clamp(res, 0.0h, 1.0h);
}

inline half pdf_blend_chan(half cb, half cs, uint mode) {
    switch (mode) {
        case 1u: return cb * cs; // Multiply
        case 2u: return cb + cs - cb * cs; // Screen
        case 3u: return cb <= 0.5h ? (2.0h * cb * cs) : (1.0h - 2.0h * (1.0h - cb) * (1.0h - cs)); // Overlay
        case 4u: return min(cb, cs); // Darken
        case 5u: return max(cb, cs); // Lighten
        case 6u: return cb == 0.0h ? 0.0h : (cs >= 1.0h ? 1.0h : min(1.0h, cb / max(1.0h - cs, 1e-4h))); // ColorDodge
        case 7u: return cb >= 1.0h ? 1.0h : (cs == 0.0h ? 0.0h : 1.0h - min(1.0h, (1.0h - cb) / max(cs, 1e-4h))); // ColorBurn
        case 8u: return cs <= 0.5h ? (2.0h * cb * cs) : (1.0h - 2.0h * (1.0h - cb) * (1.0h - cs)); // HardLight
        case 9u: { // SoftLight
            if (cs <= 0.5h) {
                return cb - (1.0h - 2.0h * cs) * cb * (1.0h - cb);
            } else {
                half d = cb <= 0.25h ? (((16.0h * cb - 12.0h) * cb + 4.0h) * cb) : sqrt(max(cb, 0.0h));
                return cb + (2.0h * cs - 1.0h) * (d - cb);
            }
        }
        case 10u: return abs(cb - cs); // Difference
        case 11u: return cb + cs - 2.0h * cb * cs; // Exclusion
        default: return cs; // Normal
    }
}

inline half4 pdf_composite_premul(half4 dst, half4 src, uint blend_mode) {
    if (src.a <= 0.0h) {
        return dst;
    }
    if (blend_mode == 0u || dst.a <= 0.0h) {
        // Porter-Duff SrcOver in premultiplied half4
        return src + dst * (1.0h - src.a);
    }
    half3 cb = dst.rgb / max(dst.a, 1e-4h);
    half3 cs = src.rgb / max(src.a, 1e-4h);
    half3 b;
    if (blend_mode <= 11u) {
        b = half3(
            pdf_blend_chan(cb.r, cs.r, blend_mode),
            pdf_blend_chan(cb.g, cs.g, blend_mode),
            pdf_blend_chan(cb.b, cs.b, blend_mode)
        );
    } else if (blend_mode == 12u) {
        b = pdf_set_lum(pdf_set_sat(cs, pdf_sat(cb)), pdf_lum(cb)); // Hue
    } else if (blend_mode == 13u) {
        b = pdf_set_lum(pdf_set_sat(cb, pdf_sat(cs)), pdf_lum(cb)); // Saturation
    } else if (blend_mode == 14u) {
        b = pdf_set_lum(cs, pdf_lum(cb)); // Color
    } else {
        b = pdf_set_lum(cb, pdf_lum(cs)); // Luminosity
    }
    // PDF 1.4 Eq. (7.2): premultiplied composite with blend function B(Cb, Cs)
    half3 out_rgb = (1.0h - dst.a) * src.rgb + (1.0h - src.a) * dst.rgb + (dst.a * src.a) * b;
    half  out_a   = src.a + dst.a * (1.0h - src.a);
    return half4(clamp(out_rgb, 0.0h, 1.0h), clamp(out_a, 0.0h, 1.0h));
}

inline half4 unpack_premul_rgba8(uint packed) {
    return half4(
        half(packed & 0xFFu) / 255.0h,
        half((packed >> 8) & 0xFFu) / 255.0h,
        half((packed >> 16) & 0xFFu) / 255.0h,
        half((packed >> 24) & 0xFFu) / 255.0h
    );
}

inline half4 eval_image_quad(
    float2 page_px,
    float2 zoom,
    TransformEntry tr,
    PrimitiveInstance inst,
    uint flags,
    device const PaintShadingRecord* paints,
    texture2d<half> img_rgba_tex,
    texture2d<uint> img_1bpp_tex
) {
    float edge_cov = eval_sdf_rect(page_px, zoom, tr, 0.0f, false);
    if (edge_cov <= 0.0f) {
        return half4(0.0h);
    }
    float lx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    float ly = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    float2 uv_c = clamp(float2(lx, 1.0f - ly), float2(0.0f), float2(1.0f));
    PaintShadingRecord rec = paints[inst.paint_or_color];
    if ((flags & FLAG_ONE_BPP_BITPLANE) != 0u) {
        int img_w = int(rec.params1.x);
        int img_h = int(rec.params1.y);
        bool black_is_1 = rec.params1.z > 0.5f;
        float fx = uv_c.x * float(img_w);
        float fy = uv_c.y * float(img_h);
        float step_x = (tr.px_scale.x / max(zoom.x, 1e-4f)) * float(img_w);
        float step_y = (tr.px_scale.y / max(zoom.y, 1e-4f)) * float(img_h);
        float ink = 0.0f;
        if (step_x > 1.2f || step_y > 1.2f) {
            float hx = step_x * 0.25f;
            float hy = step_y * 0.25f;
            const float2 taps[4] = {
                float2(-hx, -hy), float2(hx, -hy),
                float2(-hx,  hy), float2(hx,  hy)
            };
            for (int t = 0; t < 4; ++t) {
                int sx = clamp(int(floor(fx + taps[t].x)), 0, max(img_w - 1, 0));
                int sy = clamp(int(floor(fy + taps[t].y)), 0, max(img_h - 1, 0));
                uint byte_val = img_1bpp_tex.read(uint2(uint(sx >> 3), uint(sy))).r;
                uint bit = (byte_val >> (7u - uint(sx & 7))) & 1u;
                ink += (black_is_1 ? (bit == 1u) : (bit == 0u)) ? 1.0f : 0.0f;
            }
            ink *= 0.25f;
        } else {
            int sx = clamp(int(floor(fx)), 0, max(img_w - 1, 0));
            int sy = clamp(int(floor(fy)), 0, max(img_h - 1, 0));
            uint byte_val = img_1bpp_tex.read(uint2(uint(sx >> 3), uint(sy))).r;
            uint bit = (byte_val >> (7u - uint(sx & 7))) & 1u;
            ink = (black_is_1 ? (bit == 1u) : (bit == 0u)) ? 1.0f : 0.0f;
        }
        if ((flags & FLAG_STROKED_OR_MASK) != 0u) {
            return half4(rec.params2) * half(ink * edge_cov);
        }
        half luma = half(1.0f - ink);
        half a = half(inst.aux_f16.y) * half(edge_cov);
        return half4(luma * a, luma * a, luma * a, a);
    }
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    return img_rgba_tex.sample(lin, uv_c) * inst.aux_f16.y * half(edge_cov);
}

// =================================================================================================
// Fragment Shader: Single-Pass Programmable Blending (`[[raster_order_group(0)]]`)
// =================================================================================================
fragment TileAttachments slug_tbdr_fs(
    VsOut in [[stage_in]],
    TileAttachments tile,
    constant ViewportUniforms&         vp            [[buffer(0)]],
    device const PrimitiveInstance*    insts         [[buffer(1)]],
    device const TransformEntry*       transforms    [[buffer(2)]],
    device const SlugBandHeader*       headers       [[buffer(3)]],
    device const ushort2*              bands         [[buffer(4)]],
    device const ushort*               curve_indices [[buffer(5)]],
    device const half4*                curves_f16    [[buffer(6)]],
    device const PaintShadingRecord*   paints        [[buffer(8)]],
    device const ShadingColorEntry*    shading_lut   [[buffer(9)]],
    texture2d<half>                    img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]]
) {
    PrimitiveInstance inst = insts[in.instance_idx];
    uint kind       = inst.kind_blend_meta & 0xFFu;
    uint blend_mode = (inst.kind_blend_meta >> 8) & 0xFFu;
    uint slot       = (inst.kind_blend_meta >> 16) & 0xFFu;
    uint flags      = (inst.kind_blend_meta >> 24) & 0xFFu;

    // Viewport pixel center -> page device coordinate
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));

    // Handle structural clip & transparency group ops directly in on-chip tile memory!
    if (kind == PRIM_CLIP_PUSH) {
        float cov = 0.0f;
        float2 p0 = float2(float(inst.bbox_q12_4.x), float(inst.bbox_q12_4.y)) * vp.bbox_inv_scale;
        float2 p1 = float2(float(inst.bbox_q12_4.z), float(inst.bbox_q12_4.w)) * vp.bbox_inv_scale;
        if (page_px.x >= p0.x && page_px.x <= p1.x && page_px.y >= p0.y && page_px.y <= p1.y) {
            TransformEntry tr = transforms[inst.inv_ctm_idx];
            SlugBandHeader hdr = headers[inst.payload_a];
            cov = eval_slug_adaptive(
                page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u
            );
        }
        if ((flags & FLAG_CLIP_INTERSECT) == 0u) {
            tile.masks.g = tile.masks.r;
        }
        tile.masks.r = tile.masks.r * half(cov);
        return tile;
    }
    if (kind == PRIM_CLIP_POP) {
        tile.masks.r = tile.masks.g;
        tile.masks.g = 1.0h;
        return tile;
    }
    if (kind == PRIM_GROUP_PUSH) {
        bool isolated = (flags & FLAG_ISOLATED_GROUP) != 0u;
        bool knockout = (flags & FLAG_KNOCKOUT_GROUP) != 0u;
        half4 init_color = isolated ? half4(0.0h) : (slot == 1u ? tile.root : tile.grp1);
        if (slot == 1u) {
            tile.grp1 = init_color;
        } else if (slot == 2u) {
            tile.grp2 = init_color;
        }
        if (knockout) {
            tile.masks.a = init_color.a;
        }
        return tile;
    }
    if (kind == PRIM_GROUP_POP) {
        half4 grp_src = (slot == 1u) ? tile.grp1 : tile.grp2;
        half opacity = inst.aux_f16.y;
        if ((flags & FLAG_HAS_SMASK) != 0u) {
            half sm = tile.masks.b;
            grp_src *= sm;
        }
        grp_src *= opacity;
        if (inst.payload_a == 0u) {
            tile.root = pdf_composite_premul(tile.root, grp_src, blend_mode);
        } else if (inst.payload_a == 1u) {
            tile.grp1 = pdf_composite_premul(tile.grp1, grp_src, blend_mode);
        }
        if (slot == 1u) {
            tile.grp1 = half4(0.0h);
        } else if (slot == 2u) {
            tile.grp2 = half4(0.0h);
        }
        return tile;
    }

    // Evaluate active clip early-out
    half clip_cov = tile.masks.r;
    if (clip_cov <= 0.0h) {
        return tile;
    }

    TransformEntry tr = transforms[inst.inv_ctm_idx];
    half4 src = half4(0.0h);

    if (kind == PRIM_SDF_RECT) {
        float cov = eval_sdf_rect(
            page_px, vp.zoom_pan.xy, tr, float(inst.aux_f16.x), (flags & FLAG_STROKED_OR_MASK) != 0u
        );
        half4 col = (flags & FLAG_PAINT_INDIRECT) != 0u
            ? half4(paints[inst.paint_or_color].params0)
            : unpack_premul_rgba8(inst.paint_or_color);
        src = col * half(cov);
    } else if (kind == PRIM_SDF_LINE_CAPSULE) {
        float cov = eval_sdf_line_capsule(page_px, vp.zoom_pan.xy, tr, inst.payload_a);
        half4 col = (flags & FLAG_PAINT_INDIRECT) != 0u
            ? half4(paints[inst.paint_or_color].params0)
            : unpack_premul_rgba8(inst.paint_or_color);
        src = col * half(cov);
    } else if (kind == PRIM_SLUG_SHAPE) {
        SlugBandHeader hdr = headers[inst.payload_a];
        float cov = eval_slug_adaptive(
            page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u
        );
        half4 col = (flags & FLAG_PAINT_INDIRECT) != 0u
            ? half4(paints[inst.paint_or_color].params0)
            : unpack_premul_rgba8(inst.paint_or_color);
        src = col * half(cov);
    } else if (kind == PRIM_IMAGE_QUAD) {
        src = eval_image_quad(page_px, vp.zoom_pan.xy, tr, inst, flags, paints, img_rgba_tex, img_1bpp_tex);
    } else if (kind == PRIM_SHADING_QUAD) {
        PaintShadingRecord rec = paints[inst.paint_or_color];
        float4 sh = eval_shading(page_px, tr, rec, shading_lut);
        src = half4(sh) * inst.aux_f16.y;
    }

    src *= clip_cov;
    if (slot == 0u) {
        tile.root = pdf_composite_premul(tile.root, src, blend_mode);
    } else if (slot == 1u) {
        tile.grp1 = pdf_composite_premul(tile.grp1, src, blend_mode);
    } else {
        tile.grp2 = pdf_composite_premul(tile.grp2, src, blend_mode);
    }
    return tile;
}

// =================================================================================================
// Specialized 1-Attachment Hardware-ROP Fragment Shader (`MTLFunctionConstantValues`)
// FC_ROP_MODE: 1 = SDF-only (PSO_FAST_SDF_ROP), 2 = Slug-only (PSO_FAST_SLUG_ROP), 3 = General ROP
// Eliminates tile SRAM readback (`grp1`/`grp2`/`masks`), HSL blend math, and unused solver paths!
// =================================================================================================
constant uint FC_ROP_MODE [[function_constant(0)]];

fragment half4 slug_rop_fs(
    VsOut in [[stage_in]],
    constant ViewportUniforms&         vp            [[buffer(0)]],
    device const PrimitiveInstance*    insts         [[buffer(1)]],
    device const TransformEntry*       transforms    [[buffer(2)]],
    device const SlugBandHeader*       headers       [[buffer(3)]],
    device const ushort2*              bands         [[buffer(4)]],
    device const ushort*               curve_indices [[buffer(5)]],
    device const half4*                curves_f16    [[buffer(6)]],
    device const PaintShadingRecord*   paints        [[buffer(8)]],
    device const ShadingColorEntry*    shading_lut   [[buffer(9)]],
    texture2d<half>                    img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]]
) {
    PrimitiveInstance inst = insts[in.instance_idx];
    uint kind  = inst.kind_blend_meta & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24) & 0xFFu;
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));
    TransformEntry tr = transforms[inst.inv_ctm_idx];

    if (FC_ROP_MODE == 1u) {
        float cov = (kind == PRIM_SDF_RECT)
            ? eval_sdf_rect(page_px, vp.zoom_pan.xy, tr, float(inst.aux_f16.x), (flags & FLAG_STROKED_OR_MASK) != 0u)
            : eval_sdf_line_capsule(page_px, vp.zoom_pan.xy, tr, inst.payload_a);
        if (cov <= 0.0f) {
            discard_fragment();
        }
        half4 col = (flags & FLAG_PAINT_INDIRECT) != 0u
            ? half4(paints[inst.paint_or_color].params0)
            : unpack_premul_rgba8(inst.paint_or_color);
        return col * half(cov);
    }

    if (FC_ROP_MODE == 2u) {
        SlugBandHeader hdr = headers[inst.payload_a];
        float cov = eval_slug_adaptive(
            page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u
        );
        if (cov <= 0.0f) {
            discard_fragment();
        }
        half4 col = (flags & FLAG_PAINT_INDIRECT) != 0u
            ? half4(paints[inst.paint_or_color].params0)
            : unpack_premul_rgba8(inst.paint_or_color);
        return col * half(cov);
    }

    // FC_ROP_MODE == 3u: Image & Shading ROP (`kind_to_rop_mode` routes SDF -> 1, Slug -> 2)
    half4 src = half4(0.0h);
    if (kind == PRIM_IMAGE_QUAD) {
        src = eval_image_quad(page_px, vp.zoom_pan.xy, tr, inst, flags, paints, img_rgba_tex, img_1bpp_tex);
    } else if (kind == PRIM_SHADING_QUAD) {
        src = half4(eval_shading(page_px, tr, paints[inst.paint_or_color], shading_lut)) * inst.aux_f16.y;
    }
    if (src.a <= 0.0h && src.r <= 0.0h && src.g <= 0.0h && src.b <= 0.0h) {
        discard_fragment();
    }
    return src;
}
