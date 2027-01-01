// =================================================================================================
// pedefeitor v2 — Apple7 (M1 / M1 Pro) TBDR Analytical Slug + SDF + Full ISO 32000-1 Parity Shader
//
// Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
// (https://jcgt.org/published/0006/02/02/), MIT License / Public Domain Patent Dedication.
//
// Hardware Architecture Invariants:
// - Tier 1 (Hardware ROP): 1-attachment specialized PSOs (`slug_rop_fs`, `FC_ROP_MODE` 1..3).
// - Tier 2 (Single-Pass Apple7 TBDR <= 28.6 KiB / 32x32 tile):
//     color(0) root  : RGBA8Unorm  (4 B/px * 1024 =  4,096 B) StorageModeShared / IOSurface
//     color(1) grp1  : RGBA16Float (8 B/px * 1024 =  8,192 B) MTLStorageModeMemoryless, DontCare
//     color(2) grp2  : RGBA16Float (8 B/px * 1024 =  8,192 B) MTLStorageModeMemoryless, DontCare
//     color(3) masks : RGBA16Float (8 B/px * 1024 =  8,192 B) MTLStorageModeMemoryless, DontCare
//   Total on-chip color tile footprint per 32x32 tile = 28,672 B (28.0 KiB <= 28.6 KiB <= 32 KiB)
// - Tier 3 (Exact Full-State ISO 32000-1): unbounded R8Unorm clip stack (`slug_clip_r8_fs`),
//   2-MRT Normal group coalescing (`slug_group_mrt_fs`), 2-MRT `(C_s*q, q) + f` element split
//   (`slug_elem_split_fs`), and exact scissored compute resolve (`slug_resolve_cs`) for
//   non-isolated backdrop removal (§11.4.5), knockout groups (§11.4.6), deep groups (>2),
//   and deep clips (>2).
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
constant uint PRIM_DIRECT_PATH_F32  = 9u;
constant uint PRIM_TILING_PATTERN   = 10u;

// Bitflags (`pedefeitor_core::gpu_abi::prim_flags`)
constant uint FLAG_EVEN_ODD         = 1u << 0;
constant uint FLAG_PAINT_INDIRECT   = 1u << 1;
constant uint FLAG_ONE_BPP_BITPLANE = 1u << 2;
constant uint FLAG_ISOLATED_GROUP   = 1u << 3;
constant uint FLAG_KNOCKOUT_GROUP   = 1u << 4;
constant uint FLAG_HAS_SMASK        = 1u << 5;
constant uint FLAG_CLIP_F32         = 1u << 6;
constant uint FLAG_STROKED_OR_MASK  = 1u << 7;
constant uint FLAG_CLIP_INTERSECT   = 1u << 7;

// Indirect paint kinds (`pedefeitor_core::gpu_abi::paint_kind`)
constant uint PAINT_SOLID           = 0u;
constant uint PAINT_AXIAL           = 1u;
constant uint PAINT_RADIAL          = 2u;
constant uint PAINT_IMAGE           = 3u;

// Image flags (`PaintShadingRecord::header[2]`)
constant uint IMAGE_FLAG_STRAIGHT_16 = 1u << 1;

// Tiling mask kinds (`TilingPatternRecord::meta[1]`)
constant uint TILING_MASK_RECT      = 0u;
constant uint TILING_MASK_SLUG      = 1u;
constant uint TILING_MASK_F32_PATH  = 2u;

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
    ushort4 aux_raw;         // [stroke_half_w_f16, opacity_f16, shape_scale_f16, smask_idx_plus1_u16]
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
    uint4  header;  // [kind, stop_offset_or_tex_idx, stop_count_or_flags, extend_or_mode]
    float4 params0;
    float4 params1;
    float4 params2;
};
static_assert(sizeof(PaintShadingRecord) == 64u, "PaintShadingRecord ABI size mismatch");

struct ShadingColorEntry {
    float4 rgba;
};
static_assert(sizeof(ShadingColorEntry) == 16u, "ShadingColorEntry ABI size mismatch");

struct GpuAuxHeader {
    uint  slug_indices_u32_offset;
    uint  f32_headers_u32_offset;
    uint  f32_bands_u32_offset;
    uint  f32_indices_u32_offset;
    uint  f32_curves_u32_offset;
    uint  tiling_records_u32_offset;
    uint  smask_records_u32_offset;
    uint  flags;
    uint4 smask_atlas_info;
    uint4 _pad;
};
static_assert(sizeof(GpuAuxHeader) == 64u, "GpuAuxHeader ABI size mismatch");

struct ResolveParams {
    uint4 bbox_px;    // [x0, y0, x1, y1]
    uint  op_mode;    // 0 = elem_to_root, 1 = elem_to_group, 2 = group_pop_to_root, 3 = group_pop_to_group
    uint  blend_mode; // PdfBlendMode (0..15)
    uint  flags;      // bit0=isolated, bit1=dst_knockout, bit2=has_clip_tex, bit3=has_smask
    uint  smask_p1;   // 1-based SoftMaskRecord index (0 = none)
    float opacity;    // pop opacity (1.0 for elem_composite)
    float zoom_x;
    float zoom_y;
    float pan_x;
    float pan_y;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};
static_assert(sizeof(ResolveParams) == 64u, "ResolveParams ABI size mismatch");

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

// 2-MRT outputs for Tier 3 group fast path & split element rasterization
struct MrtOut {
    float4 rt0 [[color(0)]];
    float4 rt1 [[color(1)]];
};

// Evaluated primitive components separating straight RGB `cs`, geometric shape `f`, and opacity `q`
struct ElemEval {
    float3 cs;
    float  f;
    float  q;
};

// =================================================================================================
// Aux Field Unpack Helpers (zero f16 NaN-canonicalization risk on u16 smask_idx_plus1!)
// =================================================================================================
inline float aux_stroke_hw(PrimitiveInstance inst) {
    return float(as_type<half>(inst.aux_raw.x));
}

inline float aux_opacity(PrimitiveInstance inst) {
    return clamp(float(as_type<half>(inst.aux_raw.y)), 0.0f, 1.0f);
}

inline float aux_shape_scale(PrimitiveInstance inst) {
    float s = float(as_type<half>(inst.aux_raw.z));
    return s > 0.0f ? s : 1.0f;
}

inline uint aux_smask_p1(PrimitiveInstance inst) {
    return uint(inst.aux_raw.w);
}

inline float4 unpack_premul_rgba8_f32(uint packed) {
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8) & 0xFFu),
        float((packed >> 16) & 0xFFu),
        float((packed >> 24) & 0xFFu)
    ) * (1.0f / 255.0f);
}

inline void premul_to_straight(float4 p, thread float3& cs, thread float& a) {
    a = clamp(p.a, 0.0f, 1.0f);
    if (a > 1e-6f) {
        cs = clamp(p.rgb / a, 0.0f, 1.0f);
    } else {
        cs = float3(0.0f);
        a = 0.0f;
    }
}

// =================================================================================================
// Vertex Shader: Expand `vertex_id` (0..3 triangle strip) directly from `bbox_q12_4`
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

    // `PRIM_CLIP_PUSH` / `PRIM_CLIP_POP` expand full-viewport so pixels outside the clip bbox
    // are cleanly masked to `0.0` in both Tier 2 TBDR and Tier 3 clip passes.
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
// Analytical Helpers: Interval Overlap AA, SDF Rect, SDF Line Capsule (with 4x4 sub-2px discs!)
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
        return clamp(interval_cov_1d(lx, 0.0f, len_out) * interval_cov_1d(ly, -hw, hw), 0.0f, 1.0f);
    } else if (cap_style == 2u) {
        return clamp(interval_cov_1d(lx, -hw, len_out + hw) * interval_cov_1d(ly, -hw, hw), 0.0f, 1.0f);
    } else {
        // Exact 4x4 analytical circle area coverage for sub-2px round-cap zero-length discs
        if (len_out < 0.05f && hw < 2.0f) {
            if (abs(lx) > hw + 0.5f || abs(ly) > hw + 0.5f) {
                return 0.0f;
            }
            float r2 = hw * hw;
            uint hits = 0u;
            const float off[4] = { -0.375f, -0.125f, 0.125f, 0.375f };
            for (int j = 0; j < 4; ++j) {
                float dy = ly + off[j];
                float dy2 = dy * dy;
                for (int i = 0; i < 4; ++i) {
                    float dx = lx + off[i];
                    if (dx * dx + dy2 <= r2) {
                        hits += 1u;
                    }
                }
            }
            return float(hits) * (1.0f / 16.0f);
        }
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
// Analytical Slug Quadratic Curve Band Evaluation (Lengyel 2017) + Axis-Aligned <4px 8-Subrow
// =================================================================================================
inline uint slug_root_code(float y0, float y1, float y2) {
    uint shift = (y0 > 0.0f ? 2u : 0u) | (y1 > 0.0f ? 4u : 0u) | (y2 > 0.0f ? 8u : 0u);
    return (0x2E74u >> shift) & 3u;
}

inline float eval_slug_horiz_only(
    float nx,
    float ny,
    float px_per_norm_x,
    SlugBandHeader hdr,
    device const ushort2* bands,
    device const ushort*  curve_indices,
    device const half4*   curves_f16,
    bool even_odd
) {
    uint num_h = hdr.band_counts & 0xFFFFu;
    if (num_h == 0u || ny < 0.0f || ny > 1.0f) {
        return 0.0f;
    }
    float x_cut = nx - 0.5f / px_per_norm_x - 5e-4f;
    float xcov = 0.0f;
    int h_idx = clamp(int(floor(ny * float(num_h))), 0, int(num_h) - 1);
    ushort2 hb = bands[hdr.h_band_offset + uint(h_idx)];
    uint h_count = uint(hb.x);
    uint h_start = hdr.index_base + uint(hb.y);

    for (uint i = 0u; i < h_count; ++i) {
        uint ci = hdr.curve_base + uint(curve_indices[h_start + i]);
        float4 c0 = float4(curves_f16[ci]);
        float2 c1 = float2(curves_f16[ci + 1u].xy);
        if (max(max(c0.x, c0.z), c1.x) < x_cut) {
            break;
        }
        float y0 = c0.y - ny;
        float y1 = c0.w - ny;
        float y2 = c1.y - ny;
        uint code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }
        float x0 = c0.x - nx;
        float x1 = c0.z - nx;
        float x2 = c1.x - nx;
        float rx1, rx2;
        if (all(c0.zw == c1)) {
            float denom = y0 - y2;
            float s = abs(denom) > 1e-7f ? (y0 / denom) : 0.0f;
            rx1 = (x0 + s * (x2 - x0)) * px_per_norm_x;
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
            rx1 = ((ax * t1 + bx) * t1 + x0) * px_per_norm_x;
            rx2 = ((ax * t2 + bx) * t2 + x0) * px_per_norm_x;
        }
        if ((code & 1u) != 0u) {
            xcov += clamp(rx1 + 0.5f, 0.0f, 1.0f);
        }
        if (code > 1u) {
            xcov -= clamp(rx2 + 0.5f, 0.0f, 1.0f);
        }
    }
    float cov = abs(xcov);
    if (even_odd) {
        float f = fract(cov * 0.5f);
        cov = 1.0f - abs(1.0f - 2.0f * f);
    }
    return clamp(cov, 0.0f, 1.0f);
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

    float x_cut = nx - 0.5f / px_per_norm_x - 5e-4f;
    float y_cut = ny - 0.5f / px_per_norm_y - 5e-4f;

    float xcov = 0.0f;
    float xwgt = 0.0f;
    int h_idx = clamp(int(floor(ny * float(num_h))), 0, int(num_h) - 1);
    ushort2 hb = bands[hdr.h_band_offset + uint(h_idx)];
    uint h_count = uint(hb.x);
    uint h_start = hdr.index_base + uint(hb.y);

    for (uint i = 0u; i < h_count; ++i) {
        uint ci = hdr.curve_base + uint(curve_indices[h_start + i]);
        float4 c0 = float4(curves_f16[ci]);
        float2 c1 = float2(curves_f16[ci + 1u].xy);
        if (max(max(c0.x, c0.z), c1.x) < x_cut) {
            break;
        }
        float y0 = c0.y - ny;
        float y1 = c0.w - ny;
        float y2 = c1.y - ny;
        uint code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }
        float x0 = c0.x - nx;
        float x1 = c0.z - nx;
        float x2 = c1.x - nx;
        float rx1, rx2;
        if (all(c0.zw == c1)) {
            float denom = y0 - y2;
            float s = abs(denom) > 1e-7f ? (y0 / denom) : 0.0f;
            rx1 = (x0 + s * (x2 - x0)) * px_per_norm_x;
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
            rx1 = ((ax * t1 + bx) * t1 + x0) * px_per_norm_x;
            rx2 = ((ax * t2 + bx) * t2 + x0) * px_per_norm_x;
        }
        if ((code & 1u) != 0u) {
            xcov += clamp(rx1 + 0.5f, 0.0f, 1.0f);
            xwgt = max(xwgt, clamp(1.0f - abs(rx1) * 2.0f, 0.0f, 1.0f));
        }
        if (code > 1u) {
            xcov -= clamp(rx2 + 0.5f, 0.0f, 1.0f);
            xwgt = max(xwgt, clamp(1.0f - abs(rx2) * 2.0f, 0.0f, 1.0f));
        }
    }

    float ycov = 0.0f;
    float ywgt = 0.0f;
    int v_idx = clamp(int(floor(nx * float(num_v))), 0, int(num_v) - 1);
    ushort2 vb = bands[hdr.h_band_offset + num_h + uint(v_idx)];
    uint v_count = uint(vb.x);
    uint v_start = hdr.index_base + uint(vb.y);

    for (uint i = 0u; i < v_count; ++i) {
        uint ci = hdr.curve_base + uint(curve_indices[v_start + i]);
        float4 c0 = float4(curves_f16[ci]);
        float2 c1 = float2(curves_f16[ci + 1u].xy);
        if (max(max(c0.y, c0.w), c1.y) < y_cut) {
            break;
        }
        float x0 = c0.x - nx;
        float x1 = c0.z - nx;
        float x2 = c1.x - nx;
        uint code = slug_root_code(x0, x1, x2);
        if (code == 0u) {
            continue;
        }
        float y0 = c0.y - ny;
        float y1 = c0.w - ny;
        float y2 = c1.y - ny;
        float ry1, ry2;
        if (all(c0.zw == c1)) {
            float denom = x0 - x2;
            float s = abs(denom) > 1e-7f ? (x0 / denom) : 0.0f;
            ry1 = (y0 + s * (y2 - y0)) * px_per_norm_y;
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
            ry1 = ((ay * t1 + by) * t1 + y0) * px_per_norm_y;
            ry2 = ((ay * t2 + by) * t2 + y0) * px_per_norm_y;
        }
        if ((code & 1u) != 0u) {
            ycov -= clamp(ry1 + 0.5f, 0.0f, 1.0f);
            ywgt = max(ywgt, clamp(1.0f - abs(ry1) * 2.0f, 0.0f, 1.0f));
        }
        if (code > 1u) {
            ycov += clamp(ry2 + 0.5f, 0.0f, 1.0f);
            ywgt = max(ywgt, clamp(1.0f - abs(ry2) * 2.0f, 0.0f, 1.0f));
        }
    }

    float weighted = (xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, 1.0f / 65536.0f);
    float cov = max(abs(weighted), min(abs(xcov), abs(ycov)));
    if (even_odd) {
        float f = fract(cov * 0.5f);
        cov = 1.0f - abs(1.0f - 2.0f * f);
    }
    return clamp(cov, 0.0f, 1.0f);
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

    float inv_zx = 1.0f / max(zoom.x, 1e-4f);
    float inv_zy = 1.0f / max(zoom.y, 1e-4f);
    if (px_per_norm_x < 4.0f && px_per_norm_y < 4.0f
        && abs(tr.m1) <= 1e-4f * abs(tr.m0) && abs(tr.m2) <= 1e-4f * abs(tr.m3)) {
        // Exact 8-subrow horizontal analytical integration for axis-aligned micro-glyphs (<4px)
        float dny_dy = (tr.m3 * inv_zy) / ext_y;
        float sum = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float oy = (float(r) + 0.5f) * 0.125f - 0.5f;
            sum += eval_slug_horiz_only(
                nx, ny + oy * dny_dy, px_per_norm_x, hdr, bands, curve_indices, curves_f16, even_odd
            );
        }
        return clamp(sum * 0.125f, 0.0f, 1.0f);
    }

    float max_proj = max(px_per_norm_x, px_per_norm_y);
    if (max_proj < 12.0f) {
        // Exact non-overlapping 3x3 sub-cell partition matching CPU `eval_slug_coverage_rgss`.
        float dnx_dx = (tr.m0 * inv_zx) / ext_x;
        float dny_dx = (tr.m1 * inv_zx) / ext_y;
        float dnx_dy = (tr.m2 * inv_zy) / ext_x;
        float dny_dy = (tr.m3 * inv_zy) / ext_y;
        const float third = 1.0f / 3.0f;
        const float off[3] = { -third, 0.0f, third };
        float sum = 0.0f;
        for (int ky = 0; ky < 3; ++ky) {
            float oy = off[ky];
            for (int kx = 0; kx < 3; ++kx) {
                float ox = off[kx];
                sum += eval_slug_single_tap(
                    nx + ox * dnx_dx + oy * dnx_dy,
                    ny + ox * dny_dx + oy * dny_dy,
                    px_per_norm_x * 3.0f,
                    px_per_norm_y * 3.0f,
                    hdr, bands, curve_indices, curves_f16, even_odd
                );
            }
        }
        return clamp(sum * (1.0f / 9.0f), 0.0f, 1.0f);
    }

    if (px_per_norm_x < 48.0f || px_per_norm_y < 48.0f) {
        // Exact non-overlapping 2x2 sub-cell partition of [-0.5, +0.5]^2 matching CPU!
        float dnx_dx = (tr.m0 * inv_zx) / ext_x;
        float dny_dx = (tr.m1 * inv_zx) / ext_y;
        float dnx_dy = (tr.m2 * inv_zy) / ext_x;
        float dny_dy = (tr.m3 * inv_zy) / ext_y;
        const float2 grid2[4] = {
            float2(-0.25f, -0.25f),
            float2( 0.25f, -0.25f),
            float2(-0.25f,  0.25f),
            float2( 0.25f,  0.25f)
        };
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            float ox = grid2[k].x;
            float oy = grid2[k].y;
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
// Pure-GPU Exact `f32` Y-Monotonic `i32`-Winding 2D Scanline Evaluator (`DirectPathF32`, `CLIP_F32`)
// Evaluates exact half-open `[y_min, y_max)` crossings across `K = 8` stratified sub-rows with
// continuous-X analytical integration (up to 16 crossings/sub-row) + 16-bin overflow fallback!
// =================================================================================================
inline float eval_f32_path_adaptive(
    float2 page_px,
    float2 zoom,
    uint f32_hdr_idx,
    device const uint* aux_u32,
    constant GpuAuxHeader& aux_hdr,
    bool even_odd
) {
    uint hw = aux_hdr.f32_headers_u32_offset + f32_hdr_idx * 8u;
    float4 bbox_dev = float4(
        as_type<float>(aux_u32[hw + 0u]),
        as_type<float>(aux_u32[hw + 1u]),
        as_type<float>(aux_u32[hw + 2u]),
        as_type<float>(aux_u32[hw + 3u])
    );
    uint h_band_off = aux_u32[hw + 4u];
    uint band_counts = aux_u32[hw + 5u];
    uint index_base = aux_u32[hw + 6u];
    uint curve_base = aux_u32[hw + 7u];
    uint num_h = band_counts & 0xFFFFu;
    uint num_x = (band_counts >> 16) & 0xFFFFu;
    if (num_h == 0u || num_x == 0u) {
        return 0.0f;
    }

    float inv_zx = 1.0f / max(abs(zoom.x), 1e-4f);
    float inv_zy = 1.0f / max(abs(zoom.y), 1e-4f);
    float px_lo = page_px.x - 0.5f * inv_zx;
    float px_hi = page_px.x + 0.5f * inv_zx;
    float py_lo = page_px.y - 0.5f * inv_zy;
    float py_hi = page_px.y + 0.5f * inv_zy;
    if (px_hi <= bbox_dev.x || px_lo >= bbox_dev.z || py_hi <= bbox_dev.y || py_lo >= bbox_dev.w) {
        return 0.0f;
    }

    float inv_px_w = 1.0f / max(px_hi - px_lo, 1e-6f);
    float inv_ext_x = 1.0f / max(bbox_dev.z - bbox_dev.x, 1e-6f);
    float inv_ext_y = 1.0f / max(bbox_dev.w - bbox_dev.y, 1e-6f);
    uint tx = (num_x > 1u)
        ? uint(clamp(int(floor((page_px.x - bbox_dev.x) * inv_ext_x * float(num_x))), 0, int(num_x) - 1))
        : 0u;

    float cov_sum = 0.0f;
    float dy_sub = inv_zy * 0.125f;

    for (int sub = 0; sub < 8; ++sub) {
        float y_s = py_lo + (float(sub) + 0.5f) * dy_sub;
        if (y_s < bbox_dev.y || y_s >= bbox_dev.w) {
            continue;
        }
        uint by = uint(clamp(int(floor((y_s - bbox_dev.y) * inv_ext_y * float(num_h))), 0, int(num_h) - 1));
        uint cell_idx = (num_x > 1u) ? (by * num_x + tx) : by;
        uint b_word = aux_hdr.f32_bands_u32_offset + (h_band_off + cell_idx) * 2u;
        uint count = aux_u32[b_word];
        uint idx_pos = aux_hdr.f32_indices_u32_offset + index_base + aux_u32[b_word + 1u];

        int right_wind = 0;
        if (num_x > 1u) {
            right_wind = int(aux_u32[idx_pos]);
            idx_pos += 1u;
        }

        float xs[16];
        int dirs[16];
        int bins[16];
        int n_cross = 0;
        bool overflow = false;

        for (uint k = 0u; k < count; ++k) {
            uint ci = curve_base + aux_u32[idx_pos + k];
            uint cw = aux_hdr.f32_curves_u32_offset + ci * 8u;
            float c0x = as_type<float>(aux_u32[cw + 0u]);
            float c0y = as_type<float>(aux_u32[cw + 1u]);
            float c1x = as_type<float>(aux_u32[cw + 2u]);
            float c1y = as_type<float>(aux_u32[cw + 3u]);
            float c2x = as_type<float>(aux_u32[cw + 4u]);
            float c2y = as_type<float>(aux_u32[cw + 5u]);
            if (max(max(c0x, c1x), c2x) < px_lo) {
                break;
            }
            float ymin = min(c0y, c2y);
            float ymax = max(c0y, c2y);
            if (y_s < ymin || y_s >= ymax) {
                continue;
            }
            bool geom_up = (c0y < c2y);
            int dir = int(aux_u32[cw + 7u]);
            bool is_line = (aux_u32[cw + 6u] & 1u) != 0u;
            float x_hit;
            if (is_line) {
                float t = (y_s - c0y) / (c2y - c0y);
                x_hit = c0x + t * (c2x - c0x);
            } else {
                float a = c0y - 2.0f * c1y + c2y;
                float b = c0y - c1y;
                float c = c0y - y_s;
                float s_root = sqrt(max(b * b - a * c, 0.0f));
                float denom = geom_up ? (b - s_root) : (b + s_root);
                float t = (abs(denom) > 1e-12f) ? clamp(c / denom, 0.0f, 1.0f) : 0.0f;
                float mt = 1.0f - t;
                x_hit = mt * (mt * c0x + t * c1x) + t * (mt * c1x + t * c2x);
            }
            if (x_hit >= px_hi) {
                right_wind += dir;
            } else if (x_hit > px_lo) {
                if (!overflow) {
                    if (n_cross < 16) {
                        xs[n_cross] = x_hit;
                        dirs[n_cross] = dir;
                        n_cross += 1;
                    } else {
                        overflow = true;
                        for (int m = 0; m < 16; ++m) { bins[m] = 0; }
                        for (int j = 0; j < 16; ++j) {
                            int b = clamp(int(floor((xs[j] - px_lo) * inv_px_w * 16.0f + 0.5f)), 0, 16);
                            if (b == 16) { right_wind += dirs[j]; }
                            else if (b > 0) { bins[b - 1] += dirs[j]; }
                        }
                        int b = clamp(int(floor((x_hit - px_lo) * inv_px_w * 16.0f + 0.5f)), 0, 16);
                        if (b == 16) { right_wind += dir; }
                        else if (b > 0) { bins[b - 1] += dir; }
                    }
                } else {
                    int b = clamp(int(floor((x_hit - px_lo) * inv_px_w * 16.0f + 0.5f)), 0, 16);
                    if (b == 16) { right_wind += dir; }
                    else if (b > 0) { bins[b - 1] += dir; }
                }
            }
        }

        if (!overflow) {
            if (n_cross == 0) {
                bool inside = even_odd ? ((right_wind & 1) != 0) : (right_wind != 0);
                if (inside) { cov_sum += 1.0f; }
            } else {
                // Insertion sort descending by x
                for (int i = 1; i < n_cross; ++i) {
                    float vx = xs[i];
                    int vd = dirs[i];
                    int j = i - 1;
                    while (j >= 0 && xs[j] < vx) {
                        xs[j + 1] = xs[j];
                        dirs[j + 1] = dirs[j];
                        j -= 1;
                    }
                    xs[j + 1] = vx;
                    dirs[j + 1] = vd;
                }
                float prev_x = px_hi;
                int w = right_wind;
                float row_len = 0.0f;
                for (int j = 0; j < n_cross; ++j) {
                    bool inside = even_odd ? ((w & 1) != 0) : (w != 0);
                    if (inside) { row_len += (prev_x - xs[j]); }
                    w += dirs[j];
                    prev_x = xs[j];
                }
                bool inside_l = even_odd ? ((w & 1) != 0) : (w != 0);
                if (inside_l) { row_len += (prev_x - px_lo); }
                cov_sum += row_len * inv_px_w;
            }
        } else {
            int w = right_wind;
            float hits = 0.0f;
            for (int m = 15; m >= 0; --m) {
                bool inside = even_odd ? ((w & 1) != 0) : (w != 0);
                if (inside) { hits += 1.0f; }
                if (m > 0) { w += bins[m - 1]; }
            }
            cov_sum += hits * (1.0f / 16.0f);
        }
    }

    return clamp(cov_sum * 0.125f, 0.0f, 1.0f);
}

// =================================================================================================
// Soft Mask Atlas Sampling (`R8Unorm` 2D Texture Array + `/BC` `default_outside`)
// =================================================================================================
inline float sample_soft_mask(
    float2 page_px,
    uint smask_p1,
    device const uint* aux_u32,
    constant GpuAuxHeader& aux_hdr,
    texture2d_array<half> smask_atlas
) {
    if (smask_p1 == 0u || (aux_hdr.flags & 4u) == 0u) {
        return 1.0f;
    }
    uint sw = aux_hdr.smask_records_u32_offset + (smask_p1 - 1u) * 8u;
    int bx0 = as_type<int>(aux_u32[sw + 0u]);
    int by0 = as_type<int>(aux_u32[sw + 1u]);
    int bw  = as_type<int>(aux_u32[sw + 2u]);
    int bh  = as_type<int>(aux_u32[sw + 3u]);
    uint ax0   = aux_u32[sw + 4u];
    uint ay0   = aux_u32[sw + 5u];
    uint layer = aux_u32[sw + 6u];
    uint def_o = aux_u32[sw + 7u];

    int lx = int(floor(page_px.x)) - bx0;
    int ly = int(floor(page_px.y)) - by0;
    if (lx >= 0 && ly >= 0 && lx < bw && ly < bh) {
        return float(smask_atlas.read(uint2(ax0 + uint(lx), ay0 + uint(ly)), layer).r);
    }
    return float(def_o) * (1.0f / 255.0f);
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
        return rec.params2;
    }
    return sample_shading_lut(u, offset, count, lut);
}

// =================================================================================================
// All 16 PDF 1.4 Blend Modes in Exact `float3`/`float4` Registers (Separable + Non-Separable HSL)
// =================================================================================================
inline float pdf_lum_f32(float3 c) {
    return 0.30f * c.r + 0.59f * c.g + 0.11f * c.b;
}

inline float3 pdf_clip_color_f32(float3 c) {
    float l = pdf_lum_f32(c);
    float n = min(c.r, min(c.g, c.b));
    float x = max(c.r, max(c.g, c.b));
    if (n < 0.0f) {
        c = l + ((c - l) * l) / max(l - n, 1e-5f);
    }
    if (x > 1.0f) {
        c = l + ((c - l) * (1.0f - l)) / max(x - l, 1e-5f);
    }
    return clamp(c, 0.0f, 1.0f);
}

inline float3 pdf_set_lum(float3 c, float l) {
    return pdf_clip_color_f32(c + (l - pdf_lum_f32(c)));
}

inline float pdf_sat_f32(float3 c) {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

inline float3 pdf_set_sat(float3 c, float s) {
    float mn = min(c.r, min(c.g, c.b));
    float mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {
        return float3(0.0f);
    }
    return clamp((c - mn) * (s / (mx - mn)), 0.0f, 1.0f);
}

inline float pdf_blend_chan_f32(float cb, float cs, uint mode) {
    switch (mode) {
        case 1u: return cb * cs;
        case 2u: return cb + cs - cb * cs;
        case 3u: return cb <= 0.5f ? (2.0f * cb * cs) : (1.0f - 2.0f * (1.0f - cb) * (1.0f - cs));
        case 4u: return min(cb, cs);
        case 5u: return max(cb, cs);
        case 6u: return cb <= 0.0f ? 0.0f : (cs >= 1.0f ? 1.0f : min(1.0f, cb / max(1.0f - cs, 1e-5f)));
        case 7u: return cb >= 1.0f ? 1.0f : (cs <= 0.0f ? 0.0f : 1.0f - min(1.0f, (1.0f - cb) / max(cs, 1e-5f)));
        case 8u: return cs <= 0.5f ? (2.0f * cb * cs) : (1.0f - 2.0f * (1.0f - cb) * (1.0f - cs));
        case 9u: {
            if (cs <= 0.5f) {
                return cb - (1.0f - 2.0f * cs) * cb * (1.0f - cb);
            } else {
                float d = cb <= 0.25f ? (((16.0f * cb - 12.0f) * cb + 4.0f) * cb) : sqrt(max(cb, 0.0f));
                return cb + (2.0f * cs - 1.0f) * (d - cb);
            }
        }
        case 10u: return abs(cb - cs);
        case 11u: return cb + cs - 2.0f * cb * cs;
        default: return cs;
    }
}

inline float3 pdf_blend_rgb_f32(float3 cb, float3 cs, uint mode) {
    if (mode <= 11u) {
        return float3(
            pdf_blend_chan_f32(cb.r, cs.r, mode),
            pdf_blend_chan_f32(cb.g, cs.g, mode),
            pdf_blend_chan_f32(cb.b, cs.b, mode)
        );
    } else if (mode == 12u) {
        return pdf_set_lum(pdf_set_sat(cs, pdf_sat_f32(cb)), pdf_lum_f32(cb));
    } else if (mode == 13u) {
        return pdf_set_lum(pdf_set_sat(cb, pdf_sat_f32(cs)), pdf_lum_f32(cb));
    } else if (mode == 14u) {
        return pdf_set_lum(cs, pdf_lum_f32(cb));
    } else {
        return pdf_set_lum(cb, pdf_lum_f32(cs));
    }
}

inline float4 pdf_composite_premul_f32(float4 dst, float4 src, uint blend_mode) {
    if (src.a <= 0.0f) {
        return dst;
    }
    if (blend_mode == 0u || dst.a <= 0.0f) {
        return clamp(src + dst * (1.0f - src.a), 0.0f, 1.0f);
    }
    float3 cb = dst.rgb / max(dst.a, 1e-6f);
    float3 cs = src.rgb / max(src.a, 1e-6f);
    float3 b = pdf_blend_rgb_f32(cb, cs, blend_mode);
    float3 out_rgb = (1.0f - dst.a) * src.rgb + (1.0f - src.a) * dst.rgb + (dst.a * src.a) * b;
    float  out_a   = src.a + dst.a * (1.0f - src.a);
    return float4(clamp(out_rgb, 0.0f, 1.0f), clamp(out_a, 0.0f, 1.0f));
}

// =================================================================================================
// Exact Image Sampling (Area Box Downsample, Nearest Form DAG, 1-bpp Popcount, Rgba16Straight)
// =================================================================================================
inline ElemEval eval_image_quad_split(
    float2 page_px,
    float2 zoom,
    TransformEntry tr,
    PrimitiveInstance inst,
    uint flags,
    float sm,
    device const PaintShadingRecord* paints,
    texture2d<float> img_rgba_tex,
    texture2d<uint>  img_1bpp_tex
) {
    ElemEval res = { float3(0.0f), 0.0f, 0.0f };
    float lx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    float ly = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    float u = lx;
    float v = 1.0f - ly;
    bool is_mask = (flags & FLAG_STROKED_OR_MASK) != 0u;

    float inv_zx = 1.0f / max(zoom.x, 1e-4f);
    float inv_zy = 1.0f / max(zoom.y, 1e-4f);
    float du_px = length(float2(tr.m0 * inv_zx, tr.m2 * inv_zy));
    float dv_px = length(float2(tr.m1 * inv_zx, tr.m3 * inv_zy));
    float opacity = aux_opacity(inst);
    PaintShadingRecord rec = paints[inst.paint_or_color];

    bool inside_uv = (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f);
    if (!is_mask && !inside_uv) {
        return res;
    }

    if ((flags & FLAG_ONE_BPP_BITPLANE) != 0u) {
        int iw = max(int(rec.params1.x), 1);
        int ih = max(int(rec.params1.y), 1);
        float fw = float(iw);
        float fh = float(ih);
        float fp_x = du_px * fw;
        float fp_y = dv_px * fh;
        bool downsampled = (fp_x > 1.05f || fp_y > 1.05f);
        float edge = 1.0f;
        if (is_mask) {
            if (downsampled) {
                float ex0 = max(u * fw - 0.5f * fp_x, 0.0f);
                float ex1 = min(u * fw + 0.5f * fp_x, fw);
                float ey0 = max(v * fh - 0.5f * fp_y, 0.0f);
                float ey1 = min(v * fh + 0.5f * fp_y, fh);
                if (ex1 <= ex0 || ey1 <= ey0) { return res; }
                edge = clamp(((ex1 - ex0) * (ey1 - ey0)) / max(fp_x * fp_y, 1e-6f), 0.0f, 1.0f);
            } else if (!inside_uv) {
                return res;
            }
        }
        float uc = clamp(u, 0.0f, 1.0f);
        float vc = clamp(v, 0.0f, 1.0f);
        float x0_f = max(uc * fw - 0.5f * fp_x, 0.0f);
        float x1_f = min(uc * fw + 0.5f * fp_x, fw);
        float y0_f = max(vc * fh - 0.5f * fp_y, 0.0f);
        float y1_f = min(vc * fh + 0.5f * fp_y, fh);
        bool black_is_1 = rec.params1.z > 0.5f;
        float ink_f = 0.0f;
        if (downsampled && x1_f > x0_f && y1_f > y0_f) {
            int ix0 = clamp(int(floor(x0_f + 1e-4f)), 0, iw - 1);
            int ix1 = clamp(int(ceil(x1_f - 1e-4f)), ix0 + 1, iw);
            int iy0 = clamp(int(floor(y0_f + 1e-4f)), 0, ih - 1);
            int iy1 = clamp(int(ceil(y1_f - 1e-4f)), iy0 + 1, ih);
            int n_cols = ix1 - ix0;
            int n_rows = iy1 - iy0;
            int step_y = n_rows > 64 ? max(n_rows / 32, 1) : 1;
            int b0 = ix0 >> 3;
            int b1 = (ix1 - 1) >> 3;
            uint first_mask = 0xFFu >> uint(ix0 & 7);
            uint last_mask  = (0xFFu << (7u - uint((ix1 - 1) & 7))) & 0xFFu;
            uint ones = 0u;
            uint total = 0u;
            for (int sy = iy0; sy < iy1; sy += step_y) {
                if (b0 == b1) {
                    uint bv = img_1bpp_tex.read(uint2(uint(b0), uint(sy))).r;
                    ones += popcount(bv & first_mask & last_mask);
                } else {
                    ones += popcount(img_1bpp_tex.read(uint2(uint(b0), uint(sy))).r & first_mask);
                    int b_step = (b1 - b0 > 32) ? max((b1 - b0) / 16, 1) : 1;
                    for (int b = b0 + 1; b < b1; b += b_step) {
                        ones += popcount(img_1bpp_tex.read(uint2(uint(b), uint(sy))).r) * uint(b_step);
                    }
                    ones += popcount(img_1bpp_tex.read(uint2(uint(b1), uint(sy))).r & last_mask);
                }
                total += uint(n_cols);
            }
            float frac_ones = total > 0u ? clamp(float(ones) / float(total), 0.0f, 1.0f) : 0.0f;
            ink_f = black_is_1 ? frac_ones : (1.0f - frac_ones);
        } else {
            int sx = min(int(floor(uc * fw)), iw - 1);
            int sy = min(int(floor(vc * fh)), ih - 1);
            uint bv = img_1bpp_tex.read(uint2(uint(sx >> 3), uint(sy))).r;
            uint bit = (bv >> (7u - uint(sx & 7))) & 1u;
            ink_f = (black_is_1 ? (bit == 1u) : (bit == 0u)) ? 1.0f : 0.0f;
        }
        if (is_mask) {
            float3 tcs; float ta;
            premul_to_straight(rec.params2, tcs, ta);
            res.cs = tcs;
            res.f  = ink_f * edge;
            res.q  = ta * sm;
        } else {
            float luma = 1.0f - ink_f;
            res.cs = float3(luma);
            res.f  = 1.0f;
            res.q  = opacity * sm;
        }
        return res;
    }

    int iw = max(int(img_rgba_tex.get_width()), 1);
    int ih = max(int(img_rgba_tex.get_height()), 1);
    float fw = float(iw);
    float fh = float(ih);
    float fp_x = du_px * fw;
    float fp_y = dv_px * fh;
    bool is_straight_16 = (rec.header.z & IMAGE_FLAG_STRAIGHT_16) != 0u;
    uint mode_flag = rec.header.w;
    bool downsampled = (mode_flag != 3u) && (fp_x > 1.05f || fp_y > 1.05f);
    float edge = 1.0f;
    if (is_mask) {
        if (fp_x > 1.05f || fp_y > 1.05f) {
            float ex0 = max(u * fw - 0.5f * fp_x, 0.0f);
            float ex1 = min(u * fw + 0.5f * fp_x, fw);
            float ey0 = max(v * fh - 0.5f * fp_y, 0.0f);
            float ey1 = min(v * fh + 0.5f * fp_y, fh);
            if (ex1 <= ex0 || ey1 <= ey0) { return res; }
            edge = clamp(((ex1 - ex0) * (ey1 - ey0)) / max(fp_x * fp_y, 1e-6f), 0.0f, 1.0f);
        } else if (!inside_uv) {
            return res;
        }
    }
    float uc = clamp(u, 0.0f, 1.0f);
    float vc = clamp(v, 0.0f, 1.0f);
    // Match image_box_span on CPU. Keep fractional mask coverage independent.
    bool fit_edges = !is_mask && ((tr.m1 == 0.0f && tr.m2 == 0.0f) || (tr.m0 == 0.0f && tr.m3 == 0.0f));
    float fx0 = (fit_edges && fp_x > 1.0f && uc * fw < fp_x) ? 0.0f : max(uc * fw - 0.5f * fp_x, 0.0f);
    float fx1 = (fit_edges && fp_x > 1.0f && uc * fw + fp_x > fw) ? fw : min(uc * fw + 0.5f * fp_x, fw);
    float fy0 = (fit_edges && fp_y > 1.0f && vc * fh < fp_y) ? 0.0f : max(vc * fh - 0.5f * fp_y, 0.0f);
    float fy1 = (fit_edges && fp_y > 1.0f && vc * fh + fp_y > fh) ? fh : min(vc * fh + 0.5f * fp_y, fh);

    float3 cs;
    float sa;

    if (!downsampled || fx1 <= fx0 || fy1 <= fy0) {
        int sx = min(int(floor(uc * fw)), iw - 1);
        int sy = min(int(floor(vc * fh)), ih - 1);
        float4 p = img_rgba_tex.read(uint2(uint(sx), uint(sy)));
        if (is_straight_16) {
            cs = clamp(p.rgb, 0.0f, 1.0f);
            sa = clamp(p.a, 0.0f, 1.0f);
        } else {
            premul_to_straight(p, cs, sa);
        }
    } else {
        // Exact fractional area box filter over `[fx0..fx1] × [fy0..fy1]`
        int ix0 = min(int(floor(fx0)), iw - 1);
        int ix1 = clamp(int(ceil(fx1)), ix0 + 1, iw);
        int iy0 = min(int(floor(fy0)), ih - 1);
        int iy1 = clamp(int(ceil(fy1)), iy0 + 1, ih);
        int step_x = max((ix1 - ix0) / 12, 1);
        int step_y = max((iy1 - iy0) / 12, 1);
        float4 acc = float4(0.0f);
        float wsum = 0.0f;
        for (int sy = iy0; sy < iy1; sy += step_y) {
            float wy = (step_y == 1) ? (min(float(sy + 1), fy1) - max(float(sy), fy0)) : 1.0f;
            for (int sx = ix0; sx < ix1; sx += step_x) {
                float wx = (step_x == 1) ? (min(float(sx + 1), fx1) - max(float(sx), fx0)) : 1.0f;
                float w = wx * wy;
                float4 p = img_rgba_tex.read(uint2(uint(sx), uint(sy)));
                if (is_straight_16) {
                    p = float4(p.rgb * p.a, p.a);
                }
                acc += p * w;
                wsum += w;
            }
        }
        float4 avg = wsum > 1e-6f ? (acc / wsum) : float4(0.0f);
        premul_to_straight(avg, cs, sa);
    }

    if (mode_flag == 2u) {
        cs = rec.params2.rgb;
    }
    res.cs = cs;
    res.f  = edge;
    res.q  = sa * opacity * sm;
    return res;
}

// =================================================================================================
// Periodic `PatternType 1` Tiling Pattern Evaluation (Rect / Slug / F32Path Mask + Supersampling)
// =================================================================================================
inline ElemEval eval_tiling_pattern_split(
    float2 frag_xy,
    float2 page_px,
    constant ViewportUniforms& vp,
    PrimitiveInstance inst,
    float sm,
    device const TransformEntry* transforms,
    device const SlugBandHeader* headers,
    device const ushort2*        bands,
    device const ushort*         curve_indices,
    device const half4*          curves_f16,
    device const uint*           aux_u32,
    constant GpuAuxHeader&       aux_hdr,
    texture2d<float>             tile_tex
) {
    ElemEval res = { float3(0.0f), 0.0f, 0.0f };
    uint tw_base = aux_hdr.tiling_records_u32_offset + inst.payload_a * 16u;
    float a  = as_type<float>(aux_u32[tw_base + 0u]);
    float b  = as_type<float>(aux_u32[tw_base + 1u]);
    float c  = as_type<float>(aux_u32[tw_base + 2u]);
    float d  = as_type<float>(aux_u32[tw_base + 3u]);
    float tx = as_type<float>(aux_u32[tw_base + 4u]);
    float ty = as_type<float>(aux_u32[tw_base + 5u]);
    float cell_px_x = as_type<float>(aux_u32[tw_base + 6u]);
    float cell_px_y = as_type<float>(aux_u32[tw_base + 7u]);
    float4 avg_rgba = float4(
        as_type<float>(aux_u32[tw_base + 8u]),
        as_type<float>(aux_u32[tw_base + 9u]),
        as_type<float>(aux_u32[tw_base + 10u]),
        as_type<float>(aux_u32[tw_base + 11u])
    );
    uint mask_kind  = aux_u32[tw_base + 13u];
    uint mask_idx   = aux_u32[tw_base + 14u];
    uint mask_flags = aux_u32[tw_base + 15u];
    bool even_odd   = (mask_flags & 1u) != 0u;

    float shape_cov = 0.0f;
    if (mask_kind == TILING_MASK_RECT) {
        float2 p0 = float2(float(inst.bbox_q12_4.x), float(inst.bbox_q12_4.y)) * vp.bbox_inv_scale;
        float2 p1 = float2(float(inst.bbox_q12_4.z), float(inst.bbox_q12_4.w)) * vp.bbox_inv_scale;
        float2 v0 = p0 * vp.zoom_pan.xy + vp.zoom_pan.zw;
        float2 v1 = p1 * vp.zoom_pan.xy + vp.zoom_pan.zw;
        shape_cov = interval_cov_1d(frag_xy.x, v0.x, v1.x) * interval_cov_1d(frag_xy.y, v0.y, v1.y);
    } else if (mask_kind == TILING_MASK_SLUG) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = headers[mask_idx];
        shape_cov = eval_slug_adaptive(page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, even_odd);
    } else {
        shape_cov = eval_f32_path_adaptive(page_px, vp.zoom_pan.xy, mask_idx, aux_u32, aux_hdr, even_odd);
    }
    if (shape_cov <= 0.0f) {
        return res;
    }

    float zx = max(vp.zoom_pan.x, 1e-4f);
    float zy = max(vp.zoom_pan.y, 1e-4f);
    uint tex_w = max(tile_tex.get_width(), 1u);
    uint tex_h = max(tile_tex.get_height(), 1u);
    float4 sample_premul;

    if (cell_px_x * zx < 0.5f && cell_px_y * zy < 0.5f) {
        sample_premul = avg_rgba;
    } else {
        float tpp_x = float(tex_w) / max(cell_px_x * zx, 0.5f);
        float tpp_y = float(tex_h) / max(cell_px_y * zy, 0.5f);
        bool is_rot = abs(b) > 1e-6f || abs(c) > 1e-6f;
        int n = 1;
        if (tpp_x >= 14.0f || tpp_y >= 14.0f) {
            n = 16;
        } else if (tpp_x >= 10.0f || tpp_y >= 10.0f) {
            n = 12;
        } else if (tpp_x >= 6.0f || tpp_y >= 6.0f) {
            n = 8;
        } else if (tpp_x >= 1.5f || tpp_y >= 1.5f || is_rot) {
            n = 4;
        }
        float4 acc = float4(0.0f);
        float inv_n = 1.0f / float(n);
        float inv_zx = 1.0f / zx;
        float inv_zy = 1.0f / zy;
        for (int j = 0; j < n; ++j) {
            float oy = ((float(j) + 0.5f) * inv_n - 0.5f) * inv_zy;
            float py = page_px.y + oy;
            float bx = c * py + tx;
            float by = d * py + ty;
            for (int i = 0; i < n; ++i) {
                float ox = ((float(i) + 0.5f) * inv_n - 0.5f) * inv_zx;
                float px = page_px.x + ox;
                float u = fract(a * px + bx);
                float v = fract(b * px + by);
                uint wx = min(uint(floor(u * float(tex_w))), tex_w - 1u);
                uint wy = min(uint(floor((1.0f - v) * float(tex_h))), tex_h - 1u);
                acc += tile_tex.read(uint2(wx, wy));
            }
        }
        sample_premul = acc * (inv_n * inv_n);
    }

    float3 cs; float sa;
    premul_to_straight(sample_premul, cs, sa);
    res.cs = cs;
    res.f  = shape_cov;
    res.q  = sa * aux_opacity(inst) * sm;
    return res;
}

// =================================================================================================
// Unified Analytical Primitive Evaluator -> Separate `(cs, f, q)`
// =================================================================================================
inline float4 eval_shape_paint(
    float2 page_px,
    TransformEntry tr,
    PrimitiveInstance inst,
    uint flags,
    device const PaintShadingRecord* paints,
    device const ShadingColorEntry*  shading_lut
) {
    if ((flags & FLAG_PAINT_INDIRECT) == 0u) {
        return unpack_premul_rgba8_f32(inst.paint_or_color);
    }
    PaintShadingRecord rec = paints[inst.paint_or_color];
    if (rec.header.x == PAINT_AXIAL || rec.header.x == PAINT_RADIAL) {
        return eval_shading(page_px, tr, rec, shading_lut);
    }
    return rec.params0;
}

inline ElemEval eval_primitive_split(
    float2 frag_xy,
    float2 page_px,
    constant ViewportUniforms& vp,
    PrimitiveInstance inst,
    device const TransformEntry*     transforms,
    device const SlugBandHeader*     headers,
    device const ushort2*            bands,
    device const ushort*             curve_indices,
    device const half4*              curves_f16,
    device const PaintShadingRecord* paints,
    device const ShadingColorEntry*  shading_lut,
    device const uint*               aux_u32,
    constant GpuAuxHeader&           aux_hdr,
    texture2d<float>                 img_rgba_tex,
    texture2d<uint>                  img_1bpp_tex,
    texture2d_array<half>            smask_atlas
) {
    ElemEval res = { float3(0.0f), 0.0f, 0.0f };
    uint kind  = inst.kind_blend_meta & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24) & 0xFFu;
    float sm   = sample_soft_mask(page_px, aux_smask_p1(inst), aux_u32, aux_hdr, smask_atlas);

    if (kind == PRIM_SDF_RECT) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        float cov = eval_sdf_rect(page_px, vp.zoom_pan.xy, tr, aux_stroke_hw(inst), (flags & FLAG_STROKED_OR_MASK) != 0u);
        if (cov <= 0.0f) return res;
        float3 cs; float base_a;
        premul_to_straight(eval_shape_paint(page_px, tr, inst, flags, paints, shading_lut), cs, base_a);
        res.cs = cs; res.f = cov; res.q = base_a * sm;
    } else if (kind == PRIM_SDF_LINE_CAPSULE) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        float cov = eval_sdf_line_capsule(page_px, vp.zoom_pan.xy, tr, inst.payload_a);
        if (cov <= 0.0f) return res;
        float3 cs; float base_a;
        premul_to_straight(eval_shape_paint(page_px, tr, inst, flags, paints, shading_lut), cs, base_a);
        res.cs = cs; res.f = cov; res.q = base_a * sm;
    } else if (kind == PRIM_SLUG_SHAPE) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = headers[inst.payload_a];
        float cov = eval_slug_adaptive(page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0f) return res;
        float3 cs; float base_a;
        premul_to_straight(eval_shape_paint(page_px, tr, inst, flags, paints, shading_lut), cs, base_a);
        res.cs = cs; res.f = cov * aux_shape_scale(inst); res.q = base_a * sm;
    } else if (kind == PRIM_DIRECT_PATH_F32) {
        float cov = eval_f32_path_adaptive(page_px, vp.zoom_pan.xy, inst.payload_a, aux_u32, aux_hdr, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0f) return res;
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        float3 cs; float base_a;
        premul_to_straight(eval_shape_paint(page_px, tr, inst, flags, paints, shading_lut), cs, base_a);
        res.cs = cs; res.f = cov * aux_shape_scale(inst); res.q = base_a * sm;
    } else if (kind == PRIM_IMAGE_QUAD) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        res = eval_image_quad_split(page_px, vp.zoom_pan.xy, tr, inst, flags, sm, paints, img_rgba_tex, img_1bpp_tex);
    } else if (kind == PRIM_SHADING_QUAD) {
        float2 p0 = float2(float(inst.bbox_q12_4.x), float(inst.bbox_q12_4.y)) * vp.bbox_inv_scale;
        float2 p1 = float2(float(inst.bbox_q12_4.z), float(inst.bbox_q12_4.w)) * vp.bbox_inv_scale;
        float2 v0 = p0 * vp.zoom_pan.xy + vp.zoom_pan.zw;
        float2 v1 = p1 * vp.zoom_pan.xy + vp.zoom_pan.zw;
        float sc_cov = interval_cov_1d(frag_xy.x, v0.x, v1.x) * interval_cov_1d(frag_xy.y, v0.y, v1.y);
        if (sc_cov <= 0.0f) return res;
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        float4 sh = eval_shading(page_px, tr, paints[inst.paint_or_color], shading_lut);
        float3 cs; float sa;
        premul_to_straight(sh, cs, sa);
        res.cs = cs; res.f = sc_cov; res.q = sa * aux_opacity(inst) * sm;
    } else if (kind == PRIM_TILING_PATTERN) {
        res = eval_tiling_pattern_split(
            frag_xy, page_px, vp, inst, sm, transforms, headers, bands, curve_indices, curves_f16,
            aux_u32, aux_hdr, img_rgba_tex
        );
    }
    return res;
}

// =================================================================================================
// Tier 2 Fragment Shader: Single-Pass Programmable Blending (`[[raster_order_group(0)]]`)
// Used when `!has_non_isolated && !has_knockout && max_group_depth <= 2 && max_clip_depth <= 2`.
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
    device const uint*                 aux_u32       [[buffer(10)]],
    constant GpuAuxHeader&             aux_hdr       [[buffer(11)]],
    texture2d<float>                   img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]],
    texture2d_array<half>              smask_atlas   [[texture(2)]]
) {
    PrimitiveInstance inst = insts[in.instance_idx];
    uint kind       = inst.kind_blend_meta & 0xFFu;
    uint blend_mode = (inst.kind_blend_meta >> 8) & 0xFFu;
    uint slot       = (inst.kind_blend_meta >> 16) & 0xFFu;
    uint flags      = (inst.kind_blend_meta >> 24) & 0xFFu;

    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));

    if (kind == PRIM_CLIP_PUSH) {
        float cov = 0.0f;
        float2 p0 = float2(float(inst.bbox_q12_4.x), float(inst.bbox_q12_4.y)) * vp.bbox_inv_scale;
        float2 p1 = float2(float(inst.bbox_q12_4.z), float(inst.bbox_q12_4.w)) * vp.bbox_inv_scale;
        if (page_px.x >= p0.x && page_px.x <= p1.x && page_px.y >= p0.y && page_px.y <= p1.y) {
            if ((flags & FLAG_CLIP_F32) != 0u) {
                cov = eval_f32_path_adaptive(
                    page_px, vp.zoom_pan.xy, inst.payload_a, aux_u32, aux_hdr, (flags & FLAG_EVEN_ODD) != 0u
                );
            } else {
                TransformEntry tr = transforms[inst.inv_ctm_idx];
                SlugBandHeader hdr = headers[inst.payload_a];
                cov = eval_slug_adaptive(
                    page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u
                );
            }
        }
        if ((flags & FLAG_CLIP_INTERSECT) == 0u) {
            tile.masks.g = tile.masks.r;
        }
        tile.masks.r = half(float(tile.masks.r) * cov);
        return tile;
    }
    if (kind == PRIM_CLIP_POP) {
        tile.masks.r = tile.masks.g;
        tile.masks.g = 1.0h;
        return tile;
    }
    if (kind == PRIM_GROUP_PUSH) {
        // Tier 2 guarantees isolated, non-knockout groups (depth <= 2).
        // Save the outer clip mask in `tile.masks.b` (slot 1) / `tile.masks.a` (slot 2) and
        // reset `tile.masks.r = 1.0h` so the outer clip is applied ONCE at `PRIM_GROUP_POP`!
        if (slot == 1u) {
            tile.grp1 = half4(0.0h);
            tile.masks.b = tile.masks.r;
        } else if (slot == 2u) {
            tile.grp2 = half4(0.0h);
            tile.masks.a = tile.masks.r;
        }
        tile.masks.r = 1.0h;
        return tile;
    }
    if (kind == PRIM_GROUP_POP) {
        half outer_clip = (slot == 1u) ? tile.masks.b : tile.masks.a;
        tile.masks.r = outer_clip;
        float clip_cov = float(outer_clip);
        float4 grp_src = float4((slot == 1u) ? tile.grp1 : tile.grp2);
        float opacity = aux_opacity(inst);
        float sm = sample_soft_mask(page_px, aux_smask_p1(inst), aux_u32, aux_hdr, smask_atlas);
        grp_src *= (opacity * sm * clip_cov);
        if (inst.payload_a == 0u) {
            tile.root = half4(pdf_composite_premul_f32(float4(tile.root), grp_src, blend_mode));
        } else if (inst.payload_a == 1u) {
            tile.grp1 = half4(pdf_composite_premul_f32(float4(tile.grp1), grp_src, blend_mode));
        }
        if (slot == 1u) {
            tile.grp1 = half4(0.0h);
        } else if (slot == 2u) {
            tile.grp2 = half4(0.0h);
        }
        return tile;
    }

    float clip_cov = float(tile.masks.r);
    if (clip_cov <= 0.0f) {
        return tile;
    }

    ElemEval ev = eval_primitive_split(
        in.pos.xy, page_px, vp, inst,
        transforms, headers, bands, curve_indices, curves_f16,
        paints, shading_lut, aux_u32, aux_hdr,
        img_rgba_tex, img_1bpp_tex, smask_atlas
    );
    float alpha = ev.f * clip_cov * ev.q;
    if (alpha <= 0.0f) {
        return tile;
    }
    float4 src = float4(ev.cs * alpha, alpha);
    if (slot == 0u) {
        tile.root = half4(pdf_composite_premul_f32(float4(tile.root), src, blend_mode));
    } else if (slot == 1u) {
        tile.grp1 = half4(pdf_composite_premul_f32(float4(tile.grp1), src, blend_mode));
    } else {
        tile.grp2 = half4(pdf_composite_premul_f32(float4(tile.grp2), src, blend_mode));
    }
    return tile;
}

// =================================================================================================
// Tier 1 Specialized 1-Attachment Hardware-ROP Fragment Shader (`MTLFunctionConstantValues`)
// FC_ROP_MODE: 1 = SDF, 2 = Slug, 3 = General (Image / Shading / DirectPathF32 / TilingPattern)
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
    device const uint*                 aux_u32       [[buffer(10)]],
    constant GpuAuxHeader&             aux_hdr       [[buffer(11)]],
    texture2d<float>                   img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]],
    texture2d_array<half>              smask_atlas   [[texture(2)]]
) {
    PrimitiveInstance inst = insts[in.instance_idx];
    uint kind  = inst.kind_blend_meta & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24) & 0xFFu;
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));

    if (FC_ROP_MODE == 1u) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        float cov = (kind == PRIM_SDF_RECT)
            ? eval_sdf_rect(page_px, vp.zoom_pan.xy, tr, aux_stroke_hw(inst), (flags & FLAG_STROKED_OR_MASK) != 0u)
            : eval_sdf_line_capsule(page_px, vp.zoom_pan.xy, tr, inst.payload_a);
        if (cov <= 0.0f) {
            discard_fragment();
        }
        float4 col = eval_shape_paint(page_px, tr, inst, flags, paints, shading_lut);
        return half4(col * cov);
    }

    if (FC_ROP_MODE == 2u) {
        TransformEntry tr = transforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = headers[inst.payload_a];
        float cov = eval_slug_adaptive(
            page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u
        );
        cov *= aux_shape_scale(inst);
        if (cov <= 0.0f) {
            discard_fragment();
        }
        float4 col = eval_shape_paint(page_px, tr, inst, flags, paints, shading_lut);
        return half4(col * cov);
    }

    ElemEval ev = eval_primitive_split(
        in.pos.xy, page_px, vp, inst,
        transforms, headers, bands, curve_indices, curves_f16,
        paints, shading_lut, aux_u32, aux_hdr,
        img_rgba_tex, img_1bpp_tex, smask_atlas
    );
    float alpha = ev.f * ev.q;
    if (alpha <= 0.0f) {
        discard_fragment();
    }
    return half4(float4(ev.cs * alpha, alpha));
}

// =================================================================================================
// Tier 3 Exact Full-State ISO 32000-1 Pipelines (Unbounded Clips, Non-Isolated, Knockout, Deep Groups)
// =================================================================================================
inline float sample_clip_tex_2d(float2 frag_xy, texture2d<half> clip_tex) {
    uint w = clip_tex.get_width();
    uint h = clip_tex.get_height();
    if (w <= 1u && h <= 1u) {
        return float(clip_tex.read(uint2(0u, 0u)).r);
    }
    uint2 p = uint2(
        clamp(int(floor(frag_xy.x)), 0, int(w) - 1),
        clamp(int(floor(frag_xy.y)), 0, int(h) - 1)
    );
    return float(clip_tex.read(p).r);
}

// Tier 3A: R8Unorm Clip Mask Push / Intersect Fragment Shader
fragment half4 slug_clip_r8_fs(
    VsOut in [[stage_in]],
    constant ViewportUniforms&      vp            [[buffer(0)]],
    device const PrimitiveInstance* insts         [[buffer(1)]],
    device const TransformEntry*    transforms    [[buffer(2)]],
    device const SlugBandHeader*    headers       [[buffer(3)]],
    device const ushort2*           bands         [[buffer(4)]],
    device const ushort*            curve_indices [[buffer(5)]],
    device const half4*             curves_f16    [[buffer(6)]],
    device const uint*              aux_u32       [[buffer(10)]],
    constant GpuAuxHeader&          aux_hdr       [[buffer(11)]],
    texture2d<half>                 parent_clip   [[texture(3)]]
) {
    float p_cov = sample_clip_tex_2d(in.pos.xy, parent_clip);
    if (p_cov <= 0.0f) {
        return half4(0.0h, 0.0h, 0.0h, 1.0h);
    }
    PrimitiveInstance inst = insts[in.instance_idx];
    uint flags = (inst.kind_blend_meta >> 24) & 0xFFu;
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));
    float2 p0 = float2(float(inst.bbox_q12_4.x), float(inst.bbox_q12_4.y)) * vp.bbox_inv_scale;
    float2 p1 = float2(float(inst.bbox_q12_4.z), float(inst.bbox_q12_4.w)) * vp.bbox_inv_scale;
    float cov = 0.0f;
    if (page_px.x >= p0.x && page_px.x <= p1.x && page_px.y >= p0.y && page_px.y <= p1.y) {
        if ((flags & FLAG_CLIP_F32) != 0u) {
            cov = eval_f32_path_adaptive(
                page_px, vp.zoom_pan.xy, inst.payload_a, aux_u32, aux_hdr, (flags & FLAG_EVEN_ODD) != 0u
            );
        } else {
            TransformEntry tr = transforms[inst.inv_ctm_idx];
            SlugBandHeader hdr = headers[inst.payload_a];
            cov = eval_slug_adaptive(
                page_px, vp.zoom_pan.xy, tr, hdr, bands, curve_indices, curves_f16, (flags & FLAG_EVEN_ODD) != 0u
            );
        }
    }
    return half4(half(clamp(p_cov * cov, 0.0f, 1.0f)), 0.0h, 0.0h, 1.0h);
}

// Tier 3B: Clipped 1-Attachment Root ROP Fragment Shader (coalesced Normal/Multiply/Screen on root)
fragment half4 slug_root_clipped_fs(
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
    device const uint*                 aux_u32       [[buffer(10)]],
    constant GpuAuxHeader&             aux_hdr       [[buffer(11)]],
    texture2d<float>                   img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]],
    texture2d_array<half>              smask_atlas   [[texture(2)]],
    texture2d<half>                    clip_tex      [[texture(3)]]
) {
    float clip_cov = sample_clip_tex_2d(in.pos.xy, clip_tex);
    if (clip_cov <= 0.0f) {
        discard_fragment();
    }
    PrimitiveInstance inst = insts[in.instance_idx];
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));
    ElemEval ev = eval_primitive_split(
        in.pos.xy, page_px, vp, inst,
        transforms, headers, bands, curve_indices, curves_f16,
        paints, shading_lut, aux_u32, aux_hdr,
        img_rgba_tex, img_1bpp_tex, smask_atlas
    );
    float alpha = ev.f * clip_cov * ev.q;
    if (alpha <= 0.0f) {
        discard_fragment();
    }
    return half4(float4(ev.cs * alpha, alpha));
}

// Tier 3C: 2-MRT Coalesced Normal Group Fragment Shader
// RT0 (`RGBA16Float`, SrcOver): `(cs * alpha, alpha)`
// RT1 (`RG16Float`, Add(One, OneMinusSrcColor)): `(f_eff, alpha)` -> exact `f_g` & `a_g`!
fragment MrtOut slug_group_mrt_fs(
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
    device const uint*                 aux_u32       [[buffer(10)]],
    constant GpuAuxHeader&             aux_hdr       [[buffer(11)]],
    texture2d<float>                   img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]],
    texture2d_array<half>              smask_atlas   [[texture(2)]],
    texture2d<half>                    clip_tex      [[texture(3)]]
) {
    float clip_cov = sample_clip_tex_2d(in.pos.xy, clip_tex);
    if (clip_cov <= 0.0f) {
        discard_fragment();
    }
    PrimitiveInstance inst = insts[in.instance_idx];
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));
    ElemEval ev = eval_primitive_split(
        in.pos.xy, page_px, vp, inst,
        transforms, headers, bands, curve_indices, curves_f16,
        paints, shading_lut, aux_u32, aux_hdr,
        img_rgba_tex, img_1bpp_tex, smask_atlas
    );
    float f_eff = ev.f * clip_cov;
    float alpha = f_eff * ev.q;
    if (alpha <= 0.0f) {
        discard_fragment();
    }
    MrtOut o;
    o.rt0 = float4(ev.cs * alpha, alpha);
    o.rt1 = float4(f_eff, alpha, 0.0f, 1.0f);
    return o;
}

// Tier 3D: 2-MRT Split Element Fragment Shader for Knockout & Non-Separable Blends
// RT0 (`RGBA16Float`, Replace): `(cs * q, q)` (premultiplied by opacity ONLY, not shape!)
// RT1 (`R16Float`, Replace):    `f_eff = f * clip_cov` (supports 0-alpha knockout!)
fragment MrtOut slug_elem_split_fs(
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
    device const uint*                 aux_u32       [[buffer(10)]],
    constant GpuAuxHeader&             aux_hdr       [[buffer(11)]],
    texture2d<float>                   img_rgba_tex  [[texture(0)]],
    texture2d<uint>                    img_1bpp_tex  [[texture(1)]],
    texture2d_array<half>              smask_atlas   [[texture(2)]],
    texture2d<half>                    clip_tex      [[texture(3)]]
) {
    float clip_cov = sample_clip_tex_2d(in.pos.xy, clip_tex);
    if (clip_cov <= 0.0f) {
        discard_fragment();
    }
    PrimitiveInstance inst = insts[in.instance_idx];
    float2 page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, float2(1e-4f));
    ElemEval ev = eval_primitive_split(
        in.pos.xy, page_px, vp, inst,
        transforms, headers, bands, curve_indices, curves_f16,
        paints, shading_lut, aux_u32, aux_hdr,
        img_rgba_tex, img_1bpp_tex, smask_atlas
    );
    float f_eff = ev.f * clip_cov;
    if (f_eff <= 0.0f) {
        discard_fragment();
    }
    MrtOut o;
    o.rt0 = float4(ev.cs * ev.q, ev.q);
    o.rt1 = float4(f_eff, 0.0f, 0.0f, 1.0f);
    return o;
}

// =================================================================================================
// Tier 3E: Exact Scissored Compute Kernel for ISO 32000-1 §11.4.4 / §11.4.5 / §11.4.6 Compositing
// =================================================================================================
kernel void slug_resolve_cs(
    uint2 gid [[thread_position_in_grid]],
    constant ResolveParams&   rp              [[buffer(0)]],
    device const uint*        aux_u32         [[buffer(1)]],
    constant GpuAuxHeader&    aux_hdr         [[buffer(2)]],
    texture2d<float, access::read>   dst_col_in   [[texture(0)]],
    texture2d<float, access::read>   dst_fg_in    [[texture(1)]],
    texture2d<float, access::read>   dst_init_in  [[texture(2)]],
    texture2d<float, access::read>   src_col_in   [[texture(3)]],
    texture2d<float, access::read>   src_fg_in    [[texture(4)]],
    texture2d<float, access::read>   src_init_in  [[texture(5)]],
    texture2d<half,  access::read>   clip_tex     [[texture(6)]],
    texture2d_array<half>            smask_atlas  [[texture(7)]],
    texture2d<float, access::write>  dst_col_out  [[texture(8)]],
    texture2d<float, access::write>  dst_fg_out   [[texture(9)]]
) {
    uint px = rp.bbox_px.x + gid.x;
    uint py = rp.bbox_px.y + gid.y;
    if (px >= rp.bbox_px.z || py >= rp.bbox_px.w) {
        return;
    }
    uint2 coord = uint2(px, py);
    float4 dst_col = dst_col_in.read(coord);
    float2 dst_fg  = (rp.op_mode == 1u || rp.op_mode == 3u) ? dst_fg_in.read(coord).rg : float2(0.0f);

    float3 cs = float3(0.0f);
    float  shape_f = 0.0f;
    float  opacity_q = 0.0f;

    if (rp.op_mode == 0u || rp.op_mode == 1u) {
        // Element composite: src_col = (cs * q, q), src_fg.r = f_eff
        float4 sc = src_col_in.read(coord);
        shape_f = src_fg_in.read(coord).r;
        premul_to_straight(sc, cs, opacity_q);
    } else {
        // GroupPop: exact ISO 32000-1 §11.4.5 backdrop removal!
        float2 fg_ag = src_fg_in.read(coord).rg;
        float fg = fg_ag.x;
        float ag = fg_ag.y;
        float clip_f = 1.0f;
        if ((rp.flags & 4u) != 0u) {
            uint cw = clip_tex.get_width();
            uint ch = clip_tex.get_height();
            clip_f = (cw <= 1u && ch <= 1u)
                ? float(clip_tex.read(uint2(0u, 0u)).r)
                : float(clip_tex.read(coord).r);
        }
        if (fg > 1e-6f || ag > 1e-6f) {
            float4 child_p = src_col_in.read(coord);
            bool isolated = (rp.flags & 1u) != 0u;
            if (isolated) {
                float dummy_a;
                premul_to_straight(child_p, cs, dummy_a);
            } else if (ag > 1e-6f) {
                float4 init_p = src_init_in.read(coord);
                float3 pg = child_p.rgb - (1.0f - ag) * init_p.rgb;
                cs = clamp(pg / ag, 0.0f, 1.0f);
            }
            float2 page_px = (float2(float(px) + 0.5f, float(py) + 0.5f) - float2(rp.pan_x, rp.pan_y))
                           / max(float2(rp.zoom_x, rp.zoom_y), float2(1e-4f));
            float sm = ((rp.flags & 8u) != 0u)
                ? sample_soft_mask(page_px, rp.smask_p1, aux_u32, aux_hdr, smask_atlas)
                : 1.0f;
            shape_f = fg * clip_f;
            opacity_q = (fg > 1e-6f) ? (clamp(ag / fg, 0.0f, 1.0f) * rp.opacity * sm) : 0.0f;
        }
    }

    float4 out_col = dst_col;
    float2 out_fg  = dst_fg;

    if (shape_f > 0.0f) {
        bool dst_knockout = (rp.flags & 2u) != 0u;
        if (!dst_knockout) {
            float alpha = shape_f * opacity_q;
            if (alpha > 0.0f) {
                out_col = pdf_composite_premul_f32(dst_col, float4(cs * alpha, alpha), rp.blend_mode);
                out_fg.x = dst_fg.x + shape_f - dst_fg.x * shape_f;
                out_fg.y = dst_fg.y + alpha - dst_fg.y * alpha;
            }
        } else {
            // Exact ISO 32000-1 §11.4.6 Knockout Group!
            float4 init_p = dst_init_in.read(coord);
            float3 c0; float a0;
            premul_to_straight(init_p, c0, a0);
            float3 b = (rp.blend_mode == 0u || a0 <= 0.0f) ? cs : pdf_blend_rgb_f32(c0, cs, rp.blend_mode);
            float ak = a0 + opacity_q - a0 * opacity_q;
            float3 pk = (1.0f - opacity_q) * init_p.rgb
                      + (1.0f - a0) * opacity_q * cs
                      + (a0 * opacity_q) * b;
            float keep = 1.0f - shape_f;
            float3 p_new = keep * dst_col.rgb + shape_f * pk;
            float  a_new = clamp(keep * dst_col.a + shape_f * ak, 0.0f, 1.0f);
            out_col = float4(clamp(p_new, 0.0f, 1.0f), a_new);
            out_fg.x = keep * dst_fg.x + shape_f;
            out_fg.y = clamp(keep * dst_fg.y + shape_f * opacity_q, 0.0f, 1.0f);
        }
    }

    dst_col_out.write(out_col, coord);
    if (rp.op_mode == 1u || rp.op_mode == 3u) {
        dst_fg_out.write(float4(out_fg.x, out_fg.y, 0.0f, 1.0f), coord);
    }
}

// =================================================================================================
// Fullscreen 1:1 Texel Blit (`RGBA16Float` Tier 3 root -> `RGBA8Unorm` linear UMA root_tex)
// Composites the finished ISO 32000-1 §11.4.2 transparent Page Group over `vp.bg_rgba8`.
// =================================================================================================
struct BlitVsOut {
    float4 pos [[position]];
};

vertex BlitVsOut slug_blit_vs(uint vid [[vertex_id]]) {
    float x = float((vid & 1u) << 2u) - 1.0f;
    float y = float((vid & 2u) << 1u) - 1.0f;
    BlitVsOut o;
    o.pos = float4(x, y, 0.0f, 1.0f);
    return o;
}

// Tier 2 in-pass TBDR resolve: composites on-chip transparent Page Group `tile.root` over `vp.bg_rgba8`
// with zero extra render passes or DRAM round-trips (ISO 32000-1 §11.4.2).
fragment TileAttachments slug_tbdr_resolve_bg_fs(
    BlitVsOut in [[stage_in]],
    TileAttachments tile,
    constant ViewportUniforms& vp [[buffer(0)]]
) {
    float4 bg = unpack_premul_rgba8_f32(vp.bg_rgba8);
    float4 pg = float4(tile.root);
    float3 rgb = clamp(pg.rgb + (1.0f - pg.a) * bg.rgb, 0.0f, 1.0f);
    float  a   = clamp(pg.a   + (1.0f - pg.a) * bg.a,   0.0f, 1.0f);
    tile.root = half4(half3(rgb), half(a));
    return tile;
}

fragment half4 slug_blit_fs(
    BlitVsOut in [[stage_in]],
    constant ViewportUniforms& vp [[buffer(0)]],
    texture2d<float> src_tex [[texture(0)]]
) {
    uint2 p = uint2(
        clamp(int(in.pos.x), 0, max(int(src_tex.get_width()) - 1, 0)),
        clamp(int(in.pos.y), 0, max(int(src_tex.get_height()) - 1, 0))
    );
    float4 pg = clamp(src_tex.read(p), 0.0f, 1.0f);
    float4 bg = unpack_premul_rgba8_f32(vp.bg_rgba8);
    float3 rgb = clamp(pg.rgb + (1.0f - pg.a) * bg.rgb, 0.0f, 1.0f);
    float  a   = clamp(pg.a   + (1.0f - pg.a) * bg.a,   0.0f, 1.0f);
    return half4(half3(rgb), half(a));
}
