// Shared Vulkan 1.3/1.4 BDA + Push-Constant ABI and analytical Slug/SDF/Shading/Blend library.
//
// Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
// (https://jcgt.org/published/0006/02/02/), MIT License / Public Domain Patent Dedication.
//
// Compile with `-DUSE_F16=1` for native `shader_float16` + `storage_buffer16_bit_access`, or
// `-DUSE_F16=0` for the automatic Vulkan 1.3 `f32` unpack fallback on legacy integrated GPUs.

#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require
#if USE_F16
#extension GL_EXT_shader_explicit_arithmetic_types : require
#define SCALAR_T float16_t
#define VEC3_S f16vec3
#define VEC4_S f16vec4
#else
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#define SCALAR_T float
#define VEC3_S vec3
#define VEC4_S vec4
#endif

const uint PRIM_SDF_RECT         = 0u;
const uint PRIM_SDF_LINE_CAPSULE = 1u;
const uint PRIM_SLUG_SHAPE       = 2u;
const uint PRIM_IMAGE_QUAD       = 3u;
const uint PRIM_SHADING_QUAD     = 4u;
const uint PRIM_CLIP_PUSH        = 5u;
const uint PRIM_CLIP_POP         = 6u;
const uint PRIM_GROUP_PUSH       = 7u;
const uint PRIM_GROUP_POP        = 8u;

const uint FLAG_EVEN_ODD         = 1u << 0u;
const uint FLAG_PAINT_INDIRECT   = 1u << 1u;
const uint FLAG_ONE_BPP_BITPLANE = 1u << 2u;
const uint FLAG_ISOLATED_GROUP   = 1u << 3u;
const uint FLAG_KNOCKOUT_GROUP   = 1u << 4u;
const uint FLAG_HAS_SMASK        = 1u << 5u;
const uint FLAG_SMASK_LUMINOSITY = 1u << 6u;
const uint FLAG_STROKED_OR_MASK  = 1u << 7u;

const uint PAINT_SOLID           = 0u;
const uint PAINT_AXIAL           = 1u;
const uint PAINT_RADIAL          = 2u;
const uint PAINT_IMAGE           = 3u;

// Exact 32-byte match to `pedefeitor_core::gpu_abi::PrimitiveInstance`.
struct PrimitiveInstance {
#if USE_F16
    u16vec4 bbox_q12_4;
#else
    uint    bbox_xy;
    uint    bbox_zw;
#endif
    uint    kind_blend_meta;
    uint    inv_ctm_idx;
    uint    payload_a;
    uint    paint_or_color;
#if USE_F16
    f16vec4 aux_f16;
#else
    uint    aux_01;
    uint    aux_23;
#endif
};

// Exact 32-byte match to `pedefeitor_core::gpu_abi::TransformEntry`.
struct TransformEntry {
    float m[6];
    vec2  px_scale;
};

// Exact 32-byte match to `pedefeitor_core::gpu_abi::SlugBandHeader`.
struct SlugBandHeader {
    vec4 bbox_em;
    uint h_band_offset;
    uint band_counts;
    uint index_base;
    uint curve_base;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer InstanceBuf  { PrimitiveInstance items[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TransformBuf { TransformEntry xforms[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PaintBuf     { vec4 paints[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer HeaderBuf    { SlugBandHeader headers[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer ShadingBuf   { vec4 lut[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer TexMapBuf    { uint slots[]; };

#if USE_F16
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer CurveBuf     { f16vec4 curves[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer BandBuf      { u16vec2 bands[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer IndexBuf     { uint16_t indices[]; };
#else
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer CurveBuf     { uvec2 curves[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer BandBuf      { uint bands[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer IndexBuf     { uint indices[]; };
#endif

// Universal 64-byte Push Constant block (fits inside Vulkan's 128-byte minimum guarantee).
layout(push_constant, scalar) uniform PushConstants {
    uint64_t instances_bda;   // 8B
    uint64_t transforms_bda;  // 8B
    uint64_t curves_bda;      // 8B
    uint64_t bands_bda;       // 8B
    uint64_t paints_bda;      // 8B: paints[0..3] = SceneMeta, paints[4 + 4*k..] = PaintShadingRecord[k]
    vec2     inv_viewport_px; // 8B: 2.0 / vec2(width_px, height_px)
    vec2     tile_origin_px;  // 8B: pan/tile offset for >4096px pages
    uint     base_instance;   // 4B
    uint     render_flags;    // 4B
} pc;

// Persistent single descriptor set (`set = 0`) bound once for the engine lifetime:
// - binding 0: bindless RGBA8 / clip-mask `sampler2D` array (`UPDATE_AFTER_BIND`)
// - binding 1: bindless packed 1-bpp `R8_UINT` `usampler2D` array (`UPDATE_AFTER_BIND`)
// - binding 2: PLS layers (`rgba16f`) `[ring_slot*3 + 0=grp1, 1=grp2, 2=masks]`
// - binding 3: RW color targets (`rgba8`) `[ring_slot*8 + 0=root, 1=dst_copy, 2=src, 3..7=groups]`
layout(set = 0, binding = 0) uniform sampler2D u_textures[];
layout(set = 0, binding = 1) uniform usampler2D u_bitplanes[];
layout(set = 0, binding = 2, rgba16f) coherent uniform image2D u_pls_layers[12];
layout(set = 0, binding = 3, rgba8)   coherent uniform image2D u_rw_targets[32];

// ---------------------------------------------------------------------------
// SceneMeta helpers (stored in `paints[0..3]`, 64 bytes = 1 cache line)
// ---------------------------------------------------------------------------
vec4 scene_zoom_pan() {
    return PaintBuf(pc.paints_bda).paints[0];
}

vec2 scene_bbox_inv_scale() {
    return PaintBuf(pc.paints_bda).paints[1].xy;
}

uint64_t pack_u64(uint lo, uint hi) {
    return (uint64_t(hi) << 32ul) | uint64_t(lo);
}

uint64_t scene_headers_bda() {
    uvec4 w = floatBitsToUint(PaintBuf(pc.paints_bda).paints[2]);
    return pack_u64(w.x, w.y);
}

uint64_t scene_indices_bda() {
    uvec4 w = floatBitsToUint(PaintBuf(pc.paints_bda).paints[2]);
    return pack_u64(w.z, w.w);
}

uint64_t scene_shading_lut_bda() {
    uvec4 w = floatBitsToUint(PaintBuf(pc.paints_bda).paints[3]);
    return pack_u64(w.x, w.y);
}

uint64_t scene_tex_map_bda() {
    uvec4 w = floatBitsToUint(PaintBuf(pc.paints_bda).paints[3]);
    return pack_u64(w.z, w.w);
}

// Read `PaintShadingRecord[idx]` from `paints[4 + 4*idx .. +4]`.
uvec4 read_paint_header(uint idx) {
    return floatBitsToUint(PaintBuf(pc.paints_bda).paints[4u + idx * 4u]);
}
vec4 read_paint_params0(uint idx) {
    return PaintBuf(pc.paints_bda).paints[4u + idx * 4u + 1u];
}
vec4 read_paint_params1(uint idx) {
    return PaintBuf(pc.paints_bda).paints[4u + idx * 4u + 2u];
}
vec4 read_paint_params2(uint idx) {
    return PaintBuf(pc.paints_bda).paints[4u + idx * 4u + 3u];
}

uvec4 unpack_inst_bbox_u16(PrimitiveInstance inst) {
#if USE_F16
    return uvec4(inst.bbox_q12_4);
#else
    return uvec4(
        inst.bbox_xy & 0xFFFFu,
        inst.bbox_xy >> 16u,
        inst.bbox_zw & 0xFFFFu,
        inst.bbox_zw >> 16u
    );
#endif
}

vec4 unpack_inst_aux(PrimitiveInstance inst) {
#if USE_F16
    return vec4(inst.aux_f16);
#else
    return vec4(unpackHalf2x16(inst.aux_01), unpackHalf2x16(inst.aux_23));
#endif
}

uint read_curve_index(uint idx) {
    uint64_t ibda = scene_indices_bda();
#if USE_F16
    return uint(IndexBuf(ibda).indices[idx]);
#else
    uint word = IndexBuf(ibda).indices[idx >> 1u];
    return ((idx & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
#endif
}

uvec2 read_band_entry(uint idx) {
#if USE_F16
    return uvec2(BandBuf(pc.bands_bda).bands[idx]);
#else
    uint b = BandBuf(pc.bands_bda).bands[idx];
    return uvec2(b & 0xFFFFu, b >> 16u);
#endif
}

void read_curve_pts(uint ci, out vec2 p0, out vec2 p1, out vec2 p2) {
    CurveBuf cb = CurveBuf(pc.curves_bda);
#if USE_F16
    vec4 r0 = vec4(cb.curves[ci]);
    vec4 r1 = vec4(cb.curves[ci + 1u]);
    p0 = r0.xy;
    p1 = r0.zw;
    p2 = r1.xy;
#else
    uvec2 r0 = cb.curves[ci];
    uvec2 r1 = cb.curves[ci + 1u];
    p0 = unpackHalf2x16(r0.x);
    p1 = unpackHalf2x16(r0.y);
    p2 = unpackHalf2x16(r1.x);
#endif
}

vec4 unpack_premul_rgba8(uint packed) {
    return vec4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)
    ) * (1.0 / 255.0);
}

// ---------------------------------------------------------------------------
// Analytical SDF Rect & Line Capsule
// ---------------------------------------------------------------------------
float interval_cov_1d(float center, float lo, float hi) {
    return max(0.0, min(center + 0.5, hi) - max(center - 0.5, lo));
}

float eval_sdf_rect(vec2 page_px, vec2 zoom, TransformEntry tr, float stroke_half_w_px, bool is_stroked) {
    float lx = tr.m[0] * page_px.x + tr.m[2] * page_px.y + tr.m[4];
    float ly = tr.m[1] * page_px.x + tr.m[3] * page_px.y + tr.m[5];
    float sx = max(tr.px_scale.x / max(zoom.x, 1e-4), 1e-6);
    float sy = max(tr.px_scale.y / max(zoom.y, 1e-4), 1e-6);
    float w_out = 1.0 / sx;
    float h_out = 1.0 / sy;
    float x_out = lx * w_out;
    float y_out = ly * h_out;

    if (!is_stroked) {
        return clamp(interval_cov_1d(x_out, 0.0, w_out) * interval_cov_1d(y_out, 0.0, h_out), 0.0, 1.0);
    }

    float z_iso = sqrt(max(zoom.x * zoom.y, 1e-6));
    float hw = max(stroke_half_w_px * z_iso, 0.0);
    float outer = interval_cov_1d(x_out, -hw, w_out + hw) * interval_cov_1d(y_out, -hw, h_out + hw);
    float inner = 0.0;
    if (w_out > 2.0 * hw && h_out > 2.0 * hw) {
        inner = interval_cov_1d(x_out, hw, w_out - hw) * interval_cov_1d(y_out, hw, h_out - hw);
    }
    return clamp(outer - inner, 0.0, 1.0);
}

float eval_sdf_line_capsule(vec2 page_px, vec2 zoom, TransformEntry tr, uint cap_style) {
    float z_iso = sqrt(max(zoom.x * zoom.y, 1e-6));
    float lx = (tr.m[0] * page_px.x + tr.m[2] * page_px.y + tr.m[4]) * z_iso;
    float ly = (tr.m[1] * page_px.x + tr.m[3] * page_px.y + tr.m[5]) * z_iso;
    float len_out = tr.px_scale.x * z_iso;
    float hw = max(tr.px_scale.y * z_iso, 0.0);

    if (cap_style == 0u) {
        return clamp(interval_cov_1d(lx, 0.0, len_out) * interval_cov_1d(ly, -hw, hw), 0.0, 1.0);
    } else if (cap_style == 2u) {
        return clamp(interval_cov_1d(lx, -hw, len_out + hw) * interval_cov_1d(ly, -hw, hw), 0.0, 1.0);
    } else {
        float cx = clamp(lx, 0.0, len_out);
        float d = length(vec2(lx - cx, ly));
        float cov = clamp(hw + 0.5 - d, 0.0, 1.0);
        if (hw < 0.5) {
            cov *= clamp(2.0 * hw, 0.0, 1.0);
        }
        return cov;
    }
}

// ---------------------------------------------------------------------------
// Eric Lengyel Slug FP16 Curve-Band Evaluation (exact 0x2E74 + adaptive RGSS)
// ---------------------------------------------------------------------------
uint slug_root_code(float y0, float y1, float y2) {
    uint s0 = (y0 > 0.0) ? 2u : 0u;
    uint s1 = (y1 > 0.0) ? 4u : 0u;
    uint s2 = (y2 > 0.0) ? 8u : 0u;
    return (0x2E74u >> (s0 | s1 | s2)) & 3u;
}

float eval_slug_single_tap(
    float nx,
    float ny,
    float px_per_norm_x,
    float px_per_norm_y,
    SlugBandHeader hdr,
    bool even_odd
) {
    uint num_h = hdr.band_counts & 0xFFFFu;
    uint num_v = (hdr.band_counts >> 16u) & 0xFFFFu;
    if (num_h == 0u || num_v == 0u) {
        return 0.0;
    }

    // Horizontal ray (+X)
    float xcov = 0.0;
    float xwgt = 0.0;
    float x_exit = nx - 0.5 / px_per_norm_x;
    uint h_idx = uint(clamp(int(floor(ny * float(num_h))), 0, int(num_h) - 1));
    uvec2 hb = read_band_entry(hdr.h_band_offset + h_idx);
    uint h_count = hb.x;
    uint h_start = hdr.index_base + hb.y;

    for (uint i = 0u; i < h_count; ++i) {
        uint ci = hdr.curve_base + read_curve_index(h_start + i);
        vec2 p0, p1, p2;
        read_curve_pts(ci, p0, p1, p2);

        if (max(max(p0.x, p1.x), p2.x) < x_exit) {
            break;
        }

        float x0 = p0.x - nx;
        float y0 = p0.y - ny;
        float x1 = p1.x - nx;
        float y1 = p1.y - ny;
        float x2 = p2.x - nx;
        float y2 = p2.y - ny;

        uint code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }

        bool is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        float rx1 = 0.0;
        float rx2 = 0.0;
        if (is_line) {
            float denom = y0 - y2;
            float s = (abs(denom) > 1e-7) ? (y0 / denom) : 0.0;
            float rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            rx1 = rx;
            rx2 = rx;
        } else {
            float a = y0 - 2.0 * y1 + y2;
            float b = y0 - y1;
            float t1 = 0.0;
            float t2 = 0.0;
            if (abs(a) < 1e-5) {
                float t = (abs(b) > 1e-7) ? (y0 / (2.0 * b)) : 0.0;
                t1 = t;
                t2 = t;
            } else {
                float d = sqrt(max(b * b - a * y0, 0.0));
                t1 = (b - d) / a;
                t2 = (b + d) / a;
            }
            float ax = x0 - 2.0 * x1 + x2;
            float bx = 2.0 * (x1 - x0);
            rx1 = ((ax * t1 + bx) * t1 + x0) * px_per_norm_x;
            rx2 = ((ax * t2 + bx) * t2 + x0) * px_per_norm_x;
        }

        if ((code & 1u) != 0u) {
            xcov += clamp(rx1 + 0.5, 0.0, 1.0);
            xwgt = max(xwgt, clamp(1.0 - abs(rx1) * 2.0, 0.0, 1.0));
        }
        if (code > 1u) {
            xcov -= clamp(rx2 + 0.5, 0.0, 1.0);
            xwgt = max(xwgt, clamp(1.0 - abs(rx2) * 2.0, 0.0, 1.0));
        }
    }

    // Vertical ray (+Y)
    float ycov = 0.0;
    float ywgt = 0.0;
    float y_exit = ny - 0.5 / px_per_norm_y;
    uint v_idx = uint(clamp(int(floor(nx * float(num_v))), 0, int(num_v) - 1));
    uvec2 vb = read_band_entry(hdr.h_band_offset + num_h + v_idx);
    uint v_count = vb.x;
    uint v_start = hdr.index_base + vb.y;

    for (uint i = 0u; i < v_count; ++i) {
        uint ci = hdr.curve_base + read_curve_index(v_start + i);
        vec2 p0, p1, p2;
        read_curve_pts(ci, p0, p1, p2);

        if (max(max(p0.y, p1.y), p2.y) < y_exit) {
            break;
        }

        float x0 = p0.x - nx;
        float y0 = p0.y - ny;
        float x1 = p1.x - nx;
        float y1 = p1.y - ny;
        float x2 = p2.x - nx;
        float y2 = p2.y - ny;

        uint code = slug_root_code(x0, x1, x2);
        if (code == 0u) {
            continue;
        }

        bool is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        float ry1 = 0.0;
        float ry2 = 0.0;
        if (is_line) {
            float denom = x0 - x2;
            float s = (abs(denom) > 1e-7) ? (x0 / denom) : 0.0;
            float ry = (y0 + s * (y2 - y0)) * px_per_norm_y;
            ry1 = ry;
            ry2 = ry;
        } else {
            float a = x0 - 2.0 * x1 + x2;
            float b = x0 - x1;
            float t1 = 0.0;
            float t2 = 0.0;
            if (abs(a) < 1e-5) {
                float t = (abs(b) > 1e-7) ? (x0 / (2.0 * b)) : 0.0;
                t1 = t;
                t2 = t;
            } else {
                float d = sqrt(max(b * b - a * x0, 0.0));
                t1 = (b - d) / a;
                t2 = (b + d) / a;
            }
            float ay = y0 - 2.0 * y1 + y2;
            float by = 2.0 * (y1 - y0);
            ry1 = ((ay * t1 + by) * t1 + y0) * px_per_norm_y;
            ry2 = ((ay * t2 + by) * t2 + y0) * px_per_norm_y;
        }

        if ((code & 1u) != 0u) {
            ycov -= clamp(ry1 + 0.5, 0.0, 1.0);
            ywgt = max(ywgt, clamp(1.0 - abs(ry1) * 2.0, 0.0, 1.0));
        }
        if (code > 1u) {
            ycov += clamp(ry2 + 0.5, 0.0, 1.0);
            ywgt = max(ywgt, clamp(1.0 - abs(ry2) * 2.0, 0.0, 1.0));
        }
    }

    float weighted = (xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, 1.0 / 65536.0);
    float cov = max(abs(weighted), min(abs(xcov), abs(ycov)));
    if (even_odd) {
        float f = fract(cov * 0.5);
        cov = 1.0 - abs(1.0 - 2.0 * f);
    }
    return clamp(cov, 0.0, 1.0);
}

float eval_slug_adaptive(vec2 page_px, vec2 zoom, TransformEntry tr, SlugBandHeader hdr, bool even_odd) {
    float ext_x = max(hdr.bbox_em.z - hdr.bbox_em.x, 1e-6);
    float ext_y = max(hdr.bbox_em.w - hdr.bbox_em.y, 1e-6);
    float em_x = tr.m[0] * page_px.x + tr.m[2] * page_px.y + tr.m[4];
    float em_y = tr.m[1] * page_px.x + tr.m[3] * page_px.y + tr.m[5];
    float nx = (em_x - hdr.bbox_em.x) / ext_x;
    float ny = (em_y - hdr.bbox_em.y) / ext_y;

    float em_px_x = max(tr.px_scale.x / max(zoom.x, 1e-4), 1e-6);
    float em_px_y = max(tr.px_scale.y / max(zoom.y, 1e-4), 1e-6);
    float px_per_norm_x = ext_x / em_px_x;
    float px_per_norm_y = ext_y / em_px_y;

    float margin_x = 1.0 / px_per_norm_x;
    float margin_y = 1.0 / px_per_norm_y;
    if (nx < -margin_x || nx > 1.0 + margin_x || ny < -margin_y || ny > 1.0 + margin_y) {
        return 0.0;
    }

    float min_proj = min(px_per_norm_x, px_per_norm_y);
    if (min_proj < 12.0) {
        float inv_zx = 1.0 / max(zoom.x, 1e-4);
        float inv_zy = 1.0 / max(zoom.y, 1e-4);
        float dnx_dx = (tr.m[0] * inv_zx) / ext_x;
        float dny_dx = (tr.m[1] * inv_zx) / ext_y;
        float dnx_dy = (tr.m[2] * inv_zy) / ext_x;
        float dny_dy = (tr.m[3] * inv_zy) / ext_y;
        // 4-tap Rotated-Grid Supersampling (RGSS) for micro & small body text (< 12 px):
        // provides 4 unique X and 4 unique Y sub-pixel coordinates at 2.25x less cost than 3x3!
        const vec2 rgss[4] = vec2[4](
            vec2(-0.375, -0.125),
            vec2( 0.125, -0.375),
            vec2( 0.375,  0.125),
            vec2(-0.125,  0.375)
        );
        float sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            vec2 o = rgss[k];
            sum += eval_slug_single_tap(
                nx + o.x * dnx_dx + o.y * dnx_dy,
                ny + o.x * dny_dx + o.y * dny_dy,
                px_per_norm_x * 2.0,
                px_per_norm_y * 2.0,
                hdr,
                even_odd
            );
        }
        return clamp(sum * 0.25, 0.0, 1.0);
    }

    return eval_slug_single_tap(nx, ny, px_per_norm_x, px_per_norm_y, hdr, even_odd);
}

// ---------------------------------------------------------------------------
// Axial / Radial Shading LUT Evaluation
// ---------------------------------------------------------------------------
vec4 sample_shading_lut(float u, uint offset, uint count) {
    if (count == 0u) {
        return vec4(0.0);
    }
    ShadingBuf sb = ShadingBuf(scene_shading_lut_bda());
    float f = clamp(u, 0.0, 1.0) * float(count - 1u);
    uint i0 = uint(floor(f));
    uint i1 = min(i0 + 1u, count - 1u);
    float frac = f - float(i0);
    return mix(sb.lut[offset + i0], sb.lut[offset + i1], frac);
}

vec4 eval_shading(vec2 page_px, TransformEntry tr, uint paint_idx) {
    float sx = tr.m[0] * page_px.x + tr.m[2] * page_px.y + tr.m[4];
    float sy = tr.m[1] * page_px.x + tr.m[3] * page_px.y + tr.m[5];
    uvec4 hdr = read_paint_header(paint_idx);
    vec4 params0 = read_paint_params0(paint_idx);
    vec4 params1 = read_paint_params1(paint_idx);
    vec4 params2 = read_paint_params2(paint_idx);

    uint kind = hdr.x;
    uint offset = hdr.y;
    uint count = hdr.z;
    uint extend = hdr.w;
    bool ext0 = (extend & 1u) != 0u;
    bool ext1 = (extend & 2u) != 0u;

    float u = 0.0;
    bool valid = false;

    if (kind == PAINT_AXIAL) {
        vec2 p0 = params0.xy;
        vec2 p1 = params0.zw;
        vec2 d = p1 - p0;
        float denom = dot(d, d);
        if (denom > 1e-9) {
            u = dot(vec2(sx, sy) - p0, d) / denom;
            valid = true;
        }
    } else if (kind == PAINT_RADIAL) {
        vec2 c0 = params0.xy;
        float r0 = params0.z;
        vec2 c1 = vec2(params0.w, params1.x);
        float r1 = params1.y;
        vec2 dc = c1 - c0;
        float dr = r1 - r0;
        vec2 dp = vec2(sx, sy) - c0;
        float a = dot(dc, dc) - dr * dr;
        float b = -2.0 * (dot(dp, dc) + r0 * dr);
        float c = dot(dp, dp) - r0 * r0;
        if (abs(a) < 1e-7) {
            if (abs(b) > 1e-7) {
                float s = -c / b;
                if (r0 + s * dr >= 0.0) {
                    u = s;
                    valid = true;
                }
            }
        } else {
            float disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                float sq = sqrt(disc);
                float s1 = (-b + sq) / (2.0 * a);
                float s0 = (-b - sq) / (2.0 * a);
                float hi = max(s0, s1);
                float lo = min(s0, s1);
                if (r0 + hi * dr >= 0.0 && (hi >= 0.0 || ext0) && (hi <= 1.0 || ext1)) {
                    u = hi;
                    valid = true;
                } else if (r0 + lo * dr >= 0.0 && (lo >= 0.0 || ext0) && (lo <= 1.0 || ext1)) {
                    u = lo;
                    valid = true;
                }
            }
        }
    }

    if (!valid || (u < 0.0 && !ext0) || (u > 1.0 && !ext1)) {
        return params2;
    }
    return sample_shading_lut(u, offset, count);
}

// ---------------------------------------------------------------------------
// Shared Bindless Clip-Mask & Analytical Primitive Color Evaluation
// ---------------------------------------------------------------------------
float sample_rop_clip_mask(vec2 frag_xy, uint clip_tex_idx) {
    if (clip_tex_idx == 0u) {
        return 1.0;
    }
    ivec2 dims = textureSize(u_textures[nonuniformEXT(clip_tex_idx)], 0);
    if (dims.x <= 1 && dims.y <= 1) {
        return texelFetch(u_textures[nonuniformEXT(clip_tex_idx)], ivec2(0, 0), 0).r;
    }
    ivec2 p = clamp(ivec2(floor(frag_xy)), ivec2(0), dims - ivec2(1));
    return texelFetch(u_textures[nonuniformEXT(clip_tex_idx)], p, 0).r;
}

vec4 eval_primitive_src(PrimitiveInstance inst, vec2 frag_xy, vec4 zp) {
    uint kind = inst.kind_blend_meta & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    vec4 aux = unpack_inst_aux(inst);
    float stroke_half_w = aux.x;
    float opacity = aux.y;

    vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
    TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
    vec4 src = vec4(0.0);

    if (kind == PRIM_SDF_RECT) {
        float cov = eval_sdf_rect(page_px, zp.xy, tr, stroke_half_w, (flags & FLAG_STROKED_OR_MASK) != 0u);
        vec4 col = ((flags & FLAG_PAINT_INDIRECT) != 0u)
            ? read_paint_params0(inst.paint_or_color)
            : unpack_premul_rgba8(inst.paint_or_color);
        src = col * cov;
    } else if (kind == PRIM_SDF_LINE_CAPSULE) {
        float cov = eval_sdf_line_capsule(page_px, zp.xy, tr, inst.payload_a);
        vec4 col = ((flags & FLAG_PAINT_INDIRECT) != 0u)
            ? read_paint_params0(inst.paint_or_color)
            : unpack_premul_rgba8(inst.paint_or_color);
        src = col * cov;
    } else if (kind == PRIM_SLUG_SHAPE) {
        SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
        float cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
        vec4 col = ((flags & FLAG_PAINT_INDIRECT) != 0u)
            ? read_paint_params0(inst.paint_or_color)
            : unpack_premul_rgba8(inst.paint_or_color);
        src = col * cov;
    } else if (kind == PRIM_IMAGE_QUAD) {
        float lx = tr.m[0] * page_px.x + tr.m[2] * page_px.y + tr.m[4];
        float ly = tr.m[1] * page_px.x + tr.m[3] * page_px.y + tr.m[5];
        float u = lx;
        float v = 1.0 - ly;
        float edge_cov = eval_sdf_rect(page_px, zp.xy, tr, 0.0, false);
        if (edge_cov > 0.0) {
            uint bindless_slot = TexMapBuf(scene_tex_map_bda()).slots[inst.payload_a];
            if ((flags & FLAG_ONE_BPP_BITPLANE) != 0u) {
                vec4 params1 = read_paint_params1(inst.paint_or_color);
                vec4 params2 = read_paint_params2(inst.paint_or_color);
                int img_w = int(params1.x);
                int img_h = int(params1.y);
                bool black_is_1 = params1.z > 0.5;
                float fx = u * float(img_w);
                float fy = v * float(img_h);
                float step_x = (tr.px_scale.x / max(zp.x, 1e-4)) * float(img_w);
                float step_y = (tr.px_scale.y / max(zp.y, 1e-4)) * float(img_h);
                float ink = 0.0;
                if (step_x > 1.2 || step_y > 1.2) {
                    float hx = step_x * 0.25;
                    float hy = step_y * 0.25;
                    const vec2 taps[4] = vec2[4](
                        vec2(-hx, -hy), vec2(hx, -hy), vec2(-hx, hy), vec2(hx, hy)
                    );
                    for (int t = 0; t < 4; ++t) {
                        int sx = clamp(int(floor(fx + taps[t].x)), 0, max(img_w - 1, 0));
                        int sy = clamp(int(floor(fy + taps[t].y)), 0, max(img_h - 1, 0));
                        uint byte_val = texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(sx >> 3, sy), 0).r;
                        uint bit = (byte_val >> (7u - uint(sx & 7))) & 1u;
                        bool is_ink = black_is_1 ? (bit == 1u) : (bit == 0u);
                        ink += is_ink ? 1.0 : 0.0;
                    }
                    ink *= 0.25;
                } else {
                    int sx = clamp(int(floor(fx)), 0, max(img_w - 1, 0));
                    int sy = clamp(int(floor(fy)), 0, max(img_h - 1, 0));
                    uint byte_val = texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(sx >> 3, sy), 0).r;
                    uint bit = (byte_val >> (7u - uint(sx & 7))) & 1u;
                    bool is_ink = black_is_1 ? (bit == 1u) : (bit == 0u);
                    ink = is_ink ? 1.0 : 0.0;
                }
                if ((flags & FLAG_STROKED_OR_MASK) != 0u) {
                    src = params2 * (ink * edge_cov);
                } else {
                    float luma = 1.0 - ink;
                    float a = opacity * edge_cov;
                    src = vec4(luma * a, luma * a, luma * a, a);
                }
            } else {
                vec2 uv = clamp(vec2(u, v), vec2(0.0), vec2(1.0));
                vec4 rgba_sample = textureLod(u_textures[nonuniformEXT(bindless_slot)], uv, 0.0);
                src = rgba_sample * (opacity * edge_cov);
            }
        }
    } else if (kind == PRIM_SHADING_QUAD) {
        vec4 sh = eval_shading(page_px, tr, inst.paint_or_color);
        src = sh * opacity;
    }

    return src;
}

// ---------------------------------------------------------------------------
// Complete PDF 1.4 Separable + Non-Separable Blend Equations (`f16` / `f32`)
// ---------------------------------------------------------------------------
SCALAR_T pdf_lum(VEC3_S c) {
    return SCALAR_T(0.30) * c.r + SCALAR_T(0.59) * c.g + SCALAR_T(0.11) * c.b;
}

VEC3_S pdf_clip_color(VEC3_S c_in) {
    VEC3_S c = c_in;
    SCALAR_T l = pdf_lum(c);
    SCALAR_T n = min(c.r, min(c.g, c.b));
    SCALAR_T x = max(c.r, max(c.g, c.b));
    if (n < SCALAR_T(0.0)) {
        c = VEC3_S(l) + ((c - VEC3_S(l)) * l) / max(l - n, SCALAR_T(1e-4));
    }
    if (x > SCALAR_T(1.0)) {
        c = VEC3_S(l) + ((c - VEC3_S(l)) * (SCALAR_T(1.0) - l)) / max(x - l, SCALAR_T(1e-4));
    }
    return clamp(c, VEC3_S(SCALAR_T(0.0)), VEC3_S(SCALAR_T(1.0)));
}

VEC3_S pdf_set_lum(VEC3_S c, SCALAR_T l) {
    return pdf_clip_color(c + VEC3_S(l - pdf_lum(c)));
}

SCALAR_T pdf_sat(VEC3_S c) {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

VEC3_S pdf_set_sat(VEC3_S c, SCALAR_T s) {
    SCALAR_T mn = min(c.r, min(c.g, c.b));
    SCALAR_T mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {
        return VEC3_S(SCALAR_T(0.0));
    }
    return clamp((c - VEC3_S(mn)) * (s / (mx - mn)), VEC3_S(SCALAR_T(0.0)), VEC3_S(SCALAR_T(1.0)));
}

SCALAR_T pdf_blend_chan(SCALAR_T cb, SCALAR_T cs, uint mode) {
    switch (mode) {
        case 1u: return cb * cs;
        case 2u: return cb + cs - cb * cs;
        case 3u:
            return (cb <= SCALAR_T(0.5))
                ? (SCALAR_T(2.0) * cb * cs)
                : (SCALAR_T(1.0) - SCALAR_T(2.0) * (SCALAR_T(1.0) - cb) * (SCALAR_T(1.0) - cs));
        case 4u: return min(cb, cs);
        case 5u: return max(cb, cs);
        case 6u:
            if (cb == SCALAR_T(0.0)) return SCALAR_T(0.0);
            if (cs >= SCALAR_T(1.0)) return SCALAR_T(1.0);
            return min(SCALAR_T(1.0), cb / max(SCALAR_T(1.0) - cs, SCALAR_T(1e-4)));
        case 7u:
            if (cb >= SCALAR_T(1.0)) return SCALAR_T(1.0);
            if (cs == SCALAR_T(0.0)) return SCALAR_T(0.0);
            return SCALAR_T(1.0) - min(SCALAR_T(1.0), (SCALAR_T(1.0) - cb) / max(cs, SCALAR_T(1e-4)));
        case 8u:
            return (cs <= SCALAR_T(0.5))
                ? (SCALAR_T(2.0) * cb * cs)
                : (SCALAR_T(1.0) - SCALAR_T(2.0) * (SCALAR_T(1.0) - cb) * (SCALAR_T(1.0) - cs));
        case 9u: {
            if (cs <= SCALAR_T(0.5)) {
                return cb - (SCALAR_T(1.0) - SCALAR_T(2.0) * cs) * cb * (SCALAR_T(1.0) - cb);
            }
            SCALAR_T d = (cb <= SCALAR_T(0.25))
                ? (((SCALAR_T(16.0) * cb - SCALAR_T(12.0)) * cb + SCALAR_T(4.0)) * cb)
                : SCALAR_T(sqrt(max(float(cb), 0.0)));
            return cb + (SCALAR_T(2.0) * cs - SCALAR_T(1.0)) * (d - cb);
        }
        case 10u: return abs(cb - cs);
        case 11u: return cb + cs - SCALAR_T(2.0) * cb * cs;
        default:  return cs;
    }
}

vec4 pdf_composite_premul(vec4 dst_f32, vec4 src_f32, uint mode) {
    VEC4_S dst = VEC4_S(dst_f32);
    VEC4_S src = VEC4_S(src_f32);
    if (src.a <= SCALAR_T(0.0)) {
        return dst_f32;
    }
    if (mode == 0u || dst.a <= SCALAR_T(0.0)) {
        return vec4(src + dst * (SCALAR_T(1.0) - src.a));
    }
    VEC3_S cb = dst.rgb / max(dst.a, SCALAR_T(1e-4));
    VEC3_S cs = src.rgb / max(src.a, SCALAR_T(1e-4));
    VEC3_S b;
    if (mode <= 11u) {
        b = VEC3_S(
            pdf_blend_chan(cb.r, cs.r, mode),
            pdf_blend_chan(cb.g, cs.g, mode),
            pdf_blend_chan(cb.b, cs.b, mode)
        );
    } else if (mode == 12u) {
        b = pdf_set_lum(pdf_set_sat(cs, pdf_sat(cb)), pdf_lum(cb));
    } else if (mode == 13u) {
        b = pdf_set_lum(pdf_set_sat(cb, pdf_sat(cs)), pdf_lum(cb));
    } else if (mode == 14u) {
        b = pdf_set_lum(cs, pdf_lum(cb));
    } else {
        b = pdf_set_lum(cb, pdf_lum(cs));
    }
    VEC3_S out_rgb = (SCALAR_T(1.0) - dst.a) * src.rgb
                   + (SCALAR_T(1.0) - src.a) * dst.rgb
                   + (dst.a * src.a) * b;
    SCALAR_T out_a = src.a + dst.a * (SCALAR_T(1.0) - src.a);
    return vec4(
        clamp(out_rgb, VEC3_S(SCALAR_T(0.0)), VEC3_S(SCALAR_T(1.0))),
        clamp(out_a, SCALAR_T(0.0), SCALAR_T(1.0))
    );
}
