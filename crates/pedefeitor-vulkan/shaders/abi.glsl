// Shared Vulkan 1.3/1.4 BDA + Push-Constant ABI and 1:1 CPU-parity analytical
// Slug / DirectPathF32 / SDF / Image / TilingPattern / Shading / SoftMask / Blend library.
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
#else
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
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
const uint PRIM_DIRECT_PATH_F32  = 9u;
const uint PRIM_TILING_PATTERN   = 10u;

const uint FLAG_EVEN_ODD         = 1u << 0u;
const uint FLAG_PAINT_INDIRECT   = 1u << 1u;
const uint FLAG_ONE_BPP_BITPLANE = 1u << 2u;
const uint FLAG_ISOLATED_GROUP   = 1u << 3u;
const uint FLAG_KNOCKOUT_GROUP   = 1u << 4u;
const uint FLAG_HAS_SMASK        = 1u << 5u;
const uint FLAG_SMASK_LUMINOSITY = 1u << 6u;
const uint FLAG_CLIP_F32         = 1u << 6u;
const uint FLAG_STROKED_OR_MASK  = 1u << 7u;
const uint FLAG_CLIP_INTERSECT   = 1u << 7u;

const uint PAINT_SOLID           = 0u;
const uint PAINT_AXIAL           = 1u;
const uint PAINT_RADIAL          = 2u;
const uint PAINT_IMAGE           = 3u;

const uint IMAGE_FLAG_ONE_BPP     = 1u << 0u;
const uint IMAGE_FLAG_STRAIGHT_16 = 1u << 1u;

const uint TILING_MASK_RECT     = 0u;
const uint TILING_MASK_SLUG     = 1u;
const uint TILING_MASK_F32_PATH = 2u;

// Exact 32-byte match to `pedefeitor_core::gpu_abi::PrimitiveInstance`.
// Read `aux` as raw `u16vec4` / `uint` so `aux_f16[3]` (`smask_idx_plus1`) is NEVER
// canonicalized by FP16 NaN hardware!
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
    u16vec4 aux_raw;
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

struct ElemEval {
    vec3  cs; // straight RGB in [0, 1]
    float f;  // geometric shape coverage in [0, 1]
    float q;  // effective opacity (including soft mask) in [0, 1]
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer InstanceBuf  { PrimitiveInstance items[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TransformBuf { TransformEntry xforms[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PaintBuf     { uvec4 paints[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer HeaderBuf    { SlugBandHeader headers[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer ShadingBuf   { vec4 lut[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer TexMapBuf    { uint slots[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer AuxBuf       { uint words[]; };

#if USE_F16
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer CurveBuf     { f16vec4 curves[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer BandBuf      { u16vec2 bands[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2)  readonly buffer IndexBuf     { uint16_t indices[]; };
#else
layout(buffer_reference, scalar, buffer_reference_align = 8)  readonly buffer CurveBuf     { uvec2 curves[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer BandBuf      { uint bands[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4)  readonly buffer IndexBuf     { uint indices[]; };
#endif

// Persistent single descriptor set (`set = 0`) bound once for the engine lifetime:
// - binding 0: bindless RGBA8 / RGBA16_UNORM / clip-mask R8 / smask R8 `sampler2D` array (`UPDATE_AFTER_BIND`)
// - binding 1: bindless packed 1-bpp `R8_UINT` `usampler2D` array (`UPDATE_AFTER_BIND`)
// - binding 2: PLS layers (`rgba16f`) `[ring_slot*3 + 0=grp1, 1=grp2, 2=masks]`
// - binding 3: RW root targets (`rgba8`) `[ring_slot*2 + 0=root, 1=root_copy]`
// - binding 4: RW exact full-state layers (`rgba16f`) (`UPDATE_AFTER_BIND`)
layout(set = 0, binding = 0) uniform sampler2D u_textures[];
layout(set = 0, binding = 1) uniform usampler2D u_bitplanes[];
layout(set = 0, binding = 2, rgba16f) coherent uniform image2D u_pls_layers[12];
layout(set = 0, binding = 3, rgba8)   coherent uniform image2D u_rw_targets[8];
layout(set = 0, binding = 4, rgba16f) coherent uniform image2D u_rw_f16[];

// ---------------------------------------------------------------------------
// SceneMeta helpers (stored in `paints[0..7]`, 128 bytes = 2 cache lines)
//   paints[0] = zoom_pan
//   paints[1] = (bbox_inv_scale.x, bbox_inv_scale.y, width_bits, height_bits)
//   paints[2] = (headers_bda lo/hi, indices_bda lo/hi)
//   paints[3] = (shading_lut_bda lo/hi, tex_map_bda lo/hi)
//   paints[4] = (aux_u32_bda lo/hi, f32_headers_u32_offset, f32_bands_u32_offset)
//   paints[5] = (f32_indices_u32_offset, f32_curves_u32_offset, tiling_records_u32_offset, smask_records_u32_offset)
//   paints[6] = (aux_flags, bg_rgba8, 0, 0)
//   paints[7] = reserved
//   paints[8 + 4*idx .. +4] = PaintShadingRecord[idx]
// ---------------------------------------------------------------------------
uint64_t pack_u64(uint lo, uint hi) {
    return (uint64_t(hi) << 32ul) | uint64_t(lo);
}

vec4 meta_zoom_pan(uint64_t pbda) {
    return uintBitsToFloat(PaintBuf(pbda).paints[0]);
}

vec2 meta_bbox_inv_scale(uint64_t pbda) {
    return uintBitsToFloat(PaintBuf(pbda).paints[1].xy);
}

uint64_t meta_headers_bda(uint64_t pbda) {
    uvec4 w = PaintBuf(pbda).paints[2];
    return pack_u64(w.x, w.y);
}

uint64_t meta_indices_bda(uint64_t pbda) {
    uvec4 w = PaintBuf(pbda).paints[2];
    return pack_u64(w.z, w.w);
}

uint64_t meta_shading_lut_bda(uint64_t pbda) {
    uvec4 w = PaintBuf(pbda).paints[3];
    return pack_u64(w.x, w.y);
}

uint64_t meta_tex_map_bda(uint64_t pbda) {
    uvec4 w = PaintBuf(pbda).paints[3];
    return pack_u64(w.z, w.w);
}

uint64_t meta_aux_u32_bda(uint64_t pbda) {
    uvec4 w = PaintBuf(pbda).paints[4];
    return pack_u64(w.x, w.y);
}

uvec2 meta_aux_off0(uint64_t pbda) {
    return PaintBuf(pbda).paints[4].zw; // (f32_headers_u32_offset, f32_bands_u32_offset)
}

uvec4 meta_aux_off1(uint64_t pbda) {
    return PaintBuf(pbda).paints[5]; // (f32_indices, f32_curves, tiling_records, smask_records)
}

uint meta_aux_flags(uint64_t pbda) {
    return PaintBuf(pbda).paints[6].x;
}

uint meta_bg_rgba8(uint64_t pbda) {
    return PaintBuf(pbda).paints[6].y;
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
// Exact `f32` Color / Premul / ISO 32000-1 Separable + Non-Separable Blend Math
// ---------------------------------------------------------------------------
vec4 premul_to_straight(vec4 p) {
    float a = clamp(p.a, 0.0, 1.0);
    if (a > 1e-6) {
        return vec4(clamp(p.rgb / a, vec3(0.0), vec3(1.0)), a);
    }
    return vec4(0.0);
}

float pdf_lum(vec3 c) {
    return 0.30 * c.r + 0.59 * c.g + 0.11 * c.b;
}

vec3 pdf_clip_color(vec3 c_in) {
    vec3 c = c_in;
    float l = pdf_lum(c);
    float n = min(c.r, min(c.g, c.b));
    float x = max(c.r, max(c.g, c.b));
    if (n < 0.0) {
        c = vec3(l) + ((c - vec3(l)) * l) / max(l - n, 1e-5);
    }
    if (x > 1.0) {
        c = vec3(l) + ((c - vec3(l)) * (1.0 - l)) / max(x - l, 1e-5);
    }
    return clamp(c, vec3(0.0), vec3(1.0));
}

vec3 pdf_set_lum(vec3 c, float l) {
    return pdf_clip_color(c + vec3(l - pdf_lum(c)));
}

float pdf_sat(vec3 c) {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

vec3 pdf_set_sat(vec3 c, float s) {
    float mn = min(c.r, min(c.g, c.b));
    float mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {
        return vec3(0.0);
    }
    return clamp((c - vec3(mn)) * (s / (mx - mn)), vec3(0.0), vec3(1.0));
}

float pdf_blend_chan(float cb, float cs, uint mode) {
    switch (mode) {
        case 1u: return cb * cs;
        case 2u: return cb + cs - cb * cs;
        case 3u:
            return (cb <= 0.5)
                ? (2.0 * cb * cs)
                : (1.0 - 2.0 * (1.0 - cb) * (1.0 - cs));
        case 4u: return min(cb, cs);
        case 5u: return max(cb, cs);
        case 6u:
            if (cb <= 0.0) return 0.0;
            if (cs >= 1.0) return 1.0;
            return min(1.0, cb / max(1.0 - cs, 1e-5));
        case 7u:
            if (cb >= 1.0) return 1.0;
            if (cs <= 0.0) return 0.0;
            return 1.0 - min(1.0, (1.0 - cb) / max(cs, 1e-5));
        case 8u:
            return (cs <= 0.5)
                ? (2.0 * cb * cs)
                : (1.0 - 2.0 * (1.0 - cb) * (1.0 - cs));
        case 9u: {
            if (cs <= 0.5) {
                return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
            }
            float d = (cb <= 0.25)
                ? (((16.0 * cb - 12.0) * cb + 4.0) * cb)
                : sqrt(max(cb, 0.0));
            return cb + (2.0 * cs - 1.0) * (d - cb);
        }
        case 10u: return abs(cb - cs);
        case 11u: return cb + cs - 2.0 * cb * cs;
        default:  return cs;
    }
}

vec3 pdf_blend_rgb(vec3 cb, vec3 cs, uint mode) {
    if (mode <= 11u) {
        return vec3(
            pdf_blend_chan(cb.r, cs.r, mode),
            pdf_blend_chan(cb.g, cs.g, mode),
            pdf_blend_chan(cb.b, cs.b, mode)
        );
    } else if (mode == 12u) {
        return pdf_set_lum(pdf_set_sat(cs, pdf_sat(cb)), pdf_lum(cb));
    } else if (mode == 13u) {
        return pdf_set_lum(pdf_set_sat(cb, pdf_sat(cs)), pdf_lum(cb));
    } else if (mode == 14u) {
        return pdf_set_lum(cs, pdf_lum(cb));
    } else {
        return pdf_set_lum(cb, pdf_lum(cs));
    }
}

vec4 pdf_composite_premul(vec4 dst, vec4 src, uint mode) {
    if (src.a <= 0.0) {
        return dst;
    }
    if (mode == 0u || dst.a <= 0.0) {
        return clamp(src + dst * (1.0 - src.a), vec4(0.0), vec4(1.0));
    }
    vec3 cb = dst.rgb / max(dst.a, 1e-6);
    vec3 cs = src.rgb / max(src.a, 1e-6);
    vec3 b = pdf_blend_rgb(cb, cs, mode);
    vec3 out_rgb = (1.0 - dst.a) * src.rgb + (1.0 - src.a) * dst.rgb + (dst.a * src.a) * b;
    float out_a = src.a + dst.a * (1.0 - src.a);
    return vec4(clamp(out_rgb, vec3(0.0), vec3(1.0)), clamp(out_a, 0.0, 1.0));
}

// ---------------------------------------------------------------------------
// Bindless Clip-Mask & Soft-Mask Atlas Sampling (shared by graphics & compute)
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

float sample_soft_mask_from_meta(uint64_t pbda, vec2 page_px, uint smask_p1) {
    if (smask_p1 == 0u || (meta_aux_flags(pbda) & 4u) == 0u) {
        return 1.0;
    }
    uint64_t abda = meta_aux_u32_bda(pbda);
    if (abda == 0ul) {
        return 1.0;
    }
    AuxBuf aux = AuxBuf(abda);
    uint sw = meta_aux_off1(pbda).w + (smask_p1 - 1u) * 8u;
    int bx0 = int(aux.words[sw + 0u]);
    int by0 = int(aux.words[sw + 1u]);
    int bw  = int(aux.words[sw + 2u]);
    int bh  = int(aux.words[sw + 3u]);
    int ax0 = int(aux.words[sw + 4u]);
    int ay0 = int(aux.words[sw + 5u]);
    uint bindless_slot = aux.words[sw + 6u]; // Patched by host to u_textures[] R8_UNORM slot
    uint def_o = aux.words[sw + 7u];

    int lx = int(floor(page_px.x)) - bx0;
    int ly = int(floor(page_px.y)) - by0;
    if (lx >= 0 && ly >= 0 && lx < bw && ly < bh) {
        return texelFetch(u_textures[nonuniformEXT(bindless_slot)], ivec2(ax0 + lx, ay0 + ly), 0).r;
    }
    return float(def_o) * (1.0 / 255.0);
}

#ifndef RESOLVE_COMPUTE_SHADER

// Universal 64-byte Push Constant block for all graphics shaders.
layout(push_constant, scalar) uniform PushConstants {
    uint64_t instances_bda;   // 8B
    uint64_t transforms_bda;  // 8B
    uint64_t curves_bda;      // 8B
    uint64_t bands_bda;       // 8B
    uint64_t paints_bda;      // 8B: paints[0..7] = SceneMeta, paints[8 + 4*k..] = PaintShadingRecord[k]
    vec2     inv_viewport_px; // 8B: 2.0 / vec2(width_px, height_px)
    vec2     tile_origin_px;  // 8B: pan/tile offset
    uint     base_instance;   // 4B
    uint     render_flags;    // 4B
} pc;

vec4 scene_zoom_pan()        { return meta_zoom_pan(pc.paints_bda); }
vec2 scene_bbox_inv_scale()  { return meta_bbox_inv_scale(pc.paints_bda); }
uint64_t scene_headers_bda() { return meta_headers_bda(pc.paints_bda); }
uint64_t scene_indices_bda() { return meta_indices_bda(pc.paints_bda); }
uint64_t scene_shading_lut_bda() { return meta_shading_lut_bda(pc.paints_bda); }
uint64_t scene_tex_map_bda() { return meta_tex_map_bda(pc.paints_bda); }

uvec4 read_paint_header(uint idx) {
    return PaintBuf(pc.paints_bda).paints[8u + idx * 4u];
}
vec4 read_paint_params0(uint idx) {
    return uintBitsToFloat(PaintBuf(pc.paints_bda).paints[8u + idx * 4u + 1u]);
}
vec4 read_paint_params1(uint idx) {
    return uintBitsToFloat(PaintBuf(pc.paints_bda).paints[8u + idx * 4u + 2u]);
}
vec4 read_paint_params2(uint idx) {
    return uintBitsToFloat(PaintBuf(pc.paints_bda).paints[8u + idx * 4u + 3u]);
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

vec3 unpack_inst_aux_f32(PrimitiveInstance inst) {
#if USE_F16
    uint w01 = uint(inst.aux_raw.x) | (uint(inst.aux_raw.y) << 16u);
    uint w23 = uint(inst.aux_raw.z);
    vec2 a01 = unpackHalf2x16(w01);
    vec2 a23 = unpackHalf2x16(w23);
    return vec3(a01.x, a01.y, a23.x);
#else
    vec2 a01 = unpackHalf2x16(inst.aux_01);
    vec2 a23 = unpackHalf2x16(inst.aux_23);
    return vec3(a01.x, a01.y, a23.x);
#endif
}

uint unpack_inst_smask_p1(PrimitiveInstance inst) {
#if USE_F16
    return uint(inst.aux_raw.w);
#else
    return inst.aux_23 >> 16u;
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

// `unpack_premul_rgba8` is defined above so both graphics and compute shaders can call it.

// ---------------------------------------------------------------------------
// Analytical SDF Rect & Line Capsule (with 4x4 sub-2px round discs)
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
        if (len_out < 0.05 && hw < 2.0) {
            if (abs(lx) > hw + 0.5 || abs(ly) > hw + 0.5) {
                return 0.0;
            }
            float r2 = hw * hw;
            uint hits = 0u;
            const float off[4] = float[4](-0.375, -0.125, 0.125, 0.375);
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
            return float(hits) * (1.0 / 16.0);
        }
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
// Eric Lengyel Slug Curve-Band Evaluation (<4px 8-subrow + <12px 4-tap RGSS)
// ---------------------------------------------------------------------------
uint slug_root_code(float y0, float y1, float y2) {
    uint s0 = (y0 > 0.0) ? 2u : 0u;
    uint s1 = (y1 > 0.0) ? 4u : 0u;
    uint s2 = (y2 > 0.0) ? 8u : 0u;
    return (0x2E74u >> (s0 | s1 | s2)) & 3u;
}

float eval_slug_horiz_only(float nx, float ny, float px_per_norm_x, SlugBandHeader hdr, bool even_odd) {
    uint num_h = hdr.band_counts & 0xFFFFu;
    if (num_h == 0u || ny < 0.0 || ny > 1.0) {
        return 0.0;
    }
    float xcov = 0.0;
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
        float y0 = p0.y - ny; float y1 = p1.y - ny; float y2 = p2.y - ny;
        uint code = slug_root_code(y0, y1, y2);
        if (code == 0u) { continue; }
        float x0 = p0.x - nx; float x1 = p1.x - nx; float x2 = p2.x - nx;
        bool is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        float rx1 = 0.0; float rx2 = 0.0;
        if (is_line) {
            float denom = y0 - y2;
            float s = (abs(denom) > 1e-7) ? (y0 / denom) : 0.0;
            float rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            rx1 = rx; rx2 = rx;
        } else {
            float a = y0 - 2.0 * y1 + y2;
            float b = y0 - y1;
            float t1 = 0.0; float t2 = 0.0;
            if (abs(a) < 1e-5) {
                float t = (abs(b) > 1e-7) ? (y0 / (2.0 * b)) : 0.0;
                t1 = t; t2 = t;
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
        if ((code & 1u) != 0u) { xcov += clamp(rx1 + 0.5, 0.0, 1.0); }
        if (code > 1u)         { xcov -= clamp(rx2 + 0.5, 0.0, 1.0); }
    }
    float cov = abs(xcov);
    if (even_odd) {
        float f = fract(cov * 0.5);
        cov = 1.0 - abs(1.0 - 2.0 * f);
    }
    return clamp(cov, 0.0, 1.0);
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
        if (max(max(p0.x, p1.x), p2.x) < x_exit) { break; }
        float x0 = p0.x - nx; float y0 = p0.y - ny;
        float x1 = p1.x - nx; float y1 = p1.y - ny;
        float x2 = p2.x - nx; float y2 = p2.y - ny;
        uint code = slug_root_code(y0, y1, y2);
        if (code == 0u) { continue; }
        bool is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        float rx1 = 0.0; float rx2 = 0.0;
        if (is_line) {
            float denom = y0 - y2;
            float s = (abs(denom) > 1e-7) ? (y0 / denom) : 0.0;
            float rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            rx1 = rx; rx2 = rx;
        } else {
            float a = y0 - 2.0 * y1 + y2;
            float b = y0 - y1;
            float t1 = 0.0; float t2 = 0.0;
            if (abs(a) < 1e-5) {
                float t = (abs(b) > 1e-7) ? (y0 / (2.0 * b)) : 0.0;
                t1 = t; t2 = t;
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
        if (max(max(p0.y, p1.y), p2.y) < y_exit) { break; }
        float x0 = p0.x - nx; float y0 = p0.y - ny;
        float x1 = p1.x - nx; float y1 = p1.y - ny;
        float x2 = p2.x - nx; float y2 = p2.y - ny;
        uint code = slug_root_code(x0, x1, x2);
        if (code == 0u) { continue; }
        bool is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        float ry1 = 0.0; float ry2 = 0.0;
        if (is_line) {
            float denom = x0 - x2;
            float s = (abs(denom) > 1e-7) ? (x0 / denom) : 0.0;
            float ry = (y0 + s * (y2 - y0)) * px_per_norm_y;
            ry1 = ry; ry2 = ry;
        } else {
            float a = x0 - 2.0 * x1 + x2;
            float b = x0 - x1;
            float t1 = 0.0; float t2 = 0.0;
            if (abs(a) < 1e-5) {
                float t = (abs(b) > 1e-7) ? (x0 / (2.0 * b)) : 0.0;
                t1 = t; t2 = t;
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

    float inv_zx = 1.0 / max(zoom.x, 1e-4);
    float inv_zy = 1.0 / max(zoom.y, 1e-4);
    if (px_per_norm_x < 4.0 && px_per_norm_y < 4.0
        && abs(tr.m[1]) <= 1e-4 * abs(tr.m[0]) && abs(tr.m[2]) <= 1e-4 * abs(tr.m[3])) {
        float dny_dy = (tr.m[3] * inv_zy) / ext_y;
        float sum = 0.0;
        for (int r = 0; r < 8; ++r) {
            float oy = (float(r) + 0.5) * 0.125 - 0.5;
            sum += eval_slug_horiz_only(nx, ny + oy * dny_dy, px_per_norm_x, hdr, even_odd);
        }
        return clamp(sum * 0.125, 0.0, 1.0);
    }

    float max_proj = max(px_per_norm_x, px_per_norm_y);
    if (max_proj < 12.0) {
        // Exact non-overlapping 3x3 sub-cell partition matching CPU `eval_slug_coverage_rgss`.
        float dnx_dx = (tr.m[0] * inv_zx) / ext_x;
        float dny_dx = (tr.m[1] * inv_zx) / ext_y;
        float dnx_dy = (tr.m[2] * inv_zy) / ext_x;
        float dny_dy = (tr.m[3] * inv_zy) / ext_y;
        const float third = 1.0 / 3.0;
        const float off[3] = float[3](-third, 0.0, third);
        float sum = 0.0;
        for (int ky = 0; ky < 3; ++ky) {
            float oy = off[ky];
            for (int kx = 0; kx < 3; ++kx) {
                float ox = off[kx];
                sum += eval_slug_single_tap(
                    nx + ox * dnx_dx + oy * dnx_dy,
                    ny + ox * dny_dx + oy * dny_dy,
                    px_per_norm_x * 3.0,
                    px_per_norm_y * 3.0,
                    hdr,
                    even_odd
                );
            }
        }
        return clamp(sum * (1.0 / 9.0), 0.0, 1.0);
    }

    if (px_per_norm_x < 48.0 || px_per_norm_y < 48.0) {
        // Exact non-overlapping 2x2 sub-cell partition of [-0.5, +0.5]^2 matching CPU!
        float dnx_dx = (tr.m[0] * inv_zx) / ext_x;
        float dny_dx = (tr.m[1] * inv_zx) / ext_y;
        float dnx_dy = (tr.m[2] * inv_zy) / ext_x;
        float dny_dy = (tr.m[3] * inv_zy) / ext_y;
        const vec2 grid2[4] = vec2[4](
            vec2(-0.25, -0.25),
            vec2( 0.25, -0.25),
            vec2(-0.25,  0.25),
            vec2( 0.25,  0.25)
        );
        float sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            vec2 o = grid2[k];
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
// Pure-GPU Exact `f32` Y-Monotonic `i32`-Winding 2D Scanline Evaluator (`DirectPathF32`, `CLIP_F32`)
// Evaluates exact half-open `[y_min, y_max)` crossings across `K = 8` stratified sub-rows with
// continuous-X analytical integration (up to 16 crossings/sub-row) + 16-bin overflow fallback!
// ---------------------------------------------------------------------------
float eval_f32_path_adaptive(vec2 page_px, vec2 zoom, uint f32_hdr_idx, bool even_odd) {
    uint64_t abda = meta_aux_u32_bda(pc.paints_bda);
    if (abda == 0ul) {
        return 0.0;
    }
    AuxBuf aux = AuxBuf(abda);
    uvec2 off0 = meta_aux_off0(pc.paints_bda);
    uvec4 off1 = meta_aux_off1(pc.paints_bda);
    uint hw = off0.x + f32_hdr_idx * 8u;
    vec4 bbox_dev = vec4(
        uintBitsToFloat(aux.words[hw + 0u]),
        uintBitsToFloat(aux.words[hw + 1u]),
        uintBitsToFloat(aux.words[hw + 2u]),
        uintBitsToFloat(aux.words[hw + 3u])
    );
    uint h_band_off  = aux.words[hw + 4u];
    uint band_counts = aux.words[hw + 5u];
    uint index_base  = aux.words[hw + 6u];
    uint curve_base  = aux.words[hw + 7u];
    uint num_h = band_counts & 0xFFFFu;
    uint num_x = (band_counts >> 16u) & 0xFFFFu;
    if (num_h == 0u || num_x == 0u) {
        return 0.0;
    }

    float inv_zx = 1.0 / max(abs(zoom.x), 1e-4);
    float inv_zy = 1.0 / max(abs(zoom.y), 1e-4);
    float px_lo = page_px.x - 0.5 * inv_zx;
    float px_hi = page_px.x + 0.5 * inv_zx;
    float py_lo = page_px.y - 0.5 * inv_zy;
    float py_hi = page_px.y + 0.5 * inv_zy;
    if (px_hi <= bbox_dev.x || px_lo >= bbox_dev.z || py_hi <= bbox_dev.y || py_lo >= bbox_dev.w) {
        return 0.0;
    }

    float inv_px_w = 1.0 / max(px_hi - px_lo, 1e-6);
    float inv_ext_x = 1.0 / max(bbox_dev.z - bbox_dev.x, 1e-6);
    float inv_ext_y = 1.0 / max(bbox_dev.w - bbox_dev.y, 1e-6);
    uint tx = (num_x > 1u)
        ? uint(clamp(int(floor((page_px.x - bbox_dev.x) * inv_ext_x * float(num_x))), 0, int(num_x) - 1))
        : 0u;

    float cov_sum = 0.0;
    float dy_sub = inv_zy * 0.125;

    for (int sub = 0; sub < 8; ++sub) {
        float y_s = py_lo + (float(sub) + 0.5) * dy_sub;
        if (y_s < bbox_dev.y || y_s >= bbox_dev.w) {
            continue;
        }
        uint by = uint(clamp(int(floor((y_s - bbox_dev.y) * inv_ext_y * float(num_h))), 0, int(num_h) - 1));
        uint cell_idx = (num_x > 1u) ? (by * num_x + tx) : by;
        uint b_word = off0.y + (h_band_off + cell_idx) * 2u;
        uint count = aux.words[b_word];
        uint idx_pos = off1.x + index_base + aux.words[b_word + 1u];

        int right_wind = 0;
        if (num_x > 1u) {
            right_wind = int(aux.words[idx_pos]);
            idx_pos += 1u;
        }

        float xs[16];
        int dirs[16];
        int bins[16];
        int n_cross = 0;
        bool overflow = false;

        for (uint k = 0u; k < count; ++k) {
            uint ci = curve_base + aux.words[idx_pos + k];
            uint cw = off1.y + ci * 8u;
            float c0x = uintBitsToFloat(aux.words[cw + 0u]);
            float c0y = uintBitsToFloat(aux.words[cw + 1u]);
            float c1x = uintBitsToFloat(aux.words[cw + 2u]);
            float c1y = uintBitsToFloat(aux.words[cw + 3u]);
            float c2x = uintBitsToFloat(aux.words[cw + 4u]);
            float c2y = uintBitsToFloat(aux.words[cw + 5u]);
            if (max(max(c0x, c1x), c2x) < px_lo) {
                break;
            }
            float ymin = min(c0y, c2y);
            float ymax = max(c0y, c2y);
            if (y_s < ymin || y_s >= ymax) {
                continue;
            }
            bool geom_up = (c0y < c2y);
            int dir = int(aux.words[cw + 7u]);
            bool is_line = (aux.words[cw + 6u] & 1u) != 0u;
            float x_hit;
            if (is_line) {
                float t = (y_s - c0y) / (c2y - c0y);
                x_hit = c0x + t * (c2x - c0x);
            } else {
                float a = c0y - 2.0 * c1y + c2y;
                float b = c0y - c1y;
                float c = c0y - y_s;
                float s_root = sqrt(max(b * b - a * c, 0.0));
                float denom = geom_up ? (b - s_root) : (b + s_root);
                float t = (abs(denom) > 1e-12) ? clamp(c / denom, 0.0, 1.0) : 0.0;
                float mt = 1.0 - t;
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
                            int b = clamp(int(floor((xs[j] - px_lo) * inv_px_w * 16.0 + 0.5)), 0, 16);
                            if (b == 16) { right_wind += dirs[j]; }
                            else if (b > 0) { bins[b - 1] += dirs[j]; }
                        }
                        int b = clamp(int(floor((x_hit - px_lo) * inv_px_w * 16.0 + 0.5)), 0, 16);
                        if (b == 16) { right_wind += dir; }
                        else if (b > 0) { bins[b - 1] += dir; }
                    }
                } else {
                    int b = clamp(int(floor((x_hit - px_lo) * inv_px_w * 16.0 + 0.5)), 0, 16);
                    if (b == 16) { right_wind += dir; }
                    else if (b > 0) { bins[b - 1] += dir; }
                }
            }
        }

        if (!overflow) {
            if (n_cross == 0) {
                bool inside = even_odd ? ((right_wind & 1) != 0) : (right_wind != 0);
                if (inside) { cov_sum += 1.0; }
            } else {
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
                float row_len = 0.0;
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
            float hits = 0.0;
            for (int m = 15; m >= 0; --m) {
                bool inside = even_odd ? ((w & 1) != 0) : (w != 0);
                if (inside) { hits += 1.0; }
                if (m > 0) { w += bins[m - 1]; }
            }
            cov_sum += hits * (1.0 / 16.0);
        }
    }

    return clamp(cov_sum * 0.125, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Axial / Radial Shading LUT Evaluation & Shape Paint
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
                    u = s; valid = true;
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
                    u = hi; valid = true;
                } else if (r0 + lo * dr >= 0.0 && (lo >= 0.0 || ext0) && (lo <= 1.0 || ext1)) {
                    u = lo; valid = true;
                }
            }
        }
    }

    if (!valid || (u < 0.0 && !ext0) || (u > 1.0 && !ext1)) {
        return params2;
    }
    return sample_shading_lut(u, offset, count);
}

vec4 eval_shape_paint(vec2 page_px, TransformEntry tr, PrimitiveInstance inst, uint flags) {
    if ((flags & FLAG_PAINT_INDIRECT) == 0u) {
        return unpack_premul_rgba8(inst.paint_or_color);
    }
    uvec4 hdr = read_paint_header(inst.paint_or_color);
    if (hdr.x == PAINT_AXIAL || hdr.x == PAINT_RADIAL) {
        return eval_shading(page_px, tr, inst.paint_or_color);
    }
    return read_paint_params0(inst.paint_or_color);
}

// ---------------------------------------------------------------------------
// Image Quad & Periodic Tiling Pattern Split Evaluators
// ---------------------------------------------------------------------------
ElemEval eval_image_quad_split(
    vec2 page_px,
    vec4 zp,
    TransformEntry tr,
    PrimitiveInstance inst,
    uint flags,
    float opacity,
    float sm
) {
    ElemEval res = ElemEval(vec3(0.0), 0.0, 0.0);
    float lx = tr.m[0] * page_px.x + tr.m[2] * page_px.y + tr.m[4];
    float ly = tr.m[1] * page_px.x + tr.m[3] * page_px.y + tr.m[5];
    float u = lx;
    float v = 1.0 - ly;
    bool is_mask = (flags & FLAG_STROKED_OR_MASK) != 0u;

    float inv_zx = 1.0 / max(zp.x, 1e-4);
    float inv_zy = 1.0 / max(zp.y, 1e-4);
    float du_px = length(vec2(tr.m[0] * inv_zx, tr.m[2] * inv_zy));
    float dv_px = length(vec2(tr.m[1] * inv_zx, tr.m[3] * inv_zy));
    uvec4 hdr = read_paint_header(inst.paint_or_color);
    vec4 params1 = read_paint_params1(inst.paint_or_color);
    vec4 params2 = read_paint_params2(inst.paint_or_color);
    uint bindless_slot = TexMapBuf(scene_tex_map_bda()).slots[inst.payload_a];

    bool inside_uv = (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0);
    if (!is_mask && !inside_uv) {
        return res;
    }

    if ((flags & FLAG_ONE_BPP_BITPLANE) != 0u) {
        int iw = max(int(params1.x), 1);
        int ih = max(int(params1.y), 1);
        float fw = float(iw);
        float fh = float(ih);
        float fp_x = du_px * fw;
        float fp_y = dv_px * fh;
        bool downsampled = (fp_x > 1.05 || fp_y > 1.05);
        float edge = 1.0;
        if (is_mask) {
            if (downsampled) {
                float ex0 = max(u * fw - 0.5 * fp_x, 0.0);
                float ex1 = min(u * fw + 0.5 * fp_x, fw);
                float ey0 = max(v * fh - 0.5 * fp_y, 0.0);
                float ey1 = min(v * fh + 0.5 * fp_y, fh);
                if (ex1 <= ex0 || ey1 <= ey0) { return res; }
                edge = clamp(((ex1 - ex0) * (ey1 - ey0)) / max(fp_x * fp_y, 1e-6), 0.0, 1.0);
            } else if (!inside_uv) {
                return res;
            }
        }
        float uc = clamp(u, 0.0, 1.0);
        float vc = clamp(v, 0.0, 1.0);
        float x0_f = max(uc * fw - 0.5 * fp_x, 0.0);
        float x1_f = min(uc * fw + 0.5 * fp_x, fw);
        float y0_f = max(vc * fh - 0.5 * fp_y, 0.0);
        float y1_f = min(vc * fh + 0.5 * fp_y, fh);
        bool black_is_1 = params1.z > 0.5;
        float ink_f = 0.0;
        if (downsampled && x1_f > x0_f && y1_f > y0_f) {
            int ix0 = clamp(int(floor(x0_f + 1e-4)), 0, iw - 1);
            int ix1 = clamp(int(ceil(x1_f - 1e-4)), ix0 + 1, iw);
            int iy0 = clamp(int(floor(y0_f + 1e-4)), 0, ih - 1);
            int iy1 = clamp(int(ceil(y1_f - 1e-4)), iy0 + 1, ih);
            int n_cols = ix1 - ix0;
            int n_rows = iy1 - iy0;
            int step_y = (n_rows > 64) ? max(n_rows / 32, 1) : 1;
            int b0 = ix0 >> 3;
            int b1 = (ix1 - 1) >> 3;
            uint first_mask = 0xFFu >> uint(ix0 & 7);
            uint last_mask = (0xFFu << (7u - uint((ix1 - 1) & 7))) & 0xFFu;
            uint ones = 0u;
            uint total = 0u;
            for (int sy = iy0; sy < iy1; sy += step_y) {
                if (b0 == b1) {
                    uint bv = texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(b0, sy), 0).r;
                    ones += uint(bitCount(bv & first_mask & last_mask));
                } else {
                    ones += uint(bitCount(texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(b0, sy), 0).r & first_mask));
                    int b_step = ((b1 - b0) > 32) ? max((b1 - b0) / 16, 1) : 1;
                    for (int b = b0 + 1; b < b1; b += b_step) {
                        ones += uint(bitCount(texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(b, sy), 0).r)) * uint(b_step);
                    }
                    ones += uint(bitCount(texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(b1, sy), 0).r & last_mask));
                }
                total += uint(n_cols);
            }
            float frac_ones = (total > 0u) ? clamp(float(ones) / float(total), 0.0, 1.0) : 0.0;
            ink_f = black_is_1 ? frac_ones : (1.0 - frac_ones);
        } else {
            int sx = min(int(floor(uc * fw)), iw - 1);
            int sy = min(int(floor(vc * fh)), ih - 1);
            uint bv = texelFetch(u_bitplanes[nonuniformEXT(bindless_slot)], ivec2(sx >> 3, sy), 0).r;
            uint bit = (bv >> (7u - uint(sx & 7))) & 1u;
            bool is_ink = black_is_1 ? (bit == 1u) : (bit == 0u);
            ink_f = is_ink ? 1.0 : 0.0;
        }
        if (is_mask) {
            vec4 st = premul_to_straight(params2);
            res.cs = st.rgb;
            res.f = ink_f * edge;
            res.q = st.a * sm;
        } else {
            float luma = 1.0 - ink_f;
            res.cs = vec3(luma);
            res.f = 1.0;
            res.q = opacity * sm;
        }
        return res;
    }

    vec4 params0 = read_paint_params0(inst.paint_or_color);
    ivec2 dims = textureSize(u_textures[nonuniformEXT(bindless_slot)], 0);
    int x_base = clamp(int(round(params0.x * float(dims.x))), 0, max(dims.x - 1, 0));
    int y_base = clamp(int(round(params0.y * float(dims.y))), 0, max(dims.y - 1, 0));
    int iw = max(int(round((params0.z - params0.x) * float(dims.x))), 1);
    int ih = max(int(round((params0.w - params0.y) * float(dims.y))), 1);
    iw = min(iw, max(dims.x - x_base, 1));
    ih = min(ih, max(dims.y - y_base, 1));
    float fw = float(iw);
    float fh = float(ih);
    float fp_x = du_px * fw;
    float fp_y = dv_px * fh;
    bool is_straight_16 = (hdr.z & IMAGE_FLAG_STRAIGHT_16) != 0u;
    uint mode_flag = hdr.w;
    bool downsampled = (mode_flag != 3u) && (fp_x > 1.05 || fp_y > 1.05);
    float edge = 1.0;
    if (is_mask) {
        if (fp_x > 1.05 || fp_y > 1.05) {
            float ex0 = max(u * fw - 0.5 * fp_x, 0.0);
            float ex1 = min(u * fw + 0.5 * fp_x, fw);
            float ey0 = max(v * fh - 0.5 * fp_y, 0.0);
            float ey1 = min(v * fh + 0.5 * fp_y, fh);
            if (ex1 <= ex0 || ey1 <= ey0) { return res; }
            edge = clamp(((ex1 - ex0) * (ey1 - ey0)) / max(fp_x * fp_y, 1e-6), 0.0, 1.0);
        } else if (!inside_uv) {
            return res;
        }
    }
    float uc = clamp(u, 0.0, 1.0);
    float vc = clamp(v, 0.0, 1.0);
    // Match image_box_span on CPU. Keep fractional mask coverage independent.
    bool fit_edges = !is_mask && ((tr.m[1] == 0.0 && tr.m[2] == 0.0) || (tr.m[0] == 0.0 && tr.m[3] == 0.0));
    float fx0 = (fit_edges && fp_x > 1.0 && uc * fw < fp_x) ? 0.0 : max(uc * fw - 0.5 * fp_x, 0.0);
    float fx1 = (fit_edges && fp_x > 1.0 && uc * fw + fp_x > fw) ? fw : min(uc * fw + 0.5 * fp_x, fw);
    float fy0 = (fit_edges && fp_y > 1.0 && vc * fh < fp_y) ? 0.0 : max(vc * fh - 0.5 * fp_y, 0.0);
    float fy1 = (fit_edges && fp_y > 1.0 && vc * fh + fp_y > fh) ? fh : min(vc * fh + 0.5 * fp_y, fh);

    vec4 st = vec4(0.0);

    if (!downsampled || fx1 <= fx0 || fy1 <= fy0) {
        int sx = min(int(floor(uc * fw)), iw - 1);
        int sy = min(int(floor(vc * fh)), ih - 1);
        vec4 p = texelFetch(u_textures[nonuniformEXT(bindless_slot)], ivec2(x_base + sx, y_base + sy), 0);
        st = is_straight_16 ? clamp(p, vec4(0.0), vec4(1.0)) : premul_to_straight(p);
    } else {
        int ix0 = min(int(floor(fx0)), iw - 1);
        int ix1 = clamp(int(ceil(fx1)), ix0 + 1, iw);
        int iy0 = min(int(floor(fy0)), ih - 1);
        int iy1 = clamp(int(ceil(fy1)), iy0 + 1, ih);
        int step_x = max((ix1 - ix0) / 12, 1);
        int step_y = max((iy1 - iy0) / 12, 1);
        vec4 acc = vec4(0.0);
        float wsum = 0.0;
        for (int sy = iy0; sy < iy1; sy += step_y) {
            float wy = (step_y == 1) ? (min(float(sy + 1), fy1) - max(float(sy), fy0)) : 1.0;
            for (int sx = ix0; sx < ix1; sx += step_x) {
                float wx = (step_x == 1) ? (min(float(sx + 1), fx1) - max(float(sx), fx0)) : 1.0;
                float w = wx * wy;
                vec4 p = texelFetch(u_textures[nonuniformEXT(bindless_slot)], ivec2(x_base + sx, y_base + sy), 0);
                if (is_straight_16) {
                    p = vec4(p.rgb * p.a, p.a);
                }
                acc += p * w;
                wsum += w;
            }
        }
        vec4 avg = (wsum > 1e-6) ? (acc / wsum) : vec4(0.0);
        st = premul_to_straight(avg);
    }

    if (mode_flag == 2u) {
        st = vec4(params2.rgb, st.a);
    }
    res.cs = st.rgb;
    res.f = edge;
    res.q = st.a * opacity * sm;
    return res;
}

ElemEval eval_tiling_pattern_split(
    vec2 frag_xy,
    vec2 page_px,
    vec4 zp,
    PrimitiveInstance inst,
    float opacity,
    float sm
) {
    ElemEval res = ElemEval(vec3(0.0), 0.0, 0.0);
    uint64_t abda = meta_aux_u32_bda(pc.paints_bda);
    if (abda == 0ul) {
        return res;
    }
    AuxBuf aux = AuxBuf(abda);
    uint tw_base = meta_aux_off1(pc.paints_bda).z + inst.payload_a * 16u;
    float a = uintBitsToFloat(aux.words[tw_base + 0u]);
    float b = uintBitsToFloat(aux.words[tw_base + 1u]);
    float c = uintBitsToFloat(aux.words[tw_base + 2u]);
    float d = uintBitsToFloat(aux.words[tw_base + 3u]);
    float tx = uintBitsToFloat(aux.words[tw_base + 4u]);
    float ty = uintBitsToFloat(aux.words[tw_base + 5u]);
    float cell_px_x = uintBitsToFloat(aux.words[tw_base + 6u]);
    float cell_px_y = uintBitsToFloat(aux.words[tw_base + 7u]);
    vec4 avg_rgba = vec4(
        uintBitsToFloat(aux.words[tw_base + 8u]),
        uintBitsToFloat(aux.words[tw_base + 9u]),
        uintBitsToFloat(aux.words[tw_base + 10u]),
        uintBitsToFloat(aux.words[tw_base + 11u])
    );
    uint tile_img_id = aux.words[tw_base + 12u];
    uint mask_kind   = aux.words[tw_base + 13u];
    uint mask_idx    = aux.words[tw_base + 14u];
    uint mask_flags  = aux.words[tw_base + 15u];
    bool even_odd    = (mask_flags & 1u) != 0u;

    float shape_cov = 0.0;
    if (mask_kind == TILING_MASK_RECT) {
        uvec4 qb = unpack_inst_bbox_u16(inst);
        vec2 bscale = scene_bbox_inv_scale();
        vec2 v0 = vec2(float(qb.x) * bscale.x, float(qb.y) * bscale.y) * zp.xy + zp.zw;
        vec2 v1 = vec2(float(qb.z) * bscale.x, float(qb.w) * bscale.y) * zp.xy + zp.zw;
        shape_cov = interval_cov_1d(frag_xy.x, v0.x, v1.x) * interval_cov_1d(frag_xy.y, v0.y, v1.y);
    } else if (mask_kind == TILING_MASK_SLUG) {
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[mask_idx];
        shape_cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, even_odd);
    } else {
        shape_cov = eval_f32_path_adaptive(page_px, zp.xy, mask_idx, even_odd);
    }
    if (shape_cov <= 0.0) {
        return res;
    }

    float zx = max(zp.x, 1e-4);
    float zy = max(zp.y, 1e-4);
    uint bindless_slot = TexMapBuf(scene_tex_map_bda()).slots[tile_img_id];
    ivec2 dims = textureSize(u_textures[nonuniformEXT(bindless_slot)], 0);
    int tex_w = max(dims.x, 1);
    int tex_h = max(dims.y, 1);
    vec4 sample_premul = avg_rgba;

    if (!(cell_px_x * zx < 0.5 && cell_px_y * zy < 0.5)) {
        float tpp_x = float(tex_w) / max(cell_px_x * zx, 0.5);
        float tpp_y = float(tex_h) / max(cell_px_y * zy, 0.5);
        bool is_rot = abs(b) > 1e-6 || abs(c) > 1e-6;
        int n = 1;
        if (tpp_x >= 14.0 || tpp_y >= 14.0)      { n = 16; }
        else if (tpp_x >= 10.0 || tpp_y >= 10.0) { n = 12; }
        else if (tpp_x >= 6.0 || tpp_y >= 6.0)   { n = 8; }
        else if (tpp_x >= 1.5 || tpp_y >= 1.5 || is_rot) { n = 4; }
        vec4 acc = vec4(0.0);
        float inv_n = 1.0 / float(n);
        float inv_zx = 1.0 / zx;
        float inv_zy = 1.0 / zy;
        for (int j = 0; j < n; ++j) {
            float oy = ((float(j) + 0.5) * inv_n - 0.5) * inv_zy;
            float py = page_px.y + oy;
            float bx = c * py + tx;
            float by = d * py + ty;
            for (int i = 0; i < n; ++i) {
                float ox = ((float(i) + 0.5) * inv_n - 0.5) * inv_zx;
                float px = page_px.x + ox;
                float u = fract(a * px + bx);
                float v = fract(b * px + by);
                int wx = min(int(floor(u * float(tex_w))), tex_w - 1);
                int wy = min(int(floor((1.0 - v) * float(tex_h))), tex_h - 1);
                acc += texelFetch(u_textures[nonuniformEXT(bindless_slot)], ivec2(wx, wy), 0);
            }
        }
        sample_premul = acc * (inv_n * inv_n);
    }

    vec4 st = premul_to_straight(sample_premul);
    res.cs = st.rgb;
    res.f = shape_cov;
    res.q = st.a * opacity * sm;
    return res;
}

ElemEval eval_primitive_split(PrimitiveInstance inst, vec2 frag_xy, vec4 zp) {
    ElemEval res = ElemEval(vec3(0.0), 0.0, 0.0);
    uint kind = inst.kind_blend_meta & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    vec3 aux = unpack_inst_aux_f32(inst);
    float stroke_half_w = aux.x;
    float opacity = clamp(aux.y, 0.0, 1.0);
    float shape_scale = (aux.z > 0.0) ? clamp(aux.z, 0.0, 1.0) : 1.0;
    uint smask_p1 = unpack_inst_smask_p1(inst);

    vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
    float sm = sample_soft_mask_from_meta(pc.paints_bda, page_px, smask_p1);

    if (kind == PRIM_SDF_RECT) {
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        float cov = eval_sdf_rect(page_px, zp.xy, tr, stroke_half_w, (flags & FLAG_STROKED_OR_MASK) != 0u);
        if (cov <= 0.0) { return res; }
        vec4 st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov; res.q = st.a * sm;
    } else if (kind == PRIM_SDF_LINE_CAPSULE) {
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        float cov = eval_sdf_line_capsule(page_px, zp.xy, tr, inst.payload_a);
        if (cov <= 0.0) { return res; }
        vec4 st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov; res.q = st.a * sm;
    } else if (kind == PRIM_SLUG_SHAPE) {
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
        float cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0) { return res; }
        vec4 st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov * shape_scale; res.q = st.a * sm;
    } else if (kind == PRIM_DIRECT_PATH_F32) {
        float cov = eval_f32_path_adaptive(page_px, zp.xy, inst.payload_a, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0) { return res; }
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        vec4 st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov * shape_scale; res.q = st.a * sm;
    } else if (kind == PRIM_IMAGE_QUAD) {
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        res = eval_image_quad_split(page_px, zp, tr, inst, flags, opacity, sm);
    } else if (kind == PRIM_SHADING_QUAD) {
        uvec4 qb = unpack_inst_bbox_u16(inst);
        vec2 bscale = scene_bbox_inv_scale();
        vec2 v0 = vec2(float(qb.x) * bscale.x, float(qb.y) * bscale.y) * zp.xy + zp.zw;
        vec2 v1 = vec2(float(qb.z) * bscale.x, float(qb.w) * bscale.y) * zp.xy + zp.zw;
        float sc_cov = interval_cov_1d(frag_xy.x, v0.x, v1.x) * interval_cov_1d(frag_xy.y, v0.y, v1.y);
        if (sc_cov <= 0.0) { return res; }
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        vec4 sh = eval_shading(page_px, tr, inst.paint_or_color);
        vec4 st = premul_to_straight(sh);
        res.cs = st.rgb; res.f = sc_cov; res.q = st.a * opacity * sm;
    } else if (kind == PRIM_TILING_PATTERN) {
        res = eval_tiling_pattern_split(frag_xy, page_px, zp, inst, opacity, sm);
    }

    return res;
}

#endif // !RESOLVE_COMPUTE_SHADER
