//! WGSL shaders for the v2 Hybrid Instanced Analytical WebGPU Pipeline (`wgpu 31.0.1`):
//!
//! 1. [`INSTANCED_ANALYTICAL_WGSL`]: Hardware-instanced vertex + fragment shaders (`vs_main`,
//!    `fs_main`, `fs_clip_mask`, `fs_group_mrt`, `fs_elem_split`) staying strictly within
//!    WebGPU's baseline `maxStorageBuffersPerShaderStage = 8` limit while supporting full 1:1
//!    CPU parity: `SdfRect`, `SdfLineCapsule` (with 4×4 sub-2px discs), `SlugShape` (Lengyel
//!    `0x2E74` + `<4px` 8-subrow + `<12px` RGSS), `DirectPathF32`, `CLIP_F32`, `TilingPattern`,
//!    `SoftMask` 2D-array atlas, `ImageQuad` (area box downsample, nearest Form DAG, `mode=2`
//!    tint, `Rgba16Straight`, 1-bpp `countOneBits` box integration), and `ShadingQuad` AA.
//! 2. [`generate_scissored_resolve_wgsl`]: Exact `f32` scissored `@workgroup_size(16, 16, 1)`
//!    ISO 32000-1 §11.4.4 / §11.4.5 / §11.4.6 compute resolve (`cs_resolve_root` for `rgba8unorm`,
//!    `cs_resolve_group` for 2-MRT `rgba16float` `col` + `fg_ag`).
//! 3. [`BLIT_RGBA_WGSL`]: Fullscreen `vs_blit` / `fs_blit` (`Rgba8 -> Bgra8`) and `fs_blit_2mrt`
//!    (`Rgba8/Rgba16F -> 2x Rgba16F` non-isolated group backdrop copy).
//!
//! Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
//! (https://jcgt.org/published/0006/02/02/), MIT License / Public Domain Patent Dedication.

/// Hardware-instanced analytical vertex + fragment WGSL shader (`vs_main`, `fs_main`,
/// `fs_clip_mask`, `fs_group_mrt`, `fs_elem_split`).
///
/// Uses exactly 8 read-only storage buffers and 2 uniform buffers (100% WebGPU baseline compatible).
pub const INSTANCED_ANALYTICAL_WGSL: &str = r#"
const PRIM_SDF_RECT: u32         = 0u;
const PRIM_SDF_LINE_CAPSULE: u32 = 1u;
const PRIM_SLUG_SHAPE: u32       = 2u;
const PRIM_IMAGE_QUAD: u32       = 3u;
const PRIM_SHADING_QUAD: u32     = 4u;
const PRIM_CLIP_PUSH: u32        = 5u;
const PRIM_DIRECT_PATH_F32: u32  = 9u;
const PRIM_TILING_PATTERN: u32   = 10u;

const FLAG_EVEN_ODD: u32         = 1u << 0u;
const FLAG_PAINT_INDIRECT: u32   = 1u << 1u;
const FLAG_ONE_BPP_BITPLANE: u32 = 1u << 2u;
const FLAG_CLIP_F32: u32         = 1u << 6u;
const FLAG_STROKED_OR_MASK: u32  = 1u << 7u;

const PAINT_SOLID: u32           = 0u;
const PAINT_AXIAL: u32           = 1u;
const PAINT_RADIAL: u32          = 2u;
const PAINT_IMAGE: u32           = 3u;

const IMAGE_FLAG_STRAIGHT_16: u32 = 1u << 1u;

const TILING_MASK_RECT: u32      = 0u;
const TILING_MASK_SLUG: u32      = 1u;
const TILING_MASK_F32_PATH: u32  = 2u;

struct ViewportUniforms {
    viewport_size_px: vec2<f32>,
    inv_viewport_size: vec2<f32>,
    zoom_pan: vec4<f32>,
    bbox_inv_scale: vec2<f32>,
    page_size_px: vec2<u32>,
    bg_rgba8: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
};

struct GpuAuxHeader {
    slug_indices_u32_offset: u32,
    f32_headers_u32_offset: u32,
    f32_bands_u32_offset: u32,
    f32_indices_u32_offset: u32,
    f32_curves_u32_offset: u32,
    tiling_records_u32_offset: u32,
    smask_records_u32_offset: u32,
    flags: u32,
    smask_atlas_info: vec4<u32>,
    _pad: vec4<u32>,
};

struct PrimitiveInstance {
    bbox_xy: u32,
    bbox_zw: u32,
    kind_blend_meta: u32,
    inv_ctm_idx: u32,
    payload_a: u32,
    paint_or_color: u32,
    aux_01: u32,
    aux_23: u32,
};

struct TransformEntry {
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    px_scale_x: f32,
    px_scale_y: f32,
};

struct SlugBandHeader {
    bbox_em: vec4<f32>,
    h_band_offset: u32,
    band_counts: u32,
    index_base: u32,
    curve_base: u32,
};

struct PaintShadingRecord {
    header: vec4<u32>,
    params0: vec4<f32>,
    params1: vec4<f32>,
    params2: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) instance_idx: u32,
};

struct MrtOut {
    @location(0) rt0: vec4<f32>,
    @location(1) rt1: vec4<f32>,
};

struct ElemEval {
    cs: vec3<f32>,
    f: f32,
    q: f32,
};

// Group 0: 2 uniform buffers + 8 read-only storage buffers (exact WebGPU baseline limit!)
@group(0) @binding(0) var<uniform> vp: ViewportUniforms;
@group(0) @binding(1) var<storage, read> instances: array<PrimitiveInstance>;
@group(0) @binding(2) var<storage, read> transforms: array<TransformEntry>;
@group(0) @binding(3) var<storage, read> slug_headers: array<SlugBandHeader>;
@group(0) @binding(4) var<storage, read> slug_bands_indices: array<u32>;
@group(0) @binding(5) var<storage, read> slug_curves: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> paints: array<PaintShadingRecord>;
@group(0) @binding(7) var<storage, read> shading_lut: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> aux_u32: array<u32>;
@group(0) @binding(9) var<uniform> aux_hdr: GpuAuxHeader;

// Group 1: Dynamic per-run clip mask, RGBA/RGBA16F image, 1-bpp bitplane, and 2D-array soft mask
@group(1) @binding(0) var clip_mask_tex: texture_2d<f32>;
@group(1) @binding(1) var img_rgba_tex: texture_2d<f32>;
@group(1) @binding(2) var img_1bpp_tex: texture_2d<u32>;
@group(1) @binding(3) var smask_atlas_tex: texture_2d_array<f32>;

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    let inst = instances[iid];
    let x0 = f32(inst.bbox_xy & 0xFFFFu) * vp.bbox_inv_scale.x;
    let y0 = f32(inst.bbox_xy >> 16u) * vp.bbox_inv_scale.y;
    let x1 = f32(inst.bbox_zw & 0xFFFFu) * vp.bbox_inv_scale.x;
    let y1 = f32(inst.bbox_zw >> 16u) * vp.bbox_inv_scale.y;

    let v0 = vec2<f32>(x0, y0) * vp.zoom_pan.xy + vp.zoom_pan.zw;
    let v1 = vec2<f32>(x1, y1) * vp.zoom_pan.xy + vp.zoom_pan.zw;

    let cx = select(v0.x, v1.x, (vid & 1u) != 0u);
    let cy = select(v0.y, v1.y, (vid & 2u) != 0u);

    let ndc_x = (cx * vp.inv_viewport_size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (cy * vp.inv_viewport_size.y) * 2.0;

    var out: VsOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.instance_idx = iid;
    return out;
}

fn premul_to_straight(p: vec4<f32>) -> vec4<f32> {
    let a = clamp(p.a, 0.0, 1.0);
    if (a > 1e-6) {
        return vec4<f32>(clamp(p.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0)), a);
    }
    return vec4<f32>(0.0);
}

fn interval_cov_1d(center: f32, lo: f32, hi: f32) -> f32 {
    return max(0.0, min(center + 0.5, hi) - max(center - 0.5, lo));
}

fn eval_sdf_rect(
    page_px: vec2<f32>,
    zoom: vec2<f32>,
    tr: TransformEntry,
    stroke_half_w_px: f32,
    is_stroked: bool,
) -> f32 {
    let lx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    let ly = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    let sx = max(tr.px_scale_x / max(zoom.x, 1e-4), 1e-6);
    let sy = max(tr.px_scale_y / max(zoom.y, 1e-4), 1e-6);
    let w_out = 1.0 / sx;
    let h_out = 1.0 / sy;
    let x_out = lx * w_out;
    let y_out = ly * h_out;

    if (!is_stroked) {
        return clamp(interval_cov_1d(x_out, 0.0, w_out) * interval_cov_1d(y_out, 0.0, h_out), 0.0, 1.0);
    }

    let z_iso = sqrt(max(zoom.x * zoom.y, 1e-6));
    let hw = max(stroke_half_w_px * z_iso, 0.0);
    let outer = interval_cov_1d(x_out, -hw, w_out + hw) * interval_cov_1d(y_out, -hw, h_out + hw);
    var inner = 0.0;
    if (w_out > 2.0 * hw && h_out > 2.0 * hw) {
        inner = interval_cov_1d(x_out, hw, w_out - hw) * interval_cov_1d(y_out, hw, h_out - hw);
    }
    return clamp(outer - inner, 0.0, 1.0);
}

fn eval_sdf_line_capsule(
    page_px: vec2<f32>,
    zoom: vec2<f32>,
    tr: TransformEntry,
    cap_style: u32,
) -> f32 {
    let z_iso = sqrt(max(zoom.x * zoom.y, 1e-6));
    let lx = (tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4) * z_iso;
    let ly = (tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5) * z_iso;
    let len_out = tr.px_scale_x * z_iso;
    let hw = max(tr.px_scale_y * z_iso, 0.0);

    if (cap_style == 0u) {
        return clamp(interval_cov_1d(lx, 0.0, len_out) * interval_cov_1d(ly, -hw, hw), 0.0, 1.0);
    } else if (cap_style == 2u) {
        return clamp(interval_cov_1d(lx, -hw, len_out + hw) * interval_cov_1d(ly, -hw, hw), 0.0, 1.0);
    } else {
        if (len_out < 0.05 && hw < 2.0) {
            if (abs(lx) > hw + 0.5 || abs(ly) > hw + 0.5) {
                return 0.0;
            }
            let r2 = hw * hw;
            var hits = 0u;
            let off = array<f32, 4>(-0.375, -0.125, 0.125, 0.375);
            for (var j = 0u; j < 4u; j = j + 1u) {
                let dy = ly + off[j];
                let dy2 = dy * dy;
                for (var i = 0u; i < 4u; i = i + 1u) {
                    let dx = lx + off[i];
                    if (dx * dx + dy2 <= r2) {
                        hits += 1u;
                    }
                }
            }
            return f32(hits) * (1.0 / 16.0);
        }
        let cx = clamp(lx, 0.0, len_out);
        let d = length(vec2<f32>(lx - cx, ly));
        var cov = clamp(hw + 0.5 - d, 0.0, 1.0);
        if (hw < 0.5) {
            cov *= clamp(2.0 * hw, 0.0, 1.0);
        }
        return cov;
    }
}

fn read_u16_index(idx: u32) -> u32 {
    let word = slug_bands_indices[aux_hdr.slug_indices_u32_offset + (idx >> 1u)];
    return select(word & 0xFFFFu, word >> 16u, (idx & 1u) != 0u);
}

fn slug_root_code(y0: f32, y1: f32, y2: f32) -> u32 {
    let s0 = select(0u, 2u, y0 > 0.0);
    let s1 = select(0u, 4u, y1 > 0.0);
    let s2 = select(0u, 8u, y2 > 0.0);
    return (0x2E74u >> (s0 | s1 | s2)) & 3u;
}

fn eval_slug_horiz_only(
    nx: f32,
    ny: f32,
    px_per_norm_x: f32,
    hdr: SlugBandHeader,
    even_odd: bool,
) -> f32 {
    let num_h = hdr.band_counts & 0xFFFFu;
    if (num_h == 0u || ny < 0.0 || ny > 1.0) {
        return 0.0;
    }
    var xcov = 0.0;
    let h_idx = u32(clamp(i32(floor(ny * f32(num_h))), 0, i32(num_h) - 1));
    let hb = slug_bands_indices[hdr.h_band_offset + h_idx];
    let h_count = hb & 0xFFFFu;
    let h_start = hdr.index_base + (hb >> 16u);

    for (var i = 0u; i < h_count; i = i + 1u) {
        let ci = hdr.curve_base + read_u16_index(h_start + i);
        let raw0 = slug_curves[ci];
        let raw1 = slug_curves[ci + 1u];
        let p0 = unpack2x16float(raw0.x);
        let p1 = unpack2x16float(raw0.y);
        let p2 = unpack2x16float(raw1.x);
        if (max(max(p0.x, p1.x), p2.x) < nx - 0.5 / px_per_norm_x) {
            break;
        }
        let y0 = p0.y - ny;
        let y1 = p1.y - ny;
        let y2 = p2.y - ny;
        let code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }
        let x0 = p0.x - nx;
        let x1 = p1.x - nx;
        let x2 = p2.x - nx;
        let is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        var rx1 = 0.0;
        var rx2 = 0.0;
        if (is_line) {
            let denom = y0 - y2;
            let s = select(0.0, y0 / denom, abs(denom) > 1e-7);
            let rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            rx1 = rx; rx2 = rx;
        } else {
            let a = y0 - 2.0 * y1 + y2;
            let b = y0 - y1;
            var t1 = 0.0; var t2 = 0.0;
            if (abs(a) < 1e-5) {
                let t = select(0.0, y0 / (2.0 * b), abs(b) > 1e-7);
                t1 = t; t2 = t;
            } else {
                let d = sqrt(max(b * b - a * y0, 0.0));
                t1 = (b - d) / a;
                t2 = (b + d) / a;
            }
            let ax = x0 - 2.0 * x1 + x2;
            let bx = 2.0 * (x1 - x0);
            rx1 = ((ax * t1 + bx) * t1 + x0) * px_per_norm_x;
            rx2 = ((ax * t2 + bx) * t2 + x0) * px_per_norm_x;
        }
        if ((code & 1u) != 0u) {
            xcov += clamp(rx1 + 0.5, 0.0, 1.0);
        }
        if (code > 1u) {
            xcov -= clamp(rx2 + 0.5, 0.0, 1.0);
        }
    }
    var cov = abs(xcov);
    if (even_odd) {
        let f = fract(cov * 0.5);
        cov = 1.0 - abs(1.0 - 2.0 * f);
    }
    return clamp(cov, 0.0, 1.0);
}

fn eval_slug_single_tap(
    nx: f32,
    ny: f32,
    px_per_norm_x: f32,
    px_per_norm_y: f32,
    hdr: SlugBandHeader,
    even_odd: bool,
) -> f32 {
    let num_h = hdr.band_counts & 0xFFFFu;
    let num_v = (hdr.band_counts >> 16u) & 0xFFFFu;
    if (num_h == 0u || num_v == 0u) {
        return 0.0;
    }

    var xcov = 0.0;
    var xwgt = 0.0;
    let h_idx = u32(clamp(i32(floor(ny * f32(num_h))), 0, i32(num_h) - 1));
    let hb = slug_bands_indices[hdr.h_band_offset + h_idx];
    let h_count = hb & 0xFFFFu;
    let h_start = hdr.index_base + (hb >> 16u);

    for (var i = 0u; i < h_count; i = i + 1u) {
        let ci = hdr.curve_base + read_u16_index(h_start + i);
        let raw0 = slug_curves[ci];
        let raw1 = slug_curves[ci + 1u];
        let p0 = unpack2x16float(raw0.x);
        let p1 = unpack2x16float(raw0.y);
        let p2 = unpack2x16float(raw1.x);

        if (max(max(p0.x, p1.x), p2.x) < nx - 0.5 / px_per_norm_x) {
            break;
        }
        let x0 = p0.x - nx; let y0 = p0.y - ny;
        let x1 = p1.x - nx; let y1 = p1.y - ny;
        let x2 = p2.x - nx; let y2 = p2.y - ny;
        let code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }
        let is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        var rx1 = 0.0; var rx2 = 0.0;
        if (is_line) {
            let denom = y0 - y2;
            let s = select(0.0, y0 / denom, abs(denom) > 1e-7);
            let rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            rx1 = rx; rx2 = rx;
        } else {
            let a = y0 - 2.0 * y1 + y2;
            let b = y0 - y1;
            var t1 = 0.0; var t2 = 0.0;
            if (abs(a) < 1e-5) {
                let t = select(0.0, y0 / (2.0 * b), abs(b) > 1e-7);
                t1 = t; t2 = t;
            } else {
                let d = sqrt(max(b * b - a * y0, 0.0));
                t1 = (b - d) / a;
                t2 = (b + d) / a;
            }
            let ax = x0 - 2.0 * x1 + x2;
            let bx = 2.0 * (x1 - x0);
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

    var ycov = 0.0;
    var ywgt = 0.0;
    let v_idx = u32(clamp(i32(floor(nx * f32(num_v))), 0, i32(num_v) - 1));
    let vb = slug_bands_indices[hdr.h_band_offset + num_h + v_idx];
    let v_count = vb & 0xFFFFu;
    let v_start = hdr.index_base + (vb >> 16u);

    for (var i = 0u; i < v_count; i = i + 1u) {
        let ci = hdr.curve_base + read_u16_index(v_start + i);
        let raw0 = slug_curves[ci];
        let raw1 = slug_curves[ci + 1u];
        let p0 = unpack2x16float(raw0.x);
        let p1 = unpack2x16float(raw0.y);
        let p2 = unpack2x16float(raw1.x);

        if (max(max(p0.y, p1.y), p2.y) < ny - 0.5 / px_per_norm_y) {
            break;
        }
        let x0 = p0.x - nx; let y0 = p0.y - ny;
        let x1 = p1.x - nx; let y1 = p1.y - ny;
        let x2 = p2.x - nx; let y2 = p2.y - ny;
        let code = slug_root_code(x0, x1, x2);
        if (code == 0u) {
            continue;
        }
        let is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        var ry1 = 0.0; var ry2 = 0.0;
        if (is_line) {
            let denom = x0 - x2;
            let s = select(0.0, x0 / denom, abs(denom) > 1e-7);
            let ry = (y0 + s * (y2 - y0)) * px_per_norm_y;
            ry1 = ry; ry2 = ry;
        } else {
            let a = x0 - 2.0 * x1 + x2;
            let b = x0 - x1;
            var t1 = 0.0; var t2 = 0.0;
            if (abs(a) < 1e-5) {
                let t = select(0.0, x0 / (2.0 * b), abs(b) > 1e-7);
                t1 = t; t2 = t;
            } else {
                let d = sqrt(max(b * b - a * x0, 0.0));
                t1 = (b - d) / a;
                t2 = (b + d) / a;
            }
            let ay = y0 - 2.0 * y1 + y2;
            let by = 2.0 * (y1 - y0);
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

    let weighted = (xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, 1.0 / 65536.0);
    var cov = max(abs(weighted), min(abs(xcov), abs(ycov)));
    if (even_odd) {
        let f = fract(cov * 0.5);
        cov = 1.0 - abs(1.0 - 2.0 * f);
    }
    return clamp(cov, 0.0, 1.0);
}

fn eval_slug_adaptive(
    page_px: vec2<f32>,
    zoom: vec2<f32>,
    tr: TransformEntry,
    hdr: SlugBandHeader,
    even_odd: bool,
) -> f32 {
    let ext_x = max(hdr.bbox_em.z - hdr.bbox_em.x, 1e-6);
    let ext_y = max(hdr.bbox_em.w - hdr.bbox_em.y, 1e-6);
    let em_x = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    let em_y = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    let nx = (em_x - hdr.bbox_em.x) / ext_x;
    let ny = (em_y - hdr.bbox_em.y) / ext_y;

    let em_px_x = max(tr.px_scale_x / max(zoom.x, 1e-4), 1e-6);
    let em_px_y = max(tr.px_scale_y / max(zoom.y, 1e-4), 1e-6);
    let px_per_norm_x = ext_x / em_px_x;
    let px_per_norm_y = ext_y / em_px_y;

    let margin_x = 1.0 / px_per_norm_x;
    let margin_y = 1.0 / px_per_norm_y;
    if (nx < -margin_x || nx > 1.0 + margin_x || ny < -margin_y || ny > 1.0 + margin_y) {
        return 0.0;
    }

    let inv_zx = 1.0 / max(zoom.x, 1e-4);
    let inv_zy = 1.0 / max(zoom.y, 1e-4);
    if (px_per_norm_x < 4.0 && px_per_norm_y < 4.0
        && abs(tr.m1) <= 1e-4 * abs(tr.m0) && abs(tr.m2) <= 1e-4 * abs(tr.m3)) {
        let dny_dy = (tr.m3 * inv_zy) / ext_y;
        var sum = 0.0;
        for (var r = 0u; r < 8u; r = r + 1u) {
            let oy = (f32(r) + 0.5) * 0.125 - 0.5;
            sum += eval_slug_horiz_only(nx, ny + oy * dny_dy, px_per_norm_x, hdr, even_odd);
        }
        return clamp(sum * 0.125, 0.0, 1.0);
    }

    let max_proj = max(px_per_norm_x, px_per_norm_y);
    if (max_proj < 12.0) {
        // Exact non-overlapping 3x3 sub-cell partition matching CPU `eval_slug_coverage_rgss`.
        let dnx_dx = (tr.m0 * inv_zx) / ext_x;
        let dny_dx = (tr.m1 * inv_zx) / ext_y;
        let dnx_dy = (tr.m2 * inv_zy) / ext_x;
        let dny_dy = (tr.m3 * inv_zy) / ext_y;
        let third = 1.0 / 3.0;
        let off = array<f32, 3>(-third, 0.0, third);
        var sum = 0.0;
        for (var ky = 0u; ky < 3u; ky = ky + 1u) {
            let oy = off[ky];
            for (var kx = 0u; kx < 3u; kx = kx + 1u) {
                let ox = off[kx];
                sum += eval_slug_single_tap(
                    nx + ox * dnx_dx + oy * dnx_dy,
                    ny + ox * dny_dx + oy * dny_dy,
                    px_per_norm_x * 3.0,
                    px_per_norm_y * 3.0,
                    hdr,
                    even_odd,
                );
            }
        }
        return clamp(sum * (1.0 / 9.0), 0.0, 1.0);
    }

    if (px_per_norm_x < 48.0 || px_per_norm_y < 48.0) {
        // Exact non-overlapping 2x2 sub-cell partition of [-0.5, +0.5]^2 matching CPU!
        let dnx_dx = (tr.m0 * inv_zx) / ext_x;
        let dny_dx = (tr.m1 * inv_zx) / ext_y;
        let dnx_dy = (tr.m2 * inv_zy) / ext_x;
        let dny_dy = (tr.m3 * inv_zy) / ext_y;
        let grid2 = array<vec2<f32>, 4>(
            vec2<f32>(-0.25, -0.25),
            vec2<f32>( 0.25, -0.25),
            vec2<f32>(-0.25,  0.25),
            vec2<f32>( 0.25,  0.25),
        );
        var sum = 0.0;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let o = grid2[k];
            sum += eval_slug_single_tap(
                nx + o.x * dnx_dx + o.y * dnx_dy,
                ny + o.x * dny_dx + o.y * dny_dy,
                px_per_norm_x * 2.0,
                px_per_norm_y * 2.0,
                hdr,
                even_odd,
            );
        }
        return clamp(sum * 0.25, 0.0, 1.0);
    }

    return eval_slug_single_tap(nx, ny, px_per_norm_x, px_per_norm_y, hdr, even_odd);
}

// =================================================================================================
// Pure-GPU Exact `f32` Y-Monotonic `i32`-Winding 2D Scanline Evaluator (`DirectPathF32`, `CLIP_F32`)
// Evaluates exact half-open `[y_min, y_max)` crossings across `K = 8` stratified sub-rows with
// continuous-X analytical integration (up to 16 crossings/sub-row) + 16-bin overflow fallback!
// =================================================================================================
fn eval_f32_path_adaptive(
    page_px: vec2<f32>,
    zoom: vec2<f32>,
    f32_hdr_idx: u32,
    even_odd: bool,
) -> f32 {
    let hw = aux_hdr.f32_headers_u32_offset + f32_hdr_idx * 8u;
    let bbox_dev = vec4<f32>(
        bitcast<f32>(aux_u32[hw + 0u]),
        bitcast<f32>(aux_u32[hw + 1u]),
        bitcast<f32>(aux_u32[hw + 2u]),
        bitcast<f32>(aux_u32[hw + 3u]),
    );
    let h_band_off = aux_u32[hw + 4u];
    let band_counts = aux_u32[hw + 5u];
    let index_base = aux_u32[hw + 6u];
    let curve_base = aux_u32[hw + 7u];
    let num_h = band_counts & 0xFFFFu;
    let num_x = (band_counts >> 16u) & 0xFFFFu;
    if (num_h == 0u || num_x == 0u) {
        return 0.0;
    }

    let inv_zx = 1.0 / max(abs(zoom.x), 1e-4);
    let inv_zy = 1.0 / max(abs(zoom.y), 1e-4);
    let px_lo = page_px.x - 0.5 * inv_zx;
    let px_hi = page_px.x + 0.5 * inv_zx;
    let py_lo = page_px.y - 0.5 * inv_zy;
    let py_hi = page_px.y + 0.5 * inv_zy;
    if (px_hi <= bbox_dev.x || px_lo >= bbox_dev.z || py_hi <= bbox_dev.y || py_lo >= bbox_dev.w) {
        return 0.0;
    }

    let inv_px_w = 1.0 / max(px_hi - px_lo, 1e-6);
    let inv_ext_x = 1.0 / max(bbox_dev.z - bbox_dev.x, 1e-6);
    let inv_ext_y = 1.0 / max(bbox_dev.w - bbox_dev.y, 1e-6);
    let tx = select(
        0u,
        u32(clamp(i32(floor((page_px.x - bbox_dev.x) * inv_ext_x * f32(num_x))), 0, i32(num_x) - 1)),
        num_x > 1u,
    );

    var cov_sum = 0.0;
    let dy_sub = inv_zy * 0.125;

    for (var sub = 0; sub < 8; sub = sub + 1) {
        let y_s = py_lo + (f32(sub) + 0.5) * dy_sub;
        if (y_s < bbox_dev.y || y_s >= bbox_dev.w) {
            continue;
        }
        let by = u32(clamp(i32(floor((y_s - bbox_dev.y) * inv_ext_y * f32(num_h))), 0, i32(num_h) - 1));
        let cell_idx = select(by, by * num_x + tx, num_x > 1u);
        let b_word = aux_hdr.f32_bands_u32_offset + (h_band_off + cell_idx) * 2u;
        let count = aux_u32[b_word];
        var idx_pos = aux_hdr.f32_indices_u32_offset + index_base + aux_u32[b_word + 1u];

        var right_wind: i32 = 0;
        if (num_x > 1u) {
            right_wind = bitcast<i32>(aux_u32[idx_pos]);
            idx_pos = idx_pos + 1u;
        }

        var xs: array<f32, 16>;
        var dirs: array<i32, 16>;
        var bins: array<i32, 16>;
        var n_cross: i32 = 0;
        var overflow = false;

        for (var k = 0u; k < count; k = k + 1u) {
            let ci = curve_base + aux_u32[idx_pos + k];
            let cw = aux_hdr.f32_curves_u32_offset + ci * 8u;
            let c0x = bitcast<f32>(aux_u32[cw + 0u]);
            let c0y = bitcast<f32>(aux_u32[cw + 1u]);
            let c1x = bitcast<f32>(aux_u32[cw + 2u]);
            let c1y = bitcast<f32>(aux_u32[cw + 3u]);
            let c2x = bitcast<f32>(aux_u32[cw + 4u]);
            let c2y = bitcast<f32>(aux_u32[cw + 5u]);
            if (max(max(c0x, c1x), c2x) < px_lo) {
                break;
            }
            let ymin = min(c0y, c2y);
            let ymax = max(c0y, c2y);
            if (y_s < ymin || y_s >= ymax) {
                continue;
            }
            let geom_up = c0y < c2y;
            let dir: i32 = bitcast<i32>(aux_u32[cw + 7u]);
            let is_line = (aux_u32[cw + 6u] & 1u) != 0u;
            var x_hit: f32;
            if (is_line) {
                let t = (y_s - c0y) / (c2y - c0y);
                x_hit = c0x + t * (c2x - c0x);
            } else {
                let a = c0y - 2.0 * c1y + c2y;
                let b = c0y - c1y;
                let c = c0y - y_s;
                let s_root = sqrt(max(b * b - a * c, 0.0));
                let denom = select(b + s_root, b - s_root, geom_up);
                let t = select(0.0, clamp(c / denom, 0.0, 1.0), abs(denom) > 1e-12);
                let mt = 1.0 - t;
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
                        for (var m = 0; m < 16; m = m + 1) { bins[m] = 0; }
                        for (var j = 0; j < 16; j = j + 1) {
                            let b_idx = clamp(i32(floor((xs[j] - px_lo) * inv_px_w * 16.0 + 0.5)), 0, 16);
                            if (b_idx == 16) { right_wind += dirs[j]; }
                            else if (b_idx > 0) { bins[b_idx - 1] += dirs[j]; }
                        }
                        let b_idx = clamp(i32(floor((x_hit - px_lo) * inv_px_w * 16.0 + 0.5)), 0, 16);
                        if (b_idx == 16) { right_wind += dir; }
                        else if (b_idx > 0) { bins[b_idx - 1] += dir; }
                    }
                } else {
                    let b_idx = clamp(i32(floor((x_hit - px_lo) * inv_px_w * 16.0 + 0.5)), 0, 16);
                    if (b_idx == 16) { right_wind += dir; }
                    else if (b_idx > 0) { bins[b_idx - 1] += dir; }
                }
            }
        }

        if (!overflow) {
            if (n_cross == 0) {
                let inside = select(right_wind != 0, (right_wind & 1) != 0, even_odd);
                if (inside) { cov_sum += 1.0; }
            } else {
                for (var i = 1; i < n_cross; i = i + 1) {
                    let vx = xs[i];
                    let vd = dirs[i];
                    var j = i - 1;
                    while (j >= 0 && xs[j] < vx) {
                        xs[j + 1] = xs[j];
                        dirs[j + 1] = dirs[j];
                        j -= 1;
                    }
                    xs[j + 1] = vx;
                    dirs[j + 1] = vd;
                }
                var prev_x = px_hi;
                var w = right_wind;
                var row_len = 0.0;
                for (var j = 0; j < n_cross; j = j + 1) {
                    let inside = select(w != 0, (w & 1) != 0, even_odd);
                    if (inside) { row_len += (prev_x - xs[j]); }
                    w += dirs[j];
                    prev_x = xs[j];
                }
                let inside_l = select(w != 0, (w & 1) != 0, even_odd);
                if (inside_l) { row_len += (prev_x - px_lo); }
                cov_sum += row_len * inv_px_w;
            }
        } else {
            var w = right_wind;
            var hits = 0.0;
            for (var m = 15; m >= 0; m = m - 1) {
                let inside = select(w != 0, (w & 1) != 0, even_odd);
                if (inside) { hits += 1.0; }
                if (m > 0) { w += bins[m - 1]; }
            }
            cov_sum += hits * (1.0 / 16.0);
        }
    }

    return clamp(cov_sum * 0.125, 0.0, 1.0);
}

// =================================================================================================
// Soft Mask Atlas Sampling (`R8Unorm` 2D Texture Array + `/BC` `default_outside`)
// =================================================================================================
fn sample_soft_mask(page_px: vec2<f32>, smask_p1: u32) -> f32 {
    if (smask_p1 == 0u || (aux_hdr.flags & 4u) == 0u) {
        return 1.0;
    }
    let sw = aux_hdr.smask_records_u32_offset + (smask_p1 - 1u) * 8u;
    let bx0 = bitcast<i32>(aux_u32[sw + 0u]);
    let by0 = bitcast<i32>(aux_u32[sw + 1u]);
    let bw  = bitcast<i32>(aux_u32[sw + 2u]);
    let bh  = bitcast<i32>(aux_u32[sw + 3u]);
    let ax0   = i32(aux_u32[sw + 4u]);
    let ay0   = i32(aux_u32[sw + 5u]);
    let layer = i32(aux_u32[sw + 6u]);
    let def_o = aux_u32[sw + 7u];

    let lx = i32(floor(page_px.x)) - bx0;
    let ly = i32(floor(page_px.y)) - by0;
    if (lx >= 0 && ly >= 0 && lx < bw && ly < bh) {
        return textureLoad(smask_atlas_tex, vec2<i32>(ax0 + lx, ay0 + ly), layer, 0).r;
    }
    return f32(def_o) * (1.0 / 255.0);
}

fn sample_shading_lut(u: f32, offset: u32, count: u32) -> vec4<f32> {
    if (count == 0u) {
        return vec4<f32>(0.0);
    }
    let f = clamp(u, 0.0, 1.0) * f32(count - 1u);
    let i0 = u32(floor(f));
    let i1 = min(i0 + 1u, count - 1u);
    let frac = f - f32(i0);
    return mix(shading_lut[offset + i0], shading_lut[offset + i1], frac);
}

fn eval_shading(page_px: vec2<f32>, tr: TransformEntry, rec: PaintShadingRecord) -> vec4<f32> {
    let sx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    let sy = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    let kind = rec.header.x;
    let offset = rec.header.y;
    let count = rec.header.z;
    let extend = rec.header.w;
    let ext0 = (extend & 1u) != 0u;
    let ext1 = (extend & 2u) != 0u;

    var u = 0.0;
    var valid = false;

    if (kind == PAINT_AXIAL) {
        let p0 = rec.params0.xy;
        let p1 = rec.params0.zw;
        let d = p1 - p0;
        let denom = dot(d, d);
        if (denom > 1e-9) {
            u = dot(vec2<f32>(sx, sy) - p0, d) / denom;
            valid = true;
        }
    } else if (kind == PAINT_RADIAL) {
        let c0 = rec.params0.xy;
        let r0 = rec.params0.z;
        let c1 = vec2<f32>(rec.params0.w, rec.params1.x);
        let r1 = rec.params1.y;
        let dc = c1 - c0;
        let dr = r1 - r0;
        let dp = vec2<f32>(sx, sy) - c0;
        let a = dot(dc, dc) - dr * dr;
        let b = -2.0 * (dot(dp, dc) + r0 * dr);
        let c = dot(dp, dp) - r0 * r0;
        if (abs(a) < 1e-7) {
            if (abs(b) > 1e-7) {
                let s = -c / b;
                if (r0 + s * dr >= 0.0) {
                    u = s; valid = true;
                }
            }
        } else {
            let disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                let sq = sqrt(disc);
                let s1 = (-b + sq) / (2.0 * a);
                let s0 = (-b - sq) / (2.0 * a);
                let hi = max(s0, s1);
                let lo = min(s0, s1);
                if (r0 + hi * dr >= 0.0 && (hi >= 0.0 || ext0) && (hi <= 1.0 || ext1)) {
                    u = hi; valid = true;
                } else if (r0 + lo * dr >= 0.0 && (lo >= 0.0 || ext0) && (lo <= 1.0 || ext1)) {
                    u = lo; valid = true;
                }
            }
        }
    }

    if (!valid || (u < 0.0 && !ext0) || (u > 1.0 && !ext1)) {
        return rec.params2;
    }
    return sample_shading_lut(u, offset, count);
}

fn unpack_premul_rgba8(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu) / 255.0,
        f32((packed >> 8u) & 0xFFu) / 255.0,
        f32((packed >> 16u) & 0xFFu) / 255.0,
        f32((packed >> 24u) & 0xFFu) / 255.0,
    );
}

fn eval_shape_paint(page_px: vec2<f32>, tr: TransformEntry, inst: PrimitiveInstance, flags: u32) -> vec4<f32> {
    if ((flags & FLAG_PAINT_INDIRECT) == 0u) {
        return unpack_premul_rgba8(inst.paint_or_color);
    }
    let rec = paints[inst.paint_or_color];
    if (rec.header.x == PAINT_AXIAL || rec.header.x == PAINT_RADIAL) {
        return eval_shading(page_px, tr, rec);
    }
    return rec.params0;
}

fn sample_clip_mask(frag_xy: vec2<f32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(clip_mask_tex, 0));
    if (dims.x <= 1 && dims.y <= 1) {
        return textureLoad(clip_mask_tex, vec2<i32>(0, 0), 0).r;
    }
    let p = clamp(vec2<i32>(floor(frag_xy)), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return textureLoad(clip_mask_tex, p, 0).r;
}

fn eval_image_quad_split(
    page_px: vec2<f32>,
    tr: TransformEntry,
    inst: PrimitiveInstance,
    flags: u32,
    opacity: f32,
    sm: f32,
) -> ElemEval {
    var res = ElemEval(vec3<f32>(0.0), 0.0, 0.0);
    let lx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
    let ly = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
    let u = lx;
    let v = 1.0 - ly;
    let is_mask = (flags & FLAG_STROKED_OR_MASK) != 0u;

    let inv_zx = 1.0 / max(vp.zoom_pan.x, 1e-4);
    let inv_zy = 1.0 / max(vp.zoom_pan.y, 1e-4);
    let du_px = length(vec2<f32>(tr.m0 * inv_zx, tr.m2 * inv_zy));
    let dv_px = length(vec2<f32>(tr.m1 * inv_zx, tr.m3 * inv_zy));
    let rec = paints[inst.paint_or_color];

    let inside_uv = u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0;
    if (!is_mask && !inside_uv) {
        return res;
    }

    if ((flags & FLAG_ONE_BPP_BITPLANE) != 0u) {
        let iw = max(i32(rec.params1.x), 1);
        let ih = max(i32(rec.params1.y), 1);
        let fw = f32(iw);
        let fh = f32(ih);
        let fp_x = du_px * fw;
        let fp_y = dv_px * fh;
        let downsampled = (fp_x > 1.05 || fp_y > 1.05);
        var edge = 1.0;
        if (is_mask) {
            if (downsampled) {
                let ex0 = max(u * fw - 0.5 * fp_x, 0.0);
                let ex1 = min(u * fw + 0.5 * fp_x, fw);
                let ey0 = max(v * fh - 0.5 * fp_y, 0.0);
                let ey1 = min(v * fh + 0.5 * fp_y, fh);
                if (ex1 <= ex0 || ey1 <= ey0) { return res; }
                edge = clamp(((ex1 - ex0) * (ey1 - ey0)) / max(fp_x * fp_y, 1e-6), 0.0, 1.0);
            } else if (!inside_uv) {
                return res;
            }
        }
        let uc = clamp(u, 0.0, 1.0);
        let vc = clamp(v, 0.0, 1.0);
        let x0_f = max(uc * fw - 0.5 * fp_x, 0.0);
        let x1_f = min(uc * fw + 0.5 * fp_x, fw);
        let y0_f = max(vc * fh - 0.5 * fp_y, 0.0);
        let y1_f = min(vc * fh + 0.5 * fp_y, fh);
        let black_is_1 = rec.params1.z > 0.5;
        var ink_f = 0.0;
        if (downsampled && x1_f > x0_f && y1_f > y0_f) {
            let ix0 = clamp(i32(floor(x0_f + 1e-4)), 0, iw - 1);
            let ix1 = clamp(i32(ceil(x1_f - 1e-4)), ix0 + 1, iw);
            let iy0 = clamp(i32(floor(y0_f + 1e-4)), 0, ih - 1);
            let iy1 = clamp(i32(ceil(y1_f - 1e-4)), iy0 + 1, ih);
            let n_cols = ix1 - ix0;
            let n_rows = iy1 - iy0;
            let step_y = select(1, max(n_rows / 32, 1), n_rows > 64);
            let b0 = ix0 >> 3u;
            let b1 = (ix1 - 1) >> 3u;
            let first_mask = 0xFFu >> u32(ix0 & 7);
            let last_mask = (0xFFu << (7u - u32((ix1 - 1) & 7))) & 0xFFu;
            var ones = 0u;
            var total = 0u;
            for (var sy = iy0; sy < iy1; sy = sy + step_y) {
                if (b0 == b1) {
                    let bv = textureLoad(img_1bpp_tex, vec2<i32>(b0, sy), 0).r;
                    ones += countOneBits(bv & first_mask & last_mask);
                } else {
                    ones += countOneBits(textureLoad(img_1bpp_tex, vec2<i32>(b0, sy), 0).r & first_mask);
                    let b_step = select(1, max((b1 - b0) / 16, 1), (b1 - b0) > 32);
                    for (var b = b0 + 1; b < b1; b = b + b_step) {
                        ones += countOneBits(textureLoad(img_1bpp_tex, vec2<i32>(b, sy), 0).r) * u32(b_step);
                    }
                    ones += countOneBits(textureLoad(img_1bpp_tex, vec2<i32>(b1, sy), 0).r & last_mask);
                }
                total += u32(n_cols);
            }
            let frac_ones = select(0.0, clamp(f32(ones) / f32(total), 0.0, 1.0), total > 0u);
            ink_f = select(1.0 - frac_ones, frac_ones, black_is_1);
        } else {
            let sx = min(i32(floor(uc * fw)), iw - 1);
            let sy = min(i32(floor(vc * fh)), ih - 1);
            let bv = textureLoad(img_1bpp_tex, vec2<i32>(sx >> 3u, sy), 0).r;
            let bit = (bv >> (7u - u32(sx & 7))) & 1u;
            let is_ink = select(bit == 0u, bit == 1u, black_is_1);
            ink_f = select(0.0, 1.0, is_ink);
        }
        if (is_mask) {
            let st = premul_to_straight(rec.params2);
            res.cs = st.rgb;
            res.f = ink_f * edge;
            res.q = st.a * sm;
        } else {
            let luma = 1.0 - ink_f;
            res.cs = vec3<f32>(luma);
            res.f = 1.0;
            res.q = opacity * sm;
        }
        return res;
    }

    let dims = vec2<i32>(textureDimensions(img_rgba_tex, 0));
    let iw = max(dims.x, 1);
    let ih = max(dims.y, 1);
    let fw = f32(iw);
    let fh = f32(ih);
    let fp_x = du_px * fw;
    let fp_y = dv_px * fh;
    let is_straight_16 = (rec.header.z & IMAGE_FLAG_STRAIGHT_16) != 0u;
    let mode_flag = rec.header.w;
    let downsampled = (mode_flag != 3u) && (fp_x > 1.05 || fp_y > 1.05);
    var edge = 1.0;
    if (is_mask) {
        if (fp_x > 1.05 || fp_y > 1.05) {
            let ex0 = max(u * fw - 0.5 * fp_x, 0.0);
            let ex1 = min(u * fw + 0.5 * fp_x, fw);
            let ey0 = max(v * fh - 0.5 * fp_y, 0.0);
            let ey1 = min(v * fh + 0.5 * fp_y, fh);
            if (ex1 <= ex0 || ey1 <= ey0) { return res; }
            edge = clamp(((ex1 - ex0) * (ey1 - ey0)) / max(fp_x * fp_y, 1e-6), 0.0, 1.0);
        } else if (!inside_uv) {
            return res;
        }
    }
    let uc = clamp(u, 0.0, 1.0);
    let vc = clamp(v, 0.0, 1.0);
    // Match image_box_span on CPU. Keep fractional mask coverage independent.
    let fit_edges = !is_mask && ((tr.m1 == 0.0 && tr.m2 == 0.0) || (tr.m0 == 0.0 && tr.m3 == 0.0));
    let fx0 = select(max(uc * fw - 0.5 * fp_x, 0.0), 0.0, fit_edges && fp_x > 1.0 && uc * fw < fp_x);
    let fx1 = select(min(uc * fw + 0.5 * fp_x, fw), fw, fit_edges && fp_x > 1.0 && uc * fw + fp_x > fw);
    let fy0 = select(max(vc * fh - 0.5 * fp_y, 0.0), 0.0, fit_edges && fp_y > 1.0 && vc * fh < fp_y);
    let fy1 = select(min(vc * fh + 0.5 * fp_y, fh), fh, fit_edges && fp_y > 1.0 && vc * fh + fp_y > fh);

    var st = vec4<f32>(0.0);

    if (!downsampled || fx1 <= fx0 || fy1 <= fy0) {
        let sx = min(i32(floor(uc * fw)), iw - 1);
        let sy = min(i32(floor(vc * fh)), ih - 1);
        let p = textureLoad(img_rgba_tex, vec2<i32>(sx, sy), 0);
        if (is_straight_16) {
            st = clamp(p, vec4<f32>(0.0), vec4<f32>(1.0));
        } else {
            st = premul_to_straight(p);
        }
    } else {
        let ix0 = min(i32(floor(fx0)), iw - 1);
        let ix1 = clamp(i32(ceil(fx1)), ix0 + 1, iw);
        let iy0 = min(i32(floor(fy0)), ih - 1);
        let iy1 = clamp(i32(ceil(fy1)), iy0 + 1, ih);
        let step_x = max((ix1 - ix0) / 12, 1);
        let step_y = max((iy1 - iy0) / 12, 1);
        var acc = vec4<f32>(0.0);
        var wsum = 0.0;
        for (var sy = iy0; sy < iy1; sy = sy + step_y) {
            let wy = select(1.0, min(f32(sy + 1), fy1) - max(f32(sy), fy0), step_y == 1);
            for (var sx = ix0; sx < ix1; sx = sx + step_x) {
                let wx = select(1.0, min(f32(sx + 1), fx1) - max(f32(sx), fx0), step_x == 1);
                let w = wx * wy;
                var p = textureLoad(img_rgba_tex, vec2<i32>(sx, sy), 0);
                if (is_straight_16) {
                    p = vec4<f32>(p.rgb * p.a, p.a);
                }
                acc += p * w;
                wsum += w;
            }
        }
        let avg = select(vec4<f32>(0.0), acc / wsum, wsum > 1e-6);
        st = premul_to_straight(avg);
    }

    if (mode_flag == 2u) {
        st = vec4<f32>(rec.params2.rgb, st.a);
    }
    res.cs = st.rgb;
    res.f = edge;
    res.q = st.a * opacity * sm;
    return res;
}

fn eval_tiling_pattern_split(
    frag_xy: vec2<f32>,
    page_px: vec2<f32>,
    inst: PrimitiveInstance,
    opacity: f32,
    sm: f32,
) -> ElemEval {
    var res = ElemEval(vec3<f32>(0.0), 0.0, 0.0);
    let tw_base = aux_hdr.tiling_records_u32_offset + inst.payload_a * 16u;
    let a  = bitcast<f32>(aux_u32[tw_base + 0u]);
    let b  = bitcast<f32>(aux_u32[tw_base + 1u]);
    let c  = bitcast<f32>(aux_u32[tw_base + 2u]);
    let d  = bitcast<f32>(aux_u32[tw_base + 3u]);
    let tx = bitcast<f32>(aux_u32[tw_base + 4u]);
    let ty = bitcast<f32>(aux_u32[tw_base + 5u]);
    let cell_px_x = bitcast<f32>(aux_u32[tw_base + 6u]);
    let cell_px_y = bitcast<f32>(aux_u32[tw_base + 7u]);
    let avg_rgba = vec4<f32>(
        bitcast<f32>(aux_u32[tw_base + 8u]),
        bitcast<f32>(aux_u32[tw_base + 9u]),
        bitcast<f32>(aux_u32[tw_base + 10u]),
        bitcast<f32>(aux_u32[tw_base + 11u]),
    );
    let mask_kind  = aux_u32[tw_base + 13u];
    let mask_idx   = aux_u32[tw_base + 14u];
    let mask_flags = aux_u32[tw_base + 15u];
    let even_odd   = (mask_flags & 1u) != 0u;

    var shape_cov = 0.0;
    if (mask_kind == TILING_MASK_RECT) {
        let x0 = f32(inst.bbox_xy & 0xFFFFu) * vp.bbox_inv_scale.x;
        let y0 = f32(inst.bbox_xy >> 16u) * vp.bbox_inv_scale.y;
        let x1 = f32(inst.bbox_zw & 0xFFFFu) * vp.bbox_inv_scale.x;
        let y1 = f32(inst.bbox_zw >> 16u) * vp.bbox_inv_scale.y;
        let v0 = vec2<f32>(x0, y0) * vp.zoom_pan.xy + vp.zoom_pan.zw;
        let v1 = vec2<f32>(x1, y1) * vp.zoom_pan.xy + vp.zoom_pan.zw;
        shape_cov = interval_cov_1d(frag_xy.x, v0.x, v1.x) * interval_cov_1d(frag_xy.y, v0.y, v1.y);
    } else if (mask_kind == TILING_MASK_SLUG) {
        let tr = transforms[inst.inv_ctm_idx];
        let hdr = slug_headers[mask_idx];
        shape_cov = eval_slug_adaptive(page_px, vp.zoom_pan.xy, tr, hdr, even_odd);
    } else {
        shape_cov = eval_f32_path_adaptive(page_px, vp.zoom_pan.xy, mask_idx, even_odd);
    }
    if (shape_cov <= 0.0) {
        return res;
    }

    let zx = max(vp.zoom_pan.x, 1e-4);
    let zy = max(vp.zoom_pan.y, 1e-4);
    let dims = vec2<i32>(textureDimensions(img_rgba_tex, 0));
    let tex_w = max(dims.x, 1);
    let tex_h = max(dims.y, 1);
    var sample_premul = avg_rgba;

    if (!(cell_px_x * zx < 0.5 && cell_px_y * zy < 0.5)) {
        let tpp_x = f32(tex_w) / max(cell_px_x * zx, 0.5);
        let tpp_y = f32(tex_h) / max(cell_px_y * zy, 0.5);
        let is_rot = abs(b) > 1e-6 || abs(c) > 1e-6;
        var n = 1;
        if (tpp_x >= 14.0 || tpp_y >= 14.0) {
            n = 16;
        } else if (tpp_x >= 10.0 || tpp_y >= 10.0) {
            n = 12;
        } else if (tpp_x >= 6.0 || tpp_y >= 6.0) {
            n = 8;
        } else if (tpp_x >= 1.5 || tpp_y >= 1.5 || is_rot) {
            n = 4;
        }
        var acc = vec4<f32>(0.0);
        let inv_n = 1.0 / f32(n);
        let inv_zx = 1.0 / zx;
        let inv_zy = 1.0 / zy;
        for (var j = 0; j < n; j = j + 1) {
            let oy = ((f32(j) + 0.5) * inv_n - 0.5) * inv_zy;
            let py = page_px.y + oy;
            let bx = c * py + tx;
            let by = d * py + ty;
            for (var i = 0; i < n; i = i + 1) {
                let ox = ((f32(i) + 0.5) * inv_n - 0.5) * inv_zx;
                let px = page_px.x + ox;
                let u = fract(a * px + bx);
                let v = fract(b * px + by);
                let wx = min(i32(floor(u * f32(tex_w))), tex_w - 1);
                let wy = min(i32(floor((1.0 - v) * f32(tex_h))), tex_h - 1);
                acc += textureLoad(img_rgba_tex, vec2<i32>(wx, wy), 0);
            }
        }
        sample_premul = acc * (inv_n * inv_n);
    }

    let st = premul_to_straight(sample_premul);
    res.cs = st.rgb;
    res.f = shape_cov;
    res.q = st.a * opacity * sm;
    return res;
}

fn eval_primitive_split(frag_xy: vec2<f32>, inst: PrimitiveInstance) -> ElemEval {
    var res = ElemEval(vec3<f32>(0.0), 0.0, 0.0);
    let kind = inst.kind_blend_meta & 0xFFu;
    let flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    let aux01 = unpack2x16float(inst.aux_01);
    let aux23 = unpack2x16float(inst.aux_23);
    let stroke_half_w = aux01.x;
    let opacity = clamp(aux01.y, 0.0, 1.0);
    let shape_scale = select(1.0, aux23.x, aux23.x > 0.0);
    let smask_p1 = inst.aux_23 >> 16u;

    let page_px = (frag_xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, vec2<f32>(1e-4, 1e-4));
    let sm = sample_soft_mask(page_px, smask_p1);

    if (kind == PRIM_SDF_RECT) {
        let tr = transforms[inst.inv_ctm_idx];
        let cov = eval_sdf_rect(page_px, vp.zoom_pan.xy, tr, stroke_half_w, (flags & FLAG_STROKED_OR_MASK) != 0u);
        if (cov <= 0.0) { return res; }
        let st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov; res.q = st.a * sm;
    } else if (kind == PRIM_SDF_LINE_CAPSULE) {
        let tr = transforms[inst.inv_ctm_idx];
        let cov = eval_sdf_line_capsule(page_px, vp.zoom_pan.xy, tr, inst.payload_a);
        if (cov <= 0.0) { return res; }
        let st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov; res.q = st.a * sm;
    } else if (kind == PRIM_SLUG_SHAPE) {
        let tr = transforms[inst.inv_ctm_idx];
        let hdr = slug_headers[inst.payload_a];
        let cov = eval_slug_adaptive(page_px, vp.zoom_pan.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0) { return res; }
        let st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov * shape_scale; res.q = st.a * sm;
    } else if (kind == PRIM_DIRECT_PATH_F32) {
        let cov = eval_f32_path_adaptive(page_px, vp.zoom_pan.xy, inst.payload_a, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0) { return res; }
        let tr = transforms[inst.inv_ctm_idx];
        let st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        res.cs = st.rgb; res.f = cov * shape_scale; res.q = st.a * sm;
    } else if (kind == PRIM_IMAGE_QUAD) {
        let tr = transforms[inst.inv_ctm_idx];
        res = eval_image_quad_split(page_px, tr, inst, flags, opacity, sm);
    } else if (kind == PRIM_SHADING_QUAD) {
        let x0 = f32(inst.bbox_xy & 0xFFFFu) * vp.bbox_inv_scale.x;
        let y0 = f32(inst.bbox_xy >> 16u) * vp.bbox_inv_scale.y;
        let x1 = f32(inst.bbox_zw & 0xFFFFu) * vp.bbox_inv_scale.x;
        let y1 = f32(inst.bbox_zw >> 16u) * vp.bbox_inv_scale.y;
        let v0 = vec2<f32>(x0, y0) * vp.zoom_pan.xy + vp.zoom_pan.zw;
        let v1 = vec2<f32>(x1, y1) * vp.zoom_pan.xy + vp.zoom_pan.zw;
        let sc_cov = interval_cov_1d(frag_xy.x, v0.x, v1.x) * interval_cov_1d(frag_xy.y, v0.y, v1.y);
        if (sc_cov <= 0.0) { return res; }
        let tr = transforms[inst.inv_ctm_idx];
        let sh = eval_shading(page_px, tr, paints[inst.paint_or_color]);
        let st = premul_to_straight(sh);
        res.cs = st.rgb; res.f = sc_cov; res.q = st.a * opacity * sm;
    } else if (kind == PRIM_TILING_PATTERN) {
        res = eval_tiling_pattern_split(frag_xy, page_px, inst, opacity, sm);
    }
    return res;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let clip_cov = sample_clip_mask(in.pos.xy);
    if (clip_cov <= 0.0) {
        discard;
    }
    let inst = instances[in.instance_idx];
    let ev = eval_primitive_split(in.pos.xy, inst);
    let alpha = ev.f * clip_cov * ev.q;
    if (alpha <= 0.0) {
        discard;
    }
    return vec4<f32>(ev.cs * alpha, alpha);
}

/// 2-MRT Coalesced Normal Group Fragment Shader (`RT0=col SrcOver`, `RT1=fg_ag One/OneMinusSrc`).
@fragment
fn fs_group_mrt(in: VsOut) -> MrtOut {
    let clip_cov = sample_clip_mask(in.pos.xy);
    if (clip_cov <= 0.0) {
        discard;
    }
    let inst = instances[in.instance_idx];
    let ev = eval_primitive_split(in.pos.xy, inst);
    let f_eff = ev.f * clip_cov;
    let alpha = f_eff * ev.q;
    if (alpha <= 0.0) {
        discard;
    }
    var o: MrtOut;
    o.rt0 = vec4<f32>(ev.cs * alpha, alpha);
    o.rt1 = vec4<f32>(f_eff, alpha, 0.0, 1.0);
    return o;
}

/// 2-MRT Split Element Fragment Shader (`RT0=(cs*q, q)`, `RT1=(f_eff, 0, 0, 1)`) for knockout & complex blends.
@fragment
fn fs_elem_split(in: VsOut) -> MrtOut {
    let clip_cov = sample_clip_mask(in.pos.xy);
    if (clip_cov <= 0.0) {
        discard;
    }
    let inst = instances[in.instance_idx];
    let ev = eval_primitive_split(in.pos.xy, inst);
    let f_eff = ev.f * clip_cov;
    if (f_eff <= 0.0) {
        discard;
    }
    var o: MrtOut;
    o.rt0 = vec4<f32>(ev.cs * ev.q, ev.q);
    o.rt1 = vec4<f32>(f_eff, 0.0, 0.0, 1.0);
    return o;
}

/// Analytical `SlugShape` / `CLIP_F32` clip mask fragment entry writing `parent_clip * cov` to `R8Unorm`.
@fragment
fn fs_clip_mask(in: VsOut) -> @location(0) vec4<f32> {
    let inst = instances[in.instance_idx];
    let flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    let parent_clip = sample_clip_mask(in.pos.xy);
    if (parent_clip <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, vec2<f32>(1e-4, 1e-4));
    var cov = 0.0;
    if ((flags & FLAG_CLIP_F32) != 0u) {
        cov = eval_f32_path_adaptive(page_px, vp.zoom_pan.xy, inst.payload_a, (flags & FLAG_EVEN_ODD) != 0u);
    } else {
        let tr = transforms[inst.inv_ctm_idx];
        let hdr = slug_headers[inst.payload_a];
        cov = eval_slug_adaptive(page_px, vp.zoom_pan.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
    }
    return vec4<f32>(clamp(parent_clip * cov, 0.0, 1.0), 0.0, 0.0, 1.0);
}
"#;

/// Generate the exact `f32` scissored `@workgroup_size(16, 16, 1)` WGSL compute resolve shader
/// supporting full ISO 32000-1 §11.4.4 / §11.4.5 / §11.4.6 compositing:
/// - `cs_resolve_root`: writes `rgba8unorm` (for `op_mode` 0 = elem->root, 2 = group_pop->root)
/// - `cs_resolve_group`: writes 2x `rgba16float` (`dst_col_out` + `dst_fg_out` for `op_mode` 1, 3)
pub fn generate_scissored_resolve_wgsl(_shader_f16: bool) -> String {
    r#"
struct ResolveUniforms {
    bbox_px: vec4<u32>,    // [x0, y0, x1, y1]
    op_mode: u32,          // 0=elem->root, 1=elem->grp, 2=pop->root, 3=pop->grp, 4=pg->bg
    blend_mode: u32,       // PdfBlendMode (0..=15)
    flags: u32,            // bit0=isolated, bit1=dst_knockout, bit2=has_clip, bit3=has_smask
    smask_p1: u32,         // 1-based SoftMaskRecord index
    opacity: f32,
    zoom_x: f32,
    zoom_y: f32,
    pan_x: f32,
    pan_y: f32,
    bg_rgba8: u32,
    _pad1: u32,
    _pad2: u32,
};

struct GpuAuxHeader {
    slug_indices_u32_offset: u32,
    f32_headers_u32_offset: u32,
    f32_bands_u32_offset: u32,
    f32_indices_u32_offset: u32,
    f32_curves_u32_offset: u32,
    tiling_records_u32_offset: u32,
    smask_records_u32_offset: u32,
    flags: u32,
    smask_atlas_info: vec4<u32>,
    _pad: vec4<u32>,
};

struct ResolvedState {
    col: vec4<f32>,
    fg_ag: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: ResolveUniforms;
@group(0) @binding(1) var<uniform> aux_hdr: GpuAuxHeader;
@group(0) @binding(2) var<storage, read> aux_u32: array<u32>;
@group(0) @binding(3) var dst_col_in: texture_2d<f32>;
@group(0) @binding(4) var dst_fg_in: texture_2d<f32>;
@group(0) @binding(5) var dst_init_in: texture_2d<f32>;
@group(0) @binding(6) var src_col_in: texture_2d<f32>;
@group(0) @binding(7) var src_fg_in: texture_2d<f32>;
@group(0) @binding(8) var src_init_in: texture_2d<f32>;
@group(0) @binding(9) var clip_tex: texture_2d<f32>;
@group(0) @binding(10) var smask_atlas_tex: texture_2d_array<f32>;

@group(1) @binding(0) var root_out_tex: texture_storage_2d<rgba8unorm, write>;

fn premul_to_straight(p: vec4<f32>) -> vec4<f32> {
    let a = clamp(p.a, 0.0, 1.0);
    if (a > 1e-6) {
        return vec4<f32>(clamp(p.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0)), a);
    }
    return vec4<f32>(0.0);
}

fn pdf_lum(c: vec3<f32>) -> f32 {
    return 0.30 * c.r + 0.59 * c.g + 0.11 * c.b;
}

fn pdf_clip_color(c_in: vec3<f32>) -> vec3<f32> {
    var c = c_in;
    let l = pdf_lum(c);
    let n = min(c.r, min(c.g, c.b));
    let x = max(c.r, max(c.g, c.b));
    if (n < 0.0) {
        c = vec3<f32>(l) + ((c - vec3<f32>(l)) * l) / max(l - n, 1e-5);
    }
    if (x > 1.0) {
        c = vec3<f32>(l) + ((c - vec3<f32>(l)) * (1.0 - l)) / max(x - l, 1e-5);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn pdf_set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    return pdf_clip_color(c + vec3<f32>(l - pdf_lum(c)));
}

fn pdf_sat(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

fn pdf_set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let mn = min(c.r, min(c.g, c.b));
    let mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {
        return vec3<f32>(0.0);
    }
    return clamp((c - vec3<f32>(mn)) * (s / (mx - mn)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn pdf_blend_chan(cb: f32, cs: f32, mode: u32) -> f32 {
    switch mode {
        case 1u: { return cb * cs; }
        case 2u: { return cb + cs - cb * cs; }
        case 3u: {
            if (cb <= 0.5) { return 2.0 * cb * cs; }
            return 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs);
        }
        case 4u: { return min(cb, cs); }
        case 5u: { return max(cb, cs); }
        case 6u: {
            if (cb <= 0.0) { return 0.0; }
            if (cs >= 1.0) { return 1.0; }
            return min(1.0, cb / max(1.0 - cs, 1e-5));
        }
        case 7u: {
            if (cb >= 1.0) { return 1.0; }
            if (cs <= 0.0) { return 0.0; }
            return 1.0 - min(1.0, (1.0 - cb) / max(cs, 1e-5));
        }
        case 8u: {
            if (cs <= 0.5) { return 2.0 * cb * cs; }
            return 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs);
        }
        case 9u: {
            if (cs <= 0.5) {
                return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
            }
            var d: f32;
            if (cb <= 0.25) {
                d = ((16.0 * cb - 12.0) * cb + 4.0) * cb;
            } else {
                d = sqrt(max(cb, 0.0));
            }
            return cb + (2.0 * cs - 1.0) * (d - cb);
        }
        case 10u: { return abs(cb - cs); }
        case 11u: { return cb + cs - 2.0 * cb * cs; }
        default: { return cs; }
    }
}

fn pdf_blend_rgb(cb: vec3<f32>, cs: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode <= 11u) {
        return vec3<f32>(
            pdf_blend_chan(cb.r, cs.r, mode),
            pdf_blend_chan(cb.g, cs.g, mode),
            pdf_blend_chan(cb.b, cs.b, mode),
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

fn pdf_composite_premul(dst: vec4<f32>, src: vec4<f32>, mode: u32) -> vec4<f32> {
    if (src.a <= 0.0) {
        return dst;
    }
    if (mode == 0u || dst.a <= 0.0) {
        return clamp(src + dst * (1.0 - src.a), vec4<f32>(0.0), vec4<f32>(1.0));
    }
    let cb = dst.rgb / max(dst.a, 1e-6);
    let cs = src.rgb / max(src.a, 1e-6);
    let b = pdf_blend_rgb(cb, cs, mode);
    let out_rgb = (1.0 - dst.a) * src.rgb + (1.0 - src.a) * dst.rgb + (dst.a * src.a) * b;
    let out_a = src.a + dst.a * (1.0 - src.a);
    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a, 0.0, 1.0));
}

fn sample_smask_cs(page_px: vec2<f32>, smask_p1: u32) -> f32 {
    if (smask_p1 == 0u || (aux_hdr.flags & 4u) == 0u) {
        return 1.0;
    }
    let sw = aux_hdr.smask_records_u32_offset + (smask_p1 - 1u) * 8u;
    let bx0 = bitcast<i32>(aux_u32[sw + 0u]);
    let by0 = bitcast<i32>(aux_u32[sw + 1u]);
    let bw  = bitcast<i32>(aux_u32[sw + 2u]);
    let bh  = bitcast<i32>(aux_u32[sw + 3u]);
    let ax0   = i32(aux_u32[sw + 4u]);
    let ay0   = i32(aux_u32[sw + 5u]);
    let layer = i32(aux_u32[sw + 6u]);
    let def_o = aux_u32[sw + 7u];

    let lx = i32(floor(page_px.x)) - bx0;
    let ly = i32(floor(page_px.y)) - by0;
    if (lx >= 0 && ly >= 0 && lx < bw && ly < bh) {
        return textureLoad(smask_atlas_tex, vec2<i32>(ax0 + lx, ay0 + ly), layer, 0).r;
    }
    return f32(def_o) * (1.0 / 255.0);
}

fn resolve_pixel(coord: vec2<i32>, px: u32, py: u32) -> ResolvedState {
    let dst_col = textureLoad(dst_col_in, coord, 0);
    let dst_fg = select(vec2<f32>(0.0), textureLoad(dst_fg_in, coord, 0).rg, params.op_mode == 1u || params.op_mode == 3u);

    var cs = vec3<f32>(0.0);
    var shape_f = 0.0;
    var opacity_q = 0.0;

    if (params.op_mode == 0u || params.op_mode == 1u) {
        let sc = textureLoad(src_col_in, coord, 0);
        shape_f = textureLoad(src_fg_in, coord, 0).r;
        let st = premul_to_straight(sc);
        cs = st.rgb;
        opacity_q = st.a;
    } else {
        let fg_ag = textureLoad(src_fg_in, coord, 0).rg;
        let fg = fg_ag.x;
        let ag = fg_ag.y;
        var clip_f = 1.0;
        if ((params.flags & 4u) != 0u) {
            let cdims = vec2<i32>(textureDimensions(clip_tex, 0));
            if (cdims.x <= 1 && cdims.y <= 1) {
                clip_f = textureLoad(clip_tex, vec2<i32>(0, 0), 0).r;
            } else {
                clip_f = textureLoad(clip_tex, coord, 0).r;
            }
        }
        if (fg > 1e-6 || ag > 1e-6) {
            let child_p = textureLoad(src_col_in, coord, 0);
            let isolated = (params.flags & 1u) != 0u;
            if (isolated) {
                cs = premul_to_straight(child_p).rgb;
            } else if (ag > 1e-6) {
                let init_p = textureLoad(src_init_in, coord, 0);
                let pg = child_p.rgb - (1.0 - ag) * init_p.rgb;
                cs = clamp(pg / ag, vec3<f32>(0.0), vec3<f32>(1.0));
            }
            let page_px = (vec2<f32>(f32(px) + 0.5, f32(py) + 0.5) - vec2<f32>(params.pan_x, params.pan_y))
                        / max(vec2<f32>(params.zoom_x, params.zoom_y), vec2<f32>(1e-4, 1e-4));
            let sm = select(1.0, sample_smask_cs(page_px, params.smask_p1), (params.flags & 8u) != 0u);
            shape_f = fg * clip_f;
            opacity_q = select(0.0, clamp(ag / fg, 0.0, 1.0) * params.opacity * sm, fg > 1e-6);
        }
    }

    var out_col = dst_col;
    var out_fg = dst_fg;

    if (shape_f > 0.0) {
        let dst_knockout = (params.flags & 2u) != 0u;
        if (!dst_knockout) {
            let alpha = shape_f * opacity_q;
            if (alpha > 0.0) {
                out_col = pdf_composite_premul(dst_col, vec4<f32>(cs * alpha, alpha), params.blend_mode);
                out_fg.x = dst_fg.x + shape_f - dst_fg.x * shape_f;
                out_fg.y = dst_fg.y + alpha - dst_fg.y * alpha;
            }
        } else {
            let init_p = textureLoad(dst_init_in, coord, 0);
            let st0 = premul_to_straight(init_p);
            let c0 = st0.rgb;
            let a0 = st0.a;
            let b = select(pdf_blend_rgb(c0, cs, params.blend_mode), cs, params.blend_mode == 0u || a0 <= 0.0);
            let ak = a0 + opacity_q - a0 * opacity_q;
            let pk = (1.0 - opacity_q) * init_p.rgb
                   + (1.0 - a0) * opacity_q * cs
                   + (a0 * opacity_q) * b;
            let keep = 1.0 - shape_f;
            let p_new = keep * dst_col.rgb + shape_f * pk;
            let a_new = clamp(keep * dst_col.a + shape_f * ak, 0.0, 1.0);
            out_col = vec4<f32>(clamp(p_new, vec3<f32>(0.0), vec3<f32>(1.0)), a_new);
            out_fg.x = keep * dst_fg.x + shape_f;
            out_fg.y = clamp(keep * dst_fg.y + shape_f * opacity_q, 0.0, 1.0);
        }
    }

    return ResolvedState(out_col, out_fg);
}

@compute @workgroup_size(16, 16, 1)
fn cs_resolve_root(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = params.bbox_px.x + gid.x;
    let py = params.bbox_px.y + gid.y;
    if (px >= params.bbox_px.z || py >= params.bbox_px.w) {
        return;
    }
    let coord = vec2<i32>(i32(px), i32(py));
    if (params.op_mode == 4u) {
        let pg = textureLoad(dst_col_in, coord, 0);
        let bg = vec4<f32>(
            f32(params.bg_rgba8 & 0xFFu) / 255.0,
            f32((params.bg_rgba8 >> 8u) & 0xFFu) / 255.0,
            f32((params.bg_rgba8 >> 16u) & 0xFFu) / 255.0,
            f32((params.bg_rgba8 >> 24u) & 0xFFu) / 255.0,
        );
        let resolved = clamp(pg + bg * (1.0 - pg.a), vec4<f32>(0.0), vec4<f32>(1.0));
        textureStore(root_out_tex, coord, resolved);
        return;
    }
    let r = resolve_pixel(coord, px, py);
    textureStore(root_out_tex, coord, r.col);
}
"#
    .to_string()
}

/// Companion WGSL module for `cs_resolve_group` (writes 2x `rgba16float` storage textures).
pub fn generate_group_resolve_wgsl() -> String {
    let base = generate_scissored_resolve_wgsl(false);
    // Replace Group 1 storage binding + entry point cleanly so both shaders share identical math
    let prefix = base.split("@group(1) @binding(0)").next().unwrap();
    let helper_start = base.find("fn premul_to_straight").unwrap();
    let helper_end = base.find("@compute @workgroup_size(16, 16, 1)").unwrap();
    let helpers = &base[helper_start..helper_end];
    format!(
        r#"{prefix}
@group(1) @binding(0) var grp_col_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var grp_fg_out: texture_storage_2d<rgba16float, write>;

{helpers}
@compute @workgroup_size(16, 16, 1)
fn cs_resolve_group(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let px = params.bbox_px.x + gid.x;
    let py = params.bbox_px.y + gid.y;
    if (px >= params.bbox_px.z || py >= params.bbox_px.w) {{
        return;
    }}
    let coord = vec2<i32>(i32(px), i32(py));
    let r = resolve_pixel(coord, px, py);
    textureStore(grp_col_out, coord, r.col);
    textureStore(grp_fg_out, coord, vec4<f32>(r.fg_ag.x, r.fg_ag.y, 0.0, 1.0));
}}
"#
    )
}

/// Fullscreen 1:1 texel blit shader (`Rgba8Unorm -> Bgra8Unorm` AND `Rgba8/Rgba16F -> 2x Rgba16F`).
pub const BLIT_RGBA_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

struct BlitMrtOut {
    @location(0) rt0: vec4<f32>,
    @location(1) rt1: vec4<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_blit(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(src_tex, 0);
    let max_coord = vec2<i32>(max(i32(dims.x) - 1, 0), max(i32(dims.y) - 1, 0));
    let coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0, 0), max_coord);
    return textureLoad(src_tex, coord, 0);
}

@fragment
fn fs_blit_2mrt(@builtin(position) pos: vec4<f32>) -> BlitMrtOut {
    let dims = textureDimensions(src_tex, 0);
    let max_coord = vec2<i32>(max(i32(dims.x) - 1, 0), max(i32(dims.y) - 1, 0));
    let coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0, 0), max_coord);
    let c = textureLoad(src_tex, coord, 0);
    var o: BlitMrtOut;
    o.rt0 = c;
    o.rt1 = c;
    return o;
}
"#;
