//! WGSL shaders for the v2 Hybrid Instanced Analytical WebGPU Pipeline (`wgpu 31.0.1`):
//!
//! 1. [`INSTANCED_ANALYTICAL_WGSL`]: Hardware-instanced vertex + fragment shaders for
//!    `RenderPass::draw(0..4, run_start..run_end)` evaluating `SdfRect`, `SdfLineCapsule`,
//!    `SlugShape` (`FP16` curve bands via `unpack2x16float`, exact Lengyel `0x2E74` + Eq. 14 +
//!    adaptive RGSS / 2x2 supersampling), `ImageQuad` (`RGBA8` + 1-bpp `R8Uint` box filter +
//!    stencil mask), `ShadingQuad` (Axial / Radial LUT), and `R8Unorm` analytical clip masks!
//! 2. [`generate_scissored_resolve_wgsl`]: Scissored `@workgroup_size(16, 16, 1)` compute shader
//!    dispatched strictly over `(ceil(bbox_w / 16), ceil(bbox_h / 16), 1)` tiles for non-separable
//!    PDF 1.4 blend modes (`Overlay`..`Luminosity`), nested `/Group` pops, and `/SMask` luminosity
//!    (`enable f16;` when `SHADER_F16` is supported, `f32` fallback otherwise).
//!
//! Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
//! (https://jcgt.org/published/0006/02/02/), MIT License / Public Domain Patent Dedication.

/// Hardware-instanced analytical vertex + fragment WGSL shader (`vs_main`, `fs_main`, `fs_clip_mask`).
///
/// Uses exactly 8 read-only storage buffers (fitting WebGPU's baseline
/// `maxStorageBuffersPerShaderStage = 8` limit with zero optional features required!).
pub const INSTANCED_ANALYTICAL_WGSL: &str = r#"
const PRIM_SDF_RECT: u32         = 0u;
const PRIM_SDF_LINE_CAPSULE: u32 = 1u;
const PRIM_SLUG_SHAPE: u32       = 2u;
const PRIM_IMAGE_QUAD: u32       = 3u;
const PRIM_SHADING_QUAD: u32     = 4u;
const PRIM_CLIP_PUSH: u32        = 5u;

const FLAG_EVEN_ODD: u32         = 1u << 0u;
const FLAG_PAINT_INDIRECT: u32   = 1u << 1u;
const FLAG_ONE_BPP_BITPLANE: u32 = 1u << 2u;
const FLAG_STROKED_OR_MASK: u32  = 1u << 7u;

const PAINT_SOLID: u32           = 0u;
const PAINT_AXIAL: u32           = 1u;
const PAINT_RADIAL: u32          = 2u;
const PAINT_IMAGE: u32           = 3u;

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

// Group 0: Scene uniform + 8 storage buffers (exact WebGPU baseline limit!)
@group(0) @binding(0) var<uniform> vp: ViewportUniforms;
@group(0) @binding(1) var<storage, read> instances: array<PrimitiveInstance>;
@group(0) @binding(2) var<storage, read> transforms: array<TransformEntry>;
@group(0) @binding(3) var<storage, read> slug_headers: array<SlugBandHeader>;
@group(0) @binding(4) var<storage, read> slug_bands: array<u32>;
@group(0) @binding(5) var<storage, read> slug_indices: array<u32>;
@group(0) @binding(6) var<storage, read> slug_curves: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> paints: array<PaintShadingRecord>;
@group(0) @binding(8) var<storage, read> shading_lut: array<vec4<f32>>;

// Group 1: Dynamic per-run clip mask & image texture bindings
@group(1) @binding(0) var clip_mask_tex: texture_2d<f32>;
@group(1) @binding(1) var img_rgba_tex: texture_2d<f32>;
@group(1) @binding(2) var img_1bpp_tex: texture_2d<u32>;
@group(1) @binding(3) var img_sampler: sampler;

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
    let word = slug_indices[idx >> 1u];
    return select(word & 0xFFFFu, word >> 16u, (idx & 1u) != 0u);
}

fn slug_root_code(y0: f32, y1: f32, y2: f32) -> u32 {
    let s0 = select(0u, 2u, y0 > 0.0);
    let s1 = select(0u, 4u, y1 > 0.0);
    let s2 = select(0u, 8u, y2 > 0.0);
    return (0x2E74u >> (s0 | s1 | s2)) & 3u;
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

    // Horizontal ray (+X)
    var xcov = 0.0;
    var xwgt = 0.0;
    let h_idx = u32(clamp(i32(floor(ny * f32(num_h))), 0, i32(num_h) - 1));
    let hb = slug_bands[hdr.h_band_offset + h_idx];
    let h_count = hb & 0xFFFFu;
    let h_start = hdr.index_base + (hb >> 16u);

    for (var i = 0u; i < h_count; i = i + 1u) {
        let ci = hdr.curve_base + read_u16_index(h_start + i);
        let raw0 = slug_curves[ci];
        let raw1 = slug_curves[ci + 1u];
        let p0 = unpack2x16float(raw0.x);
        let p1 = unpack2x16float(raw0.y);
        let p2 = unpack2x16float(raw1.x);

        // Descending max_x early-exit
        if (max(max(p0.x, p1.x), p2.x) < nx - 0.5 / px_per_norm_x) {
            break;
        }

        let x0 = p0.x - nx;
        let y0 = p0.y - ny;
        let x1 = p1.x - nx;
        let y1 = p1.y - ny;
        let x2 = p2.x - nx;
        let y2 = p2.y - ny;

        let code = slug_root_code(y0, y1, y2);
        if (code == 0u) {
            continue;
        }

        let is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        var rx1 = 0.0;
        var rx2 = 0.0;
        if (is_line) {
            let denom = y0 - y2;
            let s = select(0.0, y0 / denom, abs(denom) > 1e-7);
            let rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            rx1 = rx;
            rx2 = rx;
        } else {
            let a = y0 - 2.0 * y1 + y2;
            let b = y0 - y1;
            var t1 = 0.0;
            var t2 = 0.0;
            if (abs(a) < 1e-5) {
                let t = select(0.0, y0 / (2.0 * b), abs(b) > 1e-7);
                t1 = t;
                t2 = t;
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

    // Vertical ray (+Y)
    var ycov = 0.0;
    var ywgt = 0.0;
    let v_idx = u32(clamp(i32(floor(nx * f32(num_v))), 0, i32(num_v) - 1));
    let vb = slug_bands[hdr.h_band_offset + num_h + v_idx];
    let v_count = vb & 0xFFFFu;
    let v_start = hdr.index_base + (vb >> 16u);

    for (var i = 0u; i < v_count; i = i + 1u) {
        let ci = hdr.curve_base + read_u16_index(v_start + i);
        let raw0 = slug_curves[ci];
        let raw1 = slug_curves[ci + 1u];
        let p0 = unpack2x16float(raw0.x);
        let p1 = unpack2x16float(raw0.y);
        let p2 = unpack2x16float(raw1.x);

        // Descending max_y early-exit
        if (max(max(p0.y, p1.y), p2.y) < ny - 0.5 / px_per_norm_y) {
            break;
        }

        let x0 = p0.x - nx;
        let y0 = p0.y - ny;
        let x1 = p1.x - nx;
        let y1 = p1.y - ny;
        let x2 = p2.x - nx;
        let y2 = p2.y - ny;

        let code = slug_root_code(x0, x1, x2);
        if (code == 0u) {
            continue;
        }

        let is_line = abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6;
        var ry1 = 0.0;
        var ry2 = 0.0;
        if (is_line) {
            let denom = x0 - x2;
            let s = select(0.0, x0 / denom, abs(denom) > 1e-7);
            let ry = (y0 + s * (y2 - y0)) * px_per_norm_y;
            ry1 = ry;
            ry2 = ry;
        } else {
            let a = x0 - 2.0 * x1 + x2;
            let b = x0 - x1;
            var t1 = 0.0;
            var t2 = 0.0;
            if (abs(a) < 1e-5) {
                let t = select(0.0, x0 / (2.0 * b), abs(b) > 1e-7);
                t1 = t;
                t2 = t;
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

    let min_proj = min(px_per_norm_x, px_per_norm_y);
    if (min_proj < 12.0) {
        let inv_zx = 1.0 / max(zoom.x, 1e-4);
        let inv_zy = 1.0 / max(zoom.y, 1e-4);
        let dnx_dx = (tr.m0 * inv_zx) / ext_x;
        let dny_dx = (tr.m1 * inv_zx) / ext_y;
        let dnx_dy = (tr.m2 * inv_zy) / ext_x;
        let dny_dy = (tr.m3 * inv_zy) / ext_y;
        // 4-tap Rotated-Grid Supersampling (RGSS) for micro & small body text (< 12 px)
        let rgss = array<vec2<f32>, 4>(
            vec2<f32>(-0.375, -0.125),
            vec2<f32>( 0.125, -0.375),
            vec2<f32>( 0.375,  0.125),
            vec2<f32>(-0.125,  0.375),
        );
        var sum = 0.0;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let o = rgss[k];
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
                    u = s;
                    valid = true;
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

fn sample_clip_mask(frag_xy: vec2<f32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(clip_mask_tex, 0));
    if (dims.x <= 1 && dims.y <= 1) {
        return textureLoad(clip_mask_tex, vec2<i32>(0, 0), 0).r;
    }
    let p = clamp(vec2<i32>(floor(frag_xy)), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return textureLoad(clip_mask_tex, p, 0).r;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let inst = instances[in.instance_idx];
    let kind = inst.kind_blend_meta & 0xFFu;
    let flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    let aux01 = unpack2x16float(inst.aux_01);
    let stroke_half_w = aux01.x;
    let opacity = aux01.y;

    let clip_cov = sample_clip_mask(in.pos.xy);
    if (clip_cov <= 0.0) {
        discard;
    }

    let page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, vec2<f32>(1e-4, 1e-4));
    let tr = transforms[inst.inv_ctm_idx];
    var src = vec4<f32>(0.0);

    if (kind == PRIM_SDF_RECT) {
        let cov = eval_sdf_rect(
            page_px,
            vp.zoom_pan.xy,
            tr,
            stroke_half_w,
            (flags & FLAG_STROKED_OR_MASK) != 0u,
        );
        let col = select(
            unpack_premul_rgba8(inst.paint_or_color),
            paints[inst.paint_or_color].params0,
            (flags & FLAG_PAINT_INDIRECT) != 0u,
        );
        src = col * cov;
    } else if (kind == PRIM_SDF_LINE_CAPSULE) {
        let cov = eval_sdf_line_capsule(page_px, vp.zoom_pan.xy, tr, inst.payload_a);
        let col = select(
            unpack_premul_rgba8(inst.paint_or_color),
            paints[inst.paint_or_color].params0,
            (flags & FLAG_PAINT_INDIRECT) != 0u,
        );
        src = col * cov;
    } else if (kind == PRIM_SLUG_SHAPE) {
        let hdr = slug_headers[inst.payload_a];
        let cov = eval_slug_adaptive(
            page_px,
            vp.zoom_pan.xy,
            tr,
            hdr,
            (flags & FLAG_EVEN_ODD) != 0u,
        );
        let col = select(
            unpack_premul_rgba8(inst.paint_or_color),
            paints[inst.paint_or_color].params0,
            (flags & FLAG_PAINT_INDIRECT) != 0u,
        );
        src = col * cov;
    } else if (kind == PRIM_IMAGE_QUAD) {
        let lx = tr.m0 * page_px.x + tr.m2 * page_px.y + tr.m4;
        let ly = tr.m1 * page_px.x + tr.m3 * page_px.y + tr.m5;
        let u = lx;
        let v = 1.0 - ly;
        let edge_cov = eval_sdf_rect(page_px, vp.zoom_pan.xy, tr, 0.0, false);
        if (edge_cov > 0.0) {
            let rec = paints[inst.paint_or_color];
            if ((flags & FLAG_ONE_BPP_BITPLANE) != 0u) {
                let img_w = i32(rec.params1.x);
                let img_h = i32(rec.params1.y);
                let black_is_1 = rec.params1.z > 0.5;
                let fx = u * f32(img_w);
                let fy = v * f32(img_h);
                let step_x = (tr.px_scale_x / max(vp.zoom_pan.x, 1e-4)) * f32(img_w);
                let step_y = (tr.px_scale_y / max(vp.zoom_pan.y, 1e-4)) * f32(img_h);
                var ink = 0.0;
                if (step_x > 1.2 || step_y > 1.2) {
                    // Downsampling: 2x2 box filter across output pixel footprint in source texels
                    let hx = step_x * 0.25;
                    let hy = step_y * 0.25;
                    let taps = array<vec2<f32>, 4>(
                        vec2<f32>(-hx, -hy),
                        vec2<f32>( hx, -hy),
                        vec2<f32>(-hx,  hy),
                        vec2<f32>( hx,  hy),
                    );
                    for (var t = 0u; t < 4u; t = t + 1u) {
                        let sx = clamp(i32(floor(fx + taps[t].x)), 0, max(img_w - 1, 0));
                        let sy = clamp(i32(floor(fy + taps[t].y)), 0, max(img_h - 1, 0));
                        let byte_val = textureLoad(img_1bpp_tex, vec2<i32>(sx >> 3, sy), 0).r;
                        let bit = (byte_val >> (7u - u32(sx & 7))) & 1u;
                        let is_ink = select(bit == 0u, bit == 1u, black_is_1);
                        ink += select(0.0, 1.0, is_ink);
                    }
                    ink *= 0.25;
                } else {
                    // Upsampling / 1:1: crisp nearest-texel bi-level lookup (matches MuPDF / PDF spec)
                    let sx = clamp(i32(floor(fx)), 0, max(img_w - 1, 0));
                    let sy = clamp(i32(floor(fy)), 0, max(img_h - 1, 0));
                    let byte_val = textureLoad(img_1bpp_tex, vec2<i32>(sx >> 3, sy), 0).r;
                    let bit = (byte_val >> (7u - u32(sx & 7))) & 1u;
                    let is_ink = select(bit == 0u, bit == 1u, black_is_1);
                    ink = select(0.0, 1.0, is_ink);
                }
                if ((flags & FLAG_STROKED_OR_MASK) != 0u) {
                    src = rec.params2 * (ink * edge_cov);
                } else {
                    let luma = 1.0 - ink;
                    let a = opacity * edge_cov;
                    src = vec4<f32>(luma * a, luma * a, luma * a, a);
                }
            } else {
                // Explicit LOD 0.0: `img_rgba_tex` is single-mip and `textureSampleLevel` is valid
                // inside non-uniform control flow under strict browser WebGPU (Dawn/Tint & WebKit).
                let uv_clamped = clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0));
                let rgba_sample = textureSampleLevel(img_rgba_tex, img_sampler, uv_clamped, 0.0);
                src = rgba_sample * (opacity * edge_cov);
            }
        }
    } else if (kind == PRIM_SHADING_QUAD) {
        let rec = paints[inst.paint_or_color];
        let sh = eval_shading(page_px, tr, rec);
        src = sh * opacity;
    }

    let out = src * clip_cov;
    if (out.a <= 0.0 && out.r <= 0.0 && out.g <= 0.0 && out.b <= 0.0) {
        discard;
    }
    return out;
}

/// Analytical `SlugShape` clip mask fragment entry writing `parent_clip * slug_cov` to `R8Unorm`.
@fragment
fn fs_clip_mask(in: VsOut) -> @location(0) vec4<f32> {
    let inst = instances[in.instance_idx];
    let flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    let parent_clip = sample_clip_mask(in.pos.xy);
    if (parent_clip <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let page_px = (in.pos.xy - vp.zoom_pan.zw) / max(vp.zoom_pan.xy, vec2<f32>(1e-4, 1e-4));
    let tr = transforms[inst.inv_ctm_idx];
    let hdr = slug_headers[inst.payload_a];
    let cov = eval_slug_adaptive(
        page_px,
        vp.zoom_pan.xy,
        tr,
        hdr,
        (flags & FLAG_EVEN_ODD) != 0u,
    );
    let combined = clamp(parent_clip * cov, 0.0, 1.0);
    return vec4<f32>(combined, 0.0, 0.0, 1.0);
}
"#;

/// Generate the scissored `@workgroup_size(16, 16, 1)` WGSL compute resolve shader for
/// non-separable PDF 1.4 blend modes (`Overlay`..`Luminosity`), nested `/Group` pops, and `/SMask`.
///
/// Emits `enable f16;` + `vec4<f16>` register math when `shader_f16` is true (e.g., Apple7 / modern
/// GPUs), and identical `vec4<f32>` math when `SHADER_F16` is unavailable (e.g., Lavapipe).
pub fn generate_scissored_resolve_wgsl(shader_f16: bool) -> String {
    let header = if shader_f16 {
        "enable f16;\nalias scalar = f16;\nalias vec3s = vec3<f16>;\nalias vec4s = vec4<f16>;\n"
    } else {
        "alias scalar = f32;\nalias vec3s = vec3<f32>;\nalias vec4s = vec4<f32>;\n"
    };

    format!(
        r#"{header}
struct ResolveUniforms {{
    bbox_px: vec4<u32>,    // [x0, y0, x1, y1] tight scissored pixel bounds
    blend_mode: u32,       // PdfBlendMode (0..=15)
    flags: u32,            // bit 0: has_smask, bit 1: smask_luminosity
    opacity: f32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> params: ResolveUniforms;
@group(0) @binding(1) var dst_in_tex: texture_2d<f32>;
@group(0) @binding(2) var src_in_tex: texture_2d<f32>;
@group(0) @binding(3) var smask_tex: texture_2d<f32>;
@group(0) @binding(4) var dst_out_tex: texture_storage_2d<rgba8unorm, write>;

fn pdf_lum(c: vec3s) -> scalar {{
    return scalar(0.30) * c.r + scalar(0.59) * c.g + scalar(0.11) * c.b;
}}

fn pdf_clip_color(c_in: vec3s) -> vec3s {{
    var c = c_in;
    let l = pdf_lum(c);
    let n = min(c.r, min(c.g, c.b));
    let x = max(c.r, max(c.g, c.b));
    if (n < scalar(0.0)) {{
        c = vec3s(l) + ((c - vec3s(l)) * l) / max(l - n, scalar(1e-4));
    }}
    if (x > scalar(1.0)) {{
        c = vec3s(l) + ((c - vec3s(l)) * (scalar(1.0) - l)) / max(x - l, scalar(1e-4));
    }}
    return clamp(c, vec3s(scalar(0.0)), vec3s(scalar(1.0)));
}}

fn pdf_set_lum(c: vec3s, l: scalar) -> vec3s {{
    return pdf_clip_color(c + vec3s(l - pdf_lum(c)));
}}

fn pdf_sat(c: vec3s) -> scalar {{
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}}

fn pdf_set_sat(c: vec3s, s: scalar) -> vec3s {{
    let mn = min(c.r, min(c.g, c.b));
    let mx = max(c.r, max(c.g, c.b));
    if (mx <= mn) {{
        return vec3s(scalar(0.0));
    }}
    return clamp((c - vec3s(mn)) * (s / (mx - mn)), vec3s(scalar(0.0)), vec3s(scalar(1.0)));
}}

fn pdf_blend_chan(cb: scalar, cs: scalar, mode: u32) -> scalar {{
    switch mode {{
        case 1u: {{ return cb * cs; }}
        case 2u: {{ return cb + cs - cb * cs; }}
        case 3u: {{
            if (cb <= scalar(0.5)) {{
                return scalar(2.0) * cb * cs;
            }}
            return scalar(1.0) - scalar(2.0) * (scalar(1.0) - cb) * (scalar(1.0) - cs);
        }}
        case 4u: {{ return min(cb, cs); }}
        case 5u: {{ return max(cb, cs); }}
        case 6u: {{
            if (cb == scalar(0.0)) {{ return scalar(0.0); }}
            if (cs >= scalar(1.0)) {{ return scalar(1.0); }}
            return min(scalar(1.0), cb / max(scalar(1.0) - cs, scalar(1e-4)));
        }}
        case 7u: {{
            if (cb >= scalar(1.0)) {{ return scalar(1.0); }}
            if (cs == scalar(0.0)) {{ return scalar(0.0); }}
            return scalar(1.0) - min(scalar(1.0), (scalar(1.0) - cb) / max(cs, scalar(1e-4)));
        }}
        case 8u: {{
            if (cs <= scalar(0.5)) {{
                return scalar(2.0) * cb * cs;
            }}
            return scalar(1.0) - scalar(2.0) * (scalar(1.0) - cb) * (scalar(1.0) - cs);
        }}
        case 9u: {{
            if (cs <= scalar(0.5)) {{
                return cb - (scalar(1.0) - scalar(2.0) * cs) * cb * (scalar(1.0) - cb);
            }}
            var d: scalar;
            if (cb <= scalar(0.25)) {{
                d = ((scalar(16.0) * cb - scalar(12.0)) * cb + scalar(4.0)) * cb;
            }} else {{
                d = sqrt(max(cb, scalar(0.0)));
            }}
            return cb + (scalar(2.0) * cs - scalar(1.0)) * (d - cb);
        }}
        case 10u: {{ return abs(cb - cs); }}
        case 11u: {{ return cb + cs - scalar(2.0) * cb * cs; }}
        default: {{ return cs; }}
    }}
}}

fn pdf_composite_premul(dst: vec4s, src: vec4s, mode: u32) -> vec4s {{
    if (src.a <= scalar(0.0)) {{
        return dst;
    }}
    if (mode == 0u || dst.a <= scalar(0.0)) {{
        return src + dst * (scalar(1.0) - src.a);
    }}
    let cb = dst.rgb / max(dst.a, scalar(1e-4));
    let cs = src.rgb / max(src.a, scalar(1e-4));
    var b: vec3s;
    if (mode <= 11u) {{
        b = vec3s(
            pdf_blend_chan(cb.r, cs.r, mode),
            pdf_blend_chan(cb.g, cs.g, mode),
            pdf_blend_chan(cb.b, cs.b, mode),
        );
    }} else if (mode == 12u) {{
        b = pdf_set_lum(pdf_set_sat(cs, pdf_sat(cb)), pdf_lum(cb));
    }} else if (mode == 13u) {{
        b = pdf_set_lum(pdf_set_sat(cb, pdf_sat(cs)), pdf_lum(cb));
    }} else if (mode == 14u) {{
        b = pdf_set_lum(cs, pdf_lum(cb));
    }} else {{
        b = pdf_set_lum(cb, pdf_lum(cs));
    }}
    let out_rgb = (scalar(1.0) - dst.a) * src.rgb + (scalar(1.0) - src.a) * dst.rgb + (dst.a * src.a) * b;
    let out_a = src.a + dst.a * (scalar(1.0) - src.a);
    return vec4s(clamp(out_rgb, vec3s(scalar(0.0)), vec3s(scalar(1.0))), clamp(out_a, scalar(0.0), scalar(1.0)));
}}

@compute @workgroup_size(16, 16, 1)
fn cs_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let px = params.bbox_px.x + gid.x;
    let py = params.bbox_px.y + gid.y;
    if (px >= params.bbox_px.z || py >= params.bbox_px.w) {{
        return;
    }}
    let coord = vec2<i32>(i32(px), i32(py));
    let dst = vec4s(textureLoad(dst_in_tex, coord, 0));
    var src = vec4s(textureLoad(src_in_tex, coord, 0)) * scalar(params.opacity);

    if ((params.flags & 1u) != 0u) {{
        let sm_raw = vec4s(textureLoad(smask_tex, coord, 0));
        let sm_val = select(sm_raw.a, pdf_lum(sm_raw.rgb), (params.flags & 2u) != 0u);
        src = src * sm_val;
    }}

    let out = pdf_composite_premul(dst, src, params.blend_mode);
    textureStore(dst_out_tex, coord, vec4<f32>(out));
}}
"#
    )
}

/// Fullscreen 1:1 texel blit shader (`Rgba8Unorm` backing texture -> `Bgra8Unorm` swapchain).
///
/// Uses `textureLoad` directly from `@builtin(position)` so channel swizzling executes in hardware
/// with zero filtering blur and zero host readback.
pub const BLIT_RGBA_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;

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
"#;
