//! Zero-IR analytical software reference evaluator for [`TransducedPage`].
//!
//! Directly evaluates `SdfRect`, `SdfLineCapsule`, `SlugShape` (`BandCurveAtlas` via exact
//! Lengyel `Slug` coverage — zero CPU polyline flattening, zero intermediate IR),
//! `ImageQuad` (`RGBA8` & 1-bpp bitplane), `ShadingQuad` (Axial / Radial LUT), `ClipPush`/`ClipPop`,
//! `GroupPush`/`GroupPop`, and all 16 PDF 1.4 blend modes into a premultiplied `RGBA8` slice.
//!
//! Used for:
//! - Synchronous headless `wasm32` linear-memory exports (`render_page_rgba` / `render_page_to_rgba_slice`)
//!   when asynchronous browser WebGPU is unavailable.
//! - Mathematical cross-backend parity oracle verifying `pedefeitor-wgpu` and `pedefeitor-metal`.

use half::f16;
use pedefeitor_core::{
    PaintShadingRecord, PdfBlendMode, PrimKind, ShadingColorEntry, TransformEntry, paint_kind,
    prim_flags,
};
use pedefeitor_glyph::{SlugAtlasSnapshot, eval_slug_coverage_rgss};

use crate::scene::{TransducedImage, TransducedPage};

#[inline]
fn interval_cov_1d(center: f32, lo: f32, hi: f32) -> f32 {
    ((center + 0.5).min(hi) - (center - 0.5).max(lo)).max(0.0)
}

#[inline]
fn eval_sdf_rect(
    page_px: [f32; 2],
    zoom: [f32; 2],
    tr: &TransformEntry,
    stroke_half_w_px: f32,
    is_stroked: bool,
) -> f32 {
    let lx = tr.m[0] * page_px[0] + tr.m[2] * page_px[1] + tr.m[4];
    let ly = tr.m[1] * page_px[0] + tr.m[3] * page_px[1] + tr.m[5];
    let sx = (tr.px_scale[0] / zoom[0].max(1e-4)).max(1e-6);
    let sy = (tr.px_scale[1] / zoom[1].max(1e-4)).max(1e-6);
    let w_out = 1.0 / sx;
    let h_out = 1.0 / sy;
    let x_out = lx * w_out;
    let y_out = ly * h_out;

    if !is_stroked {
        return (interval_cov_1d(x_out, 0.0, w_out) * interval_cov_1d(y_out, 0.0, h_out))
            .clamp(0.0, 1.0);
    }

    let z_iso = (zoom[0] * zoom[1]).max(1e-6).sqrt();
    let hw = (stroke_half_w_px * z_iso).max(0.0);
    let outer = interval_cov_1d(x_out, -hw, w_out + hw) * interval_cov_1d(y_out, -hw, h_out + hw);
    let inner = if w_out > 2.0 * hw && h_out > 2.0 * hw {
        interval_cov_1d(x_out, hw, w_out - hw) * interval_cov_1d(y_out, hw, h_out - hw)
    } else {
        0.0
    };
    (outer - inner).clamp(0.0, 1.0)
}

#[inline]
fn eval_sdf_line_capsule(
    page_px: [f32; 2],
    zoom: [f32; 2],
    tr: &TransformEntry,
    cap_style: u32,
) -> f32 {
    let z_iso = (zoom[0] * zoom[1]).max(1e-6).sqrt();
    let lx = (tr.m[0] * page_px[0] + tr.m[2] * page_px[1] + tr.m[4]) * z_iso;
    let ly = (tr.m[1] * page_px[0] + tr.m[3] * page_px[1] + tr.m[5]) * z_iso;
    let len_out = tr.px_scale[0] * z_iso;
    let hw = (tr.px_scale[1] * z_iso).max(0.0);

    match cap_style {
        0 => (interval_cov_1d(lx, 0.0, len_out) * interval_cov_1d(ly, -hw, hw)).clamp(0.0, 1.0),
        2 => {
            (interval_cov_1d(lx, -hw, len_out + hw) * interval_cov_1d(ly, -hw, hw)).clamp(0.0, 1.0)
        }
        _ => {
            let cx = lx.clamp(0.0, len_out);
            let d = (lx - cx).hypot(ly);
            let mut cov = (hw + 0.5 - d).clamp(0.0, 1.0);
            if hw < 0.5 {
                cov *= (2.0 * hw).clamp(0.0, 1.0);
            }
            cov
        }
    }
}

#[inline]
fn unpack_premul_rgba8(packed: u32) -> [f32; 4] {
    let [r, g, b, a] = packed.to_le_bytes();
    [
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ]
}

#[inline]
fn pdf_lum(c: [f32; 3]) -> f32 {
    0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn pdf_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = pdf_lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let den = (l - n).max(1e-5);
        for v in &mut c {
            *v = l + ((*v - l) * l) / den;
        }
    }
    if x > 1.0 {
        let den = (x - l).max(1e-5);
        for v in &mut c {
            *v = l + ((*v - l) * (1.0 - l)) / den;
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn pdf_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - pdf_lum(c);
    pdf_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn pdf_sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn pdf_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mn = c[0].min(c[1]).min(c[2]);
    let mx = c[0].max(c[1]).max(c[2]);
    if mx <= mn {
        return [0.0; 3];
    }
    let scale = s / (mx - mn);
    [
        ((c[0] - mn) * scale).clamp(0.0, 1.0),
        ((c[1] - mn) * scale).clamp(0.0, 1.0),
        ((c[2] - mn) * scale).clamp(0.0, 1.0),
    ]
}

#[inline]
fn pdf_blend_chan(cb: f32, cs: f32, mode: PdfBlendMode) -> f32 {
    match mode {
        PdfBlendMode::Multiply => cb * cs,
        PdfBlendMode::Screen => cb + cs - cb * cs,
        PdfBlendMode::Overlay => {
            if cb <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        PdfBlendMode::Darken => cb.min(cs),
        PdfBlendMode::Lighten => cb.max(cs),
        PdfBlendMode::ColorDodge => {
            if cb <= 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs).max(1e-5)).min(1.0)
            }
        }
        PdfBlendMode::ColorBurn => {
            if cb >= 1.0 {
                1.0
            } else if cs <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs.max(1e-5)).min(1.0)
            }
        }
        PdfBlendMode::HardLight => {
            if cs <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        PdfBlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.max(0.0).sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        PdfBlendMode::Difference => (cb - cs).abs(),
        PdfBlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        _ => cs,
    }
}

#[inline]
fn composite_premul(dst: [f32; 4], src: [f32; 4], mode: PdfBlendMode) -> [f32; 4] {
    if src[3] <= 0.0 {
        return dst;
    }
    if mode == PdfBlendMode::Normal || dst[3] <= 0.0 {
        let inv = 1.0 - src[3];
        return [
            (src[0] + dst[0] * inv).clamp(0.0, 1.0),
            (src[1] + dst[1] * inv).clamp(0.0, 1.0),
            (src[2] + dst[2] * inv).clamp(0.0, 1.0),
            (src[3] + dst[3] * inv).clamp(0.0, 1.0),
        ];
    }
    let da = dst[3].max(1e-5);
    let sa = src[3].max(1e-5);
    let cb = [dst[0] / da, dst[1] / da, dst[2] / da];
    let cs = [src[0] / sa, src[1] / sa, src[2] / sa];
    let b = match mode {
        PdfBlendMode::Hue => pdf_set_lum(pdf_set_sat(cs, pdf_sat(cb)), pdf_lum(cb)),
        PdfBlendMode::Saturation => pdf_set_lum(pdf_set_sat(cb, pdf_sat(cs)), pdf_lum(cb)),
        PdfBlendMode::Color => pdf_set_lum(cs, pdf_lum(cb)),
        PdfBlendMode::Luminosity => pdf_set_lum(cb, pdf_lum(cs)),
        other => [
            pdf_blend_chan(cb[0], cs[0], other),
            pdf_blend_chan(cb[1], cs[1], other),
            pdf_blend_chan(cb[2], cs[2], other),
        ],
    };
    let k0 = 1.0 - dst[3];
    let k1 = 1.0 - src[3];
    let k2 = dst[3] * src[3];
    [
        (k0 * src[0] + k1 * dst[0] + k2 * b[0]).clamp(0.0, 1.0),
        (k0 * src[1] + k1 * dst[1] + k2 * b[1]).clamp(0.0, 1.0),
        (k0 * src[2] + k1 * dst[2] + k2 * b[2]).clamp(0.0, 1.0),
        (src[3] + dst[3] * k1).clamp(0.0, 1.0),
    ]
}

fn eval_shading(
    page_px: [f32; 2],
    tr: &TransformEntry,
    rec: &PaintShadingRecord,
    lut: &[ShadingColorEntry],
) -> [f32; 4] {
    let sx = tr.m[0] * page_px[0] + tr.m[2] * page_px[1] + tr.m[4];
    let sy = tr.m[1] * page_px[0] + tr.m[3] * page_px[1] + tr.m[5];
    let kind = rec.header[0];
    let offset = rec.header[1] as usize;
    let count = rec.header[2] as usize;
    let ext0 = (rec.header[3] & 1) != 0;
    let ext1 = (rec.header[3] & 2) != 0;

    let mut u = 0.0f32;
    let mut valid = false;

    if kind == paint_kind::AXIAL {
        let dx = rec.params0[2] - rec.params0[0];
        let dy = rec.params0[3] - rec.params0[1];
        let denom = dx * dx + dy * dy;
        if denom > 1e-9 {
            u = ((sx - rec.params0[0]) * dx + (sy - rec.params0[1]) * dy) / denom;
            valid = true;
        }
    } else if kind == paint_kind::RADIAL {
        let (x0, y0, r0) = (rec.params0[0], rec.params0[1], rec.params0[2]);
        let (x1, y1, r1) = (rec.params0[3], rec.params1[0], rec.params1[1]);
        let (dcx, dcy, dr) = (x1 - x0, y1 - y0, r1 - r0);
        let (dpx, dpy) = (sx - x0, sy - y0);
        let a = dcx * dcx + dcy * dcy - dr * dr;
        let b = -2.0 * (dpx * dcx + dpy * dcy + r0 * dr);
        let c = dpx * dpx + dpy * dpy - r0 * r0;
        if a.abs() < 1e-7 {
            if b.abs() > 1e-7 {
                let s = -c / b;
                if r0 + s * dr >= 0.0 {
                    u = s;
                    valid = true;
                }
            }
        } else {
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let s0 = (-b - sq) / (2.0 * a);
                let s1 = (-b + sq) / (2.0 * a);
                let (lo, hi) = (s0.min(s1), s0.max(s1));
                if r0 + hi * dr >= 0.0 && (hi >= 0.0 || ext0) && (hi <= 1.0 || ext1) {
                    u = hi;
                    valid = true;
                } else if r0 + lo * dr >= 0.0 && (lo >= 0.0 || ext0) && (lo <= 1.0 || ext1) {
                    u = lo;
                    valid = true;
                }
            }
        }
    }

    if !valid || (u < 0.0 && !ext0) || (u > 1.0 && !ext1) || count == 0 {
        return rec.params2;
    }
    let f = u.clamp(0.0, 1.0) * (count - 1) as f32;
    let i0 = f.floor() as usize;
    let i1 = (i0 + 1).min(count - 1);
    let frac = f - i0 as f32;
    let c0 = lut.get(offset + i0).map(|e| e.rgba).unwrap_or([0.0; 4]);
    let c1 = lut.get(offset + i1).map(|e| e.rgba).unwrap_or([0.0; 4]);
    [
        c0[0] + (c1[0] - c0[0]) * frac,
        c0[1] + (c1[1] - c0[1]) * frac,
        c0[2] + (c1[2] - c0[2]) * frac,
        c0[3] + (c1[3] - c0[3]) * frac,
    ]
}

/// Evaluate a v2 `TransducedPage` + `SlugAtlasSnapshot` directly into a premultiplied `RGBA8`
/// slice (`width * height * 4` bytes) with zero intermediate IR and zero CPU Bézier flattening!
pub fn eval_transduced_page_rgba(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    out_rgba: &mut [u8],
) {
    crate::cpu_render::render_transduced_page_cpu(page, atlas, out_rgba);
}

#[allow(dead_code)]
fn eval_transduced_page_rgba_scalar_legacy(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    out_rgba: &mut [u8],
) {
    let w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
    let h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
    let npix = w * h;
    if out_rgba.len() < npix * 4 {
        return;
    }

    let bg = unpack_premul_rgba8(page.viewport.bg_rgba8);
    let mut root = vec![bg; npix];
    let mut clip_stack: Vec<Vec<f32>> = Vec::new();
    let mut group_stack: Vec<Vec<[f32; 4]>> = Vec::new();

    let inv_sx = page.viewport.bbox_inv_scale[0];
    let inv_sy = page.viewport.bbox_inv_scale[1];
    let zoom = [page.viewport.zoom_pan[0], page.viewport.zoom_pan[1]];
    let pan = [page.viewport.zoom_pan[2], page.viewport.zoom_pan[3]];

    let transforms = page.transforms.as_slice();
    let paints = page.paints.as_slice();
    let lut = page.shading_colors.as_slice();

    for &inst in page.instances.as_slice() {
        let Some(kind) = inst.kind() else {
            continue;
        };

        let x0 = ((inst.bbox_q12_4[0] as f32 * inv_sx) * zoom[0] + pan[0] - 1.0)
            .floor()
            .clamp(0.0, w as f32) as usize;
        let y0 = ((inst.bbox_q12_4[1] as f32 * inv_sy) * zoom[1] + pan[1] - 1.0)
            .floor()
            .clamp(0.0, h as f32) as usize;
        let x1 = ((inst.bbox_q12_4[2] as f32 * inv_sx) * zoom[0] + pan[0] + 1.0)
            .ceil()
            .clamp(x0 as f32, w as f32) as usize;
        let y1 = ((inst.bbox_q12_4[3] as f32 * inv_sy) * zoom[1] + pan[1] + 1.0)
            .ceil()
            .clamp(y0 as f32, h as f32) as usize;

        match kind {
            PrimKind::ClipPush => {
                let mut mask = vec![0.0f32; npix];
                let tr = transforms
                    .get(inst.inv_ctm_idx as usize)
                    .copied()
                    .unwrap_or(TransformEntry::IDENTITY);
                let even_odd = (inst.flags() & prim_flags::EVEN_ODD) != 0;
                if (inst.payload_a as usize) < atlas.headers.len() {
                    let parent = clip_stack.last();
                    let inv_zx = 1.0 / zoom[0].max(1e-4);
                    let inv_zy = 1.0 / zoom[1].max(1e-4);
                    let inv_m = [
                        tr.m[0] * inv_zx,
                        tr.m[1] * inv_zx,
                        tr.m[2] * inv_zy,
                        tr.m[3] * inv_zy,
                        tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                        tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                    ];
                    for py in y0..y1 {
                        for px in x0..x1 {
                            let idx = py * w + px;
                            let p_cov = parent.map(|m| m[idx]).unwrap_or(1.0);
                            if p_cov <= 0.0 {
                                continue;
                            }
                            let cov = eval_slug_coverage_rgss(
                                atlas,
                                inst.payload_a,
                                px as f32 + 0.5,
                                py as f32 + 0.5,
                                inv_m,
                                even_odd,
                            );
                            mask[idx] = p_cov * cov;
                        }
                    }
                }
                clip_stack.push(mask);
            }
            PrimKind::ClipPop => {
                clip_stack.pop();
            }
            PrimKind::GroupPush => {
                let isolated = (inst.flags() & prim_flags::ISOLATED_GROUP) != 0;
                let buf = if isolated {
                    vec![[0.0f32; 4]; npix]
                } else {
                    group_stack.last().unwrap_or(&root).clone()
                };
                group_stack.push(buf);
            }
            PrimKind::GroupPop => {
                let Some(grp) = group_stack.pop() else {
                    continue;
                };
                let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                let blend = inst.blend_mode();
                let dst = group_stack.last_mut().unwrap_or(&mut root);
                for py in y0..y1 {
                    for px in x0..x1 {
                        let idx = py * w + px;
                        let s = grp[idx];
                        let src = [
                            s[0] * opacity,
                            s[1] * opacity,
                            s[2] * opacity,
                            s[3] * opacity,
                        ];
                        dst[idx] = composite_premul(dst[idx], src, blend);
                    }
                }
            }
            _ => {
                let tr = transforms
                    .get(inst.inv_ctm_idx as usize)
                    .copied()
                    .unwrap_or(TransformEntry::IDENTITY);
                let flags = inst.flags();
                let blend = inst.blend_mode();
                let stroke_hw = f16::from_bits(inst.aux_f16[0]).to_f32();
                let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                let dst = group_stack.last_mut().unwrap_or(&mut root);
                let active_clip = clip_stack.last();

                let solid_col = if (flags & prim_flags::PAINT_INDIRECT) != 0 {
                    paints
                        .get(inst.paint_or_color as usize)
                        .map(|p| p.params0)
                        .unwrap_or([0.0; 4])
                } else {
                    unpack_premul_rgba8(inst.paint_or_color)
                };

                for py in y0..y1 {
                    let page_y = (py as f32 + 0.5 - pan[1]) / zoom[1].max(1e-4);
                    for px in x0..x1 {
                        let idx = py * w + px;
                        let clip_cov = active_clip.map(|m| m[idx]).unwrap_or(1.0);
                        if clip_cov <= 0.0 {
                            continue;
                        }
                        let page_x = (px as f32 + 0.5 - pan[0]) / zoom[0].max(1e-4);
                        let src = match kind {
                            PrimKind::SdfRect => {
                                let cov = eval_sdf_rect(
                                    [page_x, page_y],
                                    zoom,
                                    &tr,
                                    stroke_hw,
                                    (flags & prim_flags::STROKED_OR_MASK) != 0,
                                );
                                [
                                    solid_col[0] * cov,
                                    solid_col[1] * cov,
                                    solid_col[2] * cov,
                                    solid_col[3] * cov,
                                ]
                            }
                            PrimKind::SdfLineCapsule => {
                                let cov = eval_sdf_line_capsule(
                                    [page_x, page_y],
                                    zoom,
                                    &tr,
                                    inst.payload_a,
                                );
                                [
                                    solid_col[0] * cov,
                                    solid_col[1] * cov,
                                    solid_col[2] * cov,
                                    solid_col[3] * cov,
                                ]
                            }
                            PrimKind::SlugShape => {
                                if (inst.payload_a as usize) < atlas.headers.len() {
                                    let inv_zx = 1.0 / zoom[0].max(1e-4);
                                    let inv_zy = 1.0 / zoom[1].max(1e-4);
                                    let inv_m = [
                                        tr.m[0] * inv_zx,
                                        tr.m[1] * inv_zx,
                                        tr.m[2] * inv_zy,
                                        tr.m[3] * inv_zy,
                                        tr.m[4]
                                            - tr.m[0] * pan[0] * inv_zx
                                            - tr.m[2] * pan[1] * inv_zy,
                                        tr.m[5]
                                            - tr.m[1] * pan[0] * inv_zx
                                            - tr.m[3] * pan[1] * inv_zy,
                                    ];
                                    let cov = eval_slug_coverage_rgss(
                                        atlas,
                                        inst.payload_a,
                                        px as f32 + 0.5,
                                        py as f32 + 0.5,
                                        inv_m,
                                        (flags & prim_flags::EVEN_ODD) != 0,
                                    );
                                    [
                                        solid_col[0] * cov,
                                        solid_col[1] * cov,
                                        solid_col[2] * cov,
                                        solid_col[3] * cov,
                                    ]
                                } else {
                                    [0.0; 4]
                                }
                            }
                            PrimKind::ImageQuad => {
                                let lx = tr.m[0] * page_x + tr.m[2] * page_y + tr.m[4];
                                let ly = tr.m[1] * page_x + tr.m[3] * page_y + tr.m[5];
                                let u = lx;
                                let v = 1.0 - ly;
                                let edge = eval_sdf_rect([page_x, page_y], zoom, &tr, 0.0, false);
                                if edge > 0.0
                                    && (0.0..=1.0).contains(&u)
                                    && (0.0..=1.0).contains(&v)
                                {
                                    match page.images.get(inst.payload_a as usize) {
                                        Some(TransducedImage::Rgba8 {
                                            width: iw,
                                            height: ih,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let sx = ((u * *iw as f32).floor() as usize)
                                                .min(*iw as usize - 1);
                                            let sy = ((v * *ih as f32).floor() as usize)
                                                .min(*ih as usize - 1);
                                            let o = (sy * *iw as usize + sx) * 4;
                                            let sl = data.as_slice();
                                            if o + 3 < sl.len() {
                                                let s = opacity * edge / 255.0;
                                                [
                                                    sl[o] as f32 * s,
                                                    sl[o + 1] as f32 * s,
                                                    sl[o + 2] as f32 * s,
                                                    sl[o + 3] as f32 * s,
                                                ]
                                            } else {
                                                [0.0; 4]
                                            }
                                        }
                                        Some(TransducedImage::Rgba16Straight {
                                            width: iw,
                                            height: ih,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let sx = ((u * *iw as f32).floor() as usize)
                                                .min(*iw as usize - 1);
                                            let sy = ((v * *ih as f32).floor() as usize)
                                                .min(*ih as usize - 1);
                                            let o = (sy * *iw as usize + sx) * 4;
                                            let sl = data.as_slice();
                                            if o + 3 < sl.len() {
                                                const INV65535: f32 = 1.0 / 65535.0;
                                                let a =
                                                    sl[o + 3] as f32 * INV65535 * opacity * edge;
                                                [
                                                    sl[o] as f32 * INV65535 * a,
                                                    sl[o + 1] as f32 * INV65535 * a,
                                                    sl[o + 2] as f32 * INV65535 * a,
                                                    a,
                                                ]
                                            } else {
                                                [0.0; 4]
                                            }
                                        }
                                        Some(TransducedImage::Bilevel1Bpp {
                                            width: iw,
                                            height: ih,
                                            row_stride_bytes,
                                            black_is_1,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let sx = ((u * *iw as f32).floor() as usize)
                                                .min(*iw as usize - 1);
                                            let sy = ((v * *ih as f32).floor() as usize)
                                                .min(*ih as usize - 1);
                                            let byte = data
                                                .as_slice()
                                                .get(sy * *row_stride_bytes as usize + (sx >> 3))
                                                .copied()
                                                .unwrap_or(0);
                                            let bit = (byte >> (7 - (sx & 7))) & 1;
                                            let ink = if *black_is_1 { bit == 1 } else { bit == 0 };
                                            let ink_f = if ink { 1.0 } else { 0.0 };
                                            if (flags & prim_flags::STROKED_OR_MASK) != 0 {
                                                let t = paints
                                                    .get(inst.paint_or_color as usize)
                                                    .map(|p| p.params2)
                                                    .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                                                let k = ink_f * edge;
                                                [t[0] * k, t[1] * k, t[2] * k, t[3] * k]
                                            } else {
                                                let luma = 1.0 - ink_f;
                                                let a = opacity * edge;
                                                [luma * a, luma * a, luma * a, a]
                                            }
                                        }
                                        _ => [0.0; 4],
                                    }
                                } else {
                                    [0.0; 4]
                                }
                            }
                            PrimKind::ShadingQuad => {
                                if let Some(rec) = paints.get(inst.paint_or_color as usize) {
                                    let sh = eval_shading([page_x, page_y], &tr, rec, lut);
                                    [
                                        sh[0] * opacity,
                                        sh[1] * opacity,
                                        sh[2] * opacity,
                                        sh[3] * opacity,
                                    ]
                                } else {
                                    [0.0; 4]
                                }
                            }
                            _ => [0.0; 4],
                        };
                        let clipped = [
                            src[0] * clip_cov,
                            src[1] * clip_cov,
                            src[2] * clip_cov,
                            src[3] * clip_cov,
                        ];
                        dst[idx] = composite_premul(dst[idx], clipped, blend);
                    }
                }
            }
        }
    }

    for (dst_px, &c) in out_rgba.as_chunks_mut::<4>().0.iter_mut().zip(root.iter()) {
        dst_px[0] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        dst_px[1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        dst_px[2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        dst_px[3] = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
}
