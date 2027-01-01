//! Comprehensive 1:1 CPU-vs-GPU Functionality Parity Test Fixtures.
//!
//! Shared across `pedefeitor-metal`, `pedefeitor-wgpu`, and `pedefeitor-vulkan` integration
//! gates so every GPU backend is verified pixel-for-pixel against `eval_transduced_page_rgba`
//! across all 11 parity categories + oversized GPU viewport tiling + end-to-end PDF streams.

use std::sync::Arc;

use pedefeitor_core::{
    Affine2D, PageAlignedSlab, PaintShadingRecord, PdfBlendMode, PrimitiveInstance, RectF32,
    RenderLimits, ScissorRect, ShadingColorEntry, paint_kind,
};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::PdfDocument;

use crate::page::transduce_page;
use crate::scene::{
    ClipSegF32, CodecStreamDecompressor, SoftMaskBuffer, TilingPatternData, TransducedImage,
    TransducedPage,
};

/// Quantitative image parity metrics comparing two RGBA8 framebuffers.
#[derive(Copy, Clone, Debug)]
pub struct ParityMetrics {
    pub ssim: f64,
    pub mean_abs_rgb: f64,
    pub mean_abs_rgba: f64,
    pub max_abs_rgba: u8,
}

/// One named parity test scenario paired with strict acceptance thresholds.
pub struct ParityScenario {
    pub name: &'static str,
    pub page: TransducedPage,
    pub min_ssim: f64,
    pub max_mean_abs_rgba: f64,
}

/// Compute luminance SSIM and mean/max RGBA8 deltas between two `(w, h)` RGBA8 buffers.
pub fn compare_rgba(w: u32, h: u32, lhs: &[u8], rhs: &[u8]) -> ParityMetrics {
    let ww = w as usize;
    let hh = h as usize;
    let n_px = ww * hh;
    assert!(lhs.len() >= n_px * 4 && rhs.len() >= n_px * 4);

    let mut lum1 = vec![0.0f64; n_px];
    let mut lum2 = vec![0.0f64; n_px];
    let mut diff_rgb = 0u64;
    let mut diff_rgba = 0u64;
    let mut max_d = 0u8;

    for i in 0..n_px {
        let o = i * 4;
        let a = &lhs[o..o + 4];
        let b = &rhs[o..o + 4];
        lum1[i] = 0.299 * a[0] as f64 + 0.587 * a[1] as f64 + 0.114 * a[2] as f64;
        lum2[i] = 0.299 * b[0] as f64 + 0.587 * b[1] as f64 + 0.114 * b[2] as f64;
        for c in 0..4 {
            let d = a[c].abs_diff(b[c]);
            max_d = max_d.max(d);
            diff_rgba += d as u64;
            if c < 3 {
                diff_rgb += d as u64;
            }
        }
    }

    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let win = 8usize.min(ww).min(hh).max(1);
    let stride = (win / 2).max(1);
    let mut ssim_sum = 0.0;
    let mut cnt = 0u64;
    let mut y = 0usize;
    while y + win <= hh {
        let mut x = 0usize;
        while x + win <= ww {
            let n = (win * win) as f64;
            let (mut mu1, mut mu2) = (0.0, 0.0);
            for wy in 0..win {
                let row = (y + wy) * ww + x;
                for wx in 0..win {
                    mu1 += lum1[row + wx];
                    mu2 += lum2[row + wx];
                }
            }
            mu1 /= n;
            mu2 /= n;
            let (mut v1, mut v2, mut cov) = (0.0, 0.0, 0.0);
            for wy in 0..win {
                let row = (y + wy) * ww + x;
                for wx in 0..win {
                    let d1 = lum1[row + wx] - mu1;
                    let d2 = lum2[row + wx] - mu2;
                    v1 += d1 * d1;
                    v2 += d2 * d2;
                    cov += d1 * d2;
                }
            }
            v1 /= n;
            v2 /= n;
            cov /= n;
            ssim_sum += ((2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2))
                / ((mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2));
            cnt += 1;
            x += stride;
        }
        y += stride;
    }

    ParityMetrics {
        ssim: if cnt > 0 { ssim_sum / cnt as f64 } else { 1.0 },
        mean_abs_rgb: diff_rgb as f64 / (n_px.max(1) as f64 * 3.0),
        mean_abs_rgba: diff_rgba as f64 / (n_px.max(1) as f64 * 4.0),
        max_abs_rgba: max_d,
    }
}

fn register_circle_slug(atlas: &BandCurveAtlas) -> (u32, [f32; 4]) {
    let verbs = [0u8, 3, 3, 3, 3, 4];
    let k = 0.552_284_7_f32;
    let coords = [
        1.0f32, 0.0, 1.0, k, k, 1.0, 0.0, 1.0, -k, 1.0, -1.0, k, -1.0, 0.0, -1.0, -k, -k, -1.0,
        0.0, -1.0, k, -1.0, 1.0, -k, 1.0, 0.0,
    ];
    atlas
        .get_or_insert_outline(0x9A71_7700_0001, &verbs, &coords)
        .expect("compile circle slug")
}

fn register_star_slug(atlas: &BandCurveAtlas) -> (u32, [f32; 4]) {
    let verbs = [0u8, 1, 1, 1, 1, 4];
    let mut coords = Vec::with_capacity(10);
    for i in 0..5 {
        let ang = -std::f32::consts::FRAC_PI_2 + (i as f32) * 2.0 * std::f32::consts::TAU / 5.0;
        coords.push(ang.cos());
        coords.push(ang.sin());
    }
    atlas
        .get_or_insert_outline(0x9A71_7700_0002, &verbs, &coords)
        .expect("compile star slug")
}

fn polygon_clip_segs(pts: &[[f32; 2]]) -> Vec<ClipSegF32> {
    let mut segs = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        segs.push(ClipSegF32 {
            p0x: a[0],
            p0y: a[1],
            p1x: b[0],
            p1y: b[1],
            p2x: b[0],
            p2y: b[1],
            min_x: a[0].min(b[0]),
            max_x: a[0].max(b[0]),
            min_y: a[1].min(b[1]),
            max_y: a[1].max(b[1]),
            is_line: true,
        });
    }
    segs.sort_by(|a, b| b.max_x.total_cmp(&a.max_x));
    segs
}

fn make_checker_tiling(dev_to_pat: [f64; 6], cell_px_x: f32, cell_px_y: f32) -> TilingPatternData {
    let tw = 8u32;
    let th = 8u32;
    let mut rgba = vec![0u8; (tw * th * 4) as usize];
    let mut sum = [0.0f64; 4];
    for y in 0..th {
        for x in 0..tw {
            let o = ((y * tw + x) * 4) as usize;
            let px = if ((x / 4) ^ (y / 4)) == 0 {
                [210u8, 50, 40, 255]
            } else {
                [30u8, 120, 200, 180] // premul: a=180
            };
            // Store premultiplied RGBA8
            let a = px[3] as f64 / 255.0;
            rgba[o] = (px[0] as f64 * a).round() as u8;
            rgba[o + 1] = (px[1] as f64 * a).round() as u8;
            rgba[o + 2] = (px[2] as f64 * a).round() as u8;
            rgba[o + 3] = px[3];
            for c in 0..4 {
                sum[c] += rgba[o + c] as f64 / 255.0;
            }
        }
    }
    let n = (tw * th) as f64;
    TilingPatternData {
        dev_to_pat,
        x_step: 1.0,
        y_step: 1.0,
        tile_w: tw,
        tile_h: th,
        tile_rgba: Arc::new(rgba),
        avg_rgba: [
            (sum[0] / n) as f32,
            (sum[1] / n) as f32,
            (sum[2] / n) as f32,
            (sum[3] / n) as f32,
        ],
        cell_px_x,
        cell_px_y,
    }
}

/// 1. `DirectPathData` (cubic + quadratic + lines, NZ & EO) + live 2× analytical zoom.
fn scenario_direct_path_f32() -> (ParityScenario, ParityScenario) {
    let (w, h) = (192u32, 160u32);
    let build = |zoom: bool| {
        let mut page = TransducedPage::new(w, h);
        let full = ScissorRect::full(w, h);
        // Non-zero curved teardrop + inner clockwise ring
        let verbs_nz = vec![0u8, 3, 3, 2, 1, 4];
        let coords_nz = vec![
            55.0, 20.0, // M
            95.0, 20.0, 100.0, 75.0, 55.0, 130.0, // C
            10.0, 75.0, 15.0, 20.0, 55.0, 20.0, // C
            72.0, 55.0, 55.0, 95.0, // Q
            38.0, 55.0, // L
        ];
        page.emit_direct_path(
            verbs_nz,
            coords_nz,
            RectF32::new(8.0, 16.0, 104.0, 136.0),
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(200, 55, 45, 240),
            false,
            1.0,
        );

        // Even-odd nested concentric circles (outer + inner hole!)
        let k = 0.552_284_7_f32;
        let circle = |cx: f32, cy: f32, r: f32| -> (Vec<u8>, Vec<f32>) {
            (
                vec![0, 3, 3, 3, 3, 4],
                vec![
                    cx + r,
                    cy,
                    cx + r,
                    cy + r * k,
                    cx + r * k,
                    cy + r,
                    cx,
                    cy + r,
                    cx - r * k,
                    cy + r,
                    cx - r,
                    cy + r * k,
                    cx - r,
                    cy,
                    cx - r,
                    cy - r * k,
                    cx - r * k,
                    cy - r,
                    cx,
                    cy - r,
                    cx + r * k,
                    cy - r,
                    cx + r,
                    cy - r * k,
                    cx + r,
                    cy,
                ],
            )
        };
        let (mut v_eo, mut c_eo) = circle(140.0, 80.0, 44.0);
        let (v_in, c_in) = circle(140.0, 80.0, 22.0);
        v_eo.extend_from_slice(&v_in);
        c_eo.extend_from_slice(&c_in);
        page.emit_direct_path(
            v_eo,
            c_eo,
            RectF32::new(92.0, 32.0, 188.0, 128.0),
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(35, 110, 210, 230),
            true,
            1.0,
        );
        if zoom {
            page.set_viewport_zoom_pan(2.0, 2.0, -96.0, -80.0);
        }
        page
    };
    (
        ParityScenario {
            name: "direct_path_f32_nz_eo",
            page: build(false),
            min_ssim: 0.998,
            max_mean_abs_rgba: 1.5,
        },
        ParityScenario {
            name: "direct_path_f32_live_zoom_2x",
            page: build(true),
            min_ssim: 0.998,
            max_mean_abs_rgba: 1.5,
        },
    )
}

/// 2. `ClipShapeF32` (`CLIP_F32`), `ClipDirectPath`, `CLIP_INTERSECT` chains, and depth-5 clips.
fn scenario_clips_f32_direct_intersect_depth5(atlas: &BandCurveAtlas) -> ParityScenario {
    let (w, h) = (192u32, 192u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (circle_hdr, circle_bbox) = register_circle_slug(atlas);

    // Base background tint
    page.emit_sdf_rect(
        Affine2D::new(w as f32, 0.0, 0.0, h as f32, 0.0, 0.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(240, 240, 245, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Depth 1: ClipShapeF32 octagon
    let oct = [
        [45.0, 14.0],
        [147.0, 14.0],
        [178.0, 45.0],
        [178.0, 147.0],
        [147.0, 178.0],
        [45.0, 178.0],
        [14.0, 147.0],
        [14.0, 45.0],
    ];
    assert!(page.emit_clip_f32(
        &polygon_clip_segs(&oct),
        RectF32::new(14.0, 14.0, 178.0, 178.0),
        full,
        false,
        1,
        false,
    ));
    // Intersect top clip in-place (`CLIP_INTERSECT`) with diamond ClipShapeF32
    let diamond = [[96.0, 10.0], [182.0, 96.0], [96.0, 182.0], [10.0, 96.0]];
    assert!(page.emit_clip_f32(
        &polygon_clip_segs(&diamond),
        RectF32::new(10.0, 10.0, 182.0, 182.0),
        full,
        false,
        1,
        true,
    ));
    page.emit_sdf_rect(
        Affine2D::new(180.0, 0.0, 0.0, 180.0, 6.0, 6.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(50, 140, 220, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Depth 2: ClipDirectPath curved rounded box
    let dp_v = vec![0u8, 1, 2, 1, 2, 1, 2, 1, 2, 4];
    let dp_c = vec![
        48.0, 32.0, 144.0, 32.0, 160.0, 32.0, 160.0, 48.0, 160.0, 144.0, 160.0, 160.0, 144.0,
        160.0, 48.0, 160.0, 32.0, 160.0, 32.0, 144.0, 32.0, 48.0, 32.0, 32.0, 48.0, 32.0,
    ];
    assert!(page.emit_clip_direct_path(
        dp_v,
        dp_c,
        RectF32::new(32.0, 32.0, 160.0, 160.0),
        full,
        false,
        2
    ));

    // Depth 3, 4, 5: nested circular Slug clips (forces depth > 2!)
    for (depth, r, dx) in [(3u16, 62.0f32, -8.0f32), (4, 54.0, 8.0), (5, 44.0, 0.0)] {
        assert!(page.emit_clip_push(
            circle_hdr,
            circle_bbox,
            Affine2D::new(r, 0.0, 0.0, r, 96.0 + dx, 96.0),
            full,
            false,
            depth,
        ));
    }
    // Draw bright orange inside depth-5 intersection
    page.emit_sdf_rect(
        Affine2D::new(160.0, 0.0, 0.0, 160.0, 16.0, 16.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(245, 130, 30, 255),
        false,
        1.0,
        0.0,
        false,
    );
    // Pop back to depth 2 and draw green stripe to confirm clip stack restore works!
    page.emit_clip_pop(full, 5);
    page.emit_clip_pop(full, 4);
    page.emit_clip_pop(full, 3);
    page.emit_sdf_rect(
        Affine2D::new(140.0, 0.0, 0.0, 18.0, 26.0, 132.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(30, 180, 75, 255),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_clip_pop(full, 2);
    page.emit_clip_pop(full, 1);

    ParityScenario {
        name: "clips_f32_direct_intersect_depth5",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 3. Non-isolated transparency groups (§11.4.5 backdrop removal) across 6 blend modes.
fn scenario_non_isolated_groups() -> ParityScenario {
    let (w, h) = (240u32, 160u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // Rich multicolored backdrop (stripes)
    let stripes = [
        (220, 60, 50),
        (50, 175, 90),
        (45, 110, 225),
        (235, 195, 45),
        (165, 65, 195),
        (70, 190, 200),
    ];
    for (idx, &(r, g, b)) in stripes.iter().enumerate() {
        page.emit_sdf_rect(
            Affine2D::new(40.0, 0.0, 0.0, h as f32, idx as f32 * 40.0, 0.0),
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(r, g, b, 255),
            false,
            1.0,
            0.0,
            false,
        );
    }

    let modes = [
        PdfBlendMode::Normal,
        PdfBlendMode::Multiply,
        PdfBlendMode::Overlay,
        PdfBlendMode::ColorDodge,
        PdfBlendMode::Hue,
        PdfBlendMode::Luminosity,
    ];
    for (idx, &bm) in modes.iter().enumerate() {
        let col = (idx % 3) as f32;
        let row = (idx / 3) as f32;
        let gx0 = 8.0 + col * 76.0;
        let gy0 = 8.0 + row * 74.0;
        let gbox = RectF32::new(gx0, gy0, gx0 + 68.0, gy0 + 66.0);
        let (q, gm) = page
            .emit_group_push_with_meta(gbox, full, 1, 0, false, false, false, None, false)
            .unwrap();
        // Inside non-isolated group: two overlapping semi-transparent primitives with non-Normal blend!
        page.emit_sdf_rect(
            Affine2D::new(44.0, 0.0, 0.0, 44.0, gx0 + 4.0, gy0 + 4.0),
            full,
            bm,
            1,
            PrimitiveInstance::pack_straight_rgba8(230, 150, 40, 180),
            false,
            1.0,
            0.0,
            false,
        );
        page.emit_sdf_rect(
            Affine2D::new(44.0, 0.0, 0.0, 44.0, gx0 + 20.0, gy0 + 18.0),
            full,
            PdfBlendMode::Normal,
            1,
            PrimitiveInstance::pack_straight_rgba8(60, 190, 230, 160),
            false,
            1.0,
            0.0,
            false,
        );
        page.emit_group_pop_with_meta(q, 1, 0, PdfBlendMode::Normal, 0.85, gm, false, false);
    }

    ParityScenario {
        name: "non_isolated_groups_backdrop_removal",
        page,
        min_ssim: 0.999,
        max_mean_abs_rgba: 1.0,
    }
}

/// 4. Knockout groups (§11.4.6): isolated KO, non-isolated KO, nested non-isolated inside KO,
///    and 0-alpha knockout element (`f > 0, q = 0`).
fn scenario_knockout_and_nested_knockout() -> ParityScenario {
    let (w, h) = (256u32, 160u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // Checkerboard backdrop
    for y in 0..8u32 {
        for x in 0..12u32 {
            let c = if ((x + y) & 1) == 0 {
                (230, 210, 180)
            } else {
                (90, 130, 175)
            };
            page.emit_sdf_rect(
                Affine2D::new(22.0, 0.0, 0.0, 20.0, x as f32 * 22.0, y as f32 * 20.0),
                full,
                PdfBlendMode::Normal,
                0,
                PrimitiveInstance::pack_straight_rgba8(c.0, c.1, c.2, 255),
                false,
                1.0,
                0.0,
                false,
            );
        }
    }

    // (A) Isolated Knockout group (left)
    let box_a = RectF32::new(8.0, 12.0, 84.0, 148.0);
    let (qa, gma) = page
        .emit_group_push_with_meta(box_a, full, 1, 0, true, true, false, None, false)
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(56.0, 0.0, 0.0, 90.0, 12.0, 18.0),
        full,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(220, 40, 40, 190),
        false,
        1.0,
        0.0,
        false,
    );
    // Second sibling knocks out first sibling cleanly
    page.emit_sdf_rect(
        Affine2D::new(56.0, 0.0, 0.0, 90.0, 24.0, 50.0),
        full,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(30, 180, 70, 150),
        false,
        1.0,
        0.0,
        false,
    );
    // Third sibling with 0 opacity (`q = 0`, `f = 1`) punches hole back to initial group backdrop!
    page.emit_sdf_rect(
        Affine2D::new(26.0, 0.0, 0.0, 26.0, 34.0, 68.0),
        full,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(0, 0, 0, 0),
        false,
        0.0,
        0.0,
        false,
    );
    page.emit_group_pop_with_meta(qa, 1, 0, PdfBlendMode::Normal, 0.9, gma, false, false);

    // (B) Non-Isolated Knockout group (middle) with Multiply blend against initial backdrop
    let box_b = RectF32::new(92.0, 12.0, 168.0, 148.0);
    let (qb, gmb) = page
        .emit_group_push_with_meta(box_b, full, 1, 0, false, true, false, None, false)
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(56.0, 0.0, 0.0, 88.0, 96.0, 18.0),
        full,
        PdfBlendMode::Multiply,
        1,
        PrimitiveInstance::pack_straight_rgba8(240, 160, 50, 200),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_sdf_rect(
        Affine2D::new(56.0, 0.0, 0.0, 88.0, 108.0, 52.0),
        full,
        PdfBlendMode::Difference,
        1,
        PrimitiveInstance::pack_straight_rgba8(60, 120, 240, 180),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_group_pop_with_meta(qb, 1, 0, PdfBlendMode::Normal, 1.0, gmb, false, false);

    // (C) Nested Non-Isolated group INSIDE a Knockout parent (right) — §11.4.6 rule!
    let box_c = RectF32::new(176.0, 12.0, 248.0, 148.0);
    let (qc, gmc) = page
        .emit_group_push_with_meta(box_c, full, 1, 0, false, true, false, None, false)
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(60.0, 0.0, 0.0, 90.0, 180.0, 18.0),
        full,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(210, 50, 180, 210),
        false,
        1.0,
        0.0,
        false,
    );
    let box_c2 = RectF32::new(186.0, 48.0, 244.0, 138.0);
    let (qc2, gmc2) = page
        .emit_group_push_with_meta(box_c2, full, 2, 1, false, false, false, None, false)
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(48.0, 0.0, 0.0, 74.0, 190.0, 56.0),
        full,
        PdfBlendMode::Multiply,
        2,
        PrimitiveInstance::pack_straight_rgba8(50, 210, 210, 180),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_group_pop_with_meta(qc2, 2, 1, PdfBlendMode::Normal, 0.85, gmc2, false, false);
    page.emit_group_pop_with_meta(qc, 1, 0, PdfBlendMode::Normal, 0.95, gmc, false, false);

    ParityScenario {
        name: "knockout_and_nested_knockout_groups",
        page,
        min_ssim: 0.999,
        max_mean_abs_rgba: 1.0,
    }
}

/// 5. Depth-5 nested transparency groups (mixing isolated/non-isolated/KO) + clipped `GroupPop`.
fn scenario_deep_nested_groups_and_clipped_pop(atlas: &BandCurveAtlas) -> ParityScenario {
    let (w, h) = (192u32, 192u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (circle_hdr, circle_bbox) = register_circle_slug(atlas);

    page.emit_sdf_rect(
        Affine2D::new(w as f32, 0.0, 0.0, h as f32, 0.0, 0.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(235, 240, 225, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Push circular clip BEFORE pushing nested groups -> GroupPop must be clipped!
    assert!(page.emit_clip_push(
        circle_hdr,
        circle_bbox,
        Affine2D::new(82.0, 0.0, 0.0, 82.0, 96.0, 96.0),
        full,
        false,
        1,
    ));

    let specs = [
        (true, false, PdfBlendMode::Normal, (220, 60, 60, 200)),
        (false, false, PdfBlendMode::Multiply, (60, 180, 90, 190)),
        (true, true, PdfBlendMode::Screen, (50, 100, 225, 200)),
        (false, false, PdfBlendMode::Difference, (235, 190, 40, 185)),
        (true, false, PdfBlendMode::Luminosity, (180, 50, 200, 210)),
    ];
    let mut stack = Vec::new();
    for (idx, &(iso, ko, _, (r, g, b, a))) in specs.iter().enumerate() {
        let slot = (idx + 1) as u8;
        let parent = idx as u8;
        let pad = 12.0 + (idx as f32) * 14.0;
        let b_rect = RectF32::new(pad, pad, w as f32 - pad, h as f32 - pad);
        let (q, gm) = page
            .emit_group_push_with_meta(b_rect, full, slot, parent, iso, ko, false, None, false)
            .unwrap();
        page.emit_sdf_rect(
            Affine2D::new(
                w as f32 - 2.0 * pad,
                0.0,
                0.0,
                h as f32 - 2.0 * pad,
                pad,
                pad,
            ),
            full,
            PdfBlendMode::Normal,
            slot,
            PrimitiveInstance::pack_straight_rgba8(r, g, b, a),
            false,
            1.0,
            0.0,
            false,
        );
        stack.push((q, gm, slot, parent));
    }
    for (idx, &(q, gm, slot, parent)) in stack.iter().enumerate().rev() {
        let bm = specs[idx].2;
        page.emit_group_pop_with_meta(q, slot, parent, bm, 0.88, gm, false, false);
    }
    page.emit_clip_pop(full, 1);

    ParityScenario {
        name: "deep_nested_groups_depth5_and_clipped_pop",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 6. Transparent page background (`bg_rgba8 = 0x0000_0000`) with `Normal`, `Multiply`,
///    `Screen`, and `Difference` (verifying hardware ROP `Multiply` bug is eliminated!).
fn scenario_transparent_background_blends() -> ParityScenario {
    let (w, h) = (192u32, 128u32);
    let mut page = TransducedPage::new(w, h);
    page.viewport.bg_rgba8 = 0x0000_0000; // Fully transparent!
    let full = ScissorRect::full(w, h);

    // Semi-transparent base stripe in lower half so both α=0 and α=0.5 backdrops are tested!
    page.emit_sdf_rect(
        Affine2D::new(176.0, 0.0, 0.0, 52.0, 8.0, 68.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(180, 90, 210, 128),
        false,
        1.0,
        0.0,
        false,
    );

    let blends = [
        (PdfBlendMode::Normal, (220, 60, 50, 200)),
        (PdfBlendMode::Multiply, (40, 190, 110, 210)),
        (PdfBlendMode::Screen, (50, 120, 235, 190)),
        (PdfBlendMode::Difference, (240, 200, 40, 200)),
    ];
    for (idx, &(bm, (r, g, b, a))) in blends.iter().enumerate() {
        let x = 14.0 + idx as f32 * 44.0;
        page.emit_sdf_rect(
            Affine2D::new(36.0, 0.0, 0.0, 96.0, x, 16.0),
            full,
            bm,
            0,
            PrimitiveInstance::pack_straight_rgba8(r, g, b, a),
            false,
            1.0,
            0.0,
            false,
        );
    }

    ParityScenario {
        name: "transparent_page_background_blends",
        page,
        min_ssim: 0.999,
        max_mean_abs_rgba: 1.0,
    }
}

/// 7. Soft masks (`/SMask`) with non-zero `/BC` `default_outside` on BOTH individual primitives
///    (`instance_smasks`) AND `GroupPop` (`group_metas.smask_idx`).
fn scenario_soft_masks_primitive_and_group() -> ParityScenario {
    let (w, h) = (192u32, 160u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // Light patterned background
    page.emit_sdf_rect(
        Affine2D::new(w as f32, 0.0, 0.0, h as f32, 0.0, 0.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(230, 235, 245, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Soft mask 0: horizontal alpha ramp in [20..100, 20..140], default_outside = 64 (non-zero /BC!)
    let mut alpha0 = vec![0u8; 80 * 120];
    for y in 0..120usize {
        for x in 0..80usize {
            alpha0[y * 80 + x] = ((x * 255) / 79) as u8;
        }
    }
    let sm0 = page
        .push_soft_mask(Arc::new(SoftMaskBuffer {
            x0: 20,
            y0: 20,
            width: 80,
            height: 120,
            alpha: alpha0,
            default_outside: 64,
        }))
        .unwrap();

    // Soft mask 1: radial gradient in [96..176, 20..140], default_outside = 0
    let mut alpha1 = vec![0u8; 80 * 120];
    for y in 0..120usize {
        for x in 0..80usize {
            let dx = (x as f32 - 40.0) / 40.0;
            let dy = (y as f32 - 60.0) / 60.0;
            let v = (1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0);
            alpha1[y * 80 + x] = (v * 255.0).round() as u8;
        }
    }
    let sm1 = page
        .push_soft_mask(Arc::new(SoftMaskBuffer {
            x0: 96,
            y0: 20,
            width: 80,
            height: 120,
            alpha: alpha1,
            default_outside: 0,
        }))
        .unwrap();

    // Left: per-primitive soft mask (`instance_smasks`), extends OUTSIDE sm0 bbox to test default_outside=64!
    page.active_smask_idx = Some(sm0);
    page.emit_sdf_rect(
        Affine2D::new(96.0, 0.0, 0.0, 140.0, 8.0, 10.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(220, 45, 55, 255),
        false,
        1.0,
        0.0,
        false,
    );
    page.active_smask_idx = None;

    // Right: `GroupPop` soft mask (`sm1`) on an isolated group with Luminosity blend!
    let gbox = RectF32::new(88.0, 12.0, 184.0, 148.0);
    let (q, gm) = page
        .emit_group_push_with_meta(gbox, full, 1, 0, true, false, false, Some(sm1), false)
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(88.0, 0.0, 0.0, 128.0, 92.0, 16.0),
        full,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(30, 90, 210, 240),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_group_pop_with_meta(q, 1, 0, PdfBlendMode::Multiply, 0.95, gm, true, false);

    ParityScenario {
        name: "soft_masks_primitive_and_group_pop_bc",
        page,
        min_ssim: 0.999,
        max_mean_abs_rgba: 1.0,
    }
}

/// 8. Periodic `PatternType 1` tiling patterns: axis-aligned, rotated 30°, minified Nyquist,
///    Slug-masked, and `DirectPath`-masked.
fn scenario_tiling_patterns(atlas: &BandCurveAtlas) -> ParityScenario {
    let (w, h) = (256u32, 160u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (star_hdr, _) = register_star_slug(atlas);

    // (1) Axis-aligned tiling rect
    let pat_axis = make_checker_tiling([1.0 / 16.0, 0.0, 0.0, 1.0 / 16.0, 0.0, 0.0], 16.0, 16.0);
    page.emit_tiling_pattern(
        pat_axis,
        RectF32::new(8.0, 8.0, 80.0, 76.0),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
        None,
        None,
    );

    // (2) Rotated 30° tiling rect
    let ang = std::f64::consts::FRAC_PI_6;
    let (s, c) = ang.sin_cos();
    let inv = 1.0 / 14.0;
    let pat_rot = make_checker_tiling([c * inv, s * inv, -s * inv, c * inv, 0.2, 0.3], 14.0, 14.0);
    page.emit_tiling_pattern(
        pat_rot,
        RectF32::new(90.0, 8.0, 166.0, 76.0),
        full,
        PdfBlendMode::Normal,
        0,
        0.9,
        None,
        None,
    );

    // (3) Minified sub-pixel Nyquist `avg_rgba` fallback (`cell_px < 0.5`)
    let pat_tiny = make_checker_tiling([4.0, 0.0, 0.0, 4.0, 0.0, 0.0], 0.25, 0.25);
    page.emit_tiling_pattern(
        pat_tiny,
        RectF32::new(176.0, 8.0, 248.0, 76.0),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
        None,
        None,
    );

    // (4) Slug star-masked tiling pattern
    let pat_slug = make_checker_tiling([1.0 / 10.0, 0.0, 0.0, 1.0 / 10.0, 0.0, 0.0], 10.0, 10.0);
    page.emit_tiling_pattern(
        pat_slug,
        RectF32::new(18.0, 84.0, 118.0, 154.0),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
        Some((
            star_hdr,
            Affine2D::new(34.0, 0.0, 0.0, 34.0, 68.0, 119.0),
            true,
        )),
        None,
    );

    // (5) DirectPath triangle-masked tiling pattern
    let pat_dp = make_checker_tiling([1.0 / 12.0, 0.0, 0.0, 1.0 / 12.0, 0.0, 0.0], 12.0, 12.0);
    let tri_v = vec![0u8, 1, 1, 4];
    let tri_c = vec![185.0, 86.0, 244.0, 152.0, 130.0, 152.0];
    page.emit_tiling_pattern(
        pat_dp,
        RectF32::new(128.0, 84.0, 246.0, 154.0),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
        None,
        Some((tri_v, tri_c, false)),
    );

    ParityScenario {
        name: "tiling_patterns_axis_rotated_nyquist_masked",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 9. Image parity: 4× area box downsample, `mode_flag=3` nearest, `mode_flag=2` tint,
///    adjacent seamless image strips, 1-bpp 4× downsampled + stencil mask, and `Rgba16Straight`!
fn scenario_images_parity() -> ParityScenario {
    let (w, h) = (256u32, 192u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // Light gray backdrop
    page.emit_sdf_rect(
        Affine2D::new(w as f32, 0.0, 0.0, h as f32, 0.0, 0.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(220, 224, 230, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // (1) High-res 128×128 RGBA8 image minified 4× into 32×32 (box filter!)
    let mut hi_slab = PageAlignedSlab::<u8>::zeroed(128 * 128 * 4);
    for y in 0..128usize {
        for x in 0..128usize {
            let o = (y * 128 + x) * 4;
            let checker = ((x / 2) ^ (y / 2)) & 1;
            hi_slab.as_mut_slice()[o] = if checker == 0 { 240 } else { 20 };
            hi_slab.as_mut_slice()[o + 1] = (x * 2).min(255) as u8;
            hi_slab.as_mut_slice()[o + 2] = (y * 2).min(255) as u8;
            hi_slab.as_mut_slice()[o + 3] = 255;
        }
    }
    let hi_id = page.push_image(TransducedImage::rgba8(128, 128, hi_slab));
    let hi_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, hi_id, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [128.0, 128.0, 0.0, 0.0],
        params2: [1.0; 4],
    });
    page.emit_image_quad(
        hi_id,
        hi_paint,
        Affine2D::new(32.0, 0.0, 0.0, 32.0, 12.0, 12.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    // (2) `mode_flag = 3` Form DAG nearest-neighbor (no box filter)
    let near_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, hi_id, 0, 3],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [128.0, 128.0, 0.0, 0.0],
        params2: [1.0; 4],
    });
    page.emit_image_quad(
        hi_id,
        near_paint,
        Affine2D::new(32.0, 0.0, 0.0, 32.0, 56.0, 12.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    // (3) `mode_flag = 2` tinted alpha image
    let mut tint_slab = PageAlignedSlab::<u8>::zeroed(16 * 16 * 4);
    for y in 0..16usize {
        for x in 0..16usize {
            let o = (y * 16 + x) * 4;
            let a = (((x + y) * 255) / 30) as u8;
            tint_slab.as_mut_slice()[o] = a;
            tint_slab.as_mut_slice()[o + 1] = a;
            tint_slab.as_mut_slice()[o + 2] = a;
            tint_slab.as_mut_slice()[o + 3] = a;
        }
    }
    let tint_id = page.push_image(TransducedImage::rgba8(16, 16, tint_slab));
    let tint_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, tint_id, 0, 2],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [16.0, 16.0, 0.0, 0.0],
        params2: [0.1, 0.75, 0.35, 1.0],
    });
    page.emit_image_quad(
        tint_id,
        tint_paint,
        Affine2D::new(48.0, 0.0, 0.0, 48.0, 102.0, 12.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    // (4) Adjacent seamless tiled image strips (NO seam between [164..204] and [204..244]!)
    let mut strip_slab = PageAlignedSlab::<u8>::zeroed(8 * 8 * 4);
    for px in strip_slab.as_mut_slice().as_chunks_mut::<4>().0 {
        *px = [30, 80, 190, 255];
    }
    let strip_id = page.push_image(TransducedImage::rgba8(8, 8, strip_slab));
    let strip_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, strip_id, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [8.0, 8.0, 0.0, 0.0],
        params2: [1.0; 4],
    });
    page.emit_image_quad(
        strip_id,
        strip_paint,
        Affine2D::new(40.0, 0.0, 0.0, 48.0, 164.0, 12.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );
    page.emit_image_quad(
        strip_id,
        strip_paint,
        Affine2D::new(40.0, 0.0, 0.0, 48.0, 204.0, 12.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    // (5) 1-bpp 128×128 bitplane downsampled 4× to 32×32 + stencil `/ImageMask`
    let mut bpp_slab = PageAlignedSlab::<u8>::zeroed(16 * 128);
    for y in 0..128usize {
        for bx in 0..16usize {
            bpp_slab.as_mut_slice()[y * 16 + bx] =
                if ((y / 4) + bx) & 1 == 0 { 0xCC } else { 0x33 };
        }
    }
    let bpp_id = page.push_image(TransducedImage::bilevel_1bpp(128, 128, 16, true, bpp_slab));
    let bpp_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, bpp_id, 1, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [128.0, 128.0, 1.0, 16.0],
        params2: [0.85, 0.2, 0.1, 1.0],
    });
    page.emit_image_quad(
        bpp_id,
        bpp_paint,
        Affine2D::new(32.0, 0.0, 0.0, 32.0, 12.0, 88.0),
        full,
        PdfBlendMode::Normal,
        0,
        true,
        false,
        1.0,
    );
    // Stencil mask variant (`is_stencil_mask = true`)
    page.emit_image_quad(
        bpp_id,
        bpp_paint,
        Affine2D::new(48.0, 0.0, 0.0, 48.0, 58.0, 88.0),
        full,
        PdfBlendMode::Normal,
        0,
        true,
        true,
        1.0,
    );

    // (6) Native `Rgba16Straight` (straight 16-bit RGB with low alpha gradient)
    let mut s16 = PageAlignedSlab::<u16>::zeroed(32 * 32 * 4);
    for y in 0..32usize {
        for x in 0..32usize {
            let o = (y * 32 + x) * 4;
            s16.as_mut_slice()[o] = ((x * 65535) / 31) as u16;
            s16.as_mut_slice()[o + 1] = ((y * 65535) / 31) as u16;
            s16.as_mut_slice()[o + 2] = 52000u16;
            // Low alpha [5%..95%] tests exact straight-16 preservation without 8-bit premul loss!
            s16.as_mut_slice()[o + 3] = (3276 + ((x + y) * 58000) / 62) as u16;
        }
    }
    let s16_id = page.push_image(TransducedImage::rgba16_straight(32, 32, s16));
    let s16_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, s16_id, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [32.0, 32.0, 0.0, 0.0],
        params2: [1.0; 4],
    });
    page.emit_image_quad(
        s16_id,
        s16_paint,
        Affine2D::new(96.0, 0.0, 0.0, 96.0, 132.0, 76.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        0.95,
    );

    ParityScenario {
        name: "images_box_1bpp_tint_nearest_seamless_rgba16",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 10. Micro-primitives: `shape_scale`, sub-2px round-cap discs, `ShadingQuad` bbox AA +
///     `PAINT_INDIRECT` gradients on shapes, `<4px` 8-subrow Slug & `<12px` RGSS Slug.
fn scenario_micro_primitives_and_gradients(atlas: &BandCurveAtlas) -> ParityScenario {
    let (w, h) = (224u32, 160u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (circle_hdr, circle_bbox) = register_circle_slug(atlas);

    // Axial gradient LUT + paint
    let lut_off = page.shading_colors.len() as u32;
    for i in 0..16u32 {
        let t = i as f32 / 15.0;
        page.shading_colors.push(ShadingColorEntry {
            rgba: [0.9 - 0.7 * t, 0.2 + 0.6 * t, 0.3 + 0.65 * t, 1.0],
        });
    }
    let axial_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::AXIAL, lut_off, 16, 3],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [0.0; 4],
        params2: [0.0; 4],
    });

    // (1) `ShadingQuad` with fractional device bbox (tests bbox AA!)
    page.emit_shading_quad(
        axial_paint,
        Affine2D::new(72.0, 0.0, 0.0, 52.0, 10.35, 10.65),
        RectF32::new(10.35, 10.65, 82.35, 62.65),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
    );

    // (2) Clipped Axial gradient fill (PDF `W n` + `sh` pattern) + Radial gradient `ShadingQuad`
    //     + `PAINT_INDIRECT` `PAINT_SOLID` rect
    assert!(page.emit_clip_push(
        circle_hdr,
        circle_bbox,
        Affine2D::new(28.0, 0.0, 0.0, 28.0, 128.0, 40.0),
        full,
        false,
        1,
    ));
    page.emit_shading_quad(
        axial_paint,
        Affine2D::new(56.0, 0.0, 0.0, 56.0, 100.0, 12.0),
        RectF32::new(100.0, 12.0, 156.0, 68.0),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
    );
    page.emit_clip_pop(full, 1);

    let radial_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::RADIAL, lut_off, 16, 3],
        params0: [0.35, 0.35, 0.05, 0.5],
        params1: [0.5, 0.65, 0.0, 0.0],
        params2: [0.0; 4],
    });
    page.emit_shading_quad(
        radial_paint,
        Affine2D::new(42.0, 0.0, 0.0, 42.0, 168.0, 18.0),
        RectF32::new(168.0, 18.0, 210.0, 60.0),
        full,
        PdfBlendMode::Normal,
        0,
        0.9,
    );
    let solid_indirect = page.push_paint(PaintShadingRecord {
        header: [paint_kind::SOLID, 0, 0, 0],
        params0: [0.15, 0.55, 0.35, 0.85],
        params1: [0.0; 4],
        params2: [0.0; 4],
    });
    page.emit_sdf_rect(
        Affine2D::new(36.0, 0.0, 0.0, 20.0, 12.0, 74.0),
        full,
        PdfBlendMode::Normal,
        0,
        solid_indirect,
        true,
        1.0,
        0.0,
        false,
    );

    // (3) `shape_scale` sub-pixel dash duty cycle (0.35) on SlugShape
    page.emit_slug_shape(
        circle_hdr,
        circle_bbox,
        Affine2D::new(22.0, 0.0, 0.0, 22.0, 36.0, 114.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(20, 40, 190, 255),
        false,
        false,
        1.0,
    );
    page.set_last_instance_shape_scale(0.35);

    // (4) Sub-2px zero-length round-cap discs (`len < 0.05 && hw < 2.0` -> 4×4 grid!)
    for i in 0..8u32 {
        let cx = 80.25 + (i as f32) * 9.3;
        let hw = 0.35 + (i as f32) * 0.2;
        page.emit_sdf_line_capsule(
            [cx, 96.4],
            [cx, 96.4],
            hw,
            1,
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(210, 40, 40, 255),
            false,
            1.0,
        );
    }

    // (5) Micro `<4px` (8-subrow) and `<12px` (4-tap RGSS) Slug shapes
    for i in 0..10u32 {
        let r = 1.1 + (i as f32) * 0.55; // diameter 2.2..12.1 px
        let cx = 80.0 + (i as f32) * 13.5;
        page.emit_slug_shape(
            circle_hdr,
            circle_bbox,
            Affine2D::new(r, 0.0, 0.0, r, cx, 132.0),
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(25, 25, 30, 255),
            false,
            false,
            1.0,
        );
    }

    ParityScenario {
        name: "micro_primitives_shape_scale_discs_shading_aa_slug",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// Helper building a minimal, spec-valid PDF 1.4 byte buffer with automatic `xref` offsets.
fn build_minimal_pdf(objects: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::with_capacity(objects.len());
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        let obj_num = idx + 1;
        out.extend_from_slice(format!("{obj_num} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref_pos = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// 11. End-to-end real PDF 1.4 byte stream parsed via `PdfDocument` -> `transduce_page`,
///     exercising `/SMask` (Luminosity + `/BC`), non-isolated knockout `/Form` group (`/I false /K true`),
///     `PatternType 1` tiling pattern, `W n` clip, and `B` fill+stroke!
fn scenario_e2e_pdf_full_features(atlas: &BandCurveAtlas) -> ParityScenario {
    // Object 1: Catalog
    let o1 = "<< /Type /Catalog /Pages 2 0 R >>".to_string();
    // Object 2: Pages
    let o2 = "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string();
    // Object 3: Page (200 x 160 pt)
    let o3 = concat!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 160] ",
        "/Resources << ",
        "/ExtGState << /GS_SM 5 0 R /GS_A 6 0 R >> ",
        "/XObject << /FmKO 8 0 R >> ",
        "/Pattern << /Pat1 9 0 R >> ",
        ">> /Contents 4 0 R >>"
    )
    .to_string();

    // Object 4: Page content stream
    let page_stream = concat!(
        // Colored striped backdrop
        "0.95 0.92 0.85 rg 0 0 200 160 re f\n",
        "0.2 0.5 0.85 rg 0 0 200 80 re f\n",
        // Pattern-filled clipped polygon on left
        "q /Pattern cs /Pat1 scn ",
        "10 10 m 88 18 l 80 145 l 14 135 l h W n ",
        "0 0 100 160 re f Q\n",
        // Non-isolated knockout Form XObject on middle-right
        "q 1 0 0 1 85 15 cm /FmKO Do Q\n",
        // Luminosity SoftMask applied to a bright red rounded rect + fill+stroke `B`
        "q /GS_SM gs 0.9 0.15 0.1 rg 0.1 0.1 0.2 RG 3 w ",
        "105 20 82 120 re B Q\n",
    );
    let o4 = format!(
        "<< /Length {} >>\nstream\n{page_stream}endstream",
        page_stream.len()
    );

    // Object 5: ExtGState with Luminosity /SMask + non-zero /BC [0.25 0.25 0.25]
    let o5 = "<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 7 0 R /BC [0.25 0.25 0.25] >> >>"
        .to_string();
    // Object 6: Semi-transparent ExtGState
    let o6 = "<< /Type /ExtGState /ca 0.7 /CA 0.85 /BM /Multiply >>".to_string();

    // Object 7: Soft mask Form XObject (gray ramp boxes)
    let sm_stream = concat!("0.2 g 110 25 36 110 re f\n", "0.95 g 146 25 36 110 re f\n",);
    let o7 = format!(
        "<< /Type /XObject /Subtype /Form /BBox [110 25 182 135] /Group << /Type /Group /S /Transparency /CS /DeviceRGB /I true >> /Length {} >>\nstream\n{sm_stream}endstream",
        sm_stream.len()
    );

    // Object 8: Non-isolated Knockout Form XObject (`/I false /K true`)
    let ko_stream = concat!(
        "/GS_A gs 0.95 0.65 0.1 rg 0 0 70 95 re f\n",
        "0.15 0.75 0.45 rg 20 30 70 95 re f\n",
    );
    let o8 = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 95 130] /Group << /Type /Group /S /Transparency /I false /K true >> /Resources << /ExtGState << /GS_A 6 0 R >> >> /Length {} >>\nstream\n{ko_stream}endstream",
        ko_stream.len()
    );

    // Object 9: Periodic PatternType 1 (colored tiling pattern, 12x12 pt)
    let pat_stream = concat!(
        "0.9 0.25 0.2 rg 0 0 6 6 re f\n",
        "0.15 0.45 0.85 rg 6 6 6 6 re f\n",
        "0.95 0.85 0.2 rg 0 6 6 6 re f\n",
    );
    let o9 = format!(
        "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 12 12] /XStep 12 /YStep 12 /Resources << >> /Length {} >>\nstream\n{pat_stream}endstream",
        pat_stream.len()
    );

    let pdf_bytes = build_minimal_pdf(&[o1, o2, o3, o4, o5, o6, o7, o8, o9]);
    let dec = CodecStreamDecompressor;
    let doc = PdfDocument::open_with_decompressor(&pdf_bytes, RenderLimits::default(), &dec)
        .expect("parse synthetic parity PDF");
    let page = transduce_page(&doc, 0, 72.0, atlas).expect("transduce synthetic parity PDF");

    ParityScenario {
        name: "e2e_pdf_smask_knockout_tiling_clip",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 13. Exact `i32`-winding `DirectPathF32` (opposing CW/CCW adjacent strips + 32x stacked
///     nonzero/even-odd winding) + consecutive opaque micro-SDF union coalescing.
fn scenario_exact_i32_winding_and_micro_sdf_union() -> ParityScenario {
    let (w, h) = (192u32, 160u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // (A) Left: two directly adjacent strips with OPPOSING winding (CW left [10..42], CCW right [42..74])
    //     sharing exact edge x = 42.0 — must have zero seam/bleed!
    let mut verbs = Vec::new();
    let mut coords = Vec::new();
    // CW rect [10..42, 12..68]
    verbs.extend_from_slice(&[0, 1, 1, 1, 4]);
    coords.extend_from_slice(&[10.0, 12.0, 42.0, 12.0, 42.0, 68.0, 10.0, 68.0]);
    // CCW rect [42..74, 12..68]
    verbs.extend_from_slice(&[0, 1, 1, 1, 4]);
    coords.extend_from_slice(&[42.0, 12.0, 42.0, 68.0, 74.0, 68.0, 74.0, 12.0]);
    page.emit_direct_path(
        verbs,
        coords,
        RectF32::new(8.0, 10.0, 76.0, 70.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(20, 90, 210, 255),
        false,
        1.0,
    );

    // (B) Middle: 32 identical overlapping CCW rectangles (winding = +32 -> nonzero solid, even-odd empty!)
    let mut stack_verbs = Vec::with_capacity(32 * 5);
    let mut stack_coords = Vec::with_capacity(32 * 8);
    for _ in 0..32 {
        stack_verbs.extend_from_slice(&[0, 1, 1, 1, 4]);
        stack_coords.extend_from_slice(&[88.0, 12.0, 132.0, 12.0, 132.0, 68.0, 88.0, 68.0]);
    }
    page.emit_direct_path(
        stack_verbs.clone(),
        stack_coords.clone(),
        RectF32::new(86.0, 10.0, 134.0, 70.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(220, 50, 40, 255),
        false, // nonzero -> solid red!
        1.0,
    );
    let mut eo_coords = stack_coords;
    for pair in eo_coords.as_chunks_mut::<2>().0 {
        pair[0] += 52.0; // shift right to [140..184]
    }
    page.emit_direct_path(
        stack_verbs,
        eo_coords,
        RectF32::new(138.0, 10.0, 186.0, 70.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(30, 170, 80, 255),
        true, // even-odd with winding 32 -> transparent!
        1.0,
    );

    // (C) Bottom: 24 overlapping opaque micro-SDF rects (1.6 x 1.6 px) forming a continuous bar
    //     — GPU coalesces into one nonzero DirectPathF32 without alpha-over darkening seams!
    let dark = PrimitiveInstance::pack_straight_rgba8(30, 40, 60, 255);
    for k in 0..24u32 {
        let x = 16.0 + (k as f32) * 1.1;
        let y = 96.0 + ((k % 3) as f32) * 0.9;
        page.emit_sdf_rect(
            Affine2D::new(1.6, 0.0, 0.0, 1.6, x, y),
            full,
            PdfBlendMode::Normal,
            0,
            dark,
            false,
            1.0,
            0.0,
            false,
        );
    }

    ParityScenario {
        name: "exact_i32_winding_and_micro_sdf_union",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 14. ISO 32000-1 §11.4.2 Transparent Page Group over opaque white paper (`bg_rgba8 = 0xFFFF_FFFF`):
///     `Difference` and `Screen` painted directly onto an unpainted canvas MUST blend against
///     transparent `(0,0,0,0)` (yielding the source color, NOT `1 - C` or white!), and ONLY
///     blend against earlier painted content where `α > 0`!
fn scenario_transparent_page_group_over_white_paper() -> ParityScenario {
    let (w, h) = (192u32, 128u32);
    let mut page = TransducedPage::new(w, h);
    page.viewport.bg_rgba8 = 0xFFFF_FFFF; // Opaque white paper!
    let full = ScissorRect::full(w, h);

    // Painted blue band in lower half only `[0..192, 64..128]` (upper half stays unpainted!)
    page.emit_sdf_rect(
        Affine2D::new(192.0, 0.0, 0.0, 64.0, 0.0, 64.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(40, 100, 210, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Left: `Difference` orange rect straddling unpainted top AND painted blue bottom
    page.emit_sdf_rect(
        Affine2D::new(64.0, 0.0, 0.0, 96.0, 16.0, 16.0),
        full,
        PdfBlendMode::Difference,
        0,
        PrimitiveInstance::pack_straight_rgba8(230, 130, 30, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Right: `Screen` crimson rect straddling unpainted top AND painted blue bottom
    page.emit_sdf_rect(
        Affine2D::new(64.0, 0.0, 0.0, 96.0, 108.0, 16.0),
        full,
        PdfBlendMode::Screen,
        0,
        PrimitiveInstance::pack_straight_rgba8(200, 40, 70, 255),
        false,
        1.0,
        0.0,
        false,
    );

    ParityScenario {
        name: "transparent_page_group_diff_screen_over_white",
        page,
        min_ssim: 0.999,
        max_mean_abs_rgba: 1.0,
    }
}

/// 15. Fractional-pixel downsampled `ImageQuad` border coverage AND oversized `20000×4` strip
///     image exceeding GPU `max_tex_dim` (verifying automatic host area-box downsampling parity).
fn scenario_downsampled_image_border_and_oversized_strip() -> ParityScenario {
    let (w, h) = (160u32, 128u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // (A) 256×256 bordered gradient image drawn into fractional 64.27 × 48.38 box (downsampled > 4×)
    let mut img_slab = PageAlignedSlab::<u8>::zeroed(256 * 256 * 4);
    let rgba = img_slab.as_mut_slice();
    for y in 0..256usize {
        for x in 0..256usize {
            let o = (y * 256 + x) * 4;
            rgba[o] = (x as u8).saturating_add(20);
            rgba[o + 1] = (y as u8).saturating_add(10);
            rgba[o + 2] = 160;
            // A one-texel rule can fall entirely beyond the last centered filter box.
            if x == 0 || y == 255 {
                rgba[o..o + 3].fill(0);
            }
            rgba[o + 3] = 255;
        }
    }
    let img_id = page.push_image(TransducedImage::rgba8(256, 256, img_slab));
    let img_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, img_id, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [256.0, 256.0, 0.0, 0.0],
        params2: [1.0; 4],
    });
    page.emit_image_quad(
        img_id,
        img_paint,
        Affine2D::new(64.27, 0.0, 0.0, 48.38, 12.35, 14.38),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    // (B) Oversized 20000×4 strip image (exceeds 8192 & 16384 GPU texture limits!)
    let sw = 20_000u32;
    let sh = 4u32;
    let mut strip_slab = PageAlignedSlab::<u8>::zeroed((sw * sh * 4) as usize);
    let strip = strip_slab.as_mut_slice();
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            let o = (y * sw as usize + x) * 4;
            let t = (x * 255) / sw as usize;
            strip[o] = t as u8;
            strip[o + 1] = (255 - t) as u8;
            strip[o + 2] = 110;
            strip[o + 3] = 255;
        }
    }
    let strip_id = page.push_image(TransducedImage::rgba8(sw, sh, strip_slab));
    let strip_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, strip_id, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [sw as f32, sh as f32, 0.0, 0.0],
        params2: [1.0; 4],
    });
    page.emit_image_quad(
        strip_id,
        strip_paint,
        Affine2D::new(136.0, 0.0, 0.0, 32.0, 12.0, 80.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    ParityScenario {
        name: "downsampled_image_border_and_oversized_strip",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// 16. Command-buffer / encoder chunking stress: 160 sequential clip+group passes (> 128-pass
///     chunk threshold on Metal, Vulkan, and WGPU!) verifying bit-exact multi-chunk continuity.
fn scenario_chunked_passes_stress(atlas: &BandCurveAtlas) -> ParityScenario {
    let (w, h) = (128u32, 128u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (circle_hdr, circle_bbox) = register_circle_slug(atlas);

    for k in 0..160u32 {
        let gx = ((k % 16) as f32) * 8.0;
        let gy = ((k / 16) as f32) * 12.0;
        assert!(page.emit_clip_push(
            circle_hdr,
            circle_bbox,
            Affine2D::new(5.0, 0.0, 0.0, 5.0, gx + 4.0, gy + 6.0),
            full,
            false,
            1,
        ));
        let b = RectF32::new(gx, gy, gx + 8.0, gy + 12.0);
        let (q, gm) = page
            .emit_group_push_with_meta(b, full, 1, 0, true, false, false, None, false)
            .unwrap();
        page.emit_sdf_rect(
            Affine2D::new(8.0, 0.0, 0.0, 12.0, gx, gy),
            full,
            PdfBlendMode::Normal,
            1,
            PrimitiveInstance::pack_straight_rgba8(
                ((k * 17) & 255) as u8,
                ((k * 37) & 255) as u8,
                ((k * 73) & 255) as u8,
                220,
            ),
            false,
            1.0,
            0.0,
            false,
        );
        page.emit_group_pop_with_meta(q, 1, 0, PdfBlendMode::Normal, 0.9, gm, false, false);
        page.emit_clip_pop(full, 1);
    }

    ParityScenario {
        name: "chunked_passes_stress_160_clip_groups",
        page,
        min_ssim: 0.998,
        max_mean_abs_rgba: 1.5,
    }
}

/// Build ALL 16 cross-backend parity scenarios covering every CPU renderer capability.
pub fn build_all_parity_scenarios(atlas: &BandCurveAtlas) -> Vec<ParityScenario> {
    let (dp_normal, dp_zoom) = scenario_direct_path_f32();
    vec![
        dp_normal,
        dp_zoom,
        scenario_clips_f32_direct_intersect_depth5(atlas),
        scenario_non_isolated_groups(),
        scenario_knockout_and_nested_knockout(),
        scenario_deep_nested_groups_and_clipped_pop(atlas),
        scenario_transparent_background_blends(),
        scenario_soft_masks_primitive_and_group(),
        scenario_tiling_patterns(atlas),
        scenario_images_parity(),
        scenario_micro_primitives_and_gradients(atlas),
        scenario_e2e_pdf_full_features(atlas),
        scenario_exact_i32_winding_and_micro_sdf_union(),
        scenario_transparent_page_group_over_white_paper(),
        scenario_downsampled_image_border_and_oversized_strip(),
        scenario_chunked_passes_stress(atlas),
    ]
}

/// Build a 300×300 rich multi-feature scene designed to test GPU viewport tiling (`max_tile_dim = 128`)
/// seamlessly spanning tile boundaries across clips, groups, direct paths, soft masks, and patterns.
pub fn build_oversized_tiling_scenario(atlas: &BandCurveAtlas) -> TransducedPage {
    let (w, h) = (300u32, 300u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (circle_hdr, circle_bbox) = register_circle_slug(atlas);

    // Striped background crossing tile boundaries at x=128, 256 and y=128, 256
    for i in 0..6u32 {
        let c = if (i & 1) == 0 {
            (235, 238, 245)
        } else {
            (210, 220, 235)
        };
        page.emit_sdf_rect(
            Affine2D::new(50.0, 0.0, 0.0, 300.0, i as f32 * 50.0, 0.0),
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(c.0, c.1, c.2, 255),
            false,
            1.0,
            0.0,
            false,
        );
    }

    // Large DirectPath crossing all 4 inner tile borders
    let verbs = vec![0u8, 3, 3, 3, 3, 4];
    let k = 0.552_284_7_f32;
    let (cx, cy, r) = (150.0f32, 150.0f32, 118.0f32);
    let coords = vec![
        cx + r,
        cy,
        cx + r,
        cy + r * k,
        cx + r * k,
        cy + r,
        cx,
        cy + r,
        cx - r * k,
        cy + r,
        cx - r,
        cy + r * k,
        cx - r,
        cy,
        cx - r,
        cy - r * k,
        cx - r * k,
        cy - r,
        cx,
        cy - r,
        cx + r * k,
        cy - r,
        cx + r,
        cy - r * k,
        cx + r,
        cy,
    ];
    page.emit_direct_path(
        verbs,
        coords,
        RectF32::new(28.0, 28.0, 272.0, 272.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(215, 70, 55, 210),
        false,
        1.0,
    );

    // Tiling pattern spanning x=128 and y=128 seams
    let pat = make_checker_tiling([1.0 / 18.0, 0.0, 0.0, 1.0 / 18.0, 0.0, 0.0], 18.0, 18.0);
    page.emit_tiling_pattern(
        pat,
        RectF32::new(80.0, 80.0, 220.0, 220.0),
        full,
        PdfBlendMode::Normal,
        0,
        0.75,
        None,
        None,
    );

    // Soft-masked non-isolated group straddling x=128, y=128
    let mut sm_a = vec![0u8; 140 * 140];
    for y in 0..140usize {
        for x in 0..140usize {
            sm_a[y * 140 + x] = (((x + y) * 255) / 278) as u8;
        }
    }
    let sm = page
        .push_soft_mask(Arc::new(SoftMaskBuffer {
            x0: 80,
            y0: 80,
            width: 140,
            height: 140,
            alpha: sm_a,
            default_outside: 32,
        }))
        .unwrap();
    let gbox = RectF32::new(60.0, 60.0, 260.0, 260.0);
    let (q, gm) = page
        .emit_group_push_with_meta(gbox, full, 1, 0, false, false, false, Some(sm), false)
        .unwrap();
    page.emit_slug_shape(
        circle_hdr,
        circle_bbox,
        Affine2D::new(85.0, 0.0, 0.0, 85.0, 150.0, 150.0),
        full,
        PdfBlendMode::Multiply,
        1,
        PrimitiveInstance::pack_straight_rgba8(40, 150, 230, 220),
        false,
        false,
        1.0,
    );
    page.emit_group_pop_with_meta(q, 1, 0, PdfBlendMode::Normal, 0.9, gm, true, false);

    page
}
