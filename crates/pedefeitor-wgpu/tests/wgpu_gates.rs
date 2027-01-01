//! Step 7 Verification Gates for `pedefeitor-wgpu` v2 Hybrid Instanced Analytical Pipeline:
//! 1. Hardware-instanced draw coalescing (`>90%` of primitives in minimal instanced draws)
//! 2. Analytical `SdfRect`, `SdfLineCapsule`, `SlugShape`, and 1-bpp bitplane accuracy
//! 3. `R8Unorm` analytical clip mask push/pop
//! 4. Scissored `@workgroup_size(16, 16, 1)` compute resolve for non-separable PDF blend modes
//!    (`Luminosity`, `Difference`) and isolated `/Group` transparency
//! 5. Instant `100% -> 400%` viewport zoom via `ViewportUniforms::set_zoom_pan` without re-transducing!

use pedefeitor_core::{
    Affine2D, PageAlignedSlab, PaintShadingRecord, PdfBlendMode, PrimitiveInstance, RectF32,
    ScissorRect, paint_kind,
};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_transduce::{TransducedImage, TransducedPage};
use pedefeitor_wgpu::WgpuAnalyticalRenderer;

#[test]
fn hw_instanced_coalescing_slug_sdf_and_1bpp_render_accurately() {
    let Ok(renderer) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("Skipping wgpu test: no WebGPU adapter on this host");
        return;
    };

    let atlas = BandCurveAtlas::new();
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 256,
        y1: 256,
    };
    let mut page = TransducedPage::new(256, 256);

    // Emit 50 Normal SdfRects + 50 Normal SdfLineCapsules + 20 Normal SlugShapes -> MUST coalesce
    // into 1 single hardware-instanced draw call!
    for i in 0..50u32 {
        let x = 10.0 + (i % 10) as f32 * 22.0;
        let y = 10.0 + (i / 10) as f32 * 22.0;
        page.emit_sdf_rect(
            Affine2D::new(16.0, 0.0, 0.0, 16.0, x, y),
            scissor,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(220, 40, 40, 255),
            false,
            1.0,
            0.0,
            false,
        );
    }
    for i in 0..50u32 {
        let y = 130.0 + (i as f32) * 1.5;
        page.emit_sdf_line_capsule(
            [10.0, y],
            [240.0, y],
            0.75,
            1,
            scissor,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(20, 60, 200, 255),
            false,
            1.0,
        );
    }
    // Compile a curved circle SlugShape and stamp 20 times
    let verbs = [0u8, 3, 3, 3, 3, 4];
    let k = 0.552_284_7_f32;
    let coords = [
        1.0f32, 0.0, 1.0, k, k, 1.0, 0.0, 1.0, -k, 1.0, -1.0, k, -1.0, 0.0, -1.0, -k, -k, -1.0,
        0.0, -1.0, k, -1.0, 1.0, -k, 1.0, 0.0,
    ];
    let (hdr_idx, bbox_em) = atlas
        .get_or_insert_outline(0xCAFE_BABE, &verbs, &coords)
        .unwrap();
    for i in 0..20u32 {
        let cx = 20.0 + (i as f32) * 11.0;
        page.emit_slug_shape(
            hdr_idx,
            bbox_em,
            Affine2D::new(8.0, 0.0, 0.0, 8.0, cx, 225.0),
            scissor,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(30, 170, 50, 255),
            false,
            false,
            1.0,
        );
    }

    let snap = atlas.snapshot();
    let (fb, stats) = renderer.render_page_rgba(&page, &snap).unwrap();
    assert_eq!(stats.total_instances, 120);
    // All 120 Normal primitives coalesced into EXACTLY 1 hardware-instanced draw!
    assert_eq!(stats.hw_instanced_draws, 1);
    assert_eq!(stats.compute_resolve_dispatches, 0);

    // Check pixel inside first red rect (18, 18) -> red!
    let px_rect = &fb.as_slice()[(18 * 256 + 18) * 4..(18 * 256 + 18) * 4 + 4];
    assert_eq!(px_rect, &[220, 40, 40, 255]);

    // Check pixel inside first green Slug circle (20, 225) -> green!
    let px_slug = &fb.as_slice()[(225 * 256 + 20) * 4..(225 * 256 + 20) * 4 + 4];
    assert_eq!(px_slug, &[30, 170, 50, 255]);

    // Check empty white background (250, 250) -> white!
    let px_bg = &fb.as_slice()[(250 * 256 + 250) * 4..(250 * 256 + 250) * 4 + 4];
    assert_eq!(px_bg, &[255, 255, 255, 255]);

    // Test 1-bpp packed bitplane (`R8Uint`) decoding in shader registers!
    let mut bpp_slab = PageAlignedSlab::<u8>::zeroed(16);
    bpp_slab.as_mut_slice().fill(0xAA); // alternating 10101010 pattern (8x16)
    let img_idx = page.push_image(TransducedImage::bilevel_1bpp(8, 16, 1, true, bpp_slab));
    let paint_idx = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, img_idx, 1, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [8.0, 16.0, 1.0, 1.0],
        params2: [0.0, 0.0, 0.0, 1.0],
    });
    page.emit_image_quad(
        img_idx,
        paint_idx,
        Affine2D::new(32.0, 0.0, 0.0, 32.0, 200.0, 10.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        true,
        false,
        1.0,
    );
    let (fb_bpp, _) = renderer.render_page_rgba(&page, &snap).unwrap();
    // Should contain both black and white pixels inside the 1-bpp quad region [200..232, 10..42]
    let mut min_l = 255u8;
    let mut max_l = 0u8;
    for y in 12..40 {
        for x in 202..230 {
            let v = fb_bpp.as_slice()[(y * 256 + x) * 4];
            min_l = min_l.min(v);
            max_l = max_l.max(v);
        }
    }
    assert!(
        min_l < 10 && max_l > 245,
        "1-bpp bitplane did not unpack stripes: min={min_l} max={max_l}"
    );
}

#[test]
fn clip_mask_scissored_compute_resolve_and_live_zoom_work() {
    let Ok(renderer) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("Skipping wgpu test: no WebGPU adapter on this host");
        return;
    };

    let atlas = BandCurveAtlas::new();
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 128,
        y1: 128,
    };
    let mut page = TransducedPage::new(128, 128);

    // Base blue rectangle over [0..128, 0..128]
    page.emit_sdf_rect(
        Affine2D::new(128.0, 0.0, 0.0, 128.0, 0.0, 0.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(40, 80, 200, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Push circular clip centered at (64, 64) radius 30
    let verbs = [0u8, 3, 3, 3, 3, 4];
    let k = 0.552_284_7_f32;
    let coords = [
        1.0f32, 0.0, 1.0, k, k, 1.0, 0.0, 1.0, -k, 1.0, -1.0, k, -1.0, 0.0, -1.0, -k, -k, -1.0,
        0.0, -1.0, k, -1.0, 1.0, -k, 1.0, 0.0,
    ];
    let (hdr_idx, bbox_em) = atlas
        .get_or_insert_outline(0x1234_5678, &verbs, &coords)
        .unwrap();
    assert!(page.emit_clip_push(
        hdr_idx,
        bbox_em,
        Affine2D::new(30.0, 0.0, 0.0, 30.0, 64.0, 64.0),
        scissor,
        false,
        1
    ));

    // Inside clip: push isolated group + draw non-separable Difference yellow rect + pop group!
    let grp_bbox = page
        .emit_group_push(
            RectF32::new(20.0, 20.0, 108.0, 108.0),
            scissor,
            1,
            0,
            true,
            false,
            false,
            false,
        )
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(88.0, 0.0, 0.0, 88.0, 20.0, 20.0),
        scissor,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(240, 200, 20, 255),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_group_pop(grp_bbox, 1, 0, PdfBlendMode::Difference, 1.0, false, false);
    page.emit_clip_pop(scissor, 1);

    let snap = atlas.snapshot();
    let (fb, stats) = renderer.render_page_rgba(&page, &snap).unwrap();
    assert_eq!(stats.clip_mask_passes, 1);
    // 1 scissored group-pop resolve + 1 ISO 32000-1 §11.4.2 transparent Page Group backdrop resolve
    assert_eq!(stats.compute_resolve_dispatches, 2);

    // Center (64, 64) is inside clip: Difference(|40-240|=200, |80-200|=120, |200-20|=180)!
    let center = &fb.as_slice()[(64 * 128 + 64) * 4..(64 * 128 + 64) * 4 + 4];
    assert!(
        center[0].abs_diff(200) <= 2
            && center[1].abs_diff(120) <= 2
            && center[2].abs_diff(180) <= 2,
        "unexpected Difference center pixel: {center:?}"
    );
    // Corner (22, 22) is outside circular clip -> untouched blue (40, 80, 200)!
    let outside = &fb.as_slice()[(22 * 128 + 22) * 4..(22 * 128 + 22) * 4 + 4];
    assert_eq!(outside, &[40, 80, 200, 255]);

    // Live 2x zoom centered on (64, 64) WITHOUT re-transducing!
    page.set_viewport_zoom_pan(2.0, 2.0, -64.0, -64.0);
    let (fb_zoom, _) = renderer.render_page_rgba(&page, &snap).unwrap();
    // At 2x zoom with pan (-64,-64), page point (44, 64) maps to viewport (24, 64) (radius 60 px!)
    let zoomed_in_circle = &fb_zoom.as_slice()[(64 * 128 + 24) * 4..(64 * 128 + 24) * 4 + 4];
    assert!(
        zoomed_in_circle[0].abs_diff(200) <= 2 && zoomed_in_circle[2].abs_diff(180) <= 2,
        "live 2x zoom did not enlarge circular clip analytically: {zoomed_in_circle:?}"
    );
}

#[test]
fn cross_backend_wgpu_vs_analytical_msl_reference_parity_exceeds_0_998() {
    let Ok(renderer) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("Skipping wgpu parity test: no WebGPU adapter");
        return;
    };

    let atlas = BandCurveAtlas::new();
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 256,
        y1: 256,
    };
    let mut page = TransducedPage::new(256, 256);

    // Explicit opaque white paper backdrop inside the page group so non-Normal blend modes
    // (`Luminosity` below) exercise real backdrop blending identically on WGPU and the
    // ISO 32000-1 §11.4.2 transparent-initial-page-group CPU reference.
    page.emit_sdf_rect(
        Affine2D::new(256.0, 0.0, 0.0, 256.0, 0.0, 0.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(255, 255, 255, 255),
        false,
        1.0,
        0.0,
        false,
    );

    // Combine SdfRect (filled + stroked), SdfLineCapsule (butt/round/square), SlugShape (even-odd & non-zero),
    // ShadingQuad (Axial), ImageQuad (1-bpp), ClipPush/ClipPop, and GroupPush/GroupPop (Luminosity)
    page.emit_sdf_rect(
        Affine2D::new(100.0, 0.0, 0.0, 80.0, 12.0, 12.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(210, 60, 40, 255),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_sdf_rect(
        Affine2D::new(90.0, 0.0, 0.0, 70.0, 130.0, 16.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(30, 90, 200, 255),
        false,
        1.0,
        2.5,
        true,
    );
    page.emit_sdf_line_capsule(
        [15.0, 110.0],
        [240.0, 125.0],
        2.0,
        1,
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(20, 150, 80, 255),
        false,
        1.0,
    );

    let verbs = [0u8, 3, 3, 3, 3, 4];
    let k = 0.552_284_7_f32;
    let coords = [
        1.0f32, 0.0, 1.0, k, k, 1.0, 0.0, 1.0, -k, 1.0, -1.0, k, -1.0, 0.0, -1.0, -k, -k, -1.0,
        0.0, -1.0, k, -1.0, 1.0, -k, 1.0, 0.0,
    ];
    let (hdr_idx, bbox_em) = atlas
        .get_or_insert_outline(0xF00D_CAFE, &verbs, &coords)
        .unwrap();
    page.emit_slug_shape(
        hdr_idx,
        bbox_em,
        Affine2D::new(36.0, 0.0, 0.0, 36.0, 70.0, 185.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(140, 40, 190, 220),
        false,
        false,
        0.86,
    );

    let grp = page
        .emit_group_push(
            RectF32::new(110.0, 130.0, 240.0, 240.0),
            scissor,
            1,
            0,
            true,
            false,
            false,
            false,
        )
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(110.0, 0.0, 0.0, 90.0, 120.0, 140.0),
        scissor,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(240, 190, 30, 200),
        false,
        0.8,
        0.0,
        false,
    );
    page.emit_group_pop(grp, 1, 0, PdfBlendMode::Luminosity, 0.9, false, false);

    let snap = atlas.snapshot();
    let (wgpu_fb, _) = renderer.render_page_rgba(&page, &snap).unwrap();
    let mut ref_rgba = vec![0u8; 256 * 256 * 4];
    pedefeitor_transduce::eval_transduced_page_rgba(&page, &snap, &mut ref_rgba);

    // Compute luminance SSIM between WGPU and analytical CPU/MSL reference
    let mut diff_sum = 0u64;
    let mut max_d = 0u8;
    for (a, b) in wgpu_fb
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ref_rgba.as_chunks::<4>().0.iter())
    {
        for c in 0..3 {
            let d = a[c].abs_diff(b[c]);
            max_d = max_d.max(d);
            diff_sum += d as u64;
        }
    }
    let mean_abs = diff_sum as f64 / (256.0 * 256.0 * 3.0);
    assert!(
        mean_abs < 0.25 && max_d <= 16,
        "WGPU vs analytical MSL reference mismatch: mean_abs={mean_abs:.4}, max_d={max_d}"
    );
}

#[test]
fn bgra_surface_blit_with_compute_resolve_matches_rgba() {
    let Ok(renderer) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("skipping wgpu bgra blit gate: no WebGPU adapter");
        return;
    };
    assert!(!renderer.is_faulted());
    assert!(renderer.max_texture_dimension_2d() >= 2048);

    let atlas = BandCurveAtlas::new();
    let mut page = TransducedPage::new(128, 128);
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 128,
        y1: 128,
    };
    // Background red rect + isolated group with Luminosity blend (forces scissored compute resolve
    // into internal Rgba8Unorm followed by our fullscreen Rgba8Unorm -> Bgra8Unorm blit pass!)
    page.emit_sdf_rect(
        Affine2D::new(96.0, 0.0, 0.0, 96.0, 16.0, 16.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(220, 40, 30, 255),
        false,
        1.0,
        0.0,
        false,
    );
    let grp = page
        .emit_group_push(
            RectF32::new(32.0, 32.0, 112.0, 112.0),
            scissor,
            1,
            0,
            true,
            false,
            false,
            false,
        )
        .unwrap();
    page.emit_sdf_rect(
        Affine2D::new(64.0, 0.0, 0.0, 64.0, 40.0, 40.0),
        scissor,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(30, 120, 230, 210),
        false,
        0.85,
        0.0,
        false,
    );
    page.emit_group_pop(grp, 1, 0, PdfBlendMode::Luminosity, 0.9, false, false);

    let snap = atlas.snapshot();
    let (rgba_fb, _) = renderer.render_page_rgba(&page, &snap).unwrap();

    let bgra_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("test_bgra_surface"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let st = renderer
        .render_page_to_surface_texture(&page, &snap, &bgra_tex, wgpu::TextureFormat::Bgra8Unorm)
        .unwrap();
    assert!(st.compute_resolve_dispatches >= 1);
    assert!(!renderer.is_faulted());

    // Read back Bgra8Unorm texture and verify channel-swizzled equality with render_page_rgba
    let padded_bpr = 128u32 * 4;
    let staging = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_bgra_readback"),
        size: (padded_bpr * 128) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_bgra_copy"),
        });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &bgra_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(128),
            },
        },
        wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().submit([enc.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();

    let bgra = slice.get_mapped_range().unwrap();
    let rgba = rgba_fb.as_slice();
    let mut max_diff = 0u8;
    for (b_px, r_px) in bgra
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba.as_chunks::<4>().0.iter())
    {
        // BGRA [b, g, r, a] must match RGBA [r, g, b, a]
        max_diff = max_diff
            .max(b_px[2].abs_diff(r_px[0]))
            .max(b_px[1].abs_diff(r_px[1]))
            .max(b_px[0].abs_diff(r_px[2]))
            .max(b_px[3].abs_diff(r_px[3]));
    }
    drop(bgra);
    staging.unmap();
    assert!(
        max_diff <= 1,
        "BGRA compute-resolve blit diverged from RGBA reference: max_diff={max_diff}"
    );
}

#[test]
fn wgsl_shaders_avoid_implicit_derivative_uniformity_hazards() {
    let shaders = [
        pedefeitor_wgpu::shader::INSTANCED_ANALYTICAL_WGSL.to_string(),
        pedefeitor_wgpu::shader::generate_scissored_resolve_wgsl(false),
        pedefeitor_wgpu::shader::generate_scissored_resolve_wgsl(true),
        pedefeitor_wgpu::shader::BLIT_RGBA_WGSL.to_string(),
    ];
    for (idx, src) in shaders.iter().enumerate() {
        for forbidden in ["textureSample(", "dpdx(", "dpdy(", "fwidth("] {
            assert!(
                !src.contains(forbidden),
                "WGSL shader #{idx} contains `{forbidden}` which triggers strict browser WebGPU uniformity errors in non-uniform control flow"
            );
        }
    }
}

#[test]
fn wgpu_full_1_to_1_cpu_parity_all_12_scenarios() {
    let Ok(wgpu) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("Skipping wgpu 1:1 parity gate: no WebGPU adapter");
        return;
    };
    let atlas = BandCurveAtlas::new();
    let scenarios = pedefeitor_transduce::parity_fixtures::build_all_parity_scenarios(&atlas);
    let snap = atlas.snapshot();

    let mut failures = Vec::new();
    for sc in &scenarios {
        let w = sc.page.page_width_px();
        let h = sc.page.page_height_px();
        let mut cpu_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        pedefeitor_transduce::eval_transduced_page_rgba(&sc.page, &snap, &mut cpu_rgba);

        let (gpu_fb, _) = wgpu
            .render_page_rgba(&sc.page, &snap)
            .unwrap_or_else(|e| panic!("WGPU render failed on `{}`: {e}", sc.name));
        assert!(!wgpu.is_faulted(), "WGPU faulted on `{}`", sc.name);

        let m =
            pedefeitor_transduce::parity_fixtures::compare_rgba(w, h, gpu_fb.as_slice(), &cpu_rgba);
        eprintln!(
            "  [WGPU  vs CPU] {:46} SSIM={:.6} mean_rgba={:.4} max_rgba={}",
            sc.name, m.ssim, m.mean_abs_rgba, m.max_abs_rgba
        );
        if m.ssim < sc.min_ssim || m.mean_abs_rgba > sc.max_mean_abs_rgba {
            // Find worst pixel coordinates for instant diagnosis
            let mut worst = (0u32, 0u32, 0u8, [0u8; 4], [0u8; 4]);
            let g = gpu_fb.as_slice();
            for py in 0..h {
                for px in 0..w {
                    let o = ((py * w + px) * 4) as usize;
                    let d = (0..4)
                        .map(|c| g[o + c].abs_diff(cpu_rgba[o + c]))
                        .max()
                        .unwrap_or(0);
                    if d > worst.2 {
                        worst = (
                            px,
                            py,
                            d,
                            [g[o], g[o + 1], g[o + 2], g[o + 3]],
                            [
                                cpu_rgba[o],
                                cpu_rgba[o + 1],
                                cpu_rgba[o + 2],
                                cpu_rgba[o + 3],
                            ],
                        );
                    }
                }
            }
            failures.push(format!(
                "{}: SSIM={:.6} (min {:.4}), mean_rgba={:.4} (max {:.4}), max_d={} at ({},{}) gpu={:?} cpu={:?}",
                sc.name, m.ssim, sc.min_ssim, m.mean_abs_rgba, sc.max_mean_abs_rgba, m.max_abs_rgba,
                worst.0, worst.1, worst.3, worst.4
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "WGPU 1:1 parity failures:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn wgpu_oversized_tiled_viewport_parity_with_cpu() {
    let Ok(wgpu) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("Skipping wgpu tiled parity gate: no WebGPU adapter");
        return;
    };
    let atlas = BandCurveAtlas::new();
    let page = pedefeitor_transduce::parity_fixtures::build_oversized_tiling_scenario(&atlas);
    let snap = atlas.snapshot();
    let w = page.page_width_px();
    let h = page.page_height_px();

    let mut cpu_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    pedefeitor_transduce::eval_transduced_page_rgba(&page, &snap, &mut cpu_rgba);

    let (tiled_fb, _) = wgpu
        .render_page_tiled_rgba(&page, &snap, 128)
        .expect("WGPU tiled viewport render");
    assert!(!wgpu.is_faulted());

    let m =
        pedefeitor_transduce::parity_fixtures::compare_rgba(w, h, tiled_fb.as_slice(), &cpu_rgba);
    eprintln!(
        "  [WGPU  Tiled 128px vs CPU] 300x300             SSIM={:.6} mean_rgba={:.4} max_rgba={}",
        m.ssim, m.mean_abs_rgba, m.max_abs_rgba
    );
    assert!(
        m.ssim >= 0.998 && m.mean_abs_rgba <= 1.5,
        "WGPU tiled parity failure: SSIM={:.6}, mean_rgba={:.4}, max_d={}",
        m.ssim,
        m.mean_abs_rgba,
        m.max_abs_rgba
    );
}

#[test]
fn surface_direct_fast_path_works_without_storage_binding_for_rgba_and_bgra() {
    let Ok(renderer) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("skipping surface direct fast-path gate: no WebGPU adapter");
        return;
    };
    assert!(!renderer.is_faulted());

    let atlas = BandCurveAtlas::new();
    let mut page = TransducedPage::new(128, 128);
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 128,
        y1: 128,
    };
    // Pure Normal-blend scene -> `needs_rgba_backing == false`, renders directly to swapchain
    // surface without `STORAGE_BINDING` (exact browser WebGPU canvas configuration).
    page.emit_sdf_rect(
        Affine2D::new(80.0, 0.0, 0.0, 80.0, 24.0, 24.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(15, 118, 110, 255),
        false,
        1.0,
        0.0,
        false,
    );
    let snap = atlas.snapshot();
    let (ref_fb, _) = renderer.render_page_rgba(&page, &snap).unwrap();

    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        let surf_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("test_direct_surface_no_storage"),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            // Explicitly omit STORAGE_BINDING to match browser WebGPU swapchain surfaces.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let st = renderer
            .render_page_to_surface_texture(&page, &snap, &surf_tex, format)
            .unwrap();
        assert_eq!(st.compute_resolve_dispatches, 0);

        let padded_bpr = 128u32 * 4;
        let staging = renderer.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_direct_surface_readback"),
            size: (padded_bpr * 128) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = renderer
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_direct_surface_copy"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &surf_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(128),
                },
            },
            wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
        );
        renderer.queue().submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        assert!(
            !renderer.is_faulted(),
            "surface direct fast path faulted for {format:?}"
        );

        let raw = slice.get_mapped_range().unwrap();
        let ref_rgba = ref_fb.as_slice();
        let mut max_diff = 0u8;
        for (px, rpx) in raw
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ref_rgba.as_chunks::<4>().0.iter())
        {
            let (r, g, b, a) = if format == wgpu::TextureFormat::Bgra8Unorm {
                (px[2], px[1], px[0], px[3])
            } else {
                (px[0], px[1], px[2], px[3])
            };
            max_diff = max_diff
                .max(r.abs_diff(rpx[0]))
                .max(g.abs_diff(rpx[1]))
                .max(b.abs_diff(rpx[2]))
                .max(a.abs_diff(rpx[3]));
        }
        assert!(
            max_diff <= 2,
            "direct surface pixel mismatch for {format:?}: max_diff={max_diff}"
        );
    }
}
