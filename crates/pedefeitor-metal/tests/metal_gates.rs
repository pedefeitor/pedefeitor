//! Hardware Verification Gates for `pedefeitor-metal` (`Apple7` Single-Pass TBDR Backend).
//!
//! Exercises the real Apple Silicon Metal pipeline end-to-end:
//! 1. Device probe, hardware-instanced draw coalescing (`1` draw call for 120 primitives),
//!    hardware GPU timestamp harvesting (`gpu_hw_exec_ns`), Slug/SDF accuracy, and 1-bpp R8Uint.
//! 2. On-chip `[[raster_order_group(0)]]` TBDR clip push/pop + `CLIP_INTERSECT`, isolated
//!    transparency group with non-separable `Difference` blend mode, and live 2× analytical zoom.
//! 3. Cross-backend pixel parity against both `pedefeitor-wgpu` and the analytical CPU reference.
//! 4. Zero-copy `DLPack` (`kDLMetal`) tensor export and `'BGRA'` `IOSurface` Metal texture binding.

#![cfg(all(target_os = "macos", feature = "metal-apple7"))]

use objc2_metal::{MTLPixelFormat, MTLTexture};
use pedefeitor_core::{
    Affine2D, DARWIN_VM_PAGE_SIZE, PageAlignedSlab, PaintShadingRecord, PdfBlendMode,
    PrimitiveInstance, RectF32, ScissorRect, paint_kind,
};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_metal::{
    APPLE7_TILE_SRAM_LIMIT, Apple7MetalRenderer, DLDataType, DLDeviceType, probe_apple7_device,
};
use pedefeitor_transduce::{TransducedImage, TransducedPage};
use pedefeitor_wgpu::WgpuAnalyticalRenderer;

fn init_metal_or_skip() -> Option<Apple7MetalRenderer> {
    match Apple7MetalRenderer::new() {
        Ok(r) => Some(r),
        Err(e) => {
            let msg = format!("{e}");
            if msg.contains("MSL compilation failed")
                || msg.contains("pipeline")
                || msg.contains("function")
            {
                panic!("Metal GPU is available but shader/pipeline init failed: {msg}");
            }
            eprintln!("Skipping Metal hardware gate (no Metal GPU on host): {msg}");
            None
        }
    }
}

fn circle_outline() -> ([u8; 6], [f32; 26]) {
    let verbs = [0u8, 3, 3, 3, 3, 4];
    let k = 0.552_284_7_f32;
    let coords = [
        1.0f32, 0.0, 1.0, k, k, 1.0, 0.0, 1.0, -k, 1.0, -1.0, k, -1.0, 0.0, -1.0, -k, -k, -1.0,
        0.0, -1.0, k, -1.0, 1.0, -k, 1.0, 0.0,
    ];
    (verbs, coords)
}

#[test]
fn metal_apple7_device_probe_and_hw_coalescing_slug_sdf_1bpp() {
    let Some(renderer) = init_metal_or_skip() else {
        return;
    };
    let info =
        probe_apple7_device().expect("probe_apple7_device must succeed when Metal is available");
    assert!(info.max_threadgroup_memory_bytes >= APPLE7_TILE_SRAM_LIMIT);
    #[cfg(target_arch = "aarch64")]
    {
        let require_apple7 = std::env::var("PEDEFEITOR_REQUIRE_APPLE7")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !info.supports_apple7 {
            assert!(
                !require_apple7,
                "Apple Silicon must support Apple7 GPU family (PEDEFEITOR_REQUIRE_APPLE7=1)"
            );
            eprintln!(
                "Note: paravirtualized/non-Apple7 Metal device detected (max_tg={} B, uma={}); \
                 continuing hardware rendering assertions",
                info.max_threadgroup_memory_bytes, info.has_unified_memory
            );
        } else {
            assert!(
                info.has_unified_memory,
                "Apple Silicon must report unified memory"
            );
        }
    }

    let atlas = BandCurveAtlas::new();
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 256,
        y1: 256,
    };
    let mut page = TransducedPage::new(256, 256);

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
    let (verbs, coords) = circle_outline();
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
    let mut out = PageAlignedSlab::<u8>::for_overwrite(256 * 256 * 4);
    let (plan, metrics) = renderer
        .render_page_into_slab_with_metrics(&page, &snap, &mut out, false)
        .expect("Apple7 Metal render");

    assert_eq!(plan.total_instances, 120);
    assert_eq!(plan.offscreen_texture_count, 0);
    assert!(
        metrics.coalesced_draw_calls <= 2,
        "expected <= 2 specialized ROP draws, got {}",
        metrics.coalesced_draw_calls
    );
    assert_eq!(metrics.rop_fast_path_instances, 120);
    assert_eq!(metrics.offscreen_group_spills, 0);
    if info.supports_apple7 {
        assert!(
            metrics.gpu_hw_exec_ns.is_some(),
            "expected Metal hardware GPU timestamp"
        );
    }

    let px_rect = &out.as_slice()[(18 * 256 + 18) * 4..(18 * 256 + 18) * 4 + 4];
    assert_eq!(px_rect, &[220, 40, 40, 255]);

    let px_slug = &out.as_slice()[(225 * 256 + 20) * 4..(225 * 256 + 20) * 4 + 4];
    assert_eq!(px_slug, &[30, 170, 50, 255]);

    let px_bg = &out.as_slice()[(250 * 256 + 250) * 4..(250 * 256 + 250) * 4 + 4];
    assert_eq!(px_bg, &[255, 255, 255, 255]);

    // Verify 1-bpp packed bitplane (`R8Uint`) decoding in Metal shader registers
    let mut bpp_slab = PageAlignedSlab::<u8>::zeroed(16);
    bpp_slab.as_mut_slice().fill(0xAA);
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
    renderer
        .render_page_into_slab(&page, &snap, &mut out)
        .unwrap();
    let mut min_l = 255u8;
    let mut max_l = 0u8;
    for y in 12..40 {
        for x in 202..230 {
            let v = out.as_slice()[(y * 256 + x) * 4];
            min_l = min_l.min(v);
            max_l = max_l.max(v);
        }
    }
    assert!(
        min_l < 10 && max_l > 245,
        "Metal 1-bpp bitplane did not unpack stripes: min={min_l} max={max_l}"
    );
}

#[test]
fn metal_apple7_tbdr_clip_mask_group_difference_and_live_zoom() {
    let Some(renderer) = init_metal_or_skip() else {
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

    // Circular clip centered at (64, 64) radius 30 -> bbox [33..95, 33..95]
    let (verbs, coords) = circle_outline();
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

    // Inside clip: isolated group + yellow rect [20..108, 20..108] (extends OUTSIDE clip bbox!) + Difference pop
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
    let mut out = PageAlignedSlab::<u8>::for_overwrite(128 * 128 * 4);
    let (plan, metrics) = renderer
        .render_page_into_slab_with_metrics(&page, &snap, &mut out, false)
        .unwrap();
    // Entire clip + isolated group + Difference blend executes in ONE single TBDR draw call!
    assert_eq!(plan.offscreen_texture_count, 0);
    assert_eq!(metrics.coalesced_draw_calls, 1);

    // Center (64, 64) inside clip -> Difference(|40-240|=200, |80-200|=120, |200-20|=180)
    let center = &out.as_slice()[(64 * 128 + 64) * 4..(64 * 128 + 64) * 4 + 4];
    assert!(
        center[0].abs_diff(200) <= 2
            && center[1].abs_diff(120) <= 2
            && center[2].abs_diff(180) <= 2,
        "unexpected Metal Difference center pixel: {center:?}"
    );
    // Corner (22, 22) is OUTSIDE the clip's bbox -> must stay untouched blue (40, 80, 200)!
    let outside = &out.as_slice()[(22 * 128 + 22) * 4..(22 * 128 + 22) * 4 + 4];
    assert_eq!(
        outside,
        &[40, 80, 200, 255],
        "Metal clip leaked outside clip bbox_q12_4 at (22,22): {outside:?}"
    );

    // Live 2x zoom centered on (64, 64) WITHOUT re-transducing!
    page.set_viewport_zoom_pan(2.0, 2.0, -64.0, -64.0);
    renderer
        .render_page_into_slab(&page, &snap, &mut out)
        .unwrap();
    let zoomed_in_circle = &out.as_slice()[(64 * 128 + 24) * 4..(64 * 128 + 24) * 4 + 4];
    assert!(
        zoomed_in_circle[0].abs_diff(200) <= 2 && zoomed_in_circle[2].abs_diff(180) <= 2,
        "Metal live 2x zoom did not enlarge circular clip analytically: {zoomed_in_circle:?}"
    );
}

#[test]
fn metal_apple7_cross_backend_parity_with_wgpu_and_cpu_reference() {
    let Some(metal) = init_metal_or_skip() else {
        return;
    };
    let Ok(wgpu) = WgpuAnalyticalRenderer::new_blocking() else {
        eprintln!("Skipping Metal vs WGPU parity: no WebGPU adapter on host");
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

    let (verbs, coords) = circle_outline();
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
    let mut metal_fb = PageAlignedSlab::<u8>::for_overwrite(256 * 256 * 4);
    metal
        .render_page_into_slab(&page, &snap, &mut metal_fb)
        .unwrap();

    let (wgpu_fb, _) = wgpu.render_page_rgba(&page, &snap).unwrap();
    let mut ref_rgba = vec![0u8; 256 * 256 * 4];
    pedefeitor_transduce::eval_transduced_page_rgba(&page, &snap, &mut ref_rgba);

    let check_parity = |label: &str, lhs: &[u8], rhs: &[u8]| {
        let mut diff_sum = 0u64;
        let mut max_d = 0u8;
        for (a, b) in lhs
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rhs.as_chunks::<4>().0.iter())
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
            "{label} mismatch: mean_abs={mean_abs:.4}, max_d={max_d}"
        );
    };

    check_parity("Metal vs CPU reference", metal_fb.as_slice(), &ref_rgba);
    check_parity("Metal vs WGPU", metal_fb.as_slice(), wgpu_fb.as_slice());
}

#[test]
fn metal_apple7_dlpack_and_iosurface_zero_copy_bgra_binding() {
    let Some(renderer) = init_metal_or_skip() else {
        return;
    };

    let atlas = BandCurveAtlas::new();
    let scissor = ScissorRect {
        x0: 0,
        y0: 0,
        x1: 64,
        y1: 64,
    };
    let mut page = TransducedPage::new(64, 64);
    page.emit_sdf_rect(
        Affine2D::new(64.0, 0.0, 0.0, 64.0, 0.0, 0.0),
        scissor,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(180, 60, 20, 255),
        false,
        1.0,
        0.0,
        false,
    );
    let snap = atlas.snapshot();

    // 1. Zero-copy DLPack export (`kDLMetal`, 16 KiB aligned unified memory)
    let dlpack_ptr = renderer
        .render_page_to_dlpack(&page, &snap)
        .expect("render_page_to_dlpack");
    assert!(!dlpack_ptr.is_null());
    unsafe {
        let managed = &*dlpack_ptr;
        assert_eq!(managed.dl_tensor.device.device_type, DLDeviceType::KDLMetal);
        assert_eq!(managed.dl_tensor.dtype, DLDataType::UINT8);
        assert_eq!((managed.dl_tensor.data as usize) % DARWIN_VM_PAGE_SIZE, 0);
        let shape = std::slice::from_raw_parts(managed.dl_tensor.shape, 3);
        assert_eq!(shape, &[64, 64, 4]);
        let center = std::slice::from_raw_parts(
            (managed.dl_tensor.data as *const u8).add((32 * 64 + 32) * 4),
            4,
        );
        assert_eq!(center, &[180, 60, 20, 255]);
        let deleter = managed.deleter.expect("DLPack deleter");
        deleter(dlpack_ptr);
    }

    // 2. Zero-copy `'BGRA'` IOSurface -> `MTLPixelFormat::BGRA8Unorm` texture binding
    let mut jpeg = Vec::with_capacity(256);
    jpeg.extend_from_slice(&[
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 67, 0x00,
    ]);
    jpeg.extend_from_slice(&[1u8; 64]);
    jpeg.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 17, 8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0, 0xFF, 0xC4,
        0x00, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0xFF, 0xC4, 0x00, 20,
        0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0xFF, 0xDA, 0x00, 12, 3, 1,
        0x00, 2, 0x00, 3, 0x00, 0, 63, 0, 0x00,
        0x0F, // 12 zero bits (6 blocks of DC=0, EOB) + 4 pad 1-bits
        0xFF, 0xD9,
    ]);
    let iosurf =
        pedefeitor_codec::decode_jpeg_to_iosurface(&jpeg).expect("decode_jpeg_to_iosurface");
    let tex = unsafe {
        renderer
            .bind_iosurface_texture_zero_copy(
                &iosurf.surface,
                iosurf.width as usize,
                iosurf.height as usize,
            )
            .expect("bind_iosurface_texture_zero_copy")
    };
    assert_eq!(tex.pixelFormat(), MTLPixelFormat::BGRA8Unorm);
    assert_eq!(tex.width(), 16);
    assert_eq!(tex.height(), 16);
}

#[test]
fn metal_full_1_to_1_cpu_parity_all_12_scenarios() {
    let Some(metal) = init_metal_or_skip() else {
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

        let mut gpu_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        metal
            .render_page_into_bytes_with_metrics(&sc.page, &snap, &mut gpu_rgba, false)
            .unwrap_or_else(|e| panic!("Metal render failed on `{}`: {e}", sc.name));

        let m = pedefeitor_transduce::parity_fixtures::compare_rgba(w, h, &gpu_rgba, &cpu_rgba);
        eprintln!(
            "  [Metal vs CPU] {:46} SSIM={:.6} mean_rgba={:.4} max_rgba={}",
            sc.name, m.ssim, m.mean_abs_rgba, m.max_abs_rgba
        );
        if m.ssim < sc.min_ssim || m.mean_abs_rgba > sc.max_mean_abs_rgba {
            failures.push(format!(
                "{}: SSIM={:.6} (min {:.4}), mean_rgba={:.4} (max {:.4}), max_d={}",
                sc.name, m.ssim, sc.min_ssim, m.mean_abs_rgba, sc.max_mean_abs_rgba, m.max_abs_rgba
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "Metal 1:1 parity failures:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn metal_oversized_tiled_viewport_parity_with_cpu() {
    let Some(metal) = init_metal_or_skip() else {
        return;
    };
    let atlas = BandCurveAtlas::new();
    let page = pedefeitor_transduce::parity_fixtures::build_oversized_tiling_scenario(&atlas);
    let snap = atlas.snapshot();
    let w = page.page_width_px();
    let h = page.page_height_px();

    let mut cpu_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    pedefeitor_transduce::eval_transduced_page_rgba(&page, &snap, &mut cpu_rgba);

    let mut tiled_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    metal
        .render_page_tiled_into_bytes(&page, &snap, &mut tiled_rgba, 128, false)
        .expect("Metal tiled viewport render");

    let m = pedefeitor_transduce::parity_fixtures::compare_rgba(w, h, &tiled_rgba, &cpu_rgba);
    eprintln!(
        "  [Metal Tiled 128px vs CPU] 300x300             SSIM={:.6} mean_rgba={:.4} max_rgba={}",
        m.ssim, m.mean_abs_rgba, m.max_abs_rgba
    );
    assert!(
        m.ssim >= 0.998 && m.mean_abs_rgba <= 1.5,
        "Metal tiled parity failure: SSIM={:.6}, mean_rgba={:.4}, max_d={}",
        m.ssim,
        m.mean_abs_rgba,
        m.max_abs_rgba
    );
}
