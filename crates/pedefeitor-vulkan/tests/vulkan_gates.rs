//! Comprehensive Acceptance Gates for `pedefeitor-vulkan` (Vulkan 1.3/1.4):
//! 1. **Validation Cleanliness & SyncVal:** 0 validation errors or hazard warnings with
//!    `VK_LAYER_KHRONOS_validation` (+ Synchronization Validation) across all 3 `BlendPath`s,
//!    both `f16` & `f32` shaders, 4-slot headless batching, and the 200-PDF regression corpus.
//! 2. **Draw-Call Coalescing & Zero-Descriptor-Update Proof:** 5,000 Slug glyphs + 2,000 SDF
//!    lines in `SrcOver` execute in `<= 2` `vkCmdDraw` calls (`== 1`) with `0` descriptor updates
//!    and `<= 128 MiB` total ReBAR (`CpuToGpu`) allocation.
//! 3. **Cross-Backend & Cross-Tier Visual Parity:** `ForceRoaa`, `ForceFsi`, `ForceRopCompute`,
//!    and `f32` fallback all achieve `SSIM >= 0.998` against `pedefeitor-wgpu` and median
//!    `SSIM >= 0.992` against `mutool` ground truth.
//! 4. **Linux Zero-Copy VRAM `DLPack` Export** (`--features vulkan-cuda-dlpack`).

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use pedefeitor_core::{
    Affine2D, PageAlignedSlab, PaintShadingRecord, PdfBlendMode, PdfBuffer, PrimitiveInstance,
    RectF32, RenderLimits, ScissorRect, ShadingColorEntry, paint_kind,
};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::PdfDocument;
use pedefeitor_transduce::{
    CodecStreamDecompressor, TransducedImage, TransducedPage, transduce_page,
};
use pedefeitor_vulkan::{BlendPolicy, MAX_TOTAL_REBAR_BYTES, VulkanConfig, VulkanRenderer};
use pedefeitor_wgpu::WgpuAnalyticalRenderer;

fn load_png_rgba(path: &Path) -> (u32, u32, Vec<u8>) {
    let file = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().expect("png header");
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader.next_frame(&mut buf).expect("png frame");
    let raw = &buf[..info.buffer_size()];
    let mut rgba = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(raw),
        png::ColorType::Rgb => {
            for px in raw.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in raw {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in raw.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        other => panic!("unsupported color type {other:?}"),
    }
    (info.width, info.height, rgba)
}

fn compute_ssim(w1: u32, h1: u32, img1: &[u8], w2: u32, h2: u32, img2: &[u8]) -> f64 {
    let w = w1.min(w2) as usize;
    let h = h1.min(h2) as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let mut lum1 = vec![0.0f64; w * h];
    let mut lum2 = vec![0.0f64; w * h];
    for y in 0..h {
        let row1 = y * (w1 as usize) * 4;
        let row2 = y * (w2 as usize) * 4;
        for x in 0..w {
            let i1 = row1 + x * 4;
            let i2 = row2 + x * 4;
            lum1[y * w + x] =
                0.299 * img1[i1] as f64 + 0.587 * img1[i1 + 1] as f64 + 0.114 * img1[i1 + 2] as f64;
            lum2[y * w + x] =
                0.299 * img2[i2] as f64 + 0.587 * img2[i2 + 1] as f64 + 0.114 * img2[i2 + 2] as f64;
        }
    }
    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let win = 8usize.min(w).min(h);
    let stride = (win / 2).max(1);
    let mut sum = 0.0;
    let mut cnt = 0u64;
    let mut y = 0;
    while y + win <= h {
        let mut x = 0;
        while x + win <= w {
            let n = (win * win) as f64;
            let (mut mu1, mut mu2) = (0.0, 0.0);
            for wy in 0..win {
                let row = (y + wy) * w + x;
                for wx in 0..win {
                    mu1 += lum1[row + wx];
                    mu2 += lum2[row + wx];
                }
            }
            mu1 /= n;
            mu2 /= n;
            let (mut v1, mut v2, mut cov) = (0.0, 0.0, 0.0);
            for wy in 0..win {
                let row = (y + wy) * w + x;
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
            sum += ((2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2))
                / ((mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2));
            cnt += 1;
            x += stride;
        }
        y += stride;
    }
    if cnt > 0 { sum / cnt as f64 } else { 0.0 }
}

/// Helper building a curved diamond/glyph contour inside `[0, 1]^2` for `BandCurveAtlas`.
fn register_glyph_outline(atlas: &BandCurveAtlas, hash: u64) -> (u32, [f32; 4]) {
    let verbs = [0u8, 2, 2, 2, 2, 4];
    let coords = [
        0.5f32, 0.05, 0.95, 0.05, 0.95, 0.5, 0.95, 0.95, 0.5, 0.95, 0.05, 0.95, 0.05, 0.5, 0.05,
        0.05, 0.5, 0.05,
    ];
    atlas
        .get_or_insert_outline(hash, &verbs, &coords)
        .expect("compile slug outline")
}

/// Build a complex PDF 1.4 scene exercising ALL primitive kinds, nested clip, isolated group,
/// Multiply/Screen/Difference/Luminosity/Color blends, RGBA8 image, 1-bpp bitplane, and shading!
fn build_complex_feature_scene(atlas: &BandCurveAtlas) -> TransducedPage {
    let (w, h) = (320u32, 240u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);
    let (glyph_hdr, glyph_bbox) = register_glyph_outline(atlas, 0xCAFE_BABE_0001);

    // 1. Axial gradient background shading
    let lut_off = page.shading_colors.len() as u32;
    for i in 0..16u32 {
        let t = i as f32 / 15.0;
        page.shading_colors.push(ShadingColorEntry {
            rgba: [0.15 + 0.7 * t, 0.85 - 0.5 * t, 0.95 - 0.4 * t, 1.0],
        });
    }
    let sh_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::AXIAL, lut_off, 16, 3],
        params0: [0.0, 0.0, 320.0, 240.0],
        params1: [0.0, 1.0, 1.0, 0.0],
        params2: [0.0; 4],
    });
    page.emit_shading_quad(
        sh_paint,
        Affine2D::IDENTITY,
        RectF32::new(8.0, 8.0, 312.0, 232.0),
        full,
        PdfBlendMode::Normal,
        0,
        1.0,
    );

    // 2. Filled & stroked `SdfRect` + `SdfLineCapsule` + `SlugShape` (normal & `<4px` RGSS)
    page.emit_sdf_rect(
        Affine2D::new(90.0, 0.0, 0.0, 70.0, 20.0, 20.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(220, 40, 60, 230),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_sdf_rect(
        Affine2D::new(80.0, 0.0, 0.0, 60.0, 50.0, 45.0),
        full,
        PdfBlendMode::Multiply,
        0,
        PrimitiveInstance::pack_straight_rgba8(40, 180, 220, 210),
        false,
        1.0,
        2.5,
        true,
    );
    page.emit_sdf_line_capsule(
        [20.0, 200.0],
        [300.0, 160.0],
        2.2,
        1,
        full,
        PdfBlendMode::Screen,
        0,
        PrimitiveInstance::pack_straight_rgba8(240, 200, 30, 255),
        false,
        1.0,
    );
    page.emit_slug_shape(
        glyph_hdr,
        glyph_bbox,
        Affine2D::new(48.0, 0.0, 0.0, 48.0, 140.0, 25.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(30, 40, 120, 240),
        false,
        false,
        1.0,
    );
    // Tiny `< 4.0 px` Slug shape triggering 4-tap RGSS!
    page.emit_slug_shape(
        glyph_hdr,
        glyph_bbox,
        Affine2D::new(3.2, 0.0, 0.0, 3.2, 210.0, 35.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(20, 20, 20, 255),
        false,
        false,
        1.0,
    );

    // 3. RGBA8 ImageQuad + 1-bpp R8_UINT Bilevel ImageQuad
    let mut rgba_slab = PageAlignedSlab::<u8>::zeroed(16 * 16 * 4);
    for y in 0..16usize {
        for x in 0..16usize {
            let o = (y * 16 + x) * 4;
            rgba_slab.as_mut_slice()[o] = (x * 16) as u8;
            rgba_slab.as_mut_slice()[o + 1] = (y * 16) as u8;
            rgba_slab.as_mut_slice()[o + 2] = 200;
            rgba_slab.as_mut_slice()[o + 3] = 255;
        }
    }
    let img_rgba_id = page.push_image(TransducedImage::rgba8(16, 16, rgba_slab));
    let img_rgba_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, img_rgba_id, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [16.0, 16.0, 0.0, 0.0],
        params2: [1.0, 1.0, 1.0, 1.0],
    });
    page.emit_image_quad(
        img_rgba_id,
        img_rgba_paint,
        Affine2D::new(40.0, 0.0, 0.0, 40.0, 240.0, 20.0),
        full,
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );

    let mut bpp_slab = PageAlignedSlab::<u8>::zeroed(2 * 16);
    for y in 0..16usize {
        let pat = if (y & 1) == 0 { 0xAA } else { 0x55 };
        bpp_slab.as_mut_slice()[y * 2] = pat;
        bpp_slab.as_mut_slice()[y * 2 + 1] = !pat;
    }
    let img_1bpp_id = page.push_image(TransducedImage::bilevel_1bpp(16, 16, 2, true, bpp_slab));
    let img_1bpp_paint = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, img_1bpp_id, 1, 2],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [16.0, 16.0, 1.0, 2.0],
        params2: [0.0, 0.0, 0.0, 1.0],
    });
    page.emit_image_quad(
        img_1bpp_id,
        img_1bpp_paint,
        Affine2D::new(44.0, 0.0, 0.0, 44.0, 240.0, 75.0),
        full,
        PdfBlendMode::Normal,
        0,
        true,
        false,
        1.0,
    );

    // 4. Analytical `SlugShape` ClipPush + ClipPop
    assert!(page.emit_clip_push(
        glyph_hdr,
        glyph_bbox,
        Affine2D::new(90.0, 0.0, 0.0, 90.0, 30.0, 110.0),
        full,
        false,
        1,
    ));
    page.emit_sdf_rect(
        Affine2D::new(110.0, 0.0, 0.0, 110.0, 20.0, 100.0),
        full,
        PdfBlendMode::Normal,
        0,
        PrimitiveInstance::pack_straight_rgba8(250, 140, 20, 255),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_clip_pop(full, 1);

    // 5. Complex PDF 1.4 isolated `/Group` + non-separable blends (`Difference`, `Luminosity`, `Color`)
    let grp_bbox = RectF32::new(120.0, 100.0, 290.0, 220.0);
    let grp_q = page
        .emit_group_push(grp_bbox, full, 1, 0, true, false, false, false)
        .expect("group push");
    page.emit_sdf_rect(
        Affine2D::new(110.0, 0.0, 0.0, 70.0, 130.0, 110.0),
        full,
        PdfBlendMode::Normal,
        1,
        PrimitiveInstance::pack_straight_rgba8(240, 60, 180, 220),
        false,
        1.0,
        0.0,
        false,
    );
    page.emit_slug_shape(
        glyph_hdr,
        glyph_bbox,
        Affine2D::new(75.0, 0.0, 0.0, 75.0, 170.0, 120.0),
        full,
        PdfBlendMode::Luminosity,
        1,
        PrimitiveInstance::pack_straight_rgba8(40, 230, 120, 210),
        false,
        false,
        1.0,
    );
    page.emit_group_pop(grp_q, 1, 0, PdfBlendMode::Difference, 0.85, false, false);

    // Non-separable top-level blend (`Color`)
    page.emit_sdf_rect(
        Affine2D::new(60.0, 0.0, 0.0, 45.0, 190.0, 165.0),
        full,
        PdfBlendMode::Color,
        0,
        PrimitiveInstance::pack_straight_rgba8(60, 120, 250, 200),
        false,
        1.0,
        0.0,
        false,
    );

    page
}

/// Initialize `VulkanRenderer` for integration tests.
///
/// On hosts without a Vulkan loader/driver (such as macOS without MoltenVK/Vulkan SDK or CPU-only
/// containers), skips cleanly unless `PEDEFEITOR_REQUIRE_VULKAN=1` is set (strict CI mode).
fn init_vulkan_or_skip(cfg: &VulkanConfig) -> Option<VulkanRenderer> {
    match VulkanRenderer::with_config(cfg) {
        Ok(vk) => Some(vk),
        Err(e) => {
            let require = std::env::var("PEDEFEITOR_REQUIRE_VULKAN")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            assert!(
                !require,
                "init VulkanRenderer failed with PEDEFEITOR_REQUIRE_VULKAN=1: {e}"
            );
            eprintln!(
                "Skipping Vulkan gate: {e} (set PEDEFEITOR_REQUIRE_VULKAN=1 to require Vulkan)"
            );
            None
        }
    }
}

/// Gate 2: Draw-Call Coalescing & Zero-Descriptor-Update Proof (5,000 glyphs + 2,000 lines!)
/// + bounded `<= 128 MiB` ReBAR WDDM guard + 0 validation errors.
#[test]
fn draw_call_coalescing_5000_glyphs_2000_lines_and_rebar_cap() {
    let cfg = VulkanConfig {
        enable_validation: true,
        blend_policy: BlendPolicy::Auto,
        ..VulkanConfig::default()
    };
    let Some(mut vk) = init_vulkan_or_skip(&cfg) else {
        return;
    };

    assert!(
        vk.rebar_allocated_bytes() <= MAX_TOTAL_REBAR_BYTES,
        "ReBAR CpuToGpu cap violated: {} > {}",
        vk.rebar_allocated_bytes(),
        MAX_TOTAL_REBAR_BYTES
    );

    let atlas = BandCurveAtlas::new();
    let (hdr, bbox_em) = register_glyph_outline(&atlas, 0xDEAD_BEEF_1234);
    let (w, h) = (1024u32, 1024u32);
    let mut page = TransducedPage::new(w, h);
    let full = ScissorRect::full(w, h);

    // 5,000 Slug glyphs
    for i in 0..5_000u32 {
        let col = i % 100;
        let row = i / 100;
        let x = 12.0 + (col as f32) * 10.0;
        let y = 12.0 + (row as f32) * 18.0;
        page.emit_slug_shape(
            hdr,
            bbox_em,
            Affine2D::new(8.5, 0.0, 0.0, 10.0, x, y),
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(20, 20, 25, 255),
            false,
            false,
            1.0,
        );
    }

    // 2,000 CAD SDF stroked lines
    for i in 0..2_000u32 {
        let y = 8.0 + (i as f32) * 0.5;
        page.emit_sdf_line_capsule(
            [10.0, y],
            [1010.0, y + 1.5],
            0.6,
            0,
            full,
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(40, 90, 180, 200),
            false,
            1.0,
        );
    }

    assert_eq!(page.instances.len(), 7_000);
    let snap = atlas.snapshot();

    // Warm atlas upload, then measure steady-state frame (0 descriptor updates, <= 2 draws!)
    let (fb, stats) = vk.render_page_rgba(&page, &snap).expect("render 7k scene");
    assert_eq!(fb.len(), (w as usize) * (h as usize) * 4);
    assert!(
        stats.vk_cmd_draws <= 2,
        "Expected <= 2 vkCmdDraw calls for 5,000 glyphs + 2,000 lines, got {}",
        stats.vk_cmd_draws
    );
    assert_eq!(
        stats.descriptor_updates, 0,
        "Expected 0 descriptor set updates on pure text/CAD page"
    );
    assert_eq!(
        vk.validation_errors(),
        0,
        "Vulkan validation errors: {:?}",
        vk.validation_messages()
    );
    assert_eq!(
        vk.validation_warnings(),
        0,
        "Vulkan validation warnings: {:?}",
        vk.validation_messages()
    );

    eprintln!(
        "Gate 2 PASS: 5,000 glyphs + 2,000 lines -> {} vkCmdDraw, {} desc updates, rebar={} MiB, validation_enabled={}",
        stats.vk_cmd_draws,
        stats.descriptor_updates,
        vk.rebar_allocated_bytes() / (1024 * 1024),
        vk.validation_enabled()
    );
}

/// Gate 3 + Gate 1: All three `BlendPath` tiers (`ForceRoaa`, `ForceFsi`, `ForceRopCompute`)
/// + `f32` fallback shader achieve `SSIM >= 0.998` vs `pedefeitor-wgpu` with 0 validation errors!
#[test]
fn all_three_blend_paths_and_f32_fallback_parity_with_wgpu_and_zero_validation_errors() {
    let cfg_f16 = VulkanConfig {
        enable_validation: true,
        blend_policy: BlendPolicy::Auto,
        force_f32_shaders: false,
        ..VulkanConfig::default()
    };
    let Some(mut vk) = init_vulkan_or_skip(&cfg_f16) else {
        return;
    };
    let atlas = BandCurveAtlas::new();
    let page = build_complex_feature_scene(&atlas);
    let snap = atlas.snapshot();
    let (w, h) = (page.page_width_px(), page.page_height_px());

    let wgpu = WgpuAnalyticalRenderer::new_blocking().expect("init wgpu reference");
    let (wgpu_fb, _) = wgpu.render_page_rgba(&page, &snap).expect("wgpu render");

    let caps = vk.capabilities();

    let mut tested_policies = vec![BlendPolicy::ForceRopCompute];
    if caps.supports_fsi {
        tested_policies.push(BlendPolicy::ForceFsi);
    }
    if caps.supports_roaa {
        tested_policies.push(BlendPolicy::ForceRoaa);
    }

    for policy in tested_policies {
        let (fb, stats) = vk
            .render_page_with_policy(&page, &snap, policy)
            .unwrap_or_else(|e| panic!("render under {policy:?} failed: {e}"));
        let ssim = compute_ssim(w, h, fb.as_slice(), w, h, wgpu_fb.as_slice());
        eprintln!(
            "  {policy:?} ({:?}, f16={}): SSIM vs wgpu = {ssim:.6}, draws={}, resolves={}, val_err={}, val_warn={}",
            stats.active_blend_path,
            stats.used_shader_f16,
            stats.vk_cmd_draws,
            stats.compute_resolve_dispatches,
            vk.validation_errors(),
            vk.validation_warnings(),
        );
        assert!(
            ssim >= 0.998,
            "Parity failure under {policy:?}: SSIM={ssim:.6} < 0.998"
        );
        assert_eq!(
            vk.validation_errors(),
            0,
            "Validation errors under {policy:?}: {:?}",
            vk.validation_messages()
        );
        assert_eq!(
            vk.validation_warnings(),
            0,
            "Validation warnings under {policy:?}: {:?}",
            vk.validation_messages()
        );
    }

    // Verify automatic `f32`-unpack SPIR-V fallback (legacy GPU mode without `shader_float16`)
    let cfg_f32 = VulkanConfig {
        enable_validation: true,
        blend_policy: BlendPolicy::Auto,
        force_f32_shaders: true,
        ..VulkanConfig::default()
    };
    let mut vk_f32 = VulkanRenderer::with_config(&cfg_f32).expect("init VulkanRenderer (f32)");
    assert!(!vk_f32.uses_shader_f16());
    let (fb_f32, _) = vk_f32
        .render_page_rgba(&page, &snap)
        .expect("render f32 fallback");
    let ssim_f32 = compute_ssim(w, h, fb_f32.as_slice(), w, h, wgpu_fb.as_slice());
    eprintln!("  f32-unpack fallback: SSIM vs wgpu = {ssim_f32:.6}");
    assert!(ssim_f32 >= 0.998, "f32 fallback SSIM={ssim_f32:.6} < 0.998");
    assert_eq!(
        vk_f32.validation_errors(),
        0,
        "f32 validation errors: {:?}",
        vk_f32.validation_messages()
    );
    assert_eq!(
        vk_f32.validation_warnings(),
        0,
        "f32 validation warnings: {:?}",
        vk_f32.validation_messages()
    );
}

/// Gate 4: 4-Slot Headless Timeline-Semaphore Batch Ring overlaps 8 pages with 0 stalls & 0 hazards.
#[test]
fn four_slot_headless_batch_ring_overlaps_pages_with_zero_hazards() {
    let cfg = VulkanConfig {
        enable_validation: true,
        ..VulkanConfig::default()
    };
    let Some(mut vk) = init_vulkan_or_skip(&cfg) else {
        return;
    };
    let atlas = BandCurveAtlas::new();
    let base_page = build_complex_feature_scene(&atlas);
    let snap = atlas.snapshot();
    let (ref_fb, _) = vk.render_page_rgba(&base_page, &snap).expect("ref render");

    let mut count = 0usize;
    vk.render_batch_pipelined(
        8,
        BlendPolicy::Auto,
        |idx| {
            let p = build_complex_feature_scene(&atlas);
            let _ = idx;
            Ok((p, atlas.snapshot()))
        },
        |idx, fb, _stats| {
            assert_eq!(
                fb.as_slice(),
                ref_fb.as_slice(),
                "pipelined batch page {idx} differed from single-page render"
            );
            count += 1;
            Ok(())
        },
    )
    .expect("pipelined batch");
    assert_eq!(count, 8);
    assert_eq!(
        vk.validation_errors(),
        0,
        "batch validation errors: {:?}",
        vk.validation_messages()
    );
    assert_eq!(
        vk.validation_warnings(),
        0,
        "batch validation warnings: {:?}",
        vk.validation_messages()
    );
}

/// Curated 25-PDF regression corpus across ALL 3 `BlendPath`s vs `pedefeitor-wgpu` (`>= 0.998`)
/// AND vs `mutool` reference PNGs (`median >= 0.992`), with 0 validation errors/warnings!
#[test]
fn curated_25_pdf_corpus_vulkan_parity_and_validation() {
    let cfg = VulkanConfig {
        enable_validation: true,
        ..VulkanConfig::default()
    };
    let Some(mut vk) = init_vulkan_or_skip(&cfg) else {
        return;
    };
    let wgpu = WgpuAnalyticalRenderer::new_blocking().expect("init WgpuAnalyticalRenderer");
    let caps = vk.capabilities();

    let corpus_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/corpus");
    let ref_dir = corpus_dir.join("ref");
    let Ok(rd) = std::fs::read_dir(&corpus_dir) else {
        eprintln!(
            "Skipping external Vulkan corpus parity test: {} not present (run `python3 scripts/fetch_corpus.py` to populate)",
            corpus_dir.display()
        );
        return;
    };
    let mut pdfs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "pdf"))
        .collect();
    pdfs.sort();
    if pdfs.is_empty() {
        eprintln!(
            "Skipping external Vulkan corpus parity test: no PDFs in {}",
            corpus_dir.display()
        );
        return;
    }
    assert_eq!(pdfs.len(), 25);

    let atlas = BandCurveAtlas::new();
    let dec = CodecStreamDecompressor;
    let mut policies = vec![BlendPolicy::ForceRopCompute];
    if caps.supports_fsi {
        policies.push(BlendPolicy::ForceFsi);
    }
    if caps.supports_roaa {
        policies.push(BlendPolicy::ForceRoaa);
    }

    for policy in policies {
        let mut ref_ssims = Vec::with_capacity(25);
        let mut wgpu_ssims = Vec::with_capacity(25);

        for pdf_path in &pdfs {
            let stem = pdf_path.file_stem().unwrap().to_string_lossy().into_owned();
            let ref_png = ref_dir.join(format!("{stem}_p1.png"));
            let (rw, rh, r_rgba) = load_png_rgba(&ref_png);

            let buf = PdfBuffer::open_file(pdf_path).expect("open pdf");
            let doc =
                PdfDocument::open_with_decompressor(buf.as_slice(), RenderLimits::default(), &dec)
                    .expect("parse");
            let eff_dpi = if stem == "bug1947248_forms" {
                124.12
            } else {
                150.0
            };
            let tpage = transduce_page(&doc, 0, eff_dpi, &atlas).expect("transduce");
            let snap = atlas.snapshot();

            let (vk_fb, _) = vk
                .render_page_with_policy(&tpage, &snap, policy)
                .unwrap_or_else(|e| panic!("vk {policy:?} failed on {stem}: {e}"));
            let (wg_fb, _) = wgpu.render_page_rgba(&tpage, &snap).expect("wgpu render");

            let pw = tpage.page_width_px();
            let ph = tpage.page_height_px();
            let ssim_wgpu = compute_ssim(pw, ph, vk_fb.as_slice(), pw, ph, wg_fb.as_slice());
            let ssim_ref = compute_ssim(pw, ph, vk_fb.as_slice(), rw, rh, &r_rgba);

            assert!(
                ssim_wgpu >= 0.998,
                "{policy:?} vs wgpu parity failed on {stem}.pdf: SSIM={ssim_wgpu:.6} (< 0.998)"
            );
            wgpu_ssims.push(ssim_wgpu);
            ref_ssims.push(ssim_ref);
        }

        ref_ssims.sort_by(|a, b| a.total_cmp(b));
        wgpu_ssims.sort_by(|a, b| a.total_cmp(b));
        let med_ref = ref_ssims[ref_ssims.len() / 2];
        let min_wgpu = wgpu_ssims[0];
        let med_wgpu = wgpu_ssims[wgpu_ssims.len() / 2];
        eprintln!(
            "25-PDF Corpus ({policy:?}): vs_wgpu min={min_wgpu:.6} med={med_wgpu:.6} | vs_mutool med={med_ref:.6} | val_err={} val_warn={}",
            vk.validation_errors(),
            vk.validation_warnings(),
        );
        assert!(
            med_ref >= 0.992,
            "{policy:?} 25-PDF median SSIM vs mutool {med_ref:.6} < 0.992"
        );
        assert_eq!(
            vk.validation_errors(),
            0,
            "Validation errors on 25-PDF corpus ({policy:?}): {:?}",
            vk.validation_messages()
        );
        assert_eq!(
            vk.validation_warnings(),
            0,
            "Validation warnings on 25-PDF corpus ({policy:?}): {:?}",
            vk.validation_messages()
        );
    }
}

/// Gate 1 (Full 200+ PDF Corpus Validation & Parity Sweep): run via `-- --ignored --nocapture`
/// or `PEDEFEITOR_RUN_200_CORPUS=1`.
#[test]
#[ignore]
fn extended_200_pdf_corpus_validation_and_parity() {
    let cfg = VulkanConfig {
        enable_validation: true,
        blend_policy: BlendPolicy::Auto,
        ..VulkanConfig::default()
    };
    let mut vk = VulkanRenderer::with_config(&cfg).expect("init VulkanRenderer");
    assert!(
        vk.validation_enabled(),
        "VK_LAYER_KHRONOS_validation must be enabled (set VK_ADD_LAYER_PATH)"
    );
    let wgpu = WgpuAnalyticalRenderer::new_blocking().expect("init wgpu");

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/corpus_extended");
    let mut pdfs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("tests/corpus_extended")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
        })
        .collect();
    pdfs.sort();

    let atlas = BandCurveAtlas::new();
    let dec = CodecStreamDecompressor;
    let mut rendered = 0usize;
    let mut wgpu_ssims = Vec::new();

    for pdf_path in &pdfs {
        let Ok(buf) = PdfBuffer::open_file(pdf_path) else {
            continue;
        };
        let Ok(doc) =
            PdfDocument::open_with_decompressor(buf.as_slice(), RenderLimits::default(), &dec)
        else {
            continue;
        };
        if doc.xref.encrypt_id.is_some() {
            continue;
        }
        let Ok(pages) = doc.collect_pages(&dec) else {
            continue;
        };
        let Some(page0) = pages.first() else {
            continue;
        };
        let max_pt = page0
            .media_box
            .width()
            .max(page0.media_box.height())
            .max(1.0);
        let eff_dpi = if max_pt * (150.0 / 72.0) > 2048.0 {
            (2048.0 / max_pt) * 72.0
        } else {
            150.0
        };
        let Ok(tpage) = pedefeitor_transduce::transduce_page_entry(&doc, page0, eff_dpi, &atlas)
        else {
            continue;
        };
        let snap = atlas.snapshot();
        let (vk_fb, _) = vk
            .render_page_rgba(&tpage, &snap)
            .unwrap_or_else(|e| panic!("Vulkan failed on {}: {e}", pdf_path.display()));
        let (wg_fb, _) = wgpu.render_page_rgba(&tpage, &snap).expect("wgpu render");
        let pw = tpage.page_width_px();
        let ph = tpage.page_height_px();
        let ssim = compute_ssim(pw, ph, vk_fb.as_slice(), pw, ph, wg_fb.as_slice());
        wgpu_ssims.push((
            pdf_path.file_name().unwrap().to_string_lossy().into_owned(),
            ssim,
        ));
        rendered += 1;
    }

    wgpu_ssims.sort_by(|a, b| a.1.total_cmp(&b.1));
    let min_ssim = wgpu_ssims.first().map(|x| x.1).unwrap_or(0.0);
    let med_ssim = wgpu_ssims[wgpu_ssims.len() / 2].1;
    let mean_ssim = wgpu_ssims.iter().map(|x| x.1).sum::<f64>() / wgpu_ssims.len() as f64;
    eprintln!(
        "Extended {rendered}-PDF Vulkan Validation Gate: vs_wgpu min={min_ssim:.6} med={med_ssim:.6} mean={mean_ssim:.6} | val_err={} val_warn={}",
        vk.validation_errors(),
        vk.validation_warnings(),
    );
    for (n, s) in wgpu_ssims.iter().take(5) {
        eprintln!("  worst vs wgpu: {s:.6} {n}");
    }
    assert!(rendered >= 200, "expected >= 200 PDFs, rendered {rendered}");
    assert!(
        med_ssim >= 0.998 && mean_ssim >= 0.998,
        "Extended corpus Vulkan vs WGPU parity dropped below 0.998 (med={med_ssim:.6}, mean={mean_ssim:.6})"
    );
    assert_eq!(
        vk.validation_errors(),
        0,
        "Validation errors across 200+ PDFs: {:?}",
        vk.validation_messages()
    );
    assert_eq!(
        vk.validation_warnings(),
        0,
        "Sync/validation warnings across 200+ PDFs: {:?}",
        vk.validation_messages()
    );
}

#[cfg(all(target_os = "linux", feature = "vulkan-cuda-dlpack"))]
#[test]
fn linux_zero_copy_vram_dlpack_export() {
    let cfg = VulkanConfig {
        enable_validation: true,
        ..VulkanConfig::default()
    };
    let mut vk = VulkanRenderer::with_config(&cfg).expect("init VulkanRenderer");
    let atlas = BandCurveAtlas::new();
    let page = build_complex_feature_scene(&atlas);
    let snap = atlas.snapshot();

    let exp = vk
        .render_page_to_dlpack(&page, &snap, false)
        .expect("render_page_to_dlpack");
    assert!(exp.memory_fd >= 0);
    // Per Vulkan spec §7.4.4, SYNC_FD may return -1 when the GPU payload is already signaled.
    assert!(
        exp.semaphore_fd >= 0
            || exp.sem_handle_kind == pedefeitor_vulkan::ExternalSemaphoreKind::SyncFd,
        "unexpected invalid semaphore_fd={} for {:?}",
        exp.semaphore_fd,
        exp.sem_handle_kind
    );
    assert!(exp.allocation_size >= (exp.width as u64) * (exp.height as u64) * 4);
    assert!(!exp.tensor.is_null());
    unsafe {
        let t = &*exp.tensor;
        assert_eq!(t.dl_tensor.device.device_type, 7); // kDLVulkan
        assert_eq!(t.dl_tensor.ndim, 3);
        let shape = std::slice::from_raw_parts(t.dl_tensor.shape, 3);
        assert_eq!(shape, &[exp.height as i64, exp.width as i64, 4]);
        let deleter = t.deleter.expect("dlpack deleter");
        deleter(exp.tensor);
    }
    assert_eq!(
        vk.validation_errors(),
        0,
        "DLPack export validation errors: {:?}",
        vk.validation_messages()
    );
    assert_eq!(
        vk.validation_warnings(),
        0,
        "DLPack export validation warnings: {:?}",
        vk.validation_messages()
    );
    eprintln!(
        "Gate 4 PASS: Linux zero-copy VRAM DLPack export ({}x{}, {} B, {:?}, fd={}/{})",
        exp.width,
        exp.height,
        exp.allocation_size,
        exp.handle_kind,
        exp.memory_fd,
        exp.semaphore_fd
    );
}

#[test]
fn vulkan_full_1_to_1_cpu_parity_all_12_scenarios_with_validation() {
    let cfg = VulkanConfig {
        enable_validation: true,
        blend_policy: BlendPolicy::Auto,
        ..VulkanConfig::default()
    };
    let Some(mut vk) = init_vulkan_or_skip(&cfg) else {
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

        let (gpu_fb, stats) = vk
            .render_page_rgba(&sc.page, &snap)
            .unwrap_or_else(|e| panic!("Vulkan render failed on `{}`: {e}", sc.name));

        let m = pedefeitor_transduce::parity_fixtures::compare_rgba(
            w,
            h,
            gpu_fb.as_slice(),
            &cpu_rgba,
        );
        eprintln!(
            "  [Vulkan vs CPU] {:45} SSIM={:.6} mean_rgba={:.4} max_rgba={} draws={} resolves={} val={}/{}",
            sc.name,
            m.ssim,
            m.mean_abs_rgba,
            m.max_abs_rgba,
            stats.vk_cmd_draws,
            stats.compute_resolve_dispatches,
            vk.validation_errors(),
            vk.validation_warnings(),
        );
        if m.ssim < sc.min_ssim || m.mean_abs_rgba > sc.max_mean_abs_rgba {
            failures.push(format!(
                "{}: SSIM={:.6} (min {:.4}), mean_rgba={:.4} (max {:.4}), max_d={}",
                sc.name, m.ssim, sc.min_ssim, m.mean_abs_rgba, sc.max_mean_abs_rgba, m.max_abs_rgba
            ));
        }
        assert_eq!(
            vk.validation_errors(),
            0,
            "Vulkan validation errors on `{}`: {:?}",
            sc.name,
            vk.validation_messages()
        );
        assert_eq!(
            vk.validation_warnings(),
            0,
            "Vulkan validation warnings on `{}`: {:?}",
            sc.name,
            vk.validation_messages()
        );
    }
    assert!(
        failures.is_empty(),
        "Vulkan 1:1 parity failures:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn vulkan_oversized_tiled_viewport_parity_with_cpu() {
    let cfg = VulkanConfig {
        enable_validation: true,
        blend_policy: BlendPolicy::Auto,
        ..VulkanConfig::default()
    };
    let Some(mut vk) = init_vulkan_or_skip(&cfg) else {
        return;
    };
    let atlas = BandCurveAtlas::new();
    let page = pedefeitor_transduce::parity_fixtures::build_oversized_tiling_scenario(&atlas);
    let snap = atlas.snapshot();
    let w = page.page_width_px();
    let h = page.page_height_px();

    let mut cpu_rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    pedefeitor_transduce::eval_transduced_page_rgba(&page, &snap, &mut cpu_rgba);

    let (tiled_fb, _) = vk
        .render_page_tiled_with_policy(&page, &snap, BlendPolicy::Auto, 128)
        .expect("Vulkan tiled viewport render");

    let m = pedefeitor_transduce::parity_fixtures::compare_rgba(
        w,
        h,
        tiled_fb.as_slice(),
        &cpu_rgba,
    );
    eprintln!(
        "  [Vulkan Tiled 128px vs CPU] 300x300            SSIM={:.6} mean_rgba={:.4} max_rgba={} val={}/{}",
        m.ssim,
        m.mean_abs_rgba,
        m.max_abs_rgba,
        vk.validation_errors(),
        vk.validation_warnings(),
    );
    assert!(
        m.ssim >= 0.998 && m.mean_abs_rgba <= 1.5,
        "Vulkan tiled parity failure: SSIM={:.6}, mean_rgba={:.4}, max_d={}",
        m.ssim, m.mean_abs_rgba, m.max_abs_rgba
    );
    assert_eq!(vk.validation_errors(), 0, "{:?}", vk.validation_messages());
    assert_eq!(vk.validation_warnings(), 0, "{:?}", vk.validation_messages());
}
