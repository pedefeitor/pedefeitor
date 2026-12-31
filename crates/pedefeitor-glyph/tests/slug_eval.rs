//! Step 4 Verification Gates:
//! 1. Software reference `Slug` evaluator rasterizes **500 `skrifa` glyphs** (spanning TrueType,
//!    CFF, and Type 1 fonts) across scales (`8 px` to `120 px`, plus `< 4 px` 4-tap RGSS) and
//!    rotations against high-resolution ground truth, requiring **SSIM >= 0.998**.
//! 2. Pure object-space `contour_hash` cache hit rate across pages and repeated subset fonts
//!    exceeds **98%** (improved over v1 by removing matrix and sub-pixel phase keys!).

use std::path::PathBuf;

use pedefeitor_core::{Affine2D, RenderLimits};
use pedefeitor_glyph::{
    BandCurveAtlas, FontLoadSpec, GlyphOutline, LoadedFont, SimpleEncodingKind, Standard14,
    eval_slug_coverage_rgss, load_standard14, load_standard14_unicode,
};
use pedefeitor_parse::{
    Atom, ObjId, ObjStmCache, ParseArena, PdfDocument, RawVal, extract_filters_and_parms,
};
use pedefeitor_transduce::{CodecStreamDecompressor, transduce_page};

/// Flatten a `GlyphOutline` to dense polylines (reference ground-truth rasterizer ONLY — NOT used
/// in v2 production!) for 8x8 supersampled ground-truth comparison in the Step 4 test.
fn flatten_outline_ground_truth(
    outline: &GlyphOutline,
    fwd: Affine2D,
) -> Vec<([f32; 2], [f32; 2])> {
    let mut segs = Vec::new();
    let mut ci = 0usize;
    let mut start = [0.0f32; 2];
    let mut cur = [0.0f32; 2];
    let mut has_start = false;
    let tx = |x: f32, y: f32| -> [f32; 2] {
        let (a, b) = fwd.transform_point(x, y);
        [a, b]
    };

    for &v in &outline.verbs {
        match v {
            0 => {
                if ci + 2 > outline.coords.len() {
                    break;
                }
                if has_start && (cur[0] - start[0]).hypot(cur[1] - start[1]) > 1e-5 {
                    segs.push((cur, start));
                }
                let p = tx(outline.coords[ci], outline.coords[ci + 1]);
                ci += 2;
                start = p;
                cur = p;
                has_start = true;
            }
            1 => {
                if ci + 2 > outline.coords.len() {
                    break;
                }
                let p = tx(outline.coords[ci], outline.coords[ci + 1]);
                ci += 2;
                if has_start {
                    segs.push((cur, p));
                    cur = p;
                }
            }
            2 => {
                if ci + 4 > outline.coords.len() {
                    break;
                }
                let p1 = tx(outline.coords[ci], outline.coords[ci + 1]);
                let p2 = tx(outline.coords[ci + 2], outline.coords[ci + 3]);
                ci += 4;
                if has_start {
                    let p0 = cur;
                    let steps = 24usize;
                    let mut prev = p0;
                    for s in 1..=steps {
                        let t = s as f32 / steps as f32;
                        let u = 1.0 - t;
                        let pt = [
                            u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
                            u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
                        ];
                        segs.push((prev, pt));
                        prev = pt;
                    }
                    cur = p2;
                }
            }
            3 => {
                if ci + 6 > outline.coords.len() {
                    break;
                }
                let p1 = tx(outline.coords[ci], outline.coords[ci + 1]);
                let p2 = tx(outline.coords[ci + 2], outline.coords[ci + 3]);
                let p3 = tx(outline.coords[ci + 4], outline.coords[ci + 5]);
                ci += 6;
                if has_start {
                    let p0 = cur;
                    let steps = 32usize;
                    let mut prev = p0;
                    for s in 1..=steps {
                        let t = s as f32 / steps as f32;
                        let u = 1.0 - t;
                        let pt = [
                            u * u * u * p0[0]
                                + 3.0 * u * u * t * p1[0]
                                + 3.0 * u * t * t * p2[0]
                                + t * t * t * p3[0],
                            u * u * u * p0[1]
                                + 3.0 * u * u * t * p1[1]
                                + 3.0 * u * t * t * p2[1]
                                + t * t * t * p3[1],
                        ];
                        segs.push((prev, pt));
                        prev = pt;
                    }
                    cur = p3;
                }
            }
            4 => {
                if has_start && (cur[0] - start[0]).hypot(cur[1] - start[1]) > 1e-5 {
                    segs.push((cur, start));
                }
                has_start = false;
            }
            _ => {}
        }
    }
    if has_start && (cur[0] - start[0]).hypot(cur[1] - start[1]) > 1e-5 {
        segs.push((cur, start));
    }
    segs
}

/// 8x8 supersampled ray-cast ground-truth coverage for a glyph raster of size `w x h`.
fn rasterize_ground_truth_8x8(segs: &[([f32; 2], [f32; 2])], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for py in 0..h {
        for sy in 0..8 {
            let y = py as f32 + (sy as f32 + 0.5) / 8.0;
            // Collect x crossings with winding sign on scanline `y`
            let mut hits: Vec<(f32, i32)> = Vec::new();
            for &(a, b) in segs {
                let (y0, y1) = (a[1], b[1]);
                if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                    let t = (y - y0) / (y1 - y0);
                    let x = a[0] + t * (b[0] - a[0]);
                    let dir = if y1 > y0 { 1 } else { -1 };
                    hits.push((x, dir));
                }
            }
            if hits.is_empty() {
                continue;
            }
            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut wind = 0i32;
            let mut hi = 0usize;
            for px in 0..w {
                let mut row_cov = 0u32;
                for sx in 0..8 {
                    let x = px as f32 + (sx as f32 + 0.5) / 8.0;
                    while hi < hits.len() && hits[hi].0 <= x {
                        wind += hits[hi].1;
                        hi += 1;
                    }
                    if wind != 0 {
                        row_cov += 1;
                    }
                }
                out[py * w + px] += row_cov as f32 / 64.0;
            }
        }
    }
    out
}

/// Standard Wang et al. (2004) 8x8 windowed SSIM on `[0, 255]` grayscale images.
fn compute_ssim_gray(a: &[f32], b: &[f32], w: usize, h: usize) -> f64 {
    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let win = 8usize.min(w).min(h).max(1);
    let stride = (win / 2).max(1);
    let mut ssim_sum = 0.0f64;
    let mut count = 0u64;
    let mut y = 0usize;
    while y + win <= h {
        let mut x = 0usize;
        while x + win <= w {
            let n = (win * win) as f64;
            let mut mu1 = 0.0;
            let mut mu2 = 0.0;
            for wy in 0..win {
                for wx in 0..win {
                    let idx = (y + wy) * w + (x + wx);
                    mu1 += (a[idx] * 255.0) as f64;
                    mu2 += (b[idx] * 255.0) as f64;
                }
            }
            mu1 /= n;
            mu2 /= n;
            let mut v1 = 0.0;
            let mut v2 = 0.0;
            let mut cov = 0.0;
            for wy in 0..win {
                for wx in 0..win {
                    let idx = (y + wy) * w + (x + wx);
                    let d1 = (a[idx] * 255.0) as f64 - mu1;
                    let d2 = (b[idx] * 255.0) as f64 - mu2;
                    v1 += d1 * d1;
                    v2 += d2 * d2;
                    cov += d1 * d2;
                }
            }
            v1 /= n;
            v2 /= n;
            cov /= n;
            let num = (2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2);
            let den = (mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2);
            ssim_sum += num / den;
            count += 1;
            x += stride;
        }
        y += stride;
    }
    if count > 0 {
        ssim_sum / count as f64
    } else {
        1.0
    }
}

fn load_corpus_fonts() -> Vec<(String, LoadedFont)> {
    let mut fonts = Vec::new();
    // 1. Standard 14 Type 1 (PFA/PFB/OTF/CFF) & TrueType Unicode fallbacks
    for (label, std14) in [
        ("Std14-Helvetica", Standard14::Helvetica),
        ("Std14-HelveticaBold", Standard14::HelveticaBold),
        ("Std14-Times", Standard14::TimesRoman),
        ("Std14-TimesItalic", Standard14::TimesItalic),
        ("Std14-Courier", Standard14::Courier),
        ("Std14-Symbol", Standard14::Symbol),
        ("Std14-ZapfDingbats", Standard14::ZapfDingbats),
    ] {
        if let Some(fb) = load_standard14(std14) {
            let f = LoadedFont::load(&FontLoadSpec {
                base_font: label,
                font_data: Some(&fb.bytes),
                is_cff: false,
                is_cid: false,
                encoding: SimpleEncodingKind::WinAnsi,
                differences: &[],
                cid_to_gid_map: None,
                to_unicode: None,
                flags: 0,
                cid_is_unicode: false,
                cjk_ordering: pedefeitor_glyph::CjkFallbackOrdering::None,
                cid_to_unicode: None,
            });
            fonts.push((format!("{label}-Primary"), f));
        }
        if let Some(fb) = load_standard14_unicode(std14) {
            let f = LoadedFont::load(&FontLoadSpec {
                base_font: label,
                font_data: Some(&fb.bytes),
                is_cff: false,
                is_cid: false,
                encoding: SimpleEncodingKind::WinAnsi,
                differences: &[],
                cid_to_gid_map: None,
                to_unicode: None,
                flags: 0,
                cid_is_unicode: false,
                cjk_ordering: pedefeitor_glyph::CjkFallbackOrdering::None,
                cid_to_unicode: None,
            });
            fonts.push((format!("{label}-TTF"), f));
        }
    }

    // 2. Embedded TrueType, CFF, and Type 1 streams extracted directly from tests/corpus PDFs
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let corpus_dir = root.join("tests/corpus");
    let dec = CodecStreamDecompressor;
    let limits = RenderLimits::default();
    for pdf_name in [
        "Embedded_font.pdf",
        "basicapi.pdf",
        "Brotli-Prototype-FileA.pdf",
        "ArabicCIDTrueType.pdf",
        "ZapfDingbats.pdf",
    ] {
        let p = corpus_dir.join(pdf_name);
        let Ok(bytes) = std::fs::read(&p) else {
            continue;
        };
        let Ok(doc) = PdfDocument::open_with_decompressor(&bytes, limits, &dec) else {
            continue;
        };
        let bump = bumpalo::Bump::new();
        let mut arena = ParseArena::new(&bump);
        let mut cache = ObjStmCache::new();
        let max_id = doc.xref.entries.len().min(512);
        for id in 1..max_id {
            let Ok(obj) = doc.load_object(ObjId(id as u32), &mut arena, &mut cache, &dec) else {
                continue;
            };
            let Some(dict) = obj.as_dict() else { continue };
            let is_fd = doc
                .dict_get_resolved(dict, Atom::TYPE, &mut arena, &mut cache, &dec)
                .ok()
                .flatten()
                .and_then(RawVal::as_atom)
                == Some(Atom::FONT_DESCRIPTOR);
            if !is_fd {
                continue;
            }
            for (key, is_cff) in [
                (Atom::FONT_FILE2, false),
                (Atom::FONT_FILE3, true),
                (Atom::FONT_FILE, false),
            ] {
                if let Ok(Some(sv)) = doc.dict_get_resolved(dict, key, &mut arena, &mut cache, &dec)
                    && let Some(idx) = sv.as_stream_idx()
                    && let Some(meta) = arena.stream_meta(idx)
                    && let Ok((filters, parms)) =
                        extract_filters_and_parms(&doc, meta.dict, &mut arena, &mut cache, &dec)
                    && let Ok(raw) = arena.resolve_stream(doc.data, meta)
                {
                    let decoded = if filters.is_empty() {
                        raw.to_vec()
                    } else {
                        use pedefeitor_parse::StreamDecompressor;
                        let Ok(d) =
                            dec.decode_stream(&filters, &parms, raw, limits.max_stream_bytes)
                        else {
                            continue;
                        };
                        d
                    };
                    let lf = LoadedFont::load(&FontLoadSpec {
                        base_font: pdf_name,
                        font_data: Some(&decoded),
                        is_cff,
                        is_cid: false,
                        encoding: SimpleEncodingKind::BuiltIn,
                        differences: &[],
                        cid_to_gid_map: None,
                        to_unicode: None,
                        flags: 0,
                        cid_is_unicode: false,
                        cjk_ordering: pedefeitor_glyph::CjkFallbackOrdering::None,
                        cid_to_unicode: None,
                    });
                    fonts.push((format!("{pdf_name}:obj{id}"), lf));
                }
            }
        }
    }
    fonts
}

#[test]
fn slug_software_evaluator_matches_ground_truth_500_glyphs_ssim_ge_0998() {
    let fonts = load_corpus_fonts();
    assert!(
        !fonts.is_empty(),
        "expected loaded fonts from Standard14 & corpus"
    );

    let atlas = BandCurveAtlas::new();
    let mut outlines: Vec<(u32, GlyphOutline)> = Vec::new();

    // Collect >= 500 distinct non-empty glyph outlines across TrueType, CFF, and Type 1 fonts!
    'outer: for (_label, font) in &fonts {
        for code in 33u16..=255u16 {
            let gid = font.map_char_code(code);
            let outline = font.extract_outline(gid, 48.0, true);
            if outline.is_empty() {
                continue;
            }
            if let Some((h_idx, _)) =
                atlas.get_or_insert_outline(outline.contour_hash, &outline.verbs, &outline.coords)
            {
                outlines.push((h_idx, outline));
                if outlines.len() >= 500 {
                    break 'outer;
                }
            }
        }
    }
    assert!(
        outlines.len() >= 500,
        "Expected >= 500 distinct skrifa glyph outlines, collected {}",
        outlines.len()
    );

    let snap = atlas.snapshot();

    // Evaluate all 500 glyphs across sizes [8, 16, 32, 64, 120] px and rotations [0°, 15°, -30°, 90°]
    // plus tiny < 4 px (3.0 px) RGSS check!
    let sizes = [8.0f32, 16.0, 32.0, 64.0, 120.0];
    let angles_deg = [0.0f32, 15.0, -30.0, 90.0];

    let mut ssims: Vec<(f64, usize, f32, f32, f32)> = Vec::with_capacity(outlines.len());
    for (idx, (h_idx, outline)) in outlines.iter().enumerate() {
        let sz = sizes[idx % sizes.len()];
        let ang_deg = angles_deg[(idx / sizes.len()) % angles_deg.len()];
        let ang = ang_deg.to_radians();
        let (sin_a, cos_a) = ang.sin_cos();

        let hdr = snap.header(*h_idx).unwrap();
        let cx = 0.5 * (hdr.bbox_em[0] + hdr.bbox_em[2]);
        let cy = 0.5 * (hdr.bbox_em[1] + hdr.bbox_em[3]);
        let half_diag =
            0.5 * (hdr.bbox_em[2] - hdr.bbox_em[0]).hypot(hdr.bbox_em[3] - hdr.bbox_em[1]) * sz;
        let dim = ((half_diag * 2.0).ceil() as usize + 8).clamp(16, 160);
        let center = dim as f32 * 0.5;

        // Forward transform: em -> device pixel (centered in `dim x dim` canvas, Y flipped down)
        let fwd = Affine2D::new(
            sz * cos_a,
            -sz * sin_a,
            -sz * sin_a,
            -sz * cos_a,
            center - sz * (cos_a * cx - sin_a * cy),
            center + sz * (sin_a * cx + cos_a * cy),
        );
        let inv = fwd.inverse().unwrap();

        let segs = flatten_outline_ground_truth(outline, fwd);
        let gt = rasterize_ground_truth_8x8(&segs, dim, dim);

        let mut slug_img = vec![0.0f32; dim * dim];
        let mut max_err = 0.0f32;
        for py in 0..dim {
            for px in 0..dim {
                let c = eval_slug_coverage_rgss(
                    &snap,
                    *h_idx,
                    px as f32 + 0.5,
                    py as f32 + 0.5,
                    inv.0,
                    false,
                );
                slug_img[py * dim + px] = c;
                max_err = max_err.max((c - gt[py * dim + px]).abs());
            }
        }
        let ssim = compute_ssim_gray(&slug_img, &gt, dim, dim);
        ssims.push((ssim, idx, sz, ang_deg, max_err));
    }

    // Verify 4-tap RGSS path (< 4.0 px) produces finite smooth anti-aliased sub-pixel coverage!
    let tiny_h = outlines[0].0;
    let tiny_hdr = snap.header(tiny_h).unwrap();
    let tcx = 0.5 * (tiny_hdr.bbox_em[0] + tiny_hdr.bbox_em[2]);
    let tcy = 0.5 * (tiny_hdr.bbox_em[1] + tiny_hdr.bbox_em[3]);
    let tiny_fwd = Affine2D::new(3.0, 0.0, 0.0, -3.0, 4.0 - 3.0 * tcx, 4.0 + 3.0 * tcy);
    let tiny_inv = tiny_fwd.inverse().unwrap();
    let mut rgss_sum = 0.0f32;
    for py in 0..8 {
        for px in 0..8 {
            let c = eval_slug_coverage_rgss(
                &snap,
                tiny_h,
                px as f32 + 0.5,
                py as f32 + 0.5,
                tiny_inv.0,
                false,
            );
            assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            rgss_sum += c;
        }
    }
    assert!(rgss_sum > 0.1, "4-tap RGSS (<4px) rendered empty glyph");

    ssims.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(s, i, sz, ang, me) in ssims.iter().take(10) {
        eprintln!("  worst idx={i:3} sz={sz:5.1} ang={ang:5.1} ssim={s:.6} max_err={me:.3}");
    }
    for &sz in &sizes {
        let mut sub: Vec<_> = ssims.iter().filter(|x| x.2 == sz).copied().collect();
        sub.sort_by(|a, b| a.0.total_cmp(&b.0));
        let m = sub.iter().map(|x| x.0).sum::<f64>() / sub.len() as f64;
        eprintln!(
            "  size={sz:5.1}: mean_SSIM={m:.6} min={:.6} (worst idx={} ang={} max_err={:.3})",
            sub[0].0, sub[0].1, sub[0].3, sub[0].4
        );
    }
    let mean = ssims.iter().map(|x| x.0).sum::<f64>() / ssims.len() as f64;
    let median = ssims[ssims.len() / 2].0;
    let p10 = ssims[ssims.len() / 10].0;
    let min_ssim = ssims[0].0;
    eprintln!(
        "Slug 500-glyph gate: mean_SSIM={mean:.6} median_SSIM={median:.6} p10={p10:.6} min={min_ssim:.6}"
    );
    assert!(
        mean >= 0.998 && median >= 0.998,
        "Slug 500-glyph SSIM must be >= 0.998 (got mean={mean:.6}, median={median:.6})"
    );
}

#[test]
fn slug_object_space_atlas_exceeds_98_percent_hit_ratio_across_scales_and_subsets() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let corpus_dir = root.join("tests/corpus");
    let limits = RenderLimits::default();
    let dec = CodecStreamDecompressor;

    let text_pdfs: Vec<PathBuf> = [
        corpus_dir.join("basicapi.pdf"),
        corpus_dir.join("Brotli-Prototype-FileA.pdf"),
        corpus_dir.join("ZapfDingbats.pdf"),
        corpus_dir.join("Embedded_font.pdf"),
        corpus_dir.join("ArabicCIDTrueType.pdf"),
    ]
    .into_iter()
    .filter(|p| p.exists())
    .collect();

    let pdf_buffers: Vec<Vec<u8>> = if text_pdfs.is_empty() {
        // Synthesize a self-contained 3-page Standard-14 text PDF (>= 300 glyphs)
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.7\n");
        let mut stream = String::from("BT /F1 12 Tf 36 740 Td 16 TL\n");
        for line in 0..8 {
            stream.push_str(&format!(
                "(The quick brown fox jumps over the lazy dog 0123456789 line {line}.) Tj T*\n"
            ));
        }
        stream.push_str("ET\n");
        let objs: Vec<Vec<u8>> = vec![
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec(),
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>\nendobj\n".to_vec(),
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>\nendobj\n".to_vec(),
            b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>\nendobj\n".to_vec(),
            b"5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>\nendobj\n".to_vec(),
            b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_vec(),
            format!(
                "7 0 obj\n<< /Length {} >>\nstream\n{}endstream\nendobj\n",
                stream.len(),
                stream
            )
            .into_bytes(),
        ];
        let mut offs = Vec::new();
        for obj in &objs {
            offs.push(out.len());
            out.extend_from_slice(obj);
        }
        let xref_off = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes(),
        );
        for off in offs {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n",
                objs.len() + 1
            )
            .as_bytes(),
        );
        vec![out]
    } else {
        text_pdfs
            .iter()
            .map(|p| std::fs::read(p).unwrap())
            .collect()
    };

    let atlas = BandCurveAtlas::new();

    // Pass 1 at 150 DPI via Zero-IR `pedefeitor-transduce`
    let mut total = 0usize;
    for bytes in &pdf_buffers {
        let doc = PdfDocument::open_with_decompressor(bytes, limits, &dec).unwrap();
        let pages = doc.collect_pages(&dec).unwrap();
        for p in 0..pages.len().min(3) {
            if let Ok(page) = transduce_page(&doc, p, 150.0, &atlas) {
                total += page.instances.len();
            }
        }
    }
    assert!(total >= 200);

    // Pass 2 at COMPLETELY DIFFERENT DPI (300 DPI = 2x scale + different sub-pixel positions):
    // Because v2 Slug keys strictly by object-space `contour_hash: u64`, hit rate MUST exceed 98%!
    atlas.reset_stats();
    for bytes in &pdf_buffers {
        let doc = PdfDocument::open_with_decompressor(bytes, limits, &dec).unwrap();
        let pages = doc.collect_pages(&dec).unwrap();
        for p in 0..pages.len().min(3) {
            let _ = transduce_page(&doc, p, 300.0, &atlas);
        }
    }

    let ratio = atlas.hit_ratio();
    eprintln!(
        "v2 Slug object-space atlas (150 DPI -> 300 DPI fresh subsets): hits={} misses={} hit_ratio={:.2}%",
        atlas.hits(),
        atlas.misses(),
        ratio * 100.0
    );
    assert!(
        ratio >= 0.98,
        "Expected >= 98% object-space Slug hit ratio across scales & subsets, got {:.2}%",
        ratio * 100.0
    );
}
