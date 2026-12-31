//! Self-contained unit & fuzzing regression suite for native pure-Rust `JBIG2Decode` and `JPXDecode`.

use pedefeitor_codec::{
    BilevelSource, decode_bilevel_bitplane, decode_jbig2, decode_jpx, decode_jpx_with_options,
    decode_jpx_with_palette,
};
use pedefeitor_core::DARWIN_VM_PAGE_SIZE;

/// Build a minimal valid JBIG2 embedded segment header (1-byte page assoc, 0 referred segments).
fn jbig2_seg(seg_num: u32, seg_type: u8, page_assoc: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(11 + payload.len());
    out.extend_from_slice(&seg_num.to_be_bytes());
    out.push(seg_type & 0x3F);
    out.push(0x00); // 0 referred segments
    out.push(page_assoc);
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Build a 19-byte Page Information segment payload (segment type 48).
fn jbig2_page_info(w: u32, h: u32, default_pixel: u8) -> Vec<u8> {
    let mut p = Vec::with_capacity(19);
    p.extend_from_slice(&w.to_be_bytes());
    p.extend_from_slice(&h.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes()); // x_res
    p.extend_from_slice(&0u32.to_be_bytes()); // y_res
    p.push((default_pixel & 1) << 2); // flags
    p.extend_from_slice(&0u16.to_be_bytes()); // striping
    p
}

/// Build a minimal valid Immediate Generic Region (type 38) using MMR (Group 4) encoding.
fn jbig2_mmr_region(w: u32, h: u32, x: u32, y: u32, comb_op: u8, mmr_payload: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(18 + mmr_payload.len());
    p.extend_from_slice(&w.to_be_bytes());
    p.extend_from_slice(&h.to_be_bytes());
    p.extend_from_slice(&x.to_be_bytes());
    p.extend_from_slice(&y.to_be_bytes());
    p.push(comb_op & 7);
    p.push(0x01); // gb_flags: MMR = 1
    p.extend_from_slice(mmr_payload);
    p
}

#[test]
fn native_jbig2_mmr_and_1bpp_page_aligned_slab() {
    // 16x2 page, default white (0 in JBIG2 -> 1 in PDF DeviceGray).
    // MMR region 16x2 with all-white lines (V(0)='1', V(0)='1') + EOFB (`000000000001 000000000001`).
    let mut stream = Vec::new();
    stream.extend_from_slice(&jbig2_seg(0, 48, 1, &jbig2_page_info(16, 2, 0)));
    // Row 0: Horizontal mode (`001`) white run 0 (`00110101`) + black run 8 (`000101`) + V(0) (`1`)
    // Row 1: V(0) (`1`) + V(0) (`1`) -> copies row 0 (first 8 px black, next 8 px white)
    // Bits: 001_00110101_000101_1 _ 1_1 _ 000000000001_000000000001
    // = 00100110 10100010 11110000 00000001 00000000 00010000
    let mmr = [
        0b0010_0110u8,
        0b1010_0010,
        0b1111_0000,
        0b0000_0001,
        0b0000_0000,
        0b0001_0000,
    ];
    stream.extend_from_slice(&jbig2_seg(
        1,
        38,
        1,
        &jbig2_mmr_region(16, 2, 0, 0, 0, &mmr),
    ));
    stream.extend_from_slice(&jbig2_seg(2, 49, 1, &[])); // End of Page

    let out = decode_jbig2(&stream, None, 1024 * 1024).expect("decode_jbig2");
    // In PDF DeviceGray polarity (0=black, 1=white): first 8 px = 0x00, next 8 px = 0xFF!
    assert_eq!(out, vec![0x00, 0xFF, 0x00, 0xFF]);

    let bp = decode_bilevel_bitplane(
        BilevelSource::Jbig2 {
            data: &stream,
            globals: None,
            width_hint: 16,
            height_hint: 2,
        },
        1024 * 1024,
    )
    .expect("decode_bilevel_bitplane");
    assert_eq!((bp.width, bp.height, bp.row_stride_bytes), (16, 2, 2));
    assert_eq!(bp.data.as_slice(), &[0x00, 0xFF, 0x00, 0xFF]);
    assert_eq!((bp.data.as_ptr() as usize) % DARWIN_VM_PAGE_SIZE, 0);
}

#[test]
fn native_jbig2_unknown_height_stripe_and_default_black_page() {
    // Unknown height (`0xFFFF_FFFF`) with default_pixel = 1 (black) + EndOfStripe at row 3 -> 4 rows black (0x00 in PDF).
    let mut stream = Vec::new();
    stream.extend_from_slice(&jbig2_seg(0, 48, 1, &jbig2_page_info(8, 0xFFFF_FFFF, 1)));
    stream.extend_from_slice(&jbig2_seg(1, 50, 1, &3u32.to_be_bytes())); // EndOfStripe(y=3 -> height=4)
    stream.extend_from_slice(&jbig2_seg(2, 49, 1, &[]));
    let out = decode_jbig2(&stream, None, 1024 * 1024).expect("unknown height striped page");
    assert_eq!(out, vec![0x00, 0x00, 0x00, 0x00]);
}

/// Construct a minimal valid raw J2C codestream (`w x h`, `nc` unsigned 8-bit components,
/// `nl` reversible 5/3 decomposition levels, all-zero packets -> mid-gray 128 after DC level shift).
fn build_minimal_j2c(w: u32, h: u32, nc: u16, nl: u8, reversible_53: bool) -> Vec<u8> {
    let mut cs = Vec::new();
    // SOC
    cs.extend_from_slice(&[0xFF, 0x4F]);
    // SIZ
    let lsiz = 38 + 3 * nc;
    cs.extend_from_slice(&[0xFF, 0x51]);
    cs.extend_from_slice(&lsiz.to_be_bytes());
    cs.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
    cs.extend_from_slice(&w.to_be_bytes()); // Xsiz
    cs.extend_from_slice(&h.to_be_bytes()); // Ysiz
    cs.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    cs.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    cs.extend_from_slice(&w.to_be_bytes()); // XTsiz
    cs.extend_from_slice(&h.to_be_bytes()); // YTsiz
    cs.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    cs.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    cs.extend_from_slice(&nc.to_be_bytes());
    for _ in 0..nc {
        cs.extend_from_slice(&[7, 1, 1]); // 8-bit unsigned, 1x1 sampling
    }
    // COD
    cs.extend_from_slice(&[
        0xFF,
        0x52,
        0x00,
        0x0C,
        0x00, // Scod
        0x00, // LRCP
        0x00,
        0x01, // 1 layer
        0x00, // MCT = 0
        nl,   // num_decomp
        0x04, // cblk 64x64
        0x04,
        0x00, // cblk style
        u8::from(reversible_53),
    ]);
    // QCD
    let n_sb = 1 + 3 * (nl as usize);
    if reversible_53 {
        let lqcd = (3 + n_sb) as u16;
        cs.extend_from_slice(&[0xFF, 0x5C]);
        cs.extend_from_slice(&lqcd.to_be_bytes());
        cs.push(0x40); // guard=2, style=0 (reversible)
        cs.resize(cs.len() + n_sb, 0x40); // exp=8
    } else {
        cs.extend_from_slice(&[0xFF, 0x5C, 0x00, 0x05, 0x41, 0x40, 0x00]); // derived 9/7
    }
    // SOT + SOD + empty packets (`0x00` per resolution * comp) + EOC
    let pkt_count = (nl as usize + 1) * (nc as usize);
    let psot = (12 + 2 + pkt_count) as u32;
    cs.extend_from_slice(&[0xFF, 0x90, 0x00, 0x0A, 0x00, 0x00]);
    cs.extend_from_slice(&psot.to_be_bytes());
    cs.extend_from_slice(&[0x00, 0x01]);
    cs.extend_from_slice(&[0xFF, 0x93]); // SOD
    cs.resize(cs.len() + pkt_count, 0x00); // all empty packets
    cs.extend_from_slice(&[0xFF, 0xD9]); // EOC
    cs
}

#[test]
fn native_jpx_reversible_irreversible_and_dwt_level_skipping() {
    // 1. Reversible 5/3 64x64 RGB with 3 decomp levels -> DC level shift yields 128 across all channels.
    let j2c_53 = build_minimal_j2c(64, 64, 3, 3, true);
    let full = decode_jpx(&j2c_53, 1024 * 1024).expect("decode_jpx 5/3");
    assert_eq!(
        (
            full.width,
            full.height,
            full.components,
            full.has_alpha,
            full.is_cmyk
        ),
        (64, 64, 3, false, false)
    );
    assert_eq!(full.data.len(), 64 * 64 * 3);
    assert!(full.data.iter().all(|&b| b == 128));

    // 2. Resolution-aware DWT skipping: target (16, 16) skips 2 levels -> 16x16 output!
    let reduced = decode_jpx_with_options(&j2c_53, true, Some((16, 16)), 1024 * 1024)
        .expect("decode_jpx reduced");
    assert_eq!(
        (reduced.width, reduced.height, reduced.components),
        (16, 16, 3)
    );
    assert!(reduced.data.iter().all(|&b| b == 128));

    // 3. Irreversible 9/7 32x32 Gray with 2 decomp levels
    let j2c_97 = build_minimal_j2c(32, 32, 1, 2, false);
    let gray = decode_jpx_with_palette(&j2c_97, true, 1024 * 1024).expect("decode_jpx 9/7");
    assert_eq!((gray.width, gray.height, gray.components), (32, 32, 1));
    assert!(gray.data.iter().all(|&b| b == 128));
}

#[test]
fn native_jpx_and_jbig2_hostile_fuzz_never_panic() {
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u8 = || -> u8 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xFF) as u8
    };

    // Hostile oversized tile-grid SIZ header must be rejected by LimitExceeded
    let mut hostile_siz = build_minimal_j2c(16, 16, 1, 0, true);
    // Patch Xsiz=16384, Ysiz=16384, XTsiz=16, YTsiz=16 -> 1,048,576 tiles!
    hostile_siz[8..12].copy_from_slice(&16384u32.to_be_bytes());
    hostile_siz[12..16].copy_from_slice(&16384u32.to_be_bytes());
    hostile_siz[24..28].copy_from_slice(&16u32.to_be_bytes());
    hostile_siz[28..32].copy_from_slice(&16u32.to_be_bytes());
    assert!(decode_jpx(&hostile_siz, 4 * 1024 * 1024).is_err());

    // Random mutations of valid J2C and JBIG2 streams must never panic
    let base_j2c = build_minimal_j2c(32, 32, 3, 2, true);
    for _ in 0..200 {
        let mut buf = base_j2c.clone();
        for _ in 0..4 {
            let idx = (next_u8() as usize) % buf.len();
            buf[idx] = next_u8();
        }
        let _ = decode_jpx(&buf, 2 * 1024 * 1024);
    }

    let mut base_jb = jbig2_seg(0, 48, 1, &jbig2_page_info(32, 16, 0));
    base_jb.extend_from_slice(&jbig2_seg(
        1,
        38,
        1,
        &jbig2_mmr_region(32, 16, 0, 0, 0, &[0xFF; 8]),
    ));
    for _ in 0..200 {
        let mut buf = base_jb.clone();
        for _ in 0..4 {
            let idx = (next_u8() as usize) % buf.len();
            buf[idx] = next_u8();
        }
        let _ = decode_jbig2(&buf, None, 2 * 1024 * 1024);
    }
}
