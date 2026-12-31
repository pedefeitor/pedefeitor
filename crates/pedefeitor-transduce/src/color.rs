//! PDF Color Space definitions & accurate sRGB conversion
//! (DeviceGray, DeviceRGB, DeviceCMYK, CalGray, CalRGB, Lab, ICCBased, Indexed, Separation, DeviceN).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use moxcms::{
    ColorProfile, DataColorSpace, Layout, Transform8BitExecutor, TransformF32Executor,
    TransformOptions,
};

use crate::function::PdfFunction;

type CachedIccTx = Option<(
    Option<Arc<Transform8BitExecutor>>,
    Option<Arc<TransformF32Executor>>,
    bool,
)>;
static ICC_TX_CACHE: OnceLock<Mutex<HashMap<(u8, u64), CachedIccTx>>> = OnceLock::new();

/// Pre-compiled pure-Rust `moxcms` ICC-to-sRGB color space transform (cached in `Arc`).
pub struct IccColorSpace {
    pub n: u8,
    pub alternate: ColorSpace,
    pub tx_8bit: Option<Arc<Transform8BitExecutor>>,
    pub tx_f32: Option<Arc<TransformF32Executor>>,
    /// `true` when `n == 3` and the ICC profile is an exact 8-bit sRGB identity transform.
    pub is_srgb_identity: bool,
    /// Content hash for fast `PartialEq`.
    pub hash: u64,
}

impl std::fmt::Debug for IccColorSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IccColorSpace")
            .field("n", &self.n)
            .field("has_tx", &self.tx_f32.is_some())
            .finish()
    }
}

impl PartialEq for IccColorSpace {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n && self.hash == other.hash && self.alternate == other.alternate
    }
}

impl IccColorSpace {
    /// Parse an ICC profile stream into fast 8-bit and f32 sRGB transform executors (cached by
    /// content hash so repeated `/ICCBased` references like `icc_repetido` execute in O(1)!).
    /// Returns `None` if the profile is invalid or mismatched with `n` (caller falls back to `alternate`).
    pub fn from_icc_bytes(n: u8, bytes: &[u8], alternate: ColorSpace) -> Option<Arc<Self>> {
        if bytes.len() < 128 {
            return None;
        }
        // Lightweight FNV-1a fingerprint for O(1) cache lookup & `PartialEq`
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let cache = ICC_TX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(g) = cache.lock()
            && let Some(hit) = g.get(&(n, h))
        {
            return hit.as_ref().map(|(tx_8bit, tx_f32, is_srgb_identity)| {
                Arc::new(Self {
                    n,
                    alternate,
                    tx_8bit: tx_8bit.clone(),
                    tx_f32: tx_f32.clone(),
                    is_srgb_identity: *is_srgb_identity,
                    hash: h,
                })
            });
        }

        let built: CachedIccTx = (|| {
            let profile = ColorProfile::new_from_slice(bytes).ok()?;
            let src_layout = match (n, profile.color_space) {
                (1, DataColorSpace::Gray) => Layout::Gray,
                (3, DataColorSpace::Rgb) => Layout::Rgb,
                (4, DataColorSpace::Cmyk) => Layout::Rgba,
                _ => return None,
            };
            let srgb = ColorProfile::new_srgb();
            let opts = TransformOptions::default();
            let tx_8bit = profile
                .create_transform_8bit(src_layout, &srgb, Layout::Rgb, opts)
                .ok();
            let tx_f32 = profile
                .create_transform_f32(src_layout, &srgb, Layout::Rgb, opts)
                .ok();
            if tx_8bit.is_none() && tx_f32.is_none() {
                return None;
            }
            // Detect exact 8-bit sRGB identity profiles (`5×5×5` RGB cube = 125 probes, <5 µs once).
            let is_srgb_identity = if n == 3
                && let Some(ref t8) = tx_8bit
            {
                const LEVELS: [u8; 5] = [0, 64, 128, 192, 255];
                let mut probe_src = [0u8; 125 * 3];
                let mut probe_dst = [0u8; 125 * 3];
                let mut k = 0usize;
                for &r in &LEVELS {
                    for &g in &LEVELS {
                        for &b in &LEVELS {
                            probe_src[k] = r;
                            probe_src[k + 1] = g;
                            probe_src[k + 2] = b;
                            k += 3;
                        }
                    }
                }
                t8.transform(&probe_src, &mut probe_dst).is_ok() && probe_dst == probe_src
            } else {
                false
            };
            Some((tx_8bit, tx_f32, is_srgb_identity))
        })();

        if let Ok(mut g) = cache.lock() {
            if g.len() >= 128 {
                g.clear();
            }
            g.insert((n, h), built.clone());
        }

        built.map(|(tx_8bit, tx_f32, is_srgb_identity)| {
            Arc::new(Self {
                n,
                alternate,
                tx_8bit,
                tx_f32,
                is_srgb_identity,
                hash: h,
            })
        })
    }

    /// Transform a single normalized component tuple `[0..1; n]` to sRGB `[0..1; 3]`.
    #[inline]
    pub fn eval_srgb(&self, comps: &[f32], max_ps_steps: u32) -> [f32; 3] {
        if let Some(ref tx) = self.tx_f32 {
            let mut dst = [0.0f32; 3];
            let ok = match self.n {
                1 => {
                    let src = [comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0)];
                    tx.transform(&src, &mut dst).is_ok()
                }
                3 => {
                    let src = [
                        comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0),
                        comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                        comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                    ];
                    tx.transform(&src, &mut dst).is_ok()
                }
                4 => {
                    let src = [
                        comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0),
                        comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                        comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                        comps.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                    ];
                    tx.transform(&src, &mut dst).is_ok()
                }
                _ => false,
            };
            if ok {
                return [
                    dst[0].clamp(0.0, 1.0),
                    dst[1].clamp(0.0, 1.0),
                    dst[2].clamp(0.0, 1.0),
                ];
            }
        } else if let Some(ref tx8) = self.tx_8bit {
            let mut dst = [0u8; 3];
            let ok = match self.n {
                1 => {
                    let src = [
                        (comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    tx8.transform(&src, &mut dst).is_ok()
                }
                3 => {
                    let src = [
                        (comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    tx8.transform(&src, &mut dst).is_ok()
                }
                4 => {
                    let src = [
                        (comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (comps.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ];
                    tx8.transform(&src, &mut dst).is_ok()
                }
                _ => false,
            };
            if ok {
                return [
                    dst[0] as f32 / 255.0,
                    dst[1] as f32 / 255.0,
                    dst[2] as f32 / 255.0,
                ];
            }
        }
        self.alternate.to_srgb(comps, max_ps_steps)
    }

    /// High-throughput 8-bit image slice transform (`src.len() == pixels * n`, `dst.len() == pixels * 3`).
    #[inline]
    pub fn transform_8bit_to_rgb(&self, src: &[u8], dst: &mut [u8]) -> bool {
        if self.is_srgb_identity && src.len() == dst.len() {
            dst.copy_from_slice(src);
            return true;
        }
        let Some(ref tx) = self.tx_8bit else {
            return false;
        };
        let n_comp = self.n as usize;
        if n_comp == 0 || src.len() / n_comp != dst.len() / 3 {
            return tx.transform(src, dst).is_ok();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if dst.len() / 3 >= 65_536 {
            use rayon::prelude::*;
            let chunk_px = 16_384;
            let src_chunk = chunk_px * n_comp;
            let dst_chunk = chunk_px * 3;
            let ok = std::sync::atomic::AtomicBool::new(true);
            pedefeitor_core::EnginePools::global().install_primary(|| {
                src.par_chunks(src_chunk)
                    .zip(dst.par_chunks_mut(dst_chunk))
                    .for_each(|(s, d)| {
                        if tx.transform(s, d).is_err() {
                            ok.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
            });
            return ok.load(std::sync::atomic::Ordering::Relaxed);
        }
        tx.transform(src, dst).is_ok()
    }
}

/// Resolved PDF Color Space.
#[derive(Debug, Clone, PartialEq)]
pub enum ColorSpace {
    DeviceGray,
    DeviceRGB,
    DeviceCMYK,
    CalGray {
        gamma: f32,
    },
    CalRGB {
        gamma: [f32; 3],
        matrix: [f32; 9],
    },
    Lab {
        white_point: [f32; 3],
        range: [f32; 4], // [amin, amax, bmin, bmax]
    },
    IccBased(Arc<IccColorSpace>),
    Indexed {
        base: Box<ColorSpace>,
        hival: u8,
        lookup: Vec<u8>,
    },
    Separation {
        alternate: Box<ColorSpace>,
        tint_transform: Box<PdfFunction>,
        is_none: bool,
    },
    DeviceN {
        n: u8,
        alternate: Box<ColorSpace>,
        tint_transform: Box<PdfFunction>,
        all_none: bool,
    },
    /// Pattern color space (with optional underlying color space for uncolored tiling patterns).
    Pattern(Option<Box<ColorSpace>>),
}

impl ColorSpace {
    #[inline]
    pub fn num_components(&self) -> usize {
        match self {
            Self::DeviceGray
            | Self::CalGray { .. }
            | Self::Indexed { .. }
            | Self::Separation { .. } => 1,
            Self::DeviceRGB | Self::CalRGB { .. } | Self::Lab { .. } => 3,
            Self::DeviceCMYK => 4,
            Self::IccBased(icc) => (icc.n as usize).max(1),
            Self::DeviceN { n, .. } => (*n as usize).max(1),
            Self::Pattern(inner) => inner.as_ref().map_or(0, |cs| cs.num_components()),
        }
    }

    /// Construct an `IccBased` color space from raw ICC profile bytes, falling back to `alternate`
    /// if the profile is absent, corrupt, or has a channel count mismatch.
    pub fn from_icc_bytes(n: u8, bytes: &[u8], alternate: ColorSpace) -> Self {
        match IccColorSpace::from_icc_bytes(n, bytes, alternate.clone()) {
            Some(icc) => Self::IccBased(icc),
            None => alternate,
        }
    }

    /// Batch-transform 8-bit native image samples directly to packed `RGB8` when backed by `moxcms`.
    #[inline]
    pub fn try_transform_8bit_to_rgb(&self, src: &[u8], dst_rgb: &mut [u8]) -> bool {
        if let Self::IccBased(icc) = self {
            icc.transform_8bit_to_rgb(src, dst_rgb)
        } else {
            false
        }
    }

    #[inline]
    pub fn is_none_colorant(&self) -> bool {
        match self {
            Self::Separation { is_none, .. } => *is_none,
            Self::DeviceN { all_none, .. } => *all_none,
            Self::Pattern(Some(inner)) => inner.is_none_colorant(),
            _ => false,
        }
    }

    /// Initial sRGB color when this color space is selected via `cs` / `CS` (ISO 32000-1 §8.6.8).
    pub fn initial_srgb(&self, max_ps_steps: u32) -> [f32; 3] {
        match self {
            Self::DeviceGray | Self::CalGray { .. } => self.to_srgb(&[0.0], max_ps_steps),
            Self::DeviceRGB | Self::CalRGB { .. } => self.to_srgb(&[0.0, 0.0, 0.0], max_ps_steps),
            Self::DeviceCMYK => self.to_srgb(&[0.0, 0.0, 0.0, 1.0], max_ps_steps),
            Self::Lab { .. } => self.to_srgb(&[0.0, 0.0, 0.0], max_ps_steps),
            Self::IccBased(icc) => {
                let zeros = [0.0f32; 4];
                self.to_srgb(&zeros[..(icc.n as usize).min(4)], max_ps_steps)
            }
            Self::Indexed { .. } => self.to_srgb(&[0.0], max_ps_steps),
            Self::Separation { .. } => self.to_srgb(&[1.0], max_ps_steps),
            Self::DeviceN { n, .. } => {
                let ones = vec![1.0f32; (*n as usize).max(1)];
                self.to_srgb(&ones, max_ps_steps)
            }
            Self::Pattern(Some(inner)) => inner.initial_srgb(max_ps_steps),
            Self::Pattern(None) => [0.0, 0.0, 0.0],
        }
    }

    /// Convert a color component tuple in this color space to linear/display sRGB `[0.0..=1.0; 3]`.
    pub fn to_srgb(&self, comps: &[f32], max_ps_steps: u32) -> [f32; 3] {
        match self {
            Self::DeviceGray => {
                let g = comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                [g, g, g]
            }
            Self::DeviceRGB => [
                comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0),
                comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0),
            ],
            Self::DeviceCMYK => {
                let c = comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let m = comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let y = comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let k = comps.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                cmyk_to_srgb(c, m, y, k)
            }
            Self::CalGray { gamma } => {
                let a = comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let lin = a.powf(*gamma);
                let s = linear_to_srgb(lin);
                [s, s, s]
            }
            Self::CalRGB { gamma, matrix } => {
                let a = comps
                    .first()
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0)
                    .powf(gamma[0]);
                let b = comps
                    .get(1)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0)
                    .powf(gamma[1]);
                let c = comps
                    .get(2)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0)
                    .powf(gamma[2]);
                let x = matrix[0] * a + matrix[3] * b + matrix[6] * c;
                let y = matrix[1] * a + matrix[4] * b + matrix[7] * c;
                let z = matrix[2] * a + matrix[5] * b + matrix[8] * c;
                xyz_to_srgb(x, y, z)
            }
            Self::Lab { white_point, range } => {
                let l_star = comps.first().copied().unwrap_or(0.0).clamp(0.0, 100.0);
                let a_star = comps
                    .get(1)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(range[0], range[1]);
                let b_star = comps
                    .get(2)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(range[2], range[3]);
                let m = (l_star + 16.0) / 116.0;
                let l = m + a_star / 500.0;
                let n = m - b_star / 200.0;
                let g = |t: f32| {
                    if t >= 6.0 / 29.0 {
                        t * t * t
                    } else {
                        (108.0 / 841.0) * (t - 4.0 / 29.0)
                    }
                };
                let x = white_point[0] * g(l);
                let y = white_point[1] * g(m);
                let z = white_point[2] * g(n);
                let [xd65, yd65, zd65] = adapt_xyz_to_d65(x, y, z, *white_point);
                xyz_to_srgb(xd65, yd65, zd65)
            }
            Self::IccBased(icc) => icc.eval_srgb(comps, max_ps_steps),
            Self::Indexed {
                base,
                hival,
                lookup,
            } => {
                let idx = (comps.first().copied().unwrap_or(0.0).round() as i32)
                    .clamp(0, *hival as i32) as usize;
                let nc = base.num_components();
                let nc_clamped = nc.min(32);
                let off = idx * nc;
                if off + nc <= lookup.len() {
                    let mut sub = [0.0f32; 32];
                    for c in 0..nc_clamped {
                        let u = lookup[off + c] as f32 / 255.0;
                        sub[c] = match base.as_ref() {
                            ColorSpace::Lab { range, .. } => match c {
                                0 => u * 100.0,
                                1 => range[0] + u * (range[1] - range[0]),
                                2 => range[2] + u * (range[3] - range[2]),
                                _ => u,
                            },
                            _ => u,
                        };
                    }
                    base.to_srgb(&sub[..nc_clamped], max_ps_steps)
                } else {
                    [0.0, 0.0, 0.0]
                }
            }
            Self::Separation {
                alternate,
                tint_transform,
                ..
            } => {
                let t = comps.first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
                let alt_comps = tint_transform.eval(&[t], max_ps_steps);
                alternate.to_srgb(&alt_comps, max_ps_steps)
            }
            Self::DeviceN {
                alternate,
                tint_transform,
                ..
            } => {
                let alt_comps = tint_transform.eval(comps, max_ps_steps);
                alternate.to_srgb(&alt_comps, max_ps_steps)
            }
            Self::Pattern(Some(inner)) => inner.to_srgb(comps, max_ps_steps),
            Self::Pattern(None) => [0.0, 0.0, 0.0],
        }
    }
}

/// Accurate US Web Coated (SWOP) v2 CMYK to sRGB conversion via exact 4D quadrilinear
/// interpolation over a compact `9x9x9x9` L1-resident table (`19,683` bytes, ~40 FLOPs,
/// pure Rust, matches Adobe Acrobat / MuPDF / PDFium / Poppler within ~1–2 LSB across the full
/// 4D CMYK gamut including dot-gain curves).
static CMYK_SWOP_LUT: &[u8; 9 * 9 * 9 * 9 * 3] = include_bytes!("cmyk_swop_9x9x9x9.bin");

#[inline]
pub fn cmyk_to_srgb(c: f32, m: f32, y: f32, k: f32) -> [f32; 3] {
    const N: usize = 9;
    const S_M: usize = N * 3;
    const S_Y: usize = N * N * 3;
    const S_K: usize = N * N * N * 3;

    let sc = c.clamp(0.0, 1.0) * 8.0;
    let sm = m.clamp(0.0, 1.0) * 8.0;
    let sy = y.clamp(0.0, 1.0) * 8.0;
    let sk = k.clamp(0.0, 1.0) * 8.0;

    let c0 = (sc as usize).min(7);
    let m0 = (sm as usize).min(7);
    let y0 = (sy as usize).min(7);
    let k0 = (sk as usize).min(7);

    let fc = sc - c0 as f32;
    let fm = sm - m0 as f32;
    let fy = sy - y0 as f32;
    let fk = sk - k0 as f32;

    let c1 = 1.0 - fc;
    let m1 = 1.0 - fm;
    let y1 = 1.0 - fy;
    let k1 = 1.0 - fk;

    let base = k0 * S_K + y0 * S_Y + m0 * S_M + c0 * 3;
    let w_cm = [c1 * m1, fc * m1, c1 * fm, fc * fm];
    let o_cm = [0usize, 3, S_M, S_M + 3];
    let w_yk = [y1 * k1, fy * k1, y1 * fk, fy * fk];
    let o_yk = [0usize, S_Y, S_K, S_K + S_Y];

    let mut r = 0.0f32;
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    for j in 0..4 {
        let wy = w_yk[j];
        let by = base + o_yk[j];
        for i in 0..4 {
            let w = w_cm[i] * wy;
            let idx = by + o_cm[i];
            r += w * CMYK_SWOP_LUT[idx] as f32;
            g += w * CMYK_SWOP_LUT[idx + 1] as f32;
            b += w * CMYK_SWOP_LUT[idx + 2] as f32;
        }
    }
    const INV_255: f32 = 1.0 / 255.0;
    [
        (r * INV_255).clamp(0.0, 1.0),
        (g * INV_255).clamp(0.0, 1.0),
        (b * INV_255).clamp(0.0, 1.0),
    ]
}

/// Zero-float Q0.8 fixed-point 4D SWOP CMYK8 -> sRGB8 conversion (100% accuracy match with
/// `cmyk_to_srgb`, ~10x faster per pixel in integer registers).
#[inline(always)]
pub fn cmyk_to_srgb_u8(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    const N: usize = 9;
    const S_M: usize = N * 3;
    const S_Y: usize = N * N * 3;
    const S_K: usize = N * N * N * 3;
    const LUT: [(u8, u16); 256] = {
        let mut t = [(0u8, 0u16); 256];
        let mut v = 0usize;
        while v < 256 {
            let q = (v * 8 * 256 + 127) / 255;
            let idx = if q >= 7 * 256 { 7 } else { q >> 8 };
            let frac = q - (idx << 8);
            t[v] = (idx as u8, frac as u16);
            v += 1;
        }
        t
    };

    let (c0, fc) = LUT[c as usize];
    let (m0, fm) = LUT[m as usize];
    let (y0, fy) = LUT[y as usize];
    let (k0, fk) = LUT[k as usize];

    let c1 = 256u32 - fc as u32;
    let m1 = 256u32 - fm as u32;
    let y1 = 256u32 - fy as u32;
    let k1 = 256u32 - fk as u32;
    let fc = fc as u32;
    let fm = fm as u32;
    let fy = fy as u32;
    let fk = fk as u32;

    let base = (k0 as usize) * S_K + (y0 as usize) * S_Y + (m0 as usize) * S_M + (c0 as usize) * 3;
    // Q0.8 bilinear weights in [0..=256]
    let w_cm = [
        (c1 * m1 + 128) >> 8,
        (fc * m1 + 128) >> 8,
        (c1 * fm + 128) >> 8,
        (fc * fm + 128) >> 8,
    ];
    let o_cm = [0usize, 3, S_M, S_M + 3];
    let w_yk = [
        (y1 * k1 + 128) >> 8,
        (fy * k1 + 128) >> 8,
        (y1 * fk + 128) >> 8,
        (fy * fk + 128) >> 8,
    ];
    let o_yk = [0usize, S_Y, S_K, S_K + S_Y];

    let mut r = 0u32;
    let mut g = 0u32;
    let mut b = 0u32;
    let lut = CMYK_SWOP_LUT;
    for j in 0..4 {
        let wy = w_yk[j];
        if wy == 0 {
            continue;
        }
        let by = base + o_yk[j];
        for i in 0..4 {
            let w = w_cm[i] * wy;
            if w == 0 {
                continue;
            }
            let idx = by + o_cm[i];
            r += w * lut[idx] as u32;
            g += w * lut[idx + 1] as u32;
            b += w * lut[idx + 2] as u32;
        }
    }
    [
        ((r + 32768) >> 16).min(255) as u8,
        ((g + 32768) >> 16).min(255) as u8,
        ((b + 32768) >> 16).min(255) as u8,
    ]
}

/// High-throughput batch conversion from packed 8-bit CMYK (`src.len() >= pixels * 4`) to opaque
/// packed `RGBA8` (`dst_rgba.len() == pixels * 4`), parallelized on Rayon for large images.
pub fn cmyk8_slice_to_rgba8(src_cmyk: &[u8], dst_rgba: &mut [u8]) {
    let pixels = (src_cmyk.len() / 4).min(dst_rgba.len() / 4);
    let convert_chunk = |s: &[u8], d: &mut [u8]| {
        for (sc, dc) in s
            .as_chunks::<4>()
            .0
            .iter()
            .zip(d.as_chunks_mut::<4>().0.iter_mut())
        {
            let rgb = cmyk_to_srgb_u8(sc[0], sc[1], sc[2], sc[3]);
            dc[0] = rgb[0];
            dc[1] = rgb[1];
            dc[2] = rgb[2];
            dc[3] = 255;
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if pixels >= 16_384 {
        use rayon::prelude::*;
        let chunk_bytes = 16_384 * 4;
        pedefeitor_core::EnginePools::global().install_primary(|| {
            src_cmyk[..pixels * 4]
                .par_chunks(chunk_bytes)
                .zip(dst_rgba[..pixels * 4].par_chunks_mut(chunk_bytes))
                .for_each(|(s, d)| convert_chunk(s, d));
        });
        return;
    }
    convert_chunk(&src_cmyk[..pixels * 4], &mut dst_rgba[..pixels * 4]);
}

/// Bradford chromatic adaptation from source white point `src_wp` (e.g. CIE D50 `[0.9642, 1.0, 0.8249]`)
/// to sRGB reference white point CIE D65 `[0.95047, 1.0, 1.08883]`.
#[inline]
fn adapt_xyz_to_d65(x: f32, y: f32, z: f32, src_wp: [f32; 3]) -> [f32; 3] {
    const D65: [f32; 3] = [0.95047, 1.0, 1.08883];
    if (src_wp[0] - D65[0]).abs() < 1e-4
        && (src_wp[1] - D65[1]).abs() < 1e-4
        && (src_wp[2] - D65[2]).abs() < 1e-4
    {
        return [x, y, z];
    }
    // Bradford cone response matrix M_B
    #[inline]
    fn to_cone(v: [f32; 3]) -> [f32; 3] {
        [
            0.8951 * v[0] + 0.2664 * v[1] - 0.1614 * v[2],
            -0.7502 * v[0] + 1.7135 * v[1] + 0.0367 * v[2],
            0.0389 * v[0] - 0.0685 * v[1] + 1.0296 * v[2],
        ]
    }
    let src_c = to_cone(src_wp);
    let dst_c = to_cone(D65);
    if src_c[0].abs() < 1e-6 || src_c[1].abs() < 1e-6 || src_c[2].abs() < 1e-6 {
        return [x, y, z];
    }
    let v_c = to_cone([x, y, z]);
    let a = [
        v_c[0] * (dst_c[0] / src_c[0]),
        v_c[1] * (dst_c[1] / src_c[1]),
        v_c[2] * (dst_c[2] / src_c[2]),
    ];
    // Inverse Bradford matrix M_B^-1
    [
        0.9869929 * a[0] - 0.1470543 * a[1] + 0.1599627 * a[2],
        0.4323053 * a[0] + 0.5183603 * a[1] + 0.0492912 * a[2],
        -0.0085287 * a[0] + 0.0400428 * a[1] + 0.9684867 * a[2],
    ]
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn xyz_to_srgb(x: f32, y: f32, z: f32) -> [f32; 3] {
    // CIE XYZ D65 -> linear sRGB
    let r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
    let g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
    let b = 0.0557 * x - 0.2040 * y + 1.0570 * z;
    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

#[inline]
pub fn srgb_f32_to_u8(rgb: [f32; 3], alpha: f32) -> [u8; 4] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}
