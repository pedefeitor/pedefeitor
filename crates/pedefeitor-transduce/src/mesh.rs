//! PDF ShadingType 4, 5, 6, 7 Gouraud & Coons/Tensor-Product Patch Mesh decoders & rasterizer.
//!
//! Rasterizes directly into tight-bbox `PageAlignedSlab<u8>` premultiplied RGBA8 images (with
//! O(1)-RAM streaming for Type 5 lattices and Type 6/7 patch meshes, and exact per-pixel color
//! evaluation for `/Function` and non-linear color spaces such as `/Separation` and `/DeviceN`).

use std::io::Read;

use pedefeitor_core::{Affine2D, Affine2DF64, PageAlignedSlab, RectF32, ScissorRect};
use smallvec::SmallVec;

use crate::color::ColorSpace;
use crate::function::PdfFunction;

#[derive(Copy, Clone, Debug, Default)]
pub struct MeshVertex {
    pub x: f32,
    pub y: f32,
    /// Linear sRGB `[r, g, b, 0]` when `MeshColorMap::DirectSrgb`, or raw native color/parametric
    /// components `[c0, c1, c2, c3]` when mapping per-pixel via `Lut1D` / `General`.
    pub c: [f32; 4],
}

const MAX_WIDE_COMPS: usize = 32;

/// Wide-component vertex used for multi-colorant (`> 4`, up to 32) `/DeviceN` meshes.
#[derive(Copy, Clone, Debug)]
struct WideMeshVertex {
    x: f32,
    y: f32,
    c: [f32; MAX_WIDE_COMPS],
}

impl Default for WideMeshVertex {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            c: [0.0; MAX_WIDE_COMPS],
        }
    }
}
pub enum MeshColorMap<'a> {
    /// Vertices already hold linear sRGB `[r, g, b]` (`DeviceRGB`/`DeviceGray` without `/Function`).
    DirectSrgb,
    /// 1D parametric or 1-component color space (`/Function`, `/Separation`, `/CalGray`, `/Indexed`)
    /// pre-sampled into a 4096-entry sRGB8 lookup table for exact, O(1)-per-pixel evaluation.
    Lut1D {
        cmin: f32,
        inv_span: f32,
        lut: Vec<[u8; 3]>,
    },
    /// General multi-component color space (`/DeviceN`, `/DeviceCMYK`, `/Lab`, `/ICCBased`, etc.)
    /// interpolated in native component space and transformed per pixel.
    General {
        nc: usize,
        cs: &'a ColorSpace,
        funcs: &'a [PdfFunction],
        max_ps_steps: u32,
    },
}

impl<'a> MeshColorMap<'a> {
    pub fn build(
        nc: usize,
        decode: &[f32],
        cs: &'a ColorSpace,
        funcs: &'a [PdfFunction],
        max_ps_steps: u32,
    ) -> Self {
        if funcs.is_empty() && matches!(cs, ColorSpace::DeviceRGB | ColorSpace::DeviceGray) {
            return Self::DirectSrgb;
        }
        if nc == 1 {
            let cmin = decode.get(4).copied().unwrap_or(0.0);
            let cmax = decode.get(5).copied().unwrap_or(1.0);
            let span = cmax - cmin;
            let inv_span = if span.abs() > 1e-12 { 1.0 / span } else { 0.0 };
            const LUT_LEN: usize = 4096;
            let mut lut = Vec::with_capacity(LUT_LEN);
            let mut f_out: SmallVec<[f32; 8]> = SmallVec::new();
            for i in 0..LUT_LEN {
                let t = cmin + (i as f32 / (LUT_LEN - 1) as f32) * span;
                let rgb = if !funcs.is_empty() {
                    f_out.clear();
                    for f in funcs {
                        f_out.extend_from_slice(&f.eval(&[t], max_ps_steps));
                    }
                    cs.to_srgb(&f_out, max_ps_steps)
                } else {
                    cs.to_srgb(&[t], max_ps_steps)
                };
                lut.push([
                    (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ]);
            }
            return Self::Lut1D {
                cmin,
                inv_span,
                lut,
            };
        }
        Self::General {
            nc: nc.clamp(1, MAX_WIDE_COMPS),
            cs,
            funcs,
            max_ps_steps,
        }
    }

    #[inline(always)]
    fn is_direct_srgb(&self) -> bool {
        matches!(self, Self::DirectSrgb)
    }

    #[inline(always)]
    fn map_pixel(&self, comps: [f32; 4]) -> [u8; 3] {
        self.map_pixel_slice(&comps)
    }

    #[inline(always)]
    fn map_pixel_slice(&self, comps: &[f32]) -> [u8; 3] {
        match self {
            Self::DirectSrgb => [
                (comps.first().copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (comps.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (comps.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ],
            Self::Lut1D {
                cmin,
                inv_span,
                lut,
            } => {
                let u =
                    ((comps.first().copied().unwrap_or(0.0) - *cmin) * *inv_span).clamp(0.0, 1.0);
                let fidx = u * (lut.len() - 1) as f32;
                let i0 = (fidx.floor() as usize).min(lut.len() - 1);
                let i1 = (i0 + 1).min(lut.len() - 1);
                let t = fidx - i0 as f32;
                let c0 = lut[i0];
                let c1 = lut[i1];
                [
                    (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * t + 0.5) as u8,
                    (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * t + 0.5) as u8,
                    (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * t + 0.5) as u8,
                ]
            }
            Self::General {
                nc,
                cs,
                funcs,
                max_ps_steps,
            } => {
                let n = (*nc).min(comps.len());
                let rgb = if !funcs.is_empty() {
                    let mut f_out: SmallVec<[f32; 32]> = SmallVec::new();
                    for f in *funcs {
                        f_out.extend_from_slice(&f.eval(&comps[..n], *max_ps_steps));
                    }
                    cs.to_srgb(&f_out, *max_ps_steps)
                } else {
                    cs.to_srgb(&comps[..n], *max_ps_steps)
                };
                [
                    (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ]
            }
        }
    }
}

struct MeshBitReader<'a> {
    raw: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> MeshBitReader<'a> {
    fn new(raw: &'a [u8]) -> Self {
        Self {
            raw,
            bit_pos: 0,
            total_bits: raw.len().saturating_mul(8),
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if self.bit_pos + (n as usize) > self.total_bits {
            return None;
        }
        let mut val = 0u32;
        for _ in 0..n {
            let byte = self.raw[self.bit_pos >> 3];
            let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
            val = (val << 1) | (bit as u32);
            self.bit_pos += 1;
        }
        Some(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_point(
        &mut self,
        bpc: u32,
        coord_max: f64,
        xmin: f32,
        xmax: f32,
        ymin: f32,
        ymax: f32,
        ctm: Affine2D,
    ) -> Option<(f32, f32)> {
        let xi = self.read_bits(bpc)?;
        let yi = self.read_bits(bpc)?;
        let ux = xmin + (xi as f64 / coord_max) as f32 * (xmax - xmin);
        let uy = ymin + (yi as f64 / coord_max) as f32 * (ymax - ymin);
        Some(ctm.transform_point(ux, uy))
    }

    #[allow(clippy::too_many_arguments)]
    fn read_vertex_comps(
        &mut self,
        bpcomp: u32,
        comp_max: f64,
        decode: &[f32],
        nc: usize,
        cs: &ColorSpace,
        direct_srgb: bool,
    ) -> Option<[f32; 4]> {
        let mut comps = [0.0f32; 4];
        for (c, slot) in comps.iter_mut().enumerate().take(nc) {
            let ci = self.read_bits(bpcomp)?;
            let cmin = decode.get(4 + 2 * c).copied().unwrap_or(0.0);
            let cmax = decode.get(5 + 2 * c).copied().unwrap_or(1.0);
            *slot = cmin + (ci as f64 / comp_max) as f32 * (cmax - cmin);
        }
        for _ in 4..nc {
            let _ = self.read_bits(bpcomp)?;
        }
        if direct_srgb {
            if matches!(cs, ColorSpace::DeviceGray) {
                let g = comps[0].clamp(0.0, 1.0);
                return Some([g, g, g, 0.0]);
            }
            return Some([
                comps[0].clamp(0.0, 1.0),
                comps[1].clamp(0.0, 1.0),
                comps[2].clamp(0.0, 1.0),
                0.0,
            ]);
        }
        Some(comps)
    }

    fn read_vertex_comps_wide(
        &mut self,
        bpcomp: u32,
        comp_max: f64,
        decode: &[f32],
        nc: usize,
    ) -> Option<[f32; MAX_WIDE_COMPS]> {
        let mut comps = [0.0f32; MAX_WIDE_COMPS];
        for (c, slot) in comps.iter_mut().enumerate().take(nc) {
            let ci = self.read_bits(bpcomp)?;
            let cmin = decode.get(4 + 2 * c).copied().unwrap_or(0.0);
            let cmax = decode.get(5 + 2 * c).copied().unwrap_or(1.0);
            *slot = cmin + (ci as f64 / comp_max) as f32 * (cmax - cmin);
        }
        for _ in MAX_WIDE_COMPS..nc {
            let _ = self.read_bits(bpcomp)?;
        }
        Some(comps)
    }
}

/// Free-Form Gouraud-Shaded Triangle Mesh (ISO 32000-1 §8.7.4.5.5, ShadingType 4).
#[allow(clippy::too_many_arguments)]
pub fn decode_gouraud_type4(
    raw: &[u8],
    bpc: u32,
    bpcomp: u32,
    bpflag: u32,
    decode: &[f32],
    nc: usize,
    cs: &ColorSpace,
    direct_srgb: bool,
    ctm: Affine2D,
) -> Vec<[MeshVertex; 3]> {
    let mut br = MeshBitReader::new(raw);
    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0);
    let xmax = decode.get(1).copied().unwrap_or(1.0);
    let ymin = decode.get(2).copied().unwrap_or(0.0);
    let ymax = decode.get(3).copied().unwrap_or(1.0);

    let mut tris = Vec::new();
    let mut prev = [MeshVertex::default(); 3];
    let mut have_prev = false;
    let mut pending: SmallVec<[MeshVertex; 3]> = SmallVec::new();

    while br.bit_pos + (bpflag as usize) <= br.total_bits && tris.len() < 262_144 {
        let Some(raw_flag) = br.read_bits(bpflag) else {
            break;
        };
        // ISO 32000-1 Table 82: only the least significant 2 bits of the edge flag are significant.
        let flag = raw_flag & 3;
        let Some((dx, dy)) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) else {
            break;
        };
        let Some(c) = br.read_vertex_comps(bpcomp, comp_max, decode, nc, cs, direct_srgb) else {
            break;
        };
        br.align_byte();
        let v = MeshVertex { x: dx, y: dy, c };
        match flag {
            0 => {
                pending.push(v);
                if pending.len() == 3 {
                    prev = [pending[0], pending[1], pending[2]];
                    have_prev = true;
                    tris.push(prev);
                    pending.clear();
                }
            }
            1 if have_prev => {
                pending.clear();
                prev = [prev[1], prev[2], v];
                tris.push(prev);
            }
            2 if have_prev => {
                pending.clear();
                prev = [prev[0], prev[2], v];
                tris.push(prev);
            }
            _ => break,
        }
    }
    tris
}

/// Lattice-Form Gouraud-Shaded Triangle Mesh (ISO 32000-1 §8.7.4.5.6, ShadingType 5).
#[allow(clippy::too_many_arguments)]
pub fn decode_gouraud_type5(
    raw: &[u8],
    bpc: u32,
    bpcomp: u32,
    vertices_per_row: usize,
    decode: &[f32],
    nc: usize,
    cs: &ColorSpace,
    direct_srgb: bool,
    ctm: Affine2D,
) -> Vec<[MeshVertex; 3]> {
    if !(2..=65_536).contains(&vertices_per_row) {
        return Vec::new();
    }
    let mut br = MeshBitReader::new(raw);
    let bits_per_vert = (bpc as usize)
        .saturating_mul(2)
        .saturating_add(nc.saturating_mul(bpcomp as usize))
        .max(1);
    if vertices_per_row > br.total_bits / bits_per_vert {
        return Vec::new();
    }
    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0);
    let xmax = decode.get(1).copied().unwrap_or(1.0);
    let ymin = decode.get(2).copied().unwrap_or(0.0);
    let ymax = decode.get(3).copied().unwrap_or(1.0);

    let mut rows: Vec<Vec<MeshVertex>> = Vec::new();
    let max_rows = (262_144 / vertices_per_row.max(2)).max(2);
    while rows.len() < max_rows {
        let mut row = Vec::with_capacity(vertices_per_row);
        for _ in 0..vertices_per_row {
            let Some((dx, dy)) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) else {
                break;
            };
            let Some(c) = br.read_vertex_comps(bpcomp, comp_max, decode, nc, cs, direct_srgb)
            else {
                break;
            };
            br.align_byte();
            row.push(MeshVertex { x: dx, y: dy, c });
        }
        if row.len() < vertices_per_row {
            break;
        }
        rows.push(row);
    }
    let mut tris = Vec::new();
    for r in 0..rows.len().saturating_sub(1) {
        for c in 0..(vertices_per_row - 1) {
            let v00 = rows[r][c];
            let v01 = rows[r][c + 1];
            let v10 = rows[r + 1][c];
            let v11 = rows[r + 1][c + 1];
            tris.push([v00, v01, v10]);
            tris.push([v01, v10, v11]);
        }
    }
    tris
}

/// O(1)-RAM direct-rasterizing Coons (ShadingType 6) & Tensor-Product (ShadingType 7) Patch Mesh
/// rasterizer with per-patch screen-space culling and adaptive subdivision.
#[allow(clippy::too_many_arguments)]
pub fn stream_rasterize_patch_mesh_type6_7(
    raw: &[u8],
    is_type7: bool,
    bpc: u32,
    bpcomp: u32,
    bpflag: u32,
    decode: &[f32],
    nc: usize,
    cs: &ColorSpace,
    color_map: &MeshColorMap<'_>,
    ctm: Affine2D,
    dest_box: RectF32,
    background_rgb: Option<[u8; 3]>,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    if nc > 4 {
        return stream_rasterize_wide_patch_mesh_type6_7(
            raw,
            is_type7,
            bpc,
            bpcomp,
            bpflag,
            decode,
            nc,
            color_map,
            ctm,
            dest_box,
            background_rgb,
        );
    }
    let x0 = dest_box.x0.floor() as i32;
    let y0 = dest_box.y0.floor() as i32;
    let x1 = dest_box.x1.ceil() as i32;
    let y1 = dest_box.y1.ceil() as i32;
    let cw = (x1 - x0).max(0) as u32;
    let ch = (y1 - y0).max(0) as u32;
    if cw == 0 || ch == 0 || (cw as u64).saturating_mul(ch as u64) > 64 * 1024 * 1024 {
        return None;
    }

    let mut slab = PageAlignedSlab::<u8>::zeroed((cw as usize) * (ch as usize) * 4);
    if let Some([r, g, b]) = background_rgb {
        for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
            *px = [r, g, b, 255];
        }
    }

    let mut br = MeshBitReader::new(raw);
    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0);
    let xmax = decode.get(1).copied().unwrap_or(1.0);
    let ymin = decode.get(2).copied().unwrap_or(0.0);
    let ymax = decode.get(3).copied().unwrap_or(1.0);
    let direct_srgb = color_map.is_direct_srgb();

    let ox = x0 as f32;
    let oy = y0 as f32;
    let ox1 = ox + cw as f32;
    let oy1 = oy + ch as f32;
    let cw_i = cw as i32;
    let ch_i = ch as i32;
    let dst = slab.as_mut_slice();

    let mut prev_pts = [(0.0f32, 0.0f32); 16];
    let mut prev_cols = [[0.0f32; 4]; 4];
    let mut have_prev = false;
    let mut drew_any = background_rgb.is_some();
    let mut grid_v = [[MeshVertex::default(); 33]; 33];

    const MAX_PATCHES: usize = 1_000_000;
    let mut patches = 0usize;
    while br.bit_pos + (bpflag as usize) <= br.total_bits && patches < MAX_PATCHES {
        let Some(raw_flag) = br.read_bits(bpflag) else {
            break;
        };
        // ISO 32000-1 Table 84: only the least significant 2 bits of the edge flag are significant.
        let flag = raw_flag & 3;
        let mut pts = [(0.0f32, 0.0f32); 16];
        let mut cols = [[0.0f32; 4]; 4];

        let n_read_pts = if flag == 0 {
            if is_type7 { 16 } else { 12 }
        } else {
            if !have_prev {
                break;
            }
            if is_type7 { 12 } else { 8 }
        };

        if flag == 0 {
            let mut ok = true;
            for p in pts.iter_mut().take(n_read_pts) {
                if let Some(pt) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) {
                    *p = pt;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            for col in &mut cols {
                if let Some(c) = br.read_vertex_comps(bpcomp, comp_max, decode, nc, cs, direct_srgb)
                {
                    *col = c;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        } else {
            match flag {
                1 => {
                    pts[0] = prev_pts[3];
                    pts[1] = prev_pts[4];
                    pts[2] = prev_pts[5];
                    pts[3] = prev_pts[6];
                    cols[0] = prev_cols[1];
                    cols[1] = prev_cols[2];
                }
                2 => {
                    pts[0] = prev_pts[6];
                    pts[1] = prev_pts[7];
                    pts[2] = prev_pts[8];
                    pts[3] = prev_pts[9];
                    cols[0] = prev_cols[2];
                    cols[1] = prev_cols[3];
                }
                3 => {
                    pts[0] = prev_pts[9];
                    pts[1] = prev_pts[10];
                    pts[2] = prev_pts[11];
                    pts[3] = prev_pts[0];
                    cols[0] = prev_cols[3];
                    cols[1] = prev_cols[0];
                }
                _ => break,
            }
            let mut ok = true;
            for p in pts.iter_mut().skip(4).take(n_read_pts) {
                if let Some(pt) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) {
                    *p = pt;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            let Some(c2) = br.read_vertex_comps(bpcomp, comp_max, decode, nc, cs, direct_srgb)
            else {
                break;
            };
            let Some(c3) = br.read_vertex_comps(bpcomp, comp_max, decode, nc, cs, direct_srgb)
            else {
                break;
            };
            cols[2] = c2;
            cols[3] = c3;
        }
        br.align_byte();

        prev_pts = pts;
        prev_cols = cols;
        have_prev = true;
        patches += 1;

        let n_hull = if is_type7 { 16 } else { 12 };
        let (mut pmin_x, mut pmin_y) = (f32::INFINITY, f32::INFINITY);
        let (mut pmax_x, mut pmax_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &(px, py) in &pts[..n_hull] {
            pmin_x = pmin_x.min(px);
            pmin_y = pmin_y.min(py);
            pmax_x = pmax_x.max(px);
            pmax_y = pmax_y.max(py);
        }
        let span_x = pmax_x - pmin_x;
        let span_y = pmax_y - pmin_y;
        // Skip zero-area degenerate or off-screen patches in O(1) without subdividing.
        if (span_x < 1e-4 && span_y < 1e-4)
            || pmax_x < ox - 1.0
            || pmin_x > ox1 + 1.0
            || pmax_y < oy - 1.0
            || pmin_y > oy1 + 1.0
        {
            continue;
        }
        drew_any = true;

        let max_span = span_x.max(span_y);
        let steps: usize = if max_span <= 2.0 {
            1
        } else if max_span <= 8.0 {
            2
        } else if max_span <= 24.0 {
            4
        } else if max_span <= 64.0 {
            8
        } else if max_span <= 160.0 {
            16
        } else {
            32
        };

        let mut g = [[(0.0f32, 0.0f32); 4]; 4];
        g[0][0] = pts[0];
        g[0][1] = pts[1];
        g[0][2] = pts[2];
        g[0][3] = pts[3];
        g[1][3] = pts[4];
        g[2][3] = pts[5];
        g[3][3] = pts[6];
        g[3][2] = pts[7];
        g[3][1] = pts[8];
        g[3][0] = pts[9];
        g[2][0] = pts[10];
        g[1][0] = pts[11];

        if is_type7 {
            g[1][1] = pts[12];
            g[1][2] = pts[13];
            g[2][2] = pts[14];
            g[2][1] = pts[15];
        } else {
            let coons_pt = |a: (f32, f32),
                            b: (f32, f32),
                            c: (f32, f32),
                            d: (f32, f32),
                            e: (f32, f32),
                            f: (f32, f32),
                            h: (f32, f32),
                            k: (f32, f32)|
             -> (f32, f32) {
                let x = (-4.0 * a.0 + 6.0 * (b.0 + c.0) - 2.0 * (d.0 + e.0) + 3.0 * (f.0 + h.0)
                    - k.0)
                    / 9.0;
                let y = (-4.0 * a.1 + 6.0 * (b.1 + c.1) - 2.0 * (d.1 + e.1) + 3.0 * (f.1 + h.1)
                    - k.1)
                    / 9.0;
                (x, y)
            };
            g[1][1] = coons_pt(
                g[0][0], g[0][1], g[1][0], g[0][3], g[3][0], g[3][1], g[1][3], g[3][3],
            );
            g[1][2] = coons_pt(
                g[0][3], g[0][2], g[1][3], g[0][0], g[3][3], g[3][2], g[1][0], g[3][0],
            );
            g[2][2] = coons_pt(
                g[3][3], g[3][2], g[2][3], g[3][0], g[0][3], g[0][2], g[2][0], g[0][0],
            );
            g[2][1] = coons_pt(
                g[3][0], g[3][1], g[2][0], g[3][3], g[0][0], g[0][1], g[2][3], g[0][3],
            );
        }

        let bernstein = |t: f32| -> [f32; 4] {
            let s = 1.0 - t;
            [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
        };
        let inv_steps = 1.0 / steps as f32;
        for (iu, row) in grid_v.iter_mut().enumerate().take(steps + 1) {
            let u = iu as f32 * inv_steps;
            let bu = bernstein(u);
            for (iv, cell) in row.iter_mut().enumerate().take(steps + 1) {
                let v = iv as f32 * inv_steps;
                let bv = bernstein(v);
                let (mut px, mut py) = (0.0f32, 0.0f32);
                for i in 0..4 {
                    for j in 0..4 {
                        let w = bu[i] * bv[j];
                        px += w * g[i][j].0;
                        py += w * g[i][j].1;
                    }
                }
                let w00 = (1.0 - u) * (1.0 - v);
                let w01 = (1.0 - u) * v;
                let w11 = u * v;
                let w10 = u * (1.0 - v);
                let mut c = [0.0f32; 4];
                for k in 0..4 {
                    c[k] =
                        w00 * cols[0][k] + w01 * cols[1][k] + w11 * cols[2][k] + w10 * cols[3][k];
                }
                *cell = MeshVertex { x: px, y: py, c };
            }
        }
        for iu in 0..steps {
            for iv in 0..steps {
                rasterize_gouraud_tri_into(
                    grid_v[iu][iv],
                    grid_v[iu + 1][iv],
                    grid_v[iu][iv + 1],
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
                rasterize_gouraud_tri_into(
                    grid_v[iu + 1][iv],
                    grid_v[iu + 1][iv + 1],
                    grid_v[iu][iv + 1],
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
            }
        }
    }
    if !drew_any {
        return None;
    }
    Some((slab, x0, y0, cw, ch))
}

/// Exact pixel-center Gouraud triangle rasterizer writing opaque premultiplied RGBA8 into `rgba`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_gouraud_tri_into(
    v0: MeshVertex,
    v1: MeshVertex,
    v2: MeshVertex,
    color_map: &MeshColorMap<'_>,
    ox: f32,
    oy: f32,
    cw_i: i32,
    ch_i: i32,
    stride: usize,
    rgba: &mut [u8],
) {
    let x0 = v0.x - ox;
    let y0 = v0.y - oy;
    let x1 = v1.x - ox;
    let y1 = v1.y - oy;
    let x2 = v2.x - ox;
    let y2 = v2.y - oy;

    let min_x = x0.min(x1).min(x2);
    let max_x = x0.max(x1).max(x2);
    let cx0 = (min_x - 0.5).ceil() as i32;
    let cx1 = (max_x - 0.5).floor() as i32;
    if cx0 > cx1 || cx1 < 0 || cx0 >= cw_i {
        return;
    }
    let min_y = y0.min(y1).min(y2);
    let max_y = y0.max(y1).max(y2);
    let cy0 = (min_y - 0.5).ceil() as i32;
    let cy1 = (max_y - 0.5).floor() as i32;
    if cy0 > cy1 || cy1 < 0 || cy0 >= ch_i {
        return;
    }
    let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if area.abs() < 1e-7 {
        return;
    }
    let inv_area = 1.0 / area;
    let x_lo = cx0.max(0);
    let x_hi = cx1.min(cw_i - 1);
    let y_lo = cy0.max(0);
    let y_hi = cy1.min(ch_i - 1);

    for py in y_lo..=y_hi {
        let pyf = py as f32 + 0.5;
        let row_off = (py as usize) * stride;
        for px in x_lo..=x_hi {
            let pxf = px as f32 + 0.5;
            let w0 = ((x1 - pxf) * (y2 - pyf) - (x2 - pxf) * (y1 - pyf)) * inv_area;
            if w0 < -1e-5 {
                continue;
            }
            let w1 = ((x2 - pxf) * (y0 - pyf) - (x0 - pxf) * (y2 - pyf)) * inv_area;
            if w1 < -1e-5 {
                continue;
            }
            let w2 = 1.0 - w0 - w1;
            if w2 < -1e-5 {
                continue;
            }
            let bw0 = w0.clamp(0.0, 1.0);
            let bw1 = w1.clamp(0.0, 1.0);
            let bw2 = w2.clamp(0.0, 1.0);
            let comps = [
                bw0 * v0.c[0] + bw1 * v1.c[0] + bw2 * v2.c[0],
                bw0 * v0.c[1] + bw1 * v1.c[1] + bw2 * v2.c[1],
                bw0 * v0.c[2] + bw1 * v1.c[2] + bw2 * v2.c[2],
                bw0 * v0.c[3] + bw1 * v1.c[3] + bw2 * v2.c[3],
            ];
            let [r8, g8, b8] = color_map.map_pixel(comps);
            let off = (row_off + px as usize) * 4;
            rgba[off] = r8;
            rgba[off + 1] = g8;
            rgba[off + 2] = b8;
            rgba[off + 3] = 255;
        }
    }
}

/// Rasterize a slice of Gouraud triangles in painter's order into a tight-bbox `PageAlignedSlab<u8>`
/// covering `dest_box` (with optional opaque `background_rgb`), returning `(slab, x0, y0, w, h)`.
pub fn rasterize_mesh_triangles(
    tris: &[[MeshVertex; 3]],
    color_map: &MeshColorMap<'_>,
    dest_box: RectF32,
    background_rgb: Option<[u8; 3]>,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    let x0 = dest_box.x0.floor() as i32;
    let y0 = dest_box.y0.floor() as i32;
    let x1 = dest_box.x1.ceil() as i32;
    let y1 = dest_box.y1.ceil() as i32;
    let cw = (x1 - x0).max(0) as u32;
    let ch = (y1 - y0).max(0) as u32;
    if cw == 0 || ch == 0 || (cw as u64).saturating_mul(ch as u64) > 64 * 1024 * 1024 {
        return None;
    }
    let npix = (cw as usize) * (ch as usize);
    let mut slab = PageAlignedSlab::<u8>::zeroed(npix * 4);
    if let Some([r, g, b]) = background_rgb {
        for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
            *px = [r, g, b, 255];
        }
    }
    let cw_i = cw as i32;
    let ch_i = ch as i32;
    let ox = x0 as f32;
    let oy = y0 as f32;
    let dst = slab.as_mut_slice();
    for &[v0, v1, v2] in tris {
        rasterize_gouraud_tri_into(v0, v1, v2, color_map, ox, oy, cw_i, ch_i, cw as usize, dst);
    }
    Some((slab, x0, y0, cw, ch))
}

struct StreamingBitReader<'a> {
    reader: &'a mut dyn Read,
    buf: [u8; 65_536],
    pos: usize,
    len: usize,
    bit_buf: u64,
    bit_count: u32,
    bytes_read: u64,
    max_bytes: u64,
}

impl<'a> StreamingBitReader<'a> {
    fn new(reader: &'a mut dyn Read, max_bytes: u64) -> Self {
        Self {
            reader,
            buf: [0u8; 65_536],
            pos: 0,
            len: 0,
            bit_buf: 0,
            bit_count: 0,
            bytes_read: 0,
            max_bytes,
        }
    }

    #[inline(always)]
    fn next_byte(&mut self) -> Option<u8> {
        if self.pos >= self.len {
            if self.bytes_read >= self.max_bytes {
                return None;
            }
            let cap = (self.max_bytes - self.bytes_read).min(self.buf.len() as u64) as usize;
            let n = self.reader.read(&mut self.buf[..cap]).ok()?;
            if n == 0 {
                return None;
            }
            self.bytes_read += n as u64;
            self.pos = 0;
            self.len = n;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Some(b)
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        while self.bit_count < n {
            let b = self.next_byte()? as u64;
            self.bit_buf = (self.bit_buf << 8) | b;
            self.bit_count += 8;
        }
        self.bit_count -= n;
        let mask = if n >= 32 {
            u32::MAX as u64
        } else {
            (1u64 << n) - 1
        };
        Some(((self.bit_buf >> self.bit_count) & mask) as u32)
    }

    #[inline(always)]
    fn align_byte(&mut self) {
        let drop_bits = self.bit_count & 7;
        self.bit_count -= drop_bits;
    }
}

/// O(1)-RAM Streaming Type 5 Lattice-Form Gouraud Mesh rasterizer for large multi-million
/// triangle meshes.
#[allow(clippy::too_many_arguments)]
pub fn stream_rasterize_gouraud_type5(
    reader: &mut dyn Read,
    bpc: u32,
    bpcomp: u32,
    vertices_per_row: usize,
    decode: &[f32],
    nc: usize,
    cs: &ColorSpace,
    color_map: &MeshColorMap<'_>,
    ctm: Affine2DF64,
    dest_box: RectF32,
    scissor: ScissorRect,
    background_rgb: Option<[u8; 3]>,
    max_stream_bytes: u64,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    if nc > 4 {
        return stream_rasterize_wide_gouraud_type5(
            reader,
            bpc,
            bpcomp,
            vertices_per_row,
            decode,
            nc,
            color_map,
            ctm,
            dest_box,
            scissor,
            background_rgb,
            max_stream_bytes,
        );
    }
    if !(2..=1_048_576).contains(&vertices_per_row) {
        return None;
    }
    let clip_box = dest_box.intersect(RectF32::new(
        scissor.x0 as f32,
        scissor.y0 as f32,
        scissor.x1 as f32,
        scissor.y1 as f32,
    ));
    let x0 = clip_box.x0.floor() as i32;
    let y0 = clip_box.y0.floor() as i32;
    let x1 = clip_box.x1.ceil() as i32;
    let y1 = clip_box.y1.ceil() as i32;
    let cw = (x1 - x0).max(0) as u32;
    let ch = (y1 - y0).max(0) as u32;
    if cw == 0 || ch == 0 || (cw as u64).saturating_mul(ch as u64) > 64 * 1024 * 1024 {
        return None;
    }

    let mut slab = PageAlignedSlab::<u8>::zeroed((cw as usize) * (ch as usize) * 4);
    if let Some([r, g, b]) = background_rgb {
        for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
            *px = [r, g, b, 255];
        }
    }

    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0) as f64;
    let xmax = decode.get(1).copied().unwrap_or(1.0) as f64;
    let ymin = decode.get(2).copied().unwrap_or(0.0) as f64;
    let ymax = decode.get(3).copied().unwrap_or(1.0) as f64;
    let x_scale = (xmax - xmin) / coord_max;
    let y_scale = (ymax - ymin) / coord_max;

    let mut c_mins = [0.0f32; 8];
    let mut c_scales = [1.0f32; 8];
    let nc_clamped = nc.min(8);
    for c in 0..nc_clamped {
        let cmin = decode.get(4 + 2 * c).copied().unwrap_or(0.0);
        let cmax = decode.get(5 + 2 * c).copied().unwrap_or(1.0);
        c_mins[c] = cmin;
        c_scales[c] = ((cmax - cmin) as f64 / comp_max) as f32;
    }

    let direct_srgb = color_map.is_direct_srgb();
    let fast_gray = direct_srgb && matches!(cs, ColorSpace::DeviceGray) && nc == 1;

    let mut br = StreamingBitReader::new(reader, max_stream_bytes);
    let mut prev_row: Vec<MeshVertex> = Vec::with_capacity(vertices_per_row);
    let mut cur_row: Vec<MeshVertex> = Vec::with_capacity(vertices_per_row);

    let cw_i = cw as i32;
    let ch_i = ch as i32;
    let ox = x0 as f32;
    let oy = y0 as f32;
    let dst = slab.as_mut_slice();

    loop {
        cur_row.clear();
        for _ in 0..vertices_per_row {
            let Some(xi) = br.read_bits(bpc) else {
                break;
            };
            let Some(yi) = br.read_bits(bpc) else {
                break;
            };
            let ux = xmin + (xi as f64) * x_scale;
            let uy = ymin + (yi as f64) * y_scale;
            let (dx, dy) = ctm.transform_point(ux, uy);

            let mut comps = [0.0f32; 4];
            let mut ok = true;
            for c in 0..nc_clamped {
                let Some(ci) = br.read_bits(bpcomp) else {
                    ok = false;
                    break;
                };
                if c < 4 {
                    comps[c] = c_mins[c] + ci as f32 * c_scales[c];
                }
            }
            if !ok {
                break;
            }
            if fast_gray {
                let g = comps[0].clamp(0.0, 1.0);
                comps = [g, g, g, 0.0];
            } else if direct_srgb {
                comps[0] = comps[0].clamp(0.0, 1.0);
                comps[1] = comps[1].clamp(0.0, 1.0);
                comps[2] = comps[2].clamp(0.0, 1.0);
            }
            br.align_byte();
            cur_row.push(MeshVertex {
                x: dx as f32,
                y: dy as f32,
                c: comps,
            });
        }
        if cur_row.len() < vertices_per_row {
            break;
        }
        if !prev_row.is_empty() {
            for c in 0..(vertices_per_row - 1) {
                let v00 = prev_row[c];
                let v01 = prev_row[c + 1];
                let v10 = cur_row[c];
                let v11 = cur_row[c + 1];
                rasterize_gouraud_tri_into(
                    v00,
                    v01,
                    v10,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
                rasterize_gouraud_tri_into(
                    v01,
                    v10,
                    v11,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
            }
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }
    Some((slab, x0, y0, cw, ch))
}

/// Exact pixel-center Gouraud triangle rasterizer for wide multi-component (`5..=32`) meshes.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_wide_gouraud_tri_into(
    v0: &WideMeshVertex,
    v1: &WideMeshVertex,
    v2: &WideMeshVertex,
    nc: usize,
    color_map: &MeshColorMap<'_>,
    ox: f32,
    oy: f32,
    cw_i: i32,
    ch_i: i32,
    stride: usize,
    rgba: &mut [u8],
) {
    let x0 = v0.x - ox;
    let y0 = v0.y - oy;
    let x1 = v1.x - ox;
    let y1 = v1.y - oy;
    let x2 = v2.x - ox;
    let y2 = v2.y - oy;

    let min_x = x0.min(x1).min(x2);
    let max_x = x0.max(x1).max(x2);
    let cx0 = (min_x - 0.5).ceil() as i32;
    let cx1 = (max_x - 0.5).floor() as i32;
    if cx0 > cx1 || cx1 < 0 || cx0 >= cw_i {
        return;
    }
    let min_y = y0.min(y1).min(y2);
    let max_y = y0.max(y1).max(y2);
    let cy0 = (min_y - 0.5).ceil() as i32;
    let cy1 = (max_y - 0.5).floor() as i32;
    if cy0 > cy1 || cy1 < 0 || cy0 >= ch_i {
        return;
    }
    let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if area.abs() < 1e-7 {
        return;
    }
    let inv_area = 1.0 / area;
    let x_lo = cx0.max(0);
    let x_hi = cx1.min(cw_i - 1);
    let y_lo = cy0.max(0);
    let y_hi = cy1.min(ch_i - 1);
    let nc_clamped = nc.clamp(1, MAX_WIDE_COMPS);
    let mut comps = [0.0f32; MAX_WIDE_COMPS];

    for py in y_lo..=y_hi {
        let pyf = py as f32 + 0.5;
        let row_off = (py as usize) * stride;
        for px in x_lo..=x_hi {
            let pxf = px as f32 + 0.5;
            let w0 = ((x1 - pxf) * (y2 - pyf) - (x2 - pxf) * (y1 - pyf)) * inv_area;
            if w0 < -1e-5 {
                continue;
            }
            let w1 = ((x2 - pxf) * (y0 - pyf) - (x0 - pxf) * (y2 - pyf)) * inv_area;
            if w1 < -1e-5 {
                continue;
            }
            let w2 = 1.0 - w0 - w1;
            if w2 < -1e-5 {
                continue;
            }
            let bw0 = w0.clamp(0.0, 1.0);
            let bw1 = w1.clamp(0.0, 1.0);
            let bw2 = w2.clamp(0.0, 1.0);
            for (c, dst) in comps.iter_mut().enumerate().take(nc_clamped) {
                *dst = bw0 * v0.c[c] + bw1 * v1.c[c] + bw2 * v2.c[c];
            }
            let [r8, g8, b8] = color_map.map_pixel_slice(&comps[..nc_clamped]);
            let off = (row_off + px as usize) * 4;
            rgba[off] = r8;
            rgba[off + 1] = g8;
            rgba[off + 2] = b8;
            rgba[off + 3] = 255;
        }
    }
}

/// Wide-component (`5..=32`) Free-Form Gouraud-Shaded Triangle Mesh (ShadingType 4) rasterizer.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_wide_gouraud_type4(
    raw: &[u8],
    bpc: u32,
    bpcomp: u32,
    bpflag: u32,
    decode: &[f32],
    nc: usize,
    color_map: &MeshColorMap<'_>,
    ctm: Affine2D,
    dest_box: RectF32,
    background_rgb: Option<[u8; 3]>,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    let x0 = dest_box.x0.floor() as i32;
    let y0 = dest_box.y0.floor() as i32;
    let x1 = dest_box.x1.ceil() as i32;
    let y1 = dest_box.y1.ceil() as i32;
    let cw = (x1 - x0).max(0) as u32;
    let ch = (y1 - y0).max(0) as u32;
    if cw == 0 || ch == 0 || (cw as u64).saturating_mul(ch as u64) > 64 * 1024 * 1024 {
        return None;
    }
    let mut slab = PageAlignedSlab::<u8>::zeroed((cw as usize) * (ch as usize) * 4);
    if let Some([r, g, b]) = background_rgb {
        for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
            *px = [r, g, b, 255];
        }
    }
    let mut br = MeshBitReader::new(raw);
    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0);
    let xmax = decode.get(1).copied().unwrap_or(1.0);
    let ymin = decode.get(2).copied().unwrap_or(0.0);
    let ymax = decode.get(3).copied().unwrap_or(1.0);

    let ox = x0 as f32;
    let oy = y0 as f32;
    let cw_i = cw as i32;
    let ch_i = ch as i32;
    let dst = slab.as_mut_slice();

    let mut prev = [WideMeshVertex::default(); 3];
    let mut have_prev = false;
    let mut pending: SmallVec<[WideMeshVertex; 3]> = SmallVec::new();
    let mut tris = 0usize;

    while br.bit_pos + (bpflag as usize) <= br.total_bits && tris < 262_144 {
        let Some(raw_flag) = br.read_bits(bpflag) else {
            break;
        };
        let flag = raw_flag & 3;
        let Some((dx, dy)) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) else {
            break;
        };
        let Some(c) = br.read_vertex_comps_wide(bpcomp, comp_max, decode, nc) else {
            break;
        };
        br.align_byte();
        let v = WideMeshVertex { x: dx, y: dy, c };
        match flag {
            0 => {
                pending.push(v);
                if pending.len() == 3 {
                    prev = [pending[0], pending[1], pending[2]];
                    have_prev = true;
                    rasterize_wide_gouraud_tri_into(
                        &prev[0],
                        &prev[1],
                        &prev[2],
                        nc,
                        color_map,
                        ox,
                        oy,
                        cw_i,
                        ch_i,
                        cw as usize,
                        dst,
                    );
                    tris += 1;
                    pending.clear();
                }
            }
            1 if have_prev => {
                pending.clear();
                prev = [prev[1], prev[2], v];
                rasterize_wide_gouraud_tri_into(
                    &prev[0],
                    &prev[1],
                    &prev[2],
                    nc,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
                tris += 1;
            }
            2 if have_prev => {
                pending.clear();
                prev = [prev[0], prev[2], v];
                rasterize_wide_gouraud_tri_into(
                    &prev[0],
                    &prev[1],
                    &prev[2],
                    nc,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
                tris += 1;
            }
            _ => break,
        }
    }
    if tris == 0 && background_rgb.is_none() {
        return None;
    }
    Some((slab, x0, y0, cw, ch))
}

/// Wide-component (`5..=32`) Lattice-Form Gouraud-Shaded Triangle Mesh (ShadingType 5) rasterizer.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_wide_gouraud_type5(
    raw: &[u8],
    bpc: u32,
    bpcomp: u32,
    vertices_per_row: usize,
    decode: &[f32],
    nc: usize,
    color_map: &MeshColorMap<'_>,
    ctm: Affine2DF64,
    dest_box: RectF32,
    scissor: ScissorRect,
    background_rgb: Option<[u8; 3]>,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    let mut rd = std::io::Cursor::new(raw);
    stream_rasterize_wide_gouraud_type5(
        &mut rd,
        bpc,
        bpcomp,
        vertices_per_row,
        decode,
        nc,
        color_map,
        ctm,
        dest_box,
        scissor,
        background_rgb,
        raw.len() as u64,
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_rasterize_wide_gouraud_type5(
    reader: &mut dyn Read,
    bpc: u32,
    bpcomp: u32,
    vertices_per_row: usize,
    decode: &[f32],
    nc: usize,
    color_map: &MeshColorMap<'_>,
    ctm: Affine2DF64,
    dest_box: RectF32,
    scissor: ScissorRect,
    background_rgb: Option<[u8; 3]>,
    max_stream_bytes: u64,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    if !(2..=65_536).contains(&vertices_per_row) {
        return None;
    }
    let clip_box = dest_box.intersect(RectF32::new(
        scissor.x0 as f32,
        scissor.y0 as f32,
        scissor.x1 as f32,
        scissor.y1 as f32,
    ));
    let x0 = clip_box.x0.floor() as i32;
    let y0 = clip_box.y0.floor() as i32;
    let x1 = clip_box.x1.ceil() as i32;
    let y1 = clip_box.y1.ceil() as i32;
    let cw = (x1 - x0).max(0) as u32;
    let ch = (y1 - y0).max(0) as u32;
    if cw == 0 || ch == 0 || (cw as u64).saturating_mul(ch as u64) > 64 * 1024 * 1024 {
        return None;
    }
    let mut slab = PageAlignedSlab::<u8>::zeroed((cw as usize) * (ch as usize) * 4);
    if let Some([r, g, b]) = background_rgb {
        for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
            *px = [r, g, b, 255];
        }
    }
    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0) as f64;
    let xmax = decode.get(1).copied().unwrap_or(1.0) as f64;
    let ymin = decode.get(2).copied().unwrap_or(0.0) as f64;
    let ymax = decode.get(3).copied().unwrap_or(1.0) as f64;
    let x_scale = (xmax - xmin) / coord_max;
    let y_scale = (ymax - ymin) / coord_max;

    let nc_clamped = nc.clamp(1, MAX_WIDE_COMPS);
    let mut c_mins = [0.0f32; MAX_WIDE_COMPS];
    let mut c_scales = [1.0f32; MAX_WIDE_COMPS];
    for c in 0..nc_clamped {
        let cmin = decode.get(4 + 2 * c).copied().unwrap_or(0.0);
        let cmax = decode.get(5 + 2 * c).copied().unwrap_or(1.0);
        c_mins[c] = cmin;
        c_scales[c] = ((cmax - cmin) as f64 / comp_max) as f32;
    }

    let mut br = StreamingBitReader::new(reader, max_stream_bytes);
    let mut prev_row: Vec<WideMeshVertex> = Vec::with_capacity(vertices_per_row);
    let mut cur_row: Vec<WideMeshVertex> = Vec::with_capacity(vertices_per_row);
    let cw_i = cw as i32;
    let ch_i = ch as i32;
    let ox = x0 as f32;
    let oy = y0 as f32;
    let dst = slab.as_mut_slice();
    let mut drew_any = background_rgb.is_some();

    loop {
        cur_row.clear();
        for _ in 0..vertices_per_row {
            let Some(xi) = br.read_bits(bpc) else {
                break;
            };
            let Some(yi) = br.read_bits(bpc) else {
                break;
            };
            let ux = xmin + (xi as f64) * x_scale;
            let uy = ymin + (yi as f64) * y_scale;
            let (dx, dy) = ctm.transform_point(ux, uy);

            let mut comps = [0.0f32; MAX_WIDE_COMPS];
            let mut ok = true;
            for c in 0..nc {
                let Some(ci) = br.read_bits(bpcomp) else {
                    ok = false;
                    break;
                };
                if c < MAX_WIDE_COMPS {
                    comps[c] = c_mins[c] + ci as f32 * c_scales[c];
                }
            }
            if !ok {
                break;
            }
            br.align_byte();
            cur_row.push(WideMeshVertex {
                x: dx as f32,
                y: dy as f32,
                c: comps,
            });
        }
        if cur_row.len() < vertices_per_row {
            break;
        }
        if !prev_row.is_empty() {
            drew_any = true;
            for c in 0..(vertices_per_row - 1) {
                rasterize_wide_gouraud_tri_into(
                    &prev_row[c],
                    &prev_row[c + 1],
                    &cur_row[c],
                    nc_clamped,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
                rasterize_wide_gouraud_tri_into(
                    &prev_row[c + 1],
                    &cur_row[c],
                    &cur_row[c + 1],
                    nc_clamped,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
            }
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }
    if !drew_any {
        return None;
    }
    Some((slab, x0, y0, cw, ch))
}

#[allow(clippy::too_many_arguments)]
fn stream_rasterize_wide_patch_mesh_type6_7(
    raw: &[u8],
    is_type7: bool,
    bpc: u32,
    bpcomp: u32,
    bpflag: u32,
    decode: &[f32],
    nc: usize,
    color_map: &MeshColorMap<'_>,
    ctm: Affine2D,
    dest_box: RectF32,
    background_rgb: Option<[u8; 3]>,
) -> Option<(PageAlignedSlab<u8>, i32, i32, u32, u32)> {
    let x0 = dest_box.x0.floor() as i32;
    let y0 = dest_box.y0.floor() as i32;
    let x1 = dest_box.x1.ceil() as i32;
    let y1 = dest_box.y1.ceil() as i32;
    let cw = (x1 - x0).max(0) as u32;
    let ch = (y1 - y0).max(0) as u32;
    if cw == 0 || ch == 0 || (cw as u64).saturating_mul(ch as u64) > 64 * 1024 * 1024 {
        return None;
    }
    let mut slab = PageAlignedSlab::<u8>::zeroed((cw as usize) * (ch as usize) * 4);
    if let Some([r, g, b]) = background_rgb {
        for px in slab.as_mut_slice().as_chunks_mut::<4>().0 {
            *px = [r, g, b, 255];
        }
    }
    let mut br = MeshBitReader::new(raw);
    let coord_max = ((1u64 << bpc) - 1).max(1) as f64;
    let comp_max = ((1u64 << bpcomp) - 1).max(1) as f64;
    let xmin = decode.first().copied().unwrap_or(0.0);
    let xmax = decode.get(1).copied().unwrap_or(1.0);
    let ymin = decode.get(2).copied().unwrap_or(0.0);
    let ymax = decode.get(3).copied().unwrap_or(1.0);
    let nc_clamped = nc.clamp(1, MAX_WIDE_COMPS);

    let ox = x0 as f32;
    let oy = y0 as f32;
    let ox1 = ox + cw as f32;
    let oy1 = oy + ch as f32;
    let cw_i = cw as i32;
    let ch_i = ch as i32;
    let dst = slab.as_mut_slice();

    let mut prev_pts = [(0.0f32, 0.0f32); 16];
    let mut prev_cols = [[0.0f32; MAX_WIDE_COMPS]; 4];
    let mut have_prev = false;
    let mut drew_any = background_rgb.is_some();
    let mut grid_v = vec![[WideMeshVertex::default(); 17]; 17];

    const MAX_PATCHES: usize = 1_000_000;
    let mut patches = 0usize;
    while br.bit_pos + (bpflag as usize) <= br.total_bits && patches < MAX_PATCHES {
        let Some(raw_flag) = br.read_bits(bpflag) else {
            break;
        };
        let flag = raw_flag & 3;
        let mut pts = [(0.0f32, 0.0f32); 16];
        let mut cols = [[0.0f32; MAX_WIDE_COMPS]; 4];

        let n_read_pts = if flag == 0 {
            if is_type7 { 16 } else { 12 }
        } else {
            if !have_prev {
                break;
            }
            if is_type7 { 12 } else { 8 }
        };

        if flag == 0 {
            let mut ok = true;
            for p in pts.iter_mut().take(n_read_pts) {
                if let Some(pt) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) {
                    *p = pt;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            for col in &mut cols {
                if let Some(c) = br.read_vertex_comps_wide(bpcomp, comp_max, decode, nc) {
                    *col = c;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        } else {
            match flag {
                1 => {
                    pts[0] = prev_pts[3];
                    pts[1] = prev_pts[4];
                    pts[2] = prev_pts[5];
                    pts[3] = prev_pts[6];
                    cols[0] = prev_cols[1];
                    cols[1] = prev_cols[2];
                }
                2 => {
                    pts[0] = prev_pts[6];
                    pts[1] = prev_pts[7];
                    pts[2] = prev_pts[8];
                    pts[3] = prev_pts[9];
                    cols[0] = prev_cols[2];
                    cols[1] = prev_cols[3];
                }
                3 => {
                    pts[0] = prev_pts[9];
                    pts[1] = prev_pts[10];
                    pts[2] = prev_pts[11];
                    pts[3] = prev_pts[0];
                    cols[0] = prev_cols[3];
                    cols[1] = prev_cols[0];
                }
                _ => break,
            }
            let mut ok = true;
            for p in pts.iter_mut().skip(4).take(n_read_pts) {
                if let Some(pt) = br.read_point(bpc, coord_max, xmin, xmax, ymin, ymax, ctm) {
                    *p = pt;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            let Some(c2) = br.read_vertex_comps_wide(bpcomp, comp_max, decode, nc) else {
                break;
            };
            let Some(c3) = br.read_vertex_comps_wide(bpcomp, comp_max, decode, nc) else {
                break;
            };
            cols[2] = c2;
            cols[3] = c3;
        }
        br.align_byte();

        prev_pts = pts;
        prev_cols = cols;
        have_prev = true;
        patches += 1;

        let n_hull = if is_type7 { 16 } else { 12 };
        let (mut pmin_x, mut pmin_y) = (f32::INFINITY, f32::INFINITY);
        let (mut pmax_x, mut pmax_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &(px, py) in &pts[..n_hull] {
            pmin_x = pmin_x.min(px);
            pmin_y = pmin_y.min(py);
            pmax_x = pmax_x.max(px);
            pmax_y = pmax_y.max(py);
        }
        let span_x = pmax_x - pmin_x;
        let span_y = pmax_y - pmin_y;
        if (span_x < 1e-4 && span_y < 1e-4)
            || pmax_x < ox - 1.0
            || pmin_x > ox1 + 1.0
            || pmax_y < oy - 1.0
            || pmin_y > oy1 + 1.0
        {
            continue;
        }
        drew_any = true;

        let max_span = span_x.max(span_y);
        let steps: usize = if max_span <= 2.0 {
            1
        } else if max_span <= 8.0 {
            2
        } else if max_span <= 24.0 {
            4
        } else if max_span <= 64.0 {
            8
        } else if max_span <= 160.0 {
            16
        } else {
            32
        };

        let mut g = [[(0.0f32, 0.0f32); 4]; 4];
        g[0][0] = pts[0];
        g[0][1] = pts[1];
        g[0][2] = pts[2];
        g[0][3] = pts[3];
        g[1][3] = pts[4];
        g[2][3] = pts[5];
        g[3][3] = pts[6];
        g[3][2] = pts[7];
        g[3][1] = pts[8];
        g[3][0] = pts[9];
        g[2][0] = pts[10];
        g[1][0] = pts[11];

        if is_type7 {
            g[1][1] = pts[12];
            g[1][2] = pts[13];
            g[2][2] = pts[14];
            g[2][1] = pts[15];
        } else {
            let coons_pt = |a: (f32, f32),
                            b: (f32, f32),
                            c: (f32, f32),
                            d: (f32, f32),
                            e: (f32, f32),
                            f: (f32, f32),
                            h: (f32, f32),
                            k: (f32, f32)|
             -> (f32, f32) {
                let x = (-4.0 * a.0 + 6.0 * (b.0 + c.0) - 2.0 * (d.0 + e.0) + 3.0 * (f.0 + h.0)
                    - k.0)
                    / 9.0;
                let y = (-4.0 * a.1 + 6.0 * (b.1 + c.1) - 2.0 * (d.1 + e.1) + 3.0 * (f.1 + h.1)
                    - k.1)
                    / 9.0;
                (x, y)
            };
            g[1][1] = coons_pt(
                g[0][0], g[0][1], g[1][0], g[0][3], g[3][0], g[3][1], g[1][3], g[3][3],
            );
            g[1][2] = coons_pt(
                g[0][3], g[0][2], g[1][3], g[0][0], g[3][3], g[3][2], g[1][0], g[3][0],
            );
            g[2][2] = coons_pt(
                g[3][3], g[3][2], g[2][3], g[3][0], g[0][3], g[0][2], g[2][0], g[0][0],
            );
            g[2][1] = coons_pt(
                g[3][0], g[3][1], g[2][0], g[3][3], g[0][0], g[0][1], g[2][3], g[0][3],
            );
        }

        let bernstein = |t: f32| -> [f32; 4] {
            let s = 1.0 - t;
            [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
        };
        let inv_steps = 1.0 / steps as f32;
        for (iu, row) in grid_v.iter_mut().enumerate().take(steps + 1) {
            let u = iu as f32 * inv_steps;
            let bu = bernstein(u);
            for (iv, cell) in row.iter_mut().enumerate().take(steps + 1) {
                let v = iv as f32 * inv_steps;
                let bv = bernstein(v);
                let (mut px, mut py) = (0.0f32, 0.0f32);
                for i in 0..4 {
                    for j in 0..4 {
                        let w = bu[i] * bv[j];
                        px += w * g[i][j].0;
                        py += w * g[i][j].1;
                    }
                }
                let w00 = (1.0 - u) * (1.0 - v);
                let w01 = (1.0 - u) * v;
                let w11 = u * v;
                let w10 = u * (1.0 - v);
                let mut c = [0.0f32; MAX_WIDE_COMPS];
                for k in 0..nc_clamped {
                    c[k] =
                        w00 * cols[0][k] + w01 * cols[1][k] + w11 * cols[2][k] + w10 * cols[3][k];
                }
                *cell = WideMeshVertex { x: px, y: py, c };
            }
        }
        for iu in 0..steps {
            for iv in 0..steps {
                rasterize_wide_gouraud_tri_into(
                    &grid_v[iu][iv],
                    &grid_v[iu + 1][iv],
                    &grid_v[iu][iv + 1],
                    nc_clamped,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
                rasterize_wide_gouraud_tri_into(
                    &grid_v[iu + 1][iv],
                    &grid_v[iu + 1][iv + 1],
                    &grid_v[iu][iv + 1],
                    nc_clamped,
                    color_map,
                    ox,
                    oy,
                    cw_i,
                    ch_i,
                    cw as usize,
                    dst,
                );
            }
        }
    }
    if !drew_any {
        return None;
    }
    Some((slab, x0, y0, cw, ch))
}
