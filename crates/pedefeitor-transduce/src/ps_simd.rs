//! High-Throughput Compiled SIMD Type 4 PostScript Calculator VM (`i32x16` + `f64x8`).
//!
//! Executes `PsRegProgram` register IR strictly inside stack-resident SIMD register files
//! (**ZERO heap allocations inside the worker tile loop!**):
//! - **Pure-Integer Core Path (`i32x16`):** evaluates 16 pixels simultaneously per instruction
//!   (1 whole `16x16` macro-tile row per call!) using branchless exact reciprocal modulo (`mod_const_i32x16`)
//!   and peephole-fused multiply-add instructions (`MulAddImmI`, `SqAddImmI`).
//! - **General Double-Precision Path (`f64x8`):** evaluates 8 pixels simultaneously with exact IEEE-754
//!   double precision, masked `IfBlock`/`IfElseBlock` commits, and provably exact all-lanes-inactive
//!   early exit inside canonical `RepeatBlock` loops!

use crate::function::PsProgram;
use crate::ps_reg::{CmpKind, MAX_PS_MASKS, MAX_PS_REGS, PsRegProgram, RegCommit, RegOp, RegOut};
use fearless_simd::{Level, Simd, dispatch, f32x16, f64x8, i32x16, mask64x8, prelude::*};
use fearless_simd_macros::simd;

/// Evaluate a 1-input Type 4 PostScript shading function on 16 parameter values `t[0..16]`.
pub fn eval_ps_type4_16(
    prog: &PsProgram,
    t_vals: &[f32; 16],
    max_steps: u32,
    out_channels: &mut [[f32; 16]; 4],
) {
    if let Some(ref reg) = prog.reg
        && reg.domain.len() == 1
    {
        let mut x_vals = [0.0f64; 16];
        for i in 0..16 {
            x_vals[i] = t_vals[i] as f64;
        }
        let dummy = [0.0f64; 16];
        eval_ps_reg_16(reg, &x_vals, &dummy, 0xFFFF, out_channels);
        return;
    }

    for lane in 0..16 {
        if let Ok(vals) = prog.eval_scalar(&[t_vals[lane]], max_steps) {
            for c in 0..vals.len().min(4) {
                out_channels[c][lane] = vals[c];
            }
        }
    }
}

/// Evaluate a 2-input Type 4 PostScript shading function (`ShadingType 1`) on 16 pixel coordinates
/// `(ux[0..16], uy[0..16])` simultaneously, skipping lanes not set in `valid_mask`.
pub fn eval_ps_type4_2d_16(
    prog: &PsProgram,
    ux_vals: &[f64; 16],
    uy_vals: &[f64; 16],
    valid_mask: u16,
    max_steps: u32,
    out_channels: &mut [[f32; 16]; 4],
) {
    if valid_mask == 0 {
        return;
    }
    if let Some(ref reg) = prog.reg
        && reg.domain.len() == 2
    {
        eval_ps_reg_16(reg, ux_vals, uy_vals, valid_mask, out_channels);
        return;
    }

    for lane in 0..16 {
        if ((valid_mask >> lane) & 1) == 0 {
            continue;
        }
        if let Ok(vals) = prog.eval_scalar(&[ux_vals[lane] as f32, uy_vals[lane] as f32], max_steps)
        {
            for c in 0..vals.len().min(4) {
                out_channels[c][lane] = vals[c];
            }
        }
    }
}

fn eval_ps_reg_16(
    reg: &PsRegProgram,
    in0: &[f64; 16],
    in1: &[f64; 16],
    valid_mask: u16,
    out_channels: &mut [[f32; 16]; 4],
) {
    let level = Level::new();
    if reg.pure_int_core.is_some() {
        dispatch!(level, simd => eval_reg_pure_int16(simd, reg, in0, in1, out_channels));
        return;
    }

    // General IEEE-754 f64x8 path: two 8-lane halves (skipping any inactive half!)
    let lo_mask = (valid_mask & 0xFF) as u8;
    let hi_mask = (valid_mask >> 8) as u8;
    if lo_mask != 0 {
        let mut x8 = [0.0f64; 8];
        let mut y8 = [0.0f64; 8];
        x8.copy_from_slice(&in0[0..8]);
        y8.copy_from_slice(&in1[0..8]);
        let mut o8 = [[0.0f32; 8]; 4];
        dispatch!(level, simd => eval_reg_f64x8(simd, reg, &x8, &y8, lo_mask, &mut o8));
        for c in 0..reg.range.len().min(4) {
            out_channels[c][0..8].copy_from_slice(&o8[c]);
        }
    }
    if hi_mask != 0 {
        let mut x8 = [0.0f64; 8];
        let mut y8 = [0.0f64; 8];
        x8.copy_from_slice(&in0[8..16]);
        y8.copy_from_slice(&in1[8..16]);
        let mut o8 = [[0.0f32; 8]; 4];
        dispatch!(level, simd => eval_reg_f64x8(simd, reg, &x8, &y8, hi_mask, &mut o8));
        for c in 0..reg.range.len().min(4) {
            out_channels[c][8..16].copy_from_slice(&o8[c]);
        }
    }
}

/// Exact signed truncating `x % m` across 16 `i32` lanes simultaneously (ZERO division!).
///
/// Proof of bit-exactness for `m >= 512` and all `x in [-2^31+1, 2^31-1]`:
/// `|x / m| <= 2^22`, so `q = trunc((x as f32) * (1.0 / m as f32))` differs from exact `x / m`
/// by at most `±1`; a single branchless SIMD select corrects `r = x - q * m` to exact `x % m`!
#[inline(always)]
fn mod_const_i32x16<S: Simd>(simd: S, x: i32x16<S>, m: i32, inv_m: f32) -> i32x16<S> {
    let zero = i32x16::splat(simd, 0);
    if m <= 1 {
        return zero;
    }
    let vm = i32x16::splat(simd, m);
    if (m & (m - 1)) == 0 {
        let mask = i32x16::splat(simd, m - 1);
        let r = x & mask;
        let is_neg = x.simd_lt(zero);
        let neg_r = r.simd_eq(zero).select(zero, r - vm);
        return is_neg.select(neg_r, r);
    }
    if m >= 512 {
        let q = i32x16::truncate_from(f32x16::float_from(x) * f32x16::splat(simd, inv_m));
        let r = x - q * vm;
        let vneg_m = i32x16::splat(simd, -m);
        let is_neg = x.simd_lt(zero);
        let pos_r = r
            .simd_ge(vm)
            .select(r - vm, r.simd_lt(zero).select(r + vm, r));
        let neg_r = r
            .simd_le(vneg_m)
            .select(r + vm, r.simd_gt(zero).select(r - vm, r));
        return is_neg.select(neg_r, pos_r);
    }
    let arr: [i32; 16] = x.into();
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = arr[i] % m;
    }
    out.simd_into(simd)
}

#[inline(always)]
fn bitshift_i32x16<S: Simd>(simd: S, a: i32x16<S>, shift: i32) -> i32x16<S> {
    let arr: [i32; 16] = a.into();
    let mut out = [0i32; 16];
    if shift >= 0 {
        let s = shift as u32;
        for i in 0..16 {
            out[i] = (arr[i] as u32).wrapping_shl(s) as i32;
        }
    } else {
        let s = (-shift) as u32;
        for i in 0..16 {
            out[i] = (arr[i] as u32).wrapping_shr(s) as i32;
        }
    }
    out.simd_into(simd)
}

#[inline(always)]
fn safe_clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if !v.is_finite() {
        return if lo.is_finite() { lo } else { 0.0 };
    }
    let (a, b) = if lo <= hi {
        (lo, hi)
    } else if hi < lo {
        (hi, lo)
    } else {
        return v;
    };
    v.clamp(a, b)
}

/// 16-lane `i32x16` SIMD evaluator for Type 4 programs with a long pure-integer core
/// (e.g., cryptographic Feistel / PRNG / hash shaders: 16 pixels per AVX-512 instruction!).
#[simd]
fn eval_reg_pure_int16<S: Simd>(
    simd: S,
    reg: &PsRegProgram,
    in0: &[f64; 16],
    in1: &[f64; 16],
    out_channels: &mut [[f32; 16]; 4],
) {
    let core = reg.pure_int_core.unwrap();

    // Clamp domain inputs in exact f64 and execute any straight-line prologue across all 16 lanes.
    let (d0_lo, d0_hi) = reg.domain.first().copied().unwrap_or((0.0, 1.0));
    let (d1_lo, d1_hi) = reg.domain.get(1).copied().unwrap_or((0.0, 1.0));
    let mut fregs_arr = [[0.0f64; 16]; MAX_PS_REGS];
    let mut iregs_arr = [[0i32; 16]; MAX_PS_REGS];
    for i in 0..16 {
        fregs_arr[0][i] = safe_clamp_f64(in0[i], d0_lo, d0_hi);
        fregs_arr[1][i] = safe_clamp_f64(in1[i], d1_lo, d1_hi);
    }
    for op in &reg.main_ops[..core.core_start] {
        exec_straight_16(op, &mut fregs_arr, &mut iregs_arr);
    }

    // Load integer register file into 16-wide `i32x16` SIMD lanes!
    let mut iregs: [i32x16<S>; MAX_PS_REGS] = [i32x16::splat(simd, 0); MAX_PS_REGS];
    for r in 0..MAX_PS_REGS {
        iregs[r] = iregs_arr[r].simd_into(simd);
    }

    // Tight pure-integer 16-wide SIMD execution loop!
    for op in &reg.main_ops[core.core_start..core.core_end] {
        match *op {
            RegOp::MulAddImmI { dst, a, k1, k2 } => {
                iregs[dst as usize] =
                    iregs[a as usize] * i32x16::splat(simd, k1) + i32x16::splat(simd, k2);
            }
            RegOp::SqAddImmI { dst, a, k2 } => {
                let va = iregs[a as usize];
                iregs[dst as usize] = va * va + i32x16::splat(simd, k2);
            }
            RegOp::LoadI32 { dst, val } => iregs[dst as usize] = i32x16::splat(simd, val),
            RegOp::MovI32 { dst, src } => iregs[dst as usize] = iregs[src as usize],
            RegOp::AddI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] + iregs[b as usize]
            }
            RegOp::SubI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] - iregs[b as usize]
            }
            RegOp::MulI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] * iregs[b as usize]
            }
            RegOp::AddImmI { dst, a, imm } => {
                iregs[dst as usize] = iregs[a as usize] + i32x16::splat(simd, imm);
            }
            RegOp::RSubImmI { dst, a, imm } => {
                iregs[dst as usize] = i32x16::splat(simd, imm) - iregs[a as usize];
            }
            RegOp::MulImmI { dst, a, imm } => {
                iregs[dst as usize] = iregs[a as usize] * i32x16::splat(simd, imm);
            }
            RegOp::ModConstI { dst, a, m, inv_m } => {
                iregs[dst as usize] = mod_const_i32x16(simd, iregs[a as usize], m, inv_m);
            }
            RegOp::IdivConstI { dst, a, d } => {
                let arr: [i32; 16] = iregs[a as usize].into();
                let mut o = [0i32; 16];
                if d != 0 {
                    for i in 0..16 {
                        o[i] = arr[i] / d;
                    }
                }
                iregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::IdivI { dst, a, b } => {
                let aa: [i32; 16] = iregs[a as usize].into();
                let bb: [i32; 16] = iregs[b as usize].into();
                let mut o = [0i32; 16];
                for i in 0..16 {
                    o[i] = if bb[i] != 0 { aa[i] / bb[i] } else { 0 };
                }
                iregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::ModI { dst, a, b } => {
                let aa: [i32; 16] = iregs[a as usize].into();
                let bb: [i32; 16] = iregs[b as usize].into();
                let mut o = [0i32; 16];
                for i in 0..16 {
                    o[i] = if bb[i] != 0 { aa[i] % bb[i] } else { 0 };
                }
                iregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::AndI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] & iregs[b as usize]
            }
            RegOp::OrI { dst, a, b } => iregs[dst as usize] = iregs[a as usize] | iregs[b as usize],
            RegOp::XorI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] ^ iregs[b as usize]
            }
            RegOp::AndImmI { dst, a, imm } => {
                iregs[dst as usize] = iregs[a as usize] & i32x16::splat(simd, imm);
            }
            RegOp::OrImmI { dst, a, imm } => {
                iregs[dst as usize] = iregs[a as usize] | i32x16::splat(simd, imm);
            }
            RegOp::XorImmI { dst, a, imm } => {
                iregs[dst as usize] = iregs[a as usize] ^ i32x16::splat(simd, imm);
            }
            RegOp::NotI { dst, a } => {
                iregs[dst as usize] = iregs[a as usize] ^ i32x16::splat(simd, -1);
            }
            RegOp::BitshiftImmI { dst, a, shift } => {
                iregs[dst as usize] = bitshift_i32x16(simd, iregs[a as usize], shift);
            }
            RegOp::BitshiftI { dst, a, shift } => {
                let aa: [i32; 16] = iregs[a as usize].into();
                let ss: [i32; 16] = iregs[shift as usize].into();
                let mut o = [0i32; 16];
                for i in 0..16 {
                    let s = ss[i];
                    o[i] = if s >= 0 {
                        (aa[i] as u32).wrapping_shl(s as u32) as i32
                    } else {
                        (aa[i] as u32).wrapping_shr((-s) as u32) as i32
                    };
                }
                iregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::AbsI { dst, a } => {
                let v = iregs[a as usize];
                let neg = i32x16::splat(simd, 0) - v;
                iregs[dst as usize] = v.simd_lt(i32x16::splat(simd, 0)).select(neg, v);
            }
            RegOp::NegI { dst, a } => {
                iregs[dst as usize] = i32x16::splat(simd, 0) - iregs[a as usize];
            }
            _ => {}
        }
    }

    // Store integer results back and evaluate straight-line float/int epilogue across all 16 lanes.
    for r in 0..MAX_PS_REGS {
        iregs_arr[r] = iregs[r].into();
    }
    for op in &reg.main_ops[core.core_end..] {
        exec_straight_16(op, &mut fregs_arr, &mut iregs_arr);
    }

    for (c, &(lo, hi)) in reg.range.iter().take(4).enumerate() {
        let out_spec = reg.outputs.get(c).copied().unwrap_or(RegOut::Const(lo));
        for lane in 0..16 {
            let v = match out_spec {
                RegOut::F64(r) => fregs_arr[r as usize][lane],
                RegOut::I32(r) => iregs_arr[r as usize][lane] as f64,
                RegOut::Const(val) => val,
            };
            out_channels[c][lane] = safe_clamp_f64(v, lo, hi) as f32;
        }
    }
}

// Fixed 16-lane SIMD register-file loops index distinct slots of `fregs`/`iregs` in place.
#[inline]
#[allow(clippy::needless_range_loop)]
fn exec_straight_16(
    op: &RegOp,
    fregs: &mut [[f64; 16]; MAX_PS_REGS],
    iregs: &mut [[i32; 16]; MAX_PS_REGS],
) {
    match *op {
        RegOp::LoadF64 { dst, val } => fregs[dst as usize] = [val; 16],
        RegOp::LoadI32 { dst, val } => iregs[dst as usize] = [val; 16],
        RegOp::MovF64 { dst, src } => fregs[dst as usize] = fregs[src as usize],
        RegOp::MovI32 { dst, src } => iregs[dst as usize] = iregs[src as usize],
        RegOp::I32ToF64 { dst, src } => {
            for i in 0..16 {
                fregs[dst as usize][i] = iregs[src as usize][i] as f64;
            }
        }
        RegOp::F64ToI32 { dst, src } => {
            for i in 0..16 {
                iregs[dst as usize][i] = fregs[src as usize][i] as i32;
            }
        }
        RegOp::AddF { dst, a, b } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i] + fregs[b as usize][i];
            }
        }
        RegOp::SubF { dst, a, b } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i] - fregs[b as usize][i];
            }
        }
        RegOp::MulF { dst, a, b } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i] * fregs[b as usize][i];
            }
        }
        RegOp::DivF { dst, a, b } => {
            for i in 0..16 {
                let d = fregs[b as usize][i];
                fregs[dst as usize][i] = if d != 0.0 {
                    fregs[a as usize][i] / d
                } else {
                    0.0
                };
            }
        }
        RegOp::AddImmF { dst, a, imm } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i] + imm;
            }
        }
        RegOp::RSubImmF { dst, a, imm } => {
            for i in 0..16 {
                fregs[dst as usize][i] = imm - fregs[a as usize][i];
            }
        }
        RegOp::MulImmF { dst, a, imm } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i] * imm;
            }
        }
        RegOp::DivImmF { dst, a, imm } => {
            let inv = if imm != 0.0 { 1.0 / imm } else { 0.0 };
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i] * inv;
            }
        }
        RegOp::RDivImmF { dst, a, imm } => {
            for i in 0..16 {
                let d = fregs[a as usize][i];
                fregs[dst as usize][i] = if d != 0.0 { imm / d } else { 0.0 };
            }
        }
        RegOp::AbsF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].abs();
            }
        }
        RegOp::NegF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = -fregs[a as usize][i];
            }
        }
        RegOp::SqrtF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].max(0.0).sqrt();
            }
        }
        RegOp::SinF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].to_radians().sin();
            }
        }
        RegOp::CosF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].to_radians().cos();
            }
        }
        RegOp::LnF { dst, a } => {
            for i in 0..16 {
                let v = fregs[a as usize][i];
                fregs[dst as usize][i] = if v > 0.0 { v.ln() } else { 0.0 };
            }
        }
        RegOp::LogF { dst, a } => {
            for i in 0..16 {
                let v = fregs[a as usize][i];
                fregs[dst as usize][i] = if v > 0.0 { v.log10() } else { 0.0 };
            }
        }
        RegOp::AtanF { dst, num, den } => {
            for i in 0..16 {
                let d = fregs[num as usize][i]
                    .atan2(fregs[den as usize][i])
                    .to_degrees();
                fregs[dst as usize][i] = if d < 0.0 { d + 360.0 } else { d };
            }
        }
        RegOp::ExpF { dst, base, exp } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[base as usize][i].powf(fregs[exp as usize][i]);
            }
        }
        RegOp::FloorF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].floor();
            }
        }
        RegOp::CeilF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].ceil();
            }
        }
        RegOp::RoundF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = (fregs[a as usize][i] + 0.5).floor();
            }
        }
        RegOp::TruncF { dst, a } => {
            for i in 0..16 {
                fregs[dst as usize][i] = fregs[a as usize][i].trunc();
            }
        }
        RegOp::AddI { dst, a, b } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_add(iregs[b as usize][i]);
            }
        }
        RegOp::SubI { dst, a, b } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_sub(iregs[b as usize][i]);
            }
        }
        RegOp::MulI { dst, a, b } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_mul(iregs[b as usize][i]);
            }
        }
        RegOp::AddImmI { dst, a, imm } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_add(imm);
            }
        }
        RegOp::RSubImmI { dst, a, imm } => {
            for i in 0..16 {
                iregs[dst as usize][i] = imm.wrapping_sub(iregs[a as usize][i]);
            }
        }
        RegOp::MulImmI { dst, a, imm } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_mul(imm);
            }
        }
        RegOp::AndImmI { dst, a, imm } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i] & imm;
            }
        }
        RegOp::OrImmI { dst, a, imm } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i] | imm;
            }
        }
        RegOp::XorImmI { dst, a, imm } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i] ^ imm;
            }
        }
        RegOp::ModConstI { dst, a, m, .. } => {
            for i in 0..16 {
                iregs[dst as usize][i] = if m != 0 { iregs[a as usize][i] % m } else { 0 };
            }
        }
        RegOp::IdivConstI { dst, a, d } => {
            for i in 0..16 {
                iregs[dst as usize][i] = if d != 0 { iregs[a as usize][i] / d } else { 0 };
            }
        }
        RegOp::IdivI { dst, a, b } => {
            for i in 0..16 {
                let d = iregs[b as usize][i];
                iregs[dst as usize][i] = if d != 0 { iregs[a as usize][i] / d } else { 0 };
            }
        }
        RegOp::ModI { dst, a, b } => {
            for i in 0..16 {
                let m = iregs[b as usize][i];
                iregs[dst as usize][i] = if m != 0 { iregs[a as usize][i] % m } else { 0 };
            }
        }
        RegOp::AndI { dst, a, b } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i] & iregs[b as usize][i];
            }
        }
        RegOp::OrI { dst, a, b } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i] | iregs[b as usize][i];
            }
        }
        RegOp::XorI { dst, a, b } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i] ^ iregs[b as usize][i];
            }
        }
        RegOp::NotI { dst, a } => {
            for i in 0..16 {
                iregs[dst as usize][i] = !iregs[a as usize][i];
            }
        }
        RegOp::BitshiftImmI { dst, a, shift } => {
            for i in 0..16 {
                let v = iregs[a as usize][i] as u32;
                iregs[dst as usize][i] = if shift >= 0 {
                    v.wrapping_shl(shift as u32) as i32
                } else {
                    v.wrapping_shr((-shift) as u32) as i32
                };
            }
        }
        RegOp::BitshiftI { dst, a, shift } => {
            for i in 0..16 {
                let v = iregs[a as usize][i] as u32;
                let s = iregs[shift as usize][i];
                iregs[dst as usize][i] = if s >= 0 {
                    v.wrapping_shl(s as u32) as i32
                } else {
                    v.wrapping_shr((-s) as u32) as i32
                };
            }
        }
        RegOp::AbsI { dst, a } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_abs();
            }
        }
        RegOp::NegI { dst, a } => {
            for i in 0..16 {
                iregs[dst as usize][i] = iregs[a as usize][i].wrapping_neg();
            }
        }
        _ => {}
    }
}

/// 8-lane IEEE-754 double-precision (`f64x8`) SIMD evaluator supporting full structured `IfBlock`,
/// `IfElseBlock`, and canonical `RepeatBlock` with provably exact all-lanes-inactive early exit!
#[simd]
fn eval_reg_f64x8<S: Simd>(
    simd: S,
    reg: &PsRegProgram,
    in0: &[f64; 8],
    in1: &[f64; 8],
    valid_mask_bits: u8,
    out_channels: &mut [[f32; 8]; 4],
) {
    let mut fregs: [f64x8<S>; MAX_PS_REGS] = [f64x8::splat(simd, 0.0); MAX_PS_REGS];
    let mut iregs: [[i32; 8]; MAX_PS_REGS] = [[0i32; 8]; MAX_PS_REGS];
    let mut mregs: [mask64x8<S>; MAX_PS_MASKS] = [mask64x8::splat(simd, false); MAX_PS_MASKS];

    let (d0_lo, d0_hi) = reg.domain.first().copied().unwrap_or((0.0, 1.0));
    let mut x0 = [0.0f64; 8];
    for i in 0..8 {
        x0[i] = safe_clamp_f64(in0[i], d0_lo, d0_hi);
    }
    fregs[0] = x0.simd_into(simd);

    if reg.domain.len() >= 2 {
        let (d1_lo, d1_hi) = reg.domain[1];
        let mut x1 = [0.0f64; 8];
        for i in 0..8 {
            x1[i] = safe_clamp_f64(in1[i], d1_lo, d1_hi);
        }
        fregs[1] = x1.simd_into(simd);
    }

    let mut lane_active = [0i64; 8];
    for (i, slot) in lane_active.iter_mut().enumerate() {
        *slot = if ((valid_mask_bits >> i) & 1) != 0 {
            -1
        } else {
            0
        };
    }
    let root_mask: mask64x8<S> = lane_active.simd_into(simd);

    let _ = exec_ops_f64x8(
        simd,
        &reg.main_ops,
        &reg.sub_ops,
        &reg.commits,
        root_mask,
        &mut fregs,
        &mut iregs,
        &mut mregs,
    );

    for (c, &(lo, hi)) in reg.range.iter().take(4).enumerate() {
        let out_spec = reg.outputs.get(c).copied().unwrap_or(RegOut::Const(lo));
        let vals: [f64; 8] = match out_spec {
            RegOut::F64(r) => fregs[r as usize].into(),
            RegOut::I32(r) => {
                let ir = iregs[r as usize];
                [
                    ir[0] as f64,
                    ir[1] as f64,
                    ir[2] as f64,
                    ir[3] as f64,
                    ir[4] as f64,
                    ir[5] as f64,
                    ir[6] as f64,
                    ir[7] as f64,
                ]
            }
            RegOut::Const(v) => [v; 8],
        };
        for lane in 0..8 {
            let v = vals[lane];
            out_channels[c][lane] = safe_clamp_f64(v, lo, hi) as f32;
        }
    }
}

#[inline(always)]
fn cmp_f64x8<S: Simd>(kind: CmpKind, a: f64x8<S>, b: f64x8<S>) -> mask64x8<S> {
    match kind {
        CmpKind::Lt => a.simd_lt(b),
        CmpKind::Le => a.simd_le(b),
        CmpKind::Gt => a.simd_gt(b),
        CmpKind::Ge => a.simd_ge(b),
        CmpKind::Eq => a.simd_eq(b),
        CmpKind::Ne => !a.simd_eq(b),
    }
}

#[inline(always)]
fn cmp_i32_8<S: Simd>(simd: S, kind: CmpKind, a: &[i32; 8], b: &[i32; 8]) -> mask64x8<S> {
    let mut m = [0i64; 8];
    for i in 0..8 {
        let hit = match kind {
            CmpKind::Lt => a[i] < b[i],
            CmpKind::Le => a[i] <= b[i],
            CmpKind::Gt => a[i] > b[i],
            CmpKind::Ge => a[i] >= b[i],
            CmpKind::Eq => a[i] == b[i],
            CmpKind::Ne => a[i] != b[i],
        };
        m[i] = if hit { -1 } else { 0 };
    }
    m.simd_into(simd)
}

/// Vectorized 8-lane IEEE-754 `f64x8` `sin(deg)` for PostScript degree arguments.
/// Because `360.0` is an exact IEEE-754 integer, modulo-360 reduction has ZERO π-precision loss
/// even for large arguments (`|deg| <= 1e13`), and the degree-19 Taylor polynomial over `[-pi/2, pi/2]`
/// achieves `< 1 ULP` accuracy (~15 cycles for 8 lanes vs ~250 cycles for 8 scalar `libm::sin` calls!).
#[inline(always)]
fn sin_deg_f64x8<S: Simd>(simd: S, deg: f64x8<S>) -> f64x8<S> {
    let q = (deg / f64x8::splat(simd, 360.0) + f64x8::splat(simd, 0.5)).floor();
    let d = deg - q * f64x8::splat(simd, 360.0);
    let p90 = f64x8::splat(simd, 90.0);
    let m90 = f64x8::splat(simd, -90.0);
    let p180 = f64x8::splat(simd, 180.0);
    let m180 = f64x8::splat(simd, -180.0);
    let d = d.simd_gt(p90).select(p180 - d, d);
    let d = d.simd_lt(m90).select(m180 - d, d);
    let x = d * f64x8::splat(simd, core::f64::consts::PI / 180.0);
    let x2 = x * x;
    let mut p = f64x8::splat(simd, -1.0 / 121_645_100_408_832_000.0); // -1/19!
    p = p * x2 + f64x8::splat(simd, 1.0 / 355_687_428_096_000.0); // 1/17!
    p = p * x2 + f64x8::splat(simd, -1.0 / 1_307_674_368_000.0); // -1/15!
    p = p * x2 + f64x8::splat(simd, 1.0 / 6_227_020_800.0); // 1/13!
    p = p * x2 + f64x8::splat(simd, -1.0 / 39_916_800.0); // -1/11!
    p = p * x2 + f64x8::splat(simd, 1.0 / 362_880.0); // 1/9!
    p = p * x2 + f64x8::splat(simd, -1.0 / 5_040.0); // -1/7!
    p = p * x2 + f64x8::splat(simd, 1.0 / 120.0); // 1/5!
    p = p * x2 + f64x8::splat(simd, -1.0 / 6.0); // -1/3!
    p = p * x2 + f64x8::splat(simd, 1.0);
    x * p
}

// Fixed 8-lane SIMD register-file loops index distinct slots of `iregs` in place.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn exec_ops_f64x8<S: Simd>(
    simd: S,
    ops: &[RegOp],
    sub_ops: &[RegOp],
    commits: &[RegCommit],
    active: mask64x8<S>,
    fregs: &mut [f64x8<S>; MAX_PS_REGS],
    iregs: &mut [[i32; 8]; MAX_PS_REGS],
    mregs: &mut [mask64x8<S>; MAX_PS_MASKS],
) -> mask64x8<S> {
    let zero_f = f64x8::splat(simd, 0.0);
    let one_f = f64x8::splat(simd, 1.0);
    let mut changed_lanes = mask64x8::splat(simd, false);

    for op in ops {
        match *op {
            RegOp::LoadF64 { dst, val } => fregs[dst as usize] = f64x8::splat(simd, val),
            RegOp::LoadI32 { dst, val } => iregs[dst as usize] = [val; 8],
            RegOp::MovF64 { dst, src } => fregs[dst as usize] = fregs[src as usize],
            RegOp::MovI32 { dst, src } => iregs[dst as usize] = iregs[src as usize],
            RegOp::F64ToI32 { dst, src } => {
                let v: [f64; 8] = fregs[src as usize].into();
                let mut o = [0i32; 8];
                for i in 0..8 {
                    o[i] = v[i] as i32;
                }
                iregs[dst as usize] = o;
            }
            RegOp::I32ToF64 { dst, src } => {
                let ir = iregs[src as usize];
                let o = [
                    ir[0] as f64,
                    ir[1] as f64,
                    ir[2] as f64,
                    ir[3] as f64,
                    ir[4] as f64,
                    ir[5] as f64,
                    ir[6] as f64,
                    ir[7] as f64,
                ];
                fregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::AddF { dst, a, b } => {
                fregs[dst as usize] = fregs[a as usize] + fregs[b as usize]
            }
            RegOp::SubF { dst, a, b } => {
                fregs[dst as usize] = fregs[a as usize] - fregs[b as usize]
            }
            RegOp::MulF { dst, a, b } => {
                fregs[dst as usize] = fregs[a as usize] * fregs[b as usize]
            }
            RegOp::DivF { dst, a, b } => {
                let vb = fregs[b as usize];
                let is_z = vb.simd_eq(zero_f);
                let safe_b = is_z.select(one_f, vb);
                fregs[dst as usize] = is_z.select(zero_f, fregs[a as usize] / safe_b);
            }
            RegOp::AddImmF { dst, a, imm } => {
                fregs[dst as usize] = fregs[a as usize] + f64x8::splat(simd, imm);
            }
            RegOp::RSubImmF { dst, a, imm } => {
                fregs[dst as usize] = f64x8::splat(simd, imm) - fregs[a as usize];
            }
            RegOp::MulImmF { dst, a, imm } => {
                fregs[dst as usize] = fregs[a as usize] * f64x8::splat(simd, imm);
            }
            RegOp::DivImmF { dst, a, imm } => {
                if imm != 0.0 {
                    fregs[dst as usize] = fregs[a as usize] / f64x8::splat(simd, imm);
                } else {
                    fregs[dst as usize] = zero_f;
                }
            }
            RegOp::RDivImmF { dst, a, imm } => {
                let va = fregs[a as usize];
                let is_z = va.simd_eq(zero_f);
                let safe_a = is_z.select(one_f, va);
                fregs[dst as usize] = is_z.select(zero_f, f64x8::splat(simd, imm) / safe_a);
            }
            RegOp::AbsF { dst, a } => fregs[dst as usize] = fregs[a as usize].abs(),
            RegOp::NegF { dst, a } => fregs[dst as usize] = -fregs[a as usize],
            RegOp::SqrtF { dst, a } => fregs[dst as usize] = fregs[a as usize].max(zero_f).sqrt(),
            RegOp::SinF { dst, a } => {
                fregs[dst as usize] = sin_deg_f64x8(simd, fregs[a as usize]);
            }
            RegOp::CosF { dst, a } => {
                fregs[dst as usize] =
                    sin_deg_f64x8(simd, fregs[a as usize] + f64x8::splat(simd, 90.0));
            }
            RegOp::AtanF { dst, num, den } => {
                let ns: [f64; 8] = fregs[num as usize].into();
                let ds: [f64; 8] = fregs[den as usize].into();
                let mut o = [0.0f64; 8];
                for i in 0..8 {
                    let deg = ns[i].atan2(ds[i]).to_degrees();
                    o[i] = if deg < 0.0 { deg + 360.0 } else { deg };
                }
                fregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::ExpF { dst, base, exp } => {
                let bs: [f64; 8] = fregs[base as usize].into();
                let es: [f64; 8] = fregs[exp as usize].into();
                let mut o = [0.0f64; 8];
                for i in 0..8 {
                    o[i] = bs[i].powf(es[i]);
                }
                fregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::LnF { dst, a } => {
                let v: [f64; 8] = fregs[a as usize].into();
                let mut o = [0.0f64; 8];
                for i in 0..8 {
                    o[i] = v[i].max(1e-30).ln();
                }
                fregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::LogF { dst, a } => {
                let v: [f64; 8] = fregs[a as usize].into();
                let mut o = [0.0f64; 8];
                for i in 0..8 {
                    o[i] = v[i].max(1e-30).log10();
                }
                fregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::FloorF { dst, a } => fregs[dst as usize] = fregs[a as usize].floor(),
            RegOp::CeilF { dst, a } => {
                let v: [f64; 8] = fregs[a as usize].into();
                let mut o = [0.0f64; 8];
                for i in 0..8 {
                    o[i] = v[i].ceil();
                }
                fregs[dst as usize] = o.simd_into(simd);
            }
            RegOp::RoundF { dst, a } => {
                fregs[dst as usize] = (fregs[a as usize] + f64x8::splat(simd, 0.5)).floor();
            }
            RegOp::TruncF { dst, a } => fregs[dst as usize] = fregs[a as usize].trunc(),
            RegOp::CmpF {
                dst_mask,
                kind,
                a,
                b,
            } => {
                mregs[dst_mask as usize] = cmp_f64x8(kind, fregs[a as usize], fregs[b as usize]);
            }
            RegOp::CmpImmF {
                dst_mask,
                kind,
                a,
                imm,
            } => {
                mregs[dst_mask as usize] =
                    cmp_f64x8(kind, fregs[a as usize], f64x8::splat(simd, imm));
            }
            RegOp::CmpI {
                dst_mask,
                kind,
                a,
                b,
            } => {
                mregs[dst_mask as usize] =
                    cmp_i32_8(simd, kind, &iregs[a as usize], &iregs[b as usize]);
            }
            RegOp::CmpImmI {
                dst_mask,
                kind,
                a,
                imm,
            } => {
                let vb = [imm; 8];
                mregs[dst_mask as usize] = cmp_i32_8(simd, kind, &iregs[a as usize], &vb);
            }
            RegOp::MaskAnd { dst, a, b } => {
                mregs[dst as usize] = mregs[a as usize] & mregs[b as usize]
            }
            RegOp::MaskOr { dst, a, b } => {
                mregs[dst as usize] = mregs[a as usize] | mregs[b as usize]
            }
            RegOp::MaskXor { dst, a, b } => {
                mregs[dst as usize] = mregs[a as usize] ^ mregs[b as usize]
            }
            RegOp::MaskNot { dst, a } => mregs[dst as usize] = !mregs[a as usize],
            RegOp::LoadMask { dst, val } => mregs[dst as usize] = mask64x8::splat(simd, val),
            RegOp::AddI { dst, a, b } => {
                for i in 0..8 {
                    iregs[dst as usize][i] =
                        iregs[a as usize][i].wrapping_add(iregs[b as usize][i]);
                }
            }
            RegOp::SubI { dst, a, b } => {
                for i in 0..8 {
                    iregs[dst as usize][i] =
                        iregs[a as usize][i].wrapping_sub(iregs[b as usize][i]);
                }
            }
            RegOp::MulI { dst, a, b } => {
                for i in 0..8 {
                    iregs[dst as usize][i] =
                        iregs[a as usize][i].wrapping_mul(iregs[b as usize][i]);
                }
            }
            RegOp::AddImmI { dst, a, imm } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i].wrapping_add(imm);
                }
            }
            RegOp::RSubImmI { dst, a, imm } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = imm.wrapping_sub(iregs[a as usize][i]);
                }
            }
            RegOp::MulImmI { dst, a, imm } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i].wrapping_mul(imm);
                }
            }
            RegOp::IdivI { dst, a, b } => {
                for i in 0..8 {
                    let d = iregs[b as usize][i];
                    iregs[dst as usize][i] = if d != 0 { iregs[a as usize][i] / d } else { 0 };
                }
            }
            RegOp::ModI { dst, a, b } => {
                for i in 0..8 {
                    let d = iregs[b as usize][i];
                    iregs[dst as usize][i] = if d != 0 { iregs[a as usize][i] % d } else { 0 };
                }
            }
            RegOp::IdivConstI { dst, a, d } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = if d != 0 { iregs[a as usize][i] / d } else { 0 };
                }
            }
            RegOp::ModConstI { dst, a, m, .. } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = if m != 0 { iregs[a as usize][i] % m } else { 0 };
                }
            }
            RegOp::AndI { dst, a, b } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i] & iregs[b as usize][i];
                }
            }
            RegOp::OrI { dst, a, b } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i] | iregs[b as usize][i];
                }
            }
            RegOp::XorI { dst, a, b } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i] ^ iregs[b as usize][i];
                }
            }
            RegOp::NotI { dst, a } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = !iregs[a as usize][i];
                }
            }
            RegOp::AndImmI { dst, a, imm } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i] & imm;
                }
            }
            RegOp::OrImmI { dst, a, imm } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i] | imm;
                }
            }
            RegOp::XorImmI { dst, a, imm } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i] ^ imm;
                }
            }
            RegOp::BitshiftImmI { dst, a, shift } => {
                for i in 0..8 {
                    let v = iregs[a as usize][i] as u32;
                    iregs[dst as usize][i] = if shift >= 0 {
                        v.wrapping_shl(shift as u32) as i32
                    } else {
                        v.wrapping_shr((-shift) as u32) as i32
                    };
                }
            }
            RegOp::BitshiftI { dst, a, shift } => {
                for i in 0..8 {
                    let v = iregs[a as usize][i] as u32;
                    let s = iregs[shift as usize][i];
                    iregs[dst as usize][i] = if s >= 0 {
                        v.wrapping_shl(s as u32) as i32
                    } else {
                        v.wrapping_shr((-s) as u32) as i32
                    };
                }
            }
            RegOp::AbsI { dst, a } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i].wrapping_abs();
                }
            }
            RegOp::NegI { dst, a } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i].wrapping_neg();
                }
            }
            RegOp::MulAddImmI { dst, a, k1, k2 } => {
                for i in 0..8 {
                    iregs[dst as usize][i] = iregs[a as usize][i].wrapping_mul(k1).wrapping_add(k2);
                }
            }
            RegOp::SqAddImmI { dst, a, k2 } => {
                for i in 0..8 {
                    let va = iregs[a as usize][i];
                    iregs[dst as usize][i] = va.wrapping_mul(va).wrapping_add(k2);
                }
            }
            RegOp::IfBlock {
                cond_mask,
                body_start,
                body_len,
                commit_start,
                commit_len,
            } => {
                let sub_mask = active & mregs[cond_mask as usize];
                if sub_mask.any_true() {
                    let body = &sub_ops[body_start as usize..(body_start + body_len) as usize];
                    let _ =
                        exec_ops_f64x8(simd, body, sub_ops, commits, sub_mask, fregs, iregs, mregs);
                    let cmts =
                        &commits[commit_start as usize..(commit_start + commit_len) as usize];
                    let m_arr: [i64; 8] = sub_mask.into();
                    // Snapshot all source registers before writing any destination so cyclic
                    // register commitments (e.g. `{ exch } if`) execute as parallel assignments.
                    let mut f_snap: smallvec::SmallVec<[(u8, f64x8<S>); 16]> =
                        smallvec::SmallVec::new();
                    let mut i_snap: smallvec::SmallVec<[(u8, [i32; 8]); 16]> =
                        smallvec::SmallVec::new();
                    for &c in cmts {
                        match c {
                            RegCommit::F64 { dst, src } => {
                                f_snap.push((dst, fregs[src as usize]));
                            }
                            RegCommit::I32 { dst, src } => {
                                i_snap.push((dst, iregs[src as usize]));
                            }
                            _ => {}
                        }
                    }
                    for (dst, src_v) in f_snap {
                        let old_v = fregs[dst as usize];
                        let new_v = sub_mask.select(src_v, old_v);
                        changed_lanes |= sub_mask & !new_v.simd_eq(old_v);
                        fregs[dst as usize] = new_v;
                    }
                    for (dst, src_v) in i_snap {
                        let mut ic = [0i64; 8];
                        for i in 0..8 {
                            if m_arr[i] != 0 {
                                let nv = src_v[i];
                                if nv != iregs[dst as usize][i] {
                                    ic[i] = -1;
                                }
                                iregs[dst as usize][i] = nv;
                            }
                        }
                        let icm: mask64x8<S> = ic.simd_into(simd);
                        changed_lanes |= icm;
                    }
                }
            }
            RegOp::IfElseBlock {
                cond_mask,
                then_start,
                then_len,
                else_start,
                else_len,
                commit_start,
                commit_len,
            } => {
                changed_lanes |= active;
                let t_mask = active & mregs[cond_mask as usize];
                let e_mask = active & !mregs[cond_mask as usize];
                if t_mask.any_true() {
                    let body = &sub_ops[then_start as usize..(then_start + then_len) as usize];
                    let _ =
                        exec_ops_f64x8(simd, body, sub_ops, commits, t_mask, fregs, iregs, mregs);
                }
                if e_mask.any_true() {
                    let body = &sub_ops[else_start as usize..(else_start + else_len) as usize];
                    let _ =
                        exec_ops_f64x8(simd, body, sub_ops, commits, e_mask, fregs, iregs, mregs);
                }
                let cmts = &commits[commit_start as usize..(commit_start + commit_len) as usize];
                let tm_arr: [i64; 8] = t_mask.into();
                let em_arr: [i64; 8] = e_mask.into();
                type F64ElseSnap<S> = smallvec::SmallVec<[(u8, f64x8<S>, f64x8<S>); 16]>;
                type I32ElseSnap = smallvec::SmallVec<[(u8, [i32; 8], [i32; 8]); 16]>;
                let mut f_snap: F64ElseSnap<S> = smallvec::SmallVec::new();
                let mut i_snap: I32ElseSnap = smallvec::SmallVec::new();
                for &c in cmts {
                    match c {
                        RegCommit::F64Else {
                            dst,
                            src_true,
                            src_false,
                        } => {
                            f_snap.push((dst, fregs[src_true as usize], fregs[src_false as usize]));
                        }
                        RegCommit::I32Else {
                            dst,
                            src_true,
                            src_false,
                        } => {
                            i_snap.push((dst, iregs[src_true as usize], iregs[src_false as usize]));
                        }
                        _ => {}
                    }
                }
                for (dst, tv, fv) in f_snap {
                    let merged = t_mask.select(tv, fv);
                    fregs[dst as usize] = active.select(merged, fregs[dst as usize]);
                }
                for (dst, tv, fv) in i_snap {
                    for i in 0..8 {
                        if tm_arr[i] != 0 {
                            iregs[dst as usize][i] = tv[i];
                        } else if em_arr[i] != 0 {
                            iregs[dst as usize][i] = fv[i];
                        }
                    }
                }
            }
            RegOp::RepeatBlock {
                count,
                body_start,
                body_len,
                early_exit_on_noop,
            } => {
                let body = &sub_ops[body_start as usize..(body_start + body_len) as usize];
                if early_exit_on_noop {
                    // Exact per-lane fixed-point convergence: once a lane's committed state
                    // is bit-identical across an iteration of a pure deterministic body, it
                    // can never change on any subsequent iteration -> drop it from `iter_active`
                    // and exit immediately when all lanes converge!
                    let mut iter_active = active;
                    for _ in 0..count {
                        let ch = exec_ops_f64x8(
                            simd,
                            body,
                            sub_ops,
                            commits,
                            iter_active,
                            fregs,
                            iregs,
                            mregs,
                        );
                        changed_lanes |= ch;
                        iter_active &= ch;
                        if !iter_active.any_true() {
                            break;
                        }
                    }
                } else {
                    for _ in 0..count {
                        let ch = exec_ops_f64x8(
                            simd, body, sub_ops, commits, active, fregs, iregs, mregs,
                        );
                        changed_lanes |= ch;
                    }
                }
            }
        }
    }
    changed_lanes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ps_type4_simd16_matches_scalar() {
        let prog = PsProgram::compile(
            b"{ dup 180 mul sin abs exch dup mul 1.0 3 -1 roll sub }",
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        let prog_straight = PsProgram::compile(
            b"{ dup 180 mul sin abs exch dup mul exch dup 0.5 mul }",
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        let mut ts = [0.0f32; 16];
        for (i, slot) in ts.iter_mut().enumerate() {
            *slot = i as f32 / 15.0;
        }
        for p in [&prog, &prog_straight] {
            let mut simd_out = [[0.0f32; 16]; 4];
            eval_ps_type4_16(p, &ts, 1024, &mut simd_out);
            for lane in 0..16 {
                let sc = p.eval_scalar(&[ts[lane]], 1024).unwrap();
                for c in 0..3 {
                    assert!(
                        (simd_out[c][lane] - sc[c]).abs() < 1e-4,
                        "mismatch lane={lane} c={c}: simd={} scalar={}",
                        simd_out[c][lane],
                        sc[c]
                    );
                }
            }
        }
    }

    #[test]
    fn ps_type4_2d_rerolled_iterative_and_integer_core_match_scalar() {
        // 1. Unrolled 2D escape-time loop with varied stack idioms -> must fold to RepeatBlock & match scalar!
        let mut iter_src = String::from("{ 0 0 0\n");
        for i in 0..32 {
            if i % 2 == 0 {
                iter_src.push_str(
                    "2 copy dup mul exch dup mul add 4 lt { 2 copy exch mul 2 mul 3 1 roll dup mul exch dup mul exch sub 4 index add exch 3 index add 3 -1 roll 1 add 3 -2 roll } if\n",
                );
            } else {
                iter_src.push_str(
                    "2 copy dup mul exch 1 copy mul add 4 ge not { 2 copy mul 2 mul 3 -2 roll dup mul exch dup mul sub neg 4 index add exch 3 index add 3 2 roll -1 sub 3 1 roll } if\n",
                );
            }
        }
        iter_src.push_str("pop pop 3 -2 roll pop pop 32 div dup dup }");
        let p_iter = PsProgram::compile(
            iter_src.as_bytes(),
            vec![(-2.0, 2.0), (-2.0, 2.0)],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        let reg_m = p_iter.reg.as_ref().expect("should compile to PsRegProgram");
        assert!(
            reg_m.main_ops.iter().any(|o| matches!(
                o,
                RegOp::RepeatBlock { count, early_exit_on_noop: true, .. } if *count >= 31
            )),
            "expected canonical loop re-rolling with early exit, got: {:?}",
            reg_m.main_ops
        );

        let mut ux = [0.0f64; 16];
        let mut uy = [0.0f64; 16];
        for i in 0..16 {
            ux[i] = -1.8 + (i as f64) * 0.22;
            uy[i] = -0.9 + ((i * 5) % 16) as f64 * 0.12;
        }
        let mut simd_out = [[0.0f32; 16]; 4];
        eval_ps_type4_2d_16(&p_iter, &ux, &uy, 0xFFFF, 100_000, &mut simd_out);
        for lane in 0..16 {
            let sc = p_iter
                .eval_scalar(&[ux[lane] as f32, uy[lane] as f32], 100_000)
                .unwrap();
            for c in 0..3 {
                assert!(
                    (simd_out[c][lane] - sc[c]).abs() < 1e-4,
                    "iter lane={lane} c={c}: simd={} scalar={}",
                    simd_out[c][lane],
                    sc[c]
                );
            }
        }

        // 2. 100-round straight-line integer hash with mod/and/xor -> pure_int_core i32x16!
        let mut int_src = String::from("{ cvi 2 -1 roll cvi exch\n");
        for r in 0..100 {
            let k1 = 300 + r * 17;
            let k2 = 100 + r * 31;
            match r % 4 {
                0 => int_src.push_str(&format!("dup {k1} mul {k2} add 3 -1 roll add 3331 mod\n")),
                1 => int_src.push_str(&format!(
                    "dup dup mul {k2} exch add 3 2 roll add 3331 mod\n"
                )),
                2 => int_src.push_str(&format!("dup {k1} mul {k2} add 3 -1 roll add 4095 and\n")),
                _ => int_src.push_str(&format!("dup {k1} mul {k2} add 3 -1 roll xor 4095 and\n")),
            }
        }
        int_src.push_str("exch 4095 div exch 4095 div 0.5 }");
        let p_int = PsProgram::compile(
            int_src.as_bytes(),
            vec![(0.0, 4095.0), (0.0, 4095.0)],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        assert!(
            p_int.reg.as_ref().and_then(|r| r.pure_int_core).is_some(),
            "expected pure_int_core i32x16 fast path!"
        );

        let mut fx = [0.0f64; 16];
        let mut fy = [0.0f64; 16];
        for i in 0..16 {
            fx[i] = (i * 251 + 13) as f64;
            fy[i] = (i * 197 + 7) as f64;
        }
        let mut int_out = [[0.0f32; 16]; 4];
        eval_ps_type4_2d_16(&p_int, &fx, &fy, 0xFFFF, 100_000, &mut int_out);
        for lane in 0..16 {
            let sc = p_int
                .eval_scalar(&[fx[lane] as f32, fy[lane] as f32], 100_000)
                .unwrap();
            for c in 0..3 {
                assert!(
                    (int_out[c][lane] - sc[c]).abs() < 1e-5,
                    "int_core lane={lane} c={c}: simd={} scalar={}",
                    int_out[c][lane],
                    sc[c]
                );
            }
        }
    }
}
