//! PDF Functions (Types 0 Sampled, 2 Exponential, 3 Stitching, and 4 PostScript Calculator).
//!
//! Type 4 `{ ... }` functions compile into a flat `PsOp` bytecode buffer with bounded
//! execution (`RenderLimits::max_ps_steps`) usable both in Stage 3 color/tint transforms
//! and in Stage 5's 16-lane SIMD Type 4 shading evaluator!

use std::sync::Arc;

use pedefeitor_core::{PdfError, Result};
use pedefeitor_parse::{is_pdf_sep, parse_f64_fast};
use smallvec::SmallVec;

use crate::ps_reg::{PsRegProgram, compile_ps_to_reg};

/// Flat bytecode instruction for PDF Type 4 PostScript Calculator VM.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum PsOp {
    Push(f64),
    PushBool(bool),
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    And,
    Bitshift,
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Xor,
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
    /// Conditional jump if top-of-stack == 0.0 (false) to instruction index.
    JumpIfFalse(u32),
    /// Unconditional jump to instruction index.
    Jump(u32),
}

/// Compiled Type 4 PostScript calculator program (bytecode + optional SSA SIMD register IR).
#[derive(Debug, Clone, PartialEq)]
pub struct PsProgram {
    pub ops: Vec<PsOp>,
    pub domain: Vec<(f32, f32)>,
    pub range: Vec<(f32, f32)>,
    /// Pre-compiled three-address SSA register IR for high-throughput `i32x16`/`f64x8` SIMD execution.
    pub reg: Option<Arc<PsRegProgram>>,
}

#[inline]
fn safe_clamp_f32(v: f32, a: f32, b: f32) -> f32 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if !lo.is_finite() || !hi.is_finite() {
        return if v.is_finite() { v } else { 0.0 };
    }
    if !v.is_finite() {
        return lo;
    }
    v.clamp(lo, hi)
}

#[inline]
fn safe_clamp_f64(v: f64, a: f64, b: f64) -> f64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if !lo.is_finite() || !hi.is_finite() {
        return if v.is_finite() { v } else { 0.0 };
    }
    if !v.is_finite() {
        return lo;
    }
    v.clamp(lo, hi)
}

impl PsProgram {
    /// Compile a PDF Type 4 PostScript stream `{ ... }` into flat `PsOp` bytecode + register IR.
    pub fn compile(src: &[u8], domain: Vec<(f32, f32)>, range: Vec<(f32, f32)>) -> Result<Self> {
        let tokens = tokenize_ps(src);
        let mut ops = Vec::with_capacity(tokens.len());
        let mut idx = 0usize;
        // Skip outer `{` ... `}` wrapper if present
        if tokens.first().copied() == Some(b"{".as_slice()) {
            idx = 1;
        }
        let end = if tokens.last().copied() == Some(b"}".as_slice()) && idx == 1 {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        compile_ps_block(&tokens[idx..end], &mut ops, 0)?;
        let reg = compile_ps_to_reg(&ops, &domain, &range).map(Arc::new);
        Ok(Self {
            ops,
            domain,
            range,
            reg,
        })
    }

    /// Execute the bytecode VM on scalar inputs with strict step limit (`max_ps_steps`).
    /// Tracks `(f64, is_bool)` so `not`/`and`/`or`/`xor` follow PostScript integer vs boolean semantics
    /// with full IEEE-754 double precision!
    pub fn eval_scalar(&self, inputs: &[f32], max_steps: u32) -> Result<SmallVec<[f32; 4]>> {
        let mut stack: SmallVec<[(f64, bool); 32]> = SmallVec::new();
        for (i, &(lo, hi)) in self.domain.iter().enumerate() {
            let v = safe_clamp_f64(
                inputs.get(i).copied().unwrap_or(0.0) as f64,
                lo as f64,
                hi as f64,
            );
            stack.push((v, false));
        }

        let mut pc: usize = 0;
        let mut steps: u32 = 0;
        while pc < self.ops.len() {
            steps += 1;
            if steps > max_steps {
                return Err(PdfError::LimitExceeded("max_ps_steps"));
            }
            let op = self.ops[pc];
            pc += 1;
            match op {
                PsOp::Push(v) => {
                    if stack.len() >= 256 {
                        return Err(PdfError::LimitExceeded("PS VM stack overflow"));
                    }
                    stack.push((v, false));
                }
                PsOp::PushBool(b) => {
                    if stack.len() >= 256 {
                        return Err(PdfError::LimitExceeded("PS VM stack overflow"));
                    }
                    stack.push((if b { 1.0 } else { 0.0 }, true));
                }
                PsOp::Abs => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.abs();
                        *b = false;
                    }
                }
                PsOp::Neg => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = -*a;
                        *b = false;
                    }
                }
                PsOp::Ceiling => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.ceil();
                        *b = false;
                    }
                }
                PsOp::Floor => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.floor();
                        *b = false;
                    }
                }
                PsOp::Round => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = (*a + 0.5).floor();
                        *b = false;
                    }
                }
                PsOp::Truncate | PsOp::Cvi => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.trunc();
                        *b = false;
                    }
                }
                PsOp::Cvr => {
                    if let Some((_, b)) = stack.last_mut() {
                        *b = false;
                    }
                }
                PsOp::Sqrt => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.max(0.0).sqrt();
                        *b = false;
                    }
                }
                PsOp::Sin => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.to_radians().sin();
                        *b = false;
                    }
                }
                PsOp::Cos => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.to_radians().cos();
                        *b = false;
                    }
                }
                PsOp::Ln => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.max(1e-30).ln();
                        *b = false;
                    }
                }
                PsOp::Log => {
                    if let Some((a, b)) = stack.last_mut() {
                        *a = a.max(1e-30).log10();
                        *b = false;
                    }
                }
                PsOp::Add => bin_op(&mut stack, |a, b| (a + b, false)),
                PsOp::Sub => bin_op(&mut stack, |a, b| (a - b, false)),
                PsOp::Mul => bin_op(&mut stack, |a, b| (a * b, false)),
                PsOp::Div => bin_op(&mut stack, |a, b| {
                    (if b != 0.0 { a / b } else { 0.0 }, false)
                }),
                PsOp::Idiv => bin_op(&mut stack, |a, b| {
                    let bi = b as i32;
                    (
                        if bi != 0 {
                            ((a as i32) / bi) as f64
                        } else {
                            0.0
                        },
                        false,
                    )
                }),
                PsOp::Mod => bin_op(&mut stack, |a, b| {
                    let bi = b as i32;
                    (
                        if bi != 0 {
                            ((a as i32) % bi) as f64
                        } else {
                            0.0
                        },
                        false,
                    )
                }),
                PsOp::Exp => bin_op(&mut stack, |a, b| (a.powf(b), false)),
                PsOp::Atan => bin_op(&mut stack, |num, den| {
                    let deg = num.atan2(den).to_degrees();
                    (if deg < 0.0 { deg + 360.0 } else { deg }, false)
                }),
                PsOp::Eq => bin_op(&mut stack, |a, b| (if a == b { 1.0 } else { 0.0 }, true)),
                PsOp::Ne => bin_op(&mut stack, |a, b| (if a != b { 1.0 } else { 0.0 }, true)),
                PsOp::Gt => bin_op(&mut stack, |a, b| (if a > b { 1.0 } else { 0.0 }, true)),
                PsOp::Ge => bin_op(&mut stack, |a, b| (if a >= b { 1.0 } else { 0.0 }, true)),
                PsOp::Lt => bin_op(&mut stack, |a, b| (if a < b { 1.0 } else { 0.0 }, true)),
                PsOp::Le => bin_op(&mut stack, |a, b| (if a <= b { 1.0 } else { 0.0 }, true)),
                PsOp::And => {
                    if let (Some((b, bb)), Some((a, ba))) = (stack.pop(), stack.pop()) {
                        if ba && bb {
                            stack.push((if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 }, true));
                        } else {
                            stack.push((((a as i32) & (b as i32)) as f64, false));
                        }
                    }
                }
                PsOp::Or => {
                    if let (Some((b, bb)), Some((a, ba))) = (stack.pop(), stack.pop()) {
                        if ba && bb {
                            stack.push((if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 }, true));
                        } else {
                            stack.push((((a as i32) | (b as i32)) as f64, false));
                        }
                    }
                }
                PsOp::Xor => {
                    if let (Some((b, bb)), Some((a, ba))) = (stack.pop(), stack.pop()) {
                        if ba && bb {
                            stack.push((if (a != 0.0) ^ (b != 0.0) { 1.0 } else { 0.0 }, true));
                        } else {
                            stack.push((((a as i32) ^ (b as i32)) as f64, false));
                        }
                    }
                }
                PsOp::Bitshift => bin_op(&mut stack, |a, s| {
                    let ai = a as i32 as u32;
                    let si = s as i32;
                    let res = if si >= 0 {
                        ai.wrapping_shl(si as u32) as i32 as f64
                    } else {
                        ai.wrapping_shr((-si) as u32) as i32 as f64
                    };
                    (res, false)
                }),
                PsOp::Not => {
                    if let Some((a, is_bool)) = stack.last_mut() {
                        if *is_bool {
                            *a = if *a == 0.0 { 1.0 } else { 0.0 };
                        } else {
                            // PostScript Type 4 spec: `not` on integer is bitwise complement `~x`!
                            *a = (!(*a as i32)) as f64;
                        }
                    }
                }
                PsOp::Dup => {
                    if let Some(&v) = stack.last() {
                        stack.push(v);
                    }
                }
                PsOp::Pop => {
                    stack.pop();
                }
                PsOp::Exch => {
                    let n = stack.len();
                    if n >= 2 {
                        stack.swap(n - 1, n - 2);
                    }
                }
                PsOp::Index => {
                    if let Some((kf, _)) = stack.pop() {
                        let k = kf.max(0.0) as usize;
                        if k < stack.len() {
                            let val = stack[stack.len() - 1 - k];
                            stack.push(val);
                        }
                    }
                }
                PsOp::Copy => {
                    if let Some((nf, _)) = stack.pop() {
                        if nf < 0.0 || nf > 256.0 {
                            break;
                        }
                        let n = (nf as usize).min(stack.len());
                        if stack.len().saturating_add(n) > 256 {
                            break;
                        }
                        let start = stack.len() - n;
                        for i in 0..n {
                            let v = stack[start + i];
                            stack.push(v);
                        }
                    }
                }
                PsOp::Roll => {
                    if let (Some((jf, _)), Some((nf, _))) = (stack.pop(), stack.pop()) {
                        let n = (nf.max(0.0) as usize).min(stack.len());
                        let j = jf as i32;
                        if n > 0 {
                            let shift = j.rem_euclid(n as i32) as usize;
                            let start = stack.len() - n;
                            stack[start..].rotate_right(shift);
                        }
                    }
                }
                PsOp::JumpIfFalse(target) => {
                    let (cond, _) = stack.pop().unwrap_or((0.0, true));
                    if cond == 0.0 {
                        pc = target as usize;
                    }
                }
                PsOp::Jump(target) => {
                    pc = target as usize;
                }
            }
        }

        let mut out = SmallVec::new();
        let n_out = self.range.len();
        let start = stack.len().saturating_sub(n_out);
        for (i, &(lo, hi)) in self.range.iter().enumerate() {
            let v = stack.get(start + i).map_or(0.0, |&(x, _)| x);
            out.push(if v.is_finite() {
                safe_clamp_f32(v as f32, lo, hi)
            } else {
                lo.min(hi)
            });
        }
        Ok(out)
    }
}

#[inline(always)]
fn bin_op(stack: &mut SmallVec<[(f64, bool); 32]>, f: impl FnOnce(f64, f64) -> (f64, bool)) {
    if let (Some((b, _)), Some((a, _))) = (stack.pop(), stack.pop()) {
        stack.push(f(a, b));
    }
}

fn tokenize_ps(src: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::with_capacity(src.len() / 4);
    let mut i = 0usize;
    while i < src.len() {
        let b = src[i];
        if matches!(b, 0x00 | b'\t' | b'\n' | 0x0C | b'\r' | b' ') {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < src.len() && src[i] != b'\n' && src[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'{' || b == b'}' {
            out.push(&src[i..i + 1]);
            i += 1;
            continue;
        }
        let start = i;
        while i < src.len() && !is_pdf_sep(src[i]) {
            i += 1;
        }
        if i > start {
            out.push(&src[start..i]);
        } else {
            i += 1;
        }
    }
    out
}

fn find_matching_brace(tokens: &[&[u8]], start: usize) -> Option<usize> {
    let mut depth = 0u32;
    for (idx, &tok) in tokens.iter().enumerate().skip(start) {
        if tok == b"{" {
            depth += 1;
        } else if tok == b"}" {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn compile_ps_block(tokens: &[&[u8]], out: &mut Vec<PsOp>, depth: u32) -> Result<()> {
    if depth > 32 {
        return Err(PdfError::RecursionLimit("PS Type 4 block nesting"));
    }
    let mut i = 0usize;
    let mut pending_blocks: SmallVec<[(usize, usize); 4]> = SmallVec::new();

    while i < tokens.len() {
        let tok = tokens[i];
        if tok == b"{" {
            let Some(end) = find_matching_brace(tokens, i) else {
                return Err(PdfError::Syntax {
                    offset: i,
                    msg: "unmatched '{' in Type 4 function",
                });
            };
            pending_blocks.push((i + 1, end));
            i = end + 1;
            continue;
        }
        if tok == b"if" {
            if let Some((b_start, b_end)) = pending_blocks.pop() {
                let jmp_idx = out.len();
                out.push(PsOp::JumpIfFalse(0));
                compile_ps_block(&tokens[b_start..b_end], out, depth + 1)?;
                let target = out.len() as u32;
                out[jmp_idx] = PsOp::JumpIfFalse(target);
            }
            i += 1;
            continue;
        }
        if tok == b"ifelse" {
            if let (Some((f_start, f_end)), Some((t_start, t_end))) =
                (pending_blocks.pop(), pending_blocks.pop())
            {
                let jmp_false_idx = out.len();
                out.push(PsOp::JumpIfFalse(0));
                compile_ps_block(&tokens[t_start..t_end], out, depth + 1)?;
                let jmp_end_idx = out.len();
                out.push(PsOp::Jump(0));
                let false_target = out.len() as u32;
                out[jmp_false_idx] = PsOp::JumpIfFalse(false_target);
                compile_ps_block(&tokens[f_start..f_end], out, depth + 1)?;
                let end_target = out.len() as u32;
                out[jmp_end_idx] = PsOp::Jump(end_target);
            }
            i += 1;
            continue;
        }

        let op = match tok {
            b"true" => PsOp::PushBool(true),
            b"false" => PsOp::PushBool(false),
            b"abs" => PsOp::Abs,
            b"add" => PsOp::Add,
            b"atan" => PsOp::Atan,
            b"ceiling" => PsOp::Ceiling,
            b"cos" => PsOp::Cos,
            b"cvi" => PsOp::Cvi,
            b"cvr" => PsOp::Cvr,
            b"div" => PsOp::Div,
            b"exp" => PsOp::Exp,
            b"floor" => PsOp::Floor,
            b"idiv" => PsOp::Idiv,
            b"ln" => PsOp::Ln,
            b"log" => PsOp::Log,
            b"mod" => PsOp::Mod,
            b"mul" => PsOp::Mul,
            b"neg" => PsOp::Neg,
            b"round" => PsOp::Round,
            b"sin" => PsOp::Sin,
            b"sqrt" => PsOp::Sqrt,
            b"sub" => PsOp::Sub,
            b"truncate" => PsOp::Truncate,
            b"and" => PsOp::And,
            b"bitshift" => PsOp::Bitshift,
            b"eq" => PsOp::Eq,
            b"ge" => PsOp::Ge,
            b"gt" => PsOp::Gt,
            b"le" => PsOp::Le,
            b"lt" => PsOp::Lt,
            b"ne" => PsOp::Ne,
            b"not" => PsOp::Not,
            b"or" => PsOp::Or,
            b"xor" => PsOp::Xor,
            b"copy" => PsOp::Copy,
            b"dup" => PsOp::Dup,
            b"exch" => PsOp::Exch,
            b"index" => PsOp::Index,
            b"pop" => PsOp::Pop,
            b"roll" => PsOp::Roll,
            other => {
                if let Some(v) = parse_f64_fast(other) {
                    PsOp::Push(v)
                } else {
                    i += 1;
                    continue;
                }
            }
        };
        out.push(op);
        i += 1;
    }
    Ok(())
}

/// Complete PDF Function representation (Types 0, 2, 3, and 4).
#[derive(Debug, Clone, PartialEq)]
pub enum PdfFunction {
    /// Type 0: N-dimensional Sampled table.
    Sampled {
        domain: Vec<(f32, f32)>,
        range: Vec<(f32, f32)>,
        size: Vec<u32>,
        encode: Vec<(f32, f32)>,
        decode: Vec<(f32, f32)>,
        bits_per_sample: u8,
        samples: Vec<f32>,
    },
    /// Type 2: Exponential interpolation `C0 + x^N * (C1 - C0)`.
    Exponential {
        domain: (f32, f32),
        range: Vec<(f32, f32)>,
        c0: Vec<f32>,
        c1: Vec<f32>,
        n: f32,
    },
    /// Type 3: Stitching function combining sub-functions.
    Stitching {
        domain: (f32, f32),
        range: Vec<(f32, f32)>,
        functions: Vec<PdfFunction>,
        bounds: Vec<f32>,
        encode: Vec<(f32, f32)>,
    },
    /// Type 4: PostScript Calculator bytecode VM.
    PostScript(PsProgram),
}

impl PdfFunction {
    pub fn in_channels(&self) -> usize {
        match self {
            Self::Sampled { domain, .. } => domain.len().max(1),
            Self::Exponential { .. } | Self::Stitching { .. } => 1,
            Self::PostScript(p) => p.domain.len().max(1),
        }
    }

    pub fn out_channels(&self) -> usize {
        match self {
            Self::Sampled { range, .. } => range.len(),
            Self::Exponential { c0, .. } => c0.len(),
            Self::Stitching {
                functions, range, ..
            } => {
                if !range.is_empty() {
                    range.len()
                } else {
                    functions.first().map_or(1, Self::out_channels)
                }
            }
            Self::PostScript(p) => p.range.len(),
        }
    }

    pub fn eval(&self, inputs: &[f32], max_ps_steps: u32) -> SmallVec<[f32; 4]> {
        match self {
            Self::Exponential {
                domain,
                range,
                c0,
                c1,
                n,
            } => {
                let x = safe_clamp_f32(inputs.first().copied().unwrap_or(0.0), domain.0, domain.1);
                let xn = if *n == 1.0 {
                    x
                } else if *n == 0.0 {
                    1.0
                } else {
                    x.max(0.0).powf(*n)
                };
                let mut out = SmallVec::new();
                for (i, &a) in c0.iter().enumerate() {
                    let b = c1.get(i).copied().unwrap_or(1.0);
                    let mut v = a + xn * (b - a);
                    if let Some(&(lo, hi)) = range.get(i) {
                        v = safe_clamp_f32(v, lo, hi);
                    }
                    out.push(v);
                }
                out
            }
            Self::Stitching {
                domain,
                range,
                functions,
                bounds,
                encode,
            } => {
                if functions.is_empty() {
                    return SmallVec::new();
                }
                let x = safe_clamp_f32(inputs.first().copied().unwrap_or(0.0), domain.0, domain.1);
                let mut seg = 0usize;
                while seg < bounds.len() && seg + 1 < functions.len() && x >= bounds[seg] {
                    seg += 1;
                }
                let d0 = if seg == 0 { domain.0 } else { bounds[seg - 1] };
                let d1 = if seg < bounds.len() {
                    bounds[seg]
                } else {
                    domain.1
                };
                let (e0, e1) = encode.get(seg).copied().unwrap_or((0.0, 1.0));
                let t = if (d1 - d0).abs() > 1e-12 {
                    e0 + ((x - d0) / (d1 - d0)) * (e1 - e0)
                } else {
                    e0
                };
                let mut out = functions[seg].eval(&[t], max_ps_steps);
                for (i, &(lo, hi)) in range.iter().enumerate() {
                    if let Some(v) = out.get_mut(i) {
                        *v = safe_clamp_f32(*v, lo, hi);
                    }
                }
                out
            }
            Self::Sampled {
                domain,
                range,
                size,
                encode,
                decode,
                samples,
                ..
            } => eval_sampled(domain, range, size, encode, decode, samples, inputs),
            Self::PostScript(prog) => prog.eval_scalar(inputs, max_ps_steps).unwrap_or_default(),
        }
    }
}

/// Unpack raw big-endian bit-packed samples (`BitsPerSample` in `{1,2,4,8,12,16,24,32}`) into normalized `[0.0, 1.0]` floats.
pub fn unpack_sampled_table(raw: &[u8], bps: u8, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let max_val = ((1u64 << bps.min(32)) - 1) as f64;
    if max_val <= 0.0 {
        return out;
    }
    let mut bit_buf: u64 = 0;
    let mut bits_in: u32 = 0;
    let mut pos = 0usize;
    let bps32 = bps as u32;
    let mask = if bps32 >= 32 {
        u32::MAX as u64
    } else {
        (1u64 << bps32) - 1
    };

    for _ in 0..count {
        while bits_in < bps32 && pos < raw.len() {
            bit_buf = (bit_buf << 8) | (raw[pos] as u64);
            pos += 1;
            bits_in += 8;
        }
        if bits_in < bps32 {
            out.push(0.0);
        } else {
            bits_in -= bps32;
            let s = (bit_buf >> bits_in) & mask;
            out.push((s as f64 / max_val) as f32);
        }
    }
    out
}

fn eval_sampled(
    domain: &[(f32, f32)],
    range: &[(f32, f32)],
    size: &[u32],
    encode: &[(f32, f32)],
    decode: &[(f32, f32)],
    samples: &[f32],
    inputs: &[f32],
) -> SmallVec<[f32; 4]> {
    let m = domain.len().min(size.len());
    let n = range.len();
    let mut out = SmallVec::from_elem(0.0f32, n);
    if m == 0 || n == 0 || samples.is_empty() {
        return out;
    }

    // Compute per-dimension floor/ceil indices and interpolation fractions.
    let mut idx0: SmallVec<[usize; 4]> = SmallVec::new();
    let mut idx1: SmallVec<[usize; 4]> = SmallVec::new();
    let mut frac: SmallVec<[f32; 4]> = SmallVec::new();
    let mut strides: SmallVec<[usize; 4]> = SmallVec::new();
    let mut stride = n;

    for i in 0..m {
        let (d0, d1) = domain[i];
        let (e0, e1) = encode
            .get(i)
            .copied()
            .unwrap_or((0.0, (size[i].saturating_sub(1)) as f32));
        let x = safe_clamp_f32(inputs.get(i).copied().unwrap_or(d0), d0, d1);
        let ei = if (d1 - d0).abs() > 1e-12 {
            e0 + ((x - d0) / (d1 - d0)) * (e1 - e0)
        } else {
            e0
        };
        let max_i = size[i].saturating_sub(1) as f32;
        let clamped = safe_clamp_f32(ei, 0.0, max_i);
        let f0 = clamped.floor() as usize;
        let f1 = clamped.ceil() as usize;
        idx0.push(f0);
        idx1.push(f1);
        frac.push(clamped - f0 as f32);
        strides.push(stride);
        stride = stride.saturating_mul(size[i].max(1) as usize);
    }

    // Multilinear interpolation over all active dimensions (supporting up to 32 dimensions,
    // matching ISO 32000-1 Annex C's 32-colorant DeviceN maximum).
    // Dimensions where `idx0[d] == idx1[d]` contribute a fixed base offset without branching corners!
    let mut base_offset = 0usize;
    let mut active_dims: SmallVec<[usize; 32]> = SmallVec::new();
    for d in 0..m {
        if idx0[d] == idx1[d] || frac[d] == 0.0 {
            base_offset += idx0[d] * strides[d];
        } else if frac[d] == 1.0 {
            base_offset += idx1[d] * strides[d];
        } else if active_dims.len() < 32 {
            active_dims.push(d);
        } else {
            // Beyond 32 simultaneous non-integer dimensions: nearest-neighbor for extra dims
            let idx = if frac[d] >= 0.5 { idx1[d] } else { idx0[d] };
            base_offset += idx * strides[d];
        }
    }

    if active_dims.len() <= 8 {
        let corners = 1usize << active_dims.len();
        for corner in 0..corners {
            let mut weight = 1.0f32;
            let mut offset = base_offset;
            for (bit, &d) in active_dims.iter().enumerate() {
                if ((corner >> bit) & 1) == 0 {
                    weight *= 1.0 - frac[d];
                    offset += idx0[d] * strides[d];
                } else {
                    weight *= frac[d];
                    offset += idx1[d] * strides[d];
                }
            }
            if weight == 0.0 {
                continue;
            }
            for c in 0..n {
                if let Some(&sv) = samples.get(offset + c) {
                    out[c] += weight * sv;
                }
            }
        }
    } else {
        // High-dimensional (9..=16 simultaneous fractional channels): Kuhn simplex (barycentric)
        // interpolation uses `k + 1` vertices instead of `2^k` corners (`O(k log k)`), remaining
        // continuous across every simplex face and exact at all vertices and for linear functions.
        active_dims.sort_unstable_by(|&a, &b| frac[b].total_cmp(&frac[a]));
        let mut offset = base_offset;
        for &d in &active_dims {
            offset += idx0[d] * strides[d];
        }
        let mut prev_f = 1.0f32;
        for &d in &active_dims {
            let f = frac[d];
            let w = prev_f - f;
            if w > 0.0 {
                for c in 0..n {
                    if let Some(&sv) = samples.get(offset + c) {
                        out[c] += w * sv;
                    }
                }
            }
            offset = offset - idx0[d] * strides[d] + idx1[d] * strides[d];
            prev_f = f;
        }
        if prev_f > 0.0 {
            for c in 0..n {
                if let Some(&sv) = samples.get(offset + c) {
                    out[c] += prev_f * sv;
                }
            }
        }
    }

    for c in 0..n {
        let (dec0, dec1) = decode.get(c).copied().unwrap_or(range[c]);
        let v = dec0 + out[c] * (dec1 - dec0);
        out[c] = safe_clamp_f32(v, range[c].0, range[c].1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ps_type4_calculator_works() {
        // Compute (x > 0.5) ? (1 - x) : (x * 2)
        let prog = PsProgram::compile(
            b"{ dup 0.5 gt { 1 exch sub } { 2 mul } ifelse }",
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
        )
        .unwrap();
        let a = prog.eval_scalar(&[0.25], 1000).unwrap();
        let b = prog.eval_scalar(&[0.75], 1000).unwrap();
        assert!((a[0] - 0.5).abs() < 1e-5);
        assert!((b[0] - 0.25).abs() < 1e-5);
    }
}
