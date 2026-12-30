//! Compiled Three-Address SSA Register IR & Optimizer for PDF Type 4 PostScript Calculator Functions.
//!
//! Lowers stack-based `PsOp` bytecode into a compact register IR (`PsRegProgram`) with:
//! 1. **Compile-time symbolic stack elimination** (`dup`, `exch`, `pop`, `copy`, `index`, `roll` vanish completely).
//! 2. **Static `I32` vs `F64` type propagation** (integer chains stay in `i32x16` SIMD lanes).
//! 3. **Algebraic normalization & constant-modulus reciprocal lowering** (`4 ge not -> 4 lt`, `neg(a-b) -> b-a`,
//!    `abs(neg(x)) -> abs(x)`, `x - (-c) -> x + c`, fast constant `mod`).
//! 4. **Peephole algebraic fusion** (collapses `a * k1 + k2` and `a * a + k2` into 1 SIMD op).
//! 5. **General canonical loop re-rolling** (folds `K >= 4` identical consecutive register blocks into
//!    `RepeatBlock` with provably exact all-lanes-inactive early exit).

use smallvec::SmallVec;

use crate::function::PsOp;

/// Maximum register slots in compiled `PsRegProgram` (fits cleanly in L1 cache even at 16-wide SIMD).
pub const MAX_PS_REGS: usize = 32;
/// Maximum boolean mask registers in compiled `PsRegProgram`.
pub const MAX_PS_MASKS: usize = 8;

/// Comparison predicate for float/int comparisons.
#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CmpKind {
    Lt = 0,
    Le = 1,
    Gt = 2,
    Ge = 3,
    Eq = 4,
    Ne = 5,
}

impl CmpKind {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
        }
    }

    #[inline]
    pub const fn swap_operands(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
        }
    }
}

/// Register commitment emitted at the end of a masked `IfBlock` / `IfElseBlock`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RegCommit {
    F64 {
        dst: u8,
        src: u8,
    },
    I32 {
        dst: u8,
        src: u8,
    },
    /// Used by `IfElseBlock`: `dst = select(cond, src_true, src_false)`.
    F64Else {
        dst: u8,
        src_true: u8,
        src_false: u8,
    },
    I32Else {
        dst: u8,
        src_true: u8,
        src_false: u8,
    },
}

/// Compact three-address register instruction for SIMD Type 4 PostScript execution.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum RegOp {
    // ---- Loads / Moves / Conversions ----
    LoadF64 {
        dst: u8,
        val: f64,
    },
    LoadI32 {
        dst: u8,
        val: i32,
    },
    MovF64 {
        dst: u8,
        src: u8,
    },
    MovI32 {
        dst: u8,
        src: u8,
    },
    F64ToI32 {
        dst: u8,
        src: u8,
    },
    I32ToF64 {
        dst: u8,
        src: u8,
    },

    // ---- F64 Arithmetic ----
    AddF {
        dst: u8,
        a: u8,
        b: u8,
    },
    SubF {
        dst: u8,
        a: u8,
        b: u8,
    },
    MulF {
        dst: u8,
        a: u8,
        b: u8,
    },
    DivF {
        dst: u8,
        a: u8,
        b: u8,
    },
    AddImmF {
        dst: u8,
        a: u8,
        imm: f64,
    },
    RSubImmF {
        dst: u8,
        a: u8,
        imm: f64,
    }, // imm - a
    MulImmF {
        dst: u8,
        a: u8,
        imm: f64,
    },
    DivImmF {
        dst: u8,
        a: u8,
        imm: f64,
    }, // a / imm (or a * inv)
    RDivImmF {
        dst: u8,
        a: u8,
        imm: f64,
    }, // imm / a
    AbsF {
        dst: u8,
        a: u8,
    },
    NegF {
        dst: u8,
        a: u8,
    },
    SqrtF {
        dst: u8,
        a: u8,
    },
    SinF {
        dst: u8,
        a: u8,
    },
    CosF {
        dst: u8,
        a: u8,
    },
    AtanF {
        dst: u8,
        num: u8,
        den: u8,
    },
    ExpF {
        dst: u8,
        base: u8,
        exp: u8,
    },
    LnF {
        dst: u8,
        a: u8,
    },
    LogF {
        dst: u8,
        a: u8,
    },
    FloorF {
        dst: u8,
        a: u8,
    },
    CeilF {
        dst: u8,
        a: u8,
    },
    RoundF {
        dst: u8,
        a: u8,
    },
    TruncF {
        dst: u8,
        a: u8,
    },

    // ---- F64 Comparisons -> Mask Reg ----
    CmpF {
        dst_mask: u8,
        kind: CmpKind,
        a: u8,
        b: u8,
    },
    CmpImmF {
        dst_mask: u8,
        kind: CmpKind,
        a: u8,
        imm: f64,
    },
    CmpI {
        dst_mask: u8,
        kind: CmpKind,
        a: u8,
        b: u8,
    },
    CmpImmI {
        dst_mask: u8,
        kind: CmpKind,
        a: u8,
        imm: i32,
    },
    MaskAnd {
        dst: u8,
        a: u8,
        b: u8,
    },
    MaskOr {
        dst: u8,
        a: u8,
        b: u8,
    },
    MaskXor {
        dst: u8,
        a: u8,
        b: u8,
    },
    MaskNot {
        dst: u8,
        a: u8,
    },
    LoadMask {
        dst: u8,
        val: bool,
    },

    // ---- I32 Arithmetic & Bitwise ----
    AddI {
        dst: u8,
        a: u8,
        b: u8,
    },
    SubI {
        dst: u8,
        a: u8,
        b: u8,
    },
    MulI {
        dst: u8,
        a: u8,
        b: u8,
    },
    IdivI {
        dst: u8,
        a: u8,
        b: u8,
    },
    ModI {
        dst: u8,
        a: u8,
        b: u8,
    },
    AddImmI {
        dst: u8,
        a: u8,
        imm: i32,
    },
    RSubImmI {
        dst: u8,
        a: u8,
        imm: i32,
    },
    MulImmI {
        dst: u8,
        a: u8,
        imm: i32,
    },
    IdivConstI {
        dst: u8,
        a: u8,
        d: i32,
    },
    ModConstI {
        dst: u8,
        a: u8,
        m: i32,
        inv_m: f32,
    },
    AndI {
        dst: u8,
        a: u8,
        b: u8,
    },
    OrI {
        dst: u8,
        a: u8,
        b: u8,
    },
    XorI {
        dst: u8,
        a: u8,
        b: u8,
    },
    NotI {
        dst: u8,
        a: u8,
    },
    BitshiftI {
        dst: u8,
        a: u8,
        shift: u8,
    },
    AndImmI {
        dst: u8,
        a: u8,
        imm: i32,
    },
    OrImmI {
        dst: u8,
        a: u8,
        imm: i32,
    },
    XorImmI {
        dst: u8,
        a: u8,
        imm: i32,
    },
    BitshiftImmI {
        dst: u8,
        a: u8,
        shift: i32,
    },
    AbsI {
        dst: u8,
        a: u8,
    },
    NegI {
        dst: u8,
        a: u8,
    },

    // ---- General Peephole-Fused Integer Multiply-Add Instructions ----
    /// `dst = a * k1 + k2`
    MulAddImmI {
        dst: u8,
        a: u8,
        k1: i32,
        k2: i32,
    },
    /// `dst = a * a + k2`
    SqAddImmI {
        dst: u8,
        a: u8,
        k2: i32,
    },

    // ---- Structured Masked Control Flow & Canonical Re-Rolled Loops ----
    IfBlock {
        cond_mask: u8,
        body_start: u32,
        body_len: u32,
        commit_start: u32,
        commit_len: u32,
    },
    IfElseBlock {
        cond_mask: u8,
        then_start: u32,
        then_len: u32,
        else_start: u32,
        else_len: u32,
        commit_start: u32,
        commit_len: u32,
    },
    RepeatBlock {
        count: u32,
        body_start: u32,
        body_len: u32,
        /// True when every live state update inside the repeated body occurs strictly inside
        /// `IfBlock` commits, so if zero lanes take any branch on an iteration, no state changed
        /// and all remaining iterations are provably identical no-ops -> exact early break!
        early_exit_on_noop: bool,
    },
}

/// Output register binding for one channel of a compiled `PsRegProgram`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum RegOut {
    F64(u8),
    I32(u8),
    Const(f64),
}

/// Compiled register-allocated Type 4 PostScript program.
#[derive(Debug, Clone, PartialEq)]
pub struct PsRegProgram {
    pub domain: Vec<(f64, f64)>,
    pub range: Vec<(f64, f64)>,
    /// Top-level instructions to execute in sequence.
    pub main_ops: Vec<RegOp>,
    /// Nested sub-block instruction pool referenced by `IfBlock`, `IfElseBlock`, `RepeatBlock`.
    pub sub_ops: Vec<RegOp>,
    /// Commit pool referenced by `IfBlock` and `IfElseBlock`.
    pub commits: Vec<RegCommit>,
    /// Output channel register bindings (length == `range.len()`).
    pub outputs: SmallVec<[RegOut; 4]>,
    /// True if the hot straight-line core executes purely on `i32` registers (enables 16-wide `i32x16`!).
    pub pure_int_core: Option<PureIntCore>,
}

/// Slice bounds inside `main_ops` for a pure-integer straight-line core (e.g., float/int
/// prologue -> `i32x16` integer core -> float/int epilogue).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PureIntCore {
    pub core_start: usize,
    pub core_end: usize,
}

#[derive(Debug, Copy, Clone, PartialEq)]
enum SymVal {
    ConstNum(f64),
    ConstBool(bool),
    RegF64(u8),
    RegI32(u8),
    Mask(u8),
}

impl SymVal {
    #[inline]
    fn as_const_i32(self) -> Option<i32> {
        match self {
            Self::ConstNum(v) if v.is_finite() => Some(v as i32),
            _ => None,
        }
    }

    #[inline]
    fn is_int(self) -> bool {
        matches!(self, Self::RegI32(_))
    }
}

/// Compiler state for lowering `PsOp` bytecode into `PsRegProgram`.
struct Compiler<'a> {
    ps_ops: &'a [PsOp],
    sub_ops: Vec<RegOp>,
    commits: Vec<RegCommit>,
    used_f: u32,
    used_i: u32,
    used_m: u8,
}

impl<'a> Compiler<'a> {
    fn new(ps_ops: &'a [PsOp], n_inputs: usize) -> Self {
        Self {
            ps_ops,
            sub_ops: Vec::new(),
            commits: Vec::new(),
            used_f: if n_inputs >= 32 {
                u32::MAX
            } else {
                (1u32 << n_inputs) - 1
            },
            used_i: 0,
            used_m: 0,
        }
    }

    fn alloc_f(&mut self) -> Option<u8> {
        let free = !self.used_f;
        if free == 0 {
            return None;
        }
        let r = free.trailing_zeros() as u8;
        if (r as usize) >= MAX_PS_REGS {
            return None;
        }
        self.used_f |= 1u32 << r;
        Some(r)
    }

    fn alloc_i(&mut self) -> Option<u8> {
        let free = !self.used_i;
        if free == 0 {
            return None;
        }
        let r = free.trailing_zeros() as u8;
        if (r as usize) >= MAX_PS_REGS {
            return None;
        }
        self.used_i |= 1u32 << r;
        Some(r)
    }

    fn alloc_m(&mut self) -> Option<u8> {
        let free = !self.used_m;
        if free == 0 {
            return None;
        }
        let r = free.trailing_zeros() as u8;
        if (r as usize) >= MAX_PS_MASKS {
            return None;
        }
        self.used_m |= 1u8 << r;
        Some(r)
    }

    /// Reclaim all registers not currently live on `stack` (and above the protected floors)
    /// into free low bit slots. Guarantees bounded register usage over arbitrarily long
    /// straight-line programs (100k+ rounds) while keeping `IfBlock` loop temporaries canonical!
    fn reclaim_temps(&mut self, stack: &[SymVal], f_floor: u8, i_floor: u8, m_floor: u8) {
        let mut used_f: u32 = if f_floor >= 32 {
            u32::MAX
        } else {
            (1u32 << f_floor) - 1
        };
        let mut used_i: u32 = if i_floor >= 32 {
            u32::MAX
        } else {
            (1u32 << i_floor) - 1
        };
        let mut used_m: u8 = if m_floor >= 8 {
            u8::MAX
        } else {
            (1u8 << m_floor) - 1
        };
        for &v in stack {
            match v {
                SymVal::RegF64(r) => used_f |= 1u32 << r,
                SymVal::RegI32(r) => used_i |= 1u32 << r,
                SymVal::Mask(r) => used_m |= 1u8 << r,
                _ => {}
            }
        }
        self.used_f = used_f;
        self.used_i = used_i;
        self.used_m = used_m;
    }

    /// Ensure `v` is materialized in an `F64` register.
    fn materialize_f64(&mut self, v: SymVal, out: &mut Vec<RegOp>) -> Option<u8> {
        match v {
            SymVal::RegF64(r) => Some(r),
            SymVal::RegI32(r) => {
                let d = self.alloc_f()?;
                out.push(RegOp::I32ToF64 { dst: d, src: r });
                Some(d)
            }
            SymVal::ConstNum(c) => {
                let d = self.alloc_f()?;
                out.push(RegOp::LoadF64 { dst: d, val: c });
                Some(d)
            }
            SymVal::ConstBool(b) => {
                let d = self.alloc_f()?;
                out.push(RegOp::LoadF64 {
                    dst: d,
                    val: if b { 1.0 } else { 0.0 },
                });
                Some(d)
            }
            SymVal::Mask(_) => None,
        }
    }

    /// Ensure `v` is materialized in an `I32` register.
    fn materialize_i32(&mut self, v: SymVal, out: &mut Vec<RegOp>) -> Option<u8> {
        match v {
            SymVal::RegI32(r) => Some(r),
            SymVal::RegF64(r) => {
                let d = self.alloc_i()?;
                out.push(RegOp::F64ToI32 { dst: d, src: r });
                Some(d)
            }
            SymVal::ConstNum(c) => {
                let d = self.alloc_i()?;
                out.push(RegOp::LoadI32 {
                    dst: d,
                    val: c as i32,
                });
                Some(d)
            }
            SymVal::ConstBool(b) => {
                let d = self.alloc_i()?;
                out.push(RegOp::LoadI32 {
                    dst: d,
                    val: if b { 1 } else { 0 },
                });
                Some(d)
            }
            SymVal::Mask(_) => None,
        }
    }

    /// Ensure `v` is a mask register.
    fn materialize_mask(&mut self, v: SymVal, out: &mut Vec<RegOp>) -> Option<u8> {
        match v {
            SymVal::Mask(m) => Some(m),
            SymVal::ConstBool(b) => {
                let m = self.alloc_m()?;
                out.push(RegOp::LoadMask { dst: m, val: b });
                Some(m)
            }
            SymVal::ConstNum(c) => {
                let m = self.alloc_m()?;
                out.push(RegOp::LoadMask {
                    dst: m,
                    val: c != 0.0,
                });
                Some(m)
            }
            SymVal::RegF64(r) => {
                let m = self.alloc_m()?;
                out.push(RegOp::CmpImmF {
                    dst_mask: m,
                    kind: CmpKind::Ne,
                    a: r,
                    imm: 0.0,
                });
                Some(m)
            }
            SymVal::RegI32(r) => {
                let m = self.alloc_m()?;
                out.push(RegOp::CmpImmI {
                    dst_mask: m,
                    kind: CmpKind::Ne,
                    a: r,
                    imm: 0,
                });
                Some(m)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_range(
        &mut self,
        start: usize,
        end: usize,
        stack: &mut Vec<SymVal>,
        out: &mut Vec<RegOp>,
        f_floor: u8,
        i_floor: u8,
        m_floor: u8,
        depth: u32,
    ) -> Option<()> {
        if depth > 16 {
            return None;
        }
        let mut pc = start;
        while pc < end {
            // Reclaim dead temps cleanly between straight-line ops when stack is small
            self.reclaim_temps(stack, f_floor, i_floor, m_floor);
            let op = self.ps_ops[pc];
            pc += 1;

            const MAX_PS_STACK: usize = 256;
            match op {
                PsOp::Push(v) => {
                    if stack.len() >= MAX_PS_STACK {
                        return None;
                    }
                    stack.push(SymVal::ConstNum(v));
                }
                PsOp::PushBool(b) => {
                    if stack.len() >= MAX_PS_STACK {
                        return None;
                    }
                    stack.push(SymVal::ConstBool(b));
                }
                PsOp::Dup => {
                    if stack.len() >= MAX_PS_STACK {
                        return None;
                    }
                    let top = *stack.last()?;
                    stack.push(top);
                }
                PsOp::Pop => {
                    stack.pop()?;
                }
                PsOp::Exch => {
                    let n = stack.len();
                    if n < 2 {
                        return None;
                    }
                    stack.swap(n - 1, n - 2);
                }
                PsOp::Copy => {
                    let n = stack.pop()?.as_const_i32()?;
                    if n < 0
                        || (n as usize) > stack.len()
                        || stack.len().saturating_add(n as usize) > MAX_PS_STACK
                    {
                        return None;
                    }
                    let n = n as usize;
                    let base = stack.len() - n;
                    for i in 0..n {
                        let v = stack[base + i];
                        stack.push(v);
                    }
                }
                PsOp::Index => {
                    if stack.len() >= MAX_PS_STACK {
                        return None;
                    }
                    let k = stack.pop()?.as_const_i32()?;
                    if k < 0 || (k as usize) >= stack.len() {
                        return None;
                    }
                    let v = stack[stack.len() - 1 - k as usize];
                    stack.push(v);
                }
                PsOp::Roll => {
                    let j = stack.pop()?.as_const_i32()?;
                    let n = stack.pop()?.as_const_i32()?;
                    if n < 0 || (n as usize) > stack.len() {
                        return None;
                    }
                    let n = n as usize;
                    if n > 0 {
                        let shift = j.rem_euclid(n as i32) as usize;
                        let base = stack.len() - n;
                        stack[base..].rotate_right(shift);
                    }
                }
                PsOp::Cvi => {
                    let v = stack.pop()?;
                    match v {
                        SymVal::ConstNum(c) => stack.push(SymVal::ConstNum(c.trunc())),
                        SymVal::RegI32(r) => stack.push(SymVal::RegI32(r)),
                        SymVal::RegF64(r) => {
                            let d = self.alloc_i()?;
                            out.push(RegOp::F64ToI32 { dst: d, src: r });
                            stack.push(SymVal::RegI32(d));
                        }
                        _ => return None,
                    }
                }
                PsOp::Cvr => {
                    let v = stack.pop()?;
                    match v {
                        SymVal::ConstNum(c) => stack.push(SymVal::ConstNum(c)),
                        SymVal::RegF64(r) => stack.push(SymVal::RegF64(r)),
                        SymVal::RegI32(r) => {
                            let d = self.alloc_f()?;
                            out.push(RegOp::I32ToF64 { dst: d, src: r });
                            stack.push(SymVal::RegF64(d));
                        }
                        _ => return None,
                    }
                }
                PsOp::Abs => {
                    let v = stack.pop()?;
                    match v {
                        SymVal::ConstNum(c) => stack.push(SymVal::ConstNum(c.abs())),
                        SymVal::RegI32(r) => {
                            let d = self.alloc_i()?;
                            out.push(RegOp::AbsI { dst: d, a: r });
                            stack.push(SymVal::RegI32(d));
                        }
                        SymVal::RegF64(r) => {
                            // Algebraic simplification: `abs(neg(x)) == abs(x)` and `abs(b - a) == abs(a - b)`!
                            let src = if let Some(RegOp::NegF { dst, a }) = out.last().copied()
                                && dst == r
                            {
                                out.pop();
                                a
                            } else {
                                r
                            };
                            if let Some(RegOp::SubF { dst, a, b }) = out.last_mut()
                                && *dst == src
                                && *a > *b
                            {
                                core::mem::swap(a, b);
                            }
                            let d = self.alloc_f()?;
                            out.push(RegOp::AbsF { dst: d, a: src });
                            stack.push(SymVal::RegF64(d));
                        }
                        _ => return None,
                    }
                }
                PsOp::Neg => {
                    let v = stack.pop()?;
                    match v {
                        SymVal::ConstNum(c) => stack.push(SymVal::ConstNum(-c)),
                        SymVal::RegI32(r) => {
                            let d = self.alloc_i()?;
                            out.push(RegOp::NegI { dst: d, a: r });
                            stack.push(SymVal::RegI32(d));
                        }
                        SymVal::RegF64(r) => {
                            // Algebraic simplification: `neg(sub(a, b)) -> sub(b, a)`!
                            if let Some(RegOp::SubF { dst, a, b }) = out.last_mut()
                                && *dst == r
                            {
                                core::mem::swap(a, b);
                                stack.push(SymVal::RegF64(r));
                            } else {
                                let d = self.alloc_f()?;
                                out.push(RegOp::NegF { dst: d, a: r });
                                stack.push(SymVal::RegF64(d));
                            }
                        }
                        _ => return None,
                    }
                }
                PsOp::Sqrt
                | PsOp::Sin
                | PsOp::Cos
                | PsOp::Ln
                | PsOp::Log
                | PsOp::Floor
                | PsOp::Ceiling
                | PsOp::Round
                | PsOp::Truncate => {
                    let v = stack.pop()?;
                    if let SymVal::ConstNum(c) = v {
                        let res = match op {
                            PsOp::Sqrt => c.max(0.0).sqrt(),
                            PsOp::Sin => c.to_radians().sin(),
                            PsOp::Cos => c.to_radians().cos(),
                            PsOp::Ln => c.max(1e-30).ln(),
                            PsOp::Log => c.max(1e-30).log10(),
                            PsOp::Floor => c.floor(),
                            PsOp::Ceiling => c.ceil(),
                            PsOp::Round => (c + 0.5).floor(),
                            PsOp::Truncate => c.trunc(),
                            _ => unreachable!(),
                        };
                        stack.push(SymVal::ConstNum(res));
                    } else {
                        let r = self.materialize_f64(v, out)?;
                        let d = self.alloc_f()?;
                        out.push(match op {
                            PsOp::Sqrt => RegOp::SqrtF { dst: d, a: r },
                            PsOp::Sin => RegOp::SinF { dst: d, a: r },
                            PsOp::Cos => RegOp::CosF { dst: d, a: r },
                            PsOp::Ln => RegOp::LnF { dst: d, a: r },
                            PsOp::Log => RegOp::LogF { dst: d, a: r },
                            PsOp::Floor => RegOp::FloorF { dst: d, a: r },
                            PsOp::Ceiling => RegOp::CeilF { dst: d, a: r },
                            PsOp::Round => RegOp::RoundF { dst: d, a: r },
                            PsOp::Truncate => RegOp::TruncF { dst: d, a: r },
                            _ => unreachable!(),
                        });
                        stack.push(SymVal::RegF64(d));
                    }
                }
                PsOp::Add => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            stack.push(SymVal::ConstNum(x + y));
                        }
                        (SymVal::RegI32(ra), SymVal::ConstNum(y))
                        | (SymVal::ConstNum(y), SymVal::RegI32(ra))
                            if y.fract() == 0.0 =>
                        {
                            let yi = y as i32;
                            if yi == 0 {
                                stack.push(SymVal::RegI32(ra));
                            } else {
                                let d = self.alloc_i()?;
                                out.push(RegOp::AddImmI {
                                    dst: d,
                                    a: ra,
                                    imm: yi,
                                });
                                stack.push(SymVal::RegI32(d));
                            }
                        }
                        (SymVal::RegI32(ra), SymVal::RegI32(rb)) => {
                            let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                            let d = self.alloc_i()?;
                            out.push(RegOp::AddI {
                                dst: d,
                                a: lo,
                                b: hi,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        (SymVal::RegF64(ra), SymVal::ConstNum(y))
                        | (SymVal::ConstNum(y), SymVal::RegF64(ra)) => {
                            if y == 0.0 {
                                stack.push(SymVal::RegF64(ra));
                            } else {
                                let d = self.alloc_f()?;
                                out.push(RegOp::AddImmF {
                                    dst: d,
                                    a: ra,
                                    imm: y,
                                });
                                stack.push(SymVal::RegF64(d));
                            }
                        }
                        _ => {
                            let ra = self.materialize_f64(a, out)?;
                            let rb = self.materialize_f64(b, out)?;
                            let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                            let d = self.alloc_f()?;
                            out.push(RegOp::AddF {
                                dst: d,
                                a: lo,
                                b: hi,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                    }
                }
                PsOp::Sub => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            stack.push(SymVal::ConstNum(x - y));
                        }
                        (SymVal::RegI32(ra), SymVal::ConstNum(y)) if y.fract() == 0.0 => {
                            let yi = (y as i32).wrapping_neg();
                            if yi == 0 {
                                stack.push(SymVal::RegI32(ra));
                            } else {
                                let d = self.alloc_i()?;
                                out.push(RegOp::AddImmI {
                                    dst: d,
                                    a: ra,
                                    imm: yi,
                                });
                                stack.push(SymVal::RegI32(d));
                            }
                        }
                        (SymVal::ConstNum(x), SymVal::RegI32(rb)) if x.fract() == 0.0 => {
                            let d = self.alloc_i()?;
                            out.push(RegOp::RSubImmI {
                                dst: d,
                                a: rb,
                                imm: x as i32,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        (SymVal::RegI32(ra), SymVal::RegI32(rb)) => {
                            let d = self.alloc_i()?;
                            out.push(RegOp::SubI {
                                dst: d,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        (SymVal::RegF64(ra), SymVal::ConstNum(y)) => {
                            if y == 0.0 {
                                stack.push(SymVal::RegF64(ra));
                            } else {
                                // Canonicalize `a - c` -> `a + (-c)` so `-1 sub` matches `1 add`!
                                let d = self.alloc_f()?;
                                out.push(RegOp::AddImmF {
                                    dst: d,
                                    a: ra,
                                    imm: -y,
                                });
                                stack.push(SymVal::RegF64(d));
                            }
                        }
                        (SymVal::ConstNum(x), SymVal::RegF64(rb)) => {
                            let d = self.alloc_f()?;
                            out.push(RegOp::RSubImmF {
                                dst: d,
                                a: rb,
                                imm: x,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                        _ => {
                            let ra = self.materialize_f64(a, out)?;
                            let rb = self.materialize_f64(b, out)?;
                            let d = self.alloc_f()?;
                            out.push(RegOp::SubF {
                                dst: d,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                    }
                }
                PsOp::Mul => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            stack.push(SymVal::ConstNum(x * y));
                        }
                        (SymVal::RegI32(ra), SymVal::ConstNum(y))
                        | (SymVal::ConstNum(y), SymVal::RegI32(ra))
                            if y.fract() == 0.0 =>
                        {
                            let yi = y as i32;
                            if yi == 1 {
                                stack.push(SymVal::RegI32(ra));
                            } else {
                                let d = self.alloc_i()?;
                                out.push(RegOp::MulImmI {
                                    dst: d,
                                    a: ra,
                                    imm: yi,
                                });
                                stack.push(SymVal::RegI32(d));
                            }
                        }
                        (SymVal::RegI32(ra), SymVal::RegI32(rb)) => {
                            let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                            let d = self.alloc_i()?;
                            out.push(RegOp::MulI {
                                dst: d,
                                a: lo,
                                b: hi,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        (SymVal::RegF64(ra), SymVal::ConstNum(y))
                        | (SymVal::ConstNum(y), SymVal::RegF64(ra)) => {
                            if y == 1.0 {
                                stack.push(SymVal::RegF64(ra));
                            } else {
                                let d = self.alloc_f()?;
                                out.push(RegOp::MulImmF {
                                    dst: d,
                                    a: ra,
                                    imm: y,
                                });
                                stack.push(SymVal::RegF64(d));
                            }
                        }
                        _ => {
                            let ra = self.materialize_f64(a, out)?;
                            let rb = self.materialize_f64(b, out)?;
                            let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                            let d = self.alloc_f()?;
                            out.push(RegOp::MulF {
                                dst: d,
                                a: lo,
                                b: hi,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                    }
                }
                PsOp::Div => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            stack.push(SymVal::ConstNum(if y != 0.0 { x / y } else { 0.0 }));
                        }
                        (_, SymVal::ConstNum(y)) => {
                            let ra = self.materialize_f64(a, out)?;
                            let d = self.alloc_f()?;
                            out.push(RegOp::DivImmF {
                                dst: d,
                                a: ra,
                                imm: y,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                        (SymVal::ConstNum(x), _) => {
                            let rb = self.materialize_f64(b, out)?;
                            let d = self.alloc_f()?;
                            out.push(RegOp::RDivImmF {
                                dst: d,
                                a: rb,
                                imm: x,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                        _ => {
                            let ra = self.materialize_f64(a, out)?;
                            let rb = self.materialize_f64(b, out)?;
                            let d = self.alloc_f()?;
                            out.push(RegOp::DivF {
                                dst: d,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::RegF64(d));
                        }
                    }
                }
                PsOp::Idiv => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            let yi = y as i32;
                            stack.push(SymVal::ConstNum(if yi != 0 {
                                ((x as i32) / yi) as f64
                            } else {
                                0.0
                            }));
                        }
                        (_, SymVal::ConstNum(y)) => {
                            let ra = self.materialize_i32(a, out)?;
                            let d = self.alloc_i()?;
                            out.push(RegOp::IdivConstI {
                                dst: d,
                                a: ra,
                                d: y as i32,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        _ => {
                            let ra = self.materialize_i32(a, out)?;
                            let rb = self.materialize_i32(b, out)?;
                            let d = self.alloc_i()?;
                            out.push(RegOp::IdivI {
                                dst: d,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                    }
                }
                PsOp::Mod => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            let yi = y as i32;
                            stack.push(SymVal::ConstNum(if yi != 0 {
                                ((x as i32) % yi) as f64
                            } else {
                                0.0
                            }));
                        }
                        (_, SymVal::ConstNum(y)) => {
                            let m = y as i32;
                            let ra = self.materialize_i32(a, out)?;
                            let d = self.alloc_i()?;
                            let inv_m = if m != 0 { 1.0f32 / (m as f32) } else { 0.0 };
                            out.push(RegOp::ModConstI {
                                dst: d,
                                a: ra,
                                m,
                                inv_m,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        _ => {
                            let ra = self.materialize_i32(a, out)?;
                            let rb = self.materialize_i32(b, out)?;
                            let d = self.alloc_i()?;
                            out.push(RegOp::ModI {
                                dst: d,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                    }
                }
                PsOp::Atan => {
                    let den = stack.pop()?;
                    let num = stack.pop()?;
                    if let (SymVal::ConstNum(n), SymVal::ConstNum(d)) = (num, den) {
                        let deg = n.atan2(d).to_degrees();
                        stack.push(SymVal::ConstNum(if deg < 0.0 { deg + 360.0 } else { deg }));
                    } else {
                        let rn = self.materialize_f64(num, out)?;
                        let rd = self.materialize_f64(den, out)?;
                        let d = self.alloc_f()?;
                        out.push(RegOp::AtanF {
                            dst: d,
                            num: rn,
                            den: rd,
                        });
                        stack.push(SymVal::RegF64(d));
                    }
                }
                PsOp::Exp => {
                    let exp = stack.pop()?;
                    let base = stack.pop()?;
                    if let (SymVal::ConstNum(a), SymVal::ConstNum(b)) = (base, exp) {
                        stack.push(SymVal::ConstNum(a.powf(b)));
                    } else {
                        let rb = self.materialize_f64(base, out)?;
                        let re = self.materialize_f64(exp, out)?;
                        let d = self.alloc_f()?;
                        out.push(RegOp::ExpF {
                            dst: d,
                            base: rb,
                            exp: re,
                        });
                        stack.push(SymVal::RegF64(d));
                    }
                }
                PsOp::And | PsOp::Or | PsOp::Xor => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    let is_bool = matches!(a, SymVal::Mask(_) | SymVal::ConstBool(_))
                        && matches!(b, SymVal::Mask(_) | SymVal::ConstBool(_));
                    if is_bool {
                        if let (SymVal::ConstBool(x), SymVal::ConstBool(y)) = (a, b) {
                            let res = match op {
                                PsOp::And => x && y,
                                PsOp::Or => x || y,
                                PsOp::Xor => x ^ y,
                                _ => unreachable!(),
                            };
                            stack.push(SymVal::ConstBool(res));
                        } else {
                            let ma = self.materialize_mask(a, out)?;
                            let mb = self.materialize_mask(b, out)?;
                            let (lo, hi) = if ma <= mb { (ma, mb) } else { (mb, ma) };
                            let d = self.alloc_m()?;
                            out.push(match op {
                                PsOp::And => RegOp::MaskAnd {
                                    dst: d,
                                    a: lo,
                                    b: hi,
                                },
                                PsOp::Or => RegOp::MaskOr {
                                    dst: d,
                                    a: lo,
                                    b: hi,
                                },
                                PsOp::Xor => RegOp::MaskXor {
                                    dst: d,
                                    a: lo,
                                    b: hi,
                                },
                                _ => unreachable!(),
                            });
                            stack.push(SymVal::Mask(d));
                        }
                    } else {
                        match (a, b) {
                            (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                                let (xi, yi) = (x as i32, y as i32);
                                let r = match op {
                                    PsOp::And => xi & yi,
                                    PsOp::Or => xi | yi,
                                    PsOp::Xor => xi ^ yi,
                                    _ => unreachable!(),
                                };
                                stack.push(SymVal::ConstNum(r as f64));
                            }
                            (SymVal::RegI32(ra), SymVal::ConstNum(y))
                            | (SymVal::ConstNum(y), SymVal::RegI32(ra)) => {
                                let d = self.alloc_i()?;
                                let imm = y as i32;
                                out.push(match op {
                                    PsOp::And => RegOp::AndImmI { dst: d, a: ra, imm },
                                    PsOp::Or => RegOp::OrImmI { dst: d, a: ra, imm },
                                    PsOp::Xor => RegOp::XorImmI { dst: d, a: ra, imm },
                                    _ => unreachable!(),
                                });
                                stack.push(SymVal::RegI32(d));
                            }
                            _ => {
                                let ra = self.materialize_i32(a, out)?;
                                let rb = self.materialize_i32(b, out)?;
                                let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                                let d = self.alloc_i()?;
                                out.push(match op {
                                    PsOp::And => RegOp::AndI {
                                        dst: d,
                                        a: lo,
                                        b: hi,
                                    },
                                    PsOp::Or => RegOp::OrI {
                                        dst: d,
                                        a: lo,
                                        b: hi,
                                    },
                                    PsOp::Xor => RegOp::XorI {
                                        dst: d,
                                        a: lo,
                                        b: hi,
                                    },
                                    _ => unreachable!(),
                                });
                                stack.push(SymVal::RegI32(d));
                            }
                        }
                    }
                }
                PsOp::Bitshift => {
                    let s = stack.pop()?;
                    let a = stack.pop()?;
                    match (a, s) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            let xi = x as i32 as u32;
                            let si = y as i32;
                            let res = if si >= 0 {
                                xi.wrapping_shl(si as u32) as i32
                            } else {
                                xi.wrapping_shr((-si) as u32) as i32
                            };
                            stack.push(SymVal::ConstNum(res as f64));
                        }
                        (_, SymVal::ConstNum(y)) => {
                            let ra = self.materialize_i32(a, out)?;
                            let d = self.alloc_i()?;
                            out.push(RegOp::BitshiftImmI {
                                dst: d,
                                a: ra,
                                shift: y as i32,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                        _ => {
                            let ra = self.materialize_i32(a, out)?;
                            let rs = self.materialize_i32(s, out)?;
                            let d = self.alloc_i()?;
                            out.push(RegOp::BitshiftI {
                                dst: d,
                                a: ra,
                                shift: rs,
                            });
                            stack.push(SymVal::RegI32(d));
                        }
                    }
                }
                PsOp::Not => {
                    let v = stack.pop()?;
                    match v {
                        SymVal::ConstBool(b) => stack.push(SymVal::ConstBool(!b)),
                        SymVal::ConstNum(c) => stack.push(SymVal::ConstNum((!(c as i32)) as f64)),
                        SymVal::Mask(m) => {
                            // Algebraic normalization: `not(Cmp(k, a, b)) -> Cmp(k.invert(), a, b)`!
                            // Canonicalizes `4 ge not` directly into `4 lt`!
                            match out.last_mut() {
                                Some(RegOp::CmpImmF { dst_mask, kind, .. }) if *dst_mask == m => {
                                    *kind = kind.invert();
                                    stack.push(SymVal::Mask(m));
                                }
                                Some(RegOp::CmpF { dst_mask, kind, .. }) if *dst_mask == m => {
                                    *kind = kind.invert();
                                    stack.push(SymVal::Mask(m));
                                }
                                Some(RegOp::CmpImmI { dst_mask, kind, .. }) if *dst_mask == m => {
                                    *kind = kind.invert();
                                    stack.push(SymVal::Mask(m));
                                }
                                Some(RegOp::CmpI { dst_mask, kind, .. }) if *dst_mask == m => {
                                    *kind = kind.invert();
                                    stack.push(SymVal::Mask(m));
                                }
                                _ => {
                                    let d = self.alloc_m()?;
                                    out.push(RegOp::MaskNot { dst: d, a: m });
                                    stack.push(SymVal::Mask(d));
                                }
                            }
                        }
                        SymVal::RegI32(r) | SymVal::RegF64(r) => {
                            let ri = if matches!(v, SymVal::RegI32(_)) {
                                r
                            } else {
                                self.materialize_i32(v, out)?
                            };
                            let d = self.alloc_i()?;
                            out.push(RegOp::NotI { dst: d, a: ri });
                            stack.push(SymVal::RegI32(d));
                        }
                    }
                }
                PsOp::Lt | PsOp::Le | PsOp::Gt | PsOp::Ge | PsOp::Eq | PsOp::Ne => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    let kind = match op {
                        PsOp::Lt => CmpKind::Lt,
                        PsOp::Le => CmpKind::Le,
                        PsOp::Gt => CmpKind::Gt,
                        PsOp::Ge => CmpKind::Ge,
                        PsOp::Eq => CmpKind::Eq,
                        PsOp::Ne => CmpKind::Ne,
                        _ => unreachable!(),
                    };
                    match (a, b) {
                        (SymVal::ConstNum(x), SymVal::ConstNum(y)) => {
                            let res = match kind {
                                CmpKind::Lt => x < y,
                                CmpKind::Le => x <= y,
                                CmpKind::Gt => x > y,
                                CmpKind::Ge => x >= y,
                                CmpKind::Eq => x == y,
                                CmpKind::Ne => x != y,
                            };
                            stack.push(SymVal::ConstBool(res));
                        }
                        (SymVal::RegI32(ra), SymVal::ConstNum(y)) if y.fract() == 0.0 => {
                            let m = self.alloc_m()?;
                            out.push(RegOp::CmpImmI {
                                dst_mask: m,
                                kind,
                                a: ra,
                                imm: y as i32,
                            });
                            stack.push(SymVal::Mask(m));
                        }
                        (SymVal::ConstNum(x), SymVal::RegI32(rb)) if x.fract() == 0.0 => {
                            let m = self.alloc_m()?;
                            out.push(RegOp::CmpImmI {
                                dst_mask: m,
                                kind: kind.swap_operands(),
                                a: rb,
                                imm: x as i32,
                            });
                            stack.push(SymVal::Mask(m));
                        }
                        (SymVal::RegI32(ra), SymVal::RegI32(rb)) => {
                            let m = self.alloc_m()?;
                            out.push(RegOp::CmpI {
                                dst_mask: m,
                                kind,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::Mask(m));
                        }
                        (SymVal::RegF64(ra), SymVal::ConstNum(y)) => {
                            let m = self.alloc_m()?;
                            out.push(RegOp::CmpImmF {
                                dst_mask: m,
                                kind,
                                a: ra,
                                imm: y,
                            });
                            stack.push(SymVal::Mask(m));
                        }
                        (SymVal::ConstNum(x), SymVal::RegF64(rb)) => {
                            let m = self.alloc_m()?;
                            out.push(RegOp::CmpImmF {
                                dst_mask: m,
                                kind: kind.swap_operands(),
                                a: rb,
                                imm: x,
                            });
                            stack.push(SymVal::Mask(m));
                        }
                        _ => {
                            let ra = self.materialize_f64(a, out)?;
                            let rb = self.materialize_f64(b, out)?;
                            let m = self.alloc_m()?;
                            out.push(RegOp::CmpF {
                                dst_mask: m,
                                kind,
                                a: ra,
                                b: rb,
                            });
                            stack.push(SymVal::Mask(m));
                        }
                    }
                }
                PsOp::JumpIfFalse(target_u32) => {
                    let target = target_u32 as usize;
                    if target < pc || target > end {
                        return None;
                    }
                    let cond_v = stack.pop()?;
                    // Detect `ifelse` pattern: last op of `then` branch (`target - 1`) is `Jump(after_else)`.
                    let is_ifelse = target > pc
                        && matches!(self.ps_ops[target - 1], PsOp::Jump(ae) if (ae as usize) >= target && (ae as usize) <= end);

                    if !is_ifelse {
                        // Structured `{ body } if`:
                        // Materialize any constant stack slots that will be modified so every
                        // repeated iteration operates on identical canonical slot registers!
                        if let SymVal::ConstBool(false) = cond_v {
                            pc = target;
                            continue;
                        }
                        let cond_m = self.materialize_mask(cond_v, out)?;

                        // First probe-lower `body` to discover which stack slots are modified
                        let pre_stack = stack.clone();
                        let saved_sub_len = self.sub_ops.len();
                        let saved_com_len = self.commits.len();
                        let (mut f_fl, mut i_fl, m_fl) =
                            compute_floors(&pre_stack, f_floor, i_floor, m_floor.max(cond_m + 1));

                        // Materialize constants on the stack ONLY if we first detect they're mutated:
                        let mut probe_stack = pre_stack.clone();
                        let mut probe_ops = Vec::new();
                        self.lower_range(
                            pc,
                            target,
                            &mut probe_stack,
                            &mut probe_ops,
                            f_fl,
                            i_fl,
                            m_fl,
                            depth + 1,
                        )?;
                        if probe_stack.len() != pre_stack.len() {
                            return None;
                        }

                        // Check if any modified slot was previously a ConstNum -> materialize it
                        // into a persistent slot register BEFORE the `IfBlock` and re-lower cleanly!
                        let mut need_relower = false;
                        let mut mat_stack = pre_stack.clone();
                        for idx in 0..mat_stack.len() {
                            if probe_stack[idx] != pre_stack[idx]
                                && matches!(mat_stack[idx], SymVal::ConstNum(_))
                            {
                                let SymVal::ConstNum(c) = mat_stack[idx] else {
                                    unreachable!()
                                };
                                let want_int = probe_stack[idx].is_int();
                                if want_int {
                                    let r = f_fl_or_alloc_i(&mut i_fl)?;
                                    out.push(RegOp::LoadI32 {
                                        dst: r,
                                        val: c as i32,
                                    });
                                    mat_stack[idx] = SymVal::RegI32(r);
                                } else {
                                    let r = f_fl_or_alloc_f(&mut f_fl)?;
                                    out.push(RegOp::LoadF64 { dst: r, val: c });
                                    mat_stack[idx] = SymVal::RegF64(r);
                                }
                                need_relower = true;
                            }
                        }

                        let (body_ops, post_stack) = if need_relower {
                            self.sub_ops.truncate(saved_sub_len);
                            self.commits.truncate(saved_com_len);
                            let mut st = mat_stack.clone();
                            let mut b_ops = Vec::new();
                            self.lower_range(
                                pc,
                                target,
                                &mut st,
                                &mut b_ops,
                                f_fl,
                                i_fl,
                                m_fl,
                                depth + 1,
                            )?;
                            (b_ops, st)
                        } else {
                            (probe_ops, probe_stack)
                        };

                        *stack = mat_stack;
                        let mut body_ops = body_ops;
                        let commit_start = self.commits.len() as u32;
                        for idx in 0..stack.len() {
                            if post_stack[idx] == stack[idx] {
                                continue;
                            }
                            match stack[idx] {
                                SymVal::RegF64(dst) => {
                                    let src =
                                        self.materialize_f64(post_stack[idx], &mut body_ops)?;
                                    self.commits.push(RegCommit::F64 { dst, src });
                                }
                                SymVal::RegI32(dst) => {
                                    let src =
                                        self.materialize_i32(post_stack[idx], &mut body_ops)?;
                                    self.commits.push(RegCommit::I32 { dst, src });
                                }
                                _ => return None,
                            }
                        }
                        let commit_len = self.commits.len() as u32 - commit_start;
                        let body_start = self.sub_ops.len() as u32;
                        let body_len = body_ops.len() as u32;
                        self.sub_ops.extend(body_ops);
                        if commit_len > 0 {
                            out.push(RegOp::IfBlock {
                                cond_mask: cond_m,
                                body_start,
                                body_len,
                                commit_start,
                                commit_len,
                            });
                        }
                        pc = target;
                    } else {
                        // Structured `{ then_body } { else_body } ifelse`
                        let PsOp::Jump(after_else_u32) = self.ps_ops[target - 1] else {
                            unreachable!()
                        };
                        let after_else = after_else_u32 as usize;
                        let cond_m = self.materialize_mask(cond_v, out)?;

                        let (mut f_fl, mut i_fl, m_fl) =
                            compute_floors(stack, f_floor, i_floor, m_floor.max(cond_m + 1));

                        let mut then_stack = stack.clone();
                        let mut then_ops = Vec::new();
                        self.lower_range(
                            pc,
                            target - 1,
                            &mut then_stack,
                            &mut then_ops,
                            f_fl,
                            i_fl,
                            m_fl,
                            depth + 1,
                        )?;

                        // Preserve registers produced by `then_stack` so `else_ops` don't clobber them!
                        let (f_fl2, i_fl2, m_fl2) = compute_floors(&then_stack, f_fl, i_fl, m_fl);

                        let mut else_stack = stack.clone();
                        let mut else_ops = Vec::new();
                        self.lower_range(
                            target,
                            after_else,
                            &mut else_stack,
                            &mut else_ops,
                            f_fl2,
                            i_fl2,
                            m_fl2,
                            depth + 1,
                        )?;

                        if then_stack.len() != else_stack.len() {
                            return None;
                        }

                        // Reconcile output stack slots via `F64Else` / `I32Else` commits
                        let mut merged_stack = Vec::with_capacity(then_stack.len());
                        let commit_start = self.commits.len() as u32;
                        for idx in 0..then_stack.len() {
                            let tv = then_stack[idx];
                            let ev = else_stack[idx];
                            if tv == ev {
                                merged_stack.push(tv);
                            } else if tv.is_int() && ev.is_int() {
                                let st = self.materialize_i32(tv, &mut then_ops)?;
                                let se = self.materialize_i32(ev, &mut else_ops)?;
                                let dst = if idx < stack.len()
                                    && let SymVal::RegI32(r) = stack[idx]
                                {
                                    r
                                } else {
                                    f_fl_or_alloc_i(&mut i_fl)?
                                };
                                self.commits.push(RegCommit::I32Else {
                                    dst,
                                    src_true: st,
                                    src_false: se,
                                });
                                merged_stack.push(SymVal::RegI32(dst));
                            } else {
                                let st = self.materialize_f64(tv, &mut then_ops)?;
                                let se = self.materialize_f64(ev, &mut else_ops)?;
                                let dst = if idx < stack.len()
                                    && let SymVal::RegF64(r) = stack[idx]
                                {
                                    r
                                } else {
                                    f_fl_or_alloc_f(&mut f_fl)?
                                };
                                self.commits.push(RegCommit::F64Else {
                                    dst,
                                    src_true: st,
                                    src_false: se,
                                });
                                merged_stack.push(SymVal::RegF64(dst));
                            }
                        }
                        let commit_len = self.commits.len() as u32 - commit_start;
                        let then_start = self.sub_ops.len() as u32;
                        let then_len = then_ops.len() as u32;
                        self.sub_ops.extend(then_ops);
                        let else_start = self.sub_ops.len() as u32;
                        let else_len = else_ops.len() as u32;
                        self.sub_ops.extend(else_ops);
                        out.push(RegOp::IfElseBlock {
                            cond_mask: cond_m,
                            then_start,
                            then_len,
                            else_start,
                            else_len,
                            commit_start,
                            commit_len,
                        });
                        *stack = merged_stack;
                        pc = after_else;
                    }
                }
                PsOp::Jump(_) => return None,
            }
        }
        Some(())
    }
}

fn f_fl_or_alloc_f(floor: &mut u8) -> Option<u8> {
    if (*floor as usize) < MAX_PS_REGS {
        let r = *floor;
        *floor += 1;
        Some(r)
    } else {
        None
    }
}

fn f_fl_or_alloc_i(floor: &mut u8) -> Option<u8> {
    if (*floor as usize) < MAX_PS_REGS {
        let r = *floor;
        *floor += 1;
        Some(r)
    } else {
        None
    }
}

fn compute_floors(stack: &[SymVal], f0: u8, i0: u8, m0: u8) -> (u8, u8, u8) {
    let mut f = f0;
    let mut i = i0;
    let mut m = m0;
    for &v in stack {
        match v {
            SymVal::RegF64(r) => f = f.max(r + 1),
            SymVal::RegI32(r) => i = i.max(r + 1),
            SymVal::Mask(r) => m = m.max(r + 1),
            _ => {}
        }
    }
    (f, i, m)
}

/// Compile `PsOp` bytecode into an optimized `PsRegProgram`, returning `None` if the program
/// relies on dynamic stack-index shuffles or exceeds register bounds (caller seamlessly uses scalar VM).
pub fn compile_ps_to_reg(
    ps_ops: &[PsOp],
    domain: &[(f32, f32)],
    range: &[(f32, f32)],
) -> Option<PsRegProgram> {
    if domain.is_empty() || domain.len() > 4 || range.is_empty() || range.len() > 4 {
        return None;
    }
    let mut stack: Vec<SymVal> = (0..domain.len()).map(|i| SymVal::RegF64(i as u8)).collect();
    let mut main_ops = Vec::with_capacity(ps_ops.len() / 2 + 8);
    let mut compiler = Compiler::new(ps_ops, domain.len());

    compiler.lower_range(0, ps_ops.len(), &mut stack, &mut main_ops, 0, 0, 0, 0)?;

    let n_out = range.len();
    let start = stack.len().saturating_sub(n_out);
    let mut outputs = SmallVec::new();
    for i in 0..n_out {
        let out_v = match stack
            .get(start + i)
            .copied()
            .unwrap_or(SymVal::ConstNum(0.0))
        {
            SymVal::RegF64(r) => RegOut::F64(r),
            SymVal::RegI32(r) => RegOut::I32(r),
            SymVal::ConstNum(c) => RegOut::Const(c),
            SymVal::ConstBool(b) => RegOut::Const(if b { 1.0 } else { 0.0 }),
            SymVal::Mask(_) => return None,
        };
        outputs.push(out_v);
    }

    let mut out_i_mask = 0u32;
    for &ov in &outputs {
        if let RegOut::I32(r) = ov {
            out_i_mask |= 1u32 << r;
        }
    }

    // Pass 2A: Peephole algebraic fusion on straight-line integer chains (e.g., Feistel / PRNG rounds!)
    let main_ops = fuse_integer_peepholes(main_ops, out_i_mask);

    // Pass 2B: General canonical loop re-rolling over top-level ops (collapses unrolled `if` loops!)
    let mut sub_ops = compiler.sub_ops;
    let commits = compiler.commits;
    let main_ops = reroll_repeated_blocks(main_ops, &mut sub_ops, &commits);

    // Pass 2C: Detect contiguous pure-integer straight-line core for 16-wide `i32x16` SIMD execution!
    let pure_int_core = detect_pure_int_core(&main_ops);

    Some(PsRegProgram {
        domain: domain.iter().map(|&(a, b)| (a as f64, b as f64)).collect(),
        range: range.iter().map(|&(a, b)| (a as f64, b as f64)).collect(),
        main_ops,
        sub_ops,
        commits,
        outputs,
        pure_int_core,
    })
}

/// Peephole fusion of 2 consecutive straight-line integer multiply-add ops into 1 SIMD op:
///   t0 = a * k1 (or a * a)
///   dst = t0 + k2
/// Verifies via backward liveness analysis that intermediate register `t0` is dead after `dst`.
fn fuse_integer_peepholes(ops: Vec<RegOp>, out_i_mask: u32) -> Vec<RegOp> {
    if ops.len() < 2 {
        return ops;
    }
    // Single-pass backward integer liveness mask (exact for straight-line ops, conservative across blocks).
    let mut live_after_i = vec![0u32; ops.len()];
    let mut cur_live = out_i_mask;
    for idx in (0..ops.len()).rev() {
        live_after_i[idx] = cur_live;
        let op = &ops[idx];
        if matches!(
            op,
            RegOp::IfBlock { .. } | RegOp::IfElseBlock { .. } | RegOp::RepeatBlock { .. }
        ) {
            cur_live = u32::MAX;
        } else {
            let (_, wi) = op_writes_mask(op);
            let (_, ri) = op_reads_mask(op);
            cur_live = (cur_live & !wi) | ri;
        }
    }

    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0usize;
    while i < ops.len() {
        if i + 2 <= ops.len() {
            let live1 = live_after_i[i + 1];
            let dead_tmp = |t0: u8, dst: u8| -> bool { t0 == dst || (live1 & (1u32 << t0)) == 0 };
            let fused = match (&ops[i], &ops[i + 1]) {
                (
                    &RegOp::MulImmI {
                        dst: t0,
                        a,
                        imm: k1,
                    },
                    &RegOp::AddImmI {
                        dst,
                        a: t0b,
                        imm: k2,
                    },
                ) if t0 == t0b => dead_tmp(t0, dst).then_some(RegOp::MulAddImmI { dst, a, k1, k2 }),
                (
                    &RegOp::MulI { dst: t0, a, b: a2 },
                    &RegOp::AddImmI {
                        dst,
                        a: t0b,
                        imm: k2,
                    },
                ) if a == a2 && t0 == t0b => {
                    dead_tmp(t0, dst).then_some(RegOp::SqAddImmI { dst, a, k2 })
                }
                _ => None,
            };
            if let Some(fop) = fused {
                out.push(fop);
                i += 2;
                continue;
            }
        }
        out.push(ops[i]);
        i += 1;
    }
    out
}

/// Deep structural equality of two `RegOp`s (comparing referenced `sub_ops` and `commits` by value!).
fn reg_op_struct_eq(a: &RegOp, b: &RegOp, sub_ops: &[RegOp], commits: &[RegCommit]) -> bool {
    match (a, b) {
        (
            RegOp::IfBlock {
                cond_mask: c1,
                body_start: bs1,
                body_len: bl1,
                commit_start: cs1,
                commit_len: cl1,
            },
            RegOp::IfBlock {
                cond_mask: c2,
                body_start: bs2,
                body_len: bl2,
                commit_start: cs2,
                commit_len: cl2,
            },
        ) => {
            if c1 != c2 || bl1 != bl2 || cl1 != cl2 {
                return false;
            }
            if commits[*cs1 as usize..(*cs1 + *cl1) as usize]
                != commits[*cs2 as usize..(*cs2 + *cl2) as usize]
            {
                return false;
            }
            let s1 = &sub_ops[*bs1 as usize..(*bs1 + *bl1) as usize];
            let s2 = &sub_ops[*bs2 as usize..(*bs2 + *bl2) as usize];
            s1.iter()
                .zip(s2.iter())
                .all(|(x, y)| reg_op_struct_eq(x, y, sub_ops, commits))
        }
        (
            RegOp::IfElseBlock {
                cond_mask: c1,
                then_start: ts1,
                then_len: tl1,
                else_start: es1,
                else_len: el1,
                commit_start: cs1,
                commit_len: cl1,
            },
            RegOp::IfElseBlock {
                cond_mask: c2,
                then_start: ts2,
                then_len: tl2,
                else_start: es2,
                else_len: el2,
                commit_start: cs2,
                commit_len: cl2,
            },
        ) => {
            if c1 != c2 || tl1 != tl2 || el1 != el2 || cl1 != cl2 {
                return false;
            }
            if commits[*cs1 as usize..(*cs1 + *cl1) as usize]
                != commits[*cs2 as usize..(*cs2 + *cl2) as usize]
            {
                return false;
            }
            let t1 = &sub_ops[*ts1 as usize..(*ts1 + *tl1) as usize];
            let t2 = &sub_ops[*ts2 as usize..(*ts2 + *tl2) as usize];
            let e1 = &sub_ops[*es1 as usize..(*es1 + *el1) as usize];
            let e2 = &sub_ops[*es2 as usize..(*es2 + *el2) as usize];
            t1.iter()
                .zip(t2.iter())
                .all(|(x, y)| reg_op_struct_eq(x, y, sub_ops, commits))
                && e1
                    .iter()
                    .zip(e2.iter())
                    .all(|(x, y)| reg_op_struct_eq(x, y, sub_ops, commits))
        }
        _ => a == b,
    }
}

/// Returns true if a repeated chunk can provably break early whenever zero `IfBlock` branches
/// are taken on an iteration (i.e. all commits/mutations to live registers happen ONLY inside
/// `IfBlock`s, never unconditionally outside them!).
fn chunk_supports_early_exit(chunk: &[RegOp], commits: &[RegCommit]) -> bool {
    let mut has_if = false;
    let mut committed_f = 0u32;
    let mut committed_i = 0u32;
    for op in chunk {
        match *op {
            RegOp::IfBlock {
                commit_start,
                commit_len,
                ..
            } => {
                has_if = true;
                for c in &commits[commit_start as usize..(commit_start + commit_len) as usize] {
                    match *c {
                        RegCommit::F64 { dst, .. } | RegCommit::F64Else { dst, .. } => {
                            committed_f |= 1u32 << dst;
                        }
                        RegCommit::I32 { dst, .. } | RegCommit::I32Else { dst, .. } => {
                            committed_i |= 1u32 << dst;
                        }
                    }
                }
            }
            // IfElseBlock always writes one branch, so it is not a no-op when false.
            RegOp::IfElseBlock { .. } | RegOp::RepeatBlock { .. } => return false,
            _ => {}
        }
    }
    if !has_if {
        return false;
    }
    // Check that NO unconditional op in `chunk` overwrites any register read before it's written
    // in the next iteration (specifically: no unconditional op writes to a committed state reg or
    // to any register read prior to being written in `chunk`).
    let mut written_f = 0u32;
    let mut written_i = 0u32;
    let mut live_in_f = 0u32;
    let mut live_in_i = 0u32;
    for op in chunk {
        if matches!(op, RegOp::IfBlock { .. }) {
            continue;
        }
        let (rf, ri) = op_reads_mask(op);
        live_in_f |= rf & !written_f;
        live_in_i |= ri & !written_i;
        let (wf, wi) = op_writes_mask(op);
        if (wf & (committed_f | live_in_f)) != 0 || (wi & (committed_i | live_in_i)) != 0 {
            return false;
        }
        written_f |= wf;
        written_i |= wi;
    }
    true
}

fn op_writes_mask(op: &RegOp) -> (u32, u32) {
    match *op {
        RegOp::LoadF64 { dst, .. }
        | RegOp::MovF64 { dst, .. }
        | RegOp::I32ToF64 { dst, .. }
        | RegOp::AddF { dst, .. }
        | RegOp::SubF { dst, .. }
        | RegOp::MulF { dst, .. }
        | RegOp::DivF { dst, .. }
        | RegOp::AddImmF { dst, .. }
        | RegOp::RSubImmF { dst, .. }
        | RegOp::MulImmF { dst, .. }
        | RegOp::DivImmF { dst, .. }
        | RegOp::RDivImmF { dst, .. }
        | RegOp::AbsF { dst, .. }
        | RegOp::NegF { dst, .. }
        | RegOp::SqrtF { dst, .. }
        | RegOp::SinF { dst, .. }
        | RegOp::CosF { dst, .. }
        | RegOp::AtanF { dst, .. }
        | RegOp::ExpF { dst, .. }
        | RegOp::LnF { dst, .. }
        | RegOp::LogF { dst, .. }
        | RegOp::FloorF { dst, .. }
        | RegOp::CeilF { dst, .. }
        | RegOp::RoundF { dst, .. }
        | RegOp::TruncF { dst, .. } => (1u32 << dst, 0),
        RegOp::LoadI32 { dst, .. }
        | RegOp::MovI32 { dst, .. }
        | RegOp::F64ToI32 { dst, .. }
        | RegOp::AddI { dst, .. }
        | RegOp::SubI { dst, .. }
        | RegOp::MulI { dst, .. }
        | RegOp::IdivI { dst, .. }
        | RegOp::ModI { dst, .. }
        | RegOp::AddImmI { dst, .. }
        | RegOp::RSubImmI { dst, .. }
        | RegOp::MulImmI { dst, .. }
        | RegOp::IdivConstI { dst, .. }
        | RegOp::ModConstI { dst, .. }
        | RegOp::AndI { dst, .. }
        | RegOp::OrI { dst, .. }
        | RegOp::XorI { dst, .. }
        | RegOp::NotI { dst, .. }
        | RegOp::BitshiftI { dst, .. }
        | RegOp::AndImmI { dst, .. }
        | RegOp::OrImmI { dst, .. }
        | RegOp::XorImmI { dst, .. }
        | RegOp::BitshiftImmI { dst, .. }
        | RegOp::AbsI { dst, .. }
        | RegOp::NegI { dst, .. }
        | RegOp::MulAddImmI { dst, .. }
        | RegOp::SqAddImmI { dst, .. } => (0, 1u32 << dst),
        _ => (0, 0),
    }
}

fn op_reads_mask(op: &RegOp) -> (u32, u32) {
    match *op {
        RegOp::MovF64 { src: a, .. }
        | RegOp::F64ToI32 { src: a, .. }
        | RegOp::AddImmF { a, .. }
        | RegOp::RSubImmF { a, .. }
        | RegOp::MulImmF { a, .. }
        | RegOp::DivImmF { a, .. }
        | RegOp::RDivImmF { a, .. }
        | RegOp::AbsF { a, .. }
        | RegOp::NegF { a, .. }
        | RegOp::SqrtF { a, .. }
        | RegOp::SinF { a, .. }
        | RegOp::CosF { a, .. }
        | RegOp::LnF { a, .. }
        | RegOp::LogF { a, .. }
        | RegOp::FloorF { a, .. }
        | RegOp::CeilF { a, .. }
        | RegOp::RoundF { a, .. }
        | RegOp::TruncF { a, .. }
        | RegOp::CmpImmF { a, .. } => (1u32 << a, 0),
        RegOp::AddF { a, b, .. }
        | RegOp::SubF { a, b, .. }
        | RegOp::MulF { a, b, .. }
        | RegOp::DivF { a, b, .. }
        | RegOp::AtanF { num: a, den: b, .. }
        | RegOp::ExpF {
            base: a, exp: b, ..
        }
        | RegOp::CmpF { a, b, .. } => ((1u32 << a) | (1u32 << b), 0),
        RegOp::MovI32 { src: a, .. }
        | RegOp::I32ToF64 { src: a, .. }
        | RegOp::AddImmI { a, .. }
        | RegOp::RSubImmI { a, .. }
        | RegOp::MulImmI { a, .. }
        | RegOp::IdivConstI { a, .. }
        | RegOp::ModConstI { a, .. }
        | RegOp::NotI { a, .. }
        | RegOp::AndImmI { a, .. }
        | RegOp::OrImmI { a, .. }
        | RegOp::XorImmI { a, .. }
        | RegOp::BitshiftImmI { a, .. }
        | RegOp::AbsI { a, .. }
        | RegOp::NegI { a, .. }
        | RegOp::MulAddImmI { a, .. }
        | RegOp::SqAddImmI { a, .. }
        | RegOp::CmpImmI { a, .. } => (0, 1u32 << a),
        RegOp::AddI { a, b, .. }
        | RegOp::SubI { a, b, .. }
        | RegOp::MulI { a, b, .. }
        | RegOp::IdivI { a, b, .. }
        | RegOp::ModI { a, b, .. }
        | RegOp::AndI { a, b, .. }
        | RegOp::OrI { a, b, .. }
        | RegOp::XorI { a, b, .. }
        | RegOp::BitshiftI { a, shift: b, .. }
        | RegOp::CmpI { a, b, .. } => (0, (1u32 << a) | (1u32 << b)),
        _ => (0, 0),
    }
}

/// General canonical loop re-roller: folds `K >= 4` consecutive identical chunks (of period
/// `1..=32` ops) into a single `RepeatBlock`, shrinking unrolled loops by 1000x into L1i cache!
fn reroll_repeated_blocks(
    ops: Vec<RegOp>,
    sub_ops: &mut Vec<RegOp>,
    commits: &[RegCommit],
) -> Vec<RegOp> {
    if ops.len() < 8 {
        return ops;
    }
    let mut out = Vec::with_capacity(ops.len().min(4096));
    let mut i = 0usize;
    let n = ops.len();
    while i < n {
        let mut best: Option<(usize, usize)> = None; // (period, count)
        let max_p = ((n - i) / 4).min(32);
        for p in 1..=max_p {
            // Quick first-op filter before checking full period
            if !reg_op_struct_eq(&ops[i], &ops[i + p], sub_ops, commits) {
                continue;
            }
            let mut k = 1usize;
            while i + (k + 1) * p <= n {
                let mut all_eq = true;
                for off in 0..p {
                    if !reg_op_struct_eq(&ops[i + off], &ops[i + k * p + off], sub_ops, commits) {
                        all_eq = false;
                        break;
                    }
                }
                if all_eq {
                    k += 1;
                } else {
                    break;
                }
            }
            if k >= 4 {
                best = Some((p, k));
                break;
            }
        }
        if let Some((p, k)) = best {
            let chunk = &ops[i..i + p];
            let early_exit = chunk_supports_early_exit(chunk, commits);
            let body_start = sub_ops.len() as u32;
            sub_ops.extend_from_slice(chunk);
            out.push(RegOp::RepeatBlock {
                count: k as u32,
                body_start,
                body_len: p as u32,
                early_exit_on_noop: early_exit,
            });
            i += p * k;
        } else {
            out.push(ops[i]);
            i += 1;
        }
    }
    out
}

fn is_pure_i32_op(op: &RegOp) -> bool {
    matches!(
        op,
        RegOp::LoadI32 { .. }
            | RegOp::MovI32 { .. }
            | RegOp::AddI { .. }
            | RegOp::SubI { .. }
            | RegOp::MulI { .. }
            | RegOp::IdivI { .. }
            | RegOp::ModI { .. }
            | RegOp::AddImmI { .. }
            | RegOp::RSubImmI { .. }
            | RegOp::MulImmI { .. }
            | RegOp::IdivConstI { .. }
            | RegOp::ModConstI { .. }
            | RegOp::AndI { .. }
            | RegOp::OrI { .. }
            | RegOp::XorI { .. }
            | RegOp::NotI { .. }
            | RegOp::BitshiftI { .. }
            | RegOp::AndImmI { .. }
            | RegOp::OrImmI { .. }
            | RegOp::XorImmI { .. }
            | RegOp::BitshiftImmI { .. }
            | RegOp::AbsI { .. }
            | RegOp::NegI { .. }
            | RegOp::MulAddImmI { .. }
            | RegOp::SqAddImmI { .. }
    )
}

/// Identify the longest contiguous pure-integer straight-line core (`>= 64` integer ops)
/// surrounded by straight-line float/int prologue and epilogue (no branches), enabling
/// 16-lane `i32x16` SIMD execution across an entire macro-tile row!
fn detect_pure_int_core(ops: &[RegOp]) -> Option<PureIntCore> {
    if ops.len() < 64 {
        return None;
    }
    if ops.iter().any(|o| {
        matches!(
            o,
            RegOp::IfBlock { .. } | RegOp::IfElseBlock { .. } | RegOp::RepeatBlock { .. }
        )
    }) {
        return None;
    }
    let mut best_start = 0usize;
    let mut best_end = 0usize;
    let mut i = 0usize;
    while i < ops.len() {
        if is_pure_i32_op(&ops[i]) {
            let s = i;
            while i < ops.len() && is_pure_i32_op(&ops[i]) {
                i += 1;
            }
            if i - s > best_end - best_start {
                best_start = s;
                best_end = i;
            }
        } else {
            i += 1;
        }
    }
    if best_end - best_start < 64 {
        return None;
    }
    Some(PureIntCore {
        core_start: best_start,
        core_end: best_end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::PsProgram;

    #[test]
    fn varied_idioms_reroll_into_single_repeat_block() {
        let mut src = String::from("{ 0 0 0\n");
        let variants = [
            "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 1.92 mul 3 -2 roll dup mul exch dup exch mul exch sub abs 4 index add exch 3 index add 3 2 roll 1 add 3 -2 roll } if 2 copy 30814 mul sin exch 30814 mul sin mul .858 gt { exch pop 100 exch } if\n",
            "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 1.92 mul 3 1 roll dup mul 2 1 roll dup mul exch sub abs 4 index add exch 3 index add 3 -1 roll -1 sub 3 1 roll } if 2 copy 30814 mul sin exch 30814 mul sin mul 0.8580 gt { 2 1 roll pop 100 exch } if\n",
            "2 copy dup mul exch dup mul add 4 ge not { 2 copy mul 1.92 mul 3 1 roll dup mul exch dup mul exch sub abs 4 index add exch 3 index add 3 2 roll 1 add 3 -2 roll } if 2 copy 30814 mul sin exch 30814 exch mul sin exch mul 0.858 gt { exch pop 100 exch } if\n",
            "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 1.92 mul 3 -2 roll dup mul exch dup mul sub neg abs 4 index add exch 3 index add 3 -1 roll 1 add 3 1 roll } if 2 copy 30814 mul sin exch 30814 exch mul sin mul 0.858 gt { exch pop 100 exch } if\n",
            "2 copy dup mul exch 1 copy mul add 4 lt { 2 copy mul 1.92 mul 3 1 roll dup mul exch dup mul exch sub abs 4 index add exch 3 index add 3 -1 roll 1 exch add 3 -2 roll } if 2 copy 30814 mul sin exch 30814 mul sin mul 0.858 gt { exch pop 100 2 -1 roll } if\n",
        ];
        for i in 0..20 {
            src.push_str(variants[i % variants.len()]);
        }
        src.push_str("pop pop 3 1 roll pop pop 20 div dup dup }");
        let p = PsProgram::compile(
            src.as_bytes(),
            vec![(-2.0, 2.0), (-2.0, 2.0)],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        let reg = p.reg.as_ref().expect("compiled");
        let rep = reg.main_ops.iter().find_map(|o| match *o {
            RegOp::RepeatBlock {
                count,
                early_exit_on_noop,
                ..
            } => Some((count, early_exit_on_noop)),
            _ => None,
        });
        assert_eq!(rep, Some((19, true)), "ops={:#?}", reg.main_ops);
    }
}
