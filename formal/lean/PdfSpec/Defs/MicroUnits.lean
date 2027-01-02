namespace PdfSpec.MicroUnits

/-- Scale factor for `oracle-ir/v1` micro-units (`10^6`). -/
def SCALE : Int := 1000000

/-- Exact integer division with IEEE round-half-to-even semantics (symmetric around 0). -/
def roundHalfEvenDiv (num : Int) (den : Nat) : Int :=
  if den == 0 then
    0
  else
    let absNum : Nat := num.natAbs
    let q : Nat := absNum / den
    let r : Nat := absNum % den
    let twiceR : Nat := r * 2
    let qRounded : Nat :=
      if twiceR > den then q + 1
      else if twiceR < den then q
      else if q % 2 == 1 then q + 1
      else q
    if num < 0 then -(qRounded : Int) else (qRounded : Int)

/-- Bounded power of 10 (`10^n`) on `Nat`. -/
def pow10 : Nat → Nat
  | 0 => 1
  | n + 1 => 10 * pow10 n

private def scanIntDigits (bytes : List UInt8) (acc : Nat) (count : Nat) :
    Nat × Nat × List UInt8 :=
  match bytes with
  | b :: rest =>
    if 48 ≤ b.toNat && b.toNat ≤ 57 then
      scanIntDigits rest (acc * 10 + (b.toNat - 48)) (count + 1)
    else
      (acc, count, b :: rest)
  | [] => (acc, count, [])

private def scanFracDigits (bytes : List UInt8) (microAcc : Nat) (fracLen : Nat)
    (roundDigit : Nat) (hasTrailingNonZero : Bool) : Option (Nat × Nat × Bool) :=
  match bytes with
  | [] =>
    let pad := if fracLen < 6 then pow10 (6 - fracLen) else 1
    some (microAcc * pad, roundDigit, hasTrailingNonZero)
  | b :: rest =>
    if 48 ≤ b.toNat && b.toNat ≤ 57 then
      let d := b.toNat - 48
      if fracLen < 6 then
        scanFracDigits rest (microAcc * 10 + d) (fracLen + 1) roundDigit hasTrailingNonZero
      else if fracLen == 6 then
        scanFracDigits rest microAcc (fracLen + 1) d hasTrailingNonZero
      else
        scanFracDigits rest microAcc (fracLen + 1) roundDigit (hasTrailingNonZero || d != 0)
    else
      none

/-- Strict ISO 32000-1/2 §7.3.3 decimal parser (no scientific notation) to exact signed micro-units
    with half-to-even rounding and `-0` canonicalized to `0`. -/
def parseDecimalUmStrict (bytes : List UInt8) : Option Int :=
  match bytes with
  | [] => none
  | first :: tail =>
    let (neg, body) :=
      if first == 45 then (true, tail)       -- '-'
      else if first == 43 then (false, tail) -- '+'
      else (false, first :: tail)
    let (intVal, intCount, afterInt) := scanIntDigits body 0 0
    match afterInt with
    | [] =>
      if intCount == 0 then none
      else
        let mag := Int.ofNat (intVal * 1000000)
        some (if neg && mag != 0 then -mag else mag)
    | b :: fracRest =>
      if b == 46 then -- '.'
        let fracCount := fracRest.length
        if intCount == 0 && fracCount == 0 then
          none
        else
          match scanFracDigits fracRest 0 0 0 false with
          | none => none
          | some (fracMicro, roundDigit, hasTrailing) =>
            let baseMag := intVal * 1000000 + fracMicro
            let roundedMag :=
              if roundDigit > 5 then baseMag + 1
              else if roundDigit < 5 then baseMag
              else if hasTrailing then baseMag + 1
              else if baseMag % 2 == 1 then baseMag + 1
              else baseMag
            let mag := Int.ofNat roundedMag
            some (if neg && mag != 0 then -mag else mag)
      else
        none

/-- Exact 2x3 affine matrix in micro-units (`[a, b, c, d, e, f]`, identity = `[10^6,0,0,10^6,0,0]`). -/
structure AffineUm where
  a : Int
  b : Int
  c : Int
  d : Int
  e : Int
  f : Int
  deriving DecidableEq, Repr, BEq

def AffineUm.identity : AffineUm :=
  { a := SCALE, b := 0, c := 0, d := SCALE, e := 0, f := 0 }

/-- ISO 32000-1/2 §8.3.3 `cm` composition `M_new = M_cm × M_ctm` in exact micro-units. -/
def AffineUm.concat (cm ctm : AffineUm) : AffineUm :=
  { a := roundHalfEvenDiv (cm.a * ctm.a + cm.b * ctm.c) 1000000
    b := roundHalfEvenDiv (cm.a * ctm.b + cm.b * ctm.d) 1000000
    c := roundHalfEvenDiv (cm.c * ctm.a + cm.d * ctm.c) 1000000
    d := roundHalfEvenDiv (cm.c * ctm.b + cm.d * ctm.d) 1000000
    e := roundHalfEvenDiv (cm.e * ctm.a + cm.f * ctm.c) 1000000 + ctm.e
    f := roundHalfEvenDiv (cm.e * ctm.b + cm.f * ctm.d) 1000000 + ctm.f }

end PdfSpec.MicroUnits
