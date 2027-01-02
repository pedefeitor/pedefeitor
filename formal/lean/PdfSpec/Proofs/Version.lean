import PdfSpec.Defs.Version
import PdfSpec.Defs.MicroUnits

namespace PdfSpec.Proofs

open PdfSpec
open PdfSpec.MicroUnits

/-- ISO 32000-2 §7.5.2 & §7.7.2: effective PDF version never downgrades below the file header. -/
theorem effective_version_ge_header (hdr : PdfVersion) (cat : Option PdfVersion) :
    hdr ≤ PdfVersion.effective hdr cat := by
  cases cat with
  | none =>
    exact Nat.le_refl hdr.toCode
  | some c =>
    change hdr.toCode ≤ (if hdr.toCode < c.toCode then c else hdr).toCode
    split <;> omega

/-- ISO 32000-2 §7.5.2 & §7.7.2: effective PDF version is monotonic in both header and catalog `/Version`. -/
theorem effective_version_monotonic (hdr : PdfVersion) (cat : PdfVersion) :
    (hdr ≤ PdfVersion.effective hdr (some cat)) ∧ (cat ≤ PdfVersion.effective hdr (some cat)) := by
  change (hdr.toCode ≤ (if hdr.toCode < cat.toCode then cat else hdr).toCode) ∧
         (cat.toCode ≤ (if hdr.toCode < cat.toCode then cat else hdr).toCode)
  split <;> omega

/-- `roundHalfEvenDiv 0 d = 0` for any denominator `d`. -/
theorem roundHalfEvenDiv_zero (d : Nat) : roundHalfEvenDiv 0 d = 0 := by
  unfold roundHalfEvenDiv
  split
  · rfl
  · simp

/-- Exact cancellation of `SCALE = 1000000` in `roundHalfEvenDiv`. -/
theorem roundHalfEvenDiv_scale_mul (x : Int) :
    roundHalfEvenDiv (1000000 * x) 1000000 = x := by
  unfold roundHalfEvenDiv
  have habs : (1000000 * x).natAbs = 1000000 * x.natAbs := Int.natAbs_mul 1000000 x
  have hdiv : (1000000 * x).natAbs / 1000000 = x.natAbs := by omega
  have hmod : (1000000 * x).natAbs % 1000000 = 0 := by omega
  simp only [hdiv, hmod, Nat.zero_mul]
  have hne : ((1000000 : Nat) == 0) = false := by decide
  have hgt : ¬ (0 > (1000000 : Nat)) := by decide
  have hlt : (0 < (1000000 : Nat)) := by decide
  simp only [hne, hgt, hlt, Bool.false_eq_true, ↓reduceIte]
  split <;> omega

/-- `AffineUm.identity` is a left identity under exact micro-unit matrix concatenation. -/
theorem affine_concat_identity_left (m : AffineUm) :
    AffineUm.concat AffineUm.identity m = m := by
  cases m with
  | mk a b c d e f =>
    unfold AffineUm.concat AffineUm.identity SCALE
    simp only [Int.zero_mul, Int.add_zero, Int.zero_add,
      roundHalfEvenDiv_zero, roundHalfEvenDiv_scale_mul]

end PdfSpec.Proofs
