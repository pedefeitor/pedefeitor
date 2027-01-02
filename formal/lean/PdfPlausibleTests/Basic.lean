import Plausible
import PdfSpec.Defs.Version
import PdfSpec.Defs.MicroUnits
import PdfSpec.Defs.Xref
import PdfSpec.Defs.Trees
import PdfSpec.Defs.ContentStream
import PdfSpec.Arlington.Schema

namespace PdfPlausibleTests

open PdfSpec
open PdfSpec.MicroUnits
open PdfSpec.Xref
open PdfSpec.Trees
open PdfSpec.ContentStream
open PdfSpec.Arlington

-- Counterexample-first property checks via Plausible (outside PdfSpec/).
#eval Plausible.Testable.check (∀ (d : Nat), roundHalfEvenDiv 0 d = 0)
#eval Plausible.Testable.check (∀ (n : Int), roundHalfEvenDiv (n * 1000000) 1000000 = n)
#eval Plausible.Testable.check (∀ (k p a : Nat),
  let kind := k % 4
  let payload := p % (2 ^ 20)
  let aux := a % (2 ^ 16)
  unpackXref64Kind (packXref64 kind payload aux) = kind ∧
  unpackXref64Payload (packXref64 kind payload aux) = payload ∧
  unpackXref64Aux (packXref64 kind payload aux) = aux)
#eval Plausible.Testable.check (∀ (anc : List (Option Nat)) (x : Nat) (n : Nat),
  resolveNearestAttr (anc ++ [some x] ++ List.replicate (n % 8) none) = some x)
#eval Plausible.Testable.check (∀ (x y : Int),
  (match runOps .v2_0 [] 8 {} [.q, .cm { a := 1000000, b := 0, c := 0, d := 1000000, e := x, f := y }, .Q] with
   | .ok st' => (st'.gs == {}) && st'.gsStack.isEmpty
   | .error _ => false) = true)
#eval Plausible.Testable.check (∀ (rej : Bool),
  checkDictSchema schemaPageObject .v1_7 rej
    [("Type", .name "Page"), ("OutputIntents", .array [])] = false)
#eval Plausible.Testable.check (∀ (rej : Bool),
  checkDictSchema schemaPageObject .v2_0 rej
    [("Type", .name "Page"), ("OutputIntents", .array [])] = true)

end PdfPlausibleTests
