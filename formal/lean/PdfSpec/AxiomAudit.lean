import Lean
import PdfSpec.PinnedStatements

/-!
# Compile-Time Axiom Allowlist Audit (`AxiomAudit.lean`)

Inspects `Lean.collectAxioms` on every theorem in `PdfSpec.Pinned.auditedTheorems`.
Elaboration fails fatally if ANY theorem transitively depends on an axiom outside
Lean's three standard logical axioms: `propext`, `Classical.choice`, `Quot.sound`.
-/

namespace PdfSpec.AxiomAudit

open Lean Elab Command

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

#eval show CommandElabM Unit from do
  for thm in PdfSpec.Pinned.auditedTheorems do
    let env ← getEnv
    if !env.contains thm then
      throwError "AxiomAudit FATAL: pinned theorem '{thm}' not found in environment"
    let axioms ← liftCoreM (Lean.collectAxioms thm)
    for ax in axioms do
      if !allowedAxioms.contains ax then
        throwError "AxiomAudit FATAL: theorem '{thm}' depends on forbidden axiom '{ax}'"

end PdfSpec.AxiomAudit
