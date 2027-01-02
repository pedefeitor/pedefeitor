import PdfSpec.Proofs.Version
import PdfSpec.Proofs.Phase1
import PdfSpec.Proofs.Phase2
import PdfSpec.Proofs.Phase3
import PdfSpec.Proofs.Phase4

/-!
# Pinned Theorem Statements (`PinnedStatements.lean`)

Every theorem exported across phases MUST appear here with its exact type signature.
`scripts/verify_gates.sh` verifies the SHA-256 hash of this file against
`scripts/pinned_statements.sha256` and audits every listed theorem in `AxiomAudit.lean`.
-/

namespace PdfSpec.Pinned

open PdfSpec
open PdfSpec.MicroUnits
open PdfSpec.TextString
open PdfSpec.Object
open PdfSpec.Xref
open PdfSpec.Trees
open PdfSpec.ContentStream
open PdfSpec.Arlington
open PdfSpec.OracleIr

-- Phase 0 pinned foundational theorems
#check (@PdfSpec.Proofs.effective_version_ge_header :
  ∀ (hdr : PdfVersion) (cat : Option PdfVersion),
    hdr ≤ PdfVersion.effective hdr cat)

#check (@PdfSpec.Proofs.effective_version_monotonic :
  ∀ (hdr : PdfVersion) (cat : PdfVersion),
    (hdr ≤ PdfVersion.effective hdr (some cat)) ∧ (cat ≤ PdfVersion.effective hdr (some cat)))

#check (@PdfSpec.Proofs.roundHalfEvenDiv_zero :
  ∀ (d : Nat), roundHalfEvenDiv 0 d = 0)

#check (@PdfSpec.Proofs.affine_concat_identity_left :
  ∀ (m : AffineUm), AffineUm.concat AffineUm.identity m = m)

-- Phase 1 pinned theorems (ISO 32000-1 & ISO 32000-2: UTF-8, 64-bit XRef, /Prev cycles, newest-wins, indirect cycles, stream bounds)
#check (@PdfSpec.Proofs.utf8_bom_version_coherent :
  ∀ (ver : PdfVersion) (rest : List UInt8),
    detectTextEncoding ver (0xEF :: 0xBB :: 0xBF :: rest) =
      if PdfVersion.v2_0 ≤ ver then .utf8 else .pdfDocEncoding)

#check (@PdfSpec.Proofs.xref_pack_64bit_roundtrip :
  ∀ (kind payload aux : Nat),
    kind < 4 → payload < 2 ^ 46 → aux < 2 ^ 16 →
    unpackXref64Kind (packXref64 kind payload aux) = kind ∧
    unpackXref64Payload (packXref64 kind payload aux) = payload ∧
    unpackXref64Aux (packXref64 kind payload aux) = aux)

#check (@PdfSpec.Proofs.parse_xref_chain_terminates :
  ∀ (buf : ByteArray) (ver : PdfVersion) (startxref : Nat),
    (parseXrefChain buf ver startxref).steps ≤ buf.size + 1)

#check (@PdfSpec.Proofs.parse_xref_chain_rejects_cycle :
  ∀ (buf : ByteArray) (ver : PdfVersion) (fuel off : Nat) (rest visited : List Nat) (st : XrefState),
    visited.contains off = true →
    (parseXrefChainBounded buf ver (fuel + 1) (off :: rest) visited st).result = .error .xrefCycle)

#check (@PdfSpec.Proofs.incremental_newest_wins :
  ∀ (newer : XrefRevision) (older : List XrefRevision) (obj : Nat) (entry : XrefEntryVal),
    lookupInRevision newer obj = some entry →
    lookupRevisionsNewestFirst (newer :: older) obj = some entry)

#check (@PdfSpec.Proofs.incremental_fallback_older :
  ∀ (newer : XrefRevision) (older : List XrefRevision) (obj : Nat),
    lookupInRevision newer obj = none →
    lookupRevisionsNewestFirst (newer :: older) obj = lookupRevisionsNewestFirst older obj)

#check (@PdfSpec.Proofs.resolve_indirect_acyclic :
  ∀ (loadObj : Nat → Except ErrorCategory PdfObj) (fuel : Nat) (visited : List Nat) (id gen : Nat),
    visited.contains id = true →
    resolveIndirectBounded loadObj (fuel + 1) visited (.ref id gen) = .error .indirectRefCycle)

#check (@PdfSpec.Proofs.stream_slice_in_bounds :
  ∀ (buf : ByteArray) (dataStart declaredLen off len : Nat),
    locateStreamEndStrict buf dataStart declaredLen = .ok (off, len) →
    off = dataStart ∧ len = declaredLen ∧ off + len ≤ buf.size)

-- Phase 2 pinned theorems (Page Tree acyclicity & inheritance, Name/Number Tree /Limits lookup soundness)
#check (@PdfSpec.Proofs.page_tree_rejects_cycle :
  ∀ (getKids : Nat → Except ErrorCategory (Option (List Nat)))
    (fuel : Nat) (visited : List Nat) (nodeId : Nat),
    visited.contains nodeId = true →
    walkPageIdsBounded getKids (fuel + 1) visited nodeId = .error .indirectRefCycle)

#check (@PdfSpec.Proofs.page_tree_acyclic_terminates :
  ∀ (getKids : Nat → Except ErrorCategory (Option (List Nat)))
    (fuel : Nat) (visited : List Nat) (nodeId : Nat) (pages : List Nat),
    walkPageIdsBounded getKids fuel visited nodeId = .ok pages →
    ∀ p, p ∈ pages → visited.contains p = false)

#check (@PdfSpec.Proofs.page_attr_inheritance_deterministic :
  ∀ {α : Type} (ancestors trailing : List (Option α)) (x : α),
    (∀ v, v ∈ trailing → v = none) →
    resolveNearestAttr (ancestors ++ [some x] ++ trailing) = some x)

#check (@PdfSpec.Proofs.page_attr_all_none :
  ∀ {α : Type} (pathVals : List (Option α)),
    (∀ v, v ∈ pathVals → v = none) →
    resolveNearestAttr pathVals = none)

#check (@PdfSpec.Proofs.tree_lookup_sound :
  ∀ (t : NumberTreeNode) (key : Int),
    t.validLimits →
    t.intervalLookup key = assocLookupInt t.flatten key)

-- Phase 3 pinned theorems (ISO 32000-1 & ISO 32000-2 Content-Stream Figure 9 Automaton & Graphics Stack Isolation)
#check (@PdfSpec.Proofs.graphics_stack_isolation :
  ∀ (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (sub : List CsOp) (st st' : CsState),
    qsBalanced sub 0 →
    runOps ver extGs maxDepth st (.q :: (sub ++ [.Q])) = .ok st' →
    st'.gs = st.gs ∧
    st'.gs.ctmUm = st.gs.ctmUm ∧
    st'.gs.clipDepth = st.gs.clipDepth ∧
    st'.gs.useBlackPtComp = st.gs.useBlackPtComp ∧
    st'.gs.htOriginUm = st.gs.htOriginUm ∧
    st'.gsStack = st.gsStack)

#check (@PdfSpec.Proofs.automaton_transitions_legal :
  ∀ (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (ops : List CsOp) (dispList : List DisplayOpIr),
    runStreamFinal ver extGs maxDepth ops = .ok dispList →
    ∃ tr : List (Fig9State × DisplayOpIr × Fig9State),
      traceChain .pageDescription tr .pageDescription ∧
      traceLegal tr ∧
      tr.map (fun t => t.2.1) = dispList)

#check (@PdfSpec.Proofs.bmc_in_path_requires_pdf20 :
  ∀ (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (st st' : CsState),
    st.fig9 = .pathObject →
    stepOp ver extGs maxDepth st .bmc = .ok st' →
    PdfVersion.v2_0 ≤ ver)

-- Phase 4 pinned theorems (Arlington PDF 1.0..=2.0 Schema Codegen Soundness & Decidability Bridges)
#check (@PdfSpec.Proofs.arlington_check_decidable :
  ∀ (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)
    (d : List (String × PdfObj)),
    checkDictSchema schema ver rejectDeprecated d = true ↔
    DictConformsToSchema schema ver rejectDeprecated d)

#check (@PdfSpec.Proofs.arlington_version_gate_sound :
  ∀ (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)
    (d : List (String × PdfObj)) (k : String) (v : PdfObj) (rule : KeyRule),
    checkDictSchema schema ver rejectDeprecated d = true →
    (k, v) ∈ d →
    findRule schema.rules k = some rule →
    rule.sinceVersion ≤ ver ∧
    (rejectDeprecated = true →
      ∀ depVer, rule.deprecatedIn = some depVer → ver < depVer))

#check (@PdfSpec.Proofs.arlington_required_keys_present :
  ∀ (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)
    (d : List (String × PdfObj)) (rule : KeyRule),
    checkDictSchema schema ver rejectDeprecated d = true →
    rule ∈ schema.rules →
    rule.required = true →
    rule.inheritable = false →
    rule.sinceVersion ≤ ver →
    (dictGet d rule.key).isSome = true)

#check (@PdfSpec.Proofs.arlington_catalog_required_bridge :
  ∀ (ver : PdfVersion) (rejectDeprecated : Bool) (d : List (String × PdfObj)),
    checkDictSchema schemaCatalog ver rejectDeprecated d = true →
    (dictGet d "Type").isSome = true ∧ (dictGet d "Pages").isSome = true)

#check (@PdfSpec.Proofs.arlington_page_output_intents_requires_pdf20 :
  ∀ (ver : PdfVersion) (rejectDeprecated : Bool) (d : List (String × PdfObj)) (v : PdfObj),
    checkDictSchema schemaPageObject ver rejectDeprecated d = true →
    ("OutputIntents", v) ∈ d →
    PdfVersion.v2_0 ≤ ver)

#check (@PdfSpec.Proofs.arlington_extgstate_blackptcomp_requires_pdf20 :
  ∀ (ver : PdfVersion) (rejectDeprecated : Bool) (d : List (String × PdfObj)) (v : PdfObj),
    checkDictSchema schemaGraphicsStateParameter ver rejectDeprecated d = true →
    ("UseBlackPtComp", v) ∈ d →
    PdfVersion.v2_0 ≤ ver)

/-- List of all pinned theorem names audited by `PdfSpec/AxiomAudit.lean`. -/
def auditedTheorems : List Lean.Name := [
  `PdfSpec.Proofs.effective_version_ge_header,
  `PdfSpec.Proofs.effective_version_monotonic,
  `PdfSpec.Proofs.roundHalfEvenDiv_zero,
  `PdfSpec.Proofs.affine_concat_identity_left,
  `PdfSpec.Proofs.utf8_bom_version_coherent,
  `PdfSpec.Proofs.xref_pack_64bit_roundtrip,
  `PdfSpec.Proofs.parse_xref_chain_terminates,
  `PdfSpec.Proofs.parse_xref_chain_rejects_cycle,
  `PdfSpec.Proofs.incremental_newest_wins,
  `PdfSpec.Proofs.incremental_fallback_older,
  `PdfSpec.Proofs.resolve_indirect_acyclic,
  `PdfSpec.Proofs.stream_slice_in_bounds,
  `PdfSpec.Proofs.page_tree_rejects_cycle,
  `PdfSpec.Proofs.page_tree_acyclic_terminates,
  `PdfSpec.Proofs.page_attr_inheritance_deterministic,
  `PdfSpec.Proofs.page_attr_all_none,
  `PdfSpec.Proofs.tree_lookup_sound,
  `PdfSpec.Proofs.graphics_stack_isolation,
  `PdfSpec.Proofs.automaton_transitions_legal,
  `PdfSpec.Proofs.bmc_in_path_requires_pdf20,
  `PdfSpec.Proofs.arlington_check_decidable,
  `PdfSpec.Proofs.arlington_version_gate_sound,
  `PdfSpec.Proofs.arlington_required_keys_present,
  `PdfSpec.Proofs.arlington_catalog_required_bridge,
  `PdfSpec.Proofs.arlington_page_output_intents_requires_pdf20,
  `PdfSpec.Proofs.arlington_extgstate_blackptcomp_requires_pdf20
]

end PdfSpec.Pinned
