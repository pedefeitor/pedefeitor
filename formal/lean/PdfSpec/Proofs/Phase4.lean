import PdfSpec.Arlington.Schema

namespace PdfSpec.Proofs

open PdfSpec
open PdfSpec.Object
open PdfSpec.Arlington

private theorem pdfVersion_v1_0_le (ver : PdfVersion) : PdfVersion.v1_0 ≤ ver := by
  cases ver <;> decide

/-- Phase 4: Exact soundness and decidability reflection between the executable Boolean
    Arlington dictionary validator `checkDictSchema` and the semantic universal predicate
    `DictConformsToSchema` across PDF 1.0..=2.0. -/
theorem arlington_check_decidable
    (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)
    (d : List (String × PdfObj)) :
    checkDictSchema schema ver rejectDeprecated d = true ↔
    DictConformsToSchema schema ver rejectDeprecated d := by
  unfold checkDictSchema DictConformsToSchema
  rw [Bool.and_eq_true, List.all_eq_true, List.all_eq_true]

/-- Phase 4: Version-gate & deprecation soundness for ANY generated Arlington PDF 1.0..=2.0
    schema: if `checkDictSchema` succeeds, every present key matching a rule satisfies
    `rule.sinceVersion ≤ ver`, and when `rejectDeprecated = true`, no deprecated key at or
    before `ver` can pass. -/
theorem arlington_version_gate_sound
    (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)
    (d : List (String × PdfObj)) (k : String) (v : PdfObj) (rule : KeyRule)
    (hok : checkDictSchema schema ver rejectDeprecated d = true)
    (hmem : (k, v) ∈ d)
    (hrule : findRule schema.rules k = some rule) :
    rule.sinceVersion ≤ ver ∧
    (rejectDeprecated = true →
      ∀ depVer, rule.deprecatedIn = some depVer → ver < depVer) := by
  have hconf := (arlington_check_decidable schema ver rejectDeprecated d).mp hok
  have hentry := hconf.1 (k, v) hmem
  unfold checkPresentEntry at hentry
  simp only [hrule] at hentry
  simp only [Bool.and_eq_true] at hentry
  have hallow : keyAllowedAtVersion rule ver rejectDeprecated = true := hentry.1.1.1
  unfold keyAllowedAtVersion at hallow
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hallow
  constructor
  · exact hallow.1
  · intro hrej depVer hdep
    have hdepGate := hallow.2
    rw [hrej, hdep] at hdepGate
    simp only [Bool.not_true, Bool.false_or, decide_eq_true_eq] at hdepGate
    exact hdepGate

/-- Phase 4: Required-key soundness for ANY generated Arlington PDF 1.0..=2.0 schema:
    every unconditionally required, non-inheritable key active at `ver` is guaranteed present
    whenever `checkDictSchema` accepts `d`. -/
theorem arlington_required_keys_present
    (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)
    (d : List (String × PdfObj)) (rule : KeyRule)
    (hok : checkDictSchema schema ver rejectDeprecated d = true)
    (hr : rule ∈ schema.rules)
    (hreq : rule.required = true)
    (hnoninh : rule.inheritable = false)
    (hver : rule.sinceVersion ≤ ver) :
    (dictGet d rule.key).isSome = true := by
  have hconf := (arlington_check_decidable schema ver rejectDeprecated d).mp hok
  have hchk := hconf.2 rule hr
  unfold checkRequiredRule at hchk
  have hcond : (rule.required && !rule.inheritable && decide (rule.sinceVersion ≤ ver)) = true := by
    simp [hreq, hnoninh, hver]
  rw [hcond] at hchk
  simpa using hchk

/-- Phase 4 concrete schema bridge: Any dictionary accepted by the generated Arlington
    `schemaCatalog` validator contains both required `/Type` and `/Pages` keys at every PDF
    version `1.0..=2.0`. -/
theorem arlington_catalog_required_bridge
    (ver : PdfVersion) (rejectDeprecated : Bool) (d : List (String × PdfObj))
    (hok : checkDictSchema schemaCatalog ver rejectDeprecated d = true) :
    (dictGet d "Type").isSome = true ∧ (dictGet d "Pages").isSome = true := by
  have htypeRule :
      { key := "Type", allowedTypes := [.name], sinceVersion := .v1_0, deprecatedIn := none,
        required := true, inheritable := false, mustBeIndirect := false, mustBeDirect := false,
        possibleNames := ["Catalog"] } ∈ schemaCatalog.rules := by
    exact List.Mem.head _
  have hpagesRule :
      { key := "Pages", allowedTypes := [.dictionary], sinceVersion := .v1_0, deprecatedIn := none,
        required := true, inheritable := false, mustBeIndirect := true, mustBeDirect := false,
        possibleNames := [] } ∈ schemaCatalog.rules := by
    exact List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
  constructor
  · exact arlington_required_keys_present schemaCatalog ver rejectDeprecated d _ hok
      htypeRule rfl rfl (pdfVersion_v1_0_le ver)
  · exact arlington_required_keys_present schemaCatalog ver rejectDeprecated d _ hok
      hpagesRule rfl rfl (pdfVersion_v1_0_le ver)

/-- Phase 4 concrete PDF 2.0 schema bridge: A page dictionary accepted by the generated
    Arlington `schemaPageObject` containing `/OutputIntents` MUST have effective version `≥ 2.0`. -/
theorem arlington_page_output_intents_requires_pdf20
    (ver : PdfVersion) (rejectDeprecated : Bool) (d : List (String × PdfObj)) (v : PdfObj)
    (hok : checkDictSchema schemaPageObject ver rejectDeprecated d = true)
    (hmem : ("OutputIntents", v) ∈ d) :
    PdfVersion.v2_0 ≤ ver := by
  have hrule :
      findRule schemaPageObject.rules "OutputIntents" =
        some { key := "OutputIntents", allowedTypes := [.array], sinceVersion := .v2_0,
               deprecatedIn := none, required := false, inheritable := false,
               mustBeIndirect := false, mustBeDirect := false, possibleNames := [] } := by
    rfl
  exact (arlington_version_gate_sound schemaPageObject ver rejectDeprecated d
    "OutputIntents" v _ hok hmem hrule).1

/-- Phase 4 concrete PDF 2.0 schema bridge: An `/ExtGState` dictionary accepted by the
    generated Arlington `schemaGraphicsStateParameter` containing `/UseBlackPtComp` MUST
    have effective version `≥ 2.0`. -/
theorem arlington_extgstate_blackptcomp_requires_pdf20
    (ver : PdfVersion) (rejectDeprecated : Bool) (d : List (String × PdfObj)) (v : PdfObj)
    (hok : checkDictSchema schemaGraphicsStateParameter ver rejectDeprecated d = true)
    (hmem : ("UseBlackPtComp", v) ∈ d) :
    PdfVersion.v2_0 ≤ ver := by
  have hrule :
      findRule schemaGraphicsStateParameter.rules "UseBlackPtComp" =
        some { key := "UseBlackPtComp", allowedTypes := [.name], sinceVersion := .v2_0,
               deprecatedIn := none, required := false, inheritable := false,
               mustBeIndirect := false, mustBeDirect := false,
               possibleNames := ["OFF", "ON", "Default"] } := by
    rfl
  exact (arlington_version_gate_sound schemaGraphicsStateParameter ver rejectDeprecated d
    "UseBlackPtComp" v _ hok hmem hrule).1

end PdfSpec.Proofs
