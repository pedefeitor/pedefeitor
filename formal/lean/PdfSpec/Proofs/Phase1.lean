import PdfSpec.Defs.Version
import PdfSpec.Defs.TextString
import PdfSpec.Defs.Object
import PdfSpec.Defs.Xref

namespace PdfSpec.Proofs

open PdfSpec
open PdfSpec.TextString
open PdfSpec.Object
open PdfSpec.Xref
open PdfSpec.OracleIr

/-- ISO 32000-2 §7.9.2.2: `0xEF 0xBB 0xBF` BOM selects UTF-8 iff `ver ≥ 2.0` (i.e. PDF 2.0),
    and falls back to `PDFDocEncoding` in PDF 1.0–1.7. -/
theorem utf8_bom_version_coherent (ver : PdfVersion) (rest : List UInt8) :
    detectTextEncoding ver (0xEF :: 0xBB :: 0xBF :: rest) =
      if PdfVersion.v2_0 ≤ ver then .utf8 else .pdfDocEncoding := by
  rfl

/-- Lossless 64-bit `XRefEntry` bit-packing roundtrip for all PDF 2.0 46-bit offsets (`< 2^46`),
    2-bit kinds (`< 4`), and 16-bit generation/index values (`< 2^16`). -/
theorem xref_pack_64bit_roundtrip (kind payload aux : Nat)
    (hk : kind < 4) (hp : payload < 2 ^ 46) (ha : aux < 2 ^ 16) :
    unpackXref64Kind (packXref64 kind payload aux) = kind ∧
    unpackXref64Payload (packXref64 kind payload aux) = payload ∧
    unpackXref64Aux (packXref64 kind payload aux) = aux := by
  unfold packXref64 unpackXref64Kind unpackXref64Payload unpackXref64Aux
  have hkm : kind % 4 = kind := Nat.mod_eq_of_lt hk
  have hpm : payload % 2 ^ 46 = payload := Nat.mod_eq_of_lt hp
  have ham : aux % 2 ^ 16 = aux := Nat.mod_eq_of_lt ha
  simp only [hkm, hpm, ham]
  refine ⟨?_, ?_, ?_⟩ <;> omega

/-- General fuel bound: `parseXrefChainBounded` never executes more than `fuel` steps. -/
theorem parse_xref_chain_bounded_steps (buf : ByteArray) (ver : PdfVersion) (fuel : Nat)
    (pending visited : List Nat) (st : XrefState) :
    (parseXrefChainBounded buf ver fuel pending visited st).steps ≤ fuel := by
  induction fuel generalizing pending visited st with
  | zero =>
    cases pending <;> simp only [parseXrefChainBounded, Nat.le_refl]
  | succ fuel' ih =>
    cases pending with
    | nil => simp only [parseXrefChainBounded, Nat.zero_le]
    | cons off rest =>
      unfold parseXrefChainBounded
      by_cases hv : visited.contains off
      · simp only [hv, ↓reduceIte]
        omega
      · simp only [hv, Bool.false_eq_true, ↓reduceIte]
        cases parseXrefSectionAt buf ver off st with
        | error e =>
          simp only []
          omega
        | ok pair =>
          rcases pair with ⟨st', newOffs⟩
          have hsub := ih (newOffs ++ rest) (off :: visited) st'
          dsimp only
          omega

/-- Phase 1 Core Theorem 1a: `parseXrefChain` terminates in at most `buf.size + 1` steps. -/
theorem parse_xref_chain_terminates (buf : ByteArray) (ver : PdfVersion) (startxref : Nat) :
    (parseXrefChain buf ver startxref).steps ≤ buf.size + 1 := by
  exact parse_xref_chain_bounded_steps buf ver (buf.size + 1) [startxref] [] {}

/-- Phase 1 Core Theorem 1b: Revisiting any byte offset in `visited` immediately rejects with `.xrefCycle`. -/
theorem parse_xref_chain_rejects_cycle (buf : ByteArray) (ver : PdfVersion) (fuel : Nat)
    (off : Nat) (rest visited : List Nat) (st : XrefState)
    (hvis : visited.contains off = true) :
    (parseXrefChainBounded buf ver (fuel + 1) (off :: rest) visited st).result =
      .error .xrefCycle := by
  simp only [parseXrefChainBounded, hvis, ↓reduceIte]

/-- Phase 1 Core Theorem 2a: Newest revision defining `obj` (including `.free`) always wins
    over all older revisions. -/
theorem incremental_newest_wins (newer : XrefRevision) (older : List XrefRevision)
    (obj : Nat) (entry : XrefEntryVal)
    (hnew : lookupInRevision newer obj = some entry) :
    lookupRevisionsNewestFirst (newer :: older) obj = some entry := by
  simp only [lookupRevisionsNewestFirst, hnew]

/-- Phase 1 Core Theorem 2b: If a newer revision does not mention `obj`, lookup transparently
    falls back to older revisions. -/
theorem incremental_fallback_older (newer : XrefRevision) (older : List XrefRevision)
    (obj : Nat) (hmiss : lookupInRevision newer obj = none) :
    lookupRevisionsNewestFirst (newer :: older) obj = lookupRevisionsNewestFirst older obj := by
  simp only [lookupRevisionsNewestFirst, hmiss]

/-- Phase 1 Core Theorem 3: Dereferencing a cyclic indirect reference (`id ∈ visited`) terminates
    immediately and rejects with `.error .indirectRefCycle`. -/
theorem resolve_indirect_acyclic (loadObj : Nat → Except ErrorCategory PdfObj)
    (fuel : Nat) (visited : List Nat) (id gen : Nat)
    (hvis : visited.contains id = true) :
    resolveIndirectBounded loadObj (fuel + 1) visited (.ref id gen) =
      .error .indirectRefCycle := by
  simp only [resolveIndirectBounded, hvis, ↓reduceIte]

/-- Phase 1 Core Theorem 4: Any stream slice accepted by `locateStreamEndStrict` satisfies
    `offset + length ≤ buf.size`. -/
theorem stream_slice_in_bounds (buf : ByteArray) (dataStart declaredLen off len : Nat)
    (hok : locateStreamEndStrict buf dataStart declaredLen = .ok (off, len)) :
    off = dataStart ∧ len = declaredLen ∧ off + len ≤ buf.size := by
  unfold locateStreamEndStrict at hok
  by_cases hgt : dataStart + declaredLen > buf.size
  · simp only [hgt, ↓reduceIte] at hok
    cases hok
  · simp only [hgt, ↓reduceIte] at hok
    generalize hafter :
      (if (decide (dataStart + declaredLen < buf.size) && buf.get! (dataStart + declaredLen) == 13) = true then
         if (decide (dataStart + declaredLen + 1 < buf.size) && buf.get! (dataStart + declaredLen + 1) == 10) = true then
           dataStart + declaredLen + 2
         else dataStart + declaredLen + 1
       else if (decide (dataStart + declaredLen < buf.size) && buf.get! (dataStart + declaredLen) == 10) = true then
         dataStart + declaredLen + 1
       else dataStart + declaredLen) = after at hok
    split at hok
    · split at hok
      · cases hok
      · cases hok
        exact ⟨rfl, rfl, Nat.le_of_not_lt hgt⟩
    · cases hok

end PdfSpec.Proofs
