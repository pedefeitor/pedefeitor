import PdfSpec.Defs.Trees

namespace PdfSpec.Proofs

open PdfSpec
open PdfSpec.Object
open PdfSpec.OracleIr
open PdfSpec.Trees

/-- Phase 2: Encountering a previously visited node in `/Pages` immediately rejects with
    `IndirectRefCycle` on the next step. -/
theorem page_tree_rejects_cycle
    (getKids : Nat → Except ErrorCategory (Option (List Nat)))
    (fuel : Nat) (visited : List Nat) (nodeId : Nat)
    (h : visited.contains nodeId = true) :
    walkPageIdsBounded getKids (fuel + 1) visited nodeId = .error .indirectRefCycle := by
  simp_all [walkPageIdsBounded]

private theorem contains_tail_false_of_cons_false {a p : Nat} {xs : List Nat}
    (h : (a :: xs).contains p = false) : xs.contains p = false := by
  simp at h
  simp [h.2]

/-- Phase 2: Any page list emitted by `walkPageIdsBounded` is strictly disjoint from the
    ancestor `visited` set (proving acyclic traversal termination over finite fuel). -/
theorem page_tree_acyclic_terminates
    (getKids : Nat → Except ErrorCategory (Option (List Nat)))
    (fuel : Nat) (visited : List Nat) (nodeId : Nat) (pages : List Nat)
    (hok : walkPageIdsBounded getKids fuel visited nodeId = .ok pages) :
    ∀ p, p ∈ pages → visited.contains p = false := by
  induction fuel generalizing visited nodeId pages with
  | zero =>
    simp [walkPageIdsBounded] at hok
  | succ fuel' ih =>
    unfold walkPageIdsBounded at hok
    cases hvis : visited.contains nodeId with
    | true =>
      rw [hvis] at hok
      simp at hok
    | false =>
      rw [hvis] at hok
      simp at hok
      cases hkids : getKids nodeId with
      | error e =>
        rw [hkids] at hok
        simp at hok
      | ok res =>
        cases res with
        | none =>
          rw [hkids] at hok
          simp at hok
          subst hok
          intro p hp
          simp at hp
          subst hp
          exact hvis
        | some kids =>
          rw [hkids] at hok
          simp at hok
          have hwalk : ∀ (ks : List Nat) (ps : List Nat),
              walkPageIdsBounded.walkKids getKids fuel' (nodeId :: visited) ks = .ok ps →
              ∀ p, p ∈ ps → (nodeId :: visited).contains p = false := by
            intro ks
            induction ks with
            | nil =>
              intro ps hps
              simp [walkPageIdsBounded.walkKids] at hps
              subst hps
              intro p hp
              simp at hp
            | cons k ks' ihks =>
              intro ps hps
              unfold walkPageIdsBounded.walkKids at hps
              cases hk : walkPageIdsBounded getKids fuel' (nodeId :: visited) k with
              | error e =>
                simp [hk] at hps
              | ok ps1 =>
                simp [hk] at hps
                cases hks : walkPageIdsBounded.walkKids getKids fuel' (nodeId :: visited) ks' with
                | error e =>
                  simp [hks] at hps
                | ok ps2 =>
                  simp [hks] at hps
                  subst hps
                  intro p hp
                  rw [List.mem_append] at hp
                  cases hp with
                  | inl hp1 => exact ih (nodeId :: visited) k ps1 hk p hp1
                  | inr hp2 => exact ihks ps2 hks p hp2
          intro p hp
          exact contains_tail_false_of_cons_false (hwalk kids pages hok p hp)

private theorem foldl_override_all_none {α : Type} (xs : List (Option α)) (acc : Option α)
    (h : ∀ v, v ∈ xs → v = none) :
    xs.foldl (fun a v => match v with | some x => some x | none => a) acc = acc := by
  induction xs generalizing acc with
  | nil => rfl
  | cons y ys ih =>
    have hy : y = none := h y (by simp)
    subst hy
    exact ih acc (fun v hv => h v (by simp [hv]))

/-- Phase 2: Nearest-ancestor page attribute inheritance (§7.7.3.4) is deterministic:
    the closest specified value along the root-to-leaf path overrides all earlier ancestors
    and propagates unchanged across any trailing `none` descendants. -/
theorem page_attr_inheritance_deterministic {α : Type}
    (ancestors trailing : List (Option α)) (x : α)
    (htrail : ∀ v, v ∈ trailing → v = none) :
    resolveNearestAttr (ancestors ++ [some x] ++ trailing) = some x := by
  unfold resolveNearestAttr
  rw [List.foldl_append, List.foldl_append]
  simp only [List.foldl]
  exact foldl_override_all_none trailing (some x) htrail

/-- Phase 2: If no node along the root-to-leaf path specifies an attribute, inheritance
    yields `none`. -/
theorem page_attr_all_none {α : Type} (pathVals : List (Option α))
    (h : ∀ v, v ∈ pathVals → v = none) :
    resolveNearestAttr pathVals = none :=
  foldl_override_all_none pathVals none h

private theorem assocLookupInt_append (xs ys : List (Int × PdfObj)) (key : Int) :
    assocLookupInt (xs ++ ys) key =
      match assocLookupInt xs key with
      | some v => some v
      | none => assocLookupInt ys key := by
  induction xs with
  | nil => simp [assocLookupInt]
  | cons hd tl ih =>
    cases hd with
    | mk k v =>
      by_cases hk : (k == key) = true
      · simp [assocLookupInt, hk]
      · have hkf : (k == key) = false := by cases h : (k == key) <;> simp_all
        simp [assocLookupInt, hkf, ih]

private theorem assocLookupInt_some_mem (xs : List (Int × PdfObj)) (key : Int) (v : PdfObj)
    (h : assocLookupInt xs key = some v) : (key, v) ∈ xs := by
  induction xs with
  | nil => simp [assocLookupInt] at h
  | cons hd tl ih =>
    cases hd with
    | mk k w =>
      unfold assocLookupInt at h
      by_cases hk : (k == key) = true
      · simp [hk] at h
        have hkeq : k = key := beq_iff_eq.mp hk
        subst hkeq
        subst h
        exact List.mem_cons_self
      · have hkf : (k == key) = false := by cases h0 : (k == key) <;> simp_all
        simp [hkf] at h
        exact List.mem_cons_of_mem (k, w) (ih h)

private theorem assocLookupInt_none_of_not_mem (xs : List (Int × PdfObj)) (key : Int)
    (h : ∀ v, (key, v) ∉ xs) : assocLookupInt xs key = none := by
  cases hres : assocLookupInt xs key with
  | none => rfl
  | some v =>
    exact absurd (assocLookupInt_some_mem xs key v hres) (h v)

private theorem searchKids_sound (ks : List NumberTreeNode) (key : Int)
    (hvalid : NumberTreeNode.validLimits.validKids ks) :
    NumberTreeNode.intervalLookup.searchKids ks key =
      assocLookupInt (NumberTreeNode.flatten.flattenList ks) key := by
  cases ks with
  | nil =>
    simp [NumberTreeNode.intervalLookup.searchKids, NumberTreeNode.flatten.flattenList, assocLookupInt]
  | cons k rest =>
    simp only [NumberTreeNode.validLimits.validKids] at hvalid
    rcases hvalid with ⟨hk, hrest, hdisj⟩
    have ihRest := searchKids_sound rest key hrest
    simp only [NumberTreeNode.flatten.flattenList]
    rw [assocLookupInt_append]
    cases k with
    | leaf lim entries =>
      cases lim with
      | none =>
        simp only [NumberTreeNode.intervalLookup.searchKids, NumberTreeNode.flatten, ihRest]
        rfl
      | some p =>
        cases p with
        | mk lo hi =>
          simp only [NumberTreeNode.intervalLookup.searchKids, NumberTreeNode.flatten]
          simp only [NumberTreeNode.validLimits] at hk
          simp only [NumberTreeNode.validLimits.kidBounds] at hdisj
          by_cases hcond : (decide (lo ≤ key) && decide (key ≤ hi)) = true
          · have hin : lo ≤ key ∧ key ≤ hi := by
              simp [Bool.and_eq_true] at hcond
              exact hcond
            have hnoneRest : assocLookupInt (NumberTreeNode.flatten.flattenList rest) key = none :=
              assocLookupInt_none_of_not_mem _ key (fun v hmem => hdisj key v hmem hin)
            simp only [hcond, ite_true, hnoneRest]
            cases assocLookupInt entries key <;> rfl
          · have hcondf : (decide (lo ≤ key) && decide (key ≤ hi)) = false := by
              cases h0 : (decide (lo ≤ key) && decide (key ≤ hi)) <;> simp_all
            have hnotIn : ¬ (lo ≤ key ∧ key ≤ hi) := by
              intro ⟨h1, h2⟩
              apply hcond
              simp [h1, h2]
            have hnoneK : assocLookupInt entries key = none :=
              assocLookupInt_none_of_not_mem _ key (fun v hmem => hnotIn (hk.2 key v hmem))
            simp only [hcondf, Bool.false_eq_true, ite_false, hnoneK, ihRest]
    | branch lim subKids =>
      cases lim with
      | none =>
        simp only [NumberTreeNode.validLimits] at hk
        have ihSub := searchKids_sound subKids key hk.1
        simp only [NumberTreeNode.intervalLookup.searchKids, NumberTreeNode.flatten, ihSub, ihRest]
        rfl
      | some p =>
        cases p with
        | mk lo hi =>
          simp only [NumberTreeNode.intervalLookup.searchKids, NumberTreeNode.flatten]
          simp only [NumberTreeNode.validLimits] at hk
          simp only [NumberTreeNode.validLimits.kidBounds] at hdisj
          have ihSub := searchKids_sound subKids key hk.1
          by_cases hcond : (decide (lo ≤ key) && decide (key ≤ hi)) = true
          · have hin : lo ≤ key ∧ key ≤ hi := by
              simp [Bool.and_eq_true] at hcond
              exact hcond
            have hnoneRest : assocLookupInt (NumberTreeNode.flatten.flattenList rest) key = none :=
              assocLookupInt_none_of_not_mem _ key (fun v hmem => hdisj key v hmem hin)
            simp only [hcond, ite_true, ihSub, hnoneRest]
            cases assocLookupInt (NumberTreeNode.flatten.flattenList subKids) key <;> rfl
          · have hcondf : (decide (lo ≤ key) && decide (key ≤ hi)) = false := by
              cases h0 : (decide (lo ≤ key) && decide (key ≤ hi)) <;> simp_all
            have hnotIn : ¬ (lo ≤ key ∧ key ≤ hi) := by
              intro ⟨h1, h2⟩
              apply hcond
              simp [h1, h2]
            have hnoneK : assocLookupInt (NumberTreeNode.flatten.flattenList subKids) key = none :=
              assocLookupInt_none_of_not_mem _ key (fun v hmem => hnotIn (hk.2.2 key v hmem))
            simp only [hcondf, Bool.false_eq_true, ite_false, hnoneK, ihRest]
termination_by sizeOf ks

/-- Phase 2: Interval-guided `/Limits` lookup on any valid `NumberTreeNode` (§7.9.6) is
    provably equivalent to a full linear scan over the flattened tree entries. -/
theorem tree_lookup_sound (t : NumberTreeNode) (key : Int) (hvalid : t.validLimits) :
    t.intervalLookup key = assocLookupInt t.flatten key := by
  cases t with
  | leaf lim entries =>
    rfl
  | branch lim kids =>
    unfold NumberTreeNode.intervalLookup NumberTreeNode.flatten
    unfold NumberTreeNode.validLimits at hvalid
    exact searchKids_sound kids key hvalid.1

end PdfSpec.Proofs
