import PdfSpec.Defs.ContentStream

namespace PdfSpec.Proofs

open PdfSpec
open PdfSpec.MicroUnits
open PdfSpec.OracleIr
open PdfSpec.ContentStream

@[local simp] private theorem fig9_beq_true (a b : Fig9State) :
    (a == b) = true ↔ a = b := by
  cases a <;> cases b <;> decide

@[local simp] private theorem fig9_bne_true (a b : Fig9State) :
    (a != b) = true ↔ a ≠ b := by
  cases a <;> cases b <;> decide

private theorem runOps_append
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (ops1 ops2 : List CsOp) (st st' : CsState) :
    runOps ver extGs maxDepth st (ops1 ++ ops2) = .ok st' ↔
    ∃ stMid, runOps ver extGs maxDepth st ops1 = .ok stMid ∧
             runOps ver extGs maxDepth stMid ops2 = .ok st' := by
  induction ops1 generalizing st with
  | nil =>
    simp [runOps]
  | cons op rest ih =>
    simp only [List.cons_append, runOps]
    cases hstep : stepOp ver extGs maxDepth st op with
    | error e =>
      simp
    | ok st1 =>
      simp only
      exact ih st1

private theorem stepOp_non_qQ_preserves_gsStack
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (st st' : CsState) (op : CsOp)
    (hq : op ≠ .q) (hQ : op ≠ .Q)
    (hstep : stepOp ver extGs maxDepth st op = .ok st') :
    st'.gsStack = st.gsStack := by
  cases op with
  | q => exact absurd rfl hq
  | Q => exact absurd rfl hQ
  | gs nm =>
    simp only [stepOp] at hstep
    split at hstep
    · cases hstep
    · cases hfind : extGs.find? (fun e => e.name == nm) with
      | none =>
        rw [hfind] at hstep
        cases hstep
        rfl
      | some e =>
        rw [hfind] at hstep
        cases hstep
        rfl
  | bmc =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    · subst hstep; rfl
    · split at hstep
      · cases hstep; rfl
      · cases hstep
    · subst hstep; rfl
  | cm _ | m _ _ | l _ _ | c _ _ _ _ _ _ | vy | h | re _ _ _ _ | W | WStar
  | n | S | s | f | fStar | B | BStar | b | bStar | BT | ET | emc
  | genGsOrColor | textState | textShow | pageOnly =>
    simp only [stepOp] at hstep
    split at hstep
    · cases hstep
    · cases hstep
      rfl

/-- Helper: Any `q`/`Q`-balanced operator sequence preserves the outer graphics state stack
    beneath its local nesting frames. -/
private theorem runOps_preserves_stack_suffix
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (ops : List CsOp) (st st' : CsState) (localStk outer : List GsFrame)
    (hstk : st.gsStack = localStk ++ outer)
    (hbal : qsBalanced ops localStk.length)
    (hrun : runOps ver extGs maxDepth st ops = .ok st') :
    st'.gsStack = outer := by
  induction ops generalizing st localStk with
  | nil =>
    simp only [qsBalanced] at hbal
    have hloc : localStk = [] := List.eq_nil_of_length_eq_zero hbal
    subst hloc
    simp only [runOps, Except.ok.injEq] at hrun
    subst hrun
    simpa using hstk
  | cons op rest ih =>
    simp only [runOps] at hrun
    cases hstep : stepOp ver extGs maxDepth st op with
    | error e =>
      rw [hstep] at hrun
      cases hrun
    | ok st1 =>
      rw [hstep] at hrun
      cases op with
      | q =>
        simp only [stepOp] at hstep
        split at hstep
        · cases hstep
        · split at hstep
          · cases hstep
          · cases hstep
            simp only [qsBalanced] at hbal
            exact ih _ (st.gs :: localStk) (by simp [hstk]) hbal hrun
      | Q =>
        cases localStk with
        | nil =>
          exact False.elim hbal
        | cons hd tl =>
          simp only [stepOp] at hstep
          split at hstep
          · cases hstep
          · simp only [hstk, List.cons_append] at hstep
            cases hstep
            simp only [List.length_cons, qsBalanced] at hbal
            exact ih _ tl rfl hbal hrun
      | cm _ | gs _ | m _ _ | l _ _ | c _ _ _ _ _ _ | vy | h | re _ _ _ _ | W | WStar
      | n | S | s | f | fStar | B | BStar | b | bStar | BT | ET | bmc | emc
      | genGsOrColor | textState | textShow | pageOnly =>
        have hkeep := stepOp_non_qQ_preserves_gsStack ver extGs maxDepth st st1 _
          (by intro h; cases h) (by intro h; cases h) hstep
        simp only [qsBalanced] at hbal
        exact ih st1 localStk (hkeep.trans hstk) hbal hrun

/-- Phase 3: Executing any balanced `q ... sub ... Q` block restores the entire `GsFrame`
    (including `ctmUm`, `clipDepth`, PDF 2.0 `useBlackPtComp`, and PDF 2.0 `htOriginUm`)
    as well as the outer `gsStack` identically. -/
theorem graphics_stack_isolation
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (sub : List CsOp) (st st' : CsState)
    (hbal : qsBalanced sub 0)
    (hrun : runOps ver extGs maxDepth st (.q :: (sub ++ [.Q])) = .ok st') :
    st'.gs = st.gs ∧
    st'.gs.ctmUm = st.gs.ctmUm ∧
    st'.gs.clipDepth = st.gs.clipDepth ∧
    st'.gs.useBlackPtComp = st.gs.useBlackPtComp ∧
    st'.gs.htOriginUm = st.gs.htOriginUm ∧
    st'.gsStack = st.gsStack := by
  simp only [runOps] at hrun
  cases hq : stepOp ver extGs maxDepth st .q with
  | error e =>
    rw [hq] at hrun
    cases hrun
  | ok st1 =>
    rw [hq] at hrun
    simp only [stepOp] at hq
    split at hq
    · cases hq
    · split at hq
      · cases hq
      · cases hq
        rcases (runOps_append ver extGs maxDepth sub [.Q] _ st').mp hrun with ⟨st2, hsub, hQrun⟩
        have hstk2 : st2.gsStack = st.gs :: st.gsStack :=
          runOps_preserves_stack_suffix ver extGs maxDepth sub _ st2 [] (st.gs :: st.gsStack)
            rfl hbal hsub
        simp only [runOps] at hQrun
        cases hQstep : stepOp ver extGs maxDepth st2 .Q with
        | error e =>
          rw [hQstep] at hQrun
          cases hQrun
        | ok st3 =>
          rw [hQstep] at hQrun
          simp only [Except.ok.injEq] at hQrun
          subst hQrun
          simp only [stepOp] at hQstep
          split at hQstep
          · cases hQstep
          · rw [hstk2] at hQstep
            cases hQstep
            exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem traceChain_append {s0 s1 s2 : Fig9State}
    {tr1 tr2 : List (Fig9State × DisplayOpIr × Fig9State)}
    (h1 : traceChain s0 tr1 s1) (h2 : traceChain s1 tr2 s2) :
    traceChain s0 (tr1 ++ tr2) s2 := by
  induction tr1 generalizing s0 with
  | nil =>
    simp only [traceChain] at h1
    subst h1
    exact h2
  | cons hd tl ih =>
    rcases hd with ⟨sb, op, sa⟩
    simp only [traceChain] at h1
    rcases h1 with ⟨rfl, hleg, htl⟩
    exact ⟨rfl, hleg, ih htl⟩

theorem traceLegal_of_traceChain {s0 s1 : Fig9State}
    {tr : List (Fig9State × DisplayOpIr × Fig9State)}
    (hc : traceChain s0 tr s1) : traceLegal tr := by
  induction tr generalizing s0 with
  | nil => trivial
  | cons hd tl ih =>
    rcases hd with ⟨sb, op, sa⟩
    simp only [traceChain] at hc
    rcases hc with ⟨_, hleg, htl⟩
    exact ⟨hleg, ih htl⟩

private theorem stepOp_trace_legal
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (st st' : CsState) (op : CsOp)
    (hstep : stepOp ver extGs maxDepth st op = .ok st') :
    ∃ tr : List (Fig9State × DisplayOpIr × Fig9State),
      traceChain st.fig9 tr st'.fig9 ∧
      st'.emittedRev = (tr.map (fun t => t.2.1)).reverse ++ st.emittedRev := by
  cases op with
  | q =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    split at hstep
    · cases hstep
    · cases hstep
      refine ⟨[(.pageDescription, .saveState (st.gsStack.length + 1), .pageDescription)], ?_, ?_⟩
      · exact ⟨rfl, ⟨rfl, rfl⟩, rfl⟩
      · simp
  | Q =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    cases hstk : st.gsStack with
    | nil => simp [hstk] at hstep
    | cons prev rest =>
      simp [hstk] at hstep
      subst hstep
      refine ⟨[(.pageDescription, .restoreState rest.length, .pageDescription)], ?_, ?_⟩
      · exact ⟨rfl, ⟨rfl, rfl⟩, rfl⟩
      · simp
  | cm m =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    refine ⟨[(.pageDescription, .concatMatrix (AffineUm.concat m st.gs.ctmUm), .pageDescription)], ?_, ?_⟩
    · exact ⟨rfl, ⟨rfl, rfl⟩, rfl⟩
    · simp
  | gs nm =>
    simp only [stepOp] at hstep
    have hst : st.fig9 = .pageDescription ∨ st.fig9 = .textObject := by
      cases hf : st.fig9 with
      | pageDescription => exact Or.inl rfl
      | textObject => exact Or.inr rfl
      | pathObject => simp [hf] at hstep
      | clippingPath => simp [hf] at hstep
    have hcond : (st.fig9 != .pageDescription && st.fig9 != .textObject) = false := by
      rcases hst with h | h <;> rw [h] <;> decide
    simp only [hcond, Bool.false_eq_true, ite_false] at hstep
    cases hfind : extGs.find? (fun e => e.name == nm) with
    | none =>
      simp only [hfind] at hstep
      cases hstep
      exact ⟨[], rfl, rfl⟩
    | some e =>
      simp only [hfind] at hstep
      cases hbpc : e.useBlackPtComp with
      | none =>
        cases hht : e.htOriginUm with
        | none =>
          simp only [hbpc, hht] at hstep
          cases hstep
          exact ⟨[], rfl, rfl⟩
        | some xy =>
          cases xy with
          | mk x y =>
            simp only [hbpc, hht] at hstep
            cases hstep
            refine ⟨[(st.fig9, .setHtOrigin x y, st.fig9)], ?_, ?_⟩
            · exact ⟨rfl, ⟨hst, rfl⟩, rfl⟩
            · simp
      | some mode =>
        cases hht : e.htOriginUm with
        | none =>
          simp only [hbpc, hht] at hstep
          cases hstep
          refine ⟨[(st.fig9, .setBlackPtComp mode, st.fig9)], ?_, ?_⟩
          · exact ⟨rfl, ⟨hst, rfl⟩, rfl⟩
          · simp
        | some xy =>
          cases xy with
          | mk x y =>
            simp only [hbpc, hht] at hstep
            cases hstep
            refine ⟨[(st.fig9, .setBlackPtComp mode, st.fig9), (st.fig9, .setHtOrigin x y, st.fig9)], ?_, ?_⟩
            · exact ⟨rfl, ⟨hst, rfl⟩, rfl, ⟨hst, rfl⟩, rfl⟩
            · simp
  | m x y =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pageDescription, .moveTo x y, .pathObject)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.pathObject, .moveTo x y, .pathObject)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | l x y =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.pathObject, .lineTo x y, .pathObject)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | c x1 y1 x2 y2 x3 y3 =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.pathObject, .cubicTo x1 y1 x2 y2 x3 y3, .pathObject)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | vy =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[], hf.symm, rfl⟩
  | h =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.pathObject, .closePath, .pathObject)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | re x y w h =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pageDescription, .rectPath x y w h, .pathObject)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.pathObject, .rectPath x y w h, .pathObject)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | W =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.pathObject, .clipNonZero, .clippingPath)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | WStar =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.pathObject, .clipEvenOdd, .clippingPath)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | n =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .endPathNoOp, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .endPathNoOp, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | S =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .stroke, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .stroke, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | s =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .closeAndStroke, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .closeAndStroke, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | f =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .fillNonZero, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .fillNonZero, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | fStar =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .fillEvenOdd, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .fillEvenOdd, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | B =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .fillAndStrokeNonZero, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .fillAndStrokeNonZero, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | b =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .fillAndStrokeNonZero, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .fillAndStrokeNonZero, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | BStar =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .fillAndStrokeEvenOdd, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .fillAndStrokeEvenOdd, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | bStar =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep <;> subst hstep
    · exact ⟨[(.pathObject, .fillAndStrokeEvenOdd, .pageDescription)], ⟨rfl, ⟨Or.inl rfl, rfl⟩, rfl⟩, rfl⟩
    · exact ⟨[(.clippingPath, .fillAndStrokeEvenOdd, .pageDescription)], ⟨rfl, ⟨Or.inr rfl, rfl⟩, rfl⟩, rfl⟩
  | BT =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.pageDescription, .beginText, .textObject)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | ET =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    subst hstep
    exact ⟨[(.textObject, .endText, .pageDescription)], ⟨rfl, ⟨rfl, rfl⟩, rfl⟩, rfl⟩
  | bmc =>
    simp only [stepOp] at hstep
    cases hf : st.fig9 <;> simp [hf] at hstep
    · subst hstep; exact ⟨[], rfl, rfl⟩
    · split at hstep
      · cases hstep; exact ⟨[], rfl, rfl⟩
      · cases hstep
    · subst hstep; exact ⟨[], rfl, rfl⟩
  | emc =>
    simp only [stepOp] at hstep
    split at hstep
    · cases hstep
    · cases hstep
      exact ⟨[], rfl, rfl⟩
  | genGsOrColor | textState | textShow | pageOnly =>
    simp only [stepOp] at hstep
    split at hstep
    · cases hstep
    · cases hstep
      exact ⟨[], rfl, rfl⟩

private theorem runOps_trace_legal
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (ops : List CsOp) (st st' : CsState)
    (hrun : runOps ver extGs maxDepth st ops = .ok st') :
    ∃ tr : List (Fig9State × DisplayOpIr × Fig9State),
      traceChain st.fig9 tr st'.fig9 ∧
      st'.emittedRev = (tr.map (fun t => t.2.1)).reverse ++ st.emittedRev := by
  induction ops generalizing st with
  | nil =>
    simp only [runOps, Except.ok.injEq] at hrun
    subst hrun
    exact ⟨[], rfl, rfl⟩
  | cons op rest ih =>
    simp only [runOps] at hrun
    cases hstep : stepOp ver extGs maxDepth st op with
    | error e =>
      rw [hstep] at hrun
      cases hrun
    | ok st1 =>
      rw [hstep] at hrun
      rcases stepOp_trace_legal ver extGs maxDepth st st1 op hstep with ⟨tr1, hc1, hem1⟩
      rcases ih st1 hrun with ⟨tr2, hc2, hem2⟩
      refine ⟨tr1 ++ tr2, traceChain_append hc1 hc2, ?_⟩
      rw [hem2, hem1, List.map_append, List.reverse_append, List.append_assoc]

/-- Phase 3: Every `DisplayOpIr` sequence accepted by `runStreamFinal` corresponds 1-to-1 to a
    contiguous, unbroken chain of legal ISO 32000-1 & ISO 32000-2 Figure 9 state transitions
    starting and ending in `.pageDescription`. -/
theorem automaton_transitions_legal
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (ops : List CsOp) (dispList : List DisplayOpIr)
    (hok : runStreamFinal ver extGs maxDepth ops = .ok dispList) :
    ∃ tr : List (Fig9State × DisplayOpIr × Fig9State),
      traceChain .pageDescription tr .pageDescription ∧
      traceLegal tr ∧
      tr.map (fun t => t.2.1) = dispList := by
  unfold runStreamFinal at hok
  cases hrun : runOps ver extGs maxDepth {} ops with
  | error e =>
    rw [hrun] at hok
    cases hok
  | ok finalSt =>
    rw [hrun] at hok
    cases hfig : finalSt.fig9 with
    | pathObject => simp [hfig] at hok
    | clippingPath => simp [hfig] at hok
    | textObject => simp [hfig] at hok
    | pageDescription =>
      simp [hfig] at hok
      split at hok
      · split at hok
        · cases hok
          rcases runOps_trace_legal ver extGs maxDepth ops {} finalSt hrun with ⟨tr, hc, hem⟩
          rw [hfig] at hc
          refine ⟨tr, hc, traceLegal_of_traceChain hc, ?_⟩
          have hem' : finalSt.emittedRev = (tr.map (fun t => t.2.1)).reverse := by
            simpa using hem
          rw [hem', List.reverse_reverse]
        · cases hok
      · cases hok

/-- Phase 3 (ISO 32000-2 Figure 9 errata): Marked-content operators (`BMC`/`BDC`) inside a
    path construction object are accepted if and only if the effective PDF version is `≥ 2.0`. -/
theorem bmc_in_path_requires_pdf20
    (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (st st' : CsState)
    (hpath : st.fig9 = .pathObject)
    (hok : stepOp ver extGs maxDepth st .bmc = .ok st') :
    PdfVersion.v2_0 ≤ ver := by
  simp only [stepOp, hpath] at hok
  by_cases hle : PdfVersion.v2_0 ≤ ver
  · exact hle
  · simp [hle] at hok

end PdfSpec.Proofs
