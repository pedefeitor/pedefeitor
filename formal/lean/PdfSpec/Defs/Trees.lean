import PdfSpec.Defs.Version
import PdfSpec.Defs.MicroUnits
import PdfSpec.Defs.Object
import PdfSpec.Defs.OracleIr

namespace PdfSpec.Trees

open PdfSpec
open PdfSpec.MicroUnits
open PdfSpec.Object
open PdfSpec.OracleIr

/-- Abstract finite Name Tree node for clean inductive proofs & executable validation (§7.9.5). -/
inductive NameTreeNode where
  | leaf (limits : Option (List UInt8 × List UInt8)) (entries : List (List UInt8 × PdfObj))
  | branch (limits : Option (List UInt8 × List UInt8)) (kids : List NameTreeNode)

/-- Abstract finite Number Tree node (§7.9.6). -/
inductive NumberTreeNode where
  | leaf (limits : Option (Int × Int)) (entries : List (Int × PdfObj))
  | branch (limits : Option (Int × Int)) (kids : List NumberTreeNode)

/-- Strictly lexicographical byte-list comparison (`<`). -/
def bytesLt : List UInt8 → List UInt8 → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: xs, b :: ys =>
    if a < b then true
    else if a == b then bytesLt xs ys
    else false

def bytesLe (a b : List UInt8) : Bool :=
  a == b || bytesLt a b

/-- Flatten a `NumberTreeNode` by full left-to-right linear scan. -/
def NumberTreeNode.flatten : NumberTreeNode → List (Int × PdfObj)
  | .leaf _ entries => entries
  | .branch _ kids => flattenList kids
where
  flattenList : List NumberTreeNode → List (Int × PdfObj)
    | [] => []
    | k :: ks => k.flatten ++ flattenList ks

/-- Linear lookup over flattened Number Tree entries. -/
def assocLookupInt (entries : List (Int × PdfObj)) (key : Int) : Option PdfObj :=
  match entries with
  | [] => none
  | (k, v) :: rest => if k == key then some v else assocLookupInt rest key

/-- Interval-guided lookup on a `NumberTreeNode` using `/Limits [lo, hi]` pruning (§7.9.6). -/
def NumberTreeNode.intervalLookup (node : NumberTreeNode) (key : Int) : Option PdfObj :=
  match node with
  | .leaf _ entries => assocLookupInt entries key
  | .branch _ kids => searchKids kids key
where
  searchKids : List NumberTreeNode → Int → Option PdfObj
    | [], _ => none
    | k :: ks, target =>
      match k with
      | .leaf (some (lo, hi)) entries =>
        if lo ≤ target && target ≤ hi then assocLookupInt entries target
        else searchKids ks target
      | .leaf none entries =>
        match assocLookupInt entries target with
        | some v => some v
        | none => searchKids ks target
      | .branch (some (lo, hi)) subKids =>
        if lo ≤ target && target ≤ hi then searchKids subKids target
        else searchKids ks target
      | .branch none subKids =>
        match searchKids subKids target with
        | some v => some v
        | none => searchKids ks target

/-- Structural `/Limits` soundness predicate for `NumberTreeNode`: every key contained in a
    node's flattened entries lies within its declared `[lo, hi]` bounds, and sibling child
    subtrees have disjoint intervals (so a key matching child `k` cannot appear in later siblings). -/
def NumberTreeNode.validLimits : NumberTreeNode → Prop
  | .leaf none _ => True
  | .leaf (some (lo, hi)) entries =>
    lo ≤ hi ∧ ∀ k v, (k, v) ∈ entries → lo ≤ k ∧ k ≤ hi
  | .branch lim kids =>
    validKids kids ∧
    match lim with
    | none => True
    | some (lo, hi) =>
      lo ≤ hi ∧ ∀ k v, (k, v) ∈ NumberTreeNode.flatten.flattenList kids → lo ≤ k ∧ k ≤ hi
where
  kidBounds : NumberTreeNode → Option (Int × Int)
    | .leaf lim _ => lim
    | .branch lim _ => lim
  validKids : List NumberTreeNode → Prop
    | [] => True
    | k :: ks =>
      k.validLimits ∧ validKids ks ∧
      (match kidBounds k with
       | none => True
       | some (lo, hi) =>
         ∀ target v, (target, v) ∈ NumberTreeNode.flatten.flattenList ks →
           ¬ (lo ≤ target ∧ target ≤ hi))

/-- Inherited page attributes propagated along a `/Pages` -> `/Page` path (§7.7.3.4). -/
structure InheritedPageAttrs where
  mediaBoxUm : Option (Int × Int × Int × Int) := none
  cropBoxUm : Option (Int × Int × Int × Int) := none
  rotateDeg : Int := 0
  resources : Option (List (String × PdfObj)) := none

def InheritedPageAttrs.override (parent child : InheritedPageAttrs) : InheritedPageAttrs :=
  { mediaBoxUm := child.mediaBoxUm.orElse (fun _ => parent.mediaBoxUm)
    cropBoxUm := child.cropBoxUm.orElse (fun _ => parent.cropBoxUm)
    rotateDeg := child.rotateDeg
    resources := child.resources.orElse (fun _ => parent.resources) }

/-- Abstract page tree node for proving acyclicity & nearest-ancestor inheritance determinism. -/
inductive PageTreeNode where
  | page (objId gen : Nat) (localAttrs : InheritedPageAttrs) (userUnitUm : Int)
  | pages (objId : Nat) (localAttrs : InheritedPageAttrs) (kids : List PageTreeNode)

/-- Bounded `/Pages` tree walker with explicit `visited` cycle rejection (`IndirectRefCycle`). -/
def walkPageIdsBounded (getKids : Nat → Except ErrorCategory (Option (List Nat)))
    (fuel : Nat) (visited : List Nat) (nodeId : Nat) : Except ErrorCategory (List Nat) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    if visited.contains nodeId then
      .error .indirectRefCycle
    else
      match getKids nodeId with
      | .error e => .error e
      | .ok none => .ok [nodeId]
      | .ok (some kids) =>
        walkKids getKids fuel' (nodeId :: visited) kids
where
  walkKids (getKids : Nat → Except ErrorCategory (Option (List Nat)))
      (fuel : Nat) (visited : List Nat) : List Nat → Except ErrorCategory (List Nat)
    | [] => .ok []
    | k :: ks =>
      match walkPageIdsBounded getKids fuel visited k with
      | .error e => .error e
      | .ok ps1 =>
        match walkKids getKids fuel visited ks with
        | .error e => .error e
        | .ok ps2 => .ok (ps1 ++ ps2)

/-- Resolve nearest-ancestor inherited attribute along a root-to-leaf path `[root, ..., leaf]`. -/
def resolveNearestAttr {α : Type} (pathVals : List (Option α)) : Option α :=
  pathVals.foldl (fun acc v => match v with | some x => some x | none => acc) none

end PdfSpec.Trees
