namespace PdfSpec

/-- Ordered ISO 32000 PDF specification version lattice (`1.0`..`1.7`, `2.0`). -/
inductive PdfVersion where
  | v1_0
  | v1_1
  | v1_2
  | v1_3
  | v1_4
  | v1_5
  | v1_6
  | v1_7
  | v2_0
  deriving DecidableEq, Repr, BEq

namespace PdfVersion

def toCode : PdfVersion → Nat
  | .v1_0 => 10
  | .v1_1 => 11
  | .v1_2 => 12
  | .v1_3 => 13
  | .v1_4 => 14
  | .v1_5 => 15
  | .v1_6 => 16
  | .v1_7 => 17
  | .v2_0 => 20

instance : LE PdfVersion where
  le a b := a.toCode ≤ b.toCode

instance : LT PdfVersion where
  lt a b := a.toCode < b.toCode

instance (a b : PdfVersion) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.toCode ≤ b.toCode))

instance (a b : PdfVersion) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.toCode < b.toCode))

def toStr : PdfVersion → String
  | .v1_0 => "1.0"
  | .v1_1 => "1.1"
  | .v1_2 => "1.2"
  | .v1_3 => "1.3"
  | .v1_4 => "1.4"
  | .v1_5 => "1.5"
  | .v1_6 => "1.6"
  | .v1_7 => "1.7"
  | .v2_0 => "2.0"

def ofStr? : String → Option PdfVersion
  | "1.0" => some .v1_0
  | "1.1" => some .v1_1
  | "1.2" => some .v1_2
  | "1.3" => some .v1_3
  | "1.4" => some .v1_4
  | "1.5" => some .v1_5
  | "1.6" => some .v1_6
  | "1.7" => some .v1_7
  | "2.0" => some .v2_0
  | _ => none

def ofDigits? (major minor : UInt8) : Option PdfVersion :=
  if major == 49 then -- '1'
    match minor.toNat with
    | 48 => some .v1_0
    | 49 => some .v1_1
    | 50 => some .v1_2
    | 51 => some .v1_3
    | 52 => some .v1_4
    | 53 => some .v1_5
    | 54 => some .v1_6
    | 55 => some .v1_7
    | _ => none
  else if major == 50 && minor == 48 then -- "2.0"
    some .v2_0
  else
    none

/-- ISO 32000-2 §7.5.2 & §7.7.2 Table 29: `/Catalog /Version` upgrades `header` iff strictly greater. -/
def effective (header : PdfVersion) (catalog : Option PdfVersion) : PdfVersion :=
  match catalog with
  | some c => if header.toCode < c.toCode then c else header
  | none => header

/-- Strict ISO 32000-1/2 §7.5.2 header parser at byte offset 0: `%PDF-M.m` followed by EOL. -/
def parseHeaderStrict (buf : ByteArray) : Option PdfVersion :=
  if buf.size ≥ 9 then
    let b0 := buf.get! 0
    let b1 := buf.get! 1
    let b2 := buf.get! 2
    let b3 := buf.get! 3
    let b4 := buf.get! 4
    let b5 := buf.get! 5
    let b6 := buf.get! 6
    let b7 := buf.get! 7
    let b8 := buf.get! 8
    if b0 == 37 && b1 == 80 && b2 == 68 && b3 == 70 && b4 == 45 && b6 == 46
        && (b8 == 10 || b8 == 13) then
      ofDigits? b5 b7
    else
      none
  else
    none

end PdfVersion

/-- Policy controlling `--pdf-standard auto|1.7|2.0`. -/
inductive PdfStandardPolicy where
  | auto
  | force (v : PdfVersion)
  deriving DecidableEq, Repr, BEq

structure OracleConfig where
  standard : PdfStandardPolicy := .auto
  rejectDeprecated20 : Bool := false
  deriving DecidableEq, Repr, BEq

end PdfSpec
