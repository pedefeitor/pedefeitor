import PdfSpec

open PdfSpec
open PdfSpec.OracleIr

private def parseArgs (args : List String) (cfg : OracleConfig) (batch : Bool) (file : Option String) :
    Except String (OracleConfig × Bool × Option String) :=
  match args with
  | [] => .ok (cfg, batch, file)
  | "--strict-iso" :: rest => parseArgs rest cfg batch file
  | "--reject-deprecated-2.0" :: rest =>
    parseArgs rest { cfg with rejectDeprecated20 := true } batch file
  | "--batch-stdin" :: rest => parseArgs rest cfg true file
  | "--pdf-standard" :: stdStr :: rest =>
    match stdStr with
    | "auto" => parseArgs rest { cfg with standard := .auto } batch file
    | s =>
      match PdfVersion.ofStr? s with
      | some v => parseArgs rest { cfg with standard := .force v } batch file
      | none => .error s!"invalid --pdf-standard value: {s}"
  | arg :: rest =>
    if arg.startsWith "-" then
      .error s!"unknown flag: {arg}"
    else
      parseArgs rest cfg batch (some arg)

private def readExact (stdin : IO.FS.Stream) (n : Nat) : IO (Option ByteArray) := do
  let mut acc := ByteArray.emptyWithCapacity n
  while acc.size < n do
    let chunk ← stdin.read (USize.ofNat (n - acc.size))
    if chunk.isEmpty then
      return none
    acc := acc ++ chunk
  return some acc

private def runBatch (cfg : OracleConfig) : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat do
    let some hdr ← readExact stdin 4 | break
    let len : Nat :=
      (hdr.get! 0).toNat +
      (hdr.get! 1).toNat * 256 +
      (hdr.get! 2).toNat * 65536 +
      (hdr.get! 3).toNat * 16777216
    let some payload ← readExact stdin len | break
    let res := PdfSpec.Eval.evaluatePdf cfg payload
    stdout.putStrLn (OracleIr.toJson res)
    stdout.flush
  return 0

def main (args : List String) : IO UInt32 := do
  match parseArgs args {} false none with
  | .error msg =>
    IO.eprintln s!"pdf-oracle error: {msg}"
    return 2
  | .ok (cfg, true, _) => runBatch cfg
  | .ok (cfg, false, some path) =>
    let bytes ← IO.FS.readBinFile path
    IO.println (OracleIr.toJson (PdfSpec.Eval.evaluatePdf cfg bytes))
    return 0
  | .ok (_, false, none) =>
    IO.eprintln "Usage: pdf-oracle --strict-iso [--pdf-standard auto|1.7|2.0] [--reject-deprecated-2.0] (<file.pdf> | --batch-stdin)"
    return 2
