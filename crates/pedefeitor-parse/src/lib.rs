//! Stage 1: SIMD structural bitmask parser, 64-bit XRef table, zero-copy arena dictionaries,
//! `/ObjStm`, chunk-streaming token cursor, and Darwin `MADV_WILLNEED` stream prefetcher.

pub mod arena;
pub mod crypto;
pub mod num;
pub mod parser;
pub mod prefetch;
pub mod simd_lex;
pub mod stream_lex;
pub mod trees;
pub mod xref;

pub use arena::{
    ArrayRef, DictEntry, DictRef, ParseArena, RawVal, StreamMeta, ValTag, decode_pdf_text_string,
    pdf_doc_encoding_char,
};
pub use crypto::{CryptAlg, SecurityHandler};
pub use num::{
    concat_affine_um, parse_decimal_um_strict, parse_f32_fast, parse_f64_fast, parse_i64_fast,
    round_half_even_div_i128,
};
pub use parser::{
    Cursor, ObjStmCache, PageEntry, PdfDocument, extract_filters_and_parms, fuzz_parse,
    locate_stream_end, locate_stream_end_strict, parse_pdf_header_strict, skip_stream_eol,
    skip_stream_eol_strict,
};
pub use pedefeitor_core::{
    Atom, ObjId, ObjRef, OracleErrorCategory, PdfError, PdfStandardPolicy, PdfVersion,
    RenderLimits, RepairFlags, Result, Span, StrictnessMode,
};
#[cfg(all(unix, not(target_arch = "wasm32")))]
pub use prefetch::prefetch_stream_extents_async;
pub use prefetch::{STREAM_PREFETCH_MERGE_GAP, merge_stream_extents_64k, prefetch_stream_extents};
pub use simd_lex::{
    BlockMasks, StructuralIndex, is_pdf_delim, is_pdf_sep, is_pdf_ws, scan_obj_headers_simd,
};
pub use stream_lex::{ChunkToken, SliceTokenCursor, StreamingTokenCursor, TokenStep};
pub use trees::{
    NameTreeEntry, NumberTreeEntry, lookup_name_tree, lookup_number_tree,
    validate_and_flatten_name_tree, validate_and_flatten_number_tree,
};
pub use xref::{
    BasicFlateDecompressor, LazyXRefStream, PredictorParams, StreamDecompressor, XRefEntry,
    XRefKind, XRefTable, apply_predictor_scalar, decompress_flate_bounded,
    decompress_flate_bounded_strict,
};
