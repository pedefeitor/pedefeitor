//! Stage 1: SIMD structural bitmask parser, 64-bit XRef table, zero-copy arena dictionaries,
//! `/ObjStm`, chunk-streaming token cursor, and Darwin `MADV_WILLNEED` stream prefetcher.

pub mod arena;
pub mod crypto;
pub mod num;
pub mod parser;
pub mod prefetch;
pub mod simd_lex;
pub mod stream_lex;
pub mod xref;

pub use arena::{ArrayRef, DictEntry, DictRef, ParseArena, RawVal, StreamMeta, ValTag};
pub use crypto::{CryptAlg, SecurityHandler};
pub use num::{parse_f32_fast, parse_f64_fast, parse_i64_fast};
pub use parser::{
    Cursor, ObjStmCache, PageEntry, PdfDocument, extract_filters_and_parms, fuzz_parse,
    locate_stream_end, skip_stream_eol,
};
pub use pedefeitor_core::{Atom, ObjId, ObjRef, PdfError, RenderLimits, Result, Span};
#[cfg(all(unix, not(target_arch = "wasm32")))]
pub use prefetch::prefetch_stream_extents_async;
pub use prefetch::{STREAM_PREFETCH_MERGE_GAP, merge_stream_extents_64k, prefetch_stream_extents};
pub use simd_lex::{
    BlockMasks, StructuralIndex, is_pdf_delim, is_pdf_sep, is_pdf_ws, scan_obj_headers_simd,
};
pub use stream_lex::{ChunkToken, SliceTokenCursor, StreamingTokenCursor, TokenStep};
pub use xref::{
    BasicFlateDecompressor, LazyXRefStream, PredictorParams, StreamDecompressor, XRefEntry,
    XRefKind, XRefTable, apply_predictor_scalar, decompress_flate_bounded,
};
