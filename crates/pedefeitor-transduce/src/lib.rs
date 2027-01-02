//! Stage 3 v2: Zero-IR Streaming Content Transducer (`pedefeitor-transduce`).
//!
//! Streams PDF `/Contents` directly through `64 KiB` L1d `L1StreamRing` + `StreamingTokenCursor`
//! into `16 KiB`-aligned `PageAlignedSlab<PrimitiveInstance>` + `PageAlignedSlab<TransformEntry>`
//! + object-space `Slug` `FP16` curve bands with **zero intermediate IR** and **zero CPU Bézier
//!   polyline flattening**.

mod arlington_generated;
pub mod cjk_cmap;
pub mod color;
pub mod cpu_render;
pub mod eval_ref;
pub mod function;
pub mod gpu_prep;
pub mod mesh;
pub mod oracle_ir;
pub mod page;
#[cfg(not(target_arch = "wasm32"))]
pub mod parallel_giant;
pub mod parity_fixtures;
pub mod path_emit;
pub mod ps_reg;
pub mod ps_simd;
pub mod scene;
pub mod state;
pub mod std14_widths;
pub mod stream;

pub use cjk_cmap::{CjkOrdering, PredefinedCMap};
pub use color::{ColorSpace, cmyk_to_srgb, srgb_f32_to_u8};
pub use cpu_render::render_transduced_page_cpu;
pub use eval_ref::eval_transduced_page_rgba;
pub use function::{PdfFunction, PsOp, PsProgram};
pub use gpu_prep::{
    GpuSceneRequirements, PackedSoftMaskAtlas, PreparedGpuScene, PreparedGpuSceneOwnedSlabs,
    ViewportTile, compute_viewport_tiles,
};
pub use page::{
    build_page_ctm, page_pixel_dimensions, transduce_page, transduce_page_entry,
    transduce_page_entry_for_side_px_with_cache,
    transduce_page_entry_for_side_px_with_cache_target, transduce_page_entry_with_cache,
};
pub use path_emit::{
    TransducePathBuilder, normalize_and_hash_path, transduce_fill_path, transduce_stroke_path,
};
pub use pedefeitor_core::{
    Affine2D, Affine2DF64, PdfBlendMode, PdfError, PrimKind, PrimitiveInstance, RectF32,
    RenderLimits, Result, ScissorRect, TransformEntry, ViewportUniforms,
};
pub use ps_reg::{
    CmpKind, MAX_PS_MASKS, MAX_PS_REGS, PsRegProgram, PureIntCore, RegCommit, RegOp, RegOut,
    compile_ps_to_reg,
};
pub use scene::{
    CodecStreamDecompressor, DocumentMediaCache, FormTemplate, TransducedImage, TransducedPage,
};
pub use state::{ActivePattern, GraphicsState, LineCap, LineJoin, StateDelta, TextState};
pub use stream::{
    MIN_TRANSDUCE_CHUNK_BYTES, NoTransduceResources, PARALLEL_TRANSDUCE_THRESHOLD,
    StreamTransduceState, TransduceChunkSummary, TransduceOperand, TransduceResources,
    transduce_content_slice, transduce_l1_stream,
};
