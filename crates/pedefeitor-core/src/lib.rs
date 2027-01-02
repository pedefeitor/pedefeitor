pub mod atom;
pub mod error;
pub mod geom;
pub mod gpu_abi;
pub mod limits;
pub mod platform;
pub mod pools;
pub mod slab;
pub mod span;
pub mod telemetry;

pub use atom::{Atom, AtomInterner, STATIC_ATOM_COUNT, lookup_static_atom};
pub use error::{OracleErrorCategory, PdfError, Result};
pub use geom::{Affine2D, Affine2DF64, RectF32, ScissorRect};
pub use gpu_abi::{
    F32BandEntry, F32PathHeader, F32QuadCurve, GpuAuxHeader, PaintShadingRecord, PdfBlendMode,
    PrimKind, PrimitiveInstance, ShadingColorEntry, SlugBandHeader, SoftMaskRecord,
    TilingPatternRecord, TransformEntry, ViewportUniforms, image_flags, paint_kind, prim_flags,
    tiling_mask_kind,
};
pub use limits::{PdfStandardPolicy, PdfVersion, RenderLimits, RepairFlags, StrictnessMode};
#[cfg(not(target_arch = "wasm32"))]
pub use platform::EnginePools;
pub use platform::{
    APPLE_SILICON_CACHE_LINE, CachePadded, CpuTopology, DARWIN_VM_PAGE_SIZE,
    PageAlignedFramebuffer, PageAlignedVec, ThreadQos, set_current_thread_qos,
};
pub use profiling;
pub use slab::PageAlignedSlab;
pub use span::{ObjId, ObjRef, PdfBuffer, Span, merge_and_align_vm_spans};
pub use telemetry::{
    DrawBreakCounts, RenderTelemetryReport, compute_band_curve_histogram, current_peak_rss_bytes,
};

/// Alias for 128-byte Apple Silicon L2/SLC cache-line-padded wrapper (`#[repr(C, align(128))]`).
pub type CachePadded128<T> = CachePadded<T>;
