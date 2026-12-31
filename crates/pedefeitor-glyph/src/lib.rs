//! Stage 4: `skrifa 0.50` + `read-fonts 0.47` font loader, flat `CMapLut` tables,
//! Standard 14 fallbacks, and object-space `Slug` `FP16` curve-band atlas (`BandCurveAtlas`).
//!
//! Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
//! (https://jcgt.org/published/0006/02/02/), MIT License / Public Domain Patent Dedication.

pub mod cmap;
pub mod loader;
pub mod outline;
pub mod slug_atlas;
pub mod standard14;
pub mod type1_cs;

pub use cmap::{
    CMapLut, SimpleEncodingKind, Type0CMap, encoding_code_to_name, encoding_code_to_unicode,
    glyph_name_to_char, parse_to_unicode_cmap, parse_type0_cmap_stream,
};
pub use loader::{FontLoadSpec, LoadedFont};
pub use outline::GlyphOutline;
pub use pedefeitor_core::{PdfError, RenderLimits, Result};
pub use slug_atlas::{
    BandCurveAtlas, CompiledSlugShape, SlugAtlasSnapshot, classify_slug_box,
    compile_outline_to_slug_bands, eval_slug_coverage, eval_slug_coverage_rgss,
    eval_slug_pixel_mask_8x8_intersect_fast, eval_slug_point_inside, rasterize_slug_rect_scanline,
};
pub use standard14::{
    CjkFallbackOrdering, FallbackFontBytes, Standard14, load_cjk_fallback, load_standard14,
    load_standard14_unicode, register_standard14_font, registered_standard14_mask,
    take_missing_standard14_mask,
};
