//! Stage 2: Parallel asset decompression DAG, `64 KiB` L1d streaming inflate ring (`L1StreamRing`),
//! target-DPI reduced-IDCT JPEG (`zune-jpeg 0.5`), 1-bpp bi-level bitplanes (`CCITT` / `JBIG2`),
//! and macOS hardware `AppleJPEG` (`IOSurface`) + Accelerate AMX color offload.

pub mod ccitt;
pub mod dag;
pub mod filters;
pub mod jbig2;
pub mod jpx;
#[cfg(target_os = "macos")]
pub mod macos_media;
pub mod media;
pub(crate) mod mq_coder;
#[cfg(not(target_arch = "wasm32"))]
pub mod parallel_deflate;
pub mod predictor;
pub mod stream_ring;

pub use ccitt::{CcittParams, decode_ccitt, downsample_1bpp_to_luma8};
pub use dag::{
    DecodedAssetMap, OwnedStreamJob, StreamJob, decompress_batch, decompress_batch_with_prefetch,
};
#[cfg(not(target_arch = "wasm32"))]
pub use dag::{LookaheadPrefetchHandle, prefetch_batch_on_ecores};
pub use filters::{
    DecodedJpeg, DecodedJpx, FilterKind, FilterSpec, StreamFilterMode, StreamingAscii85Reader,
    StreamingAsciiHexReader, StreamingContentReader, StreamingImageRowReader,
    StreamingRunLengthReader, decode_ascii_hex, decode_ascii85, decode_brotli, decode_filter_chain,
    decode_flate, decode_jbig2, decode_jpeg, decode_jpeg_with_transform, decode_jpx,
    decode_jpx_with_options, decode_jpx_with_palette, decode_lzw, decode_run_length,
    decode_single_filter, open_flate_or_raw_reader, open_stream_reader,
};
#[cfg(target_os = "macos")]
pub use macos_media::{
    APPLE_JPEG_IOSURFACE_MIN_PIXELS, AppleIoSurfaceImage, AppleJpegAsyncHandle,
    decode_jpeg_iosurface_async, decode_jpeg_to_iosurface, decode_jpx_iosurface_async,
    decode_jpx_to_iosurface,
};
pub use media::{
    BilevelBitplane, BilevelSource, DecodedJpegSlab, Jbig2SegmentMeta, convert_cmyk_to_rgba8,
    convert_cmyk_to_rgba8_portable, decode_bilevel_bitplane, decode_jpeg_scaled,
    decode_jpeg_scaled_with_transform, parse_jbig2_segment_dag, select_jpeg_scale,
};
#[cfg(not(target_arch = "wasm32"))]
pub use parallel_deflate::{
    InflateChunkBuf, ParallelInflateResult, decompress_zlib_parallel_chunks,
    decompress_zlib_parallel_high_ratio,
};
pub use pedefeitor_core::{ObjId, PdfError, RenderLimits, Result};
pub use predictor::{
    PredictorConfig, apply_predictor, apply_predictor_scalar, png_sub_row_into,
    reverse_png_row_into, reverse_tiff2_row_in_place,
};
pub use stream_ring::{
    DEFLATE_WINDOW_SIZE, L1_RING_SLACK, L1_RING_WINDOW, L1InflateStream, L1StreamRing,
    MARKER_BACKREF_BIT, PARALLEL_DEFLATE_THRESHOLD, RingSource,
    decompress_monolithic_deflate_parallel, resolve_deflate_marker_chunk,
};
