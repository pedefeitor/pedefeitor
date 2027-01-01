use crate::{PdfError, Result};

/// Strict execution budgets enforced across all stages to safely handle untrusted PDFs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderLimits {
    /// Maximum input PDF file size in bytes (read-only mmap on 64-bit: 16 GiB; 32-bit/WASM: 512 MiB).
    pub max_file_bytes: usize,
    /// Maximum XRef entries in a document (lazy XRef stream lookup above 256k; default: 16,000,000).
    pub max_xref_entries: usize,
    /// Maximum entries in a single PDF dictionary (default: 32,768).
    pub max_dict_entries: usize,
    /// Maximum elements in a single PDF array (default: 1,000,000).
    pub max_array_len: usize,
    /// Maximum nesting depth for containers, `/Form` XObjects, Patterns, and `/Group` stacks.
    pub max_nesting_depth: u32,
    /// Maximum buffered decompressed bytes for a single stream (default: 256 MiB).
    pub max_stream_bytes: usize,
    /// Maximum total uncompressed bytes processed by O(1)-RAM streaming pipelines (default: 16 GiB).
    pub max_streaming_bytes: u64,
    /// Maximum cumulative decompressed bytes per page (default: 512 MiB).
    pub max_page_decompressed_bytes: usize,
    /// Maximum content stream operators scanned per page (default: 50,000,000).
    pub max_content_ops: usize,
    /// Maximum bytecode steps in a Type 4 PostScript calculator function (default: 4,000,000).
    pub max_ps_steps: u32,
    /// Maximum pixels per rendered page (`width * height`, default: 64M px).
    pub max_page_pixels: usize,
    /// Maximum flattened path segments per draw op (default: 4,000,000).
    pub max_path_segments: usize,
    /// Maximum estimated host memory (bytes) for a single transduced page scene (default: 4 GiB on 64-bit).
    pub max_page_scene_bytes: usize,
    /// Maximum page tree walk nodes to prevent cyclic `/Kids` or `/Parent` (default: 2,000,000).
    pub max_page_tree_nodes: usize,
    /// Maximum `/Prev` XRef chain hops.
    pub max_xref_chain: usize,
}

impl Default for RenderLimits {
    fn default() -> Self {
        #[cfg(target_pointer_width = "64")]
        let max_file_bytes = 16 * 1024 * 1024 * 1024usize;
        #[cfg(not(target_pointer_width = "64"))]
        let max_file_bytes = 512 * 1024 * 1024usize;
        #[cfg(target_pointer_width = "64")]
        let max_page_scene_bytes = 4 * 1024 * 1024 * 1024usize;
        #[cfg(not(target_pointer_width = "64"))]
        let max_page_scene_bytes = 256 * 1024 * 1024usize;

        Self {
            max_file_bytes,
            max_xref_entries: 16_000_000,
            max_dict_entries: 32_768,
            max_array_len: 1_000_000,
            max_nesting_depth: 64,
            max_stream_bytes: 256 * 1024 * 1024,
            max_streaming_bytes: 16 * 1024 * 1024 * 1024u64,
            max_page_decompressed_bytes: 512 * 1024 * 1024,
            max_content_ops: 250_000_000,
            max_ps_steps: 4_000_000,
            max_page_pixels: 64 * 1024 * 1024,
            max_path_segments: 4_000_000,
            max_page_scene_bytes,
            max_page_tree_nodes: 2_000_000,
            max_xref_chain: 256,
        }
    }
}

impl RenderLimits {
    /// Tight budgets intended for fuzzing or hostile untrusted inputs.
    pub const fn fuzz() -> Self {
        Self {
            max_file_bytes: 16 * 1024 * 1024,
            max_xref_entries: 16_384,
            max_dict_entries: 2_048,
            max_array_len: 16_384,
            max_nesting_depth: 16,
            max_stream_bytes: 4 * 1024 * 1024,
            max_streaming_bytes: 16 * 1024 * 1024,
            max_page_decompressed_bytes: 8 * 1024 * 1024,
            max_content_ops: 100_000,
            max_ps_steps: 4_096,
            max_page_pixels: 4 * 1024 * 1024,
            max_path_segments: 65_536,
            max_page_scene_bytes: 64 * 1024 * 1024,
            max_page_tree_nodes: 4_096,
            max_xref_chain: 32,
        }
    }

    #[inline]
    pub fn check_depth(&self, depth: u32, ctx: &'static str) -> Result<()> {
        if depth > self.max_nesting_depth {
            Err(PdfError::RecursionLimit(ctx))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn check_stream_size(&self, bytes: usize) -> Result<()> {
        if bytes > self.max_stream_bytes {
            Err(PdfError::LimitExceeded("max_stream_bytes"))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn check_page_pixels(&self, w: u32, h: u32) -> Result<usize> {
        let pixels = (w as usize)
            .checked_mul(h as usize)
            .ok_or(PdfError::LimitExceeded("max_page_pixels"))?;
        if pixels == 0 || pixels > self.max_page_pixels {
            return Err(PdfError::LimitExceeded("max_page_pixels"));
        }
        Ok(pixels)
    }
}
