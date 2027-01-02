use crate::{PdfError, Result};

/// Ordered ISO 32000 PDF specification version lattice (`1.0`..`1.7`, `2.0`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PdfVersion {
    V1_0 = 10,
    V1_1 = 11,
    V1_2 = 12,
    V1_3 = 13,
    V1_4 = 14,
    V1_5 = 15,
    V1_6 = 16,
    V1_7 = 17,
    V2_0 = 20,
}

impl PdfVersion {
    /// Parse `"1.0"`..`"1.7"` or `"2.0"` bytes into a `PdfVersion`.
    #[inline]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        match bytes {
            b"1.0" => Some(Self::V1_0),
            b"1.1" => Some(Self::V1_1),
            b"1.2" => Some(Self::V1_2),
            b"1.3" => Some(Self::V1_3),
            b"1.4" => Some(Self::V1_4),
            b"1.5" => Some(Self::V1_5),
            b"1.6" => Some(Self::V1_6),
            b"1.7" => Some(Self::V1_7),
            b"2.0" => Some(Self::V2_0),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1_0 => "1.0",
            Self::V1_1 => "1.1",
            Self::V1_2 => "1.2",
            Self::V1_3 => "1.3",
            Self::V1_4 => "1.4",
            Self::V1_5 => "1.5",
            Self::V1_6 => "1.6",
            Self::V1_7 => "1.7",
            Self::V2_0 => "2.0",
        }
    }

    /// ISO 32000-2 §7.5.2 & §7.7.2 effective version: `/Catalog /Version` upgrades `header`
    /// only when strictly greater; a PDF never downgrades below its header version.
    #[inline]
    pub const fn effective(header: Self, catalog: Option<Self>) -> Self {
        match catalog {
            Some(c) if (c as u8) > (header as u8) => c,
            _ => header,
        }
    }
}

/// Target PDF standard policy for `--strict-iso` conformance checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PdfStandardPolicy {
    /// Resolve `effective_version = max(%PDF-x.y header, /Catalog /Version)` automatically.
    #[default]
    Auto,
    /// Require conformance strictly against a pinned PDF standard (e.g. `V1_7` or `V2_0`).
    Force(PdfVersion),
}

/// Strictness mode controlling lenient real-world recovery vs. strict ISO 32000-1/2 semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrictnessMode {
    /// Default production mode: tolerates common real-world malformed PDFs and logs `RepairFlags`.
    #[default]
    Lenient,
    /// Strict ISO 32000-1 / 32000-2 mode matching the formal Lean 4 reference oracle (`pdf-oracle`).
    StrictIso {
        standard: PdfStandardPolicy,
        reject_deprecated_2_0: bool,
    },
}

impl StrictnessMode {
    #[inline]
    pub const fn is_strict(self) -> bool {
        matches!(self, Self::StrictIso { .. })
    }

    #[inline]
    pub const fn strict_auto() -> Self {
        Self::StrictIso {
            standard: PdfStandardPolicy::Auto,
            reject_deprecated_2_0: false,
        }
    }
}

/// Bitmask recording lenient repair heuristics triggered during production parsing.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RepairFlags(pub u32);

impl RepairFlags {
    pub const NONE: Self = Self(0);
    pub const LINEAR_XREF_SCAN: u32 = 1 << 0;
    pub const CYCLIC_XREF_SKIPPED: u32 = 1 << 1;
    pub const UNTERMINATED_LITERAL: u32 = 1 << 2;
    pub const UNTERMINATED_CONTAINER: u32 = 1 << 3;
    pub const STREAM_ENDSTREAM_SEARCH: u32 = 1 << 4;
    pub const BARE_CR_AFTER_STREAM: u32 = 1 << 5;
    pub const XREF_OFF_BY_ONE_BASE: u32 = 1 << 6;
    pub const CYCLIC_PAGE_NODE_SKIPPED: u32 = 1 << 7;
    pub const DEFAULT_MEDIABOX_APPLIED: u32 = 1 << 8;
    pub const UNBALANCED_GRAPHICS_STACK: u32 = 1 << 9;
    pub const MISSING_HEADER: u32 = 1 << 10;

    #[inline]
    pub fn set(&mut self, bit: u32) {
        self.0 |= bit;
    }

    #[inline]
    pub const fn contains(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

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
    /// Strictness mode (default: `StrictnessMode::Lenient`).
    pub strictness: StrictnessMode,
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
            strictness: StrictnessMode::Lenient,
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
            strictness: StrictnessMode::Lenient,
        }
    }

    /// Strict ISO 32000-1/2 verification limits for `--dump-oracle-ir --strict-iso`.
    pub const fn strict_iso(standard: PdfStandardPolicy, reject_deprecated_2_0: bool) -> Self {
        let mut l = Self::fuzz();
        l.max_nesting_depth = 32;
        l.strictness = StrictnessMode::StrictIso {
            standard,
            reject_deprecated_2_0,
        };
        l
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
