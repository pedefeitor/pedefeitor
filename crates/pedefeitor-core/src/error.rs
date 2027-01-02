use core::fmt;

/// Canonical error categories emitted in `oracle-ir/v1` JSON rejection payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleErrorCategory {
    XrefCycle,
    IndirectRefCycle,
    SyntaxError,
    StreamBounds,
    UnbalancedGraphicsStack,
    IllegalAutomatonTransition,
    ArlingtonSchemaViolation,
    VersionViolation,
    ResourceLimitExceeded,
}

impl OracleErrorCategory {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XrefCycle => "XrefCycle",
            Self::IndirectRefCycle => "IndirectRefCycle",
            Self::SyntaxError => "SyntaxError",
            Self::StreamBounds => "StreamBounds",
            Self::UnbalancedGraphicsStack => "UnbalancedGraphicsStack",
            Self::IllegalAutomatonTransition => "IllegalAutomatonTransition",
            Self::ArlingtonSchemaViolation => "ArlingtonSchemaViolation",
            Self::VersionViolation => "VersionViolation",
            Self::ResourceLimitExceeded => "ResourceLimitExceeded",
        }
    }
}

/// Unified error type returned by every stage of `pedefeitor`.
/// Every untrusted input path returns `Err(PdfError)` instead of panicking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PdfError {
    /// I/O failure opening or mapping a file.
    Io(String),
    /// Input exceeded a configured `RenderLimits` budget.
    LimitExceeded(&'static str),
    /// Malformed or truncated PDF syntax at byte offset.
    Syntax { offset: usize, msg: &'static str },
    /// Invalid or missing cross-reference table / trailer.
    InvalidXRef(&'static str),
    /// Cyclic `/Prev` or `/XRefStm` chain detected in strict ISO mode.
    XrefCycle,
    /// Cyclic indirect object reference or cyclic document tree detected in strict ISO mode.
    IndirectRefCycle(&'static str),
    /// Stream `/Length`, EOL after `stream`, or `endstream` boundary violation.
    StreamBounds(&'static str),
    /// Unbalanced `q` / `Q` graphics state stack in strict ISO mode.
    UnbalancedGraphicsStack(&'static str),
    /// Illegal ISO 32000-1/2 Figure 9 content-stream automaton transition.
    IllegalAutomatonTransition(&'static str),
    /// Arlington PDF 1.0–2.0 dictionary schema violation.
    ArlingtonViolation(&'static str),
    /// Feature used outside its legal PDF version (`SinceVersion > effective_version`).
    VersionViolation(&'static str),
    /// Referenced indirect object does not exist or has wrong type.
    MissingObject { id: u32, context: &'static str },
    /// Cyclic object reference or excessive recursion depth.
    RecursionLimit(&'static str),
    /// Stream decompression or predictor failure.
    Codec { filter: &'static str, msg: String },
    /// Disallowed filter (such as an image codec) on a syntax container (`/ObjStm` or `/XRef`).
    InvalidObjectStreamFilter(&'static str),
    /// Encrypted PDF not yet unlocked or unsupported encryption.
    Encrypted(&'static str),
    /// Unsupported PDF feature.
    Unsupported(&'static str),
    /// Font loading or glyph outline extraction error.
    Font(String),
    /// Page index out of bounds.
    PageOutOfRange { page: usize, count: usize },
    /// Invalid output buffer or geometry.
    InvalidGeometry(&'static str),
    /// Tile transparency/clip stack depth exceeded GPU workgroup SRAM capacity (with spill disabled).
    GpuStackOverflow { depth: u16, max_inline: u16 },
    /// WebGPU adapter/device/compute pipeline failure.
    Gpu(String),
}

impl PdfError {
    /// Map any engine error to its canonical `oracle-ir/v1` error category.
    #[inline]
    pub const fn oracle_category(&self) -> OracleErrorCategory {
        match self {
            Self::XrefCycle => OracleErrorCategory::XrefCycle,
            Self::IndirectRefCycle(_) => OracleErrorCategory::IndirectRefCycle,
            Self::StreamBounds(_) => OracleErrorCategory::StreamBounds,
            Self::UnbalancedGraphicsStack(_) => OracleErrorCategory::UnbalancedGraphicsStack,
            Self::IllegalAutomatonTransition(_) => OracleErrorCategory::IllegalAutomatonTransition,
            Self::ArlingtonViolation(_) => OracleErrorCategory::ArlingtonSchemaViolation,
            Self::VersionViolation(_) => OracleErrorCategory::VersionViolation,
            Self::LimitExceeded(_) | Self::RecursionLimit(_) => {
                OracleErrorCategory::ResourceLimitExceeded
            }
            Self::Syntax { .. }
            | Self::InvalidXRef(_)
            | Self::MissingObject { .. }
            | Self::Codec { .. }
            | Self::InvalidObjectStreamFilter(_)
            | Self::Encrypted(_)
            | Self::Unsupported(_)
            | Self::Font(_)
            | Self::PageOutOfRange { .. }
            | Self::InvalidGeometry(_)
            | Self::GpuStackOverflow { .. }
            | Self::Gpu(_)
            | Self::Io(_) => OracleErrorCategory::SyntaxError,
        }
    }
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(s) => write!(f, "I/O error: {s}"),
            Self::LimitExceeded(k) => write!(f, "render limit exceeded: {k}"),
            Self::Syntax { offset, msg } => write!(f, "PDF syntax error at offset {offset}: {msg}"),
            Self::InvalidXRef(msg) => write!(f, "invalid XRef table: {msg}"),
            Self::XrefCycle => write!(f, "cyclic XRef /Prev or /XRefStm chain"),
            Self::IndirectRefCycle(ctx) => write!(f, "cyclic indirect reference in {ctx}"),
            Self::StreamBounds(msg) => write!(f, "stream boundary violation: {msg}"),
            Self::UnbalancedGraphicsStack(msg) => {
                write!(f, "unbalanced graphics state stack: {msg}")
            }
            Self::IllegalAutomatonTransition(msg) => {
                write!(f, "illegal Figure 9 automaton transition: {msg}")
            }
            Self::ArlingtonViolation(msg) => write!(f, "Arlington schema violation: {msg}"),
            Self::VersionViolation(msg) => write!(f, "PDF version violation: {msg}"),
            Self::MissingObject { id, context } => {
                write!(f, "missing or invalid object {id} ({context})")
            }
            Self::RecursionLimit(ctx) => write!(f, "recursion or cycle limit exceeded in {ctx}"),
            Self::Codec { filter, msg } => write!(f, "codec error in {filter}: {msg}"),
            Self::InvalidObjectStreamFilter(filter) => {
                write!(f, "disallowed filter on object/xref stream: {filter}")
            }
            Self::Encrypted(msg) => write!(f, "encrypted PDF: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported PDF feature: {msg}"),
            Self::Font(msg) => write!(f, "font error: {msg}"),
            Self::PageOutOfRange { page, count } => {
                write!(
                    f,
                    "page index {page} out of range (document has {count} pages)"
                )
            }
            Self::InvalidGeometry(msg) => write!(f, "invalid geometry: {msg}"),
            Self::GpuStackOverflow { depth, max_inline } => write!(
                f,
                "GPU workgroup stack overflow: tile depth {depth} exceeds inline limit {max_inline}"
            ),
            Self::Gpu(msg) => write!(f, "WebGPU backend error: {msg}"),
        }
    }
}

impl std::error::Error for PdfError {}

impl From<std::io::Error> for PdfError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

pub type Result<T> = core::result::Result<T, PdfError>;
