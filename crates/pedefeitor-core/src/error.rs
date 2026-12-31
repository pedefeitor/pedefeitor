use core::fmt;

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

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(s) => write!(f, "I/O error: {s}"),
            Self::LimitExceeded(k) => write!(f, "render limit exceeded: {k}"),
            Self::Syntax { offset, msg } => write!(f, "PDF syntax error at offset {offset}: {msg}"),
            Self::InvalidXRef(msg) => write!(f, "invalid XRef table: {msg}"),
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
