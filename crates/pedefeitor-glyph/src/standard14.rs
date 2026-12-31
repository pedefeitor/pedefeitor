//! Standard 14 PDF fallback font loader (pure Rust via `read-fonts` Type 1 + `skrifa` TrueType).
//!
//! On native Linux, lazily loads metric-compatible URW Base 14 `.pfb` fonts (with Liberation `.ttf`
//! fallback) once into an immutable `OnceLock` cache — zero C FFI, zero `ttf-parser`!

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Canonical PDF Standard 14 font family slots (plus narrow sans-serif fallback).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Standard14 {
    Helvetica,
    HelveticaBold,
    HelveticaOblique,
    HelveticaBoldOblique,
    TimesRoman,
    TimesBold,
    TimesItalic,
    TimesBoldItalic,
    Courier,
    CourierBold,
    CourierOblique,
    CourierBoldOblique,
    Symbol,
    ZapfDingbats,
    HelveticaNarrow,
    HelveticaNarrowBold,
    HelveticaNarrowOblique,
    HelveticaNarrowBoldOblique,
}

impl Standard14 {
    /// Classify a PDF `/BaseFont` name (stripping any `ABCDEF+` subset tag) and `/Flags`
    /// into the closest Standard 14 fallback font.
    pub fn match_font(base_font: &str, flags: u32) -> Self {
        let stripped = base_font
            .split_once('+')
            .map_or(base_font, |(_, rest)| rest);
        let low = stripped.to_ascii_lowercase();

        if low.contains("zapfdingbats") || low.contains("dingbat") {
            return Self::ZapfDingbats;
        }
        if low.contains("symbol") {
            return Self::Symbol;
        }

        let bold = low.contains("bold")
            || low.contains("black")
            || low.contains("heavy")
            || low.contains("-bd");
        let italic = low.contains("italic")
            || low.contains("oblique")
            || low.contains("slant")
            || (flags & (1 << 6)) != 0;
        let fixed = low.contains("courier")
            || low.contains("mono")
            || low.contains("consolas")
            || (flags & 1) != 0;
        let serif = low.contains("times")
            || low.contains("serif")
            || low.contains("georgia")
            || low.contains("palatino")
            || low.contains("garamond")
            || low.contains("cmr")
            || low.contains("nimbusrom")
            || low.contains("myeongjo")
            || low.contains("mincho")
            || low.contains("sung")
            || low.contains("song")
            || low.contains("ming")
            || low.contains("batang")
            || (flags & (1 << 1)) != 0;
        let narrow = low.contains("narrow") || low.contains("condensed");

        if fixed {
            match (bold, italic) {
                (true, true) => Self::CourierBoldOblique,
                (true, false) => Self::CourierBold,
                (false, true) => Self::CourierOblique,
                (false, false) => Self::Courier,
            }
        } else if serif {
            match (bold, italic) {
                (true, true) => Self::TimesBoldItalic,
                (true, false) => Self::TimesBold,
                (false, true) => Self::TimesItalic,
                (false, false) => Self::TimesRoman,
            }
        } else if narrow {
            match (bold, italic) {
                (true, true) => Self::HelveticaNarrowBoldOblique,
                (true, false) => Self::HelveticaNarrowBold,
                (false, true) => Self::HelveticaNarrowOblique,
                (false, false) => Self::HelveticaNarrow,
            }
        } else {
            match (bold, italic) {
                (true, true) => Self::HelveticaBoldOblique,
                (true, false) => Self::HelveticaBold,
                (false, true) => Self::HelveticaOblique,
                (false, false) => Self::Helvetica,
            }
        }
    }

    /// Returns `true` when `base_font` is one of the 14 canonical PDF Standard Type 1 font names
    /// (for which URW Base 14 `.pfb` metrics are exact, whereas non-Standard-14 Windows/TrueType
    /// substitutes like `Arial`, `Calibri`, `Impact` prefer TrueType `Liberation` / system `.ttf`).
    pub fn is_standard14_name(base_font: &str) -> bool {
        let stripped = base_font
            .split_once('+')
            .map_or(base_font, |(_, rest)| rest);
        matches!(
            stripped,
            "Helvetica"
                | "Helvetica-Bold"
                | "Helvetica-Oblique"
                | "Helvetica-BoldOblique"
                | "Times-Roman"
                | "Times-Bold"
                | "Times-Italic"
                | "Times-BoldItalic"
                | "Courier"
                | "Courier-Bold"
                | "Courier-Oblique"
                | "Courier-BoldOblique"
                | "Symbol"
                | "ZapfDingbats"
        )
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Map a stable `0..18` slot index back to its [`Standard14`] variant.
    pub const fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Self::Helvetica),
            1 => Some(Self::HelveticaBold),
            2 => Some(Self::HelveticaOblique),
            3 => Some(Self::HelveticaBoldOblique),
            4 => Some(Self::TimesRoman),
            5 => Some(Self::TimesBold),
            6 => Some(Self::TimesItalic),
            7 => Some(Self::TimesBoldItalic),
            8 => Some(Self::Courier),
            9 => Some(Self::CourierBold),
            10 => Some(Self::CourierOblique),
            11 => Some(Self::CourierBoldOblique),
            12 => Some(Self::Symbol),
            13 => Some(Self::ZapfDingbats),
            14 => Some(Self::HelveticaNarrow),
            15 => Some(Self::HelveticaNarrowBold),
            16 => Some(Self::HelveticaNarrowOblique),
            17 => Some(Self::HelveticaNarrowBoldOblique),
            _ => None,
        }
    }
}

/// Raw bytes + format flag for a loaded Standard 14 fallback font.
#[derive(Clone)]
pub struct FallbackFontBytes {
    pub bytes: Arc<Vec<u8>>,
    pub is_type1: bool,
}

#[cfg(not(target_arch = "wasm32"))]
static STD14_CACHE: [OnceLock<Option<FallbackFontBytes>>; 18] = [const { OnceLock::new() }; 18];
#[cfg(not(target_arch = "wasm32"))]
static STD14_TTF_CACHE: [OnceLock<Option<FallbackFontBytes>>; 18] = [const { OnceLock::new() }; 18];
static REGISTERED_STD14: OnceLock<RwLock<[Option<FallbackFontBytes>; 18]>> = OnceLock::new();
static MISSING_STD14_MASK: AtomicU32 = AtomicU32::new(0);

/// Register runtime bytes for a Standard 14 fallback font slot (primarily for `wasm32` where OS
/// font files are unavailable, or custom host embedding). Invalidates cached fallback `LoadedFont`
/// entries so subsequent renders immediately pick up the newly registered font.
pub fn register_standard14_font(kind: Standard14, bytes: Vec<u8>, is_type1: bool) {
    if bytes.is_empty() {
        return;
    }
    let lock = REGISTERED_STD14.get_or_init(|| RwLock::new([const { None }; 18]));
    if let Ok(mut guard) = lock.write() {
        guard[kind.index()] = Some(FallbackFontBytes {
            bytes: Arc::new(bytes),
            is_type1,
        });
    }
    MISSING_STD14_MASK.fetch_and(!(1u32 << kind.index()), Ordering::AcqRel);
    crate::loader::clear_font_cache();
}

/// Atomically return and clear the bitmask of unregistered [`Standard14`] font slots requested
/// since the previous call (bit `1 << kind.index()`).
pub fn take_missing_standard14_mask() -> u32 {
    MISSING_STD14_MASK.swap(0, Ordering::AcqRel)
}

/// Return a bitmask of [`Standard14`] font slots currently registered via
/// [`register_standard14_font`] (bit `1 << kind.index()`).
pub fn registered_standard14_mask() -> u32 {
    let Some(lock) = REGISTERED_STD14.get() else {
        return 0;
    };
    let Ok(guard) = lock.read() else {
        return 0;
    };
    let mut mask = 0u32;
    for (idx, slot) in guard.iter().enumerate() {
        if slot.is_some() {
            mask |= 1u32 << idx;
        }
    }
    mask
}

fn lookup_registered_standard14(kind: Standard14) -> Option<FallbackFontBytes> {
    let lock = REGISTERED_STD14.get()?;
    let guard = lock.read().ok()?;
    guard[kind.index()].clone()
}

/// CJK fallback ordering for non-embedded Adobe-Japan1 / GB1 / CNS1 / Korea1 CID fonts.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum CjkFallbackOrdering {
    #[default]
    None,
    Japan1,
    Gb1,
    Cns1,
    Korea1,
}

static CJK_CACHE: [OnceLock<Option<FallbackFontBytes>>; 4] = [const { OnceLock::new() }; 4];
static NAMED_FONT_CACHE: OnceLock<Mutex<HashMap<String, Option<FallbackFontBytes>>>> =
    OnceLock::new();

/// Resolve a non-embedded, non-Standard-14 PDF `/BaseFont` name against native OS system fonts
/// (e.g. macOS `/System/Library/Fonts/Supplemental/Impact.ttf`, `Verdana.ttf`, `Tahoma.ttf`,
/// `Georgia.ttf`, `Monaco.ttf`, `Wingdings.ttf`; Linux `msttcorefonts` or system default
/// non-Standard-14 sans-serif font) in 100% pure Rust with zero C FFI.
pub fn load_named_system_font(base_font: &str, flags: u32) -> Option<FallbackFontBytes> {
    let stripped = base_font
        .split_once('+')
        .map_or(base_font, |(_, rest)| rest);
    if stripped.is_empty() {
        return None;
    }
    let low = stripped.to_ascii_lowercase();
    // Standard 14 names and direct Arial/Times/Courier/Symbol/ZapfDingbats aliases stay on the
    // dedicated metric-exact Standard 14 / Liberation loader.
    if Standard14::is_standard14_name(stripped)
        || low.contains("helvetica")
        || low.contains("arial")
        || low.contains("times")
        || low.contains("courier")
        || low.contains("symbol")
        || low.contains("dingbat")
        || low.contains("liberation")
        || low.contains("nimbus")
    {
        return None;
    }
    let key = format!("{low}:{flags}");
    let map = NAMED_FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(g) = map.lock()
        && let Some(hit) = g.get(&key)
    {
        return hit.clone();
    }
    let found = load_named_from_system(stripped, &low, flags);
    if let Ok(mut g) = map.lock()
        && g.len() < 256
    {
        g.insert(key, found.clone());
    }
    found
}

#[cfg(target_arch = "wasm32")]
fn load_named_from_system(_stripped: &str, _low: &str, _flags: u32) -> Option<FallbackFontBytes> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn load_named_from_system(stripped: &str, low: &str, flags: u32) -> Option<FallbackFontBytes> {
    // 1. Exact OS system font matches (macOS native Supplemental/System fonts & Linux msttcorefonts)
    let clean = stripped.split(['-', ',']).next().unwrap_or(stripped).trim();
    let bold = low.contains("bold") || low.contains("black") || low.contains("heavy");
    let italic = low.contains("italic") || low.contains("oblique") || (flags & (1 << 6)) != 0;
    let fixed = (flags & 1) != 0 || low.contains("mono") || low.contains("monaco");
    let serif = (flags & (1 << 1)) != 0 || low.contains("serif") || low.contains("georgia");

    // macOS direct native font lookup (e.g. Impact.ttf, Verdana.ttf, Tahoma.ttf, Georgia.ttf, Monaco.ttf)
    let style_suffix = match (bold, italic) {
        (true, true) => " Bold Italic",
        (true, false) => " Bold",
        (false, true) => " Italic",
        (false, false) => "",
    };
    let mac_candidates = [
        format!("/System/Library/Fonts/Supplemental/{clean}{style_suffix}.ttf"),
        format!("/System/Library/Fonts/Supplemental/{clean}.ttf"),
        format!("/System/Library/Fonts/{clean}.ttf"),
        format!("/System/Library/Fonts/{clean}.ttc"),
        format!("/Library/Fonts/{clean}{style_suffix}.ttf"),
        format!("/Library/Fonts/{clean}.ttf"),
        format!("/usr/share/fonts/truetype/msttcorefonts/{clean}.ttf"),
        format!(
            "/usr/share/fonts/truetype/msttcorefonts/{}.ttf",
            clean.to_ascii_lowercase()
        ),
    ];
    for p in &mac_candidates {
        if let Ok(bytes) = std::fs::read(p) {
            return Some(FallbackFontBytes {
                bytes: Arc::new(bytes),
                is_type1: false,
            });
        }
    }

    // 2. When an unrecognized non-Standard-14 sans-serif font (e.g. `Impact`) is not installed by
    // exact name on Linux, match the host's default system sans-serif OpenType font if present.
    if !fixed && !serif {
        let sys_sans = match (bold, italic) {
            (true, true) => "/usr/share/fonts/opentype/sourcesans3/SourceSans3-BoldIt.otf",
            (true, false) => "/usr/share/fonts/opentype/sourcesans3/SourceSans3-Bold.otf",
            (false, true) => "/usr/share/fonts/opentype/sourcesans3/SourceSans3-It.otf",
            (false, false) => "/usr/share/fonts/opentype/sourcesans3/SourceSans3-Regular.otf",
        };
        if let Ok(bytes) = std::fs::read(sys_sans) {
            return Some(FallbackFontBytes {
                bytes: Arc::new(bytes),
                is_type1: false,
            });
        }
    }
    None
}

/// Load a system CJK fallback font (macOS Hiragino/PingFang/AppleSDGothicNeo/Songti; Linux
/// NotoSansCJK/DroidSansFallback/WQY/IPA/Unifont or `$PEDEFEITOR_CJK_FONT`), cached once per ordering.
pub fn load_cjk_fallback(ordering: CjkFallbackOrdering) -> Option<FallbackFontBytes> {
    let idx = match ordering {
        CjkFallbackOrdering::None => return None,
        CjkFallbackOrdering::Japan1 => 0,
        CjkFallbackOrdering::Gb1 => 1,
        CjkFallbackOrdering::Cns1 => 2,
        CjkFallbackOrdering::Korea1 => 3,
    };
    CJK_CACHE[idx]
        .get_or_init(|| load_cjk_from_system(ordering))
        .clone()
}

#[cfg(target_arch = "wasm32")]
fn load_cjk_from_system(_ordering: CjkFallbackOrdering) -> Option<FallbackFontBytes> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn load_cjk_from_system(ordering: CjkFallbackOrdering) -> Option<FallbackFontBytes> {
    if let Ok(env_path) = std::env::var("PEDEFEITOR_CJK_FONT")
        && let Ok(bytes) = std::fs::read(&env_path)
    {
        return Some(FallbackFontBytes {
            bytes: Arc::new(bytes),
            is_type1: false,
        });
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let user_paths = [
        format!("{home}/.local/share/fonts/DroidSansFallbackFull.ttf"),
        format!("{home}/.local/share/fonts/NotoSansCJK-Regular.ttc"),
        format!("{home}/.local/share/fonts/NotoSansCJKjp-Regular.otf"),
    ];
    for p in &user_paths {
        if let Ok(bytes) = std::fs::read(p) {
            return Some(FallbackFontBytes {
                bytes: Arc::new(bytes),
                is_type1: false,
            });
        }
    }
    let candidates: &[&str] = match ordering {
        CjkFallbackOrdering::Japan1 => &[
            "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/unifont/unifont.ttf",
        ],
        CjkFallbackOrdering::Gb1 => &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/unifont/unifont.ttf",
        ],
        CjkFallbackOrdering::Cns1 => &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/unifont/unifont.ttf",
        ],
        CjkFallbackOrdering::Korea1 => &[
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "/System/Library/Fonts/Supplemental/AppleMyungjo.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/unifont/unifont.ttf",
        ],
        CjkFallbackOrdering::None => &[],
    };
    for &path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            return Some(FallbackFontBytes {
                bytes: Arc::new(bytes),
                is_type1: false,
            });
        }
    }
    None
}

/// Load the cached Standard 14 fallback font bytes (returns `None` on `wasm32` unless registered
/// via [`register_standard14_font`], recording the missing slot in [`take_missing_standard14_mask`]).
pub fn load_standard14(kind: Standard14) -> Option<FallbackFontBytes> {
    if let Some(reg) = lookup_registered_standard14(kind) {
        return Some(reg);
    }
    #[cfg(target_arch = "wasm32")]
    {
        MISSING_STD14_MASK.fetch_or(1u32 << kind.index(), Ordering::Relaxed);
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = STD14_CACHE[kind.index()]
            .get_or_init(|| load_from_system(kind, false))
            .clone();
        if res.is_none() {
            MISSING_STD14_MASK.fetch_or(1u32 << kind.index(), Ordering::Relaxed);
        }
        res
    }
}

/// Load a Unicode-capable TrueType fallback (Liberation Sans/Serif/Mono) for non-embedded CID fonts
/// with `/ToUnicode` (e.g. Cyrillic/Polish/Greek text not present in Adobe Latin-1 Type 1 `.pfb`s).
pub fn load_standard14_unicode(kind: Standard14) -> Option<FallbackFontBytes> {
    if let Some(reg) = lookup_registered_standard14(kind) {
        return Some(reg);
    }
    #[cfg(target_arch = "wasm32")]
    {
        MISSING_STD14_MASK.fetch_or(1u32 << kind.index(), Ordering::Relaxed);
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let res = STD14_TTF_CACHE[kind.index()]
            .get_or_init(|| load_from_system(kind, true))
            .clone();
        if res.is_none() {
            MISSING_STD14_MASK.fetch_or(1u32 << kind.index(), Ordering::Relaxed);
        }
        res
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_system(kind: Standard14, prefer_ttf: bool) -> Option<FallbackFontBytes> {
    let candidates: &[(&str, bool)] = match kind {
        Standard14::Helvetica => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/helvetic/uhvr8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
                false,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", false),
            ("/System/Library/Fonts/Supplemental/Arial.ttf", false),
            ("/System/Library/Fonts/Helvetica.ttc", false),
            (r"C:\Windows\Fonts\arial.ttf", false),
        ],
        Standard14::HelveticaBold => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/helvetic/uhvb8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                false,
            ),
            ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", false),
            ("/System/Library/Fonts/Helvetica.ttc", false),
            (r"C:\Windows\Fonts\arialbd.ttf", false),
        ],
        Standard14::HelveticaOblique => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/helvetic/uhvro8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                false,
            ),
            ("/System/Library/Fonts/Supplemental/Arial Italic.ttf", false),
            ("/System/Library/Fonts/Helvetica.ttc", false),
            (r"C:\Windows\Fonts\ariali.ttf", false),
        ],
        Standard14::HelveticaBoldOblique => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/helvetic/uhvbo8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSans-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
                false,
            ),
            ("/System/Library/Fonts/Helvetica.ttc", false),
            (r"C:\Windows\Fonts\arialbi.ttf", false),
        ],
        Standard14::HelveticaNarrow => &[
            (
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
                false,
            ),
            ("/System/Library/Fonts/Supplemental/Arial Narrow.ttf", false),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                false,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", false),
            (r"C:\Windows\Fonts\arial.ttf", false),
        ],
        Standard14::HelveticaNarrowBold => &[
            (
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
                false,
            ),
            ("/System/Library/Fonts/Supplemental/Impact.ttf", false),
            (
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                false,
            ),
            (r"C:\Windows\Fonts\arialbd.ttf", false),
        ],
        Standard14::HelveticaNarrowOblique => &[
            (
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Italic.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Arial Narrow Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                false,
            ),
            (r"C:\Windows\Fonts\ariali.ttf", false),
        ],
        Standard14::HelveticaNarrowBoldOblique => &[
            (
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-BoldItalic.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Arial Narrow Bold Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
                false,
            ),
            (r"C:\Windows\Fonts\arialbi.ttf", false),
        ],
        Standard14::TimesRoman => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/times/utmr8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
                false,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", false),
            (
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                false,
            ),
            ("/System/Library/Fonts/Times.ttc", false),
            (r"C:\Windows\Fonts\times.ttf", false),
        ],
        Standard14::TimesBold => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/times/utmb8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                false,
            ),
            ("/System/Library/Fonts/Times.ttc", false),
            (r"C:\Windows\Fonts\timesbd.ttf", false),
        ],
        Standard14::TimesItalic => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/times/utmri8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
                false,
            ),
            ("/System/Library/Fonts/Times.ttc", false),
            (r"C:\Windows\Fonts\timesi.ttf", false),
        ],
        Standard14::TimesBoldItalic => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/times/utmbi8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
                false,
            ),
            ("/System/Library/Fonts/Times.ttc", false),
            (r"C:\Windows\Fonts\timesbi.ttf", false),
        ],
        Standard14::Courier => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/courier/ucrr8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
                false,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", false),
            ("/System/Library/Fonts/Supplemental/Courier New.ttf", false),
            ("/System/Library/Fonts/Courier.ttc", false),
            (r"C:\Windows\Fonts\cour.ttf", false),
        ],
        Standard14::CourierBold => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/courier/ucrb8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
                false,
            ),
            ("/System/Library/Fonts/Courier.ttc", false),
            (r"C:\Windows\Fonts\courbd.ttf", false),
        ],
        Standard14::CourierOblique => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/courier/ucrro8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationMono-Italic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Courier New Italic.ttf",
                false,
            ),
            ("/System/Library/Fonts/Courier.ttc", false),
            (r"C:\Windows\Fonts\couri.ttf", false),
        ],
        Standard14::CourierBoldOblique => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/courier/ucrbo8a.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/liberation2/LiberationMono-BoldItalic.ttf",
                false,
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf",
                false,
            ),
            (
                "/System/Library/Fonts/Supplemental/Courier New Bold Italic.ttf",
                false,
            ),
            ("/System/Library/Fonts/Courier.ttc", false),
            (r"C:\Windows\Fonts\courbi.ttf", false),
        ],
        Standard14::Symbol => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/symbol/usyr.pfb",
                true,
            ),
            ("/System/Library/Fonts/Symbol.ttf", false),
            (r"C:\Windows\Fonts\symbol.ttf", false),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                false,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", false),
        ],
        Standard14::ZapfDingbats => &[
            (
                "/usr/share/texlive/texmf-dist/fonts/type1/urw/zapfding/uzdr.pfb",
                true,
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                false,
            ),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", false),
            (r"C:\Windows\Fonts\wingding.ttf", false),
            (r"C:\Windows\Fonts\arial.ttf", false),
        ],
    };

    if prefer_ttf {
        for &(path, is_type1) in candidates {
            if !is_type1 && let Ok(bytes) = std::fs::read(path) {
                return Some(FallbackFontBytes {
                    bytes: Arc::new(bytes),
                    is_type1,
                });
            }
        }
    }
    for &(path, is_type1) in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            return Some(FallbackFontBytes {
                bytes: Arc::new(bytes),
                is_type1,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard14_index_roundtrip() {
        for idx in 0..18u8 {
            let kind = Standard14::from_index(idx).expect("valid Standard14 slot");
            assert_eq!(kind.index(), idx as usize);
        }
        assert!(Standard14::from_index(18).is_none());
        assert!(Standard14::from_index(255).is_none());
    }

    #[test]
    fn register_standard14_font_and_mask() {
        let _ = take_missing_standard14_mask();
        MISSING_STD14_MASK.fetch_or(1u32 << Standard14::Symbol.index(), Ordering::Relaxed);
        let mask = take_missing_standard14_mask();
        assert_ne!(mask & (1u32 << Standard14::Symbol.index()), 0);
        assert_eq!(take_missing_standard14_mask(), 0);

        register_standard14_font(Standard14::ZapfDingbats, vec![1, 2, 3, 4], false);
        assert_ne!(
            registered_standard14_mask() & (1u32 << Standard14::ZapfDingbats.index()),
            0
        );
        let loaded = load_standard14(Standard14::ZapfDingbats).expect("registered font");
        assert_eq!(loaded.bytes.as_slice(), &[1, 2, 3, 4]);
        assert!(!loaded.is_type1);

        // Clean up the test slot so other tests in the process continue using system fonts.
        if let Some(lock) = REGISTERED_STD14.get()
            && let Ok(mut guard) = lock.write()
        {
            guard[Standard14::ZapfDingbats.index()] = None;
        }
        crate::loader::clear_font_cache();
    }
}
