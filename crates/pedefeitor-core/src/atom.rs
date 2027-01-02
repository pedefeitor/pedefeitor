use bumpalo::Bump;
use bytemuck::{Pod, Zeroable};

/// Pre-interned 16-bit PDF name identifier.
///
/// - `Atom(0)` is reserved for empty/unknown.
/// - `Atom(1..=STATIC_ATOM_COUNT)` are compile-time standard PDF keys (~260 keys).
/// - `Atom(0x8000..=0xFFFF)` are dynamically interned per-document/per-arena keys
///   (e.g., `/F1`, `/Im0`, `/GS1`).
#[repr(transparent)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Pod, Zeroable)]
pub struct Atom(pub u16);

pub const DYNAMIC_ATOM_BIT: u16 = 0x8000;

macro_rules! define_static_atoms {
    ($($const_name:ident => $lit:literal),* $(,)?) => {
        #[allow(non_camel_case_types, non_upper_case_globals, clippy::upper_case_acronyms)]
        #[repr(u16)]
        #[derive(Copy, Clone)]
        enum StaticAtomIndex {
            _Reserved = 0,
            $($const_name,)*
            _Count,
        }

        impl Atom {
            pub const UNKNOWN: Self = Self(0);
            $(
                pub const $const_name: Self = Self(StaticAtomIndex::$const_name as u16);
            )*
        }

        pub const STATIC_ATOM_COUNT: u16 = (StaticAtomIndex::_Count as u16) - 1;

        pub static STATIC_ATOM_NAMES: &[&[u8]] = &[
            b"",
            $($lit,)*
        ];

        /// Static O(1) lookup for standard PDF names (without leading `/`).
        /// Uses a compile-time length-bucketed dispatch table compiled to jump/cmp trees
        /// with zero heap allocation.
        #[inline]
        pub fn lookup_static_atom(name: &[u8]) -> Option<Atom> {
            match name {
                $($lit => Some(Atom::$const_name),)*
                _ => None,
            }
        }
    };
}

// ~260 standard PDF 1.4 / 1.7 / 2.0 dictionary keys, filter names, color spaces,
// blend modes, font encodings, and inline image abbreviations.
define_static_atoms! {
    // Document / Catalog / Page Tree
    TYPE => b"Type",
    CATALOG => b"Catalog",
    PAGES => b"Pages",
    PAGE => b"Page",
    KIDS => b"Kids",
    COUNT => b"Count",
    PARENT => b"Parent",
    ROOT => b"Root",
    INFO => b"Info",
    SIZE => b"Size",
    PREV => b"Prev",
    XREF => b"XRef",
    XREF_STM => b"XRefStm",
    OBJ_STM => b"ObjStm",
    FIRST => b"First",
    EXTENDS => b"Extends",
    ENCRYPT => b"Encrypt",
    ID => b"ID",
    INDEX => b"Index",
    LINEARIZED => b"Linearized",
    VERSION => b"Version",
    OUTLINES => b"Outlines",
    ANNOTS => b"Annots",
    STRUCT_TREE_ROOT => b"StructTreeRoot",
    OC_PROPERTIES => b"OCProperties",
    OCGS => b"OCGs",
    OCG => b"OCG",
    OCMD => b"OCMD",
    OC => b"OC",
    BASE_STATE => b"BaseState",
    VE => b"VE",
    ANY_ON => b"AnyOn",
    ALL_ON => b"AllOn",
    ANY_OFF => b"AnyOff",
    ALL_OFF => b"AllOff",
    AND => b"And",
    OR => b"Or",
    NOT => b"Not",
    STATE => b"State",
    ON => b"ON",
    OFF => b"OFF",

    // Page Geometry & Resources
    MEDIA_BOX => b"MediaBox",
    CROP_BOX => b"CropBox",
    BLEED_BOX => b"BleedBox",
    TRIM_BOX => b"TrimBox",
    ART_BOX => b"ArtBox",
    ROTATE => b"Rotate",
    USER_UNIT => b"UserUnit",
    RESOURCES => b"Resources",
    CONTENTS => b"Contents",
    FONT => b"Font",
    XOBJECT => b"XObject",
    EXT_G_STATE => b"ExtGState",
    COLOR_SPACE => b"ColorSpace",
    PATTERN => b"Pattern",
    SHADING => b"Shading",
    PROPERTIES => b"Properties",
    PROC_SET => b"ProcSet",

    // Streams & Filters
    LENGTH => b"Length",
    DL => b"DL",
    FILTER => b"Filter",
    DECODE_PARMS => b"DecodeParms",
    F => b"F",
    F_FILTER => b"FFilter",
    F_DECODE_PARMS => b"FDecodeParms",
    FLATE_DECODE => b"FlateDecode",
    BROTLI_DECODE => b"BrotliDecode",
    DCT_DECODE => b"DCTDecode",
    ASCII_HEX_DECODE => b"ASCIIHexDecode",
    ASCII85_DECODE => b"ASCII85Decode",
    LZW_DECODE => b"LZWDecode",
    RUN_LENGTH_DECODE => b"RunLengthDecode",
    CCITT_FAX_DECODE => b"CCITTFaxDecode",
    JBIG2_DECODE => b"JBIG2Decode",
    JPX_DECODE => b"JPXDecode",
    CRYPT => b"Crypt",
    // Inline image filter abbreviations
    FL => b"Fl",
    AHX => b"AHx",
    A85 => b"A85",
    LZW => b"LZW",
    RL => b"RL",
    CCF => b"CCF",
    DCT => b"DCT",

    // Filter DecodeParms
    PREDICTOR => b"Predictor",
    COLORS => b"Colors",
    BITS_PER_COMPONENT => b"BitsPerComponent",
    BPC => b"BPC",
    COLUMNS => b"Columns",
    EARLY_CHANGE => b"EarlyChange",
    K => b"K",
    END_OF_LINE => b"EndOfLine",
    ENCODED_BYTE_ALIGN => b"EncodedByteAlign",
    ROWS => b"Rows",
    END_OF_BLOCK => b"EndOfBlock",
    BLACK_IS_1 => b"BlackIs1",
    DAMAGED_ROWS_BEFORE_ERROR => b"DamagedRowsBeforeError",
    COLOR_TRANSFORM => b"ColorTransform",
    JBIG2_GLOBALS => b"JBIG2Globals",

    // XObjects (Form & Image)
    SUBTYPE => b"Subtype",
    FORM => b"Form",
    FORM_TYPE => b"FormType",
    BBOX => b"BBox",
    MATRIX => b"Matrix",
    IMAGE => b"Image",
    WIDTH => b"Width",
    HEIGHT => b"Height",
    W => b"W",
    H => b"H",
    IMAGE_MASK => b"ImageMask",
    IM => b"IM",
    MASK => b"Mask",
    SMASK => b"SMask",
    SMASK_IN_DATA => b"SMaskInData",
    MATTE => b"Matte",
    DECODE => b"Decode",
    D => b"D",
    INTERPOLATE => b"Interpolate",
    I => b"I",
    INTENT => b"Intent",
    CS => b"CS",
    G => b"G",
    RGB => b"RGB",
    CMYK => b"CMYK",

    // Transparency / ExtGState / Blend Modes
    GROUP => b"Group",
    TRANSPARENCY => b"Transparency",
    S => b"S",
    BC => b"BC",
    TR => b"TR",
    TR2 => b"TR2",
    ALPHA => b"Alpha",
    LUMINOSITY => b"Luminosity",
    BM => b"BM",
    CA_LOWER => b"ca",
    CA_UPPER => b"CA",
    AIS => b"AIS",
    TK => b"TK",
    OP_UPPER => b"OP",
    OP_LOWER => b"op",
    OPM => b"OPM",
    LW => b"LW",
    LC => b"LC",
    LJ => b"LJ",
    ML => b"ML",
    RI => b"RI",
    SA => b"SA",
    SM => b"SM",
    FL_KEY => b"FL",
    HT => b"HT",
    BG => b"BG",
    BG2 => b"BG2",
    UCR => b"UCR",
    UCR2 => b"UCR2",
    NORMAL => b"Normal",
    COMPATIBLE => b"Compatible",
    MULTIPLY => b"Multiply",
    SCREEN => b"Screen",
    OVERLAY => b"Overlay",
    DARKEN => b"Darken",
    LIGHTEN => b"Lighten",
    COLOR_DODGE => b"ColorDodge",
    COLOR_BURN => b"ColorBurn",
    HARD_LIGHT => b"HardLight",
    SOFT_LIGHT => b"SoftLight",
    DIFFERENCE => b"Difference",
    EXCLUSION => b"Exclusion",
    HUE => b"Hue",
    SATURATION => b"Saturation",
    COLOR => b"Color",

    // Fonts & Encodings
    BASE_FONT => b"BaseFont",
    ENCODING => b"Encoding",
    BASE_ENCODING => b"BaseEncoding",
    DIFFERENCES => b"Differences",
    TO_UNICODE => b"ToUnicode",
    USE_CMAP => b"UseCMap",
    FONT_DESCRIPTOR => b"FontDescriptor",
    FIRST_CHAR => b"FirstChar",
    LAST_CHAR => b"LastChar",
    WIDTHS => b"Widths",
    MISSING_WIDTH => b"MissingWidth",
    FONT_BBOX => b"FontBBox",
    FONT_FILE => b"FontFile",
    FONT_FILE2 => b"FontFile2",
    FONT_FILE3 => b"FontFile3",
    FONT_NAME => b"FontName",
    DESCENDANT_FONTS => b"DescendantFonts",
    CID_SYSTEM_INFO => b"CIDSystemInfo",
    CID_TO_GID_MAP => b"CIDToGIDMap",
    DW => b"DW",
    DW2 => b"DW2",
    W2 => b"W2",
    CHAR_PROCS => b"CharProcs",
    FONT_MATRIX => b"FontMatrix",
    REGISTRY => b"Registry",
    ORDERING => b"Ordering",
    SUPPLEMENT => b"Supplement",
    FLAGS => b"Flags",
    ITALIC_ANGLE => b"ItalicAngle",
    ASCENT => b"Ascent",
    DESCENT => b"Descent",
    CAP_HEIGHT => b"CapHeight",
    X_HEIGHT => b"XHeight",
    STEM_V => b"StemV",
    STEM_H => b"StemH",
    AVG_WIDTH => b"AvgWidth",
    MAX_WIDTH => b"MaxWidth",
    LENGTH1 => b"Length1",
    LENGTH2 => b"Length2",
    LENGTH3 => b"Length3",
    TYPE0 => b"Type0",
    TYPE1 => b"Type1",
    MM_TYPE1 => b"MMType1",
    TYPE3 => b"Type3",
    TRUE_TYPE => b"TrueType",
    CID_FONT_TYPE0 => b"CIDFontType0",
    CID_FONT_TYPE2 => b"CIDFontType2",
    CID_FONT_TYPE0C => b"CIDFontType0C",
    OPEN_TYPE => b"OpenType",
    TYPE1C => b"Type1C",
    IDENTITY => b"Identity",
    IDENTITY_H => b"Identity-H",
    IDENTITY_V => b"Identity-V",
    WIN_ANSI_ENCODING => b"WinAnsiEncoding",
    MAC_ROMAN_ENCODING => b"MacRomanEncoding",
    MAC_EXPERT_ENCODING => b"MacExpertEncoding",
    STANDARD_ENCODING => b"StandardEncoding",
    PDF_DOC_ENCODING => b"PDFDocEncoding",

    // Color Spaces
    DEVICE_GRAY => b"DeviceGray",
    DEVICE_RGB => b"DeviceRGB",
    DEVICE_CMYK => b"DeviceCMYK",
    CAL_GRAY => b"CalGray",
    CAL_RGB => b"CalRGB",
    LAB => b"Lab",
    ICC_BASED => b"ICCBased",
    INDEXED => b"Indexed",
    SEPARATION => b"Separation",
    DEVICE_N => b"DeviceN",
    N => b"N",
    ALTERNATE => b"Alternate",
    RANGE => b"Range",
    WHITE_POINT => b"WhitePoint",
    BLACK_POINT => b"BlackPoint",
    GAMMA => b"Gamma",
    ALL => b"All",
    NONE => b"None",

    // Shadings, Functions, Patterns
    SHADING_TYPE => b"ShadingType",
    COORDS => b"Coords",
    DOMAIN => b"Domain",
    FUNCTION => b"Function",
    EXTEND => b"Extend",
    BACKGROUND => b"Background",
    ANTI_ALIAS => b"AntiAlias",
    FUNCTION_TYPE => b"FunctionType",
    C0 => b"C0",
    C1 => b"C1",
    FUNCTIONS => b"Functions",
    BOUNDS => b"Bounds",
    ENCODE => b"Encode",
    ORDER => b"Order",
    BITS_PER_SAMPLE => b"BitsPerSample",
    BITS_PER_COORDINATE => b"BitsPerCoordinate",
    BITS_PER_FLAG => b"BitsPerFlag",
    VERTICES_PER_ROW => b"VerticesPerRow",
    PATTERN_TYPE => b"PatternType",
    PAINT_TYPE => b"PaintType",
    TILING_TYPE => b"TilingType",
    X_STEP => b"XStep",
    Y_STEP => b"YStep",

    // Annotations & Appearances
    AP => b"AP",
    AS => b"AS",
    RECT => b"Rect",
    WIDGET => b"Widget",
    STAMP => b"Stamp",
    POPUP => b"Popup",
    LINK => b"Link",
    APPEARANCE => b"Appearance",
    BORDER => b"Border",
    BS => b"BS",
    MK => b"MK",
    DA => b"DA",
    V => b"V",
    T => b"T",
    FT => b"FT",
    P => b"P",
    R => b"R",
    O => b"O",
    U => b"U",
    CF => b"CF",
    CFM => b"CFM",
    STM_F => b"StmF",
    STR_F => b"StrF",
    ENCRYPT_METADATA => b"EncryptMetadata",
    OE => b"OE",
    UE => b"UE",
    PERMS => b"Perms",
    AESV2 => b"AESV2",
    AESV3 => b"AESV3",
    V2 => b"V2",
    STANDARD => b"Standard",
    METADATA => b"Metadata",
    NAME => b"Name",

    // Name / Number Trees & PDF 2.0 (ISO 32000-2) Keys
    NAMES => b"Names",
    NUMS => b"Nums",
    LIMITS => b"Limits",
    PAGE_LABELS => b"PageLabels",
    DESTS => b"Dests",
    USE_BLACK_PT_COMP => b"UseBlackPtComp",
    HT_ORIGIN => b"HTOrigin",
    OUTPUT_INTENTS => b"OutputIntents",
    AF => b"AF",
    DPART_ROOT => b"DPartRoot",
    NAMESPACES => b"Namespaces",
    EXTENSIONS => b"Extensions",
    DEFAULT => b"Default",
    CHAR_SET => b"CharSet",
    LANG => b"Lang",
}

impl Atom {
    #[inline]
    pub const fn is_static(self) -> bool {
        self.0 > 0 && self.0 <= STATIC_ATOM_COUNT
    }

    #[inline]
    pub const fn is_dynamic(self) -> bool {
        (self.0 & DYNAMIC_ATOM_BIT) != 0
    }

    #[inline]
    pub fn static_name(self) -> Option<&'static [u8]> {
        if self.is_static() {
            STATIC_ATOM_NAMES.get(self.0 as usize).copied()
        } else {
            None
        }
    }
}

/// Arena-allocated dynamic atom interner for non-standard PDF names (e.g., `/F1`, `/Im0`, `/GS0`).
/// Uses open-addressed hash slots stored in a `bumpalo::Bump` arena — zero `HashMap` or `String`.
pub struct AtomInterner<'arena> {
    bump: &'arena Bump,
    names: bumpalo::collections::Vec<'arena, &'arena [u8]>,
    /// Open-addressed hash table mapping hash -> `index + 1` (0 = empty).
    buckets: bumpalo::collections::Vec<'arena, u16>,
}

impl<'arena> AtomInterner<'arena> {
    pub fn new(bump: &'arena Bump) -> Self {
        let mut buckets = bumpalo::collections::Vec::new_in(bump);
        buckets.resize(256, 0);
        Self {
            bump,
            names: bumpalo::collections::Vec::with_capacity_in(64, bump),
            buckets,
        }
    }

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        xxhash_rust::xxh3::xxh3_64(bytes)
    }

    /// Intern a PDF name (without leading `/`). Static keys return immediately with zero allocation.
    #[inline]
    pub fn intern(&mut self, name: &[u8]) -> Atom {
        if let Some(a) = lookup_static_atom(name) {
            return a;
        }
        if name.is_empty() {
            return Atom::UNKNOWN;
        }
        self.intern_dynamic(name)
    }

    /// Lookup a name without inserting it.
    #[inline]
    pub fn lookup(&self, name: &[u8]) -> Option<Atom> {
        if let Some(a) = lookup_static_atom(name) {
            return Some(a);
        }
        if name.is_empty() || self.names.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut slot = (Self::hash_bytes(name) as usize) & mask;
        loop {
            let entry = self.buckets[slot];
            if entry == 0 {
                return None;
            }
            let idx = (entry - 1) as usize;
            if self.names[idx] == name {
                return Some(Atom(DYNAMIC_ATOM_BIT | (idx as u16)));
            }
            slot = (slot + 1) & mask;
        }
    }

    fn intern_dynamic(&mut self, name: &[u8]) -> Atom {
        // Grow table when load factor > 65%.
        if (self.names.len() + 1) * 3 >= self.buckets.len() * 2 {
            self.rehash();
        }
        let mask = self.buckets.len() - 1;
        let mut slot = (Self::hash_bytes(name) as usize) & mask;
        loop {
            let entry = self.buckets[slot];
            if entry == 0 {
                let idx = self.names.len();
                if idx >= 0x7FFE {
                    return Atom::UNKNOWN;
                }
                let copied = self.bump.alloc_slice_copy(name);
                self.names.push(copied);
                self.buckets[slot] = (idx + 1) as u16;
                return Atom(DYNAMIC_ATOM_BIT | (idx as u16));
            }
            let idx = (entry - 1) as usize;
            if self.names[idx] == name {
                return Atom(DYNAMIC_ATOM_BIT | (idx as u16));
            }
            slot = (slot + 1) & mask;
        }
    }

    fn rehash(&mut self) {
        let new_cap = (self.buckets.len() * 2).min(65536);
        let mut new_buckets = bumpalo::collections::Vec::new_in(self.bump);
        new_buckets.resize(new_cap, 0);
        let mask = new_cap - 1;
        for (idx, name) in self.names.iter().enumerate() {
            let mut slot = (Self::hash_bytes(name) as usize) & mask;
            while new_buckets[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            new_buckets[slot] = (idx + 1) as u16;
        }
        self.buckets = new_buckets;
    }

    #[inline]
    pub fn resolve(&self, atom: Atom) -> Option<&[u8]> {
        if let Some(s) = atom.static_name() {
            return Some(s);
        }
        if atom.is_dynamic() {
            let idx = (atom.0 & !DYNAMIC_ATOM_BIT) as usize;
            return self.names.get(idx).copied();
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_atoms_roundtrip() {
        const { assert!(STATIC_ATOM_COUNT >= 230) };
        assert_eq!(lookup_static_atom(b"Type"), Some(Atom::TYPE));
        assert_eq!(lookup_static_atom(b"FlateDecode"), Some(Atom::FLATE_DECODE));
        assert_eq!(
            lookup_static_atom(b"BrotliDecode"),
            Some(Atom::BROTLI_DECODE)
        );
        assert_eq!(lookup_static_atom(b"SMask"), Some(Atom::SMASK));
        assert_eq!(Atom::SMASK.static_name(), Some(b"SMask".as_slice()));
        assert_eq!(lookup_static_atom(b"F1"), None);
    }

    #[test]
    fn dynamic_interner_deduplicates() {
        let bump = Bump::new();
        let mut interner = AtomInterner::new(&bump);
        let a1 = interner.intern(b"F1");
        let a2 = interner.intern(b"Im0");
        let a3 = interner.intern(b"F1");
        assert!(a1.is_dynamic());
        assert_eq!(a1, a3);
        assert_ne!(a1, a2);
        assert_eq!(interner.resolve(a1), Some(b"F1".as_slice()));
        assert_eq!(interner.intern(b"Pages"), Atom::PAGES);
    }
}
