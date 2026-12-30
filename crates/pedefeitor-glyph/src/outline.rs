//! Normalized object-space glyph outline representation extracted from `skrifa` / `read-fonts`.

/// Normalized raw glyph outline commands extracted from `skrifa` / `read-fonts` (in unit em space, Y up).
#[derive(Debug, Clone, Default)]
pub struct GlyphOutline {
    /// Verb bytes: `0=Move`, `1=Line`, `2=Quad`, `3=Cubic`, `4=Close`.
    pub verbs: Vec<u8>,
    /// Flat `f32` coordinates `(x, y, ...)` normalized to `1.0 / upem` (so 1.0 = 1 em).
    pub coords: Vec<f32>,
    /// Content-addressed 64-bit `xxh3_64` hash over quantized outline verbs & coordinates.
    pub contour_hash: u64,
}

impl GlyphOutline {
    /// Finalize and compute the `xxh3_64` contour hash over normalized outline commands.
    /// Identical font subsets across documents produce the exact same `contour_hash`!
    pub fn compute_hash(&mut self) {
        let mut buf = Vec::with_capacity(self.verbs.len() + self.coords.len() * 4);
        buf.extend_from_slice(&self.verbs);
        for &c in &self.coords {
            let q = (c * 16384.0).round() as i32;
            buf.extend_from_slice(&q.to_le_bytes());
        }
        self.contour_hash = xxhash_rust::xxh3::xxh3_64(&buf);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.verbs.is_empty()
    }
}
