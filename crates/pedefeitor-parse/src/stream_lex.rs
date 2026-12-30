//! Zero-copy chunk-streaming PDF content-stream token cursor (`StreamingTokenCursor`).
//!
//! Designed to consume directly from a refilling `64 KiB` L1d ring window (`L1StreamRing`) without
//! ever requiring the full decompressed content stream in heap memory. Also exposes a thin
//! zero-overhead wrapper (`SliceTokenCursor`) over complete `&[u8]` slices.

use crate::num::parse_f64_fast;
use crate::simd_lex::{is_pdf_sep, is_pdf_ws};

/// Zero-copy token borrowed directly from the active refilling slice window.
#[derive(Debug, Clone, PartialEq)]
pub enum ChunkToken<'a> {
    /// Numeric literal parsed via SWAR/fast-path `parse_f64_fast`.
    Number(f64),
    /// PDF name token without its leading `'/'`.
    Name(&'a [u8]),
    /// Raw PDF literal string bytes inside outer `(...)` (with balanced nested parens preserved).
    LitString(&'a [u8]),
    /// Raw PDF hex string bytes inside `<...>` (excluding delimiters).
    HexString(&'a [u8]),
    /// `'['`
    ArrayStart,
    /// `']'`
    ArrayEnd,
    /// `"<<"`
    DictStart,
    /// `">>"`
    DictEnd,
    /// PDF content operator word (e.g. `m`, `l`, `c`, `re`, `f`, `S`, `Tj`, `TJ`, `q`, `Q`, `BI`, `ID`, `EI`).
    Operator(&'a [u8]),
}

/// Outcome of polling `StreamingTokenCursor::next_in_window(window, eof)`.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenStep<'a> {
    /// A complete token was scanned; advance the window by `consumed` bytes.
    Token {
        token: ChunkToken<'a>,
        consumed: usize,
    },
    /// Token crosses the end of the current non-EOF window; drop `consumed` leading whitespace/comment
    /// bytes, compact/refill the ring buffer, and call again.
    NeedRefill { consumed: usize },
    /// End of stream reached (`eof == true` and only whitespace/comments remained).
    Eof { consumed: usize },
}

/// Stateful chunk-streaming PDF content-stream lexer cursor operating on sliding byte windows.
///
/// Tracks cross-window comment skipping so even multi-kilobyte `%...` comments never stall a
/// small sliding window, and cleanly reports `TokenStep::NeedRefill` whenever a token touches
/// the end of a non-EOF buffer.
#[derive(Debug, Copy, Clone, Default)]
pub struct StreamingTokenCursor {
    in_comment: bool,
}

impl StreamingTokenCursor {
    #[inline]
    pub const fn new() -> Self {
        Self { in_comment: false }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.in_comment = false;
    }

    /// Scan the next PDF content-stream token from `window`.
    ///
    /// When `eof == false`, if a token reaches the very end of `window` without seeing its
    /// terminating delimiter/whitespace, returns `TokenStep::NeedRefill { consumed }` where
    /// `consumed` is the count of leading whitespace/comment bytes safe to discard immediately.
    #[inline]
    pub fn next_in_window<'a>(&mut self, window: &'a [u8], eof: bool) -> TokenStep<'a> {
        let len = window.len();
        let mut pos = 0usize;

        // 1. Skip whitespace and `%...\r|\n` comments (spanning across windows if needed).
        while pos < len {
            if self.in_comment {
                while pos < len && window[pos] != b'\n' && window[pos] != b'\r' {
                    pos += 1;
                }
                if pos < len {
                    self.in_comment = false;
                    pos += 1;
                } else {
                    return if eof {
                        self.in_comment = false;
                        TokenStep::Eof { consumed: pos }
                    } else {
                        TokenStep::NeedRefill { consumed: pos }
                    };
                }
                continue;
            }
            let b = window[pos];
            if is_pdf_ws(b) {
                pos += 1;
            } else if b == b'%' {
                self.in_comment = true;
                pos += 1;
            } else {
                break;
            }
        }

        if pos >= len {
            return if eof {
                TokenStep::Eof { consumed: pos }
            } else {
                TokenStep::NeedRefill { consumed: pos }
            };
        }

        let token_start = pos;
        let b = window[pos];
        match b {
            b'[' => TokenStep::Token {
                token: ChunkToken::ArrayStart,
                consumed: pos + 1,
            },
            b']' => TokenStep::Token {
                token: ChunkToken::ArrayEnd,
                consumed: pos + 1,
            },
            b'<' => {
                if pos + 1 >= len {
                    if !eof {
                        return TokenStep::NeedRefill {
                            consumed: token_start,
                        };
                    }
                    // Trailing lone '<' at EOF -> empty hex string
                    return TokenStep::Token {
                        token: ChunkToken::HexString(&[]),
                        consumed: len,
                    };
                }
                if window[pos + 1] == b'<' {
                    return TokenStep::Token {
                        token: ChunkToken::DictStart,
                        consumed: pos + 2,
                    };
                }
                // Hex string `<...>`
                let body_start = pos + 1;
                let mut i = body_start;
                while i < len && window[i] != b'>' {
                    i += 1;
                }
                if i < len {
                    TokenStep::Token {
                        token: ChunkToken::HexString(&window[body_start..i]),
                        consumed: i + 1,
                    }
                } else if eof {
                    TokenStep::Token {
                        token: ChunkToken::HexString(&window[body_start..len]),
                        consumed: len,
                    }
                } else {
                    TokenStep::NeedRefill {
                        consumed: token_start,
                    }
                }
            }
            b'>' => {
                if pos + 1 >= len && !eof {
                    return TokenStep::NeedRefill {
                        consumed: token_start,
                    };
                }
                if pos + 1 < len && window[pos + 1] == b'>' {
                    TokenStep::Token {
                        token: ChunkToken::DictEnd,
                        consumed: pos + 2,
                    }
                } else {
                    // Stray '>' -> skip single byte and continue
                    TokenStep::Token {
                        token: ChunkToken::Operator(&window[pos..pos + 1]),
                        consumed: pos + 1,
                    }
                }
            }
            b'/' => {
                let name_start = pos + 1;
                let mut i = name_start;
                while i < len && !is_pdf_sep(window[i]) {
                    i += 1;
                }
                if i == len && !eof {
                    return TokenStep::NeedRefill {
                        consumed: token_start,
                    };
                }
                TokenStep::Token {
                    token: ChunkToken::Name(&window[name_start..i]),
                    consumed: i,
                }
            }
            b'(' => {
                // Balanced nested parenthesis literal string with backslash escapes.
                let body_start = pos + 1;
                let mut i = body_start;
                let mut depth = 1u32;
                while i < len {
                    let ch = window[i];
                    if ch == b'\\' {
                        if i + 1 >= len {
                            if eof {
                                break;
                            }
                            return TokenStep::NeedRefill {
                                consumed: token_start,
                            };
                        }
                        i += 2;
                        continue;
                    } else if ch == b'(' {
                        depth = depth.saturating_add(1);
                    } else if ch == b')' {
                        depth -= 1;
                        if depth == 0 {
                            return TokenStep::Token {
                                token: ChunkToken::LitString(&window[body_start..i]),
                                consumed: i + 1,
                            };
                        }
                    }
                    i += 1;
                }
                if eof {
                    TokenStep::Token {
                        token: ChunkToken::LitString(&window[body_start..len]),
                        consumed: len,
                    }
                } else {
                    TokenStep::NeedRefill {
                        consumed: token_start,
                    }
                }
            }
            b')' | b'{' | b'}' => TokenStep::Token {
                token: ChunkToken::Operator(&window[pos..pos + 1]),
                consumed: pos + 1,
            },
            _ => {
                // Number or operator word delimited by PDF separator.
                let mut i = pos;
                while i < len && !is_pdf_sep(window[i]) {
                    i += 1;
                }
                if i == len && !eof {
                    return TokenStep::NeedRefill {
                        consumed: token_start,
                    };
                }
                let word = &window[pos..i];
                let first = word[0];
                if (first.is_ascii_digit() || first == b'-' || first == b'+' || first == b'.')
                    && let Some(val) = parse_f64_fast(word)
                {
                    return TokenStep::Token {
                        token: ChunkToken::Number(val),
                        consumed: i,
                    };
                }
                TokenStep::Token {
                    token: ChunkToken::Operator(word),
                    consumed: i,
                }
            }
        }
    }
}

/// Thin full-slice wrapper over `StreamingTokenCursor` for slices already in memory
/// (e.g. parallel prefix-sum chunks or tests).
pub struct SliceTokenCursor<'a> {
    data: &'a [u8],
    pos: usize,
    inner: StreamingTokenCursor,
}

impl<'a> SliceTokenCursor<'a> {
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            inner: StreamingTokenCursor::new(),
        }
    }

    #[inline]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub const fn remaining(&self) -> &'a [u8] {
        // SAFETY/bounds: `pos` is always maintained `<= data.len()`.
        self.data.split_at(self.pos).1
    }

    #[inline]
    pub fn set_pos(&mut self, new_pos: usize) {
        self.pos = new_pos.min(self.data.len());
        self.inner.reset();
    }

    #[inline]
    pub fn next_token(&mut self) -> Option<ChunkToken<'a>> {
        match self.inner.next_in_window(&self.data[self.pos..], true) {
            TokenStep::Token { token, consumed } => {
                self.pos += consumed;
                Some(token)
            }
            TokenStep::NeedRefill { consumed } | TokenStep::Eof { consumed } => {
                self.pos += consumed;
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum OwnedTok {
        Num(i64),
        Name(Vec<u8>),
        Lit(Vec<u8>),
        Hex(Vec<u8>),
        ArrS,
        ArrE,
        DictS,
        DictE,
        Op(Vec<u8>),
    }

    fn to_owned(t: ChunkToken<'_>) -> OwnedTok {
        match t {
            ChunkToken::Number(v) => OwnedTok::Num((v * 1000.0).round() as i64),
            ChunkToken::Name(b) => OwnedTok::Name(b.to_vec()),
            ChunkToken::LitString(b) => OwnedTok::Lit(b.to_vec()),
            ChunkToken::HexString(b) => OwnedTok::Hex(b.to_vec()),
            ChunkToken::ArrayStart => OwnedTok::ArrS,
            ChunkToken::ArrayEnd => OwnedTok::ArrE,
            ChunkToken::DictStart => OwnedTok::DictS,
            ChunkToken::DictEnd => OwnedTok::DictE,
            ChunkToken::Operator(b) => OwnedTok::Op(b.to_vec()),
        }
    }

    #[test]
    fn streaming_cursor_matches_full_slice_across_arbitrary_window_sizes() {
        let stream = b"q 1 0 0 1 72.5 -12.25 cm % comment with (paren) and [brackets]\n\
            /F1 12 Tf BT (Hello (nested \\) \\\\ world)!) Tj [<4865> -120 (lo)] TJ ET \
            << /MCID 0 >> BDC 10 20 30 40 re f EMC Q";

        // Ground truth from full slice
        let mut full = SliceTokenCursor::new(stream);
        let mut expected = Vec::new();
        while let Some(tok) = full.next_token() {
            expected.push(to_owned(tok));
        }
        assert!(expected.len() >= 25);

        // Feed through tiny sliding windows (including 32, 41, 64, 97 bytes)
        for chunk_step in [1usize, 3, 7, 13, 32, 41, 64, 97] {
            let mut cursor = StreamingTokenCursor::new();
            let mut got = Vec::new();
            let mut buf = Vec::new();
            let mut src_pos = 0usize;

            loop {
                let eof = src_pos >= stream.len();
                match cursor.next_in_window(&buf, eof) {
                    TokenStep::Token { token, consumed } => {
                        got.push(to_owned(token));
                        buf.drain(..consumed);
                    }
                    TokenStep::NeedRefill { consumed } => {
                        buf.drain(..consumed);
                        assert!(!eof, "NeedRefill returned at EOF");
                        let take = chunk_step.min(stream.len() - src_pos);
                        buf.extend_from_slice(&stream[src_pos..src_pos + take]);
                        src_pos += take;
                    }
                    TokenStep::Eof { consumed } => {
                        buf.drain(..consumed);
                        break;
                    }
                }
            }
            assert_eq!(got, expected, "mismatch for chunk_step={chunk_step}");
        }
    }
}
