//! Shared ITU-T T.88 (JBIG2 Annex E) & ISO/IEC 15444-1 (JPEG 2000 Annex C) MQ Arithmetic Coder.
//!
//! Packed 1-byte contexts (`MqContext`) keep JBIG2 Template-0 65,536-entry context tables at
//! `64 KiB` (fitting cleanly inside L1d / L2 cache) while enforcing strict step budgets against
//! hostile inputs.

use pedefeitor_core::{PdfError, Result};

/// One entry of the ITU-T T.88 Table E.1 / ISO/IEC 15444-1 Table C.2 probability estimation table.
#[derive(Copy, Clone, Debug)]
struct QeEntry {
    qe: u16,
    nmps: u8,
    nlps: u8,
    switch: u8,
}

const QE_TABLE: [QeEntry; 47] = [
    QeEntry {
        qe: 0x5601,
        nmps: 1,
        nlps: 1,
        switch: 1,
    },
    QeEntry {
        qe: 0x3401,
        nmps: 2,
        nlps: 6,
        switch: 0,
    },
    QeEntry {
        qe: 0x1801,
        nmps: 3,
        nlps: 9,
        switch: 0,
    },
    QeEntry {
        qe: 0x0AC1,
        nmps: 4,
        nlps: 12,
        switch: 0,
    },
    QeEntry {
        qe: 0x0521,
        nmps: 5,
        nlps: 29,
        switch: 0,
    },
    QeEntry {
        qe: 0x0221,
        nmps: 38,
        nlps: 33,
        switch: 0,
    },
    QeEntry {
        qe: 0x5601,
        nmps: 7,
        nlps: 6,
        switch: 1,
    },
    QeEntry {
        qe: 0x5401,
        nmps: 8,
        nlps: 14,
        switch: 0,
    },
    QeEntry {
        qe: 0x4801,
        nmps: 9,
        nlps: 14,
        switch: 0,
    },
    QeEntry {
        qe: 0x3801,
        nmps: 10,
        nlps: 14,
        switch: 0,
    },
    QeEntry {
        qe: 0x3001,
        nmps: 11,
        nlps: 17,
        switch: 0,
    },
    QeEntry {
        qe: 0x2401,
        nmps: 12,
        nlps: 18,
        switch: 0,
    },
    QeEntry {
        qe: 0x1C01,
        nmps: 13,
        nlps: 20,
        switch: 0,
    },
    QeEntry {
        qe: 0x1601,
        nmps: 29,
        nlps: 21,
        switch: 0,
    },
    QeEntry {
        qe: 0x5601,
        nmps: 15,
        nlps: 14,
        switch: 1,
    },
    QeEntry {
        qe: 0x5401,
        nmps: 16,
        nlps: 14,
        switch: 0,
    },
    QeEntry {
        qe: 0x5101,
        nmps: 17,
        nlps: 15,
        switch: 0,
    },
    QeEntry {
        qe: 0x4801,
        nmps: 18,
        nlps: 16,
        switch: 0,
    },
    QeEntry {
        qe: 0x3801,
        nmps: 19,
        nlps: 17,
        switch: 0,
    },
    QeEntry {
        qe: 0x3401,
        nmps: 20,
        nlps: 18,
        switch: 0,
    },
    QeEntry {
        qe: 0x3001,
        nmps: 21,
        nlps: 19,
        switch: 0,
    },
    QeEntry {
        qe: 0x2801,
        nmps: 22,
        nlps: 19,
        switch: 0,
    },
    QeEntry {
        qe: 0x2401,
        nmps: 23,
        nlps: 20,
        switch: 0,
    },
    QeEntry {
        qe: 0x2201,
        nmps: 24,
        nlps: 21,
        switch: 0,
    },
    QeEntry {
        qe: 0x1C01,
        nmps: 25,
        nlps: 22,
        switch: 0,
    },
    QeEntry {
        qe: 0x1801,
        nmps: 26,
        nlps: 23,
        switch: 0,
    },
    QeEntry {
        qe: 0x1601,
        nmps: 27,
        nlps: 24,
        switch: 0,
    },
    QeEntry {
        qe: 0x1401,
        nmps: 28,
        nlps: 25,
        switch: 0,
    },
    QeEntry {
        qe: 0x1201,
        nmps: 29,
        nlps: 26,
        switch: 0,
    },
    QeEntry {
        qe: 0x1101,
        nmps: 30,
        nlps: 27,
        switch: 0,
    },
    QeEntry {
        qe: 0x0AC1,
        nmps: 31,
        nlps: 28,
        switch: 0,
    },
    QeEntry {
        qe: 0x09C1,
        nmps: 32,
        nlps: 29,
        switch: 0,
    },
    QeEntry {
        qe: 0x08A1,
        nmps: 33,
        nlps: 30,
        switch: 0,
    },
    QeEntry {
        qe: 0x0521,
        nmps: 34,
        nlps: 31,
        switch: 0,
    },
    QeEntry {
        qe: 0x0441,
        nmps: 35,
        nlps: 32,
        switch: 0,
    },
    QeEntry {
        qe: 0x02A1,
        nmps: 36,
        nlps: 33,
        switch: 0,
    },
    QeEntry {
        qe: 0x0221,
        nmps: 37,
        nlps: 34,
        switch: 0,
    },
    QeEntry {
        qe: 0x0141,
        nmps: 38,
        nlps: 35,
        switch: 0,
    },
    QeEntry {
        qe: 0x0111,
        nmps: 39,
        nlps: 36,
        switch: 0,
    },
    QeEntry {
        qe: 0x0085,
        nmps: 40,
        nlps: 37,
        switch: 0,
    },
    QeEntry {
        qe: 0x0049,
        nmps: 41,
        nlps: 38,
        switch: 0,
    },
    QeEntry {
        qe: 0x0025,
        nmps: 42,
        nlps: 39,
        switch: 0,
    },
    QeEntry {
        qe: 0x0015,
        nmps: 43,
        nlps: 40,
        switch: 0,
    },
    QeEntry {
        qe: 0x0009,
        nmps: 44,
        nlps: 41,
        switch: 0,
    },
    QeEntry {
        qe: 0x0005,
        nmps: 45,
        nlps: 42,
        switch: 0,
    },
    QeEntry {
        qe: 0x0001,
        nmps: 45,
        nlps: 43,
        switch: 0,
    },
    QeEntry {
        qe: 0x5601,
        nmps: 46,
        nlps: 46,
        switch: 0,
    },
];

/// Packed 1-byte MQ probability context:
/// - Bits `0..=5`: state index (`0..=46`)
/// - Bit `7`: `MPS` (`0` or `1`)
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MqContext(u8);

impl MqContext {
    #[inline(always)]
    pub const fn new(state: u8, mps: u8) -> Self {
        Self((state & 0x3F) | ((mps & 1) << 7))
    }

    #[inline(always)]
    pub const fn state(self) -> u8 {
        self.0 & 0x3F
    }

    #[inline(always)]
    pub const fn mps(self) -> u8 {
        self.0 >> 7
    }

    #[inline(always)]
    fn set_state(&mut self, state: u8) {
        self.0 = (self.0 & 0x80) | (state & 0x3F);
    }

    #[inline(always)]
    fn toggle_mps(&mut self) {
        self.0 ^= 0x80;
    }
}

/// High-speed MQ arithmetic decoder implementing ITU-T T.88 Annex E & ISO/IEC 15444-1 Annex C.
pub struct MqDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    a: u32,
    c: u32,
    ct: u32,
    steps: u64,
    max_steps: u64,
}

impl<'a> MqDecoder<'a> {
    /// Default per-stream MQ decode step budget (`128M` decisions).
    pub const DEFAULT_MAX_STEPS: u64 = 128_000_000;

    /// Initialize an MQ decoder (`INITDEC`, ITU-T T.88 Fig. E.19 / ISO 15444-1 Fig. C.20).
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self::with_step_limit(data, Self::DEFAULT_MAX_STEPS)
    }

    /// Initialize an MQ decoder with a custom decision budget against hostile inputs.
    #[inline]
    pub fn with_step_limit(data: &'a [u8], max_steps: u64) -> Self {
        let b0 = data.first().copied().unwrap_or(0xFF) as u32;
        let mut dec = Self {
            data,
            pos: 0,
            a: 0x8000,
            c: b0 << 16,
            ct: 0,
            steps: 0,
            max_steps,
        };
        dec.byte_in();
        dec.c <<= 7;
        dec.ct = dec.ct.saturating_sub(7);
        dec.a = 0x8000;
        dec
    }

    #[inline(always)]
    pub fn add_steps(&mut self, n: u64) -> Result<()> {
        self.steps = self.steps.saturating_add(n);
        if self.steps > self.max_steps {
            Err(PdfError::LimitExceeded("mq_coder_step_limit"))
        } else {
            Ok(())
        }
    }

    #[inline(always)]
    pub fn check_budget(&self) -> Result<()> {
        if self.steps > self.max_steps {
            Err(PdfError::LimitExceeded("mq_coder_step_limit"))
        } else {
            Ok(())
        }
    }

    /// `BYTEIN` (ITU-T T.88 Fig. E.18 / ISO 15444-1 Fig. C.19).
    #[inline(always)]
    fn byte_in(&mut self) {
        let b = self.data.get(self.pos).copied().unwrap_or(0xFF);
        if b == 0xFF {
            let b1 = self.data.get(self.pos + 1).copied().unwrap_or(0xFF);
            if b1 > 0x8F {
                // Marker or virtual EOF: keep `pos` pinned and feed `0xFF00`.
                self.c = self.c.wrapping_add(0xFF00);
                self.ct = 8;
            } else {
                // Stuffed byte (`<= 0x8F`): advance and shift in 7 bits.
                self.pos += 1;
                self.c = self.c.wrapping_add((b1 as u32) << 9);
                self.ct = 7;
            }
        } else {
            self.pos += 1;
            let next_b = self.data.get(self.pos).copied().unwrap_or(0xFF);
            self.c = self.c.wrapping_add((next_b as u32) << 8);
            self.ct = 8;
        }
    }

    /// `RENORMD` (ITU-T T.88 Fig. E.14 / ISO 15444-1 Fig. C.18) using `leading_zeros` bulk shift.
    #[inline(always)]
    fn renormd(&mut self) {
        let mut shift = (self.a as u16).leading_zeros();
        while shift > self.ct {
            let s = self.ct;
            self.a <<= s;
            self.c <<= s;
            shift -= s;
            self.byte_in();
        }
        self.a <<= shift;
        self.c <<= shift;
        self.ct -= shift;
    }

    /// `DECODE` (ITU-T T.88 Fig. E.15 / ISO 15444-1 Fig. C.15) with MPS no-renorm fast path first.
    /// Returns the decoded binary decision (`0` or `1`).
    #[inline(always)]
    pub fn decode(&mut self, cx: &mut MqContext) -> u8 {
        let state = cx.state() as usize;
        // SAFETY: `MqContext::state` is always <= 46 when mutated only through `QE_TABLE`.
        let entry = unsafe { *QE_TABLE.get_unchecked(state.min(46)) };
        let qe = entry.qe as u32;
        let a = self.a - qe;
        let qe_shifted = qe << 16;
        if self.c >= qe_shifted {
            self.c -= qe_shifted;
            self.a = a;
            if (a & 0x8000) != 0 {
                return cx.mps();
            }
            // MPS_EXCHANGE (T.88 Fig. E.16 / ISO 15444-1 Fig. C.16)
            let d = if a < qe {
                let lps = cx.mps() ^ 1;
                if entry.switch != 0 {
                    cx.toggle_mps();
                }
                cx.set_state(entry.nlps);
                lps
            } else {
                cx.set_state(entry.nmps);
                cx.mps()
            };
            self.renormd();
            d
        } else {
            // LPS_EXCHANGE (T.88 Fig. E.17 / ISO 15444-1 Fig. C.17)
            let d = if a < qe {
                cx.set_state(entry.nmps);
                cx.mps()
            } else {
                let lps = cx.mps() ^ 1;
                if entry.switch != 0 {
                    cx.toggle_mps();
                }
                cx.set_state(entry.nlps);
                lps
            };
            self.a = qe;
            self.renormd();
            d
        }
    }

    /// Fast-skip up to `max_count` consecutive guaranteed-`0` MPS no-renorm decisions for context
    /// `cx` without touching `cx` or looping per bit. Returns `true` if ALL `max_count` bits were
    /// mathematically guaranteed `0` (and `a`/`c` were advanced by `max_count * qe`), or `false`
    /// leaving state untouched so the caller falls back to bit-by-bit `decode`.
    #[inline(always)]
    pub fn try_skip_mps_zeros(&mut self, cx: MqContext, count: u32) -> bool {
        if cx.mps() != 0 || count == 0 {
            return false;
        }
        let state = cx.state() as usize;
        // SAFETY: `MqContext::state` is always <= 46.
        let qe = unsafe { QE_TABLE.get_unchecked(state.min(46)).qe as u32 };
        let total_qe = qe.saturating_mul(count);
        let a_room = self.a.saturating_sub(0x8000);
        if total_qe <= a_room && (self.c >> 16) >= total_qe {
            self.a -= total_qe;
            self.c -= total_qe << 16;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ITU-T T.88 Annex H.2 normative MQ-coder test sequence (30 encoded bytes -> 32 decoded bytes).
    #[test]
    fn itu_t88_annex_h2_normative_mq_vector() {
        let encoded: [u8; 30] = [
            0x84, 0xC7, 0x3B, 0xFC, 0xE1, 0xA1, 0x43, 0x04, 0x02, 0x20, 0x00, 0x00, 0x41, 0x0D,
            0xBB, 0x86, 0xF4, 0x31, 0x7F, 0xFF, 0x88, 0xFF, 0x37, 0x47, 0x1A, 0xDB, 0x6A, 0xDF,
            0xFF, 0xAC,
        ];
        let expected: [u8; 32] = [
            0x00, 0x02, 0x00, 0x51, 0x00, 0x00, 0x00, 0xC0, 0x03, 0x52, 0x87, 0x2A, 0xAA, 0xAA,
            0xAA, 0xAA, 0x82, 0xC0, 0x20, 0x00, 0xFC, 0xD7, 0x9E, 0xF6, 0xBF, 0x7F, 0xED, 0x90,
            0x4F, 0x46, 0xA3, 0xBF,
        ];

        let mut dec = MqDecoder::new(&encoded);
        let mut cx = MqContext::default();
        let mut out = [0u8; 32];
        for byte in &mut out {
            let mut b = 0u8;
            for _ in 0..8 {
                b = (b << 1) | dec.decode(&mut cx);
            }
            *byte = b;
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn mq_coder_stripped_trailing_marker_still_decodes() {
        // Strip the trailing `0xFF 0xAC` marker — virtual 0xFF EOF must yield identical bits!
        let encoded_stripped: [u8; 28] = [
            0x84, 0xC7, 0x3B, 0xFC, 0xE1, 0xA1, 0x43, 0x04, 0x02, 0x20, 0x00, 0x00, 0x41, 0x0D,
            0xBB, 0x86, 0xF4, 0x31, 0x7F, 0xFF, 0x88, 0xFF, 0x37, 0x47, 0x1A, 0xDB, 0x6A, 0xDF,
        ];
        let expected: [u8; 32] = [
            0x00, 0x02, 0x00, 0x51, 0x00, 0x00, 0x00, 0xC0, 0x03, 0x52, 0x87, 0x2A, 0xAA, 0xAA,
            0xAA, 0xAA, 0x82, 0xC0, 0x20, 0x00, 0xFC, 0xD7, 0x9E, 0xF6, 0xBF, 0x7F, 0xED, 0x90,
            0x4F, 0x46, 0xA3, 0xBF,
        ];
        let mut dec = MqDecoder::new(&encoded_stripped);
        let mut cx = MqContext::default();
        let mut out = [0u8; 32];
        for byte in &mut out {
            let mut b = 0u8;
            for _ in 0..8 {
                b = (b << 1) | dec.decode(&mut cx);
            }
            *byte = b;
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn mq_coder_enforces_step_budget() {
        let mut dec = MqDecoder::with_step_limit(&[0xFF, 0xAC], 4);
        let mut cx = MqContext::default();
        for _ in 0..5 {
            let _ = dec.decode(&mut cx);
        }
        assert!(dec.add_steps(5).is_err());
        assert!(dec.check_budget().is_err());
    }
}
