use bytemuck::{Pod, Zeroable};

#[cfg(any(all(unix, not(target_arch = "wasm32")), test))]
use crate::platform::DARWIN_VM_PAGE_SIZE;
use crate::{PdfError, Result};

/// Zero-copy byte span into a PDF source slice or arena buffer.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Pod, Zeroable)]
pub struct Span {
    pub offset: u32,
    pub len: u32,
}

impl Span {
    pub const EMPTY: Self = Self { offset: 0, len: 0 };

    #[inline]
    pub const fn new(offset: u32, len: u32) -> Self {
        Self { offset, len }
    }

    #[inline]
    pub fn from_range(start: usize, end: usize) -> Result<Self> {
        if end < start {
            return Err(PdfError::Syntax {
                offset: start,
                msg: "inverted byte span",
            });
        }
        let offset =
            u32::try_from(start).map_err(|_| PdfError::LimitExceeded("span offset > 4 GiB"))?;
        let len =
            u32::try_from(end - start).map_err(|_| PdfError::LimitExceeded("span len > 4 GiB"))?;
        Ok(Self { offset, len })
    }

    #[inline]
    pub const fn end(self) -> usize {
        self.offset as usize + self.len as usize
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn slice(self, data: &[u8]) -> Result<&[u8]> {
        let start = self.offset as usize;
        let end = start
            .checked_add(self.len as usize)
            .ok_or(PdfError::Syntax {
                offset: start,
                msg: "span overflow",
            })?;
        data.get(start..end).ok_or(PdfError::Syntax {
            offset: start,
            msg: "span out of bounds",
        })
    }
}

/// Indirect PDF object number.
#[repr(transparent)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Pod, Zeroable)]
pub struct ObjId(pub u32);

/// Indirect object reference (`id generation R`).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct ObjRef {
    pub id: u32,
    pub generation: u16,
}

impl ObjRef {
    #[inline]
    pub const fn new(id: u32, generation: u16) -> Self {
        Self { id, generation }
    }

    #[inline]
    pub const fn obj_id(self) -> ObjId {
        ObjId(self.id)
    }
}

/// Backing storage for a PDF byte buffer: zero-copy slice, owned `Vec`, or `mmap` on native targets.
pub enum PdfBuffer<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(memmap2::Mmap),
}

impl<'a> PdfBuffer<'a> {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Mmap(m) => m.as_ref(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Merge adjacent/overlapping byte spans `(offset, len)`, align outward to `16 KiB`
    /// (`DARWIN_VM_PAGE_SIZE`), and issue `libc::madvise(..., MADV_WILLNEED)` on read-only
    /// `mmap` backing so APFS / OS VM prefetches pages before decompression workers launch.
    ///
    /// Returns the number of merged page-aligned VM windows advised (`0` for non-`Mmap` buffers).
    pub fn prefetch_spans(&self, spans: &[(u64, u64)]) -> usize {
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        {
            let Self::Mmap(m) = self else {
                return 0;
            };
            let merged = merge_and_align_vm_spans(spans, m.len(), DARWIN_VM_PAGE_SIZE);
            let base = m.as_ptr();
            for &(off, len) in &merged {
                if len > 0 && off.saturating_add(len) <= m.len() {
                    // SAFETY: `[base + off .. base + off + len)` lies strictly inside the valid
                    // read-only mapping `m`, and `off` is aligned to `DARWIN_VM_PAGE_SIZE`.
                    unsafe {
                        let _ = libc::madvise(
                            base.add(off) as *mut libc::c_void,
                            len,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
            merged.len()
        }
        #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
        {
            let _ = spans;
            0
        }
    }
}

/// Merge adjacent/overlapping byte ranges `(offset, len)` and align every resulting window outward
/// to `page_size` (typically `DARWIN_VM_PAGE_SIZE = 16_384` bytes), clamped to `file_len`.
pub fn merge_and_align_vm_spans(
    spans: &[(u64, u64)],
    file_len: usize,
    page_size: usize,
) -> Vec<(usize, usize)> {
    if spans.is_empty() || file_len == 0 {
        return Vec::new();
    }
    let page = page_size.max(4096);
    debug_assert!(page.is_power_of_two());
    let mask = page - 1;

    let mut aligned: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for &(off, len) in spans {
        if len == 0 || off >= file_len as u64 {
            continue;
        }
        let start_raw = off as usize;
        let end_raw = (off.saturating_add(len)).min(file_len as u64) as usize;
        let start = start_raw & !mask;
        let end = end_raw.saturating_add(mask) & !mask;
        let clamped_end = end.min(file_len);
        if clamped_end > start {
            aligned.push((start, clamped_end));
        }
    }
    if aligned.is_empty() {
        return Vec::new();
    }

    aligned.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(aligned.len());
    let mut cur_s = aligned[0].0;
    let mut cur_e = aligned[0].1;
    for &(s, e) in &aligned[1..] {
        // Coalesce overlapping, adjacent, or single-page-gap windows to minimize `madvise` syscalls.
        if s <= cur_e.saturating_add(page) {
            cur_e = cur_e.max(e);
        } else {
            merged.push((cur_s, cur_e - cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e - cur_s));
    merged
}

#[cfg(not(target_arch = "wasm32"))]
impl PdfBuffer<'static> {
    /// Open and memory-map a PDF file from disk (falls back to `Owned` for empty files).
    pub fn open_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if meta.len() == 0 {
            return Ok(Self::Owned(Vec::new()));
        }
        // SAFETY: The file is opened read-only for PDF parsing. Callers treat it as immutable.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self::Mmap(mmap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_and_align_vm_spans_rounds_to_16kib_and_coalesces() {
        let spans = [
            (50_000, 1_000), // page [49152, 65536)
            (1_000, 500),    // page [0, 16384)
            (17_000, 200),   // page [16384, 32768) -> adjacent to [0, 16384), coalesced!
            (200_000, 4096), // page [196608, 212992) -> separate window
        ];
        let merged = merge_and_align_vm_spans(&spans, 300_000, DARWIN_VM_PAGE_SIZE);
        // [0, 32768) and [49152, 65536) are 16384 bytes apart (1 page gap) -> coalesced to [0, 65536)
        assert_eq!(merged, vec![(0, 65_536), (196_608, 16_384)]);
        for &(off, len) in &merged {
            assert_eq!(off % DARWIN_VM_PAGE_SIZE, 0);
            assert_eq!(len % DARWIN_VM_PAGE_SIZE, 0);
        }
    }
}
