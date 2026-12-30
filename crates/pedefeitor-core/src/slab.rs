//! `16_384`-byte (`16 KiB` Darwin VM page) aligned unified-memory slab (`PageAlignedSlab<T>`).
//!
//! On Unix/macOS targets, allocates via `libc::posix_memalign(&mut ptr, 16_384, rounded_cap)`
//! with `rounded_cap` padded to an exact multiple of `16_384` bytes so Apple Silicon Metal can
//! wrap host memory directly with `newBufferWithBytesNoCopy(..., MTLResourceStorageModeShared)`.
//! On `wasm32` / non-Unix targets, uses standard `std::alloc` with `16_384`-byte layout alignment.

use core::fmt;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use bytemuck::Pod;

use crate::platform::DARWIN_VM_PAGE_SIZE;

/// Contiguous `Pod` slab aligned to `16_384` bytes (`DARWIN_VM_PAGE_SIZE`) with backing byte
/// capacity always a multiple of `16_384` bytes.
pub struct PageAlignedSlab<T: Pod> {
    ptr: NonNull<T>,
    len: usize,
    cap_bytes: usize,
}

// SAFETY: `PageAlignedSlab<T>` uniquely owns its backing allocation and `T: Pod` is plain data.
unsafe impl<T: Pod + Send> Send for PageAlignedSlab<T> {}
unsafe impl<T: Pod + Sync> Sync for PageAlignedSlab<T> {}

impl<T: Pod> PageAlignedSlab<T> {
    const ALIGN: usize = if core::mem::align_of::<T>() > DARWIN_VM_PAGE_SIZE {
        core::mem::align_of::<T>()
    } else {
        DARWIN_VM_PAGE_SIZE
    };

    #[inline]
    const fn empty_ptr() -> NonNull<T> {
        // SAFETY: `Self::ALIGN >= 16_384 != 0`.
        unsafe { NonNull::new_unchecked(core::ptr::without_provenance_mut(Self::ALIGN)) }
    }

    #[inline]
    pub const fn new() -> Self {
        Self {
            ptr: Self::empty_ptr(),
            len: 0,
            cap_bytes: 0,
        }
    }

    /// Allocate a slab with room for at least `min_elems` elements, rounding backing byte
    /// capacity upward to a multiple of `16_384` bytes.
    pub fn with_capacity(min_elems: usize) -> Self {
        let mut s = Self::new();
        if min_elems > 0 {
            s.reserve(min_elems);
        }
        s
    }

    /// Allocate a zero-initialized slab of `len` elements backed by `16_384`-byte aligned pages.
    pub fn zeroed(len: usize) -> Self {
        let mut s = Self::with_capacity(len);
        s.len = len;
        s
    }

    #[cfg(target_os = "linux")]
    const LINUX_HUGE_PAGE: usize = 2 * 1024 * 1024;

    #[inline]
    fn round_cap_bytes(min_bytes: usize) -> usize {
        let base = min_bytes
            .checked_next_multiple_of(DARWIN_VM_PAGE_SIZE)
            .expect("PageAlignedSlab 16 KiB page rounding overflow");
        #[cfg(target_os = "linux")]
        if base >= Self::LINUX_HUGE_PAGE {
            return base
                .checked_next_multiple_of(Self::LINUX_HUGE_PAGE)
                .expect("PageAlignedSlab 2 MiB hugepage rounding overflow");
        }
        base
    }

    /// Allocate a `16_384`-byte aligned slab of `len` `Pod` elements intended for immediate full
    /// overwrite by a decoder (e.g. `decode_scaled_into` / `decode_into`), skipping eager zeroing
    /// of `[0..len)` while still zeroing the `< 16 KiB` alignment tail so `as_page_aligned_bytes()`
    /// stays initialized after the caller fills `[0..len)`.
    pub fn for_overwrite(len: usize) -> Self {
        let elem_size = core::mem::size_of::<T>();
        if len == 0 || elem_size == 0 {
            return Self::new();
        }
        let used_bytes = len
            .checked_mul(elem_size)
            .expect("PageAlignedSlab byte size overflow");
        let rounded_cap = Self::round_cap_bytes(used_bytes);
        let ptr = Self::alloc_raw_unzeroed(rounded_cap);
        #[cfg(target_os = "linux")]
        let already_zeroed = rounded_cap >= Self::LINUX_HUGE_PAGE;
        #[cfg(not(target_os = "linux"))]
        let already_zeroed = false;
        let tail = rounded_cap - used_bytes;
        if tail > 0 && !already_zeroed {
            // SAFETY: `[used_bytes..rounded_cap)` lies inside the newly allocated buffer.
            unsafe {
                ptr.as_ptr()
                    .cast::<u8>()
                    .add(used_bytes)
                    .write_bytes(0, tail);
            }
        }
        Self {
            ptr,
            len,
            cap_bytes: rounded_cap,
        }
    }

    #[cfg(target_os = "linux")]
    fn alloc_linux_huge_mmap(rounded_cap: usize) -> NonNull<T> {
        debug_assert!(
            rounded_cap >= Self::LINUX_HUGE_PAGE
                && rounded_cap.is_multiple_of(Self::LINUX_HUGE_PAGE)
        );
        let map_len = rounded_cap
            .checked_add(Self::LINUX_HUGE_PAGE)
            .expect("PageAlignedSlab mmap overflow");
        let raw = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            let layout = core::alloc::Layout::from_size_align(rounded_cap, Self::ALIGN)
                .expect("invalid PageAlignedSlab layout");
            std::alloc::handle_alloc_error(layout);
        }
        let raw_addr = raw as usize;
        let aligned_addr = (raw_addr + Self::LINUX_HUGE_PAGE - 1) & !(Self::LINUX_HUGE_PAGE - 1);
        let lead = aligned_addr - raw_addr;
        let trail = (raw_addr + map_len) - (aligned_addr + rounded_cap);
        unsafe {
            if lead > 0 {
                libc::munmap(raw, lead);
            }
            if trail > 0 {
                libc::munmap((aligned_addr + rounded_cap) as *mut libc::c_void, trail);
            }
            libc::madvise(
                aligned_addr as *mut libc::c_void,
                rounded_cap,
                libc::MADV_HUGEPAGE,
            );
            NonNull::new_unchecked(aligned_addr as *mut T)
        }
    }

    fn alloc_raw_unzeroed(rounded_cap: usize) -> NonNull<T> {
        debug_assert!(rounded_cap > 0 && rounded_cap.is_multiple_of(DARWIN_VM_PAGE_SIZE));
        #[cfg(target_os = "linux")]
        if rounded_cap >= Self::LINUX_HUGE_PAGE {
            return Self::alloc_linux_huge_mmap(rounded_cap);
        }
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        {
            let mut raw: *mut libc::c_void = core::ptr::null_mut();
            // SAFETY: `Self::ALIGN` is a power of two >= `sizeof(*mut c_void)`, `rounded_cap > 0`.
            let rc = unsafe { libc::posix_memalign(&mut raw, Self::ALIGN, rounded_cap) };
            if rc != 0 || raw.is_null() {
                let layout = core::alloc::Layout::from_size_align(rounded_cap, Self::ALIGN)
                    .expect("invalid PageAlignedSlab layout");
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: `raw` is non-null and aligned to `Self::ALIGN`.
            unsafe { NonNull::new_unchecked(raw.cast::<T>()) }
        }
        #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
        {
            let layout = core::alloc::Layout::from_size_align(rounded_cap, Self::ALIGN)
                .expect("invalid PageAlignedSlab layout");
            // SAFETY: `rounded_cap > 0`.
            let raw = unsafe { std::alloc::alloc(layout) };
            let Some(nn) = NonNull::new(raw.cast::<T>()) else {
                std::alloc::handle_alloc_error(layout);
            };
            nn
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of `T` elements that fit in the current `16 KiB`-rounded backing allocation.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap_bytes
            .checked_div(core::mem::size_of::<T>())
            .unwrap_or(usize::MAX)
    }

    /// Backing allocation byte capacity (always `0` or a positive multiple of `16_384`).
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.cap_bytes
    }

    /// Alias matching `PageAlignedVec::backing_bytes_len`.
    #[inline]
    pub fn backing_bytes_len(&self) -> usize {
        self.cap_bytes
    }

    /// Verify Metal `newBufferWithBytesNoCopy` 16 KiB alignment invariant.
    #[inline]
    pub fn is_metal_page_aligned(&self) -> bool {
        (self.ptr.as_ptr() as usize).is_multiple_of(DARWIN_VM_PAGE_SIZE)
            && self.cap_bytes.is_multiple_of(DARWIN_VM_PAGE_SIZE)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.len` initialized elements live at `self.ptr`.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: Exclusive borrow; `self.len` initialized elements live at `self.ptr`.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    /// View the entire `16 KiB`-rounded zero-initialized backing memory as raw bytes.
    #[inline]
    pub fn as_page_aligned_bytes(&self) -> &[u8] {
        if self.cap_bytes == 0 {
            &[]
        } else {
            // SAFETY: All `self.cap_bytes` bytes are initialized on allocation/growth.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>(), self.cap_bytes) }
        }
    }

    /// Mutable view of the entire `16 KiB`-rounded backing memory as raw bytes.
    #[inline]
    pub fn as_page_aligned_bytes_mut(&mut self) -> &mut [u8] {
        if self.cap_bytes == 0 {
            &mut []
        } else {
            // SAFETY: Exclusive borrow; all `self.cap_bytes` bytes are initialized.
            unsafe {
                core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u8>(), self.cap_bytes)
            }
        }
    }

    /// Active bytes (`len() * size_of::<T>()`).
    #[inline]
    pub fn as_active_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self.as_slice())
    }

    pub fn reserve(&mut self, additional: usize) {
        let elem_size = core::mem::size_of::<T>();
        if elem_size == 0 {
            return;
        }
        let needed_elems = self
            .len
            .checked_add(additional)
            .expect("PageAlignedSlab element count overflow");
        if needed_elems <= self.capacity() {
            return;
        }
        let min_bytes = needed_elems
            .checked_mul(elem_size)
            .expect("PageAlignedSlab byte size overflow");
        let grown = self.cap_bytes.saturating_mul(2).max(min_bytes);
        let rounded_cap = Self::round_cap_bytes(grown);
        self.realloc_aligned(rounded_cap);
    }

    fn alloc_raw_zeroed(rounded_cap: usize) -> NonNull<T> {
        debug_assert!(rounded_cap > 0 && rounded_cap.is_multiple_of(DARWIN_VM_PAGE_SIZE));
        // Anonymous `mmap` on Linux is guaranteed kernel zero-filled — skip redundant `memset`!
        #[cfg(target_os = "linux")]
        if rounded_cap >= Self::LINUX_HUGE_PAGE {
            return Self::alloc_linux_huge_mmap(rounded_cap);
        }
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        {
            let mut raw: *mut libc::c_void = core::ptr::null_mut();
            // SAFETY: `Self::ALIGN` is a power of two >= `sizeof(*mut c_void)`, `rounded_cap > 0`.
            let rc = unsafe { libc::posix_memalign(&mut raw, Self::ALIGN, rounded_cap) };
            if rc != 0 || raw.is_null() {
                let layout = core::alloc::Layout::from_size_align(rounded_cap, Self::ALIGN)
                    .expect("invalid PageAlignedSlab layout");
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: `raw` is a valid newly allocated buffer of `rounded_cap` bytes.
            unsafe {
                raw.cast::<u8>().write_bytes(0, rounded_cap);
                NonNull::new_unchecked(raw.cast::<T>())
            }
        }
        #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
        {
            let layout = core::alloc::Layout::from_size_align(rounded_cap, Self::ALIGN)
                .expect("invalid PageAlignedSlab layout");
            // SAFETY: `rounded_cap > 0`.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            let Some(nn) = NonNull::new(raw.cast::<T>()) else {
                std::alloc::handle_alloc_error(layout);
            };
            nn
        }
    }

    unsafe fn free_raw(ptr: NonNull<T>, cap_bytes: usize) {
        if cap_bytes == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        if cap_bytes >= Self::LINUX_HUGE_PAGE {
            // SAFETY: Allocated with `alloc_linux_huge_mmap(cap_bytes)`.
            unsafe { libc::munmap(ptr.as_ptr().cast::<libc::c_void>(), cap_bytes) };
            return;
        }
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        {
            // SAFETY: Allocated with `libc::posix_memalign`.
            unsafe { libc::free(ptr.as_ptr().cast::<libc::c_void>()) };
        }
        #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
        {
            let layout = core::alloc::Layout::from_size_align(cap_bytes, Self::ALIGN)
                .expect("invalid PageAlignedSlab free layout");
            // SAFETY: Allocated with `std::alloc::alloc_zeroed(layout)`.
            unsafe { std::alloc::dealloc(ptr.as_ptr().cast::<u8>(), layout) };
        }
    }

    fn realloc_aligned(&mut self, new_cap_bytes: usize) {
        let new_ptr = Self::alloc_raw_zeroed(new_cap_bytes);
        if self.len > 0 {
            let copy_bytes = self.len * core::mem::size_of::<T>();
            // SAFETY: Both pointers are valid, non-overlapping, and aligned.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.ptr.as_ptr().cast::<u8>(),
                    new_ptr.as_ptr().cast::<u8>(),
                    copy_bytes,
                );
            }
        }
        let old_ptr = self.ptr;
        let old_cap = self.cap_bytes;
        self.ptr = new_ptr;
        self.cap_bytes = new_cap_bytes;
        if old_cap > 0 {
            // SAFETY: `old_ptr` was allocated by `alloc_raw_zeroed(old_cap)`.
            unsafe { Self::free_raw(old_ptr, old_cap) };
        }
    }

    #[inline]
    pub fn push(&mut self, val: T) {
        if self.len == self.capacity() {
            self.reserve(1);
        }
        // SAFETY: Capacity is strictly greater than `self.len`.
        unsafe {
            self.ptr.as_ptr().add(self.len).write(val);
        }
        self.len += 1;
    }

    #[inline]
    pub fn extend_from_slice(&mut self, src: &[T]) {
        if src.is_empty() {
            return;
        }
        self.reserve(src.len());
        // SAFETY: `src` does not alias `self` and capacity holds `self.len + src.len()`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.ptr.as_ptr().add(self.len),
                src.len(),
            );
        }
        self.len += src.len();
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    pub fn resize(&mut self, new_len: usize, value: T) {
        if new_len <= self.len {
            self.len = new_len;
            return;
        }
        self.reserve(new_len - self.len);
        let old = self.len;
        self.len = new_len;
        self.as_mut_slice()[old..new_len].fill(value);
    }

    pub fn resize_zeroed(&mut self, new_len: usize) {
        if new_len <= self.len {
            self.len = new_len;
            return;
        }
        self.reserve(new_len - self.len);
        let old = self.len;
        self.len = new_len;
        let elem_size = core::mem::size_of::<T>();
        if elem_size > 0 {
            // SAFETY: `[old..new_len)` is within `self.cap_bytes` and `T: Pod` permits all-zero bytes.
            unsafe {
                self.ptr
                    .as_ptr()
                    .add(old)
                    .cast::<u8>()
                    .write_bytes(0, (new_len - old) * elem_size);
            }
        }
    }
}

impl<T: Pod> Default for PageAlignedSlab<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pod> Drop for PageAlignedSlab<T> {
    fn drop(&mut self) {
        if self.cap_bytes > 0 {
            // SAFETY: `self.ptr` was allocated by `alloc_raw_zeroed(self.cap_bytes)`.
            unsafe { Self::free_raw(self.ptr, self.cap_bytes) };
            self.ptr = Self::empty_ptr();
            self.cap_bytes = 0;
            self.len = 0;
        }
    }
}

impl<T: Pod> Clone for PageAlignedSlab<T> {
    fn clone(&self) -> Self {
        let mut out = Self::with_capacity(self.len);
        out.extend_from_slice(self.as_slice());
        out
    }
}

impl<T: Pod> Deref for PageAlignedSlab<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Pod> DerefMut for PageAlignedSlab<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T: Pod> AsRef<[T]> for PageAlignedSlab<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Pod> AsMut<[T]> for PageAlignedSlab<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Pod + fmt::Debug> fmt::Debug for PageAlignedSlab<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<T: Pod + PartialEq> PartialEq for PageAlignedSlab<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Pod + Eq> Eq for PageAlignedSlab<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_aligned_slab_base_ptr_and_capacity_are_16kib_multiples() {
        let mut slab: PageAlignedSlab<u32> = PageAlignedSlab::new();
        assert!(slab.is_metal_page_aligned());
        assert_eq!(slab.capacity_bytes(), 0);
        assert_eq!(slab.as_ptr() as usize % DARWIN_VM_PAGE_SIZE, 0);

        slab.push(0xDEAD_BEEF);
        assert_eq!(slab.len(), 1);
        assert_eq!(slab.capacity_bytes(), DARWIN_VM_PAGE_SIZE);
        assert_eq!(slab.as_ptr() as usize % DARWIN_VM_PAGE_SIZE, 0);
        assert!(slab.is_metal_page_aligned());
        assert_eq!(slab[0], 0xDEAD_BEEF);

        // Grow past 16 KiB (5000 u32s = 20,000 B -> rounded to 32,768 B)
        let extra = vec![42u32; 5000];
        slab.extend_from_slice(&extra);
        assert_eq!(slab.len(), 5001);
        assert_eq!(slab.capacity_bytes() % DARWIN_VM_PAGE_SIZE, 0);
        assert!(slab.capacity_bytes() >= 32_768);
        assert_eq!(slab.as_ptr() as usize % DARWIN_VM_PAGE_SIZE, 0);
        assert!(slab.is_metal_page_aligned());
        assert_eq!(slab[0], 0xDEAD_BEEF);
        assert_eq!(slab[5000], 42);

        // Trailing padding bytes inside the 16 KiB-rounded backing buffer must be zeroed.
        let used_bytes = slab.len() * core::mem::size_of::<u32>();
        assert!(
            slab.as_page_aligned_bytes()[used_bytes..]
                .iter()
                .all(|&b| b == 0)
        );
    }
}
