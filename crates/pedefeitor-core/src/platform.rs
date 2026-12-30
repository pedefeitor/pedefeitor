//! Apple Silicon (`aarch64-apple-darwin`, M1 / M1 Pro) & cross-platform hardware profile:
//!
//! - 128-byte L2/SLC cache-line padding (`CachePadded<T>`, `#[repr(C, align(128))]`) eliminating
//!   cross-core false sharing on atomics, shard locks, and work-stealing headers.
//! - 16 KiB (`16_384` byte) Darwin VM page-aligned buffers (`PageAlignedVec<T>`) whose base pointer
//!   AND backing byte length are exact multiples of `16 KiB` for zero-copy Metal wrapping
//!   (`newBufferWithBytesNoCopy`, `MTLResourceStorageModeShared`).
//! - Heterogeneous Firestorm (P-core) / Icestorm (E-core) topology discovery via `sysctlbyname`
//!   (`hw.perflevel0.physicalcpu`, `hw.perflevel1.physicalcpu`) and asymmetric `rayon` pools
//!   pinned to `QOS_CLASS_USER_INTERACTIVE` (primary) and `QOS_CLASS_UTILITY` (lookahead prefetch).

use core::alloc::Layout;
use core::fmt;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use bytemuck::Pod;

/// Apple Silicon L2 / System-Level Cache (SLC) line size in bytes (Firestorm / Icestorm).
pub const APPLE_SILICON_CACHE_LINE: usize = 128;

/// Darwin ARM64 virtual memory page size in bytes (`16 KiB`), required for zero-copy Metal
/// `newBufferWithBytesNoCopy` (`MTLResourceStorageModeShared`) and `madvise(MADV_WILLNEED)`.
pub const DARWIN_VM_PAGE_SIZE: usize = 16_384;

/// 128-byte cache-line-aligned wrapper preventing false sharing across Apple Silicon L2/SLC
/// clusters (and 64-byte x86_64 cache lines as a strict multiple).
#[repr(C, align(128))]
#[derive(Default, Copy, Clone, PartialEq, Eq)]
pub struct CachePadded<T>(pub T);

const _: () = assert!(core::mem::align_of::<CachePadded<u64>>() == APPLE_SILICON_CACHE_LINE);
const _: () = assert!(core::mem::size_of::<CachePadded<u64>>() >= APPLE_SILICON_CACHE_LINE);

impl<T> CachePadded<T> {
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T: fmt::Debug> fmt::Debug for CachePadded<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl<T> From<T> for CachePadded<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self(value)
    }
}

/// Contiguous `Pod` buffer aligned to **16,384 bytes** (`DARWIN_VM_PAGE_SIZE`) with a zero-initialized
/// backing allocation whose byte length is always a multiple of `16,384` bytes.
///
/// Both the base pointer (`as_ptr() % 16384 == 0`) and `backing_bytes_len() % 16384 == 0` satisfy
/// Metal's `MTLDevice::newBufferWithBytesNoCopy(..., MTLResourceStorageModeShared)` contract with
/// zero copies and zero uninitialized padding bytes.
pub struct PageAlignedVec<T: Pod> {
    ptr: NonNull<T>,
    len: usize,
    /// Backing allocation size in bytes (always `0` or a positive multiple of `DARWIN_VM_PAGE_SIZE`).
    cap_bytes: usize,
}

// SAFETY: `PageAlignedVec<T>` uniquely owns its heap allocation and `T: Pod` is plain data.
unsafe impl<T: Pod + Send> Send for PageAlignedVec<T> {}
unsafe impl<T: Pod + Sync> Sync for PageAlignedVec<T> {}

impl<T: Pod> PageAlignedVec<T> {
    const ALIGN: usize = if core::mem::align_of::<T>() > DARWIN_VM_PAGE_SIZE {
        core::mem::align_of::<T>()
    } else {
        DARWIN_VM_PAGE_SIZE
    };

    #[inline]
    fn empty_ptr() -> NonNull<T> {
        // Non-null, 16 KiB-aligned dangling pointer with zero provenance (valid for 0-len slices).
        // SAFETY: `Self::ALIGN >= 16_384 != 0`.
        unsafe { NonNull::new_unchecked(core::ptr::without_provenance_mut(Self::ALIGN)) }
    }

    #[inline]
    pub const fn new() -> Self {
        // SAFETY: `Self::ALIGN >= 16_384 != 0`.
        let ptr = unsafe { NonNull::new_unchecked(core::ptr::without_provenance_mut(Self::ALIGN)) };
        Self {
            ptr,
            len: 0,
            cap_bytes: 0,
        }
    }

    /// Allocate a buffer with at least `min_elems` capacity rounded up to a `16 KiB` VM page boundary.
    pub fn with_capacity(min_elems: usize) -> Self {
        let mut v = Self::new();
        if min_elems > 0 {
            v.reserve(min_elems);
        }
        v
    }

    /// Allocate a zero-initialized buffer of `len` elements backed by `16 KiB`-aligned lazy zero pages.
    pub fn zeroed(len: usize) -> Self {
        let mut v = Self::with_capacity(len);
        v.len = len;
        v
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of `T` elements that fit in the current `16 KiB`-multiple backing slab.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap_bytes
            .checked_div(core::mem::size_of::<T>())
            .unwrap_or(usize::MAX)
    }

    /// Total backing allocation size in bytes (always a multiple of `DARWIN_VM_PAGE_SIZE`).
    #[inline]
    pub fn backing_bytes_len(&self) -> usize {
        self.cap_bytes
    }

    /// True if base pointer and backing byte length both satisfy Metal `newBufferWithBytesNoCopy`
    /// `16 KiB` alignment requirements.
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
            // SAFETY: `self.ptr` points to `self.len` initialized `T` values within `self.cap_bytes`.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: Exclusive borrow; `self.len` initialized elements live in `self.ptr`.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Full page-rounded backing byte slice (length = `backing_bytes_len()`, multiple of `16 KiB`)
    /// suitable for zero-copy Metal `newBufferWithBytesNoCopy` (`MTLResourceStorageModeShared`).
    #[inline]
    pub fn as_page_aligned_bytes(&self) -> &[u8] {
        if self.cap_bytes == 0 {
            &[]
        } else {
            // SAFETY: Every byte in `[0..self.cap_bytes)` is zero-initialized on alloc/grow.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>(), self.cap_bytes) }
        }
    }

    /// Mutable view of the full `16 KiB`-rounded backing slab.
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

    pub fn reserve(&mut self, additional: usize) {
        let elem_size = core::mem::size_of::<T>();
        if elem_size == 0 {
            return;
        }
        let needed_elems = self
            .len
            .checked_add(additional)
            .expect("PageAlignedVec element count overflow");
        if needed_elems <= self.capacity() {
            return;
        }
        let min_bytes = needed_elems
            .checked_mul(elem_size)
            .expect("PageAlignedVec byte size overflow");
        let grown_bytes = self.cap_bytes.saturating_mul(2).max(min_bytes);
        let new_cap_bytes = grown_bytes
            .checked_next_multiple_of(DARWIN_VM_PAGE_SIZE)
            .expect("PageAlignedVec page rounding overflow");
        self.realloc_bytes(new_cap_bytes);
    }

    fn realloc_bytes(&mut self, new_cap_bytes: usize) {
        debug_assert!(new_cap_bytes > 0 && new_cap_bytes.is_multiple_of(DARWIN_VM_PAGE_SIZE));
        let new_layout = Layout::from_size_align(new_cap_bytes, Self::ALIGN)
            .expect("invalid PageAlignedVec layout");
        if self.cap_bytes == 0 {
            // SAFETY: `new_cap_bytes > 0`; `alloc_zeroed` returns `16 KiB`-aligned zeroed memory.
            let raw = unsafe { std::alloc::alloc_zeroed(new_layout) };
            let Some(nn) = NonNull::new(raw.cast::<T>()) else {
                std::alloc::handle_alloc_error(new_layout);
            };
            self.ptr = nn;
            self.cap_bytes = new_cap_bytes;
        } else {
            let old_layout = Layout::from_size_align(self.cap_bytes, Self::ALIGN)
                .expect("invalid old PageAlignedVec layout");
            // SAFETY: `self.ptr` was allocated with `old_layout`.
            let raw = unsafe {
                std::alloc::realloc(self.ptr.as_ptr().cast::<u8>(), old_layout, new_cap_bytes)
            };
            let Some(nn) = NonNull::new(raw.cast::<T>()) else {
                std::alloc::handle_alloc_error(new_layout);
            };
            if new_cap_bytes > self.cap_bytes {
                // Zero newly added tail bytes so `as_page_aligned_bytes` never exposes uninit memory.
                // SAFETY: `[self.cap_bytes..new_cap_bytes)` is within the newly grown allocation.
                unsafe {
                    raw.add(self.cap_bytes)
                        .write_bytes(0, new_cap_bytes - self.cap_bytes);
                }
            }
            self.ptr = nn;
            self.cap_bytes = new_cap_bytes;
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

    /// Resize buffer to `new_len` without eagerly zeroing `0..new_len` (caller guarantees every
    /// element in `0..new_len` will be overwritten before reading, e.g. tile framebuffer compositing).
    ///
    /// Uses raw `std::alloc::alloc` (bypassing `alloc_zeroed`'s single-threaded 48 MiB `memset` on
    /// `16 KiB`-aligned glibc allocations!) and zeroes only the `< 16 KiB` alignment tail so
    /// `as_page_aligned_bytes()` remains strictly initialized.
    pub fn resize_for_overwrite(&mut self, new_len: usize) {
        if new_len <= self.capacity() {
            self.len = new_len;
            return;
        }
        let elem_size = core::mem::size_of::<T>();
        if elem_size == 0 {
            self.len = new_len;
            return;
        }
        let needed_bytes = new_len
            .checked_mul(elem_size)
            .expect("PageAlignedVec byte size overflow");
        let new_cap_bytes = needed_bytes
            .checked_next_multiple_of(DARWIN_VM_PAGE_SIZE)
            .expect("PageAlignedVec page rounding overflow");
        let new_layout = Layout::from_size_align(new_cap_bytes, Self::ALIGN)
            .expect("invalid PageAlignedVec layout");
        // Drop old backing allocation instead of copying dead pixels we are about to overwrite.
        if self.cap_bytes > 0 {
            let old_layout = Layout::from_size_align(self.cap_bytes, Self::ALIGN)
                .expect("invalid old PageAlignedVec layout");
            // SAFETY: `self.ptr` was allocated with `old_layout`.
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), old_layout);
            }
            self.ptr = NonNull::dangling();
            self.len = 0;
            self.cap_bytes = 0;
        }
        // SAFETY: `new_cap_bytes > 0`; `alloc` returns `16 KiB`-aligned memory without eager memset!
        let raw = unsafe { std::alloc::alloc(new_layout) };
        let Some(nn) = NonNull::new(raw.cast::<T>()) else {
            std::alloc::handle_alloc_error(new_layout);
        };
        #[cfg(target_os = "linux")]
        if new_cap_bytes >= 2 * 1024 * 1024 {
            // Hint Transparent Huge Pages so multi-threaded high-res framebuffer writes take
            // fewer 2 MiB faults instead of thousands of 4 KiB page faults.
            // SAFETY: `[raw, raw + new_cap_bytes)` is a valid allocation owned by `self`.
            unsafe {
                libc::madvise(
                    raw.cast::<libc::c_void>(),
                    new_cap_bytes,
                    libc::MADV_HUGEPAGE,
                );
            }
        }
        // Zero only the `< 16 KiB` alignment padding tail `[needed_bytes..new_cap_bytes)` so
        // `as_page_aligned_bytes` never exposes uninitialized padding bytes.
        let tail = new_cap_bytes - needed_bytes;
        if tail > 0 {
            // SAFETY: `[needed_bytes..new_cap_bytes)` lies inside `new_layout`.
            unsafe {
                raw.add(needed_bytes).write_bytes(0, tail);
            }
        }
        self.ptr = nn;
        self.cap_bytes = new_cap_bytes;
        self.len = new_len;
    }

    /// Resize buffer to `new_len` using zero-initialized backing pages when growing from empty
    /// (avoids eager page faults on fresh multi-megapixel framebuffers).
    pub fn resize_zeroed(&mut self, new_len: usize) {
        if new_len <= self.len {
            self.len = new_len;
            return;
        }
        if self.cap_bytes == 0 {
            *self = Self::zeroed(new_len);
            return;
        }
        if new_len > self.capacity() {
            self.reserve(new_len - self.len);
        }
        let old = self.len;
        self.len = new_len;
        // Zero `[old..new_len]` (safe even if the buffer was reused and truncated earlier).
        let elem_size = core::mem::size_of::<T>();
        if elem_size > 0 {
            // SAFETY: `[old..new_len)` is within `self.cap_bytes` and `T: Pod` allows all-zero bytes.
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

impl<T: Pod> Default for PageAlignedVec<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pod> Drop for PageAlignedVec<T> {
    fn drop(&mut self) {
        if self.cap_bytes > 0 {
            let layout = Layout::from_size_align(self.cap_bytes, Self::ALIGN)
                .expect("invalid PageAlignedVec drop layout");
            // SAFETY: Allocated with `layout` in `realloc_bytes`.
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr().cast::<u8>(), layout);
            }
            self.ptr = Self::empty_ptr();
            self.cap_bytes = 0;
            self.len = 0;
        }
    }
}

impl<T: Pod> Clone for PageAlignedVec<T> {
    fn clone(&self) -> Self {
        let mut out = Self::with_capacity(self.len);
        out.extend_from_slice(self.as_slice());
        out
    }
}

impl<T: Pod> Deref for PageAlignedVec<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Pod> DerefMut for PageAlignedVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T: Pod> AsRef<[T]> for PageAlignedVec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Pod> AsMut<[T]> for PageAlignedVec<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Pod + fmt::Debug> fmt::Debug for PageAlignedVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<T: Pod + PartialEq> PartialEq for PageAlignedVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Pod + Eq> Eq for PageAlignedVec<T> {}

impl<T: Pod> From<Vec<T>> for PageAlignedVec<T> {
    fn from(v: Vec<T>) -> Self {
        let mut out = Self::with_capacity(v.len());
        out.extend_from_slice(&v);
        out
    }
}

/// Convenience alias for `16 KiB`-aligned RGBA8 output framebuffers ready for zero-copy Metal sharing.
pub type PageAlignedFramebuffer = PageAlignedVec<u8>;

/// Host CPU cluster topology (Firestorm P-cores / Icestorm E-cores on Apple Silicon).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// Latency-critical performance cores (`hw.perflevel0.physicalcpu`: `4` on M1, `6`/`8` on M1 Pro).
    pub p_cores: usize,
    /// Background efficiency cores (`hw.perflevel1.physicalcpu`: `4` on M1, `2` on M1 Pro).
    pub e_cores: usize,
    /// Hardware cache line size (`128` bytes on Apple Silicon, `64` on x86_64).
    pub cache_line_bytes: usize,
    /// OS virtual memory page size (`16_384` bytes on Darwin ARM64).
    pub vm_page_size: usize,
    /// True when running on heterogeneous Apple Silicon P/E clusters.
    pub is_apple_silicon: bool,
}

impl CpuTopology {
    /// Detect host CPU topology (`sysctlbyname` on macOS, `available_parallelism` fallback elsewhere).
    pub fn detect() -> Self {
        #[cfg(target_os = "macos")]
        {
            let p0 = sysctl_u32(c"hw.perflevel0.physicalcpu").unwrap_or(0) as usize;
            let p1 = sysctl_u32(c"hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
            let cache_line = sysctl_u32(c"hw.cachelinesize")
                .map(|v| v as usize)
                .filter(|&v| v >= 32)
                .unwrap_or(APPLE_SILICON_CACHE_LINE);
            let vm_page = sysctl_u32(c"hw.pagesize")
                .map(|v| v as usize)
                .filter(|&v| v >= 4096)
                .unwrap_or(DARWIN_VM_PAGE_SIZE);
            if p0 > 0 {
                return Self {
                    p_cores: p0,
                    e_cores: p1.max(1),
                    cache_line_bytes: cache_line,
                    vm_page_size: vm_page,
                    is_apple_silicon: cfg!(target_arch = "aarch64"),
                };
            }
            let total = sysctl_u32(c"hw.physicalcpu")
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or_else(default_parallelism);
            Self {
                p_cores: total,
                e_cores: (total / 4).max(1),
                cache_line_bytes: cache_line,
                vm_page_size: vm_page,
                is_apple_silicon: cfg!(target_arch = "aarch64"),
            }
        }

        #[cfg(all(not(target_os = "macos"), not(target_arch = "wasm32")))]
        {
            let total = default_parallelism();
            Self {
                p_cores: total,
                e_cores: (total / 4).max(1),
                cache_line_bytes: APPLE_SILICON_CACHE_LINE,
                vm_page_size: DARWIN_VM_PAGE_SIZE,
                is_apple_silicon: false,
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            Self {
                p_cores: 1,
                e_cores: 1,
                cache_line_bytes: APPLE_SILICON_CACHE_LINE,
                vm_page_size: DARWIN_VM_PAGE_SIZE,
                is_apple_silicon: false,
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn default_parallelism() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &core::ffi::CStr) -> Option<u32> {
    let mut val: u32 = 0;
    let mut size: libc::size_t = core::mem::size_of::<u32>();
    // SAFETY: `name` is NUL-terminated, `val` is a valid writable `u32`, `size` matches its byte len.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut val as *mut u32).cast::<libc::c_void>(),
            &mut size,
            core::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == core::mem::size_of::<u32>() {
        Some(val)
    } else {
        None
    }
}

/// Darwin thread scheduling Quality-of-Service class.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ThreadQos {
    /// Firestorm P-core latency-critical work (`QOS_CLASS_USER_INTERACTIVE`).
    UserInteractive,
    /// Icestorm E-core background lookahead work (`QOS_CLASS_UTILITY`).
    Utility,
}

/// Pin the calling OS thread to the requested Darwin QoS class (`pthread_set_qos_class_self_np`).
/// Returns `true` on success (no-op returning `true` on non-macOS targets).
#[inline]
pub fn set_current_thread_qos(qos: ThreadQos) -> bool {
    #[cfg(target_os = "macos")]
    {
        let cls = match qos {
            ThreadQos::UserInteractive => libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
            ThreadQos::Utility => libc::qos_class_t::QOS_CLASS_UTILITY,
        };
        // SAFETY: `pthread_set_qos_class_self_np` operates purely on the calling thread's QoS attribute.
        unsafe { libc::pthread_set_qos_class_self_np(cls, 0) == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = qos;
        true
    }
}

/// Asymmetric dual `rayon` thread pools separating latency-critical Firestorm P-core rendering
/// (`QOS_CLASS_USER_INTERACTIVE`) from speculative Icestorm E-core decompression (`QOS_CLASS_UTILITY`).
#[cfg(not(target_arch = "wasm32"))]
pub struct EnginePools {
    topology: CpuTopology,
    primary: rayon::ThreadPool,
    prefetch: std::sync::OnceLock<rayon::ThreadPool>,
}

#[cfg(not(target_arch = "wasm32"))]
static GLOBAL_ENGINE_POOLS: std::sync::OnceLock<EnginePools> = std::sync::OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
impl EnginePools {
    /// Returns `true` if the global primary thread pool has already been spawned in this process.
    /// Small cold-start workloads check this to avoid paying ~3 ms of OS thread creation for <1 ms of work!
    #[inline]
    pub fn is_initialized() -> bool {
        GLOBAL_ENGINE_POOLS.get().is_some()
    }

    /// Build asymmetric primary (`p_cores`, `QOS_CLASS_USER_INTERACTIVE`) and lazy background prefetch
    /// (`e_cores`, `QOS_CLASS_UTILITY`) `rayon` pools from `topology`.
    pub fn from_topology(topology: CpuTopology) -> Self {
        let p_threads = topology.p_cores.max(1);

        let primary = rayon::ThreadPoolBuilder::new()
            .num_threads(p_threads)
            .thread_name(|i| format!("pedefeitor-pcore-{i}"))
            .start_handler(|_| {
                let _ = set_current_thread_qos(ThreadQos::UserInteractive);
            })
            .build()
            .expect("failed to build primary P-core rayon thread pool");

        Self {
            topology,
            primary,
            prefetch: std::sync::OnceLock::new(),
        }
    }

    /// Process-wide singleton `EnginePools` sized automatically from `CpuTopology::detect()`.
    pub fn global() -> &'static Self {
        GLOBAL_ENGINE_POOLS.get_or_init(|| Self::from_topology(CpuTopology::detect()))
    }

    #[inline]
    pub fn topology(&self) -> CpuTopology {
        self.topology
    }

    /// Primary latency-critical P-core pool (`QOS_CLASS_USER_INTERACTIVE`) for prefix-sum
    /// compilation, path flattening, and `64x64` super-tile compositing.
    #[inline]
    pub fn primary(&self) -> &rayon::ThreadPool {
        &self.primary
    }

    /// Secondary background E-core pool (`QOS_CLASS_UTILITY`) for speculative lookahead
    /// `FlateDecode` / `DCTDecode` page decompression (lazily initialized on first use).
    #[inline]
    pub fn prefetch(&self) -> &rayon::ThreadPool {
        self.prefetch.get_or_init(|| {
            let e_threads = self.topology.e_cores.max(1);
            rayon::ThreadPoolBuilder::new()
                .num_threads(e_threads)
                .thread_name(|i| format!("pedefeitor-ecore-prefetch-{i}"))
                .start_handler(|_| {
                    let _ = set_current_thread_qos(ThreadQos::Utility);
                })
                .build()
                .expect("failed to build secondary E-core prefetch rayon thread pool")
        })
    }

    /// Run `op` inside the Firestorm P-core `USER_INTERACTIVE` pool on macOS (or directly on the
    /// current thread/pool on symmetric targets when already inside a rayon worker).
    #[inline]
    pub fn install_primary<R: Send>(&self, op: impl FnOnce() -> R + Send) -> R {
        if self.primary.current_thread_index().is_some() {
            op()
        } else {
            self.primary.install(op)
        }
    }

    /// Warm all P-core threads once (useful before zero-allocation tests or latency measurements).
    pub fn warm_primary(&self) {
        self.primary.broadcast(|_| {
            let _ = set_current_thread_qos(ThreadQos::UserInteractive);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_padded_is_128_byte_aligned() {
        assert_eq!(core::mem::align_of::<CachePadded<u32>>(), 128);
        assert_eq!(core::mem::align_of::<CachePadded<u64>>(), 128);
        let arr = [CachePadded::new(1u64), CachePadded::new(2u64)];
        let a = &arr[0] as *const _ as usize;
        let b = &arr[1] as *const _ as usize;
        assert_eq!(b - a, 128);
    }

    #[test]
    fn page_aligned_vec_satisfies_16kib_metal_contract() {
        let mut buf: PageAlignedVec<u8> = PageAlignedVec::new();
        assert!(buf.is_metal_page_aligned());
        assert_eq!(buf.backing_bytes_len(), 0);

        buf.extend_from_slice(&[0xAB; 5000]);
        assert_eq!(buf.len(), 5000);
        assert_eq!(buf.backing_bytes_len(), DARWIN_VM_PAGE_SIZE);
        assert!(buf.is_metal_page_aligned());
        assert_eq!(buf.as_ptr() as usize % DARWIN_VM_PAGE_SIZE, 0);
        assert!(buf.as_page_aligned_bytes()[5000..].iter().all(|&b| b == 0));

        // Grow beyond 16 KiB -> must stay 16 KiB aligned and multiple of 16 KiB
        buf.resize_zeroed(40_000);
        assert_eq!(buf.len(), 40_000);
        assert_eq!(buf.backing_bytes_len(), 49_152);
        assert!(buf.is_metal_page_aligned());
        assert!(buf[..5000].iter().all(|&b| b == 0xAB));
        assert!(buf[5000..40_000].iter().all(|&b| b == 0));

        let cloned = buf.clone();
        assert_eq!(cloned, buf);
        assert!(cloned.is_metal_page_aligned());
    }

    #[test]
    fn topology_and_asymmetric_pools_work() {
        let topo = CpuTopology::detect();
        assert!(topo.p_cores >= 1);
        assert!(topo.e_cores >= 1);
        assert_eq!(topo.cache_line_bytes, APPLE_SILICON_CACHE_LINE);
        assert_eq!(topo.vm_page_size, DARWIN_VM_PAGE_SIZE);

        let pools = EnginePools::global();
        let sum: usize = pools.install_primary(|| {
            use rayon::prelude::*;
            (1usize..=64).into_par_iter().sum()
        });
        assert_eq!(sum, 2080);

        let bg: usize = pools.prefetch().install(|| 42 * 2);
        assert_eq!(bg, 84);
    }
}
