//! Zero-Copy `DLPack` Tensor Output (`render_page_to_dlpack() -> *mut DLManagedTensor`).
//!
//! Exposes a rendered `[height, width, 4]` `uint8` RGBA page directly over its `16 KiB`-aligned
//! unified memory (`PageAlignedSlab<u8>` / `IOSurface` / `MTLBuffer`) pointer with **0 byte copies**
//! into PyTorch MPS, MLX, JAX, or NumPy consumers!

use std::ffi::c_void;
use std::sync::Arc;

use pedefeitor_core::{DARWIN_VM_PAGE_SIZE, PageAlignedSlab, PdfError, Result};

/// Standard DLPack device type codes (`dlpack.h` v1.0).
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum DLDeviceType {
    KDLCPU = 1,
    KDLMetal = 8,
}

/// Standard DLPack device descriptor (`DLDevice`).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: DLDeviceType,
    pub device_id: i32,
}

/// Standard DLPack data type codes (`DLDataTypeCode`).
#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum DLDataTypeCode {
    KDLInt = 0,
    KDLUInt = 1,
    KDLFloat = 2,
    KDLBfloat = 4,
}

/// Standard DLPack data type (`DLDataType`).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

impl DLDataType {
    pub const UINT8: Self = Self {
        code: DLDataTypeCode::KDLUInt as u8,
        bits: 8,
        lanes: 1,
    };
}

/// Standard DLPack tensor view (`DLTensor`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// Standard DLPack managed tensor with consumer-invoked `deleter` (`DLManagedTensor`).
#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Heap-owned manager context keeping the `16 KiB`-aligned framebuffer slab, shape, and strides
/// alive until the DLPack consumer (PyTorch MPS / MLX / NumPy) invokes `deleter`.
struct DlpackManagerCtx {
    _slab: Arc<PageAlignedSlab<u8>>,
    _shape: Box<[i64; 3]>,
    _strides: Box<[i64; 3]>,
}

unsafe extern "C" fn dlpack_managed_deleter(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` was allocated via `Box::into_raw` in `export_slab_as_dlpack`, and
    // `manager_ctx` was allocated via `Box::into_raw(Box::new(DlpackManagerCtx { ... }))`.
    unsafe {
        let managed = Box::from_raw(ptr);
        if !managed.manager_ctx.is_null() {
            let _ctx = Box::from_raw(managed.manager_ctx.cast::<DlpackManagerCtx>());
        }
    }
}

/// Export a `16 KiB`-aligned `[height, width, 4]` premultiplied/straight `RGBA8` framebuffer
/// as a zero-copy `*mut DLManagedTensor` (`0` byte copies; `dl_tensor.data == slab.as_ptr()`!).
///
/// On Apple Silicon (`aarch64-apple-darwin`), tags the tensor with `DLDeviceType::KDLMetal`
/// (device `0`) when `use_metal_device` is true so PyTorch MPS and MLX consume the unified
/// memory buffer directly without copying.
///
/// # Safety / Ownership
/// The caller (or downstream DLPack consumer) MUST invoke `(*ptr).deleter.unwrap()(ptr)` exactly
/// once when finished to release the underlying `Arc<PageAlignedSlab<u8>>`.
pub fn export_slab_as_dlpack(
    slab: Arc<PageAlignedSlab<u8>>,
    width_px: u32,
    height_px: u32,
    use_metal_device: bool,
) -> Result<*mut DLManagedTensor> {
    let required = (width_px as usize)
        .checked_mul(height_px as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(PdfError::LimitExceeded("dlpack_dims_overflow"))?;
    if required == 0 || slab.len() < required {
        return Err(PdfError::LimitExceeded("dlpack_slab_too_small"));
    }

    let data_ptr = slab.as_ptr() as *mut c_void;
    if !(data_ptr as usize).is_multiple_of(DARWIN_VM_PAGE_SIZE) {
        return Err(PdfError::LimitExceeded("dlpack_not_16k_aligned"));
    }

    let mut shape = Box::new([height_px as i64, width_px as i64, 4i64]);
    let mut strides = Box::new([(width_px as i64) * 4, 4i64, 1i64]);
    let shape_ptr = shape.as_mut_ptr();
    let strides_ptr = strides.as_mut_ptr();

    let ctx = Box::new(DlpackManagerCtx {
        _slab: slab,
        _shape: shape,
        _strides: strides,
    });
    let manager_ctx = Box::into_raw(ctx).cast::<c_void>();

    let device_type = if use_metal_device && cfg!(target_os = "macos") {
        DLDeviceType::KDLMetal
    } else {
        DLDeviceType::KDLCPU
    };

    let managed = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr,
            device: DLDevice {
                device_type,
                device_id: 0,
            },
            ndim: 3,
            dtype: DLDataType::UINT8,
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx,
        deleter: Some(dlpack_managed_deleter),
    });

    Ok(Box::into_raw(managed))
}

/// Convenience helper: render a page via `render_fn` straight into a `16 KiB`-aligned
/// `PageAlignedSlab<u8>` and return a zero-copy `*mut DLManagedTensor` pointing at that slab!
pub fn render_page_to_dlpack<F>(
    width_px: u32,
    height_px: u32,
    use_metal_device: bool,
    render_fn: F,
) -> Result<*mut DLManagedTensor>
where
    F: FnOnce(&mut PageAlignedSlab<u8>) -> Result<()>,
{
    let byte_len = (width_px as usize)
        .checked_mul(height_px as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(PdfError::LimitExceeded("dlpack_dims_overflow"))?;
    let mut slab = PageAlignedSlab::<u8>::for_overwrite(byte_len);
    render_fn(&mut slab)?;
    export_slab_as_dlpack(Arc::new(slab), width_px, height_px, use_metal_device)
}
