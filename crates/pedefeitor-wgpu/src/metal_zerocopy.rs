//! Native macOS (`aarch64-apple-darwin`) zero-copy unified memory interop (`wgpu-hal` + `objc2-metal`).
//!
//! Wraps any `16 KiB`-page-aligned `PageAlignedSlab<T>` directly into a Metal `MTLBuffer` with
//! `MTLResourceOptions::StorageModeShared` via `newBufferWithBytesNoCopy_length_options_deallocator`,
//! lifting it into `wgpu::Buffer` via `device.create_buffer_from_hal::<wgpu::hal::api::Metal>()`
//! with **ZERO staging/blit copies**.

#![cfg(all(target_os = "macos", feature = "metal-hal-zerocopy"))]

use std::ffi::c_void;
use std::ptr::NonNull;

use bytemuck::Pod;
use objc2_metal::{MTLDevice, MTLResourceOptions};
use pedefeitor_core::{DARWIN_VM_PAGE_SIZE, PageAlignedSlab};

/// Check whether `device` is backed by the native Metal HAL.
pub fn is_metal_hal_available(device: &wgpu::Device) -> bool {
    // SAFETY: Read-only backend check; guard is immediately dropped.
    unsafe { device.as_hal::<wgpu::hal::api::Metal>().is_some() }
}

/// Wrap a `16 KiB`-aligned `PageAlignedSlab<T>` zero-copy into a `wgpu::Buffer` backed by
/// `StorageModeShared` unified memory on Apple Silicon.
///
/// # Safety
/// The backing `PageAlignedSlab<T>` MUST outlive any GPU work reading the returned `wgpu::Buffer`.
pub unsafe fn wrap_page_aligned_slab_zerocopy<T: Pod>(
    device: &wgpu::Device,
    slab: &PageAlignedSlab<T>,
    label: &'static str,
) -> Option<wgpu::Buffer> {
    let ptr = slab.as_ptr().cast::<u8>();
    let cap_bytes = slab.backing_bytes_len();

    if ptr.is_null()
        || !(ptr as usize).is_multiple_of(DARWIN_VM_PAGE_SIZE)
        || cap_bytes == 0
        || !cap_bytes.is_multiple_of(DARWIN_VM_PAGE_SIZE)
    {
        return None;
    }

    let non_null = NonNull::new(ptr as *mut c_void)?;
    let hal_buf = unsafe {
        let hal_dev = device.as_hal::<wgpu::hal::api::Metal>()?;
        let raw_dev = hal_dev.raw_device();
        let mtl_buf = raw_dev.newBufferWithBytesNoCopy_length_options_deallocator(
            non_null,
            cap_bytes,
            MTLResourceOptions::StorageModeShared,
            None,
        )?;
        wgpu_hal::metal::Device::buffer_from_raw(mtl_buf)
    };

    let desc = wgpu::BufferDescriptor {
        label: Some(label),
        size: cap_bytes as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    };

    Some(unsafe { device.create_buffer_from_hal::<wgpu::hal::api::Metal>(hal_buf, &desc) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_hal_zerocopy_wraps_16kib_slab_into_wgpu_buffer() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
        else {
            eprintln!("Skipping metal_hal_zerocopy test: no WebGPU adapter on host");
            return;
        };
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("request wgpu device");

        assert!(
            is_metal_hal_available(&device),
            "expected native Metal HAL on macOS"
        );

        let empty: PageAlignedSlab<u32> = PageAlignedSlab::new();
        assert!(unsafe { wrap_page_aligned_slab_zerocopy(&device, &empty, "empty") }.is_none());

        let mut slab = PageAlignedSlab::<u32>::zeroed(1024);
        slab.as_mut_slice()[0] = 0xDEAD_BEEF;
        slab.as_mut_slice()[1023] = 0xCAFE_BABE;
        let buf = unsafe { wrap_page_aligned_slab_zerocopy(&device, &slab, "test_slab") }
            .expect("wrap_page_aligned_slab_zerocopy must succeed for 16 KiB slab");
        assert_eq!(buf.size(), slab.backing_bytes_len() as u64);
        assert_eq!(buf.size() as usize % DARWIN_VM_PAGE_SIZE, 0);
        drop(buf);
        drop(slab);
    }
}
