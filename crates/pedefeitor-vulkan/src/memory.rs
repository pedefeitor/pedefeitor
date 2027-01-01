//! Bounded ReBAR memory ring (`<= 128 MiB` Windows WDDM guard), persistent `GpuOnly`
//! `BandCurveAtlasGpu` delta pool, and single persistent `set = 0` `BindlessTexturePool`.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::Arc;

use ash::vk;
use bytemuck::Pod;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use pedefeitor_core::{PdfError, Result};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{PackedSoftMaskAtlas, TransducedImage};

use crate::context::VulkanContext;

/// Hard Windows WDDM guard capping total `CpuToGpu` (ReBAR / HOST_VISIBLE) allocations across
/// the entire `VulkanRenderer` instance to `<= 128 MiB`.
pub const MAX_TOTAL_REBAR_BYTES: u64 = 128 * 1024 * 1024;

/// 3-frame triple-buffered ReBAR streaming ring (`3 x 32 MiB = 96 MiB <= 128 MiB` cap, leaving
/// `32 MiB` headroom for texture/atlas staging without ever risking WDDM VRAM demotion).
pub const REBAR_RING_FRAMES: usize = 3;
pub const REBAR_SLAB_BYTES: u64 = 32 * 1024 * 1024;
pub const STAGING_CHUNK_BYTES: u64 = 16 * 1024 * 1024;

/// Reserved bindless indices in `u_textures[]` (`set = 0, binding = 0`):
/// - `0`: 1x1 opaque white (no-clip / fallback)
/// - `1..=17`: ring slot 0 (primary sync & deep-nesting slot: 16 live clip levels + 1 scratch; deeper clips spill to zero-descriptor R8 images)
/// - `18..=44`: ring slots 1..=3 (async batch ring: 8 clip levels + 1 scratch each)
pub const WHITE_TEXTURE_SLOT: u32 = 0;
pub const CLIP_SLOTS_BASE: u32 = 1;
pub const CLIP_LEVELS_SLOT0: u32 = 16;
pub const CLIP_LEVELS_ASYNC: u32 = 8;
pub const HEADLESS_RING_SLOTS: usize = 4;

#[inline]
pub const fn clip_levels_for_slot(ring_slot: u32) -> u32 {
    if ring_slot == 0 {
        CLIP_LEVELS_SLOT0
    } else {
        CLIP_LEVELS_ASYNC
    }
}

#[inline]
pub const fn clip_base_for_slot(ring_slot: u32) -> u32 {
    if ring_slot == 0 {
        CLIP_SLOTS_BASE
    } else {
        CLIP_SLOTS_BASE + (CLIP_LEVELS_SLOT0 + 1) + (ring_slot - 1) * (CLIP_LEVELS_ASYNC + 1)
    }
}

pub const FIRST_DYNAMIC_RGBA_SLOT: u32 = CLIP_SLOTS_BASE
    + (CLIP_LEVELS_SLOT0 + 1)
    + ((HEADLESS_RING_SLOTS as u32) - 1) * (CLIP_LEVELS_ASYNC + 1);

/// Fixed capacities in `set = 0` storage image bindings:
/// - binding 2 (`u_pls_layers[12]`): `4 * 3` PLS/ROAA `RGBA16F` layers
/// - binding 3 (`u_rw_targets[8]`): `4 * 2` (`root`, `root_copy`) `RGBA8` targets
/// - binding 4 (`u_rw_f16[]`): slot 0 up to 64 groups + async slots 1..=3 up to 8 groups each
pub const PLS_LAYERS_PER_SLOT: u32 = 3;
pub const RW_TARGETS_PER_SLOT: u32 = 2;
pub const MAX_GROUPS_SLOT0: u32 = 64;
pub const MAX_GROUPS_ASYNC: u32 = 8;
pub const RW_F16_SCRATCH_PER_SLOT: u32 = 4;
pub const TOTAL_PLS_LAYERS: u32 = (HEADLESS_RING_SLOTS as u32) * PLS_LAYERS_PER_SLOT;
pub const TOTAL_RW_TARGETS: u32 = (HEADLESS_RING_SLOTS as u32) * RW_TARGETS_PER_SLOT;

/// Owned `VkBuffer` paired with its `gpu-allocator` allocation and optional `BDA` address.
pub struct AllocatedBuffer {
    pub buffer: vk::Buffer,
    pub allocation: Option<Allocation>,
    pub size: u64,
    pub bda: u64,
    pub mapped_ptr: Option<NonNull<u8>>,
    pub is_cpu_to_gpu: bool,
}

impl AllocatedBuffer {
    /// Destroy buffer and free its GPU memory allocation cleanly.
    pub fn destroy(
        mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        rebar_counter: &mut u64,
    ) {
        unsafe { device.destroy_buffer(self.buffer, None) };
        if let Some(alloc) = self.allocation.take() {
            if self.is_cpu_to_gpu {
                *rebar_counter = rebar_counter.saturating_sub(self.size);
            }
            let _ = allocator.free(alloc);
        }
    }
}

/// Owned `VkImage` + `VkImageView` paired with its `gpu-allocator` allocation.
pub struct AllocatedImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Option<Allocation>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
}

impl AllocatedImage {
    pub fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
        }
        if let Some(alloc) = self.allocation.take() {
            let _ = allocator.free(alloc);
        }
    }
}

/// Single frame slice inside the 3-frame triple-buffered ReBAR streaming ring.
pub struct FrameUploadSlab {
    pub buf: AllocatedBuffer,
    pub cursor: u64,
    /// Timeline semaphore value that must complete before this frame slab can be reset/reused.
    pub in_flight_timeline: u64,
    /// Transient `GpuOnly` overflow buffers allocated for giant CAD pages (`> 32 MiB`) and
    /// retired automatically once `in_flight_timeline` finishes.
    pub overflow_buffers: Vec<AllocatedBuffer>,
}

/// Sub-allocated mapped GPU slice written directly by `pedefeitor-transduce` (zero extra `memcpy`).
pub struct MappedSlice {
    pub ptr: NonNull<u8>,
    pub len_bytes: usize,
    pub bda: u64,
    pub buffer: vk::Buffer,
    pub offset: u64,
}

impl FrameUploadSlab {
    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Reserve `len_bytes` aligned to `align.max(16)` directly inside the mapped ReBAR buffer.
    pub fn reserve_mapped(&mut self, len_bytes: usize, align: u64) -> Option<MappedSlice> {
        let a = align.max(16);
        let aligned = (self.cursor + a - 1) & !(a - 1);
        let needed = (len_bytes as u64).max(16);
        if aligned + needed > self.buf.size {
            return None;
        }
        let base = self.buf.mapped_ptr?;
        let ptr = unsafe { NonNull::new_unchecked(base.as_ptr().add(aligned as usize)) };
        self.cursor = aligned + needed;
        Some(MappedSlice {
            ptr,
            len_bytes,
            bda: self.buf.bda + aligned,
            buffer: self.buf.buffer,
            offset: aligned,
        })
    }

    /// Write a `Pod` slice directly into mapped ReBAR memory and return its GPU `BDA` address.
    pub fn write_pod_slice<T: Pod>(&mut self, items: &[T], align: u64) -> Option<u64> {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        let slice = self.reserve_mapped(bytes.len(), align)?;
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), slice.ptr.as_ptr(), bytes.len());
            }
        }
        Some(slice.bda)
    }

    /// Write a `Pod` slice with an explicit minimum byte length (e.g., 16B dummy when empty).
    pub fn write_pod_or_dummy<T: Pod>(&mut self, items: &[T], align: u64) -> Option<u64> {
        if items.is_empty() {
            let slice = self.reserve_mapped(16, align)?;
            unsafe { std::ptr::write_bytes(slice.ptr.as_ptr(), 0, 16) };
            Some(slice.bda)
        } else {
            self.write_pod_slice(items, align)
        }
    }
}

/// Persistent `GpuOnly` (`DEVICE_LOCAL`) mirror of `pedefeitor_glyph::BandCurveAtlas` slabs.
/// Uploads only append-only dirty deltas via `transfer_queue` staging copies!
pub struct BandCurveAtlasGpu {
    pub headers: AllocatedBuffer,
    pub bands: AllocatedBuffer,
    pub indices: AllocatedBuffer,
    pub curves: AllocatedBuffer,

    pub atlas_id: u64,
    pub generation: u64,
    pub uploaded_headers: usize,
    pub uploaded_bands: usize,
    pub uploaded_indices: usize,
    pub uploaded_curves: usize,

    /// Old resized `GpuOnly` buffers retired once their replacement copy AND any in-flight
    /// graphics submissions using them have completed.
    pub retired: Vec<(u64, AllocatedBuffer)>,
}

struct BindlessSlotEntry {
    key: (u64, u32, u32, u8),
    img: AllocatedImage,
    last_used_epoch: u64,
}

/// Persistent single `VkDescriptorSet` (`set = 0`) + bindless `GpuOnly` texture pool.
pub struct BindlessTexturePool {
    pub set0_layout: vk::DescriptorSetLayout,
    pub descriptor_pool: vk::DescriptorPool,
    pub set0: vk::DescriptorSet,
    pub linear_sampler: vk::Sampler,
    pub nearest_sampler: vk::Sampler,

    pub max_rgba_slots: u32,
    pub max_bitplane_slots: u32,
    pub slot0_max_groups: u32,
    pub async_max_groups: u32,

    next_rgba_slot: u32,
    next_bitplane_slot: u32,
    current_epoch: u64,

    /// Content-addressed deduplication `(hash64, width, height, fmt_tag) -> bindless_slot`.
    /// `fmt_tag`: 0 = RGBA8, 1 = 1-bpp R8_UINT, 2 = RGBA16_UNORM, 3 = SoftMask R8_UNORM.
    cache: HashMap<(u64, u32, u32, u8), u32>,
    rgba_entries: HashMap<u32, BindlessSlotEntry>,
    bitplane_entries: HashMap<u32, BindlessSlotEntry>,
    free_rgba_slots: Vec<u32>,
    free_bitplane_slots: Vec<u32>,
    owned_images: Vec<AllocatedImage>,
}

/// Unified GPU memory subsystem owning `gpu_allocator`, ReBAR ring, Atlas GPU pool, and Bindless pool.
pub struct VulkanMemory {
    pub allocator: Allocator,
    pub total_cpu_to_gpu_bytes: u64,

    pub frame_slabs: [FrameUploadSlab; REBAR_RING_FRAMES],
    pub staging_buf: AllocatedBuffer,
    pub staging_in_flight_timeline: u64,
    pub last_graphics_timeline: u64,

    pub atlas_gpu: BandCurveAtlasGpu,
    pub bindless: BindlessTexturePool,

    /// Command pool & command buffer used for `transfer_queue` uploads (atlas deltas, images, CAD overflow).
    pub transfer_pool: vk::CommandPool,
    pub transfer_cmd: vk::CommandBuffer,

    ctx: Arc<VulkanContext>,
}

impl VulkanMemory {
    pub fn new(ctx: Arc<VulkanContext>) -> Result<Self> {
        let mut allocator = Allocator::new(&AllocatorCreateDesc {
            instance: ctx.instance.clone(),
            device: ctx.device.clone(),
            physical_device: ctx.physical_device,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        })
        .map_err(|e| PdfError::Gpu(format!("gpu_allocator init failed: {e}")))?;

        let mut total_cpu_to_gpu_bytes = 0u64;

        // 1. 3-frame triple-buffered ReBAR streaming ring (`3 x 32 MiB = 96 MiB <= 128 MiB` cap)
        let mut slabs_vec = Vec::with_capacity(REBAR_RING_FRAMES);
        for i in 0..REBAR_RING_FRAMES {
            let buf = create_buffer(
                &ctx,
                &mut allocator,
                &mut total_cpu_to_gpu_bytes,
                &format!("pedefeitor_rebar_frame_{i}"),
                REBAR_SLAB_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                MemoryLocation::CpuToGpu,
                true,
            )?;
            slabs_vec.push(FrameUploadSlab {
                buf,
                cursor: 0,
                in_flight_timeline: 0,
                overflow_buffers: Vec::new(),
            });
        }
        let frame_slabs: [FrameUploadSlab; REBAR_RING_FRAMES] = slabs_vec
            .try_into()
            .map_err(|_| PdfError::Gpu("frame_slabs array conversion failed".into()))?;

        // 2. Bounded `16 MiB` staging buffer for transfer_queue uploads (`96 + 16 = 112 MiB <= 128 MiB`!)
        let staging_buf = create_buffer(
            &ctx,
            &mut allocator,
            &mut total_cpu_to_gpu_bytes,
            "pedefeitor_transfer_staging",
            STAGING_CHUNK_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
            false,
        )?;
        assert!(
            total_cpu_to_gpu_bytes <= MAX_TOTAL_REBAR_BYTES,
            "ReBAR CpuToGpu cap exceeded: {total_cpu_to_gpu_bytes} > {MAX_TOTAL_REBAR_BYTES}"
        );

        // 3. Initial `GpuOnly` `BandCurveAtlasGpu` slabs (grow geometrically on demand)
        let atlas_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let atlas_gpu = BandCurveAtlasGpu {
            headers: create_buffer(
                &ctx,
                &mut allocator,
                &mut total_cpu_to_gpu_bytes,
                "pedefeitor_atlas_headers",
                64 * 1024,
                atlas_usage,
                MemoryLocation::GpuOnly,
                true,
            )?,
            bands: create_buffer(
                &ctx,
                &mut allocator,
                &mut total_cpu_to_gpu_bytes,
                "pedefeitor_atlas_bands",
                64 * 1024,
                atlas_usage,
                MemoryLocation::GpuOnly,
                true,
            )?,
            indices: create_buffer(
                &ctx,
                &mut allocator,
                &mut total_cpu_to_gpu_bytes,
                "pedefeitor_atlas_indices",
                128 * 1024,
                atlas_usage,
                MemoryLocation::GpuOnly,
                true,
            )?,
            curves: create_buffer(
                &ctx,
                &mut allocator,
                &mut total_cpu_to_gpu_bytes,
                "pedefeitor_atlas_curves_f16",
                512 * 1024,
                atlas_usage,
                MemoryLocation::GpuOnly,
                true,
            )?,
            atlas_id: 0,
            generation: 0,
            uploaded_headers: 0,
            uploaded_bands: 0,
            uploaded_indices: 0,
            uploaded_curves: 0,
            retired: Vec::new(),
        };

        // 4. Transfer command pool & command buffer
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.transfer_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let transfer_pool = unsafe { ctx.device.create_command_pool(&pool_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create transfer command pool failed: {e}")))?;
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(transfer_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let transfer_cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_ci) }
            .map_err(|e| PdfError::Gpu(format!("allocate transfer cmd failed: {e}")))?[0];

        // 5. Persistent single `VkDescriptorSet` (`set = 0`) + samplers
        // Asymmetric ring-slot reservation: slot 0 holds full 64-deep clips/groups while async
        // slots 1..=3 hold 8-deep clips/groups (deeper pages route synchronously via slot 0),
        // keeping total descriptors strictly within `max_per_set_descriptors` even on constrained
        // Vulkan portability drivers (e.g. MoltenVK 1212) while leaving >800 dynamic texture slots!
        let async_slots = (HEADLESS_RING_SLOTS as u32) - 1;
        let max_total_f16 = (RW_F16_SCRATCH_PER_SLOT + MAX_GROUPS_SLOT0 * 3)
            + async_slots * (RW_F16_SCRATCH_PER_SLOT + MAX_GROUPS_ASYNC * 3);
        let avail_f16 = ctx
            .caps
            .max_storage_images
            .saturating_sub(TOTAL_PLS_LAYERS + TOTAL_RW_TARGETS)
            .min(max_total_f16);
        let async_max_groups = MAX_GROUPS_ASYNC.min(
            avail_f16
                .saturating_sub((HEADLESS_RING_SLOTS as u32) * RW_F16_SCRATCH_PER_SLOT + 16 * 3)
                / (3 * async_slots).max(1),
        );
        let async_f16_total = async_slots * (RW_F16_SCRATCH_PER_SLOT + async_max_groups * 3);
        let slot0_max_groups =
            (avail_f16.saturating_sub(async_f16_total + RW_F16_SCRATCH_PER_SLOT) / 3)
                .clamp(16, MAX_GROUPS_SLOT0);
        let slot0_f16 = RW_F16_SCRATCH_PER_SLOT + slot0_max_groups * 3;
        let total_rw_f16_slots = slot0_f16 + async_f16_total;

        let storage_descs = TOTAL_PLS_LAYERS + TOTAL_RW_TARGETS + total_rw_f16_slots;
        let per_set_budget = ctx
            .caps
            .max_per_set_descriptors
            .saturating_sub(storage_descs);
        let sampled_budget = per_set_budget.min(ctx.caps.max_sampled_images);
        let dynamic_budget = sampled_budget.saturating_sub(FIRST_DYNAMIC_RGBA_SLOT);
        let max_bitplane_slots = if dynamic_budget >= 20_480 {
            4_096u32
        } else {
            (dynamic_budget / 6).clamp(16, 128)
        };
        let max_rgba_slots = sampled_budget
            .saturating_sub(max_bitplane_slots)
            .clamp(FIRST_DYNAMIC_RGBA_SLOT, 16_384);

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(max_rgba_slots)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(max_bitplane_slots)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(TOTAL_PLS_LAYERS)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(TOTAL_RW_TARGETS)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(total_rw_f16_slots)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
        ];
        let bind_flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND; 5];
        let mut flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bind_flags);
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_ci);
        let set0_layout = unsafe { ctx.device.create_descriptor_set_layout(&dsl_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create set0 layout failed: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(max_rgba_slots + max_bitplane_slots),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(TOTAL_PLS_LAYERS + TOTAL_RW_TARGETS + total_rw_f16_slots),
        ];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { ctx.device.create_descriptor_pool(&dp_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create bindless descriptor pool failed: {e}")))?;

        let set_layouts = [set0_layout];
        let ds_alloc_ci = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);
        let set0 = unsafe { ctx.device.allocate_descriptor_sets(&ds_alloc_ci) }
            .map_err(|e| PdfError::Gpu(format!("allocate persistent set0 failed: {e}")))?[0];

        let linear_sampler = unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| PdfError::Gpu(format!("create linear sampler failed: {e}")))?;

        let nearest_sampler = unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| PdfError::Gpu(format!("create nearest sampler failed: {e}")))?;

        let bindless = BindlessTexturePool {
            set0_layout,
            descriptor_pool,
            set0,
            linear_sampler,
            nearest_sampler,
            max_rgba_slots,
            max_bitplane_slots,
            slot0_max_groups,
            async_max_groups,
            next_rgba_slot: FIRST_DYNAMIC_RGBA_SLOT,
            next_bitplane_slot: 1,
            current_epoch: 1,
            cache: HashMap::new(),
            rgba_entries: HashMap::new(),
            bitplane_entries: HashMap::new(),
            free_rgba_slots: Vec::new(),
            free_bitplane_slots: Vec::new(),
            owned_images: Vec::new(),
        };

        let mut mem = Self {
            allocator,
            total_cpu_to_gpu_bytes,
            frame_slabs,
            staging_buf,
            staging_in_flight_timeline: 0,
            last_graphics_timeline: 0,
            atlas_gpu,
            bindless,
            transfer_pool,
            transfer_cmd,
            ctx,
        };

        // Populate permanent slot 0 white RGBA8 + slot 0 dummy 1-bpp R8_UINT textures.
        mem.upload_initial_dummies()?;
        Ok(mem)
    }

    fn upload_initial_dummies(&mut self) -> Result<()> {
        let white_img = self.create_optimal_image(
            "pedefeitor_dummy_white_1x1",
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let bitplane_img = self.create_optimal_image(
            "pedefeitor_dummy_1bpp_1x1",
            1,
            1,
            vk::Format::R8_UINT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )?;

        self.upload_image_bytes_sync(&white_img, &[255u8, 255, 255, 255], 1, 1)?;
        self.upload_image_bytes_sync(&bitplane_img, &[0u8], 1, 1)?;

        self.write_bindless_sampled_image(
            0,
            WHITE_TEXTURE_SLOT,
            white_img.view,
            self.bindless.linear_sampler,
        );
        self.write_bindless_sampled_image(1, 0, bitplane_img.view, self.bindless.nearest_sampler);

        self.bindless.owned_images.push(white_img);
        self.bindless.owned_images.push(bitplane_img);
        Ok(())
    }

    /// Create a `GpuOnly` `VK_IMAGE_TILING_OPTIMAL` 2D image + view with proper sharing mode.
    pub fn create_optimal_image(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<AllocatedImage> {
        let w = width.max(1);
        let h = height.max(1);
        let families = [self.ctx.gfx_family_index, self.ctx.transfer_family_index];
        let concurrent = self.ctx.gfx_family_index != self.ctx.transfer_family_index;

        let mut img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if concurrent {
            img_ci = img_ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families);
        } else {
            img_ci = img_ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }

        let image = unsafe { self.ctx.device.create_image(&img_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create_image({name}) failed: {e}")))?;
        let reqs = unsafe { self.ctx.device.get_image_memory_requirements(image) };
        let allocation = self
            .allocator
            .allocate(&AllocationCreateDesc {
                name,
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| PdfError::Gpu(format!("allocate image({name}) failed: {e}")))?;
        unsafe {
            self.ctx
                .device
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        }
        .map_err(|e| PdfError::Gpu(format!("bind_image_memory({name}) failed: {e}")))?;

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { self.ctx.device.create_image_view(&view_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create_image_view({name}) failed: {e}")))?;

        Ok(AllocatedImage {
            image,
            view,
            allocation: Some(allocation),
            format,
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        })
    }

    /// Create a `GpuToCpu` (`HOST_VISIBLE | HOST_CACHED`) staging buffer for headless readback.
    pub fn create_readback_buffer(&mut self, name: &str, size: u64) -> Result<AllocatedBuffer> {
        create_buffer(
            &self.ctx,
            &mut self.allocator,
            &mut self.total_cpu_to_gpu_bytes,
            name,
            size.max(256),
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
            false,
        )
    }

    /// Update a single bindless sampled image slot in persistent `set = 0`.
    pub fn write_bindless_sampled_image(
        &self,
        binding: u32,
        array_element: u32,
        view: vk::ImageView,
        sampler: vk::Sampler,
    ) {
        let info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.bindless.set0)
            .dst_binding(binding)
            .dst_array_element(array_element)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info)];
        unsafe { self.ctx.device.update_descriptor_sets(&write, &[]) };
    }

    /// Update a single storage image slot in persistent `set = 0` (`binding 2` PLS or `binding 3` RW).
    pub fn write_bindless_storage_image(
        &self,
        binding: u32,
        array_element: u32,
        view: vk::ImageView,
    ) {
        let info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.bindless.set0)
            .dst_binding(binding)
            .dst_array_element(array_element)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&info)];
        unsafe { self.ctx.device.update_descriptor_sets(&write, &[]) };
    }

    /// Wait for the frame slab at `frame_idx` to finish its prior GPU work and reclaim overflow buffers.
    pub fn acquire_frame_slab(&mut self, frame_idx: usize) -> Result<()> {
        let wait_val = self.frame_slabs[frame_idx].in_flight_timeline;
        if wait_val > 0 {
            self.ctx.wait_timeline(wait_val)?;
        }
        let overflow = std::mem::take(&mut self.frame_slabs[frame_idx].overflow_buffers);
        for buf in overflow {
            buf.destroy(
                &self.ctx.device,
                &mut self.allocator,
                &mut self.total_cpu_to_gpu_bytes,
            );
        }
        self.frame_slabs[frame_idx].reset();
        // Also sweep any retired atlas buffers whose timeline has completed
        let completed = unsafe {
            self.ctx
                .device
                .get_semaphore_counter_value(self.ctx.timeline_semaphore)
                .unwrap_or(0)
        };
        let mut keep = Vec::new();
        for (tv, buf) in self.atlas_gpu.retired.drain(..) {
            if tv <= completed {
                buf.destroy(
                    &self.ctx.device,
                    &mut self.allocator,
                    &mut self.total_cpu_to_gpu_bytes,
                );
            } else {
                keep.push((tv, buf));
            }
        }
        self.atlas_gpu.retired = keep;
        Ok(())
    }

    /// Advance the bindless texture usage epoch at the start of a new page so stale entries
    /// from completed prior pages can be safely reclaimed if the bindless pool fills up.
    #[inline]
    pub fn begin_page_bindless_epoch(&mut self) {
        self.bindless.current_epoch = self.bindless.current_epoch.wrapping_add(1).max(1);
    }

    /// Maximum timeline value currently referenced by any in-flight graphics submission.
    #[inline]
    pub fn max_in_flight_graphics_timeline(&self) -> u64 {
        let mut m = self.last_graphics_timeline;
        for slab in &self.frame_slabs {
            m = m.max(slab.in_flight_timeline);
        }
        m
    }

    /// Wait for all currently submitted graphics work to finish before overwriting shared GPU
    /// resources (e.g., atlas reset across documents or bindless slot reclamation).
    pub fn wait_all_graphics_in_flight(&self) -> Result<()> {
        let max_tv = self.max_in_flight_graphics_timeline();
        if max_tv > 0 {
            self.ctx.wait_timeline(max_tv)?;
        }
        Ok(())
    }

    /// Allocate a bindless RGBA/R8 sampled image slot, reclaiming unused slots from prior pages
    /// when the pool reaches `max_rgba_slots`.
    fn alloc_rgba_slot(&mut self) -> Result<Option<u32>> {
        if let Some(slot) = self.bindless.free_rgba_slots.pop() {
            return Ok(Some(slot));
        }
        if self.bindless.next_rgba_slot < self.bindless.max_rgba_slots {
            let slot = self.bindless.next_rgba_slot;
            self.bindless.next_rgba_slot += 1;
            return Ok(Some(slot));
        }
        // Wait for all in-flight graphics work and reclaim entries not used by the current page.
        self.wait_all_graphics_in_flight()?;
        let cur_epoch = self.bindless.current_epoch;
        let stale: Vec<u32> = self
            .bindless
            .rgba_entries
            .iter()
            .filter_map(|(&slot, e)| (e.last_used_epoch < cur_epoch).then_some(slot))
            .collect();
        for slot in stale {
            if let Some(entry) = self.bindless.rgba_entries.remove(&slot) {
                self.bindless.cache.remove(&entry.key);
                entry.img.destroy(&self.ctx.device, &mut self.allocator);
                self.bindless.free_rgba_slots.push(slot);
            }
        }
        Ok(self.bindless.free_rgba_slots.pop())
    }

    /// Allocate a bindless 1-bpp `R8_UINT` bitplane slot, reclaiming unused slots from prior pages
    /// when the pool reaches `max_bitplane_slots`.
    fn alloc_bitplane_slot(&mut self) -> Result<Option<u32>> {
        if let Some(slot) = self.bindless.free_bitplane_slots.pop() {
            return Ok(Some(slot));
        }
        if self.bindless.next_bitplane_slot < self.bindless.max_bitplane_slots {
            let slot = self.bindless.next_bitplane_slot;
            self.bindless.next_bitplane_slot += 1;
            return Ok(Some(slot));
        }
        self.wait_all_graphics_in_flight()?;
        let cur_epoch = self.bindless.current_epoch;
        let stale: Vec<u32> = self
            .bindless
            .bitplane_entries
            .iter()
            .filter_map(|(&slot, e)| (e.last_used_epoch < cur_epoch).then_some(slot))
            .collect();
        for slot in stale {
            if let Some(entry) = self.bindless.bitplane_entries.remove(&slot) {
                self.bindless.cache.remove(&entry.key);
                entry.img.destroy(&self.ctx.device, &mut self.allocator);
                self.bindless.free_bitplane_slots.push(slot);
            }
        }
        Ok(self.bindless.free_bitplane_slots.pop())
    }

    /// Upload a `Pod` slice into the current ReBAR `FrameUploadSlab`, transparently overflowing
    /// giant CAD slices (`> 32 MiB`) into a `GpuOnly` buffer streamed via `transfer_queue`.
    pub fn upload_frame_slice<T: Pod>(
        &mut self,
        frame_idx: usize,
        items: &[T],
        align: u64,
    ) -> Result<(u64, Option<u64>)> {
        if let Some(bda) = self.frame_slabs[frame_idx].write_pod_or_dummy(items, align) {
            return Ok((bda, None));
        }

        // Giant CAD page overflow: allocate `GpuOnly` buffer & stream in <=16 MiB chunks via `transfer_queue`!
        let raw: &[u8] = bytemuck::cast_slice(items);
        let size = ((raw.len() as u64).max(16) + 3) & !3;
        let gpu_buf = create_buffer(
            &self.ctx,
            &mut self.allocator,
            &mut self.total_cpu_to_gpu_bytes,
            "pedefeitor_cad_overflow_gpu",
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::GpuOnly,
            true,
        )?;
        let bda = gpu_buf.bda;
        let last_signal = self.stream_bytes_to_gpu_buffer(raw, gpu_buf.buffer, 0, size)?;
        self.frame_slabs[frame_idx].overflow_buffers.push(gpu_buf);
        Ok((bda, last_signal))
    }

    /// Mirror only append-only dirty deltas from `SlugAtlasSnapshot` into persistent `GpuOnly`
    /// buffers on `transfer_queue`, returning the timeline semaphore value to wait on (if any).
    pub fn sync_atlas_deltas(&mut self, snap: &SlugAtlasSnapshot) -> Result<Option<u64>> {
        let mut last_signal: Option<u64> = None;

        // Detect atlas identity/generation change or shrink across documents: wait for any
        // in-flight graphics work and re-upload cleanly from offset 0.
        let atlas_replaced = self.atlas_gpu.atlas_id != snap.atlas_id
            || snap.headers.len() < self.atlas_gpu.uploaded_headers
            || snap.bands.len() < self.atlas_gpu.uploaded_bands
            || snap.curve_indices.len() < self.atlas_gpu.uploaded_indices
            || snap.curves_f16.len() < self.atlas_gpu.uploaded_curves;
        if atlas_replaced {
            self.wait_all_graphics_in_flight()?;
            self.atlas_gpu.atlas_id = snap.atlas_id;
            self.atlas_gpu.generation = snap.generation;
            self.atlas_gpu.uploaded_headers = 0;
            self.atlas_gpu.uploaded_bands = 0;
            self.atlas_gpu.uploaded_indices = 0;
            self.atlas_gpu.uploaded_curves = 0;
        } else if self.atlas_gpu.generation == snap.generation
            && snap.headers.len() == self.atlas_gpu.uploaded_headers
            && snap.bands.len() == self.atlas_gpu.uploaded_bands
            && snap.curve_indices.len() == self.atlas_gpu.uploaded_indices
            && snap.curves_f16.len() == self.atlas_gpu.uploaded_curves
        {
            return Ok(None);
        } else {
            self.atlas_gpu.generation = snap.generation;
        }

        // 1. Headers
        if snap.headers.len() > self.atlas_gpu.uploaded_headers {
            let old = self.atlas_gpu.uploaded_headers;
            let elem_sz = core::mem::size_of::<pedefeitor_core::SlugBandHeader>();
            let req = (snap.headers.len() * elem_sz).max(64) as u64;
            if req > self.atlas_gpu.headers.size {
                last_signal = self.grow_atlas_buffer(AtlasBufKind::Headers, req)?;
            }
            let delta: &[u8] = bytemuck::cast_slice(&snap.headers[old..]);
            if let Some(s) = self.stream_bytes_to_gpu_buffer(
                delta,
                self.atlas_gpu.headers.buffer,
                (old * elem_sz) as u64,
                self.atlas_gpu.headers.size,
            )? {
                last_signal = Some(s);
            }
            self.atlas_gpu.uploaded_headers = snap.headers.len();
        }

        // 2. Bands
        if snap.bands.len() > self.atlas_gpu.uploaded_bands {
            let old = self.atlas_gpu.uploaded_bands;
            let elem_sz = core::mem::size_of::<[u16; 2]>();
            let req = (snap.bands.len() * elem_sz).max(64) as u64;
            if req > self.atlas_gpu.bands.size {
                last_signal = self.grow_atlas_buffer(AtlasBufKind::Bands, req)?;
            }
            let delta: &[u8] = bytemuck::cast_slice(&snap.bands[old..]);
            if let Some(s) = self.stream_bytes_to_gpu_buffer(
                delta,
                self.atlas_gpu.bands.buffer,
                (old * elem_sz) as u64,
                self.atlas_gpu.bands.size,
            )? {
                last_signal = Some(s);
            }
            self.atlas_gpu.uploaded_bands = snap.bands.len();
        }

        // 3. Curve indices (`u16`): align copy offset & length to 4-byte multiples for
        //    Metal/MoltenVK `vkCmdCopyBuffer` compliance and safe `f32`-fallback `uint` loads!
        if snap.curve_indices.len() > self.atlas_gpu.uploaded_indices {
            let start = self.atlas_gpu.uploaded_indices & !1usize;
            let elem_sz = core::mem::size_of::<u16>();
            let req = ((snap.curve_indices.len() * elem_sz) + 4).max(64) as u64;
            if req > self.atlas_gpu.indices.size {
                last_signal = self.grow_atlas_buffer(AtlasBufKind::Indices, req)?;
            }
            let delta: &[u8] = bytemuck::cast_slice(&snap.curve_indices[start..]);
            if let Some(s) = self.stream_bytes_to_gpu_buffer(
                delta,
                self.atlas_gpu.indices.buffer,
                (start * elem_sz) as u64,
                self.atlas_gpu.indices.size,
            )? {
                last_signal = Some(s);
            }
            self.atlas_gpu.uploaded_indices = snap.curve_indices.len();
        }

        // 4. Curves (`[u16; 4]` = `f16vec4`)
        if snap.curves_f16.len() > self.atlas_gpu.uploaded_curves {
            let old = self.atlas_gpu.uploaded_curves;
            let elem_sz = core::mem::size_of::<[u16; 4]>();
            let req = (snap.curves_f16.len() * elem_sz).max(64) as u64;
            if req > self.atlas_gpu.curves.size {
                last_signal = self.grow_atlas_buffer(AtlasBufKind::Curves, req)?;
            }
            let delta: &[u8] = bytemuck::cast_slice(&snap.curves_f16[old..]);
            if let Some(s) = self.stream_bytes_to_gpu_buffer(
                delta,
                self.atlas_gpu.curves.buffer,
                (old * elem_sz) as u64,
                self.atlas_gpu.curves.size,
            )? {
                last_signal = Some(s);
            }
            self.atlas_gpu.uploaded_curves = snap.curves_f16.len();
        }

        Ok(last_signal)
    }

    fn grow_atlas_buffer(&mut self, kind: AtlasBufKind, min_bytes: u64) -> Result<Option<u64>> {
        let (cur_size, cur_buf, name) = match kind {
            AtlasBufKind::Headers => (
                self.atlas_gpu.headers.size,
                self.atlas_gpu.headers.buffer,
                "pedefeitor_atlas_headers",
            ),
            AtlasBufKind::Bands => (
                self.atlas_gpu.bands.size,
                self.atlas_gpu.bands.buffer,
                "pedefeitor_atlas_bands",
            ),
            AtlasBufKind::Indices => (
                self.atlas_gpu.indices.size,
                self.atlas_gpu.indices.buffer,
                "pedefeitor_atlas_indices",
            ),
            AtlasBufKind::Curves => (
                self.atlas_gpu.curves.size,
                self.atlas_gpu.curves.buffer,
                "pedefeitor_atlas_curves_f16",
            ),
        };
        let new_size = min_bytes.next_power_of_two().max(cur_size * 2);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let new_buf = create_buffer(
            &self.ctx,
            &mut self.allocator,
            &mut self.total_cpu_to_gpu_bytes,
            name,
            new_size,
            usage,
            MemoryLocation::GpuOnly,
            true,
        )?;

        if self.staging_in_flight_timeline > 0 {
            self.ctx.wait_timeline(self.staging_in_flight_timeline)?;
        }

        let cmd = self.transfer_cmd;
        let signal_val = self.ctx.next_timeline_value();
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| PdfError::Gpu(format!("reset transfer cmd: {e}")))?;
            self.ctx
                .device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| PdfError::Gpu(format!("begin transfer cmd: {e}")))?;
            let copy = [vk::BufferCopy::default().size(cur_size)];
            self.ctx
                .device
                .cmd_copy_buffer(cmd, cur_buf, new_buf.buffer, &copy);
            if self.ctx.transfer_family_index == self.ctx.gfx_family_index {
                let b = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::VERTEX_SHADER
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    )
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                    .buffer(new_buf.buffer)
                    .offset(0)
                    .size(cur_size)];
                self.ctx.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&b),
                );
            }
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| PdfError::Gpu(format!("end transfer cmd: {e}")))?;
        }

        self.submit_transfer_cmd(signal_val)?;
        self.staging_in_flight_timeline = signal_val;

        let old_buf = match kind {
            AtlasBufKind::Headers => std::mem::replace(&mut self.atlas_gpu.headers, new_buf),
            AtlasBufKind::Bands => std::mem::replace(&mut self.atlas_gpu.bands, new_buf),
            AtlasBufKind::Indices => std::mem::replace(&mut self.atlas_gpu.indices, new_buf),
            AtlasBufKind::Curves => std::mem::replace(&mut self.atlas_gpu.curves, new_buf),
        };
        let retire_tv = signal_val.max(self.max_in_flight_graphics_timeline());
        self.atlas_gpu.retired.push((retire_tv, old_buf));
        Ok(Some(signal_val))
    }

    fn stream_bytes_to_gpu_buffer(
        &mut self,
        bytes: &[u8],
        dst_buffer: vk::Buffer,
        dst_base_offset: u64,
        dst_buffer_size: u64,
    ) -> Result<Option<u64>> {
        if bytes.is_empty() {
            return Ok(None);
        }
        let mut offset = 0usize;
        let mut last_signal = None;
        let chunk_max = (self.staging_buf.size as usize) & !3usize;

        while offset < bytes.len() {
            if self.staging_in_flight_timeline > 0 {
                self.ctx.wait_timeline(self.staging_in_flight_timeline)?;
            }
            let chunk_len = (bytes.len() - offset).min(chunk_max);
            let padded_len = (chunk_len + 3) & !3;
            let dst_off = dst_base_offset + offset as u64;
            let copy_len = if dst_off + (padded_len as u64) <= dst_buffer_size
                && (padded_len as u64) <= self.staging_buf.size
            {
                padded_len
            } else {
                chunk_len
            };

            let dst_ptr = self
                .staging_buf
                .mapped_ptr
                .ok_or_else(|| PdfError::Gpu("staging buffer not host mapped".into()))?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(offset),
                    dst_ptr.as_ptr(),
                    chunk_len,
                );
                if copy_len > chunk_len {
                    std::ptr::write_bytes(dst_ptr.as_ptr().add(chunk_len), 0, copy_len - chunk_len);
                }
            }

            let cmd = self.transfer_cmd;
            let signal_val = self.ctx.next_timeline_value();
            unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| PdfError::Gpu(format!("reset transfer cmd: {e}")))?;
                self.ctx
                    .device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| PdfError::Gpu(format!("begin transfer cmd: {e}")))?;
                let copy = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(dst_off)
                    .size(copy_len as u64)];
                self.ctx
                    .device
                    .cmd_copy_buffer(cmd, self.staging_buf.buffer, dst_buffer, &copy);
                if self.ctx.transfer_family_index == self.ctx.gfx_family_index {
                    let b = [vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::VERTEX_SHADER
                                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                                | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        )
                        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                        .buffer(dst_buffer)
                        .offset(dst_off)
                        .size(copy_len as u64)];
                    self.ctx.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().buffer_memory_barriers(&b),
                    );
                }
                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| PdfError::Gpu(format!("end transfer cmd: {e}")))?;
            }
            self.submit_transfer_cmd(signal_val)?;
            self.staging_in_flight_timeline = signal_val;
            last_signal = Some(signal_val);
            offset += chunk_len;
        }
        Ok(last_signal)
    }

    /// Ensure all `TransducedImage`s for a page live in the persistent bindless texture pool,
    /// returning `(per_page_bindless_slots, descriptor_updates_performed, last_upload_timeline)`.
    pub fn ensure_page_images(
        &mut self,
        images: &[TransducedImage],
    ) -> Result<(Vec<u32>, u32, Option<u64>)> {
        self.ensure_all_images(images.iter())
    }

    /// Ensure an arbitrary iterator of `TransducedImage`s (page images + periodic tiling tiles)
    /// live in the persistent bindless texture pool, preserving `Rgba16Straight` as native
    /// `R16G16B16A16_UNORM`.
    pub fn ensure_all_images<'a, I>(&mut self, images: I) -> Result<(Vec<u32>, u32, Option<u64>)>
    where
        I: IntoIterator<Item = &'a TransducedImage>,
    {
        let imgs: Vec<&'a TransducedImage> = images.into_iter().collect();
        let (slots, _uvs, desc_updates, sig) =
            self.ensure_all_images_with_atlas(&imgs, imgs.len(), 0)?;
        Ok((slots, desc_updates, sig))
    }

    /// Ensure all page images (`0..base_image_count`) and trailing tiling tiles
    /// (`base_image_count..`) live in the persistent bindless texture pool.
    ///
    /// When a page has more unique `Rgba8` images than fit inside `max_rgba_slots` (e.g.
    /// descriptor-constrained adapters like MoltenVK with `maxPerSetDescriptors = 1212` on pages
    /// containing 500–10,000+ distinct stencil/bitmap images), packable `ImageQuad` `Rgba8` images
    /// are automatically FFDH shelf-packed into power-of-two `RGBA8` atlas textures and returned
    /// with exact texel-aligned normalized UV rects `[u0, v0, u1, v1]` for `PaintShadingRecord::params0`!
    #[allow(clippy::type_complexity)]
    pub fn ensure_all_images_with_atlas(
        &mut self,
        images: &[&TransducedImage],
        base_image_count: usize,
        reserved_smask_layers: u32,
    ) -> Result<(Vec<u32>, HashMap<u32, [f32; 4]>, u32, Option<u64>)> {
        let mut slots = vec![WHITE_TEXTURE_SLOT; images.len()];
        let mut uv_overrides: HashMap<u32, [f32; 4]> = HashMap::new();
        let mut desc_updates = 0u32;
        let mut last_signal: Option<u64> = None;

        // Count unique RGBA/16-bit images on this page to decide whether shelf-packing is needed.
        let avail_rgba = self
            .bindless
            .max_rgba_slots
            .saturating_sub(FIRST_DYNAMIC_RGBA_SLOT)
            .saturating_sub(reserved_smask_layers)
            .saturating_sub(8) as usize;

        let mut unique_rgba_keys: std::collections::HashSet<(u64, u32, u32, u8)> =
            std::collections::HashSet::new();
        let mut packable_indices: Vec<usize> = Vec::new();
        let atlas_max_dim = self.ctx.caps.max_image_dimension_2d.clamp(512, 4096);
        let max_pack_item = (atlas_max_dim / 2).min(2048);
        for (idx, img) in images.iter().enumerate() {
            match img {
                TransducedImage::Rgba8 { width, height, .. } => {
                    unique_rgba_keys.insert((img.content_hash(), *width, *height, 0));
                    if idx < base_image_count && *width <= max_pack_item && *height <= max_pack_item
                    {
                        packable_indices.push(idx);
                    }
                }
                TransducedImage::Rgba16Straight { width, height, .. } => {
                    unique_rgba_keys.insert((img.content_hash(), *width, *height, 2));
                }
                TransducedImage::Bilevel1Bpp { .. } => {}
            }
        }

        let mut packed_mask = vec![false; images.len()];
        if unique_rgba_keys.len() > avail_rgba && !packable_indices.is_empty() {
            // Deduplicate packable RGBA8 images by `(hash, w, h)` and FFDH shelf-pack into
            // power-of-two atlas textures (exact IEEE-754 power-of-two division -> bit-exact
            // `round(params0 * dims)` in `abi.glsl` with zero texel bleeding!).
            let mut uniq_map: HashMap<(u64, u32, u32), usize> =
                HashMap::with_capacity(packable_indices.len());
            let mut uniq_imgs: Vec<(u32, u32, &[u8])> = Vec::new();
            let mut idx_to_uid: Vec<(usize, usize)> = Vec::with_capacity(packable_indices.len());

            for &img_idx in &packable_indices {
                if let TransducedImage::Rgba8 {
                    width,
                    height,
                    data,
                    ..
                } = images[img_idx]
                {
                    let key = (images[img_idx].content_hash(), *width, *height);
                    let uid = *uniq_map.entry(key).or_insert_with(|| {
                        let id = uniq_imgs.len();
                        uniq_imgs.push(((*width).max(1), (*height).max(1), data.as_slice()));
                        id
                    });
                    idx_to_uid.push((img_idx, uid));
                    packed_mask[img_idx] = true;
                }
            }

            let mut order: Vec<usize> = (0..uniq_imgs.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                uniq_imgs[b]
                    .1
                    .cmp(&uniq_imgs[a].1)
                    .then_with(|| uniq_imgs[b].0.cmp(&uniq_imgs[a].0))
            });

            #[derive(Copy, Clone, Default)]
            struct AtlasTile {
                page: usize,
                x: u32,
                y: u32,
                w: u32,
                h: u32,
            }
            let mut placements = vec![AtlasTile::default(); uniq_imgs.len()];
            let mut page_dims: Vec<(u32, u32)> = Vec::new();
            let mut cur_page = 0usize;
            let mut cur_x = 0u32;
            let mut cur_y = 0u32;
            let mut shelf_h = 0u32;
            let mut used_w = 0u32;
            let mut used_h = 0u32;

            for &uid in &order {
                let (iw, ih, _) = uniq_imgs[uid];
                if cur_x > 0 && cur_x + iw > atlas_max_dim {
                    cur_x = 0;
                    cur_y += shelf_h;
                    shelf_h = 0;
                }
                if cur_y + ih > atlas_max_dim {
                    let pw = used_w.next_power_of_two().clamp(64, atlas_max_dim);
                    let ph = used_h.next_power_of_two().clamp(64, atlas_max_dim);
                    page_dims.push((pw, ph));
                    cur_page += 1;
                    cur_x = 0;
                    cur_y = 0;
                    shelf_h = 0;
                    used_w = 0;
                    used_h = 0;
                }
                placements[uid] = AtlasTile {
                    page: cur_page,
                    x: cur_x,
                    y: cur_y,
                    w: iw,
                    h: ih,
                };
                cur_x += iw;
                shelf_h = shelf_h.max(ih);
                used_w = used_w.max(cur_x);
                used_h = used_h.max(cur_y + shelf_h);
            }
            if used_w > 0 && used_h > 0 {
                let pw = used_w.next_power_of_two().clamp(64, atlas_max_dim);
                let ph = used_h.next_power_of_two().clamp(64, atlas_max_dim);
                page_dims.push((pw, ph));
            }

            let num_pages = page_dims.len();
            let mut page_bufs: Vec<Vec<u8>> = page_dims
                .iter()
                .map(|&(pw, ph)| vec![0u8; (pw as usize) * (ph as usize) * 4])
                .collect();
            for (uid, &(iw, ih, src)) in uniq_imgs.iter().enumerate() {
                let pl = placements[uid];
                if pl.page >= num_pages {
                    continue;
                }
                let pw = page_dims[pl.page].0 as usize;
                let dst = &mut page_bufs[pl.page];
                let row_bytes = (iw as usize) * 4;
                for y in 0..(ih as usize) {
                    let s0 = y * row_bytes;
                    let d0 = ((pl.y as usize + y) * pw + pl.x as usize) * 4;
                    if s0 + row_bytes <= src.len() && d0 + row_bytes <= dst.len() {
                        dst[d0..d0 + row_bytes].copy_from_slice(&src[s0..s0 + row_bytes]);
                    }
                }
            }

            let cur_epoch = self.bindless.current_epoch;
            let mut page_bindless_slots = vec![WHITE_TEXTURE_SLOT; num_pages];
            for p_idx in 0..num_pages {
                let (pw, ph) = page_dims[p_idx];
                let pixels = &page_bufs[p_idx];
                let hash = hash_bytes_fnv1a(pixels);
                let key = (hash, pw, ph, 4u8);
                if let Some(&slot) = self.bindless.cache.get(&key) {
                    if let Some(e) = self.bindless.rgba_entries.get_mut(&slot) {
                        e.last_used_epoch = cur_epoch;
                    }
                    page_bindless_slots[p_idx] = slot;
                    continue;
                }
                let Some(slot) = self.alloc_rgba_slot()? else {
                    continue;
                };
                let alloc_img = self.create_optimal_image(
                    "pedefeitor_bindless_rgba8_atlas",
                    pw,
                    ph,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                )?;
                let sig = self.upload_image_bytes_async(&alloc_img, pixels, pw, ph)?;
                last_signal = sig.or(last_signal);
                self.write_bindless_sampled_image(
                    0,
                    slot,
                    alloc_img.view,
                    self.bindless.linear_sampler,
                );
                self.bindless.rgba_entries.insert(
                    slot,
                    BindlessSlotEntry {
                        key,
                        img: alloc_img,
                        last_used_epoch: cur_epoch,
                    },
                );
                self.bindless.cache.insert(key, slot);
                desc_updates += 1;
                page_bindless_slots[p_idx] = slot;
            }

            for &(img_idx, uid) in &idx_to_uid {
                let pl = placements[uid];
                if pl.page < num_pages {
                    let (pw, ph) = page_dims[pl.page];
                    let inv_w = 1.0 / (pw as f32);
                    let inv_h = 1.0 / (ph as f32);
                    slots[img_idx] = page_bindless_slots[pl.page];
                    uv_overrides.insert(
                        img_idx as u32,
                        [
                            pl.x as f32 * inv_w,
                            pl.y as f32 * inv_h,
                            (pl.x + pl.w) as f32 * inv_w,
                            (pl.y + pl.h) as f32 * inv_h,
                        ],
                    );
                }
            }
        }

        let cur_epoch = self.bindless.current_epoch;
        for (idx, img) in images.iter().enumerate() {
            if packed_mask[idx] {
                continue;
            }
            let hash = img.content_hash();
            match img {
                TransducedImage::Rgba8 {
                    width,
                    height,
                    data,
                    ..
                } => {
                    let key = (hash, *width, *height, 0u8);
                    if let Some(&slot) = self.bindless.cache.get(&key) {
                        if let Some(e) = self.bindless.rgba_entries.get_mut(&slot) {
                            e.last_used_epoch = cur_epoch;
                        }
                        slots[idx] = slot;
                        continue;
                    }
                    let Some(slot) = self.alloc_rgba_slot()? else {
                        slots[idx] = WHITE_TEXTURE_SLOT;
                        continue;
                    };

                    let alloc_img = self.create_optimal_image(
                        "pedefeitor_bindless_rgba8",
                        *width,
                        *height,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    )?;
                    let sig = self.upload_image_bytes_async(
                        &alloc_img,
                        data.as_slice(),
                        (*width).max(1),
                        (*height).max(1),
                    )?;
                    last_signal = sig.or(last_signal);
                    self.write_bindless_sampled_image(
                        0,
                        slot,
                        alloc_img.view,
                        self.bindless.linear_sampler,
                    );
                    self.bindless.rgba_entries.insert(
                        slot,
                        BindlessSlotEntry {
                            key,
                            img: alloc_img,
                            last_used_epoch: cur_epoch,
                        },
                    );
                    self.bindless.cache.insert(key, slot);
                    desc_updates += 1;
                    slots[idx] = slot;
                }
                TransducedImage::Rgba16Straight {
                    width,
                    height,
                    data,
                    ..
                } => {
                    let key = (hash, *width, *height, 2u8);
                    if let Some(&slot) = self.bindless.cache.get(&key) {
                        if let Some(e) = self.bindless.rgba_entries.get_mut(&slot) {
                            e.last_used_epoch = cur_epoch;
                        }
                        slots[idx] = slot;
                        continue;
                    }
                    let Some(slot) = self.alloc_rgba_slot()? else {
                        slots[idx] = WHITE_TEXTURE_SLOT;
                        continue;
                    };

                    let alloc_img = self.create_optimal_image(
                        "pedefeitor_bindless_rgba16u",
                        *width,
                        *height,
                        vk::Format::R16G16B16A16_UNORM,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    )?;
                    let raw_bytes: &[u8] = bytemuck::cast_slice(data.as_slice());
                    let sig = self.upload_image_bytes_async(
                        &alloc_img,
                        raw_bytes,
                        (*width).max(1),
                        (*height).max(1),
                    )?;
                    last_signal = sig.or(last_signal);
                    self.write_bindless_sampled_image(
                        0,
                        slot,
                        alloc_img.view,
                        self.bindless.nearest_sampler,
                    );
                    self.bindless.rgba_entries.insert(
                        slot,
                        BindlessSlotEntry {
                            key,
                            img: alloc_img,
                            last_used_epoch: cur_epoch,
                        },
                    );
                    self.bindless.cache.insert(key, slot);
                    desc_updates += 1;
                    slots[idx] = slot;
                }
                TransducedImage::Bilevel1Bpp {
                    width: _,
                    height,
                    row_stride_bytes,
                    data,
                    ..
                } => {
                    let w = (*row_stride_bytes).max(1);
                    let h_px = (*height).max(1);
                    let key = (hash, w, h_px, 1u8);
                    if let Some(&slot) = self.bindless.cache.get(&key) {
                        if let Some(e) = self.bindless.bitplane_entries.get_mut(&slot) {
                            e.last_used_epoch = cur_epoch;
                        }
                        slots[idx] = slot;
                        continue;
                    }
                    let Some(slot) = self.alloc_bitplane_slot()? else {
                        slots[idx] = 0;
                        continue;
                    };

                    let alloc_img = self.create_optimal_image(
                        "pedefeitor_bindless_1bpp_r8u",
                        w,
                        h_px,
                        vk::Format::R8_UINT,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    )?;
                    let sig =
                        self.upload_image_bytes_async(&alloc_img, data.as_slice(), w, h_px)?;
                    last_signal = sig.or(last_signal);
                    self.write_bindless_sampled_image(
                        1,
                        slot,
                        alloc_img.view,
                        self.bindless.nearest_sampler,
                    );
                    self.bindless.bitplane_entries.insert(
                        slot,
                        BindlessSlotEntry {
                            key,
                            img: alloc_img,
                            last_used_epoch: cur_epoch,
                        },
                    );
                    self.bindless.cache.insert(key, slot);
                    desc_updates += 1;
                    slots[idx] = slot;
                }
            }
        }

        Ok((slots, uv_overrides, desc_updates, last_signal))
    }

    /// Upload packed `R8_UNORM` soft-mask atlas layers into bindless `u_textures[]` slots
    /// (content-hashed & deduplicated), returning per-layer bindless slot indices.
    pub fn ensure_smask_atlas(
        &mut self,
        atlas: &PackedSoftMaskAtlas,
    ) -> Result<(Vec<u32>, u32, Option<u64>)> {
        if atlas.records.is_empty() || atlas.layers == 0 {
            return Ok((Vec::new(), 0, None));
        }
        let w = atlas.width.max(1);
        let h = atlas.height.max(1);
        let layer_bytes = (w as usize) * (h as usize);
        let mut layer_slots = Vec::with_capacity(atlas.layers as usize);
        let mut desc_updates = 0u32;
        let mut last_signal: Option<u64> = None;
        let cur_epoch = self.bindless.current_epoch;

        for layer in 0..(atlas.layers as usize) {
            let start = layer * layer_bytes;
            let end = (start + layer_bytes).min(atlas.data.len());
            let slice = &atlas.data[start..end];
            let hash = hash_bytes_fnv1a(slice);
            let key = (hash, w, h, 3u8);
            if let Some(&slot) = self.bindless.cache.get(&key) {
                if let Some(e) = self.bindless.rgba_entries.get_mut(&slot) {
                    e.last_used_epoch = cur_epoch;
                }
                layer_slots.push(slot);
                continue;
            }
            let Some(slot) = self.alloc_rgba_slot()? else {
                layer_slots.push(WHITE_TEXTURE_SLOT);
                continue;
            };

            let alloc_img = self.create_optimal_image(
                "pedefeitor_bindless_smask_r8",
                w,
                h,
                vk::Format::R8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?;
            let sig = self.upload_image_bytes_async(&alloc_img, slice, w, h)?;
            last_signal = sig.or(last_signal);
            self.write_bindless_sampled_image(
                0,
                slot,
                alloc_img.view,
                self.bindless.nearest_sampler,
            );
            self.bindless.rgba_entries.insert(
                slot,
                BindlessSlotEntry {
                    key,
                    img: alloc_img,
                    last_used_epoch: cur_epoch,
                },
            );
            self.bindless.cache.insert(key, slot);
            desc_updates += 1;
            layer_slots.push(slot);
        }
        Ok((layer_slots, desc_updates, last_signal))
    }

    fn upload_image_bytes_sync(
        &mut self,
        img: &AllocatedImage,
        bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
        if let Some(sig) = self.upload_image_bytes_async(img, bytes, width, height)? {
            self.ctx.wait_timeline(sig)?;
        }
        Ok(())
    }

    fn upload_image_bytes_async(
        &mut self,
        img: &AllocatedImage,
        bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Option<u64>> {
        let bpp = match img.format {
            vk::Format::R8_UINT | vk::Format::R8_UNORM => 1usize,
            vk::Format::R16G16B16A16_UNORM | vk::Format::R16G16B16A16_SFLOAT => 8usize,
            _ => 4usize,
        };
        let row_bytes = (width as usize) * bpp;
        let expected_len = row_bytes * (height as usize);
        if expected_len == 0 {
            return Ok(None);
        }

        let max_rows_per_chunk = ((self.staging_buf.size as usize) / row_bytes.max(1)).max(1);
        let mut y = 0u32;
        let mut last_signal = None;

        while y < height {
            if self.staging_in_flight_timeline > 0 {
                self.ctx.wait_timeline(self.staging_in_flight_timeline)?;
            }
            let chunk_h = (height - y).min(max_rows_per_chunk as u32);
            let byte_off = (y as usize) * row_bytes;
            let byte_len = (chunk_h as usize) * row_bytes;

            let dst_ptr = self
                .staging_buf
                .mapped_ptr
                .ok_or_else(|| PdfError::Gpu("staging buffer not host mapped".into()))?;
            let avail = bytes.len().saturating_sub(byte_off).min(byte_len);
            unsafe {
                if avail > 0 {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr().add(byte_off),
                        dst_ptr.as_ptr(),
                        avail,
                    );
                }
                if avail < byte_len {
                    std::ptr::write_bytes(dst_ptr.as_ptr().add(avail), 0, byte_len - avail);
                }
            }

            let cmd = self.transfer_cmd;
            let signal_val = self.ctx.next_timeline_value();
            let is_first = y == 0;
            let is_last = y + chunk_h >= height;

            unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| PdfError::Gpu(format!("reset transfer cmd: {e}")))?;
                self.ctx
                    .device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| PdfError::Gpu(format!("begin transfer cmd: {e}")))?;

                if is_first {
                    let pre = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(img.image)
                        .subresource_range(color_subresource_range())];
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&pre);
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                }

                let region = [vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D {
                        x: 0,
                        y: y as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height: chunk_h,
                        depth: 1,
                    })];
                self.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    self.staging_buf.buffer,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );

                if is_last {
                    // Transition uploaded textures for both FRAGMENT_SHADER and COMPUTE_SHADER
                    // (e.g. `pedefeitor_resolve.comp` sampling soft masks from `u_textures[]`).
                    let dst_stage = if self.ctx.transfer_family_index == self.ctx.gfx_family_index {
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER
                    } else {
                        vk::PipelineStageFlags2::NONE
                    };
                    let dst_access = if self.ctx.transfer_family_index == self.ctx.gfx_family_index
                    {
                        vk::AccessFlags2::SHADER_SAMPLED_READ
                    } else {
                        vk::AccessFlags2::NONE
                    };
                    let post = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst_access)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(img.image)
                        .subresource_range(color_subresource_range())];
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&post);
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                }

                self.ctx
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| PdfError::Gpu(format!("end transfer cmd: {e}")))?;
            }

            self.submit_transfer_cmd(signal_val)?;
            self.staging_in_flight_timeline = signal_val;
            last_signal = Some(signal_val);
            y += chunk_h;
        }
        Ok(last_signal)
    }

    fn submit_transfer_cmd(&self, signal_value: u64) -> Result<()> {
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(self.transfer_cmd)];
        let sig_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.ctx.timeline_semaphore)
            .value(signal_value)
            .stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)];
        let submit = [vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_info)
            .signal_semaphore_infos(&sig_info)];

        let q = self
            .ctx
            .transfer_queue
            .lock()
            .map_err(|_| PdfError::Gpu("transfer_queue mutex poisoned".into()))?;
        unsafe {
            self.ctx
                .device
                .queue_submit2(*q, &submit, vk::Fence::null())
        }
        .map_err(|e| PdfError::Gpu(format!("transfer queue_submit2 failed: {e}")))?;
        Ok(())
    }
}

impl Drop for VulkanMemory {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        // Destroy all images & buffers cleanly before `self.allocator` drops!
        for img in self.bindless.owned_images.drain(..) {
            img.destroy(&self.ctx.device, &mut self.allocator);
        }
        for (_, entry) in self.bindless.rgba_entries.drain() {
            entry.img.destroy(&self.ctx.device, &mut self.allocator);
        }
        for (_, entry) in self.bindless.bitplane_entries.drain() {
            entry.img.destroy(&self.ctx.device, &mut self.allocator);
        }
        unsafe {
            self.ctx
                .device
                .destroy_sampler(self.bindless.linear_sampler, None);
            self.ctx
                .device
                .destroy_sampler(self.bindless.nearest_sampler, None);
            self.ctx
                .device
                .destroy_descriptor_pool(self.bindless.descriptor_pool, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.bindless.set0_layout, None);
            self.ctx
                .device
                .destroy_command_pool(self.transfer_pool, None);
        }

        // Destroy frame slabs & overflow buffers
        for slab in &mut self.frame_slabs {
            for ov in slab.overflow_buffers.drain(..) {
                ov.destroy(
                    &self.ctx.device,
                    &mut self.allocator,
                    &mut self.total_cpu_to_gpu_bytes,
                );
            }
            unsafe { self.ctx.device.destroy_buffer(slab.buf.buffer, None) };
            if let Some(a) = slab.buf.allocation.take() {
                let _ = self.allocator.free(a);
            }
        }
        unsafe {
            self.ctx
                .device
                .destroy_buffer(self.staging_buf.buffer, None)
        };
        if let Some(a) = self.staging_buf.allocation.take() {
            let _ = self.allocator.free(a);
        }

        // Destroy atlas GPU buffers
        for (_, b) in self.atlas_gpu.retired.drain(..) {
            b.destroy(
                &self.ctx.device,
                &mut self.allocator,
                &mut self.total_cpu_to_gpu_bytes,
            );
        }
        for b in [
            &mut self.atlas_gpu.headers,
            &mut self.atlas_gpu.bands,
            &mut self.atlas_gpu.indices,
            &mut self.atlas_gpu.curves,
        ] {
            unsafe { self.ctx.device.destroy_buffer(b.buffer, None) };
            if let Some(a) = b.allocation.take() {
                let _ = self.allocator.free(a);
            }
        }
    }
}

#[derive(Copy, Clone)]
enum AtlasBufKind {
    Headers,
    Bands,
    Indices,
    Curves,
}

#[allow(clippy::too_many_arguments)]
fn create_buffer(
    ctx: &VulkanContext,
    allocator: &mut Allocator,
    total_cpu_to_gpu: &mut u64,
    name: &str,
    size: u64,
    usage: vk::BufferUsageFlags,
    location: MemoryLocation,
    with_bda: bool,
) -> Result<AllocatedBuffer> {
    let is_cpu_to_gpu = matches!(location, MemoryLocation::CpuToGpu);
    if is_cpu_to_gpu && *total_cpu_to_gpu + size > MAX_TOTAL_REBAR_BYTES {
        return Err(PdfError::Gpu(format!(
            "ReBAR CpuToGpu cap ({MAX_TOTAL_REBAR_BYTES} B) exceeded by {name} ({size} B, active={})",
            *total_cpu_to_gpu
        )));
    }

    let families = [ctx.gfx_family_index, ctx.transfer_family_index];
    let concurrent = ctx.gfx_family_index != ctx.transfer_family_index;

    let mut ci = vk::BufferCreateInfo::default().size(size).usage(usage);
    if concurrent {
        ci = ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&families);
    } else {
        ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }

    let buffer = unsafe { ctx.device.create_buffer(&ci, None) }
        .map_err(|e| PdfError::Gpu(format!("create_buffer({name}) failed: {e}")))?;
    let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
    let allocation = allocator
        .allocate(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })
        .map_err(|e| PdfError::Gpu(format!("allocate buffer({name}) failed: {e}")))?;
    unsafe {
        ctx.device
            .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
    }
    .map_err(|e| PdfError::Gpu(format!("bind_buffer_memory({name}) failed: {e}")))?;

    let bda = if with_bda {
        unsafe {
            ctx.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        }
    } else {
        0
    };
    let mapped_ptr = allocation.mapped_ptr().map(|p| p.cast::<u8>());
    if is_cpu_to_gpu {
        *total_cpu_to_gpu += size;
    }

    Ok(AllocatedBuffer {
        buffer,
        allocation: Some(allocation),
        size,
        bda,
        mapped_ptr,
        is_cpu_to_gpu,
    })
}

#[inline]
pub fn color_subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn hash_bytes_fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
