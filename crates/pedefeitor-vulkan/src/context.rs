//! Vulkan 1.3/1.4 device negotiation, runtime `BlendPath` capability probing, dual queue
//! setup, monotonic timeline semaphore, `VkPipelineCache` persistence, and optional
//! `VK_LAYER_KHRONOS_validation` (+ Synchronization Validation) capture.

use std::ffi::{CStr, CString, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use pedefeitor_core::{PdfError, Result};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

/// Runtime programmable-blending execution tier negotiated at `VkPhysicalDevice` selection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BlendPath {
    /// `VK_KHR_dynamic_rendering_local_read` (or Vulkan 1.4 core) +
    /// `VK_EXT_rasterization_order_attachment_access` (on-chip TBDR tile memory).
    TileLocalReadRoaa,
    /// `VK_EXT_fragment_shader_interlock` (`fragmentShaderPixelInterlock`) for NVIDIA/Intel/AMD.
    FragmentShaderInterlock,
    /// Universal Vulkan 1.3 baseline: hardware ROP pipelines + tight-bbox `@workgroup_size(16,16,1)`
    /// SPIR-V compute resolve for non-separable PDF 1.4 blends and `/SMask`.
    HybridComputeFallback,
}

/// Explicit policy controlling which `BlendPath` tier is executed (for Auto or parity tests).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendPolicy {
    #[default]
    Auto,
    ForceRoaa,
    ForceFsi,
    ForceRopCompute,
}

/// Hardware capabilities probed on the selected `VkPhysicalDevice`.
#[derive(Copy, Clone, Debug, Default)]
pub struct DeviceCapabilities {
    pub api_version: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub supports_shader_f16: bool,
    pub supports_roaa: bool,
    pub supports_fsi: bool,
    pub supports_external_memory_fd: bool,
    pub supports_external_dma_buf: bool,
    pub supports_external_semaphore_fd: bool,
    pub supports_portability_subset: bool,
    pub max_sampled_images: u32,
    pub max_storage_images: u32,
    pub max_per_set_descriptors: u32,
    pub max_push_constants_size: u32,
    pub max_image_dimension_2d: u32,
    pub dedicated_transfer_queue: bool,
    pub timestamp_period_ns: f32,
    pub supports_timestamps: bool,
}

/// Configuration for initializing [`VulkanContext`] / [`crate::VulkanRenderer`].
#[derive(Clone, Debug)]
pub struct VulkanConfig {
    /// Enable `VK_LAYER_KHRONOS_validation` (+ Synchronization Validation) if installed.
    pub enable_validation: bool,
    /// Override selected `BlendPath` (defaults to `BlendPolicy::Auto`).
    pub blend_policy: BlendPolicy,
    /// Force `f32` unpack SPIR-V fallback even when `shader_float16` is supported (for testing).
    pub force_f32_shaders: bool,
    /// Optional window display handle for surface extension negotiation.
    pub required_surface_display: Option<RawDisplayHandle>,
    /// Persist `VkPipelineCache` to `$XDG_CACHE_HOME/pedefeitor/vk_pso.bin`.
    pub persist_pipeline_cache: bool,
    /// Allow falling back to software CPU Vulkan devices (e.g. Mesa `llvmpipe`).
    /// True by default so tests and explicit `--backend vulkan` work on headless machines.
    pub allow_software_device: bool,
}

impl Default for VulkanConfig {
    fn default() -> Self {
        let env_val = std::env::var("PEDEFEITOR_VK_VALIDATION")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self {
            enable_validation: env_val,
            blend_policy: BlendPolicy::Auto,
            force_f32_shaders: false,
            required_surface_display: None,
            persist_pipeline_cache: true,
            allow_software_device: true,
        }
    }
}

/// Thread-safe validation log populated by `VK_EXT_debug_utils` when validation is enabled.
#[derive(Default)]
pub struct ValidationState {
    pub error_count: AtomicU32,
    pub warning_count: AtomicU32,
    pub messages: Mutex<Vec<String>>,
}

impl ValidationState {
    pub fn reset(&self) {
        self.error_count.store(0, Ordering::SeqCst);
        self.warning_count.store(0, Ordering::SeqCst);
        if let Ok(mut msgs) = self.messages.lock() {
            msgs.clear();
        }
    }

    pub fn errors(&self) -> u32 {
        self.error_count.load(Ordering::SeqCst)
    }

    pub fn warnings(&self) -> u32 {
        self.warning_count.load(Ordering::SeqCst)
    }

    pub fn snapshot_messages(&self) -> Vec<String> {
        self.messages.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

unsafe extern "system" fn debug_utils_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    msg_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    if p_callback_data.is_null() || p_user_data.is_null() {
        return vk::FALSE;
    }
    let state = unsafe { &*(p_user_data as *const ValidationState) };
    let data = unsafe { &*p_callback_data };
    let msg = if data.p_message.is_null() {
        "<null>".to_string()
    } else {
        unsafe { CStr::from_ptr(data.p_message) }
            .to_string_lossy()
            .into_owned()
    };

    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        state.error_count.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut m) = state.messages.lock() {
            m.push(format!("[VK_ERROR {:?}] {msg}", msg_type));
        }
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        // Ignore pure loader informational/performance chatter, keep validation & sync warnings.
        if msg_type.contains(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION) {
            state.warning_count.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut m) = state.messages.lock() {
                m.push(format!("[VK_WARN {:?}] {msg}", msg_type));
            }
        }
    }
    vk::FALSE
}

/// Owned Vulkan 1.3/1.4 core context shared across memory pools, pipelines, and command passes.
pub struct VulkanContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub validation_state: Box<ValidationState>,
    pub validation_enabled: bool,

    pub physical_device: vk::PhysicalDevice,
    pub device_name: String,
    pub caps: DeviceCapabilities,
    pub default_blend_path: BlendPath,
    pub use_shader_f16: bool,

    pub device: ash::Device,
    pub gfx_family_index: u32,
    pub transfer_family_index: u32,
    pub graphics_compute_queue: Mutex<vk::Queue>,
    pub transfer_queue: Mutex<vk::Queue>,

    /// Single monotonically advancing timeline semaphore synchronizing transfer + graphics + readback.
    pub timeline_semaphore: vk::Semaphore,
    pub timeline_value: AtomicU64,

    pub pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<PathBuf>,

    #[cfg(target_os = "linux")]
    pub ext_memory_fd: Option<ash::khr::external_memory_fd::Device>,
    #[cfg(target_os = "linux")]
    pub ext_semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
}

impl VulkanContext {
    /// Negotiate Vulkan 1.3/1.4 instance, physical device, queues, timeline semaphore, and PSO cache.
    pub fn new(config: &VulkanConfig) -> Result<Arc<Self>> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| PdfError::Gpu(format!("failed to load libvulkan via ash: {e}")))?;

        let instance_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| PdfError::Gpu(format!("vkEnumerateInstanceVersion failed: {e}")))?
            .unwrap_or(vk::API_VERSION_1_0);
        if instance_version < vk::API_VERSION_1_3 {
            return Err(PdfError::Gpu(format!(
                "Vulkan 1.3 required, loader reports {}.{}.{}",
                vk::api_version_major(instance_version),
                vk::api_version_minor(instance_version),
                vk::api_version_patch(instance_version),
            )));
        }

        let available_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_khronos_validation = available_layers.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name.to_bytes() == b"VK_LAYER_KHRONOS_validation"
        });
        let validation_enabled = config.enable_validation && has_khronos_validation;

        let available_inst_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_inst_ext = |target: &CStr| -> bool {
            available_inst_exts.iter().any(|e| {
                let n = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                n == target
            })
        };

        let mut inst_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if let Some(display) = config.required_surface_display {
            let required = ash_window::enumerate_required_extensions(display)
                .map_err(|e| PdfError::Gpu(format!("ash_window extensions failed: {e}")))?;
            inst_exts.extend_from_slice(required);
        }
        let enable_debug_utils = validation_enabled && has_inst_ext(ash::ext::debug_utils::NAME);
        if enable_debug_utils {
            inst_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let enable_portability_enum = has_inst_ext(ash::khr::portability_enumeration::NAME);
        if enable_portability_enum {
            inst_exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
        }

        let validation_layer_name = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
        let enabled_layers: Vec<*const std::ffi::c_char> = if validation_enabled {
            vec![validation_layer_name.as_ptr()]
        } else {
            Vec::new()
        };

        let app_name = CString::new("pedefeitor").unwrap();
        let engine_name = CString::new("pedefeitor-vulkan-v2").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 2, 0, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 2, 0, 0))
            .api_version(vk::API_VERSION_1_3);

        let validation_state = Box::new(ValidationState::default());
        let state_ptr = (&*validation_state as *const ValidationState) as *mut c_void;

        let mut debug_messenger_ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_utils_callback))
            .user_data(state_ptr);

        let sync_val_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut val_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_val_enables);

        let mut inst_ci = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&inst_exts)
            .enabled_layer_names(&enabled_layers);
        if enable_portability_enum {
            inst_ci = inst_ci.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        if enable_debug_utils {
            inst_ci = inst_ci.push_next(&mut debug_messenger_ci);
        }
        if validation_enabled {
            inst_ci = inst_ci.push_next(&mut val_features);
        }

        let instance = unsafe { entry.create_instance(&inst_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("vkCreateInstance failed: {e}")))?;

        let debug_utils = if enable_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messenger =
                unsafe { loader.create_debug_utils_messenger(&debug_messenger_ci, None) }.map_err(
                    |e| PdfError::Gpu(format!("create_debug_utils_messenger failed: {e}")),
                )?;
            Some((loader, messenger))
        } else {
            None
        };

        // Enumerate physical devices and pick the best Vulkan 1.3+ candidate
        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| PdfError::Gpu(format!("enumerate_physical_devices failed: {e}")))?;

        let mut best: Option<(i32, vk::PhysicalDevice, String, DeviceCapabilities)> = None;
        for &pdev in &physical_devices {
            if let Some((score, name, caps)) = Self::probe_physical_device(&instance, pdev) {
                if !config.allow_software_device && caps.device_type == vk::PhysicalDeviceType::CPU
                {
                    continue;
                }
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, pdev, name, caps));
                }
            }
        }

        let (_, physical_device, device_name, mut caps) = best.ok_or_else(|| {
            PdfError::Gpu(
                "no Vulkan 1.3+ device satisfying mandatory pedefeitor-vulkan features".into(),
            )
        })?;

        // Dual Queue Setup: primary GRAPHICS | COMPUTE + dedicated TRANSFER (fallback to primary)
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let gfx_family_index = queue_families
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_count > 0
                    && q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|(i, _)| i as u32)
            .ok_or_else(|| PdfError::Gpu("no GRAPHICS|COMPUTE queue family".into()))?;
        caps.supports_timestamps = queue_families[gfx_family_index as usize].timestamp_valid_bits
            > 0
            && caps.timestamp_period_ns > 0.0;

        // Prefer a dedicated TRANSFER-only queue family; else a 2nd queue in gfx_family; else share queue 0.
        let dedicated_xfer = queue_families
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_count > 0
                    && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .map(|(i, _)| i as u32);

        let (transfer_family_index, transfer_queue_index, queue_cis_data) =
            if let Some(xf) = dedicated_xfer {
                caps.dedicated_transfer_queue = true;
                (xf, 0u32, vec![(gfx_family_index, 1u32), (xf, 1u32)])
            } else if queue_families[gfx_family_index as usize].queue_count >= 2 {
                caps.dedicated_transfer_queue = true;
                (gfx_family_index, 1u32, vec![(gfx_family_index, 2u32)])
            } else {
                caps.dedicated_transfer_queue = false;
                (gfx_family_index, 0u32, vec![(gfx_family_index, 1u32)])
            };

        let priorities_2 = [1.0f32, 0.5f32];
        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = queue_cis_data
            .iter()
            .map(|&(fam, count)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(fam)
                    .queue_priorities(&priorities_2[..(count as usize)])
            })
            .collect();

        // Device extensions
        let mut dev_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if caps.supports_portability_subset {
            dev_exts.push(ash::khr::portability_subset::NAME.as_ptr());
        }
        if config.required_surface_display.is_some() {
            dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if caps.supports_roaa {
            dev_exts.push(ash::khr::dynamic_rendering_local_read::NAME.as_ptr());
            dev_exts.push(ash::ext::rasterization_order_attachment_access::NAME.as_ptr());
        }
        if caps.supports_fsi {
            dev_exts.push(ash::ext::fragment_shader_interlock::NAME.as_ptr());
        }
        #[cfg(target_os = "linux")]
        {
            if caps.supports_external_memory_fd {
                dev_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            }
            if caps.supports_external_dma_buf {
                dev_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
            }
            if caps.supports_external_semaphore_fd {
                dev_exts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
            }
        }

        let use_shader_f16 = caps.supports_shader_f16 && !config.force_f32_shaders;

        let core10 = vk::PhysicalDeviceFeatures::default()
            .fragment_stores_and_atomics(true)
            .independent_blend(true)
            .shader_int64(true)
            .shader_int16(use_shader_f16);
        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(use_shader_f16);
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .timeline_semaphore(true)
            .shader_float16(use_shader_f16)
            .descriptor_indexing(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .runtime_descriptor_array(true);
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true);

        let mut feat_local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
            .dynamic_rendering_local_read(true);
        let mut feat_roaa =
            vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT::default()
                .rasterization_order_color_attachment_access(true);
        let mut feat_fsi = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default()
            .fragment_shader_pixel_interlock(true);

        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .features(core10)
            .push_next(&mut feat11)
            .push_next(&mut feat12)
            .push_next(&mut feat13);
        if caps.supports_roaa {
            features2 = features2
                .push_next(&mut feat_local_read)
                .push_next(&mut feat_roaa);
        }
        if caps.supports_fsi {
            features2 = features2.push_next(&mut feat_fsi);
        }

        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut features2);

        let device = unsafe { instance.create_device(physical_device, &dev_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("vkCreateDevice failed: {e}")))?;

        let gfx_q = unsafe { device.get_device_queue(gfx_family_index, 0) };
        let xfer_q =
            unsafe { device.get_device_queue(transfer_family_index, transfer_queue_index) };

        // Monotonic Timeline Semaphore (initial value = 0)
        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        let timeline_semaphore = unsafe { device.create_semaphore(&sem_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create timeline semaphore failed: {e}")))?;

        // Pipeline cache persistence (`$XDG_CACHE_HOME/pedefeitor/vk_pso.bin`)
        let pipeline_cache_path = if config.persist_pipeline_cache {
            resolve_pipeline_cache_path()
        } else {
            None
        };
        let initial_cache_bytes = pipeline_cache_path
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .unwrap_or_default();
        let cache_ci = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache_bytes);
        let pipeline_cache = unsafe { device.create_pipeline_cache(&cache_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create_pipeline_cache failed: {e}")))?;

        let default_blend_path = if caps.supports_roaa {
            BlendPath::TileLocalReadRoaa
        } else if caps.supports_fsi && !caps.supports_portability_subset {
            BlendPath::FragmentShaderInterlock
        } else {
            BlendPath::HybridComputeFallback
        };

        #[cfg(target_os = "linux")]
        let ext_memory_fd = caps
            .supports_external_memory_fd
            .then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        #[cfg(target_os = "linux")]
        let ext_semaphore_fd = caps
            .supports_external_semaphore_fd
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));

        Ok(Arc::new(Self {
            entry,
            instance,
            debug_utils,
            validation_state,
            validation_enabled,
            physical_device,
            device_name,
            caps,
            default_blend_path,
            use_shader_f16,
            device,
            gfx_family_index,
            transfer_family_index,
            graphics_compute_queue: Mutex::new(gfx_q),
            transfer_queue: Mutex::new(xfer_q),
            timeline_semaphore,
            timeline_value: AtomicU64::new(0),
            pipeline_cache,
            pipeline_cache_path,
            #[cfg(target_os = "linux")]
            ext_memory_fd,
            #[cfg(target_os = "linux")]
            ext_semaphore_fd,
        }))
    }

    fn probe_physical_device(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
    ) -> Option<(i32, String, DeviceCapabilities)> {
        let mut props11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut props12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut props11)
            .push_next(&mut props12);
        unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
        let props = props2.properties;
        if props.api_version < vk::API_VERSION_1_3 {
            return None;
        }
        if props.limits.max_push_constants_size < 64 {
            return None;
        }

        let dev_exts = unsafe { instance.enumerate_device_extension_properties(pdev) }.ok()?;
        let has_ext = |target: &CStr| -> bool {
            dev_exts.iter().any(|e| {
                let n = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                n == target
            })
        };

        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feat_lr = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
        let mut feat_roaa =
            vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT::default();
        let mut feat_fsi = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();

        let has_lr_ext = has_ext(ash::khr::dynamic_rendering_local_read::NAME);
        let has_roaa_ext = has_ext(ash::ext::rasterization_order_attachment_access::NAME);
        let has_fsi_ext = has_ext(ash::ext::fragment_shader_interlock::NAME);

        let mut feat2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut feat11)
            .push_next(&mut feat12)
            .push_next(&mut feat13);
        if has_lr_ext {
            feat2 = feat2.push_next(&mut feat_lr);
        }
        if has_roaa_ext {
            feat2 = feat2.push_next(&mut feat_roaa);
        }
        if has_fsi_ext {
            feat2 = feat2.push_next(&mut feat_fsi);
        }
        unsafe { instance.get_physical_device_features2(pdev, &mut feat2) };
        let core_features = feat2.features;

        // Mandatory Vulkan 1.3 baseline check
        let mandatory_ok = core_features.fragment_stores_and_atomics == vk::TRUE
            && core_features.independent_blend == vk::TRUE
            && core_features.shader_int64 == vk::TRUE
            && feat13.dynamic_rendering == vk::TRUE
            && feat13.synchronization2 == vk::TRUE
            && feat13.shader_demote_to_helper_invocation == vk::TRUE
            && feat12.timeline_semaphore == vk::TRUE
            && feat12.buffer_device_address == vk::TRUE
            && feat12.scalar_block_layout == vk::TRUE
            && feat12.descriptor_indexing == vk::TRUE
            && feat12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && feat12.shader_storage_image_array_non_uniform_indexing == vk::TRUE
            && feat12.descriptor_binding_partially_bound == vk::TRUE
            && feat12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
            && feat12.descriptor_binding_storage_image_update_after_bind == vk::TRUE
            && feat12.runtime_descriptor_array == vk::TRUE;
        if !mandatory_ok {
            return None;
        }

        let supports_shader_f16 = feat12.shader_float16 == vk::TRUE
            && feat11.storage_buffer16_bit_access == vk::TRUE
            && core_features.shader_int16 == vk::TRUE;
        let supports_roaa = has_lr_ext
            && has_roaa_ext
            && feat_lr.dynamic_rendering_local_read == vk::TRUE
            && feat_roaa.rasterization_order_color_attachment_access == vk::TRUE;
        let supports_fsi = has_fsi_ext && feat_fsi.fragment_shader_pixel_interlock == vk::TRUE;

        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 10_000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 5_000,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2_000,
            vk::PhysicalDeviceType::CPU => 500,
            _ => 100,
        };
        if supports_roaa {
            score += 400;
        }
        if supports_fsi {
            score += 200;
        }
        if supports_shader_f16 {
            score += 100;
        }

        let max_sampled = props12
            .max_per_stage_descriptor_update_after_bind_sampled_images
            .min(props12.max_descriptor_set_update_after_bind_sampled_images);
        let max_storage = props12
            .max_per_stage_descriptor_update_after_bind_storage_images
            .min(props12.max_descriptor_set_update_after_bind_storage_images);

        let caps = DeviceCapabilities {
            api_version: props.api_version,
            device_type: props.device_type,
            supports_shader_f16,
            supports_roaa,
            supports_fsi,
            supports_external_memory_fd: has_ext(ash::khr::external_memory_fd::NAME),
            supports_external_dma_buf: has_ext(ash::ext::external_memory_dma_buf::NAME),
            supports_external_semaphore_fd: has_ext(ash::khr::external_semaphore_fd::NAME),
            supports_portability_subset: has_ext(ash::khr::portability_subset::NAME),
            max_sampled_images: max_sampled,
            max_storage_images: max_storage,
            max_per_set_descriptors: props11.max_per_set_descriptors,
            max_push_constants_size: props.limits.max_push_constants_size,
            max_image_dimension_2d: props.limits.max_image_dimension2_d,
            dedicated_transfer_queue: false,
            timestamp_period_ns: props.limits.timestamp_period,
            supports_timestamps: false,
        };

        Some((score, name, caps))
    }

    /// Resolve a [`BlendPolicy`] into an active [`BlendPath`], validating hardware support.
    pub fn resolve_blend_path(&self, policy: BlendPolicy) -> Result<BlendPath> {
        match policy {
            BlendPolicy::Auto => Ok(self.default_blend_path),
            BlendPolicy::ForceRoaa => {
                if self.caps.supports_roaa {
                    Ok(BlendPath::TileLocalReadRoaa)
                } else {
                    Err(PdfError::Gpu(
                        "BlendPolicy::ForceRoaa requested but device lacks dynamic_rendering_local_read + rasterization_order_attachment_access".into(),
                    ))
                }
            }
            BlendPolicy::ForceFsi => {
                if self.caps.supports_fsi {
                    Ok(BlendPath::FragmentShaderInterlock)
                } else {
                    Err(PdfError::Gpu(
                        "BlendPolicy::ForceFsi requested but device lacks VK_EXT_fragment_shader_interlock".into(),
                    ))
                }
            }
            BlendPolicy::ForceRopCompute => Ok(BlendPath::HybridComputeFallback),
        }
    }

    /// Reserve the next monotonically advancing timeline semaphore value.
    #[inline]
    pub fn next_timeline_value(&self) -> u64 {
        self.timeline_value.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Wait on the monotonic timeline semaphore until `value` has been signaled by the GPU.
    pub fn wait_timeline(&self, value: u64) -> Result<()> {
        if value == 0 {
            return Ok(());
        }
        let sems = [self.timeline_semaphore];
        let vals = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.wait_semaphores(&wait_info, u64::MAX) }
            .map_err(|e| PdfError::Gpu(format!("vkWaitSemaphores({value}) failed: {e}")))
    }

    /// Create a `VkSurfaceKHR` from raw window/display handles via `ash-window`.
    ///
    /// # Safety
    /// The display and window handles must remain valid for the lifetime of the returned surface.
    pub unsafe fn create_surface(
        &self,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<vk::SurfaceKHR> {
        unsafe { ash_window::create_surface(&self.entry, &self.instance, display, window, None) }
            .map_err(|e| PdfError::Gpu(format!("ash_window::create_surface failed: {e}")))
    }

    /// Persist `VkPipelineCache` bytes to disk (`$XDG_CACHE_HOME/pedefeitor/vk_pso.bin`).
    pub fn save_pipeline_cache(&self) {
        let Some(ref path) = self.pipeline_cache_path else {
            return;
        };
        if let Ok(data) = unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) }
            && !data.is_empty()
        {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, &data);
        }
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.save_pipeline_cache();
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_semaphore(self.timeline_semaphore, None);
            self.device.destroy_device(None);
            if let Some((ref loader, messenger)) = self.debug_utils {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn resolve_pipeline_cache_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("pedefeitor").join("vk_pso.bin"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Some(
            PathBuf::from(home)
                .join(".cache")
                .join("pedefeitor")
                .join("vk_pso.bin"),
        );
    }
    None
}
