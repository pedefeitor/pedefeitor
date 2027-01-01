//! Pre-compiled SPIR-V 1.6 bytecode words (`&[u32]`) for both native `shader_float16` (`f16`)
//! and Vulkan 1.3 `f32`-unpack fallback shaders.

/// Alignment wrapper guaranteeing `include_bytes!` blobs are 4-byte aligned for `vkCreateShaderModule`.
#[repr(C, align(4))]
struct AlignedBytes<const N: usize>([u8; N]);

macro_rules! include_spv_words {
    ($name:ident, $rel:expr) => {
        pub fn $name() -> &'static [u32] {
            static RAW: AlignedBytes<
                { include_bytes!(concat!(env!("OUT_DIR"), "/", $rel)).len() },
            > = AlignedBytes(*include_bytes!(concat!(env!("OUT_DIR"), "/", $rel)));
            const _: () = assert!(
                include_bytes!(concat!(env!("OUT_DIR"), "/", $rel)).len() % 4 == 0,
                "SPIR-V binary must be a multiple of 4 bytes"
            );
            bytemuck::cast_slice(&RAW.0)
        }
    };
}

include_spv_words!(vert_f16, "pedefeitor_vert_f16.spv");
include_spv_words!(vert_f32, "pedefeitor_vert_f32.spv");
include_spv_words!(rop_frag_f16, "pedefeitor_rop_frag_f16.spv");
include_spv_words!(rop_frag_f32, "pedefeitor_rop_frag_f32.spv");
include_spv_words!(clip_frag_f16, "pedefeitor_clip_frag_f16.spv");
include_spv_words!(clip_frag_f32, "pedefeitor_clip_frag_f32.spv");
include_spv_words!(group_mrt_frag_f16, "pedefeitor_group_mrt_frag_f16.spv");
include_spv_words!(group_mrt_frag_f32, "pedefeitor_group_mrt_frag_f32.spv");
include_spv_words!(elem_split_frag_f16, "pedefeitor_elem_split_frag_f16.spv");
include_spv_words!(elem_split_frag_f32, "pedefeitor_elem_split_frag_f32.spv");
include_spv_words!(fsi_frag_f16, "pedefeitor_fsi_frag_f16.spv");
include_spv_words!(fsi_frag_f32, "pedefeitor_fsi_frag_f32.spv");
include_spv_words!(roaa_frag_f16, "pedefeitor_roaa_frag_f16.spv");
include_spv_words!(roaa_frag_f32, "pedefeitor_roaa_frag_f32.spv");
include_spv_words!(resolve_comp_f16, "pedefeitor_resolve_comp_f16.spv");
include_spv_words!(resolve_comp_f32, "pedefeitor_resolve_comp_f32.spv");

/// Bundle of SPIR-V 1.6 word slices selected for the negotiated `shader_float16` tier.
#[derive(Copy, Clone)]
pub struct ShaderBundle {
    pub vert: &'static [u32],
    pub rop_frag: &'static [u32],
    pub clip_frag: &'static [u32],
    pub group_mrt_frag: &'static [u32],
    pub elem_split_frag: &'static [u32],
    pub fsi_frag: &'static [u32],
    pub roaa_frag: &'static [u32],
    pub resolve_comp: &'static [u32],
}

impl ShaderBundle {
    #[inline]
    pub fn select(use_shader_f16: bool) -> Self {
        if use_shader_f16 {
            Self {
                vert: vert_f16(),
                rop_frag: rop_frag_f16(),
                clip_frag: clip_frag_f16(),
                group_mrt_frag: group_mrt_frag_f16(),
                elem_split_frag: elem_split_frag_f16(),
                fsi_frag: fsi_frag_f16(),
                roaa_frag: roaa_frag_f16(),
                resolve_comp: resolve_comp_f16(),
            }
        } else {
            Self {
                vert: vert_f32(),
                rop_frag: rop_frag_f32(),
                clip_frag: clip_frag_f32(),
                group_mrt_frag: group_mrt_frag_f32(),
                elem_split_frag: elem_split_frag_f32(),
                fsi_frag: fsi_frag_f32(),
                roaa_frag: roaa_frag_f32(),
                resolve_comp: resolve_comp_f32(),
            }
        }
    }
}
