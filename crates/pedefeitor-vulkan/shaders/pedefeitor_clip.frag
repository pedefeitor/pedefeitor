#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

layout(location = 0) flat in uint v_instance_idx;
layout(location = 0) out vec4 out_clip;

void main() {
    uint parent_clip_idx = pc.render_flags & 0x3FFFu;
    vec2 frag_xy = gl_FragCoord.xy + pc.tile_origin_px;
    float parent_clip = sample_rop_clip_mask(frag_xy, parent_clip_idx);
    if (parent_clip <= 0.0) {
        out_clip = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    PrimitiveInstance inst = InstanceBuf(pc.instances_bda).items[v_instance_idx];
    uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
    vec4 zp = scene_zoom_pan();
    vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
    float cov = 0.0;
    if ((flags & FLAG_CLIP_F32) != 0u) {
        cov = eval_f32_path_adaptive(page_px, zp.xy, inst.payload_a, (flags & FLAG_EVEN_ODD) != 0u);
    } else {
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
        cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
    }
    out_clip = vec4(clamp(parent_clip * cov, 0.0, 1.0), 0.0, 0.0, 1.0);
}
