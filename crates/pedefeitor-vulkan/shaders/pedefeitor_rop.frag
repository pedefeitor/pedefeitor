#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

layout(location = 0) flat in uint v_instance_idx;
layout(location = 0) out vec4 out_color;

void main() {
    uint clip_tex_idx = pc.render_flags & 0x3FFFu;
    vec2 frag_xy = gl_FragCoord.xy + pc.tile_origin_px;
    float clip_cov = sample_rop_clip_mask(frag_xy, clip_tex_idx);
    if (clip_cov <= 0.0) {
        discard;
    }

    PrimitiveInstance inst = InstanceBuf(pc.instances_bda).items[v_instance_idx];
    vec4 zp = scene_zoom_pan();
    ElemEval ev = eval_primitive_split(inst, frag_xy, zp);
    float alpha = ev.f * clip_cov * ev.q;
    if (alpha <= 0.0) {
        discard;
    }
    out_color = vec4(ev.cs * alpha, alpha);
}
