#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

// 2-MRT Split Element Fragment Shader (`RGBA16F` x 2, REPLACE) for non-ROP blends and knockout groups:
// - RT0 (`out_col`): `(cs * q, q)` straight color premultiplied by element opacity (WITHOUT shape!)
// - RT1 (`out_shape`): `(f_eff, 0, 0, 1)` exact geometric shape * clip coverage

layout(location = 0) flat in uint v_instance_idx;
layout(location = 0) out vec4 out_col;
layout(location = 1) out vec4 out_shape;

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
    float f_eff = ev.f * clip_cov;
    if (f_eff <= 0.0) {
        discard;
    }
    out_col   = vec4(ev.cs * ev.q, ev.q);
    out_shape = vec4(f_eff, 0.0, 0.0, 1.0);
}
