#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

// 2-MRT Coalesced Normal Group Fragment Shader (`RGBA16F` x 2):
// - RT0 (`out_col`, SrcOver): updates premultiplied group color `(alpha*C, alpha)`
// - RT1 (`out_fg`, Add(One, OneMinusSrcColor)): exact `f_g' = f_eff + (1 - f_eff) * f_g`
//   and `alpha_g' = alpha + (1 - alpha) * alpha_g` in ONE coalesced hardware-blended draw!

layout(location = 0) flat in uint v_instance_idx;
layout(location = 0) out vec4 out_col;
layout(location = 1) out vec4 out_fg;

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
    float alpha = f_eff * ev.q;
    if (alpha <= 0.0) {
        discard;
    }
    out_col = vec4(ev.cs * alpha, alpha);
    out_fg  = vec4(f_eff, alpha, 0.0, 1.0);
}
