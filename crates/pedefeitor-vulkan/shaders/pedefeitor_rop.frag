#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

// Specialization constant for low-VGPR Tier 1 ROP runs (mirrors Metal's `FC_ROP_MODE`):
//   1 = SDF-only (`SdfRect` / `SdfLineCapsule`)
//   2 = Slug-only (`SlugShape`)
//   3 = General (all primitives)
layout(constant_id = 0) const uint ROP_MODE = 3u;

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

    if (ROP_MODE == 1u) {
        uint kind = inst.kind_blend_meta & 0xFFu;
        uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
        vec3 aux = unpack_inst_aux_f32(inst);
        uint smask_p1 = unpack_inst_smask_p1(inst);
        vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        float cov = (kind == PRIM_SDF_RECT)
            ? eval_sdf_rect(page_px, zp.xy, tr, aux.x, (flags & FLAG_STROKED_OR_MASK) != 0u)
            : eval_sdf_line_capsule(page_px, zp.xy, tr, inst.payload_a);
        if (cov <= 0.0) {
            discard;
        }
        float sm = sample_soft_mask_from_meta(pc.paints_bda, page_px, smask_p1);
        vec4 st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        float alpha = cov * clip_cov * st.a * sm;
        if (alpha <= 0.0) {
            discard;
        }
        out_color = vec4(st.rgb * alpha, alpha);
        return;
    }

    if (ROP_MODE == 2u) {
        uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;
        vec3 aux = unpack_inst_aux_f32(inst);
        float shape_scale = (aux.z > 0.0) ? clamp(aux.z, 0.0, 1.0) : 1.0;
        uint smask_p1 = unpack_inst_smask_p1(inst);
        vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
        TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
        SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
        float cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
        if (cov <= 0.0) {
            discard;
        }
        float sm = sample_soft_mask_from_meta(pc.paints_bda, page_px, smask_p1);
        vec4 st = premul_to_straight(eval_shape_paint(page_px, tr, inst, flags));
        float alpha = (cov * shape_scale) * clip_cov * st.a * sm;
        if (alpha <= 0.0) {
            discard;
        }
        out_color = vec4(st.rgb * alpha, alpha);
        return;
    }

    ElemEval ev = eval_primitive_split(inst, frag_xy, zp);
    float alpha = ev.f * clip_cov * ev.q;
    if (alpha <= 0.0) {
        discard;
    }
    out_color = vec4(ev.cs * alpha, alpha);
}
