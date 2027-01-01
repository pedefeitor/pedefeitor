#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

// On-chip tile attachments bound once per headless ring slot via `set = 1`
// (`VK_KHR_dynamic_rendering_local_read` + `VK_EXT_rasterization_order_attachment_access`).
layout(input_attachment_index = 0, set = 1, binding = 0) uniform subpassInput u_roaa_root;
layout(input_attachment_index = 1, set = 1, binding = 1) uniform subpassInput u_roaa_grp1;
layout(input_attachment_index = 2, set = 1, binding = 2) uniform subpassInput u_roaa_grp2;
layout(input_attachment_index = 3, set = 1, binding = 3) uniform subpassInput u_roaa_masks;

layout(location = 0) flat in uint v_instance_idx;

layout(location = 0) out vec4 out_root;
layout(location = 1) out vec4 out_grp1;
layout(location = 2) out vec4 out_grp2;
layout(location = 3) out vec4 out_masks;

void main() {
    PrimitiveInstance inst = InstanceBuf(pc.instances_bda).items[v_instance_idx];
    uint kind = inst.kind_blend_meta & 0xFFu;
    uint blend_mode = (inst.kind_blend_meta >> 8u) & 0xFFu;
    uint inst_slot = (inst.kind_blend_meta >> 16u) & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;

    uint clip_tex_idx = pc.render_flags & 0x3FFFu;
    uint active_slot = (pc.render_flags >> 16u) & 0x3u;
    vec2 frag_xy = gl_FragCoord.xy + pc.tile_origin_px;
    vec4 zp = scene_zoom_pan();

    bool is_state_op = (kind == PRIM_CLIP_PUSH || kind == PRIM_CLIP_POP ||
                        kind == PRIM_GROUP_PUSH || kind == PRIM_GROUP_POP);
    float rop_clip = sample_rop_clip_mask(frag_xy, clip_tex_idx);
    vec4 pre_src = vec4(0.0);
    if (!is_state_op) {
        if (rop_clip <= 0.0) {
            discard;
        }
        ElemEval ev = eval_primitive_split(inst, frag_xy, zp);
        float alpha = ev.f * rop_clip * ev.q;
        if (alpha <= 0.0) {
            discard;
        }
        pre_src = vec4(ev.cs * alpha, alpha);
    }

    vec4 root  = subpassLoad(u_roaa_root);
    vec4 grp1  = subpassLoad(u_roaa_grp1);
    vec4 grp2  = subpassLoad(u_roaa_grp2);
    vec4 masks = subpassLoad(u_roaa_masks);

    if (kind == PRIM_CLIP_PUSH) {
        float cov = 0.0;
        uvec4 qb = unpack_inst_bbox_u16(inst);
        vec2 bscale = scene_bbox_inv_scale();
        vec2 p0 = vec2(float(qb.x) * bscale.x, float(qb.y) * bscale.y) * zp.xy + zp.zw;
        vec2 p1 = vec2(float(qb.z) * bscale.x, float(qb.w) * bscale.y) * zp.xy + zp.zw;
        if (frag_xy.x >= p0.x && frag_xy.x <= p1.x && frag_xy.y >= p0.y && frag_xy.y <= p1.y) {
            vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
            if ((flags & FLAG_CLIP_F32) != 0u) {
                cov = eval_f32_path_adaptive(page_px, zp.xy, inst.payload_a, (flags & FLAG_EVEN_ODD) != 0u);
            } else {
                TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
                SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
                cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
            }
        }
        bool is_intersect = (flags & FLAG_CLIP_INTERSECT) != 0u;
        masks = is_intersect
            ? vec4(clamp(masks.r * cov, 0.0, 1.0), masks.g, masks.b, masks.a)
            : vec4(clamp(masks.r * cov, 0.0, 1.0), masks.r, masks.b, masks.a);
    } else if (kind == PRIM_CLIP_POP) {
        masks = vec4(masks.g, 1.0, masks.b, masks.a);
    } else if (kind == PRIM_GROUP_PUSH) {
        uint slot = clamp(inst_slot, 1u, 2u);
        if (slot == 1u) {
            grp1 = vec4(0.0);
            masks = vec4(1.0, masks.g, masks.r, masks.a);
        } else {
            grp2 = vec4(0.0);
            masks = vec4(1.0, masks.g, masks.b, masks.r);
        }
    } else if (kind == PRIM_GROUP_POP) {
        uint slot = clamp(inst_slot, 1u, 2u);
        uint parent_slot = inst.payload_a;
        vec3 aux = unpack_inst_aux_f32(inst);
        float opacity = clamp(aux.y, 0.0, 1.0);
        uint smask_p1 = unpack_inst_smask_p1(inst);
        vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
        float sm = sample_soft_mask_from_meta(pc.paints_bda, page_px, smask_p1);
        float outer_clip = (slot == 1u) ? masks.b : masks.a;
        masks = vec4(outer_clip, masks.g, masks.b, masks.a);
        float pop_clip = (parent_slot == 0u) ? (rop_clip * outer_clip) : outer_clip;
        vec4 grp = ((slot == 1u) ? grp1 : grp2) * (opacity * sm * pop_clip);
        if (parent_slot == 0u) {
            root = pdf_composite_premul(root, grp, blend_mode);
        } else {
            grp1 = pdf_composite_premul(grp1, grp, blend_mode);
        }
        if (slot == 1u) {
            grp1 = vec4(0.0);
        } else {
            grp2 = vec4(0.0);
        }
    } else {
        uint eff_slot = (inst_slot > 0u && inst_slot <= 2u) ? inst_slot : active_slot;
        vec4 src = pre_src * masks.r;
        if (eff_slot > 0u && rop_clip > 0.0) {
            src /= rop_clip;
        }
        if (src.a <= 0.0 && src.r <= 0.0 && src.g <= 0.0 && src.b <= 0.0) {
            discard;
        }
        if (eff_slot == 0u) {
            root = pdf_composite_premul(root, src, blend_mode);
        } else if (eff_slot == 1u) {
            grp1 = pdf_composite_premul(grp1, src, blend_mode);
        } else {
            grp2 = pdf_composite_premul(grp2, src, blend_mode);
        }
    }

    out_root  = root;
    out_grp1  = grp1;
    out_grp2  = grp2;
    out_masks = masks;
}
