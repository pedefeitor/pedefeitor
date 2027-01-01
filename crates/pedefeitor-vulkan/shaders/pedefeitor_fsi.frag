#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_ARB_fragment_shader_interlock : require
#include "abi.glsl"

layout(pixel_interlock_ordered) in;

layout(location = 0) flat in uint v_instance_idx;

void main() {
    PrimitiveInstance inst = InstanceBuf(pc.instances_bda).items[v_instance_idx];
    uint kind = inst.kind_blend_meta & 0xFFu;
    uint blend_mode = (inst.kind_blend_meta >> 8u) & 0xFFu;
    uint inst_slot = (inst.kind_blend_meta >> 16u) & 0xFFu;
    uint flags = (inst.kind_blend_meta >> 24u) & 0xFFu;

    uint clip_tex_idx = pc.render_flags & 0x3FFFu;
    uint ring_slot = (pc.render_flags >> 14u) & 0x3u;
    uint active_slot = (pc.render_flags >> 16u) & 0x3u;

    uint pls_base = ring_slot * 3u;
    uint rw_root = ring_slot * 2u;
    ivec2 coord = ivec2(gl_FragCoord.xy);
    vec2 frag_xy = gl_FragCoord.xy + pc.tile_origin_px;
    vec4 zp = scene_zoom_pan();

    // Step 1: Evaluate all Slug / DirectPathF32 / SDF / Image / Tiling / Shading BEFORE interlock!
    bool is_state_op = (kind == PRIM_CLIP_PUSH || kind == PRIM_CLIP_POP ||
                        kind == PRIM_GROUP_PUSH || kind == PRIM_GROUP_POP);
    bool has_src = false;
    vec4 pre_src = vec4(0.0);
    float clip_eval_cov = 0.0;
    float rop_clip = sample_rop_clip_mask(frag_xy, clip_tex_idx);

    if (!is_state_op) {
        if (rop_clip > 0.0) {
            ElemEval ev = eval_primitive_split(inst, frag_xy, zp);
            float alpha = ev.f * rop_clip * ev.q;
            if (alpha > 0.0) {
                pre_src = vec4(ev.cs * alpha, alpha);
                has_src = true;
            }
        }
    } else if (kind == PRIM_CLIP_PUSH) {
        uvec4 qb = unpack_inst_bbox_u16(inst);
        vec2 bscale = scene_bbox_inv_scale();
        vec2 p0 = vec2(float(qb.x) * bscale.x, float(qb.y) * bscale.y) * zp.xy + zp.zw;
        vec2 p1 = vec2(float(qb.z) * bscale.x, float(qb.w) * bscale.y) * zp.xy + zp.zw;
        if (frag_xy.x >= p0.x && frag_xy.x <= p1.x && frag_xy.y >= p0.y && frag_xy.y <= p1.y) {
            vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
            if ((flags & FLAG_CLIP_F32) != 0u) {
                clip_eval_cov = eval_f32_path_adaptive(page_px, zp.xy, inst.payload_a, (flags & FLAG_EVEN_ODD) != 0u);
            } else {
                TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
                SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
                clip_eval_cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
            }
        }
    }

    // Step 2: Critical section — pixel-ordered programmable blending in registers!
    beginInvocationInterlockARB();

    if (kind == PRIM_CLIP_PUSH) {
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        bool is_intersect = (flags & FLAG_CLIP_INTERSECT) != 0u;
        vec4 next_masks = is_intersect
            ? vec4(clamp(masks.r * clip_eval_cov, 0.0, 1.0), masks.g, masks.b, masks.a)
            : vec4(clamp(masks.r * clip_eval_cov, 0.0, 1.0), masks.r, masks.b, masks.a);
        imageStore(u_pls_layers[pls_base + 2u], coord, next_masks);
    } else if (kind == PRIM_CLIP_POP) {
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        imageStore(u_pls_layers[pls_base + 2u], coord, vec4(masks.g, 1.0, masks.b, masks.a));
    } else if (kind == PRIM_GROUP_PUSH) {
        uint slot = clamp(inst_slot, 1u, 2u);
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        vec4 next_masks = (slot == 1u)
            ? vec4(1.0, masks.g, masks.r, masks.a)
            : vec4(1.0, masks.g, masks.b, masks.r);
        imageStore(u_pls_layers[pls_base + 2u], coord, next_masks);
        imageStore(u_pls_layers[pls_base + (slot - 1u)], coord, vec4(0.0));
    } else if (kind == PRIM_GROUP_POP) {
        uint slot = clamp(inst_slot, 1u, 2u);
        uint parent_slot = inst.payload_a;
        vec3 aux = unpack_inst_aux_f32(inst);
        float opacity = clamp(aux.y, 0.0, 1.0);
        uint smask_p1 = unpack_inst_smask_p1(inst);
        vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
        float sm = sample_soft_mask_from_meta(pc.paints_bda, page_px, smask_p1);
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        float outer_clip = (slot == 1u) ? masks.b : masks.a;
        imageStore(u_pls_layers[pls_base + 2u], coord, vec4(outer_clip, masks.g, masks.b, masks.a));
        float pop_clip = (parent_slot == 0u) ? (rop_clip * outer_clip) : outer_clip;
        vec4 grp = imageLoad(u_pls_layers[pls_base + (slot - 1u)], coord) * (opacity * sm * pop_clip);
        vec4 dst = (parent_slot == 0u)
            ? imageLoad(u_rw_targets[rw_root], coord)
            : imageLoad(u_pls_layers[pls_base + (parent_slot - 1u)], coord);
        vec4 res = pdf_composite_premul(dst, grp, blend_mode);
        if (parent_slot == 0u) {
            imageStore(u_rw_targets[rw_root], coord, res);
        } else {
            imageStore(u_pls_layers[pls_base + (parent_slot - 1u)], coord, res);
        }
        imageStore(u_pls_layers[pls_base + (slot - 1u)], coord, vec4(0.0));
    } else if (has_src) {
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        uint eff_slot = (inst_slot > 0u && inst_slot <= 2u) ? inst_slot : active_slot;
        vec4 src = pre_src * masks.r;
        if (eff_slot > 0u && rop_clip > 0.0) {
            src /= rop_clip;
        }
        if (src.a > 0.0 || src.r > 0.0 || src.g > 0.0 || src.b > 0.0) {
            vec4 dst = (eff_slot == 0u)
                ? imageLoad(u_rw_targets[rw_root], coord)
                : imageLoad(u_pls_layers[pls_base + (eff_slot - 1u)], coord);
            vec4 res = pdf_composite_premul(dst, src, blend_mode);
            if (eff_slot == 0u) {
                imageStore(u_rw_targets[rw_root], coord, res);
            } else {
                imageStore(u_pls_layers[pls_base + (eff_slot - 1u)], coord, res);
            }
        }
    }

    endInvocationInterlockARB();
}
