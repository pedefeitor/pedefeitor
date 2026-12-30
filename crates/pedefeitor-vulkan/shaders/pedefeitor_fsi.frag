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
    uint rw_root = ring_slot * 8u;
    ivec2 coord = ivec2(gl_FragCoord.xy);
    vec2 frag_xy = gl_FragCoord.xy + pc.tile_origin_px;
    vec4 zp = scene_zoom_pan();

    // Step 1: Evaluate all Slug / SDF / Image / Shading coverage BEFORE pixel interlock!
    bool is_state_op = (kind == PRIM_CLIP_PUSH || kind == PRIM_CLIP_POP ||
                        kind == PRIM_GROUP_PUSH || kind == PRIM_GROUP_POP);
    vec4 pre_src = vec4(0.0);
    float clip_eval_cov = 0.0;

    if (!is_state_op) {
        float rop_clip = sample_rop_clip_mask(frag_xy, clip_tex_idx);
        if (rop_clip <= 0.0) {
            discard;
        }
        pre_src = eval_primitive_src(inst, frag_xy, zp) * rop_clip;
        // Early-exit with ZERO pixel lock contention whenever coverage <= 0!
        if (pre_src.a <= 0.0 && pre_src.r <= 0.0 && pre_src.g <= 0.0 && pre_src.b <= 0.0) {
            discard;
        }
    } else if (kind == PRIM_CLIP_PUSH) {
        uvec4 qb = unpack_inst_bbox_u16(inst);
        vec2 bscale = scene_bbox_inv_scale();
        vec2 p0 = vec2(float(qb.x) * bscale.x, float(qb.y) * bscale.y) * zp.xy + zp.zw;
        vec2 p1 = vec2(float(qb.z) * bscale.x, float(qb.w) * bscale.y) * zp.xy + zp.zw;
        if (frag_xy.x >= p0.x && frag_xy.x <= p1.x && frag_xy.y >= p0.y && frag_xy.y <= p1.y) {
            vec2 page_px = (frag_xy - zp.zw) / max(zp.xy, vec2(1e-4));
            TransformEntry tr = TransformBuf(pc.transforms_bda).xforms[inst.inv_ctm_idx];
            SlugBandHeader hdr = HeaderBuf(scene_headers_bda()).headers[inst.payload_a];
            clip_eval_cov = eval_slug_adaptive(page_px, zp.xy, tr, hdr, (flags & FLAG_EVEN_ODD) != 0u);
        }
    }

    // Step 2: Critical section — pixel-ordered programmable blending in registers!
    beginInvocationInterlockARB();

    if (kind == PRIM_CLIP_PUSH) {
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        vec4 next_masks = vec4(clamp(masks.r * clip_eval_cov, 0.0, 1.0), masks.r, masks.b, masks.a);
        imageStore(u_pls_layers[pls_base + 2u], coord, next_masks);
    } else if (kind == PRIM_CLIP_POP) {
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        imageStore(u_pls_layers[pls_base + 2u], coord, vec4(masks.g, 1.0, masks.b, masks.a));
    } else if (kind == PRIM_GROUP_PUSH) {
        uint slot = clamp(inst_slot, 1u, 2u);
        bool isolated = (flags & FLAG_ISOLATED_GROUP) != 0u;
        vec4 init_val = vec4(0.0);
        if (!isolated) {
            uint parent_slot = inst.payload_a;
            init_val = (parent_slot == 0u)
                ? imageLoad(u_rw_targets[rw_root], coord)
                : imageLoad(u_pls_layers[pls_base + (parent_slot - 1u)], coord);
        }
        imageStore(u_pls_layers[pls_base + (slot - 1u)], coord, init_val);
    } else if (kind == PRIM_GROUP_POP) {
        uint slot = clamp(inst_slot, 1u, 2u);
        uint parent_slot = inst.payload_a;
        vec4 aux = unpack_inst_aux(inst);
        float opacity = clamp(aux.y, 0.0, 1.0);
        vec4 grp = imageLoad(u_pls_layers[pls_base + (slot - 1u)], coord) * opacity;
        if ((flags & FLAG_HAS_SMASK) != 0u) {
            vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
            grp *= masks.b;
        }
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
    } else {
        vec4 masks = imageLoad(u_pls_layers[pls_base + 2u], coord);
        vec4 src = pre_src * masks.r;
        if (src.a > 0.0 || src.r > 0.0 || src.g > 0.0 || src.b > 0.0) {
            uint eff_slot = (inst_slot > 0u && inst_slot <= 2u) ? inst_slot : active_slot;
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
