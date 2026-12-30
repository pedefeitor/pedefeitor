#version 460
#extension GL_GOOGLE_include_directive : require
#include "abi.glsl"

layout(location = 0) flat out uint v_instance_idx;

void main() {
    uint iid = uint(gl_InstanceIndex) + pc.base_instance;
    v_instance_idx = iid;

    PrimitiveInstance inst = InstanceBuf(pc.instances_bda).items[iid];
    uint kind = inst.kind_blend_meta & 0xFFu;
    bool full_vp = ((pc.render_flags & (1u << 22u)) != 0u)
                && (kind == PRIM_CLIP_PUSH || kind == PRIM_CLIP_POP);

    if (full_vp) {
        float x = ((gl_VertexIndex & 1) != 0) ? 1.0 : -1.0;
        float y = ((gl_VertexIndex & 2) != 0) ? 1.0 : -1.0;
        gl_Position = vec4(x, y, 0.0, 1.0);
        return;
    }

    uvec4 qb = unpack_inst_bbox_u16(inst);
    vec2 bscale = scene_bbox_inv_scale();
    vec4 zp = scene_zoom_pan();

    vec2 p0 = vec2(float(qb.x) * bscale.x, float(qb.y) * bscale.y) * zp.xy + zp.zw;
    vec2 p1 = vec2(float(qb.z) * bscale.x, float(qb.w) * bscale.y) * zp.xy + zp.zw;

    float cx = ((gl_VertexIndex & 1) != 0) ? p1.x : p0.x;
    float cy = ((gl_VertexIndex & 2) != 0) ? p1.y : p0.y;

    // Vulkan NDC: (-1, -1) = top-left, (+1, +1) = bottom-right.
    float ndc_x = (cx - pc.tile_origin_px.x) * pc.inv_viewport_px.x - 1.0;
    float ndc_y = (cy - pc.tile_origin_px.y) * pc.inv_viewport_px.y - 1.0;
    gl_Position = vec4(ndc_x, ndc_y, 0.0, 1.0);
}
