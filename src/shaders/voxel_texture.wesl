import bevy_voxel_world::voxel_io::{VoxelVertex, VoxelVertexOutput, ao_shade};
import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
    mesh_functions,
    pbr_types,
    view_transformations::position_world_to_clip,
};

@if(MATERIAL_OIT_ENABLED)
import bevy_core_pipeline::oit::draw::oit_draw;

@if(VOXEL_LIGHT)
import bevy_voxel_world::light::{sample_face_light, apply_voxel_light};
@if(VOXEL_LIGHT && !PREPASS_PIPELINE)
import bevy_voxel_world::light::finish_voxel_light;

@if(PREPASS_PIPELINE)
import bevy_pbr::{
    prepass::io::{VertexOutput, FragmentOutput},
    deferred::functions::deferred_output,
};
@else
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var mat_array_texture: texture_2d_array<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var mat_array_texture_sampler: sampler;

// The colour of each material slot, the slots in order, row after row.
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var mat_colors: texture_2d<f32>;

// The colour of the material slot `slot`.
fn material_color(slot: u32) -> vec4<f32> {
    let width = textureDimensions(mat_colors).x;
    return textureLoad(mat_colors, vec2<u32>(slot % width, slot / width), 0);
}

// The layer of a face with no image, `UNTEXTURED_LAYER` in Rust.
const UNTEXTURED_LAYER: u32 = 0xffffffffu;

// The texel of the array texture at `uv` in `layer`, or white for a face
// with no image. The texture is sampled either way, at a layer it holds, so
// the sample stays in uniform control flow.
fn face_texture(uv: vec2<f32>, layer: u32) -> vec4<f32> {
    let last = textureNumLayers(mat_array_texture) - 1u;
    let texel = textureSample(mat_array_texture, mat_array_texture_sampler, uv, min(layer, last));
    return select(texel, vec4<f32>(1.0), layer == UNTEXTURED_LAYER);
}

@vertex
fn vertex(vertex: VoxelVertex) -> VoxelVertexOutput {
    var out: VoxelVertexOutput;
    var model =  mesh_functions::get_world_from_local(vertex.instance_index);

    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal, vertex.instance_index);

    out.world_position = mesh_functions::mesh_position_local_to_world(
        model, vec4<f32>(vertex.position, 1.0));

    out.position = position_world_to_clip(out.world_position.xyz);

@if(VERTEX_UVS)
    out.uv = vertex.uv;

@if(VERTEX_TANGENTS)
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(
        model,
        vertex.tangent,
        vertex.instance_index
    );

@if(VERTEX_COLORS)
    out.color = vertex.color;
@if(!VERTEX_COLORS) {
    out.color = ao_shade(vertex.material_slot_and_ao & 3u);
    out.material_slot = vertex.material_slot_and_ao >> 2u;
}

@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex.instance_index;

    out.tex_idx = vertex.tex_idx;

    out.local_position = vertex.position;
    out.local_normal = vertex.normal;
    @if(VOXEL_LIGHT)
    out.light_tag = mesh_functions::get_tag(vertex.instance_index);
    @if(SUB_GRIDS)
    out.world_grid_position = out.world_position.xyz;

    return out;
}

@fragment
fn fragment(
    in: VoxelVertexOutput,
    @builtin(front_facing) is_front: bool,
)  -> FragmentOutput {
    var standard_in: VertexOutput;
    standard_in.position = in.position;
    standard_in.world_normal = in.world_normal;
    standard_in.world_position = in.world_position;
    standard_in.uv = in.uv;
@if(VERTEX_COLORS)
    standard_in.color = in.color;
    standard_in.instance_index = in.instance_index;
    var pbr_input = pbr_input_from_standard_material(standard_in, is_front);

    var tex_face = 0;

    // Top, side or bottom from the normal in the chunk's own coordinates, so
    // a chunk that turns keeps each voxel's top texture on its own top.
    if in.local_normal.y == 0.0 {
        tex_face = 1;
    } else if in.local_normal.y < 0.0 {
        tex_face = 2;
    }

    // The colour of the face's material multiplies the texture, alpha
    // included. A face with no image draws in its colour alone.
    pbr_input.material.base_color = face_texture(in.uv, in.tex_idx[tex_face])
        * material_color(in.material_slot);
    // The vertex colour holds the mesher's ambient occlusion. With light, it
    // darkens ambient and voxel light instead of the base colour.
    @if(!VOXEL_LIGHT)
    pbr_input.material.base_color = pbr_input.material.base_color * in.color;

    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color
    );

    // A multiplied face is unlit, and multiplies what is behind it by
    // `1 - alpha + alpha * colour`. The blend state of Multiply computes that
    // from the colour times alpha. Lit or tonemapped, the colour would darken
    // the panes nearly to black. Ambient occlusion stays in the colour, so a
    // material that takes it darkens at its rims.
@if(BLEND_MULTIPLY && !PREPASS_PIPELINE) {
    var multiplied: FragmentOutput;
    var color = pbr_input.material.base_color;
    @if(VOXEL_LIGHT)
    color = color * in.color;
    multiplied.color = vec4<f32>(color.rgb * color.a, color.a);
    return multiplied;
}

@if(PREPASS_PIPELINE)
    let out = deferred_output(in, pbr_input);
@if(VOXEL_LIGHT && !PREPASS_PIPELINE && SUB_GRIDS)
    let grid_position = in.world_grid_position;
@if(VOXEL_LIGHT && !PREPASS_PIPELINE && !SUB_GRIDS)
    let grid_position = in.world_position.xyz;
@if(VOXEL_LIGHT && !PREPASS_PIPELINE)
    apply_voxel_light(
        &pbr_input,
        sample_face_light(
            in.light_tag,
            in.local_position,
            in.local_normal,
            grid_position,
            in.world_normal,
        ),
        in.color.r,
    );

@if(!PREPASS_PIPELINE)
    var out: FragmentOutput;
@if(!PREPASS_PIPELINE)
    out.color = apply_pbr_lighting(pbr_input);
@if(VOXEL_LIGHT && !PREPASS_PIPELINE)
    out.color = finish_voxel_light(pbr_input, out.color);
@if(!PREPASS_PIPELINE)
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);

    // Under order-independent transparency, a blended fragment goes in the
    // list of fragments of its pixel, with its colour times its alpha, and
    // draws nothing here. Bevy sorts and blends each list after the
    // transparent pass. Colours of the `Premultiplied` and `Add` modes are
    // premultiplied already.
@if(MATERIAL_OIT_ENABLED && !PREPASS_PIPELINE) {
    let alpha_mode = pbr_input.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND {
        oit_draw(in.position, vec4(out.color.rgb * out.color.a, out.color.a));
        discard;
    }
    if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_PREMULTIPLIED
        || alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ADD {
        oit_draw(in.position, out.color);
        discard;
    }
}

    return out;
}
