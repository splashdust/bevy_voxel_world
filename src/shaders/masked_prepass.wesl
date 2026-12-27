// The prepass and shadow shader of the cutout faces of the default material.
//
// The prepass shader of `StandardMaterial` masks by `base_color_texture`
// alone, which the default material leaves empty, so cutout faces would
// write depth over their holes. This shader masks by the texture array of
// the default material instead, times the alpha of the face's material
// colour, with the cutoff of the cutout variants, so
// leaves cast shadows with the holes of their texture and a depth prepass
// shows what lies behind those holes. It writes the normal and motion vector
// prepasses as the prepass shader of Bevy does. The deferred prepass keeps
// the shader of Bevy.

import bevy_pbr::{
    prepass::bindings::previous_view_uniforms,
    render::{
        mesh_functions,
        mesh_view_bindings::view,
        view_transformations::position_world_to_clip,
    },
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var mat_array_texture: texture_2d_array<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var mat_array_texture_sampler: sampler;

// The colour of each material slot, as the main pass reads it.
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var mat_colors: texture_2d<f32>;

// The colour of the material slot `slot`.
fn material_color(slot: u32) -> vec4<f32> {
    let width = textureDimensions(mat_colors).x;
    return textureLoad(mat_colors, vec2<u32>(slot % width, slot / width), 0);
}

// The cutoff of `AlphaMode::Mask` on the cutout variants of the material.
const ALPHA_CUTOFF: f32 = 0.5;

// The attributes at the locations `vertex_layout()` gives them, without the
// vertex colour, which a prepass doesn't read. A mesh with a vertex colour
// has no material slot, and draws in slot 0.
struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(8) tex_idx: vec3<u32>,
    @if(!VERTEX_COLORS)
    @location(9) material_slot_and_ao: u32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tex_idx: vec3<u32>,
    @location(2) local_normal: vec3<f32>,
    @location(3) world_normal: vec3<f32>,
    @location(4) world_position: vec4<f32>,
    @if(MOTION_VECTOR_PREPASS)
    @location(5) previous_world_position: vec4<f32>,
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    @location(6) unclipped_depth: f32,
    @location(7) @interpolate(flat) material_slot: u32,
};

// WGSL has no empty structs, so a shadow pass, which writes depth alone,
// takes the fragment entry point that returns nothing.
@if(NORMAL_PREPASS || MOTION_VECTOR_PREPASS || UNCLIPPED_DEPTH_ORTHO_EMULATION)
struct FragmentOutput {
    @if(NORMAL_PREPASS)
    @location(0) normal: vec4<f32>,
    @if(MOTION_VECTOR_PREPASS)
    @location(1) motion_vector: vec2<f32>,
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    @builtin(frag_depth) frag_depth: f32,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(
        world_from_local, vec4<f32>(vertex.position, 1.0));
    out.position = position_world_to_clip(out.world_position.xyz);
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
    out.uv = vertex.uv;
    out.tex_idx = vertex.tex_idx;
@if(!VERTEX_COLORS)
    out.material_slot = vertex.material_slot_and_ao >> 2u;
    out.local_normal = vertex.normal;
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal, vertex.instance_index);
@if(MOTION_VECTOR_PREPASS) {
    let previous_world_from_local =
        mesh_functions::get_previous_world_from_local(vertex.instance_index);
    out.previous_world_position = mesh_functions::mesh_position_local_to_world(
        previous_world_from_local, vec4<f32>(vertex.position, 1.0));
}
    return out;
}

// Discards the fragment where the texture of the face, times the colour of
// its material, is more transparent than the cutoff.
fn mask(in: VertexOutput) {
    // Top, side or bottom from the local normal, as the fragment shader of
    // the main pass picks the texture.
    var tex_face = 0;
    if in.local_normal.y == 0.0 {
        tex_face = 1;
    } else if in.local_normal.y < 0.0 {
        tex_face = 2;
    }
    // A face with no image masks by its colour's alpha alone, as the main
    // pass draws it.
    let layer = in.tex_idx[tex_face];
    let last = textureNumLayers(mat_array_texture) - 1u;
    let texel = textureSample(
        mat_array_texture, mat_array_texture_sampler, in.uv, min(layer, last)).a;
    let alpha = select(texel, 1.0, layer == 0xffffffffu)
        * material_color(in.material_slot).a;
    if alpha < ALPHA_CUTOFF {
        discard;
    }
}

@if(!(NORMAL_PREPASS || MOTION_VECTOR_PREPASS || UNCLIPPED_DEPTH_ORTHO_EMULATION))
@fragment
fn fragment(in: VertexOutput) {
    mask(in);
}

@if(NORMAL_PREPASS || MOTION_VECTOR_PREPASS || UNCLIPPED_DEPTH_ORTHO_EMULATION)
@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    mask(in);

    var out: FragmentOutput;
@if(NORMAL_PREPASS)
    out.normal = vec4(normalize(in.world_normal) * 0.5 + vec3(0.5), 1.0);
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.frag_depth = in.unclipped_depth;
@if(MOTION_VECTOR_PREPASS) {
    let clip_position_t = view.unjittered_clip_from_world * in.world_position;
    let clip_position = clip_position_t.xy / clip_position_t.w;
    let previous_clip_position_t =
        previous_view_uniforms.unjittered_clip_from_world * in.previous_world_position;
    let previous_clip_position = previous_clip_position_t.xy / previous_clip_position_t.w;
    out.motion_vector = (clip_position - previous_clip_position) * vec2(0.5, -0.5);
}
    return out;
}
