// The crate's front page is the README. Its code blocks are fragments, so they
// are kept out of the doc tests.
#![cfg_attr(not(doctest), doc = include_str!("../README.md"))]
// docs.rs builds with `--cfg docsrs` on nightly, where `doc_cfg` labels each
// item with the cargo features it needs.
#![cfg_attr(docsrs, feature(doc_cfg))]

mod blended_order;
mod chunk;
mod chunk_lifecycle;
mod chunk_map;
mod configuration;
mod debug_draw;
#[cfg(feature = "dislodged_fragments")]
mod dislodged_fragments;
pub mod edits;
mod generator;
mod grid;
/// Hooks for the crate's own sub-grid and fragment benchmarks. Not public
/// API: it can change in any release.
#[cfg(any(feature = "sub_grids", feature = "dislodged_fragments"))]
#[doc(hidden)]
pub mod grid_bench;
mod level_0_reader;
#[cfg(feature = "light_propagation")]
mod light;
#[cfg(not(feature = "light_propagation"))]
mod light_off;
mod material_table;
pub mod materials;
mod mesh_cache;
mod meshing;
mod plugin;
/// Hooks for the streaming policy benchmark of the crate. Not public API: it
/// can change in any release.
#[doc(hidden)]
pub mod policy_bench;
mod pool_budget;
mod streaming_policy;
#[cfg(feature = "sub_grids")]
mod sub_grid;
mod texture_mips;
mod translucency;
mod voxel;
mod voxel_edits;
mod voxel_material;
mod voxel_traversal;
mod voxel_world;
mod voxel_world_internal;
#[cfg(feature = "world_file")]
pub mod world_file;

pub mod prelude {
    pub use crate::chunk::{Chunk, ChunkKey, MAX_LOD_LEVEL};
    pub use crate::chunk_lifecycle::ChunkStatus;
    pub use crate::configuration::*;
    #[cfg(feature = "dislodged_fragments")]
    pub use crate::dislodged_fragments::{
        Connectivity, FragmentDetection, FragmentDislodged,
    };
    #[cfg(feature = "sub_grids")]
    pub use crate::edits::SubGridEditsCommitted;
    pub use crate::edits::{EditDelta, EditGap, EditsCommitted};
    pub use crate::generator::{
        generator_fn, ChunkAnswer, GeneratorFn, MeshLookup, StreamingReach,
        VoxelLookupFn, VoxelRange, VoxelWorldGenerator, VoxelWorldGeneratorExt,
        WithFallback, WithFillHint,
    };
    #[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
    pub use crate::light::config::SubGridSky;
    #[cfg(feature = "light_propagation")]
    pub use crate::light::config::{
        Emission, LevelCurve, LightAo, LightPrecision, LightPropagation,
        LightRenderSettings, LightShape, LightSmoothing, OpenFill, PathFill, Sky,
        SkyFill, SunGate,
    };
    #[cfg(feature = "light_propagation")]
    pub use crate::light::LightLevels;
    #[cfg(not(feature = "light_propagation"))]
    pub use crate::light_off::*;
    pub use crate::materials::{
        FaceImages, FallbackMaterial, MaterialImage, MaterialImageError, MaterialImageId,
        MaterialRenderSettings, MaterialSet, UntexturedImage, UntexturedReason,
        VoxelMaterial,
    };
    pub use crate::meshing::{
        ChunkMeshes, FaceGroup, MaterialSlots, MeshingInput, MeshingMaterials,
    };
    pub use crate::plugin::VoxelWorldPlugin;
    #[cfg(feature = "sub_grids")]
    pub use crate::sub_grid::snap::GridRotation;
    #[cfg(feature = "sub_grids")]
    pub use crate::sub_grid::{
        incoming_replaces, Grid, GridVoxels, GridVoxelsMut, LiftError, Lifted,
        StampError, StampPreview, StampVoxel, Stamped, SubGrid,
    };
    pub use crate::translucency::{
        BackFaces, BlendedOrder, InnerFaces, LightFilter, Mips, Translucency,
    };
    pub use crate::voxel::{VoxelFace, WorldVoxel, VOXEL_SIZE};
    pub use crate::voxel_world::{
        get_chunk_voxel_position, VoxelRaycastResult, VoxelWorld, VoxelWorldCamera,
        VoxelWorldSet,
    };
    pub use crate::voxel_world::{
        ChunkPublished, ChunkWillDespawn, ChunkWillRemesh, ChunkWillSpawn,
        ChunkWillUpdate,
    };
    #[cfg(feature = "sub_grids")]
    pub use crate::voxel_world::{GridRaycastFn, GridRaycastHit};
}

pub mod custom_meshing {
    pub use crate::chunk::PaddedChunkShape;
    pub use crate::chunk::VoxelArray;
    pub use crate::chunk::CHUNK_SIZE_F;
    pub use crate::chunk::CHUNK_SIZE_I;
    pub use crate::chunk::CHUNK_SIZE_U;
    pub use crate::meshing::generate_chunk_mesh;
    pub use crate::meshing::scale_texture_coordinates;
}

pub mod debug {
    pub use crate::debug_draw::*;
}

pub mod rendering {
    //! Materials, vertex layout and shaders for chunk meshes.
    //!
    //! # Vertex attributes
    //!
    //! The mesher of the crate writes these attributes, which
    //! [`vertex_layout`] gives the vertex shader of the crate, 48 bytes a
    //! vertex:
    //!
    //! | Location | Attribute | Holds |
    //! |---|---|---|
    //! | 0 | `Mesh::ATTRIBUTE_POSITION` | The position in the padded local coordinates of the chunk. |
    //! | 1 | `Mesh::ATTRIBUTE_NORMAL` | The normal. |
    //! | 2 | `Mesh::ATTRIBUTE_UV_0` | The texture coordinates. |
    //! | 8 | [`ATTRIBUTE_TEX_INDEX`] | The top, side and bottom texture indices of the voxel. |
    //! | 9 | [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`] | The ambient occlusion level in the low 2 bits, and the material slot in the rest. |
    //!
    //! The mesher writes no vertex colour. A mesher of your own may write
    //! `Mesh::ATTRIBUTE_COLOR` in place of `ATTRIBUTE_MATERIAL_SLOT_AND_AO`,
    //! which the vertex shader of the crate reads at location 5, as
    //! [`vertex_layout_with_color`] gives it, and passes on as `color`. Its
    //! faces then draw in material slot 0.
    //!
    //! The material slot of a face is where the default material finds the
    //! colour of the material of the face. That colour multiplies the
    //! texture, alpha included, on every path, the masking prepass of cutout
    //! faces too. The colours
    //! sit in a small texture by slot, so a change of colour shows on the
    //! next frame with no remesh. A custom material ignores them. See
    //! [`MaterialSlots`](crate::prelude::MaterialSlots).
    //!
    //! # Vertex outputs
    //!
    //! The crate's vertex shader, [`VOXEL_TEXTURE_SHADER_HANDLE`], returns the
    //! shader struct `VoxelVertexOutput`, which a custom fragment shader
    //! imports from `bevy_voxel_world::voxel_io` and takes as its input. Its
    //! fields, by location:
    //!
    //! | Location | Field | Holds |
    //! |---|---|---|
    //! | builtin | `position` | The clip-space position. |
    //! | 0 | `world_position` | The position in world space. |
    //! | 1 | `world_normal` | The normal in world space. |
    //! | 2 | `uv` | The mesher's texture coordinates. |
    //! | 5 | `color` | The ambient occlusion of the mesher of the crate, as a grey of 0.1, 0.3, 0.5 or 1.0 by level, or the vertex colour of a mesh that has one. |
    //! | 6 | `instance_index` | Flat. Present under Bevy's `VERTEX_OUTPUT_INSTANCE_INDEX` shader def. |
    //! | 8 | `tex_idx` | Flat. The top, side and bottom texture indices of the voxel, from [`texture_index_mapper`](crate::prelude::VoxelWorldConfig::texture_index_mapper). A back face holds them with the top and bottom swapped, so a shader that picks the face from `local_normal` shows the top texture on the inside of the top. |
    //! | 9 | `local_position` | The position in the chunk's padded local coordinates, centroid-sampled. |
    //! | 10 | `local_normal` | The normal in the chunk's padded local coordinates, as the mesh holds it. |
    //! | 11 | `light_tag` | Flat. The chunk's `MeshTag`, present only under the `VOXEL_LIGHT` shader def of a lit world. |
    //! | 12 | `world_grid_position` | `world_position`, centroid-sampled, which light reads as a position in the world's grid. Present only under the `SUB_GRIDS` shader def, which a lit world gets with the `sub_grids` feature. |
    //! | 13 | `material_slot` | Flat. The material slot of the face, or 0 for a mesh with a vertex colour. |
    //!
    //! Locations 3 and 4 hold Bevy's `uv_b` and `world_tangent` for a mesh
    //! that has them. The crate's mesher makes neither.
    //!
    //! # On a moving body
    //!
    //! `world_position`, `world_grid_position`, `world_normal` and
    //! `world_tangent` follow the chunk's transform, so they change as the chunk moves or turns, for example
    //! when a world's root, set up in
    //! [`init_root`](crate::prelude::VoxelWorldConfig::init_root), is
    //! rotated. Every other output stays with the chunk and holds the same
    //! values wherever it is.
    //!
    //! So on a moving body, a texture read from `world_position` slides
    //! across the faces, and a face picked as top, side or bottom from
    //! `world_normal` swaps when the body turns. Read textures from `uv` or
    //! `local_position` and pick faces from `local_normal`, as the crate's
    //! fragment shader does. At an unrotated root both picks agree.
    //!
    //! # Local coordinates
    //!
    //! `local_position` and `local_normal` are in the chunk's padded local
    //! coordinates, the ones its mesh is built in. At LOD level 0, voxel `i`
    //! spans `i..i + 1` along each axis, and index 1 is the chunk's first
    //! voxel, since index 0 is the padding copied from its neighbours. A
    //! coarse chunk keeps the same units and origin, so its first voxel still
    //! begins at 1, but each of its cells spans `1 << L` voxels at LOD level
    //! `L`. At every level, `local_position - 1` is the offset in voxels from
    //! the chunk's minimum corner.
    //!
    //! A pattern worked out from `local_position` starts again in each chunk,
    //! so it is seamless across chunk borders only if its period divides the
    //! chunk size, [`CHUNK_SIZE_U`](crate::custom_meshing::CHUNK_SIZE_U)
    //! voxels.
    //!
    //! `local_position` is centroid-sampled: with MSAA, a pixel on a
    //! triangle's edge reads it at a point inside the triangle rather than at
    //! the pixel's centre, so that light is never read from a voxel beyond the
    //! face. Neighbouring pixels can then be sampled at points that aren't
    //! evenly spaced, so a texture whose mip level is chosen from
    //! `local_position` can flicker along triangle edges under MSAA.
    //!
    //! # Translucent faces
    //!
    //! The faces of cutout, blended and multiplied materials draw from child
    //! entities of the chunk, each with a copy of the material of the world
    //! in its own alpha mode. A custom material gets those copies from the
    //! closure of
    //! [`with_translucent_variants`](crate::prelude::VoxelWorldPlugin::with_translucent_variants),
    //! which gets one of these alpha modes:
    //!
    //! - `AlphaMode::Mask(0.5)` for cutout faces, or
    //!   `AlphaMode::AlphaToCoverage` when the
    //!   [`MaterialRenderSettings`](crate::prelude::MaterialRenderSettings) of the world
    //!   turns on `alpha_to_coverage`;
    //! - `AlphaMode::Blend` for blended faces;
    //! - `AlphaMode::Multiply` for multiplied faces.
    //!
    //! The fragment shaders of the crate handle each mode as follows, and a
    //! shader of your own can do the same:
    //!
    //! - Cutout faces call `alpha_discard` of Bevy, which drops the pixels
    //!   with alpha under the cutoff. Bevy compiles the discard only into
    //!   pipelines of the `Mask` mode, so opaque faces don't pay for it.
    //! - Under `AlphaToCoverage`, the alpha of a pixel decides how many MSAA
    //!   samples it covers, so the edges of the holes in a cutout texture
    //!   smooth. On a camera with `Msaa::Off`, Bevy compiles the discard into
    //!   the pipeline instead, and cutout faces draw as under `Mask(0.5)`.
    //! - Under the `BLEND_MULTIPLY` shader def, the shaders return the base
    //!   colour times alpha, `vec4(base.rgb * base.a, base.a)`, unlit and not
    //!   tonemapped. The blend state of Multiply then multiplies what is
    //!   behind the face by `1 - alpha + alpha * base`. For example, a red
    //!   pane `(1.0, 0.2, 0.2)` at alpha 1 keeps the red of a white wall
    //!   behind it, and leaves a fifth of its green and blue. The ambient
    //!   occlusion of the crate mesher stays in the base colour, so a
    //!   multiplied material that takes ambient occlusion darkens at its
    //!   rims. The Multiply mode of Bevy multiplies by the lit colour, which
    //!   darkens panes in shade nearly to black. A custom material with a
    //!   fragment shader of its own handles Multiply in that shader.
    //! - Under the `MATERIAL_OIT_ENABLED` shader def, which Bevy sets for a
    //!   blended face seen by a camera with
    //!   `OrderIndependentTransparencySettings`, the shaders pass the final
    //!   colour times alpha, `vec4(color.rgb * color.a, color.a)`, to
    //!   `oit_draw` of Bevy, and discard the pixel. Bevy then sorts and blends
    //!   the colours of each pixel after the transparent pass. A colour in the
    //!   `Premultiplied` or `Add` mode goes to `oit_draw` as it is, since it is
    //!   premultiplied already. A custom material in a world set to
    //!   [`BlendedOrder::OrderIndependent`](crate::prelude::BlendedOrder::OrderIndependent)
    //!   calls `oit_draw` in its own fragment shader, and returns `true` from
    //!   `Material::enable_oit`, as it does by default. The light wrap passes
    //!   that answer on from the wrapped material.
    //!
    //! Cutout faces cast shadows with the holes of their texture. A shadow
    //! map holds only depth, so the shader that draws a shadow has holes only
    //! where it discards. The prepass shader of `StandardMaterial` discards
    //! by its `base_color_texture` alone, which the default material leaves
    //! empty. So the crate gives the cutout faces of the default material a
    //! prepass shader of its own. That shader reads alpha from the texture
    //! array of the world, and discards below 0.5, as the main pass does. It
    //! draws the shadows and the depth, normal and motion vector prepasses of
    //! a camera. A custom material brings its own prepass shader, through
    //! `prepass_fragment_shader` of `Material` or `MaterialExtension`, and
    //! masks there.
    //!
    //! Blended and multiplied faces cast no shadow by default. The child
    //! entities that draw them carry `NotShadowCaster`, with
    //! `PropagateOver<NotShadowCaster>`. So removing a
    //! `Propagate<NotShadowCaster>` from an ancestor, such as a sub-grid,
    //! leaves glass without a shadow. Under
    //! [`blended_shadows`](crate::prelude::MaterialRenderSettings::blended_shadows),
    //! they cast a full shadow, as opaque faces do.
    //!
    //! # Custom vertex shaders
    //!
    //! A custom material can keep the crate's vertex shader and
    //! [`vertex_layout`], and take `VoxelVertexOutput` in its own fragment
    //! shader. A custom vertex shader outputs `local_position` at location 9
    //! with `@interpolate(perspective, centroid)` and `local_normal` at
    //! location 10 in every world, `light_tag` at location 11 with
    //! `@interpolate(flat)` under `VOXEL_LIGHT`, `world_grid_position` at
    //! location 12 with `@interpolate(perspective, centroid)` under
    //! `SUB_GRIDS`, and `material_slot` at location 13 with
    //! `@interpolate(flat)` for the fragment shader of the crate, which reads
    //! the colour of that slot. That fragment shader picks textures from
    //! `local_normal`, so a vertex shader that declares location 10 but never
    //! writes it shows the side texture on every face. Light reads a
    //! sub-grid's faces at `world_grid_position`, so a vertex shader that
    //! declares location 12 but never writes it lights them as if they were
    //! at the world's origin.
    #![cfg_attr(
        feature = "light_propagation",
        doc = "",
        doc = "In a lit world, [`VoxelWorldBindings`] says what light needs from a mesh and from a custom vertex shader."
    )]

    #[cfg(feature = "light_propagation")]
    pub use crate::light::material::{VoxelWorldBindings, VoxelWorldMaterial};
    pub use crate::plugin::VoxelWorldMaterialHandle;
    pub use crate::voxel_material::vertex_layout;
    pub use crate::voxel_material::vertex_layout_with_color;
    pub use crate::voxel_material::ATTRIBUTE_MATERIAL_SLOT_AND_AO;
    pub use crate::voxel_material::ATTRIBUTE_TEX_INDEX;
    pub use crate::voxel_material::VOXEL_TEXTURE_SHADER_HANDLE;
}

pub mod traversal_alg {
    pub use crate::voxel_traversal::*;
}

/// Hooks for benchmarks that stream a voxel world. Not public API: it can
/// change in any release.
#[doc(hidden)]
pub use crate::chunk_lifecycle::bench as lifecycle_bench;

/// Hooks for the crate's own light benchmarks. Not public API: it can change
/// in any release.
#[cfg(feature = "light_propagation")]
#[doc(hidden)]
pub use crate::light::bench as light_bench;

#[cfg(test)]
mod test;
