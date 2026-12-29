//! Chunk meshes
//!
//! This module turns the padded voxels of a chunk into meshes. A chunk task
//! hands a mesher one [`MeshingInput`], and the mesher returns the meshes of
//! the chunk in [`ChunkMeshes`], one mesh per [`FaceGroup`]. The built-in
//! mesher, [`generate_chunk_mesh`], finds faces with bitwise operations on
//! columns of voxels and merges the faces that look the same into larger quads.
//!
//! [`MeshingMaterials`] carries the face rules of the world into the mesher, so
//! that a custom mesher decides which faces show the way the crate does. The
//! rules come from the material table of the world. The faces of opaque,
//! cutout, blended and multiplied materials each go in a face group of their
//! own, since each group draws with its own material.
//!
//! # Translucent faces
//!
//! A face of a translucent voxel shows beside air, beside `Unset` and beside
//! another translucent material, and never against an opaque voxel. Each face
//! draws only from its front, so a lake whose material hides its inner faces
//! draws one layer of tint from above, however deep the lake is.
//!
//! A material that shows its back faces gets a second face on the square of
//! each face beside air or `Unset`, facing back into the voxel. Then a lone
//! block of glass shows its far sides through its near ones. The mesh holds
//! back faces as faces of their own rather than drawing every face from both
//! sides, for three reasons:
//!
//! - The light of a face is read from the cell its normal points into. A back
//!   face has a normal of its own, so it reads the cell of the translucent
//!   voxel. A face drawn from behind would read the cell outside the voxel.
//! - Each material decides for itself. Culling is a setting of the pipeline
//!   of a face group, so turning it off would draw every material of the
//!   group from both sides.
//! - A custom material and its shader draw back faces with no change.
//!
//! Blended faces stay one quad per voxel side, since the crate sorts blended
//! meshes by the centre of each triangle, and a merged quad has one centre
//! for faces at many distances. Multiplied faces give the same picture in any
//! order, so they merge as opaque faces do.

use std::{
    hash::Hash,
    sync::{Arc, Mutex},
};

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, VertexAttributeValues},
    platform::collections::HashMap,
    prelude::*,
    render::render_resource::PrimitiveTopology,
};
use ndshape::{RuntimeShape, Shape};

use crate::{
    chunk::{VoxelArray, CHUNK_SIZE_F, PADDED_CHUNK_SIZE},
    configuration::LodLevel,
    material_table::{Drawn, MaterialTable, Seen},
    prelude::TextureIndexMapperFn,
    voxel::WorldVoxel,
    voxel_material::{ATTRIBUTE_MATERIAL_SLOT_AND_AO, ATTRIBUTE_TEX_INDEX},
};

/// Everything a mesher gets to mesh one chunk.
///
/// The voxels are padded by one voxel on every side, taken from the
/// neighbouring chunks, so a mesher can tell whether a face on the border of
/// the chunk shows. A mesher builds the mesh as for a level-0 chunk, with the
/// corner of the first voxel inside the padding at (1, 1, 1). The crate scales
/// the positions of the mesh of a coarser chunk up to its extent.
///
/// New fields may be added in a minor release, so a game reads the fields of
/// a `MeshingInput` but can't build one.
#[non_exhaustive]
pub struct MeshingInput<I> {
    /// The padded voxels of the chunk, laid out in `data_shape`.
    pub voxels: VoxelArray<I>,
    /// Top faces below the top of a coarse cell, as (index into `voxels`,
    /// drop in level-0 voxels). Only present for the default padded grid.
    /// See [`MeshLookup`](crate::prelude::MeshLookup).
    pub lowered_tops: Option<Arc<[(u16, u16)]>>,
    /// The padded shape of `voxels`, from
    /// [`chunk_data_shape`](crate::prelude::VoxelWorldConfig::chunk_data_shape).
    pub data_shape: UVec3,
    /// The padded shape to mesh the chunk at, from
    /// [`chunk_meshing_shape`](crate::prelude::VoxelWorldConfig::chunk_meshing_shape).
    /// A mesher resamples `voxels` when it differs from `data_shape`.
    pub mesh_shape: UVec3,
    /// The LOD level of the chunk.
    pub lod_level: LodLevel,
    /// The texture indices of each material, from the material set if the
    /// world has one, otherwise from
    /// [`texture_index_mapper`](crate::prelude::VoxelWorldConfig::texture_index_mapper).
    /// A face with no image has
    /// [`UNTEXTURED_LAYER`](crate::materials::UNTEXTURED_LAYER).
    pub texture_index_mapper: TextureIndexMapperFn<I>,
    /// The face rules of the world.
    pub materials: MeshingMaterials<I>,
    /// The material slot of each material, which a mesher writes into
    /// [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`](crate::rendering::ATTRIBUTE_MATERIAL_SLOT_AND_AO)
    /// so the shader finds the colour of the material. A mesher asks it for the
    /// slot of each face it writes, so the world knows which materials a
    /// mesh drew in slot 0 for want of a slot.
    pub material_slots: MaterialSlots<I>,
}

/// The material slot of each material of a world: the place of its colour in
/// the colour table the default material reads.
///
/// A mesh carries the material slot of each face rather than its colour, so a
/// change of colour shows on the next frame with no remesh. Slots are only
/// ever appended for the life of a world, never reused or moved, so giving a
/// material a slot changes no mesh already made. A material with no slot is
/// in slot 0, which is kept for every such material, so its colour is theirs:
/// the colour of the fallback material in the material set of the world.
/// Until a world takes a material set, every face is in slot 0,
/// whose colour is white.
///
/// The map is shared, so cloning it costs one reference count.
pub struct MaterialSlots<I> {
    slots: Arc<HashMap<I, u32>>,
    /// Whether the slots of a chunk task note each material they found no
    /// slot for, which a world with a material set needs.
    notes_missing: bool,
    /// The materials found with no slot, in the copy a chunk task meshes
    /// with while `notes_missing` is set.
    missing: Option<Arc<Mutex<Vec<I>>>>,
}

impl<I> Default for MaterialSlots<I> {
    fn default() -> Self {
        Self {
            slots: Arc::new(HashMap::default()),
            notes_missing: false,
            missing: None,
        }
    }
}

impl<I> Clone for MaterialSlots<I> {
    fn clone(&self) -> Self {
        Self {
            slots: Arc::clone(&self.slots),
            notes_missing: self.notes_missing,
            missing: self.missing.clone(),
        }
    }
}

impl<I: Copy + Eq + Hash> MaterialSlots<I> {
    /// Returns the material slot of `material`, or 0 if it has none.
    #[inline]
    pub fn slot(&self, material: I) -> u32 {
        if !self.slots.is_empty() {
            if let Some(&slot) = self.slots.get(&material) {
                return slot;
            }
        }
        if let Some(missing) = &self.missing {
            let mut missing = missing.lock().unwrap();
            if !missing.contains(&material) {
                missing.push(material);
            }
        }
        0
    }

    /// Gives `material` the next slot, after the last one handed out, and
    /// returns it. A material that has a slot keeps it.
    ///
    /// A chunk meshed before a material in it got its slot keeps slot 0 for
    /// it until the chunk remeshes.
    pub(crate) fn append(&mut self, material: I) -> u32 {
        let next = self.slots.len() as u32 + 1;
        *Arc::make_mut(&mut self.slots)
            .entry(material)
            .or_insert(next)
    }

    /// Returns how many slots have been handed out. Slots are only appended,
    /// so the slots handed out after a count are those above it.
    pub(crate) fn count(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Returns each material with its slot, in no order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (I, u32)> + '_ {
        self.slots.iter().map(|(material, slot)| (*material, *slot))
    }

    /// Returns each material given a slot after the first `count` were handed
    /// out.
    pub(crate) fn given_after(&self, count: u32) -> impl Iterator<Item = I> + '_ {
        self.slots
            .iter()
            .filter(move |(_, slot)| **slot > count)
            .map(|(material, _)| *material)
    }

    /// Sets whether chunk tasks note the materials they find with no slot.
    pub(crate) fn set_notes_missing(&mut self, notes: bool) {
        self.notes_missing = notes;
    }

    /// Returns a copy for one chunk task, which notes the materials it finds
    /// with no slot if the world asks it to.
    pub(crate) fn for_task(&self) -> Self {
        Self {
            slots: Arc::clone(&self.slots),
            notes_missing: self.notes_missing,
            missing: self.notes_missing.then(Arc::default),
        }
    }

    /// Returns the hash of each material this copy found with no slot, in no
    /// order. See [`hash_material`].
    pub(crate) fn missing_hashes(&self) -> Box<[u64]> {
        self.missing
            .as_ref()
            .map(|missing| {
                missing
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|material| hash_material(*material))
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// The hash by which the meshes of a chunk note each material they drew in
/// slot 0, so the notes need no type of material. Two materials with one
/// hash only remesh a chunk more than they need.
pub(crate) fn hash_material<I: Hash>(material: I) -> u64 {
    use std::hash::BuildHasher;
    bevy::platform::hash::FixedHasher.hash_one(material)
}

/// The face rules of a world, which say which faces of a voxel show, which
/// mesh each face goes in, and how ambient occlusion falls.
///
/// A custom mesher asks these instead of reading the config, so that it shows
/// the same faces as the built-in mesher and puts them in the same meshes.
/// The world takes translucent materials from its material set or from
/// [`translucent_materials`](crate::prelude::VoxelWorldConfig::translucent_materials).
/// Every other material is opaque.
///
/// Each query looks up the material in a hash map. A world without
/// translucent materials skips the lookup.
pub struct MeshingMaterials<I> {
    /// The table of the world, or `None` when every material is opaque.
    table: Option<Arc<MaterialTable<I>>>,
}

impl<I> Clone for MeshingMaterials<I> {
    fn clone(&self) -> Self {
        Self {
            table: self.table.clone(),
        }
    }
}

impl<I> MeshingMaterials<I> {
    /// The face rules of a world whose materials are all opaque.
    #[cfg(test)]
    pub(crate) fn all_opaque() -> Self {
        Self { table: None }
    }
}

impl<I: Copy + Eq + Hash> MeshingMaterials<I> {
    /// The face rules of a world with the material table `table`.
    pub(crate) fn of_table(table: Arc<MaterialTable<I>>) -> Self {
        Self {
            table: (!table.all_opaque()).then_some(table),
        }
    }

    /// Returns the material table of the world, or `None` when every material
    /// is opaque.
    pub(crate) fn table(&self) -> Option<&MaterialTable<I>> {
        self.table.as_deref()
    }

    /// Returns whether the face of `voxel` towards `neighbour` shows.
    ///
    /// - The face of an opaque voxel shows where `neighbour` isn't opaque, so
    ///   stone shows behind glass.
    /// - The face of a translucent voxel shows where `neighbour` is neither
    ///   opaque nor a voxel of the same material with its inner faces hidden.
    ///   So glass shows beside air and beside `Unset`, and both faces show
    ///   where water meets glass.
    /// - Between two voxels of one translucent material, the faces follow the
    ///   [`InnerFaces`](crate::prelude::InnerFaces) of the material.
    ///
    /// Air and `Unset` voxels have no faces. A face that shows may show its
    /// back too, as [`back_face_shows`](Self::back_face_shows) says.
    pub fn face_shows(&self, voxel: WorldVoxel<I>, neighbour: WorldVoxel<I>) -> bool {
        let WorldVoxel::Solid(material) = voxel else {
            return false;
        };
        let Some(table) = self.table() else {
            return !neighbour.is_solid();
        };
        let WorldVoxel::Solid(beside) = neighbour else {
            return true;
        };
        let neighbour = table.get(beside);
        if neighbour.seen == Seen::Opaque {
            return false;
        }
        !(beside == material && neighbour.hides_inner_faces())
    }

    /// Returns whether the face of `voxel` towards `neighbour` also shows its
    /// back: a second face on the same square, which looks from `neighbour`
    /// into `voxel`.
    ///
    /// A back face shows where `voxel` is translucent, its material shows its
    /// [`BackFaces`](crate::prelude::BackFaces), and `neighbour` is air or
    /// `Unset`. A mesher builds the back face as the face of `neighbour`
    /// towards `voxel` would be, with its normal and ambient occlusion on that
    /// side, in the face group of the material of `voxel`. It swaps the
    /// texture layers of the top and the bottom, since a shader picks the
    /// layer by the normal: the inside of the top of a voxel faces down and
    /// still shows the top texture.
    pub fn back_face_shows(
        &self,
        voxel: WorldVoxel<I>,
        neighbour: WorldVoxel<I>,
    ) -> bool {
        let WorldVoxel::Solid(material) = voxel else {
            return false;
        };
        let Some(table) = self.table() else {
            return false;
        };
        !neighbour.is_solid() && table.get(material).shows_back_faces()
    }

    /// Returns the face group the faces of `material` go in.
    ///
    /// Opaque, cutout, blended and multiplied materials each have a group of
    /// their own. A mesher passes the group on to [`ChunkMeshes::insert`]
    /// without looking inside it.
    pub fn face_group(&self, material: I) -> FaceGroup {
        match self.table() {
            None => FaceGroup::OPAQUE,
            Some(table) => FaceGroup::of(table.get(material).drawn),
        }
    }

    /// Returns whether `voxel` darkens the corners of the faces around it with
    /// ambient occlusion.
    ///
    /// Every opaque voxel does. A translucent voxel does when its material
    /// casts ambient occlusion, as cutout materials do by default.
    pub fn casts_ao(&self, voxel: WorldVoxel<I>) -> bool {
        let WorldVoxel::Solid(material) = voxel else {
            return false;
        };
        match self.table() {
            None => true,
            Some(table) => table.get(material).casts_ao(),
        }
    }

    /// Returns whether the faces of `material` are darkened by the ambient
    /// occlusion of the voxels around them.
    pub fn takes_ao(&self, material: I) -> bool {
        match self.table() {
            None => true,
            Some(table) => table.get(material).takes_ao(),
        }
    }
}

/// The faces of a chunk that draw together, in one mesh.
///
/// A mesher gets the group of a material from
/// [`MeshingMaterials::face_group`], and puts the faces of the material in the
/// mesh of that group with [`ChunkMeshes::insert`]. A chunk has a group for
/// opaque, cutout and multiplied faces each, and one or more for blended
/// faces, depending on the blended order of the world.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FaceGroup(u32);

impl FaceGroup {
    /// The faces of opaque materials, drawn in the mesh of the chunk entity.
    pub(crate) const OPAQUE: Self = Self(0);
    /// The faces of cutout materials.
    pub(crate) const CUTOUT: Self = Self(1);
    /// The faces of every blended material that doesn't draw by
    /// multiplying, in a world whose blended materials draw together.
    pub(crate) const BLENDED: Self = Self(2);
    /// The faces of multiplied materials.
    pub(crate) const MULTIPLIED: Self = Self(3);
    /// The first group of [`FaceGroup::blended_material`].
    const FIRST_OF_ONE_MATERIAL: u32 = 4;

    /// Returns the group of the faces of one blended material alone, the
    /// `rank`th blended material the world declares, in a world whose
    /// blended materials each draw apart, under `BlendedOrder::Fixed`.
    pub(crate) fn blended_material(rank: u32) -> Self {
        Self(Self::FIRST_OF_ONE_MATERIAL.saturating_add(rank))
    }

    /// Returns whether the group holds blended faces that don't draw by
    /// multiplying.
    pub(crate) fn is_blended(self) -> bool {
        self == Self::BLENDED || self.is_one_blended_material()
    }

    /// Returns whether the group holds the faces of one blended material
    /// alone, as under `BlendedOrder::Fixed`.
    pub(crate) fn is_one_blended_material(self) -> bool {
        self.0 >= Self::FIRST_OF_ONE_MATERIAL
    }

    /// Returns which of the three material variants of a world the faces of
    /// the group draw with: 0 for cutout, 1 for blended and 2 for multiplied
    /// faces. Returns `None` for the opaque group, which draws with the
    /// opaque material.
    pub(crate) fn variant_index(self) -> Option<usize> {
        match self {
            Self::OPAQUE => None,
            Self::CUTOUT => Some(0),
            Self::MULTIPLIED => Some(2),
            _ => Some(1),
        }
    }

    /// Returns the group of the faces of a material that draws as `drawn`
    /// says, or the opaque group for `None`.
    fn of(drawn: Option<Drawn>) -> Self {
        drawn.map_or(Self::OPAQUE, |drawn| drawn.group)
    }

    /// Returns the place of the group in a list indexed by group, such as the
    /// mesh buffers of the built-in mesher.
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// The meshes of one chunk, one for each [`FaceGroup`] that has faces.
///
/// A mesher whose faces are all opaque returns `mesh.into()`.
#[derive(Clone, Debug, Default)]
pub struct ChunkMeshes {
    meshes: Vec<(FaceGroup, Mesh)>,
}

impl From<Mesh> for ChunkMeshes {
    /// Puts every face of `mesh` in the opaque group.
    fn from(mesh: Mesh) -> Self {
        Self {
            meshes: vec![(FaceGroup::OPAQUE, mesh)],
        }
    }
}

impl ChunkMeshes {
    /// Sets the mesh of `group`, replacing any mesh it had.
    pub fn insert(&mut self, group: FaceGroup, mesh: Mesh) {
        match self.meshes.iter_mut().find(|(held, _)| *held == group) {
            Some((_, held)) => *held = mesh,
            None => self.meshes.push((group, mesh)),
        }
    }

    /// Returns the mesh of `group`, if it has one, such as for a meshing
    /// delegate that wraps another and looks at what it made.
    pub fn get(&self, group: FaceGroup) -> Option<&Mesh> {
        self.meshes
            .iter()
            .find_map(|(held, mesh)| (*held == group).then_some(mesh))
    }

    /// Removes the mesh of `group` and returns it.
    #[cfg(test)]
    pub(crate) fn take(&mut self, group: FaceGroup) -> Option<Mesh> {
        let at = self.meshes.iter().position(|(held, _)| *held == group)?;
        Some(self.meshes.swap_remove(at).1)
    }

    /// Returns the groups that have a mesh, with their meshes.
    pub(crate) fn into_groups(self) -> Vec<(FaceGroup, Mesh)> {
        self.meshes
    }

    /// Returns the groups that have a mesh, with their meshes.
    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (FaceGroup, &Mesh)> {
        self.meshes.iter().map(|(group, mesh)| (*group, mesh))
    }
}

/// Builds a mesh for each face group in the chunk.
///
/// [`MeshingMaterials::face_shows`] decides which faces appear. Adjacent
/// faces that look the same merge into rectangles. Blended faces stay
/// separate so the renderer can sort them one voxel side at a time.
///
/// A rectangle can have more than two triangles. Its edges have vertices
/// wherever they meet the corners of other faces. At chunk boundaries,
/// vertices at every voxel keep neighbouring meshes of the same resolution
/// aligned even when only one chunk changes.
///
/// The opaque group always has a mesh, even when empty. Other groups have
/// a mesh only where the chunk has faces in that group.
///
/// The mesher samples the nearest voxel when `input.mesh_shape` differs
/// from `input.data_shape`. It caps each padded mesh dimension at 64 voxels.
/// Finer meshes require a custom mesher.
///
/// Texture coordinates advance by `1 << input.lod_level` per voxel. Each
/// texture tile covers one level-0 voxel at every level.
pub fn generate_chunk_mesh<I: Copy + Eq + Hash>(input: &MeshingInput<I>) -> ChunkMeshes {
    let mesh_shape = input.mesh_shape.min(UVec3::splat(MAX_BINARY_MESH_EXTENT));
    let shape = RuntimeShape::<u32, 3>::new(mesh_shape.to_array());

    let resampled;
    let voxels: &[WorldVoxel<I>] = if input.data_shape != mesh_shape {
        let data_shape = RuntimeShape::<u32, 3>::new(input.data_shape.to_array());
        resampled = resample_voxels_nearest(&input.voxels, &data_shape, &shape);
        &resampled
    } else {
        &input.voxels
    };

    let texture_scale = (1u32 << input.lod_level) as f32;
    binary_chunk_mesh(
        voxels,
        &shape,
        &input.texture_index_mapper,
        &input.materials,
        &input.material_slots,
        texture_scale,
        if mesh_shape == input.data_shape && mesh_shape == UVec3::splat(PADDED_CHUNK_SIZE)
        {
            input.lowered_tops.as_deref().unwrap_or_default()
        } else {
            &[]
        },
    )
}

/// The most voxels along an axis that [`binary_chunk_mesh`] meshes. It keeps
/// each column of voxels as the bits of a `u64`.
pub(crate) const MAX_BINARY_MESH_EXTENT: u32 = u64::BITS;

/// One of the six directions a face of a voxel can face.
///
/// The mesher stores the faces of a direction in layers across its normal
/// axis, with u along the rows of a layer and v across them. Quads of a
/// direction keep their corners in the order: least u and v, most u, most v,
/// and most u and v.
struct FaceDirection {
    /// The axes of the normal, u and v.
    axes: [usize; 3],
    /// Whether the face looks towards the positive end of its normal axis.
    positive: bool,
    /// Corners 0, 1 and 2 wind counter-clockwise from the front when this
    /// flag is set.
    counter_clockwise: bool,
    /// Whether the texture runs against u. The texture always runs against v,
    /// so that it stands upright on the side faces.
    texture_against_u: bool,
}

/// The six face directions, in the order the mesher adds their quads: -x, -y,
/// -z, +x, +y and +z.
///
/// Side faces have y as v. Seen from in front, each side face shows its
/// texture upright and unmirrored.
const FACE_DIRECTIONS: [FaceDirection; 6] = [
    FaceDirection {
        axes: [0, 2, 1],
        positive: false,
        counter_clockwise: true,
        texture_against_u: false,
    },
    FaceDirection {
        axes: [1, 2, 0],
        positive: false,
        counter_clockwise: false,
        texture_against_u: true,
    },
    FaceDirection {
        axes: [2, 0, 1],
        positive: false,
        counter_clockwise: false,
        texture_against_u: true,
    },
    FaceDirection {
        axes: [0, 2, 1],
        positive: true,
        counter_clockwise: false,
        texture_against_u: true,
    },
    FaceDirection {
        axes: [1, 2, 0],
        positive: true,
        counter_clockwise: true,
        texture_against_u: false,
    },
    FaceDirection {
        axes: [2, 0, 1],
        positive: true,
        counter_clockwise: true,
        texture_against_u: false,
    },
];

/// What every quad facing one direction shares in one chunk mesh, worked out
/// once per chunk.
struct FaceNumbers {
    direction: &'static FaceDirection,
    /// The vertex normal.
    normal: [f32; 3],
    /// The size of a voxel along u and v, in the mesh.
    voxel_size_uv: [f32; 2],
}

impl FaceNumbers {
    /// The numbers of the six directions, in the order of [`FACE_DIRECTIONS`],
    /// for voxels of `voxel_size`.
    fn of_chunk(voxel_size: [f32; 3]) -> [FaceNumbers; 6] {
        std::array::from_fn(|face| {
            let direction = &FACE_DIRECTIONS[face];
            let [normal_axis, u_axis, v_axis] = direction.axes;
            let mut normal = [0.0; 3];
            normal[normal_axis] = if direction.positive { 1.0 } else { -1.0 };
            FaceNumbers {
                direction,
                normal,
                voxel_size_uv: [voxel_size[u_axis], voxel_size[v_axis]],
            }
        })
    }
}

/// A rectangle of faces of one direction: the voxel of its first face, and its
/// width along u and height along v, in faces.
struct Quad {
    minimum: [u32; 3],
    width: u32,
    height: u32,
}

impl Quad {
    /// Returns the corner with the least u and v on the padded grid.
    fn first_corner(&self, face: &FaceDirection) -> [u32; 3] {
        let normal = face.axes[0];
        let mut first = self.minimum;
        first[normal] += u32::from(face.positive);
        first
    }
}

/// Marks the corners of all face groups on one grid.
///
/// A long edge must meet every shorter edge at a shared vertex. Otherwise
/// rasterisation can round the edges apart and leave a gap between them.
struct CornerGrid {
    shape: [u32; 3],
    /// Each stride counts the bits between neighbours along one axis.
    strides: [usize; 3],
    columns: Vec<u64>,
}

impl CornerGrid {
    /// Reuses the opacity columns once the mesher has merged all faces.
    fn new(shape: [u32; 3], mut columns: Vec<u64>) -> Self {
        columns.fill(0);
        Self {
            shape,
            strides: [64, 64 * shape[0] as usize, 1],
            columns,
        }
    }

    fn bit_index(&self, [x, y, z]: [u32; 3]) -> usize {
        x as usize * self.strides[0] + y as usize * self.strides[1] + z as usize
    }

    fn record(&mut self, quad: &Quad, face: &FaceDirection) {
        let [_, u, v] = face.axes;
        let first = self.bit_index(quad.first_corner(face));
        let width = self.strides[u] * quad.width as usize;
        let height = self.strides[v] * quad.height as usize;
        for bit in [first, first + width, first + height, first + width + height] {
            self.columns[bit / 64] |= 1 << (bit % 64);
        }
    }

    /// Returns the cuts on the two sides of each half of a rectangle.
    fn cuts(&self, quad: &Quad, face: &FaceDirection) -> [[u64; 2]; 2] {
        let [_, u, v] = face.axes;
        let first = quad.first_corner(face);
        let mut across_u = first;
        let mut across_v = first;
        across_u[u] += quad.width;
        across_v[v] += quad.height;
        [
            [
                self.along(first, u, quad.width),
                self.along(first, v, quad.height),
            ],
            [
                self.along(across_v, u, quad.width),
                self.along(across_u, v, quad.height),
            ],
        ]
    }

    /// Returns the corners strictly between the endpoints of an edge.
    fn along(&self, start: [u32; 3], axis: usize, length: u32) -> u64 {
        if length == 1 {
            return 0;
        }
        let lo = start[axis];
        let hi = lo + length;
        let interior = (1u64 << hi) - (2u64 << lo);
        // Neighbours mesh independently. Both sides of a chunk boundary
        // need a vertex at every voxel even when one side is completely flat.
        let border = |i: usize| start[i] == 1 || start[i] == self.shape[i] - 1;
        if border((axis + 1) % 3) || border((axis + 2) % 3) {
            return interior;
        }
        let mut bit = self.bit_index(start);
        // A z edge lies entirely within one column.
        if axis == 2 {
            return self.columns[bit / 64] & interior;
        }
        let mut cuts = 0;
        for at in lo + 1..hi {
            bit += self.strides[axis];
            cuts |= ((self.columns[bit / 64] >> (bit % 64)) & 1) << at;
        }
        cuts
    }
}

/// The column bit sets of the translucent voxels of a chunk, kept only in a
/// world with translucent materials. Bit z of the column at x + y * size_x
/// stands for voxel (x, y, z), as in the opaque columns.
struct TranslucentColumns {
    /// Where the voxel is translucent.
    translucent: Vec<u64>,
    /// Where the voxel darkens the faces around it with ambient occlusion.
    /// Opaque voxels always do.
    casters: Vec<u64>,
    /// Where the voxel is translucent and hides the faces between two voxels
    /// of its material. The mesher compares materials only where two such
    /// voxels meet.
    hidden: Vec<u64>,
    /// Where the voxel is translucent and shows its back faces.
    back: Vec<u64>,
    /// Whether any bit of `back` is set, so that the chunk has rows of back
    /// faces to fill.
    any_back: bool,
}

/// What decides how a face looks, and whether it merges with the faces next
/// to it.
#[derive(Clone, Copy)]
struct FaceLook<I> {
    /// Which of the 3×3 voxels around the voxel in front of the face cast
    /// ambient occlusion: bit 3 * (b + 1) + a + 1 for the voxel a along u and
    /// b along v from it. It is 0 for a face that takes no ambient occlusion.
    casters_around: u16,
    voxel: WorldVoxel<I>,
    group: FaceGroup,
    /// Trim from the top and bottom in level-0 voxels. A horizontal
    /// face uses only the top trim, including its reverse side.
    trim: [u16; 2],
    /// Whether the face stays a quad of its own, as blended faces do.
    alone: bool,
}

impl<I: PartialEq> PartialEq for FaceLook<I> {
    /// Two faces look the same when they have the same voxel and the same
    /// casters around them, unless their faces stay alone.
    fn eq(&self, other: &Self) -> bool {
        self.casters_around == other.casters_around
            && self.voxel == other.voxel
            && self.trim == other.trim
            && !self.alone
    }
}

/// Meshes `voxels`, finding the visible faces with bitwise operations on columns
/// of voxels. `shape` is at most [`MAX_BINARY_MESH_EXTENT`] voxels along each
/// axis. Texture coordinates advance by `texture_scale` per voxel.
///
/// Neighbouring faces merge into one quad when they have the same material and
/// the same ambient occlusion casters among the eight voxels around the voxel
/// in front of them. Their ambient occlusion is then the same, so the mesh
/// looks as if each face were a quad of its own. Blended faces never merge,
/// since a sort by the centre of each triangle needs them one voxel side at a
/// time.
///
/// # Column bit sets
///
/// Each column of voxels along z is the bits of a `u64`. A world whose
/// materials are all opaque keeps one bit set, of the opaque voxels, which
/// also stands for the voxels that cast ambient occlusion. Its meshes come out
/// as they did before translucent materials existed. A world with translucent
/// materials keeps the three bit sets of [`TranslucentColumns`] beside it, and
/// looks each material up once per run of that material.
///
/// A face shows where its voxel is solid and the voxel in front isn't opaque.
/// The face is hidden again where both voxels are translucent, hide their
/// inner faces, and hold the same material. Only those pairs of voxels are
/// compared, so a world with no such material compares none.
///
/// # Back faces
///
/// A back face is meshed as a face of the voxel in front, which is air or
/// `Unset`, turned towards the translucent voxel. It lies in the rows of that
/// layer and takes its ambient occlusion from the layer of the translucent
/// voxel, so the same merging and corners serve it. Back faces fill rows of
/// their own, which a chunk without them never allocates.
pub(crate) fn binary_chunk_mesh<I: Copy + Eq + Hash>(
    voxels: &[WorldVoxel<I>],
    shape: &RuntimeShape<u32, 3>,
    texture_index_mapper: &TextureIndexMapperFn<I>,
    materials: &MeshingMaterials<I>,
    material_slots: &MaterialSlots<I>,
    texture_scale: f32,
    lowered_tops: &[(u16, u16)],
) -> ChunkMeshes {
    let extents = shape.as_array().map(|extent| extent as usize);
    let [size_x, size_y, size_z] = extents;
    // Faces are made only for the voxels inside the padding.
    if size_x < 3 || size_y < 3 || size_z < 3 {
        return MeshBuffers::new(0, 0, shape, texture_scale)
            .into_mesh()
            .into();
    }
    let layer_size = size_x * size_y;

    // Bit z of the column at x + y * size_x is set where voxel (x, y, z) is
    // opaque.
    let mut opaque = vec![0u64; layer_size];
    let mut lookup = materials.table().map(MaterialTable::lookup);
    let translucent = match &mut lookup {
        None => {
            for (z, layer) in voxels.chunks_exact(layer_size).enumerate() {
                for (column, voxel) in opaque.iter_mut().zip(layer) {
                    *column |= (voxel.is_solid() as u64) << z;
                }
            }
            None
        }
        Some(lookup) => {
            let mut columns = TranslucentColumns {
                translucent: vec![0u64; layer_size],
                casters: vec![0u64; layer_size],
                hidden: vec![0u64; layer_size],
                back: vec![0u64; layer_size],
                any_back: false,
            };
            for (z, layer) in voxels.chunks_exact(layer_size).enumerate() {
                for (column, voxel) in layer.iter().enumerate() {
                    let WorldVoxel::Solid(material) = *voxel else {
                        continue;
                    };
                    let properties = lookup.get(material);
                    let bit = 1u64 << z;
                    match properties.seen {
                        Seen::Opaque => opaque[column] |= bit,
                        Seen::Through(_) => columns.translucent[column] |= bit,
                    }
                    if properties.casts_ao() {
                        columns.casters[column] |= bit;
                    }
                    if properties.hides_inner_faces() {
                        columns.hidden[column] |= bit;
                    }
                    if properties.shows_back_faces() {
                        columns.back[column] |= bit;
                        columns.any_back = true;
                    }
                }
            }
            Some(columns)
        }
    };
    let interior_z = ((1u64 << (size_z - 1)) - 1) & !1;
    let column = |x: usize, y: usize| opaque[x + y * size_x];
    let casters = translucent
        .as_ref()
        .map_or(&opaque, |translucent| &translucent.casters);
    let caster_column = |x: usize, y: usize| casters[x + y * size_x];
    // Which of the 3×3 voxels centred on the voxel at u and v of `layer` across
    // `normal_axis` cast ambient occlusion: bit 3 * (b + 1) + a + 1 for the
    // voxel a along u and b along v from it. The centre voxel never darkens
    // its own face, but a translucent one can cast. Two faces whose front
    // voxels differ in that would merge into a quad whose ambient occlusion
    // changes across it, so the centre bit is kept too.
    let casters_around = |normal_axis: usize, layer: usize, u: usize, v: usize| {
        let three = |x, y| (caster_column(x, y) >> (u - 1)) as u16 & 0b111;
        let one = |x, y| (caster_column(x, y) >> layer) as u16 & 1;
        match normal_axis {
            0 => three(layer, v - 1) | three(layer, v) << 3 | three(layer, v + 1) << 6,
            1 => three(v - 1, layer) | three(v, layer) << 3 | three(v + 1, layer) << 6,
            _ => {
                one(u - 1, v - 1)
                    | one(u, v - 1) << 1
                    | one(u + 1, v - 1) << 2
                    | one(u - 1, v) << 3
                    | one(u, v) << 4
                    | one(u + 1, v) << 5
                    | one(u - 1, v + 1) << 6
                    | one(u, v + 1) << 7
                    | one(u + 1, v + 1) << 8
            }
        }
    };

    // Bit u of face_rows[face][layer * row_counts[face] + v] is set where the
    // voxel at `layer` along the normal, u and v has a visible face facing
    // `FACE_DIRECTIONS[face]`, and bit v of row_masks[face][layer] where that
    // row has any.
    let row_counts = FACE_DIRECTIONS.map(|direction| extents[direction.axes[2]]);
    let mut face_rows: [Vec<u64>; 6] = std::array::from_fn(|face| {
        vec![0; extents[FACE_DIRECTIONS[face].axes[0]] * row_counts[face]]
    });
    let mut row_masks = [[0u64; MAX_BINARY_MESH_EXTENT as usize]; 6];
    // The back faces, in rows laid out as `face_rows` and `row_masks`. A back
    // face lies in the layer of the voxel in front of its face, and faces the
    // other way. The rows stay empty in a chunk without back faces.
    let any_back = translucent.as_ref().is_some_and(|columns| columns.any_back);
    let mut back_rows: [Vec<u64>; 6] = std::array::from_fn(|face| {
        if any_back {
            vec![0; face_rows[face].len()]
        } else {
            Vec::new()
        }
    });
    let mut back_masks = [[0u64; MAX_BINARY_MESH_EXTENT as usize]; 6];
    for y in 1..size_y - 1 {
        for x in 1..size_x - 1 {
            let [neg_x, neg_y, neg_z, pos_x, pos_y, pos_z] = match &translucent {
                None => {
                    let solid = column(x, y) & interior_z;
                    [
                        solid & !column(x - 1, y),
                        solid & !column(x, y - 1),
                        solid & !(column(x, y) << 1),
                        solid & !column(x + 1, y),
                        solid & !column(x, y + 1),
                        solid & !(column(x, y) >> 1),
                    ]
                }
                Some(translucent) => {
                    let at = x + y * size_x;
                    let solid = (column(x, y) | translucent.translucent[at]) & interior_z;
                    let hidden_column =
                        |x: usize, y: usize| translucent.hidden[x + y * size_x];
                    let hidden = hidden_column(x, y) & interior_z;
                    // The bits of `candidates` where voxel z of this column
                    // holds the same voxel as the one `step` further on in
                    // `voxels`.
                    let same = |candidates: u64, step: isize| {
                        set_bits(candidates)
                            .filter(|z| {
                                let index = at + z * layer_size;
                                voxels[index] == voxels[index.wrapping_add_signed(step)]
                            })
                            .fold(0, |bits, z| bits | 1 << z)
                    };
                    let (step_x, step_y, step_z) =
                        (1, size_x as isize, layer_size as isize);
                    [
                        solid
                            & !column(x - 1, y)
                            & !same(hidden & hidden_column(x - 1, y), -step_x),
                        solid
                            & !column(x, y - 1)
                            & !same(hidden & hidden_column(x, y - 1), -step_y),
                        solid
                            & !(column(x, y) << 1)
                            & !same(hidden & hidden_column(x, y) << 1, -step_z),
                        solid
                            & !column(x + 1, y)
                            & !same(hidden & hidden_column(x + 1, y), step_x),
                        solid
                            & !column(x, y + 1)
                            & !same(hidden & hidden_column(x, y + 1), step_y),
                        solid
                            & !(column(x, y) >> 1)
                            & !same(hidden & hidden_column(x, y) >> 1, step_z),
                    ]
                }
            };
            for (face, bits) in [(0, neg_x), (3, pos_x)] {
                face_rows[face][x * size_y + y] = bits;
                row_masks[face][x] |= ((bits != 0) as u64) << y;
            }
            for (face, bits) in [(1, neg_y), (4, pos_y)] {
                face_rows[face][y * size_x + x] = bits;
                row_masks[face][y] |= ((bits != 0) as u64) << x;
            }
            // These faces lie across the columns.
            for (face, bits) in [(2, neg_z), (5, pos_z)] {
                for z in set_bits(bits) {
                    face_rows[face][z * size_y + y] |= 1 << x;
                    row_masks[face][z] |= 1 << y;
                }
            }

            let Some(translucent) = translucent.as_ref().filter(|_| any_back) else {
                continue;
            };
            let back = translucent.back[x + y * size_x];
            if back == 0 {
                continue;
            }
            // Where voxel z of the column at x and y is air or `Unset`. A face
            // shows its back only there: beside another translucent material,
            // the face of that material covers the square from that side.
            let open = |x: usize, y: usize| {
                let at = x + y * size_x;
                !(opaque[at] | translucent.translucent[at])
            };
            // The back face of a face towards -x faces +x, and lies in the
            // layer before the voxel. Each pair below goes the same way along
            // its axis.
            for (face, bits, layer) in [
                (3, back & neg_x & open(x - 1, y), x - 1),
                (0, back & pos_x & open(x + 1, y), x + 1),
            ] {
                back_rows[face][layer * size_y + y] |= bits;
                back_masks[face][layer] |= ((bits != 0) as u64) << y;
            }
            for (face, bits, layer) in [
                (4, back & neg_y & open(x, y - 1), y - 1),
                (1, back & pos_y & open(x, y + 1), y + 1),
            ] {
                back_rows[face][layer * size_x + x] |= bits;
                back_masks[face][layer] |= ((bits != 0) as u64) << x;
            }
            let open_z = open(x, y);
            for (face, bits, step) in [
                (5, back & neg_z & open_z << 1, -1),
                (2, back & pos_z & open_z >> 1, 1),
            ] {
                for z in set_bits(bits) {
                    let layer = z.wrapping_add_signed(step);
                    back_rows[face][layer * size_y + y] |= 1 << x;
                    back_masks[face][layer] |= 1 << y;
                }
            }
        }
    }

    // Only chunks with a partial liquid surface need the extra grid. Keep
    // the padding too, so both sides of a chunk boundary agree about steps.
    // A solid voxel placed on top still hides the liquid's top as before.
    let mut drops = Vec::new();
    if let Some(columns) = translucent.as_ref().filter(|_| !lowered_tops.is_empty()) {
        drops.resize(voxels.len(), 0u16);
        for &(index, drop) in lowered_tops {
            let at = usize::from(index);
            let y = at / size_x % size_y;
            if at < voxels.len()
                && y > 0
                && y + 1 < size_y
                && f32::from(drop) < texture_scale
                && columns.translucent[at % layer_size] & (1 << (at / layer_size)) != 0
                && !voxels[at + size_x].is_solid()
            {
                drops[at] = drop;
            }
        }
    }

    let strides = [1, size_x, layer_size];
    let row_length = size_x.max(size_y).max(size_z);
    // How the face at u and v of a layer looks, stored at u + v * row_length.
    let unset = FaceLook {
        casters_around: 0,
        trim: [0; 2],
        voxel: WorldVoxel::Unset,
        group: FaceGroup::OPAQUE,
        alone: false,
    };
    let mut looks = vec![unset; row_length * row_length];
    // Each quad with its direction, its look and whether it is a back face.
    let mut quads = Vec::new();
    for (face, direction) in FACE_DIRECTIONS.iter().enumerate() {
        let [normal_axis, u_axis, v_axis] = direction.axes;
        for back in [false, true] {
            let (all_rows, masks) = if back {
                (&mut back_rows[face], &back_masks[face])
            } else {
                (&mut face_rows[face], &row_masks[face])
            };
            let layers = all_rows.chunks_exact_mut(row_counts[face]);
            for ((layer, rows), &row_mask) in layers.enumerate().zip(masks) {
                // A padding layer holds no faces of its own voxels, only back
                // faces, whose front layer is inside. So the front layer of a
                // padding layer is read only where it is inside, and may wrap
                // otherwise.
                let front_layer = if direction.positive {
                    layer + 1
                } else {
                    layer.wrapping_sub(1)
                };
                let voxel_layer = if back { front_layer } else { layer };
                for v in set_bits(row_mask) {
                    for u in set_bits(rows[v]) {
                        let voxel_index = voxel_layer * strides[normal_axis]
                            + u * strides[u_axis]
                            + v * strides[v_axis];
                        let voxel = voxels[voxel_index];
                        let around = || casters_around(normal_axis, front_layer, u, v);
                        looks[u + v * row_length] = match (&mut lookup, voxel) {
                            (Some(lookup), WorldVoxel::Solid(material)) => {
                                let properties = lookup.get(material);
                                let group = FaceGroup::of(properties.drawn);
                                let drop = if normal_axis == 1
                                    && direction.positive == back
                                {
                                    0 // The bottom of the voxel.
                                } else {
                                    drops.get(voxel_index).copied().unwrap_or_default()
                                };
                                FaceLook {
                                    trim: [drop, 0],
                                    casters_around: if properties.takes_ao() {
                                        around()
                                    } else {
                                        0
                                    },
                                    voxel,
                                    group,
                                    alone: group.is_blended()
                                        || (normal_axis != 1 && drop != 0),
                                }
                            }
                            _ => FaceLook {
                                trim: [0; 2],
                                casters_around: around(),
                                voxel,
                                group: FaceGroup::OPAQUE,
                                alone: false,
                            },
                        };
                    }
                }
                merge_faces(
                    rows,
                    row_mask,
                    |u, v| looks[u + v * row_length],
                    |u, v, width, height, look| {
                        let mut minimum = [0; 3];
                        minimum[normal_axis] = layer as u32;
                        minimum[u_axis] = u as u32;
                        minimum[v_axis] = v as u32;
                        let quad = Quad {
                            minimum,
                            width,
                            height,
                        };
                        quads.push((face, quad, look, back));
                    },
                );
            }
        }
    }

    // Two adjoining liquid voxels can now end at different heights
    // within the same layer. The ordinary face masks hide their shared
    // wall. Add just the exposed strip, owned by the taller voxel.
    if let Some(table) = materials.table().filter(|_| !drops.is_empty()) {
        for &(index, _) in lowered_tops {
            let low = usize::from(index);
            let Some(&lower) = drops.get(low) else {
                continue;
            };
            if lower == 0 {
                continue;
            }
            let WorldVoxel::Solid(material) = voxels[low] else {
                continue;
            };
            let properties = table.get(material);
            if !properties.hides_inner_faces() {
                continue;
            }
            let p = [low % size_x, low / size_x % size_y, low / layer_size];
            for face in [0, 2, 3, 5] {
                let direction = &FACE_DIRECTIONS[face];
                let axis = direction.axes[0];
                let mut high = p;
                high[axis] = if direction.positive {
                    high[axis].wrapping_sub(1)
                } else {
                    high[axis] + 1
                };
                if !(1..size_x - 1).contains(&high[0])
                    || !(1..size_z - 1).contains(&high[2])
                {
                    continue;
                }
                let at = high[0] + high[1] * size_x + high[2] * layer_size;
                if voxels[at] != voxels[low] || drops[at] >= lower {
                    continue;
                }
                let look = FaceLook {
                    casters_around: 0,
                    voxel: voxels[at],
                    group: FaceGroup::of(properties.drawn),
                    trim: [drops[at], texture_scale as u16 - lower],
                    alone: true,
                };
                let quad = |cell: [usize; 3]| Quad {
                    minimum: cell.map(|c| c as u32),
                    width: 1,
                    height: 1,
                };
                quads.push((face, quad(high), look, false));
                if properties.shows_back_faces() {
                    quads.push(((face + 3) % 6, quad(p), look, true));
                }
            }
        }
    }

    let faces = FaceNumbers::of_chunk(voxel_size_from_shape(shape));
    let mut corners = CornerGrid::new(shape.as_array(), opaque);
    for (face, quad, _, _) in &quads {
        corners.record(quad, faces[*face].direction);
    }

    // Count the extra vertices before allocating the attribute buffers.
    // Only merged rectangles can have an interior vertex on an edge.
    let mut sizes = vec![(0, 0); FaceGroup::MULTIPLIED.index() + 1];
    let mut cuts = Vec::new();
    for (face, quad, look, _) in &quads {
        let at = look.group.index();
        if at >= sizes.len() {
            sizes.resize(at + 1, (0, 0));
        }
        let (count, extra) = &mut sizes[at];
        *count += 1;
        if quad.width > 1 || quad.height > 1 {
            let edges = corners.cuts(quad, faces[*face].direction);
            *extra += edges
                .iter()
                .flatten()
                .map(|bits| bits.count_ones() as usize)
                .sum::<usize>();
            cuts.push(edges);
        }
    }
    // The mesh buffers can reuse the space that held the face masks and corners.
    drop((corners, looks, face_rows, back_rows, translucent, drops));
    let mut buffers: Vec<Option<MeshBuffers>> = sizes
        .into_iter()
        .enumerate()
        .map(|(group, (count, extra))| {
            (group == FaceGroup::OPAQUE.index() || count > 0)
                .then(|| MeshBuffers::new(count, extra, shape, texture_scale))
        })
        .collect();
    let mut cuts = cuts.into_iter();
    for (face, quad, look, back) in quads {
        let edges = if quad.width > 1 || quad.height > 1 {
            cuts.next().unwrap()
        } else {
            [[0; 2]; 2]
        };
        let (mut material_type, slot) = match look.voxel {
            WorldVoxel::Solid(mt) => (texture_index_mapper(mt), material_slots.slot(mt)),
            _ => ([0, 0, 0], 0),
        };
        // A shader picks the texture layer by the normal. The back face of the
        // top faces down, so the layers of the top and the bottom swap for it
        // to show the top.
        if back {
            material_type.swap(0, 2);
        }
        let casts = |bit: u16| look.casters_around >> bit & 1 == 1;
        // Around the voxel in front, starting at the one before it along u and
        // going round towards the one before it along v.
        let ao = side_aos([
            casts(3),
            casts(0),
            casts(1),
            casts(2),
            casts(5),
            casts(8),
            casts(7),
            casts(6),
        ]);
        if let Some(buffers) = &mut buffers[look.group.index()] {
            buffers.push_quad(
                &faces[face],
                &quad,
                ao.map(|ao| pack_slot_and_ao(slot, ao)),
                material_type,
                look.trim,
                edges,
            );
        }
    }
    let mut meshes = ChunkMeshes::default();
    for (group, buffers) in buffers.into_iter().enumerate() {
        if let Some(buffers) = buffers {
            meshes.insert(FaceGroup(group as u32), buffers.into_mesh());
        }
    }
    meshes
}

/// The indices of the set bits of `bits`, lowest first.
fn set_bits(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (bits != 0).then(|| {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            bit
        })
    })
}

/// Merges the faces in `rows` into rectangles of faces that look the same, and
/// clears `rows`.
///
/// Bit u of `rows[v]` is set for the face at u and v, and bit v of `row_mask`
/// is set where `rows[v]` has any face. `looks` returns what decides how a face
/// looks. Calls `merged` for each rectangle with the u and v of its first face,
/// its width along u, its height along v, and what `looks` returned for it.
fn merge_faces<L: PartialEq>(
    rows: &mut [u64],
    row_mask: u64,
    looks: impl Fn(usize, usize) -> L,
    mut merged: impl FnMut(usize, usize, u32, u32, L),
) {
    for v in set_bits(row_mask) {
        while rows[v] != 0 {
            let u = rows[v].trailing_zeros() as usize;
            let first = looks(u, v);
            let run = (rows[v] >> u).trailing_ones() as usize;
            let width = (1..run)
                .find(|&offset| looks(u + offset, v) != first)
                .unwrap_or(run);
            let span = (u64::MAX >> (u64::BITS as usize - width)) << u;
            let height = 1 + rows[v + 1..]
                .iter()
                .enumerate()
                .take_while(|&(offset, row)| {
                    row & span == span
                        && (u..u + width).all(|u| looks(u, v + 1 + offset) == first)
                })
                .count();
            for row in &mut rows[v..v + height] {
                *row &= !span;
            }
            merged(u, v, width as u32, height as u32, first);
        }
    }
}

/// The vertex attributes and indices of a chunk mesh, added a quad at a time.
struct MeshBuffers {
    voxel_size: [f32; 3],
    texture_scale: f32,
    indices: Vec<u32>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tex_coords: Vec<[f32; 2]>,
    material_types: Vec<[u32; 3]>,
    /// The material slot and ambient occlusion level of each vertex, packed
    /// as [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`] holds them.
    slots_and_ao: Vec<u32>,
}

impl MeshBuffers {
    /// Allocates room for the rectangles and their extra edge vertices.
    /// Each extra vertex splits one triangle in two.
    fn new(
        quad_count: usize,
        extra: usize,
        shape: &RuntimeShape<u32, 3>,
        texture_scale: f32,
    ) -> Self {
        let vertex_count = quad_count * 4 + extra;
        Self {
            voxel_size: voxel_size_from_shape(shape),
            texture_scale,
            indices: Vec::with_capacity(quad_count * 6 + extra * 3),
            positions: Vec::with_capacity(vertex_count),
            normals: Vec::with_capacity(vertex_count),
            tex_coords: Vec::with_capacity(vertex_count),
            material_types: Vec::with_capacity(vertex_count),
            slots_and_ao: Vec::with_capacity(vertex_count),
        }
    }

    /// Converts a grid coordinate to a mesh coordinate. Corners and edge
    /// vertices must round identically wherever two faces meet.
    fn coordinate(&self, axis: usize, at: u32) -> f32 {
        self.voxel_size[axis] * (at as f32 - 1.0) + 1.0
    }

    /// Adds the corners of a rectangle before any vertices along its edges.
    fn push_quad(
        &mut self,
        face: &FaceNumbers,
        quad: &Quad,
        packed: [u32; 4],
        material_type: [u32; 3],
        trim: [u16; 2],
        cuts: [[u64; 2]; 2],
    ) {
        let direction = face.direction;
        let [normal_axis, u_axis, v_axis] = direction.axes;
        let first = quad.first_corner(direction);
        let [top, bottom] = trim.map(|n| f32::from(n) / self.texture_scale);
        let mut low = std::array::from_fn(|axis| self.coordinate(axis, first[axis]));
        let mut high = low;
        high[v_axis] = self.coordinate(v_axis, first[v_axis] + quad.height);
        low[1] += if normal_axis == 1 { -top } else { bottom };
        high[1] -= top;
        let u_end = self.coordinate(u_axis, first[u_axis] + quad.width);
        let at_end = |mut position: [f32; 3]| {
            position[u_axis] = u_end;
            position
        };
        self.positions
            .extend_from_slice(&[low, at_end(low), high, at_end(high)]);

        self.normals.extend([face.normal; 4]);

        let (width, height) = (quad.width as f32, quad.height as f32);
        let [voxel_u, voxel_v] = face.voxel_size_uv;
        // Rounds as the length of the quad divided by its faces does, so that
        // the meshes keep every bit.
        let u_scale = voxel_u * width / quad.width.max(1) as f32;
        let v_scale = voxel_v * height / quad.height.max(1) as f32;
        let (u_low, u_high) = if direction.texture_against_u {
            (width, 0.0)
        } else {
            (0.0, width)
        };
        let scale = |u: f32, v: f32| {
            [
                u * u_scale * self.texture_scale,
                v * v_scale * self.texture_scale,
            ]
        };
        let (low, high) = if normal_axis == 1 {
            (height, 0.0)
        } else {
            (height - bottom, top)
        };
        self.tex_coords.extend([
            scale(u_low, low),
            scale(u_high, low),
            scale(u_low, high),
            scale(u_high, high),
        ]);

        self.material_types
            .extend(std::iter::repeat_n(material_type, 4));
        self.slots_and_ao.extend(packed);
        if cuts == [[0; 2]; 2] {
            let start = self.positions.len() as u32 - 4;
            self.indices
                .extend_from_slice(&if direction.counter_clockwise {
                    [start, start + 1, start + 2, start + 1, start + 3, start + 2]
                } else {
                    [start, start + 2, start + 1, start + 1, start + 2, start + 3]
                });
        } else {
            self.triangulate(direction, quad, cuts);
        }
    }

    /// Triangulates each half of a rectangle from the diagonal outwards.
    ///
    /// The diagonal runs from corner 1 to corner 2. Each step moves one end
    /// towards the opposite corner along a side of the rectangle. Alternating
    /// sides avoids a fan of thin triangles when both sides have many cuts.
    fn triangulate(&mut self, face: &FaceDirection, quad: &Quad, cuts: [[u64; 2]; 2]) {
        let start = self.positions.len() as u32 - 4;
        let [_, u, v] = face.axes;
        let triangle = |a, b, c| {
            if face.counter_clockwise {
                [a, b, c]
            } else {
                [a, c, b]
            }
        };
        for ((origin, ends), mut cuts) in [(0, [1, 2]), (3, [2, 1])].into_iter().zip(cuts)
        {
            let centre = start + origin as u32;
            let mut edge = ends.map(|i| start + i as u32);
            while cuts != [0, 0] {
                for side in 0..2 {
                    let bits = cuts[side];
                    if bits == 0 {
                        continue;
                    }
                    let at = if origin == 0 {
                        63 - bits.leading_zeros()
                    } else {
                        bits.trailing_zeros()
                    };
                    cuts[side] ^= 1 << at;
                    let axis = [u, v][side];
                    let end = ends[side];
                    let length = [quad.width, quad.height][side];
                    let from = quad.minimum[axis] + if origin == 0 { 0 } else { length };
                    let fraction = at.abs_diff(from) as f32 / length as f32;
                    let next =
                        self.edge_vertex(centre, start + end as u32, axis, at, fraction);
                    self.indices.extend(triangle(edge[0], edge[1], next));
                    edge[side] = next;
                }
            }
            let [a, b] = edge;
            self.indices.extend(if origin == 0 {
                triangle(centre, a, b)
            } else {
                triangle(b, centre, a)
            });
        }
    }

    /// Adds a vertex on a merged edge at grid coordinate `at`.
    fn edge_vertex(
        &mut self,
        from: u32,
        to: u32,
        axis: usize,
        at: u32,
        fraction: f32,
    ) -> u32 {
        let (from, to) = (from as usize, to as usize);
        let index = self.positions.len() as u32;
        let mut position = self.positions[from];
        position[axis] = self.coordinate(axis, at);
        self.positions.push(position);
        let uv =
            Vec2::from(self.tex_coords[from]).lerp(self.tex_coords[to].into(), fraction);
        self.tex_coords.push(uv.to_array());
        self.normals.push(self.normals[from]);
        self.material_types.push(self.material_types[from]);
        // Ambient occlusion is constant along any axis the mesher merged.
        debug_assert_eq!(self.slots_and_ao[from], self.slots_and_ao[to]);
        self.slots_and_ao.push(self.slots_and_ao[from]);
        index
    }

    fn into_mesh(self) -> Mesh {
        let mut render_mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );

        render_mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            VertexAttributeValues::Float32x3(self.positions),
        );
        render_mesh.insert_attribute(
            Mesh::ATTRIBUTE_NORMAL,
            VertexAttributeValues::Float32x3(self.normals),
        );
        render_mesh.insert_attribute(
            Mesh::ATTRIBUTE_UV_0,
            VertexAttributeValues::Float32x2(self.tex_coords),
        );
        render_mesh.insert_attribute(
            ATTRIBUTE_TEX_INDEX,
            VertexAttributeValues::Uint32x3(self.material_types),
        );
        render_mesh.insert_attribute(
            ATTRIBUTE_MATERIAL_SLOT_AND_AO,
            VertexAttributeValues::Uint32(self.slots_and_ao),
        );
        render_mesh.insert_indices(Indices::U32(self.indices));

        render_mesh
    }
}

/// Multiplies the texture coordinates of the mesh by `factor`. Does nothing to
/// a mesh without any, or when the factor is one.
pub fn scale_texture_coordinates(mesh: &mut Mesh, factor: f32) {
    if factor == 1.0 {
        return;
    }
    if let Some(VertexAttributeValues::Float32x2(coordinates)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)
    {
        for coordinate in coordinates.iter_mut() {
            coordinate[0] *= factor;
            coordinate[1] *= factor;
        }
    }
}

/// The value of [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`] for a corner in the
/// material slot `slot` with the ambient occlusion level `ao`, from 0 to 3.
fn pack_slot_and_ao(slot: u32, ao: u32) -> u32 {
    slot << 2 | ao
}

#[inline]
fn map_nearest_1d(mesh_i: u32, mesh_dim: u32, data_dim: u32) -> u32 {
    let mesh_inner = (mesh_dim.saturating_sub(2)).max(1);
    let data_inner = (data_dim.saturating_sub(2)).max(1);

    if mesh_inner == data_inner {
        return mesh_i;
    }

    // Keep padded bounds aligned so that resampling never erodes the outermost voxels.
    if mesh_i == 0 {
        return 0;
    }
    if mesh_i >= mesh_dim - 1 {
        return data_dim - 1;
    }

    let mesh_steps = (mesh_inner - 1).max(1) as f32;
    let data_steps = (data_inner - 1).max(1) as f32;
    let ratio = data_steps / mesh_steps;
    let inner_idx = (mesh_i - 1) as f32;
    let mapped = (inner_idx * ratio).round();

    (mapped as u32 + 1).min(data_dim - 1)
}

fn resample_voxels_nearest<I: PartialEq + Copy>(
    data_voxels: &[WorldVoxel<I>],
    data_shape: &RuntimeShape<u32, 3>,
    mesh_shape: &RuntimeShape<u32, 3>,
) -> Vec<WorldVoxel<I>>
where
    WorldVoxel<I>: Clone,
{
    let [mx, my, mz] = mesh_shape.as_array();
    let [dx, dy, dz] = data_shape.as_array();

    let mut out = Vec::with_capacity(mesh_shape.size() as usize);

    for lin in 0..mesh_shape.size() {
        let [ix, iy, iz] = mesh_shape.delinearize(lin);
        let sx = map_nearest_1d(ix, mx, dx);
        let sy = map_nearest_1d(iy, my, dy);
        let sz = map_nearest_1d(iz, mz, dz);

        let src_lin = data_shape.linearize([sx, sy, sz]);
        out.push(data_voxels[src_lin as usize]);
    }

    out
}

/// The size of a voxel of the padded `shape` along each axis, in the mesh.
fn voxel_size_from_shape(shape: &RuntimeShape<u32, 3>) -> [f32; 3] {
    let [ex, ey, ez] = shape.as_array();
    let ix = (ex.saturating_sub(2)).max(1);
    let iy = (ey.saturating_sub(2)).max(1);
    let iz = (ez.saturating_sub(2)).max(1);

    [
        CHUNK_SIZE_F / ix as f32,
        CHUNK_SIZE_F / iy as f32,
        CHUNK_SIZE_F / iz as f32,
    ]
}

fn ao_value(side1: bool, corner: bool, side2: bool) -> u32 {
    match (side1, corner, side2) {
        (true, _, true) => 0,
        (true, true, false) | (false, true, true) => 1,
        (false, false, false) => 3,
        _ => 2,
    }
}

fn side_aos(ns: [bool; 8]) -> [u32; 4] {
    [
        ao_value(ns[0], ns[1], ns[2]),
        ao_value(ns[2], ns[3], ns[4]),
        ao_value(ns[6], ns[7], ns[0]),
        ao_value(ns[4], ns[5], ns[6]),
    ]
}
