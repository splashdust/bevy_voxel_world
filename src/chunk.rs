use bevy::{
    mesh::{Indices, VertexAttributeValues},
    platform::hash::FixedHasher,
    prelude::*,
};
use ndshape::{ConstShape3u32, RuntimeShape, Shape};
use std::{
    fmt,
    hash::{BuildHasher, Hash, Hasher},
    marker::PhantomData,
    sync::{Arc, RwLock},
};

use crate::{
    blended_order::{self, BlendedTriangles, FirstSort, SortCamera},
    generator::MeshLookup,
    grid::{GridId, GridKey},
    material_table::{MaterialLookup, MaterialTable, Seen},
    mesh_cache::WeakMeshMap,
    meshing::{FaceGroup, MaterialSlots, MeshingInput, MeshingMaterials},
    prelude::{
        ChunkMeshingFn, FillHint, LodLevel, RayPassage, TextureIndexMapperFn,
        VoxelWorldConfig,
    },
    streaming_policy::{passages::passages_of, Passages},
    voxel::WorldVoxel,
    voxel_edits::ChunkEdits,
};

/// The length of a chunk edge in voxels.
pub const CHUNK_SIZE_U: u32 = 32;
pub const CHUNK_SIZE_I: i32 = CHUNK_SIZE_U as i32;
pub const CHUNK_SIZE_F: f32 = CHUNK_SIZE_U as f32;

// A chunk with 1-voxel boundary padding.
pub(crate) const PADDED_CHUNK_SIZE: u32 = CHUNK_SIZE_U + 2;

/// `log2(CHUNK_SIZE)`. Chunk and LOD level arithmetic shifts by this instead
/// of dividing, since dividing by a value only known at run time is slow.
const CHUNK_SIZE_SHIFT: i32 = CHUNK_SIZE_U.trailing_zeros() as i32;
const _: () = assert!(CHUNK_SIZE_U.is_power_of_two());

/// The coarsest LOD level a chunk can have. A chunk at this level spans
/// `CHUNK_SIZE << MAX_LOD_LEVEL` voxels on a side.
pub const MAX_LOD_LEVEL: LodLevel = 15;

/// The position of the level-0 chunk that contains a voxel. Rounds down, so
/// voxel -1 is in chunk -1.
pub(crate) fn chunk_containing(voxel_position: IVec3) -> IVec3 {
    voxel_position >> CHUNK_SIZE_SHIFT
}

/// Addresses a chunk of a voxel world: where it is, and at which LOD level.
///
/// A chunk at LOD level 0 spans `CHUNK_SIZE` voxels on a side. A chunk at level
/// `L` spans `CHUNK_SIZE << L` voxels and contains the eight level `L - 1`
/// chunks in that space. `position` is the chunk's minimum corner in level-0
/// chunk units, so for a level-0 chunk it is the plain chunk position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkKey {
    /// The chunk's minimum corner, in level-0 chunks: a multiple of
    /// `1 << lod_level` on every axis.
    pub position: IVec3,
    pub lod_level: LodLevel,
}

impl ChunkKey {
    pub fn new(position: IVec3, lod_level: LodLevel) -> Self {
        debug_assert!(
            lod_level <= MAX_LOD_LEVEL,
            "LOD level {lod_level} is above MAX_LOD_LEVEL"
        );
        debug_assert!(
            position.rem_euclid(IVec3::splat(1 << lod_level)) == IVec3::ZERO,
            "{position} is not the minimum corner of a level {lod_level} chunk"
        );
        Self {
            position,
            lod_level,
        }
    }

    /// The key of the chunk at `lod_level` that contains the voxel at
    /// `voxel_position`.
    pub fn containing(voxel_position: IVec3, lod_level: LodLevel) -> Self {
        // Arithmetic shifts round down, as the chunk grid needs.
        let lod_level_i = lod_level as i32;
        Self {
            position: (voxel_position >> (CHUNK_SIZE_SHIFT + lod_level_i)) << lod_level_i,
            lod_level,
        }
    }

    /// The key of the chunk at `lod_level` that contains the level-0 chunk at
    /// `chunk_position`.
    pub fn containing_chunk(chunk_position: IVec3, lod_level: LodLevel) -> Self {
        let lod_level_i = lod_level as i32;
        Self {
            position: (chunk_position >> lod_level_i) << lod_level_i,
            lod_level,
        }
    }

    /// The key of the chunk one level above this one that contains it.
    pub fn parent(&self) -> Self {
        GridKey::world(*self).parent().key()
    }

    /// The keys of the eight chunks one level below this one that it contains.
    pub fn children(&self) -> impl Iterator<Item = Self> {
        GridKey::world(*self).children().map(|child| child.key())
    }

    /// How many level-0 chunks the chunk spans on a side.
    pub fn extent(&self) -> i32 {
        1 << self.lod_level
    }

    /// How many voxels the chunk spans on a side.
    pub fn voxel_extent(&self) -> i32 {
        CHUNK_SIZE_I << self.lod_level
    }

    /// The voxel at the chunk's minimum corner.
    pub fn min_voxel(&self) -> IVec3 {
        self.position * CHUNK_SIZE_I
    }

    /// The chunk's minimum corner in world coordinates.
    pub fn world_position(&self) -> Vec3 {
        self.position.as_vec3() * CHUNK_SIZE_F
    }

    /// The chunk's centre in world coordinates.
    pub fn centre(&self) -> Vec3 {
        (self.position.as_vec3() + 0.5 * self.extent() as f32) * CHUNK_SIZE_F
    }

    /// Whether the voxel at `voxel_position` is in the chunk.
    pub fn contains_voxel(&self, voxel_position: IVec3) -> bool {
        let offset = voxel_position - self.min_voxel();
        offset.cmpge(IVec3::ZERO).all()
            && offset.cmplt(IVec3::splat(self.voxel_extent())).all()
    }
}

impl fmt::Display for ChunkKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at level {}", self.position, self.lod_level)
    }
}

/// How many chunks there are at each LOD level, so that a lookup by position
/// visits only the levels in use.
pub(crate) struct LevelCounts {
    counts: [usize; MAX_LOD_LEVEL as usize + 1],
    /// Bit `L` is set while level `L` has chunks.
    in_use: u16,
}

impl LevelCounts {
    /// No chunk at any level.
    pub const NONE: Self = Self::new();

    pub const fn new() -> Self {
        Self {
            counts: [0; MAX_LOD_LEVEL as usize + 1],
            in_use: 0,
        }
    }

    pub fn add(&mut self, lod_level: LodLevel) {
        self.counts[lod_level as usize] += 1;
        self.in_use |= 1 << lod_level;
    }

    pub fn remove(&mut self, lod_level: LodLevel) {
        let count = &mut self.counts[lod_level as usize];
        *count -= 1;
        if *count == 0 {
            self.in_use &= !(1 << lod_level);
        }
    }

    /// How many chunks there are at every level together.
    pub fn total(&self) -> usize {
        self.counts.iter().sum()
    }

    /// The levels with chunks, finest first.
    pub fn in_use(&self) -> impl Iterator<Item = LodLevel> {
        let mut bits = self.in_use;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let lod_level = bits.trailing_zeros() as LodLevel;
            bits &= bits - 1;
            Some(lod_level)
        })
    }
}

pub type PaddedChunkShape =
    ConstShape3u32<PADDED_CHUNK_SIZE, PADDED_CHUNK_SIZE, PADDED_CHUNK_SIZE>;

pub type VoxelArray<I> = Arc<[WorldVoxel<I>]>;

/// The spacing in voxels between a chunk's data voxels along each axis.
///
/// It is the extent of a chunk at `lod_level` divided by the interior of its
/// padded data `shape`.
fn sample_spacing(shape: UVec3, lod_level: LodLevel) -> Vec3 {
    let interior = shape.saturating_sub(UVec3::splat(2)).max(UVec3::ONE);
    Vec3::splat((CHUNK_SIZE_I << lod_level) as f32) / interior.as_vec3()
}

/// How many voxels deep the padding of a chunk at `lod_level` is along each axis:
/// the spacing of its data voxels from the padded data `shape`, rounded up.
///
/// It is at most the chunk's voxel extent, so the padding never reaches past the
/// chunks next to it at the same level.
pub(crate) fn padding_depth(shape: UVec3, lod_level: LodLevel) -> IVec3 {
    sample_spacing(shape, lod_level).ceil().as_ivec3()
}

/// The data coordinate, along one axis, of the data voxel that covers the voxel
/// `offset` voxels from a chunk's origin.
///
/// The chunk's data voxels are `scale` voxels apart, and there are `extent` of
/// them along the axis. The covering data voxel is the last one at or before
/// the offset, so in a chunk above level 0 every voxel maps to a data voxel.
/// Returns `None` outside the padded data.
fn data_coordinate(offset: i32, scale: f32, extent: u32) -> Option<u32> {
    if scale <= f32::EPSILON || extent == 0 {
        return None;
    }

    // Data voxel `c` sits at `floor((c - 1) * scale)`, so it covers the offset
    // when `(c - 1) * scale < offset + 1`.
    let chunk_block = ((offset as f32 + 1.0) / scale).ceil();
    if chunk_block < 0.0 || chunk_block >= extent as f32 {
        return None;
    }

    Some(chunk_block as u32)
}

#[derive(Clone, Debug)]
pub enum FillType<I> {
    Empty,
    Mixed,
    Uniform(WorldVoxel<I>),
}

/// This is used to lookup voxel data from spawned chunks. Does not persist after
/// the chunk is despawned.
#[derive(Clone, Debug)]
pub struct ChunkData<I> {
    pub(crate) key: ChunkKey,
    pub(crate) voxels: Option<VoxelArray<I>>,
    pub(crate) voxels_hash: u64,
    /// Sparse (padded cell index, drop in level-0 voxels) pairs. Retained
    /// with the samples for edits and remeshes, separate from light data.
    pub(crate) lowered_tops: Option<Arc<[(u16, u16)]>>,
    pub(crate) is_full: bool,
    pub(crate) is_empty: bool,
    /// Whether every voxel of the chunk, padding included, is opaque. A
    /// translucent voxel holds a material but isn't opaque, so a chunk can be
    /// full without being opaque throughout. The streaming occupancy and the
    /// mesh skip read this, not `is_full`.
    pub(crate) all_opaque: bool,
    /// Whether no voxel of the chunk, padding included, is opaque.
    pub(crate) no_opaque: bool,
    pub(crate) fill_type: FillType<I>,
    pub(crate) entity: Entity,
    pub(crate) has_generated: bool,
    pub(crate) data_shape: UVec3,
    pub(crate) mesh_shape: UVec3,
    /// Which pairs of faces of the chunk its air and translucent voxels join,
    /// for spawning rays. The chunk task works them out in
    /// `ChunkTask::post_voxel`.
    pub(crate) passages: Passages,
}

impl<I: Hash + Copy + PartialEq> ChunkData<I> {
    pub(crate) fn new() -> Self {
        Self {
            key: ChunkKey::new(IVec3::ZERO, 0),
            voxels: None,
            voxels_hash: 0,
            lowered_tops: None,
            is_full: false,
            is_empty: true,
            all_opaque: false,
            no_opaque: true,
            fill_type: FillType::Empty,
            entity: Entity::PLACEHOLDER,
            has_generated: false,
            data_shape: UVec3::splat(PADDED_CHUNK_SIZE),
            mesh_shape: UVec3::splat(PADDED_CHUNK_SIZE),
            passages: Passages::ALL,
        }
    }

    pub(crate) fn with_entity(entity: Entity) -> Self {
        let new = Self::new();
        Self { entity, ..new }
    }

    pub fn data_shape(&self) -> UVec3 {
        self.data_shape
    }

    pub fn mesh_shape(&self) -> UVec3 {
        self.mesh_shape
    }

    /// Hashes the voxels, their shapes and the LOD level. The mesh cache
    /// also accounts for partial liquid cells separately.
    pub(crate) fn generate_hash(&mut self) {
        if let Some(voxels) = &self.voxels {
            let mut hasher = FixedHasher.build_hasher();
            self.key.lod_level.hash(&mut hasher);
            self.data_shape.to_array().hash(&mut hasher);
            self.mesh_shape.to_array().hash(&mut hasher);
            voxels.hash(&mut hasher);
            self.voxels_hash = hasher.finish();
        } else {
            self.voxels_hash = 0;
        }
    }

    /// Returns the hash of a chunk of one voxel throughout, which keys the
    /// mesh cache for such a chunk that is meshed. It covers the voxel, so
    /// every chunk of one material throughout at one level shares a mesh.
    fn uniform_hash(&self) -> u64 {
        let mut hasher = FixedHasher.build_hasher();
        self.key.lod_level.hash(&mut hasher);
        self.data_shape.to_array().hash(&mut hasher);
        self.mesh_shape.to_array().hash(&mut hasher);
        self.fill_voxel().hash(&mut hasher);
        hasher.finish()
    }

    /// Get the voxel at the given position in the chunk.
    ///
    /// The `position` is expressed in chunk-local **data** coordinates, meaning it
    /// indexes directly into the padded `data_shape` associated with this chunk.
    /// Above LOD level 0, or with non-default shapes, these coordinates don't map
    /// 1:1 to world-space voxels. Prefer [`ChunkData::get_voxel_at_world_position`]
    /// when you need to query by a world position.
    pub fn get_voxel(&self, position: UVec3) -> WorldVoxel<I> {
        if let Some(voxels) = &self.voxels {
            let shape = RuntimeShape::<u32, 3>::new(self.data_shape.to_array());
            voxels[shape.linearize(position.to_array()) as usize]
        } else {
            self.fill_voxel()
        }
    }

    /// The voxel everywhere in a chunk that stores no voxels.
    fn fill_voxel(&self) -> WorldVoxel<I> {
        match self.fill_type {
            FillType::Uniform(voxel) => voxel,
            FillType::Empty => WorldVoxel::Unset,
            FillType::Mixed => unreachable!(),
        }
    }

    /// Returns the voxel at the given world-space position, if the position is
    /// within the chunk's padded data.
    ///
    /// The answer is the data voxel covering the position. Above LOD level 0
    /// one data voxel covers several voxels, `1 << L` on a side with the default
    /// shapes, so every voxel it covers gets its value, as the chunk's mesh
    /// shows it.
    pub fn get_voxel_at_world_position(
        &self,
        world_position: IVec3,
    ) -> Option<WorldVoxel<I>> {
        let scale = sample_spacing(self.data_shape, self.key.lod_level);
        let offset = world_position - self.key.min_voxel();

        let chunk_block = match (
            data_coordinate(offset.x, scale.x, self.data_shape.x),
            data_coordinate(offset.y, scale.y, self.data_shape.y),
            data_coordinate(offset.z, scale.z, self.data_shape.z),
        ) {
            (Some(x), Some(y), Some(z)) => UVec3::new(x, y, z),
            _ => return None,
        };

        Some(self.get_voxel(chunk_block))
    }

    /// Returns true if every voxel of the chunk holds a material.
    ///
    /// Translucent voxels hold a material too, so a full chunk of glass or
    /// water can still have faces to draw, and spawning rays see through it.
    pub fn is_full(&self) -> bool {
        self.is_full
    }

    /// Returns true if no voxel of the chunk holds a material. An empty chunk
    /// has no mesh.
    pub fn is_empty(&self) -> bool {
        self.is_empty
    }

    /// The chunk's key: its position and LOD level.
    pub fn key(&self) -> ChunkKey {
        self.key
    }

    /// Returns the position of this chunk, in level-0 chunks.
    pub fn chunk_position(&self) -> IVec3 {
        self.key.position
    }

    /// Returns the LOD level this chunk was generated with.
    pub fn lod_level(&self) -> LodLevel {
        self.key.lod_level
    }

    /// Returns the hash of the voxel payload, if any.
    pub fn voxels_hash(&self) -> u64 {
        self.voxels_hash
    }

    /// Returns a clone of the voxel array, if the chunk stores explicit voxels.
    pub fn voxels_arc(&self) -> Option<VoxelArray<I>> {
        self.voxels.as_ref().map(Arc::clone)
    }

    /// Returns the fill type of the chunk.
    /// This is used to determine the type of content in the chunk.
    ///
    /// - FillType::Empty - The chunk is completely empty
    /// - FillType::Mixed - The chunk contains a mix of different voxels, either different materials or air
    /// - FillType::Uniform(WorldVoxel) - The chunk is full and contains only one type of voxel. The type can be retrieved from contained WorldVoxel
    pub fn get_fill_type(&self) -> &FillType<I> {
        &self.fill_type
    }

    /// Returns the entity of the corresponding Chunk
    pub fn get_entity(&self) -> Entity {
        self.entity
    }

    /// Returns the position of the chunk in world coordinates
    pub fn world_position(&self) -> Vec3 {
        self.key.world_position()
    }

    /// Returns the AABB of the chunk, relative to its world position
    pub fn aabb(&self) -> Aabb3d {
        let min = Vec3::ZERO;
        let max = min + Vec3::splat(self.key.voxel_extent() as f32);
        Aabb3d {
            min: min.into(),
            max: max.into(),
        }
    }

    /// Returns true if the given point is inside the chunk
    /// The point is given in world coordinates
    pub fn encloses_point(&self, point: Vec3) -> bool {
        let local_point = point - self.world_position();
        let aabb = self.aabb();
        let min: Vec3 = aabb.min.into();
        let max: Vec3 = aabb.max.into();
        local_point.x >= min.x
            && local_point.y >= min.y
            && local_point.z >= min.z
            && local_point.x <= max.x
            && local_point.y <= max.y
            && local_point.z <= max.z
    }

    /// Returns true if the given voxel is within the bounds of the chunk
    /// and the voxel data at the given position matches the given voxel
    pub fn has_voxel(&self, voxel_pos: IVec3, voxel: WorldVoxel<I>) -> bool {
        if !self.key.contains_voxel(voxel_pos) {
            return false;
        }
        self.get_voxel_at_world_position(voxel_pos) == Some(voxel)
    }

    /// Returns true if this chunk has been processed by the voxel generation system (typically to generate terrain)
    /// Before generation has happened, voxel data in the chunk is not initialized.
    pub fn has_generated(&self) -> bool {
        self.has_generated
    }

    /// Whether every voxel of the chunk, not counting the padding, is `voxel`.
    /// `Air` and `Unset` count as the same.
    #[cfg(debug_assertions)]
    pub(crate) fn interior_is(&self, voxel: WorldVoxel<I>) -> bool {
        let same = |other: WorldVoxel<I>| {
            if voxel.is_solid() {
                other == voxel
            } else {
                !other.is_solid()
            }
        };
        let Some(voxels) = &self.voxels else {
            return same(self.fill_voxel());
        };
        let shape = self.data_shape;
        let row = shape.x as usize;
        let slab = (shape.x * shape.y) as usize;
        (1..shape.z as usize - 1).all(|z| {
            (1..shape.y as usize - 1).all(|y| {
                let start = z * slab + y * row + 1;
                voxels[start..start + shape.x as usize - 2]
                    .iter()
                    .all(|&other| same(other))
            })
        })
    }
}

impl<I: Hash + Copy + PartialEq> Default for ChunkData<I> {
    fn default() -> Self {
        Self::new()
    }
}

/// A chunk entity of the voxel world `C`. Its chunk state is read through
/// `VoxelWorld::chunk_state`.
#[derive(Component, Clone)]
pub struct Chunk<C> {
    pub(crate) key: ChunkKey,
    /// The grid the chunk belongs to: the world's, or a sub-grid's.
    grid: GridId,
    /// The entity of the sub-grid the chunk belongs to, or `None` for one of
    /// the world's chunks.
    #[cfg(feature = "sub_grids")]
    sub_grid: Option<Entity>,
    pub(crate) entity: Entity,
    pub(crate) data_shape: UVec3,
    pub(crate) mesh_shape: UVec3,
    _marker: PhantomData<C>,
}

impl<C> Chunk<C> {
    pub(crate) fn new(
        key: GridKey,
        entity: Entity,
        data_shape: UVec3,
        mesh_shape: UVec3,
    ) -> Self {
        Self {
            key: key.key(),
            grid: key.grid(),
            #[cfg(feature = "sub_grids")]
            sub_grid: None,
            entity,
            data_shape,
            mesh_shape,
            _marker: PhantomData,
        }
    }

    /// This chunk, as a chunk of the sub-grid whose entity is `sub_grid`.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn of_sub_grid(self, sub_grid: Entity) -> Self {
        Self {
            sub_grid: Some(sub_grid),
            ..self
        }
    }

    /// The chunk's key: its position and LOD level, on its own grid.
    pub fn key(&self) -> ChunkKey {
        self.key
    }

    /// The grid the chunk belongs to: [`Grid::World`] for the world's
    /// chunks, or the sub-grid whose voxels it shows.
    ///
    /// [`key`](Self::key), [`position`](Self::position) and
    /// [`aabb`](Self::aabb) are on this grid, so a sub-grid's chunk can have
    /// the same key as a world chunk somewhere else entirely. Read the
    /// chunk's data through `VoxelWorld::grid(chunk.grid())`.
    ///
    /// [`Grid::World`]: crate::prelude::Grid::World
    #[cfg(feature = "sub_grids")]
    pub fn grid(&self) -> crate::sub_grid::Grid {
        self.sub_grid
            .map_or(crate::sub_grid::Grid::World, crate::sub_grid::Grid::SubGrid)
    }

    /// The chunk's grid key: its grid and its chunk key.
    #[inline]
    pub(crate) fn grid_key(&self) -> GridKey {
        GridKey::new(self.grid, self.key)
    }

    /// The chunk position, in level-0 chunks.
    pub fn position(&self) -> IVec3 {
        self.key.position
    }

    pub fn lod_level(&self) -> LodLevel {
        self.key.lod_level
    }

    pub fn entity(&self) -> Entity {
        self.entity
    }

    pub fn data_shape(&self) -> UVec3 {
        self.data_shape
    }

    pub fn mesh_shape(&self) -> UVec3 {
        self.mesh_shape
    }

    /// The AABB of the chunk, relative to its world position.
    pub fn aabb(&self) -> Aabb3d {
        let min = Vec3::ZERO;
        let max = min + Vec3::splat(self.key.voxel_extent() as f32);
        Aabb3d {
            min: min.into(),
            max: max.into(),
        }
    }
}

/// Reads a chunk's previous voxels at the world positions of a task's data
/// voxels, as [`ChunkData::get_voxel_at_world_position`] would.
struct PreviousVoxels<'a, I> {
    data: &'a ChunkData<I>,
    // For each axis, what each of the task's coordinates along it adds to the
    // previous data's index, or `None` where no previous voxel sits.
    index_parts: [Vec<Option<u32>>; 3],
}

impl<'a, I: Hash + Copy + PartialEq> PreviousVoxels<'a, I> {
    /// `world_coordinates` holds the world coordinates of the task's data
    /// voxels along each axis.
    fn new(data: &'a ChunkData<I>, world_coordinates: &[Vec<i32>; 3]) -> Self {
        let shape = data.data_shape;
        let scale = sample_spacing(shape, data.key.lod_level);
        let origin = data.key.min_voxel();
        let strides = [1, shape.x, shape.x * shape.y];
        let index_parts = std::array::from_fn(|axis| {
            world_coordinates[axis]
                .iter()
                .map(|&world| {
                    data_coordinate(world - origin[axis], scale[axis], shape[axis])
                        .map(|coordinate| coordinate * strides[axis])
                })
                .collect()
        });
        Self { data, index_parts }
    }

    /// The previous voxel at the task's data coordinates `x`, `y` and `z`.
    fn get(&self, x: usize, y: usize, z: usize) -> Option<WorldVoxel<I>> {
        let [xs, ys, zs] = &self.index_parts;
        let index = xs[x]? + ys[y]? + zs[z]?;
        Some(match &self.data.voxels {
            Some(voxels) => voxels[index as usize],
            None => self.data.fill_voxel(),
        })
    }
}

/// Scales a chunk mesh, built as for a level-0 chunk, to the extent of a chunk
/// at `lod_level`.
///
/// A chunk mesh puts the corner of the chunk's first voxel at (1, 1, 1), just
/// inside the padding, and the scaling keeps that corner in place.
fn scale_mesh_to_level(mesh: &mut Mesh, lod_level: LodLevel) {
    if lod_level == 0 {
        return;
    }
    let scale = (1 << lod_level) as f32;
    if let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for position in positions.iter_mut() {
            for coordinate in position.iter_mut() {
                *coordinate = (*coordinate - 1.0) * scale + 1.0;
            }
        }
    }
}

/// What sampling a chunk's data voxels found.
struct Sampled<I> {
    voxels: Vec<WorldVoxel<I>>,
    /// How many voxels are solid.
    filled_count: usize,
    /// How many voxels are opaque.
    opaque_count: usize,
    /// How many voxels inside the padding are opaque.
    interior_opaque: usize,
}

/// Tells a loop over the voxels of a chunk which materials are opaque. The
/// sampling loop reads it, and so does the loop that works out the passages
/// of a chunk.
pub(crate) trait Opacity<I> {
    /// Whether every material is opaque. The loop then counts no opaque
    /// voxels of its own, and takes the count of solid voxels instead.
    const EVERY_MATERIAL: bool;

    fn is_opaque(&mut self, material: I) -> bool;
}

/// The opacity of a world that declares no translucent material.
pub(crate) struct EveryMaterialOpaque;

impl<I> Opacity<I> for EveryMaterialOpaque {
    const EVERY_MATERIAL: bool = true;

    #[inline]
    fn is_opaque(&mut self, _material: I) -> bool {
        true
    }
}

impl<I: Copy + Eq + Hash> Opacity<I> for MaterialLookup<'_, I> {
    const EVERY_MATERIAL: bool = false;

    #[inline]
    fn is_opaque(&mut self, material: I) -> bool {
        self.get(material).seen == Seen::Opaque
    }
}

/// Samples the voxel at every data coordinate of a chunk, x fastest, then y,
/// then z, as the voxels are stored. `voxel_at` gets the world position and
/// the data coordinates of each voxel.
///
/// The loop counts the opaque voxels beside the solid ones. A world with no
/// translucent material passes [`EveryMaterialOpaque`], and its loop counts
/// only the solid voxels.
///
/// The loop runs for every data voxel of every chunk generated, and it calls
/// the voxel lookup of the world each time. So it keeps nothing else: whether
/// a full chunk is one material throughout is worked out afterwards, by
/// [`one_voxel_throughout`], and only for full chunks.
#[inline]
fn sample<I: Copy + PartialEq, O: Opacity<I>>(
    world_coordinates: &[Vec<i32>; 3],
    mut voxel_at: impl FnMut(IVec3, usize, usize, usize) -> WorldVoxel<I>,
    mut opacity: O,
) -> Sampled<I> {
    let [xs, ys, zs] = world_coordinates;
    let mut voxels = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    let mut filled_count = 0;
    let mut opaque_count = 0;
    let mut interior_opaque = 0;
    let interior = |index: usize, length: usize| index > 0 && index + 1 < length;
    for (z_index, &z) in zs.iter().enumerate() {
        for (y_index, &y) in ys.iter().enumerate() {
            let row_start = voxels.len();
            // Where every material is opaque, the solid voxels are the opaque
            // ones, and the loop counts only those.
            let opaque_before = if O::EVERY_MATERIAL {
                filled_count
            } else {
                opaque_count
            };
            for (x_index, &x) in xs.iter().enumerate() {
                let voxel = voxel_at(IVec3::new(x, y, z), x_index, y_index, z_index);
                voxels.push(voxel);
                if let WorldVoxel::Solid(material) = voxel {
                    filled_count += 1;
                    if !O::EVERY_MATERIAL && opacity.is_opaque(material) {
                        opaque_count += 1;
                    }
                }
            }
            // The opaque voxels of an interior row, less the two at its ends,
            // which lie in the padding. Counting a row at a time keeps the
            // loop over the voxels as it is.
            if interior(y_index, ys.len()) && interior(z_index, zs.len()) && xs.len() > 2
            {
                let mut is_opaque = |voxel: WorldVoxel<I>| match voxel {
                    WorldVoxel::Solid(material) => {
                        O::EVERY_MATERIAL || opacity.is_opaque(material)
                    }
                    _ => false,
                };
                let ends = usize::from(is_opaque(voxels[row_start]))
                    + usize::from(is_opaque(voxels[voxels.len() - 1]));
                let opaque_now = if O::EVERY_MATERIAL {
                    filled_count
                } else {
                    opaque_count
                };
                interior_opaque += opaque_now - opaque_before - ends;
            }
        }
    }
    if O::EVERY_MATERIAL {
        opaque_count = filled_count;
    }
    Sampled {
        voxels,
        filled_count,
        opaque_count,
        interior_opaque,
    }
}

/// Returns the voxel that fills all of `voxels`, or `None` when they hold
/// more than one voxel or none.
fn one_voxel_throughout<I: Copy + PartialEq>(
    voxels: &[WorldVoxel<I>],
) -> Option<WorldVoxel<I>> {
    let (&first, rest) = voxels.split_first()?;
    rest.iter().all(|voxel| *voxel == first).then_some(first)
}

/// Samples a chunk as [`sample`] does, with `edits` over the voxels that
/// `generated` returns.
///
/// Edits are looked up in a loop of their own, so that the loop for a chunk
/// without edits, which is most chunks, carries no edit lookup.
#[inline]
fn sample_with_edits<I: Copy + Eq + Hash, O: Opacity<I>>(
    edits: &ChunkEdits<I>,
    world_coordinates: &[Vec<i32>; 3],
    mut generated: impl FnMut(IVec3, usize, usize, usize) -> WorldVoxel<I>,
    opacity: O,
) -> Sampled<I> {
    if edits.is_empty() {
        sample(world_coordinates, generated, opacity)
    } else {
        sample(
            world_coordinates,
            |block_pos, x, y, z| {
                edits
                    .get(block_pos)
                    .unwrap_or_else(|| generated(block_pos, x, y, z))
            },
            opacity,
        )
    }
}

/// Holds all data needed to generate and mesh a chunk
#[derive(Component)]
pub(crate) struct ChunkTask<C, I>
where
    C: VoxelWorldConfig,
{
    pub key: ChunkKey,
    pub chunk_data: ChunkData<I>,
    pub edits: ChunkEdits<I>,
    /// The world's fill hint for the chunk, which the generated voxels are
    /// checked against in debug builds.
    pub hint: FillHint<I>,
    pub disagrees_with_hint: bool,
    /// How spawning rays pass through the chunk, which decides the passages
    /// `post_voxel` works out.
    pub ray_passage: RayPassage,
    /// How many voxels inside the padding are opaque, as `generate` counted
    /// them. `post_voxel` skips working the passages out from the voxels when
    /// they are all open or all opaque.
    interior_opaque: Option<usize>,
    /// The meshes of the face groups that have faces, once the chunk is
    /// meshed. An empty list means the chunk meshed to no faces.
    pub meshes: Option<Vec<(FaceGroup, Mesh)>>,
    /// Whether the chunk is one translucent material throughout and shows the
    /// faces between its voxels, so it is meshed although it keeps no voxels.
    meshes_uniform: bool,
    /// Whether the task meshes the published voxels of the chunk again and
    /// publishes only its meshes: see [`remesh`](Self::remesh).
    pub remeshes: bool,
    /// The version of the material table the task meshes under, which keys
    /// the mesh cache with the voxels.
    materials_version: u32,
    /// The hash that keys the meshes of the chunk in the mesh cache, with
    /// `materials_version`: the hash of its voxels, or for a chunk of one
    /// translucent material throughout that is meshed, the hash of that
    /// voxel. The published data of such a chunk keeps no voxels, so its own
    /// hash stays 0.
    mesh_hash: u64,
    /// The triangles of the blended mesh the task made, when that mesh
    /// resorts.
    pub blended_triangles: Option<Arc<BlendedTriangles>>,
    /// The order the task sorted a blended mesh that resorts in, for the
    /// nearest camera. The mesh is the one the task made, or the one in the
    /// mesh cache.
    pub first_sort: Option<FirstSort>,
    pub user_bundle: Option<C::ChunkUserBundle>,
    /// How many material slots the world had handed out when the task
    /// started, which its mesher wrote.
    pub slots_count: u32,
    /// The hash of each material the mesher drew in slot 0 for want of a
    /// slot, noted only in a world with a set of material looks.
    pub missing_slots: Box<[u64]>,
    /// What the task needs to solve the chunk's light, in a world with light
    /// propagation.
    #[cfg(feature = "light_propagation")]
    pub light: Option<crate::light::TaskLight<I>>,
    /// The chunk's solved light, once `post_voxel` has run.
    #[cfg(feature = "light_propagation")]
    pub solved_light: Option<crate::light::SolvedLight<I>>,
    _marker: PhantomData<C>,
}

impl<C: VoxelWorldConfig + Send + Sync + 'static, I: Hash + Copy + Eq + 'static>
    ChunkTask<C, I>
{
    pub fn new(
        entity: Entity,
        key: ChunkKey,
        data_shape: UVec3,
        mesh_shape: UVec3,
        edits: ChunkEdits<I>,
        hint: FillHint<I>,
    ) -> Self {
        let mut chunk_data = ChunkData::with_entity(entity);
        chunk_data.key = key;
        chunk_data.data_shape = data_shape;
        chunk_data.mesh_shape = mesh_shape;

        Self {
            key,
            chunk_data,
            edits,
            hint,
            disagrees_with_hint: false,
            ray_passage: RayPassage::default(),
            interior_opaque: None,
            meshes: None,
            meshes_uniform: false,
            remeshes: false,
            materials_version: 0,
            mesh_hash: 0,
            blended_triangles: None,
            first_sort: None,
            user_bundle: None,
            slots_count: 0,
            missing_slots: Box::default(),
            #[cfg(feature = "light_propagation")]
            light: None,
            #[cfg(feature = "light_propagation")]
            solved_light: None,
            _marker: PhantomData,
        }
    }

    /// Checks the generated voxels against the chunk's fill hint. Debug builds
    /// only.
    ///
    /// A fill hint doesn't account for voxel edits, so a chunk with voxel edits
    /// is not checked.
    #[cfg(debug_assertions)]
    pub fn check_hint(&mut self) {
        if let FillHint::Uniform(voxel) = self.hint {
            self.disagrees_with_hint =
                self.edits.is_empty() && !self.chunk_data.interior_is(voxel);
        }
    }

    /// Keep a liquid's top with the sample that won the lookup. An edit
    /// overrides the generated height even if it uses the same material.
    pub(crate) fn generate_mesh_data(
        &mut self,
        lookup: MeshLookup<I>,
        previous: Option<ChunkData<I>>,
        materials: &MaterialTable<I>,
    ) {
        let edge = PADDED_CHUNK_SIZE as i32;
        let origin = self.key.min_voxel();
        let step = self.key.extent();
        let mut tops = Vec::new();
        if let Some(old) = previous
            .as_ref()
            .filter(|data| data.data_shape == self.chunk_data.data_shape)
            .and_then(|data| data.lowered_tops.as_ref())
        {
            for &(index, drop) in old.iter() {
                let i = i32::from(index);
                let cell = IVec3::new(i % edge, i / edge % edge, i / (edge * edge));
                if self
                    .edits
                    .get(origin + (cell - IVec3::ONE) * step)
                    .is_none()
                {
                    tops.push((index, drop));
                }
            }
        }
        let reused = !tops.is_empty();
        match lookup {
            MeshLookup::Cubes(mut f) => {
                self.generate(move |p, _| f(p), previous, materials)
            }
            MeshLookup::LoweredTops(mut f) => self.generate(
                |p, _| {
                    let (voxel, drop) = f(p);
                    if drop != 0 && i32::from(drop) < step && voxel.is_solid() {
                        let cell = (p - origin) / step + IVec3::ONE;
                        let index = cell.x + edge * (cell.y + edge * cell.z);
                        tops.push((index as u16, drop));
                    }
                    voxel
                },
                previous,
                materials,
            ),
        }
        if !tops.is_empty() {
            if reused {
                tops.sort_unstable();
            }
            self.chunk_data.lowered_tops = Some(tops.into());
            self.hash_tops();
        }
    }

    fn hash_tops(&mut self) {
        if let Some(tops) = &self.chunk_data.lowered_tops {
            let mut hasher = FixedHasher.build_hasher();
            self.mesh_hash.hash(&mut hasher);
            tops.hash(&mut hasher);
            self.mesh_hash = hasher.finish();
        }
    }

    /// Generate voxel data for the chunk. The task's edits are first checked, then
    /// the chunk's previous data, if it has any, and where neither has a voxel the
    /// `voxel_data_fn` is called to get data from the consumer.
    ///
    /// `materials` tells which voxels are opaque, for the flags that the
    /// streaming occupancy and the mesh skip read.
    pub fn generate<F>(
        &mut self,
        mut voxel_data_fn: F,
        previous_data: Option<ChunkData<I>>,
        materials: &MaterialTable<I>,
    ) where
        F: FnMut(IVec3, Option<WorldVoxel<I>>) -> WorldVoxel<I>,
    {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("generate_chunk").entered();
        let shape = self.chunk_data.data_shape;
        let scale = sample_spacing(shape, self.key.lod_level);
        let origin = self.key.min_voxel();
        // The world coordinates of the data voxels along each axis.
        let world_coordinates: [Vec<i32>; 3] = std::array::from_fn(|axis| {
            (0..shape[axis])
                .map(|c| ((c as f32 - 1.0) * scale[axis]).floor() as i32 + origin[axis])
                .collect()
        });
        let previous_voxels = previous_data
            .as_ref()
            .map(|chunk| PreviousVoxels::new(chunk, &world_coordinates));

        self.chunk_data.has_generated = true;

        // The generated voxel at `block_pos`, which is at data coordinates `x`,
        // `y` and `z`. It is the previous data's voxel where there is one, and
        // otherwise the one `voxel_data_fn` returns.
        let generated = |block_pos: IVec3, x: usize, y: usize, z: usize| {
            let previous_voxel = previous_voxels
                .as_ref()
                .and_then(|previous| previous.get(x, y, z));
            match previous_voxel {
                Some(voxel) if !voxel.is_unset() => voxel,
                _ => voxel_data_fn(block_pos, previous_voxel),
            }
        };
        let sampled = if materials.all_opaque() {
            sample_with_edits(
                &self.edits,
                &world_coordinates,
                generated,
                EveryMaterialOpaque,
            )
        } else {
            sample_with_edits(
                &self.edits,
                &world_coordinates,
                generated,
                materials.lookup(),
            )
        };
        let Sampled {
            voxels,
            filled_count,
            opaque_count,
            interior_opaque,
        } = sampled;

        self.chunk_data.is_empty = filled_count == 0;
        self.chunk_data.is_full = filled_count == voxels.len();
        self.chunk_data.no_opaque = opaque_count == 0;
        self.chunk_data.all_opaque = opaque_count == voxels.len();
        self.interior_opaque = Some(interior_opaque);

        let uniform = self
            .chunk_data
            .is_full
            .then(|| one_voxel_throughout(&voxels))
            .flatten();
        match uniform {
            Some(voxel) => {
                self.chunk_data.fill_type = FillType::Uniform(voxel);
                self.chunk_data.voxels = None;
            }
            None if filled_count > 0 => {
                self.chunk_data.fill_type = FillType::Mixed;
                self.chunk_data.voxels = Some(Arc::from(voxels));
            }
            None => {
                self.chunk_data.fill_type = FillType::Empty;
                self.chunk_data.voxels = None;
            }
        }
        self.hash_for(materials);
    }

    /// Readies the task to mesh `published`, the voxel data the chunk map
    /// holds for the chunk, again under `materials`, with no generating and
    /// no light solve.
    ///
    /// A remesh follows a change of how a material draws, which leaves every
    /// material as opaque or translucent as it was. So the opacity flags of
    /// the published data still hold, and only what decides the meshes is
    /// worked out again.
    pub fn remesh(&mut self, published: ChunkData<I>, materials: &MaterialTable<I>) {
        self.chunk_data = published;
        self.remeshes = true;
        self.hash_for(materials);
        self.hash_tops();
    }

    /// Notes whether the chunk is meshed although it keeps no voxels, and
    /// hashes its voxels for the mesh cache under `materials`.
    fn hash_for(&mut self, materials: &MaterialTable<I>) {
        self.materials_version = materials.version();
        self.meshes_uniform = match self.chunk_data.fill_type {
            FillType::Uniform(WorldVoxel::Solid(material)) => {
                !self.chunk_data.all_opaque
                    && !materials.get(material).hides_inner_faces()
            }
            _ => false,
        };
        self.chunk_data.generate_hash();
        self.mesh_hash = match self.meshes_uniform {
            true => self.chunk_data.uniform_hash(),
            false => self.chunk_data.voxels_hash,
        };
    }

    /// Works out what the chunk needs from its finished voxels. Runs for every
    /// chunk task, after generating and before the mesh cache check, including
    /// for chunks that generated empty or full.
    ///
    /// It is the place for work that depends on the voxels and must be done
    /// before the chunk is published, whether or not it gets a mesh. That work
    /// is:
    ///
    /// - working out which pairs of faces the air and translucent voxels of
    ///   the chunk join, for spawning rays, with `materials` telling which
    ///   voxels are opaque;
    /// - in a world with light propagation, solving the light of the chunk.
    pub fn post_voxel(&mut self, materials: &MaterialTable<I>) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("post_voxel").entered();
        self.chunk_data.passages = passages_of(
            &self.chunk_data,
            self.ray_passage,
            self.interior_opaque,
            materials,
        );
        #[cfg(feature = "light_propagation")]
        if let Some(light) = self.light.take() {
            self.solved_light = Some(light.solve(&self.chunk_data));
        }
    }

    /// Whether the mesh cache already holds a mesh for the chunk's voxels, so
    /// the chunk needn't be meshed.
    pub fn is_mesh_cached(&self, mesh_map: &RwLock<WeakMeshMap>) -> bool {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("check_mesh_cache").entered();
        {
            #[cfg(feature = "trace")]
            let _span = bevy::log::info_span!("wait_mesh_cache_read").entered();
            mesh_map.read().unwrap()
        }
        .contains_key(&self.mesh_key())
    }

    /// Meshes the chunk from its voxels with `chunk_meshing_fn`, unless it has
    /// meshes already or nothing to mesh. Keeps the mesh of each face group
    /// that has vertices, scaled to the extent of the chunk.
    ///
    /// A chunk of one translucent material throughout keeps no voxels, so
    /// the task fills an array for the mesher and drops it afterwards.
    pub fn mesh(
        &mut self,
        mut chunk_meshing_fn: ChunkMeshingFn<I, C::ChunkUserBundle>,
        texture_index_mapper: TextureIndexMapperFn<I>,
        materials: MeshingMaterials<I>,
        material_slots: MaterialSlots<I>,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("mesh_chunk").entered();
        if self.meshes.is_some() {
            return;
        }
        let voxels = match (&self.chunk_data.voxels, self.meshes_uniform) {
            (Some(voxels), _) => Arc::clone(voxels),
            (None, true) => {
                let count = self.chunk_data.data_shape.element_product() as usize;
                Arc::from(vec![self.chunk_data.fill_voxel(); count])
            }
            (None, false) => return,
        };
        let (meshes, user_bundle) = chunk_meshing_fn(MeshingInput {
            voxels,
            lowered_tops: self.chunk_data.lowered_tops.clone(),
            data_shape: self.chunk_data.data_shape,
            mesh_shape: self.chunk_data.mesh_shape,
            lod_level: self.key.lod_level,
            texture_index_mapper,
            materials,
            material_slots: material_slots.clone(),
        });
        self.missing_slots = material_slots.missing_hashes();
        let lod_level = self.key.lod_level;
        self.meshes = Some(
            meshes
                .into_groups()
                .into_iter()
                .filter(|(_, mesh)| mesh.count_vertices() > 0)
                .map(|(group, mut mesh)| {
                    scale_mesh_to_level(&mut mesh, lod_level);
                    (group, mesh)
                })
                .collect(),
        );
        self.user_bundle = user_bundle;
    }

    /// Orders the blended mesh the task made, and sorts it for `camera`, in
    /// the frame of the mesh, when the mesh resorts. See the `blended_order`
    /// module.
    pub fn order_blended(&mut self, camera: Option<SortCamera>) {
        let Some(meshes) = &mut self.meshes else {
            return;
        };
        let Some((_, mesh)) = meshes
            .iter_mut()
            .find(|(group, _)| *group == FaceGroup::BLENDED)
        else {
            return;
        };
        self.blended_triangles = blended_order::order_blended(mesh);
        if let (Some(triangles), Some(camera)) = (&self.blended_triangles, camera) {
            let first_sort = FirstSort::new(triangles, &camera, self.key.voxel_extent());
            mesh.insert_indices(Indices::U32(first_sort.indices.clone()));
            self.first_sort = Some(first_sort);
        }
    }

    /// Orders by plane each blended mesh the task made of one material alone,
    /// as under `BlendedOrder::Fixed`. Such meshes never sort again, so the
    /// mesh cache shares them.
    pub fn order_by_plane(&mut self) {
        for (group, mesh) in self.meshes.iter_mut().flatten() {
            if group.is_one_blended_material() {
                blended_order::order_by_plane(mesh);
            }
        }
    }

    /// Sorts the cached blended mesh of the voxels of the chunk for
    /// `camera`, in the frame of the mesh, when that mesh resorts.
    pub fn sort_cached(&mut self, mesh_map: &RwLock<WeakMeshMap>, camera: SortCamera) {
        let cached = mesh_map.read().unwrap().get(&self.mesh_key());
        if let Some(triangles) = cached
            .as_ref()
            .and_then(|meshes| meshes.blended_triangles())
        {
            self.first_sort =
                Some(FirstSort::new(triangles, &camera, self.key.voxel_extent()));
        }
    }

    /// Whether the chunk has no faces to mesh, so the mesher is skipped.
    ///
    /// That holds when:
    ///
    /// - the chunk is empty;
    /// - every voxel is opaque, padding included, so every face is hidden;
    /// - the chunk keeps no voxels and isn't one translucent material
    ///   throughout that shows the faces between its voxels. A chunk of water
    ///   throughout, whose inner faces are hidden, has no faces.
    ///
    /// A full chunk with translucent voxels among opaque ones is meshed.
    pub fn skips_mesh(&self) -> bool {
        self.chunk_data.is_empty
            || self.chunk_data.all_opaque
            || (self.chunk_data.voxels.is_none() && !self.meshes_uniform)
    }

    /// Returns the key of the meshes of the chunk in the mesh cache: the hash
    /// of its voxels and the version of the material table it meshes under.
    ///
    /// The version is in the key because the same voxels mesh differently
    /// once the declaration of how materials draw changes. Without it, a
    /// chunk meshing again after a change would find the meshes of a chunk of
    /// the same voxels made before it.
    pub fn mesh_key(&self) -> u64 {
        let mut hasher = FixedHasher.build_hasher();
        self.mesh_hash.hash(&mut hasher);
        self.materials_version.hash(&mut hasher);
        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_table::MaterialTable;

    #[test]
    fn sampling_counts_the_opaque_voxels_inside_the_padding() {
        use crate::translucency::Translucency;
        const STONE: u8 = 1;
        const GLASS: u8 = 2;
        let shape = UVec3::new(7, 5, 6);
        let world_coordinates: [Vec<i32>; 3] =
            std::array::from_fn(|axis| (0..shape[axis] as i32).collect());
        let voxel = |p: IVec3| match (p.x * 7 + p.y * 3 + p.z * 5) % 4 {
            0 => WorldVoxel::Solid(STONE),
            1 => WorldVoxel::Solid(GLASS),
            _ => WorldVoxel::Air,
        };
        // How many voxels inside the padding `counted` picks.
        let inside = |c: i32, axis: usize| c > 0 && c + 1 < shape[axis] as i32;
        let expected = |counted: &dyn Fn(WorldVoxel<u8>) -> bool| {
            let mut count = 0;
            for z in 0..shape.z as i32 {
                for y in 0..shape.y as i32 {
                    for x in 0..shape.x as i32 {
                        let p = IVec3::new(x, y, z);
                        count += usize::from(
                            counted(voxel(p))
                                && inside(x, 0)
                                && inside(y, 1)
                                && inside(z, 2),
                        );
                    }
                }
            }
            count
        };

        let every_opaque = sample(
            &world_coordinates,
            |p, _, _, _| voxel(p),
            EveryMaterialOpaque,
        );
        let solid = expected(&|voxel| voxel.is_solid());
        assert_eq!(every_opaque.interior_opaque, solid);

        let materials =
            MaterialTable::of_translucent(vec![(GLASS, Translucency::blended())]);
        let with_glass = sample(
            &world_coordinates,
            |p, _, _, _| voxel(p),
            materials.lookup(),
        );
        let stone = expected(&|voxel| voxel == WorldVoxel::Solid(STONE));
        assert_eq!(with_glass.interior_opaque, stone);
        assert!(0 < stone && stone < solid && solid < every_opaque.filled_count);
    }

    #[test]
    fn a_level_0_key_is_the_chunk_position_of_the_voxel() {
        for voxel in [
            IVec3::ZERO,
            IVec3::splat(31),
            IVec3::splat(32),
            IVec3::splat(-1),
        ] {
            assert_eq!(
                ChunkKey::containing(voxel, 0),
                ChunkKey::new(chunk_containing(voxel), 0),
                "voxel {voxel}"
            );
        }
    }

    #[test]
    fn a_coarse_key_is_the_corner_of_the_chunk_in_level_0_units() {
        assert_eq!(
            ChunkKey::containing(IVec3::new(0, 100, 127), 2),
            ChunkKey::new(IVec3::new(0, 0, 0), 2)
        );
        assert_eq!(
            ChunkKey::containing(IVec3::new(128, 100, 127), 2),
            ChunkKey::new(IVec3::new(4, 0, 0), 2)
        );
        assert_eq!(
            ChunkKey::containing(IVec3::splat(-1), 2),
            ChunkKey::new(IVec3::splat(-4), 2)
        );
    }

    #[test]
    fn a_chunk_spans_its_extent_from_its_minimum_corner() {
        let key = ChunkKey::new(IVec3::new(2, -2, 0), 1);
        assert_eq!(key.extent(), 2);
        assert_eq!(key.voxel_extent(), 64);
        assert_eq!(key.min_voxel(), IVec3::new(64, -64, 0));
        assert_eq!(key.centre(), Vec3::new(96.0, -32.0, 32.0));
        assert!(key.contains_voxel(IVec3::new(64, -64, 0)));
        assert!(key.contains_voxel(IVec3::new(127, -1, 63)));
        assert!(!key.contains_voxel(IVec3::new(63, -64, 0)));
        assert!(!key.contains_voxel(IVec3::new(64, 0, 0)));
        assert!(!key.contains_voxel(IVec3::new(64, -64, 64)));
    }

    #[test]
    fn a_chunk_contains_the_eight_chunks_below_it_and_has_one_parent() {
        let key = ChunkKey::new(IVec3::new(4, -4, 0), 2);
        let children: Vec<_> = key.children().collect();
        assert_eq!(children.len(), 8);
        for child in &children {
            assert_eq!(child.lod_level, 1);
            assert_eq!(child.parent(), key);
            assert_eq!(ChunkKey::containing_chunk(child.position, 2), key);
        }
        assert!(children.contains(&ChunkKey::new(IVec3::new(4, -4, 0), 1)));
        assert!(children.contains(&ChunkKey::new(IVec3::new(6, -2, 2), 1)));
        assert_eq!(
            ChunkKey::containing_chunk(IVec3::new(-1, 0, 7), 2),
            ChunkKey::new(IVec3::new(-4, 0, 4), 2)
        );
    }

    #[test]
    fn levels_in_use_are_those_with_chunks_finest_first() {
        let mut levels = LevelCounts::new();
        assert_eq!(levels.in_use().count(), 0);
        levels.add(3);
        levels.add(0);
        levels.add(3);
        assert_eq!(levels.in_use().collect::<Vec<_>>(), vec![0, 3]);
        levels.remove(3);
        assert_eq!(levels.in_use().collect::<Vec<_>>(), vec![0, 3]);
        levels.remove(3);
        assert_eq!(levels.in_use().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn a_coarse_chunk_samples_every_other_voxel_by_default() {
        let spacing = sample_spacing(UVec3::splat(PADDED_CHUNK_SIZE), 1);
        assert_eq!(spacing, Vec3::splat(2.0));
        let oversampled = sample_spacing(UVec3::splat(2 * CHUNK_SIZE_U + 2), 1);
        assert_eq!(oversampled, Vec3::splat(1.0));
    }

    #[test]
    fn a_data_voxel_covers_the_voxels_up_to_the_next_one() {
        // Level 0: one data voxel per voxel, padding at -1 and 32.
        assert_eq!(data_coordinate(-2, 1.0, 34), None);
        assert_eq!(data_coordinate(-1, 1.0, 34), Some(0));
        assert_eq!(data_coordinate(0, 1.0, 34), Some(1));
        assert_eq!(data_coordinate(32, 1.0, 34), Some(33));
        assert_eq!(data_coordinate(33, 1.0, 34), None);
        // Level 1: data voxels two voxels apart, each covering two voxels.
        assert_eq!(data_coordinate(-3, 2.0, 34), None);
        assert_eq!(data_coordinate(-2, 2.0, 34), Some(0));
        assert_eq!(data_coordinate(-1, 2.0, 34), Some(0));
        assert_eq!(data_coordinate(0, 2.0, 34), Some(1));
        assert_eq!(data_coordinate(1, 2.0, 34), Some(1));
        assert_eq!(data_coordinate(2, 2.0, 34), Some(2));
        assert_eq!(data_coordinate(63, 2.0, 34), Some(32));
        assert_eq!(data_coordinate(65, 2.0, 34), Some(33));
        assert_eq!(data_coordinate(66, 2.0, 34), None);
        // An uneven spacing still picks the last data voxel at or before the offset.
        assert_eq!(data_coordinate(5, 3.2, 12), Some(2));
        assert_eq!(data_coordinate(6, 3.2, 12), Some(3));
    }

    const STONE: u8 = 1;
    const GLASS: u8 = 2;

    /// A world that declares `translucent` and nothing else.
    #[derive(Resource, Clone, Default)]
    struct World {
        translucent: Vec<(u8, crate::prelude::Translucency)>,
    }

    impl VoxelWorldConfig for World {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();

        fn translucent_materials(&self) -> Vec<(u8, crate::prelude::Translucency)> {
            self.translucent.clone()
        }
    }

    /// The level-0 chunk at the origin, generated from `voxel_at` in a world
    /// that declares glass translucent when `glass_translucent` is set.
    fn generated(
        glass_translucent: bool,
        voxel_at: impl FnMut(IVec3, Option<WorldVoxel<u8>>) -> WorldVoxel<u8> + Send + 'static,
    ) -> ChunkData<u8> {
        let world = World {
            translucent: if glass_translucent {
                vec![(GLASS, crate::prelude::Translucency::blended())]
            } else {
                Vec::new()
            },
        };
        let materials = MaterialTable::of_config(&world, 0);
        let key = ChunkKey::new(IVec3::ZERO, 0);
        let shape = UVec3::splat(PADDED_CHUNK_SIZE);
        let edits = crate::voxel_edits::VoxelEdits::<World, u8>::default();
        let mut task = ChunkTask::<World, u8>::new(
            Entity::PLACEHOLDER,
            key,
            shape,
            shape,
            edits.chunk_edits(key, padding_depth(shape, 0)),
            FillHint::Unknown,
        );
        task.generate(voxel_at, None, &materials);
        task.chunk_data
    }

    #[test]
    fn lowered_tops_distinguish_cached_meshes_and_survive_remeshing() {
        let world = World {
            translucent: vec![(GLASS, crate::prelude::Translucency::blended())],
        };
        let materials = MaterialTable::of_config(&world, 0);
        let key = ChunkKey::new(IVec3::ZERO, 2);
        let shape = UVec3::splat(PADDED_CHUNK_SIZE);
        let edits = crate::voxel_edits::VoxelEdits::<World, u8>::default();
        let generate = |drop, previous| {
            let mut task = ChunkTask::<World, u8>::new(
                Entity::PLACEHOLDER,
                key,
                shape,
                shape,
                edits.chunk_edits(key, padding_depth(shape, 2)),
                FillHint::Unknown,
            );
            task.generate_mesh_data(
                MeshLookup::LoweredTops(Box::new(move |p| {
                    if p.y == 0 {
                        (WorldVoxel::Solid(GLASS), drop)
                    } else {
                        (WorldVoxel::Air, 0)
                    }
                })),
                previous,
                &materials,
            );
            task
        };
        let low = generate(3, None);
        let mut high = generate(1, None);
        assert_eq!(low.chunk_data.voxels_hash(), high.chunk_data.voxels_hash());
        assert_ne!(low.mesh_key(), high.mesh_key());
        let reused = generate(0, Some(low.chunk_data.clone()));
        assert_eq!(low.mesh_key(), reused.mesh_key());
        high.remesh(reused.chunk_data, &materials);
        assert_eq!(low.mesh_key(), high.mesh_key());
    }

    /// Whether the chunk is full, empty, every voxel opaque, and no voxel
    /// opaque, in that order.
    fn flags(data: &ChunkData<u8>) -> [bool; 4] {
        [data.is_full, data.is_empty, data.all_opaque, data.no_opaque]
    }

    #[test]
    fn a_stone_chunk_with_one_glass_voxel_is_full_but_not_opaque_throughout() {
        let data = generated(true, |position, _| {
            if position == IVec3::new(5, 5, 5) {
                WorldVoxel::Solid(GLASS)
            } else {
                WorldVoxel::Solid(STONE)
            }
        });

        assert_eq!(flags(&data), [true, false, false, false]);
    }

    #[test]
    fn a_chunk_of_glass_and_air_has_no_opaque_voxel() {
        let data = generated(true, |position, _| {
            if position.y < 10 {
                WorldVoxel::Solid(GLASS)
            } else {
                WorldVoxel::Air
            }
        });

        assert_eq!(flags(&data), [false, false, false, true]);
    }

    #[test]
    fn a_chunk_of_glass_throughout_is_full_with_no_opaque_voxel() {
        let data = generated(true, |_, _| WorldVoxel::Solid(GLASS));

        assert_eq!(flags(&data), [true, false, false, true]);
    }

    #[test]
    fn where_no_material_is_translucent_opaque_is_solid() {
        let stone_and_glass = |position: IVec3, _| {
            if position == IVec3::new(5, 5, 5) {
                WorldVoxel::Solid(GLASS)
            } else {
                WorldVoxel::Solid(STONE)
            }
        };
        let glass_and_air = |position: IVec3, _| {
            if position.y < 10 {
                WorldVoxel::Solid(GLASS)
            } else {
                WorldVoxel::Air
            }
        };

        assert_eq!(
            flags(&generated(false, stone_and_glass)),
            [true, false, true, false]
        );
        assert_eq!(
            flags(&generated(false, glass_and_air)),
            [false, false, false, false]
        );
        assert_eq!(
            flags(&generated(false, |_, _| WorldVoxel::Air)),
            [false, true, false, true]
        );
    }

    #[test]
    fn a_chunk_mesh_is_scaled_about_the_corner_of_its_first_voxel() {
        let mut mesh = Mesh::new(
            bevy::render::render_resource::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[1.0, 1.0, 1.0], [33.0, 1.0, 0.0]],
        );

        scale_mesh_to_level(&mut mesh, 1);

        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("positions missing");
        };
        assert_eq!(positions, &vec![[1.0, 1.0, 1.0], [65.0, 1.0, -1.0]]);
    }
}
