///
/// Voxel World internals
/// This module contains the internal systems and resources used to implement bevy_voxel_world.
///
use bevy::{
    app::PropagateOver, ecs::system::SystemParam, light::NotShadowCaster, mesh::MeshTag,
    prelude::*,
};
use std::{marker::PhantomData, sync::Arc};

use crate::{
    blended_order::{FirstSort, Resorts, SortCopies},
    chunk::*,
    chunk_lifecycle::{ChunkIndex, ChunkRequests, SpawnRequest},
    chunk_map::*,
    configuration::{LodLevel, VoxelWorldConfig},
    edits::{EditDelta, EditsCommitted},
    generator::WorldGenerator,
    grid::{GridId, GridKey},
    material_table::{MaterialTable, Seen, WorldMaterials},
    materials::MaterialRenderSettings,
    mesh_cache::*,
    meshing::FaceGroup,
    plugin::WorldMaterial,
    pool_budget::PoolBudget,
    streaming_policy::{
        self, CameraSnapshot, ChunkLookup, FloodMemory, Occupancy, RayPoints,
    },
    voxel::WorldVoxel,
    voxel_edits::{CommittedEdits, VoxelEdits},
    voxel_material::LoadingTexture,
    voxel_world::VoxelWorldCamera,
};

/// What the streaming policy sees of the chunks.
///
/// The chunk index tells which chunks exist, and the chunk map which are
/// published. The committed voxel edits tell which chunks' fill hints can't be
/// trusted.
struct Chunks<'a, C: VoxelWorldConfig> {
    materials: &'a MaterialTable<C::MaterialIndex>,
    index: &'a ChunkIndex<C>,
    chunk_map: &'a ChunkMapData<C::MaterialIndex>,
    edits: &'a CommittedEdits<'a, C::MaterialIndex>,
    /// How deep the padding of a chunk is at each LOD level, kept here since the
    /// fill hint of a chunk is checked against the edits at every ray step.
    padding: [IVec3; MAX_LOD_LEVEL as usize + 1],
}

impl<C: VoxelWorldConfig> Chunks<'_, C> {
    /// The occupancy of the chunk at `key`, which exists as `entity`. Data left
    /// by a despawned chunk at the same key doesn't count as published.
    fn published(&self, key: ChunkKey, entity: Entity) -> Occupancy {
        self.chunk_map
            .get(&key)
            .filter(|data| data.entity == entity)
            .map_or(Occupancy::Unpublished, Occupancy::of_data)
    }
}

impl<C: VoxelWorldConfig> ChunkLookup for Chunks<'_, C> {
    fn covering(&self, chunk_position: IVec3) -> Option<(ChunkKey, Occupancy)> {
        let key = self.index.covering_chunk(chunk_position)?;
        Some((key, self.occupancy(key)))
    }

    // Spawning rays ask this of every chunk they cross, so it looks the chunk
    // up in the index once, for its entity, rather than asking first whether
    // the index holds it.
    fn occupancy(&self, key: ChunkKey) -> Occupancy {
        self.index
            .get(key)
            .map_or(Occupancy::Missing, |entity| self.published(key, entity))
    }

    fn blocks_ray(&self, key: ChunkKey, origin: Vec3, direction: Vec3) -> bool {
        let Some(data) = self.chunk_map.get(&key) else {
            return false;
        };
        let shape = UVec3::splat(PADDED_CHUNK_SIZE);
        if data.data_shape != shape || data.mesh_shape != shape {
            return false;
        }
        data.voxels.as_deref().is_some_and(|voxels| {
            blocked_by_voxel(key, voxels, self.materials, origin, direction)
        })
    }

    fn is_retiring(&self, key: ChunkKey) -> bool {
        self.index.is_retiring(key)
    }

    fn coarsest_level(&self) -> LodLevel {
        self.index.levels_in_use().last().unwrap_or(0)
    }

    fn edits_reach(&self, key: ChunkKey) -> bool {
        self.edits.reach(key, self.padding[key.lod_level as usize])
    }
}

#[derive(SystemParam)]
pub struct CameraInfo<'w, 's, C: VoxelWorldConfig>(
    Query<'w, 's, (&'static Camera, &'static GlobalTransform), With<VoxelWorldCamera<C>>>,
);

impl<C: VoxelWorldConfig> CameraInfo<'_, '_, C> {
    /// Returns every marked camera for streaming, including inactive cameras.
    pub(crate) fn snapshots(&self) -> Vec<CameraSnapshot> {
        self.0
            .iter()
            .map(|(camera, transform)| CameraSnapshot::of(camera, transform))
            .collect()
    }
}

#[derive(Component)]
pub(crate) struct NeedsMaterial<C>(PhantomData<C>);

/// The child entities of a chunk that draw its face groups of translucent
/// faces, each with its group, in the order of the groups.
///
/// Only a chunk with translucent faces has it. A chunk has one child for
/// each of its groups, so under `BlendedOrder::Fixed` one for each blended
/// material it holds. Each child sits at the origin of the chunk and inherits
/// its visibility, so it moves and hides with the chunk. The children despawn
/// with the chunk.
#[derive(Component, Clone, PartialEq, Debug)]
pub(crate) struct GroupChildren(Vec<(FaceGroup, Entity)>);

impl GroupChildren {
    /// Returns the child that draws the faces of `group`, if the chunk has
    /// faces in it.
    pub(crate) fn of(&self, group: FaceGroup) -> Option<Entity> {
        self.0
            .iter()
            .find_map(|&(held, child)| (held == group).then_some(child))
    }
}

/// Returns whether the child that draws `group` casts no shadow under
/// `rendering`: blended and multiplied faces cast none unless
/// [`MaterialRenderSettings::blended_shadows`] lets them.
fn casts_no_shadow(group: FaceGroup, rendering: &MaterialRenderSettings) -> bool {
    !rendering.blended_shadows && (group.is_blended() || group == FaceGroup::MULTIPLIED)
}

/// What a child that casts no shadow carries.
///
/// `PropagateOver` keeps a `Propagate<NotShadowCaster>` on an ancestor, such
/// as a sub-grid, from touching the `NotShadowCaster` of the child. Without
/// it, removing that `Propagate` would remove `NotShadowCaster` from every
/// entity it reached, and the glass would start casting a full shadow.
pub(crate) fn no_shadow() -> (NotShadowCaster, PropagateOver<NotShadowCaster>) {
    (NotShadowCaster, PropagateOver::default())
}

impl<C> NeedsMaterial<C> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

/// Whether chunks get meshes. Off in `minimal()` worlds, which only keep voxel data.
#[derive(Resource)]
pub(crate) struct SpawnMeshes<C>(pub bool, PhantomData<C>);

impl<C> SpawnMeshes<C> {
    pub fn new(spawn_meshes: bool) -> Self {
        Self(spawn_meshes, PhantomData)
    }
}

pub(crate) struct Internals<C>(PhantomData<C>);

#[derive(Component)]
pub struct WorldRoot<C>(PhantomData<C>);

impl<C> Internals<C>
where
    C: VoxelWorldConfig,
{
    /// Init the resources used internally by bevy_voxel_world
    pub fn setup(mut commands: Commands, configuration: Res<C>) {
        commands.init_resource::<ChunkMap<C, C::MaterialIndex>>();
        commands.init_resource::<ChunkMapUpdateBuffer<C, C::MaterialIndex>>();
        commands.init_resource::<ChunkMapRemoveBuffer<C>>();
        commands.init_resource::<MeshCache<C>>();
        commands.init_resource::<MeshCacheInsertBuffer<C>>();
        commands.init_resource::<VoxelEdits<C, C::MaterialIndex>>();
        commands.init_resource::<ChunkIndex<C>>();
        commands.init_resource::<PoolBudget<C>>();
        commands.init_resource::<ChunkRequests<C>>();

        // Create the root node and allow to modify it by the configuration.
        let world_root = commands
            .spawn((
                WorldRoot::<C>(PhantomData),
                Visibility::default(),
                Transform::default(),
            ))
            .id();
        #[cfg(feature = "sub_grids")]
        {
            commands.insert_resource(crate::sub_grid::SubGrids::<C>::new(world_root));
            commands.init_resource::<crate::sub_grid::handover::Handovers<C>>();
        }
        configuration.init_root(commands, world_root)
    }

    /// Plans this frame's spawns and retirements, and requests them.
    ///
    /// `ray_points` carries where the spawning rays of each camera go from one
    /// frame to the next, so that each frame fills the gaps the last one left.
    /// `flood` carries the hinted chunks the flood fill of `Close` spawning
    /// has crossed. A change of the configuration or the materials can change
    /// any fill hint, so it makes `flood` forget them. The flood fill also
    /// starts again around each chunk that the voxel edits of this frame
    /// changed.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_chunks(
        mut requests: ResMut<ChunkRequests<C>>,
        index: Res<ChunkIndex<C>>,
        budget: Res<PoolBudget<C>>,
        chunk_map: Res<ChunkMap<C, C::MaterialIndex>>,
        voxel_edits: Res<VoxelEdits<C, C::MaterialIndex>>,
        chunks: Query<&Chunk<C>>,
        world_root: Query<Entity, With<WorldRoot<C>>>,
        configuration: Res<C>,
        generator: Res<WorldGenerator<C>>,
        materials: Res<WorldMaterials<C>>,
        camera_info: CameraInfo<C>,
        mut ray_points: Local<RayPoints>,
        mut flood: Local<FloodMemory>,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("stream_chunks").entered();
        let cameras = camera_info.snapshots();
        let regenerated = requests.take_regenerated();
        if cameras.is_empty() {
            // Voxel edits made while no camera plans aren't flooded from, so
            // the first plan with a camera floods afresh.
            flood.forget();
            return;
        }

        // Each of these can change any fill hint.
        if configuration.is_changed() || materials.is_changed() || regenerated {
            flood.forget();
        }
        flood.note_edited(
            requests
                .edited
                .iter()
                .filter(|set| set.grid == GridId::WORLD)
                .map(|set| set.chunk),
        );

        let chunk_map_read_lock = chunk_map.get_read_lock();
        let committed_edits = voxel_edits.committed();
        let lookup = Chunks::<C> {
            materials: &materials.table,
            index: &index,
            chunk_map: &chunk_map_read_lock,
            edits: &committed_edits,
            padding: std::array::from_fn(|lod_level| {
                let lod_level = lod_level as LodLevel;
                padding_depth(configuration.chunk_data_shape(lod_level), lod_level)
            }),
        };

        #[cfg(feature = "trace")]
        let _plan_span = bevy::log::info_span!("streaming_policy_plan").entered();
        // Walking the chunk entities keeps nearby chunks close in the
        // traversal. A hash map scatters those checks across memory.
        let plan = streaming_policy::plan_for(
            configuration.as_ref(),
            generator.generator.as_ref(),
            &materials.table,
            &cameras,
            chunks
                .iter()
                .filter(|chunk| chunk.grid_key().is_world())
                .map(Chunk::key),
            &lookup,
            budget
                .spawn_budget(configuration.max_active_chunk_threads(), index.to_start()),
            &mut ray_points,
            &mut flood,
            &mut rand::rng(),
        );
        let root = configuration
            .attach_chunks_to_root()
            .then(|| world_root.single().unwrap());
        requests.spawn.extend(
            plan.spawn
                .into_iter()
                .map(|key| SpawnRequest::streamed(key, root)),
        );
        requests
            .retire
            .extend(plan.retire.into_iter().map(GridKey::world));
    }

    /// Commits the voxel edits of every grid set since the last frame, writes
    /// an [`EditsCommitted`] for each of the world's level-0 chunks whose
    /// edits changed, and requests that the chunks they make stale be
    /// updated.
    ///
    /// A chunk whose edits were replaced reports its full delta, and the
    /// chunks showing an edit that was removed regenerate, since their
    /// published voxels have it baked in. Edits forgotten since the last
    /// frame make their chunks regenerate too, with no message.
    ///
    /// With `sub_grids`, a `SubGridEditsCommitted` goes out for each sub-grid
    /// chunk whose edits changed, and a commit that gives a sub-grid its
    /// first solid voxel or takes its last lands as one handover.
    pub fn commit_voxel_edits(
        mut requests: ResMut<ChunkRequests<C>>,
        voxel_edits: Res<VoxelEdits<C, C::MaterialIndex>>,
        mut committed: MessageWriter<EditsCommitted<C>>,
        #[cfg(feature = "sub_grids")] sub_grids: Res<crate::sub_grid::SubGrids<C>>,
        #[cfg(feature = "sub_grids")] mut sub_grid_committed: MessageWriter<
            crate::edits::SubGridEditsCommitted<C>,
        >,
        #[cfg(feature = "sub_grids")] mut handovers: ResMut<
            crate::sub_grid::handover::Handovers<C>,
        >,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("commit_voxel_edits").entered();
        let mut flipped = Vec::new();
        let sets = voxel_edits.commit_all(&mut flipped);
        #[cfg(feature = "sub_grids")]
        {
            requests.note_commit(!flipped.is_empty());
            handovers.note_commit();
        }
        #[cfg(all(feature = "sub_grids", feature = "light_propagation"))]
        if !flipped.is_empty() || !requests.emptied().is_empty() {
            let emptied = flipped
                .iter()
                .copied()
                .filter(|grid| !voxel_edits.holds_solid_in(*grid))
                .collect();
            requests.note_emptied(emptied);
        }
        // Only the world's chunks have a message here; a sub-grid's edits
        // never reach `EditsCommitted`.
        let world_sets = sets.iter().filter(|set| set.grid == GridId::WORLD);
        committed.write_batch(world_sets.map(|set| EditsCommitted {
            delta: if set.replaced {
                voxel_edits.full_delta(set.chunk)
            } else {
                EditDelta::from_change_set(set)
            },
        }));
        #[cfg(feature = "sub_grids")]
        sub_grid_committed.write_batch(
            sets.iter()
                .filter(|set| set.grid != GridId::WORLD)
                .filter_map(|set| {
                    Some(crate::edits::SubGridEditsCommitted {
                        sub_grid: sub_grids.entity_of(set.grid)?,
                        delta: voxel_edits.sub_grid_delta(set),
                    })
                }),
        );
        // Forgotten edits change chunks as removed edits do, but no other
        // world hears of them.
        let forgotten = voxel_edits.take_forgotten();
        for set in sets.iter().chain(&forgotten).filter(|set| set.replaced) {
            requests.regenerate_boxes(set.removed_boxes());
        }
        requests.edited.extend(forgotten);
        requests.edited.extend(sets);
    }

    /// Shows the meshes of chunks once the material of this world is ready.
    ///
    /// A chunk entity gets the opaque mesh, the handle in `WorldMaterial<C,
    /// M>`, and the components its `insert_chunk_components` inserts. Each
    /// other face group with faces gets a child entity carrying its mesh and
    /// the variant of the material for that group:
    ///
    /// - a child appears when its group gains faces, and goes when the group
    ///   loses them;
    /// - a child of blended or multiplied faces casts no shadow, unless the
    ///   render settings enable `blended_shadows`;
    /// - a chunk with no opaque faces carries no `Mesh3d`, but still the
    ///   material and components, which its children read the tag from, and
    ///   `Visibility`, which its children inherit;
    /// - a chunk hidden since the last frame loses every child at once,
    ///   without waiting for the material;
    /// - a blended child whose mesh resorts carries [`Resorts`], starting from
    ///   the [`FirstSort`] the chunk task left on the chunk.
    ///
    /// A world with the default material waits for its voxel texture to load.
    #[allow(clippy::type_complexity)]
    pub(crate) fn assign_material<M: Material>(
        mut commands: Commands,
        needs_material: Query<
            (
                Entity,
                &Chunk<C>,
                &MeshRef,
                &Transform,
                Option<&GroupChildren>,
                Option<&FirstSort>,
            ),
            With<NeedsMaterial<C>>,
        >,
        hidden: Query<(Entity, &GroupChildren), (With<Chunk<C>>, Without<MeshRef>)>,
        mut world_material: ResMut<WorldMaterial<C, M>>,
        mut materials: Option<ResMut<Assets<M>>>,
        loading_texture: Option<Res<LoadingTexture<C>>>,
        world_materials: Res<WorldMaterials<C>>,
    ) {
        for (entity, children) in &hidden {
            for &(_, child) in &children.0 {
                commands.entity(child).try_despawn();
            }
            commands.entity(entity).remove::<GroupChildren>();
        }

        let Some(material_handle) = world_material.handle.clone() else {
            return;
        };
        if loading_texture.is_some_and(|texture| !texture.ready()) {
            return;
        }

        for (entity, chunk, mesh_ref, transform, children, first_sort) in
            needs_material.iter()
        {
            let meshes = &mesh_ref.0;
            // The material of each group with faces. A variant of a material
            // added by hand waits until that material has loaded, and the
            // chunk tries again next frame.
            let mut drawn = Vec::new();
            for (group, mesh) in meshes.translucent() {
                let material = world_material.of_group(group, materials.as_deref_mut());
                drawn.push((group, mesh.clone(), material));
            }
            if drawn.iter().any(|(_, _, material)| material.is_none()) {
                continue;
            }
            drawn.sort_by_key(|(group, _, _)| *group);

            // `Mesh3d` brings `Visibility`, but a chunk with no opaque faces
            // has no `Mesh3d`. Without `Visibility` the chunk would break the
            // chain its children inherit visibility through. It comes before
            // the children spawn, since Bevy checks the parent of a child as
            // the child gets its own. A chunk with no child needs none, so a
            // world with no translucent material queues no command for it.
            if !drawn.is_empty() {
                commands.entity(entity).insert_if_new(Visibility::default());
            }
            let had = children.map_or(&[][..], |children| &children.0[..]);
            let mut kept = Vec::with_capacity(drawn.len());
            for (group, mesh, material) in drawn {
                let drawn = (Mesh3d(mesh), MeshMaterial3d(material.unwrap()));
                let child = match had.iter().find(|(held, _)| *held == group) {
                    Some(&(_, child)) => {
                        commands.entity(child).insert(drawn);
                        child
                    }
                    None => {
                        let mut child =
                            commands.spawn((drawn, Transform::IDENTITY, ChildOf(entity)));
                        if casts_no_shadow(group, &world_materials.rendering) {
                            child.insert(no_shadow());
                        }
                        child.id()
                    }
                };
                kept.push((group, child));
                let resorts = (group == FaceGroup::BLENDED)
                    .then(|| meshes.blended_triangles())
                    .flatten();
                match resorts {
                    Some(triangles) => commands.entity(child).insert(Resorts::<C>::new(
                        Arc::clone(triangles),
                        chunk.key.voxel_extent(),
                        first_sort,
                    )),
                    None => commands.entity(child).remove::<Resorts<C>>(),
                };
            }
            for (group, child) in had {
                if !kept.iter().any(|(held, _)| held == group) {
                    commands.entity(*child).try_despawn();
                }
            }

            let mut chunk = commands.entity(entity);
            if first_sort.is_some() {
                chunk.remove::<FirstSort>();
            }
            match meshes.get(FaceGroup::OPAQUE) {
                Some(mesh) => chunk.insert(Mesh3d(mesh.clone())),
                None => chunk.remove::<Mesh3d>(),
            };
            chunk
                .insert(MeshMaterial3d(material_handle.clone()))
                .insert(*transform)
                .remove::<NeedsMaterial<C>>();
            if kept != had {
                if kept.is_empty() {
                    chunk.remove::<GroupChildren>();
                } else {
                    chunk.insert(GroupChildren(kept));
                }
            }
            (world_material.insert_chunk_components)(&mut chunk);
        }
    }

    /// Gives the children that draw blended and multiplied faces
    /// `NotShadowCaster`, or takes it away, after a change of
    /// [`MaterialRenderSettings::blended_shadows`].
    ///
    /// It runs only in frames where the materials of the world changed, and
    /// then visits every child. A child that carries
    /// `PropagateOver<NotShadowCaster>` is one the crate keeps from casting.
    /// Only such a child loses `NotShadowCaster` here, so a `NotShadowCaster`
    /// that a game propagates from an ancestor stays in place.
    pub(crate) fn follow_blended_shadows(
        mut commands: Commands,
        world_materials: Res<WorldMaterials<C>>,
        chunks: Query<&GroupChildren, With<Chunk<C>>>,
        shadowless: Query<(), With<PropagateOver<NotShadowCaster>>>,
    ) {
        for children in &chunks {
            for &(group, child) in &children.0 {
                let wanted = casts_no_shadow(group, &world_materials.rendering);
                if wanted == shadowless.contains(child) {
                    continue;
                }
                let mut child = commands.entity(child);
                if wanted {
                    child.try_insert(no_shadow());
                } else {
                    child
                        .try_remove::<(NotShadowCaster, PropagateOver<NotShadowCaster>)>(
                        );
                }
            }
        }
    }

    /// Copies the `MeshTag` of each chunk of this world to the children that
    /// draw its face groups, and their copies for each camera, when the tag
    /// or the children change. A copy made later takes the tag of its child.
    ///
    /// The tag is set in several places: as a chunk shows its mesh, as its
    /// light lands, as light settings change and as the tag map of sub-grids
    /// changes. Copying it here, once every other schedule has run, keeps
    /// those places unaware of the children.
    #[allow(clippy::type_complexity)]
    pub(crate) fn mirror_mesh_tags(
        mut commands: Commands,
        chunks: Query<
            (&MeshTag, &GroupChildren),
            (
                With<Chunk<C>>,
                Or<(Changed<MeshTag>, Changed<GroupChildren>)>,
            ),
        >,
        sort_copies: Query<&SortCopies<C>>,
    ) {
        for (tag, children) in &chunks {
            for &(_, child) in &children.0 {
                let copies = sort_copies
                    .get(child)
                    .into_iter()
                    .flat_map(SortCopies::entities);
                for drawn in std::iter::once(child).chain(copies) {
                    commands.entity(drawn).try_insert(MeshTag::new(tag.value));
                }
            }
        }
    }
}

/// Does a positive-length part of this spawning ray cross an opaque
/// voxel in the chunk interior? Traverse in cell coordinates, so a coarse
/// chunk costs at most the same 3 * CHUNK_SIZE steps as a fine one.
fn blocked_by_voxel<I: Copy + Eq + std::hash::Hash>(
    key: ChunkKey,
    voxels: &[WorldVoxel<I>],
    materials: &MaterialTable<I>,
    origin: Vec3,
    direction: Vec3,
) -> bool {
    let edge = CHUNK_SIZE_I;
    let from = (origin.as_dvec3() - key.min_voxel().as_dvec3()) / f64::from(key.extent());
    let dir = direction.as_dvec3();
    // Clip to the chunk. A ray parallel to a grid plane needn't step on
    // that axis. In particular don't multiply zero by infinity at a face.
    let mut enter = 0.0_f64;
    let mut leave = f64::INFINITY;
    for axis in 0..3 {
        if dir[axis] == 0. {
            if !(0.0..f64::from(edge)).contains(&from[axis]) {
                return false;
            }
        } else {
            let a = -from[axis] / dir[axis];
            let b = (f64::from(edge) - from[axis]) / dir[axis];
            enter = enter.max(a.min(b));
            leave = leave.min(a.max(b));
        }
    }
    if enter >= leave || !leave.is_finite() {
        return false;
    }
    let mut cell = (from + dir * enter)
        .floor()
        .as_ivec3()
        .clamp(IVec3::ZERO, IVec3::splat(edge - 1));
    let mut next = bevy::math::DVec3::splat(f64::INFINITY);
    let step = dir.signum().as_ivec3();
    let spacing = dir.recip().abs();
    for axis in 0..3 {
        if dir[axis] != 0. {
            let face = cell[axis] + i32::from(step[axis] > 0);
            next[axis] = (f64::from(face) - from[axis]) / dir[axis];
        }
    }
    let n = PADDED_CHUNK_SIZE as i32;
    let mut lookup = materials.lookup();
    loop {
        let axis = next.min_position();
        let exit = next[axis];
        // At an edge or corner the walk may touch a voxel for zero
        // distance. Such a voxel must not occlude the ray.
        if exit > enter {
            let index = cell.x + 1 + n * (cell.y + 1 + n * (cell.z + 1));
            if let WorldVoxel::Solid(material) = voxels[index as usize] {
                if lookup.get(material).seen == Seen::Opaque {
                    return true;
                }
            }
        }
        if exit >= leave {
            return false;
        }
        cell[axis] += step[axis];
        if !(0..edge).contains(&cell[axis]) {
            return false;
        }
        enter = exit;
        next[axis] += spacing[axis];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::Translucency;

    #[test]
    fn spawning_rays_stop_only_at_opaque_voxels_on_their_path() {
        let materials =
            MaterialTable::of_translucent(vec![(2u8, Translucency::blended())]);
        let n = PADDED_CHUNK_SIZE as usize;
        let mut voxels = vec![WorldVoxel::Air; n * n * n];
        // An open chunk with a single stone in its middle still joins all
        // six faces. Neither the nearby water nor the padding occludes.
        let index = |x, y, z| x + n * (y + n * z);
        voxels[index(0, 5, 6)] = WorldVoxel::Solid(1);
        voxels[index(8, 5, 6)] = WorldVoxel::Solid(2);
        voxels[index(9, 6, 6)] = WorldVoxel::Solid(1);
        for level in [0, 2, 6] {
            let key = ChunkKey::containing(IVec3::splat(-1), level);
            let hit = |x, y, direction| {
                let origin =
                    key.world_position() + Vec3::new(x, y, 5.5) * key.extent() as f32;
                blocked_by_voxel(key, &voxels, &materials, origin, direction)
            };
            assert!(!hit(-2., 4.5, Vec3::X));
            assert!(hit(-2., 5.5, Vec3::X));
            assert!(hit(35., 5.5, Vec3::NEG_X));
            assert!(hit(4., 5.5, Vec3::X));
            assert!(!hit(12., 5.5, Vec3::X));
            assert!(!hit(-1., 5.5, Vec3::Y));
            let diagonal = Vec3::new(1., 1., 0.).normalize();
            assert!(hit(0., -3., diagonal));
            assert!(!hit(0., -2., diagonal), "touches just the corner");
        }
    }
}
