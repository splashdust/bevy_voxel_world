///
/// VoxelWorld
/// This module implements most of the public API for bevy_voxel_world.
///
use std::marker::PhantomData;
use std::sync::{Arc, RwLock};

use bevy::{ecs::system::SystemParam, prelude::*};

pub(crate) mod raycast;

#[cfg(feature = "sub_grids")]
pub use crate::sub_grid::raycast::{GridRaycastFn, GridRaycastHit};

#[cfg(feature = "sub_grids")]
use crate::sub_grid::{
    Grid, GridVoxels, GridVoxelsMut, LiftError, StampError, StampPreview, StampVoxel,
    SubGrids,
};
use crate::{
    chunk::{chunk_containing, ChunkData, ChunkKey, CHUNK_SIZE_I},
    chunk_lifecycle::{ChunkIndex, ChunkStateOf, ChunkStatus},
    chunk_map::{ChunkMap, ChunkMapData},
    configuration::VoxelWorldConfig,
    edits::{EditDelta, EditGap},
    generator::{VoxelWorldGenerator, WorldGenerator},
    level_0_reader::{edit_step, hint_step},
    material_looks::{MaterialLooks, UntexturedImage},
    material_table::UntexturedImages,
    voxel::WorldVoxel,
    voxel_edits::{VoxelEditReader, VoxelEdits},
};

/// This component is used to mark Cameras that bevy_voxel_world should use to determine
/// which chunks to spawn and despawn.
#[derive(Component)]
pub struct VoxelWorldCamera<C> {
    _marker: PhantomData<C>,
}

impl<C> Default for VoxelWorldCamera<C> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

/// A copy of the config of the voxel world `C`, which systems that run beside
/// `ResMut<C>` read in place of the config resource itself.
///
/// It follows the config resource before the startup systems run, and at the
/// start of each frame where the config changed. So a config inserted after
/// the plugin shows from the first startup system on, but a change made
/// during a frame shows in the copy only from the next frame: a copy can't
/// follow a `ResMut<C>` that a system holds.
#[derive(Resource)]
pub(crate) struct ConfigCopy<C>(pub Arc<C>);

impl<C: VoxelWorldConfig> ConfigCopy<C> {
    /// Copies the config resource again.
    pub(crate) fn follow(world: Res<C>, mut copy: ResMut<Self>) {
        copy.0 = Arc::new(world.clone());
    }
}

/// The systems that run the chunk lifecycle of the voxel world `C`, in `PreUpdate`.
///
/// Within a frame, they apply voxel edits, spawn and retire chunks, start chunk
/// tasks, collect finished ones, publish their data and despawn retired chunks.
/// A system ordered after this set sees every chunk published so far, and the
/// `ChunkPublished` and `ChunkWillSpawn` messages of this frame.
#[derive(SystemSet)]
pub struct VoxelWorldSet<C>(PhantomData<fn() -> C>);

impl<C> Default for VoxelWorldSet<C> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<C> Clone for VoxelWorldSet<C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for VoxelWorldSet<C> {}

impl<C> PartialEq for VoxelWorldSet<C> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<C> Eq for VoxelWorldSet<C> {}

impl<C> std::hash::Hash for VoxelWorldSet<C> {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

impl<C> std::fmt::Debug for VoxelWorldSet<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VoxelWorldSet<{}>", std::any::type_name::<C>())
    }
}

pub trait ChunkEventType: Send + Sync + 'static {}

/// A message about a chunk, which it names by its chunk key and its entity.
///
/// With `sub_grids`, the chunk messages fire for the chunks of sub-grids too,
/// and `grid` names the chunk's grid. A sub-grid's chunk key is on the
/// sub-grid's own grid, so it can equal the key of a world chunk somewhere
/// else entirely: a reader that places things by chunk position checks
/// `grid`, and reads the chunk through `VoxelWorld::grid(message.grid)`
/// rather than the world's [`VoxelWorld::get_chunk_data`].
#[derive(Event)]
pub struct ChunkEvent<C, E>
where
    C: VoxelWorldConfig,
    E: ChunkEventType,
{
    pub chunk_key: ChunkKey,
    pub entity: Entity,
    /// The chunk's grid: [`Grid::World`] for the world's chunks.
    #[cfg(feature = "sub_grids")]
    pub grid: Grid,
    _marker: (PhantomData<C>, PhantomData<E>),
}

impl<C, E> ChunkEvent<C, E>
where
    C: VoxelWorldConfig,
    E: ChunkEventType,
{
    /// A message about the world's chunk at `chunk_key`.
    pub fn new(chunk_key: ChunkKey, entity: Entity) -> Self {
        Self {
            chunk_key,
            entity,
            #[cfg(feature = "sub_grids")]
            grid: Grid::World,
            _marker: (PhantomData, PhantomData),
        }
    }

    /// A message about the chunk at `chunk_key` on `grid`.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn in_grid(chunk_key: ChunkKey, entity: Entity, grid: Grid) -> Self {
        Self {
            grid,
            ..Self::new(chunk_key, entity)
        }
    }

    pub fn clone(&self) -> Self {
        Self {
            chunk_key: self.chunk_key,
            entity: self.entity,
            #[cfg(feature = "sub_grids")]
            grid: self.grid,
            _marker: (PhantomData, PhantomData),
        }
    }
}

impl<C, E> Message for ChunkEvent<C, E>
where
    C: VoxelWorldConfig,
    E: ChunkEventType,
{
}

/// Fired when a chunk is about to be despawned.
///
/// With `sub_grids`, the chunks of a sub-grid whose entity was despawned, or
/// whose `SubGrid<C>` was removed, fire it in the next `PreUpdate`, as the
/// crate despawns them. By then a despawned sub-grid's chunks are gone with
/// it, so the message names an entity that no longer exists.
pub type ChunkWillDespawn<C> = ChunkEvent<C, WillDespawn>;
pub struct WillDespawn;
impl ChunkEventType for WillDespawn {}

/// Fired once per chunk, when its voxel data is first published and readable
/// through `VoxelWorld`. A chunk spawned again after despawning fires it again.
pub type ChunkWillSpawn<C> = ChunkEvent<C, WillSpawn>;
pub struct WillSpawn;
impl ChunkEventType for WillSpawn {}

/// Fired every time the voxel data of a chunk is published, after which it is
/// readable through `VoxelWorld`.
///
/// It fires after every chunk task that publishes voxel data: the first one
/// of the chunk, the ones after voxel edits, and the ones that regenerate the
/// chunk. A remesh publishes only new meshes, so it doesn't fire after one. A
/// system that reads voxel data can wait for this message, and one that
/// cares about how the chunk looks can read [`ChunkWillRemesh`] too.
pub type ChunkPublished<C> = ChunkEvent<C, Published>;
pub struct Published;
impl ChunkEventType for Published {}

/// Fired when a chunk task is about to start for a chunk.
///
/// It fires before every chunk task, including a remesh, which meshes the
/// published voxels of a chunk again after a change of how a material draws.
/// Only a task that publishes voxel data is followed by [`ChunkPublished`],
/// so a remesh is a `ChunkWillRemesh` with no `ChunkPublished` after it.
pub type ChunkWillRemesh<C> = ChunkEvent<C, WillRemesh>;
pub struct WillRemesh;
impl ChunkEventType for WillRemesh {}

/// Fired when a chunk is about to be updated, typically when `set_voxel` was called on a voxel
/// within the chunk.
pub type ChunkWillUpdate<C> = ChunkEvent<C, WillUpdate>;
pub struct WillUpdate;
impl ChunkEventType for WillUpdate {}

pub trait FilterFn<I> {
    fn call(&self, input: (Vec3, WorldVoxel<I>)) -> bool;
}

impl<F: Fn((Vec3, WorldVoxel<I>)) -> bool, I> FilterFn<I> for F {
    fn call(&self, input: (Vec3, WorldVoxel<I>)) -> bool {
        self(input)
    }
}

pub type RaycastFn<I> =
    dyn Fn(Ray3d, &dyn FilterFn<I>) -> Option<VoxelRaycastResult<I>> + Send + Sync;

#[derive(Default, Debug, PartialEq, Clone)]
pub struct VoxelRaycastResult<I = u8> {
    pub position: Vec3,
    pub normal: Option<Vec3>,
    pub voxel: WorldVoxel<I>,
}

impl<I> VoxelRaycastResult<I> {
    /// Get the voxel position of the raycast result
    pub fn voxel_pos(&self) -> IVec3 {
        self.position.floor().as_ivec3()
    }

    /// Get the face normal of the ray hit
    pub fn voxel_normal(&self) -> Option<IVec3> {
        self.normal.map(|n| n.floor().as_ivec3())
    }
}

/// Grants access to the VoxelWorld in systems
///
/// It doesn't borrow the config resource, so a system can hold it beside
/// `ResMut` of the config.
#[derive(SystemParam)]
pub struct VoxelWorld<'w, 's, C: VoxelWorldConfig> {
    chunk_index: Res<'w, ChunkIndex<C>>,
    chunk_states: Query<'w, 's, &'static ChunkStateOf<C>>,
    chunk_requests: Res<'w, crate::chunk_lifecycle::ChunkRequests<C>>,
    pub(crate) chunk_map: Res<'w, ChunkMap<C, <C as VoxelWorldConfig>::MaterialIndex>>,
    pub(crate) voxel_edits:
        Res<'w, VoxelEdits<C, <C as VoxelWorldConfig>::MaterialIndex>>,
    pub(crate) generator: Res<'w, WorldGenerator<C>>,
    untextured: Res<'w, UntexturedImages<C>>,
    #[cfg(feature = "world_file")]
    adopted: Res<'w, crate::world_file::AdoptedLooks<C>>,
    #[cfg(feature = "light_propagation")]
    light: Option<Res<'w, crate::light::LightSettings<C>>>,
    #[cfg(feature = "light_propagation")]
    light_work: Option<Res<'w, crate::light::relight::LightWork<C>>>,
    #[cfg(feature = "light_propagation")]
    sky_probes: Option<Res<'w, crate::light::probe::SkyProbes<C>>>,
    #[cfg(feature = "light_propagation")]
    light_route: Option<Res<'w, crate::light::route::LightRoute<C>>>,
    #[cfg(feature = "light_propagation")]
    sky_fill: Option<Res<'w, crate::light::fill::driver::SkyFillWork<C>>>,
    #[cfg(feature = "sub_grids")]
    pub(crate) sub_grids: Res<'w, SubGrids<C>>,
    #[cfg(feature = "sub_grids")]
    handovers: Res<'w, crate::sub_grid::handover::Handovers<C>>,
    #[cfg(feature = "sub_grids")]
    commands: Commands<'w, 's>,
}

#[cfg(feature = "sub_grids")]
impl<C: VoxelWorldConfig> VoxelWorld<'_, '_, C> {
    /// Spawns a sub-grid of this world at `transform`, as a child of the
    /// world's root, and returns its entity.
    ///
    /// The sub-grid is live at once: the same system can fill it through
    /// [`grid_mut`](Self::grid_mut). Its entity gets [`SubGrid<C>`](crate::prelude::SubGrid),
    /// `transform` and `Visibility` when the system's commands apply, and
    /// takes components of the game's own through `Commands` like any other
    /// entity. Its [`pose`](GridVoxels::pose) is `transform` until the
    /// frame's transforms have propagated.
    ///
    /// # Panics
    ///
    /// When this world has 65,535 live sub-grids, the most it can hold.
    pub fn spawn_sub_grid(&mut self, transform: Transform) -> Entity {
        crate::sub_grid::world::spawn(&self.sub_grids, &mut self.commands, transform)
    }

    /// Makes `entity` a sub-grid of this world, leaving its parent and its
    /// transform alone. An entity that is a sub-grid of this world already
    /// stays as it is.
    ///
    /// An entity whose [`SubGrid<C>`](crate::prelude::SubGrid) was removed
    /// is no sub-grid from the moment the removal applies, even in the same
    /// frame, so this makes it a new, empty sub-grid with a new id. A
    /// removal still queued in `Commands` when this is called ends the
    /// sub-grid once it applies.
    ///
    /// The sub-grid is live at once, as with
    /// [`spawn_sub_grid`](Self::spawn_sub_grid), and its entity gets
    /// [`SubGrid<C>`](crate::prelude::SubGrid) when the system's commands apply, with a `Transform`
    /// and `Visibility` if it has none. Its [`pose`](GridVoxels::pose) is
    /// the identity until the frame's transforms have propagated.
    ///
    /// # Panics
    ///
    /// When this world has 65,535 live sub-grids, the most it can hold.
    pub fn insert_sub_grid(&mut self, entity: Entity) {
        crate::sub_grid::world::insert(&self.sub_grids, &mut self.commands, entity);
    }

    /// Despawns the sub-grid `entity` of this world, with its voxels and
    /// chunks, in step with the handover holding its chunks, if one does.
    ///
    /// With no handover holding its chunks, the sub-grid despawns when the
    /// system's commands apply. While one holds them, it despawns in the
    /// `PostUpdate` of the frame that handover lands, so its chunks show
    /// until the chunks taking its voxels do. Edits of the sub-grid not yet
    /// committed count as held, since their commit may form a handover: a
    /// system that empties a sub-grid into another grid and despawns it
    /// lands both in one frame.
    ///
    /// A client applying a server's edit deltas routes the server's despawn
    /// of a sub-grid through this, so the sub-grid stays until the deltas
    /// that emptied it land. Despawning the entity any other way despawns it
    /// at once, and its chunks drop out of any handover.
    ///
    /// An entity that isn't a live sub-grid of this world is left alone.
    pub fn despawn_sub_grid(&mut self, entity: Entity) {
        let Some((grid, _)) = self.sub_grids.live(entity) else {
            return;
        };
        if self.handovers.holds_grid(grid) || self.voxel_edits.has_pending_in(grid) {
            self.handovers.despawn_after_landing(entity);
        } else {
            self.commands.entity(entity).try_despawn();
        }
    }

    /// Reads `grid`: the world's voxels, or a sub-grid's. Returns `None` for
    /// an entity that isn't a live sub-grid of this world, such as one
    /// despawned, or a sub-grid of another world.
    ///
    /// [`Grid::World`] reads what this world's own methods read.
    pub fn grid(&self, grid: Grid) -> Option<GridVoxels<'_, C>> {
        let voxels = GridVoxels::new(
            grid,
            &self.sub_grids,
            &self.voxel_edits,
            &self.chunk_map,
            &self.chunk_index,
            &self.chunk_states,
            &self.generator.generator,
        )?;
        #[cfg(feature = "light_propagation")]
        let voxels =
            voxels.with_light(self.light.as_deref().zip(self.light_work.as_deref()).map(
                |(settings, work)| crate::light::LightReads {
                    settings,
                    work,
                    route: self.light_route.as_deref(),
                },
            ));
        Some(voxels)
    }

    /// Reads and edits `grid`, as [`grid`](Self::grid) reads it. Returns
    /// `None` for an entity that isn't a live sub-grid of this world.
    ///
    /// [`Grid::World`] edits what this world's own methods edit.
    pub fn grid_mut(&mut self, grid: Grid) -> Option<GridVoxelsMut<'_, C>> {
        self.grid(grid).map(GridVoxelsMut::new)
    }

    /// Lifts the solid voxels `pick` chooses in the box from `min` inclusive
    /// to `max` exclusive out of `source` into a new sub-grid, and returns
    /// the sub-grid's entity.
    ///
    /// `pick` sees each position of the box with its voxel as the screen
    /// shows it up close, never the sample of a coarse chunk. In the world,
    /// that is the voxel edit, else the voxel in the published level-0 chunk
    /// holding it, else the
    /// [fill hint](crate::prelude::VoxelWorldGenerator::fill_hint) of that
    /// chunk, else the voxel lookup of the world. In a sub-grid, `pick` sees
    /// the voxels of the sub-grid, those set this frame included, and air.
    /// Only solid voxels lift: a chosen air or `WorldVoxel::Unset` voxel gets
    /// no edit in either grid.
    ///
    /// The new sub-grid's grid origin sits one voxel below the minimum
    /// corner of the lifted voxels, so that corner is at (1, 1, 1) and the
    /// sub-grid spans the fewest chunks. It spawns as a child of the source
    /// grid's entity, the world's root or the source sub-grid, with that
    /// offset as its translation, no rotation and scale 1, so nothing looks
    /// different until it moves. Its [`pose`](GridVoxels::pose) is the
    /// source's pose followed by the offset from the call on. Under the
    /// world's root, it picks up the `RenderLayers` the root propagates
    /// until the game gives it another parent. Despawning a source sub-grid
    /// before re-parenting the new one despawns the new one too, as its
    /// child.
    ///
    /// The source is left with air: the world gets air edits at the lifted
    /// positions, and a sub-grid loses the lifted voxels. A sub-grid lifted
    /// bare lives on with no [`bounds`](GridVoxels::bounds).
    ///
    /// The sub-grid is live at once, so the same system can edit it and lift
    /// from it. Both grids' edits commit together in the next
    /// `PreUpdate`, as one handover: every chunk the lift touches, in both
    /// grids, keeps showing what it showed until all of them publish in the
    /// same frame. [`Lifted`](crate::prelude::Lifted) is written in that
    /// frame, which is when a game typically re-parents the sub-grid,
    /// keeping its world pose, and starts its physics.
    ///
    /// A lift has no size limit. Its cost grows with the box, and with the
    /// chunk positions it covers that have no published level-0 chunk and no
    /// uniform fill hint, as where no chunk is loaded: at each, the world's
    /// voxel lookup runs on the caller's thread. Every chunk the lift
    /// touches joins its handover, so a larger lift holds more chunks back
    /// until they can all publish.
    ///
    /// # Errors
    ///
    /// [`LiftError::NoSolid`] when `pick` chose no solid voxel: no sub-grid
    /// spawns and nothing is edited. [`LiftError::NoSuchGrid`] when `source`
    /// names an entity that isn't a live sub-grid of this world.
    /// [`LiftError::NotLoaded`] when the box takes in a voxel that the
    /// generator of the world answers
    /// [`ChunkAnswer::NotYet`](crate::prelude::ChunkAnswer::NotYet) for,
    /// where no chunk is published: nothing spawns and nothing is edited, so
    /// a piece the game built there is never split.
    pub fn lift(
        &mut self,
        source: Grid,
        min: IVec3,
        max: IVec3,
        pick: impl FnMut(IVec3, WorldVoxel<C::MaterialIndex>) -> bool,
    ) -> Result<Entity, LiftError> {
        crate::sub_grid::lift(
            crate::sub_grid::LiftParts {
                sub_grids: &self.sub_grids,
                edits: &self.voxel_edits,
                chunk_map: &self.chunk_map,
                generator: &self.generator.generator,
                handovers: &self.handovers,
                commands: &mut self.commands,
            },
            source,
            min,
            max,
            pick,
        )
    }

    /// Returns what [`stamp`](Self::stamp) would do with the sub-grid
    /// `sub_grid` and `target` now, without changing anything: the snapped
    /// pose, what the snap takes away, and each target position where a
    /// solid voxel would land on a solid voxel.
    ///
    /// It reads what `stamp` reads, so a game can refuse a stamp that
    /// overlaps too much or snaps too far, or move the sub-grid to the pose
    /// of the preview first, so the snap doesn't show. An empty sub-grid
    /// snaps about its grid origin and overlaps nothing. Its cost grows as
    /// the cost of `stamp` does.
    ///
    /// Returns `None` where `stamp` would refuse: `sub_grid` isn't a live
    /// sub-grid, `target` names an entity that isn't one, `target` is the
    /// sub-grid or one of its descendants, either was stamped already and
    /// that stamp hasn't landed, or the sub-grid lands on voxels that aren't
    /// loaded.
    pub fn stamp_preview(&self, sub_grid: Entity, target: Grid) -> Option<StampPreview> {
        crate::sub_grid::preview(self.stamp_parts(), sub_grid, target)
    }

    /// Stamps the sub-grid `sub_grid` into `target`: writes its voxels into
    /// the target grid at the nearest pose that lines up with it, empties
    /// it, and despawns it once the move lands.
    ///
    /// The stamp always snaps: to the nearest of the 24
    /// [`GridRotation`](crate::prelude::GridRotation)s against the target
    /// grid, the nearest voxel and scale 1. It turns the sub-grid about the
    /// centre of the box holding its solid voxels, so a long sub-grid's far
    /// end doesn't swing. The pose it snaps is the one
    /// [`pose`](GridVoxels::pose) reads at the call, the one shown last
    /// frame, for both grids. A sub-grid moved to its
    /// [`stamp_preview`](Self::stamp_preview) pose this frame snaps from its
    /// old pose to the same result. The sub-grid's `Transform` is left
    /// alone, so the snap shows when the move lands.
    ///
    /// `rule` sees each solid voxel of the sub-grid as a [`StampVoxel`],
    /// with the target position it lands on and the target's voxel there,
    /// and returns the voxel to write, or `None` to leave the target's voxel
    /// as it is. [`incoming_replaces`](crate::prelude::incoming_replaces)
    /// writes every incoming voxel. A rule can record the voxels it
    /// overwrites, and turn a facing it keeps in the material index by the
    /// stamp's rotation.
    ///
    /// From the call on, every voxel reads from one grid: the sub-grid reads
    /// air throughout, and the target reads the voxels written. A sub-grid
    /// lifted this frame stamps the voxels the lift gave it, at the pose the
    /// lift gave it. Both grids' edits commit together in the next
    /// `PreUpdate`, as one handover: the target's chunks keep showing what
    /// they showed, and the sub-grid's keep showing its voxels, until all of
    /// them change in the same frame. [`Stamped`](crate::prelude::Stamped)
    /// is written in that frame, the sub-grid's child sub-grids move onto
    /// the target grid's entity, keeping their world pose, and the sub-grid
    /// despawns in that frame's `PostUpdate`, with its other children. A
    /// stamp of an empty sub-grid writes nothing, and lands in the next
    /// frame.
    ///
    /// Its cost grows with the box holding the sub-grid's solid voxels, and
    /// with the target's chunk positions they land on that have no published
    /// level-0 chunk and no uniform fill hint: at each, the world's voxel
    /// lookup runs on the caller's thread. Every chunk the stamp touches, in
    /// both grids, joins its handover.
    ///
    /// # Errors
    ///
    /// [`StampError::NoSuchSubGrid`] when `sub_grid` isn't a live sub-grid
    /// of this world, [`StampError::NoSuchTarget`] when `target` names an
    /// entity that isn't one, [`StampError::IntoItself`] when `target` is
    /// the sub-grid or one of its descendants, and
    /// [`StampError::AlreadyStamped`] when `sub_grid`, or a sub-grid
    /// `target`, was stamped already and that stamp hasn't landed.
    /// [`StampError::NotLoaded`] when a voxel of the sub-grid lands where the
    /// generator of the world answers
    /// [`ChunkAnswer::NotYet`](crate::prelude::ChunkAnswer::NotYet) and no
    /// chunk is published, so `rule` never sees a voxel that isn't there. In
    /// every case, nothing is changed. A sub-grid counts as a descendant of
    /// the sub-grids above it in the hierarchy as it was when the transforms
    /// of the last frame propagated, or from the call for one lifted this
    /// frame.
    pub fn stamp(
        &mut self,
        sub_grid: Entity,
        target: Grid,
        rule: impl FnMut(
            &StampVoxel<C::MaterialIndex>,
        ) -> Option<WorldVoxel<C::MaterialIndex>>,
    ) -> Result<(), StampError> {
        crate::sub_grid::stamp(self.stamp_parts(), sub_grid, target, rule)
    }

    fn stamp_parts(&self) -> crate::sub_grid::StampParts<'_, C> {
        crate::sub_grid::StampParts {
            sub_grids: &self.sub_grids,
            edits: &self.voxel_edits,
            chunk_map: &self.chunk_map,
            generator: &self.generator.generator,
            handovers: &self.handovers,
            requests: &self.chunk_requests,
        }
    }
}

impl<C: VoxelWorldConfig> VoxelWorld<'_, '_, C> {
    /// Where the chunk with the given key is in the chunk lifecycle, or `None`
    /// if no chunk with that key is spawned. [`VoxelWorld::chunk_at`] finds the
    /// key of the chunk covering a voxel.
    pub fn chunk_state(&self, key: ChunkKey) -> Option<ChunkStatus> {
        let entity = self.chunk_index.get(key)?;
        // A chunk spawned this frame has no state component until commands apply.
        Some(
            self.chunk_states
                .get(entity)
                .map_or(ChunkStatus::Pending, |state| state.status()),
        )
    }

    /// The key of the finest spawned chunk that covers the voxel at
    /// `voxel_position`, or `None` if no chunk does.
    pub fn chunk_at(&self, voxel_position: IVec3) -> Option<ChunkKey> {
        self.chunk_index.chunk_at(voxel_position)
    }

    /// Returns the voxel at the given position: its voxel edit if it has one,
    /// else its voxel in the finest published chunk covering it, else what the
    /// [fill hint](crate::prelude::VoxelWorldGenerator::fill_hint) of its level-0 chunk says.
    /// The voxel will be `WorldVoxel::Unset` if none of these has a voxel there.
    pub fn get_voxel(&self, position: IVec3) -> WorldVoxel<C::MaterialIndex> {
        voxel_at(
            &self.voxel_edits.reader(),
            &self.chunk_map.get_map(),
            self.generator.generator.as_ref(),
            position,
        )
    }

    /// The published data of every grid's chunks, found by grid key.
    pub(crate) fn chunk_map(&self) -> &ChunkMap<C, C::MaterialIndex> {
        &self.chunk_map
    }

    /// A read session of the [level-0 reader](crate::level_0_reader::Level0Reader),
    /// which reads voxels as the screen shows them up close, running the
    /// world's generator on the caller's thread where no level-0 chunk is
    /// published.
    #[cfg(test)]
    pub(crate) fn level_0_reader(&self) -> crate::level_0_reader::Level0Reader<C> {
        crate::level_0_reader::Level0Reader::new(
            self.generator.generator.clone(),
            self.voxel_edits.reader(),
            self.chunk_map.get_map(),
        )
    }

    /// Returns the light at the voxel at `position`, as levels from 0 to 15,
    /// with the light colour of its voxel light.
    ///
    /// It reads the light that has landed for the finest published chunk
    /// holding the voxel. In a level-0 chunk, a voxel reads by what it holds:
    ///
    /// - An emissive voxel reads its own level and light colour as voxel
    ///   light, and sky light 0. That holds for a translucent one too, such as
    ///   a glowing crystal, though light passes through it.
    /// - Air reads the light that reached it.
    /// - Any other translucent voxel reads the light leaving it, after its
    ///   light filter.
    /// - Any other solid voxel reads 0.
    ///
    /// Light beside a chunk that isn't loaded can read darker than the truth,
    /// never brighter. The light of a chunk can change after the chunk
    /// appears, as chunks arriving around it relight it.
    /// [`VoxelWorld::light_is_settled`] says when that has finished.
    ///
    /// A chunk above LOD level 0, or a level-0 chunk with a non-default
    /// [`chunk_data_shape`](VoxelWorldConfig::chunk_data_shape), reads what it
    /// renders, which is plausible rather than exact:
    ///
    /// - While the chunk holds a slot in the light texture of the world, the
    ///   voxel reads the cell of the chunk that holds it.
    /// - Otherwise the voxel reads the one sky light level and voxel light
    ///   level that the whole chunk shows.
    /// - A solid cell reads the brightest of its six neighbours, or 0 if all
    ///   six are solid.
    /// - Where the faces of the chunk see more than one light colour, the
    ///   voxel reads the light colour of its cell. Otherwise it reads the one
    ///   light colour the chunk shows.
    ///
    /// Where nothing renders, the reading walks up the column above the voxel.
    /// That happens in such a chunk with no voxels to mesh, and in air that a
    /// [fill hint](crate::prelude::VoxelWorldGenerator::fill_hint) kept from
    /// spawning. The voxel reads sky light 15 if the walk finds nothing solid
    /// within the [sky rule](crate::prelude::Sky) of the world, and 0
    /// otherwise. **The
    /// first reading of such a voxel can run the voxel lookups of the world on
    /// the calling thread**: under the default sky rule, up to about 50
    /// lookups, and a lookup closure for each of up to 17 level-0 chunks the
    /// column passes through. The answer is kept until the next voxel edit,
    /// invalidation or [`VoxelWorld::set_generator`]. A chunk of solid voxels
    /// reads 0 with no walk.
    ///
    /// These readings are plausible, not exact:
    ///
    /// - In a chunk of air with no solid voxel beside it, which no face reads,
    ///   the reading takes the larger of its own light and the sky fill level
    ///   around it. It can be a level or two off.
    /// - In air that a fill hint kept from spawning, with no solid voxel beside
    ///   it, the reading misses the light beside a 1×1 shaft or a lamp, by up
    ///   to 14 levels, as in the middle of a cavern the fill hint declares air.
    /// - The rows of the walk step further apart higher up, so the walk can
    ///   step past a thin roof far above.
    ///
    /// Returns `None` in these cases:
    ///
    /// - The world has no light propagation.
    /// - No published chunk or fill hint says what is at the voxel.
    /// - The reading walks the column above the voxel, and the generator
    ///   doesn't have the voxels above it yet. This `None` isn't kept, so a
    ///   later reading walks again. The reading doesn't ask the generator to
    ///   load those voxels.
    #[cfg(feature = "light_propagation")]
    pub fn light_at(&self, position: IVec3) -> Option<crate::light::LightLevels> {
        let light = self.light.as_ref()?;
        light.light_at(
            &self.chunk_map.get_read_lock(),
            self.light_work.as_ref()?,
            self.light_route.as_deref(),
            &self.generator.generator,
            &self.voxel_edits,
            position,
        )
    }

    /// Returns whether the light of the world has caught up with its chunks.
    /// It has when no relight is waiting to start or running, no solved light
    /// is waiting to land, and no sky probe is waiting or running. A loading
    /// screen can wait on it.
    ///
    /// A voxel edit makes it false from when the edit is set until the light
    /// of the edit has landed. That includes the light of the chunks re-meshed
    /// for the edit, which waits for their new meshes. With the `sub_grids`
    /// feature, the same holds for the edits of a sub-grid, and for the first
    /// light of the chunks those edits spawn.
    ///
    /// A change of light settings that relights makes it false from the frame
    /// the change is applied until the light of every chunk it relights has
    /// landed.
    ///
    /// Sky probes look up the voxels above chunks whose own tasks couldn't
    /// tell whether sky light reaches them. They take a while after a stream.
    /// Until they finish, such chunks show direct sky in the columns that
    /// nothing has proved open or blocked yet.
    ///
    /// A sky probe or a fill probe over voxels the generator doesn't have yet
    /// waits for them, and keeps this false until it has run. So does a chunk
    /// above LOD level 0 whose walk for sky light met such voxels, until it
    /// has solved its light again. So a loading screen that waits on it waits
    /// for the generator to load what light needs too.
    ///
    /// With sky fill on, it is also false in these cases:
    ///
    /// - The sky fill field has work left.
    /// - A change of fill waits for its relight, which comes at most every
    ///   500 ms.
    /// - A fill probe runs or waits to start.
    ///
    /// Chunk tasks still running aren't counted, though their light may start
    /// relights once it lands. Chunks above LOD level 0 have no relights to
    /// wait for, except in three cases that solve them again:
    ///
    /// - A change of precision solves them all again.
    /// - A change to the emissive list solves again those holding a material
    ///   whose entry in the list changed.
    /// - A chunk whose walk for sky light met voxels the generator didn't
    ///   have solves again once the generator has them.
    ///
    /// Settled doesn't mean exact: light beside a chunk that isn't loaded can
    /// be darker than the truth. A world without light propagation is always
    /// settled.
    #[cfg(feature = "light_propagation")]
    pub fn light_is_settled(&self) -> bool {
        let reset = self
            .light
            .as_ref()
            .is_some_and(|light| light.reset.load(std::sync::atomic::Ordering::Acquire));
        let edited = self.light.is_some() && self.voxel_edits.has_pending();
        let switching = self.light.is_some() && self.generator.has_next();
        !reset
            && !edited
            && !switching
            && self
                .light_work
                .as_ref()
                .is_none_or(|work| work.is_settled() && !work.coarse_waits_for_data())
            && self
                .sky_probes
                .as_ref()
                .is_none_or(|probes| probes.is_settled())
            && self.sky_fill.as_ref().is_none_or(|fill| fill.is_settled())
    }

    /// Replaces the generator of the world with `generator`, and regenerates
    /// every chunk of the world from it.
    ///
    /// A game calls it to switch to another level at runtime, or to a new
    /// seed. The world installs `generator` at the start of the next run of
    /// the chunk lifecycle, in [`VoxelWorldSet`]. It calls
    /// [`attach`](VoxelWorldGenerator::attach) of `generator` on the main
    /// thread first, before any chunk task or light task reads it. When it is
    /// called more than once before then, the last generator wins, and the
    /// others are dropped without being attached.
    ///
    /// The switch is an invalidation of
    /// [`VoxelRange::EVERYTHING`](crate::prelude::VoxelRange::EVERYTHING), as
    /// described on
    /// [`take_invalidations`](VoxelWorldGenerator::take_invalidations):
    ///
    /// - Every spawned chunk regenerates, at every LOD level. A chunk keeps
    ///   showing its old mesh until its new voxels arrive.
    /// - Voxel edits stay, with their edit sequences, and nothing is sent to
    ///   other worlds.
    /// - With light propagation, light resets once, and settles again over
    ///   the next frames, as
    #[cfg_attr(
        feature = "light_propagation",
        doc = "  [`VoxelWorld::light_is_settled`]"
    )]
    #[cfg_attr(
        not(feature = "light_propagation"),
        doc = "  `VoxelWorld::light_is_settled`"
    )]
    ///   tells.
    ///
    /// The old generator is dropped, with any range it changed but hadn't
    /// reported yet. Chunks that wait for data, and light that waits for
    /// voxels, are asked of `generator`, which gets the whole wanted list in
    /// its next [`want`](VoxelWorldGenerator::want). The chunks of sub-grids
    /// don't read the generator, so they are left alone.
    pub fn set_generator(
        &mut self,
        generator: impl VoxelWorldGenerator<C::MaterialIndex>,
    ) {
        self.generator.set(Box::new(generator));
    }

    /// Gives the world the set of material looks `looks`, in place of the
    /// looks it draws and lights its materials with, or with `None` goes back
    /// to the looks of the hooks of its config.
    ///
    /// A set replaces four hooks of the config: `voxel_texture`,
    /// `texture_index_mapper`, `translucent_materials` and
    /// `emissive_materials`. The world takes the set at the start of the next
    /// run of the chunk lifecycle, in [`VoxelWorldSet`], and compares it with
    /// the set it has, redoing only what the difference needs: a change of
    /// colour shows on the next frame with no chunk task, and a change of how
    /// a material draws remeshes. The
    /// [`material_looks`](crate::material_looks) module docs say what each
    /// change redoes. A second call before then replaces the first.
    pub fn set_looks(&mut self, looks: Option<MaterialLooks<C::MaterialIndex>>) {
        self.chunk_requests.set_looks(looks);
    }

    /// Has the world draw with the material looks of the world file at
    /// `path`, and with `unnamed` for every material index they don't name.
    ///
    /// `path` names the world file as a [`WorldFileGenerator`] opens it, so the
    /// world adopts the looks of the file its generator reads. Once the
    /// material table of the file is bound, its loader fetches every image a
    /// texture of the table names, and decodes it. Once every image is in, the
    /// world takes the looks of the file through
    /// [`set_looks`](Self::set_looks), and keeps the looks it had until then.
    /// It takes the looks of each new revision too, once their images are in,
    /// and a reload that changes only looks redoes only what their change
    /// needs.
    ///
    /// - The looks replace those of the world: all four hooks of the config
    ///   that a set of material looks replaces. So a material of a fallback
    ///   that the file doesn't name, such as the stone of a terrain, draws in
    ///   `unnamed`.
    /// - Where the binding gives several entries one material index, the
    ///   entry with the lowest material ID gives its look, with one warning
    ///   naming the others.
    /// - A texture whose image the file lacks, whose image a texture can't
    ///   use, or whose image fails to load for good, draws untextured, in its
    ///   colour alone, with a warning. An image failing in passing is
    ///   retried, and holds the looks back until it loads.
    ///
    /// The looks reach the world through the world, never through the
    /// generator, which carries no material properties. A world that doesn't
    /// call this keeps the looks of its config, and its world file fetches no
    /// image unless another world adopts its looks. A second call replaces
    /// the first. The world doesn't adopt the looks of a path that no
    /// generator opens.
    ///
    /// [`WorldFileGenerator`]: crate::world_file::WorldFileGenerator
    #[cfg(feature = "world_file")]
    pub fn adopt_looks(
        &mut self,
        path: impl Into<bevy::asset::AssetPath<'static>>,
        unnamed: crate::material_looks::UnnamedLook,
    ) {
        self.adopted.adopt(path, unnamed);
    }

    /// Returns each image of the set of material looks of the world that the
    /// world draws untextured, since its array texture wouldn't fit the
    /// render device with it, and why, in the order images take layers.
    ///
    /// It follows the set the world took last, so a set given with
    /// [`set_looks`](Self::set_looks) shows here from the next run of the
    /// chunk lifecycle. It answers nothing for a world with no set, a world
    /// with a custom material, or an app with no render device, such as a
    /// headless one, where nothing is checked. The
    /// [`material_looks`](crate::material_looks) module docs say which images
    /// draw untextured.
    pub fn untextured_images(&self) -> &[UntexturedImage] {
        &self.untextured.images
    }

    /// Set the voxel at the given position. It replaces the generated voxel there
    /// until it is cleared or forgotten, and `get_voxel` returns it right away. Setting a
    /// voxel doesn't spawn a chunk: a spawned chunk that contains it updates to show
    /// it, and a chunk spawned later shows it from the start. When the same position
    /// is set more than once, the last voxel set wins.
    pub fn set_voxel(&mut self, position: IVec3, voxel: WorldVoxel<C::MaterialIndex>) {
        self.voxel_edits.set(position, voxel);
    }

    /// Sets each voxel in the box from `min` inclusive to `max` exclusive to
    /// the voxel `voxel` returns for its position, leaving those it returns
    /// `None` for alone.
    ///
    /// Each voxel set is a voxel edit, just as with [`VoxelWorld::set_voxel`],
    /// and `WorldVoxel::Unset` is set like any other voxel. A box that is
    /// empty or inverted along any axis sets nothing. A chunk-sized array of
    /// voxels is set by passing the chunk's extent as the box and indexing the
    /// array in `voxel`.
    ///
    /// Setting most of a chunk's voxels this way costs far less per voxel
    /// than calling `set_voxel` for each of them.
    ///
    /// The box is set chunk by chunk, and `voxel` may read this world's
    /// voxels, such as through `get_voxel`. A system reading the world at the
    /// same time can find part of the box set.
    pub fn set_voxels_in(
        &mut self,
        min: IVec3,
        max: IVec3,
        voxel: impl FnMut(IVec3) -> Option<WorldVoxel<C::MaterialIndex>>,
    ) {
        self.voxel_edits.set_region(min, max, voxel);
    }

    /// Clears the voxel edits in the box from `min` inclusive to `max`
    /// exclusive, so its voxels show what the world generates there again.
    /// A box that is empty or inverted along any axis clears nothing. Clear
    /// a chunk by passing its extent as the box, and one voxel with a box
    /// one voxel wide.
    ///
    /// The clear commits next `PreUpdate`, like a set. It removes the edits
    /// committed in the box and those set in it earlier this frame; voxels
    /// set after it in the same frame stay. Each chunk that loses an edit
    /// moves its edit sequence on by the voxels its commit changed, the
    /// edits it lost among them, and reports its
    /// [full delta](VoxelWorld::full_delta) in [`EditsCommitted`]: the edits
    /// it has left, none for a chunk cleared of all of them. Such a chunk
    /// stays in [`VoxelWorld::edited_chunks`], so the clear reaches worlds
    /// that join or load later.
    ///
    /// A cleared voxel reads the voxel its chunk last published until the
    /// chunk regenerates, since the voxel world can't run the world's
    /// generator for one voxel. A set voxel reads back at once; a cleared one
    /// does not. Chunks that showed a removed edit regenerate, and
    /// [`ChunkPublished`] says when one has.
    ///
    /// A clear removes edits in front of the player, and other worlds see it.
    /// A world receiving another world's edits never clears to catch up
    /// with it, since that moves its sequences past the sender's, and the
    /// sender's next deltas are then skipped as already applied: it forgets
    /// with [`VoxelWorld::forget_edits`] instead.
    ///
    /// [`EditsCommitted`]: crate::prelude::EditsCommitted
    pub fn clear_voxels_in(&mut self, min: IVec3, max: IVec3) {
        self.voxel_edits.clear_region(min, max);
    }

    /// Clears every voxel edit in the world, as
    /// [`VoxelWorld::clear_voxels_in`] does for a box: each edited chunk
    /// reports an empty full delta and regenerates.
    pub fn clear_edits(&mut self) {
        self.voxel_edits.clear_all();
    }

    /// Forgets every voxel edit and every chunk's edit sequence, at once:
    /// edits set this frame go too, and [`VoxelWorld::edited_chunks`] is
    /// empty right after. Chunks that showed an edit regenerate. Nothing is
    /// reported in `EditsCommitted`, so no other world hears of it.
    ///
    /// Forget makes room for another world's edits: before loading a save,
    /// before joining a server again, or before switching to a new seed. A
    /// chunk with no sequence takes the next full delta it is given, and
    /// reads the next incremental one as a gap, so the other world's edits
    /// arrive whole. Loading a save into a world that has edits is forget,
    /// then [`VoxelWorld::apply_delta`] of each saved full delta: the saved
    /// sequences become the world's. Clearing first instead would leave
    /// sequences newer than the saved ones, which would then be skipped.
    ///
    /// To remove edits in front of the player, so other worlds see them go,
    /// use [`VoxelWorld::clear_voxels_in`] or [`VoxelWorld::clear_edits`].
    pub fn forget_edits(&mut self) {
        self.voxel_edits.forget();
    }

    /// Applies an edit delta from another world, if it continues from the
    /// edit sequence of its chunk here. Returns `Ok` for a delta applied or
    /// one already applied, and an [`EditGap`] for one that doesn't continue,
    /// which is dropped: ask the sender for the chunk's full delta and apply
    /// that. The [`edits`](crate::edits) module docs give the rule, and the
    /// channel and recovery flows a game builds around it.
    ///
    /// The delta's voxels commit with the voxels set this frame, in the order
    /// they were set and applied, and the chunk takes the delta's edit
    /// sequence. A full delta replaces the chunk's edits: those it doesn't
    /// carry are removed, along with the voxels set in the chunk earlier this
    /// frame, and the chunks showing them regenerate. A chunk that isn't
    /// spawned keeps the delta's voxels, and shows them once it spawns.
    ///
    /// Called from `Update`, the delta commits in the next `PreUpdate`. Its
    /// sequence counts towards the next delta for the chunk right away, so
    /// two deltas for one chunk can be applied in one frame.
    pub fn apply_delta(
        &mut self,
        delta: EditDelta<C::MaterialIndex>,
    ) -> Result<(), EditGap> {
        self.voxel_edits.apply(delta)
    }

    /// The full delta of the level-0 chunk at `chunk_pos`: every voxel edit
    /// it has, at its edit sequence. A chunk with no edits gives an empty one
    /// at sequence 0.
    ///
    /// It reads committed edits only, so a voxel set this frame isn't in it
    /// until the next commit.
    pub fn full_delta(&self, chunk_pos: IVec3) -> EditDelta<C::MaterialIndex> {
        self.voxel_edits.full_delta(chunk_pos)
    }

    /// Every level-0 chunk position with voxel edits, in no particular order,
    /// with its edit sequence. A chunk whose edits were all removed is listed
    /// too, with no edits, so that the removal reaches other worlds.
    ///
    /// It reads committed edits only, like [`VoxelWorld::full_delta`].
    pub fn edited_chunks(&self) -> Vec<(IVec3, u64)> {
        self.voxel_edits.edited_chunks()
    }

    /// Get a sendable closure that can be used to get the voxel at the given position
    /// This is useful for spawning tasks that need to access the voxel world
    pub fn get_voxel_fn(
        &self,
    ) -> Arc<dyn Fn(IVec3) -> WorldVoxel<C::MaterialIndex> + Send + Sync> {
        let voxel_edits = self.voxel_edits.reader();
        let chunk_map = self.chunk_map.get_map();
        let generator = self.generator.generator.clone();

        Arc::new(move |position| {
            voxel_at(&voxel_edits, &chunk_map, generator.as_ref(), position)
        })
    }

    /// The published data of the chunk with the given key, or `None` if no chunk
    /// with that key is spawned or published.
    ///
    /// The level-0 chunk at a chunk position has the key
    /// `ChunkKey::new(chunk_pos, 0)`, where `chunk_pos` is
    /// `floor(voxel_position / CHUNK_SIZE)`; [`VoxelWorld::chunk_at`] finds the
    /// key of the chunk covering a voxel at any level.
    pub fn get_chunk_data(&self, key: ChunkKey) -> Option<ChunkData<C::MaterialIndex>> {
        self.chunk_map.get_map().read().unwrap().get(&key).cloned()
    }

    pub fn get_chunk_data_fn(
        &self,
    ) -> Arc<dyn Fn(ChunkKey) -> Option<ChunkData<C::MaterialIndex>> + Send + Sync> {
        let chunk_map = self.chunk_map.get_map();
        Arc::new(move |key| chunk_map.read().unwrap().get(&key).cloned())
    }

    /// Get the closes surface voxel to the given position
    /// Returns None if there is no surface voxel at or below the given position
    #[deprecated(since = "0.10.2", note = "Use raycast to find a surface instead")]
    pub fn get_closest_surface_voxel(
        &self,
        position: IVec3,
    ) -> Option<(IVec3, WorldVoxel<C::MaterialIndex>)> {
        let get_voxel = self.get_voxel_fn();
        let mut current_pos = position;
        let current_voxel = get_voxel(current_pos);

        let is_surface = |pos: IVec3| {
            let above = pos + IVec3::Y;
            (get_voxel(pos) != WorldVoxel::Unset && get_voxel(pos) != WorldVoxel::Air)
                && (get_voxel(above) == WorldVoxel::Unset
                    || get_voxel(above) == WorldVoxel::Air)
        };

        if current_voxel == WorldVoxel::Unset || current_voxel == WorldVoxel::Air {
            while !is_surface(current_pos) {
                current_pos -= IVec3::Y;
                if current_pos.y < -256 {
                    return None;
                }
            }

            return Some((current_pos, get_voxel(current_pos)));
        }

        None
    }

    /// Get a randowm surface voxel within the given radius of the given position
    /// Returns None if no surface voxel was found within the given radius
    #[deprecated(since = "0.10.2", note = "Use raycast to find a surface instead")]
    pub fn get_random_surface_voxel(
        &self,
        position: IVec3,
        radius: u32,
    ) -> Option<(IVec3, WorldVoxel<C::MaterialIndex>)> {
        let mut tries = 0;

        while tries < 100 {
            tries += 1;

            let r = radius as f32;
            let x = rand::random::<f32>() * r * 2.0 - r;
            let z = rand::random::<f32>() * r * 2.0 - r;

            let pos = position + IVec3::new(x as i32, position.y, z as i32);
            #[allow(deprecated)]
            if let Some(result) = self.get_closest_surface_voxel(pos) {
                return Some(result);
            }
        }

        None
    }

    /// Get first surface voxel at the given Vec2 position
    #[deprecated(since = "0.10.2", note = "Use raycast to find a surface instead")]
    pub fn get_surface_voxel_at_2d_pos(
        &self,
        pos_2d: Vec2,
    ) -> Option<(IVec3, WorldVoxel<C::MaterialIndex>)> {
        #[allow(deprecated)]
        self.get_closest_surface_voxel(IVec3 {
            x: pos_2d.x.floor() as i32,
            y: 256,
            z: pos_2d.y.floor() as i32,
        })
    }

    /// Get the first solid voxel intersecting with the given ray.
    /// The `filter` function can be used to filter out voxels that should not be considered for the raycast.
    ///
    /// The ray and the hit are in the world's grid space, which is world
    /// space while the world's root sits at the identity. Under a moved or
    /// turned root, carry a world-space ray into the root's frame first.
    /// Only the world's own voxels are hit, so the ray passes through
    /// sub-grids; with the `sub_grids` feature, `raycast_grids` tests them
    /// too.
    ///
    /// The ray is traced through the bounds of the published chunks, reading
    /// voxels as [`get_voxel`](Self::get_voxel) does, so within those bounds a
    /// voxel no chunk covers is what its chunk's fill hint says.
    ///
    /// Returns a `VoxelRaycastResult` with position, normal and voxel info. The position is given in the world's grid space.
    /// Returns `None` if no voxel was intersected
    ///
    /// # Example
    /// ```
    /// use bevy::prelude::*;
    /// use bevy_voxel_world::prelude::*;
    ///
    /// fn do_raycast(
    ///     voxel_world: VoxelWorld<DefaultWorld>,
    ///     camera_info: Query<(&Camera, &GlobalTransform), With<VoxelWorldCamera<DefaultWorld>>>,
    ///     mut cursor_evr: MessageReader<CursorMoved>,
    /// ) {
    ///     for ev in cursor_evr.read() {
    ///         // Get a ray from the cursor position into the world
    ///         let (camera, cam_gtf) = camera_info.single().unwrap();
    ///         let Ok(ray) = camera.viewport_to_world(cam_gtf, ev.position) else {
    ///            return;
    ///         };
    ///
    ///         if let Some(result) = voxel_world.raycast(ray, &|(_pos, _vox)| true) {
    ///             println!("vox_pos: {:?}, normal: {:?}, vox: {:?}", result.position, result.normal, result.voxel);
    ///         }
    ///     }
    /// }
    /// ```
    pub fn raycast(
        &self,
        ray: Ray3d,
        filter: &impl Fn((Vec3, WorldVoxel<C::MaterialIndex>)) -> bool,
    ) -> Option<VoxelRaycastResult<C::MaterialIndex>> {
        let raycast_fn = self.raycast_fn();
        raycast_fn(ray, filter)
    }

    /// Get a sendable closure that can be used to raycast into the voxel world.
    ///
    /// It casts as [`raycast`](Self::raycast) does: the ray and the hit are
    /// in the world's grid space, which is world space while the world's
    /// root sits at the identity, and only the world's own voxels are hit.
    pub fn raycast_fn(&self) -> Arc<RaycastFn<C::MaterialIndex>> {
        let chunk_map = self.chunk_map.get_map();
        let get_voxel = self.get_voxel_fn();

        Arc::new(move |ray, filter| {
            let bounds = ChunkMap::<C, C::MaterialIndex>::get_world_bounds(
                &chunk_map.read().unwrap(),
            );
            let hit = raycast::trace(
                ray,
                &bounds,
                f32::MAX,
                &*get_voxel,
                |position, voxel| filter.call((position.as_vec3(), voxel)),
            )?;
            Some(VoxelRaycastResult {
                position: hit.position.as_vec3(),
                normal: hit.face.try_into().ok(),
                voxel: hit.voxel,
            })
        })
    }
}

/// Returns a tuple of the chunk position and the voxel position within the chunk.
#[inline]
pub fn get_chunk_voxel_position(position: IVec3) -> (IVec3, UVec3) {
    let chunk_position = chunk_containing(position);
    let voxel_position = (position - chunk_position * CHUNK_SIZE_I).as_uvec3() + 1;

    (chunk_position, voxel_position)
}

/// Returns the voxel at `position`: its voxel edit if it has one, else its
/// voxel in the published data of the finest chunk covering it, else the
/// voxel the fill hint of its level-0 chunk says is everywhere in it.
pub(crate) fn voxel_at<I: std::hash::Hash + Copy + PartialEq + 'static>(
    voxel_edits: &VoxelEditReader<I>,
    chunk_map: &RwLock<ChunkMapData<I>>,
    generator: &dyn VoxelWorldGenerator<I>,
    position: IVec3,
) -> WorldVoxel<I> {
    if let Some(voxel) = edit_step(voxel_edits, position) {
        return voxel;
    }
    let published = chunk_map
        .read()
        .unwrap()
        .finest_covering(position)
        .and_then(|chunk_data| chunk_data.get_voxel_at_world_position(position));
    published
        .or_else(|| hint_step(generator.fill_hint(ChunkKey::containing(position, 0))))
        .unwrap_or(WorldVoxel::Unset)
}
