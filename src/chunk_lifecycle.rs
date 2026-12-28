///
/// Chunk lifecycle
/// The state of every chunk, the chunk tasks that generate and mesh chunks, and
/// publishing their results. Spawn and retire decisions and voxel edits are
/// made elsewhere and reach the lifecycle as `ChunkRequests`.
///
use std::{
    collections::VecDeque,
    marker::PhantomData,
    sync::{Arc, Mutex, RwLockReadGuard},
};

use bevy::{
    math::Affine3A,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    tasks::{AsyncComputeTaskPool, Task},
};
use futures_lite::future;

use crate::{
    blended_order::{self, FirstSort, SortCamera},
    chunk::{
        chunk_containing, padding_depth, Chunk, ChunkData, ChunkKey, ChunkTask,
        LevelCounts,
    },
    chunk_map::{ChunkMap, ChunkMapData, ChunkMapRemoveBuffer, ChunkMapUpdateBuffer},
    configuration::{
        FillHint, LodLevel, RayPassage, TextureIndexMapperFn, VoxelWorldConfig,
    },
    generator::{ChunkAnswer, MeshLookup, SharedGenerator, WorldGenerator},
    grid::{GridId, GridKey, GridTable, PerGrid},
    material_table::{MaterialTable, WorldMaterials},
    materials::MaterialSet,
    mesh_cache::{GroupMeshes, MeshCache, MeshCacheInsertBuffer, MeshRef},
    meshing::{hash_material, MaterialSlots, MeshingMaterials, MAX_BINARY_MESH_EXTENT},
    pool_budget::{JobKind, PendingChunks, PoolBudget, Start},
    prelude::default_chunk_meshing_delegate,
    streaming_policy::{CameraPosition, StartOrder},
    translucency::BlendedOrder,
    voxel::WorldVoxel,
    voxel_edits::{
        chunks_including_box, ChangeSet, ChunkEdits, ChunkRange, EditedBox, VoxelEdits,
    },
    voxel_world::{
        ChunkEvent as ChunkMessage, ChunkEventType, ChunkPublished, ChunkWillDespawn,
        ChunkWillRemesh, ChunkWillSpawn, ChunkWillUpdate, VoxelWorldCamera,
    },
    voxel_world_internal::{NeedsMaterial, SpawnMeshes},
};

pub mod bench;

/// Where a chunk is in the chunk lifecycle, as seen from outside the crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChunkStatus {
    /// The chunk exists and is waiting for a chunk task to start.
    ///
    /// A chunk whose generator doesn't have its voxels yet stays Pending
    /// until the generator has them.
    Pending,
    /// The chunk's task is running.
    Generating,
    /// The chunk's latest task has been published. It may have no mesh.
    ///
    /// With `sub_grids`, a chunk a handover holds is Ready once its task has
    /// finished, and its result is published when the handover lands, as
    /// `ChunkPublished` tells.
    Ready,
    /// The chunk will be despawned on the next frame.
    Retiring,
}

/// The chunk state of a chunk. `T` is the handle of its running chunk task.
///
/// Public only because `VoxelWorld` queries it; this module isn't exported.
#[derive(Component)]
pub enum ChunkState<T: Send + Sync + 'static> {
    /// `priority` chunks start their chunk task before the others. They are
    /// the follow-ups of superseded tasks, chunks updating after a voxel
    /// edit and chunks spawned with priority. `kind` is the kind of task the
    /// chunk waits for.
    Pending {
        priority: bool,
        kind: TaskKind,
    },
    /// `kind` is the kind of the running task, kept for the task that starts
    /// again if its cached mesh expires. `superseded` turns `Some` when a
    /// voxel edit, a regenerate request or a remesh request makes the inputs
    /// of the running task stale. A follow-up task starts once this one is
    /// published.
    Generating {
        task: T,
        kind: TaskKind,
        superseded: Option<FollowUp>,
    },
    Ready,
    /// `kept` turns true once the chunk has been Retiring for a whole frame.
    Retiring {
        kept: bool,
    },
}

/// What a chunk task starts from and what it publishes.
///
/// The kinds are ordered by how much of the chunk they redo, and a chunk
/// owed two kinds of task owes the larger one, since it redoes the work of
/// the smaller one too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskKind {
    /// Meshes the published voxels of the chunk again, after a change of how
    /// a material draws. It skips generating and solving light, and publishes
    /// only the meshes, so the chunk map, the light and `ChunkPublished` see
    /// nothing.
    Remesh,
    /// Generates the chunk over its published voxels and voxel edits, solves
    /// its light, meshes it and publishes it all. The first task of a chunk
    /// and the task after a voxel edit are of this kind.
    Update,
    /// Generates the chunk with none of its published voxels, as an update
    /// does otherwise.
    Regenerate,
}

impl TaskKind {
    /// Returns the kind of task that does the work of both `self` and
    /// `other`.
    pub(crate) fn and(self, other: Self) -> Self {
        self.max(other)
    }
}

/// The task that follows a superseded task once that one is published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FollowUp {
    /// The kind of the follow-up task.
    pub kind: TaskKind,
}

/// Something that happens to a chunk.
pub(crate) enum ChunkEvent<T> {
    /// A chunk task started for the chunk.
    TaskStarted(T),
    /// The chunk's task finished with a result to publish.
    TaskFinished,
    /// The chunk's task relied on a cached mesh that expired before it finished.
    CachedMeshExpired,
    /// A voxel edit made the chunk's voxel data stale.
    Edited,
    /// The chunk must regenerate: its published voxel data is stale and its
    /// next task can't reuse it.
    Regenerate,
    /// The chunk must mesh again: its meshes were made under a declaration
    /// of how materials draw that has since changed.
    Remesh,
    /// The chunk was chosen for despawning.
    Retire,
    /// The despawn step of a frame ran.
    DespawnStep,
}

/// What the lifecycle systems do after a transition, beyond storing the new state.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Effect {
    None,
    /// Publish the finished task's result.
    Publish,
    /// The chunk started retiring; announce it.
    AnnounceRetiring,
    /// Despawn the chunk.
    Despawn,
}

impl<T: Send + Sync + 'static> ChunkState<T> {
    /// Moves the chunk to its next state and returns what remains to be done.
    pub(crate) fn apply(&mut self, event: ChunkEvent<T>) -> Effect {
        let state = std::mem::replace(self, ChunkState::Ready);
        let (state, effect) = transition(state, event);
        *self = state;
        effect
    }

    pub fn status(&self) -> ChunkStatus {
        match self {
            ChunkState::Pending { .. } => ChunkStatus::Pending,
            ChunkState::Generating { .. } => ChunkStatus::Generating,
            ChunkState::Ready => ChunkStatus::Ready,
            ChunkState::Retiring { .. } => ChunkStatus::Retiring,
        }
    }

    fn has_priority(&self) -> bool {
        matches!(self, ChunkState::Pending { priority: true, .. })
    }
}

/// The rules of the chunk lifecycle: the state a chunk moves to when `event`
/// happens to it in `state`.
///
/// Retiring is the only way a running chunk task is dropped.
pub(crate) fn transition<T: Send + Sync + 'static>(
    state: ChunkState<T>,
    event: ChunkEvent<T>,
) -> (ChunkState<T>, Effect) {
    use ChunkEvent as E;
    use ChunkState as S;

    match (state, event) {
        (S::Retiring { kept: false }, E::DespawnStep) => {
            (S::Retiring { kept: true }, Effect::None)
        }
        (S::Retiring { kept: true }, E::DespawnStep) => {
            (S::Retiring { kept: true }, Effect::Despawn)
        }
        (state @ S::Retiring { .. }, _) => (state, Effect::None),
        (_, E::Retire) => (S::Retiring { kept: false }, Effect::AnnounceRetiring),
        (S::Pending { kind, .. }, E::TaskStarted(task)) => (
            S::Generating {
                task,
                kind,
                superseded: None,
            },
            Effect::None,
        ),
        // A remesh follow-up waits in start order, as the remesh of a Ready
        // chunk does, since a change of declaration reaches every chunk.
        (S::Generating { superseded, .. }, E::TaskFinished) => {
            let state = match superseded {
                Some(FollowUp { kind }) => S::Pending {
                    priority: kind != TaskKind::Remesh,
                    kind,
                },
                None => S::Ready,
            };
            (state, Effect::Publish)
        }
        // The chunk's task already started once, so it shouldn't wait behind
        // the other Pending chunks again. Nothing was published, so the task
        // that starts again owes the work of the dropped task too.
        (
            S::Generating {
                kind, superseded, ..
            },
            E::CachedMeshExpired,
        ) => (
            S::Pending {
                priority: true,
                kind: superseded.map_or(kind, |follow_up| kind.and(follow_up.kind)),
            },
            Effect::None,
        ),
        // The running task finishes and is published, then a follow-up starts.
        (
            S::Generating {
                task,
                kind,
                superseded,
            },
            event @ (E::Edited | E::Regenerate | E::Remesh),
        ) => {
            let owed = match event {
                E::Edited => TaskKind::Update,
                E::Regenerate => TaskKind::Regenerate,
                _ => TaskKind::Remesh,
            };
            (
                S::Generating {
                    task,
                    kind,
                    superseded: Some(FollowUp {
                        kind: superseded
                            .map_or(owed, |follow_up| follow_up.kind.and(owed)),
                    }),
                },
                Effect::None,
            )
        }
        (S::Pending { kind, .. }, E::Edited) => (
            S::Pending {
                priority: true,
                kind: kind.and(TaskKind::Update),
            },
            Effect::None,
        ),
        (S::Ready, E::Edited) => (
            S::Pending {
                priority: true,
                kind: TaskKind::Update,
            },
            Effect::None,
        ),
        // A regenerate request can reach every spawned chunk, so a chunk it
        // makes Pending starts in start order, nearest a camera first.
        (S::Pending { priority, .. }, E::Regenerate) => (
            S::Pending {
                priority,
                kind: TaskKind::Regenerate,
            },
            Effect::None,
        ),
        (S::Ready, E::Regenerate) => (
            S::Pending {
                priority: false,
                kind: TaskKind::Regenerate,
            },
            Effect::None,
        ),
        // A Pending chunk owes a remesh at least, and its task reads the
        // declaration when it starts.
        (S::Ready, E::Remesh) => (
            S::Pending {
                priority: false,
                kind: TaskKind::Remesh,
            },
            Effect::None,
        ),
        (state, _) => (state, Effect::None),
    }
}

/// The handle of a running chunk task of the voxel world `C`.
pub(crate) type ChunkTaskHandle<C> =
    Task<ChunkTask<C, <C as VoxelWorldConfig>::MaterialIndex>>;

/// The chunk state component of the voxel world `C`.
pub(crate) type ChunkStateOf<C> = ChunkState<ChunkTaskHandle<C>>;

/// The live chunks of the voxel world `C` by grid key, from spawning until
/// despawning.
///
/// The methods that take a `ChunkKey` or a voxel position read the world's
/// grid.
///
/// Public only because `VoxelWorld` reads it; this module isn't exported.
#[derive(Resource)]
pub struct ChunkIndex<C> {
    entities: GridTable<ChunkKey, Entity>,
    /// The grid key of every live chunk.
    pub(crate) keys: HashMap<Entity, GridKey>,
    /// How many chunks each grid has at each LOD level.
    levels: PerGrid<LevelCounts>,
    /// The entity of each sub-grid with live chunks, which its chunks'
    /// messages name.
    #[cfg(feature = "sub_grids")]
    owners: HashMap<GridId, Entity>,
    /// Chunks of ended sub-grids, dropped from the index, for
    /// `despawn_retired_chunks` to despawn: each chunk's entity and key, and
    /// the entity of its sub-grid.
    #[cfg(feature = "sub_grids")]
    ended: Vec<(Entity, GridKey, Entity)>,
    // Chunks by chunk state, so each lifecycle system only visits the chunks it
    // acts on. Ready chunks aren't tracked.
    /// Pending chunks with priority, oldest first. May hold chunks that have
    /// since moved on.
    priority: VecDeque<Entity>,
    /// The other Pending chunks, with their chunk keys.
    pending: HashMap<Entity, ChunkKey>,
    /// The Pending chunks waiting for data, with or without priority, and
    /// their chunk keys. A chunk leaves once it starts its task or stops
    /// being Pending.
    waiting_for_data: HashMap<Entity, ChunkKey>,
    generating: HashSet<Entity>,
    pub(crate) retiring: HashSet<Entity>,
    /// How many generated chunks disagreed with their fill hint. Counted in
    /// debug builds; the first one is reported.
    pub(crate) hint_mismatches: usize,
    /// Whether the world warned that the built-in mesher resamples a mesh
    /// shape over its limit down. The world warns once.
    warned_of_capped_mesh_shape: bool,
    _marker: PhantomData<C>,
}

impl<C> Default for ChunkIndex<C> {
    fn default() -> Self {
        Self {
            entities: GridTable::default(),
            keys: HashMap::new(),
            levels: PerGrid::new(LevelCounts::new()),
            #[cfg(feature = "sub_grids")]
            owners: HashMap::new(),
            #[cfg(feature = "sub_grids")]
            ended: Vec::new(),
            priority: VecDeque::new(),
            pending: HashMap::new(),
            waiting_for_data: HashMap::new(),
            generating: HashSet::new(),
            retiring: HashSet::new(),
            hint_mismatches: 0,
            warned_of_capped_mesh_shape: false,
            _marker: PhantomData,
        }
    }
}

impl<C> ChunkIndex<C> {
    pub fn get(&self, key: ChunkKey) -> Option<Entity> {
        self.get_in(GridKey::world(key))
    }

    #[inline]
    pub(crate) fn get_in(&self, key: GridKey) -> Option<Entity> {
        self.entities.get(&key).copied()
    }

    pub fn contains(&self, key: ChunkKey) -> bool {
        self.contains_in(GridKey::world(key))
    }

    #[inline]
    pub(crate) fn contains_in(&self, key: GridKey) -> bool {
        self.entities.contains(&key)
    }

    /// Whether the world's chunk at `key` exists and is Retiring.
    pub(crate) fn is_retiring(&self, key: ChunkKey) -> bool {
        self.get(key)
            .is_some_and(|entity| self.retiring.contains(&entity))
    }

    /// Whether the chunk at `key` exists and is Retiring.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn is_retiring_in(&self, key: GridKey) -> bool {
        self.get_in(key)
            .is_some_and(|entity| self.retiring.contains(&entity))
    }

    /// The key of the finest chunk that covers the voxel at `voxel_position`,
    /// if any chunk does.
    pub fn chunk_at(&self, voxel_position: IVec3) -> Option<ChunkKey> {
        self.covering_chunk(chunk_containing(voxel_position))
    }

    /// The key of the world's finest chunk that covers the level-0 chunk at
    /// `chunk_position`, if any chunk does.
    pub(crate) fn covering_chunk(&self, chunk_position: IVec3) -> Option<ChunkKey> {
        self.covering_chunk_in(GridId::WORLD, chunk_position)
            .map(|key| key.key())
    }

    /// The key of `grid`'s finest chunk that covers the level-0 chunk at
    /// `chunk_position`, if any chunk does.
    pub(crate) fn covering_chunk_in(
        &self,
        grid: GridId,
        chunk_position: IVec3,
    ) -> Option<GridKey> {
        self.levels_in_use_in(grid).find_map(|lod_level| {
            let key =
                GridKey::new(grid, ChunkKey::containing_chunk(chunk_position, lod_level));
            self.entities.contains(&key).then_some(key)
        })
    }

    /// Returns the keys of the live chunks of the world, in no order.
    #[cfg_attr(not(feature = "light_propagation"), allow(dead_code))]
    pub(crate) fn world_keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.entities.grid_keys(GridId::WORLD).map(|key| key.key())
    }

    /// The world's LOD levels with chunks, finest first.
    pub(crate) fn levels_in_use(&self) -> impl Iterator<Item = LodLevel> + '_ {
        self.levels_in_use_in(GridId::WORLD)
    }

    /// `grid`'s LOD levels with chunks, finest first.
    pub(crate) fn levels_in_use_in(
        &self,
        grid: GridId,
    ) -> impl Iterator<Item = LodLevel> + '_ {
        self.levels.get(grid).unwrap_or(&LevelCounts::NONE).in_use()
    }

    /// How many live chunks `grid` has.
    pub(crate) fn chunk_count(&self, grid: GridId) -> usize {
        self.levels.get(grid).map_or(0, LevelCounts::total)
    }

    /// Adds a chunk that spawned Pending, with or without `priority`. A
    /// sub-grid's chunk spawns with the sub-grid's entity as `parent`.
    fn spawned(
        &mut self,
        key: GridKey,
        entity: Entity,
        priority: bool,
        parent: Option<Entity>,
    ) {
        #[cfg(feature = "sub_grids")]
        if let (false, Some(parent)) = (key.is_world(), parent) {
            self.owners.insert(key.grid(), parent);
        }
        let _ = parent;
        self.entities.insert(key, entity);
        self.keys.insert(entity, key);
        self.levels
            .get_or_insert_with(key.grid(), LevelCounts::new)
            .add(key.lod_level());
        if priority {
            self.priority.push_back(entity);
        } else {
            self.pending.insert(entity, key.key());
        }
    }

    /// Removes the chunk from the index, so its key can spawn again. Returns its
    /// grid key, or `None` if the index no longer holds it.
    pub(crate) fn despawned(&mut self, entity: Entity) -> Option<GridKey> {
        let key = self.keys.remove(&entity)?;
        self.entities.remove(&key);
        self.levels
            .get_or_insert_with(key.grid(), LevelCounts::new)
            .remove(key.lod_level());
        #[cfg(feature = "sub_grids")]
        if !key.is_world() && self.chunk_count(key.grid()) == 0 {
            self.owners.remove(&key.grid());
        }
        self.pending.remove(&entity);
        self.waiting_for_data.remove(&entity);
        self.generating.remove(&entity);
        self.retiring.remove(&entity);
        Some(key)
    }

    /// Returns how many Pending chunks are about to start a chunk task,
    /// counting chunks in the priority queue that may have moved on.
    ///
    /// Chunks waiting for data aren't counted. They take no start slot, so
    /// they leave the spawn budget to chunks that can start.
    pub(crate) fn to_start(&self) -> usize {
        (self.pending.len() + self.priority.len())
            .saturating_sub(self.waiting_for_data.len())
    }

    /// Returns the chunk keys of the chunks waiting for data, in their
    /// [`StartOrder`] from `cameras`, with `protected_distance` as the
    /// protected radius.
    ///
    /// It costs a sort of the chunks waiting for data.
    pub(crate) fn waiting_for_data(
        &self,
        cameras: &[CameraPosition],
        protected_distance: u32,
    ) -> Vec<ChunkKey> {
        let mut waiting: Vec<(StartOrder, ChunkKey)> = self
            .waiting_for_data
            .values()
            .map(|&key| (StartOrder::of(key, cameras, protected_distance), key))
            .collect();
        waiting.sort_unstable_by_key(|&(order, _)| order);
        waiting.into_iter().map(|(_, key)| key).collect()
    }

    /// Tells `budget` how many chunk tasks are running.
    fn report_running(&self, budget: &mut PoolBudget<C>) {
        budget.set_running(JobKind::Chunk, self.generating.len());
    }

    /// Applies `event` to the state of the chunk `key`, and files the chunk
    /// under its new state.
    fn apply<T: Send + Sync + 'static>(
        &mut self,
        entity: Entity,
        key: ChunkKey,
        state: &mut ChunkState<T>,
        event: ChunkEvent<T>,
    ) -> Effect {
        let before = (state.status(), state.has_priority());
        let effect = state.apply(event);
        let after = (state.status(), state.has_priority());
        if before != after {
            if before.0 == ChunkStatus::Pending && after.0 != ChunkStatus::Pending {
                self.waiting_for_data.remove(&entity);
            }
            match before {
                (ChunkStatus::Pending, false) => {
                    self.pending.remove(&entity);
                }
                // Left in the queue; starting tasks skips chunks no longer Pending.
                (ChunkStatus::Pending, true) => {}
                (ChunkStatus::Generating, _) => {
                    self.generating.remove(&entity);
                }
                (ChunkStatus::Retiring, _) => {
                    self.retiring.remove(&entity);
                }
                (ChunkStatus::Ready, _) => {}
            }
            match after {
                (ChunkStatus::Pending, true) => self.priority.push_back(entity),
                (ChunkStatus::Pending, false) => {
                    self.pending.insert(entity, key);
                }
                (ChunkStatus::Generating, _) => {
                    self.generating.insert(entity);
                }
                (ChunkStatus::Retiring, _) => {
                    self.retiring.insert(entity);
                }
                (ChunkStatus::Ready, _) => {}
            }
        }
        effect
    }
}

impl<C: VoxelWorldConfig> ChunkIndex<C> {
    /// The message `E` about the chunk `entity` at `key`, naming the chunk's
    /// grid. `None` for a sub-grid's chunk once the index holds no chunk of
    /// its grid.
    #[inline]
    pub(crate) fn message<E: ChunkEventType>(
        &self,
        key: GridKey,
        entity: Entity,
    ) -> Option<ChunkMessage<C, E>> {
        #[cfg(feature = "sub_grids")]
        if !key.is_world() {
            return self.sub_grid_message(key, entity);
        }
        Some(ChunkMessage::new(key.key(), entity))
    }

    /// [`message`](Self::message) for a sub-grid's chunk.
    #[cfg(feature = "sub_grids")]
    #[cold]
    #[inline(never)]
    fn sub_grid_message<E: ChunkEventType>(
        &self,
        key: GridKey,
        entity: Entity,
    ) -> Option<ChunkMessage<C, E>> {
        let owner = *self.owners.get(&key.grid())?;
        Some(ChunkMessage::in_grid(
            key.key(),
            entity,
            crate::sub_grid::Grid::SubGrid(owner),
        ))
    }

    /// Drops every chunk of `grid`, a sub-grid that has ended, from the index
    /// at once, queuing their data for removal and their entities for
    /// [`despawn_retired_chunks`](ChunkLifecycle::despawn_retired_chunks) to
    /// despawn later in the frame. So the caller needs no `Commands`, and no
    /// sync point after it. Its cost grows with the grid's chunks.
    ///
    /// A chunk out of the index is no longer visited by the chunk lifecycle,
    /// so it only waits there to despawn, and fires its `ChunkWillDespawn`
    /// as it does. Light hears of the despawn in the next frame, as of any
    /// chunk despawned late in the frame.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn despawn_grid(
        &mut self,
        grid: GridId,
        chunk_map_remove_buffer: &mut ChunkMapRemoveBuffer<C>,
    ) {
        let Some(&owner) = self.owners.get(&grid) else {
            return;
        };
        let chunks: Vec<Entity> = self
            .entities
            .grid_entries(grid)
            .map(|(_, entity)| *entity)
            .collect();
        for entity in chunks {
            if let Some(key) = self.despawned(entity) {
                self.ended.push((entity, key, owner));
                chunk_map_remove_buffer.push((key, entity));
            }
        }
    }
}

/// A chunk to spawn, and where and how it starts.
#[derive(Clone, Copy, Debug)]
pub struct SpawnRequest {
    pub(crate) key: GridKey,
    /// The entity the chunk spawns as a child of, if any.
    pub parent: Option<Entity>,
    /// Whether the chunk's first task starts ahead of the chunks without
    /// priority. Chunks with priority start oldest first.
    pub priority: bool,
    /// The chunk's transform, relative to `parent`.
    pub transform: Transform,
}

impl SpawnRequest {
    /// A chunk the streaming policy spawns: no priority, placed by its chunk
    /// key under `root`, the world's root when the world attaches its chunks
    /// to it.
    pub(crate) fn streamed(key: ChunkKey, root: Option<Entity>) -> Self {
        Self {
            key: GridKey::world(key),
            parent: root,
            priority: false,
            transform: Transform::from_translation(key.world_position() - 1.0),
        }
    }

    /// A chunk of the sub-grid whose entity is `sub_grid`, at the level-0
    /// `key` on its grid: a child of the sub-grid placed by its chunk key, as
    /// the world's chunks are under the root. It comes from a commit, so it
    /// starts with priority, as edited chunks do.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn sub_grid_chunk(key: GridKey, sub_grid: Entity) -> Self {
        Self {
            key,
            parent: Some(sub_grid),
            priority: true,
            transform: Transform::from_translation(key.key().world_position() - 1.0),
        }
    }
}

/// What the rest of the crate asks of the chunk lifecycle this frame.
///
/// Requests other than spawns are ignored for chunks that don't exist or are
/// Retiring.
///
/// Public only because `VoxelWorld` asks through it; this module isn't
/// exported.
#[derive(Resource)]
pub struct ChunkRequests<C: VoxelWorldConfig> {
    /// The level-0 chunks whose voxel edits changed in this frame's commit.
    /// Every chunk, at any LOD level, whose padded voxels include a changed
    /// voxel is now stale.
    pub(crate) edited: Vec<ChangeSet<C::MaterialIndex>>,
    /// Chunks to spawn.
    pub spawn: Vec<SpawnRequest>,
    /// Chunks to despawn.
    pub(crate) retire: Vec<GridKey>,
    /// Boxes of voxels whose chunks must regenerate: see
    /// [`regenerate_boxes`](Self::regenerate_boxes).
    regenerate: Mutex<Vec<EditedBox>>,
    /// Chunks that must regenerate whether or not a box reaches them: see
    /// [`regenerate_keys`](Self::regenerate_keys).
    regenerate_keys: Mutex<Vec<GridKey>>,
    /// Whether [`regenerate_boxes`](Self::regenerate_boxes) was asked since the streaming
    /// policy last took it: see [`take_regenerated`](Self::take_regenerated).
    regenerated: std::sync::atomic::AtomicBool,
    /// The kind of task every chunk of every grid holding a solid voxel needs
    /// after a change of the declaration of materials: see
    /// [`redo_every_chunk`](Self::redo_every_chunk).
    redo: Option<TaskKind>,
    /// Chunks whose meshes must be made again, each on its own: see
    /// [`remesh`](Self::remesh).
    remesh: Vec<Entity>,
    /// The material set the world takes at the next run of the
    /// chunk lifecycle, `Some(None)` going back to the hooks of the config: see
    /// [`set_materials`](Self::set_materials).
    pending_materials: Mutex<Option<Option<MaterialSet<C::MaterialIndex>>>>,
    /// Whether this frame's commit lands as one handover.
    #[cfg(feature = "sub_grids")]
    handover: bool,
    /// The sub-grids this frame's commit left with no solid voxel, whose
    /// chunks all retire with it.
    #[cfg(all(feature = "sub_grids", feature = "light_propagation"))]
    emptied: Vec<GridId>,
    /// Whether the next commit lands as one handover whatever it changes:
    /// see [`mark_handover`](Self::mark_handover).
    #[cfg(feature = "sub_grids")]
    handover_marked: std::sync::atomic::AtomicBool,
    _marker: PhantomData<C>,
}

impl<C: VoxelWorldConfig> Default for ChunkRequests<C> {
    fn default() -> Self {
        Self {
            edited: Vec::new(),
            spawn: Vec::new(),
            retire: Vec::new(),
            regenerate: Mutex::default(),
            regenerate_keys: Mutex::default(),
            regenerated: Default::default(),
            redo: None,
            remesh: Vec::new(),
            pending_materials: Mutex::default(),
            #[cfg(feature = "sub_grids")]
            handover: false,
            #[cfg(all(feature = "sub_grids", feature = "light_propagation"))]
            emptied: Vec::new(),
            #[cfg(feature = "sub_grids")]
            handover_marked: Default::default(),
            _marker: PhantomData,
        }
    }
}

#[cfg(feature = "sub_grids")]
impl<C: VoxelWorldConfig> ChunkRequests<C> {
    /// Makes the next commit land as one handover, as a commit that fills or
    /// empties a sub-grid does, for an operation whose commit leaves every
    /// sub-grid as full or empty as it was. It takes a shared borrow, so
    /// `VoxelWorld` can mark its edits.
    pub(crate) fn mark_handover(&self) {
        self.handover_marked
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Notes this frame's commit, which `flipped` says filled or emptied a
    /// sub-grid: it lands as one handover if it did, or if it was marked.
    pub(crate) fn note_commit(&mut self, flipped: bool) {
        let marked = std::mem::take(self.handover_marked.get_mut());
        self.handover = flipped || marked;
    }

    /// Notes the sub-grids this frame's commit left with no solid voxel.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn note_emptied(&mut self, emptied: Vec<GridId>) {
        self.emptied = emptied;
    }

    /// The sub-grids this frame's commit left with no solid voxel. Every
    /// chunk of each retires with the commit, so light relights none of
    /// them.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn emptied(&self) -> &[GridId] {
        &self.emptied
    }

    /// Whether this frame's commit lands as one handover, until
    /// `apply_requests` takes the commit's requests.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn lands_as_handover(&self) -> bool {
        self.handover
    }
}

impl<C: VoxelWorldConfig> ChunkRequests<C> {
    /// Asks every spawned chunk of the grid of each of `boxes`, at any LOD
    /// level, whose padded voxels include a voxel of the box to regenerate:
    /// its next chunk task starts with none of its published voxel data, so
    /// it publishes the voxels of the generator with the voxel edits over
    /// them.
    ///
    /// A chunk whose task is running lets that task publish, and regenerates
    /// in the task that follows. It takes a shared borrow, so systems holding
    /// `Res` of the requests can ask too; the next `apply_requests` picks the
    /// boxes up.
    pub(crate) fn regenerate_boxes(&self, boxes: impl IntoIterator<Item = EditedBox>) {
        self.regenerate.lock().unwrap().extend(boxes);
        self.regenerated
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns and clears the flag that tells the streaming policy to
    /// revisit previously hinted chunks after a regeneration request.
    pub(crate) fn take_regenerated(&mut self) -> bool {
        std::mem::take(self.regenerated.get_mut())
    }

    /// Asks the spawned chunks at `keys` to regenerate, as
    /// [`regenerate_boxes`](Self::regenerate_boxes) does for the chunks a box
    /// reaches. A key with no spawned chunk is skipped.
    #[cfg_attr(not(feature = "light_propagation"), allow(dead_code))]
    pub(crate) fn regenerate_keys(&self, keys: impl IntoIterator<Item = GridKey>) {
        self.regenerate_keys.lock().unwrap().extend(keys);
    }

    /// Asks every spawned chunk of every grid whose published voxels the
    /// change of declaration reaches to run a task of `kind`, a remesh or a
    /// regenerate. Two requests before the next `apply_requests` ask for the
    /// larger of their kinds.
    pub(crate) fn redo_every_chunk(&mut self, kind: TaskKind) {
        self.redo = Some(self.redo.map_or(kind, |redo| redo.and(kind)));
    }

    /// Asks the chunks `chunks` to mesh again from the voxels and light they
    /// have, as a remesh of every chunk would, but each on its own.
    pub(crate) fn remesh(&mut self, chunks: impl IntoIterator<Item = Entity>) {
        self.remesh.extend(chunks);
    }

    /// Asks the world to take `set` at the next run of the chunk lifecycle,
    /// in place of any set asked for before. It takes a shared borrow, so
    /// `VoxelWorld` can ask.
    pub(crate) fn set_materials(&self, set: Option<MaterialSet<C::MaterialIndex>>) {
        *self.pending_materials.lock().unwrap() = Some(set);
    }

    /// Asks the world to take `set` again at the next run of the chunk
    /// lifecycle, unless a set was asked for since the last was taken.
    pub(crate) fn set_materials_unless_asked(&self, set: MaterialSet<C::MaterialIndex>) {
        self.pending_materials
            .lock()
            .unwrap()
            .get_or_insert_with(|| Some(set));
    }

    /// Takes the material set asked for since the last call, if any.
    pub(crate) fn take_materials(
        &mut self,
    ) -> Option<Option<MaterialSet<C::MaterialIndex>>> {
        self.pending_materials.get_mut().unwrap().take()
    }
}

/// The systems of the chunk lifecycle of the voxel world `C`.
pub(crate) struct ChunkLifecycle<C>(PhantomData<C>);

impl<C: VoxelWorldConfig> ChunkLifecycle<C> {
    /// Forgets chunks whose entities were despawned by something other than the
    /// lifecycle, such as a game system, and queues their data for removal.
    ///
    /// Chunks the lifecycle despawned itself have already left the index, so they
    /// are skipped.
    pub fn forget_despawned_chunks(
        mut removed: RemovedComponents<ChunkStateOf<C>>,
        mut index: ResMut<ChunkIndex<C>>,
        mut chunk_map_remove_buffer: ResMut<ChunkMapRemoveBuffer<C>>,
    ) {
        for entity in removed.read() {
            if let Some(key) = index.despawned(entity) {
                chunk_map_remove_buffer.push((key, entity));
            }
        }
    }

    /// Applies this frame's requests: edits, then spawns and retirements.
    ///
    /// With `sub_grids`, the chunks a commit landing as a handover makes
    /// stale, spawns or retires join that handover, and a sub-grid chunk it
    /// retires keeps showing until the handover lands.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn apply_requests(
        mut commands: Commands,
        mut requests: ResMut<ChunkRequests<C>>,
        mut index: ResMut<ChunkIndex<C>>,
        mut chunks: Query<&mut ChunkStateOf<C>>,
        chunk_map: Res<ChunkMap<C, C::MaterialIndex>>,
        configuration: Res<C>,
        mut budget: ResMut<PoolBudget<C>>,
        mut messages: (
            MessageWriter<ChunkWillUpdate<C>>,
            MessageWriter<ChunkWillDespawn<C>>,
        ),
        #[cfg(feature = "sub_grids")] mut handovers: ResMut<
            crate::sub_grid::handover::Handovers<C>,
        >,
        update_buffer: Res<ChunkMapUpdateBuffer<C, C::MaterialIndex>>,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("apply_requests").entered();
        let (ev_update, ev_despawn) = &mut messages;
        let requests = &mut *requests;
        #[cfg(feature = "sub_grids")]
        let mut joining = handovers.joining(std::mem::take(&mut requests.handover));

        let mut levels = GridLevels::default();
        let mut stale: HashSet<GridKey> = HashSet::new();
        for set in requests.edited.drain(..) {
            // A set that changed no voxel moved only its chunk's edit
            // sequence, as two applied deltas setting a voxel and back do.
            // Light holds the chunk's inputs at the edit stamp it read them
            // at, and treats them as stale once the stamp moves, so the
            // level-0 chunk takes a new task, which reads them at the new one.
            #[cfg(feature = "light_propagation")]
            if set.voxels.is_empty() {
                stale.insert(GridKey::level_0(set.grid, set.chunk));
            }
            let levels = levels.of(set.grid, &index, configuration.as_ref());
            for voxels in set.stale_boxes() {
                for &(lod_level, padding) in levels {
                    stale.extend(chunks_including_box(voxels, lod_level, padding));
                }
            }
        }
        regenerate_requested(
            requests,
            &mut index,
            &mut chunks,
            &mut levels,
            configuration.as_ref(),
            &mut stale,
            ev_update,
        );
        if let Some(kind) = requests.redo.take() {
            let newest = NewestData {
                chunk_map: &chunk_map.get_read_lock(),
                update_buffer: &update_buffer,
                #[cfg(feature = "sub_grids")]
                handovers: &handovers,
            };
            redo_requested(kind, &mut index, &mut chunks, &newest, &stale, ev_update);
        }
        for entity in requests.remesh.drain(..) {
            let Some(&key) = index.keys.get(&entity) else {
                continue;
            };
            if let Ok(mut state) = chunks.get_mut(entity) {
                index.apply(entity, key.key(), &mut state, ChunkEvent::Remesh);
            }
        }
        for key in stale {
            let Some(entity) = index.get_in(key) else {
                continue;
            };
            if let Ok(mut state) = chunks.get_mut(entity) {
                index.apply(entity, key.key(), &mut state, ChunkEvent::Edited);
                #[cfg(feature = "sub_grids")]
                match state.status() {
                    ChunkStatus::Retiring => {}
                    status => {
                        joining.stale(entity, key, status == ChunkStatus::Generating)
                    }
                }
            }
            if let Some(message) = index.message(key, entity) {
                ev_update.write(message);
            }
        }

        for request in requests.spawn.drain(..) {
            let key = request.key;
            if index.contains_in(key) {
                continue;
            }
            let mut chunk_entity = commands.spawn((
                ChunkStateOf::<C>::Pending {
                    priority: request.priority,
                    kind: TaskKind::Update,
                },
                request.transform,
            ));
            let entity = chunk_entity.id();
            let chunk = Chunk::<C>::new(
                key,
                entity,
                configuration.chunk_data_shape(key.lod_level()),
                configuration.chunk_meshing_shape(key.lod_level()),
            );
            // A sub-grid's chunk spawns as a child of the sub-grid.
            #[cfg(feature = "sub_grids")]
            let chunk = match request.parent.filter(|_| !key.is_world()) {
                Some(sub_grid) => chunk.of_sub_grid(sub_grid),
                None => chunk,
            };
            chunk_entity.insert(chunk);
            // A parent despawned before the commands apply, as a sub-grid
            // can be, leaves the chunk with no parent.
            if let Some(parent) = request.parent {
                chunk_entity.insert(ChildOf(parent));
            }
            index.spawned(key, entity, request.priority, request.parent);
            // Only a commit spawns a sub-grid's chunks.
            #[cfg(feature = "sub_grids")]
            if !key.is_world() {
                joining.spawned(entity, key);
            }
        }

        for key in requests.retire.drain(..) {
            let Some(entity) = index.get_in(key) else {
                continue;
            };
            // Only a commit retires a sub-grid's chunks, so a handover holds
            // them, where the streaming policy's retire of a world chunk
            // takes it out of its handover.
            #[cfg(feature = "sub_grids")]
            if !key.is_world() && handovers.holds_retire(&mut joining, entity, key) {
                continue;
            }
            let Ok(mut state) = chunks.get_mut(entity) else {
                continue;
            };
            if index.apply(entity, key.key(), &mut state, ChunkEvent::Retire)
                == Effect::AnnounceRetiring
            {
                if let Some(message) = index.message(key, entity) {
                    ev_despawn.write(message);
                }
            }
        }
        #[cfg(feature = "sub_grids")]
        handovers.join(joining);
        // Retiring a chunk drops its running task.
        index.report_running(&mut budget);
    }

    /// Starts chunk tasks for Pending chunks, in the order and as many as the
    /// world's [`PoolBudget`] allows.
    ///
    /// Chunks without priority start in their [`StartOrder`]: chunks in a
    /// camera's protected radius, then the largest on screen. The chunks still
    /// Pending are ordered again next frame, from where the cameras are by then.
    #[allow(clippy::too_many_arguments)]
    pub fn start_chunk_tasks(
        mut index: ResMut<ChunkIndex<C>>,
        mut budget: ResMut<PoolBudget<C>>,
        mut chunks: Query<(&'static Chunk<C>, &'static mut ChunkStateOf<C>)>,
        frames: Query<(&Transform, Option<&ChildOf>), With<Chunk<C>>>,
        parents: Query<&GlobalTransform>,
        cameras: Query<(&Camera, &GlobalTransform), With<VoxelWorldCamera<C>>>,
        mut ev_chunk_will_remesh: MessageWriter<ChunkWillRemesh<C>>,
        mesh_cache: Res<MeshCache<C>>,
        voxel_edits: Res<VoxelEdits<C, C::MaterialIndex>>,
        chunk_map: Res<ChunkMap<C, C::MaterialIndex>>,
        configuration: Res<C>,
        generator: Res<WorldGenerator<C>>,
        materials: Res<WorldMaterials<C>>,
        #[cfg(feature = "light_propagation")] light: Option<
            Res<crate::light::LightSettings<C>>,
        >,
        update_buffer: Res<ChunkMapUpdateBuffer<C, C::MaterialIndex>>,
        #[cfg(feature = "sub_grids")] handovers: Res<
            crate::sub_grid::handover::Handovers<C>,
        >,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("start_chunk_tasks").entered();
        let cap = configuration.max_active_chunk_threads();
        if !budget.has_room(JobKind::Chunk, cap) {
            return;
        }

        let chunk_map_read_lock = chunk_map.get_read_lock();
        // The frame of the mesh of a chunk, from its transform under its
        // parent. A chunk spawned this frame has no global transform yet.
        let mesh_from_world = |entity: Entity| {
            let (transform, parent) = frames.get(entity).ok()?;
            let parent = parent
                .and_then(|parent| parents.get(parent.parent()).ok())
                .copied()
                .unwrap_or_default();
            Some(parent.mul_transform(*transform).affine().inverse())
        };
        let sorts_blended = !materials.table.all_opaque()
            && materials.blended_order() == BlendedOrder::Sorted;
        let mut pending = Pending::<C> {
            starter: TaskStarter {
                blended_cameras: sorts_blended.then(|| BlendedCameras {
                    cameras: cameras
                        .iter()
                        .filter(|(camera, _)| camera.is_active)
                        .map(|(camera, transform)| SortCamera::of(camera, transform))
                        .collect(),
                    mesh_from_world: &mesh_from_world,
                }),
                thread_pool: AsyncComputeTaskPool::get(),
                configuration: configuration.as_ref(),
                generator: &generator.generator,
                mesh_cache: mesh_cache.as_ref(),
                voxel_edits: voxel_edits.as_ref(),
                chunk_map: &chunk_map_read_lock,
                newest: NewestData {
                    chunk_map: &chunk_map_read_lock,
                    update_buffer: &update_buffer,
                    #[cfg(feature = "sub_grids")]
                    handovers: &handovers,
                },
                materials: &materials.table,
                material_slots: &materials.slots,
                set_mapper: materials.active_set.as_ref().map(|set| &set.mapper),
                #[cfg(feature = "light_propagation")]
                light: light.as_deref(),
            },
            index: &mut index,
            chunks: &mut chunks,
            ev_chunk_will_remesh: &mut ev_chunk_will_remesh,
            camera_positions: cameras
                .iter()
                .map(|(_, transform)| CameraPosition::new(transform.translation()))
                .collect(),
            protected_distance: configuration.min_despawn_distance(),
        };
        budget.start_chunk_tasks(cap, &mut pending);
    }

    /// Collects finished chunk tasks and publishes each one.
    ///
    /// A task whose cached mesh expired before it finished isn't published: its
    /// chunk goes back to Pending to start again.
    ///
    /// With `sub_grids`, a chunk a handover holds keeps its task's result
    /// unpublished, and each handover whose chunks are all ready lands here:
    /// see the `handover` module.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn collect_chunk_tasks(
        mut commands: Commands,
        mut index: ResMut<ChunkIndex<C>>,
        mut chunks: Query<(&Chunk<C>, &mut ChunkStateOf<C>, &Transform)>,
        mesh_assets: Option<ResMut<Assets<Mesh>>>,
        spawn_meshes: Res<SpawnMeshes<C>>,
        buffers: (
            ResMut<ChunkMapUpdateBuffer<C, C::MaterialIndex>>,
            ResMut<MeshCacheInsertBuffer<C>>,
        ),
        mesh_cache: Res<MeshCache<C>>,
        mut budget: ResMut<PoolBudget<C>>,
        materials: Res<WorldMaterials<C>>,
        #[cfg(feature = "light_propagation")] mut light_work: Option<
            ResMut<crate::light::relight::LightWork<C>>,
        >,
        #[cfg(feature = "sub_grids")] landing: (
            ResMut<crate::sub_grid::handover::Handovers<C>>,
            Res<ChunkMap<C, C::MaterialIndex>>,
            ResMut<ChunkMapRemoveBuffer<C>>,
            MessageWriter<ChunkPublished<C>>,
            MessageWriter<ChunkWillSpawn<C>>,
            MessageWriter<ChunkWillDespawn<C>>,
        ),
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("collect_chunk_tasks").entered();
        #[cfg(feature = "sub_grids")]
        let (
            mut handovers,
            chunk_map,
            mut chunk_map_remove_buffer,
            mut ev_chunk_published,
            mut ev_chunk_will_spawn,
            mut ev_chunk_will_despawn,
        ) = landing;
        let (mut chunk_map_update_buffer, mut mesh_cache_insert_buffer) = buffers;
        let mut mesh_assets = mesh_assets.filter(|_| spawn_meshes.0);

        let mut finished = Vec::new();
        for &entity in &index.generating {
            let Ok((_, mut state, _)) = chunks.get_mut(entity) else {
                continue;
            };
            let ChunkState::Generating { task, .. } = &mut *state else {
                continue;
            };
            if let Some(chunk_task) = future::block_on(future::poll_once(task)) {
                finished.push((entity, chunk_task));
            }
        }
        budget.set_finished_last_frame(JobKind::Chunk, finished.len());
        // The meshes made this frame, by the place of their entry in the
        // insert buffer. Tasks of chunks holding the same voxels that finish
        // in one frame share the meshes of the first, as they would share
        // the cached ones a frame later.
        let mut made: HashMap<u64, usize> = HashMap::new();

        for (entity, mut chunk_task) in finished {
            let Ok((chunk, mut state, transform)) = chunks.get_mut(entity) else {
                continue;
            };

            if chunk_task.disagrees_with_hint {
                index.hint_mismatches += 1;
                if index.hint_mismatches == 1 {
                    let hinted = match chunk_task.hint {
                        FillHint::Uniform(voxel) if voxel.is_solid() => "solid",
                        _ => "empty",
                    };
                    warn!(
                        "The chunk {} was hinted {hinted} but generated other voxels. \
                         A fill hint must hold for every voxel in the chunk; the \
                         streaming policy trusts it and leaves hinted chunks \
                         unspawned. Further mismatches in this world are not reported.",
                        chunk.key
                    );
                }
            }

            let mut user_bundle = None;
            let mesh = match mesh_assets.as_mut() {
                None => MeshDecision::Unchanged,
                Some(mesh_assets) => {
                    let hash = chunk_task.mesh_key();
                    let mesh_handle = if chunk_task.skips_mesh() {
                        None
                    } else if let Some(mesh_handle) = mesh_cache.get_mesh_handle(&hash) {
                        user_bundle = mesh_cache.get_user_bundle(&hash);
                        Some(mesh_handle)
                    } else if let Some(&at) = made.get(&hash) {
                        let (_, mesh_ref, made_bundle) = &mesh_cache_insert_buffer[at];
                        user_bundle = made_bundle.clone();
                        Some(mesh_ref.clone())
                    } else if let Some(meshes) = chunk_task.meshes.take() {
                        // The task dropped the meshes with no vertices, since
                        // the mesh slab allocator of Bevy can emit
                        // use-after-free errors when one is uploaded.
                        if meshes.is_empty() {
                            None
                        } else {
                            let meshes = meshes
                                .into_iter()
                                .map(|(group, mesh)| (group, mesh_assets.add(mesh)))
                                .collect();
                            let mesh_ref = Arc::new(GroupMeshes::new(
                                meshes,
                                chunk_task.blended_triangles.take(),
                                std::mem::take(&mut chunk_task.missing_slots),
                            ));
                            // The first chunk to show a blended mesh that
                            // resorts draws the one it made, and sorts it in
                            // place from then on.
                            if let Some(first_sort) = &mut chunk_task.first_sort {
                                first_sort.owns_mesh = true;
                            }
                            user_bundle = chunk_task.user_bundle.take();
                            made.insert(hash, mesh_cache_insert_buffer.len());
                            mesh_cache_insert_buffer.push((
                                hash,
                                mesh_ref.clone(),
                                user_bundle.clone(),
                            ));
                            Some(mesh_ref)
                        }
                    } else {
                        index.apply(
                            entity,
                            chunk.key,
                            &mut state,
                            ChunkEvent::CachedMeshExpired,
                        );
                        #[cfg(feature = "sub_grids")]
                        handovers.task_dropped(entity);
                        continue;
                    };
                    match mesh_handle {
                        Some(mesh) => MeshDecision::Shown {
                            mesh,
                            transform: *transform,
                        },
                        None => MeshDecision::Hidden,
                    }
                }
            };

            // A task that meshed before the world gave a material its slot
            // drew it in slot 0, so a chunk whose meshes did remeshes once
            // more.
            let lacks_slots = match &mesh {
                MeshDecision::Shown { mesh, .. }
                    if chunk_task.slots_count < materials.slots.count() =>
                {
                    let given: Vec<u64> = materials
                        .slots
                        .given_after(chunk_task.slots_count)
                        .map(hash_material)
                        .collect();
                    mesh.lack_slots_of(&given)
                }
                _ => false,
            };

            // The transition comes before publishing, so a superseded task's
            // follow-up starts whenever its result is published.
            let effect =
                index.apply(entity, chunk.key, &mut state, ChunkEvent::TaskFinished);
            if lacks_slots {
                index.apply(entity, chunk.key, &mut state, ChunkEvent::Remesh);
            }
            if effect == Effect::Publish {
                let finished = Finished::<C> {
                    entity,
                    key: chunk.grid_key(),
                    chunk_data: (!chunk_task.remeshes).then_some(chunk_task.chunk_data),
                    mesh,
                    first_sort: chunk_task.first_sort.take(),
                    user_bundle,
                    #[cfg(feature = "light_propagation")]
                    solved_light: chunk_task.solved_light.take(),
                };
                // A chunk a handover holds keeps its result until the
                // handover lands.
                #[cfg(feature = "sub_grids")]
                let Some(finished) = handovers.keep(finished) else {
                    continue;
                };
                publish(
                    finished,
                    &mut commands,
                    &mut chunk_map_update_buffer,
                    #[cfg(feature = "light_propagation")]
                    light_work.as_deref_mut(),
                );
            }
        }
        #[cfg(feature = "sub_grids")]
        handovers.land_ready(
            &mut index,
            &mut commands,
            &chunk_map,
            (&mut chunk_map_update_buffer, &mut chunk_map_remove_buffer),
            (
                &mut ev_chunk_published,
                &mut ev_chunk_will_spawn,
                &mut ev_chunk_will_despawn,
            ),
            #[cfg(feature = "light_propagation")]
            light_work.as_deref_mut(),
        );
        // Also counts the tasks of chunks despawned since the last report.
        index.report_running(&mut budget);
    }

    /// Publishes collected chunk data and meshes, and removes despawned chunks'
    /// data.
    pub fn flush_chunk_map_buffers(
        mut chunk_map_update_buffer: ResMut<ChunkMapUpdateBuffer<C, C::MaterialIndex>>,
        mut chunk_map_remove_buffer: ResMut<ChunkMapRemoveBuffer<C>>,
        mut ev_chunk_published: MessageWriter<ChunkPublished<C>>,
        mut ev_chunk_will_spawn: MessageWriter<ChunkWillSpawn<C>>,
        chunk_map: Res<ChunkMap<C, C::MaterialIndex>>,
        index: Res<ChunkIndex<C>>,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("flush_chunk_map_buffers").entered();
        chunk_map.apply_buffers(
            &mut chunk_map_update_buffer,
            &mut chunk_map_remove_buffer,
            &mut ev_chunk_published,
            &mut ev_chunk_will_spawn,
            &index,
        );
    }

    pub fn flush_mesh_cache_buffers(
        mut mesh_cache_insert_buffer: ResMut<MeshCacheInsertBuffer<C>>,
        mesh_cache: Res<MeshCache<C>>,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("flush_mesh_cache_buffers").entered();
        mesh_cache.apply_buffers(&mut mesh_cache_insert_buffer);
    }

    /// Despawns chunks that have been retiring for a frame.
    ///
    /// With `sub_grids`, it also despawns the chunks of ended sub-grids,
    /// which `SubGrids::forget_despawned` dropped from the index this frame,
    /// each with its `ChunkWillDespawn`.
    pub fn despawn_retired_chunks(
        mut commands: Commands,
        mut chunks: Query<(&Chunk<C>, &mut ChunkStateOf<C>)>,
        mut index: ResMut<ChunkIndex<C>>,
        mut chunk_map_remove_buffer: ResMut<ChunkMapRemoveBuffer<C>>,
        #[cfg(feature = "sub_grids")] mut ev_chunk_will_despawn: MessageWriter<
            ChunkWillDespawn<C>,
        >,
    ) {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("despawn_retired_chunks").entered();
        #[cfg(feature = "sub_grids")]
        for (entity, key, owner) in std::mem::take(&mut index.ended) {
            ev_chunk_will_despawn.write(ChunkWillDespawn::in_grid(
                key.key(),
                entity,
                crate::sub_grid::Grid::SubGrid(owner),
            ));
            commands.entity(entity).try_despawn();
        }
        let retiring: Vec<Entity> = index.retiring.iter().copied().collect();
        for entity in retiring {
            let Ok((chunk, mut state)) = chunks.get_mut(entity) else {
                continue;
            };
            if index.apply(entity, chunk.key, &mut state, ChunkEvent::DespawnStep)
                == Effect::Despawn
            {
                commands.entity(entity).despawn();
                if let Some(key) = index.despawned(entity) {
                    chunk_map_remove_buffer.push((key, entity));
                }
            }
        }
    }
}

/// Applies the regenerate requests in `requests`, by box and by key, to the
/// spawned chunks they reach, and announces the updates of those not in `stale`.
///
/// A chunk in `stale` stays there, so it is also marked edited and keeps an
/// edited chunk's place at the front: a clear in front of the player
/// regenerates its chunks as soon as a set would remesh them, while a
/// request to regenerate every chunk lets them wait in start order.
fn regenerate_requested<C: VoxelWorldConfig>(
    requests: &mut ChunkRequests<C>,
    index: &mut ChunkIndex<C>,
    chunks: &mut Query<&mut ChunkStateOf<C>>,
    levels: &mut GridLevels,
    configuration: &C,
    stale: &mut HashSet<GridKey>,
    ev_update: &mut MessageWriter<ChunkWillUpdate<C>>,
) {
    let boxes = std::mem::take(requests.regenerate.get_mut().unwrap());
    let keys = std::mem::take(requests.regenerate_keys.get_mut().unwrap());
    if boxes.is_empty() && keys.is_empty() {
        return;
    }
    let mut reached: HashSet<GridKey> = keys.into_iter().collect();
    for voxels in boxes {
        let levels = levels.of(voxels.grid, index, configuration);
        let ranges: Vec<(LodLevel, ChunkRange)> = levels
            .iter()
            .map(|&(lod_level, padding)| {
                (
                    lod_level,
                    ChunkRange::including_box(voxels, lod_level, padding),
                )
            })
            .collect();
        // A box can reach far more chunk positions than its grid has chunks,
        // as one asking every chunk to regenerate does, so such a box is
        // checked against each of the grid's chunks instead.
        let positions = ranges
            .iter()
            .map(|(_, range)| range.chunk_count())
            .fold(0, i64::saturating_add);
        if positions > index.chunk_count(voxels.grid) as i64 {
            reached.extend(index.entities.grid_keys(voxels.grid).filter(|key| {
                ranges.iter().any(|(lod_level, range)| {
                    *lod_level == key.lod_level() && range.contains(*key)
                })
            }));
            continue;
        }
        for &(lod_level, padding) in levels {
            reached.extend(
                chunks_including_box(voxels, lod_level, padding)
                    .filter(|key| index.contains_in(*key)),
            );
        }
    }
    for key in reached {
        let Some(entity) = index.get_in(key) else {
            continue;
        };
        if let Ok(mut state) = chunks.get_mut(entity) {
            index.apply(entity, key.key(), &mut state, ChunkEvent::Regenerate);
        }
        if !stale.contains(&key) {
            if let Some(message) = index.message(key, entity) {
                ev_update.write(message);
            }
        }
    }
}

/// Asks every chunk of every grid whose meshes or opacity counts a change of
/// the declaration of materials can change to run a task of `kind`, and
/// announces the updates of the chunks that regenerate and aren't in
/// `stale`.
///
/// Those are the chunks whose published voxels hold a solid voxel. A sub-grid
/// chunk that regenerates runs its task from the edits of its sub-grid, as
/// every task of a sub-grid chunk does. A remesh
/// leaves out the chunks that are opaque throughout too, whose faces are all
/// hidden whatever the declaration. A running task meshes under the old
/// declaration, and its chunk may publish solid voxels it hasn't published
/// yet, so every Generating chunk is asked too. A Pending chunk with no
/// published voxels needn't be: its first task reads the new declaration.
///
/// The voxels a chunk holds are those of its newest finished task, which
/// may still wait to be published: see [`NewestData`].
///
/// Each chunk keeps its meshes until its task publishes. A Ready chunk waits
/// in start order, nearest a camera first.
fn redo_requested<C: VoxelWorldConfig>(
    kind: TaskKind,
    index: &mut ChunkIndex<C>,
    chunks: &mut Query<&mut ChunkStateOf<C>>,
    newest: &NewestData<C>,
    stale: &HashSet<GridKey>,
    ev_update: &mut MessageWriter<ChunkWillUpdate<C>>,
) {
    let keys: Vec<GridKey> = index.entities.keys().collect();
    for key in keys {
        let Some(entity) = index.get_in(key) else {
            continue;
        };
        let Ok(mut state) = chunks.get_mut(entity) else {
            continue;
        };
        let holds = newest.get(key, entity).is_some_and(|data| match kind {
            TaskKind::Remesh => !data.is_empty && !data.all_opaque,
            _ => !data.is_empty,
        });
        if !holds && state.status() != ChunkStatus::Generating {
            continue;
        }
        let event = match kind {
            TaskKind::Remesh => ChunkEvent::Remesh,
            _ => ChunkEvent::Regenerate,
        };
        index.apply(entity, key.key(), &mut state, event);
        if kind != TaskKind::Remesh && !stale.contains(&key) {
            if let Some(message) = index.message(key, entity) {
                ev_update.write(message);
            }
        }
    }
}

/// Where the voxel data of the newest finished task of a chunk is.
///
/// The chunk map can lag behind the newest task of a chunk: a flush skipped
/// while another thread reads the chunk map leaves the data in the update
/// buffer, and a handover keeps the result of a chunk it holds unpublished.
/// A remesh, or a redo after a change of the declaration, must read that
/// newest data, or it would show voxels the chunk no longer holds.
pub(crate) struct NewestData<'a, C: VoxelWorldConfig> {
    pub chunk_map: &'a ChunkMapData<C::MaterialIndex>,
    pub update_buffer: &'a ChunkMapUpdateBuffer<C, C::MaterialIndex>,
    #[cfg(feature = "sub_grids")]
    pub handovers: &'a crate::sub_grid::handover::Handovers<C>,
}

impl<C: VoxelWorldConfig> NewestData<'_, C> {
    /// Returns the voxel data of the newest finished task of the chunk
    /// `entity` with the key `key`, or `None` if it has none.
    fn get(&self, key: GridKey, entity: Entity) -> Option<&ChunkData<C::MaterialIndex>> {
        #[cfg(feature = "sub_grids")]
        if let Some(data) = self.handovers.kept_data(entity) {
            return Some(data);
        }
        self.unflushed(key, entity).or_else(|| {
            self.chunk_map
                .get_in(&key)
                .filter(|data| data.entity == entity)
        })
    }

    /// Returns the data of the newest task of the chunk `entity` with the
    /// key `key` that waits in the update buffer.
    fn unflushed(
        &self,
        key: GridKey,
        entity: Entity,
    ) -> Option<&ChunkData<C::MaterialIndex>> {
        self.update_buffer
            .iter()
            .rev()
            .find(|(held, _, owner)| *held == key && *owner == entity)
            .map(|(_, data, _)| data)
    }

    /// Returns the data a remesh of the chunk `entity` with the key `key`
    /// meshes, or `None` if the chunk must run a whole task instead.
    ///
    /// A chunk that a handover holds runs a whole task, since a remesh
    /// result carries no voxel data or light, and the handover lands the
    /// newest result it keeps.
    fn to_remesh(
        &self,
        key: GridKey,
        entity: Entity,
    ) -> Option<&ChunkData<C::MaterialIndex>> {
        #[cfg(feature = "sub_grids")]
        if self.handovers.holds(entity) {
            return None;
        }
        self.get(key, entity)
    }
}

/// The LOD levels in use on each grid that edits or regenerate requests
/// reached this frame, each with its padding depth, worked out once per grid.
#[derive(Default)]
struct GridLevels(Vec<(GridId, Vec<(LodLevel, IVec3)>)>);

impl GridLevels {
    fn of<C: VoxelWorldConfig>(
        &mut self,
        grid: GridId,
        index: &ChunkIndex<C>,
        configuration: &C,
    ) -> &[(LodLevel, IVec3)] {
        let at = match self.0.iter().position(|(seen, _)| *seen == grid) {
            Some(at) => at,
            None => {
                let levels = index
                    .levels_in_use_in(grid)
                    .map(|lod_level| {
                        let shape = configuration.chunk_data_shape(lod_level);
                        (lod_level, padding_depth(shape, lod_level))
                    })
                    .collect();
                self.0.push((grid, levels));
                self.0.len() - 1
            }
        };
        &self.0[at].1
    }
}

/// What publishing a finished chunk task does to the chunk's mesh.
pub(crate) enum MeshDecision {
    /// The world spawns no meshes, so the chunk's components stay as they are.
    Unchanged,
    /// The chunk shows no mesh: its voxels are all air or all opaque, or they
    /// meshed to no vertices in any face group.
    Hidden,
    /// The chunk shows the meshes of its face groups at `transform` once the
    /// material of the world is ready.
    Shown {
        mesh: Arc<GroupMeshes>,
        transform: Transform,
    },
}

/// A finished chunk task, collected and ready to publish.
pub(crate) struct Finished<C: VoxelWorldConfig> {
    pub entity: Entity,
    pub key: GridKey,
    /// The voxel data the chunk map takes for the chunk, or `None` for a
    /// remesh, which publishes only meshes.
    pub chunk_data: Option<ChunkData<C::MaterialIndex>>,
    pub mesh: MeshDecision,
    /// The order the task sorted a shown blended mesh that resorts in.
    pub first_sort: Option<FirstSort>,
    /// The components a shown mesh comes with, from the meshing delegate or
    /// the mesh cache.
    pub user_bundle: Option<C::ChunkUserBundle>,
    /// The light the task solved, in a world with light propagation.
    #[cfg(feature = "light_propagation")]
    pub solved_light: Option<crate::light::SolvedLight<C::MaterialIndex>>,
}

/// Publishes a finished chunk task: gives the chunk its mesh, lands its solved
/// light with `light_work`, and queues its voxel data for the chunk map. The
/// next `flush_chunk_map_buffers` makes the data readable and writes
/// `ChunkPublished`.
///
/// A remesh has no light and no voxel data, so it gives the chunk only its
/// mesh, and no `ChunkPublished` follows.
///
/// This is the only place a chunk is published.
pub(crate) fn publish<C: VoxelWorldConfig>(
    finished: Finished<C>,
    commands: &mut Commands,
    chunk_map_update_buffer: &mut ChunkMapUpdateBuffer<C, C::MaterialIndex>,
    #[cfg(feature = "light_propagation")] light_work: Option<
        &mut crate::light::relight::LightWork<C>,
    >,
) {
    let Finished {
        entity,
        key,
        chunk_data,
        mesh,
        first_sort,
        user_bundle,
        #[cfg(feature = "light_propagation")]
        solved_light,
    } = finished;
    match mesh {
        MeshDecision::Unchanged => {}
        MeshDecision::Hidden => {
            commands
                .entity(entity)
                .remove::<Mesh3d>()
                .remove::<MeshRef>()
                .remove::<NeedsMaterial<C>>()
                .remove::<FirstSort>()
                .remove::<C::ChunkUserBundle>();
        }
        MeshDecision::Shown { mesh, transform } => {
            if let Some(bundle) = user_bundle {
                commands.entity(entity).insert(bundle);
            }
            let mut chunk = commands.entity(entity);
            chunk.try_insert((transform, MeshRef(mesh), NeedsMaterial::<C>::new()));
            match first_sort {
                Some(first_sort) => chunk.try_insert(first_sort),
                None => chunk.try_remove::<FirstSort>(),
            };
        }
    }
    // A sub-grid's chunk arrives too, so the light its commit's relight
    // holds for its mesh lands with it. A remesh has neither light nor voxel
    // data to land.
    #[cfg(feature = "light_propagation")]
    if let (Some(work), Some(solved), Some(chunk_data)) =
        (light_work, solved_light, chunk_data.as_ref())
    {
        work.arrive(key, entity, solved, chunk_data);
    }
    if let Some(chunk_data) = chunk_data {
        chunk_map_update_buffer.push((key, chunk_data, entity));
    }
}

/// The Pending chunks of the voxel world `C`, as the [`PoolBudget`] starts
/// them.
struct Pending<'a, 'w, 's, 'm, C: VoxelWorldConfig> {
    starter: TaskStarter<'a, C>,
    index: &'a mut ChunkIndex<C>,
    chunks: &'a mut Query<'w, 's, (&'static Chunk<C>, &'static mut ChunkStateOf<C>)>,
    ev_chunk_will_remesh: &'a mut MessageWriter<'m, ChunkWillRemesh<C>>,
    camera_positions: Vec<CameraPosition>,
    /// The protected radius of [`StartOrder`].
    protected_distance: u32,
}

impl<C: VoxelWorldConfig> PendingChunks for Pending<'_, '_, '_, '_, C> {
    type Order = StartOrder;

    fn pop_priority(&mut self) -> Option<Entity> {
        self.index.priority.pop_front()
    }

    fn put_back_priority(&mut self, entities: Vec<Entity>) {
        for entity in entities.into_iter().rev() {
            self.index.priority.push_front(entity);
        }
    }

    fn others(&self) -> Vec<(StartOrder, Entity)> {
        self.index
            .pending
            .iter()
            .map(|(&entity, &key)| {
                let order =
                    StartOrder::of(key, &self.camera_positions, self.protected_distance);
                (order, entity)
            })
            .collect()
    }

    fn start(&mut self, entity: Entity) -> Start {
        self.starter
            .start(entity, self.index, self.chunks, self.ev_chunk_will_remesh)
    }
}

/// What starting a chunk task needs from the world, taken once per frame.
struct TaskStarter<'a, C: VoxelWorldConfig> {
    thread_pool: &'a AsyncComputeTaskPool,
    configuration: &'a C,
    generator: &'a SharedGenerator<C::MaterialIndex>,
    mesh_cache: &'a MeshCache<C>,
    voxel_edits: &'a VoxelEdits<C, C::MaterialIndex>,
    chunk_map: &'a RwLockReadGuard<'a, ChunkMapData<C::MaterialIndex>>,
    /// Where the newest voxels of each chunk are, which a remesh meshes.
    newest: NewestData<'a, C>,
    /// The material table each task keeps while it runs, so a newer table
    /// never changes the opacity of a chunk midway.
    materials: &'a Arc<MaterialTable<C::MaterialIndex>>,
    /// The material slot of each material, which the mesher writes.
    material_slots: &'a MaterialSlots<C::MaterialIndex>,
    /// The texture layers of each material in the material set of
    /// the world, or `None` for a world with none, whose tasks each ask the
    /// config.
    set_mapper: Option<&'a TextureIndexMapperFn<C::MaterialIndex>>,
    /// The cameras the first sort of a blended mesh sorts for, in a world
    /// whose blended faces sort.
    blended_cameras: Option<BlendedCameras<'a>>,
    #[cfg(feature = "light_propagation")]
    light: Option<&'a crate::light::LightSettings<C>>,
}

/// Where the cameras of a world are, for the first sort of blended meshes in
/// chunk tasks.
struct BlendedCameras<'a> {
    /// The cameras, in world space.
    cameras: Vec<SortCamera>,
    /// Returns the transform from world space into the frame of the mesh of a
    /// chunk entity.
    mesh_from_world: &'a dyn Fn(Entity) -> Option<Affine3A>,
}

impl BlendedCameras<'_> {
    /// Returns the camera nearest the chunk `entity` with the key `key`, in
    /// the frame of the mesh of the chunk.
    fn nearest(&self, entity: Entity, key: ChunkKey) -> Option<SortCamera> {
        let mesh_from_world = (self.mesh_from_world)(entity)?;
        blended_order::nearest_camera(&self.cameras, mesh_from_world, key.voxel_extent())
    }
}

impl<C: VoxelWorldConfig> TaskStarter<'_, C> {
    /// Starts the task of the chunk, unless the chunk is no longer Pending or
    /// waits for data. Returns what came of it.
    ///
    /// A world chunk with no voxel data of its own waits for data while its
    /// generator answers [`ChunkAnswer::NotYet`]. A chunk that has its
    /// previous data starts on that data instead, since a stand-in lookup
    /// that gives `Unset` everywhere leaves every previous voxel as it was.
    /// So an edit to a chunk whose voxels the generator has dropped shows at
    /// once.
    #[allow(clippy::type_complexity)]
    fn start(
        &self,
        entity: Entity,
        index: &mut ChunkIndex<C>,
        chunks: &mut Query<(&Chunk<C>, &mut ChunkStateOf<C>)>,
        ev_chunk_will_remesh: &mut MessageWriter<ChunkWillRemesh<C>>,
    ) -> Start {
        let Ok((chunk, mut state)) = chunks.get_mut(entity) else {
            // The entity is gone. `forget_despawned_chunks` removes it from the
            // index on the next frame at the latest.
            return Start::NotPending;
        };
        let ChunkState::Pending { kind, .. } = *state else {
            return Start::NotPending;
        };
        let from_scratch = kind == TaskKind::Regenerate;

        let key = chunk.key;
        let grid_key = chunk.grid_key();
        // A remesh meshes the newest voxels of the chunk. A chunk with no
        // data of its own has nothing to remesh, so it updates.
        let published = (kind == TaskKind::Remesh)
            .then(|| self.newest.to_remesh(grid_key, entity))
            .flatten()
            .cloned();
        // The voxels of a world chunk come from the generator of the world
        // over its published data. A sub-grid has no generator. The voxels of
        // its chunk are its voxel edits over air, worked out afresh each
        // time, since its published data still shows voxels whose edits were
        // removed.
        let in_world = grid_key.is_world();
        let (previous_chunk_data, voxel_data_fn, hint, generator) = if published.is_some()
        {
            // A remesh generates nothing, so it never asks the generator, and
            // never waits for data.
            let nothing = MeshLookup::Cubes(Box::new(|_| WorldVoxel::Unset));
            (published.clone(), nothing, FillHint::Unknown, None)
        } else if in_world {
            // Data left by a despawned chunk at this key isn't this
            // chunk's, and a chunk that regenerates reuses none of its own.
            let previous_chunk_data =
                ChunkMap::<C, C::MaterialIndex>::get(&key, self.chunk_map)
                    .filter(|data| data.entity == entity && !from_scratch);
            let answer = if key.lod_level > 0
                && chunk.data_shape == UVec3::splat(crate::chunk::PADDED_CHUNK_SIZE)
                && chunk.mesh_shape == chunk.data_shape
            {
                self.generator.chunk_for_mesh(key)
            } else {
                match self.generator.chunk(key) {
                    ChunkAnswer::Voxels(f) => ChunkAnswer::Voxels(MeshLookup::Cubes(f)),
                    ChunkAnswer::NotYet => ChunkAnswer::NotYet,
                }
            };
            let lookup = match answer {
                ChunkAnswer::Voxels(lookup) => lookup,
                ChunkAnswer::NotYet if previous_chunk_data.is_some() => {
                    MeshLookup::Cubes(Box::new(|_| WorldVoxel::Unset))
                }
                ChunkAnswer::NotYet => {
                    index.waiting_for_data.insert(entity, key);
                    return Start::WaitsForData;
                }
            };
            (
                previous_chunk_data,
                lookup,
                self.generator.fill_hint(key),
                Some(self.generator.clone()),
            )
        } else {
            let air = MeshLookup::Cubes(Box::new(|_| WorldVoxel::Air));
            (None, air, FillHint::Unknown, None)
        };
        let data_shape = chunk.data_shape;
        let mesh_shape = chunk.mesh_shape;
        let chunk_meshing_delegate = self.configuration.chunk_meshing_delegate();
        if chunk_meshing_delegate.is_none()
            && mesh_shape.max_element() > MAX_BINARY_MESH_EXTENT
            && !index.warned_of_capped_mesh_shape
        {
            index.warned_of_capped_mesh_shape = true;
            warn!(
                "The chunk meshing shape {mesh_shape} of LOD level {} is over \
                 {MAX_BINARY_MESH_EXTENT} voxels along an axis, the most the \
                 built-in mesher meshes, so it is resampled down to \
                 {MAX_BINARY_MESH_EXTENT}. A larger shape needs a \
                 `chunk_meshing_delegate` of its own. Further levels over the \
                 limit in this world are not reported.",
                key.lod_level
            );
        }
        let chunk_meshing_fn = (chunk_meshing_delegate
            .unwrap_or(Box::new(default_chunk_meshing_delegate)))(
            key.position,
            key.lod_level,
            data_shape,
            mesh_shape,
            previous_chunk_data.clone(),
        );
        let texture_index_mapper = match self.set_mapper {
            Some(mapper) => Arc::clone(mapper),
            None => self.configuration.texture_index_mapper(),
        };

        let edits = match published {
            Some(_) => ChunkEdits::none(key.position),
            None => self
                .voxel_edits
                .chunk_edits_in(grid_key, padding_depth(data_shape, key.lod_level)),
        };
        let mut chunk_task = ChunkTask::<C, C::MaterialIndex>::new(
            chunk.entity,
            key,
            data_shape,
            mesh_shape,
            edits,
            hint,
        );
        // Spawning rays cross only the chunks of the world, so a chunk of a
        // sub-grid skips working out its passages.
        chunk_task.ray_passage = if in_world {
            self.configuration.spawning_ray_passage()
        } else {
            RayPassage::AnyAir
        };
        if let Some(published) = published {
            chunk_task.remesh(published, self.materials);
        }

        #[cfg(not(feature = "light_propagation"))]
        let _ = generator;
        // The chunk of a sub-grid has no generator, which only the sky walks
        // of the world need. A remesh keeps the light the chunk has.
        #[cfg(feature = "light_propagation")]
        if let Some(light) = self.light.filter(|_| !chunk_task.remeshes) {
            chunk_task.light = light.task_for(
                grid_key,
                entity,
                data_shape,
                self.voxel_edits,
                generator,
                from_scratch,
            );
        }

        let mesh_map = self.mesh_cache.get_mesh_map();
        let materials = Arc::clone(self.materials);
        let meshing_materials = MeshingMaterials::of_table(Arc::clone(self.materials));
        let material_slots = self.material_slots.for_task();
        chunk_task.slots_count = material_slots.count();
        // `None` where blended faces don't sort, and `Some(None)` where they
        // do but no camera is known.
        let blended_camera = self
            .blended_cameras
            .as_ref()
            .map(|cameras| cameras.nearest(entity, key));

        let task = self.thread_pool.spawn(async move {
            #[cfg(feature = "trace")]
            let _span = bevy::log::info_span!("chunk_task").entered();
            if !chunk_task.remeshes {
                chunk_task.generate_mesh_data(
                    voxel_data_fn,
                    previous_chunk_data,
                    &materials,
                );
                #[cfg(debug_assertions)]
                chunk_task.check_hint();
                chunk_task.post_voxel(&materials);
            }

            if chunk_task.skips_mesh() {
                return chunk_task;
            }
            if !chunk_task.is_mesh_cached(&mesh_map) {
                chunk_task.mesh(
                    chunk_meshing_fn,
                    texture_index_mapper,
                    meshing_materials,
                    material_slots,
                );
                chunk_task.order_by_plane();
                if let Some(camera) = blended_camera {
                    chunk_task.order_blended(camera);
                }
            } else if let Some(Some(camera)) = blended_camera {
                chunk_task.sort_cached(&mesh_map, camera);
            }

            chunk_task
        });

        index.apply(entity, key, &mut state, ChunkEvent::TaskStarted(task));
        if let Some(message) = index.message(grid_key, chunk.entity) {
            ev_chunk_will_remesh.write(message);
        }
        Start::Started
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type State = ChunkState<&'static str>;
    type Event = ChunkEvent<&'static str>;

    fn status_and_effect(state: State, event: Event) -> (ChunkStatus, Effect) {
        let (state, effect) = transition(state, event);
        (state.status(), effect)
    }

    const KINDS: [TaskKind; 3] =
        [TaskKind::Remesh, TaskKind::Update, TaskKind::Regenerate];

    fn pending(priority: bool, kind: TaskKind) -> State {
        ChunkState::Pending { priority, kind }
    }

    /// A Generating chunk whose task is of `kind`, and whose follow-up, if
    /// it was superseded, is of the kind `follow_up`.
    fn generating(kind: TaskKind, follow_up: Option<TaskKind>) -> State {
        ChunkState::Generating {
            task: "task",
            kind,
            superseded: follow_up.map(|kind| FollowUp { kind }),
        }
    }

    /// Every Generating state: with a task of each kind, and with no
    /// follow-up or one of each kind.
    fn generating_states() -> Vec<State> {
        let mut states = Vec::new();
        for kind in KINDS {
            for follow_up in [None].into_iter().chain(KINDS.map(Some)) {
                states.push(generating(kind, follow_up));
            }
        }
        states
    }

    fn pending_states() -> Vec<State> {
        let mut states = Vec::new();
        for priority in [false, true] {
            for kind in KINDS {
                states.push(pending(priority, kind));
            }
        }
        states
    }

    fn live_states() -> Vec<State> {
        let mut states = pending_states();
        states.extend(generating_states());
        states.push(ChunkState::Ready);
        states
    }

    /// The `priority` and `kind` of a Pending state, or `None` for another
    /// state.
    fn pending_flags(state: &State) -> Option<(bool, TaskKind)> {
        match state {
            ChunkState::Pending { priority, kind } => Some((*priority, *kind)),
            _ => None,
        }
    }

    /// The kind of the task of a Generating state and of its follow-up, or
    /// `None` for another state.
    fn generating_flags(state: &State) -> Option<(TaskKind, Option<TaskKind>)> {
        match state {
            ChunkState::Generating {
                kind, superseded, ..
            } => Some((*kind, superseded.map(|follow_up| follow_up.kind))),
            _ => None,
        }
    }

    #[test]
    fn a_started_task_makes_a_pending_chunk_generating_a_task_of_its_kind() {
        for priority in [false, true] {
            for kind in KINDS {
                let (state, effect) =
                    transition(pending(priority, kind), ChunkEvent::TaskStarted("task"));
                assert!(matches!(state, ChunkState::Generating { task: "task", .. }));
                assert_eq!(generating_flags(&state), Some((kind, None)));
                assert_eq!(effect, Effect::None);
            }
        }
    }

    #[test]
    fn a_finished_task_is_published_and_makes_the_chunk_ready() {
        for kind in KINDS {
            assert_eq!(
                status_and_effect(generating(kind, None), ChunkEvent::TaskFinished),
                (ChunkStatus::Ready, Effect::Publish)
            );
        }
    }

    #[test]
    fn an_expired_cached_mesh_sends_the_chunk_back_to_the_front_unpublished() {
        for state in generating_states() {
            let (kind, follow_up) = generating_flags(&state).unwrap();
            let (state, effect) = transition(state, ChunkEvent::CachedMeshExpired);
            // Nothing was published, so the larger of the two tasks is owed.
            let owed = follow_up.map_or(kind, |follow_up| kind.max(follow_up));
            assert_eq!(pending_flags(&state), Some((true, owed)));
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn an_edit_supersedes_a_running_task_without_dropping_it() {
        for state in generating_states() {
            let (kind, follow_up) = generating_flags(&state).unwrap();
            let (state, effect) = transition(state, ChunkEvent::Edited);
            assert!(matches!(state, ChunkState::Generating { task: "task", .. }));
            // A follow-up that regenerates, asked for earlier, still does.
            let owed = match follow_up {
                Some(TaskKind::Regenerate) => TaskKind::Regenerate,
                _ => TaskKind::Update,
            };
            assert_eq!(generating_flags(&state), Some((kind, Some(owed))));
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn a_regenerate_request_supersedes_a_running_task_with_a_follow_up_that_regenerates()
    {
        for state in generating_states() {
            let (kind, _) = generating_flags(&state).unwrap();
            let (state, effect) = transition(state, ChunkEvent::Regenerate);
            assert!(matches!(state, ChunkState::Generating { task: "task", .. }));
            assert_eq!(
                generating_flags(&state),
                Some((kind, Some(TaskKind::Regenerate)))
            );
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn a_remesh_request_supersedes_a_running_task_unless_a_follow_up_is_owed() {
        for state in generating_states() {
            let (kind, follow_up) = generating_flags(&state).unwrap();
            let (state, effect) = transition(state, ChunkEvent::Remesh);
            assert!(matches!(state, ChunkState::Generating { task: "task", .. }));
            // An owed update or regenerate meshes under the new declaration
            // too, so it stays as it was.
            let owed = follow_up.unwrap_or(TaskKind::Remesh);
            assert_eq!(generating_flags(&state), Some((kind, Some(owed))));
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn a_superseded_task_is_published_then_followed_up_first_unless_it_remeshes() {
        for kind in KINDS {
            for follow_up in KINDS {
                let (state, effect) = transition(
                    generating(kind, Some(follow_up)),
                    ChunkEvent::TaskFinished,
                );
                // The data of the task is published, so only the follow-up
                // counts. A remesh follow-up waits in start order.
                let priority = follow_up != TaskKind::Remesh;
                assert_eq!(pending_flags(&state), Some((priority, follow_up)));
                assert_eq!(effect, Effect::Publish);
            }
        }
    }

    #[test]
    fn an_edited_chunk_waits_for_a_task_at_the_front() {
        for state in pending_states().into_iter().chain([ChunkState::Ready]) {
            let regenerates = pending_flags(&state)
                .is_some_and(|(_, kind)| kind == TaskKind::Regenerate);
            let (state, effect) = transition(state, ChunkEvent::Edited);
            let owed = match regenerates {
                true => TaskKind::Regenerate,
                false => TaskKind::Update,
            };
            assert_eq!(pending_flags(&state), Some((true, owed)));
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn a_regenerated_chunk_waits_for_a_task_that_regenerates_in_its_place() {
        for state in pending_states().into_iter().chain([ChunkState::Ready]) {
            let priority = pending_flags(&state).is_some_and(|(p, _)| p);
            let (state, effect) = transition(state, ChunkEvent::Regenerate);
            assert_eq!(
                pending_flags(&state),
                Some((priority, TaskKind::Regenerate))
            );
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn a_ready_chunk_waits_for_a_remesh_in_start_order() {
        let (state, effect) = transition(ChunkState::Ready, ChunkEvent::Remesh);
        assert_eq!(pending_flags(&state), Some((false, TaskKind::Remesh)));
        assert_eq!(effect, Effect::None);
    }

    #[test]
    fn a_pending_chunk_keeps_its_task_on_a_remesh_request() {
        for state in pending_states() {
            let flags = pending_flags(&state);
            let (state, effect) = transition(state, ChunkEvent::Remesh);
            assert_eq!(pending_flags(&state), flags);
            assert_eq!(effect, Effect::None);
        }
    }

    #[test]
    fn retiring_a_live_chunk_announces_it_once() {
        for state in live_states() {
            let (state, effect) = transition(state, ChunkEvent::Retire);
            assert_eq!(
                (state.status(), effect),
                (ChunkStatus::Retiring, Effect::AnnounceRetiring)
            );
            assert_eq!(
                status_and_effect(state, ChunkEvent::Retire),
                (ChunkStatus::Retiring, Effect::None)
            );
        }
    }

    #[test]
    fn a_retiring_chunk_lives_through_one_despawn_step() {
        let (state, effect) = transition(ChunkState::Ready, ChunkEvent::Retire);
        assert_eq!(effect, Effect::AnnounceRetiring);
        let (state, effect) = transition(state, ChunkEvent::DespawnStep);
        assert_eq!(
            (state.status(), effect),
            (ChunkStatus::Retiring, Effect::None)
        );
        assert_eq!(
            status_and_effect(state, ChunkEvent::DespawnStep),
            (ChunkStatus::Retiring, Effect::Despawn)
        );
    }

    #[test]
    fn a_retiring_chunk_ignores_everything_but_despawning() {
        for event in [
            ChunkEvent::TaskStarted("task"),
            ChunkEvent::TaskFinished,
            ChunkEvent::CachedMeshExpired,
            ChunkEvent::Edited,
            ChunkEvent::Regenerate,
            ChunkEvent::Remesh,
        ] {
            assert_eq!(
                status_and_effect(ChunkState::Retiring { kept: false }, event),
                (ChunkStatus::Retiring, Effect::None)
            );
        }
    }

    #[test]
    fn the_despawn_step_leaves_live_chunks_alone() {
        for state in live_states() {
            let status = state.status();
            assert_eq!(
                status_and_effect(state, ChunkEvent::DespawnStep),
                (status, Effect::None)
            );
        }
    }
}
