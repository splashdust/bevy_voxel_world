//! Light propagation: light from sky and emissive voxels spreading through a
//! world's open voxels. Compiled only with the `light_propagation` feature.
//!
//! Each level-0 chunk's light is worked out by the [`solver`] in the chunk's
//! own task, after its voxels are generated, and lands in the world's
//! [world view](view) on the main thread. Chunks arriving later around it
//! [relight](relight) it. A chunk above LOD level 0 works out its light from
//! its own cells alone and never relights: see [`coarse`].
//!
//! With sky fill on, sky light also reaches level-0 chunks past where it
//! spreads from direct sky, from levels a field on the main thread works out
//! per 8-voxel cell: see [`fill`].
//!
//! A world that shows its light draws its chunks with its material wrapped in
//! the crate's own extension ([`material`]), and gets its light to the shader
//! through a texture of slots and a tag on each chunk ([`route`]).
//!
//! With the `sub_grids` feature, each sub-grid chunk holds light of its own,
//! from the sub-grid's emissive voxels and, under `SubGridSky::Enclosed`, its
//! enclosure, which the world's light never sees: see the `sub_grid` module,
//! which also says what enclosure costs, and the `enclosure` module.

mod census;
mod coarse;
pub(crate) mod color;
pub(crate) mod config;
mod edit;
mod faces;
pub(crate) mod fill;
pub(crate) mod filter;
pub(crate) mod hinted;
mod inputs;
mod invalidation;
mod kernel;
mod levels;
mod lookups;
pub(crate) mod material;
pub(crate) mod probe;
pub(crate) mod record;
pub(crate) mod relight;
mod request;
pub(crate) mod route;
pub(crate) mod sky;
pub(crate) mod slot;
mod slot_pool;
pub(crate) mod solver;
#[cfg(feature = "sub_grids")]
pub(crate) mod sub_grid;
pub(crate) mod view;

#[doc(hidden)]
pub mod bench;

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bevy::asset::AssetEventSystems;
use bevy::ecs::schedule::ScheduleConfigs;
use bevy::ecs::system::ScheduleSystem;
use bevy::log::warn_once;
use bevy::mesh::MeshTag;
use bevy::prelude::*;

use bevy::platform::collections::HashSet;

use crate::chunk::{ChunkKey, FillType};
use crate::chunk_lifecycle::ChunkLifecycle;
use crate::chunk_map::{ChunkMap, ChunkMapData, ChunkMapUpdateBuffer};
use crate::configuration::VoxelWorldConfig;
use crate::generator::{SharedGenerator, WorldGenerator};
use crate::grid::GridKey;
use crate::pool_budget::{JobKind, PoolBudget};
use crate::voxel_edits::VoxelEdits;
use crate::voxel_world::VoxelWorldSet;
use coarse::{takes_coarse_path, CoarseSolved, CoarseTask, CoarseWalk};
use config::{Emission, LightPropagation, Sky};
use fill::driver::SkyFillWork;
use fill::FillCells;
use inputs::Occupancy;
use levels::LevelScale;
pub use levels::LightLevels;
use probe::SkyProbes;
use record::SkyRecord;
use relight::{LightWork, Relights};
use sky::{Above, ColumnAnswer, SkyFound, SkyRule, SkyWalk};
use solver::{KeptLight, KeptTask, LightCounters, LightTask, LightTaskSettings, Solved};
use view::{in_world, LightView};

/// The light settings of world `C` as last applied, with out-of-range values
/// clamped. Only a world that returned a light config at plugin build has
/// one.
#[derive(Resource)]
pub(crate) struct LightSettings<C: VoxelWorldConfig> {
    /// The config as last applied. `shown` keeps the value read at plugin
    /// build.
    pub config: LightPropagation,
    pub emissive_materials: Vec<(C::MaterialIndex, Emission)>,
    /// What chunk tasks and relight tasks read to solve light.
    pub task: Arc<LightTaskSettings<C::MaterialIndex>>,
    /// Where sky light enters, or `None` with sky light off.
    pub sky_rule: Option<SkyRule>,
    pub view: LightView,
    /// The world's sky record, used only with sky light on.
    pub record: Mutex<SkyRecord>,
    /// The cells of the world's sky fill field, which stay empty with sky
    /// fill off.
    pub fill_cells: FillCells,
    /// Set by [`reset`](Self::reset) until `probe::reset_light` picks it up.
    pub reset: AtomicBool,
    /// Set with `reset` when every chunk holding a solid voxel generates
    /// again after it, as when a material becomes translucent or opaque. The
    /// inputs that the world view holds for those chunks are stale until
    /// they land, so the reset records none of them in the sky record.
    pub reset_regenerates: AtomicBool,
    /// How many frames have committed voxel edits. A chunk task or relight
    /// notes it when it starts, so a relight's light can wait for a mesh that
    /// shows the edits it read.
    pub edit_frame: AtomicU64,
    /// Hinted air chunk tasks added to the world view as they started, whose
    /// columns the sky probes have yet to take on: see
    /// [`hinted::follow`].
    pub new_air: Mutex<Vec<IVec3>>,
    /// Whether relights run on the main thread, within the world's
    /// `wasm_relight_budget` each frame, and at most one sky probe starts a
    /// frame. True on WASM, where tasks get no thread of their own and run
    /// between frames all at once.
    pub main_thread: bool,
    /// The answers of `light_at`'s walks on request.
    pub walks: Mutex<request::WalkCache>,
    /// The ranges the generator invalidated since light last followed it,
    /// whose loaded chunks still show the voxels from before: see
    /// [`invalidate`](Self::invalidate).
    pub invalidated: Mutex<Vec<crate::generator::VoxelRange>>,
    _world: PhantomData<C>,
}

impl<C: VoxelWorldConfig> LightSettings<C> {
    /// Asks for a light reset: `probe::reset_light` forgets the sky record
    /// and the sky fill field, and relights every chunk, in the next run of
    /// the light chain.
    ///
    /// The walks of `light_at` are forgotten at once, so a reading taken
    /// before the reset runs doesn't answer from the old voxels.
    pub fn reset(&self) {
        self.walks.lock().unwrap().clear();
        self.reset.store(true, Ordering::Release);
    }

    /// Asks light to follow the generator, which changed the voxels of
    /// `ranges`: `probe::reset_light` relights around them in the next run
    /// of the light chain, as the [`invalidation`] module says.
    ///
    /// The loaded chunks those ranges reach regenerate, but until their new
    /// voxels land they still show the old ones. So light leaves their
    /// positions out of the sky record, and the chunks below them wait for
    /// sky probes of those positions, which read the generator anew. The
    /// cost grows with the chunks the ranges reach and the columns below
    /// them, plus the light around them, not with the loaded world.
    ///
    /// [`VoxelRange::EVERYTHING`](crate::generator::VoxelRange::EVERYTHING),
    /// from a new generator, asks for a light reset instead, which relights
    /// every chunk.
    ///
    /// The walks of `light_at` are forgotten at once, so a reading taken
    /// before light follows doesn't answer from the old voxels.
    pub fn invalidate(&self, ranges: &[crate::generator::VoxelRange]) {
        self.invalidated.lock().unwrap().extend_from_slice(ranges);
        if ranges.contains(&crate::generator::VoxelRange::EVERYTHING) {
            self.reset();
        } else {
            self.walks.lock().unwrap().clear();
        }
    }

    /// Returns the chunks of `keys` that take the coarse path, and whose walk
    /// for sky light may pass a voxel of `ranges`.
    ///
    /// A coarse chunk never relights, so when the voxels of `ranges` change,
    /// these chunks take the change into their light only by regenerating.
    /// With sky light off, no walk passes anything. It costs one test per
    /// chunk and range.
    pub fn coarse_walks_passing(
        &self,
        ranges: &[crate::generator::VoxelRange],
        keys: impl Iterator<Item = ChunkKey>,
        config: &C,
    ) -> Vec<ChunkKey> {
        let Some(rule) = self.sky_rule else {
            return Vec::new();
        };
        keys.filter(|key| {
            coarse::takes_coarse_path(*key, config.chunk_data_shape(key.lod_level))
                && ranges
                    .iter()
                    .any(|range| coarse::walk_passes(*key, rule, *range))
        })
        .collect()
    }

    pub fn counters(&self) -> &LightCounters {
        &self.task.counters
    }

    /// Returns what the task of the chunk `entity` with `key` needs to solve
    /// its light: the solve of a level-0 chunk, or the solve of a coarse chunk
    /// for one above level 0 or with another data shape.
    ///
    /// A level-0 chunk whose light the world view holds for its current voxel
    /// edits is updating after an edit, which relights it without its task:
    /// the task keeps that light and skips its solve. A remesh never gets
    /// here, since it takes no light at all. A task that regenerates its
    /// chunk, `from_scratch`, always solves, since the voxels of the chunk can
    /// change with no change to its edits. The light landing of the task then
    /// puts the new occupancy and emissive voxels of the chunk in the world
    /// view.
    ///
    /// With sky light on, the task of a world chunk gets `generator`, the
    /// generator of the world, to walk the chunk positions above the chunk.
    /// It also gets the fill hints and voxel edits of those positions, read
    /// now. Only the world has a sky record, fill hints and hinted air, so the
    /// chunk of another grid, which gets no `generator`, walks nothing and
    /// adds no hinted air around it.
    ///
    /// The chunk of a sub-grid normally keeps its light: the commit that
    /// changed its voxels wrote its inputs into the world view, naming the
    /// chunk, and started its solve: see the `sub_grid` module.
    #[allow(clippy::too_many_arguments)]
    pub fn task_for(
        &self,
        key: GridKey,
        entity: Entity,
        data_shape: UVec3,
        edits: &VoxelEdits<C, C::MaterialIndex>,
        generator: Option<SharedGenerator<C::MaterialIndex>>,
        from_scratch: bool,
    ) -> Option<TaskLight<C::MaterialIndex>> {
        if takes_coarse_path(key.key(), data_shape) {
            return Some(TaskLight::Coarse(CoarseTask {
                settings: self.task.clone(),
                walk: self.sky_rule.zip(generator).map(|(rule, generator)| {
                    CoarseWalk::new(key.key(), rule, edits, generator)
                }),
            }));
        }
        let in_world = view::world_position(&key);
        if let Some((position, generator)) = in_world.zip(generator.as_ref()) {
            self.add_air_around(position, generator, edits);
        }
        let own_edits = edits.edit_stamp_in(key);
        let kept = self
            .view
            .read()
            .chunks
            .get(&key)
            .filter(|chunk| {
                !from_scratch && chunk.entity == entity && chunk.edits == own_edits
            })
            .map(|chunk| chunk.light.clone());
        if let Some(light) = kept {
            return Some(TaskLight::Kept(KeptTask {
                settings: self.task.clone(),
                light,
                edit_frame: self.edit_frame.load(Ordering::Relaxed),
            }));
        }
        let walk = in_world.zip(self.sky_rule).zip(generator);
        let walk = walk.map(|((position, rule), generator)| {
            let window = rule.window(position.y);
            let positions =
                (1..=sky::walkable(window) as i32).map(|y| position + IVec3::Y * y);
            let counts: Vec<u64> = positions
                .clone()
                .map(|position| edits.edit_stamp(position))
                .collect();
            let mut record = self.record.lock().unwrap();
            let above = positions
                .clone()
                .zip(edits.buckets(positions))
                .zip(&counts)
                .map(|((position, edits), count)| {
                    Above::new(
                        generator.fill_hint(ChunkKey::new(position, 0)),
                        record.get(position, *count),
                        edits,
                        &self.task.filters,
                    )
                })
                .collect();
            SkyWalk {
                position,
                window,
                above,
                generator,
                found: SkyFound {
                    edits: counts,
                    own_edits: edits.edit_stamp(position),
                    generation: record.generation(),
                    ..default()
                },
            }
        });
        Some(TaskLight::Level0(Box::new(LightTask {
            settings: self.task.clone(),
            grid: key.grid(),
            view: self.view.clone(),
            walk,
            own_edits,
            edit_frame: self.edit_frame.load(Ordering::Relaxed),
        })))
    }

    /// Adds the hinted air around the level-0 chunk at `position` that the
    /// world view doesn't hold yet, so the chunk's solve reads it.
    fn add_air_around(
        &self,
        position: IVec3,
        generator: &SharedGenerator<C::MaterialIndex>,
        edits: &VoxelEdits<C, C::MaterialIndex>,
    ) {
        let mut record = self.sky_rule.map(|_| self.record.lock().unwrap());
        let added = hinted::add_air_around(
            &mut self.view.write(),
            position,
            generator,
            edits,
            &self.task,
            self.sky_rule,
            record.as_deref_mut(),
        );
        if !added.is_empty() {
            self.new_air.lock().unwrap().extend(added);
        }
    }

    /// Returns the light at the voxel at `position`, or `None` where nothing
    /// says what is there.
    ///
    /// The light comes from the first of these that knows it:
    ///
    /// 1. The finest published chunk covering the voxel whose light has
    ///    landed.
    /// 2. A light entry holding the voxel.
    /// 3. The fill hint of the level-0 chunk holding the voxel.
    ///
    /// A level-0 chunk reads its light in the world view and its published
    /// voxels. A chunk of air with no solid in its padding takes no sky fill,
    /// so its stored light can miss what the cell of the sky fill field
    /// knows. Such a chunk reads the larger of the two.
    ///
    /// A coarse chunk reads the cell holding the voxel in the copy of its slot
    /// that `route` keeps. Without that copy, it reads the levels its tag
    /// holds, from `work`. A solid cell reads the brightest of its six
    /// neighbours. A coarse chunk of air, or of one translucent material,
    /// walks the column above the voxel on request, and so does hinted air
    /// holding no light entry: see [`request`].
    ///
    /// The light colour comes with the levels:
    ///
    /// - A level-0 chunk and a light entry read the light colour they hold at
    ///   the voxel. An emissive voxel reads its own light colour.
    /// - A coarse chunk with a colour slot reads the colour of its cell in the
    ///   copy of the colour slot. With a slot but no colour slot, it reads the
    ///   one colour that the entry of its slot holds, and without a slot, the
    ///   colour of its tag. A solid cell takes the colour of its brightest
    ///   neighbour along with the levels of that neighbour.
    /// - Everything else reads white.
    ///
    /// The sky light colour follows the same rules: a level-0 chunk and a
    /// light entry hold it at the voxel, and a coarse chunk reads it from the
    /// copy of its sky colour slot, or the sky entry of its slot. A coarse
    /// chunk without a slot reads white sky light. A walk on request reads
    /// the colour of the light filters it passed.
    #[allow(clippy::too_many_arguments)]
    pub fn light_at(
        &self,
        chunk_map: &ChunkMapData<C::MaterialIndex>,
        work: &LightWork<C>,
        route: Option<&route::LightRoute<C>>,
        generator: &SharedGenerator<C::MaterialIndex>,
        edits: &VoxelEdits<C, C::MaterialIndex>,
        position: IVec3,
    ) -> Option<LightLevels> {
        for chunk in chunk_map.covering(position) {
            let key = chunk.key;
            let found = if takes_coarse_path(key, chunk.data_shape) {
                self.coarse_light_at(chunk, work, route, generator, edits, position)
            } else {
                self.level_0_light_at(chunk, position)
            };
            if found.is_some() {
                return found;
            }
        }
        self.entry_light_at(position)
            .or_else(|| self.hinted_light_at(position, generator, edits))
    }

    /// The light the level-0 `chunk` holds at the voxel at `position`, once
    /// its light has landed.
    fn level_0_light_at(
        &self,
        chunk: &crate::chunk::ChunkData<C::MaterialIndex>,
        position: IVec3,
    ) -> Option<LightLevels> {
        let key = chunk.key;
        let light = self.view.read().get(&key.position)?.light.clone();
        let voxel = chunk.get_voxel_at_world_position(position)?;
        let local = (position - key.min_voxel()).as_uvec3();
        let levels =
            light.levels_at(local, voxel, &self.task.emission, &self.task.filters);
        // A chunk of air whose open voxels all have direct sky reads 15
        // anyway, so the larger of the two needs no check for it.
        if light.inputs.reads_fill_cells() {
            return Some(brighter(levels, self.fill_cell_at(position)));
        }
        Some(levels)
    }

    /// The light the coarse `chunk` shows at the voxel at `position`, once its
    /// light has landed. A chunk with no voxels to mesh needs nothing landed.
    fn coarse_light_at(
        &self,
        chunk: &crate::chunk::ChunkData<C::MaterialIndex>,
        work: &LightWork<C>,
        route: Option<&route::LightRoute<C>>,
        generator: &SharedGenerator<C::MaterialIndex>,
        edits: &VoxelEdits<C, C::MaterialIndex>,
        position: IVec3,
    ) -> Option<LightLevels> {
        let key = chunk.key;
        let width = 1u32 << key.lod_level;
        let top = key.min_voxel().y + key.voxel_extent();
        match chunk.fill_type {
            FillType::Uniform(voxel) => {
                // A chunk of one translucent material shows no faces, so no
                // light lands for it.
                return match self.task.filters.filter_of(&voxel) {
                    Some(filter) => self.sky_on_request(
                        position,
                        width,
                        top,
                        Some(filter),
                        generator,
                        edits,
                    ),
                    None => Some(LightLevels::new(0, 0)),
                };
            }
            FillType::Empty => {
                return self.sky_on_request(position, width, top, None, generator, edits);
            }
            FillType::Mixed => {}
        }
        let cell = ((position - key.min_voxel()) / width as i32 + 1).as_uvec3();
        let copy =
            |cell: UVec3| route.and_then(|route| route.coarse_cell(chunk.entity, cell));
        let tag = work.coarse_levels(chunk.entity);
        let levels = copy(cell).or(tag)?;
        if coarse::cell_is_open(chunk, cell, &self.task.filters) {
            return Some(levels);
        }
        // An opaque cell holds light in its own texel only for a lamp.
        if copy(cell).is_some_and(|levels| levels.voxel > 0.0) {
            return Some(levels);
        }
        let mut brightest = LightLevels::new(0, 0);
        for offset in [
            IVec3::X,
            IVec3::NEG_X,
            IVec3::Y,
            IVec3::NEG_Y,
            IVec3::Z,
            IVec3::NEG_Z,
        ] {
            let neighbour = (cell.as_ivec3() + offset).as_uvec3();
            if coarse::cell_is_open(chunk, neighbour, &self.task.filters) {
                let levels = copy(neighbour).or(tag).unwrap_or_default();
                brightest = brighter(brightest, levels);
            }
        }
        Some(brightest)
    }

    /// The light at the voxel at `position` in hinted air holding no light
    /// entry: the larger of the walk on request and the cell of the sky fill
    /// field. `None` where the hint says nothing.
    ///
    /// An opaque fill hint or voxel edit reads 0, but for an emissive voxel.
    /// A translucent one reads the walk on request, dropped by the light
    /// filter of the voxel itself.
    fn hinted_light_at(
        &self,
        position: IVec3,
        generator: &SharedGenerator<C::MaterialIndex>,
        edits: &VoxelEdits<C, C::MaterialIndex>,
    ) -> Option<LightLevels> {
        let own = edits.reader().get(position);
        // An emissive voxel holds its own light, even a translucent one.
        if let Some(crate::voxel::WorldVoxel::Solid(material)) = own {
            if let Some(emitter) = self.task.emission.get(material) {
                return Some(solver::emitted(&self.task.emission, Some(emitter)));
            }
        }
        let voxel = match own {
            Some(voxel) => voxel,
            None => {
                let chunk = crate::chunk::chunk_containing(position);
                match generator.fill_hint(ChunkKey::new(chunk, 0)) {
                    crate::configuration::FillHint::Uniform(voxel) => voxel,
                    crate::configuration::FillHint::Unknown => return None,
                }
            }
        };
        let filters = &self.task.filters;
        if filters.is_opaque(&voxel) {
            let emitter = match own {
                Some(crate::voxel::WorldVoxel::Solid(material)) => {
                    self.task.emission.get(material)
                }
                _ => None,
            };
            return Some(solver::emitted(&self.task.emission, emitter));
        }
        let chunk = crate::chunk::chunk_containing(position);
        let top = (chunk.y + 1) * crate::chunk::CHUNK_SIZE_I;
        let own = filters.filter_of(&voxel);
        let walked = self.sky_on_request(position, 1, top, own, generator, edits)?;
        Some(brighter(walked, self.fill_cell_at(position)))
    }

    /// Returns the direct sky at the voxel at `position`, as a walk on
    /// request with rows `width` voxels apart finds it, or 0 with sky light
    /// off. `top` is the height just above the chunk holding the voxel.
    /// `own` is the light filter of the voxel itself, which drops its sky
    /// light by `width` voxels of the filter.
    ///
    /// The voxel reads the direct sky the drops of the walk leave, as a chunk
    /// with cells `width` voxels wide would hold it: see
    /// [`request::direct_sky_through`]. The drops are kept in the walk cache,
    /// unless voxel edits are waiting to commit, which empties it.
    ///
    /// Returns `None`, and keeps nothing, when the walk reaches voxels the
    /// generator doesn't have yet.
    fn sky_on_request(
        &self,
        position: IVec3,
        width: u32,
        top: i32,
        own: Option<crate::translucency::LightFilter>,
        generator: &SharedGenerator<C::MaterialIndex>,
        edits: &VoxelEdits<C, C::MaterialIndex>,
    ) -> Option<LightLevels> {
        let (Some(rule), Some(scale)) = (self.sky_rule, &self.task.sky_scale) else {
            return Some(LightLevels::new(0, 0));
        };
        let cached = !edits.has_pending();
        let known = cached
            .then(|| self.walks.lock().unwrap().get(position, width))
            .flatten();
        let drops = match known {
            Some(drops) => drops,
            None => {
                let request::ColumnWalk::Settled(drops) = request::column_drops(
                    position,
                    width,
                    top,
                    rule,
                    generator,
                    &edits.reader(),
                    &self.task.filters,
                    &self.counters().requests,
                ) else {
                    return None;
                };
                if cached {
                    self.walks.lock().unwrap().insert(position, width, drops);
                }
                drops
            }
        };
        let Some(mut drops) = drops else {
            return Some(LightLevels::new(0, 0));
        };
        if let Some(filter) = own {
            for (drop, by) in drops.iter_mut().zip(filter.drops()) {
                *drop += by * width as f32;
            }
        }
        Some(request::direct_sky_through(drops, width, scale))
    }

    /// The sky light the sky fill field's cell holding the voxel at
    /// `position` has, or 0 where the field has none.
    fn fill_cell_at(&self, position: IVec3) -> LightLevels {
        let chunk = crate::chunk::chunk_containing(position);
        let local = (position - chunk * crate::chunk::CHUNK_SIZE_I).as_uvec3();
        let cells = self.fill_cells.read();
        let level = cells
            .get(&chunk)
            .map_or(0, |fill| fill::cell_level(fill, local));
        LightLevels::new(level, 0)
    }

    /// The light a light entry holds at the voxel at `position`.
    fn entry_light_at(&self, position: IVec3) -> Option<LightLevels> {
        let chunk = crate::chunk::chunk_containing(position);
        let light = self
            .view
            .read()
            .get(&chunk)
            .filter(|chunk| chunk.is_entry())?
            .light
            .clone();
        let local = (position - chunk * crate::chunk::CHUNK_SIZE_I).as_uvec3();
        let (x, y, z) = (local.x as usize, local.y as usize, local.z as usize);
        // An emissive voxel holds its own light, even a translucent one.
        let emitter = light
            .inputs
            .emissive
            .iter()
            .find(|emitter| emitter.at() == (x as u8, y as u8, z as u8))
            .map(|emitter| color::Emitter {
                level: emitter.level(),
                material: emitter.material(),
            });
        if emitter.is_some() || light.inputs.opaque().holds(x, y, z) {
            return Some(solver::emitted(&self.task.emission, emitter));
        }
        Some(light.open_levels_at(x, y, z))
    }
}

/// What reading the light of world `C` needs beside its voxels and edits.
#[cfg(feature = "sub_grids")]
pub(crate) struct LightReads<'a, C: VoxelWorldConfig> {
    pub settings: &'a LightSettings<C>,
    pub work: &'a LightWork<C>,
    pub route: Option<&'a route::LightRoute<C>>,
}

/// Returns the brighter of `a` and `b` in sky light, and separately the
/// brighter in voxel light. Each light colour is that of the brighter light,
/// or the colour of `a` on a tie.
fn brighter(a: LightLevels, b: LightLevels) -> LightLevels {
    LightLevels {
        sky: a.sky.max(b.sky),
        voxel: a.voxel.max(b.voxel),
        voxel_color: if b.voxel > a.voxel {
            b.voxel_color
        } else {
            a.voxel_color
        },
        sky_color: if b.sky > a.sky {
            b.sky_color
        } else {
            a.sky_color
        },
    }
}

/// What a chunk task needs to solve its chunk's light.
pub(crate) enum TaskLight<I> {
    /// Boxed, since its sky walk makes it much larger than the others.
    Level0(Box<LightTask<I>>),
    Kept(KeptTask<I>),
    Coarse(CoarseTask<I>),
}

impl<I: Copy + PartialEq + 'static> TaskLight<I> {
    pub fn solve(self, chunk: &crate::chunk::ChunkData<I>) -> SolvedLight<I> {
        match self {
            TaskLight::Level0(task) => SolvedLight::Level0((*task).solve(chunk)),
            TaskLight::Kept(task) => SolvedLight::Kept(task.solve()),
            TaskLight::Coarse(task) => SolvedLight::Coarse(task.solve(chunk)),
        }
    }
}

/// The light a chunk task solved.
#[expect(
    clippy::large_enum_variant,
    reason = "one per chunk task, moved twice on its way to landing"
)]
pub(crate) enum SolvedLight<I> {
    Level0(Solved),
    Kept(KeptLight),
    Coarse(CoarseSolved<I>),
}

/// Reads world `C`'s light settings into a [`LightSettings`]. A world returning
/// no light config gets nothing, so it costs what it cost without light.
pub(crate) fn build<C: VoxelWorldConfig>(app: &mut App, world: &C) {
    let Some(config) = world.light_propagation() else {
        return;
    };
    let config = config.clamped();
    let emissive_materials = clamped_emission(world);
    let routed = app.world().contains_resource::<route::LightRoute<C>>();
    let fill_cells = FillCells::default();
    let field = fill::driver::field_of(&config);
    // Light starts from the light filters the world declares at plugin
    // build, and `follow_config` follows later changes.
    let filters = app
        .world()
        .resource::<crate::material_table::WorldMaterials<C>>()
        .table
        .light_filters();
    let task = Arc::new(task_settings::<C>(
        &config,
        &emissive_materials,
        filter::FilterTable::new(filters),
        routed,
        field.as_ref().map(|_| fill_cells.clone()),
    ));
    if let Some(mut route) = app.world_mut().get_resource_mut::<route::LightRoute<C>>() {
        route.set_fill_cells(fill_cells.clone());
        route.set_light_colors(light_colors(&task.emission));
        route.set_sky_colors(task.filters.is_colored());
    }
    let sky_rule = SkyRule::of(&config.sky);
    if let Some(rule) = sky_rule {
        let mut probes = SkyProbes::<C>::new(rule, task.filters.clone());
        probes.reads_cells = field.is_some();
        app.insert_resource(probes);
    }
    let mut record = SkyRecord::new(config.sky_record_cap);
    let fill_on = field.is_some();
    if let Some(field) = field {
        record.set_keeps_cells(true);
        app.insert_resource(SkyFillWork::<C>::new(field, fill_cells.clone()));
    }
    let record = Mutex::new(record);
    let mut work = LightWork::<C>::default();
    work.tracks_fill = fill_on;
    let view = LightView::default();
    #[cfg(feature = "sub_grids")]
    if config.sub_grid_sky == config::SubGridSky::Enclosed {
        view.write().lines = Some(Default::default());
    }
    work.view = view.clone();
    app.insert_resource(LightSettings::<C> {
        sky_rule,
        config,
        emissive_materials,
        task,
        view,
        record,
        fill_cells,
        reset: AtomicBool::new(false),
        reset_regenerates: AtomicBool::new(false),
        edit_frame: AtomicU64::new(0),
        new_air: Mutex::new(Vec::new()),
        main_thread: cfg!(target_arch = "wasm32"),
        walks: Mutex::default(),
        invalidated: Mutex::default(),
        _world: PhantomData,
    })
    .insert_resource(work)
    .add_systems(
        PreUpdate,
        (
            (
                Relights::<C>::forget_despawned,
                Relights::<C>::collect,
                edit_systems::<C>(),
                SkyProbes::<C>::collect.run_if(resource_exists::<SkyProbes<C>>),
                probe::reset_light::<C>,
                Relights::<C>::land,
                hinted::follow::<C>,
                SkyFillWork::<C>::follow.run_if(resource_exists::<SkyFillWork<C>>),
            )
                .chain()
                .after(ChunkLifecycle::<C>::collect_chunk_tasks)
                .before(crate::voxel_world_internal::Internals::<C>::stream_chunks),
            // Relights start before chunk tasks, which get the room left in
            // the pool budget.
            Relights::<C>::start
                .after(ChunkLifecycle::<C>::apply_requests)
                .before(ChunkLifecycle::<C>::start_chunk_tasks),
            // Relights for a change of sky fill, then for a settings change,
            // get the room chunk tasks leave, sky probes the room left after
            // them, and fill probes what is left after that.
            (
                Relights::<C>::start_fill,
                Relights::<C>::start_settings,
                SkyProbes::<C>::start.run_if(resource_exists::<SkyProbes<C>>),
                SkyFillWork::<C>::start_probes.run_if(resource_exists::<SkyFillWork<C>>),
            )
                .chain()
                .after(ChunkLifecycle::<C>::start_chunk_tasks)
                .before(
                    crate::generator::WorldGenerator::<C>::hand_over_wanted_and_reach,
                ),
        )
            .in_set(VoxelWorldSet::<C>::default()),
    )
    .add_systems(
        PostUpdate,
        follow_config::<C>
            .run_if(
                |config: Res<C>, materials: Res<crate::material_table::WorldMaterials<C>>| {
                    config.is_changed() || materials.is_changed()
                },
            )
            .after(crate::material_table::WorldMaterials::<C>::follow)
            .before(AssetEventSystems),
    );
    #[cfg(feature = "sub_grids")]
    app.init_resource::<sub_grid::NewChunks<C>>().add_systems(
        PreUpdate,
        sub_grid::name_new_chunks::<C>
            .run_if(sub_grid::NewChunks::<C>::any)
            .after(ChunkLifecycle::<C>::apply_requests)
            .before(Relights::<C>::start)
            .in_set(VoxelWorldSet::<C>::default()),
    );
}

/// The system that takes this frame's committed voxel edits into light.
#[cfg(not(feature = "sub_grids"))]
fn edit_systems<C: VoxelWorldConfig>() -> ScheduleConfigs<ScheduleSystem> {
    edit::relight_edits::<C>.into_configs()
}

/// The systems that take this frame's committed voxel edits into light: the
/// world's, then the sub-grids', once the commit has planned the sub-grids'
/// chunks.
#[cfg(feature = "sub_grids")]
fn edit_systems<C: VoxelWorldConfig>() -> ScheduleConfigs<ScheduleSystem> {
    (
        edit::relight_edits::<C>,
        sub_grid::relight_edits::<C>.run_if(sub_grid::has_sub_grid_edits::<C>),
    )
        .chain()
        .after(crate::sub_grid::SubGrids::<C>::plan_chunks)
}

/// Compares the light config, the emissive list and the light filters of
/// world `C` with what it last applied, on frames where the config resource
/// of the world, or its material table, changed, and does the least the
/// difference needs. A world with a material set takes its emissive
/// list and its light filters from the set.
///
/// What each change does:
///
/// - New render settings are stored for the material to write into
///   its uniform on the same frame.
/// - A changed sky record cap applies at once.
/// - A change of reach, shape, the sky rule, sky fill or the emissive list
///   runs the settings relight: see [`relight_settings`].
/// - A change to the emissive list that changes only light colours runs the
///   recolour relight instead, which relights only the chunks whose light box
///   holds a recoloured material: see [`recolor`]. Either change to the
///   emissive list solves again the coarse chunks holding a changed material.
/// - A change of the light filters of the translucent materials runs the
///   settings relight too. Before it, the world chunks of the world view take
///   their new light filters (see [`refilter`]), the sky record forgets every
///   position holding a light filter, and the column answers of the loaded
///   chunks are worked out again. The sub-grid chunks holding a translucent
///   voxel, and the line records of their sub-grids, are rebuilt from their
///   voxel edits. The forgotten positions refill as sky
///   probes read them again. A first light filter with a colour, or the last
///   one losing it, switches the world between white and coloured light.
///   The change also solves again the coarse chunks whose light read a
///   material whose filter changed.
/// - Making a material translucent or opaque changes which voxels block
///   light, which only the voxels tell. The chunks holding a solid voxel
///   generate again, and light starts over as after a light reset. Every
///   sub-grid chunk and line record is rebuilt from the voxel edits first,
///   so the relights read the new inputs before the chunk tasks of the
///   sub-grid chunks land.
/// - A change of precision or slot capacity also replaces the light texture
///   of the world: see
///   [`LightRoute::replace_texture`](route::LightRoute::replace_texture).
/// - A change of precision relights every loaded chunk and solves every
///   coarse chunk again, since every level is stored in steps of it.
/// - A change of sky fill or of the sky rule first builds the sky fill field
///   again, at once, from the loaded chunks and the cells the sky record
///   holds, so that the relights read the new fill.
/// - A change of `sub_grid_sky` builds or drops the line records of the
///   sub-grids at once. It relights every sub-grid chunk with an open voxel,
///   nearest a camera first, and no world chunk: see
///   [`enclosure::switch`](sub_grid::enclosure::switch).
///
/// Values equal to those last applied start nothing. `shown`, and returning
/// `None` after `Some`, are read once at plugin build: changing them logs a
/// warning once and changes nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn follow_config<C: VoxelWorldConfig>(
    world: Res<C>,
    generator: Res<WorldGenerator<C>>,
    mut settings: ResMut<LightSettings<C>>,
    mut work: ResMut<LightWork<C>>,
    mut probes: Option<ResMut<SkyProbes<C>>>,
    mut fill_work: Option<ResMut<SkyFillWork<C>>>,
    mut route: Option<ResMut<route::LightRoute<C>>>,
    mut budget: ResMut<PoolBudget<C>>,
    chunk_map: Res<ChunkMap<C, C::MaterialIndex>>,
    edits: Res<VoxelEdits<C, C::MaterialIndex>>,
    materials: Res<crate::material_table::WorldMaterials<C>>,
    #[cfg(feature = "sub_grids")] sub_grids: Option<Res<crate::sub_grid::SubGrids<C>>>,
    mut commands: Commands,
    update_buffer: Res<ChunkMapUpdateBuffer<C, C::MaterialIndex>>,
) {
    let Some(config) = world.light_propagation() else {
        warn_once!(
            "light propagation: a world's light_propagation() returned None after \
             returning a config at plugin build, which changes nothing"
        );
        return;
    };
    if config.shown != settings.config.shown {
        warn_once!(
            "light propagation: `shown` is read once at plugin build, so changing it \
             changes nothing"
        );
    }
    let config = config.clamped();
    let emissive = materials.emissive_materials(world.as_ref());
    let applied = &settings.config;
    let sky_changed = config.sky != applied.sky;
    // A change of light colours alone takes the recolour relight instead of
    // the settings relight.
    let new_emission = (emissive != settings.emissive_materials).then(|| {
        color::EmissionTable::new(&emissive)
            .with_colored_filters(settings.task.filters.is_colored())
    });
    let recolored = new_emission
        .as_ref()
        .and_then(|table| settings.task.emission.recolored(table));
    let emission_changed = new_emission.is_some() && recolored.is_none();
    // Coarse chunks have no recolour relight, so any change to the emissive
    // list solves again those holding a changed material.
    let emission_differs = new_emission.is_some();
    // Sky reach changes nothing with sky light off.
    let sky_reach_changed =
        config.sky_reach != applied.sky_reach && config.sky != Sky::Off;
    let fill_changed = config.sky_fill != applied.sky_fill;
    let precision_changed = config.precision != applied.precision;
    let texture_changed =
        precision_changed || config.slot_capacity != applied.slot_capacity;
    let filters = filter::FilterTable::new(materials.table.light_filters());
    let filter_change = settings.task.filters.change_to(&filters);
    let filters_changed = filter_change != filter::FilterChange::None;
    let relights = texture_changed
        || filters_changed
        || sky_changed
        || fill_changed && config.sky != Sky::Off
        || emission_changed
        || sky_reach_changed
        || config.voxel_reach != applied.voxel_reach
        || config.shape != applied.shape;
    let cap_changed = config.sky_record_cap != applied.sky_record_cap;

    if config.rendering != settings.config.rendering {
        settings.config.rendering = config.rendering.clone();
    }
    if cap_changed {
        settings.config.sky_record_cap = config.sky_record_cap;
        settings
            .record
            .lock()
            .unwrap()
            .set_cap(config.sky_record_cap);
    }
    settings.config.wasm_relight_budget = config.wasm_relight_budget;
    // Skipping unreached colours changes no light, so the next solves take
    // the new value and nothing relights.
    if config.skip_unreached_colors != settings.config.skip_unreached_colors {
        settings.config.skip_unreached_colors = config.skip_unreached_colors;
        settings.task = Arc::new(LightTaskSettings {
            skip_unreached_colors: config.skip_unreached_colors,
            ..(*settings.task).clone()
        });
    }
    if config.sky_reach != settings.config.sky_reach && !sky_reach_changed {
        settings.config.sky_reach = config.sky_reach;
    }
    if fill_changed && config.sky == Sky::Off {
        settings.config.sky_fill = config.sky_fill.clone();
    }
    #[cfg(feature = "sub_grids")]
    if config.sub_grid_sky != settings.config.sub_grid_sky {
        settings.config.sub_grid_sky = config.sub_grid_sky;
        let keys = sub_grid::enclosure::switch(
            &settings.view,
            config.sub_grid_sky,
            &edits,
            sub_grids.as_deref(),
            &settings.task.filters,
        );
        for key in keys {
            work.trigger_again(key);
        }
    }
    if !relights {
        if let (Some(table), Some(changed)) = (new_emission, recolored) {
            settings.emissive_materials = emissive;
            let old = settings.task.clone();
            recolor(settings.as_mut(), &mut work, table, &changed);
            // A white world given its first colour sets the `LIGHT_COLOR` def
            // of its materials, and a coloured world made white clears it.
            if let Some(route) = route.as_mut() {
                route.set_light_colors(light_colors(&settings.task.emission));
            }
            work.solve_coarse_holding(&old, &settings.task);
        }
        return;
    }
    settings.walks.lock().unwrap().clear();
    let settings = settings.as_mut();
    settings.config.sky = config.sky.clone();
    settings.config.sky_reach = config.sky_reach;
    settings.config.voxel_reach = config.voxel_reach;
    settings.config.shape = config.shape;
    settings.config.sky_fill = config.sky_fill.clone();
    settings.config.precision = config.precision;
    settings.config.slot_capacity = config.slot_capacity;
    settings.emissive_materials = emissive;
    let field = fill::driver::field_of(&settings.config);
    let old = settings.task.clone();
    let generation = old.generation + 1;
    settings.task = Arc::new(LightTaskSettings {
        counters: old.counters.clone(),
        generation,
        sky_generation: if sky_changed {
            generation
        } else {
            old.sky_generation
        },
        emission_generation: if emission_changed {
            generation
        } else {
            old.emission_generation
        },
        filter_generation: if filters_changed {
            generation
        } else {
            old.filter_generation
        },
        color_generation: old.color_generation,
        recolored: if emission_changed {
            vec![0; settings.emissive_materials.len()].into()
        } else {
            old.recolored.clone()
        },
        ..task_settings::<C>(
            &settings.config,
            &settings.emissive_materials,
            if filters_changed {
                filters
            } else {
                old.filters.clone()
            },
            old.routed,
            field.as_ref().map(|_| settings.fill_cells.clone()),
        )
    });

    // A recolour that comes with a change that relights reaches the route
    // here, as does a first light filter with a colour, or the last one
    // losing it. The first and the last also set and clear `SKY_COLOR`.
    let colored_changed =
        old.emission.is_colored() != settings.task.emission.is_colored();
    if let Some(route) = route.as_mut() {
        if emission_differs || colored_changed {
            route.set_light_colors(light_colors(&settings.task.emission));
        }
        route.set_sky_colors(settings.task.filters.is_colored());
    }

    let mut sky_changed_at = HashSet::new();
    match filter_change {
        filter::FilterChange::None => {}
        filter::FilterChange::Filters => {
            refilter(settings, &old.filters, &chunk_map, &update_buffer, &edits);
            #[cfg(feature = "sub_grids")]
            sub_grid::enclosure::follow_filters::<C>(
                &settings.view,
                &edits,
                &settings.task.filters,
                &settings.task.emission,
                false,
            );
            let mut record = settings.record.lock().unwrap();
            record.forget_filtered();
            if let Some(probes) = probes.as_mut() {
                probes.filters = settings.task.filters.clone();
                if !sky_changed {
                    sky_changed_at.extend(probe::answer_loaded_again(
                        probes,
                        &settings.view,
                        &mut record,
                        &chunk_map,
                        &edits,
                        &generator.generator,
                        &[],
                        true,
                    ));
                }
            }
        }
        // The chunks holding the material generate again, which works out
        // their inputs, so light starts over as after a light reset.
        filter::FilterChange::Materials => {
            // Sub-grid chunks run their chunk tasks again too, but the
            // relights of the reset read their inputs before those land.
            #[cfg(feature = "sub_grids")]
            sub_grid::enclosure::follow_filters::<C>(
                &settings.view,
                &edits,
                &settings.task.filters,
                &settings.task.emission,
                true,
            );
            if let Some(probes) = probes.as_mut() {
                probes.filters = settings.task.filters.clone();
            }
            settings
                .reset_regenerates
                .store(true, std::sync::atomic::Ordering::Release);
            settings
                .reset
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }
    if let (true, Some(route)) = (texture_changed, route.as_mut()) {
        route.replace_texture(config.precision, config.slot_capacity);
        for (entity, tag) in route.take_changed_tags() {
            commands.entity(entity).try_insert(MeshTag::new(tag));
        }
    }

    let mut new_probes: Option<SkyProbes<C>> = None;
    if sky_changed {
        settings.sky_rule = SkyRule::of(&settings.config.sky);
        if let Some(route) = route.as_mut() {
            route.set_unlit_sky(placeholder_sky(&settings.config));
        }
        let mut record = settings.record.lock().unwrap();
        match (settings.sky_rule, probes.as_mut()) {
            (None, probes) => {
                if probes.is_some() {
                    commands.remove_resource::<SkyProbes<C>>();
                    budget.set_running(JobKind::SkyProbe, 0);
                }
                let lit: Vec<(IVec3, Entity)> = {
                    let view = settings.view.read();
                    view.world_chunks()
                        .filter(|(_, chunk)| chunk.light.inputs.columns.has_sky())
                        .map(|(position, chunk)| (position, chunk.entity))
                        .chain(
                            view.world_air()
                                .filter(|(_, air)| air.inputs.columns.has_sky())
                                .map(|(position, _)| (position, view::ENTRY)),
                        )
                        .collect()
                };
                for (position, entity) in lit {
                    let none = ColumnAnswer::none();
                    probe::replace_columns(&settings.view, position, entity, none);
                    sky_changed_at.insert(position);
                }
            }
            (Some(rule), Some(probes)) => {
                probes.set_rule(rule);
                sky_changed_at.extend(probe::answer_loaded_again(
                    probes,
                    &settings.view,
                    &mut record,
                    &chunk_map,
                    &edits,
                    &generator.generator,
                    &[],
                    true,
                ));
            }
            (Some(rule), None) => {
                record.clear();
                let mut probes = SkyProbes::<C>::new(rule, settings.task.filters.clone());
                sky_changed_at.extend(probe::answer_loaded_again(
                    &mut probes,
                    &settings.view,
                    &mut record,
                    &chunk_map,
                    &edits,
                    &generator.generator,
                    &[],
                    true,
                ));
                new_probes = Some(probes);
            }
        }
    }
    if sky_changed || fill_changed {
        work.tracks_fill = field.is_some();
        work.take_fill_touched();
        let mut record = settings.record.lock().unwrap();
        record.set_keeps_cells(field.is_some());
        if let Some(probes) = new_probes.as_mut().or(probes.as_deref_mut()) {
            probes.reads_cells = field.is_some();
            probes.take_touched();
        }
        let probes = new_probes.as_ref().or(probes.as_deref());
        match (field, settings.sky_rule) {
            (Some(field), Some(rule)) => {
                let learn = |work: &mut SkyFillWork<C>, record: &mut SkyRecord| {
                    work.learn_everything(
                        &settings.view,
                        record,
                        probes,
                        rule,
                        &edits,
                        &generator.generator,
                    )
                };
                match fill_work.as_mut() {
                    Some(work) => {
                        work.reset(field);
                        learn(work, &mut record);
                    }
                    None => {
                        let mut work =
                            SkyFillWork::<C>::new(field, settings.fill_cells.clone());
                        learn(&mut work, &mut record);
                        commands.insert_resource(work);
                    }
                }
            }
            _ => {
                if fill_work.is_some() {
                    commands.remove_resource::<SkyFillWork<C>>();
                    budget.set_running(JobKind::FillProbe, 0);
                }
                settings.fill_cells.write().clear();
            }
        }
    }
    if let Some(probes) = new_probes {
        commands.insert_resource(probes);
    }
    if precision_changed {
        // Every grid's chunks, sub-grids' included.
        let keys: Vec<GridKey> = settings.view.read().chunks.keys().copied().collect();
        for key in keys {
            work.trigger_settings(key);
        }
        work.solve_coarse_again();
    } else {
        // Making a material translucent or opaque generates its chunks
        // again, coarse ones included, so only a change of filters alone
        // solves coarse chunks again here.
        if emission_differs || filter_change == filter::FilterChange::Filters {
            work.solve_coarse_holding(&old, &settings.task);
        }

        relight_settings(
            settings,
            &mut work,
            &chunk_map,
            &sky_changed_at,
            emission_changed,
        );
    }
    // The settings relight skips some chunks whose light changes only in
    // colour, such as a chunk of air with no solid in its padding, and a
    // change of colour alone ripples nowhere. So the chunks around each
    // recoloured material are marked here too.
    if let Some(changed) = recolored.filter(|changed| !changed.is_empty()) {
        for key in holding_materials(&settings.view, &changed) {
            work.trigger_settings(key);
        }
    }
}

/// Gives each world chunk of the world view the light filters of its voxels
/// under the light filters of `settings`, for a change from the table `old`
/// that keeps every material translucent or opaque as it was.
///
/// A chunk keeps its voxels by filter, not by material. So where every
/// material of an old filter takes one new filter, the voxels of the old
/// filter take the new one, at a cost that grows with the filters of the
/// chunk. Where materials of one old filter take different filters, only the
/// voxels tell them apart, and the chunk reads its published voxels and its
/// edits again, at a cost that grows with its voxels. A chunk that holds no
/// light filter keeps its inputs, so the cost grows with the chunks holding
/// one.
///
/// The voxels of a chunk whose light has landed may still wait in
/// `update_buffer`, when a flush found the chunk map read by another thread.
/// The chunk then reads the newest of them there.
fn refilter<C: VoxelWorldConfig>(
    settings: &LightSettings<C>,
    old: &filter::FilterTable<C::MaterialIndex>,
    chunk_map: &ChunkMap<C, C::MaterialIndex>,
    update_buffer: &ChunkMapUpdateBuffer<C, C::MaterialIndex>,
    edits: &VoxelEdits<C, C::MaterialIndex>,
) {
    let new = &settings.task.filters;
    let chunk_map = chunk_map.get_read_lock();
    let mut view = settings.view.write();
    for (key, chunk) in view.chunks.iter_mut() {
        let inputs = &chunk.light.inputs;
        let Some(held) = inputs.filters.as_ref() else {
            continue;
        };
        if !key.is_world() || chunk.is_entry() {
            continue;
        }
        let mapped = held
            .mapped(|filter| new.successor(old, filter), &inputs.occupancy)
            .map(|filters| inputs::LightInputs {
                filters: filters.map(Arc::new),
                ..inputs.with_columns(inputs.columns.clone())
            });
        let refiltered = mapped.or_else(|| {
            let unflushed = || {
                update_buffer
                    .iter()
                    .rev()
                    .find(|(held, _, entity)| held == key && *entity == chunk.entity)
                    .map(|(_, data, _)| data)
            };
            let data = unflushed().or_else(|| chunk_map.get_in(key))?.clone();
            let bucket = edits
                .buckets_in(key.grid(), std::iter::once(key.position()))
                .pop()
                .flatten();
            let rescan = inputs::Rescan {
                data,
                edits: bucket,
            };
            Some(inputs.refiltered(key.position(), &rescan, new))
        });
        let Some(refiltered) = refiltered else {
            continue;
        };
        let light = &chunk.light;
        chunk.light = Arc::new(solver::ChunkLight {
            inputs: Arc::new(refiltered),
            sky: light.sky.clone(),
            voxel: light.voxel.clone(),
            color: light.color.clone(),
            sky_color: light.sky_color.clone(),
            borders: light.borders.clone(),
            precision: light.precision,
        });
    }
}

/// Runs the recolour relight, for a change to the emissive list that changed
/// the light colours of the material indices `changed` and nothing else.
///
/// From now on the chunk tasks and relights of the world solve with `table`.
/// Every chunk and light entry whose light box holds an emissive voxel of a
/// changed material is marked for a relight with the settings relights, the
/// chunks of sub-grids included. Old light shows until new light lands. With
/// `changed` empty it does nothing, since the two tables give the same light.
///
/// No level moves, so nothing ripples, and the light of no other chunk can
/// change. The chunks are found from the note each chunk keeps of its
/// emissive materials, so the cost grows with the chunks in the world view,
/// not with their voxels. A relight already running for one of them lands,
/// and another follows it. A chunk task that solved under the old light
/// colours relights as it lands, if its light box held a changed material:
/// see [`LightTaskSettings::recolored`].
fn recolor<C: VoxelWorldConfig>(
    settings: &mut LightSettings<C>,
    work: &mut LightWork<C>,
    table: color::EmissionTable<C::MaterialIndex>,
    changed: &[u16],
) {
    if changed.is_empty() {
        return;
    }
    let old = settings.task.clone();
    let color_generation = old.color_generation + 1;
    let mut recolored = old.recolored.to_vec();
    for material in changed {
        recolored[*material as usize] = color_generation;
    }
    settings.task = Arc::new(LightTaskSettings {
        precision: old.precision,
        voxel_scale: old.voxel_scale.clone(),
        sky_scale: old.sky_scale.clone(),
        shape: old.shape,
        routed: old.routed,
        emission: table,
        filters: old.filters.clone(),
        counters: old.counters.clone(),
        generation: old.generation,
        sky_generation: old.sky_generation,
        emission_generation: old.emission_generation,
        filter_generation: old.filter_generation,
        color_generation,
        recolored: recolored.into(),
        fill: old.fill.clone(),
        skip_unreached_colors: old.skip_unreached_colors,
    });
    for key in holding_materials(&settings.view, changed) {
        work.trigger_recolor(key);
    }
}

/// Returns the chunks and light entries that hold, or lie beside, an emissive
/// voxel of a material index in `materials`. Those are the chunks and light
/// entries at each holder and at the 26 chunk positions around it in its
/// grid.
///
/// The holders are found from the note each one keeps of its emissive
/// materials, and can be chunks, light entries or hinted air. The chunks of a
/// sub-grid count as the chunks of the world do.
fn holding_materials(view: &LightView, materials: &[u16]) -> Vec<GridKey> {
    let view = view.read();
    let mut holding = HashSet::new();
    let holds = |inputs: &inputs::LightInputs| {
        inputs
            .emissive
            .materials()
            .iter()
            .any(|material| materials.contains(material))
    };
    let holders = view
        .chunks
        .iter()
        .filter(|(_, chunk)| holds(&chunk.light.inputs))
        .map(|(key, _)| key)
        .chain(
            view.air
                .iter()
                .filter(|(_, air)| holds(&air.inputs))
                .map(|(key, _)| key),
        );
    for key in holders {
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    let around = GridKey::level_0(
                        key.grid(),
                        key.position() + IVec3::new(x, y, z),
                    );
                    if view.chunks.contains_key(&around) {
                        holding.insert(around);
                    }
                }
            }
        }
    }
    holding.into_iter().collect()
}

/// Runs the settings relight: marks for a relight every world chunk with an
/// open voxel touching a solid by a face, an edge or a corner, counting the
/// solids in its padding. It also marks every light entry, and every chunk
/// whose direct sky changed. Old light shows until new light lands. A change
/// of light colour alone runs [`recolor`] instead.
///
/// A chunk with open and solid voxels always has such an open voxel, and a
/// chunk of air has one exactly when a solid lies in its padding. A chunk of
/// air with no solid in its padding keeps its light, which may then lag a
/// setting behind. No face reads that light, and a change to its direct sky
/// relights it. A chunk holding a translucent voxel and no opaque one
/// relights too, since its translucent voxels hold light. A chunk of opaque
/// voxels has no open voxel. It relights only when
/// `emission_changed`, to find its emissive voxels again for the solves of
/// its neighbours.
///
/// Every sub-grid chunk with an open voxel relights too, and a solid one
/// when `emission_changed`. A sub-grid has a chunk only where its padded
/// voxels hold a solid, so each of its chunks of air lies beside one.
fn relight_settings<C: VoxelWorldConfig>(
    settings: &LightSettings<C>,
    work: &mut LightWork<C>,
    chunk_map: &ChunkMap<C, C::MaterialIndex>,
    sky_changed_at: &HashSet<IVec3>,
    emission_changed: bool,
) {
    let chunk_map = chunk_map.get_read_lock();
    let marked: Vec<IVec3> = settings
        .view
        .read()
        .world_chunks()
        .filter(|(position, chunk)| {
            sky_changed_at.contains(position)
                || chunk.is_entry()
                || match chunk.light.inputs.opaque() {
                    Occupancy::Mixed(_) => true,
                    Occupancy::Full => emission_changed,
                    // A chunk of translucent voxels holds light, though no
                    // voxel of it is opaque.
                    Occupancy::Open => {
                        chunk.light.inputs.filters.is_some()
                            || chunk_map.get(&ChunkKey::new(*position, 0)).is_some_and(
                                |data| matches!(data.fill_type, FillType::Mixed),
                            )
                    }
                }
        })
        .map(|(position, _)| position)
        .collect();
    for position in marked {
        work.trigger_settings(in_world(position));
    }
    #[cfg(feature = "sub_grids")]
    {
        let marked: Vec<GridKey> = settings
            .view
            .read()
            .chunks
            .iter()
            .filter(|(key, chunk)| {
                !key.is_world()
                    && (emission_changed || chunk.light.inputs.opaque().has_open_voxel())
            })
            .map(|(key, _)| *key)
            .collect();
        for key in marked {
            work.trigger_settings(key);
        }
    }
    // Hinted air holding no light entry whose direct sky changed passes the
    // change on to the chunks around it.
    let air: Vec<IVec3> = {
        let view = settings.view.read();
        sky_changed_at
            .iter()
            .filter(|position| view.is_air(in_world(**position)))
            .copied()
            .collect()
    };
    for position in air {
        work.trigger(in_world(position));
    }
}

/// Makes `route` read the light colours of the emissive materials of world
/// `C`, and whether a light filter of the world has a colour. The material
/// setup calls it before [`build`] runs, so a world that is coloured at
/// startup makes its material with the `LIGHT_COLOR` and `SKY_COLOR` shader
/// defs already set.
pub(crate) fn read_light_colors<C: VoxelWorldConfig>(
    route: &mut route::LightRoute<C>,
    world: &C,
) {
    let filters =
        crate::material_table::MaterialTable::of_config(world, 0).light_filters();
    let colored_filters = filter::FilterTable::new(filters).is_colored();
    let table = color::EmissionTable::new(&clamped_emission(world))
        .with_colored_filters(colored_filters);
    route.set_light_colors(light_colors(&table));
    route.set_sky_colors(colored_filters);
}

/// Returns the packed light colour of each material index of `emission`, for
/// the route of a world, or `None` where the table isn't coloured.
fn light_colors<I>(emission: &color::EmissionTable<I>) -> Option<&[u16]> {
    emission.is_colored().then(|| emission.colors())
}

/// World `C`'s emissive list, with each level clamped.
fn clamped_emission<C: VoxelWorldConfig>(world: &C) -> Vec<(C::MaterialIndex, Emission)> {
    world
        .emissive_materials()
        .into_iter()
        .map(|(material, emission)| (material, emission.clamped()))
        .collect()
}

/// The level of sky light a chunk shows before its light lands: direct sky,
/// as a column nothing has settled shows, or 0 with sky light off.
pub(crate) fn placeholder_sky(config: &LightPropagation) -> u8 {
    if config.sky == Sky::Off {
        0
    } else {
        15
    }
}

/// What chunk tasks read of `config`, which must be clamped.
fn task_settings<C: VoxelWorldConfig>(
    config: &LightPropagation,
    emissive_materials: &[(C::MaterialIndex, Emission)],
    filters: filter::FilterTable<C::MaterialIndex>,
    routed: bool,
    fill: Option<FillCells>,
) -> LightTaskSettings<C::MaterialIndex> {
    let precision = config.precision;
    LightTaskSettings {
        precision,
        voxel_scale: LevelScale::new(config.voxel_reach as u32, precision),
        sky_scale: (config.sky != Sky::Off)
            .then(|| LevelScale::new(config.sky_reach as u32, precision)),
        shape: config.shape,
        routed,
        emission: color::EmissionTable::new(emissive_materials)
            .with_colored_filters(filters.is_colored()),
        filters,
        counters: Arc::new(LightCounters::default()),
        generation: 0,
        sky_generation: 0,
        emission_generation: 0,
        filter_generation: 0,
        color_generation: 0,
        recolored: vec![0; emissive_materials.len()].into(),
        fill,
        skip_unreached_colors: config.skip_unreached_colors,
    }
}
