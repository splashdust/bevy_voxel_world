//! Queries for live terrain
//!
//! This module answers terrain panel queries against the settings held by the
//! live handle. Each answer carries a count so the caller can discard results
//! for older settings.
//!
//! Noise costs, warp folds, cave reach and rules that cannot match are
//! available immediately. Queries that sample terrain or estimate costs
//! return a Bevy [`Task`] on the [`AsyncComputeTaskPool`]. Dropping the task
//! cancels it.

use std::num::NonZeroUsize;
use std::sync::{Arc, PoisonError};
use std::time::Duration;

use bevy::math::IVec3;
use bevy::platform::time::Instant;
use bevy::tasks::futures_lite::future::yield_now;
use bevy::tasks::{AsyncComputeTaskPool, Task, TaskPool};
use bevy_voxel_world::prelude::{ChunkAnswer, ChunkKey, VoxelWorldGenerator};
use bvw_terrain_core::caves::{Carver, CaveInputs, Caves, room_spread};
use bvw_terrain_core::column::{ColumnTile, KeptColumn, TILE_EDGE};
use bvw_terrain_core::cue_map;
use bvw_terrain_core::materials::{
    Materials, NearCaves, NoMatch, matching_nothing, topmost,
};
use bvw_terrain_core::precompute::{Stage, columns_per_level};
use bvw_terrain_core::settings::{CaveShape, PaintedMapKind};
use bvw_terrain_core::spread::Spread;
use bvw_terrain_core::surface::{Picture, Sampled, Surface};
use bvw_terrain_core::value_map::{self, Within};
use bvw_terrain_core::{Bound, TerrainSettings};
use uuid::Uuid;

use super::costs::{PieceCost, Recorder, work_out_timed};
use super::stored::Overlay;
use super::{LiveColumns, power, reads};
use crate::hints::HintBounds;
use crate::once::Once;
use crate::reference_chunk;
use crate::source::ColumnSource;
use crate::terrain::{State, Terrain, fill_materials};

/// An answer of live columns' handle, with the count of the settings it was
/// made for: see [`LiveColumns::count`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer<T> {
    /// The count of the settings the answer was made for.
    pub count: u64,
    /// The answer.
    pub value: T,
}

/// A painted map's raw cells over the terrain rectangle, one per pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaintedMapPicture {
    /// The width and height in pixels.
    pub size: [u32; 2],
    /// The cells, row by row along x from the rectangle's minimum corner.
    pub pixels: PaintedMapPixels,
}

/// The painted cell under each pixel's centre.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PaintedMapPixels {
    /// The slot and level of each cell. Slot 0 is unpainted.
    Cues(Vec<(u8, u8)>),
    /// The value of each cell over 0..=65535. Zero is unpainted.
    Values(Vec<u16>),
}

/// Each enabled soil layer's and material rule's cost: the time a game
/// pays for it per chunk, by its key, soil layers first, each in the
/// settings' order. See [`LiveColumns::material_costs`].
pub type MaterialCosts = Vec<(Uuid, Duration)>;

/// Each enabled cave carver's cost: the time a game pays for it per chunk,
/// by its key, in the settings' order. See [`LiveColumns::carver_costs`].
pub type CarverCosts = Vec<(Uuid, Duration)>;

/// How many level-0 chunks a carver's cost is timed over, at most.
const CARVER_CHUNKS: i32 = 8;

/// How many runs each of a soil layer's or material rule's two times is
/// the median of.
const MATERIAL_RUNS: usize = 9;

/// How many voxels a chunk spans along each axis at level 0.
const CHUNK_SIZE: i32 = 32;

/// How many times what a game pays has been timed in this process, for the
/// tests.
#[cfg(test)]
static GAME_TIMINGS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns how many times what a game pays has been timed in this process.
#[cfg(test)]
pub(crate) fn game_timings() -> usize {
    GAME_TIMINGS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many times the cave carvers have been timed in this process, for
/// the tests.
#[cfg(test)]
static CARVER_TIMINGS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns how many times the cave carvers have been timed in this process.
#[cfg(test)]
pub(crate) fn carver_timings() -> usize {
    CARVER_TIMINGS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many times the soil layers and material rules have been timed in
/// this process, for the tests.
#[cfg(test)]
static MATERIAL_TIMINGS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns how many times the soil layers and material rules have been
/// timed in this process.
#[cfg(test)]
pub(crate) fn material_timings() -> usize {
    MATERIAL_TIMINGS.load(std::sync::atomic::Ordering::Relaxed)
}

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    /// Returns the count of the settings the handle holds: 0 for the
    /// settings it was made with, and one more for each change of settings
    /// it has taken since, so the count names the settings.
    pub fn count(&self) -> u64 {
        self.held().count
    }

    /// Returns the cost of the noise field or the noise layer `key`,
    /// measured as live columns work out tiles: its time a column, not
    /// measured yet, or unused. None if the settings hold no noise field or
    /// noise layer of that key.
    ///
    /// A field's time is its own work and its warp's, never the fields its
    /// settings follow, which are timed as themselves, and a layer's is its
    /// curves and its blend. A change to a piece's own settings, or to
    /// anything it follows, starts its figure afresh: for a field, the
    /// fields its settings follow and the terrain seed; for a layer, the
    /// fields it follows and, if it follows the surface below, the base
    /// height and every enabled entry beneath it. Other pieces keep their
    /// figures.
    pub fn cost(&self, key: Uuid) -> Option<Answer<PieceCost>> {
        let held = self.held();
        let value = self.costs.cost(key)?;
        Some(Answer {
            count: held.count,
            value,
        })
    }

    /// Returns the fold of the warp of the noise field `key` over the
    /// terrain rectangle: the most its warp strength's magnitude can be
    /// there, by the strength's bound, times the steeper of its warp's two
    /// axes' slope bounds, each per voxel. Past 1, the warp can fold the
    /// ground into cliffs. The answer is none for a field without a warp,
    /// and there's no answer if the settings hold no noise field of that
    /// key.
    pub fn warp_fold(&self, key: Uuid) -> Option<Answer<Option<f64>>> {
        let (settings, count, maps) = self.snapshot_with_maps();
        settings
            .noise_fields
            .iter()
            .find(|field| field.key == key)?;
        Some(Answer {
            count,
            value: Surface::with_painted_maps(&settings, &maps).warp_fold(key),
        })
    }

    /// Returns a task that samples the spread of `sampled` on a grid of up
    /// to 256 × 256 cells over the terrain rectangle. An unknown key
    /// returns none.
    ///
    /// The spread of a value map or map cue shows its effective readings.
    /// A disabled map or a map with cells still to arrive reads unpainted.
    /// Use [`Self::value_map_spread`] for the spread of a value map as
    /// painted and [`Self::painted_map_picture`] for raw cell values.
    ///
    /// For built-in inputs kept in columns, the task reads the stored
    /// column wherever its level-0 region is current and live columns
    /// elsewhere. Both give the same bits where the stored region is
    /// current.
    pub fn spread(&self, sampled: Sampled) -> Option<Task<Answer<Spread>>> {
        if let Sampled::ValueMap(key) = sampled {
            return self.value_map_spread_task(key, false);
        }
        let snapshot = self.snapshot_columns();
        let ColumnSnapshot {
            settings,
            count,
            surface,
            ..
        } = &snapshot;
        let count = *count;
        if let Sampled::CueReading(cue, reading) = sampled
            && settings.painted_maps.iter().any(|map| {
                !map.enabled
                    && matches!(&map.kind, PaintedMapKind::Cues(map)
                        if map.cues.iter().any(|item| item.key == cue))
            })
        {
            let [across, down] = surface.grid().cells();
            return Some(pool().spawn(async move {
                Answer {
                    count,
                    value: Spread::of(
                        cue_map::range_of(reading),
                        vec![0.0; across as usize * down as usize],
                    ),
                }
            }));
        }
        surface.range_of(&sampled, &[])?;
        Some(pool().spawn(async move {
            let samples = snapshot.samples(sampled).await;
            Answer {
                count,
                value: snapshot.spread(sampled, samples),
            }
        }))
    }

    /// Returns a task with the spread of the value map `key` as painted,
    /// over 0..1 on the same grid as [`Self::spread`]. An unknown map or a
    /// cue map returns none. The task samples readings from the held
    /// cells, including for a disabled map. A map with cells still to
    /// arrive reads unpainted.
    ///
    /// Use [`Self::spread`] for effective readings under the enabled flag
    /// and [`Self::painted_map_picture`] for raw cell values.
    pub fn value_map_spread(&self, key: Uuid) -> Option<Task<Answer<Spread>>> {
        self.value_map_spread_task(key, true)
    }

    fn value_map_spread_task(
        &self,
        key: Uuid,
        include_disabled: bool,
    ) -> Option<Task<Answer<Spread>>> {
        let held = self.held();
        let settings = &held.settings;
        let entry = settings
            .painted_maps
            .iter()
            .find(|map| map.key == key && map.kind == PaintedMapKind::Values)?;
        let map = if entry.enabled || include_disabled {
            held.painted.values.get(key).cloned()
        } else {
            None
        };
        let count = held.count;
        let rectangle = &settings.rectangle;
        let within = Within::new(
            [rectangle.from.x, rectangle.from.z],
            [rectangle.to.x, rectangle.to.z],
        );
        Some(pool().spawn(async move {
            let map = map.unwrap_or_default();
            Answer {
                count,
                value: value_map::spread(&map, &within),
            }
        }))
    }

    /// Returns a task that pictures the painted map `key` over the terrain
    /// rectangle, or none if the settings name no such map. Each pixel
    /// holds the raw cell beneath its centre, including for disabled maps.
    /// Cells that haven't arrived yet read as unpainted.
    pub fn painted_map_picture(
        &self,
        key: Uuid,
        size: [u32; 2],
    ) -> Option<Task<Answer<PaintedMapPicture>>> {
        let held = self.held();
        let settings = &held.settings;
        let map = settings.painted_maps.iter().find(|map| map.key == key)?;
        let from = [settings.rectangle.from.x, settings.rectangle.from.z];
        let to = [settings.rectangle.to.x, settings.rectangle.to.z];
        let count = held.count;
        let cues = held.painted.cues.get(key).cloned();
        let values = held.painted.values.get(key).cloned();
        let is_cue_map = matches!(map.kind, PaintedMapKind::Cues(_));
        Some(pool().spawn(async move {
            let pixels = if is_cue_map {
                let map = cues.as_deref();
                PaintedMapPixels::Cues(
                    picture_cells(from, to, size, |cell| {
                        map.map_or((0, 0), |map| map.cell(cell))
                    })
                    .await,
                )
            } else {
                let map = values.as_deref();
                PaintedMapPixels::Values(
                    picture_cells(from, to, size, |cell| {
                        map.map_or(0, |map| map.cell(cell))
                    })
                    .await,
                )
            };
            Answer {
                count,
                value: PaintedMapPicture { size, pixels },
            }
        }))
    }

    /// Returns a task that gives a picture `size` pixels, width then
    /// height, of `sampled` over the terrain rectangle, or none if the
    /// settings hold no noise field or stack entry `sampled` names: one
    /// value a pixel, row by row from the rectangle's minimum corner, each
    /// the value of the column that holds the pixel's centre, with the range
    /// to colour it over, the input's range as its spread has it.
    ///
    /// The panel asks for pictures of a noise field, and of the surface
    /// after a stack entry, before the fill margin's blend.
    pub fn picture(
        &self,
        sampled: Sampled,
        size: [u32; 2],
    ) -> Option<Task<Answer<Picture>>> {
        self.sample_picture(sampled, size, move |surface, _, pixel| {
            surface.picture_column(size, pixel)
        })
    }

    /// Returns a picture on a regular grid of level-0 columns. The
    /// upper-left pixel samples `first` in XZ, and adjacent pixels are
    /// `spacing` voxels apart along their axis. Like [`Self::picture`],
    /// this snapshots the live surface and computes samples off-thread.
    /// A sample outside the terrain rectangle uses its closest column in
    /// the rectangle, so the grid can span partly covered painted-map cells.
    /// Returns none if `sampled` names no input in the settings. A sample
    /// outside the `i32` range after clipping gives NaN.
    pub fn picture_on_grid(
        &self,
        sampled: Sampled,
        first: [i64; 2],
        spacing: u32,
        size: [u32; 2],
    ) -> Option<Task<Answer<Picture>>> {
        self.sample_picture(sampled, size, move |_, [from, to], pixel| {
            [0, 1].map(|axis| {
                first[axis]
                    .saturating_add(
                        i64::from(pixel[axis]).saturating_mul(i64::from(spacing)),
                    )
                    .clamp(from[axis], to[axis] - 1)
            })
        })
    }

    fn sample_picture(
        &self,
        sampled: Sampled,
        size: [u32; 2],
        column_at: impl Fn(&Surface, [[i64; 2]; 2], [u32; 2]) -> [i64; 2] + Send + 'static,
    ) -> Option<Task<Answer<Picture>>> {
        let snapshot = self.snapshot_columns();
        let ColumnSnapshot {
            settings,
            count,
            surface,
            ..
        } = &snapshot;
        let count = *count;
        let rectangle = [
            [settings.rectangle.from.x, settings.rectangle.from.z],
            [settings.rectangle.to.x, settings.rectangle.to.z],
        ];
        surface.range_of(&sampled, &[])?;
        Some(pool().spawn(async move {
            let samples = match sampled.ranges_over_samples() {
                true => snapshot.samples(sampled).await,
                false => Vec::new(),
            };
            let range = snapshot
                .surface
                .range_of(&sampled, &samples)
                .expect("the settings name it");
            let mut values = Vec::with_capacity(size[0] as usize * size[1] as usize);
            for y in 0..size[1] {
                values.extend((0..size[0]).map(|x| {
                    let column = column_at(&snapshot.surface, rectangle, [x, y]);
                    snapshot.sample(sampled, column).unwrap_or(f64::NAN)
                }));
                yield_now().await;
            }
            Answer {
                count,
                value: Picture {
                    size,
                    values,
                    range,
                },
            }
        }))
    }

    /// Returns a task that measures the time per level-0 chunk with the
    /// `noise_terrain_lod` lookup.
    ///
    /// The first task to request this measurement performs it. All terrain
    /// handles in the process share the result. See the reference chunk in
    /// [the terrain panel queries](crate#terrain-panel-queries).
    pub fn reference_chunk_time(&self) -> Task<Answer<Duration>> {
        let count = self.count();
        pool().spawn(async move {
            Answer {
                count,
                value: reference_chunk::duration().await,
            }
        })
    }

    /// Returns the time to generate a chunk divided by the
    /// [reference chunk time](Self::reference_chunk_time).
    /// A ratio of 2 means the lookup takes twice as long as the reference.
    ///
    /// The task prepares the column tile for the level-0 chunk at the
    /// centre of the terrain surface. It then times the lookup over all
    /// 34 × 34 × 34 padded samples in the order used by the generator.
    /// This excludes decoding because several chunks share a region.
    ///
    /// The task keeps the shortest of five rounds. It repeats the
    /// measurement when settings that affect voxels change.
    pub fn relative_streaming_cost(&self) -> Task<Answer<f64>> {
        let (settings, count, game, indexes) = {
            let mut held = self.held();
            let current = match &held.game {
                Some((timed, game)) if reads::same(timed, &held.settings) => {
                    Arc::clone(game)
                }
                _ => {
                    let game = Arc::new(Once::new());
                    held.game = Some((held.settings.clone(), Arc::clone(&game)));
                    game
                }
            };
            let indexes = self.shared.state().indexes().clone();
            (held.settings.clone(), held.count, current, indexes)
        };
        pool().spawn(async move {
            let game = game.get(|| time_game(&settings, &indexes)).await;
            let reference = reference_chunk::duration().await;
            Answer {
                count,
                value: game.as_secs_f64() / reference.as_secs_f64(),
            }
        })
    }

    /// Returns the enabled material rules that can match nothing, from the
    /// settings alone, each with the first reason that applies and the
    /// condition it comes from, in the stack's order from the bottom. See
    /// `bvw_terrain_core`'s `materials::matching_nothing`.
    pub fn rules_matching_nothing(&self) -> Answer<Vec<NoMatch>> {
        let (settings, count) = self.snapshot();
        Answer {
            count,
            value: matching_nothing(&settings),
        }
    }

    /// Returns a task that gives each enabled soil layer's and material
    /// rule's cost: the time a game pays for it per chunk.
    ///
    /// It's timed over the level-0 chunk that holds the kept surface at the
    /// terrain rectangle's centre column, whose tile is worked out first.
    /// Each run works out the materials of the tile's columns, then the
    /// chunk's materials, as runs down each of its columns, with their
    /// depths below a cave and heights above a cave from the chunk's caves,
    /// worked out once before the runs, since they're the carvers' cost.
    /// Its runs are
    /// timed with the soil layers and rules as held, and with each enabled
    /// one disabled in turn, the median of 9 runs each, and an item's cost
    /// is the first time less the second, never below 0. It's timed when
    /// first asked for, and again whenever the settings a game's voxels
    /// read change, the soil layers' and the rules' among them, so the cost
    /// a card shows follows the author's edits.
    pub fn material_costs(&self) -> Task<Answer<MaterialCosts>> {
        let (settings, count, costs) = {
            let mut held = self.held();
            let current = match &held.material_costs {
                Some((timed, costs)) if reads::same(timed, &held.settings) => {
                    Arc::clone(costs)
                }
                _ => {
                    let costs = Arc::new(Once::new());
                    held.material_costs =
                        Some((held.settings.clone(), Arc::clone(&costs)));
                    costs
                }
            };
            (held.settings.clone(), held.count, current)
        };
        pool().spawn(async move {
            Answer {
                count,
                value: costs.get(|| time_materials(&settings)).await,
            }
        })
    }

    /// Returns a task that gives each enabled cave carver's cost: the time
    /// a game pays for it per chunk.
    ///
    /// It's timed over the level-0 chunks of the chunk column at the
    /// terrain rectangle's centre, from the one the surface crosses at the
    /// centre column down through the deepest any enabled carver reaches,
    /// at most 8, whose tile is worked out first. Each run works out the
    /// caves of each of those chunks, a chunk at a time, as a game's lookup
    /// does. Its runs are timed with the carvers as held, and with each
    /// enabled one disabled in turn, the median of 9 runs each, and a
    /// carver's cost is the first time less the second, never below 0,
    /// over the chunks' count. It's timed when first asked for, and again
    /// whenever the settings a game's voxels read change, the carvers'
    /// among them.
    pub fn carver_costs(&self) -> Task<Answer<CarverCosts>> {
        let (settings, count, costs) = {
            let mut held = self.held();
            let current = match &held.carver_costs {
                Some((timed, costs)) if reads::same(timed, &held.settings) => {
                    Arc::clone(costs)
                }
                _ => {
                    let costs = Arc::new(Once::new());
                    held.carver_costs = Some((held.settings.clone(), Arc::clone(&costs)));
                    costs
                }
            };
            (held.settings.clone(), held.count, current)
        };
        pool().spawn(async move {
            Answer {
                count,
                value: costs.get(|| time_carvers(&settings)).await,
            }
        })
    }

    /// Returns a task that gives the spread of the noise of the room
    /// carver `key`, after its style and its warp, over −1..1, sampled on a
    /// grid of 128 × 128 cells over the terrain rectangle at 8 heights
    /// spaced by its feature size times its vertical stretch from 0 down,
    /// or none if the settings hold no room carver of that key, enabled or
    /// not. See `bvw_terrain_core`'s `caves::room_spread`.
    pub fn room_spread(&self, key: Uuid) -> Option<Task<Answer<Spread>>> {
        let (settings, count) = self.snapshot();
        let carver = settings
            .cave_carvers
            .iter()
            .find(|carver| carver.key == key)
            .filter(|carver| matches!(carver.shape, CaveShape::Rooms { .. }))?;
        let carver = Carver::new(carver, settings.seed);
        let rectangle = &settings.rectangle;
        let from = [rectangle.from.x, rectangle.from.z];
        let to = [rectangle.to.x, rectangle.to.z];
        Some(pool().spawn(async move {
            Answer {
                count,
                value: room_spread(&carver, from, to),
            }
        }))
    }

    /// Returns the warp fold of the cave carver `key`: its warp strength
    /// times the largest bound on any partial derivative of any of its
    /// warp's three noises, per voxel, along any axis. Past 1, the warp can
    /// fold the caves over. It's 0 without a warp, and there's no answer if
    /// the settings hold no carver of that key.
    pub fn carver_warp_fold(&self, key: Uuid) -> Option<Answer<f64>> {
        let (settings, count) = self.snapshot();
        let carver = settings
            .cave_carvers
            .iter()
            .find(|carver| carver.key == key)?;
        Some(Answer {
            count,
            value: Carver::new(carver, settings.seed).warp_fold(),
        })
    }

    /// Returns the depths at which the cave carver `key` can carve, enabled
    /// or not: its compiled carver's reach over depth, whose most is the
    /// deepest it reaches, infinite at an end where its openness or width
    /// has no bound on depth there. The answer is none where the carver
    /// can't carve anywhere, and there's no answer if the settings hold no
    /// carver of that key. See `bvw_terrain_core`'s `caves::Carver::reach`.
    pub fn carver_depth_reach(&self, key: Uuid) -> Option<Answer<Option<Bound>>> {
        let (settings, count) = self.snapshot();
        let carver = settings
            .cave_carvers
            .iter()
            .find(|carver| carver.key == key)?;
        Some(Answer {
            count,
            value: Carver::new(carver, settings.seed)
                .reach()
                .map(|reach| reach.depth),
        })
    }

    /// Returns a task that gives the terrain precompute's estimated time
    /// on `threads` threads, before any run: the time a column of every
    /// enabled noise layer and of every noise field a column works out,
    /// added up, times the count of columns the run works out over every
    /// LOD level it keeps, which `bvw_terrain_core`'s
    /// `precompute::columns_per_level` gives, plus the time a column's base
    /// top takes, times the level-0 columns, which alone have one, all over
    /// the count of threads.
    ///
    /// The estimate uses the central level-0 tile to time any remaining
    /// pieces and the base top. It keeps the best of three runs for the
    /// base top until the soil layers or rules change. The estimate
    /// excludes the cost of encoding columns.
    ///
    /// Once a run has worked a stage out over every region, and the handle
    /// took its result as it landed ([`take_landed`](Self::take_landed)),
    /// that stage's time stands for it instead, whatever the threads: the
    /// estimate is then the sum of each stage's time the last time a run
    /// worked it out whole, and the estimate above for a stage none has,
    /// and the task answers at once.
    pub fn estimate(&self, threads: NonZeroUsize) -> Task<Answer<Duration>> {
        let whole = self.whole_times();
        let water = self.water_cost();
        if whole.iter().any(|(stage, _)| *stage == Stage::Columns) {
            let water = water.filter(|_| {
                !whole
                    .iter()
                    .any(|(stage, _)| *stage == Stage::RiversAndLakes)
            });
            let (settings, count) = self.snapshot();
            let time: Duration = whole.iter().map(|(_, time)| *time).sum();
            // A stream power no run has worked out whole yet.
            let missing = power::estimated_without(&settings, &whole);
            let time =
                time + Duration::try_from_secs_f64(missing).unwrap_or(Duration::MAX);
            return pool().spawn(async move {
                let time = add_water_time(time, water).await;
                Answer { count, value: time }
            });
        }
        let (settings, count, base_tops) = {
            let mut held = self.held();
            let current = match &held.base_tops {
                Some((timed, once)) if reads::same(timed, &held.settings) => {
                    Arc::clone(once)
                }
                _ => {
                    let once = Arc::new(Once::new());
                    held.base_tops = Some((held.settings.clone(), Arc::clone(&once)));
                    once
                }
            };
            (held.settings.clone(), held.count, current)
        };
        let recorder = Recorder::new(&self.costs, &settings);
        let mut per_column = self.costs.measured(&recorder);
        pool().spawn(async move {
            let surface = Surface::new(&settings);
            let pieces = surface.worked_out();
            if pieces
                .iter()
                .any(|piece| !per_column.contains_key(&piece.key()))
            {
                let first = centre(&settings)
                    .map(|along| along.div_euclid(CHUNK_SIZE) * CHUNK_SIZE);
                let mut tile = surface.empty_tile(0, first);
                let (times, cells) = work_out_timed(&surface, &mut tile);
                recorder.record(&times, cells);
                for (piece, time) in times {
                    let nanos = time.as_nanos() as f64 / f64::from(cells.max(1));
                    per_column.entry(piece.key()).or_insert(nanos);
                }
            }
            let nanos: f64 = pieces
                .iter()
                .filter_map(|piece| per_column.get(&piece.key()))
                .sum();
            let base_top = base_tops.get(|| time_base_tops(&settings, &surface)).await;
            let (all, level_zero) = estimated_columns(&settings);
            let total = nanos * all as f64 + base_top * level_zero as f64;
            // Stream power's solver works on one thread.
            let seconds = total / threads.get() as f64 / 1e9
                + power::estimated_without(&settings, &[]);
            let time = Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX);
            Answer {
                count,
                value: add_water_time(time, water).await,
            }
        })
    }

    /// Returns the settings the handle holds, with their count and their
    /// surface over the painted maps' cells and the stream power changes the
    /// handle holds.
    pub(super) fn snapshot_columns(&self) -> ColumnSnapshot {
        let held = self.held();
        let surface = held.water.surface(
            &held.settings,
            &held.painted.maps(&held.settings),
            &held.changes,
        );
        ColumnSnapshot {
            settings: held.settings.clone(),
            count: held.count,
            surface,
            water: held.water.preview(&held.settings),
            overlay: held.overlay(),
        }
    }

    /// Returns the settings the handle holds, with their count and the
    /// painted maps' cells they read.
    fn snapshot_with_maps(
        &self,
    ) -> (TerrainSettings, u64, bvw_terrain_core::cue_map::PaintedMaps) {
        let held = self.held();
        let maps = held.painted.maps(&held.settings);
        (held.settings.clone(), held.count, maps)
    }

    /// Returns the settings the handle holds, with their count.
    fn snapshot(&self) -> (TerrainSettings, u64) {
        let held = self.held();
        (held.settings.clone(), held.count)
    }

    pub(super) fn held(&self) -> std::sync::MutexGuard<'_, super::Held<I>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Reads the cell beneath each pixel's centre, yielding between rows.
async fn picture_cells<T>(
    from: [i64; 2],
    to: [i64; 2],
    size: [u32; 2],
    read: impl Fn([i64; 2]) -> T,
) -> Vec<T> {
    let mut cells = Vec::new();
    for y in 0..size[1] {
        cells.extend((0..size[0]).map(|x| {
            let column = Picture::column(from, to, size, [x, y]);
            read(column.map(|axis| axis.div_euclid(value_map::CELL)))
        }));
        yield_now().await;
    }
    cells
}

async fn add_water_time(
    time: Duration,
    water: Option<Task<Answer<super::WaterCost>>>,
) -> Duration {
    match water {
        Some(water) => time.saturating_add(water.await.value.time),
        None => time,
    }
}

/// A query's inputs, held together even if another stage lands while it runs.
pub(super) struct ColumnSnapshot {
    pub(super) settings: TerrainSettings,
    pub(super) count: u64,
    pub(super) surface: Surface,
    pub(super) water: Option<super::Preview>,
    pub(super) overlay: Option<Arc<Overlay>>,
}

impl ColumnSnapshot {
    fn sample(&self, sampled: Sampled, column: [i64; 2]) -> Option<f64> {
        if sampled.is_kept() {
            if let Some(overlay) = &self.overlay
                && let Some(source) = &overlay.stored.source
                && let Some(kept) =
                    source.column_at(0, column, |key| overlay.current(key))
            {
                #[cfg(test)]
                STORED_SAMPLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return sampled.of_kept(&kept);
            }
            if let Some(water) = &self.water {
                let kept = water.column_at(&self.surface, column, 0)?.kept;
                return sampled.of_kept(&kept);
            }
        }
        self.surface.sample(&sampled, column)
    }

    fn spread(&self, sampled: Sampled, samples: Vec<f64>) -> Spread {
        if let Some(bounds) = self
            .water
            .as_ref()
            .and_then(super::Preview::finished_bounds)
        {
            match sampled {
                Sampled::WaterDepth => {
                    let range = Bound {
                        least: 0.0,
                        most: bounds.water_depth.hull(Bound::exactly(1.0)).most,
                    };
                    return Spread::of(range, samples);
                }
                Sampled::Flow => {
                    let range = Bound {
                        least: 1.0,
                        most: bounds.flow.hull(Bound::exactly(2.0)).most,
                    };
                    return Spread::of_logarithmic(range, samples);
                }
                Sampled::HeightAboveWater => {
                    if let Some(range) = bounds.height_above_water {
                        return Spread::of(range, samples);
                    }
                }
                _ => {}
            }
        }
        self.surface
            .spread_of(&sampled, samples)
            .expect("the settings name it")
    }

    /// Reads each sample on the terrain's regular spread grid.
    async fn samples(&self, sampled: Sampled) -> Vec<f64> {
        let grid = self.surface.grid();
        let [across, down] = grid.cells();
        let mut samples = Vec::with_capacity(across as usize * down as usize);
        for j in 0..down {
            samples.extend(
                (0..across).filter_map(|i| self.sample(sampled, grid.sample([i, j]))),
            );
            yield_now().await;
        }
        samples
    }
}

/// How many samples spreads have read from stored columns in this process,
/// for the tests.
#[cfg(test)]
static STORED_SAMPLES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns how many samples spreads have read from stored columns in this
/// process.
#[cfg(test)]
pub(crate) fn stored_samples_read() -> usize {
    STORED_SAMPLES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Returns the async compute pool, made with Bevy's defaults if no app has
/// made it.
pub(super) fn pool() -> &'static AsyncComputeTaskPool {
    AsyncComputeTaskPool::get_or_init(TaskPool::default)
}

/// Returns how many columns the precompute of `settings` works out over
/// every LOD level it keeps, and how many of them at level 0.
pub(crate) fn estimated_columns(settings: &TerrainSettings) -> (u64, u64) {
    let per_level = columns_per_level(settings);
    (per_level.iter().sum(), per_level[0])
}

/// Returns the time a column's base top takes, in nanoseconds: the best of
/// 3 timings of every cell's soil layers, rules and base top over the
/// level-0 tile of the chunk column at the rectangle's centre, worked out
/// first.
fn time_base_tops(settings: &TerrainSettings, surface: &Surface) -> f64 {
    use std::hint::black_box;

    let first = centre(settings).map(|along| along.div_euclid(CHUNK_SIZE) * CHUNK_SIZE);
    let mut tile = surface.empty_tile(0, first);
    surface.work_out_tile(&mut tile);
    let materials = Materials::new(settings);
    let cells = TILE_EDGE * TILE_EDGE;
    (0..3)
        .map(|_| {
            let started = Instant::now();
            let worked = materials.tile(black_box(&tile));
            for j in 0..TILE_EDGE {
                for i in 0..TILE_EDGE {
                    black_box(materials.base_top(worked.column([i, j])));
                }
            }
            started.elapsed().as_nanos() as f64 / f64::from(cells)
        })
        .fold(
            f64::INFINITY,
            |best, nanos| if nanos < best { nanos } else { best },
        )
}

/// Returns the terrain rectangle's centre column, within what an `i32`
/// holds.
fn centre(settings: &TerrainSettings) -> [i32; 2] {
    let rectangle = &settings.rectangle;
    let centre = |from: i64, to: i64| {
        let centre = i128::from(from) + (i128::from(to) - i128::from(from)).div_euclid(2);
        centre.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
    };
    [
        centre(rectangle.from.x, rectangle.to.x),
        centre(rectangle.from.z, rectangle.to.z),
    ]
}

/// A column source for timing the generator: every tile worked out with
/// `bvw_terrain_core`'s evaluation, untimed, and no hint bounds, which
/// timing never asks for.
struct TimingSource {
    surface: Surface,
}

impl ColumnSource for TimingSource {
    fn fill(
        &self,
        tile: &mut ColumnTile,
        _: crate::source::HeldColumns,
    ) -> Result<(), crate::source::TileFailed> {
        self.surface.work_out_tile(tile);
        Ok(())
    }

    fn hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> HintBounds {
        HintBounds::NOTHING
    }

    fn fill_hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> bool {
        false
    }

    fn hinted_columns(&self) -> Vec<Vec<[i32; 2]>> {
        Vec::new()
    }

    #[cfg(test)]
    fn filled_hint_slots(&self) -> usize {
        0
    }
}

/// Returns the key of the level-0 chunk that holds the kept surface at the
/// rectangle's centre column of `surface`'s settings.
fn centre_chunk(settings: &TerrainSettings, surface: &Surface) -> ChunkKey {
    let centre = centre(settings);
    let height = match surface.column(centre) {
        Some(column) => column.kept.surface(),
        None => surface.fill_column().surface(),
    };
    let y = (height.floor() as i32).div_euclid(CHUNK_SIZE);
    let [x, z] = centre.map(|along| along.div_euclid(CHUNK_SIZE));
    ChunkKey::new(IVec3::new(x, y, z), 0)
}

/// Times each enabled soil layer and material rule of `settings`, over the
/// level-0 chunk that holds the kept surface at the rectangle's centre
/// column, whose tile is worked out first: see
/// [`LiveColumns::material_costs`].
fn time_materials(settings: &TerrainSettings) -> MaterialCosts {
    use std::hint::black_box;

    #[cfg(test)]
    MATERIAL_TIMINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let surface = Surface::new(settings);
    let key = centre_chunk(settings, &surface);
    let bottom = key.min_voxel().y;
    let first = [key.min_voxel().x, key.min_voxel().z];
    let mut tile = surface.empty_tile(0, first);
    surface.work_out_tile(&mut tile);
    let fill = KeptColumn::fill(settings);
    let within = |column: [i64; 2]| surface.contains(column);
    let caves = Caves::new(settings);
    let min = key.min_voxel();
    let min = [min.x, min.y, min.z];
    let cave_inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
    let carved = (!caves.carve_nothing()).then(|| caves.chunk(&cave_inputs, 0, min));
    // The settings as held, then with each enabled item disabled in turn.
    let mut keys = Vec::new();
    let mut variants = vec![Materials::new(settings)];
    for at in 0..settings.soil_layers.len() {
        if settings.soil_layers[at].enabled {
            let mut without = settings.clone();
            without.soil_layers[at].enabled = false;
            keys.push(settings.soil_layers[at].key);
            variants.push(Materials::new(&without));
        }
    }
    for at in 0..settings.material_rules.len() {
        if settings.material_rules[at].enabled {
            let mut without = settings.clone();
            without.material_rules[at].enabled = false;
            keys.push(settings.material_rules[at].key);
            variants.push(Materials::new(&without));
        }
    }
    let run = |materials: &Materials| {
        let start = Instant::now();
        let worked = materials.tile(&tile);
        let fill = fill_materials(materials, &fill);
        let mut ys = Vec::with_capacity(32);
        let mut choices = [0; 32];
        let mut near = [NearCaves::NONE; 32];
        for j in 1..33 {
            for i in 1..33 {
                let at = tile.cell_column([i, j]);
                let view = match within(at) {
                    true => worked.column([i, j]),
                    false => fill.view(),
                };
                ys.clear();
                for k in 0..CHUNK_SIZE {
                    match topmost(view.surface(), 0, bottom + k) {
                        Some(y) => ys.push(y),
                        None => break,
                    }
                }
                let at = at.map(|along| along as i32);
                let solid = ys.len();
                let near = match (materials.scan_limits(view), &carved) {
                    ([0, 0], _) | (_, None) => None,
                    (_, Some(carved)) => {
                        let sample = [i as usize - 1, j as usize - 1];
                        materials.column_near_caves(
                            view,
                            &ys,
                            &mut |y| {
                                caves.carves_in_column(
                                    carved,
                                    &cave_inputs,
                                    0,
                                    min,
                                    sample,
                                    y,
                                )
                            },
                            &mut near[..solid],
                        );
                        Some(&near[..solid])
                    }
                };
                materials.column_choices(view, at, &ys, near, &mut choices[..solid]);
                black_box(&choices);
            }
        }
        start.elapsed()
    };
    // Rounds of every variant in turn, so a slow spell weighs on each.
    let mut times = vec![Vec::with_capacity(MATERIAL_RUNS); variants.len()];
    for _ in 0..MATERIAL_RUNS {
        for (materials, times) in variants.iter().zip(&mut times) {
            times.push(run(materials));
        }
    }
    let medians: Vec<Duration> = times
        .into_iter()
        .map(|mut times| {
            times.sort_unstable();
            times[MATERIAL_RUNS / 2]
        })
        .collect();
    keys.into_iter()
        .zip(&medians[1..])
        .map(|(key, without)| (key, medians[0].saturating_sub(*without)))
        .collect()
}

/// Times each enabled cave carver of `settings` over the level-0 chunks of
/// the chunk column at the rectangle's centre, from the one the surface
/// crosses down through the deepest any enabled carver reaches, at most 8:
/// see [`LiveColumns::carver_costs`].
fn time_carvers(settings: &TerrainSettings) -> CarverCosts {
    use std::hint::black_box;

    #[cfg(test)]
    CARVER_TIMINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let surface = Surface::new(settings);
    let key = centre_chunk(settings, &surface);
    let top = key.min_voxel().y;
    let first = [key.min_voxel().x, key.min_voxel().z];
    let caves = Caves::new(settings);
    let centre = centre(settings);
    let lowest = match surface.column(centre) {
        Some(column) => column.kept.surface(),
        None => surface.fill_column().surface(),
    };
    // From the chunk the surface crosses down to the one that holds the
    // surface less the deepest reach.
    let deepest = lowest - caves.reach().deepest;
    let count = match deepest.is_nan() || deepest < f64::from(top) {
        false => 1,
        true => {
            let below = (f64::from(top) - deepest) / f64::from(CHUNK_SIZE);
            match below < f64::from(CARVER_CHUNKS) {
                true => (below.ceil() as i32 + 1).min(CARVER_CHUNKS),
                false => CARVER_CHUNKS,
            }
        }
    };
    let mut tile = surface.empty_tile(0, first);
    surface.work_out_tile(&mut tile);
    // The carvers as held, then with each enabled one disabled in turn.
    let mut keys = Vec::new();
    let mut variants = vec![caves];
    for at in 0..settings.cave_carvers.len() {
        if settings.cave_carvers[at].enabled {
            let mut without = settings.clone();
            without.cave_carvers[at].enabled = false;
            keys.push(settings.cave_carvers[at].key);
            variants.push(Caves::new(&without));
        }
    }
    let run = |caves: &Caves| {
        let start = Instant::now();
        for chunk in 0..count {
            let inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
            let min = [first[0], top - chunk * CHUNK_SIZE, first[1]];
            black_box(caves.chunk(&inputs, 0, min));
        }
        start.elapsed()
    };
    // Rounds of every variant in turn, so a slow spell weighs on each.
    let mut times = vec![Vec::with_capacity(MATERIAL_RUNS); variants.len()];
    for _ in 0..MATERIAL_RUNS {
        for (caves, times) in variants.iter().zip(&mut times) {
            times.push(run(caves));
        }
    }
    let medians: Vec<Duration> = times
        .into_iter()
        .map(|mut times| {
            times.sort_unstable();
            times[MATERIAL_RUNS / 2]
        })
        .collect();
    let chunks = count as u32;
    keys.into_iter()
        .zip(&medians[1..])
        .map(|(key, without)| (key, medians[0].saturating_sub(*without) / chunks))
        .collect()
}

/// Times the generator under `settings`, with `indexes` the game's indexes
/// of the materials they name, over the level-0 chunk that holds the kept
/// surface at the rectangle's centre column, whose tile is worked out
/// first: the best of 5 rounds of building its lookup and calling it at the
/// padded chunk's samples.
fn time_game<I: Copy + Send + Sync + 'static>(
    settings: &TerrainSettings,
    indexes: &crate::materials::MaterialIndexes<I>,
) -> Duration {
    use std::hint::black_box;

    #[cfg(test)]
    GAME_TIMINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let surface = Surface::new(settings);
    let key = centre_chunk(settings, &surface);
    let (terrain, _) =
        Terrain::with_state(State::new(settings, indexes, TimingSource { surface }));
    let first = key.position * CHUNK_SIZE - IVec3::ONE;
    // The tile, before any timing.
    if let ChunkAnswer::Voxels(mut lookup) = terrain.chunk(key) {
        black_box(lookup(first + IVec3::ONE));
    }
    let mut best = Duration::MAX;
    for _ in 0..reference_chunk::ROUNDS {
        let start = Instant::now();
        if let ChunkAnswer::Voxels(mut lookup) = terrain.chunk(key) {
            for z in 0..CHUNK_SIZE + 2 {
                for y in 0..CHUNK_SIZE + 2 {
                    for x in 0..CHUNK_SIZE + 2 {
                        black_box(lookup(first + IVec3::new(x, y, z)));
                    }
                }
            }
        }
        best = best.min(start.elapsed());
    }
    best
}
