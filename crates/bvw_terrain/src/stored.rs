//! Stored columns
//!
//! This module assembles tiles from precomputed regions inside the terrain
//! rectangle. An unlisted region uses the fill. A missing or failed region
//! makes the generator answer `NotYet`. A failed region therefore leaves a
//! hole.
//!
//! For a level `L` coarser than `top_level`, the tile samples every `2^(L −
//! top_level)` cells from the coarsest stored level. Otherwise it reads its
//! own level. The source holds all required regions until the lookup fills
//! the tile.
//!
//! Tiles keep the same fixed-point inputs as live columns. Readers convert
//! those integers to `f64` exactly. Flat tables of hint bounds at each level
//! let a query read one slot after checking the coordinates.

#![cfg_attr(
    not(feature = "precompute"),
    allow(
        dead_code,
        reason = "only a precomputed terrain supplies regions so far"
    )
)]

#[cfg(feature = "precompute")]
mod precomputed;

use std::sync::Arc;

use bevy::math::{IVec2, UVec2};
use bevy_voxel_world::prelude::{ChunkKey, StreamingReach};
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::column::{Clamped, ColumnTile, KeptColumn, TILE_EDGE};
use bvw_terrain_core::settings::WaterKind;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::CueReading;
use bvw_world_file::precomputed_terrain::column_planes::{
    BuiltInPlane, ColumnPlanes, PlaneName,
};
use bvw_world_file::precomputed_terrain::hint_bounds::{
    BoundsPlane, HintBounds as StoredBounds,
};
use uuid::Uuid;

#[cfg(feature = "precompute")]
pub(crate) use precomputed::PrecomputedSupply;
#[cfg(feature = "precompute")]
pub use precomputed::REGION_CACHE_SIZE;
#[cfg(all(test, feature = "precompute"))]
pub(crate) use precomputed::decoded_here;

use crate::hints::{HintBounds, HintTables, TablesTooLarge, chunk_column_size};
use crate::source::{ColumnSource, HeldColumns, TileFailed};

/// Where stored columns get their regions of columns: private to the
/// crate. A `PrecomputedTerrain` is one supplier, behind `precompute`.
pub(crate) trait RegionSupply: Send + Sync + 'static {
    /// Returns the width of a level-0 region of columns, in voxels.
    fn region_edge(&self) -> u32;

    /// Returns the highest LOD level whose regions it holds: a coarser key
    /// reads this level.
    fn top_level(&self) -> u8;

    /// Returns the keys of the noise fields its regions keep, in the order
    /// their planes hold them.
    fn fields(&self) -> &[String];

    /// Returns the cue readings its regions keep, in the order their planes
    /// hold them, after the noise fields'.
    fn cue_readings(&self) -> &[CueReading];

    /// Returns the keys of the value maps its regions keep, in the order
    /// their planes hold them, after the cue readings'.
    fn value_maps(&self) -> &[String];

    /// Answers for the region of columns `key`. The generator asks on the
    /// main thread, so it costs a lookup, not a decoding.
    fn region(&self, key: ColumnsKey) -> Supplied;

    /// Takes the chunk keys the terrain's generator is asked about, most
    /// wanted first: a supply that fetches regions of columns keeps those
    /// they read resident. One that holds every region keeps the default,
    /// which ignores them.
    fn want(&self, wanted: &[ChunkKey]) {
        let _ = wanted;
    }

    /// Takes the streaming reach of the generator's world, as
    /// [`want`](Self::want) takes its keys.
    fn reach(&self, reach: &StreamingReach) {
        let _ = reach;
    }
}

/// What a region supply answers for a region of columns.
#[derive(Clone)]
pub(crate) enum Supplied {
    /// It holds the region, decoded or to decode in the lookup that first
    /// reads it.
    Resident(Region),
    /// The region is listed, and isn't in yet.
    NotYet,
    /// The region failed for good, and leaves a hole.
    Failed,
    /// The region isn't listed, so it reads as the fill.
    NotListed,
}

/// A region of columns a supply holds.
#[derive(Clone)]
pub(crate) struct Region(Arc<dyn RegionColumns>);

impl Region {
    /// Returns the region that `columns` gives.
    pub fn new(columns: Arc<dyn RegionColumns>) -> Self {
        Self(columns)
    }

    /// Returns its columns, decoded now if they aren't yet, or none where
    /// they fail for good.
    pub fn columns(&self) -> Option<Arc<DecodedRegion>> {
        self.0.columns()
    }
}

/// How a supply gives a region's columns, on the lookup's thread.
pub(crate) trait RegionColumns: Send + Sync {
    /// Returns the region's columns, or none where they fail for good: a
    /// region whose columns failed, its supply answers failed from then on.
    fn columns(&self) -> Option<Arc<DecodedRegion>>;
}

/// A region of columns as a tile reads it: each cell's built-in kept
/// values, and its noise fields in the order of its supply's
/// [`fields`](RegionSupply::fields), then its value maps in the order of
/// its [`cue_readings`](RegionSupply::cue_readings), then its
/// [`value_maps`](RegionSupply::value_maps), each an integer of its
/// fixed-point steps, as the planes hold them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodedRegion {
    /// The cells on each side.
    edge: u32,
    /// Each cell's built-in values, x fastest.
    columns: Vec<KeptColumn>,
    /// How many noise fields and value maps each cell keeps.
    field_count: usize,
    /// Each cell's noise fields and value maps, cell by cell.
    fields: Vec<i32>,
}

impl DecodedRegion {
    /// Returns the region that `planes` hold, with the noise fields keyed
    /// `fields`, the cue readings `cue_readings` and the value maps keyed
    /// `value_maps`, in that order, or
    /// none where a plane a tile reads is missing or holds a value it
    /// can't: a water kind past 3, or one end of the cave shield's range
    /// without the other.
    pub fn of_planes(
        planes: &ColumnPlanes,
        fields: &[String],
        cue_readings: &[CueReading],
        value_maps: &[String],
    ) -> Option<Self> {
        let edge = planes.region_edge();
        let cells = edge as usize * edge as usize;
        let plane = |name: PlaneName| planes.plane(&name).map(|plane| plane.values());
        let built_in = |name: BuiltInPlane| plane(PlaneName::BuiltIn(name));
        let surface = built_in(BuiltInPlane::Surface)?;
        let slope = built_in(BuiltInPlane::Slope)?;
        let distance = built_in(BuiltInPlane::DistanceToWater)?;
        let kind = built_in(BuiltInPlane::WaterKind)?;
        let level = built_in(BuiltInPlane::WaterLevel)?;
        let flow = built_in(BuiltInPlane::Flow)?;
        let shield_from = built_in(BuiltInPlane::CaveShieldFrom)?;
        let shield_to = built_in(BuiltInPlane::CaveShieldTo)?;
        let offset_x = built_in(BuiltInPlane::RiverOffsetX)?;
        let offset_z = built_in(BuiltInPlane::RiverOffsetZ)?;
        let mut columns = Vec::with_capacity(cells);
        for at in 0..cells {
            let nearest_water = match kind[at]? {
                0 => None,
                1 => Some(WaterKind::Sea),
                2 => Some(WaterKind::Lake),
                3 => Some(WaterKind::River),
                _ => return None,
            };
            let cave_shield = match (shield_from[at], shield_to[at]) {
                (Some(from), Some(to)) => Some([from, to]),
                (None, None) => None,
                _ => return None,
            };
            columns.push(KeptColumn {
                surface: surface[at]?,
                slope: slope[at]?,
                distance_to_water: distance[at]?,
                nearest_water,
                water_level: level[at],
                flow: flow[at]?,
                cave_shield,
                river_offset: [offset_x[at]?, offset_z[at]?],
            });
        }
        let field_planes = fields
            .iter()
            .map(|key| PlaneName::Field(key.clone()))
            .chain(
                cue_readings
                    .iter()
                    .map(|reading| PlaneName::CueReading(reading.clone())),
            )
            .chain(
                value_maps
                    .iter()
                    .map(|key| PlaneName::ValueMap(key.clone())),
            )
            .map(plane)
            .collect::<Option<Vec<_>>>()?;
        let mut values = Vec::with_capacity(cells * field_planes.len());
        for at in 0..cells {
            for field in &field_planes {
                values.push(field[at]?);
            }
        }
        Some(Self {
            edge,
            columns,
            field_count: field_planes.len(),
            fields: values,
        })
    }

    /// Returns the built-in values of cell `at`, x fastest.
    fn column(&self, at: usize) -> &KeptColumn {
        &self.columns[at]
    }

    /// Returns the noise fields and value maps of cell `at`.
    fn fields(&self, at: usize) -> &[i32] {
        &self.fields[at * self.field_count..(at + 1) * self.field_count]
    }
}

/// The stored columns' adapter.
pub(crate) struct StoredSource {
    supply: Box<dyn RegionSupply>,
    /// The terrain rectangle's `from`, inclusive, and `to`, exclusive.
    rectangle: [[i64; 2]; 2],
    /// For each noise field a tile keeps, in its order, where the supply's
    /// regions keep it.
    field_at: Vec<usize>,
    hints: HintTables,
}

/// Why stored columns can't be made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StoredProblem {
    /// The hint tables over the rectangle couldn't be allocated.
    Tables(TablesTooLarge),
    /// The supply's regions don't keep a noise field or a value map the
    /// settings' soil layers, material rules or cave carvers follow.
    MissingField(Uuid),
    /// They don't keep a reading of a map cue that the settings' soil
    /// layers, material rules or cave carvers follow.
    MissingCue(Uuid, bvw_terrain_core::Reading),
}

impl StoredSource {
    /// Returns stored columns of `settings` from `supply`, with hint bounds
    /// from `bounds`, filled into their tables now. Where `bounds` is none,
    /// as when the stored bounds don't decode, every chunk column's bounds
    /// hint nothing, so every key within the rectangle is `Unknown`.
    pub fn new(
        settings: &TerrainSettings,
        supply: Box<dyn RegionSupply>,
        bounds: Option<&StoredBounds>,
    ) -> Result<Self, StoredProblem> {
        let [from, to] = rectangle_of(settings);
        let hints = HintTables::new(from, to).map_err(StoredProblem::Tables)?;
        Self::with_tables(settings, supply, hints, bounds)
    }

    /// Returns stored columns as [`new`](Self::new) does, with `hints`,
    /// empty tables over the settings' rectangle, made already.
    pub fn with_tables(
        settings: &TerrainSettings,
        supply: Box<dyn RegionSupply>,
        hints: HintTables,
        bounds: Option<&StoredBounds>,
    ) -> Result<Self, StoredProblem> {
        let [from, to] = rectangle_of(settings);
        let held = supply.fields().len();
        let fields = bvw_terrain_core::column::kept_fields(settings)
            .into_iter()
            .map(|key| {
                (
                    key,
                    supply
                        .fields()
                        .iter()
                        .position(|kept| *kept == key.to_string()),
                )
            });
        let cues = bvw_terrain_core::column::kept_cue_readings(settings)
            .into_iter()
            .map(|(cue, reading)| {
                let at = supply.cue_readings().iter().position(|kept| {
                    kept.cue == cue.to_string() && kept.reading == reading.name()
                });
                (
                    StoredProblem::MissingCue(cue, reading),
                    at.map(|at| held + at),
                )
            });
        let held = held + supply.cue_readings().len();
        let maps = bvw_terrain_core::column::kept_value_maps(settings)
            .into_iter()
            .map(|key| {
                let at = supply
                    .value_maps()
                    .iter()
                    .position(|kept| *kept == key.to_string());
                (StoredProblem::MissingField(key), at.map(|at| held + at))
            });
        let fields = fields.map(|(key, at)| (StoredProblem::MissingField(key), at));
        let field_at = fields
            .chain(cues)
            .chain(maps)
            .map(|(problem, at)| at.ok_or(problem))
            .collect::<Result<_, _>>()?;
        if let Some(bounds) = bounds {
            fill_tables(&hints, bounds);
        }
        Ok(Self {
            supply,
            rectangle: [from, to],
            field_at,
            hints,
        })
    }

    /// Returns whether `column` lies within the rectangle.
    fn contains(&self, column: [i64; 2]) -> bool {
        let [from, to] = self.rectangle;
        (0..2).all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
    }

    /// Returns the level a key at `level` reads.
    fn read_level(&self, level: u8) -> u8 {
        level.min(self.supply.top_level())
    }

    /// Returns the key of the region of columns at `read` holding the
    /// column `column`, and the cell of it that does, or none where the
    /// region lies beyond what a key holds.
    fn region_of(&self, read: u8, column: [i64; 2]) -> Option<(ColumnsKey, usize)> {
        let edge = i64::from(self.supply.region_edge());
        let span = edge << read;
        let index = column.map(|along| along.div_euclid(span));
        let position = index.map(|index| i32::try_from(index << read).ok());
        let cell = [0, 1].map(|axis| (column[axis] - index[axis] * span) >> read);
        let key = ColumnsKey {
            position: IVec2::new(position[0]?, position[1]?),
            level: read,
        };
        Some((key, (cell[1] * edge + cell[0]) as usize))
    }
}

impl StoredSource {
    /// Returns the keys of the regions of columns that the tile of the
    /// chunk column whose first column is `first_column`, at `level`, reads:
    /// those its cells within the rectangle lie in, at the level it reads.
    pub fn regions_read(&self, level: u8, first_column: [i32; 2]) -> Vec<ColumnsKey> {
        let read = self.read_level(level);
        let spacing = 1i64 << level;
        let span = i64::from(self.supply.region_edge()) << read;
        // The tile samples each axis in ascending order, so its distinct
        // region coordinates appear in order even when it skips regions.
        let [from, to] = self.rectangle;
        let mut along: [Vec<i32>; 2] = Default::default();
        for axis in 0..2 {
            let first = i64::from(first_column[axis]) - spacing;
            for cell in 0..i64::from(TILE_EDGE) {
                let column = first + cell * spacing;
                if (from[axis]..to[axis]).contains(&column)
                    && let Ok(position) = i32::try_from(column.div_euclid(span) << read)
                    && along[axis].last() != Some(&position)
                {
                    along[axis].push(position);
                }
            }
        }
        let [xs, zs] = along;
        let mut keys = Vec::with_capacity(xs.len() * zs.len());
        for z in zs {
            for &x in &xs {
                keys.push(ColumnsKey {
                    position: IVec2::new(x, z),
                    level: read,
                });
            }
        }
        keys
    }

    /// Returns the kept values of `column` at `level`, from the
    /// region of columns that holds it, or none where the column lies
    /// beyond the rectangle, `current` says that region isn't current, or
    /// the supply doesn't hold it decoded. It decodes the region on the
    /// calling thread if it isn't yet.
    #[cfg(feature = "precompute")]
    pub fn column_at(
        &self,
        level: u8,
        column: [i64; 2],
        current: impl Fn(ColumnsKey) -> bool,
    ) -> Option<KeptColumn> {
        if !self.contains(column) {
            return None;
        }
        let (key, at) = self.region_of(self.read_level(level), column)?;
        if !current(key) {
            return None;
        }
        match self.supply.region(key) {
            Supplied::Resident(region) => {
                region.columns().map(|region| *region.column(at))
            }
            Supplied::NotYet | Supplied::Failed | Supplied::NotListed => None,
        }
    }
}

impl ColumnSource for StoredSource {
    fn tile(&self, level: u8, first_column: [i32; 2]) -> Option<HeldColumns> {
        let keys = self.regions_read(level, first_column);
        let mut held = HeldColumns::default();
        for key in keys {
            match self.supply.region(key) {
                Supplied::Resident(region) => held.regions.push((key, region)),
                Supplied::NotListed => {}
                Supplied::NotYet | Supplied::Failed => return None,
            }
        }
        Some(held)
    }

    fn fill(&self, tile: &mut ColumnTile, held: HeldColumns) -> Result<(), TileFailed> {
        let regions = held
            .regions
            .iter()
            .map(|(key, region)| region.columns().map(|columns| (*key, columns)))
            .collect::<Option<Vec<_>>>()
            .ok_or(TileFailed)?;
        let read = self.read_level(tile.level());
        let mut fields = vec![0; self.field_at.len()];
        for j in 0..TILE_EDGE {
            for i in 0..TILE_EDGE {
                let column = tile.cell_column([i, j]);
                if !self.contains(column) {
                    continue;
                }
                let Some((key, at)) = self.region_of(read, column) else {
                    continue;
                };
                // A region its supply doesn't list reads as the fill.
                let Some((_, region)) = regions.iter().find(|(held, _)| *held == key)
                else {
                    continue;
                };
                let kept = region.fields(at);
                for (value, from) in fields.iter_mut().zip(&self.field_at) {
                    *value = kept[*from];
                }
                tile.set([i, j], *region.column(at), &fields, Clamped::default());
            }
        }
        Ok(())
    }

    fn hint_bounds(&self, level: u8, first_column: [i32; 2]) -> HintBounds {
        // A slot stored hint bounds didn't fill hints nothing.
        self.hints
            .get_or_fill(level, first_column, || HintBounds::UNBOUNDED)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        self.supply.want(wanted);
    }

    fn reach(&self, reach: &StreamingReach) {
        self.supply.reach(reach);
    }

    #[cfg(feature = "precompute")]
    fn fill_hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> bool {
        false
    }

    #[cfg(feature = "precompute")]
    fn hinted_columns(&self) -> Vec<Vec<[i32; 2]>> {
        self.hints.filled_columns()
    }

    #[cfg(test)]
    fn filled_hint_slots(&self) -> usize {
        self.hints.filled()
    }
}

/// Returns the terrain rectangle of `settings`: its `from`, inclusive, and
/// its `to`, exclusive, along x and z.
pub(crate) fn rectangle_of(settings: &TerrainSettings) -> [[i64; 2]; 2] {
    let rectangle = &settings.rectangle;
    [
        [rectangle.from.x, rectangle.from.z],
        [rectangle.to.x, rectangle.to.z],
    ]
}

/// Fills `tables` with every chunk column's hint bounds that `bounds`
/// hold: a stored lowest surface or base top of `i32::MIN` is none, below
/// every height, as a `none` fill's missing ground and a base top of −∞
/// are stored.
fn fill_tables(tables: &HintTables, bounds: &StoredBounds) {
    let below_every_height =
        |value: Option<i32>| value.filter(|value| *value != i32::MIN);
    for (level, stored) in bounds.levels().iter().enumerate() {
        let Ok(level) = u8::try_from(level) else {
            break;
        };
        let size = chunk_column_size(level);
        let counts = stored.counts();
        let plane = |name| stored.plane(name);
        let [highest, lowest, highest_water, lowest_water, base_top] = [
            BoundsPlane::HighestSurface,
            BoundsPlane::LowestSurface,
            BoundsPlane::HighestWaterTop,
            BoundsPlane::LowestWaterTop,
            BoundsPlane::BaseTop,
        ]
        .map(plane);
        let value = |plane: Option<&bvw_world_file::precomputed_terrain::Plane>,
                     place: UVec2| {
            plane.and_then(|plane| plane.value(place))
        };
        for j in 0..counts.y {
            for i in 0..counts.x {
                let place = UVec2::new(i, j);
                let first = [
                    i64::from(stored.first().x) + i64::from(i),
                    i64::from(stored.first().y) + i64::from(j),
                ]
                .map(|index| i32::try_from(index * size).ok());
                let [Some(x), Some(z)] = first else {
                    continue;
                };
                // A chunk column whose highest surface isn't stored hints
                // nothing.
                let Some(highest) = value(highest, place) else {
                    continue;
                };
                let bounds = HintBounds {
                    highest_surface: Some(highest),
                    lowest_surface: below_every_height(value(lowest, place)),
                    highest_water_top: value(highest_water, place),
                    lowest_water_top: below_every_height(value(lowest_water, place)),
                    base_top: below_every_height(value(base_top, place)),
                };
                tables.fill(level, [x, z], || bounds);
            }
        }
    }
}
