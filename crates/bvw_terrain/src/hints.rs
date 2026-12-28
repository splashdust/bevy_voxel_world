//! Terrain fill hints
//!
//! This module stores bounds for terrain columns and uses them to decide
//! when a chunk has a uniform fill. See the crate documentation on fill hints.

#![cfg_attr(
    not(feature = "precompute"),
    allow(
        dead_code,
        reason = "only terrains built in code size their hint tables"
    )
)]

use std::sync::OnceLock;

use bevy_voxel_world::prelude::{ChunkKey, MAX_LOD_LEVEL};
use bvw_terrain_core::caves::CaveReach;
use bvw_terrain_core::column::KeptColumn;
use bvw_terrain_core::settings::{Fill, TerrainSettings};

/// A chunk column's hint bounds at an LOD level: five heights over its whole
/// footprint at level 0, in whole voxels.
///
/// Each may lie beyond its exact value, never short of it: the highest ones
/// at or above theirs, the lowest ones and the base top at or below. `None`
/// is nothing at all, lower than every height: a highest surface of `None`
/// means no column of the footprint has ground, and a lowest surface or a
/// base top of `None` that some column has none.
///
/// They're internal to the hint rule: neither an author nor a game's code
/// works with them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HintBounds {
    /// The highest terrain surface over the footprint, rounded up.
    pub highest_surface: Option<i32>,
    /// The lowest terrain surface over the footprint, rounded down.
    pub lowest_surface: Option<i32>,
    /// The highest water top over the footprint: empty where every column
    /// is dry, which every column is until the terrain has water.
    pub highest_water_top: Option<i32>,
    /// The lowest water top over the footprint: empty where any column is
    /// dry.
    pub lowest_water_top: Option<i32>,
    /// The base top: below it, only the base material, which the soil
    /// layers and material rules set.
    pub base_top: Option<i32>,
}

impl HintBounds {
    /// Nothing at all: no ground and no water anywhere in the footprint.
    pub const NOTHING: Self = Self {
        highest_surface: None,
        lowest_surface: None,
        highest_water_top: None,
        lowest_water_top: None,
        base_top: None,
    };

    /// Bounds that hint nothing, so a key there is `Unknown`, never wrong:
    /// a chunk column's whose bounds aren't known.
    pub const UNBOUNDED: Self = Self {
        highest_surface: Some(i32::MAX),
        lowest_surface: None,
        highest_water_top: Some(i32::MAX),
        lowest_water_top: None,
        base_top: None,
    };

    /// Returns the bounds of a dry footprint whose kept surfaces lie from
    /// `least` to `most`, and whose base top is `base_top`, rounded outward
    /// to whole voxels. A NaN end, which bounds nothing, is taken as far out
    /// as a kept surface goes, and a NaN or −∞ base top as none.
    pub fn of_surfaces(least: f64, most: f64, base_top: f64) -> Self {
        let lowest = (!least.is_nan()).then(|| least.floor() as i32);
        let highest = match most.is_nan() {
            true => HIGHEST_KEPT,
            false => most.ceil() as i32,
        };
        let base_top = match base_top.is_nan() || base_top == f64::NEG_INFINITY {
            true => None,
            false => Some(base_top.floor() as i32),
        };
        Self {
            highest_surface: Some(highest),
            lowest_surface: lowest,
            highest_water_top: None,
            lowest_water_top: None,
            base_top,
        }
    }

    /// Returns the fill column's bounds under `settings`: with `floor`, its
    /// kept surface for both surfaces, and `base_top`, its base top, worked
    /// out once when the settings land; with `none`, nothing at all.
    pub fn fill(settings: &TerrainSettings, base_top: f64) -> Self {
        match settings.fill {
            Fill::Floor => {
                let column = KeptColumn::fill(settings);
                let surface = column.surface();
                let mut bounds = Self::of_surfaces(surface, surface, base_top);
                // Under the sea, its level is both water tops.
                if let Some(sea) = column.own_water_level() {
                    let sea = f64::from(sea) * bvw_terrain_core::column::fixed::HEIGHT;
                    bounds.highest_water_top = Some(sea.ceil() as i32);
                    bounds.lowest_water_top = Some(sea.floor() as i32);
                }
                bounds
            }
            Fill::None => Self::NOTHING,
        }
    }

    /// Returns the bounds over both footprints: each highest the higher,
    /// each lowest and the base top the lower.
    pub fn hull(self, other: Self) -> Self {
        let highest = |a: Option<i32>, b: Option<i32>| a.max(b);
        let lowest = |a: Option<i32>, b: Option<i32>| a.zip(b).map(|(a, b)| a.min(b));
        Self {
            highest_surface: highest(self.highest_surface, other.highest_surface),
            lowest_surface: lowest(self.lowest_surface, other.lowest_surface),
            highest_water_top: highest(self.highest_water_top, other.highest_water_top),
            lowest_water_top: lowest(self.lowest_water_top, other.lowest_water_top),
            base_top: lowest(self.base_top, other.base_top),
        }
    }
}

/// The highest a kept surface goes, rounded up: an `i32` of 1/256 voxels.
const HIGHEST_KEPT: i32 = 8_388_608;

/// What the hint rule hints a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hinted {
    /// `Uniform(Unset)`: the terrain has nothing there.
    Air,
    /// The base material throughout.
    Base,
    /// The water material throughout.
    Water,
    /// `Unknown`.
    Unknown,
}

/// Returns what the hint rule hints a chunk whose level-0 extent runs from
/// `bottom`, inclusive, to `top`, exclusive, over a chunk column with
/// `bounds`, where the enabled cave carvers reach as `caves` says.
///
/// A voxel lies below the surface when its centre does, y + 0.5 < h. So a
/// chunk whose bottom is at or above every surface and water top is air.
///
/// Spawning rays skip chunks hinted as opaque. Even a solid chunk needs
/// a mesh if its top face can be exposed. Only hint the base material
/// when the voxel just above the chunk is below the surface too. Since
/// the lowest surface is rounded down, this requires `top < lowest_surface`.
///
/// The chunk must also end at or below the base top and be out of reach
/// of caves. It must lie below the lowest surface less the deepest any
/// enabled carver reaches, or outside every enabled carver's heights.
pub(crate) fn rule(
    bounds: &HintBounds,
    bottom: i64,
    top: i64,
    caves: &CaveReach,
) -> Hinted {
    let above = |height: Option<i32>| height.is_none_or(|h| bottom >= i64::from(h));
    if above(bounds.highest_surface) && above(bounds.highest_water_top) {
        Hinted::Air
    } else if above(bounds.highest_surface)
        && bounds
            .lowest_water_top
            .is_some_and(|water| top <= i64::from(water))
    {
        Hinted::Water
    } else if bounds.base_top.is_some_and(|base| top <= i64::from(base))
        && bounds
            .lowest_surface
            .is_some_and(|low| top < i64::from(low))
        && caves.spares(bounds.lowest_surface, bottom, top)
    {
        Hinted::Base
    } else {
        Hinted::Unknown
    }
}

/// The voxels a chunk column spans on a side at `level`.
pub(crate) fn chunk_column_size(level: u8) -> i64 {
    32i64 << level
}

/// The hint bounds of every chunk column that meets a terrain rectangle, at
/// every LOD level from 0 to 15: a flat table per level, each slot empty
/// until it's filled, and read with no lock and no hash.
///
/// Every level's table is allocated up front, over the whole rectangle,
/// which has no cap: about 44 bytes a chunk column at level 0, and a third
/// more for the coarser levels. So making them can fail, and says how many
/// bytes they need.
pub(crate) struct HintTables {
    /// Each level's table.
    levels: Box<[Table]>,
}

/// One level's slots, x fastest.
struct Table {
    /// The index, along x and z, of the first chunk column.
    first: [i64; 2],
    /// How many chunk columns along x and z.
    size: [i64; 2],
    slots: Vec<OnceLock<HintBounds>>,
}

/// Hint tables that couldn't be allocated, and the bytes they need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TablesTooLarge {
    pub bytes: u64,
}

#[cfg(test)]
thread_local! {
    /// The most bytes hint tables made on this thread may take, for the
    /// tests, which can't count on a large allocation failing.
    pub static TABLE_LIMIT: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
    /// Refuses allocations on this thread once the given number have been attempted.
    pub static TABLE_ALLOCATIONS_LEFT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The most bytes hint tables may take in the tests, on any thread: 8 GiB,
/// above the 2.3 GB of the tests' widest rectangles.
#[cfg(test)]
const TEST_TABLE_CAP: u64 = 1 << 33;

impl HintTables {
    /// Returns empty tables over the rectangle from `from` to `to`, or how
    /// many bytes they need where they can't be allocated.
    pub fn new(from: [i64; 2], to: [i64; 2]) -> Result<Self, TablesTooLarge> {
        // A test's tables never need 8 GiB, and ones that ask for more are
        // refused, as on a machine that can't give them, wherever their
        // thread, since tables that large may be given and then filled on a
        // machine that overcommits memory.
        #[cfg(test)]
        let limit = TABLE_ALLOCATIONS_LEFT.with(|left| match left.get() {
            Some(0) => 0,
            remaining => {
                left.set(remaining.map(|count| count - 1));
                TABLE_LIMIT.with(std::cell::Cell::get).min(TEST_TABLE_CAP)
            }
        });
        #[cfg(not(test))]
        let limit = u64::MAX;
        Self::within(from, to, limit)
    }

    /// Returns empty tables as [`new`](Self::new) does, refusing any that
    /// need more than `limit` bytes.
    fn within(from: [i64; 2], to: [i64; 2], limit: u64) -> Result<Self, TablesTooLarge> {
        let within =
            |value: i64| value.clamp(i64::from(i32::MIN), i64::from(i32::MAX) + 1);
        let rectangle = [from.map(within), to.map(within)];
        let shapes: Vec<_> = (0..=MAX_LOD_LEVEL)
            .map(|level| shape(rectangle, level))
            .collect();
        let slot_bytes = std::mem::size_of::<OnceLock<HintBounds>>() as u64;
        let bytes = shapes
            .iter()
            .map(|(_, size)| (size[0] as u64).saturating_mul(size[1] as u64))
            .fold(0u64, u64::saturating_add)
            .saturating_mul(slot_bytes);
        let too_large = TablesTooLarge { bytes };
        if bytes > limit {
            return Err(too_large);
        }
        let mut levels = Vec::new();
        levels
            .try_reserve_exact(shapes.len())
            .map_err(|_| too_large)?;
        for (first, size) in shapes {
            let count = usize::try_from(size[0] * size[1]).map_err(|_| too_large)?;
            let mut slots = Vec::new();
            slots.try_reserve_exact(count).map_err(|_| too_large)?;
            slots.resize_with(count, OnceLock::new);
            levels.push(Table { first, size, slots });
        }
        Ok(Self {
            levels: levels.into_boxed_slice(),
        })
    }

    /// Returns the hint bounds of the chunk column whose first column is
    /// `first_column`, at `level`: its slot's, or, where the slot is empty,
    /// `work_out`'s, which fill it.
    ///
    /// Threads that race to fill a slot each work its bounds out, and the
    /// first stores them. `work_out` must be a pure function of the chunk
    /// column, so that they agree. A chunk column with no slot, beyond the
    /// rectangle or above level 15, is worked out each time.
    pub fn get_or_fill(
        &self,
        level: u8,
        first_column: [i32; 2],
        work_out: impl FnOnce() -> HintBounds,
    ) -> HintBounds {
        let Some(slot) = self.slot(level, first_column) else {
            return work_out();
        };
        if let Some(bounds) = slot.get() {
            return *bounds;
        }
        let _ = slot.set(work_out());
        *slot.get().expect("the slot was just filled")
    }

    /// Fills the slot of the chunk column whose first column is
    /// `first_column`, at `level`, with `work_out`'s bounds, unless it's
    /// filled already or it has no slot. Whether this call filled it.
    pub fn fill(
        &self,
        level: u8,
        first_column: [i32; 2],
        work_out: impl FnOnce() -> HintBounds,
    ) -> bool {
        match self.slot(level, first_column) {
            Some(slot) if slot.get().is_none() => slot.set(work_out()).is_ok(),
            _ => false,
        }
    }

    /// Returns the chunk columns whose slots are filled, by LOD level from
    /// 0: for each level, the first column of each, x fastest.
    #[cfg(feature = "precompute")]
    pub fn filled_columns(&self) -> Vec<Vec<[i32; 2]>> {
        let mut levels: Vec<Vec<[i32; 2]>> = self
            .levels
            .iter()
            .enumerate()
            .map(|(level, table)| {
                let size = chunk_column_size(level as u8);
                table
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, slot)| slot.get().is_some())
                    .filter_map(|(index, _)| {
                        let index = index as i64;
                        let along = [index % table.size[0], index / table.size[0]];
                        let first = [0, 1].map(|axis| {
                            i32::try_from((table.first[axis] + along[axis]) * size).ok()
                        });
                        Some([first[0]?, first[1]?])
                    })
                    .collect()
            })
            .collect();
        while levels.last().is_some_and(Vec::is_empty) {
            levels.pop();
        }
        levels
    }

    /// Fills each empty slot whose chunk column `keep` takes, by its level
    /// and first column, with what the same slot of `other`, tables over
    /// the same rectangle, holds, if it's filled.
    #[cfg(feature = "precompute")]
    pub fn carry_from(&self, other: &Self, keep: &dyn Fn(u8, [i32; 2]) -> bool) {
        for (level, (table, from)) in self.levels.iter().zip(&other.levels).enumerate() {
            debug_assert_eq!((table.first, table.size), (from.first, from.size));
            let size = chunk_column_size(level as u8);
            for (index, (slot, held)) in table.slots.iter().zip(&from.slots).enumerate() {
                let Some(bounds) = held.get() else {
                    continue;
                };
                let index = index as i64;
                let along = [index % table.size[0], index / table.size[0]];
                let first = [0, 1].map(|axis| {
                    i32::try_from((table.first[axis] + along[axis]) * size).ok()
                });
                if let [Some(x), Some(z)] = first
                    && keep(level as u8, [x, z])
                {
                    let _ = slot.set(*bounds);
                }
            }
        }
    }

    /// Returns the slot of a chunk column, if it has one.
    fn slot(&self, level: u8, first_column: [i32; 2]) -> Option<&OnceLock<HintBounds>> {
        let table = self.levels.get(usize::from(level))?;
        let size = chunk_column_size(level);
        let mut index = [0; 2];
        for axis in 0..2 {
            let along =
                i64::from(first_column[axis]).div_euclid(size) - table.first[axis];
            if !(0..table.size[axis]).contains(&along) {
                return None;
            }
            index[axis] = along;
        }
        table
            .slots
            .get((index[0] + index[1] * table.size[0]) as usize)
    }

    /// Returns how many slots are filled, over every level.
    #[cfg(test)]
    pub fn filled(&self) -> usize {
        self.levels
            .iter()
            .map(|table| {
                table
                    .slots
                    .iter()
                    .filter(|slot| slot.get().is_some())
                    .count()
            })
            .sum()
    }

    /// Returns how many slots each level's table has.
    #[cfg(test)]
    pub fn sizes(&self) -> Vec<usize> {
        self.levels.iter().map(|table| table.slots.len()).collect()
    }

    /// Returns the bytes the tables over the rectangle from `from` to `to`
    /// need, from refusing them under a limit of 0.
    #[cfg(test)]
    pub fn bytes_needed(from: [i64; 2], to: [i64; 2]) -> u64 {
        match Self::within(from, to, 0) {
            Err(TablesTooLarge { bytes }) => bytes,
            Ok(_) => 0,
        }
    }
}

/// Returns the index, along x and z, of the first of `level`'s chunk
/// columns that meet `rectangle`, and how many meet it along each.
fn shape(rectangle: [[i64; 2]; 2], level: u8) -> ([i64; 2], [i64; 2]) {
    let size = chunk_column_size(level);
    let [from, to] = rectangle;
    let first = [0, 1].map(|axis| from[axis].div_euclid(size));
    let count = [0, 1].map(|axis| match from[axis] < to[axis] {
        true => (to[axis] - 1).div_euclid(size) - first[axis] + 1,
        false => 0,
    });
    (first, count)
}

/// Returns the level-0 extent of `key`'s chunk along x and z, from its
/// first column, inclusive, to its last, exclusive.
pub(crate) fn footprint(key: ChunkKey) -> [[i64; 2]; 2] {
    let min = key.min_voxel();
    let extent = i64::from(key.voxel_extent());
    let first = [i64::from(min.x), i64::from(min.z)];
    [first, first.map(|first| first + extent)]
}
