//! Cue maps
//!
//! This module computes the weight, distance in and level of each cue on a
//! grid, then interpolates between cells with Catmull-Rom. [`CueMap`] stores
//! cells decoded from `bvw:cue-cells` by region. [`CueReadings`] holds the
//! three readings for each cue.
//!
//! Each cell uses one byte for the cue slot and one for the level. Slot zero
//! means unpainted. Slots 1 through 255 name cues. Levels 0 through 255
//! represent values from 0 to 1. Cell `(i, j)` covers eight columns per axis
//! from `(8i, 8j)` at LOD level 3. Its readings lie at the centre, `(8i + 4,
//! 8j + 4)`.
//!
//! # Within the terrain rectangle
//!
//! A cell that the terrain rectangle doesn't meet counts as unpainted,
//! however it was painted. Beyond the rectangle everything counts as the
//! map's outside cue for distance in, or as no cue where the map has none.
//!
//! # The readings
//!
//! Each cue c of a map gives three readings at every cell:
//!
//! - **weight**, 0 to 1: c's cells, as 1 and 0, blurred by three passes of a
//!   box blur along each axis, each of radius max(1, round((s/8 − 1)/6))
//!   cells for edge softness s. One blur is the same for every cue of the
//!   map, so their weights add up to at most 1;
//! - **distance in**, 0 to 1,024 voxels: from a cell's centre to the nearest
//!   cell that doesn't hold c, less half a cell, by the exact Euclidean
//!   distance transform of Felzenszwalb and Huttenlocher, counted up to
//!   1,024 voxels and blurred as the weight is;
//! - **level**, 0 to 1: the level of c's own cells blurred over those cells
//!   only and divided by the blurred count of them, so it doesn't fade at
//!   c's edge, and 0 where the weight is 0.
//!
//! The blur sums whole numbers, so it's exact and the same bits however it
//! is worked out: the weight is a count of cells over (2r + 1)⁶, the level a
//! sum of their levels over 255 times the count, and the distance, held in
//! 1/256 voxel before it's blurred, which is the step the precomputed
//! columns keep it in, a sum of those steps over 256 · (2r + 1)⁶. Each is
//! then one division.
//!
//! # Reach
//!
//! A cell's readings depend only on the cells within [`REACH`] cells, 1,024
//! voxels and a cell's half, and the blur's, 3r cells. A change of cells so
//! reworks only the tiles of 256 × 256 cells that its reach meets, and each
//! cell of them gets the bits that working out the whole map gives, since
//! each is a function of the cells in its reach alone.
//!
//! # Read between cells
//!
//! A column reads a reading at its centre, moved by the map's border
//! wobble, by the bicubic Catmull-Rom spline over the 4 × 4 cells around it,
//! with its value, gradient and second derivatives. It's C¹. It overshoots
//! its cells by up to 9/32 of their spread, so a reading is clamped into its
//! range, with its derivatives 0 where it's clamped.
//!
//! # Bounds over a box
//!
//! `Grid::hull` gives the least and the most of the cells whose spline
//! reaches a box, from a min/max pyramid of the cells, widened by 9/32 of
//! their spread, which Catmull-Rom's weights, whose negative ones sum to at
//! most 9/32 in two dimensions, can overshoot them by. The pyramid is kept a
//! block of 64 × 64 cells at a time, and read at the finest level at which
//! the cells span at most 4 blocks along each axis, so a bound costs at
//! most 16 reads at any size.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bvw_world_file::painted_maps::{self, CueCells};
use bvw_world_file::part_index::ColumnsKey;
use glam::UVec2;
use uuid::Uuid;

use crate::bound::{Bound, BoxBound};
use crate::curve::Reading;
use crate::noise::taylor::{MAX_TERMS, index};
use crate::settings::{PaintedMapKind, TerrainSettings};
use crate::value_map::{ValueMaps, Within};

/// The columns a cell spans along each axis.
pub const CELL: i64 = 8;

/// How far a cell's readings reach, in cells: distance in counts up to 1,024
/// voxels, 128 cells, and a cell whose distance is less than that by half a
/// cell, so 129 cells away can still change it.
pub const REACH: i64 = 129;

/// The most distance in reads, in voxels.
pub const DISTANCE_CAP: f64 = 1024.0;

/// How many cells a block of the pyramid spans along each axis, as a power
/// of two.
const BLOCK_LEVEL: u8 = 6;

/// How many cells a block spans along each axis.
const BLOCK: i64 = 1 << BLOCK_LEVEL;

/// The highest level of the pyramid.
const TOP_LEVEL: u8 = 40;

/// How many blocks of a level a bound reads along each axis, at most.
const BLOCKS_READ: i64 = 4;

/// How many cells a tile of the readings worked out at once spans along each
/// axis.
const TILE: i64 = 256;

/// The most Catmull-Rom's two-dimensional weights overshoot the spread of the
/// cells they read, 9/32: their negative weights sum to at most
/// (1 + 1/8)² − 1.
const OVERSHOOT: f64 = 0.28125;

/// How much a bound is widened against rounding, as a fraction of its size.
const ROUNDING: f64 = 1.0 / 68_719_476_736.0;

/// The squared distance a cell with no cell that doesn't hold its cue within
/// reach counts as.
const FAR: f64 = 1.0e12;

/// The steps a voxel of distance in is held in before it's blurred.
const DISTANCE_STEPS: f64 = 256.0;

/// Returns the least and the most a reading can be.
pub fn range_of(reading: Reading) -> Bound {
    match reading {
        Reading::DistanceIn => Bound {
            least: 0.0,
            most: DISTANCE_CAP,
        },
        Reading::Weight | Reading::Level => Bound {
            least: 0.0,
            most: 1.0,
        },
    }
}

/// Returns the place of `reading` among a cue's three.
fn place_of(reading: Reading) -> usize {
    match reading {
        Reading::Weight => 0,
        Reading::DistanceIn => 1,
        Reading::Level => 2,
    }
}

/// A block of 64 × 64 cells, rows along x.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CueBlock {
    slots: Box<[u8]>,
    levels: Box<[u8]>,
}

impl CueBlock {
    fn unpainted() -> Self {
        let cells = (BLOCK * BLOCK) as usize;
        Self {
            slots: vec![0; cells].into_boxed_slice(),
            levels: vec![0; cells].into_boxed_slice(),
        }
    }

    fn is_unpainted(&self) -> bool {
        self.slots.iter().all(|slot| *slot == 0)
    }
}

/// Returns `cell`'s place among its block's cells, rows along x.
fn local(cell: [i64; 2]) -> usize {
    let [i, j] = cell.map(|along| along.rem_euclid(BLOCK));
    (j * BLOCK + i) as usize
}

/// The cells of one cue map, kept whatever the terrain rectangle: see [the
/// module](self).
///
/// Clones share their blocks until a change touches one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CueMap {
    /// The blocks of 64 × 64 cells holding a painted cell, by their place: a
    /// block's first cell is its place times 64. Every other cell is
    /// unpainted.
    blocks: BTreeMap<[i64; 2], Arc<CueBlock>>,
}

impl CueMap {
    /// Returns a map with no painted cell.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the map of `regions`' cells, each a region of columns at LOD
    /// level 3 as a cue map's section holds it.
    pub fn of_regions<'a>(
        regions: impl IntoIterator<Item = (ColumnsKey, &'a CueCells)>,
    ) -> Self {
        let mut map = Self::new();
        for (key, cells) in regions {
            map.set_region(key, cells);
        }
        map
    }

    /// Returns whether no cell is painted.
    pub fn is_unpainted(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the slot and the level of `cell`, whether the rectangle meets
    /// it or not.
    pub fn cell(&self, cell: [i64; 2]) -> (u8, u8) {
        let block = cell.map(|along| along.div_euclid(BLOCK));
        match self.blocks.get(&block) {
            Some(held) => {
                let at = local(cell);
                (held.slots[at], held.levels[at])
            }
            None => (0, 0),
        }
    }

    /// Puts `cells`, the cells of the region of columns `key` at LOD level
    /// 3, in the map, in the place of those it held there. Returns the
    /// least and the most cell, along x and along z, among those that
    /// changed, or none where none did. A region at another level changes
    /// nothing.
    pub fn set_region(
        &mut self,
        key: ColumnsKey,
        cells: &CueCells,
    ) -> Option<[[i64; 2]; 2]> {
        self.write_region(key, cells.region_edge(), |i, j| {
            let cell = cells.cell(UVec2::new(i, j));
            (cell.slot, cell.level)
        })
    }

    /// Unpaints every cell of the region of columns `key` at LOD level 3, in
    /// a file whose level-0 regions span `region_edge` voxels.
    pub fn unpaint_region(
        &mut self,
        key: ColumnsKey,
        region_edge: u32,
    ) -> Option<[[i64; 2]; 2]> {
        self.write_region(key, region_edge, |_, _| (0, 0))
    }

    fn write_region(
        &mut self,
        key: ColumnsKey,
        edge: u32,
        value: impl Fn(u32, u32) -> (u8, u8),
    ) -> Option<[[i64; 2]; 2]> {
        if key.level != painted_maps::LEVEL {
            return None;
        }
        let first = [key.position.x, key.position.y]
            .map(|along| i64::from(along) / CELL * i64::from(edge));
        let mut changed: Option<[[i64; 2]; 2]> = None;
        let mut touched: Vec<[i64; 2]> = Vec::new();
        for j in 0..edge {
            for i in 0..edge {
                let cell = [first[0] + i64::from(i), first[1] + i64::from(j)];
                let (slot, level) = value(i, j);
                let level = if slot == 0 { 0 } else { level };
                if self.cell(cell) == (slot, level) {
                    continue;
                }
                let place = cell.map(|along| along.div_euclid(BLOCK));
                let block = self
                    .blocks
                    .entry(place)
                    .or_insert_with(|| Arc::new(CueBlock::unpainted()));
                let block = Arc::make_mut(block);
                block.slots[local(cell)] = slot;
                block.levels[local(cell)] = level;
                if !touched.contains(&place) {
                    touched.push(place);
                }
                changed = Some(match changed {
                    None => [cell, cell],
                    Some([least, most]) => [
                        [least[0].min(cell[0]), least[1].min(cell[1])],
                        [most[0].max(cell[0]), most[1].max(cell[1])],
                    ],
                });
            }
        }
        for place in touched {
            if self
                .blocks
                .get(&place)
                .is_some_and(|block| block.is_unpainted())
            {
                self.blocks.remove(&place);
            }
        }
        changed
    }

    /// Calls `visit` with each painted cell from `least` to `most`, both
    /// included, along x and along z, its slot and its level: the same cells
    /// always in the same order.
    pub fn painted_cells(
        &self,
        least: [i64; 2],
        most: [i64; 2],
        visit: &mut dyn FnMut([i64; 2], u8, u8),
    ) {
        let first = least.map(|along| along.div_euclid(BLOCK));
        let last = most.map(|along| along.div_euclid(BLOCK));
        let blocks = self
            .blocks
            .range([first[0], i64::MIN]..=[last[0], i64::MAX]);
        for (place, block) in blocks {
            if place[1] < first[1] || place[1] > last[1] {
                continue;
            }
            let origin = place.map(|along| along * BLOCK);
            let from = [0, 1].map(|axis| (least[axis] - origin[axis]).max(0));
            let to = [0, 1].map(|axis| (most[axis] - origin[axis]).min(BLOCK - 1));
            for j in from[1]..=to[1] {
                for i in from[0]..=to[0] {
                    let at = (j * BLOCK + i) as usize;
                    if block.slots[at] != 0 {
                        visit(
                            [origin[0] + i, origin[1] + j],
                            block.slots[at],
                            block.levels[at],
                        );
                    }
                }
            }
        }
    }

    /// Puts the slots and levels of the cells from `from`, `size` of them
    /// along x and along z, in `slots` and `levels`, rows along x.
    fn fill(
        &self,
        from: [i64; 2],
        size: [usize; 2],
        slots: &mut [u8],
        levels: &mut [u8],
    ) {
        slots.fill(0);
        levels.fill(0);
        let to = [0, 1].map(|axis| from[axis] + size[axis] as i64 - 1);
        let first = from.map(|along| along.div_euclid(BLOCK));
        let last = to.map(|along| along.div_euclid(BLOCK));
        let blocks = self
            .blocks
            .range([first[0], i64::MIN]..=[last[0], i64::MAX]);
        for (place, block) in blocks {
            if place[1] < first[1] || place[1] > last[1] {
                continue;
            }
            let origin = place.map(|along| along * BLOCK);
            let low = [0, 1].map(|axis| (from[axis] - origin[axis]).max(0));
            let high = [0, 1].map(|axis| (to[axis] - origin[axis]).min(BLOCK - 1));
            for j in low[1]..=high[1] {
                let row = ((origin[1] + j - from[1]) as usize) * size[0];
                for i in low[0]..=high[0] {
                    let at = row + (origin[0] + i - from[0]) as usize;
                    let held = (j * BLOCK + i) as usize;
                    slots[at] = block.slots[held];
                    levels[at] = block.levels[held];
                }
            }
        }
    }

    /// Returns the places of the blocks that hold a painted cell.
    fn block_places(&self) -> impl Iterator<Item = [i64; 2]> + '_ {
        self.blocks.keys().copied()
    }
}

/// The cells of a terrain's cue maps, by key: each held whatever the
/// settings, which say which maps are enabled.
///
/// Clones share their maps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CueMaps {
    maps: BTreeMap<Uuid, Arc<CueMap>>,
}

impl CueMaps {
    /// Returns no maps' cells.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cells of the cue map `key`, if held.
    pub fn get(&self, key: Uuid) -> Option<&Arc<CueMap>> {
        self.maps.get(&key)
    }

    /// Holds `map` as the cells of the cue map `key`, in the place of any
    /// held.
    pub fn insert(&mut self, key: Uuid, map: Arc<CueMap>) {
        self.maps.insert(key, map);
    }

    /// Stops holding the cells of the cue map `key`.
    pub fn remove(&mut self, key: Uuid) {
        self.maps.remove(&key);
    }

    /// Returns the keys of the maps held, sorted.
    pub fn keys(&self) -> impl Iterator<Item = Uuid> + '_ {
        self.maps.keys().copied()
    }
}

/// What a cue map's readings are worked out from besides its cells: the
/// rectangle, the blur's radius, the outside cue and the cues' slots.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    within: Within,
    /// The blur's radius, in cells.
    radius: i64,
    /// The slot of the cue everything beyond the rectangle counts as.
    outside: Option<u8>,
    /// Each cue's key and slot, in the settings' order.
    cues: Vec<(Uuid, u8)>,
}

impl Plan {
    /// Returns the plan of the cue map `map` of `settings`, or none if it
    /// names no enabled cue map.
    pub fn of(settings: &TerrainSettings, map: Uuid) -> Option<Self> {
        let painted = settings.painted_maps.iter().find(|held| held.key == map)?;
        let PaintedMapKind::Cues(cues) = &painted.kind else {
            return None;
        };
        if !painted.enabled {
            return None;
        }
        let rectangle = &settings.rectangle;
        // round((s/8 − 1)/6), at least 1.
        let radius = ((cues.edge_softness / 8.0 - 1.0) / 6.0).round();
        let radius = match radius >= 1.0 {
            true => radius as i64,
            false => 1,
        };
        Some(Self {
            within: Within::new(
                [rectangle.from.x, rectangle.from.z],
                [rectangle.to.x, rectangle.to.z],
            ),
            radius,
            outside: cues
                .outside
                .and_then(|outside| cues.cues.iter().find(|cue| cue.key == outside))
                .map(|cue| cue.slot)
                .filter(|slot| *slot != 0),
            cues: cues.cues.iter().map(|cue| (cue.key, cue.slot)).collect(),
        })
    }

    /// Returns how many cells away a cell's readings can still change from
    /// a changed cell: [`REACH`] and the blur's three passes.
    pub fn reach(&self) -> i64 {
        REACH + 3 * self.radius
    }

    /// Returns the cues' keys, in the settings' order.
    pub fn cues(&self) -> impl Iterator<Item = Uuid> + '_ {
        self.cues.iter().map(|(key, _)| *key)
    }

    /// Returns what the readings read within.
    pub fn within(&self) -> &Within {
        &self.within
    }
}

/// A min/max pyramid of one reading's cells, kept sparse: a block holds its
/// 64 × 64 cells wherever any is other than what it would be left alone.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Grid {
    blocks: BTreeMap<[i64; 2], Arc<GridBlock>>,
    /// The levels of the pyramid above a block's, by level and place: the
    /// least and the most cell below, seeded with the defaults.
    upper: BTreeMap<(u8, [i64; 2]), [f64; 2]>,
    /// What a cell of a block that isn't held is beyond the rectangle's
    /// cells: 0 within them.
    outer: f64,
    /// The cells the rectangle meets.
    cells: Option<[[i64; 2]; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
struct GridBlock {
    values: Box<[f64]>,
    /// Levels 1 to 6: the least and the most of each block of 2^ℓ × 2^ℓ
    /// cells, rows along x.
    levels: Vec<Box<[[f64; 2]]>>,
}

impl GridBlock {
    fn new(values: Box<[f64]>) -> Self {
        let mut block = Self {
            values,
            levels: (1..=BLOCK_LEVEL)
                .map(|level| {
                    let side = (BLOCK >> level) as usize;
                    vec![[0.0; 2]; side * side].into_boxed_slice()
                })
                .collect(),
        };
        for level in 1..=BLOCK_LEVEL {
            let side = (BLOCK >> level) as usize;
            let finer = side * 2;
            for j in 0..side {
                for i in 0..side {
                    let mut least = f64::INFINITY;
                    let mut most = f64::NEG_INFINITY;
                    for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let at = (2 * j + dj) * finer + 2 * i + di;
                        let [l, m] = match level {
                            1 => [block.values[at]; 2],
                            _ => block.levels[usize::from(level) - 2][at],
                        };
                        if l < least {
                            least = l;
                        }
                        if m > most {
                            most = m;
                        }
                    }
                    block.levels[usize::from(level) - 1][j * side + i] = [least, most];
                }
            }
        }
        block
    }

    fn whole(&self) -> [f64; 2] {
        self.levels[usize::from(BLOCK_LEVEL) - 1][0]
    }
}

impl Grid {
    fn new(outer: f64, cells: Option<[[i64; 2]; 2]>) -> Self {
        Self {
            blocks: BTreeMap::new(),
            upper: BTreeMap::new(),
            outer,
            cells,
        }
    }

    /// Returns the least and the most a cell is when its block isn't held,
    /// wherever it lies.
    fn defaults(&self) -> [f64; 2] {
        match self.outer < 0.0 {
            true => [self.outer, 0.0],
            false => [0.0, self.outer],
        }
    }

    /// Returns what the cells of the block at `place` are when it isn't
    /// held.
    fn default_of(&self, place: [i64; 2]) -> f64 {
        let beyond = match self.cells {
            None => true,
            Some([least, most]) => (0..2).any(|axis| {
                let first = place[axis] * BLOCK;
                first + BLOCK - 1 < least[axis] || first > most[axis]
            }),
        };
        match beyond {
            true => self.outer,
            false => 0.0,
        }
    }

    /// Returns the least and the most cell whose value differs, bit for
    /// bit, from `other`'s, or none where none does. Both hold the same
    /// cells' rectangle and beyond it the same value.
    fn differs_from(&self, other: &Grid) -> Option<[[i64; 2]; 2]> {
        let places: BTreeSet<[i64; 2]> = self
            .blocks
            .keys()
            .chain(other.blocks.keys())
            .copied()
            .collect();
        let mut found: Option<[[i64; 2]; 2]> = None;
        for place in places {
            let (mine, theirs) = (self.blocks.get(&place), other.blocks.get(&place));
            if let (Some(mine), Some(theirs)) = (mine, theirs)
                && Arc::ptr_eq(mine, theirs)
            {
                continue;
            }
            let (mine_alone, theirs_alone) =
                (self.default_of(place), other.default_of(place));
            let origin = place.map(|along| along * BLOCK);
            for at in 0..(BLOCK * BLOCK) as usize {
                let ours = mine.map_or(mine_alone, |block| block.values[at]);
                let theirs = theirs.map_or(theirs_alone, |block| block.values[at]);
                if ours.to_bits() != theirs.to_bits() {
                    let cell = [
                        origin[0] + (at as i64 % BLOCK),
                        origin[1] + (at as i64 / BLOCK),
                    ];
                    found = Some(join(found, [cell, cell]));
                }
            }
        }
        found
    }

    /// Returns the value of `cell`.
    pub(crate) fn get(&self, cell: [i64; 2]) -> f64 {
        let place = cell.map(|along| along.div_euclid(BLOCK));
        match self.blocks.get(&place) {
            Some(block) => block.values[local(cell)],
            None => self.default_of(place),
        }
    }

    /// Puts the cell values `values` in the block at `place`, 64 × 64 of
    /// them, or drops the block where they're all what it'd be unheld, and
    /// works out the pyramid above it again. Returns the least and the
    /// most cell, within the block, whose value changed, as the cells.
    fn set_block(
        &mut self,
        place: [i64; 2],
        values: Box<[f64]>,
    ) -> Option<[[i64; 2]; 2]> {
        let default = self.default_of(place);
        let held = self.blocks.get(&place);
        let mut changed: Option<[[i64; 2]; 2]> = None;
        let origin = place.map(|along| along * BLOCK);
        for (at, value) in values.iter().enumerate() {
            let before = match held {
                Some(block) => block.values[at],
                None => default,
            };
            if before.to_bits() != value.to_bits() {
                let cell = [
                    origin[0] + (at as i64 % BLOCK),
                    origin[1] + (at as i64 / BLOCK),
                ];
                changed = Some(match changed {
                    None => [cell, cell],
                    Some([least, most]) => [
                        [least[0].min(cell[0]), least[1].min(cell[1])],
                        [most[0].max(cell[0]), most[1].max(cell[1])],
                    ],
                });
            }
        }
        changed?;
        if values
            .iter()
            .all(|value| value.to_bits() == default.to_bits())
        {
            self.blocks.remove(&place);
        } else {
            self.blocks.insert(place, Arc::new(GridBlock::new(values)));
        }
        self.work_out_above(place);
        changed
    }

    /// Works out the levels above the blocks at `place` again.
    fn work_out_above(&mut self, place: [i64; 2]) {
        let seed = self.defaults();
        let mut at = place;
        for level in BLOCK_LEVEL + 1..=TOP_LEVEL {
            at = at.map(|along| along >> 1);
            let mut least = seed[0];
            let mut most = seed[1];
            let mut any = false;
            for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let child = [2 * at[0] + di, 2 * at[1] + dj];
                let held = match level - 1 {
                    BLOCK_LEVEL => self.blocks.get(&child).map(|block| block.whole()),
                    finer => self.upper.get(&(finer, child)).copied(),
                };
                if let Some([l, m]) = held {
                    any = true;
                    if l < least {
                        least = l;
                    }
                    if m > most {
                        most = m;
                    }
                }
            }
            match any {
                true => self.upper.insert((level, at), [least, most]),
                false => self.upper.remove(&(level, at)),
            };
        }
    }

    /// Returns the least and the most cell of the block at `place` of the
    /// pyramid's level `level`.
    fn level_entry(&self, level: u8, place: [i64; 2]) -> [f64; 2] {
        match level {
            0 => [self.get(place); 2],
            1..=BLOCK_LEVEL => {
                let shift = BLOCK_LEVEL - level;
                let block = place.map(|along| along >> shift);
                match self.blocks.get(&block) {
                    Some(held) => {
                        let side = BLOCK >> level;
                        let [i, j] =
                            [0, 1].map(|axis| place[axis] - (block[axis] << shift));
                        held.levels[usize::from(level) - 1][(j * side + i) as usize]
                    }
                    None => [self.default_of(block); 2],
                }
            }
            _ => self
                .upper
                .get(&(level, place))
                .copied()
                .unwrap_or(self.defaults()),
        }
    }

    /// Returns the least and the most of the cells from `least` to `most`,
    /// both included, along x and along z.
    fn least_and_most(&self, least: [i64; 2], most: [i64; 2]) -> [f64; 2] {
        let mut level = 0;
        while level < TOP_LEVEL
            && (0..2)
                .any(|axis| (most[axis] >> level) - (least[axis] >> level) >= BLOCKS_READ)
        {
            level += 1;
        }
        let mut found = [f64::INFINITY, f64::NEG_INFINITY];
        let mut join = |[l, m]: [f64; 2]| {
            if l < found[0] {
                found[0] = l;
            }
            if m > found[1] {
                found[1] = m;
            }
        };
        let spans = (0..2)
            .any(|axis| (most[axis] >> level) - (least[axis] >> level) >= BLOCKS_READ);
        if spans {
            join(self.defaults());
            for block in self.blocks.values() {
                join(block.whole());
            }
            return found;
        }
        for j in least[1] >> level..=most[1] >> level {
            for i in least[0] >> level..=most[0] >> level {
                join(self.level_entry(level, [i, j]));
            }
        }
        found
    }

    /// Returns the least and the most of the cells whose Catmull-Rom spline
    /// reaches the box of positions from `least` to `most`, in voxels, along
    /// each axis.
    pub(crate) fn hull(&self, least: [f64; 2], most: [f64; 2]) -> [f64; 2] {
        let everything = self.defaults();
        let mut cells = [[0i64; 2]; 2];
        for axis in 0..2 {
            let ends = [least[axis], most[axis]].map(|end| (end - 4.0) / 8.0);
            if !ends.iter().all(|end| end.is_finite() && end.abs() < 1.0e15) {
                return self.whole_hull(everything);
            }
            cells[0][axis] = ends[0].floor() as i64 - 1;
            cells[1][axis] = ends[1].floor() as i64 + 2;
        }
        self.least_and_most(cells[0], cells[1])
    }

    fn whole_hull(&self, everything: [f64; 2]) -> [f64; 2] {
        let mut found = everything;
        for block in self.blocks.values() {
            let [l, m] = block.whole();
            if l < found[0] {
                found[0] = l;
            }
            if m > found[1] {
                found[1] = m;
            }
        }
        found
    }

    /// Puts in `terms` the Taylor coefficients, up to the order `order`, of
    /// the Catmull-Rom spline of the cells at the position `at`, in voxels,
    /// by the order of [`crate::noise::taylor`], and 0 in the rest.
    pub(crate) fn terms(&self, at: [f64; 2], order: u8, terms: &mut [f64; MAX_TERMS]) {
        *terms = [0.0; MAX_TERMS];
        let u = at.map(|along| (along - 4.0) / 8.0);
        if !u
            .iter()
            .all(|along| along.is_finite() && along.abs() < 1.0e15)
        {
            return;
        }
        let k = u.map(f64::floor);
        let first = k.map(|along| along as i64 - 1);
        let weights = [u[0] - k[0], u[1] - k[1]].map(weights);
        let mut cells = [[0.0f64; 4]; 4];
        for (j, row) in cells.iter_mut().enumerate() {
            for (i, cell) in row.iter_mut().enumerate() {
                *cell = self.get([first[0] + i as i64, first[1] + j as i64]);
            }
        }
        let order = order.min(crate::noise::taylor::MAX_ORDER);
        for a in 0..=order.min(3) {
            for b in 0..=(order - a).min(3) {
                let along_x = &weights[0][usize::from(a)];
                let along_z = &weights[1][usize::from(b)];
                let mut sum = 0.0;
                for (row, wz) in cells.iter().zip(along_z) {
                    let mut across = 0.0;
                    for (cell, wx) in row.iter().zip(along_x) {
                        across += cell * wx;
                    }
                    sum += across * wz;
                }
                let place = index(a, b);
                if place < MAX_TERMS {
                    terms[place] = sum;
                }
            }
        }
    }
}

/// Returns Catmull-Rom's four weights at `t` along one axis, and their
/// derivatives along it in voxels, each over the factorial of its order: row
/// a holds the weights' a-th derivative over a! · 8ᵃ.
fn weights(t: f64) -> [[f64; 4]; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let raw = [
        [
            0.5 * (-t3 + 2.0 * t2 - t),
            0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
            0.5 * (-3.0 * t3 + 4.0 * t2 + t),
            0.5 * (t3 - t2),
        ],
        [
            0.5 * (-3.0 * t2 + 4.0 * t - 1.0),
            0.5 * (9.0 * t2 - 10.0 * t),
            0.5 * (-9.0 * t2 + 8.0 * t + 1.0),
            0.5 * (3.0 * t2 - 2.0 * t),
        ],
        [
            0.5 * (-6.0 * t + 4.0),
            0.5 * (18.0 * t - 10.0),
            0.5 * (-18.0 * t + 8.0),
            0.5 * (6.0 * t - 2.0),
        ],
        [-3.0, 9.0, -9.0, 3.0],
    ];
    // a! · 8ᵃ: 1, 8, 128, 3,072.
    const DIVISORS: [f64; 4] = [1.0, 8.0, 128.0, 3072.0];
    let mut scaled = raw;
    for (row, divisor) in scaled.iter_mut().zip(DIVISORS) {
        for weight in row.iter_mut() {
            *weight /= divisor;
        }
    }
    scaled
}

/// A cue's three readings' grids, by [`place_of`].
#[derive(Clone, Debug, PartialEq)]
struct CueGrids([Grid; 3]);

/// How a cue map's readings differ from another's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadingsChange {
    /// They can differ anywhere: the rectangle, the cues or the outside
    /// cue's place differ.
    Everywhere,
    /// They differ from the least cell to the most, along x and along z,
    /// both included, or nowhere.
    Cells(Option<[[i64; 2]; 2]>),
}

/// One cue map's readings, worked out from its cells and its plan: see [the
/// module](self).
///
/// Clones share their blocks until a change touches one.
#[derive(Clone, Debug, PartialEq)]
pub struct CueReadings {
    plan: Plan,
    cells: Arc<CueMap>,
    /// Each cue's grids, in the plan's order.
    grids: Vec<CueGrids>,
}

impl CueReadings {
    /// Returns the readings of the cue map `map` of `settings` over `cells`,
    /// or none if it names no enabled cue map.
    pub fn new(
        settings: &TerrainSettings,
        map: Uuid,
        cells: Arc<CueMap>,
    ) -> Option<Self> {
        Plan::of(settings, map).map(|plan| Self::of_plan(plan, cells))
    }

    /// Returns the readings of the plan `plan` over `cells`.
    pub fn of_plan(plan: Plan, cells: Arc<CueMap>) -> Self {
        let cue_cells = plan.within.cell_range();
        let grids = plan
            .cues
            .iter()
            .map(|(_, slot)| {
                let outer = |reading| match (Some(*slot) == plan.outside, reading) {
                    (true, Reading::DistanceIn) => DISTANCE_CAP,
                    _ => 0.0,
                };
                CueGrids(Reading::ALL.map(|reading| Grid::new(outer(reading), cue_cells)))
            })
            .collect();
        let mut readings = Self { plan, cells, grids };
        let tiles = readings.active_tiles();
        for tile in tiles {
            readings.work_out_tile(tile);
        }
        readings
    }

    /// Returns what these readings were worked out from besides the cells.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Returns the cells these readings were worked out from.
    pub fn cells(&self) -> &Arc<CueMap> {
        &self.cells
    }

    /// Returns the reading `reading` of the map cue `cue` at the centre of
    /// `cell`, as worked out on the cell grid, before it's read between
    /// cells: 0 for a cue the map doesn't have.
    pub fn at_cell(&self, cue: Uuid, reading: Reading, cell: [i64; 2]) -> f64 {
        match self.cue_index(cue) {
            Some(cue) => self.grid(cue, reading).get(cell),
            None => 0.0,
        }
    }

    /// Returns the index of the cue `cue` among the map's, in the settings'
    /// order.
    pub fn cue_index(&self, cue: Uuid) -> Option<usize> {
        self.plan.cues.iter().position(|(key, _)| *key == cue)
    }

    /// Returns the grid of the reading `reading` of the cue of index `cue`.
    pub(crate) fn grid(&self, cue: usize, reading: Reading) -> &Grid {
        &self.grids[cue].0[place_of(reading)]
    }

    /// Returns these readings with `cells` in place of the cells they were
    /// worked out from, which differ only within the cells from the least to
    /// the most, `changed`, along x and along z, worked out again only
    /// within the reach of those, and the least and the most cell, along x
    /// and along z, whose readings changed, or none where none did.
    pub fn rework(
        &self,
        cells: Arc<CueMap>,
        changed: [[i64; 2]; 2],
    ) -> (Self, Option<[[i64; 2]; 2]>) {
        let mut next = self.clone();
        next.cells = cells;
        let reach = self.plan.reach();
        let tiles = [0, 1].map(|axis| {
            (
                (changed[0][axis] - reach).div_euclid(TILE),
                (changed[1][axis] + reach).div_euclid(TILE),
            )
        });
        let mut found: Option<[[i64; 2]; 2]> = None;
        for tz in tiles[1].0..=tiles[1].1 {
            for tx in tiles[0].0..=tiles[0].1 {
                if let Some(rect) = next.work_out_tile([tx, tz]) {
                    found = Some(join(found, rect));
                }
            }
        }
        (next, found)
    }

    /// Returns how these readings differ from `old`'s, bit for bit.
    pub fn changes_from(&self, old: &Self) -> ReadingsChange {
        let same_shape = self.plan.within == old.plan.within
            && self.plan.cues().eq(old.plan.cues())
            && self.grids.iter().zip(&old.grids).all(|(new, old)| {
                new.0.iter().zip(&old.0).all(|(new, old)| {
                    new.outer.to_bits() == old.outer.to_bits() && new.cells == old.cells
                })
            });
        if !same_shape {
            return ReadingsChange::Everywhere;
        }
        let mut found: Option<[[i64; 2]; 2]> = None;
        for (new, old) in self.grids.iter().zip(&old.grids) {
            for (new, old) in new.0.iter().zip(&old.0) {
                if let Some(rect) = new.differs_from(old) {
                    found = Some(join(found, rect));
                }
            }
        }
        ReadingsChange::Cells(found)
    }

    /// Returns the voxels, from the least column and the most, along x and
    /// along z, both included, whose readings read the cells from `least` to
    /// `most`, both included, before the border wobble moves what they
    /// read: a cell reaches 2 cells to each side, from its centre, through
    /// Catmull-Rom.
    pub fn columns_reading(cells: [[i64; 2]; 2]) -> [[i64; 2]; 2] {
        [
            [0, 1].map(|axis| (cells[0][axis] - 2) * CELL + CELL / 2 - 1),
            [0, 1].map(|axis| (cells[1][axis] + 2) * CELL + CELL / 2 + 1),
        ]
    }

    /// Returns the places of the tiles that might hold a reading other than
    /// the default: those within reach of a painted cell, and, with an
    /// outside cue, of the edge of the rectangle's cells.
    fn active_tiles(&self) -> BTreeSet<[i64; 2]> {
        let reach = self.plan.reach();
        let mut tiles = BTreeSet::new();
        let mut near = |least: [i64; 2], most: [i64; 2]| {
            for tz in
                (least[1] - reach).div_euclid(TILE)..=(most[1] + reach).div_euclid(TILE)
            {
                for tx in (least[0] - reach).div_euclid(TILE)
                    ..=(most[0] + reach).div_euclid(TILE)
                {
                    tiles.insert([tx, tz]);
                }
            }
        };
        for place in self.cells.block_places() {
            let least = place.map(|along| along * BLOCK);
            near(least, least.map(|along| along + BLOCK - 1));
        }
        if let (Some(_), Some([least, most])) =
            (self.plan.outside, self.plan.within.cell_range())
        {
            // Every tile whose window reaches both the rectangle's cells and
            // beyond them.
            for tz in
                (least[1] - reach).div_euclid(TILE)..=(most[1] + reach).div_euclid(TILE)
            {
                for tx in (least[0] - reach).div_euclid(TILE)
                    ..=(most[0] + reach).div_euclid(TILE)
                {
                    let from = [tx * TILE - reach, tz * TILE - reach];
                    let to = [tx * TILE + TILE - 1 + reach, tz * TILE + TILE - 1 + reach];
                    let inside = (0..2)
                        .all(|axis| least[axis] <= from[axis] && to[axis] <= most[axis]);
                    let meets = (0..2)
                        .all(|axis| from[axis] <= most[axis] && least[axis] <= to[axis]);
                    if meets && !inside {
                        tiles.insert([tx, tz]);
                    }
                }
            }
        }
        tiles
    }

    /// Works the readings of the tile at `place` out and puts them in the
    /// grids. Returns the least and the most cell whose readings changed.
    fn work_out_tile(&mut self, place: [i64; 2]) -> Option<[[i64; 2]; 2]> {
        let worked = work_out_tile(&self.plan, &self.cells, place);
        let mut found: Option<[[i64; 2]; 2]> = None;
        let origin = place.map(|along| along * TILE);
        for (cue, readings) in worked.into_iter().enumerate() {
            for (at, values) in readings.into_iter().enumerate() {
                let grid = &mut self.grids[cue].0[at];
                for bj in 0..TILE / BLOCK {
                    for bi in 0..TILE / BLOCK {
                        let mut block = vec![0.0; (BLOCK * BLOCK) as usize];
                        for j in 0..BLOCK {
                            let row = ((bj * BLOCK + j) * TILE + bi * BLOCK) as usize;
                            let to = (j * BLOCK) as usize;
                            block[to..to + BLOCK as usize]
                                .copy_from_slice(&values[row..row + BLOCK as usize]);
                        }
                        let block_place =
                            [origin[0] / BLOCK + bi, origin[1] / BLOCK + bj];
                        if let Some(rect) =
                            grid.set_block(block_place, block.into_boxed_slice())
                        {
                            found = Some(join(found, rect));
                        }
                    }
                }
            }
        }
        found
    }
}

/// Returns the least rectangle holding `rect` and `found`, if there is one.
fn join(found: Option<[[i64; 2]; 2]>, rect: [[i64; 2]; 2]) -> [[i64; 2]; 2] {
    match found {
        None => rect,
        Some([least, most]) => [
            [least[0].min(rect[0][0]), least[1].min(rect[0][1])],
            [most[0].max(rect[1][0]), most[1].max(rect[1][1])],
        ],
    }
}

/// Works one tile's readings of each cue out: for each cue in the plan's
/// order, its weights, distances in and levels, in [`place_of`]'s order,
/// each `TILE × TILE` cells, rows along x.
fn work_out_tile(plan: &Plan, cells: &CueMap, place: [i64; 2]) -> Vec<[Vec<f64>; 3]> {
    let margin = plan.reach();
    let radius = plan.radius as usize;
    let side = (TILE + 2 * margin) as usize;
    let from = place.map(|along| along * TILE - margin);
    let count = side * side;
    let mut slots = vec![0u8; count];
    let mut levels = vec![0u8; count];
    cells.fill(from, [side, side], &mut slots, &mut levels);
    // The cells the rectangle doesn't meet count as unpainted.
    let mut inside = vec![true; count];
    for j in 0..side {
        for i in 0..side {
            let cell = [from[0] + i as i64, from[1] + j as i64];
            if !plan.within.meets(cell) {
                let at = j * side + i;
                slots[at] = 0;
                levels[at] = 0;
                inside[at] = false;
            }
        }
    }
    let whole = ((2 * radius + 1) as i128).pow(6);
    let mut scratch = vec![0i128; count];
    let mut out = Vec::with_capacity(plan.cues.len());
    let crop = |window: Vec<f64>| {
        let mut tile = Vec::with_capacity((TILE * TILE) as usize);
        for j in 0..TILE as usize {
            let row = (j + margin as usize) * side + margin as usize;
            tile.extend_from_slice(&window[row..row + TILE as usize]);
        }
        tile
    };
    let blank = || vec![0.0f64; (TILE * TILE) as usize];
    for (_, slot) in &plan.cues {
        if *slot == 0 {
            out.push([blank(), blank(), blank()]);
            continue;
        }
        let holds = |at: usize| slots[at] == *slot;
        let any = (0..count).any(holds);
        let is_outside = plan.outside == Some(*slot);
        let mut weight = blank();
        let mut distance = blank();
        let mut level = blank();
        if any {
            let mut counts: Vec<i128> =
                (0..count).map(|at| i128::from(holds(at))).collect();
            blur(&mut counts, &mut scratch, side, radius);
            let mut sums: Vec<i128> = (0..count)
                .map(|at| if holds(at) { i128::from(levels[at]) } else { 0 })
                .collect();
            blur(&mut sums, &mut scratch, side, radius);
            let weights: Vec<f64> =
                counts.iter().map(|n| *n as f64 / whole as f64).collect();
            let levelled: Vec<f64> = counts
                .iter()
                .zip(&sums)
                .map(|(n, sum)| match *n {
                    0 => 0.0,
                    n => *sum as f64 / (n as f64 * 255.0),
                })
                .collect();
            weight = crop(weights);
            level = crop(levelled);
        }
        if any || is_outside {
            // Distance in: the cells that don't hold the cue, which beyond
            // the rectangle are those that aren't the outside cue.
            let holds_it = |at: usize| match inside[at] {
                true => slots[at] == *slot,
                false => is_outside,
            };
            let mut squares: Vec<f64> = (0..count)
                .map(|at| if holds_it(at) { FAR } else { 0.0 })
                .collect();
            distance_transform(&mut squares, side);
            let mut steps: Vec<i128> = squares
                .iter()
                .map(|square| {
                    let voxels = match *square >= FAR * 0.5 {
                        true => DISTANCE_CAP,
                        false => {
                            let cells = square.sqrt() - 0.5;
                            let cells = if cells > 0.0 { cells } else { 0.0 };
                            let voxels = cells * CELL as f64;
                            if voxels < DISTANCE_CAP {
                                voxels
                            } else {
                                DISTANCE_CAP
                            }
                        }
                    };
                    (voxels * DISTANCE_STEPS).round() as i128
                })
                .collect();
            blur(&mut steps, &mut scratch, side, radius);
            let scale = whole as f64 * DISTANCE_STEPS;
            distance = crop(steps.iter().map(|sum| *sum as f64 / scale).collect());
        }
        let clamp = |mut values: Vec<f64>, range: Bound| {
            for value in &mut values {
                if *value > range.most {
                    *value = range.most;
                }
                if *value < range.least {
                    *value = range.least;
                }
            }
            values
        };
        out.push([
            clamp(weight, range_of(Reading::Weight)),
            clamp(distance, range_of(Reading::DistanceIn)),
            clamp(level, range_of(Reading::Level)),
        ]);
    }
    out
}

/// Blurs `values`, `side` × `side` of them, rows along x, by three passes of
/// a box blur of radius `radius` along each axis, summing and not dividing:
/// each cell becomes the sum of the cells within `radius` along x, then
/// along z, three times over, with 0 beyond the window.
fn blur(values: &mut [i128], scratch: &mut [i128], side: usize, radius: usize) {
    for _ in 0..3 {
        pass(values, scratch, side, radius, true);
        pass(scratch, values, side, radius, false);
    }
}

/// One pass of a box blur's sums from `from` into `to`, along x or along z.
fn pass(from: &[i128], to: &mut [i128], side: usize, radius: usize, along_x: bool) {
    let (line_step, step) = match along_x {
        true => (side, 1),
        false => (1, side),
    };
    for line in 0..side {
        let base = line * line_step;
        let at = |k: usize| base + k * step;
        let mut sum = 0i128;
        for k in 0..=radius.min(side - 1) {
            sum += from[at(k)];
        }
        for k in 0..side {
            to[at(k)] = sum;
            let add = k + radius + 1;
            if add < side {
                sum += from[at(add)];
            }
            if k >= radius {
                sum -= from[at(k - radius)];
            }
        }
    }
}

/// Turns `squares`, `side` × `side` values of 0 where a cell doesn't hold
/// the cue and [`FAR`] where it does, into each cell's squared distance, in
/// cells, to the nearest cell of 0: the exact Euclidean distance transform
/// of Felzenszwalb and Huttenlocher, along x and then along z.
fn distance_transform(squares: &mut [f64], side: usize) {
    let mut line = vec![0.0f64; side];
    let mut out = vec![0.0f64; side];
    let mut parabola = vec![0usize; side];
    let mut border = vec![0.0f64; side + 1];
    for j in 0..side {
        line.copy_from_slice(&squares[j * side..(j + 1) * side]);
        transform_line(&line, &mut out, &mut parabola, &mut border);
        squares[j * side..(j + 1) * side].copy_from_slice(&out);
    }
    for i in 0..side {
        for j in 0..side {
            line[j] = squares[j * side + i];
        }
        transform_line(&line, &mut out, &mut parabola, &mut border);
        for j in 0..side {
            squares[j * side + i] = out[j];
        }
    }
}

/// Puts in `out` the lower envelope of the parabolas of the values `line`.
fn transform_line(
    line: &[f64],
    out: &mut [f64],
    parabola: &mut [usize],
    border: &mut [f64],
) {
    let n = line.len();
    let mut k = 0usize;
    parabola[0] = 0;
    border[0] = f64::NEG_INFINITY;
    border[1] = f64::INFINITY;
    let crossing = |q: usize, p: usize| {
        ((line[q] + (q * q) as f64) - (line[p] + (p * p) as f64))
            / (2.0 * (q as f64 - p as f64))
    };
    for q in 1..n {
        let mut s = crossing(q, parabola[k]);
        while s <= border[k] {
            k -= 1;
            s = crossing(q, parabola[k]);
        }
        k += 1;
        parabola[k] = q;
        border[k] = s;
        border[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, held) in out.iter_mut().enumerate().take(n) {
        while border[k + 1] < q as f64 {
            k += 1;
        }
        let at = parabola[k];
        let apart = q as f64 - at as f64;
        *held = apart * apart + line[at];
    }
}

/// Returns the bounds, in the space of the positions a reading is read at,
/// on the reading `reading` of the cue of index `cue` over the box of
/// positions from `least` to `most`, in voxels along each axis, and on its
/// derivatives: the cells' hull, widened by Catmull-Rom's overshoot and
/// clamped to the reading's range.
pub(crate) fn bound_at(
    readings: Option<&CueReadings>,
    cue: usize,
    reading: Reading,
    least: [f64; 2],
    most: [f64; 2],
) -> BoxBound {
    let range = range_of(reading);
    let Some(readings) = readings else {
        return BoxBound::exactly(0.0);
    };
    let [low, high] = readings.grid(cue, reading).hull(least, most);
    let spread = high - low;
    let margin = OVERSHOOT * spread + ROUNDING * (low.abs() + high.abs() + spread);
    let value = Bound {
        least: low - margin,
        most: high + margin,
    }
    .within(range);
    let steepest = 0.25 * spread * (1.0 + ROUNDING);
    let component = Bound {
        least: -steepest,
        most: steepest,
    };
    BoxBound {
        value,
        gradient: [component; 2],
        slope: 0.35 * spread * (1.0 + ROUNDING),
        hessian: 0.25 * spread * (1.0 + ROUNDING),
        third: 0.15 * spread * (1.0 + ROUNDING),
    }
}

/// Puts in `terms` the Taylor coefficients, up to the order `order`, of the
/// reading `reading` of the cue of index `cue` of `readings` at the
/// position `at`, in voxels, clamped into the reading's range, with its
/// derivatives 0 where it's clamped. A map with no readings reads 0.
pub(crate) fn reading_terms(
    readings: Option<&CueReadings>,
    cue: usize,
    reading: Reading,
    at: [f64; 2],
    order: u8,
    terms: &mut [f64; MAX_TERMS],
) {
    let Some(readings) = readings else {
        *terms = [0.0; MAX_TERMS];
        return;
    };
    readings.grid(cue, reading).terms(at, order, terms);
    let range = range_of(reading);
    let value = terms[0];
    if value >= range.most {
        *terms = [0.0; MAX_TERMS];
        terms[0] = range.most;
    } else if value <= range.least || value.is_nan() {
        *terms = [0.0; MAX_TERMS];
        terms[0] = range.least;
    }
}

/// The cells of a terrain's painted maps, ready to read: the value maps'
/// cells, and each enabled cue map's cells with its readings.
///
/// Clones share their maps.
#[derive(Clone, Debug, Default)]
pub struct PaintedMaps {
    values: ValueMaps,
    cells: CueMaps,
    readings: BTreeMap<Uuid, Arc<CueReadings>>,
}

impl PaintedMaps {
    /// Returns no maps' cells: every painted map reads as unpainted.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns painted maps holding the value maps `values`, with every cue
    /// map unpainted.
    pub fn of_values(values: ValueMaps) -> Self {
        Self {
            values,
            cells: CueMaps::new(),
            readings: BTreeMap::new(),
        }
    }

    /// Returns painted maps holding the value maps `values`, the cue maps'
    /// cells `cells` and the readings `readings` worked out from some of
    /// them, which a cue map's reads as unpainted without.
    pub fn from_parts(
        values: ValueMaps,
        cells: CueMaps,
        readings: BTreeMap<Uuid, Arc<CueReadings>>,
    ) -> Self {
        Self {
            values,
            cells,
            readings,
        }
    }

    /// Returns the painted maps of `settings` holding the value maps
    /// `values` and the cue maps' cells `cues`, whose readings it works out:
    /// a cue map whose cells it isn't given is unpainted, and one the
    /// settings disable reads as unpainted everywhere and has no readings
    /// worked out.
    pub fn of_cells(
        settings: &TerrainSettings,
        values: ValueMaps,
        cues: &CueMaps,
    ) -> Self {
        let mut maps = Self::of_values(values);
        maps.cells = cues.clone();
        for map in &settings.painted_maps {
            if !matches!(map.kind, PaintedMapKind::Cues(_)) || !map.enabled {
                continue;
            }
            let cells = cues.get(map.key).cloned().unwrap_or_default();
            if let Some(readings) = CueReadings::new(settings, map.key, cells) {
                maps.readings.insert(map.key, Arc::new(readings));
            }
        }
        maps
    }

    /// Returns the value maps' cells.
    pub fn values(&self) -> &ValueMaps {
        &self.values
    }

    /// Returns the value maps' cells, to change.
    pub fn values_mut(&mut self) -> &mut ValueMaps {
        &mut self.values
    }

    /// Returns the cells of the cue map `key`, if held, whether its readings
    /// are worked out or not.
    pub fn cue_cells(&self, key: Uuid) -> Option<&Arc<CueMap>> {
        self.cells.get(key)
    }

    /// Returns the readings of the cue map `key`, if it's enabled and has
    /// been worked out.
    pub fn readings(&self, key: Uuid) -> Option<&Arc<CueReadings>> {
        self.readings.get(&key)
    }

    /// Returns the keys of the cue maps whose readings are held, sorted.
    pub fn cue_maps(&self) -> impl Iterator<Item = Uuid> + '_ {
        self.readings.keys().copied()
    }
}
