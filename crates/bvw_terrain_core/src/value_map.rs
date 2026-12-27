//! Value maps
//!
//! This module reads painted values for curves across the terrain.
//! [`ValueMap`] stores cells decoded from `bvw:value-cells` by region and a
//! min/max pyramid. [`ValueMaps`] indexes the maps by key.
//!
//! A cell stores a 16-bit integer from 0 to 65,535 for a value from 0 to 1.
//! Zero means unpainted. Cell `(i, j)` covers eight columns per axis from
//! `(8i, 8j)` at LOD level 3. Its value lies at the centre, `(8i + 4, 8j +
//! 4)`.
//!
//! # Within the terrain rectangle
//!
//! A cell that the terrain rectangle doesn't meet counts as 0, however it
//! was painted, and a column beyond the rectangle reads 0. So the cells
//! are kept whatever the rectangle, and shrinking it leaves the cells
//! outside unused, where growing it back brings them back.
//!
//! # The reading
//!
//! A column (x, z) reads a value map at its centre, (x + 0.5, z + 0.5), by
//! the uniform cubic B-spline along each axis over the cells. Along x, with
//! u = (x + 0.5 − 4) / 8, k = ⌊u⌋ and f = u − k, the cells k − 1 to k + 2
//! weigh (1 − f)³/6, (3f³ − 6f² + 4)/6, (−3f³ + 3f² + 3f + 1)/6 and f³/6;
//! along z likewise, and the reading is the sum of each cell's value times
//! its two weights. A column's centre lies at f = (2m + 1)/16 for its place
//! m = (x − 4) mod 8 within its cell, so each weight, and each of its
//! derivatives, is a whole number over 24,576, 6 · 16³. The reading's sum
//! over the 16 cells, and each of its derivatives', is so a whole number of
//! steps, worked out exactly in integers, and divided once:
//!
//! - a reading is Σ cᵢⱼ·wᵢ·wⱼ / (24,576² · 65,535), with cᵢⱼ the cells'
//!   16 bits, which lies within 0..1 with no clamp, since it's one correctly
//!   rounded quotient of a sum within 0 and its denominator;
//! - its Taylor coefficient of xᵃzᵇ is the same sum over the weights' a-th
//!   and b-th derivatives, over the same denominator times 8ᵃ⁺ᵇ · a! · b!.
//!   So its gradient and its second derivatives, which a noise field with
//!   slope smoothing takes of everything inside it, are exact to the last
//!   rounding, and the same bits whatever order they're carried to.
//!
//! The B-spline never passes its cells' values: a single cell painted at 1
//! among unpainted ones reads at most 4/9, and a hard painted edge reads as
//! a ramp about 3 cells, 24 voxels, wide. It's C², so its gradient is
//! continuous, and stays within its cells' hull.
//!
//! # Its bound over a box
//!
//! [`ValueMap::bound`] bounds a value map over a box of columns from the
//! least and the most of the cells whose B-spline reaches the box: the
//! cells from k − 1 at the box's least column to k + 2 at its most, along
//! each axis, and 0 where they reach past the cells the rectangle meets, or
//! the box past the rectangle. A B-spline stays within its cells' hull, so
//! that needs no widening. They're read from a min/max pyramid of the
//! cells, whose level ℓ holds the least and the most cell of each block of
//! 2^ℓ × 2^ℓ cells: from the finest level at which those cells span at most
//! 4 blocks along each axis, so a bound costs at most 16 reads at any size.
//! Its gradient and higher derivatives are bounded by the spread of those
//! cells, R: a B-spline's derivative along an axis is a lower B-spline of
//! its cells' differences over 8, so each component of its gradient lies
//! within ±R/8, and its second and third derivatives' norms are less than
//! R/16 and R/32.
//!
//! The pyramid is kept a block of 64 × 64 cells at a time, so a change of a
//! region of cells works out again only the blocks it touches and the
//! levels above them.
//!
//! # Its spread
//!
//! [`spread`] gives where a value map's readings lie over the terrain
//! rectangle, over 0..1, on the same grid as a noise field's spread.

use std::collections::BTreeMap;
use std::sync::Arc;

use bvw_world_file::painted_maps::{self, ValueCells};
use bvw_world_file::part_index::ColumnsKey;
use glam::UVec2;
use uuid::Uuid;

use crate::bound::{Bound, BoxBound};
use crate::noise::sealed::FromTerms;
use crate::noise::taylor::{MAX_TERMS, index};
use crate::noise::{ColumnBox, FieldJet};
use crate::spread::{Grid, Spread};

/// The columns a cell spans along each axis: a cell of LOD level 3.
pub const CELL: i64 = 8;

/// The most a cell holds: 65,535 is 1.
pub const MOST: u16 = u16::MAX;

/// How many cells a block of the pyramid spans along each axis, as a power
/// of two.
const BLOCK_LEVEL: u8 = 6;

/// How many cells a block spans along each axis.
const BLOCK: i64 = 1 << BLOCK_LEVEL;

/// The highest level of the pyramid: blocks of 2⁴⁰ cells, past any column
/// an `i32` holds.
const TOP_LEVEL: u8 = 40;

/// How many blocks of a level a bound reads along each axis, at most.
const BLOCKS_READ: i64 = 4;

/// The denominator of a weight: 6 · 16³.
const WEIGHT: i64 = 24_576;

/// Each weight's and each of its derivatives', in 24,576ths, by the order
/// of the derivative, the column's place m within its cell, and the cell
/// from k − 1 to k + 2. With n = 2m + 1 and f = n/16: (1 − f)³/6,
/// (3f³ − 6f² + 4)/6, (−3f³ + 3f² + 3f + 1)/6 and f³/6, and their
/// derivatives along f.
const WEIGHTS: [[[i64; 4]; 8]; 4] = weights();

/// Works out [`WEIGHTS`].
const fn weights() -> [[[i64; 4]; 8]; 4] {
    let mut weights = [[[0; 4]; 8]; 4];
    let mut m = 0;
    while m < 8 {
        let n = 2 * m as i64 + 1;
        let o = 16 - n;
        weights[0][m] = [
            o * o * o,
            3 * n * n * n - 96 * n * n + 16_384,
            -3 * n * n * n + 48 * n * n + 768 * n + 4_096,
            n * n * n,
        ];
        weights[1][m] = [
            -48 * o * o,
            144 * n * n - 3_072 * n,
            -144 * n * n + 1_536 * n + 12_288,
            48 * n * n,
        ];
        weights[2][m] = [
            1_536 * o,
            4_608 * n - 49_152,
            -4_608 * n + 24_576,
            1_536 * n,
        ];
        weights[3][m] = [-WEIGHT, 3 * WEIGHT, -3 * WEIGHT, WEIGHT];
        m += 1;
    }
    weights
}

const _: () = {
    let mut m = 0;
    while m < 8 {
        let w = WEIGHTS[0][m];
        assert!(w[0] + w[1] + w[2] + w[3] == WEIGHT, "the weights sum to 1");
        let mut order = 1;
        while order < 4 {
            let d = WEIGHTS[order][m];
            assert!(d[0] + d[1] + d[2] + d[3] == 0, "their derivatives to 0");
            order += 1;
        }
        m += 1;
    }
};

/// Each Taylor coefficient's denominator, by the powers a of x and b of z:
/// 24,576² · 65,535 · 8ᵃ⁺ᵇ · a! · b!, exact in an `f64`.
const DENOMINATORS: [[f64; 4]; 4] = denominators();

/// Works out [`DENOMINATORS`].
const fn denominators() -> [[f64; 4]; 4] {
    const FACTORIALS: [i64; 4] = [1, 1, 2, 6];
    let mut denominators = [[0.0; 4]; 4];
    let mut a = 0;
    while a < 4 {
        let mut b = 0;
        while b < 4 {
            let whole = WEIGHT * WEIGHT * MOST as i64 * FACTORIALS[a] * FACTORIALS[b];
            let eights = 1i64 << (3 * (a + b));
            // The whole number is below 2⁵³, and a power of two scales it
            // exactly.
            denominators[a][b] = whole as f64 * eights as f64;
            b += 1;
        }
        a += 1;
    }
    denominators
}

/// The cells of one value map, kept whatever the terrain rectangle, with a
/// min/max pyramid of them: see [the module](self).
///
/// Clones share their blocks until a change touches one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValueMap {
    /// The blocks of 64 × 64 cells holding a painted cell, by their place:
    /// a block's first cell is its place times 64. Every other cell is 0.
    blocks: BTreeMap<[i64; 2], Arc<Block>>,
    /// The levels of the pyramid above a block's, from
    /// [`BLOCK_LEVEL`] + 1 to [`TOP_LEVEL`], by level and place: the least
    /// and the most cell of each block of them holding a painted cell.
    upper: BTreeMap<(u8, [i64; 2]), [u16; 2]>,
}

/// A block of 64 × 64 cells, rows along x, with its levels of the pyramid.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Block {
    cells: Box<[u16]>,
    /// Levels 1 to 6: the least and the most of each block of 2^ℓ × 2^ℓ
    /// cells, rows along x.
    levels: Vec<Box<[[u16; 2]]>>,
}

impl Block {
    /// Returns a block of unpainted cells.
    fn unpainted() -> Self {
        let cells = (BLOCK * BLOCK) as usize;
        Self {
            cells: vec![0; cells].into_boxed_slice(),
            levels: (1..=BLOCK_LEVEL)
                .map(|level| {
                    let side = (BLOCK >> level) as usize;
                    vec![[0; 2]; side * side].into_boxed_slice()
                })
                .collect(),
        }
    }

    /// Works its levels of the pyramid out from its cells.
    fn work_out_levels(&mut self) {
        for level in 1..=BLOCK_LEVEL {
            let side = (BLOCK >> level) as usize;
            let finer = side * 2;
            for j in 0..side {
                for i in 0..side {
                    let mut least = MOST;
                    let mut most = 0;
                    for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let at = (2 * j + dj) * finer + 2 * i + di;
                        let [l, m] = match level {
                            1 => [self.cells[at]; 2],
                            _ => self.levels[usize::from(level) - 2][at],
                        };
                        least = least.min(l);
                        most = most.max(m);
                    }
                    self.levels[usize::from(level) - 1][j * side + i] = [least, most];
                }
            }
        }
    }

    /// Returns the least and the most of its cells.
    fn whole(&self) -> [u16; 2] {
        self.levels[usize::from(BLOCK_LEVEL) - 1][0]
    }
}

/// The cells the terrain rectangle meets, from and to along each axis,
/// both included, and the rectangle itself, from inclusive and to
/// exclusive: what a value map reads within, with every cell outside 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Within {
    /// The terrain rectangle's `from` and `to`, in columns.
    pub rectangle: [[i64; 2]; 2],
    /// The least and the most cell the rectangle meets along x and along z,
    /// or none where it's empty.
    cells: Option<[[i64; 2]; 2]>,
}

impl Within {
    /// Returns what a value map reads within the terrain rectangle from
    /// `from`, inclusive, to `to`, exclusive.
    pub fn new(from: [i64; 2], to: [i64; 2]) -> Self {
        let empty = (0..2).any(|axis| from[axis] >= to[axis]);
        let cells = (!empty).then(|| {
            [
                [0, 1].map(|axis| from[axis].div_euclid(CELL)),
                [0, 1].map(|axis| (to[axis] - 1).div_euclid(CELL)),
            ]
        });
        Self {
            rectangle: [from, to],
            cells,
        }
    }

    /// Returns whether `column` lies within the rectangle.
    pub fn contains(&self, column: [i64; 2]) -> bool {
        let [from, to] = self.rectangle;
        (0..2).all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
    }

    /// Returns the least and the most cell, along x and along z, that the
    /// columns from `least` to `most`, both included, read within the
    /// rectangle, and whether any column of them or any cell they reach
    /// lies past it, and so reads or counts 0. None where no column of them
    /// lies within the rectangle.
    pub fn reach(
        &self,
        least: [i64; 2],
        most: [i64; 2],
    ) -> Option<([[i64; 2]; 2], bool)> {
        let [from, to] = self.rectangle;
        let meets = (0..2).all(|axis| least[axis] < to[axis] && from[axis] <= most[axis]);
        let cells = self.cells.filter(|_| meets)?;
        let mut past = false;
        let mut reach = [[0; 2]; 2];
        for axis in 0..2 {
            let clipped = [least[axis].max(from[axis]), most[axis].min(to[axis] - 1)];
            past |= clipped[0] != least[axis] || clipped[1] != most[axis];
            // The cells the B-spline reaches the clipped columns from.
            let ends = [first_cell(clipped[0]).0, first_cell(clipped[1]).0 + 3];
            let [cells_least, cells_most] = [cells[0][axis], cells[1][axis]];
            past |= ends[0] < cells_least || ends[1] > cells_most;
            reach[0][axis] = ends[0].max(cells_least);
            reach[1][axis] = ends[1].min(cells_most);
        }
        Some((reach, past))
    }

    /// Returns the least and the most cell the rectangle meets along x and
    /// along z, or none where it's empty.
    pub fn cell_range(&self) -> Option<[[i64; 2]; 2]> {
        self.cells
    }

    /// Returns whether the rectangle meets `cell`.
    pub fn meets(&self, cell: [i64; 2]) -> bool {
        self.cells.is_some_and(|[least, most]| {
            (0..2).all(|axis| least[axis] <= cell[axis] && cell[axis] <= most[axis])
        })
    }
}

/// Returns the cell whose B-spline weights a column's reading starts from,
/// k − 1, and the column's place m within its cell k, along one axis.
fn first_cell(column: i64) -> (i64, usize) {
    let from_centre = column - CELL / 2;
    (
        from_centre.div_euclid(CELL) - 1,
        from_centre.rem_euclid(CELL) as usize,
    )
}

impl ValueMap {
    /// Returns a map with no painted cell.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the map of `regions`' cells, each a region of columns at LOD
    /// level 3 as a value map's section holds it: see
    /// [`set_region`](Self::set_region).
    pub fn of_regions<'a>(
        regions: impl IntoIterator<Item = (ColumnsKey, &'a ValueCells)>,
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

    /// Returns the 16 bits of `cell`, whether the rectangle meets it or not.
    pub fn cell(&self, cell: [i64; 2]) -> u16 {
        let block = cell.map(|along| along.div_euclid(BLOCK));
        match self.blocks.get(&block) {
            Some(held) => held.cells[local(cell)],
            None => 0,
        }
    }

    /// Puts `cells`, the cells of the region of columns `key` at LOD level
    /// 3, in the map, in the place of those it held there, and works out
    /// again the blocks of the pyramid they touch. Returns the least and the
    /// most cell, along x and along z, among those whose value changed, or
    /// none where none did.
    ///
    /// The region's cells are `cells.region_edge()` a side, from the cell
    /// `key.position · region_edge / 8`. A region at another level, which a
    /// value map's section never holds, changes nothing.
    pub fn set_region(
        &mut self,
        key: ColumnsKey,
        cells: &ValueCells,
    ) -> Option<[[i64; 2]; 2]> {
        self.write_region(key, cells.region_edge(), |i, j| {
            cells.value(UVec2::new(i, j))
        })
    }

    /// Unpaints every cell of the region of columns `key` at LOD level 3,
    /// in a file whose level-0 regions span `region_edge` voxels, as
    /// [`set_region`](Self::set_region) with unpainted cells does.
    pub fn unpaint_region(
        &mut self,
        key: ColumnsKey,
        region_edge: u32,
    ) -> Option<[[i64; 2]; 2]> {
        self.write_region(key, region_edge, |_, _| 0)
    }

    /// Writes the value `value` gives each cell (i, j) of the region of
    /// columns `key`, `edge` cells a side, as
    /// [`set_region`](Self::set_region) says.
    fn write_region(
        &mut self,
        key: ColumnsKey,
        edge: u32,
        value: impl Fn(u32, u32) -> u16,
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
                let value = value(i, j);
                if self.cell(cell) == value {
                    continue;
                }
                let place = cell.map(|along| along.div_euclid(BLOCK));
                let block = self
                    .blocks
                    .entry(place)
                    .or_insert_with(|| Arc::new(Block::unpainted()));
                Arc::make_mut(block).cells[local(cell)] = value;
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
            self.work_out_block(place);
        }
        changed
    }

    /// Works out again the pyramid's levels of the block at `place`, and
    /// the levels above it, dropping the block where its cells are all 0.
    fn work_out_block(&mut self, place: [i64; 2]) {
        if let Some(block) = self.blocks.get_mut(&place) {
            let block = Arc::make_mut(block);
            block.work_out_levels();
            if block.whole()[1] == 0 {
                self.blocks.remove(&place);
            }
        }
        let mut at = place;
        for level in BLOCK_LEVEL + 1..=TOP_LEVEL {
            at = at.map(|along| along >> 1);
            let mut least = MOST;
            let mut most = 0;
            let mut any = false;
            for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let child = [2 * at[0] + di, 2 * at[1] + dj];
                let held = match level - 1 {
                    BLOCK_LEVEL => self.blocks.get(&child).map(|block| block.whole()),
                    finer => self.upper.get(&(finer, child)).copied(),
                };
                let [l, m] = held.unwrap_or([0, 0]);
                any |= held.is_some();
                least = least.min(l);
                most = most.max(m);
            }
            match any {
                true => self.upper.insert((level, at), [least, most]),
                false => self.upper.remove(&(level, at)),
            };
        }
    }

    /// Returns the least and the most cell of the block at `place` of the
    /// pyramid's level `level`: 0 for a block holding no painted cell.
    fn level_entry(&self, level: u8, place: [i64; 2]) -> [u16; 2] {
        match level {
            0 => [self.cell(place); 2],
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
                    None => [0, 0],
                }
            }
            _ => self.upper.get(&(level, place)).copied().unwrap_or([0, 0]),
        }
    }

    /// Returns the least and the most of the cells from `least` to `most`,
    /// both included, along x and along z, read from blocks of the pyramid
    /// that hold them: from the finest level at which they span at most
    /// four blocks along each axis.
    fn least_and_most(&self, least: [i64; 2], most: [i64; 2]) -> [u16; 2] {
        let mut level = 0;
        while level < TOP_LEVEL
            && (0..2)
                .any(|axis| (most[axis] >> level) - (least[axis] >> level) >= BLOCKS_READ)
        {
            level += 1;
        }
        let spans = (0..2)
            .any(|axis| (most[axis] >> level) - (least[axis] >> level) >= BLOCKS_READ);
        let mut found = [MOST, 0];
        let mut join = |[l, m]: [u16; 2]| {
            found = [found[0].min(l), found[1].max(m)];
        };
        if spans {
            // Past the pyramid's top: every block, and the unpainted cells
            // between them.
            join([0, 0]);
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

    /// Calls `visit` with each painted cell from `least` to `most`, both
    /// included, along x and along z, and its value: the same cells always
    /// in the same order.
    pub fn painted_cells(
        &self,
        least: [i64; 2],
        most: [i64; 2],
        visit: &mut dyn FnMut([i64; 2], u16),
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
                    let value = block.cells[(j * BLOCK + i) as usize];
                    if value != 0 {
                        visit([origin[0] + i, origin[1] + j], value);
                    }
                }
            }
        }
    }

    /// Returns the reading at the centre of `column` within `within`,
    /// carrying the derivatives `J` carries: 0 beyond the rectangle.
    pub fn reading<J: FieldJet>(&self, within: &Within, column: [i64; 2]) -> J {
        let mut terms = [0.0; MAX_TERMS];
        self.terms(within, column, <J as FromTerms>::ORDER, &mut terms);
        J::from_terms(&terms)
    }

    /// Puts the reading's Taylor coefficients at the centre of `column`
    /// within `within`, up to the order `order`, in `terms`, by the order
    /// of [`taylor`](crate::noise::taylor), and 0 in the rest: all 0
    /// beyond the rectangle.
    pub(crate) fn terms(
        &self,
        within: &Within,
        column: [i64; 2],
        order: u8,
        terms: &mut [f64; MAX_TERMS],
    ) {
        *terms = [0.0; MAX_TERMS];
        if !within.contains(column) || self.blocks.is_empty() {
            return;
        }
        let (first, places) = {
            let along = [first_cell(column[0]), first_cell(column[1])];
            ([along[0].0, along[1].0], [along[0].1, along[1].1])
        };
        let mut cells = [[0i64; 4]; 4];
        let mut last: Option<([i64; 2], Option<&Block>)> = None;
        for (j, row) in cells.iter_mut().enumerate() {
            for (i, cell) in row.iter_mut().enumerate() {
                let at = [first[0] + i as i64, first[1] + j as i64];
                if !within.meets(at) {
                    continue;
                }
                let place = at.map(|along| along.div_euclid(BLOCK));
                let block = match last {
                    Some((held, block)) if held == place => block,
                    _ => {
                        let block = self.blocks.get(&place).map(|block| &**block);
                        last = Some((place, block));
                        block
                    }
                };
                *cell = block.map_or(0, |block| i64::from(block.cells[local(at)]));
            }
        }
        let order = order.min(crate::noise::taylor::MAX_ORDER);
        for a in 0..=order.min(3) {
            for b in 0..=(order - a).min(3) {
                let along_x = &WEIGHTS[usize::from(a)][places[0]];
                let along_z = &WEIGHTS[usize::from(b)][places[1]];
                let mut sum = 0i64;
                for (row, wz) in cells.iter().zip(along_z) {
                    let mut across = 0i64;
                    for (cell, wx) in row.iter().zip(along_x) {
                        across += cell * wx;
                    }
                    sum += across * wz;
                }
                let at = index(a, b);
                if at < MAX_TERMS {
                    // The sum is below 2⁵³ in size, so exact as an `f64`,
                    // and the quotient is rounded once.
                    terms[at] = sum as f64 / DENOMINATORS[usize::from(a)][usize::from(b)];
                }
            }
        }
    }

    /// Returns the bounds over `columns` on the map's reading within
    /// `within` and on its derivatives: see [the module](self)'s § Its
    /// bound over a box.
    pub fn bound(&self, within: &Within, columns: ColumnBox) -> BoxBound {
        let Some(([least, most], past)) =
            within.reach(columns.least.map(i64::from), columns.most.map(i64::from))
        else {
            return BoxBound::exactly(0.0);
        };
        let [mut low, high] = self.least_and_most(least, most);
        if past {
            low = 0;
        }
        let value = Bound {
            least: f64::from(low) / f64::from(MOST),
            most: f64::from(high) / f64::from(MOST),
        };
        let spread = f64::from(high - low);
        // Each rounded once, from a real number at least the exact one.
        let steepest = spread / (f64::from(MOST) * 8.0);
        let gradient = Bound {
            least: -steepest,
            most: steepest,
        };
        BoxBound {
            value,
            gradient: [gradient; 2],
            // At least √2 times a component's most, and the norms' bounds
            // above R/16 and R/32.
            slope: steepest * 1.5,
            hessian: steepest,
            third: steepest,
        }
    }
}

/// Returns `cell`'s place among its block's cells, rows along x.
fn local(cell: [i64; 2]) -> usize {
    let [i, j] = cell.map(|along| along.rem_euclid(BLOCK));
    (j * BLOCK + i) as usize
}

/// The cells of a terrain's value maps, by key: each held whatever the
/// settings, which say which maps are enabled and what follows them.
///
/// Clones share their maps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValueMaps {
    maps: BTreeMap<Uuid, Arc<ValueMap>>,
}

impl ValueMaps {
    /// Returns no maps' cells.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cells of the value map `key`, if held.
    pub fn get(&self, key: Uuid) -> Option<&Arc<ValueMap>> {
        self.maps.get(&key)
    }

    /// Holds `map` as the cells of the value map `key`, in the place of any
    /// held.
    pub fn insert(&mut self, key: Uuid, map: Arc<ValueMap>) {
        self.maps.insert(key, map);
    }

    /// Stops holding the cells of the value map `key`.
    pub fn remove(&mut self, key: Uuid) {
        self.maps.remove(&key);
    }

    /// Returns the keys of the maps held, sorted.
    pub fn keys(&self) -> impl Iterator<Item = Uuid> + '_ {
        self.maps.keys().copied()
    }
}

/// Returns the [`Spread`] of the value map `map`'s readings within
/// `within`, the terrain rectangle, over 0..1, sampled on the same
/// [`Grid`] over the rectangle as a noise field's: each sample the reading
/// of the column the grid picks in its cell. A rectangle with no column
/// gives no samples.
pub fn spread(map: &ValueMap, within: &Within) -> Spread {
    let [from, to] = within.rectangle;
    let empty = (0..2).any(|axis| from[axis] >= to[axis]);
    let samples = match empty {
        true => Vec::new(),
        false => Grid::new(from, to)
            .samples()
            .map(|column| map.reading::<f64>(within, column))
            .collect(),
    };
    Spread::of(
        Bound {
            least: 0.0,
            most: 1.0,
        },
        samples,
    )
}
