//! Input spreads
//!
//! This module samples an input on a [`Grid`] over the terrain rectangle. A
//! [`Spread`] records a histogram and the 2nd and 98th percentiles. These
//! show where samples cluster within the full range of the input.
//!
//! # The grid
//!
//! The grid has 256 × 256 equal cells over the rectangle, or along a side
//! narrower than 256 columns, one cell for each column. Cell i along a side
//! of w columns from `from` covers the columns from `from` + ⌊i·w/256⌋ up
//! to `from` + ⌊(i + 1)·w/256⌋. Each cell is sampled at one column within
//! it, picked by [`hash()`] of the cell's index, counted along x first, with
//! a seed of the grid's own. So the samples never fall in step with a noise
//! lattice, rerolling the terrain seed doesn't move them, and the same
//! settings always give the same samples.
//!
//! # A spread
//!
//! A spread's histogram has [`SPREAD_BINS`] equal bins over the input's
//! range, from its least value to its most. Bin k covers from
//! least + (most − least)·k/48, which it includes, to the next bin's start,
//! which it doesn't, except the last, which includes the range's most too.
//! Its 2 % and 98 % marks are the samples at the ranks ⌈0.02·n⌉ and
//! ⌈0.98·n⌉, counted from 1, of its n samples in ascending order.

use crate::bound::Bound;
use crate::hash::hash;

/// How many cells the grid has along each side of the terrain rectangle at
/// most.
pub const GRID_EDGE: u32 = 256;

/// The seed the grid hashes each cell's index under to pick the column it
/// samples: its own, so that no terrain seed moves the samples.
const GRID_SEED: u64 = 0x5350_5245_4144_4752;

/// How many bins a spread's histogram has.
pub const SPREAD_BINS: usize = 48;

/// The grid a spread samples over the terrain rectangle: see [the
/// module](self)'s § The grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    /// The rectangle's `from`.
    from: [i64; 2],
    /// The rectangle's width along x and along z, in columns.
    width: [u64; 2],
    /// How many cells it has along x and along z.
    cells: [u32; 2],
}

impl Grid {
    /// Returns the grid over the rectangle of columns from `from`,
    /// inclusive, to `to`, exclusive.
    pub fn new(from: [i64; 2], to: [i64; 2]) -> Self {
        Self::with_edge(from, to, GRID_EDGE)
    }

    /// Returns the grid of at most `edge` × `edge` cells over the rectangle
    /// of columns from `from`, inclusive, to `to`, exclusive, cut as the
    /// 256 × 256 grid is: a cave carver's room spread samples one of 128.
    pub fn with_edge(from: [i64; 2], to: [i64; 2], edge: u32) -> Self {
        let width = [0, 1].map(|axis| {
            let width = i128::from(to[axis]) - i128::from(from[axis]);
            u64::try_from(width.max(0)).unwrap_or(u64::MAX)
        });
        let cells = width.map(|width| match width < u64::from(edge) {
            true => width as u32,
            false => edge,
        });
        Self { from, width, cells }
    }

    /// Returns how many cells it has along x and along z.
    pub fn cells(&self) -> [u32; 2] {
        self.cells
    }

    /// Returns the column the cell `cell` samples.
    ///
    /// # Panics
    ///
    /// If there's no such cell.
    pub fn sample(&self, cell: [u32; 2]) -> [i64; 2] {
        assert!(
            cell[0] < self.cells[0] && cell[1] < self.cells[1],
            "the grid has the cell"
        );
        let index = u64::from(cell[1]) * u64::from(self.cells[0]) + u64::from(cell[0]);
        let picked = hash(GRID_SEED, index);
        let picks = [picked, hash(picked, 1u32)];
        [0, 1].map(|axis| {
            let width = u128::from(self.width[axis]);
            let cells = u128::from(self.cells[axis]);
            let start = |cell: u32| u128::from(cell) * width / cells;
            let first = start(cell[axis]);
            let span = start(cell[axis] + 1) - first;
            let offset = first + u128::from(picks[axis]) % span;
            (i128::from(self.from[axis]) + offset as i128) as i64
        })
    }

    /// Returns the column each cell samples, row by row along x, from the
    /// cell at the rectangle's `from`.
    pub fn samples(&self) -> impl Iterator<Item = [i64; 2]> + '_ {
        (0..self.cells[1])
            .flat_map(move |j| (0..self.cells[0]).map(move |i| self.sample([i, j])))
    }
}

/// Where an input's values lie over the terrain rectangle: see [the
/// module](self)'s § A spread.
#[derive(Clone, Debug, PartialEq)]
pub struct Spread {
    /// The input's range, which the histogram's bins divide.
    pub range: Bound,
    /// How many samples lie in each bin, from the range's least value up.
    pub bins: [u32; SPREAD_BINS],
    /// How many samples it has.
    pub count: u32,
    /// The samples at the ranks ⌈0.02·n⌉ and ⌈0.98·n⌉ of the n samples in
    /// ascending order, or NaN where there are none.
    pub marks: [f64; 2],
}

impl Spread {
    /// Returns the spread of `samples` over `range`. With no samples, its
    /// marks are NaN.
    ///
    /// Every sample lies within `range`, which the bounds the range comes
    /// from rule out: one beyond it fails a debug assertion, and lands in
    /// the nearer end's bin.
    pub fn of(range: Bound, mut samples: Vec<f64>) -> Self {
        let mut bins = [0; SPREAD_BINS];
        for sample in &samples {
            debug_assert!(
                range.contains(*sample),
                "the sample {sample} lies within its range {range:?}"
            );
            bins[Self::bin(range, *sample)] += 1;
        }
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let mark = |percent: usize| match (percent * n).div_ceil(100) {
            0 => f64::NAN,
            rank => samples[rank - 1],
        };
        Self {
            range,
            bins,
            count: u32::try_from(n).unwrap_or(u32::MAX),
            marks: [mark(2), mark(98)],
        }
    }

    /// Returns the spread of `samples` over `range`, as [`of`](Self::of)
    /// has it, with the 48 bins equal on a logarithmic axis: bin k starts at
    /// least·(most / least)^(k/48), through the crate's own power function.
    /// A sample below the range, a flow of 0, goes to the first bin.
    ///
    /// # Panics
    ///
    /// If the range's least isn't above 0.
    pub fn of_logarithmic(range: Bound, mut samples: Vec<f64>) -> Self {
        assert!(range.least > 0.0, "a logarithmic range starts above 0");
        let ratio = range.most / range.least;
        let start = |bin: usize| {
            range.least * crate::power::power(ratio, bin as f64 / SPREAD_BINS as f64)
        };
        let starts: Vec<f64> = (0..SPREAD_BINS).map(start).collect();
        let mut bins = [0; SPREAD_BINS];
        for sample in &samples {
            let at = starts.partition_point(|start| start <= sample);
            bins[at.saturating_sub(1)] += 1;
        }
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let mark = |percent: usize| match (percent * n).div_ceil(100) {
            0 => f64::NAN,
            rank => samples[rank - 1],
        };
        Self {
            range,
            bins,
            count: u32::try_from(n).unwrap_or(u32::MAX),
            marks: [mark(2), mark(98)],
        }
    }

    /// Returns the index of the bin of a histogram over `range` that
    /// `value` lies in.
    pub fn bin(range: Bound, value: f64) -> usize {
        let last = SPREAD_BINS - 1;
        let width = range.most - range.least;
        let start = |bin: usize| range.least + width * bin as f64 / SPREAD_BINS as f64;
        let spans = width > 0.0 && width.is_finite();
        if !spans {
            return last;
        }
        let guess = (value - range.least) / width * SPREAD_BINS as f64;
        // NaN and the far side of the range go to the nearer end.
        let mut bin = match guess >= 0.0 {
            true => (guess.floor() as usize).min(last),
            false => 0,
        };
        // The guess rounds, so it's moved to the bin whose start is the last
        // at or below the value.
        while bin > 0 && value < start(bin) {
            bin -= 1;
        }
        while bin < last && value >= start(bin + 1) {
            bin += 1;
        }
        bin
    }
}
