//! Bounds on rivers and lakes
//!
//! This module builds a min/max pyramid when the water pass finishes. Level k
//! holds extrema for blocks of `2^k × 2^k` columns aligned to the first
//! column and clipped to the rectangle.
//!
//! A query joins blocks at the finest level where the box touches at most two
//! blocks on each axis. The result covers the box and can include
//! neighbouring columns.
//!
//! It bounds the change to the surface, the water levels, the depth of
//! river and lake water apart from the sea's, which stale water's bounds
//! read, and the inputs of material rules: water depth, distance to water,
//! height above water and flow.

use super::{LAKE, NO_WATER, RIVER, Solved};
use crate::bound::Bound;
use crate::column::fixed;

/// The least and the greatest of a value over some columns, in the steps
/// it's kept in, or empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    least: i64,
    most: i64,
}

impl Span {
    const EMPTY: Self = Self {
        least: i64::MAX,
        most: i64::MIN,
    };

    fn of(value: i64) -> Self {
        Self {
            least: value,
            most: value,
        }
    }

    fn join(self, other: Self) -> Self {
        Self {
            least: self.least.min(other.least),
            most: self.most.max(other.most),
        }
    }

    fn bound(self, step: f64) -> Option<Bound> {
        (self.least <= self.most).then_some(Bound {
            least: self.least as f64 * step,
            most: self.most as f64 * step,
        })
    }
}

/// What a block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cell {
    change: Span,
    /// The water levels of its wet columns.
    water: Span,
    /// Whether any column is dry.
    dry: bool,
    /// The depth of its wet lake and river columns.
    fresh: Span,
    /// Water depth, 0 where a column is dry.
    depth: Span,
    /// Distance to water, in thirds of a voxel.
    distance: Span,
    /// Height above water, over the columns that have one.
    above: Span,
    flow: Span,
}

impl Cell {
    const EMPTY: Self = Self {
        change: Span::EMPTY,
        water: Span::EMPTY,
        dry: false,
        fresh: Span::EMPTY,
        depth: Span::EMPTY,
        distance: Span::EMPTY,
        above: Span::EMPTY,
        flow: Span::EMPTY,
    };

    fn join(self, other: Self) -> Self {
        Self {
            change: self.change.join(other.change),
            water: self.water.join(other.water),
            dry: self.dry || other.dry,
            fresh: self.fresh.join(other.fresh),
            depth: self.depth.join(other.depth),
            distance: self.distance.join(other.distance),
            above: self.above.join(other.above),
            flow: self.flow.join(other.flow),
        }
    }
}

/// What a box of columns holds of the pass's results, bounded: see
/// [`Pyramid::bounds`]. Heights are in voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// The change to the surface.
    pub change: Bound,
    /// The water levels of the wet columns, or none where every column is
    /// dry. The highest water top is its greatest, and the lowest water
    /// top its least, where no column is dry.
    pub water_levels: Option<Bound>,
    /// Whether any column of the box may be dry.
    pub any_dry: bool,
    /// The depth of the water of river and lake columns, the sea's apart,
    /// or none where there's none.
    pub fresh_depth: Option<Bound>,
    /// Water depth, as rules read it: 0 where a column is dry.
    pub water_depth: Bound,
    /// Distance to water in voxels, 8⅓ beyond the cap.
    pub distance_to_water: Bound,
    /// Height above water, or none where no column has one.
    pub height_above_water: Option<Bound>,
    /// Flow.
    pub flow: Bound,
}

/// Bounds the results of the rivers and lakes pass over a box of columns.
/// Each level stores the least and greatest values for successively larger
/// squares, so a query needs to combine at most four squares.
#[derive(Clone, Debug)]
pub struct Pyramid {
    from: [i64; 2],
    size: [usize; 2],
    /// Level 1 up, each half the size of the one below, rounded up.
    levels: Vec<(Vec<Cell>, [usize; 2])>,
    /// Level 0, read from the pass's results as they were left.
    columns: Vec<Cell>,
}

impl Pyramid {
    /// Builds the pyramid of `solved` over the rectangle's columns from
    /// `from`, `size` across, whose surface before the pass was `before`.
    ///
    /// # Panics
    ///
    /// If `before` doesn't hold a surface per column.
    pub fn build(
        from: [i64; 2],
        size: [usize; 2],
        before: &[i32],
        solved: &Solved,
    ) -> Self {
        let n = size[0] * size[1];
        assert_eq!(before.len(), n, "a surface per column");
        Self::from_surfaces(from, size, &solved.change, &solved.water, |i| {
            i64::from(before[i]) + i64::from(solved.change[i])
        })
    }

    pub(crate) fn from_finished(
        from: [i64; 2],
        size: [usize; 2],
        surface: &[i32],
        change: &[i32],
        water: &super::Water,
    ) -> Self {
        Self::from_surfaces(from, size, change, water, |i| i64::from(surface[i]))
    }

    fn from_surfaces(
        from: [i64; 2],
        size: [usize; 2],
        change: &[i32],
        water: &super::Water,
        surface: impl Fn(usize) -> i64,
    ) -> Self {
        let columns: Vec<Cell> = (0..size[0] * size[1])
            .map(|i| {
                let surface = surface(i);
                let wet = water.distance[i] == 0 && water.level[i] != NO_WATER;
                let level = i64::from(water.level[i]);
                let near = water.level[i] != NO_WATER
                    && water.distance[i] <= fixed::DISTANCE_TO_WATER_CAP;
                let depth = if wet { level - surface } else { 0 };
                Cell {
                    change: Span::of(i64::from(change[i])),
                    water: if wet { Span::of(level) } else { Span::EMPTY },
                    dry: !wet,
                    fresh: if wet && matches!(water.kind[i], LAKE | RIVER) {
                        Span::of(level - surface)
                    } else {
                        Span::EMPTY
                    },
                    depth: Span::of(depth),
                    distance: Span::of(i64::from(water.distance[i])),
                    above: if near {
                        Span::of(surface - level)
                    } else {
                        Span::EMPTY
                    },
                    flow: Span::of(i64::from(water.flow[i])),
                }
            })
            .collect();
        let mut levels: Vec<(Vec<Cell>, [usize; 2])> = Vec::new();
        loop {
            let (cells, [w, h]) = match levels.last() {
                Some((cells, size)) => (cells.as_slice(), *size),
                None => (columns.as_slice(), size),
            };
            if w <= 1 && h <= 1 {
                break;
            }
            let up = [w.div_ceil(2), h.div_ceil(2)];
            let mut joined = vec![Cell::EMPTY; up[0] * up[1]];
            for z in 0..h {
                for x in 0..w {
                    let at = (z / 2) * up[0] + x / 2;
                    joined[at] = joined[at].join(cells[z * w + x]);
                }
            }
            levels.push((joined, up));
        }
        Self {
            from,
            size,
            levels,
            columns,
        }
    }

    /// Returns bounds on the pass's results over the columns from `least`
    /// to `most`, both included, clipped to the rectangle, or none where
    /// the box holds none of its columns.
    pub fn bounds(&self, least: [i64; 2], most: [i64; 2]) -> Option<Bounds> {
        let lo = [0, 1].map(|axis| (least[axis] - self.from[axis]).max(0));
        let hi = [0, 1]
            .map(|axis| (most[axis] - self.from[axis]).min(self.size[axis] as i64 - 1));
        if (0..2).any(|axis| lo[axis] > hi[axis]) {
            return None;
        }
        let extent = (0..2).map(|axis| hi[axis] - lo[axis] + 1).max()?;
        let mut k = 0;
        while (1i64 << k) < extent {
            k += 1;
        }
        let mut joined = Cell::EMPTY;
        for z in (lo[1] >> k)..=(hi[1] >> k) {
            for x in (lo[0] >> k)..=(hi[0] >> k) {
                let cell = match k {
                    0 => self.columns[z as usize * self.size[0] + x as usize],
                    k => {
                        let (cells, size) = &self.levels[k as usize - 1];
                        cells[z as usize * size[0] + x as usize]
                    }
                };
                joined = joined.join(cell);
            }
        }
        let height = fixed::HEIGHT;
        let exact =
            |span: Span, step: f64| span.bound(step).expect("a box holds a column");
        Some(Bounds {
            change: exact(joined.change, height),
            water_levels: joined.water.bound(height),
            any_dry: joined.dry,
            fresh_depth: joined.fresh.bound(height),
            water_depth: exact(joined.depth, height),
            distance_to_water: Bound {
                least: fixed::distance_to_water(joined.distance.least as i32),
                most: fixed::distance_to_water(joined.distance.most as i32),
            },
            height_above_water: joined.above.bound(height),
            flow: exact(joined.flow, fixed::FLOW),
        })
    }
}
