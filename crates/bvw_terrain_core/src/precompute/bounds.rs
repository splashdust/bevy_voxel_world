//! Hint bounds
//!
//! This module builds a min/max pyramid from the exact level-0 bounds of
//! chunk columns. Rounding outward keeps each level wide enough to cover
//! every column below it.

use bvw_world_file::precomputed_terrain::Plane;
use bvw_world_file::precomputed_terrain::hint_bounds::{
    BoundsPlane, HintBounds, HintBoundsLevel,
};
use glam::{IVec2, UVec2};

use super::TOP_LEVEL;
use bvw_world_file::part_index::ColumnsKey;

use super::region::{CHUNK, Exact, FillBounds, Job};

/// One level's chunk columns that meet the rectangle, and their exact
/// bounds over their columns within it.
struct Level {
    /// The first chunk column, in chunk-column units at the level.
    first: [i64; 2],
    /// How many along x and z.
    counts: [i64; 2],
    /// Each one's bounds, in rows along x.
    exact: Vec<Option<Exact>>,
}

impl Level {
    /// Returns the chunk columns at `level` that meet `rectangle`, with no
    /// bounds yet.
    fn over(rectangle: [[i64; 2]; 2], level: u8) -> Self {
        let span = CHUNK << level;
        let first = [0, 1].map(|axis| rectangle[0][axis].div_euclid(span));
        let counts = [0, 1].map(|axis| {
            ((rectangle[1][axis] - 1).div_euclid(span) - first[axis] + 1).max(0)
        });
        Self {
            first,
            counts,
            exact: vec![None; (counts[0] * counts[1]) as usize],
        }
    }

    /// Returns the index of the chunk column `at`, if the level holds it.
    fn index(&self, at: [i64; 2]) -> Option<usize> {
        let [i, j] = [0, 1].map(|axis| at[axis] - self.first[axis]);
        let holds = (0..self.counts[0]).contains(&i) && (0..self.counts[1]).contains(&j);
        holds.then(|| (j * self.counts[0] + i) as usize)
    }
}

/// Returns every chunk column's hint bounds, from the exact bounds of the
/// chunk columns of each level-0 region of columns, in rows along x.
pub(super) fn hint_bounds(
    job: &Job,
    level_zero: &[(ColumnsKey, &[Option<Exact>])],
) -> HintBounds {
    let mut level = Level::over(job.rectangle, 0);
    let per_side = i64::from(job.region_edge) / CHUNK;
    for (key, chunk_columns) in level_zero {
        let corner = key
            .position
            .to_array()
            .map(|along| i64::from(along) * per_side);
        for (place, exact) in chunk_columns.iter().enumerate() {
            let place = place as i64;
            let at = [corner[0] + place % per_side, corner[1] + place / per_side];
            if let (Some(exact), Some(index)) = (exact, level.index(at)) {
                level.exact[index] = Some(*exact);
            }
        }
    }
    let mut levels = vec![encode(job, &level, 0)];
    for l in 1..=TOP_LEVEL {
        let mut coarser = Level::over(job.rectangle, l);
        for j in 0..coarser.counts[1] {
            for i in 0..coarser.counts[0] {
                let at = [coarser.first[0] + i, coarser.first[1] + j];
                let mut exact: Option<Exact> = None;
                for [a, b] in [[0, 0], [1, 0], [0, 1], [1, 1]] {
                    let child = level
                        .index([at[0] * 2 + a, at[1] * 2 + b])
                        .and_then(|index| level.exact[index]);
                    if let Some(child) = child {
                        exact = Some(exact.map_or(child, |exact| exact.join(child)));
                    }
                }
                coarser.exact[(j * coarser.counts[0] + i) as usize] = exact;
            }
        }
        levels.push(encode(job, &coarser, l));
        level = coarser;
    }
    HintBounds::new(levels)
}

/// Returns the hint bounds of `level`'s chunk columns at LOD level `l`,
/// rounded outward, with the fill joined to those across the rectangle's
/// edge.
fn encode(job: &Job, level: &Level, l: u8) -> HintBoundsLevel {
    let span = CHUNK << l;
    let [from, to] = job.rectangle;
    let count = level.exact.len();
    let mut highest = Vec::with_capacity(count);
    let mut lowest = Vec::with_capacity(count);
    let mut base = Vec::with_capacity(count);
    let mut highest_water = Vec::with_capacity(count);
    let mut lowest_water = Vec::with_capacity(count);
    for (index, exact) in level.exact.iter().enumerate() {
        let index = index as i64;
        let at = [
            level.first[0] + index % level.counts[0],
            level.first[1] + index / level.counts[0],
        ];
        let inside = (0..2).all(|axis| {
            from[axis] <= at[axis] * span && (at[axis] + 1) * span <= to[axis]
        });
        let mut no_ground = false;
        let mut exact =
            exact.expect("a chunk column that meets the rectangle has a column in it");
        if !inside {
            match job.fill {
                FillBounds::Floor {
                    surface,
                    base_top,
                    sea,
                } => {
                    exact = exact.join(Exact {
                        highest: surface,
                        lowest: surface,
                        base_top,
                        highest_water: sea,
                        lowest_water: sea,
                    });
                }
                // No ground: below every height, and no water.
                FillBounds::Nothing => {
                    no_ground = true;
                    exact.base_top = i32::MIN;
                    exact.lowest_water = None;
                }
            }
        }
        let (high, low) = match no_ground {
            false => (up(exact.highest), down(exact.lowest)),
            true => (up(exact.highest), i32::MIN),
        };
        highest.push(high);
        lowest.push(low);
        base.push(exact.base_top);
        highest_water.push(exact.highest_water.map(up));
        lowest_water.push(exact.lowest_water.map(down));
    }
    let size = UVec2::new(level.counts[0] as u32, level.counts[1] as u32);
    let planes = BoundsPlane::ALL
        .into_iter()
        .map(|name| {
            let plane = match name {
                BoundsPlane::HighestSurface => Plane::present(size, highest.clone()),
                BoundsPlane::LowestSurface => Plane::present(size, lowest.clone()),
                BoundsPlane::BaseTop => Plane::present(size, base.clone()),
                BoundsPlane::HighestWaterTop => Plane::new(size, highest_water.clone()),
                BoundsPlane::LowestWaterTop => Plane::new(size, lowest_water.clone()),
                _ => Plane::new(size, vec![None; count]),
            };
            (name, plane)
        })
        .collect();
    let first = IVec2::new(level.first[0] as i32, level.first[1] as i32);
    HintBoundsLevel::new(first, size, planes)
}

/// How many steps of a kept height make a voxel.
const STEPS: i64 = 256;

/// Returns a kept height of `steps` 1/256 voxels rounded up to a whole
/// voxel.
fn up(steps: i32) -> i32 {
    -(-i64::from(steps)).div_euclid(STEPS) as i32
}

/// Returns a kept height of `steps` 1/256 voxels rounded down to a whole
/// voxel.
fn down(steps: i32) -> i32 {
    i64::from(steps).div_euclid(STEPS) as i32
}
