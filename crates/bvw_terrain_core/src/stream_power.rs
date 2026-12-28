//! Stream power erosion
//!
//! This module cuts valleys into the surface below an erosion step. It uses
//! the implicit solver of Braun and Willett for the stream power law with `n
//! = 1` on a grid anchored to the terrain rectangle. The terrain precompute
//! runs the solver over the whole grid and keeps the height change at each
//! node for individual columns to read.
//!
//! # The nodes
//!
//! A [`NodeGrid`] anchors node (a, b) to the column
//! (x₀ + a·spacing, z₀ + b·spacing), where (x₀, z₀) is the rectangle's
//! `from`, for a from 0 to ceil(width / spacing) and b likewise, so the
//! grid covers the rectangle and its last nodes lie at or past its `to`. A
//! node's column is rounded down to a whole column where the spacing isn't
//! whole, since the stack is worked out at whole columns.
//!
//! # The solver
//!
//! [`solve`] runs the step's steps over the nodes' starting heights, each
//! in this order, in fixed orders that never depend on threads:
//!
//! 1. **The flood.** A priority flood from every outlet over a copy of the
//!    heights, through 8 neighbours, raises each node it reaches to at
//!    least the height it was reached from plus [`FLOOD_RISE`], so every
//!    node drains to an outlet. Its queue orders nodes by height, then by
//!    position, lower z and then lower x. Its visiting order is kept.
//! 2. **Receivers.** Each node that isn't an outlet drains to the
//!    neighbour of the steepest descent on the flooded heights, the drop
//!    over the distance, the spacing or the spacing times √2 diagonally,
//!    in the order of [`NEIGHBOURS`]: only a strictly steeper one replaces
//!    one found before. A node with no lower neighbour, which only heights
//!    too large for the flood's rise or NaN leave, has no receiver: it
//!    passes on no area and isn't incised.
//! 3. **Drainage area.** Each node starts with spacing², and in reverse
//!    visiting order adds its area to its receiver's.
//! 4. **Incision**, in visiting order, on the real heights. Each node that
//!    isn't an outlet first rises by Δt times its uplift rate. It isn't
//!    incised when it lies in a depression, its flooded height more than
//!    [`DEPRESSION`] above its own, or when its receiver isn't lower than
//!    it. Otherwise, with f = Δt·k·Aᵐ / d, d the distance to its receiver,
//!    its height becomes (h + f·h_r) / (1 + f), with h_r its receiver's
//!    height, already updated. Aᵐ is `sqrt` where m is 0.5, and [`power`]
//!    otherwise.
//! 5. **Diffusion.** With c = Δt·D / spacing², held at [`DIFFUSION_CAP`]
//!    where it's more, every node off the grid's edge that isn't an outlet
//!    gains c times the sum of its 4 face neighbours less 4 times itself,
//!    from the heights before diffusion. With D at 0 it changes nothing.
//!
//! A node is an outlet when it lies on the grid's edge, or when its
//! starting height is at or below the sea level. Outlets keep their
//! heights. A node's uplift rate is the uplift times
//! (h₀ − sea) / (h_max − sea), where h₀ is its starting height and h_max
//! the highest node's: 0 at or below the sea level, and for every node
//! when h_max is at or below it.
//!
//! # The change
//!
//! A [`Change`] holds each node's final height less its starting height,
//! rounded to 1/256 voxel, as every column reads it. A column (x, z) reads
//! it at node coordinates ((x − x₀) / spacing, (z − z₀) / spacing) by
//! bicubic Catmull-Rom, nodes past the grid's edge taken as the edge's,
//! with its analytic gradient. It's bounded over a box of columns by the
//! least and the most of the Bézier hulls of the Catmull-Rom cells the box
//! reaches, and its gradient by those of their derivatives, through a
//! min/max pyramid of the hulls built once, when the change is made.
//!
//! [`power`]: crate::power::power

use std::alloc::Layout;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use crate::Jet2;
use crate::bound::{Bound, BoxBound, length};
use crate::column::fixed;
use crate::noise::ColumnBox;
use crate::power::power;
use crate::settings::{Rectangle, StreamPower};

/// How far the flood raises a node above the node it was reached from at
/// least, in voxels. Fixed under the algorithm version.
pub const FLOOD_RISE: f64 = 1e-4;

/// How far a node's flooded height must lie above its own for it to count
/// as lying in a depression, which isn't incised, in voxels. Fixed under
/// the algorithm version.
pub const DEPRESSION: f64 = 1e-3;

/// The most diffusion's c = Δt·D / spacing² is held at, beyond which the
/// explicit step would grow rather than spread. Fixed under the algorithm
/// version.
pub const DIFFUSION_CAP: f64 = 0.2;

/// The 8 neighbours of a node, (Δa, Δb), in the order receivers are looked
/// for, the flood visits and ties between equally steep ones fall to the
/// first: the row before, the node's own row, then the row after, each
/// along x. Fixed under the algorithm version.
pub const NEIGHBOURS: [(i64, i64); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// How much a hull's bounds are widened against the rounding of the
/// Catmull-Rom and its Bézier control points, as a fraction of the size of
/// the nodes' values: 2⁻⁴⁰. Each rounds a handful of times, each within an
/// ulp, 2⁻⁵² of those sizes.
const ROUNDING: f64 = 1.0 / 1_099_511_627_776.0;

/// The grid of an erosion step's stream power over the terrain rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeGrid {
    /// The rectangle's `from`, node (0, 0)'s column.
    origin: [i64; 2],
    /// The distance between nodes, in voxels.
    spacing: f64,
    /// How many nodes it has along x and along z.
    counts: [usize; 2],
}

impl NodeGrid {
    /// Returns the grid of nodes `spacing` voxels apart over `rectangle`:
    /// ceil(width / spacing) + 1 along x, and likewise along z.
    ///
    /// # Panics
    ///
    /// If the rectangle or spacing is invalid or the grid cannot fit in
    /// the target's address space.
    pub fn new(rectangle: &Rectangle, spacing: f64) -> Self {
        Self::checked(rectangle, spacing).expect("a representable stream power grid")
    }

    /// Returns the grid when its hull pyramid fits in the target's address
    /// space. Its largest allocation has one hull per cell, including the
    /// cells just outside the original grid.
    pub(crate) fn checked(rectangle: &Rectangle, spacing: f64) -> Option<Self> {
        if !spacing.is_finite() || spacing <= 0.0 {
            return None;
        }
        let along = |from: i64, to: i64| {
            let width = to.checked_sub(from)?;
            if width <= 0 {
                return None;
            }
            ((width as f64 / spacing).ceil() as usize).checked_add(1)
        };
        let x = along(rectangle.from.x, rectangle.to.x)?;
        let z = along(rectangle.from.z, rectangle.to.z)?;
        let cells = x.checked_add(1)?.checked_mul(z.checked_add(1)?)?;
        Layout::array::<Hull>(cells).ok()?;
        Some(Self {
            origin: [rectangle.from.x, rectangle.from.z],
            spacing,
            counts: [x, z],
        })
    }

    /// Returns how many nodes it has along x and along z.
    pub fn counts(&self) -> [usize; 2] {
        self.counts
    }

    /// Returns how many nodes it has.
    pub fn len(&self) -> usize {
        self.counts[0] * self.counts[1]
    }

    /// Returns whether it has no node, which no grid of a checked spacing
    /// over a checked rectangle is.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the distance between its nodes, in voxels.
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Returns the column node (a, b) stands on: x₀ + a·spacing along x and
    /// z₀ + b·spacing along z, each rounded down to a whole column, within
    /// what an `i32` holds.
    pub fn column(&self, [a, b]: [usize; 2]) -> [i32; 2] {
        let along = |axis: usize, node: usize| {
            let at = (self.origin[axis] as f64 + node as f64 * self.spacing).floor();
            at.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
        };
        [along(0, a), along(1, b)]
    }

    /// Returns the node coordinates a column reads the change at:
    /// ((x − x₀) / spacing, (z − z₀) / spacing).
    pub fn coordinates(&self, column: [i64; 2]) -> [f64; 2] {
        [0, 1].map(|axis| (column[axis] - self.origin[axis]) as f64 / self.spacing)
    }

    /// Returns the cells whose Catmull-Rom the columns from `least` to
    /// `most` along `axis` read, from the first to the last, indexed from
    /// the cell immediately outside the grid's origin.
    fn cells(&self, axis: usize, least: i64, most: i64) -> [usize; 2] {
        let last = self.counts[axis] as i64 - 1;
        let cell = |column: i64| {
            let mut at = [0; 2];
            at[axis] = column;
            let node = self.coordinates(at)[axis].floor() as i64;
            (node.clamp(-1, last) + 1) as usize
        };
        [cell(least), cell(most)]
    }

    /// Returns the columns whose change reads a node of the box from the
    /// node `least` to the node `most`, both included: from the least
    /// column to the most, excluded, along x and along z. A node's value is
    /// read by the columns of the cells from 2 nodes before it to 1 after
    /// it, which span the columns from 2 nodes before it to 2 after it.
    pub fn columns_reading(&self, [least, most]: [[usize; 2]; 2]) -> [[i64; 2]; 2] {
        let column = |axis: usize, node: i64, round: fn(f64) -> f64| {
            let at = self.origin[axis] as f64 + node as f64 * self.spacing;
            round(at).clamp(i64::MIN as f64, i64::MAX as f64) as i64
        };
        [
            [0, 1].map(|axis| column(axis, least[axis] as i64 - 2, f64::floor)),
            [0, 1].map(|axis| column(axis, most[axis] as i64 + 2, f64::ceil)),
        ]
    }

    /// Returns the nodes whose values the columns from `least` to `most`
    /// along `axis` read, from the first to the last, within the grid: from
    /// one node before the first cell's to two after the last's.
    pub fn nodes_read(&self, axis: usize, least: i64, most: i64) -> [usize; 2] {
        let last = self.counts[axis] - 1;
        let [first, end] = self.cells(axis, least, most);
        // Hull cell indices are offset by one from their first node.
        [first.saturating_sub(2), (end + 1).min(last)]
    }
}

/// The change of height an erosion step's stream power leaves at each node
/// of its grid, rounded to 1/256 voxel, which every column reads, with the
/// pyramid of its cells' hulls that bounds it over a box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    counts: [usize; 2],
    /// Each node's change in 1/256 voxel, in rows along x.
    steps: Vec<i32>,
    /// The hulls of the cells, level by level from the cells themselves.
    pyramid: Vec<HullLevel>,
}

/// One level of the pyramid of hulls: each entry bounds 2^level cells on a
/// side.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HullLevel {
    counts: [usize; 2],
    hulls: Vec<Hull>,
}

/// The least and the most of a cell's Bézier control points: of its value,
/// and of its derivatives along x and z per node, in 1/256 voxel, so whole
/// numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hull {
    value: [i64; 2],
    along_x: [i64; 2],
    along_z: [i64; 2],
}

impl Hull {
    fn join(self, other: Self) -> Self {
        let join = |a: [i64; 2], b: [i64; 2]| [a[0].min(b[0]), a[1].max(b[1])];
        Self {
            value: join(self.value, other.value),
            along_x: join(self.along_x, other.along_x),
            along_z: join(self.along_z, other.along_z),
        }
    }
}

impl Change {
    /// Returns the change of a grid of `counts` nodes, each node's change
    /// in 1/256 voxel in `steps`, in rows along x, and builds the pyramid
    /// of its hulls.
    ///
    /// # Panics
    ///
    /// If `steps` doesn't hold a value per node, or the grid has fewer than
    /// 2 nodes along either axis.
    pub fn new(counts: [usize; 2], steps: Vec<i32>) -> Self {
        assert_eq!(steps.len(), counts[0] * counts[1], "a value per node");
        assert!(counts[0] >= 2 && counts[1] >= 2, "a cell at least");
        let pyramid = pyramid(counts, &steps);
        Self {
            counts,
            steps,
            pyramid,
        }
    }

    /// Returns the change of the nodes' `starting` and `final` heights:
    /// each final height less its starting one, rounded to 1/256 voxel,
    /// halves away from zero, saturating, and 0 for NaN.
    pub fn between(counts: [usize; 2], starting: &[f64], finished: &[f64]) -> Self {
        let steps = starting
            .iter()
            .zip(finished)
            .map(|(start, end)| fixed::steps(end - start, fixed::HEIGHT))
            .collect();
        Self::new(counts, steps)
    }

    /// Returns how many nodes it has along x and along z.
    pub fn counts(&self) -> [usize; 2] {
        self.counts
    }

    /// Returns each node's change in 1/256 voxel, in rows along x.
    pub fn steps(&self) -> &[i32] {
        &self.steps
    }

    /// Returns the box of nodes whose change differs from `other`'s, from the
    /// least node to the most, both included, or none where none does. A
    /// change of another grid than this one differs everywhere, and `None`
    /// for `other` stands for a change of 0 at every node.
    pub fn differing(&self, other: Option<&Self>) -> Option<[[usize; 2]; 2]> {
        let [nx, nz] = self.counts;
        let same_grid = other.filter(|other| other.counts == self.counts);
        let mut found: Option<[[usize; 2]; 2]> = None;
        for b in 0..nz {
            let row = &self.steps[b * nx..(b + 1) * nx];
            let before = same_grid.map(|other| &other.steps[b * nx..(b + 1) * nx]);
            let differs = |a: usize| match before {
                Some(before) => row[a] != before[a],
                None => other.is_some() || row[a] != 0,
            };
            let Some(first) = (0..nx).find(|a| differs(*a)) else {
                continue;
            };
            let last = (first..nx).rev().find(|a| differs(*a)).unwrap_or(first);
            found = Some(match found {
                None => [[first, b], [last, b]],
                Some([least, most]) => {
                    [[least[0].min(first), least[1]], [most[0].max(last), b]]
                }
            });
        }
        found
    }

    /// Returns the change at node (a, b), in 1/256 voxel, a node past the
    /// grid's edge taken as the edge's.
    fn node(&self, a: i64, b: i64) -> i32 {
        let a = a.clamp(0, self.counts[0] as i64 - 1) as usize;
        let b = b.clamp(0, self.counts[1] as i64 - 1) as usize;
        self.steps[b * self.counts[0] + a]
    }

    /// Returns the change `column` reads on `grid`, in voxels, with its
    /// gradient: the bicubic Catmull-Rom of the nodes around its node
    /// coordinates.
    pub fn at(&self, grid: &NodeGrid, column: [i64; 2]) -> Jet2 {
        let [u, v] = grid.coordinates(column);
        let (a, b) = (u.floor(), v.floor());
        let (tx, tz) = (u - a, v - b);
        let (a, b) = (a as i64, b as i64);
        let (wx, dwx) = weights(tx);
        let (wz, dwz) = weights(tz);
        let (mut value, mut along_x, mut along_z) = (0.0, 0.0, 0.0);
        for j in 0..4 {
            let node = |i: usize| {
                fixed::value(self.node(a - 1 + i as i64, b - 1 + j as i64), fixed::HEIGHT)
            };
            let p = [node(0), node(1), node(2), node(3)];
            let row = wx[0] * p[0] + wx[1] * p[1] + wx[2] * p[2] + wx[3] * p[3];
            let slope = dwx[0] * p[0] + dwx[1] * p[1] + dwx[2] * p[2] + dwx[3] * p[3];
            value += wz[j] * row;
            along_x += wz[j] * slope;
            along_z += dwz[j] * row;
        }
        Jet2 {
            value,
            gradient: [along_x / grid.spacing, along_z / grid.spacing],
        }
    }

    /// Returns bounds over `columns` on the change, read on `grid`: on its
    /// value, from the least and the most of the Bézier hulls of the cells
    /// the box reaches, and on its gradient, from those of their
    /// derivatives. Its second and third derivatives' bounds are left
    /// infinite.
    pub fn bound(&self, grid: &NodeGrid, columns: ColumnBox) -> BoxBound {
        let [x0, x1] =
            grid.cells(0, i64::from(columns.least[0]), i64::from(columns.most[0]));
        let [z0, z1] =
            grid.cells(1, i64::from(columns.least[1]), i64::from(columns.most[1]));
        let hull = self.hull([x0, z0], [x1, z1]);
        let voxels = |range: [i64; 2]| {
            let [least, most] = range.map(|steps| steps as f64 * fixed::HEIGHT);
            Bound { least, most }
        };
        let value = voxels(hull.value);
        let margin = ROUNDING * (value.magnitude() + 1.0);
        let per_voxel = |range: [i64; 2]| {
            let bound = voxels(range);
            let bound = Bound {
                least: bound.least / grid.spacing,
                most: bound.most / grid.spacing,
            };
            bound.widened(ROUNDING * (bound.magnitude() + 1.0))
        };
        let gradient = [per_voxel(hull.along_x), per_voxel(hull.along_z)];
        BoxBound {
            value: value.widened(margin),
            gradient,
            slope: length(gradient),
            hessian: f64::INFINITY,
            third: f64::INFINITY,
        }
    }

    /// Returns the join of the hulls of the cells from `least` to `most`,
    /// each named by the node it starts at, within the grid's cells.
    fn hull(&self, least: [usize; 2], most: [usize; 2]) -> Hull {
        let top = self.pyramid.len() - 1;
        let mut joined: Option<Hull> = None;
        // The pyramid's entries still to visit: a level and a place in it.
        let mut visit = vec![(top, [0usize, 0usize])];
        while let Some((level, [i, j])) = visit.pop() {
            let span = 1usize << level;
            let from = [i * span, j * span];
            let to = [from[0] + span - 1, from[1] + span - 1];
            let meets =
                (0..2).all(|axis| from[axis] <= most[axis] && least[axis] <= to[axis]);
            if !meets {
                continue;
            }
            let within =
                (0..2).all(|axis| least[axis] <= from[axis] && to[axis] <= most[axis]);
            let entry = &self.pyramid[level];
            let hull = entry.hulls[j * entry.counts[0] + i];
            if within || level == 0 {
                joined = Some(joined.map_or(hull, |joined| joined.join(hull)));
                continue;
            }
            let below = &self.pyramid[level - 1];
            for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let place = [2 * i + di, 2 * j + dj];
                if place[0] < below.counts[0] && place[1] < below.counts[1] {
                    visit.push((level - 1, place));
                }
            }
        }
        joined.expect("a box reaches a cell at least")
    }

    /// Returns its kept result's own encoding: the node counts along x and
    /// z as LEB128 varints, then the change at each node in 1/256 voxel, as
    /// one plane laid out as a `bvw:column-planes` plane is: in rows along
    /// x, each value a zigzag LEB128 varint of its difference from its left
    /// neighbour, a row's first from the first of the row above, and the
    /// plane's first as it is.
    pub fn encode(&self) -> Vec<u8> {
        encode_plane(self.counts, &self.steps)
    }

    /// Returns the change `bytes` encode, as [`encode`](Self::encode)
    /// writes them, or none where they end early, have bytes left over,
    /// hold a value outside an `i32`, or a grid of fewer than 2 nodes along
    /// either axis.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (counts, steps) = decode_plane(bytes)?;
        if counts[0] < 2 || counts[1] < 2 {
            return None;
        }
        Some(Self::new(counts, steps))
    }
}

/// Returns the encoding of a plane of `steps`, `counts[0]` values along x
/// and `counts[1]` along z: the counts as unsigned LEB128 varints, then the
/// values as a `bvw:column-planes` plane is laid out, in rows along x, each
/// a zigzag LEB128 varint of its difference from its left neighbour, a
/// row's first from the first of the row above, and the plane's first as it
/// is. The change of stream power and of the rivers and lakes pass are
/// both kept so.
pub(crate) fn encode_plane(counts: [usize; 2], steps: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for count in counts {
        write_varint(&mut bytes, count as u64);
    }
    let mut row_above = 0i64;
    for row in steps.chunks(counts[0].max(1)) {
        let mut previous = row_above;
        for (i, value) in row.iter().enumerate() {
            let value = i64::from(*value);
            write_varint(&mut bytes, zigzag(value - previous));
            if i == 0 {
                row_above = value;
            }
            previous = value;
        }
    }
    bytes
}

/// Returns the plane that [`encode_plane`] wrote as `bytes`, with its
/// counts, or none where they end early, have bytes left over, hold a value
/// outside an `i32`, or a count of 0.
pub(crate) fn decode_plane(bytes: &[u8]) -> Option<([usize; 2], Vec<i32>)> {
    let mut at = 0;
    let mut varint = || read_varint(bytes, &mut at);
    let counts = [varint()?, varint()?].map(|count| usize::try_from(count).ok());
    let [Some(nx), Some(nz)] = counts else {
        return None;
    };
    if nx < 1 || nz < 1 {
        return None;
    }
    let nodes = nx.checked_mul(nz)?;
    // Every value takes a byte at least.
    if nodes > bytes.len() {
        return None;
    }
    let mut steps = Vec::with_capacity(nodes);
    let mut row_above = 0i64;
    for _ in 0..nz {
        let mut previous = row_above;
        for i in 0..nx {
            let delta = unzigzag(varint()?);
            let value = previous.checked_add(delta)?;
            i32::try_from(value).ok()?;
            if i == 0 {
                row_above = value;
            }
            previous = value;
            steps.push(value as i32);
        }
    }
    if at != bytes.len() {
        return None;
    }
    Some(([nx, nz], steps))
}

/// Returns the Catmull-Rom weights of the four nodes of a segment at `t`,
/// from 0 to 1, and their derivatives.
fn weights(t: f64) -> ([f64; 4], [f64; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    (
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
    )
}

/// Returns the pyramid of the hulls of the cells of a grid of `counts`
/// nodes holding `steps`.
fn pyramid(counts: [usize; 2], steps: &[i32]) -> Vec<HullLevel> {
    // A live preview can read the old grid beyond its original rectangle.
    // The adjacent exterior cell contains the last cubic before the edge's
    // value continues flat.
    let cells = counts.map(|count| count + 1);
    let node = |a: i64, b: i64| {
        let a = a.clamp(0, counts[0] as i64 - 1) as usize;
        let b = b.clamp(0, counts[1] as i64 - 1) as usize;
        i64::from(steps[b * counts[0] + a])
    };
    let mut hulls = Vec::with_capacity(cells[0] * cells[1]);
    for j in 0..cells[1] as i64 {
        for i in 0..cells[0] as i64 {
            let mut p = [[0i64; 4]; 4];
            for (dj, row) in p.iter_mut().enumerate() {
                for (di, value) in row.iter_mut().enumerate() {
                    *value = node(i - 2 + di as i64, j - 2 + dj as i64);
                }
            }
            hulls.push(cell_hull(&p));
        }
    }
    let mut pyramid = vec![HullLevel {
        counts: cells,
        hulls,
    }];
    while pyramid.last().is_some_and(|level| level.counts != [1, 1]) {
        let below = pyramid.last().expect("a level");
        let counts = below.counts.map(|count| count.div_ceil(2));
        let mut hulls = Vec::with_capacity(counts[0] * counts[1]);
        for j in 0..counts[1] {
            for i in 0..counts[0] {
                let mut joined: Option<Hull> = None;
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (a, b) = (2 * i + di, 2 * j + dj);
                    if a < below.counts[0] && b < below.counts[1] {
                        let hull = below.hulls[b * below.counts[0] + a];
                        joined = Some(joined.map_or(hull, |joined| joined.join(hull)));
                    }
                }
                hulls.push(joined.expect("each entry covers a cell"));
            }
        }
        pyramid.push(HullLevel { counts, hulls });
    }
    pyramid
}

/// Returns the hull of the bicubic Catmull-Rom cell of the nodes `p`,
/// `p[j][i]` along z and x, in 1/256 voxel. Its Bézier control points are
/// worked out times 36, so in whole numbers, exactly, and their least and
/// most divided by 36 rounded outward; its derivatives' times 12.
fn cell_hull(p: &[[i64; 4]; 4]) -> Hull {
    // A segment's Bézier control points, times 6: 6p₁, 6p₁ + p₂ − p₀,
    // 6p₂ − p₃ + p₁ and 6p₂.
    let bezier = |q: [i64; 4]| {
        [
            6 * q[1],
            6 * q[1] + q[2] - q[0],
            6 * q[2] - q[3] + q[1],
            6 * q[2],
        ]
    };
    let mut columns = [[0i64; 4]; 4];
    for i in 0..4 {
        let along_z = bezier([p[0][i], p[1][i], p[2][i], p[3][i]]);
        for j in 0..4 {
            columns[j][i] = along_z[j];
        }
    }
    // c[j][i], times 36.
    let control: [[i64; 4]; 4] = columns.map(bezier);
    let range = |values: &mut dyn Iterator<Item = i64>, scale: i64| {
        let (mut least, mut most) = (i64::MAX, i64::MIN);
        for value in values {
            least = least.min(value);
            most = most.max(value);
        }
        [least.div_euclid(scale), -(-most).div_euclid(scale)]
    };
    let value = range(&mut control.iter().flatten().copied(), 36);
    // A Bézier's derivative's control points are 3 times the differences of
    // its own: so times 36 / 3, 12.
    let along_x = range(
        &mut control
            .iter()
            .flat_map(|row| (0..3).map(move |i| row[i + 1] - row[i])),
        12,
    );
    let along_z = range(
        &mut (0..3).flat_map(|j| (0..4).map(move |i| control[j + 1][i] - control[j][i])),
        12,
    );
    Hull {
        value,
        along_x,
        along_z,
    }
}

/// Maps a signed integer to an unsigned one, small values of either sign
/// staying small.
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

/// The inverse of [`zigzag`].
fn unzigzag(value: u64) -> i64 {
    (value >> 1) as i64 ^ -((value & 1) as i64)
}

/// Writes `value` as an unsigned LEB128 varint, in its shortest form.
fn write_varint(bytes: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        bytes.push((value & 0x7f) as u8 | 0x80);
        value >>= 7;
    }
    bytes.push(value as u8);
}

/// Reads an unsigned LEB128 varint at `at`, moving past it, or none where
/// the bytes end first or it's past a `u64`.
fn read_varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at)?;
        *at += 1;
        let low = u64::from(byte & 0x7f);
        if shift == 63 && low > 1 {
            return None;
        }
        value |= low << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

/// What [`solve`] works from beside the heights.
#[derive(Clone, Copy, Debug)]
pub struct Solver<'a> {
    /// The grid's node counts and spacing.
    pub grid: &'a NodeGrid,
    /// The step's stream power settings: its area exponent, time step,
    /// steps, diffusivity and uplift. Its erodibility is read from
    /// `erodibility`.
    pub settings: &'a StreamPower,
    /// Each node's erodibility k, worked out before the first step.
    pub erodibility: &'a [f64],
    /// The terrain's sea level.
    pub sea_level: f64,
}

/// A height in the flood's queue, ordered as `f64::total_cmp` orders it,
/// then by the node's index: lower z, then lower x.
#[derive(Clone, Copy, PartialEq)]
struct Queued(f64, usize);

impl Eq for Queued {}

impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Queued {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// What [`solve`] gives: each node's final height, and whether it's an
/// outlet.
#[derive(Clone, Debug, PartialEq)]
pub struct Solved {
    /// Each node's final height, in rows along x.
    pub heights: Vec<f64>,
    /// Whether each node is an outlet.
    pub outlets: Vec<bool>,
    /// Each node's receiver in the last step, by its index, or none for an
    /// outlet or a node without one.
    pub receivers: Vec<Option<usize>>,
}

/// How many nodes a step's phase works between its calls of `proceed`, so
/// that a run over a large grid stops soon after it's cancelled, even in
/// debug builds.
const NODES_BETWEEN_CHECKS: usize = 1 << 14;

/// Runs stream power's steps over the nodes' `starting` heights, in rows
/// along x, as [the module](self) says, calling `proceed` before each step
/// and every 16,384 nodes of each of its phases, and
/// `stepped` after each step: when `proceed` returns false, it stops and
/// gives none. Where it's called changes no bit.
pub fn solve(
    solver: Solver<'_>,
    starting: &[f64],
    proceed: &mut dyn FnMut() -> bool,
    stepped: &mut dyn FnMut(),
) -> Option<Solved> {
    let [nx, nz] = solver.grid.counts;
    let n = nx * nz;
    assert_eq!(starting.len(), n, "a height per node");
    let settings = solver.settings;
    let sea = solver.sea_level;
    let spacing = solver.grid.spacing;
    let outlets: Vec<bool> = (0..n)
        .map(|i| {
            let (a, b) = (i % nx, i / nx);
            a == 0 || b == 0 || a == nx - 1 || b == nz - 1 || starting[i] <= sea
        })
        .collect();
    let mut highest = f64::NEG_INFINITY;
    for &height in starting {
        if height > highest {
            highest = height;
        }
    }
    let rises = highest > sea;
    let uplift: Vec<f64> = starting
        .iter()
        .map(|&height| match rises && height > sea {
            true => settings.uplift * (height - sea) / (highest - sea),
            false => 0.0,
        })
        .collect();
    let diagonal = spacing * std::f64::consts::SQRT_2;
    let diffusion = {
        let c = settings.time_step * settings.diffusivity / (spacing * spacing);
        if c > DIFFUSION_CAP { DIFFUSION_CAP } else { c }
    };
    let square_root = settings.area_exponent == 0.5;
    let mut heights = starting.to_vec();
    let mut order = Vec::with_capacity(n);
    let mut receivers: Vec<Option<usize>> = vec![None; n];
    let mut distances = vec![spacing; n];
    let mut area = vec![0.0; n];
    let mut seen = vec![false; n];
    let mut queue = BinaryHeap::new();
    let mut flooded = vec![0.0; n];
    let mut before = vec![0.0; n];
    let neighbours = |i: usize| {
        let (a, b) = ((i % nx) as i64, (i / nx) as i64);
        NEIGHBOURS.iter().filter_map(move |&(da, db)| {
            let (x, z) = (a + da, b + db);
            let inside = 0 <= x && x < nx as i64 && 0 <= z && z < nz as i64;
            inside.then(|| (z as usize * nx + x as usize, da != 0 && db != 0))
        })
    };
    for _ in 0..settings.steps {
        if !proceed() {
            return None;
        }
        // The flood, over a copy of the heights.
        flooded.copy_from_slice(&heights);
        order.clear();
        seen.fill(false);
        for i in 0..n {
            if outlets[i] {
                seen[i] = true;
                queue.push(Reverse(Queued(flooded[i], i)));
            }
        }
        while let Some(Reverse(Queued(height, i))) = queue.pop() {
            if order.len() % NODES_BETWEEN_CHECKS == NODES_BETWEEN_CHECKS - 1
                && !proceed()
            {
                queue.clear();
                return None;
            }
            order.push(i);
            for (j, _) in neighbours(i) {
                if seen[j] {
                    continue;
                }
                seen[j] = true;
                let raised = height + FLOOD_RISE;
                if flooded[j] <= raised {
                    flooded[j] = raised;
                }
                queue.push(Reverse(Queued(flooded[j], j)));
            }
        }
        // Receivers, by steepest descent on the flooded heights.
        for i in 0..n {
            if i % NODES_BETWEEN_CHECKS == NODES_BETWEEN_CHECKS - 1 && !proceed() {
                return None;
            }
            receivers[i] = None;
            if outlets[i] {
                continue;
            }
            let mut steepest = 0.0;
            for (j, diagonally) in neighbours(i) {
                let distance = if diagonally { diagonal } else { spacing };
                let slope = (flooded[i] - flooded[j]) / distance;
                if slope > steepest {
                    steepest = slope;
                    receivers[i] = Some(j);
                    distances[i] = distance;
                }
            }
        }
        // Drainage area, from the sources down.
        area.fill(spacing * spacing);
        for &i in order.iter().rev() {
            if let Some(receiver) = receivers[i] {
                area[receiver] += area[i];
            }
        }
        // Incision, from the outlets up: each node after its receiver.
        for (k, &i) in order.iter().enumerate() {
            if k % NODES_BETWEEN_CHECKS == NODES_BETWEEN_CHECKS - 1 && !proceed() {
                return None;
            }
            if outlets[i] {
                continue;
            }
            heights[i] += settings.time_step * uplift[i];
            let Some(receiver) = receivers[i] else {
                continue;
            };
            let in_depression = flooded[i] > heights[i] + DEPRESSION;
            let lower = heights[receiver] < heights[i];
            if in_depression || !lower {
                continue;
            }
            let drained = match square_root {
                true => area[i].sqrt(),
                false => power(area[i], settings.area_exponent),
            };
            let f = settings.time_step * solver.erodibility[i] * drained / distances[i];
            heights[i] = (heights[i] + f * heights[receiver]) / (1.0 + f);
        }
        // Diffusion, from the heights before it.
        if diffusion > 0.0 {
            before.copy_from_slice(&heights);
            for b in 1..nz.saturating_sub(1) {
                for a in 1..nx - 1 {
                    let i = b * nx + a;
                    if outlets[i] {
                        continue;
                    }
                    heights[i] += diffusion
                        * (before[i - 1]
                            + before[i + 1]
                            + before[i - nx]
                            + before[i + nx]
                            - 4.0 * before[i]);
                }
            }
        }
        stepped();
    }
    Some(Solved {
        heights,
        outlets,
        receivers,
    })
}
