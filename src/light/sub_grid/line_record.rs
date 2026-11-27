//! The line record: which lines of each chunk of a sub-grid hold an opaque
//! voxel, and what the light filters on the others drop, along each of the
//! three axes of the sub-grid.
//!
//! This module keeps what enclosure reads of the chunks past a solve box.
//! Enclosure starts from the voxels where a line along one of the axes of
//! the sub-grid leaves the sub-grid without meeting an opaque voxel. The
//! line test of a voxel in one of the six directions reads the voxels of its
//! own chunk past it, then the record for each chunk further along its row.
//! A chunk the record doesn't hold counts as empty, so a hollow sub-grid a
//! whole chunk across still reads as closed. A line that stopped at the
//! border of the chunk instead would light the inside of a sub-grid wherever
//! two of its chunks meet.
//!
//! Each chunk holds three 32×32 bit masks of lines holding an opaque voxel,
//! one per axis, so the record grows with the chunks of the sub-grid. A line
//! test costs time that grows with the extent of the sub-grid in chunks along
//! the line.
//!
//! # Light filters
//!
//! A line through translucent voxels stays open, and the direct sky it gives
//! drops by the summed drops of the light filters on it. So a chunk holding
//! a filter also keeps, along each axis, a mask of its lines that hold a
//! filter and no opaque voxel, and the summed drop of each colour component
//! of each such line. Each sum is a byte in sixteenths of a level, as the sky
//! record keeps its sums, with 255 for a component the filters block. A chunk
//! with no filter keeps nothing for filters, so the memory for them grows
//! with the lines holding a filter.
//!
//! # Edits
//!
//! When an edit changes the voxels of a sub-grid, [`LineRecord::edit`]
//! updates the masks and the sums, and works out which voxels have a line
//! whose test flipped or whose drop changed, as spans on the rows through the
//! edited voxels. Usually few flip: an opaque voxel placed on a row that
//! already holds opaque voxels on both sides of it flips nothing.
//!
//! The record is for sub-grids only. World light never reads it.

use std::ops::Range;

use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;

use crate::chunk::{chunk_containing, CHUNK_SIZE_I, CHUNK_SIZE_U};
use crate::light::record::{levels_of_sum, sum_of_levels};

const CHUNK: usize = CHUNK_SIZE_U as usize;
const CHUNK_SHIFT: i32 = CHUNK_SIZE_U.trailing_zeros() as i32;

/// An axis of a sub-grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const ALL: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];

    fn index(self) -> usize {
        self as usize
    }

    /// Splits a position into its coordinate along this axis and its two
    /// coordinates across it: (y, z) across X, (x, z) across Y, (x, y)
    /// across Z.
    fn split(self, position: IVec3) -> (i32, IVec2) {
        match self {
            Axis::X => (position.x, IVec2::new(position.y, position.z)),
            Axis::Y => (position.y, IVec2::new(position.x, position.z)),
            Axis::Z => (position.z, IVec2::new(position.x, position.y)),
        }
    }

    /// The position with coordinate `along` on this axis and `across` on the
    /// other two, as [`split`](Self::split) orders them.
    fn join(self, along: i32, across: IVec2) -> IVec3 {
        match self {
            Axis::X => IVec3::new(along, across.x, across.y),
            Axis::Y => IVec3::new(across.x, along, across.y),
            Axis::Z => IVec3::new(across.x, across.y, along),
        }
    }
}

/// One of the six directions along a sub-grid's axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Direction {
    pub axis: Axis,
    /// Whether it points toward larger coordinates on `axis`.
    pub positive: bool,
}

impl Direction {
    pub const ALL: [Direction; 6] = [
        Direction::new(Axis::X, false),
        Direction::new(Axis::X, true),
        Direction::new(Axis::Y, false),
        Direction::new(Axis::Y, true),
        Direction::new(Axis::Z, false),
        Direction::new(Axis::Z, true),
    ];

    pub const fn new(axis: Axis, positive: bool) -> Self {
        Self { axis, positive }
    }

    fn bit(self) -> u8 {
        1 << (self.axis as u8 * 2 + self.positive as u8)
    }
}

/// One bit per line of a chunk along one axis: bit `v` of word `u`, for the
/// line at (u, v) across that axis.
pub(crate) type Mask = [u32; CHUNK];

/// How light passes one voxel of a sub-grid, as the line record reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LineVoxel {
    /// Air, or no voxel at all.
    Open,
    /// A voxel that blocks light.
    Opaque,
    /// A translucent voxel, with the levels by which its light filter drops
    /// red, green and blue. A component the filter blocks drops by infinity.
    Filtered([f32; 3]),
}

impl LineVoxel {
    pub fn is_opaque(self) -> bool {
        self == LineVoxel::Opaque
    }
}

/// What one line of a chunk holds, as the record keeps it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum LineHolds {
    Nothing,
    /// An opaque voxel, whatever else.
    Opaque,
    /// Light filters and no opaque voxel, with their summed drop of each
    /// colour component.
    Filters([f32; 3]),
}

/// Which lines of a chunk hold an opaque voxel along each of the three axes,
/// and the summed drops of the lines holding light filters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChunkLines {
    masks: [Mask; 3],
    /// The lines holding a filter and no opaque voxel, or `None` where no
    /// line does.
    filtered: Option<Box<FilteredLines>>,
}

/// The lines of a chunk holding a light filter and no opaque voxel, along
/// each axis, with the summed drop of each colour component of each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FilteredLines {
    masks: [Mask; 3],
    /// For each axis, the sums of the lines set in its mask, in the order of
    /// their bits, in sixteenths of a level.
    sums: [Vec<[u8; 3]>; 3],
}

impl FilteredLines {
    /// The place of the line at `line` across `axis` among the sums of the
    /// axis: the lines set before it in the mask.
    fn index(&self, axis: Axis, line: UVec2) -> usize {
        let mask = &self.masks[axis.index()];
        let before: u32 = mask[..line.x as usize]
            .iter()
            .map(|word| word.count_ones())
            .sum();
        let low = mask[line.x as usize] & ((1u32 << line.y) - 1);
        (before + low.count_ones()) as usize
    }

    fn set(&mut self, axis: Axis, line: UVec2, sums: Option<[u8; 3]>) {
        let index = self.index(axis, line);
        let word = &mut self.masks[axis.index()][line.x as usize];
        let bit = 1 << line.y;
        let held = *word & bit != 0;
        let list = &mut self.sums[axis.index()];
        match (held, sums) {
            (true, Some(sums)) => list[index] = sums,
            (true, None) => {
                list.remove(index);
                *word &= !bit;
            }
            (false, Some(sums)) => {
                list.insert(index, sums);
                *word |= bit;
            }
            (false, None) => {}
        }
    }

    fn is_empty(&self) -> bool {
        self.sums.iter().all(Vec::is_empty)
    }
}

impl ChunkLines {
    /// The lines of a chunk whose voxels at chunk-local positions are opaque
    /// where `opaque` says so. Reads every voxel of the chunk.
    #[cfg(test)]
    pub fn of(opaque: impl Fn(UVec3) -> bool) -> Self {
        Self::of_voxels(
            (0..CHUNK_SIZE_U)
                .flat_map(|x| {
                    (0..CHUNK_SIZE_U).flat_map(move |y| {
                        (0..CHUNK_SIZE_U).map(move |z| UVec3::new(x, y, z))
                    })
                })
                .filter(|voxel| opaque(*voxel))
                .map(|voxel| (voxel, LineVoxel::Opaque)),
        )
    }

    /// The lines of a chunk whose only voxels that stop light are the opaque
    /// voxels at the chunk-local positions `opaque`. Its cost grows with the
    /// opaque voxels.
    ///
    /// It gives what [`Self::of_voxels`] gives for those voxels. It is the
    /// one to call where the world declares no translucent material, since it
    /// sets the masks without the per-voxel match and the map of drops that
    /// light filters need.
    pub fn of_opaque(opaque: impl IntoIterator<Item = UVec3>) -> Self {
        let mut lines = Self::default();
        for voxel in opaque {
            for axis in Axis::ALL {
                lines.set_opaque(axis, axis.split(voxel.as_ivec3()).1.as_uvec2(), true);
            }
        }
        lines
    }

    /// The lines of a chunk whose opaque and translucent voxels are `voxels`,
    /// each at its chunk-local position. Its cost grows with the voxels.
    pub fn of_voxels(voxels: impl IntoIterator<Item = (UVec3, LineVoxel)>) -> Self {
        let mut lines = Self::default();
        let mut sums: HashMap<(Axis, UVec2), [f32; 3]> = HashMap::default();
        for (voxel, passes) in voxels {
            for axis in Axis::ALL {
                let line = axis.split(voxel.as_ivec3()).1.as_uvec2();
                match passes {
                    LineVoxel::Open => {}
                    LineVoxel::Opaque => lines.set_opaque(axis, line, true),
                    LineVoxel::Filtered(drops) => {
                        let sum = sums.entry((axis, line)).or_default();
                        for (sum, drop) in sum.iter_mut().zip(drops) {
                            *sum += drop;
                        }
                    }
                }
            }
        }
        for ((axis, line), sum) in sums {
            if !lines.holds(axis, line) {
                lines.set_filters(axis, line, Some(sum));
            }
        }
        lines
    }

    /// Whether the line along `axis` at chunk-local `line` across it holds an
    /// opaque voxel.
    pub fn holds(&self, axis: Axis, line: UVec2) -> bool {
        self.masks[axis.index()][line.x as usize] & (1 << line.y) != 0
    }

    /// Whether the line at `line` across `axis` holds a light filter and no
    /// opaque voxel.
    pub fn filters(&self, axis: Axis, line: UVec2) -> bool {
        self.filtered.as_ref().is_some_and(|filtered| {
            filtered.masks[axis.index()][line.x as usize] & (1 << line.y) != 0
        })
    }

    pub fn is_empty(&self) -> bool {
        self.masks.iter().flatten().all(|word| *word == 0) && self.filtered.is_none()
    }

    /// Whether any line of the chunk holds a light filter and no opaque
    /// voxel.
    pub fn has_filters(&self) -> bool {
        self.filtered.is_some()
    }

    /// Makes the line along `axis` at `line` hold what `holds` says.
    fn set(&mut self, axis: Axis, line: UVec2, holds: LineHolds) {
        self.set_opaque(axis, line, holds == LineHolds::Opaque);
        let sums = match holds {
            LineHolds::Filters(sums) => Some(sums),
            _ => None,
        };
        self.set_filters(axis, line, sums);
    }

    fn set_opaque(&mut self, axis: Axis, line: UVec2, holds: bool) {
        let word = &mut self.masks[axis.index()][line.x as usize];
        let bit = 1 << line.y;
        if holds {
            *word |= bit;
        } else {
            *word &= !bit;
        }
    }

    fn set_filters(&mut self, axis: Axis, line: UVec2, sums: Option<[f32; 3]>) {
        let sums = sums.map(|sums| sums.map(sum_of_levels));
        if sums.is_none() && self.filtered.is_none() {
            return;
        }
        let filtered = self.filtered.get_or_insert_with(Default::default);
        filtered.set(axis, line, sums);
        if filtered.is_empty() {
            self.filtered = None;
        }
    }
}

/// Which of the six lines of a voxel leave the sub-grid without meeting an
/// opaque voxel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OpenLines(u8);

impl OpenLines {
    pub fn is_open(self, direction: Direction) -> bool {
        self.0 & direction.bit() != 0
    }

    /// Whether any line is open, which makes the voxel direct sky.
    #[cfg(test)]
    pub fn any(self) -> bool {
        self.0 != 0
    }
}

/// A span of voxels on one chunk-local line whose line test in `direction`
/// flipped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Flip {
    /// The level-0 chunk position of the chunk the voxels are in.
    pub chunk: IVec3,
    pub direction: Direction,
    /// The chunk-local line, across `direction`'s axis.
    pub line: UVec2,
    /// The chunk-local coordinates of the voxels along the axis.
    pub span: Range<i32>,
}

impl Flip {
    /// The grid positions of the voxels whose test flipped.
    pub fn voxels(&self) -> impl Iterator<Item = IVec3> + '_ {
        let axis = self.direction.axis;
        let (chunk_along, chunk_across) = axis.split(self.chunk * CHUNK_SIZE_I);
        let across = chunk_across + self.line.as_ivec2();
        self.span
            .clone()
            .map(move |t| axis.join(chunk_along + t, across))
    }
}

/// What the lines of a row of chunks past a chunk hold, along one axis, as
/// [`LineRecord::lines_past`] returns it. Each mask has bit `v` of word `u`
/// for the chunk-local line at (u, v) across the axis.
#[derive(Default)]
pub(crate) struct PastLines {
    /// The lines holding an opaque voxel in some chunk of the row.
    pub blocked: Mask,
    /// The lines holding a light filter and no opaque voxel.
    pub filtered: Mask,
    /// The summed drop of each colour component of each line, at
    /// `u * 32 + v`, or `None` where no line holds a filter. Only the lines
    /// set in `filtered` read it.
    pub drops: Option<Box<[[f32; 3]; CHUNK * CHUNK]>>,
}

impl PastLines {
    /// The summed drops of the line at (`u`, `v`), all 0 for a line that
    /// holds no filter.
    pub fn drops_at(&self, u: usize, v: usize) -> [f32; 3] {
        match &self.drops {
            Some(drops) if self.filtered[u] >> v & 1 != 0 => drops[u * CHUNK + v],
            _ => [0.0; 3],
        }
    }
}

/// The line record of one sub-grid.
#[derive(Clone, Debug, Default)]
pub(crate) struct LineRecord {
    /// The chunks holding an opaque voxel on some line, by level-0 chunk
    /// position.
    chunks: HashMap<IVec3, ChunkLines>,
    /// The smallest and largest positions in `chunks`, if any.
    bounds: Option<(IVec3, IVec3)>,
}

impl LineRecord {
    /// Sets the lines of the chunk at `chunk`, without working out which line
    /// tests flip. For filling the record of a sub-grid whose light hasn't
    /// been solved yet.
    pub fn insert(&mut self, chunk: IVec3, lines: ChunkLines) {
        if lines.is_empty() {
            if self.chunks.remove(&chunk).is_some() {
                self.rebuild_bounds();
            }
        } else {
            self.chunks.insert(chunk, lines);
            self.bounds = Some(match self.bounds {
                Some((min, max)) => (min.min(chunk), max.max(chunk)),
                None => (chunk, chunk),
            });
        }
    }

    /// The six line tests of the voxel at grid position `voxel`.
    ///
    /// `opaque` says whether a voxel of the sub-grid is opaque, and is asked
    /// only about the voxels of `voxel`'s own chunk. Past that chunk, each test
    /// reads the record along the row of chunks, where a missing chunk counts
    /// as empty. The cost grows with the sub-grid's extent in chunks.
    pub fn open_lines(&self, voxel: IVec3, opaque: impl Fn(IVec3) -> bool) -> OpenLines {
        let mut open = OpenLines::default();
        for direction in Direction::ALL {
            if self.line_is_open(voxel, direction, &opaque) {
                open.0 |= direction.bit();
            }
        }
        open
    }

    /// Whether a line from the voxel at grid position `voxel`, in a chunk
    /// position where the sub-grid has no chunk, leaves the sub-grid without
    /// meeting any of its voxels, opaque or translucent.
    ///
    /// Light reads such a voxel only through these lines, with no drop or
    /// tint, so a line through glass counts as closed. The voxel then reads
    /// darker than the truth behind glass, never brighter.
    pub fn has_clear_line(&self, voxel: IVec3) -> bool {
        // The chunk of the voxel holds no voxel of the sub-grid.
        let open = self.open_lines(voxel, |_| false);
        Direction::ALL.into_iter().any(|direction| {
            let (along, across) = direction.axis.split(voxel);
            let chunk_along = along >> CHUNK_SHIFT;
            open.is_open(direction)
                && !self.row_filters_past(
                    direction.axis,
                    across,
                    chunk_along,
                    direction.positive,
                )
        })
    }

    fn line_is_open(
        &self,
        voxel: IVec3,
        direction: Direction,
        opaque: impl Fn(IVec3) -> bool,
    ) -> bool {
        let axis = direction.axis;
        let (along, across) = axis.split(voxel);
        let step = if direction.positive { 1 } else { -1 };
        let chunk_along = along >> CHUNK_SHIFT;
        let mut t = along + step;
        while t >> CHUNK_SHIFT == chunk_along {
            if opaque(axis.join(t, across)) {
                return false;
            }
            t += step;
        }
        !self.row_holds_past(axis, across, chunk_along, direction.positive)
    }

    /// What the lines along `axis` hold in the chunks of the row of chunks at
    /// chunk position `across` across the axis, past the chunk at
    /// `chunk_along` in the given direction: see [`PastLines`].
    ///
    /// A chunk the record doesn't hold counts as empty. The cost grows with
    /// the extent of the sub-grid in chunks along the axis, and with the
    /// lines holding a filter in those chunks.
    pub fn lines_past(
        &self,
        axis: Axis,
        across: IVec2,
        chunk_along: i32,
        positive: bool,
    ) -> PastLines {
        let mut past = PastLines::default();
        let Some((min, max)) = self.bounds else {
            return past;
        };
        let (along_min, along_max) = (axis.split(min).0, axis.split(max).0);
        let chunks = if positive {
            chunk_along + 1..=along_max
        } else {
            along_min..=chunk_along - 1
        };
        for chunk in chunks {
            let Some(lines) = self.chunks.get(&axis.join(chunk, across)) else {
                continue;
            };
            for (word, held) in past.blocked.iter_mut().zip(&lines.masks[axis.index()]) {
                *word |= held;
            }
            let Some(filtered) = &lines.filtered else {
                continue;
            };
            let drops = past
                .drops
                .get_or_insert_with(|| Box::new([[0.0; 3]; CHUNK * CHUNK]));
            let mut sums = filtered.sums[axis.index()].iter();
            for (u, word) in filtered.masks[axis.index()].iter().enumerate() {
                past.filtered[u] |= word;
                let mut left = *word;
                while left != 0 {
                    let v = left.trailing_zeros() as usize;
                    left &= left - 1;
                    let sum = sums.next().unwrap();
                    for (drop, byte) in drops[u * CHUNK + v].iter_mut().zip(sum) {
                        *drop += levels_of_sum(*byte);
                    }
                }
            }
        }
        for (filtered, blocked) in past.filtered.iter_mut().zip(&past.blocked) {
            *filtered &= !blocked;
        }
        past
    }

    /// Whether a chunk of the record holds a light filter on a line with no
    /// opaque voxel. Its cost grows with the chunks of the sub-grid.
    pub fn has_filters(&self) -> bool {
        self.chunks.values().any(ChunkLines::has_filters)
    }

    /// Whether a chunk of the row along `axis` through `across`, past the one
    /// at `chunk_along` in the given direction, holds an opaque voxel on the
    /// row.
    fn row_holds_past(
        &self,
        axis: Axis,
        across: IVec2,
        chunk_along: i32,
        positive: bool,
    ) -> bool {
        let Some((min, max)) = self.bounds else {
            return false;
        };
        let (row, line) = Row { axis, across }.chunk_line();
        let (min, max) = (axis.split(min).0, axis.split(max).0);
        let holds = |c: i32| {
            self.chunks
                .get(&axis.join(c, row))
                .is_some_and(|lines| lines.holds(axis, line))
        };
        if positive {
            (chunk_along + 1..=max).any(holds)
        } else {
            (min..chunk_along).any(holds)
        }
    }

    /// Whether a chunk of the row along `axis` through `across`, past the one
    /// at `chunk_along` in the given direction, holds a light filter on the
    /// row with no opaque voxel.
    fn row_filters_past(
        &self,
        axis: Axis,
        across: IVec2,
        chunk_along: i32,
        positive: bool,
    ) -> bool {
        let Some((min, max)) = self.bounds else {
            return false;
        };
        let (row, line) = Row { axis, across }.chunk_line();
        let (min, max) = (axis.split(min).0, axis.split(max).0);
        let filters = |c: i32| {
            self.chunks
                .get(&axis.join(c, row))
                .is_some_and(|lines| lines.filters(axis, line))
        };
        if positive {
            (chunk_along + 1..=max).any(filters)
        } else {
            (min..chunk_along).any(filters)
        }
    }

    /// Records an edit to the voxels of the sub-grid, and returns the voxels
    /// whose line tests it flipped or whose line drops it changed.
    ///
    /// `changes` gives the grid position of each edited voxel and how light
    /// passed it before the edit, and `voxel` reads the voxels of the
    /// sub-grid after it. The spans cover the rows through the edited
    /// voxels, the voxels of their own chunks included, within the chunks the
    /// record holds before or after the edit:
    ///
    /// - A voxel whose line test flipped lies between the old and the new end
    ///   of the opaque voxels on its row.
    /// - Where an edited voxel held a light filter before or after, every
    ///   voxel behind it on each row, up to the nearest voxel opaque both
    ///   before and after, has a line through it whose drop may have changed.
    ///
    /// A voxel outside those chunks has a line holding nothing on every axis
    /// it lies outside them on, so its direct sky doesn't change and it isn't
    /// reported. A span may hold edited voxels themselves, and spans of the
    /// two kinds may overlap.
    ///
    /// The cost grows with the edited voxels times the extent of the sub-grid
    /// in chunks, and for an edited filter voxel with the extent in voxels.
    pub fn edit(
        &mut self,
        changes: impl IntoIterator<Item = (IVec3, LineVoxel)>,
        voxel: impl Fn(IVec3) -> LineVoxel,
    ) -> Vec<Flip> {
        let changed: HashMap<IVec3, LineVoxel> = changes
            .into_iter()
            .filter(|(at, was)| *was != voxel(*at))
            .collect();
        let opaque = |at: IVec3| voxel(at).is_opaque();
        let opaque_before = |at: IVec3| match changed.get(&at) {
            Some(was) => was.is_opaque(),
            None => opaque(at),
        };
        let rows: HashSet<Row> = changed
            .keys()
            .flat_map(|at| {
                Axis::ALL.map(|axis| Row {
                    axis,
                    across: axis.split(*at).1,
                })
            })
            .collect();
        let ends_before: Vec<_> = rows
            .iter()
            .map(|row| self.row_ends(*row, &opaque_before))
            .collect();
        let bounds_before = self.bounds;

        let mut touched: HashMap<IVec3, ChunkLines> = HashMap::default();
        for at in changed.keys() {
            let chunk = chunk_containing(*at);
            let lines = touched
                .entry(chunk)
                .or_insert_with(|| self.chunks.get(&chunk).cloned().unwrap_or_default());
            for axis in Axis::ALL {
                let (along, across) = axis.split(*at);
                let start = along & !(CHUNK_SIZE_I - 1);
                let line =
                    (start..start + CHUNK_SIZE_I).map(|t| voxel(axis.join(t, across)));
                lines.set(axis, Row { axis, across }.chunk_line().1, line_holds(line));
            }
        }
        for (chunk, lines) in touched {
            self.insert(chunk, lines);
        }

        let Some((min, max)) = [bounds_before, self.bounds].into_iter().flatten().reduce(
            |(a_min, a_max), (b_min, b_max)| (a_min.min(b_min), a_max.max(b_max)),
        ) else {
            return Vec::new();
        };
        let bounds_of = |axis: Axis| {
            axis.split(min).0 * CHUNK_SIZE_I..(axis.split(max).0 + 1) * CHUNK_SIZE_I
        };
        let mut flips = Vec::new();
        for (row, before) in rows.iter().zip(ends_before) {
            let after = self.row_ends(*row, &opaque);
            let bounds = bounds_of(row.axis);
            for positive in [false, true] {
                let span = flipped_span(before, after, positive, bounds.clone());
                row.push_flips(Direction::new(row.axis, positive), span, &mut flips);
            }
        }
        let filtered = |passes: LineVoxel| matches!(passes, LineVoxel::Filtered(_));
        for (at, was) in &changed {
            if !filtered(*was) && !filtered(voxel(*at)) {
                continue;
            }
            for axis in Axis::ALL {
                let (along, across) = axis.split(*at);
                let row = Row { axis, across };
                let bounds = bounds_of(axis);
                let closed = |t: i32| {
                    let behind = axis.join(t, across);
                    opaque(behind) && opaque_before(behind)
                };
                for positive in [false, true] {
                    // The voxels behind the edited one, whose line in this
                    // direction passes it.
                    let span = if positive {
                        let mut start = along;
                        while start > bounds.start && !closed(start - 1) {
                            start -= 1;
                        }
                        start..along + 1
                    } else {
                        let mut end = along + 1;
                        while end < bounds.end && !closed(end) {
                            end += 1;
                        }
                        along..end
                    };
                    let span = span.start.max(bounds.start)..span.end.min(bounds.end);
                    row.push_flips(Direction::new(axis, positive), span, &mut flips);
                }
            }
        }
        flips
    }

    /// The coordinates of the first and last opaque voxel on a row, reading the
    /// record for which chunks hold it and `opaque` within those chunks.
    fn row_ends(&self, row: Row, opaque: &impl Fn(IVec3) -> bool) -> Option<(i32, i32)> {
        let (min, max) = self.bounds?;
        let axis = row.axis;
        let (row_chunk, line) = row.chunk_line();
        let holds = |c: &i32| {
            self.chunks
                .get(&axis.join(*c, row_chunk))
                .is_some_and(|lines| lines.holds(axis, line))
        };
        let opaque_at = |t: &i32| opaque(axis.join(*t, row.across));
        let voxels = |c: i32| c * CHUNK_SIZE_I..(c + 1) * CHUNK_SIZE_I;
        let chunks = axis.split(min).0..=axis.split(max).0;
        let first = chunks
            .clone()
            .filter(holds)
            .find_map(|c| voxels(c).find(opaque_at))?;
        let last = chunks
            .rev()
            .filter(holds)
            .find_map(|c| voxels(c).rev().find(opaque_at))?;
        Some((first, last))
    }

    fn rebuild_bounds(&mut self) {
        self.bounds = self.chunks.keys().fold(None, |bounds, chunk| {
            Some(match bounds {
                Some((min, max)) => (chunk.min(min), chunk.max(max)),
                None => (*chunk, *chunk),
            })
        });
    }
}

/// What a line of a chunk holds, from how light passes each of its voxels.
fn line_holds(voxels: impl Iterator<Item = LineVoxel>) -> LineHolds {
    let mut holds = LineHolds::Nothing;
    for passes in voxels {
        match (passes, &mut holds) {
            (LineVoxel::Opaque, _) => return LineHolds::Opaque,
            (LineVoxel::Filtered(drops), LineHolds::Filters(sums)) => {
                for (sum, drop) in sums.iter_mut().zip(drops) {
                    *sum += drop;
                }
            }
            (LineVoxel::Filtered(drops), _) => holds = LineHolds::Filters(drops),
            (LineVoxel::Open, _) => {}
        }
    }
    holds
}

/// A row of voxels along `axis`, at grid position `across` across it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Row {
    axis: Axis,
    across: IVec2,
}

impl Row {
    /// The chunk position across the axis of the chunks the row passes
    /// through, and the chunk-local line it runs along in each of them.
    fn chunk_line(self) -> (IVec2, UVec2) {
        (
            self.across >> CHUNK_SHIFT,
            (self.across & (CHUNK_SIZE_I - 1)).as_uvec2(),
        )
    }

    /// Pushes the voxels at coordinates `span` along the row as flips in
    /// `direction`, one per chunk they fall in.
    fn push_flips(self, direction: Direction, span: Range<i32>, flips: &mut Vec<Flip>) {
        let (row_chunk, line) = self.chunk_line();
        let mut start = span.start;
        while start < span.end {
            let chunk_along = start >> CHUNK_SHIFT;
            let origin = chunk_along * CHUNK_SIZE_I;
            let end = span.end.min(origin + CHUNK_SIZE_I);
            flips.push(Flip {
                chunk: self.axis.join(chunk_along, row_chunk),
                direction,
                line,
                span: start - origin..end - origin,
            });
            start = end;
        }
    }
}

/// The coordinates along a row whose line test in one direction flips when
/// the first and last opaque voxels of the row move from `before` to
/// `after`, within `bounds`.
///
/// Toward larger coordinates the test of a voxel is open past the last
/// opaque voxel of the row, and toward smaller ones before its first. So the
/// tests that flip lie between the old and the new end, or from that end to
/// the edge of `bounds` when the row held no opaque voxel before or holds
/// none after.
fn flipped_span(
    before: Option<(i32, i32)>,
    after: Option<(i32, i32)>,
    positive: bool,
    bounds: Range<i32>,
) -> Range<i32> {
    let end = |ends: Option<(i32, i32)>| {
        ends.map(|(first, last)| if positive { last } else { first })
    };
    let span = match (end(before), end(after)) {
        (Some(a), Some(b)) => a.min(b) + 1..a.max(b),
        (None, Some(only)) | (Some(only), None) if positive => bounds.start..only,
        (None, Some(only)) | (Some(only), None) => only + 1..bounds.end,
        (None, None) => return 0..0,
    };
    span.start.max(bounds.start)..span.end.min(bounds.end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines_held(lines: &ChunkLines, axis: Axis) -> HashSet<UVec2> {
        (0..32)
            .flat_map(|u| (0..32).map(move |v| UVec2::new(u, v)))
            .filter(|line| lines.holds(axis, *line))
            .collect()
    }

    /// The solid voxels of a sub-grid, by grid position.
    type Solids = HashSet<IVec3>;

    /// A record whose chunks hold the lines of `solids`.
    fn record_of(solids: &Solids) -> LineRecord {
        let chunks: HashSet<IVec3> = solids
            .iter()
            .map(|voxel| chunk_containing(*voxel))
            .collect();
        let mut record = LineRecord::default();
        for chunk in chunks {
            let origin = chunk * CHUNK_SIZE_I;
            let lines =
                ChunkLines::of(|voxel| solids.contains(&(origin + voxel.as_ivec3())));
            record.insert(chunk, lines);
        }
        record
    }

    fn open_lines(record: &LineRecord, solids: &Solids, voxel: IVec3) -> OpenLines {
        record.open_lines(voxel, |voxel| solids.contains(&voxel))
    }

    /// The walls, floor and roof of a box from `min` to `max`, inclusive.
    fn cabin(min: IVec3, max: IVec3) -> Solids {
        let mut solids = Solids::default();
        for x in min.x..=max.x {
            for y in min.y..=max.y {
                for z in min.z..=max.z {
                    let voxel = IVec3::new(x, y, z);
                    if voxel.cmpeq(min).any() || voxel.cmpeq(max).any() {
                        solids.insert(voxel);
                    }
                }
            }
        }
        solids
    }

    const CABIN_MIN: IVec3 = IVec3::splat(-40);
    const CABIN_MAX: IVec3 = IVec3::splat(70);

    fn open_directions(lines: OpenLines) -> Vec<Direction> {
        Direction::ALL
            .into_iter()
            .filter(|direction| lines.is_open(*direction))
            .collect()
    }

    #[test]
    fn inside_a_cabin_spanning_several_chunks_every_line_is_blocked() {
        let solids = cabin(CABIN_MIN, CABIN_MAX);
        let record = record_of(&solids);
        for voxel in [
            IVec3::new(-39, -39, -39),
            IVec3::ZERO,
            IVec3::new(31, 32, 33),
            IVec3::new(69, 5, -10),
        ] {
            assert_eq!(
                open_directions(open_lines(&record, &solids, voxel)),
                [],
                "{voxel}"
            );
        }
    }

    #[test]
    fn in_line_with_a_doorway_only_the_doorways_axis_is_open() {
        let mut solids = cabin(CABIN_MIN, CABIN_MAX);
        let doorway = [IVec3::new(70, 10, 20), IVec3::new(70, 11, 20)];
        for voxel in doorway {
            solids.remove(&voxel);
        }
        let record = record_of(&solids);

        assert_eq!(
            open_directions(open_lines(&record, &solids, IVec3::new(-20, 10, 20))),
            [Direction::new(Axis::X, true)]
        );
        assert_eq!(
            open_directions(open_lines(&record, &solids, IVec3::new(50, 11, 20))),
            [Direction::new(Axis::X, true)]
        );
        assert_eq!(
            open_directions(open_lines(&record, &solids, IVec3::new(50, 12, 20))),
            []
        );
    }

    #[test]
    fn a_solid_two_chunks_along_a_row_blocks_the_line_past_a_missing_chunk() {
        let solids = Solids::from([IVec3::new(70, 5, 5)]);
        let record = record_of(&solids);

        let lines = open_lines(&record, &solids, IVec3::new(5, 5, 5));
        assert!(!lines.is_open(Direction::new(Axis::X, true)));
        assert_eq!(open_directions(lines).len(), 5);
    }

    #[test]
    fn a_solid_two_chunks_along_a_row_blocks_the_line_past_an_empty_one() {
        // The chunk between holds an opaque voxel, but not on the row.
        let solids = Solids::from([IVec3::new(70, 5, 5), IVec3::new(40, 6, 5)]);
        let record = record_of(&solids);

        let lines = open_lines(&record, &solids, IVec3::new(5, 5, 5));
        assert!(!lines.is_open(Direction::new(Axis::X, true)));
        assert_eq!(open_directions(lines).len(), 5);
    }

    #[test]
    fn a_voxels_own_chunk_counts_only_the_solids_past_it() {
        let solids = Solids::from([IVec3::new(10, 5, 5)]);
        let record = record_of(&solids);

        let before = open_lines(&record, &solids, IVec3::new(9, 5, 5));
        let after = open_lines(&record, &solids, IVec3::new(11, 5, 5));
        assert!(!before.is_open(Direction::new(Axis::X, true)));
        assert!(before.is_open(Direction::new(Axis::X, false)));
        assert!(after.is_open(Direction::new(Axis::X, true)));
        assert!(!after.is_open(Direction::new(Axis::X, false)));
    }

    /// Makes the voxels at `voxels` solid or open, in `solids` and in the
    /// record, and returns each flipped voxel with the direction its test
    /// flipped in.
    fn edit(
        record: &mut LineRecord,
        solids: &mut Solids,
        voxels: &[IVec3],
        make_solid: bool,
    ) -> HashSet<(IVec3, Direction)> {
        let passes = |solid: bool| match solid {
            true => LineVoxel::Opaque,
            false => LineVoxel::Open,
        };
        let changes: Vec<_> = voxels
            .iter()
            .map(|voxel| (*voxel, passes(solids.contains(voxel))))
            .collect();
        for voxel in voxels {
            if make_solid {
                solids.insert(*voxel);
            } else {
                solids.remove(voxel);
            }
        }
        flipped(&record.edit(changes, |voxel| passes(solids.contains(&voxel))))
    }

    fn flipped(flips: &[Flip]) -> HashSet<(IVec3, Direction)> {
        flips
            .iter()
            .flat_map(|flip| flip.voxels().map(move |voxel| (voxel, flip.direction)))
            .collect()
    }

    /// The voxels from `from` to `to` inclusive on the row along X at y 5 and
    /// z 5, each with `direction`.
    fn on_row(from: i32, to: i32, direction: Direction) -> HashSet<(IVec3, Direction)> {
        (from..=to)
            .map(|x| (IVec3::new(x, 5, 5), direction))
            .collect()
    }

    /// The flips along X on the row at y 5 and z 5.
    fn along_row(flips: HashSet<(IVec3, Direction)>) -> HashSet<(IVec3, Direction)> {
        flips
            .into_iter()
            .filter(|(voxel, direction)| {
                direction.axis == Axis::X && voxel.y == 5 && voxel.z == 5
            })
            .collect()
    }

    const TOWARD_X: Direction = Direction::new(Axis::X, true);
    const AWAY_FROM_X: Direction = Direction::new(Axis::X, false);

    #[test]
    fn a_chunks_first_solid_on_a_line_flips_it_up_to_the_nearest_chunk_holding_the_line()
    {
        // A solid in chunk -2 holds the row, and one in chunk 1 another row.
        let mut solids = Solids::from([IVec3::new(-50, 5, 5), IVec3::new(40, 6, 5)]);
        let mut record = record_of(&solids);

        let flips = along_row(edit(
            &mut record,
            &mut solids,
            &[IVec3::new(10, 5, 5)],
            true,
        ));

        // From past chunk -2's solid up to the new one, the line toward +X was
        // open and is now blocked. Toward -X, chunk -2 blocked it already.
        assert_eq!(flips, on_row(-49, 9, TOWARD_X));
    }

    #[test]
    fn a_solid_on_an_empty_row_flips_it_on_both_sides() {
        let mut solids = Solids::from([IVec3::new(-50, 6, 5), IVec3::new(80, 6, 5)]);
        let mut record = record_of(&solids);

        let flips = along_row(edit(
            &mut record,
            &mut solids,
            &[IVec3::new(10, 5, 5)],
            true,
        ));

        // The record's chunks run from -2 to 2 along X, so from voxel -64 to 95.
        let mut expected = on_row(-64, 9, TOWARD_X);
        expected.extend(on_row(11, 95, AWAY_FROM_X));
        assert_eq!(flips, expected);
    }

    #[test]
    fn clearing_a_chunks_last_solid_on_a_line_flips_it_back() {
        let mut solids = Solids::from([IVec3::new(-50, 5, 5), IVec3::new(40, 6, 5)]);
        let mut record = record_of(&solids);
        let voxel = IVec3::new(10, 5, 5);
        let set = edit(&mut record, &mut solids, &[voxel], true);

        let cleared = edit(&mut record, &mut solids, &[voxel], false);

        assert_eq!(cleared, set);
        assert_eq!(along_row(cleared), on_row(-49, 9, TOWARD_X));
    }

    #[test]
    fn a_solid_behind_nearer_blockers_flips_nothing() {
        let mut solids = cabin(CABIN_MIN, CABIN_MAX);
        let mut record = record_of(&solids);
        // Chunk 0 is all air inside the cabin, so this is its first solid on
        // each of the three lines through it.
        let voxel = IVec3::new(10, 10, 10);

        assert_eq!(
            edit(&mut record, &mut solids, &[voxel], true),
            HashSet::new()
        );
        assert_eq!(
            edit(&mut record, &mut solids, &[voxel], false),
            HashSet::new()
        );
    }

    /// The smallest and largest coordinate of a solid on each row that holds
    /// one, by axis and position across it.
    fn row_ends(solids: &Solids) -> HashMap<(Axis, IVec2), (i32, i32)> {
        let mut ends: HashMap<(Axis, IVec2), (i32, i32)> = HashMap::default();
        for voxel in solids {
            for axis in Axis::ALL {
                let (along, across) = axis.split(*voxel);
                let end = ends.entry((axis, across)).or_insert((along, along));
                *end = (end.0.min(along), end.1.max(along));
            }
        }
        ends
    }

    /// A voxel's line test worked out from the ends of the rows: open when no
    /// solid lies past the voxel on its row.
    fn line_test(
        ends: &HashMap<(Axis, IVec2), (i32, i32)>,
        voxel: IVec3,
        direction: Direction,
    ) -> bool {
        let (along, across) = direction.axis.split(voxel);
        match ends.get(&(direction.axis, across)) {
            None => true,
            Some((_, last)) if direction.positive => along > *last,
            Some((first, _)) => along < *first,
        }
    }

    /// The smallest and largest chunk positions holding one of the solids.
    fn chunk_bounds<'a>(
        solids: impl Iterator<Item = &'a IVec3>,
    ) -> Option<(IVec3, IVec3)> {
        solids
            .map(|voxel| chunk_containing(*voxel))
            .fold(None, |bounds, chunk| {
                Some(match bounds {
                    Some((min, max)) => (chunk.min(min), chunk.max(max)),
                    None => (chunk, chunk),
                })
            })
    }

    #[test]
    fn flips_from_random_edits_agree_with_every_line_test_worked_out_again() {
        use rand::{rngs::StdRng, RngExt, SeedableRng};

        let mut rng = StdRng::seed_from_u64(21);
        let mut solids = Solids::default();
        let mut record = LineRecord::default();
        // Voxels from -3 to 2 on each axis, so in chunks -1 and 0 on each.
        let random_voxel = |rng: &mut StdRng| {
            IVec3::new(
                rng.random_range(-3..3),
                rng.random_range(-3..3),
                rng.random_range(-3..3),
            )
        };
        for _ in 0..300 {
            let edited: Vec<IVec3> = (0..rng.random_range(1..4))
                .map(|_| random_voxel(&mut rng))
                .collect();
            let before = solids.clone();
            let flips = edit(&mut record, &mut solids, &edited, rng.random_bool(0.6));
            let (ends_before, ends_after) = (row_ends(&before), row_ends(&solids));

            // A voxel outside the chunks holding an opaque voxel always has an
            // open line, so its flips aren't reported. Only the rows holding a
            // solid can flip, so every other test stays as it was.
            let Some((low, high)) = chunk_bounds(before.iter().chain(&solids)) else {
                assert!(flips.is_empty());
                continue;
            };
            let checked = |voxel: &IVec3| {
                let chunk = chunk_containing(*voxel);
                chunk.cmpge(low).all()
                    && chunk.cmple(high).all()
                    && !before.contains(voxel)
                    && !solids.contains(voxel)
            };
            let flipped = |voxel: IVec3, direction: Direction| {
                line_test(&ends_before, voxel, direction)
                    != line_test(&ends_after, voxel, direction)
            };
            for (axis, across) in ends_before.keys().chain(ends_after.keys()) {
                let (from, to) = (axis.split(low).0, axis.split(high).0 + 1);
                for along in from * CHUNK_SIZE_I..to * CHUNK_SIZE_I {
                    let voxel = axis.join(along, *across);
                    for positive in [false, true] {
                        let direction = Direction::new(*axis, positive);
                        if checked(&voxel) && flipped(voxel, direction) {
                            assert!(
                                flips.contains(&(voxel, direction)),
                                "{voxel} {direction:?} not reported after editing {edited:?}"
                            );
                        }
                    }
                }
            }
            for (voxel, direction) in &flips {
                assert!(
                    !checked(voxel) || flipped(*voxel, *direction),
                    "{voxel} {direction:?} reported after editing {edited:?}"
                );
            }

            for voxel in [
                random_voxel(&mut rng),
                IVec3::new(-30, 1, 2),
                IVec3::new(20, -1, 31),
            ] {
                if !solids.contains(&voxel) {
                    let lines = open_lines(&record, &solids, voxel);
                    for direction in Direction::ALL {
                        assert_eq!(
                            lines.is_open(direction),
                            line_test(&ends_after, voxel, direction),
                            "{voxel} {direction:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn changing_the_filter_of_a_pane_reports_the_voxels_behind_it_up_to_the_nearest_opaque_one(
    ) {
        // A row along X at y 5 and z 5: stone at -50 and 80, glass at 10.
        let stone = [IVec3::new(-50, 5, 5), IVec3::new(80, 5, 5)];
        let pane = IVec3::new(10, 5, 5);
        let glass = |drop: f32| LineVoxel::Filtered([drop; 3]);
        let voxels: HashMap<IVec3, LineVoxel> = stone
            .iter()
            .map(|at| (*at, LineVoxel::Opaque))
            .chain([(pane, glass(0.0))])
            .collect();
        let passes = |voxels: &HashMap<IVec3, LineVoxel>, at: IVec3| {
            voxels.get(&at).copied().unwrap_or(LineVoxel::Open)
        };
        let mut record = LineRecord::default();
        for chunk in [-2, 0, 2] {
            let origin = IVec3::new(chunk, 0, 0) * CHUNK_SIZE_I;
            let held = voxels
                .iter()
                .filter(|(at, _)| chunk_containing(**at) == IVec3::new(chunk, 0, 0))
                .map(|(at, passes)| ((*at - origin).as_uvec3(), *passes));
            record.insert(IVec3::new(chunk, 0, 0), ChunkLines::of_voxels(held));
        }

        let mut dimmed = voxels.clone();
        dimmed.insert(pane, glass(2.0));
        let flips = along_row(flipped(
            &record.edit([(pane, glass(0.0))], |at| passes(&dimmed, at)),
        ));

        // Toward +X, the voxels from past the stone at -50 up to the pane
        // have lines through it. Toward -X, those from the pane to the stone
        // at 80.
        let mut expected = on_row(-49, 10, TOWARD_X);
        expected.extend(on_row(10, 79, AWAY_FROM_X));
        assert_eq!(flips, expected);
    }

    #[test]
    fn the_lines_past_a_chunk_sum_the_drops_of_their_filters_and_leave_out_blocked_ones()
    {
        let glass = |drop: f32| LineVoxel::Filtered([drop, drop, f32::INFINITY]);
        let mut record = LineRecord::default();
        // Along X, the line at (1, 2) holds two panes in chunk 1 and one in
        // chunk 2, and the line at (3, 4) a pane in chunk 1 and stone in
        // chunk 2.
        record.insert(
            IVec3::new(1, 0, 0),
            ChunkLines::of_voxels([
                (UVec3::new(0, 1, 2), glass(1.0)),
                (UVec3::new(5, 1, 2), glass(0.5)),
                (UVec3::new(0, 3, 4), glass(1.0)),
            ]),
        );
        record.insert(
            IVec3::new(2, 0, 0),
            ChunkLines::of_voxels([
                (UVec3::new(9, 1, 2), glass(2.0)),
                (UVec3::new(9, 3, 4), LineVoxel::Opaque),
            ]),
        );

        let past = record.lines_past(Axis::X, IVec2::ZERO, 0, true);
        assert_eq!(past.blocked[3], 1 << 4);
        assert_eq!(past.filtered[1], 1 << 2);
        assert_eq!(past.filtered[3], 0);
        assert_eq!(past.drops_at(1, 2), [3.5, 3.5, f32::INFINITY]);
        assert_eq!(past.drops_at(0, 0), [0.0; 3]);
    }

    #[test]
    fn a_chunks_masks_hold_exactly_the_lines_through_its_solids() {
        let solids = HashSet::from([
            UVec3::new(1, 2, 3),
            UVec3::new(1, 2, 7),
            UVec3::new(31, 0, 0),
        ]);
        let lines = ChunkLines::of(|voxel| solids.contains(&voxel));

        // A line along X is named by its (y, z), along Y by (x, z), along Z by (x, y).
        let uv = |u, v| UVec2::new(u, v);
        assert_eq!(
            lines_held(&lines, Axis::X),
            HashSet::from([uv(2, 3), uv(2, 7), uv(0, 0)])
        );
        assert_eq!(
            lines_held(&lines, Axis::Y),
            HashSet::from([uv(1, 3), uv(1, 7), uv(31, 0)])
        );
        assert_eq!(
            lines_held(&lines, Axis::Z),
            HashSet::from([uv(1, 2), uv(31, 0)])
        );
    }

    #[test]
    fn lines_of_opaque_voxels_alone_are_the_lines_of_those_voxels_as_opaque() {
        let opaque = [
            UVec3::new(1, 2, 3),
            UVec3::new(1, 2, 7),
            UVec3::new(31, 0, 0),
            UVec3::new(0, 31, 31),
        ];
        assert_eq!(
            ChunkLines::of_opaque(opaque),
            ChunkLines::of_voxels(opaque.map(|voxel| (voxel, LineVoxel::Opaque))),
        );
        assert_eq!(ChunkLines::of_opaque([]), ChunkLines::default());
    }

    #[test]
    fn an_empty_chunk_holds_no_line() {
        let lines = ChunkLines::of(|_| false);
        for axis in Axis::ALL {
            assert!(lines_held(&lines, axis).is_empty());
        }
    }
}
