//! The sky record
//!
//! This module keeps, for the level-0 chunk positions a world has seen, what
//! direct sky reads of each: which columns hold an opaque voxel, and the
//! light filters in the others. The column answer of a chunk takes in the
//! positions in the window of its sky rule: a column is clear only where no
//! position above holds an opaque voxel in it, and its drop is the sum of the
//! drops of the filters in it. So a chunk respawning under positions the
//! record still holds gets its exact direct sky on its first publish, however
//! long ago the chunks above it retired.
//!
//! Every generated level-0 chunk and every sky probe adds its position. The
//! record is a cache capped in bytes, forgetting the least recently used
//! positions first. Forgetting costs only time: a forgotten position is
//! probed again when a chunk below it needs it, and gives the same answer.
//!
//! # Light filters
//!
//! Each entry also keeps a mask of the columns holding a light filter, even
//! one that drops nothing, since sky fill doesn't count such a column as
//! clear. For those columns it keeps what their drops sum to, in one of
//! three forms, by what the position holds:
//!
//! - **Uniform:** a position all of one translucent material, such as
//!   water, keeps only the filter. Each column holds 32 voxels of it.
//! - **Counted:** a position whose filter voxels all hold one filter keeps
//!   the filter and a count of its voxels in each column. The drop of a
//!   column is the count times the drop of the filter. For example, 3 voxels
//!   of leaves at `dim(1.0)` drop 3 levels.
//! - **Summed:** a position mixing filters keeps the summed drop of each
//!   colour component in each column, in sixteenths of a level, a byte each,
//!   with 255 for a component the filters block.
//!
//! Counts are exact, where sums round to sixteenths of a level, and most
//! positions with filters hold one filter, such as the leaves of a forest.
//! Both forms keep bytes for the filter columns only, one a column for
//! counts and three for sums, so a canopy with gaps costs less than a full
//! position. All of it counts against the cap, and
//! grows with the filter columns of the positions seen. The record keeps
//! levels, not rounds, so a change of sky reach leaves it as it is.
//!
//! # Cells and edit stamps
//!
//! With sky fill on, each entry also holds the cells of its position for sky
//! fill: which of its 8-voxel cells are open and which have direct sky. The
//! sky fill field of a world counts against the cap of the record too.
//!
//! Each entry notes the edit stamp of its position when its voxels were
//! read. An entry whose position has been edited since reads as missing, so
//! a voxel edit never leaves a stale entry behind.

use std::collections::VecDeque;

use bevy::platform::collections::HashMap;
use bevy::prelude::*;

use super::fill::PositionCells;
use super::invalidation::Touched;
use super::sky::{Columns, Filtered, PerColumn};
use crate::translucency::LightFilter;

const CHUNK: usize = crate::chunk::CHUNK_SIZE_U as usize;

/// What an entry costs besides its mask, counted against the cap: its key,
/// its tag, its counts and its place in the eviction order.
const ENTRY_BYTES: usize = 64;

/// The bytes of a mask of a mixed position.
const MASK_BYTES: usize = std::mem::size_of::<Columns>();

/// The bytes of an entry's cells for sky fill.
const CELL_BYTES: usize = std::mem::size_of::<PositionCells>();

/// The smallest cap a world can set, so the record can hold a sky clearance's
/// worth of mixed positions.
pub(crate) const MIN_CAP: usize = 16 * (ENTRY_BYTES + MASK_BYTES);

/// Which columns of a chunk position hold an opaque voxel.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Mask {
    /// No column holds an opaque voxel.
    Clear,
    /// Every column holds an opaque voxel.
    Blocked,
    Mixed(Box<Columns>),
}

impl Mask {
    fn of(columns: &Columns) -> Self {
        if columns.iter().all(|column| *column == 0) {
            Mask::Clear
        } else if columns.iter().all(|column| *column == !0) {
            Mask::Blocked
        } else {
            Mask::Mixed(Box::new(*columns))
        }
    }

    fn columns(&self) -> Columns {
        match self {
            Mask::Clear => [0; CHUNK],
            Mask::Blocked => [!0; CHUNK],
            Mask::Mixed(columns) => **columns,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Mask::Mixed(_) => ENTRY_BYTES + MASK_BYTES,
            _ => ENTRY_BYTES,
        }
    }
}

/// The light filters in the columns of a chunk position, as the sky record
/// keeps them, in one of four forms by what the position holds.
///
/// Only the columns holding no opaque voxel count, since an opaque voxel
/// keeps direct sky out of its column whatever the filters drop. Counting
/// voxels keeps a position of one filter small and exact, which matters for
/// a forest, whose leaves fill many positions.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum ColumnFilters {
    /// No column holds a light filter.
    #[default]
    None,
    /// Every voxel holds this filter, 32 in each column, as in a position
    /// all of water.
    Uniform(LightFilter),
    /// Every filter voxel holds `filter`. `counts` holds how many voxels of
    /// it each of the `columns` holds, in the order of their bits.
    Counted {
        columns: Columns,
        filter: LightFilter,
        counts: Box<[u8]>,
    },
    /// The voxels hold more than one filter. `sums` holds the summed drop of
    /// red, green and blue in each of the `columns`, in the order of their
    /// bits, in sixteenths of a level. A sum of 255 blocks the component,
    /// since it drops 15.9 levels, more than any light holds.
    Summed {
        columns: Columns,
        sums: Box<[[u8; 3]]>,
    },
}

impl ColumnFilters {
    /// Returns the columns holding a light filter.
    pub fn columns(&self) -> Columns {
        match self {
            ColumnFilters::None => [0; CHUNK],
            ColumnFilters::Uniform(_) => [!0; CHUNK],
            ColumnFilters::Counted { columns, .. }
            | ColumnFilters::Summed { columns, .. } => *columns,
        }
    }

    /// Adds the filters of the position to `filtered`, the filters a column
    /// answer has summed so far: its columns, and the drop of each.
    ///
    /// For example, a column holding 3 voxels of leaves at `dim(1.0)` adds 3
    /// levels to the drop of each colour component of that column.
    pub fn add_to(&self, filtered: &mut Option<Box<Filtered>>) {
        match self {
            ColumnFilters::None => {}
            ColumnFilters::Uniform(filter) => {
                let filtered = filtered.get_or_insert_with(Default::default);
                let drops = filter.drops().map(|drop| CHUNK as f32 * drop);
                filtered.columns = [!0; CHUNK];
                for sums in filtered.drops.iter_mut() {
                    for (sum, drop) in sums.iter_mut().zip(drops) {
                        *sum += drop;
                    }
                }
            }
            ColumnFilters::Counted {
                columns,
                filter,
                counts,
            } => {
                let drops = filter.drops();
                add_each(columns, filtered, |index| {
                    drops.map(|drop| counts[index] as f32 * drop)
                });
            }
            ColumnFilters::Summed { columns, sums } => {
                add_each(columns, filtered, |index| sums[index].map(levels_of_sum));
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            ColumnFilters::None | ColumnFilters::Uniform(_) => 0,
            ColumnFilters::Counted { counts, .. } => MASK_BYTES + counts.len(),
            ColumnFilters::Summed { sums, .. } => MASK_BYTES + 3 * sums.len(),
        }
    }
}

/// The byte of a sum that blocks its colour component.
const BLOCKED: u8 = 255;

/// Returns a drop of `levels` in sixteenths of a level, as
/// [`ColumnFilters::Summed`] keeps it, or [`BLOCKED`] past what a byte holds.
pub(crate) fn sum_of_levels(levels: f32) -> u8 {
    let sixteenths = (levels * 16.0).round();
    if sixteenths >= BLOCKED as f32 {
        BLOCKED
    } else {
        sixteenths as u8
    }
}

/// Returns the levels a sum of `sixteenths` drops, infinite for
/// [`BLOCKED`].
pub(crate) fn levels_of_sum(sixteenths: u8) -> f32 {
    if sixteenths == BLOCKED {
        f32::INFINITY
    } else {
        sixteenths as f32 / 16.0
    }
}

/// Adds to `filtered` the `columns`, and to the drop of each the levels of
/// each colour component that `drop` gives for its place in the order of
/// their bits.
fn add_each(
    columns: &Columns,
    filtered: &mut Option<Box<Filtered>>,
    drop: impl Fn(usize) -> [f32; 3],
) {
    let filtered = filtered.get_or_insert_with(Default::default);
    let mut index = 0;
    for (x, column) in columns.iter().enumerate() {
        filtered.columns[x] |= column;
        let mut left = *column;
        while left != 0 {
            let z = left.trailing_zeros() as usize;
            left &= left - 1;
            let sums = &mut filtered.drops[x * CHUNK + z];
            for (sum, drop) in sums.iter_mut().zip(drop(index)) {
                *sum += drop;
            }
            index += 1;
        }
    }
}

/// Counts the voxels of each light filter in each column of a chunk
/// position, for [`ColumnFilters`].
///
/// A chunk, a sky probe and an edit all count a position this way, so each
/// gives the record the same form for the same voxels.
#[derive(Default)]
pub(crate) struct FilterCounts {
    counts: Vec<(LightFilter, Box<PerColumn<u8>>)>,
    /// The index in `counts` of the filter counted last, since voxels of one
    /// material come in runs.
    last: usize,
}

impl FilterCounts {
    /// Counts `count` more voxels of `filter` in the column at `x`, `z`.
    pub fn add(&mut self, x: usize, z: usize, filter: LightFilter, count: u8) {
        if self.counts.get(self.last).map(|(held, _)| *held) != Some(filter) {
            self.last = match self.counts.iter().position(|(held, _)| *held == filter) {
                Some(index) => index,
                None => {
                    self.counts.push((filter, Box::new([0; CHUNK * CHUNK])));
                    self.counts.len() - 1
                }
            };
        }
        self.counts[self.last].1[x * CHUNK + z] += count;
    }

    /// Returns the counts as the record keeps them, leaving out the columns
    /// set in `opaque`.
    pub fn finish(self, opaque: &Columns) -> ColumnFilters {
        let mut columns = [0u32; CHUNK];
        for (_, counts) in &self.counts {
            for (x, column) in columns.iter_mut().enumerate() {
                for z in 0..CHUNK {
                    if counts[x * CHUNK + z] > 0 {
                        *column |= 1 << z;
                    }
                }
            }
        }
        for (column, opaque) in columns.iter_mut().zip(opaque) {
            *column &= !opaque;
        }
        if columns.iter().all(|column| *column == 0) {
            return ColumnFilters::None;
        }
        let in_order = |value: &dyn Fn(usize) -> u8| -> Box<[u8]> {
            let mut values = Vec::new();
            for (x, column) in columns.iter().enumerate() {
                let mut left = *column;
                while left != 0 {
                    let z = left.trailing_zeros() as usize;
                    left &= left - 1;
                    values.push(value(x * CHUNK + z));
                }
            }
            values.into_boxed_slice()
        };
        if let [(filter, counts)] = &self.counts[..] {
            if counts.iter().all(|count| *count as usize == CHUNK) {
                return ColumnFilters::Uniform(*filter);
            }
            return ColumnFilters::Counted {
                columns,
                filter: *filter,
                counts: in_order(&|index| counts[index]),
            };
        }
        let mut sums = Vec::new();
        for (x, column) in columns.iter().enumerate() {
            let mut left = *column;
            while left != 0 {
                let z = left.trailing_zeros() as usize;
                left &= left - 1;
                let mut levels = [0.0f32; 3];
                for (filter, counts) in &self.counts {
                    let count = counts[x * CHUNK + z];
                    if count == 0 {
                        continue;
                    }
                    for (sum, drop) in levels.iter_mut().zip(filter.drops()) {
                        *sum += count as f32 * drop;
                    }
                }
                sums.push(levels.map(sum_of_levels));
            }
        }
        ColumnFilters::Summed {
            columns,
            sums: sums.into_boxed_slice(),
        }
    }
}

/// What the record holds for a position: the columns holding an opaque voxel,
/// and the light filters in the others.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Recorded {
    pub opaque: Columns,
    pub filters: ColumnFilters,
}

impl Recorded {
    /// Returns the columns holding an opaque voxel or a light filter, which
    /// sky fill doesn't count as clear.
    pub fn closed_for_fill(&self) -> Columns {
        let filters = self.filters.columns();
        std::array::from_fn(|x| self.opaque[x] | filters[x])
    }
}

struct Entry {
    mask: Mask,
    filters: ColumnFilters,
    /// With sky fill on, the position's cells.
    cells: Option<PositionCells>,
    /// The position's edit stamp when its voxels were read.
    edits: u64,
    /// When it was last read or written, on the record's clock.
    used: u64,
}

/// The sky record of one world.
pub(crate) struct SkyRecord {
    entries: HashMap<IVec3, Entry>,
    /// Positions in the order they were used, oldest first. A position used
    /// again is pushed again, and its older place is skipped when evicting.
    order: VecDeque<(IVec3, u64)>,
    clock: u64,
    bytes: usize,
    cap: usize,
    /// Changes whenever the record forgets positions whose voxels changed,
    /// or is emptied, so work that read the record before can tell.
    generation: u64,
    /// Entries forgotten to stay within the cap.
    pub evictions: u64,
    /// Whether entries keep their cells for sky fill.
    keeps_cells: bool,
    /// The bytes of the world's sky fill field, counted against the cap.
    field_bytes: usize,
    /// With sky fill on, the positions whose cells were recorded since
    /// [`take_noted`](Self::take_noted), those forgotten since
    /// [`take_forgotten`](Self::take_forgotten), and those forgotten because
    /// their voxels changed since [`take_changed`](Self::take_changed).
    noted: Vec<IVec3>,
    forgotten: Vec<IVec3>,
    changed: Vec<IVec3>,
}

impl SkyRecord {
    /// An empty record holding at most `cap` bytes.
    pub fn new(cap: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            clock: 0,
            bytes: 0,
            cap,
            generation: 0,
            evictions: 0,
            keeps_cells: false,
            field_bytes: 0,
            noted: Vec::new(),
            forgotten: Vec::new(),
            changed: Vec::new(),
        }
    }

    /// Whether entries keep their cells for sky fill.
    pub fn keeps_cells(&self) -> bool {
        self.keeps_cells
    }

    /// Makes entries keep their cells for sky fill from now on, or drops
    /// every entry's cells.
    pub fn set_keeps_cells(&mut self, keeps: bool) {
        self.keeps_cells = keeps;
        if !keeps {
            for entry in self.entries.values_mut() {
                if entry.cells.take().is_some() {
                    self.bytes -= CELL_BYTES;
                }
            }
            self.noted.clear();
            self.forgotten.clear();
            self.changed.clear();
            self.field_bytes = 0;
        }
    }

    /// Counts `bytes` of the world's sky fill field against the cap,
    /// forgetting the least recently used positions past it.
    pub fn set_field_bytes(&mut self, bytes: usize) {
        self.field_bytes = bytes;
        self.evict_past_cap();
    }

    /// The cells of `position`, if the record holds them, made at edit stamp
    /// `edits`.
    pub fn cells(&mut self, position: IVec3, edits: u64) -> Option<PositionCells> {
        let entry = self.entries.get(&position)?;
        if entry.edits != edits {
            self.remove(position);
            return None;
        }
        entry.cells
    }

    /// Records which cells of `position` have direct sky, if the record holds
    /// its cells.
    pub fn set_direct(&mut self, position: IVec3, direct: u64) {
        if let Some(cells) = self
            .entries
            .get_mut(&position)
            .and_then(|entry| entry.cells.as_mut())
        {
            cells.direct = direct;
        }
    }

    /// The positions whose cells the record holds, with those cells.
    pub fn all_cells(&self) -> Vec<(IVec3, PositionCells)> {
        self.entries
            .iter()
            .filter_map(|(position, entry)| Some((*position, entry.cells?)))
            .collect()
    }

    /// The positions whose cells were recorded since this was last called.
    pub fn take_noted(&mut self) -> Vec<IVec3> {
        std::mem::take(&mut self.noted)
    }

    /// The positions whose entries were forgotten since this was last called.
    pub fn take_forgotten(&mut self) -> Vec<IVec3> {
        std::mem::take(&mut self.forgotten)
    }

    /// The positions whose entries [`forget_changed`](Self::forget_changed)
    /// forgot since this was last called. Unlike a position forgotten to
    /// stay within the cap, each is worth reading again.
    pub fn take_changed(&mut self) -> Vec<IVec3> {
        std::mem::take(&mut self.changed)
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns what the record holds for `position`: the columns holding an
    /// opaque voxel, and the light filters in the others. Returns `None` if
    /// the record doesn't hold the position, or holds an entry made before
    /// the edit stamp moved from `edits`.
    pub fn get(&mut self, position: IVec3, edits: u64) -> Option<Recorded> {
        let entry = self.entries.get_mut(&position)?;
        if entry.edits != edits {
            self.remove(position);
            return None;
        }
        self.clock += 1;
        entry.used = self.clock;
        self.order.push_back((position, self.clock));
        let recorded = Recorded {
            opaque: entry.mask.columns(),
            filters: entry.filters.clone(),
        };
        self.compact();
        Some(recorded)
    }

    /// Records the columns holding an opaque voxel at `position`, and the
    /// light filters `filters` in the others, read at edit stamp `edits`. It
    /// forgets the least recently used positions if the record grows past
    /// its cap.
    ///
    /// With sky fill on, `open` holds the position's open cells, if known.
    /// Their direct sky is recorded later, with
    /// [`set_direct`](Self::set_direct).
    pub fn insert(
        &mut self,
        position: IVec3,
        columns: &Columns,
        filters: ColumnFilters,
        open: Option<u64>,
        edits: u64,
    ) {
        self.remove(position);
        let mask = Mask::of(columns);
        self.clock += 1;
        self.bytes += mask.bytes() + filters.bytes();
        let cells = open
            .filter(|_| self.keeps_cells)
            .map(|open| PositionCells { open, direct: 0 });
        if cells.is_some() {
            self.bytes += CELL_BYTES;
            self.noted.push(position);
        }
        self.entries.insert(
            position,
            Entry {
                mask,
                filters,
                cells,
                edits,
                used: self.clock,
            },
        );
        self.order.push_back((position, self.clock));
        self.evict_past_cap();
    }

    /// Forgets the mask of `position`, as when the voxels there can't be
    /// read. Work that read the position before stays current only while its
    /// edit stamp does.
    pub fn forget(&mut self, position: IVec3) {
        self.remove(position);
    }

    /// Holds at most `cap` bytes from now on, forgetting the least recently
    /// used positions past it.
    pub fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
        self.evict_past_cap();
    }

    fn evict_past_cap(&mut self) {
        while self.bytes + self.field_bytes > self.cap {
            let Some((oldest, used)) = self.order.pop_front() else {
                break;
            };
            if self
                .entries
                .get(&oldest)
                .is_some_and(|entry| entry.used == used)
            {
                self.remove(oldest);
                self.evictions += 1;
            }
        }
        self.compact();
    }

    /// Forgets every position, as evicting all of them would.
    #[cfg(test)]
    pub fn forget_all(&mut self) {
        if self.keeps_cells {
            self.forgotten.extend(self.entries.keys().copied());
        }
        self.entries.clear();
        self.order.clear();
        self.bytes = 0;
    }

    /// Forgets every position that holds a light filter, and makes the masks
    /// of work that read the record before stale, as after a change of the
    /// light filters of the world.
    ///
    /// The positions holding no filter stay, since such a change leaves
    /// their entries as they are. Its cost grows with the positions of the
    /// record.
    pub fn forget_filtered(&mut self) {
        let filtered: Vec<IVec3> = self
            .entries
            .iter()
            .filter(|(_, entry)| !matches!(entry.filters, ColumnFilters::None))
            .map(|(position, _)| *position)
            .collect();
        for position in filtered {
            self.remove(position);
        }
        self.compact();
        self.generation += 1;
    }

    /// Forgets every position of `touched`, whose voxels the generator
    /// changed, and makes the masks of work that read the record before
    /// stale, as after an invalidation.
    ///
    /// Its cost grows with the positions of `touched` or with those of the
    /// record, whichever are fewer.
    pub fn forget_changed(&mut self, touched: &Touched) {
        let positions: Vec<IVec3> = if touched.count() <= self.entries.len() as u64 {
            touched
                .positions()
                .filter(|position| self.entries.contains_key(position))
                .collect()
        } else {
            self.entries
                .keys()
                .copied()
                .filter(|position| touched.contains(*position))
                .collect()
        };
        for position in positions {
            if self.take_entry(position) {
                self.changed.push(position);
            }
        }
        self.compact();
        self.generation += 1;
    }

    /// Forgets every position, and makes the masks of work that read the
    /// record before stale, as after the world's lookups change.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.bytes = 0;
        self.generation += 1;
    }

    /// The positions whose entries hold a light filter.
    #[cfg(test)]
    pub fn positions_with_filters(&self) -> Vec<IVec3> {
        self.entries
            .iter()
            .filter(|(_, entry)| !matches!(entry.filters, ColumnFilters::None))
            .map(|(position, _)| *position)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The bytes of the world's sky fill field it counts against its cap.
    pub fn field_bytes(&self) -> usize {
        self.field_bytes
    }

    fn remove(&mut self, position: IVec3) {
        if self.take_entry(position) {
            self.forgotten.push(position);
        }
    }

    /// Drops the entry of `position`, and returns whether it held cells.
    fn take_entry(&mut self, position: IVec3) -> bool {
        let Some(entry) = self.entries.remove(&position) else {
            return false;
        };
        self.bytes -= entry.mask.bytes() + entry.filters.bytes();
        if entry.cells.is_some() {
            self.bytes -= CELL_BYTES;
        }
        entry.cells.is_some()
    }

    /// Drops the eviction order's skipped places once they outnumber the
    /// entries.
    fn compact(&mut self) {
        if self.order.len() <= 2 * self.entries.len() + 64 {
            return;
        }
        let entries = &self.entries;
        self.order.retain(|(position, used)| {
            entries.get(position).is_some_and(|e| e.used == *used)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tree of a forest: the voxel at the base of its trunk, the height of
    /// its trunk and the radius of its crown, one in each cell of 9 voxels.
    fn tree_in(cell: IVec2) -> (IVec3, i32, i32) {
        let hash = (cell.x as u32)
            .wrapping_mul(0x9e37_79b9)
            .wrapping_add((cell.y as u32).wrapping_mul(0x85eb_ca6b))
            .rotate_left(13)
            .wrapping_mul(0xc2b2_ae35);
        let base = IVec3::new(
            cell.x * 9 + (hash >> 8) as i32 % 4,
            28,
            cell.y * 9 + (hash >> 16) as i32 % 4,
        );
        (
            base,
            5 + (hash >> 4) as i32 % 4,
            3 + (hash >> 24) as i32 % 2,
        )
    }

    #[test]
    fn a_forest_of_leaves_at_spawning_distance_50_keeps_its_sky_record_under_the_default_cap(
    ) {
        let leaves = LightFilter::dim(1.0);
        let cap = 16 * 1024 * 1024;
        let mut record = SkyRecord::new(cap);
        let distance = 50;
        let mut with_leaves = 0;
        for cz in -distance..=distance {
            for cx in -distance..=distance {
                if cx * cx + cz * cz > distance * distance {
                    continue;
                }
                // The ground below y = 28 blocks every column of the
                // positions holding it, and the air above the trees blocks
                // none.
                record.insert(
                    IVec3::new(cx, -1, cz),
                    &[!0; CHUNK],
                    ColumnFilters::None,
                    None,
                    0,
                );
                record.insert(
                    IVec3::new(cx, 0, cz),
                    &[!0; CHUNK],
                    ColumnFilters::None,
                    None,
                    0,
                );
                for y in 2..=3 {
                    record.insert(
                        IVec3::new(cx, y, cz),
                        &[0; CHUNK],
                        ColumnFilters::None,
                        None,
                        0,
                    );
                }
                // The crowns of the trees, from y = 32 up, and their trunks.
                let mut opaque = [0u32; CHUNK];
                let mut counts = FilterCounts::default();
                for z in 0..CHUNK as i32 {
                    for x in 0..CHUNK as i32 {
                        let at = IVec2::new(cx * 32 + x, cz * 32 + z);
                        let cell = IVec2::new(at.x.div_euclid(9), at.y.div_euclid(9));
                        let mut count = 0;
                        for y in 32..64 {
                            let p = IVec3::new(at.x, y, at.y);
                            let mut leaf = false;
                            for dz in -1..=1 {
                                for dx in -1..=1 {
                                    let (base, height, radius) =
                                        tree_in(cell + IVec2::new(dx, dz));
                                    let top = base + IVec3::Y * height;
                                    if p.xz() == base.xz() && p.y < top.y {
                                        opaque[x as usize] |= 1 << z;
                                    }
                                    leaf |= (p - top).length_squared() <= radius * radius;
                                }
                            }
                            count += leaf as u8;
                        }
                        if count > 0 {
                            counts.add(x as usize, z as usize, leaves, count);
                        }
                    }
                }
                let filters = counts.finish(&opaque);
                with_leaves += (filters != ColumnFilters::None) as u32;
                record.insert(IVec3::new(cx, 1, cz), &opaque, filters, None, 0);
            }
        }
        assert!(with_leaves > 7000, "{with_leaves} positions hold leaves");
        assert_eq!(record.evictions, 0, "{} bytes", record.bytes());
        assert!(record.bytes() <= cap);
    }
}
