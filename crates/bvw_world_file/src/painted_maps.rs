//! Painted map sections
//!
//! This module reads and writes cells for the maps declared in a
//! `bvw:terrain` section. Each map has a section of kind [`CUE_MAP_KIND`] or
//! [`VALUE_MAP_KIND`] with the map key in [`PAINTED_MAP_ATTRIBUTE`]. Each
//! region of columns at [`LEVEL`] with a painted cell contributes one part.
//!
//! See `docs/world-file-format/kinds/bvw-terrain-cue-map.md` and
//! `bvw-terrain-value-map.md` for the two layouts.
//!
//! This module reads and writes one part of either: [`CueCells`] in
//! `bvw:cue-cells` and [`ValueCells`] in `bvw:value-cells`, laid out as
//! `docs/world-file-format/encodings/bvw-cue-cells.md` and
//! `bvw-value-cells.md` say. A part holds the `region_edge²` cells of its
//! region of columns as two planes of a byte a cell, each row by row, x
//! fastest, so cell `(i, j)` is the `i + j · region_edge`-th of each plane.
//! [`geometry`](super::geometry) places a region of columns' cells among the
//! columns.
//!
//! Nothing here reads the settings, so the crate checks no rule of these
//! sections that needs them, such as whether the map a section names is in
//! the settings, and refuses no file over them. The terrain's checker finds
//! those problems, wherever painted maps are read.

use std::fmt;

use glam::UVec2;

/// The kind of the section that holds a cue map's cells.
pub const CUE_MAP_KIND: &str = "bvw:terrain-cue-map";

/// The kind of the section that holds a value map's cells.
pub const VALUE_MAP_KIND: &str = "bvw:terrain-value-map";

/// The encoding of a cue map's cells, [`CUE_MAP_KIND`]'s one encoding.
pub const CUE_CELLS: &str = "bvw:cue-cells";

/// The encoding of a value map's cells, [`VALUE_MAP_KIND`]'s one encoding.
pub const VALUE_CELLS: &str = "bvw:value-cells";

/// The attribute in which a painted map section names the key of its painted
/// map, as the settings of `bvw:terrain` write keys.
pub const PAINTED_MAP_ATTRIBUTE: &str = "painted_map";

/// The LOD level of every part of a painted map section: a cell every 8
/// columns on each axis. A reader ignores a part at another level.
pub const LEVEL: u8 = 3;

/// One cell of a cue map: the slot of the map cue it holds, or none, and
/// how strongly the cue is painted there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CueCell {
    /// The `slot` of the map's cue the cell holds, 1 to 255, or 0 for
    /// unpainted.
    pub slot: u8,
    /// The level the cue is painted at, 0 to 255 for 0 to 1. An unpainted
    /// cell's is 0.
    pub level: u8,
}

impl CueCell {
    /// An unpainted cell, which holds no cue.
    pub const UNPAINTED: Self = Self { slot: 0, level: 0 };

    /// Returns whether the cell holds a cue.
    pub fn is_painted(self) -> bool {
        self.slot != 0
    }
}

/// The cells of one region of columns of a cue map, as a part of
/// `bvw:cue-cells` holds them: a plane of their slots and a plane of their
/// levels.
///
/// A reader ignores the level of an unpainted cell, so here it reads as 0,
/// however it was written, and a writer writes 0 there.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CueCells {
    region_edge: u32,
    slots: Vec<u8>,
    levels: Vec<u8>,
}

impl CueCells {
    /// The cells of a region of columns in a file whose level-0 regions span
    /// `region_edge` voxels, from their two planes, `slots` and `levels`,
    /// each of `region_edge²` bytes in row order, x fastest. The level of an
    /// unpainted cell is taken as 0.
    ///
    /// # Panics
    ///
    /// When either plane isn't `region_edge²` bytes.
    pub fn from_planes(region_edge: u32, slots: Vec<u8>, mut levels: Vec<u8>) -> Self {
        let cells = cell_count(region_edge);
        assert_eq!(slots.len(), cells, "the slots of {cells} cells");
        assert_eq!(levels.len(), cells, "the levels of {cells} cells");
        for (level, &slot) in levels.iter_mut().zip(&slots) {
            if slot == 0 {
                *level = 0;
            }
        }
        Self {
            region_edge,
            slots,
            levels,
        }
    }

    /// Decodes a part of `bvw:cue-cells`, after decompression, in a file
    /// whose level-0 regions span `region_edge` voxels. It fails when it
    /// isn't two bytes for each of the region of columns' `region_edge²`
    /// cells, the one way such a part fails.
    pub fn decode(bytes: &[u8], region_edge: u32) -> Result<Self, CellsError> {
        let (slots, levels) = planes(bytes, region_edge)?;
        Ok(Self::from_planes(
            region_edge,
            slots.to_vec(),
            levels.to_vec(),
        ))
    }

    /// Returns the bytes of the part, before compression: the slots, then
    /// the levels. The same cells always give the same bytes.
    pub fn encode(&self) -> Vec<u8> {
        [&self.slots[..], &self.levels[..]].concat()
    }

    /// Returns the width, in voxels, of the level-0 regions of the file the
    /// cells are of: the region of columns holds `region_edge²` cells.
    pub fn region_edge(&self) -> u32 {
        self.region_edge
    }

    /// Returns the slot of each cell, in row order, x fastest.
    pub fn slots(&self) -> &[u8] {
        &self.slots
    }

    /// Returns the level of each cell, in row order, x fastest, 0 in each
    /// unpainted cell.
    pub fn levels(&self) -> &[u8] {
        &self.levels
    }

    /// Returns the cell `(i, j)` of the region of columns.
    ///
    /// # Panics
    ///
    /// When `i` or `j` is `region_edge` or more.
    pub fn cell(&self, cell: UVec2) -> CueCell {
        let at = place(cell, self.region_edge);
        CueCell {
            slot: self.slots[at],
            level: self.levels[at],
        }
    }

    /// Returns whether any cell holds a cue, so that a writer lists the
    /// region of columns.
    pub fn is_painted(&self) -> bool {
        self.slots.iter().any(|&slot| slot != 0)
    }
}

/// The cells of one region of columns of a value map, as a part of
/// `bvw:value-cells` holds them: a plane of the high bytes of their 16-bit
/// values and a plane of the low bytes.
///
/// A value of 0 to 65,535 is 0 to 1, and 0 is unpainted.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueCells {
    region_edge: u32,
    high: Vec<u8>,
    low: Vec<u8>,
}

impl ValueCells {
    /// The cells of a region of columns in a file whose level-0 regions span
    /// `region_edge` voxels, from their two planes, `high` and `low`, the
    /// high and the low bytes of the 16-bit value of each cell, each plane of
    /// `region_edge²` bytes in row order, x fastest.
    ///
    /// # Panics
    ///
    /// When either plane isn't `region_edge²` bytes.
    pub fn from_planes(region_edge: u32, high: Vec<u8>, low: Vec<u8>) -> Self {
        let cells = cell_count(region_edge);
        assert_eq!(high.len(), cells, "the high bytes of {cells} cells");
        assert_eq!(low.len(), cells, "the low bytes of {cells} cells");
        Self {
            region_edge,
            high,
            low,
        }
    }

    /// Decodes a part of `bvw:value-cells`, after decompression, in a file
    /// whose level-0 regions span `region_edge` voxels. It fails when it
    /// isn't two bytes for each of the region of columns' `region_edge²`
    /// cells, the one way such a part fails.
    pub fn decode(bytes: &[u8], region_edge: u32) -> Result<Self, CellsError> {
        let (high, low) = planes(bytes, region_edge)?;
        Ok(Self::from_planes(region_edge, high.to_vec(), low.to_vec()))
    }

    /// Returns the bytes of the part, before compression: the high bytes,
    /// then the low bytes. The same cells always give the same bytes.
    pub fn encode(&self) -> Vec<u8> {
        [&self.high[..], &self.low[..]].concat()
    }

    /// Returns the width, in voxels, of the level-0 regions of the file the
    /// cells are of: the region of columns holds `region_edge²` cells.
    pub fn region_edge(&self) -> u32 {
        self.region_edge
    }

    /// Returns the high byte of each cell's value, in row order, x fastest.
    pub fn high_bytes(&self) -> &[u8] {
        &self.high
    }

    /// Returns the low byte of each cell's value, in row order, x fastest.
    pub fn low_bytes(&self) -> &[u8] {
        &self.low
    }

    /// Returns the 16-bit value of the cell `(i, j)` of the region of
    /// columns, 0 to 65,535 for 0 to 1.
    ///
    /// # Panics
    ///
    /// When `i` or `j` is `region_edge` or more.
    pub fn value(&self, cell: UVec2) -> u16 {
        let at = place(cell, self.region_edge);
        u16::from_be_bytes([self.high[at], self.low[at]])
    }

    /// Returns whether any cell is above 0, so that a writer lists the
    /// region of columns.
    pub fn is_painted(&self) -> bool {
        self.high.iter().chain(&self.low).any(|&byte| byte != 0)
    }
}

/// Why a part of `bvw:cue-cells` or `bvw:value-cells` doesn't decode: it
/// isn't the two planes of its region of columns' cells long. It is the one
/// way such a part fails, and it fails for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellsError {
    /// The bytes the part takes: two for each of `region_edge²` cells.
    pub expected: usize,
    /// The bytes it is.
    pub found: usize,
}

impl fmt::Display for CellsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { expected, found } = self;
        write!(
            f,
            "The part is {found} bytes, where the two planes of its region of columns' {} \
             cells take {expected}",
            expected / 2
        )
    }
}

impl std::error::Error for CellsError {}

/// Returns the cells of a region of columns in a file whose level-0 regions
/// span `region_edge` voxels: `region_edge²`.
fn cell_count(region_edge: u32) -> usize {
    (region_edge as usize).saturating_pow(2)
}

/// Returns the place of the cell `(i, j)` in a plane of a region of columns
/// `region_edge` cells wide.
fn place(cell: UVec2, region_edge: u32) -> usize {
    assert!(
        cell.x < region_edge && cell.y < region_edge,
        "cell {cell} of a region of columns {region_edge} cells wide"
    );
    cell.x as usize + cell.y as usize * region_edge as usize
}

/// Returns the two planes of the part `bytes`, in a file whose level-0
/// regions span `region_edge` voxels.
fn planes(bytes: &[u8], region_edge: u32) -> Result<(&[u8], &[u8]), CellsError> {
    let cells = cell_count(region_edge);
    let expected = cells.saturating_mul(2);
    if bytes.len() != expected {
        return Err(CellsError {
            expected,
            found: bytes.len(),
        });
    }
    Ok(bytes.split_at(cells))
}

#[cfg(test)]
mod tests {
    use glam::UVec2;

    use super::*;

    /// Returns the place in a plane of the cell `(i, j)` of a region of
    /// columns `edge` cells wide: row by row, x fastest.
    fn at(edge: u32, (i, j): (u32, u32)) -> usize {
        (i + j * edge) as usize
    }

    #[test]
    fn cue_cells_decode_as_they_were_encoded_at_region_edges_32_and_64() {
        for edge in [32, 64] {
            let n = (edge * edge) as usize;
            let (mut slots, mut levels) = (vec![0; n], vec![0; n]);
            let painted = [
                ((0, 0), 1, 0),
                ((1, 0), 2, 128),
                ((edge - 1, 3), 255, 255),
                ((5, edge - 1), 9, 1),
            ];
            for (cell, slot, level) in painted {
                slots[at(edge, cell)] = slot;
                levels[at(edge, cell)] = level;
            }
            let cells = CueCells::from_planes(edge, slots.clone(), levels.clone());
            let bytes = cells.encode();
            assert_eq!(bytes.len(), 2 * n, "at {edge}");

            let read = CueCells::decode(&bytes, edge).unwrap();
            assert_eq!(read, cells, "at {edge}");
            assert_eq!((read.slots(), read.levels()), (&slots[..], &levels[..]));
            for ((i, j), slot, level) in painted {
                assert_eq!(read.cell(UVec2::new(i, j)), CueCell { slot, level });
            }
            assert_eq!(read.cell(UVec2::new(2, 0)), CueCell::UNPAINTED);
            assert_eq!(read.encode(), bytes, "at {edge}");
        }
    }

    #[test]
    fn a_cue_cell_holds_slot_255_at_level_255() {
        let mut bytes = vec![0; 2 * 32 * 32];
        bytes[at(32, (31, 31))] = 255;
        bytes[32 * 32 + at(32, (31, 31))] = 255;
        let cells = CueCells::decode(&bytes, 32).unwrap();
        assert_eq!(
            cells.cell(UVec2::new(31, 31)),
            CueCell {
                slot: 255,
                level: 255
            }
        );
        assert_eq!(cells.encode(), bytes);
    }

    #[test]
    fn the_level_of_an_unpainted_cue_cell_reads_as_0_and_is_written_as_0() {
        let n = 32 * 32;
        let mut bytes = vec![0; 2 * n];
        // Cell (3, 0) is unpainted with a level of 200, and cell (4, 0)
        // holds slot 1 at 200.
        bytes[n + 3] = 200;
        bytes[4] = 1;
        bytes[n + 4] = 200;
        let cells = CueCells::decode(&bytes, 32).unwrap();
        assert_eq!(cells.cell(UVec2::new(3, 0)), CueCell::UNPAINTED);
        assert_eq!(
            cells.cell(UVec2::new(4, 0)),
            CueCell {
                slot: 1,
                level: 200
            }
        );

        // The same cells, however their unpainted levels were written, give
        // the same bytes, a level of 0 in each unpainted cell.
        let mut written = bytes.clone();
        written[n + 3] = 0;
        assert_eq!(cells.encode(), written);
        assert_eq!(CueCells::decode(&written, 32).unwrap(), cells);
        let mut levels = vec![0; n];
        levels[3] = 7;
        levels[4] = 200;
        let mut slots = vec![0; n];
        slots[4] = 1;
        assert_eq!(CueCells::from_planes(32, slots, levels), cells);
    }

    #[test]
    fn value_cells_decode_as_they_were_encoded_at_region_edges_32_and_64() {
        for edge in [32, 64] {
            let n = (edge * edge) as usize;
            let (mut high, mut low) = (vec![0; n], vec![0; n]);
            let painted = [
                ((0, 0), 1),
                ((1, 0), 256),
                ((edge - 1, 3), 65535),
                ((5, edge - 1), 0x1234),
            ];
            for (cell, value) in painted {
                [high[at(edge, cell)], low[at(edge, cell)]] = u16::to_be_bytes(value);
            }
            let cells = ValueCells::from_planes(edge, high.clone(), low.clone());
            let bytes = cells.encode();
            assert_eq!(bytes.len(), 2 * n, "at {edge}");

            let read = ValueCells::decode(&bytes, edge).unwrap();
            assert_eq!(read, cells, "at {edge}");
            assert_eq!((read.high_bytes(), read.low_bytes()), (&high[..], &low[..]));
            for ((i, j), value) in painted {
                assert_eq!(read.value(UVec2::new(i, j)), value, "at {edge}");
            }
            assert_eq!(read.value(UVec2::new(2, 0)), 0);
            assert_eq!(read.encode(), bytes, "at {edge}");
        }
    }

    #[test]
    fn a_value_cell_reads_its_high_byte_then_its_low_byte_as_16_bits() {
        let n = 32 * 32;
        let mut bytes = vec![0; 2 * n];
        // 1 is a low byte of 1; 256 a high byte of 1; 65,535 both bytes.
        bytes[n] = 1;
        bytes[1] = 1;
        bytes[2] = 0xff;
        bytes[n + 2] = 0xff;
        let cells = ValueCells::decode(&bytes, 32).unwrap();
        let values: Vec<u16> = (0..4).map(|i| cells.value(UVec2::new(i, 0))).collect();
        assert_eq!(values, [1, 256, 65535, 0]);
    }

    #[test]
    fn a_part_a_byte_short_or_long_fails_naming_both_lengths() {
        for edge in [32, 64] {
            let expected = (2 * edge * edge) as usize;
            for found in [expected - 1, expected + 1] {
                let bytes = vec![0; found];
                let error = CellsError { expected, found };
                assert_eq!(CueCells::decode(&bytes, edge), Err(error));
                assert_eq!(ValueCells::decode(&bytes, edge), Err(error));
            }
        }
    }

    #[test]
    fn cells_say_whether_any_is_painted() {
        let n = 32 * 32;
        let unpainted = vec![0; 2 * n];
        assert!(!CueCells::decode(&unpainted, 32).unwrap().is_painted());
        assert!(!ValueCells::decode(&unpainted, 32).unwrap().is_painted());

        // A level with no slot paints nothing.
        let mut level_only = unpainted.clone();
        level_only[n + 9] = 255;
        assert!(!CueCells::decode(&level_only, 32).unwrap().is_painted());

        let mut last = unpainted.clone();
        last[n - 1] = 1;
        let cells = CueCells::decode(&last, 32).unwrap();
        assert!(cells.is_painted());
        assert!(cells.cell(UVec2::new(31, 31)).is_painted());
        assert!(!cells.cell(UVec2::new(30, 31)).is_painted());
        assert!(ValueCells::decode(&last, 32).unwrap().is_painted());
        let mut low = unpainted;
        low[2 * n - 1] = 1;
        assert!(ValueCells::decode(&low, 32).unwrap().is_painted());
    }
}
