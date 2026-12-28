//! The geometry of the format
//!
//! This module holds the rules that place content on the voxel grid, as the
//! Regions, Regions of columns and Chunks entries of the envelope page and
//! the `bvw:paletted` and `bvw:coarse-voxels` pages give them: the voxels a
//! region key covers, the region holding a voxel or a chunk, the columns a
//! region of columns covers, the region of columns holding a column or a
//! cell, the column each cell of a region of columns reads, the stored sample
//! a position reads, and the regions the location of a marker overlaps.
//!
//! Positions are level-0 voxel positions. A chunk position is the first
//! voxel of the chunk over 32, the samples on each side of a chunk at every
//! level. So the position of a level-`L` chunk is a multiple of `2^L` on
//! each axis, as the position of a level-`L` region key is.
//!
//! A column is the voxels at one `[x, z]`, at every height, given as an
//! `IVec2` whose `y` is the z axis, as [`IVec3::xz`](glam::Vec3Swizzles::xz) gives it. A cell of level
//! `L` is the square of `2^L` columns a side whose first column, its corner,
//! is a multiple of `2^L` on each axis. Its position is its corner over
//! `2^L`, so cell `(i, j)` of level 3 covers the columns from `8i` to
//! `8i + 7` and from `8j` to `8j + 7`. A level-`L` region of columns holds
//! `region_edge²` cells of level `L`.

use glam::{IVec2, IVec3, UVec2, UVec3};

use super::markers::MarkerLocation;
use super::paletted::CHUNK_SAMPLES;
use super::part_index::{ColumnsKey, RegionKey};

/// The samples on each side of a chunk, as an `i32`.
const CHUNK_EDGE: i32 = CHUNK_SAMPLES as i32;

/// A block of level-0 voxel positions on the world grid, such as a `range`
/// location gives. It holds `min` and stops short of `max`, as a Rust
/// `Range` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoxelRange {
    /// The minimum corner, which is in the range.
    pub min: IVec3,
    /// The maximum corner, which isn't in the range.
    pub max: IVec3,
}

impl VoxelRange {
    /// The range from `min` up to, but not including, `max`.
    pub const fn new(min: IVec3, max: IVec3) -> Self {
        Self { min, max }
    }
}

/// A boundary in voxels, clamped only after adding the span in regions.
/// A region can cover the entire negative half of the grid, ending at zero.
fn boundary(position: i32, span: i64, edge: u32) -> i32 {
    let voxel = (i64::from(position) + span) * i64::from(edge);
    voxel.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Returns the voxels the region `key` covers, in a file whose level-0
/// regions span `region_edge` voxels. A level-`L` region spans `2^L` level-0
/// regions on each axis.
///
/// So with a `region_edge` of 128, the region at `[1, 0, -2]` at level 1
/// covers the voxels from `[128, 0, -256]` up to, but not including,
/// `[384, 256, 0]`. A range past `i32` stops at its limit.
pub fn region_range(key: RegionKey, region_edge: u32) -> VoxelRange {
    VoxelRange::new(
        key.position.map(|p| boundary(p, 0, region_edge)),
        key.position
            .map(|p| boundary(p, 1 << key.level, region_edge)),
    )
}

/// Returns the key of the region at level `level` that holds the voxel
/// `position`, in a file whose level-0 regions span `region_edge` voxels:
/// the region whose [`region_range`] holds it.
///
/// So with a `region_edge` of 128, the voxel `[-1, 5, 300]` is in the region
/// at `[-1, 0, 2]` at level 0, and in the region at `[-2, 0, 2]` at level 1.
pub fn region_at(position: IVec3, level: u8, region_edge: u32) -> RegionKey {
    let span = 1 << level.min(30);
    // The edge is a power of two and may be 2^31. A signed shift rounds down.
    let region = position >> region_edge.ilog2();
    RegionKey {
        position: region.div_euclid(IVec3::splat(span)) * span,
        level,
    }
}

/// Returns the voxels the region of columns `key` covers, in a file whose
/// level-0 regions span `region_edge` voxels: its columns, at every height. A
/// level-`L` region of columns spans `2^L` level-0 regions on each axis.
///
/// So with a `region_edge` of 128, the region of columns at `[1, -2]` at
/// level 1 covers the columns from x = 128 and z = -256 up to, but not
/// including, x = 384 and z = 0. Its y runs from `i32::MIN` up to `i32::MAX`.
/// A range past `i32` stops at its limit.
pub fn columns_range(key: ColumnsKey, region_edge: u32) -> VoxelRange {
    let min = key.position.map(|p| boundary(p, 0, region_edge));
    let max = key
        .position
        .map(|p| boundary(p, 1 << key.level, region_edge));
    VoxelRange::new(
        IVec3::new(min.x, i32::MIN, min.y),
        IVec3::new(max.x, i32::MAX, max.y),
    )
}

/// Returns the key of the region of columns at level `level` that holds the
/// column `column`, in a file whose level-0 regions span `region_edge`
/// voxels: the region of columns whose [`columns_range`] holds it.
///
/// So with a `region_edge` of 128, the column `[-1, 300]` is in the region
/// of columns at `[-1, 2]` at level 0, and in the one at `[-8, 0]` at level 3.
pub fn columns_at(column: IVec2, level: u8, region_edge: u32) -> ColumnsKey {
    let span = 1 << level.min(30);
    let region = column >> region_edge.ilog2();
    ColumnsKey {
        position: region.div_euclid(IVec2::splat(span)) * span,
        level,
    }
}

/// Returns the region of columns at level `level` holding the level-`level`
/// cell `cell`, in a file whose level-0 regions span `region_edge` voxels,
/// and the place `(i, j)` of the cell among the cells of the region of
/// columns.
///
/// `cell` is a cell position, as the [module docs](self) give it. So with a
/// `region_edge` of 128, whose regions of columns hold 128² cells at every
/// level, the level-3 cell at `[-1, 130]` is cell `(127, 2)` of the level-3
/// region of columns at `[-8, 8]`.
pub fn columns_of_cell(cell: IVec2, level: u8, region_edge: u32) -> (ColumnsKey, UVec2) {
    let region = cell >> region_edge.ilog2();
    let key = ColumnsKey {
        position: region << i32::from(level),
        level,
    };
    (key, cell.as_uvec2() & UVec2::splat(region_edge - 1))
}

/// Returns the column at the corner of cell `cell` of the region of columns
/// `key`, in a file whose level-0 regions span `region_edge` voxels:
/// `position · region_edge + cell · 2^level`.
///
/// So with a `region_edge` of 128, the corner of cell `(127, 2)` of the
/// level-3 region of columns at `[-8, 8]` is the column `[-8, 1040]`.
pub fn cell_column(key: ColumnsKey, cell: UVec2, region_edge: u32) -> IVec2 {
    (key.position << region_edge.ilog2()) + (cell.as_ivec2() << i32::from(key.level))
}

/// Returns the region holding the level-`level` chunk at `chunk`, in a file
/// whose level-0 regions span `region_edge` voxels, and the place
/// `(cx, cy, cz)` of the chunk among the chunks of the region.
///
/// `chunk` is a chunk position, as the [module docs](self) give it. So with
/// a `region_edge` of 128, whose regions hold 4³ chunks at every level, the
/// level-1 chunk at `[10, 0, 0]` is chunk `[1, 0, 0]` of the level-1 region
/// at `[2, 0, 0]`, which spans the level-0 chunks 8 to 15 along x.
pub fn region_of_chunk(chunk: IVec3, level: u8, region_edge: u32) -> (RegionKey, UVec3) {
    let chunks_per_side = IVec3::splat((region_edge / CHUNK_SAMPLES) as i32);
    let level_i = i32::from(level);
    let at_level = chunk >> level_i;
    let position = at_level.div_euclid(chunks_per_side) << level_i;
    let within = at_level.rem_euclid(chunks_per_side);
    (RegionKey { position, level }, within.as_uvec3())
}

/// Returns the sample `(x, y, z)` of its chunk that the voxel at `position`
/// reads at level `level`: the stored sample at `position` rounded down to a
/// multiple of `2^level` on each axis.
pub fn sample_of(position: IVec3, level: u8) -> UVec3 {
    (position >> i32::from(level))
        .rem_euclid(IVec3::splat(CHUNK_EDGE))
        .as_uvec3()
}

/// Returns the level-`level` regions that `location` overlaps, in a file
/// whose level-0 regions span `region_edge` voxels, by z, then y, then x.
///
/// A point overlaps the region that holds it, a voxel the region that holds
/// it, and a range every region it shares a voxel with, as the
/// `bvw:markers` page says. An empty range and an unknown location overlap
/// none, since the page leaves an unknown location wherever its writer put
/// it.
pub fn regions_overlapped(
    location: &MarkerLocation,
    level: u8,
    region_edge: u32,
) -> impl Iterator<Item = RegionKey> + use<> {
    let corners = match *location {
        MarkerLocation::Voxel(voxel) => Some((voxel, voxel)),
        MarkerLocation::Point(point) => {
            let voxel = point.floor().as_ivec3();
            Some((voxel, voxel))
        }
        MarkerLocation::Range(range) if range.min.cmplt(range.max).all() => {
            Some((range.min, range.max - IVec3::ONE))
        }
        _ => None,
    };
    let span = 1 << level.min(30);
    let (first, last) = corners
        .map(|(min, max)| {
            (
                region_at(min, level, region_edge).position,
                region_at(max, level, region_edge).position,
            )
        })
        .unwrap_or((IVec3::ZERO, IVec3::NEG_ONE));
    let steps = move |axis: usize| (first[axis]..=last[axis]).step_by(span as usize);
    steps(2).flat_map(move |z| {
        steps(1).flat_map(move |y| {
            steps(0).map(move |x| RegionKey {
                position: IVec3::new(x, y, z),
                level,
            })
        })
    })
}
