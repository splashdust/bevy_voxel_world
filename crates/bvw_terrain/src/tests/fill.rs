//! The terrain fill beyond the terrain rectangle

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{ChunkKey, WorldVoxel};
use bvw_terrain_core::column::TILE_EDGE;
use bvw_terrain_core::settings::Fill;
use bvw_terrain_core::surface::Surface;

use super::{cells, hills, live, lookup, plain, tiles_filled};

/// The rectangle of these tests: from (−300, −200) to (260, 330), so no
/// edge lies on a chunk border.
const FROM: [i64; 2] = [-300, -200];
const TO: [i64; 2] = [260, 330];

/// Returns the key of a chunk at `level`, `y` chunks of that level up,
/// whose chunk column holds the level-0 column `column`.
fn chunk_holding(column: [i64; 2], y: i32, level: u8) -> ChunkKey {
    let mut key =
        ChunkKey::containing(IVec3::new(column[0] as i32, 0, column[1] as i32), level);
    key.position.y = y << level;
    key
}

/// A level-0 column on each edge and at each corner of the rectangle.
fn edges_and_corners() -> Vec<[i64; 2]> {
    let ([x0, z0], [x1, z1]) = (FROM, TO);
    let (xm, zm) = ((x0 + x1) / 2, (z0 + z1) / 2);
    vec![
        [x0, zm],
        [x1, zm],
        [xm, z0],
        [xm, z1],
        [x0, z0],
        [x0, z1],
        [x1, z0],
        [x1, z1],
    ]
}

/// Returns whether level-0 column `column` lies within the rectangle.
fn inside(column: [i64; 2]) -> bool {
    (0..2).all(|axis| FROM[axis] <= column[axis] && column[axis] < TO[axis])
}

/// Across each edge and corner, at levels 0 and 3: within the rectangle the
/// cut on the terrain surface, and beyond it, with `floor`, stone below the
/// fill height of −40 and `Unset` above it, and with `none`, `Unset`.
#[test]
fn beyond_the_rectangle_the_fill_decides_each_voxel() {
    for fill in [Fill::Floor, Fill::None] {
        let mut settings = hills(FROM, TO);
        settings.fill = fill;
        let surface = Surface::new(&settings);
        let (terrain, _) = live(settings);
        let (mut beyond, mut floor) = (0, 0);
        for column in edges_and_corners() {
            for level in [0, 3] {
                for y in [-1, 0] {
                    let key = chunk_holding(column, y, level);
                    let mut voxels = lookup(&terrain, key);
                    for position in cells(key) {
                        let at = [i64::from(position.x), i64::from(position.z)];
                        let cut = |height: f64| match f64::from(position.y) + 0.5 < height
                        {
                            true => WorldVoxel::Solid(0),
                            false => WorldVoxel::Unset,
                        };
                        let expected = if inside(at) {
                            let column =
                                surface.column([position.x, position.z]).unwrap();
                            cut(column.kept.surface())
                        } else {
                            beyond += 1;
                            match fill {
                                Fill::Floor => cut(-40.0),
                                Fill::None => WorldVoxel::Unset,
                            }
                        };
                        if !inside(at) && expected != WorldVoxel::Unset {
                            floor += 1;
                        }
                        assert_eq!(
                            voxels(position),
                            expected,
                            "{fill:?}: the cell at {position}, level {level}"
                        );
                    }
                }
            }
        }
        assert!(beyond > 0, "the chunks reach beyond the rectangle");
        assert_eq!(floor > 0, fill == Fill::Floor, "{fill:?} has a floor");
    }
}

/// Live columns never work out a column beyond the rectangle: a chunk
/// column whose tile lies wholly beyond it asks for no tile, and a tile
/// across the edge works out only its cells within it.
///
/// The base height of 10¹⁰ voxels, over a floor at 10, keeps a clamped surface in every column
/// worked out, so the count of clamped surfaces is the count of columns
/// worked out.
#[test]
fn no_column_beyond_the_rectangle_is_ever_worked_out() {
    let mut settings = plain(1e10, Vec::new(), FROM, TO);
    settings.fill_height = 10.0;
    let (terrain, handle) = live(settings);
    let mut expected = 0;
    for column in edges_and_corners() {
        for level in [0, 3] {
            let key = chunk_holding(column, 0, level);
            lookup(&terrain, key)(key.min_voxel() + IVec3::splat(1 << level));
            // The tile's cells within the rectangle, along each axis.
            let spacing = 1i64 << level;
            let first = key.min_voxel();
            let along = |first: i32, axis: usize| {
                (0..i64::from(TILE_EDGE))
                    .filter(|cell| {
                        let column = i64::from(first) + (cell - 1) * spacing;
                        FROM[axis] <= column && column < TO[axis]
                    })
                    .count()
            };
            expected += along(first.x, 0) * along(first.z, 1);
        }
    }
    let worked_out = handle.clamped().tiles.surface;
    assert_eq!(worked_out as usize, expected);
    assert!(
        expected < 16 * 34 * 34,
        "some cells lie beyond the rectangle"
    );

    // Wholly beyond, at every level: no tile at all.
    let filled = tiles_filled(&terrain);
    for level in 0..=5u8 {
        for column in [[-5_000, 0], [0, 5_000], [9_000, -9_000]] {
            let key = chunk_holding(column, 0, level);
            let mut voxels = lookup(&terrain, key);
            assert_eq!(voxels(key.min_voxel()), WorldVoxel::Solid(0), "the floor");
            assert_eq!(
                voxels(key.min_voxel() + IVec3::Y * (key.voxel_extent() - 1)),
                WorldVoxel::Unset,
            );
        }
    }
    assert_eq!(tiles_filled(&terrain), filled);
}

/// The fill column's count of clamped values is carried once, beside the
/// tiles' counts, never by the cells it fills.
#[test]
fn the_fill_columns_clamped_count_is_carried_once() {
    let mut settings = plain(0.0, Vec::new(), FROM, TO);
    settings.fill_height = 1e10;
    let (terrain, handle) = live(settings);
    for level in 0..=3u8 {
        let key = chunk_holding([5_000, 5_000], 0, level);
        lookup(&terrain, key)(key.min_voxel());
        let key = chunk_holding(FROM, 0, level);
        lookup(&terrain, key)(key.min_voxel());
    }
    let clamped = handle.clamped();
    assert_eq!(clamped.fill.surface, 1);
    assert_eq!(clamped.tiles.surface, 0);
}
