//! The voxels within the terrain rectangle: the cut at level 0, coarse
//! cells, and the padding

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{ChunkKey, WorldVoxel};
use bvw_terrain_core::surface::Surface;

use super::{Level0, cells, chunk, hills, live, lookup, plain};
use crate::Terrain;

/// A voxel is solid where y + 0.5 is below its column's kept surface: the
/// base height 10.3 keeps 2,637/256, about 10.3008, so y = 9 is stone and
/// y = 10 isn't.
#[test]
fn a_voxel_is_the_base_material_below_its_columns_kept_surface() {
    let (terrain, _) = live(plain(10.3, Vec::new(), [-100, -100], [100, 100]));
    let mut voxels = lookup(&terrain, chunk([0, 0, 0], 0));
    for (x, z) in [(0, 0), (5, 31), (31, 7)] {
        assert_eq!(voxels(IVec3::new(x, 0, z)), WorldVoxel::Solid(0));
        assert_eq!(voxels(IVec3::new(x, 9, z)), WorldVoxel::Solid(0));
        assert_eq!(voxels(IVec3::new(x, 10, z)), WorldVoxel::Unset);
        assert_eq!(voxels(IVec3::new(x, 31, z)), WorldVoxel::Unset);
    }
    // Halfway: a surface of exactly 10.5 leaves y = 10 above it.
    let (terrain, _) = live(plain(10.5, Vec::new(), [-100, -100], [100, 100]));
    let mut voxels = lookup(&terrain, chunk([0, 0, 0], 0));
    assert_eq!(voxels(IVec3::new(3, 9, 3)), WorldVoxel::Solid(0));
    assert_eq!(voxels(IVec3::new(3, 10, 3)), WorldVoxel::Unset);
}

/// Over a hilly surface, every voxel of a few chunk columns follows the cut
/// on the kept surface that working each column out alone gives.
#[test]
fn every_voxel_follows_the_cut_on_each_columns_own_kept_surface() {
    let settings = hills([-1000, -1000], [1000, 1000]);
    let surface = Surface::new(&settings);
    let (terrain, _) = live(settings);
    for column in [[0, 0], [-1, 3], [7, -5]] {
        for y in -3..3 {
            let key = chunk([column[0], y, column[1]], 0);
            let mut voxels = lookup(&terrain, key);
            for position in cells(key) {
                let kept = surface
                    .column([position.x, position.z])
                    .expect("within the rectangle")
                    .kept
                    .surface();
                let below = f64::from(position.y) + 0.5 < kept;
                let expected = if below {
                    WorldVoxel::Solid(0)
                } else {
                    WorldVoxel::Unset
                };
                assert_eq!(voxels(position), expected, "the voxel at {position}");
            }
        }
    }
}

/// At levels 1 to 5, each cell of a chunk is solid exactly where level 0
/// is at the cell's minimum corner, over chunks the surface crosses.
#[test]
fn a_coarse_cell_is_what_level_0_is_at_its_minimum_corner() {
    let (terrain, _) = live(hills([-3000, -3000], [3000, 3000]));
    let mut level_0 = Level0::new(&terrain);
    let mut solid = 0;
    let mut open = 0;
    for level in 1..=5u8 {
        let extent = 1 << level;
        for y in [-extent, 0] {
            let key = chunk([0, y, -extent], level);
            let mut voxels = lookup(&terrain, key);
            for position in cells(key) {
                let voxel = voxels(position);
                assert_eq!(
                    voxel,
                    level_0.voxel(position),
                    "the cell at {position}, level {level}"
                );
                match voxel {
                    WorldVoxel::Solid(_) => solid += 1,
                    _ => open += 1,
                }
            }
        }
    }
    assert!(solid > 0 && open > 0, "the chunks cross the surface");
}

/// Every position outside a chunk, in its padding and beyond, is `Unset`,
/// at every level, even where the ground is solid.
#[test]
fn a_lookup_answers_unset_outside_its_chunk() {
    let (terrain, _) = live(plain(
        1_000.0,
        Vec::new(),
        [-100_000, -100_000],
        [100_000, 100_000],
    ));
    padding_is_unset(&terrain);
}

/// Checks that every position outside a chunk of `terrain` at the origin,
/// at levels 0 to 5, is `Unset`, where its minimum corner is solid.
pub(super) fn padding_is_unset(terrain: &Terrain<u32>) {
    for level in 0..=5u8 {
        let key = ChunkKey::new(IVec3::ZERO, level);
        let mut voxels = lookup(terrain, key);
        let (min, extent) = (key.min_voxel(), key.voxel_extent());
        let step = 1 << level;
        assert_eq!(voxels(min), WorldVoxel::Solid(0), "inside, level {level}");
        let outside = [
            min - IVec3::splat(step),
            min - IVec3::X * step,
            min - IVec3::Y * step,
            min - IVec3::Z * step,
            min + IVec3::X * extent,
            min + IVec3::Y * extent,
            min + IVec3::Z * extent,
            min + IVec3::splat(extent),
            min + IVec3::new(extent / 2, extent / 2, -1),
            min + IVec3::new(-1, extent / 2, extent / 2),
            min + IVec3::splat(-5 * extent),
        ];
        for position in outside {
            assert_eq!(
                voxels(position),
                WorldVoxel::Unset,
                "the padding at {position}, level {level}"
            );
        }
    }
}

/// With water off and the bar-weight cave carvers, each level-0 voxel of
/// the chunks under the surface is `Air` exactly where
/// `bvw_terrain_core`'s caves carve it alone, solid elsewhere below the
/// surface, and `Unset` above it.
#[test]
fn a_carved_voxel_is_air_and_the_rest_follow_the_cut() {
    use bvw_terrain_core::caves::{CaveColumn, Caves};
    use bvw_terrain_core::column::fixed;

    let mut settings = super::stacks::bar_weight_caves();
    settings.water.enabled = false;
    let surface = Surface::new(&settings);
    let caves = Caves::new(&settings);
    let (terrain, _) = live(settings);
    let mut carved = 0;
    for column in [[0, 0], [-22, 9], [3, 28]] {
        let at = [column[0] * 32, column[1] * 32];
        let top = surface.column(at).expect("within").kept.surface();
        let y = (top.floor() as i32).div_euclid(32);
        for y in y - 4..=y {
            let key = chunk([column[0], y, column[1]], 0);
            let mut voxels = lookup(&terrain, key);
            for position in cells(key) {
                let values = surface
                    .column([position.x, position.z])
                    .expect("within the rectangle");
                let kept = values.kept.surface();
                let fields: Vec<f64> = values
                    .kept_fields
                    .iter()
                    .map(|steps| fixed::value(*steps, fixed::FIELD))
                    .collect();
                let cave_column = CaveColumn {
                    surface: kept,
                    slope: values.kept.slope(),
                    fields: &fields,
                    kept: caves.kept_inputs(),
                };
                let voxel = voxels(position);
                if f64::from(position.y) + 0.5 >= kept {
                    assert_eq!(voxel, WorldVoxel::Unset, "{position}");
                } else if caves.carves(&cave_column, position.to_array()) {
                    assert_eq!(voxel, WorldVoxel::Air, "{position}");
                    carved += 1;
                } else {
                    assert!(matches!(voxel, WorldVoxel::Solid(_)), "{position}");
                }
            }
        }
    }
    assert!(carved > 100, "{carved}");
}

#[test]
fn the_provisional_sea_fills_above_the_cave_terrains_surface_up_to_sea_level() {
    let mut settings = super::stacks::bar_weight_caves();
    settings.water.enabled = true;
    settings.sea_level = 0.0;
    let water = WorldVoxel::Solid(settings.water.material);
    let surface = Surface::new(&settings)
        .column([10, 0])
        .expect("within the rectangle")
        .kept
        .surface();
    assert!(
        surface <= -25.5,
        "the voxel at [10, -26, 0] is above ground"
    );

    let (terrain, _) = live(settings);
    let mut voxels = Level0::new(&terrain);
    assert_eq!(voxels.voxel(IVec3::new(10, -26, 0)), water);
    assert_eq!(voxels.voxel(IVec3::new(10, -1, 0)), water);
    assert_eq!(voxels.voxel(IVec3::new(10, 0, 0)), WorldVoxel::Unset);
}
