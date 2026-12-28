//! Bounds on the surface over a box of columns: never short of any column
//! within it.

#![cfg(feature = "precompute")]

mod common;
mod noise;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::column::{KeptColumn, fixed};
use bvw_terrain_core::noise::ColumnBox;
use bvw_terrain_core::settings::TerrainSettings;
use bvw_terrain_core::surface::{KeptBound, Surface, SurfaceBound};

/// Calls `visit` with every column of `columns` within the rectangle and
/// its kept values and kept noise fields, working them out a level-0 tile
/// at a time.
fn every_column(
    surface: &Surface,
    columns: ColumnBox,
    visit: &mut impl FnMut([i32; 2], &KeptColumn, &[i32]),
) {
    let chunk = |column: i32| i64::from(column).div_euclid(32) * 32;
    let mut z = chunk(columns.least[1]);
    while z <= i64::from(columns.most[1]) {
        let mut x = chunk(columns.least[0]);
        while x <= i64::from(columns.most[0]) {
            let mut tile = surface.empty_tile(0, [x as i32, z as i32]);
            surface.work_out_tile(&mut tile);
            for j in 1..33 {
                for i in 1..33 {
                    let [cx, cz] = tile.cell_column([i, j]);
                    let inside = (i64::from(columns.least[0])
                        ..=i64::from(columns.most[0]))
                        .contains(&cx)
                        && (i64::from(columns.least[1])..=i64::from(columns.most[1]))
                            .contains(&cz)
                        && surface.contains([cx, cz]);
                    if inside {
                        visit(
                            [cx as i32, cz as i32],
                            tile.column([i, j]),
                            tile.field_values([i, j]),
                        );
                    }
                }
            }
            x += 32;
        }
        z += 32;
    }
}

/// Checks that no column of `columns` within the rectangle keeps a surface,
/// a slope or a noise field outside the bound, and that every one of up to
/// 4,096 of them lies within the bounds on its surface before it's rounded
/// and on its gradient. Returns how many columns it checked.
fn check(surface: &Surface, columns: ColumnBox) -> usize {
    let kept_bound = surface.kept_bound(columns);
    assert_eq!(
        kept_bound.as_ref().map(|kept| kept.surface),
        surface.bound(columns)
    );
    let Some(KeptBound {
        surface: bound,
        fields,
    }) = kept_bound
    else {
        let mut none = 0;
        every_column(surface, columns, &mut |_, _, _| none += 1);
        assert_eq!(none, 0, "{columns:?} has columns within the rectangle");
        return 0;
    };
    let SurfaceBound {
        surface: unrounded,
        kept_surface,
        kept_slope,
    } = bound;
    let mut count = 0;
    assert_eq!(fields.len(), surface.kept_inputs().len());
    every_column(surface, columns, &mut |column, kept, kept_fields| {
        count += 1;
        for (at, steps) in kept_fields.iter().enumerate() {
            let value = fixed::value(*steps, fixed::FIELD);
            assert!(
                fields[at].contains(value),
                "{column:?}: field {at} {value} beyond {:?}",
                fields[at]
            );
        }
        assert!(
            kept_surface.contains(kept.surface()),
            "{column:?}: {} beyond {kept_surface:?}",
            kept.surface()
        );
        assert!(
            kept_slope.contains(kept.slope()),
            "{column:?}: {}° beyond {kept_slope:?}",
            kept.slope()
        );
        if count % 256 == 1 {
            let values = surface.column(column).unwrap();
            let jet = values.surface;
            assert!(
                unrounded.value.contains(jet.value),
                "{column:?}: {} beyond {:?}",
                jet.value,
                unrounded.value
            );
            for axis in 0..2 {
                assert!(
                    unrounded.gradient[axis].contains(jet.gradient[axis]),
                    "{column:?}"
                );
            }
            let [gx, gz] = jet.gradient;
            assert!((gx * gx + gz * gz).sqrt() <= unrounded.slope, "{column:?}");
        }
    });
    count
}

/// The footprint at level `level` of the chunk column holding `column`.
fn footprint(level: u8, column: [i32; 2]) -> ColumnBox {
    let span = 32i64 << level;
    let least = column.map(|c| i64::from(c).div_euclid(span) * span);
    ColumnBox {
        least: least.map(|c| c as i32),
        most: least.map(|c| (c + span - 1).min(i64::from(i32::MAX)) as i32),
    }
}

/// Checks the footprints at levels 0 to 5 of chunk columns at the origin,
/// in the fill margin, across the rectangle's corner and its edge, and
/// boxes of other sizes, of the terrain of `settings`.
fn check_terrain(settings: &TerrainSettings) {
    let surface = Surface::new(settings);
    let from = [settings.rectangle.from.x, settings.rectangle.from.z].map(|c| c as i32);
    let to = [settings.rectangle.to.x, settings.rectangle.to.z].map(|c| c as i32);
    let mut checked = 0;
    for level in 0..=5u8 {
        let mut places = vec![[0, 0], [from[0] + 40, -300], [to[0] - 1, to[1] - 1]];
        if level < 4 {
            places.extend([
                [from[0], from[1]],
                [700, from[1] + 100],
                [-1500, 900],
                [333, -1234],
            ]);
        }
        if level >= 4 {
            places.truncate(1);
        }
        for place in places {
            checked += check(&surface, footprint(level, place));
        }
    }
    // Boxes that aren't chunk columns: thin, wide, a column alone, and one
    // beyond the rectangle.
    for (least, most) in [
        ([-5, -5], [5, 5]),
        ([100, -2000], [101, 1999]),
        ([from[0] - 50, 17], [from[0] + 200, 19]),
        ([1234, -987], [1234, -987]),
        ([to[0] + 1, 0], [to[0] + 64, 63]),
        ([-700, 400], [-301, 1100]),
    ] {
        checked += check(&surface, ColumnBox { least, most });
    }
    assert!(checked > 1_000_000, "{checked} columns");
}

#[test]
fn the_fixtures_surface_never_leaves_its_bounds() {
    check_terrain(&common::settings());
}

#[test]
fn the_bar_weight_terrains_surface_never_leaves_its_bounds() {
    check_terrain(&stacks::bar_weight());
}

#[test]
fn the_bar_weight_terrains_kept_fields_never_leave_their_bounds() {
    check_terrain(&stacks::bar_weight_materials());
}

#[test]
fn the_materials_sets_kept_fields_never_leave_their_bounds() {
    let settings = stacks::materials_settings();
    let surface = Surface::new(&settings);
    assert_eq!(surface.kept_fields().len(), 3);
    let [x0, z0] = stacks::SECOND_FROM.map(|c| c as i32);
    for level in 0..=3u8 {
        for place in [[x0, z0], [x0 + 70, 0], [0, 0], [-40_000, i32::MAX]] {
            check(&surface, footprint(level, place));
        }
    }
}

#[test]
fn a_kept_fields_bound_narrows_to_the_box() {
    // Over a small box a kept field's bound is narrower than its range, and
    // within it; over a field's full range it is no wider than −1 to 1 and
    // the steps a field is kept in.
    let settings = stacks::bar_weight_materials();
    let surface = Surface::new(&settings);
    let small = surface
        .kept_bound(ColumnBox {
            least: [100, 100],
            most: [107, 107],
        })
        .unwrap();
    let large = surface.kept_bound(footprint(5, [0, 0])).unwrap();
    assert_eq!(small.fields.len(), 2);
    for (small, large) in small.fields.iter().zip(&large.fields) {
        assert!(small.most - small.least < 0.25, "{small:?}");
        assert!(large.least <= small.least && small.most <= large.most);
        assert!(-1.0 - fixed::FIELD <= large.least && large.most <= 1.0 + fixed::FIELD);
    }
}

#[test]
fn the_second_sets_surface_never_leaves_its_bounds() {
    let settings = stacks::second_settings();
    let surface = Surface::new(&settings);
    let [x0, z0] = stacks::SECOND_FROM.map(|c| c as i32);
    for level in 0..=3u8 {
        for place in [
            [x0, z0],
            [x0 + 70, 0],
            [0, 0],
            [-40_000, i32::MAX],
            [2_147_483_050, 5000],
        ] {
            check(&surface, footprint(level, place));
        }
    }
}

#[test]
fn a_box_beyond_the_rectangle_has_no_bound() {
    let surface = Surface::new(&common::settings());
    assert_eq!(
        surface.bound(ColumnBox {
            least: [2048, 0],
            most: [3000, 10]
        }),
        None
    );
    assert_eq!(
        surface.bound(ColumnBox {
            least: [0, -3000],
            most: [10, -2049]
        }),
        None
    );
    // A box reaching beyond is bounded over its part within: the same as
    // that part's own.
    let part = surface.bound(ColumnBox {
        least: [2000, 0],
        most: [2047, 31],
    });
    assert_eq!(
        surface.bound(ColumnBox {
            least: [2000, 0],
            most: [2100, 31]
        }),
        part
    );
}
