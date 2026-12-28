//! Bounds on noise fields over boxes of columns.

#![cfg(feature = "precompute")]

mod common;
mod noise;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::noise::{ColumnBox, HessianJet, NoiseFields};
use bvw_terrain_core::settings::Style;
use bvw_terrain_core::{BoxBound, Jet2};
use uuid::Uuid;

/// The widest tile worked out at once.
const TILE: u32 = 256;

/// Checks every column of `columns` against the bounds of each of `keys`
/// over it: its value, its gradient's components and its slope, and its
/// warp's displacement along each axis.
fn every_column_within(fields: &NoiseFields, keys: &[Uuid], columns: ColumnBox) {
    let size = [0, 1].map(|axis| {
        u32::try_from(i64::from(columns.most[axis]) - i64::from(columns.least[axis]) + 1)
            .unwrap()
    });
    let bounds: Vec<(BoxBound, [BoxBound; 2])> = keys
        .iter()
        .map(|key| {
            (
                fields.bound(*key, columns).unwrap(),
                fields.warp_bound(*key, columns).unwrap(),
            )
        })
        .collect();
    for from_z in (0..size[1]).step_by(TILE as usize) {
        for from_x in (0..size[0]).step_by(TILE as usize) {
            let cells = [TILE.min(size[0] - from_x), TILE.min(size[1] - from_z)];
            let origin = [
                columns.least[0] + i32::try_from(from_x).unwrap(),
                columns.least[1] + i32::try_from(from_z).unwrap(),
            ];
            let mut tile = fields.tile::<Jet2>(origin, 0, cells);
            for (key, (bound, warp)) in keys.iter().zip(&bounds) {
                for j in 0..cells[1] {
                    for i in 0..cells[0] {
                        let at =
                            || format!("{key} at {i}, {j} of {origin:?} in {columns:?}");
                        let jet = tile.field(*key, [i, j]).unwrap();
                        within(bound, jet, &at);
                        for (axis, moved) in
                            tile.warp(*key, [i, j]).unwrap().into_iter().enumerate()
                        {
                            within(&warp[axis], moved, &|| format!("{}'s warp", at()));
                        }
                    }
                }
            }
        }
    }
}

/// Checks `jet` against `bound`.
fn within(bound: &BoxBound, jet: Jet2, at: &dyn Fn() -> String) {
    assert!(
        bound.value.contains(jet.value),
        "{}: {jet:?} against {bound:?}",
        at()
    );
    for axis in 0..2 {
        assert!(
            bound.gradient[axis].contains(jet.gradient[axis]),
            "{}: {jet:?} against {bound:?}",
            at()
        );
    }
    let [x, z] = jet.gradient;
    let slope = (x * x + z * z).sqrt();
    assert!(
        slope <= bound.slope,
        "{}: slope {slope} against {bound:?}",
        at()
    );
}

/// Returns the fixture's fields and their variants with every style,
/// smoothing and warp, and the keys of all of them.
fn every_field() -> (NoiseFields, Vec<Uuid>) {
    let (_, mut list) = noise::fixture();
    let followed = list[0].key;
    list.extend(noise::variants(1000, followed));
    let keys = list.iter().map(|field| field.key).collect();
    (noise::fields(list), keys)
}

/// Returns the box of `size` columns from `least`.
fn sized(least: [i32; 2], size: [i32; 2]) -> ColumnBox {
    ColumnBox {
        least,
        most: [least[0] + (size[0] - 1), least[1] + (size[1] - 1)],
    }
}

#[test]
fn no_column_of_a_small_box_falls_outside_its_bounds() {
    let (fields, keys) = every_field();
    let near_max = i32::MAX - 63;
    for least in [
        [0, 0],
        [-1, -1],
        [-37, 4096],
        [31, -33],
        [near_max, i32::MIN],
        [i32::MIN, near_max],
        [near_max, near_max],
    ] {
        for size in [
            [1, 1],
            [1, 5],
            [3, 3],
            [16, 16],
            [32, 32],
            [61, 17],
            [64, 64],
        ] {
            every_column_within(&fields, &keys, sized(least, size));
        }
    }
}

#[test]
fn no_column_of_a_large_box_falls_outside_its_bounds() {
    let (fields, keys) = every_field();
    for least in [[-128, -128], [i32::MAX - 511, i32::MIN + 1000]] {
        every_column_within(&fields, &keys, sized(least, [256, 256]));
    }
    every_column_within(&fields, &keys, sized([-9_000, 40_000], [512, 384]));
}

#[test]
fn no_column_of_a_box_2048_columns_wide_falls_outside_its_bounds() {
    let mut hills = noise::field(1, 3003, Style::Billow);
    hills.feature_size = 160.0;
    hills.lacunarity = 2.2;
    hills.roughness = 0.45.into();
    let mut warped = noise::field(2, 77, Style::Ridged);
    warped.octaves = 2;
    warped.warp_strength = 60.0.into();
    warped.warp_size = 300.0;
    warped.warp_octaves = 1;
    warped.slope_smoothing = 1.0.into();
    let keys = [hills.key, warped.key];
    let fields = noise::fields(vec![hills, warped]);
    every_column_within(
        &fields,
        &keys,
        sized([i32::MAX - 2047, i32::MIN], [2048, 2048]),
    );
}

#[test]
fn no_columns_second_derivatives_pass_their_bound() {
    let (fields, keys) = every_field();
    for least in [[3, -9], [-4000, 77], [i32::MIN, i32::MAX - 31]] {
        for size in [[1, 1], [8, 8], [32, 32]] {
            let columns = sized(least, size);
            let cells = [0, 1].map(|axis| u32::try_from(size[axis]).unwrap());
            let mut tile = fields.tile::<HessianJet>(least, 0, cells);
            for key in &keys {
                // A slope-smoothed field's second derivatives need the third
                // derivatives of the fields its settings follow, which a
                // slope-smoothed field doesn't bound.
                let bound = fields.bound(*key, columns).unwrap();
                if bound.hessian.is_infinite() {
                    assert_eq!(*key, noise::key(1015));
                    continue;
                }
                for j in 0..cells[1] {
                    for i in 0..cells[0] {
                        let [[xx, xz], [_, zz]] =
                            tile.field(*key, [i, j]).unwrap().hessian;
                        let middle = (xx + zz) * 0.5;
                        let spread = ((xx - zz) * (xx - zz) * 0.25 + xz * xz).sqrt();
                        let norm = middle.abs() + spread;
                        assert!(
                            norm <= bound.hessian,
                            "{key} at {i}, {j} of {columns:?}: {norm} against {bound:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_box_as_large_as_the_plane_still_gets_a_bound_worth_reading() {
    let (fields, keys) = every_field();
    let plane = ColumnBox {
        least: [i32::MIN; 2],
        most: [i32::MAX; 2],
    };
    for key in keys {
        let bound = fields.bound(key, plane).unwrap();
        assert!(bound.value.least >= -1.0 && bound.value.most <= 1.0);
        assert!(bound.slope.is_finite(), "{key}: {bound:?}");
    }
}

#[test]
fn a_box_a_chunk_wide_is_bounded_well_within_plus_or_minus_one() {
    // The continents span thousands of columns, so over 32 × 32 columns
    // their bound is a small part of −1..1.
    let (fields, list) = noise::fixture();
    let continents = list[0].key;
    let bound = fields
        .bound(continents, sized([96, -64], [32, 32]))
        .unwrap();
    assert!(bound.value.most - bound.value.least < 0.2, "{bound:?}");
    assert!(bound.slope < 0.05, "{bound:?}");
}

/// Prints how long one bound over a chunk column's box takes, for the
/// fixture's continents: 5 octaves with slope smoothing and a warp. Run it
/// in a release build with `--ignored --nocapture`.
#[test]
#[ignore = "a timing to read, not a check"]
fn time_one_bound_over_a_box() {
    let (fields, list) = noise::fixture();
    let continents = list
        .iter()
        .find(|field| field.name == "Continents")
        .unwrap()
        .key;
    let runs = 20_000;
    let start = std::time::Instant::now();
    let mut sum = 0.0;
    for run in 0..runs {
        let least = [run * 32 - 320_000, 7 * run - 70_000];
        sum += fields
            .bound(continents, sized(least, [32, 32]))
            .unwrap()
            .slope;
    }
    let elapsed = start.elapsed();
    println!(
        "one bound over 32 × 32 columns takes {:.2} µs ({sum})",
        elapsed.as_secs_f64() * 1e6 / f64::from(runs)
    );
}
