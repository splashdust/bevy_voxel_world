//! The tile path: a tile of columns gives each column the bits that
//! working it out alone gives.

#![cfg(feature = "precompute")]

mod common;
mod noise;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::Jet2;
use bvw_terrain_core::noise::{FieldJet, HessianJet, NoiseFields};
use uuid::Uuid;

/// Returns the fixture's fields and their variants with every style,
/// smoothing and warp, and the keys of all of them.
fn every_field() -> (NoiseFields, Vec<Uuid>) {
    let (_, mut list) = noise::fixture();
    let followed = list[0].key;
    list.extend(noise::variants(1000, followed));
    let keys = list.iter().map(|field| field.key).collect();
    (noise::fields(list), keys)
}

/// Checks that every cell of tiles at LOD `level` gets its column's bits,
/// as `numbers` lists them.
fn tiles_match_columns<J: FieldJet>(level: u8, numbers: impl Fn(J) -> Vec<f64>) {
    let (fields, keys) = every_field();
    let size = [5, 4];
    let reach = i32::try_from((size[0] - 1) << level).unwrap();
    for origin in [
        [1000, 37],
        [-5003, -77],
        [-2, 1],
        [i32::MAX - reach, i32::MIN],
        [i32::MIN, i32::MAX - reach],
    ] {
        let mut tile = fields.tile::<J>(origin, level, size);
        for key in &keys {
            for j in 0..size[1] {
                for i in 0..size[0] {
                    let column = [i, j].map(|cell| i64::from(cell) << level);
                    let column = [
                        i32::try_from(i64::from(origin[0]) + column[0]).unwrap(),
                        i32::try_from(i64::from(origin[1]) + column[1]).unwrap(),
                    ];
                    let mut alone = fields.column::<J>(column);
                    let bits = |numbers: Vec<f64>| -> Vec<u64> {
                        numbers.into_iter().map(f64::to_bits).collect()
                    };
                    let in_tile = bits(numbers(tile.field(*key, [i, j]).unwrap()));
                    let by_itself = bits(numbers(alone.field(*key).unwrap()));
                    assert_eq!(in_tile, by_itself, "{key} at {column:?}, level {level}");
                    let warp = |warp: [J; 2]| {
                        bits(warp.into_iter().flat_map(&numbers).collect())
                    };
                    assert_eq!(
                        warp(tile.warp(*key, [i, j]).unwrap()),
                        warp(alone.warp(*key).unwrap()),
                        "{key}'s warp at {column:?}, level {level}"
                    );
                }
            }
        }
        // A tile works each field out once.
        for key in &keys {
            assert_eq!(tile.evaluations(*key), 1);
        }
    }
}

fn values(value: f64) -> Vec<f64> {
    vec![value]
}

fn gradients(jet: Jet2) -> Vec<f64> {
    vec![jet.value, jet.gradient[0], jet.gradient[1]]
}

fn second_derivatives(jet: HessianJet) -> Vec<f64> {
    let mut numbers = vec![jet.value, jet.gradient[0], jet.gradient[1]];
    numbers.extend(jet.hessian.concat());
    numbers
}

#[test]
fn a_tile_at_level_0_gives_each_column_its_bits() {
    tiles_match_columns(0, values);
    tiles_match_columns(0, gradients);
    tiles_match_columns(0, second_derivatives);
}

#[test]
fn a_tile_at_level_2_gives_each_column_its_bits() {
    tiles_match_columns(2, values);
    tiles_match_columns(2, gradients);
}

#[test]
fn a_tile_at_level_5_gives_each_column_its_bits() {
    tiles_match_columns(5, values);
    tiles_match_columns(5, gradients);
    tiles_match_columns(5, second_derivatives);
}

#[test]
fn a_tile_shares_its_cells_corners_across_a_whole_lattice_cell() {
    // A tile of 64 × 64 columns of a field whose octaves span many cells
    // each: every column still gets its own bits.
    let (fields, keys) = every_field();
    let mut tile = fields.tile::<Jet2>([-40, 900], 0, [64, 64]);
    for key in keys.iter().take(4) {
        for j in (0..64).step_by(7) {
            for i in (0..64).step_by(5) {
                let jet = tile.field(*key, [i, j]).unwrap();
                let alone: Jet2 = fields
                    .column([-40 + i as i32, 900 + j as i32])
                    .field(*key)
                    .unwrap();
                assert_eq!(
                    gradients(jet)
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>(),
                    gradients(alone)
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    assert!(tile.field(keys[0], [64, 0]).is_none());
}
