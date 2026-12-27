//! The terrain surface: the stack, the fill margin, the slope, the fixed
//! point a column keeps, and column tiles.

#![cfg(feature = "precompute")]

mod columns;
mod common;
mod golden;
mod noise;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::column::{
    Clamped, ColumnTile, KeptColumn, TILE_EDGE, fixed, kept_fields,
};
use bvw_terrain_core::settings::{Blend, Fill, StackEntryKind, Style, TerrainSettings};
use bvw_terrain_core::surface::{ColumnValues, Surface};
use bvw_terrain_core::{Input, Setting};
use uuid::Uuid;

use noise::{field, over};
use stacks::{layer, over_surface_below, plain};

/// Returns the surface of `settings` at `column`, which lies within its
/// rectangle.
fn at(settings: &TerrainSettings, column: [i32; 2]) -> ColumnValues {
    Surface::new(settings)
        .column(column)
        .expect("within the rectangle")
}

/// Returns the surface `stack` leaves from a base height of 10, at the
/// origin, well inside its rectangle.
fn stacked(stack: Vec<bvw_terrain_core::settings::StackEntry>) -> f64 {
    at(&plain(10.0, stack, [-100, -100], [100, 100]), [0, 0])
        .surface
        .value
}

#[test]
fn each_blend_combines_its_height_with_the_surface_below() {
    let n = |v: f64| Setting::from(v);
    // add: b + o·h.
    assert_eq!(
        stacked(vec![layer(1, Blend::Add, n(5.0), n(0.5), n(0.0))]),
        12.5
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Add, n(-4.0), n(1.0), n(9.0))]),
        6.0
    );
    // max: lerp(b, smaxₖ(b, h), o). Apart by more than k, it's the max.
    assert_eq!(
        stacked(vec![layer(1, Blend::Max, n(14.0), n(1.0), n(2.0))]),
        14.0
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Max, n(14.0), n(1.0), n(0.0))]),
        14.0
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Max, n(6.0), n(1.0), n(0.0))]),
        10.0
    );
    // Within k, w = (8 − 4)/8 = 1/2, so k·w²/4 = 1/2 past the max.
    assert_eq!(
        stacked(vec![layer(1, Blend::Max, n(14.0), n(1.0), n(8.0))]),
        14.5
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Max, n(14.0), n(0.5), n(8.0))]),
        12.25
    );
    // min: likewise below the min.
    assert_eq!(
        stacked(vec![layer(1, Blend::Min, n(14.0), n(1.0), n(8.0))]),
        9.5
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Min, n(14.0), n(1.0), n(0.0))]),
        10.0
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Min, n(2.0), n(0.25), n(0.0))]),
        8.0
    );
    // At equal heights, w = 1: k/4 past them.
    assert_eq!(
        stacked(vec![layer(1, Blend::Min, n(10.0), n(1.0), n(2.0))]),
        9.5
    );
    // replace: lerp(b, h, o).
    assert_eq!(
        stacked(vec![layer(1, Blend::Replace, n(14.0), n(0.25), n(0.0))]),
        11.0
    );
    assert_eq!(
        stacked(vec![layer(1, Blend::Replace, n(-30.0), n(1.0), n(0.0))]),
        -30.0
    );
}

#[test]
fn a_layer_reads_the_surface_the_layers_beneath_it_left() {
    let n = |v: f64| Setting::from(v);
    let stack = vec![
        layer(1, Blend::Add, n(5.0), n(1.0), n(0.0)),
        // At 15, the surface the add left: 100, whatever the base.
        layer(
            2,
            Blend::Replace,
            over_surface_below(&[(10.0, 0.0), (15.0, 100.0), (16.0, 200.0)], false),
            n(1.0),
            n(0.0),
        ),
        // Opacity and smoothness can follow it too: 0.5 at 100.
        layer(
            3,
            Blend::Replace,
            n(0.0),
            over_surface_below(&[(100.0, 0.5), (101.0, 1.0)], false),
            n(0.0),
        ),
    ];
    assert_eq!(stacked(stack), 50.0);
}

/// Returns the derivatives of `value` at `p` by central differences over
/// steps of 1 and 2, extrapolated to a step of 0 (Richardson's).
fn central(value: impl Fn([i32; 2]) -> f64, p: [i32; 2]) -> [f64; 2] {
    let difference = |axis: usize, h: i32| {
        let mut ahead = p;
        let mut behind = p;
        ahead[axis] += h;
        behind[axis] -= h;
        (value(ahead) - value(behind)) / (2.0 * f64::from(h))
    };
    [0, 1].map(|axis| (4.0 * difference(axis, 1) - difference(axis, 2)) / 3.0)
}

#[test]
fn the_surfaces_gradient_matches_central_differences() {
    // The second set's stack, with every blend, nested curves, a
    // smoothness that follows a field and the surface below as an input,
    // through fields and a fill margin 1,024 times the size, so that a
    // column is a small step across them.
    let scale = 1024.0;
    let mut settings = stacks::second_settings();
    for field in &mut settings.noise_fields {
        field.feature_size *= scale;
        field.warp_size *= scale;
        if let Setting::Number(strength) = field.warp_strength {
            field.warp_strength = (strength * scale).into();
        }
    }
    settings.rectangle =
        stacks::rectangle([-3_000_000, -2_000_000], [3_000_000, 2_000_000]);
    settings.fill_margin = 48.0 * scale;
    let surface = Surface::new(&settings);
    let value = |column: [i32; 2]| surface.column(column).unwrap().surface.value;
    let samples: Vec<([i32; 2], [f64; 2], [f64; 2])> = (0..400)
        .map(|sample| {
            let column = [sample * 14_983 - 2_990_000, sample * 9_973 - 1_995_000];
            let gradient = surface.column(column).unwrap().surface.gradient;
            (column, gradient, central(value, column))
        })
        .collect();
    let typical = samples
        .iter()
        .map(|(_, gradient, _)| gradient[0].abs() + gradient[1].abs())
        .sum::<f64>()
        / samples.len() as f64;
    assert!(typical > 0.0);
    for (column, gradient, measured) in &samples {
        for axis in 0..2 {
            let error = (gradient[axis] - measured[axis]).abs();
            assert!(
                error < 1e-5 * typical,
                "at {column:?}: {gradient:?} against {measured:?}, typically {typical}"
            );
        }
    }
}

#[test]
fn an_erosion_step_is_passed_over() {
    let settings = common::settings();
    let mut without = settings.clone();
    without
        .stack
        .retain(|entry| !matches!(entry.kind, StackEntryKind::ErosionStep(_)));
    assert!(without.stack.len() < settings.stack.len());
    let (with, without) = (Surface::new(&settings), Surface::new(&without));
    for column in [[0, 0], [-700, 311], [1200, -1500], [2040, 2047]] {
        assert_eq!(with.column(column), without.column(column));
    }
}

/// The keys of the fixture's fields.
const CONTINENTS: &str = "77ec40bc-ed38-4d49-b359-47b82eb1846c";
const MOUNTAINS: &str = "340ae6e4-a87e-437f-acc3-a887c28a5ebd";
const HILLS: &str = "b2f57b3a-2e66-445a-9a63-e3d83e151a89";
const SNOWLINE: &str = "2b3f8618-0b81-4611-a234-82419c6242fd";

fn uuid(key: &str) -> Uuid {
    Uuid::parse_str(key).unwrap()
}

#[test]
fn a_disabled_layer_is_skipped_and_costs_nothing() {
    // Only Canyons and Terraces follow Hills, and nothing keeps it.
    let settings = common::settings();
    let mut disabled = settings.clone();
    let mut removed = settings.clone();
    for name in ["Canyons", "Terraces"] {
        disabled
            .stack
            .iter_mut()
            .filter(|entry| entry.name == name)
            .for_each(|entry| entry.enabled = false);
        removed.stack.retain(|entry| entry.name != name);
        assert!(settings.stack.iter().any(|entry| entry.name == name));
    }
    let (all, disabled, removed) = (
        Surface::new(&settings),
        Surface::new(&disabled),
        Surface::new(&removed),
    );
    let hills = uuid(HILLS);
    for column in [[0, 0], [-700, 311], [1200, -1500], [-2048, 2047]] {
        let (one, other) = (
            disabled.column(column).unwrap(),
            removed.column(column).unwrap(),
        );
        assert_eq!(one, other, "at {column:?}");
        assert!(!one.evaluated.contains(&hills), "at {column:?}");
        assert!(all.column(column).unwrap().evaluated.contains(&hills));
    }
}

#[test]
fn a_column_keeps_the_fields_its_soil_layers_rules_and_carvers_follow() {
    let settings = common::settings();
    // Strata and Snowline follow Snowline, Ridges follows Mountains, and
    // Caverns follows Continents in a point of its openness. Hills shapes
    // only the stack, and Calm is a value map.
    let expected = [SNOWLINE, MOUNTAINS, CONTINENTS].map(uuid);
    assert_eq!(kept_fields(&settings), expected);
    assert_eq!(Surface::new(&settings).kept_fields(), expected);
    // A disabled rule, soil layer or carver is skipped.
    let mut disabled = settings.clone();
    for rule in &mut disabled.material_rules {
        rule.enabled = !["Ridges", "Strata", "Snowline"].contains(&rule.name.as_str());
    }
    assert_eq!(kept_fields(&disabled), [CONTINENTS].map(uuid));
    disabled
        .cave_carvers
        .iter_mut()
        .for_each(|carver| carver.enabled = false);
    assert_eq!(kept_fields(&disabled), Vec::<Uuid>::new());
    // A soil layer's thickness that follows Hills keeps it.
    disabled.soil_layers[0].thickness = over(uuid(HILLS), &[(-1.0, 0.0), (1.0, 3.0)]);
    assert_eq!(kept_fields(&disabled), [HILLS].map(uuid));
    disabled.soil_layers[0].enabled = false;
    assert_eq!(kept_fields(&disabled), Vec::<Uuid>::new());
}

/// A rectangle from (0, 0) to (100, 100), a margin of 10, a flat stack at
/// 10 and a floor at −40.
fn margin_settings() -> TerrainSettings {
    let mut settings = plain(10.0, Vec::new(), [0, 0], [100, 100]);
    settings.fill_margin = 10.0;
    settings
}

#[test]
fn the_surface_blends_toward_the_fill_height_over_the_fill_margin() {
    let settings = margin_settings();
    // At x = 2: d = 2.5, t = 0.75, f = 3·0.5625 − 2·0.421875 = 0.84375,
    // and f_z = 0 at z = 50. So the surface is 10 + 0.84375·(−40 − 10).
    let column = at(&settings, [2, 50]);
    assert_eq!(column.surface.value, -32.1875);
    // f′ = 6t(1 − t)·(−1/m) = −0.1125, times −50.
    assert!((column.surface.gradient[0] - 5.625).abs() < 1e-12);
    assert_eq!(column.surface.gradient[1], 0.0);
    // Both sides: w = 1 − (1 − 0.84375)².
    let corner = at(&settings, [97, 2]);
    assert_eq!(
        corner.surface.value,
        10.0 + (1.0 - 0.15625 * 0.15625) * -50.0
    );
    // Beyond the margin, and with a margin of 0, it's the stack's.
    assert_eq!(at(&settings, [10, 89]).surface.value, 10.0);
    let mut none = settings.clone();
    none.fill_margin = 0.0;
    assert_eq!(at(&none, [0, 0]).surface.value, 10.0);
    assert_eq!(at(&none, [0, 0]).surface.gradient, [0.0, 0.0]);
    // With the fill `none` too.
    let mut cut = settings.clone();
    cut.fill = Fill::None;
    assert_eq!(at(&cut, [2, 50]).surface.value, -32.1875);
}

#[test]
fn kept_noise_fields_blend_toward_0_with_the_surfaces_weight() {
    let mut settings = margin_settings();
    let mut f = field(1, 77, Style::Fbm);
    f.feature_size = 30.0;
    settings.noise_fields = vec![f.clone()];
    settings.material_rules = vec![stacks::rule(2, Input::Key(f.key), 0.0.into())];
    let mut unblended = settings.clone();
    unblended.fill_margin = 0.0;
    for (column, weight) in [([2, 50], 0.84375), ([50, 2], 0.84375), ([50, 50], 0.0)] {
        let value = at(&unblended, column).fields[0];
        assert!(value != 0.0);
        let blended = at(&settings, column);
        assert_eq!(
            blended.fields[0],
            value + weight * (0.0 - value),
            "at {column:?}"
        );
        assert_eq!(
            blended.kept_fields[0],
            (blended.fields[0] * 32_768.0).round() as i32
        );
    }
}

#[test]
fn the_blended_surface_and_its_slope_are_continuous_across_a_corner() {
    // A margin of 64 and 50 voxels between the stack and the fill: the
    // gradient turns by at most 50·6/64² ≈ 0.07 a column. A minimum of the
    // two distances would turn it by up to 50·1.5/64 ≈ 1.2 across the
    // corner's diagonal.
    let mut settings = plain(10.0, Vec::new(), [0, 0], [400, 400]);
    settings.fill_margin = 64.0;
    let surface = Surface::new(&settings);
    for x in 0..80 {
        for z in 0..80 {
            let here = surface.column([x, z]).unwrap();
            for next in [[x + 1, z], [x, z + 1]] {
                let there = surface.column(next).unwrap();
                assert!((here.surface.value - there.surface.value).abs() < 1.2);
                for axis in 0..2 {
                    let turn = (here.surface.gradient[axis]
                        - there.surface.gradient[axis])
                        .abs();
                    assert!(turn < 0.1, "from {x}, {z} to {next:?}: {turn}");
                }
                // atan turns at most 180/π degrees per unit of gradient.
                assert!((here.slope - there.slope).abs() < 0.1 * 57.3);
            }
        }
    }
}

#[test]
fn the_slope_is_the_gradients_angle_in_degrees() {
    let settings = margin_settings();
    // The gradient (5.625, 0): atan(5.625) is 79.91940201245768°.
    let column = at(&settings, [2, 50]);
    assert!((column.slope - 79.919_402_012_457_68).abs() < 1e-12);
    assert_eq!(column.kept.slope, 20_459);
    // Flat is 0.
    let flat = at(&settings, [50, 50]);
    assert_eq!(flat.slope, 0.0);
    assert_eq!(flat.kept.slope, 0);
    // The gradient (1, 1)·k: 45° along a diagonal is atan(√2·k) here.
    let corner = at(&settings, [97, 2]);
    let [gx, gz] = corner.surface.gradient;
    assert_eq!(gx, -gz);
    assert!(corner.slope > 45.0 && corner.slope < 90.0);
}

#[test]
fn kept_values_are_whole_steps_rounded_halves_away_from_zero() {
    assert_eq!(fixed::steps(1.0 / 512.0, fixed::HEIGHT), 1);
    assert_eq!(fixed::steps(-1.0 / 512.0, fixed::HEIGHT), -1);
    assert_eq!(fixed::steps(0.99 / 512.0, fixed::HEIGHT), 0);
    assert_eq!(fixed::steps(-32.1875, fixed::HEIGHT), -8240);
    assert_eq!(fixed::steps(90.0, fixed::SLOPE), 23_040);
    assert_eq!(fixed::steps(1.0, fixed::FIELD), 32_768);
    assert_eq!(fixed::steps(-1.0, fixed::FIELD), -32_768);
    assert_eq!(fixed::steps(0.5 / 32_768.0, fixed::FIELD), 1);
    assert_eq!(fixed::steps(-1.5 / 32_768.0, fixed::FIELD), -2);
    assert_eq!(fixed::steps(1024.0, fixed::DISTANCE_IN), 262_144);
    assert_eq!(fixed::steps(2.5, fixed::FLOW), 3);
    // Beyond an i32, the nearest it holds.
    assert_eq!(fixed::steps(1e12, fixed::HEIGHT), i32::MAX);
    assert_eq!(fixed::steps(-1e12, fixed::HEIGHT), i32::MIN);
}

#[test]
fn kept_values_convert_to_f64_exactly_at_the_ends_of_their_ranges() {
    // A value's integer and back, and its value against the exact one.
    let exact = |steps: i32, step: f64, expected: f64| {
        let value = fixed::value(steps, step);
        assert_eq!(value, expected, "{steps} steps of {step}");
        assert_eq!(fixed::steps(value, step), steps);
    };
    // Heights take any i32: ±8,388,608 voxels.
    exact(i32::MAX, fixed::HEIGHT, 8_388_607.996_093_75);
    exact(i32::MIN, fixed::HEIGHT, -8_388_608.0);
    exact(1, fixed::HEIGHT, 0.003_906_25);
    exact(0, fixed::SLOPE, 0.0);
    exact(23_040, fixed::SLOPE, 90.0);
    exact(1, fixed::SLOPE, 0.003_906_25);
    exact(32_768, fixed::FIELD, 1.0);
    exact(-32_768, fixed::FIELD, -1.0);
    exact(-1, fixed::FIELD, -0.000_030_517_578_125);
    exact(262_144, fixed::DISTANCE_IN, 1024.0);
    exact(i32::MAX, fixed::FLOW, 2_147_483_647.0);
    exact(0, fixed::FLOW, 0.0);
    // Distance to water: 0 to 24 thirds, exact at whole voxels.
    assert_eq!(fixed::distance_to_water(0), 0.0);
    assert_eq!(fixed::distance_to_water(24), 8.0);
    assert_eq!(fixed::distance_to_water(3), 1.0);
    assert_eq!(fixed::distance_to_water(1), 1.0 / 3.0);
    // A column's own.
    let column = KeptColumn::dry(-8240, 20_459);
    assert_eq!(column.surface(), -32.1875);
    assert_eq!(column.slope(), 79.917_968_75);
}

#[test]
fn a_value_beyond_an_i32_saturates_and_is_counted() {
    let n = |v: f64| Setting::from(v);
    // A surface curve reaching 10¹⁰ voxels up and down: past what an i32
    // of 1/256 voxels holds.
    let reaching = |sign: f64| {
        plain(
            10.0,
            vec![layer(
                1,
                Blend::Replace,
                over_surface_below(&[(0.0, 0.0), (10.0, sign * 1e10)], false),
                n(1.0),
                n(0.0),
            )],
            [-100, -100],
            [100, 100],
        )
    };
    let high = at(&reaching(1.0), [3, -4]);
    assert_eq!(high.surface.value, 1e10);
    assert_eq!(high.kept.surface, i32::MAX);
    assert_eq!(
        high.clamped,
        Clamped {
            surface: 1,
            slope: 0,
            noise_fields: 0,
        }
    );
    assert!(high.clamped.any());
    let low = at(&reaching(-1.0), [3, -4]);
    assert_eq!(low.kept.surface, i32::MIN);
    assert_eq!(low.clamped.surface, 1);
    // A tile counts every cell it works out: here the 34 × 34 of a chunk
    // column inside the rectangle, and only the 5 × 34 inside of one
    // across its edge.
    let surface = Surface::new(&reaching(1.0));
    let mut tile = surface.empty_tile(0, [-32, -32]);
    assert_eq!(tile.clamped(), Clamped::default());
    surface.work_out_tile(&mut tile);
    assert_eq!(tile.clamped().surface, 34 * 34);
    assert_eq!(*tile.column([5, 6]), high.kept);
    let mut edge = surface.empty_tile(0, [96, -32]);
    surface.work_out_tile(&mut edge);
    assert_eq!(edge.clamped().surface, 5 * 34);
    // A surface within range counts nothing.
    let within = at(&plain(10.0, Vec::new(), [-100, -100], [100, 100]), [0, 0]);
    assert_eq!(within.clamped, Clamped::default());
    assert!(!within.clamped.any());
}

#[test]
fn a_nan_keeps_0_and_is_counted() {
    let n = |v: f64| Setting::from(v);
    // Finite settings, the surface overflowing to infinity, which a
    // replace then takes away from itself: ∞ + 1·(0 − ∞).
    let settings = plain(
        1e308,
        vec![
            layer(1, Blend::Add, n(1e308), n(1.0), n(0.0)),
            layer(2, Blend::Replace, n(0.0), n(1.0), n(0.0)),
        ],
        [-100, -100],
        [100, 100],
    );
    let column = at(&settings, [0, 0]);
    assert!(column.surface.value.is_nan());
    assert_eq!(column.kept.surface, 0);
    assert_eq!(column.clamped.surface, 1);
    // Its gradient takes 0·∞ from the opacity's, so the slope is NaN too.
    assert!(column.slope.is_nan());
    assert_eq!(column.kept.slope, 0);
    assert_eq!(
        column.clamped,
        Clamped {
            surface: 1,
            slope: 1,
            noise_fields: 0,
        }
    );
}

#[test]
fn the_fill_columns_own_count_is_a_function_of_the_settings() {
    let mut settings = common::settings();
    assert_eq!(KeptColumn::fill_clamped(&settings), Clamped::default());
    settings.fill_height = -1e10;
    assert_eq!(KeptColumn::fill(&settings).surface, i32::MIN);
    assert_eq!(KeptColumn::fill_clamped(&settings).surface, 1);
}

#[test]
fn the_fill_column_is_a_function_of_the_settings_alone() {
    let expected = KeptColumn {
        surface: -40 * 256,
        slope: 0,
        distance_to_water: 25,
        nearest_water: None,
        water_level: None,
        flow: 0,
        cave_shield: None,
        river_offset: [0, 0],
    };
    let mut settings = common::settings();
    settings.water.enabled = false;
    assert_eq!(KeptColumn::fill(&settings), expected);
    settings.fill = Fill::None;
    assert_eq!(KeptColumn::fill(&settings), expected);
    settings.fill_height = -12.3;
    assert_eq!(KeptColumn::fill(&settings).surface, -3149);
    // With water, a floor below the sea level is sea: its water level the
    // sea level, its distance 0, its nearest water the sea and its flow 0,
    // its cave shield from 2 voxels below the floor to 2 above the sea
    // level. Beyond a `none` fill, or a floor above the sea, it's dry.
    settings.water.enabled = true;
    settings.sea_level = 3.5;
    settings.fill_height = -40.0;
    settings.fill = Fill::Floor;
    let sea = KeptColumn::fill(&settings);
    assert_eq!(sea.water_level, Some(896));
    assert_eq!(sea.distance_to_water, 0);
    assert_eq!(
        sea.nearest_water,
        Some(bvw_terrain_core::settings::WaterKind::Sea)
    );
    assert_eq!(sea.flow, 0);
    assert_eq!(sea.cave_shield, Some([-42 * 256, 5 * 256 + 128]));
    settings.fill = Fill::None;
    assert_eq!(KeptColumn::fill(&settings), expected);
    settings.fill = Fill::Floor;
    settings.fill_height = 10.0;
    assert_eq!(KeptColumn::fill(&settings).water_level, None);
    // A tile starts with it in every cell, each kept field, cue reading and
    // value map, Calm, at 0.
    let mut dry = common::settings();
    dry.water.enabled = false;
    let surface = Surface::new(&dry);
    let tile = surface.empty_tile(2, [-64, 64]);
    assert_eq!(*tile.column([33, 0]), expected);
    assert!(surface.kept_inputs().len() > 4);
    assert_eq!(
        tile.field_values([33, 0]),
        vec![0; surface.kept_inputs().len()]
    );
    // Beyond the rectangle there is nothing to work out.
    assert_eq!(surface.column([2048, 0]), None);
    assert_eq!(surface.column([0, -2049]), None);
    assert!(surface.column([2047, -2048]).is_some());
}

#[test]
fn a_cell_holds_the_column_at_its_minimum_corner() {
    let tile = ColumnTile::new(3, [-256, 512], Vec::new(), KeptColumn::dry(0, 0));
    assert_eq!(tile.cell_column([0, 0]), [-264, 504]);
    assert_eq!(tile.cell_column([1, 1]), [-256, 512]);
    assert_eq!(tile.cell_column([33, 2]), [-256 + 32 * 8, 520]);
    let edge = ColumnTile::new(
        5,
        [i32::MIN, i32::MAX - 1023],
        Vec::new(),
        KeptColumn::dry(0, 0),
    );
    assert_eq!(
        edge.cell_column([0, 33]),
        [
            i64::from(i32::MIN) - 32,
            i64::from(i32::MAX) - 1023 + 32 * 32
        ]
    );
}

/// Checks that every cell of the tile of `surface` at `level` whose chunk
/// column starts at `first` holds what its column alone gives within the
/// rectangle, and the fill column beyond it.
fn check_tile(surface: &Surface, level: u8, first: [i32; 2]) -> usize {
    let mut tile = surface.empty_tile(level, first);
    surface.work_out_tile(&mut tile);
    let mut inside = 0;
    let mut clamped = Clamped::default();
    for j in 0..TILE_EDGE {
        for i in 0..TILE_EDGE {
            let column = tile.cell_column([i, j]);
            let alone = match column.map(i32::try_from) {
                [Ok(x), Ok(z)] => surface.column([x, z]),
                _ => None,
            };
            match alone {
                Some(alone) => {
                    inside += 1;
                    assert_eq!(
                        *tile.column([i, j]),
                        alone.kept,
                        "{column:?} at level {level}"
                    );
                    assert_eq!(tile.field_values([i, j]), alone.kept_fields);
                    clamped.add(alone.clamped);
                }
                None => {
                    assert!(!surface.contains(column));
                    assert_eq!(*tile.column([i, j]), surface.fill_column());
                    assert!(tile.field_values([i, j]).iter().all(|value| *value == 0));
                }
            }
        }
    }
    assert_eq!(tile.clamped(), clamped, "counted as its columns alone");
    inside
}

#[test]
fn a_tile_gives_each_cell_the_bits_of_its_column_alone() {
    let settings = stacks::second_settings();
    let surface = Surface::new(&settings);
    let [from, to] = [stacks::SECOND_FROM, stacks::SECOND_TO];
    let (x0, z0, x1) = (from[0] as i32, from[1] as i32, to[0] as i32);
    let mut partial = 0;
    for level in [0u8, 1, 3, 5] {
        let span = 32i32 << level;
        let firsts = [
            // Across the rectangle's corner, through the fill margin.
            [x0.div_euclid(span) * span, z0.div_euclid(span) * span],
            [
                x1.div_euclid(span) * span,
                z0.div_euclid(span) * span + span,
            ],
            // Within the margin and well inside, at the origin.
            [x0.div_euclid(span) * span + span, 0],
            [-span, -span],
            [0, 0],
            // At the i32 limit along z.
            [1_000_000_000 / span * span, i32::MAX / span * span],
        ];
        for first in firsts {
            let inside = check_tile(&surface, level, first);
            assert!(inside > 0, "level {level} at {first:?}");
            if inside < (TILE_EDGE * TILE_EDGE) as usize {
                partial += 1;
            }
        }
    }
    assert!(partial >= 8, "{partial} tiles cross the edge");
}

#[test]
fn a_coarse_cell_holds_level_0s_values_at_its_minimum_corner() {
    for settings in [common::settings(), stacks::second_settings()] {
        let surface = Surface::new(&settings);
        let mut fine_tiles = std::collections::BTreeMap::new();
        for (level, first) in [(3u8, [-512, 256]), (1, [1984, -2048]), (4, [0, -512])] {
            let mut coarse = surface.empty_tile(level, first);
            surface.work_out_tile(&mut coarse);
            for j in 0..TILE_EDGE {
                for i in 0..TILE_EDGE {
                    let [x, z] = coarse.cell_column([i, j]).map(|c| c as i32);
                    // The level-0 tile whose chunk column holds the column.
                    let chunk = [x.div_euclid(32) * 32, z.div_euclid(32) * 32];
                    let fine = fine_tiles.entry(chunk).or_insert_with(|| {
                        let mut fine = surface.empty_tile(0, chunk);
                        surface.work_out_tile(&mut fine);
                        fine
                    });
                    let cell = [(x - chunk[0] + 1) as u32, (z - chunk[1] + 1) as u32];
                    assert_eq!(coarse.column([i, j]), fine.column(cell), "{x}, {z}");
                    assert_eq!(coarse.field_values([i, j]), fine.field_values(cell));
                }
            }
        }
    }
}

#[test]
fn the_second_set_is_written_as_a_world_file_holds_settings() {
    let built = stacks::build_second_settings();
    assert_eq!(built.check(Some(&common::materials())), []);
    if std::env::var_os(golden::BLESS).is_some() {
        #[cfg(not(target_arch = "wasm32"))]
        std::fs::write(stacks::SECOND_SETTINGS_PATH, built.to_bytes()).unwrap();
        return;
    }
    assert_eq!(stacks::second_settings(), built);
    assert_eq!(stacks::SECOND_SETTINGS, built.to_bytes());
    let kept = kept_fields(&built);
    assert_eq!(kept.len(), 2);
}

/// Returns a kept column's values as a fixture's integers: its surface,
/// slope, distance to water, nearest water, water level, flow and cave
/// shield, an absent one as 2⁶³, then its noise fields.
fn kept_integers(column: &KeptColumn, fields: &[i32]) -> Vec<u64> {
    let integer = |value: i32| i64::from(value) as u64;
    let absent = 1u64 << 63;
    let mut integers = vec![
        integer(column.surface),
        integer(column.slope),
        integer(column.distance_to_water),
        column.nearest_water.map_or(0, |kind| kind as u64 + 1),
        column.water_level.map_or(absent, integer),
        integer(column.flow),
    ];
    match column.cave_shield {
        Some([from, to]) => integers.extend([integer(from), integer(to)]),
        None => integers.extend([absent, absent]),
    }
    integers.extend(fields.iter().map(|field| integer(*field)));
    integers
}

/// Adds the entries of `surface` at `column`, named `name`: its surface
/// and gradient, slope, noise fields and kept values, or that it lies
/// beyond the rectangle.
fn add_column(
    entries: &mut golden::Entries,
    surface: &Surface,
    name: &str,
    column: [i32; 2],
) {
    let Some(values) = surface.column(column) else {
        entries.integers(format!("{name}: beyond the rectangle"), []);
        return;
    };
    let jet = values.surface;
    entries.numbers(
        format!("{name}: surface and gradient"),
        [jet.value, jet.gradient[0], jet.gradient[1]],
    );
    entries.numbers(format!("{name}: slope"), [values.slope]);
    entries.numbers(
        format!("{name}: noise fields"),
        values.fields.iter().copied(),
    );
    entries.integers(
        format!("{name}: kept"),
        kept_integers(&values.kept, &values.kept_fields),
    );
}

#[test]
fn the_surfaces_are_golden() {
    let mut entries = golden::Entries::default();
    for (set, settings) in [
        ("the fixture", common::settings()),
        ("the second set", stacks::second_settings()),
    ] {
        let surface = Surface::new(&settings);
        entries.integers(
            format!("{set}: the fill column"),
            kept_integers(&surface.fill_column(), &[]),
        );
        for (label, column) in columns::golden_columns(&settings) {
            add_column(&mut entries, &surface, &format!("{set} at {label}"), column);
        }
        // A whole tile at levels 0 and 3, across the rectangle's corner and
        // its fill margin: each cell's surface, slope and noise fields,
        // since every cell's water is a dry column's.
        let from =
            [settings.rectangle.from.x, settings.rectangle.from.z].map(|c| c as i32);
        for level in [0u8, 3] {
            let span = 32i32 << level;
            let first = [
                from[0].div_euclid(span) * span + span,
                from[1].div_euclid(span) * span,
            ];
            let mut tile = surface.empty_tile(level, first);
            surface.work_out_tile(&mut tile);
            let mut integers = Vec::new();
            for j in 0..TILE_EDGE {
                for i in 0..TILE_EDGE {
                    let column = tile.column([i, j]);
                    // A cell within the rectangle is dry until the pass gives
                    // its water, and one beyond it holds the fill column.
                    assert!(
                        *column == KeptColumn::dry(column.surface, column.slope)
                            || *column == surface.fill_column()
                    );
                    let built_in = [column.surface, column.slope];
                    let values = built_in.iter().chain(tile.field_values([i, j]));
                    integers.extend(values.map(|value| i64::from(*value) as u64));
                }
            }
            entries.integers(
                format!("{set}: the tile at level {level} from {first:?}"),
                integers,
            );
        }
    }
    golden::fixture!("surface").check(&entries);
}

#[test]
fn a_tile_names_each_piece_as_it_finishes_and_keeps_its_bits() {
    use bvw_terrain_core::surface::Piece::{NoiseField, NoiseLayer};
    let settings = stacks::bar_weight();
    let surface = Surface::new(&settings);
    let [c, m] = [0, 1].map(|index| settings.noise_fields[index].key);
    let layer = |index: usize| NoiseLayer(settings.stack[index].key);
    // A tile inside, one across the rectangle's corner, and a coarse one.
    for (level, first, cells) in [
        (0u8, [0, 0], 34 * 34),
        (0, [-2048 - 16, -2048 - 16], 17 * 17),
        (3, [512, -256], 34 * 34),
    ] {
        let mut alone = surface.empty_tile(level, first);
        surface.work_out_tile(&mut alone);
        let mut observed = surface.empty_tile(level, first);
        let mut named = Vec::new();
        let worked_out =
            surface.work_out_tile_observed(&mut observed, &mut |piece| named.push(piece));
        assert_eq!(observed, alone);
        assert_eq!(worked_out, cells);
        // Each layer after the fields it follows, each field once.
        assert_eq!(
            named,
            [
                NoiseField(c),
                layer(0),
                NoiseField(m),
                layer(1),
                layer(2),
                layer(3)
            ]
        );
    }
    // Every cell has the bits of its column worked out alone.
    let mut tile = surface.empty_tile(0, [96, -64]);
    surface.work_out_tile_observed(&mut tile, &mut |_| {});
    for j in 0..TILE_EDGE {
        for i in 0..TILE_EDGE {
            let column = tile.cell_column([i, j]).map(|c| c as i32);
            let values = surface.column(column).expect("within");
            assert_eq!(*tile.column([i, j]), values.kept);
        }
    }
}

#[test]
fn a_tile_names_a_field_after_those_it_follows_and_the_kept_fields_after_the_stack() {
    use bvw_terrain_core::surface::Piece::{NoiseField, NoiseLayer};
    let (a, b, c, d, e) = (
        noise::key(1),
        noise::key(2),
        noise::key(3),
        noise::key(4),
        noise::key(5),
    );
    let mut fields: Vec<_> = (1..=5).map(|n| field(n, n as u32, Style::Fbm)).collect();
    fields[0].roughness = over(b, &[(-1.0, 0.3), (1.0, 0.6)]);
    let mut disabled = layer(
        23,
        Blend::Add,
        over(d, &[(-1.0, 0.0), (1.0, 9.0)]),
        1.0.into(),
        0.0.into(),
    );
    disabled.enabled = false;
    let stack = vec![
        layer(
            21,
            Blend::Add,
            over(a, &[(-1.0, 0.0), (1.0, 9.0)]),
            1.0.into(),
            0.0.into(),
        ),
        // An add uses no smoothness, so c is never worked out.
        layer(
            22,
            Blend::Add,
            3.0.into(),
            1.0.into(),
            over(c, &[(-1.0, 0.0), (1.0, 2.0)]),
        ),
        disabled,
    ];
    let mut settings = plain(0.0, stack, [-100, -100], [100, 100]);
    settings.noise_fields = fields;
    let mut soil = common::settings().soil_layers.remove(0);
    soil.enabled = true;
    soil.thickness = over(e, &[(-1.0, 1.0), (1.0, 3.0)]);
    settings.soil_layers = vec![soil];
    let surface = Surface::new(&settings);
    assert_eq!(
        surface.worked_out(),
        [
            NoiseLayer(noise::key(21)),
            NoiseLayer(noise::key(22)),
            NoiseField(a),
            NoiseField(b),
            NoiseField(e)
        ]
    );
    let mut tile = surface.empty_tile(0, [0, 0]);
    let mut named = Vec::new();
    surface.work_out_tile_observed(&mut tile, &mut |piece| named.push(piece));
    assert_eq!(
        named,
        [
            NoiseField(b),
            NoiseField(a),
            NoiseLayer(noise::key(21)),
            NoiseLayer(noise::key(22)),
            NoiseField(e)
        ]
    );
}

/// The Miri subset's: both sets' surfaces at five of their golden columns,
/// never a tile.
#[test]
fn miri_the_surfaces_are_golden_at_a_few_columns() {
    let mut entries = golden::Entries::default();
    for (set, settings) in [
        ("the fixture", common::settings()),
        ("the second set", stacks::second_settings()),
    ] {
        let surface = Surface::new(&settings);
        for (label, column) in golden::a_few(columns::golden_columns(&settings)) {
            add_column(&mut entries, &surface, &format!("{set} at {label}"), column);
        }
    }
    golden::fixture!("surface").check_some(&entries);
}
