//! An erosion step's gully filter: its offset over hand-built surfaces, its
//! place in the surface stack on every path that works columns out, its
//! bound over a box, its rule in the terrain precompute's run, and its
//! golden fixtures.

#![cfg(feature = "precompute")]

mod common;
mod golden;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_terrain_core::gully::{Gully, PivotSlope, Varying};
use bvw_terrain_core::noise::ColumnBox;
use bvw_terrain_core::precompute::{
    Input, Options, PrecomputedTerrain, Stage, precompute, reach,
};
use bvw_terrain_core::settings::{
    Blend, GullyFilter, Pair, StackEntry, StackEntryKind, StreamPower, Style,
    TerrainSeed, TerrainSettings,
};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{Jet2, Seed};

use noise::{field, key, over};

/// The region edge of the tests: the least a world file allows.
const EDGE: u32 = 32;

/// The erosion steps' keys.
const LOWER: u128 = 901;
const UPPER: u128 = 902;

/// The hills' noise field's key number, and the strength's.
const HILLS: u128 = 801;
const STRENGTH: u128 = 802;

/// Returns the enabled gully filter used by the fixtures.
fn filter() -> GullyFilter {
    GullyFilter {
        enabled: true,
        gully_size: 96.0,
        octaves: 5,
        lacunarity: 2.0,
        gain: 0.5,
        strength: 12.0.into(),
        weight: 0.5.into(),
        detail: 1.5.into(),
        slope_weight: 0.5,
        slopes: Pair {
            from: 0.1,
            to: 0.6,
            other_fields: Default::default(),
        },
        fade_amount: 0.35,
        crest_sharpness: 1.5,
        fade_heights: Pair {
            from: 20.0,
            to: 160.0,
            other_fields: Default::default(),
        },
        jitter: 1.0,
        wall_softness: 0.8,
        other_fields: Default::default(),
    }
}

/// Returns an erosion step keyed `number` whose stream power is off and
/// whose gully filter is `filter`, with the seed number `seed`.
fn gully_step(number: u128, seed: u32, filter: GullyFilter) -> StackEntry {
    let mut entry = common::settings()
        .stack
        .into_iter()
        .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .expect("the fixture has an erosion step");
    entry.key = key(number);
    entry.name = format!("Erosion {number}");
    let StackEntryKind::ErosionStep(step) = &mut entry.kind else {
        unreachable!()
    };
    step.seed = seed;
    step.stream_power = StreamPower {
        enabled: false,
        node_spacing: 8.0,
        erodibility: 0.006.into(),
        area_exponent: 0.5,
        time_step: 1.0,
        steps: 30,
        diffusivity: 2.0,
        uplift: 0.0,
        other_fields: Default::default(),
    };
    step.gully_filter = filter;
    entry
}

/// Returns the gully filter of the erosion step keyed `number`, to change
/// it.
fn gully_of(settings: &mut TerrainSettings, number: u128) -> &mut GullyFilter {
    let entry = settings
        .stack
        .iter_mut()
        .find(|entry| entry.key == key(number))
        .expect("the step is in the stack");
    let StackEntryKind::ErosionStep(step) = &mut entry.kind else {
        panic!("the entry is an erosion step")
    };
    &mut step.gully_filter
}

/// Returns the stream power of the erosion step keyed `number`.
fn power_of(settings: &mut TerrainSettings, number: u128) -> &mut StreamPower {
    let entry = settings
        .stack
        .iter_mut()
        .find(|entry| entry.key == key(number))
        .expect("the step is in the stack");
    let StackEntryKind::ErosionStep(step) = &mut entry.kind else {
        panic!("the entry is an erosion step")
    };
    &mut step.stream_power
}

/// Returns hills over the base height 0, eroded by one erosion step keyed
/// [`LOWER`] with the gully filter `filter`, over the rectangle from `from`
/// to `to`, whose strength may follow the field keyed [`STRENGTH`].
fn hills(from: [i64; 2], to: [i64; 2], filter: GullyFilter) -> TerrainSettings {
    let mut hills = field(HILLS, 7, Style::Fbm);
    hills.feature_size = 120.0;
    hills.octaves = 3;
    let mut strength = field(STRENGTH, 8, Style::Fbm);
    strength.feature_size = 80.0;
    let stack = vec![
        stacks::layer(
            11,
            Blend::Add,
            over(hills.key, &[(-1.0, -10.0), (1.0, 130.0)]),
            1.0.into(),
            0.0.into(),
        ),
        gully_step(LOWER, 31, filter),
    ];
    let mut settings = stacks::plain(0.0, stack, from, to);
    settings.noise_fields = vec![hills, strength];
    settings.sea_level = 0.0;
    // The rivers and lakes pass reads the whole stack, a gully filter's
    // settings too, so it would rerun after each change these tests make
    // to one; its own tests cover that.
    settings.water.enabled = false;
    settings
}

/// Returns hills over a small rectangle across the origin.
fn small(filter: GullyFilter) -> TerrainSettings {
    hills([-150, -90], [140, 110], filter)
}

/// Returns the gully filter with its strength over the strength field.
fn over_a_field() -> GullyFilter {
    let mut filter = filter();
    filter.strength = over(key(STRENGTH), &[(-1.0, 6.0), (1.0, 16.0)]);
    filter
}

/// Returns the hills with a second erosion step above the first, keyed
/// [`UPPER`], both with the gully filter on and stream power off, a noise
/// layer between them and one on top.
fn two_steps() -> TerrainSettings {
    let mut settings = hills([-40, -20], [110, 90], filter());
    let mut upper = filter();
    upper.gully_size = 48.0;
    upper.octaves = 4;
    settings.stack.push(stacks::layer(
        12,
        Blend::Add,
        over(key(HILLS), &[(-1.0, 0.0), (1.0, 20.0)]),
        1.0.into(),
        0.0.into(),
    ));
    settings.stack.push(gully_step(UPPER, 32, upper));
    settings.stack.push(stacks::layer(
        13,
        Blend::Add,
        3.0.into(),
        1.0.into(),
        0.0.into(),
    ));
    settings
}

/// A small generator of numbers, the same on every target.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

// The offset over hand-built surfaces.

/// A surface below, with its gradient, at a point in voxels.
type Analytic = fn([f64; 2]) -> (f64, [f64; 2]);

/// A steady slope.
fn slope(at: [f64; 2]) -> (f64, [f64; 2]) {
    (90.0 + 0.35 * at[0] + 0.15 * at[1], [0.35, 0.15])
}

/// A crest along z: a ridge falling away either side.
fn crest(at: [f64; 2]) -> (f64, [f64; 2]) {
    let side = if at[0] < 0.0 { 1.0 } else { -1.0 };
    (100.0 + 0.4 * side * at[0], [0.4 * side, 0.0])
}

/// A crease along z: a valley floor rising either side.
fn crease(at: [f64; 2]) -> (f64, [f64; 2]) {
    let side = if at[0] < 0.0 { -1.0 } else { 1.0 };
    (30.0 + 0.4 * side * at[0], [0.4 * side, 0.0])
}

/// Flat ground.
fn flat(_: [f64; 2]) -> (f64, [f64; 2]) {
    (60.0, [0.0, 0.0])
}

/// A cone with its tip at the origin, 0.5 a voxel steep.
fn cone(at: [f64; 2]) -> (f64, [f64; 2]) {
    let radius = (at[0] * at[0] + at[1] * at[1]).sqrt();
    match radius > 0.0 {
        true => (
            140.0 - 0.5 * radius,
            [-0.5 * at[0] / radius, -0.5 * at[1] / radius],
        ),
        false => (140.0, [0.0, 0.0]),
    }
}

/// Returns the surfaces the filter is worked out over, by name.
fn analytic() -> Vec<(&'static str, Analytic)> {
    vec![
        ("slope", slope),
        ("crest", crest),
        ("crease", crease),
        ("flat", flat),
        ("cone", cone),
    ]
}

/// Seeds `filter` as an erosion step with the given seed in the fixture.
fn made(filter: &GullyFilter, seed: u32) -> Gully {
    Gully::new(filter, Seed::effective(TerrainSeed(0x5EED_5EED), seed))
}

/// Returns the offset the filter `gully` adds to `surface` at `column`,
/// with the surface read at each pivot's own column.
fn offset(gully: &Gully, surface: Analytic, column: [i64; 2], varying: Varying) -> Jet2 {
    let position = column.map(|along| along as f64 + 0.5);
    let (value, gradient) = surface(position);
    gully.offset(
        position,
        Jet2 { value, gradient },
        varying,
        &|octave, cell| {
            let pivot = gully.pivot(octave, cell);
            let at = pivot.map(|along| (along * gully.cell(octave)).floor() + 0.5);
            PivotSlope::of_gradient(surface(at).1)
        },
    )
}

/// The varying settings at their defaults.
const DEFAULTS: Varying = Varying {
    strength: 12.0,
    weight: 0.5,
    detail: 1.5,
};

/// The columns the filter's fixtures hold: the origin, negative, a few
/// ordinary and far ones.
fn golden_columns() -> Vec<(String, [i64; 2])> {
    [
        [0, 0],
        [-1, -1],
        [37, -81],
        [-203, 118],
        [1_000, 2_000],
        [-12_345, 54_321],
        [2_000_000, -3_000_000],
        [2_147_483_647, -2_147_483_648],
    ]
    .into_iter()
    .map(|column| (format!("{column:?}"), column))
    .collect()
}

#[test]
fn the_filter_is_golden_over_hand_built_surfaces() {
    let mut entries = golden::Entries::default();
    let gully = made(&filter(), 5005);
    for (name, surface) in analytic() {
        for (label, column) in golden_columns() {
            let jet = offset(&gully, surface, column, DEFAULTS);
            entries.numbers(
                format!("{name} at {label}"),
                [jet.value, jet.gradient[0], jet.gradient[1]],
            );
        }
    }
    golden::fixture!("gully").check(&entries);
}

#[test]
fn miri_the_filter_is_golden_at_a_few_columns() {
    let mut entries = golden::Entries::default();
    let gully = made(&filter(), 5005);
    for (name, surface) in analytic() {
        for (label, column) in golden_columns().into_iter().step_by(3).take(2) {
            let jet = offset(&gully, surface, column, DEFAULTS);
            entries.numbers(
                format!("{name} at {label}"),
                [jet.value, jet.gradient[0], jet.gradient[1]],
            );
        }
    }
    golden::fixture!("gully").check_some(&entries);
}

/// Returns the surface after the gully filter at the golden columns,
/// across a rectangle that holds them, with the strength over a noise field.
fn golden_surface_entries(entries: &mut golden::Entries, columns: &[(String, [i64; 2])]) {
    let (from, to) = (-2_147_483_000, 2_147_483_000);
    let settings = hills([from, from], [to, to], over_a_field());
    let surface = surface_of(&settings);
    for (label, column) in columns {
        if let Some(values) = surface.column(column.map(|along| along as i32)) {
            let jet = values.surface;
            entries.numbers(
                format!("over a field at {label}"),
                [jet.value, jet.gradient[0], jet.gradient[1]],
            );
        }
    }
}

#[test]
fn the_filter_is_golden_over_a_strength_that_follows_a_noise_field() {
    let mut entries = golden::Entries::default();
    golden_surface_entries(&mut entries, &golden_columns());
    golden::fixture!("gully_field").check(&entries);
}

#[test]
fn flat_ground_keeps_its_height() {
    let gully = made(&filter(), 5005);
    for (_, column) in golden_columns() {
        let jet = offset(&gully, flat, column, DEFAULTS);
        assert!(jet.value.abs() < 1e-9, "{} at {column:?}", jet.value);
        assert!(jet.gradient.iter().all(|slope| slope.abs() < 1e-9));
    }
}

#[test]
fn steep_ground_is_cut_into_gullies() {
    let gully = made(&filter(), 5005);
    let mut cut = 0;
    for z in 0..40 {
        for x in 0..40 {
            let column = [x * 5 - 100, z * 5 - 100];
            if offset(&gully, slope, column, DEFAULTS).value.abs() > 1.0 {
                cut += 1;
            }
        }
    }
    assert!(
        cut > 400,
        "{cut} of 1600 columns are cut by more than a voxel"
    );
}

#[test]
fn the_offset_is_continuous_across_a_crease_of_the_surface_below() {
    let gully = made(&filter(), 5005);
    for surface in [crease as Analytic, crest as Analytic] {
        for z in -12..12 {
            let at = |x: f64| {
                let position = [x, f64::from(z) * 7.0 + 0.25];
                let (value, gradient) = surface(position);
                gully.offset(
                    position,
                    Jet2 { value, gradient },
                    DEFAULTS,
                    &|octave, cell| {
                        let pivot = gully.pivot(octave, cell);
                        let at =
                            pivot.map(|along| (along * gully.cell(octave)).floor() + 0.5);
                        PivotSlope::of_gradient(surface(at).1)
                    },
                )
            };
            let (left, right) = (at(-1e-4), at(1e-4));
            assert!(
                (left.value - right.value).abs() < 1e-3,
                "{} against {} at z {z}",
                left.value,
                right.value
            );
        }
    }
}

#[test]
fn a_weight_of_0_gives_no_offset() {
    let gully = made(&filter(), 5005);
    let varying = Varying {
        weight: 0.0,
        ..DEFAULTS
    };
    let jet = offset(&gully, slope, [10, 10], varying);
    assert_eq!(
        jet,
        Jet2 {
            value: 0.0,
            gradient: [0.0, 0.0]
        }
    );
}

#[test]
fn a_pivot_is_within_half_a_cell_times_the_jitter_of_its_cells_centre() {
    for jitter in [0.0, 0.5, 1.0] {
        let mut settings = filter();
        settings.jitter = jitter;
        let gully = made(&settings, 5005);
        for octave in 0..5 {
            for cell in [[0, 0], [-3, 7], [123_456, -98_765]] {
                let pivot = gully.pivot(octave, cell);
                for axis in 0..2 {
                    let centre = cell[axis] as f64 + 0.5;
                    assert!((pivot[axis] - centre).abs() <= 0.5 * jitter + 1e-12);
                }
            }
        }
    }
    let gully = made(&filter(), 5005);
    assert_ne!(gully.pivot(0, [3, 4]), gully.pivot(1, [3, 4]));
    assert_ne!(
        gully.pivot(0, [3, 4]),
        made(&filter(), 5006).pivot(0, [3, 4])
    );
}

#[test]
fn octave_o_has_cells_of_the_gully_size_over_lacunarity_to_the_o() {
    let mut settings = filter();
    settings.lacunarity = 2.3;
    let gully = made(&settings, 1);
    let (mut cell, mut amplitude) = (96.0, 1.0);
    for octave in 0..5 {
        assert!((gully.cell(octave) - cell).abs() < 1e-9 * cell);
        assert!((gully.amplitude(octave) - amplitude).abs() < 1e-15);
        cell /= 2.3;
        amplitude *= 0.5;
    }
}

// The filter in the stack.

/// Returns the surface of `settings`, which has no stream power on.
fn surface_of(settings: &TerrainSettings) -> Surface {
    Surface::new(settings)
}

#[test]
fn the_filter_adds_its_offset_to_the_surface_below_it_with_its_gradient() {
    let with = small(filter());
    let mut without = with.clone();
    gully_of(&mut without, LOWER).enabled = false;
    let (with, without) = (surface_of(&with), surface_of(&without));
    let mut moved = 0;
    for column in [[-100, -60], [0, 0], [-1, 7], [60, 30], [100, 80]] {
        let after = with.column(column).unwrap().surface;
        let before = without.column(column).unwrap().surface;
        if (after.value - before.value).abs() > 0.5 {
            moved += 1;
        }
        assert!(after.value.is_finite());
    }
    assert!(moved >= 3, "{moved} of 5 columns move");
}

#[test]
fn with_the_filter_off_or_the_step_disabled_the_offset_is_0() {
    let mut off = small(filter());
    gully_of(&mut off, LOWER).enabled = false;
    let mut disabled = small(filter());
    disabled.stack[1].enabled = false;
    let mut without = small(filter());
    without.stack.pop();
    let (off, disabled, without) = (
        surface_of(&off),
        surface_of(&disabled),
        surface_of(&without),
    );
    for column in [[-100, -60], [0, 0], [60, 30]] {
        let base = without.column(column).unwrap();
        for surface in [&off, &disabled] {
            let values = surface.column(column).unwrap();
            assert_eq!(values.surface, base.surface);
            assert_eq!(values.kept, base.kept);
        }
    }
}

#[test]
fn the_tile_path_gives_the_bits_one_column_at_a_time_gives() {
    for settings in [small(filter()), small(over_a_field()), {
        let mut two = two_steps();
        two.rectangle = stacks::rectangle([-150, -90], [140, 110]);
        two
    }] {
        let surface = surface_of(&settings);
        for (level, first) in [
            (0, [-32, -32]),
            (0, [96, 64]),
            (1, [-128, -64]),
            (2, [-128, -128]),
            (4, [-256, -256]),
        ] {
            let mut tile = surface.empty_tile(level, first);
            surface.work_out_tile(&mut tile);
            for j in 0..32 {
                for i in 0..32 {
                    let column = tile.cell_column([i, j]);
                    let at = column.map(|c| c as i32);
                    if let Some(values) = surface.column(at) {
                        assert_eq!(*tile.column([i, j]), values.kept, "at {column:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_later_step_reads_the_earlier_steps_gullies_in_the_surface_below_it() {
    let settings = two_steps();
    let surface = surface_of(&settings);
    // The surface below the upper step is the stack up to it, the lower
    // step's gullies included.
    let mut shorter = settings.clone();
    shorter.stack.truncate(3);
    let shorter = surface_of(&shorter);
    for column in [[-30, -10], [20, 20], [100, 80]] {
        let (below, _) = surface.below_step(key(UPPER), column, &0.0.into()).unwrap();
        assert_eq!(
            below.to_bits(),
            shorter.column(column).unwrap().surface.value.to_bits(),
            "at {column:?}"
        );
    }
    let mut lower_off = settings.clone();
    gully_of(&mut lower_off, LOWER).enabled = false;
    let lower_off = surface_of(&lower_off);
    let (with, without) = (
        surface
            .below_step(key(UPPER), [20, 20], &0.0.into())
            .unwrap()
            .0,
        lower_off
            .below_step(key(UPPER), [20, 20], &0.0.into())
            .unwrap()
            .0,
    );
    assert_ne!(with.to_bits(), without.to_bits());
    // And the upper step's gully filter changes the surface above it.
    let mut off = settings.clone();
    gully_of(&mut off, UPPER).enabled = false;
    let off = surface_of(&off);
    let moved = [[-30, -10], [20, 20], [100, 80], [0, 0]]
        .into_iter()
        .filter(|column| {
            (surface.column(*column).unwrap().surface.value
                - off.column(*column).unwrap().surface.value)
                .abs()
                > 0.1
        })
        .count();
    assert!(moved >= 2);
}

#[test]
fn a_strength_over_a_noise_field_varies_the_gullies_depth() {
    let plain = surface_of(&small(filter()));
    let varying = surface_of(&small(over_a_field()));
    let moved = [[-100, -60], [0, 0], [60, 30], [100, 80], [-20, 70]]
        .into_iter()
        .filter(|column| {
            (plain.column(*column).unwrap().surface.value
                - varying.column(*column).unwrap().surface.value)
                .abs()
                > 0.01
        })
        .count();
    assert!(moved >= 3);
}

// Its bound over a box.

/// Returns random chunk columns' footprints at LOD level `level`, around and
/// across `from` to `to`.
fn boxes(level: u8, from: [i64; 2], to: [i64; 2], count: usize) -> Vec<ColumnBox> {
    let mut numbers = Numbers(0x5EED_1234_5678_9ABC ^ u64::from(level));
    let size = 32i64 << level;
    (0..count)
        .map(|_| {
            let along = |from: i64, to: i64, numbers: &mut Numbers| {
                let span = (to - from + size) as u64;
                from - size + 1 + numbers.next(span) as i64
            };
            let x = along(from[0], to[0], &mut numbers);
            let z = along(from[1], to[1], &mut numbers);
            let size = size - 1;
            let size = if numbers.next(3) == 0 { size / 7 } else { size };
            ColumnBox {
                least: [x as i32, z as i32],
                most: [(x + size) as i32, (z + size) as i32],
            }
        })
        .collect()
}

/// Checks that the bound over each of `boxes` at `level` holds the exact
/// value, the kept ones and the slope of every `step`th column of it that
/// lies in `settings`' rectangle. Returns how many it checked.
fn every_column_within(settings: &TerrainSettings, level: u8, count: usize) -> usize {
    let surface = surface_of(settings);
    let (from, to) = (&settings.rectangle.from, &settings.rectangle.to);
    let mut checked = 0;
    for columns in boxes(level, [from.x, from.z], [to.x, to.z], count) {
        let (Some(bound), Some(kept)) = (
            surface.bound_at_level(columns, level),
            surface.kept_bound_at_level(columns, level),
        ) else {
            continue;
        };
        assert_eq!(bound.kept_surface, kept.surface.kept_surface);
        let size = i64::from(columns.most[0]) - i64::from(columns.least[0]) + 1;
        let step = (size / 17).max(1);
        let mut z = i64::from(columns.least[1]);
        while z <= i64::from(columns.most[1]) {
            let mut x = i64::from(columns.least[0]);
            while x <= i64::from(columns.most[0]) {
                if let Some(values) = surface.column([x as i32, z as i32]) {
                    assert!(
                        bound.surface.value.contains(values.surface.value),
                        "{} at {:?} of {columns:?}: {:?}",
                        values.surface.value,
                        [x, z],
                        bound.surface.value
                    );
                    assert!(bound.kept_surface.contains(values.kept.surface()));
                    assert!(bound.kept_slope.contains(values.kept.slope()));
                    for axis in 0..2 {
                        assert!(
                            bound.surface.gradient[axis]
                                .contains(values.surface.gradient[axis]),
                            "{:?} at {:?}: {:?}",
                            values.surface.gradient,
                            [x, z],
                            bound.surface.gradient
                        );
                    }
                    checked += 1;
                }
                x += step;
            }
            z += step;
        }
    }
    checked
}

#[test]
fn the_bound_over_random_boxes_at_levels_0_to_5_holds_every_exact_value() {
    let mut checked = 0;
    for settings in [small(filter()), small(over_a_field()), two_steps()] {
        for level in 0..=5 {
            checked += every_column_within(&settings, level, 5);
        }
    }
    assert!(checked > 2_000, "{checked} columns checked");
}

#[test]
fn the_bound_holds_the_exact_values_with_other_settings() {
    let mut steep = filter();
    steep.weight = 1.7.into();
    steep.detail = 0.6.into();
    steep.strength = 25.0.into();
    steep.fade_amount = 1.0;
    let mut gentle = filter();
    gentle.slopes = Pair {
        from: 0.0,
        to: 0.05,
        other_fields: Default::default(),
    };
    gentle.gully_size = 20.0;
    gentle.octaves = 6;
    gentle.jitter = 0.4;
    for filter in [steep, gentle] {
        let settings = small(filter);
        for level in [0, 2, 3, 5] {
            every_column_within(&settings, level, 4);
        }
    }
}

#[test]
fn the_reach_is_scaled_by_the_slope_mask_at_levels_0_to_2_and_whole_from_3() {
    // Flat hills have no slope for gullies to grow on.
    let mut settings = small(filter());
    settings.stack[0] =
        stacks::layer(11, Blend::Add, 40.0.into(), 1.0.into(), 0.0.into());
    let surface = surface_of(&settings);
    let columns = ColumnBox {
        least: [-20, -20],
        most: [11, 11],
    };
    let at = |level: u8| {
        surface
            .bound_at_level(columns, level)
            .unwrap()
            .surface
            .value
    };
    let (masked, whole) = (at(0), at(3));
    assert!(masked.most - masked.least < 1e-6, "{masked:?}");
    assert!(whole.most - whole.least > 20.0, "{whole:?}");
    assert_eq!(at(0), at(1));
    assert_eq!(at(3), at(5));
    // The plain bound is the level 0 one.
    assert_eq!(surface.bound(columns).unwrap().surface.value, masked);
}

#[test]
fn a_weight_that_can_reach_0_bounds_loosely_but_holds() {
    let mut loose = filter();
    loose.weight = over(key(STRENGTH), &[(-1.0, 0.0), (1.0, 0.5)]);
    let settings = small(loose);
    every_column_within(&settings, 1, 4);
}

// Its rule in the run.

fn input(settings: TerrainSettings) -> Input {
    Input {
        settings,
        materials: common::materials(),
        painted_maps: Vec::new(),
        region_edge: EDGE,
    }
}

/// Precomputes `settings` on two threads from `previous`, if any.
fn run(
    settings: TerrainSettings,
    previous: Option<&PrecomputedTerrain>,
) -> PrecomputedTerrain {
    let options = Options {
        threads: 2,
        on_thread_start: None,
        previous: previous.map(|previous| Arc::new(previous.clone())),
    };
    precompute(input(settings), options)
        .expect("the input is checked")
        .wait()
}

/// Checks that `terrain` holds the parts a whole run of its settings
/// gives, its kept results, columns and hint bounds included.
fn same_parts_as_a_whole_run(terrain: &PrecomputedTerrain) {
    let whole = run(terrain.settings().clone(), None);
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.columns_inputs(), whole.columns_inputs());
    assert_eq!(terrain.hint_bounds_inputs(), whole.hint_bounds_inputs());
    for (key, _) in whole.columns() {
        assert_eq!(terrain.region_inputs(*key), whole.region_inputs(*key));
    }
}

/// Returns [`two_steps`] with stream power on in both, quick.
fn eroded_steps() -> TerrainSettings {
    let mut settings = two_steps();
    for number in [LOWER, UPPER] {
        let power = power_of(&mut settings, number);
        power.enabled = true;
        power.steps = 30;
        power.node_spacing = 8.0;
    }
    settings
}

/// Runs `changed` from a whole run of [`eroded_steps`], and checks it gives
/// a whole run's bits having run `passes` passes, with the earliest stage
/// the reach reports `stage`.
fn rerun(
    changed: TerrainSettings,
    passes: usize,
    stage: Option<Stage>,
) -> (PrecomputedTerrain, PrecomputedTerrain) {
    let previous = run(eroded_steps(), None);
    assert_eq!(reach(&input(changed.clone()), &previous).stage, stage);
    let terrain = run(changed, Some(&previous));
    assert_eq!(terrain.work().passes, passes);
    same_parts_as_a_whole_run(&terrain);
    (previous, terrain)
}

fn name(number: u128) -> String {
    format!("stream-power:{}", key(number))
}

/// A change to a gully filter's settings.
type Changing = fn(&mut GullyFilter);

/// Each setting of the gully filter, changed.
fn changes() -> Vec<(&'static str, Changing)> {
    vec![
        ("gully size", |filter| filter.gully_size = 90.0),
        ("octaves", |filter| filter.octaves = 3),
        ("lacunarity", |filter| filter.lacunarity = 2.2),
        ("gain", |filter| filter.gain = 0.4),
        ("strength", |filter| filter.strength = 11.0.into()),
        ("strength over a field", |filter| {
            filter.strength = over(key(STRENGTH), &[(-1.0, 4.0), (1.0, 14.0)]);
        }),
        ("weight", |filter| filter.weight = 0.6.into()),
        ("detail", |filter| filter.detail = 1.2.into()),
        ("slope weight", |filter| filter.slope_weight = 0.4),
        ("slopes", |filter| filter.slopes.to = 0.7),
        ("fade amount", |filter| filter.fade_amount = 0.3),
        ("crest sharpness", |filter| filter.crest_sharpness = 1.0),
        ("fade heights", |filter| filter.fade_heights.to = 150.0),
        ("jitter", |filter| filter.jitter = 0.9),
        ("wall softness", |filter| filter.wall_softness = 0.7),
    ]
}

#[test]
fn a_change_to_the_lower_steps_gully_filter_keeps_its_stream_power_and_reruns_the_upper()
{
    for (what, change) in changes() {
        let mut changed = eroded_steps();
        change(gully_of(&mut changed, LOWER));
        let previous = run(eroded_steps(), None);
        assert_eq!(
            reach(&input(changed.clone()), &previous).stage,
            Some(Stage::StreamPower(key(UPPER))),
            "{what}"
        );
        let terrain = run(changed, Some(&previous));
        assert_eq!(terrain.work().passes, 1, "{what}");
        assert_eq!(
            terrain.kept_result(&name(LOWER)),
            previous.kept_result(&name(LOWER)),
            "{what}"
        );
        assert_ne!(
            terrain.kept_result(&name(UPPER)),
            previous.kept_result(&name(UPPER)),
            "{what}"
        );
        same_parts_as_a_whole_run(&terrain);
    }
}

#[test]
fn a_change_to_the_upper_steps_gully_filter_keeps_every_stream_power_result() {
    for (what, change) in changes() {
        let mut changed = eroded_steps();
        change(gully_of(&mut changed, UPPER));
        let previous = run(eroded_steps(), None);
        assert_eq!(
            reach(&input(changed.clone()), &previous).stage,
            Some(Stage::Columns),
            "{what}"
        );
        let terrain = run(changed, Some(&previous));
        assert_eq!(terrain.work().passes, 0, "{what}");
        for number in [LOWER, UPPER] {
            assert_eq!(
                terrain.kept_result(&name(number)),
                previous.kept_result(&name(number)),
                "{what}"
            );
        }
        assert_ne!(terrain.columns(), previous.columns(), "{what}");
        same_parts_as_a_whole_run(&terrain);
    }
}

#[test]
fn a_change_to_a_steps_seed_or_its_gully_filters_enabled_flag_reaches_as_a_setting_does()
{
    let mut seeded = eroded_steps();
    for entry in &mut seeded.stack {
        if let StackEntryKind::ErosionStep(step) = &mut entry.kind
            && entry.key == key(LOWER)
        {
            step.seed += 1;
        }
    }
    rerun(seeded, 1, Some(Stage::StreamPower(key(UPPER))));
    let mut off = eroded_steps();
    gully_of(&mut off, UPPER).enabled = false;
    rerun(off, 0, Some(Stage::Columns));
    let mut lower_off = eroded_steps();
    gully_of(&mut lower_off, LOWER).enabled = false;
    rerun(lower_off, 1, Some(Stage::StreamPower(key(UPPER))));
}

#[test]
fn a_change_to_the_terrain_seed_reruns_everything() {
    let mut changed = eroded_steps();
    changed.seed = TerrainSeed(0x1234);
    rerun(changed, 2, Some(Stage::StreamPower(key(LOWER))));
}

#[test]
fn a_disabled_gully_filters_settings_reach_nothing() {
    let mut settings = eroded_steps();
    gully_of(&mut settings, UPPER).enabled = false;
    let previous = run(settings.clone(), None);
    let mut changed = settings;
    gully_of(&mut changed, UPPER).gain = 0.3;
    for entry in &mut changed.stack {
        if let StackEntryKind::ErosionStep(step) = &mut entry.kind
            && entry.key == key(UPPER)
        {
            step.seed += 3;
        }
    }
    let terrain = run(changed, Some(&previous));
    assert_eq!(terrain.work().passes, 0);
    assert_eq!(terrain.work().regions, 0);
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_gully_filters_strength_that_follows_a_field_reruns_when_the_field_changes() {
    let mut settings = eroded_steps();
    gully_of(&mut settings, UPPER).strength =
        over(key(STRENGTH), &[(-1.0, 4.0), (1.0, 14.0)]);
    let previous = run(settings.clone(), None);
    let mut changed = settings;
    changed.noise_fields[1].feature_size = 81.0;
    let terrain = run(changed, Some(&previous));
    assert_eq!(terrain.work().passes, 0);
    assert!(terrain.work().regions > 0);
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_change_to_the_gully_filter_changes_the_hint_bounds_as_a_whole_run_does() {
    let mut changed = eroded_steps();
    gully_of(&mut changed, UPPER).strength = 30.0.into();
    let (previous, terrain) = rerun(changed, 0, Some(Stage::Columns));
    assert_ne!(terrain.hint_bounds_inputs(), previous.hint_bounds_inputs());
    assert!(terrain.work().hint_bounds);
}

#[test]
fn stream_power_that_changes_part_of_the_world_reaches_the_columns_the_gullies_pivots_read()
 {
    // Stream power below a gully filter changes only the nodes near an
    // island; a region's hash reads the nodes the gully filter's pivots,
    // up to 1.5 of its coarsest cells away, read.
    let island = |uplift: f64| {
        let mut settings = eroded_steps();
        settings.rectangle = stacks::rectangle([-200, -100], [312, 156]);
        settings.stack[0] = stacks::layer(
            11,
            Blend::Add,
            over(key(HILLS), &[(-1.0, 0.0), (0.55, 0.0), (1.0, 40.0)]),
            1.0.into(),
            0.0.into(),
        );
        settings.noise_fields[0].feature_size = 60.0;
        power_of(&mut settings, LOWER).uplift = uplift;
        settings
    };
    let previous = run(island(0.0), None);
    let terrain = run(island(0.5), Some(&previous));
    assert_eq!(terrain.work().passes, 2);
    same_parts_as_a_whole_run(&terrain);
}

// Its time.

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "a report, run by hand in release"]
fn report_the_gully_filters_time_a_column_at_5_octaves() {
    let mut with = stacks::bar_weight();
    with.rectangle = stacks::rectangle([-512, -512], [512, 512]);
    with.stack.push(gully_step(LOWER, 5005, filter()));
    let mut without = with.clone();
    gully_of(&mut without, LOWER).enabled = false;
    let time = |settings: &TerrainSettings| {
        let surface = Surface::new(settings);
        let started = std::time::Instant::now();
        let mut columns = 0u32;
        for first in [[-512, -512], [-480, -480], [0, 0], [256, -256], [-100, 300]] {
            let mut tile = surface.empty_tile(0, first);
            surface.work_out_tile(&mut tile);
            columns += 32 * 32;
        }
        started.elapsed().as_secs_f64() * 1e6 / f64::from(columns)
    };
    let (a, b) = (time(&without), time(&with));
    println!(
        "the gully filter at 5 octaves: {:.2} µs a column over the stack's {a:.2} µs, as tiles \
         ({:.2} µs added)",
        b,
        b - a
    );
    let surface = Surface::new(&with);
    let started = std::time::Instant::now();
    for x in 0..200 {
        for z in 0..5 {
            let _ = surface.column([x - 100, z * 50]);
        }
    }
    println!(
        "one column at a time: {:.2} µs a column",
        started.elapsed().as_secs_f64() * 1e6 / 1000.0
    );
}
