//! Cave carvers: the 3D basis, the carvers' noises and seeds, their shapes,
//! the grid and a chunk at a time against a voxel alone, their reach, and
//! the golden fixtures.

#![cfg(feature = "precompute")]

mod columns;
mod common;
mod golden;
mod noise;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::caves::basis::{DERIVATIVE, MAX, SCALE};
use bvw_terrain_core::caves::{
    Carver, CaveColumn, CaveInputs, Caves, G0, basis, basis_with_gradient, grid_cell,
    room_spread,
};
use bvw_terrain_core::column::{KeptColumn, fixed};
use bvw_terrain_core::settings::{CaveCarver, CaveShape, Style, TerrainSettings};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{BuiltInInput, Seed, hash};
use golden::{Entries, fixture};
use uuid::Uuid;

use stacks::{
    bar_weight_carvers, bar_weight_caves, cave_carver, deep_caverns, over_built_in,
};

const SEED: Seed = Seed(0x005e_ed0f_ba5e);

/// Returns a number in 0..1 drawn from `seed` and `index`.
fn unit(seed: u64, index: u64) -> f64 {
    (hash(seed, index) >> 11) as f64 / 9_007_199_254_740_992.0
}

#[test]
fn no_value_or_partial_derivative_of_the_basis_lies_outside_its_bounds() {
    let mut most = 0.0f64;
    let mut steepest = 0.0f64;
    for index in 0..400_000u64 {
        let p = [0u64, 1, 2].map(|axis| {
            let cell = (hash(7, index * 3 + axis) % 512) as f64 - 256.0;
            cell + unit(11, index * 3 + axis)
        });
        let value = basis(SEED, p);
        assert!((-1.0..=1.0).contains(&value), "{value} at {p:?}");
        let (unclamped, gradient) = basis_with_gradient(SEED, p);
        assert!(unclamped.abs() <= 1.0 + 1e-12, "{unclamped} at {p:?}");
        if unclamped.abs() > most {
            most = unclamped.abs();
        }
        for g in gradient {
            assert!(g.abs() <= DERIVATIVE, "{g} at {p:?}");
            if g.abs() > steepest {
                steepest = g.abs();
            }
        }
    }
    // The samples come near both bounds.
    assert!(most > 0.8, "{most}");
    assert!(steepest > 0.7 * DERIVATIVE, "{steepest}");
    assert_eq!(SCALE, 1.0 / MAX);
}

#[test]
fn the_basis_is_0_at_every_lattice_corner_and_continuous_across_cells() {
    for i in -3..3 {
        for j in -3..3 {
            for k in -3..3 {
                let corner = [i, j, k].map(f64::from);
                assert_eq!(basis(SEED, corner), 0.0);
                let near = corner.map(|c| c + 1e-9);
                assert!(basis(SEED, near).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn the_basis_gradient_matches_its_differences() {
    let h = 1e-6;
    for index in 0..200u64 {
        let p = [0u64, 1, 2].map(|axis| unit(3, index * 3 + axis) * 40.0 - 20.0);
        let (_, gradient) = basis_with_gradient(SEED, p);
        for axis in 0..3 {
            let mut up = p;
            let mut down = p;
            up[axis] += h;
            down[axis] -= h;
            let difference = (basis(SEED, up) - basis(SEED, down)) / (2.0 * h);
            assert!(
                (difference - gradient[axis]).abs() < 1e-5,
                "{difference} against {} at {p:?}",
                gradient[axis]
            );
        }
    }
}

/// Returns g₀ measured over `count` uniform random points in 4,096 cells
/// along each axis under 64 seeds from `first_seed`: the mean horizontal
/// gradient length where |n| < 10⁻³, with how many points that was.
fn measure_g0(first_seed: u64, count: u64) -> (f64, u64) {
    let mut sum = 0.0;
    let mut near = 0;
    for index in 0..count {
        let seed = Seed(hash(first_seed + index % 64, 0x6730u64));
        let p =
            [0u64, 1, 2].map(|axis| unit(first_seed ^ 0x9e37, index * 3 + axis) * 4096.0);
        let (n, gradient) = basis_with_gradient(seed, p);
        if n.abs() < 1e-3 {
            sum += (gradient[0] * gradient[0] + gradient[2] * gradient[2]).sqrt();
            near += 1;
        }
    }
    (sum / near as f64, near)
}

/// Checks [`G0`] against an independent sample of 2·10⁸ points.
#[test]
#[ignore = "run in release mode when the basis changes"]
fn measure_g0_again() {
    let (first, near) = measure_g0(0, 200_000_000);
    let (again, near_again) = measure_g0(64, 200_000_000);
    println!("g0 over seeds 0..64: {first} from {near} points");
    println!("g0 over seeds 64..128: {again} from {near_again} points");
    assert!((again - G0).abs() <= 0.005 * G0, "{again} against {G0}");
}

/// Returns the kept inputs of the column `at`: its built-in values, and its
/// kept noise fields in voxels' units, the fill column's beyond the
/// rectangle.
fn kept(surface: &Surface, at: [i64; 2]) -> (KeptColumn, Vec<f64>) {
    let column = at.map(|c| c as i32);
    match surface
        .contains(at)
        .then(|| surface.column(column))
        .flatten()
    {
        Some(values) => (
            values.kept,
            values
                .kept_fields
                .iter()
                .map(|steps| fixed::value(*steps, fixed::FIELD))
                .collect(),
        ),
        None => (
            surface.fill_column(),
            vec![0.0; surface.kept_inputs().len()],
        ),
    }
}

/// Returns the cave column of `kept`.
fn cave_column<'a>(
    caves: &'a Caves,
    kept: &KeptColumn,
    fields: &'a [f64],
) -> CaveColumn<'a> {
    CaveColumn {
        surface: kept.surface(),
        slope: kept.slope(),
        fields,
        kept: caves.kept_inputs(),
    }
}

/// Returns the shared fixture with three carvers and the bar-weight
/// terrain with the deep caverns from the full reference terrain.
fn sets() -> [(&'static str, TerrainSettings); 2] {
    let mut bar_weight = bar_weight_caves();
    bar_weight.cave_carvers.push(deep_caverns());
    [
        ("the fixture", common::settings()),
        ("bar-weight", bar_weight),
    ]
}

#[test]
fn the_sets_are_ones_a_reader_takes() {
    let fixture = common::settings();
    assert_eq!(fixture.cave_carvers.len(), 3);
    for (_, settings) in sets() {
        assert_eq!(settings.check(Some(&common::materials())), []);
    }
}

/// Returns the minimum corner of a chunk at `level` whose chunk column's
/// first column is `first`, `down` chunks below the one the surface at its
/// middle crosses.
fn chunk_at(surface: &Surface, level: u8, first: [i32; 2], down: i32) -> [i32; 3] {
    let span = 32 << level;
    let middle = first.map(|c| i64::from(c) + i64::from(16 << level));
    let (kept, _) = kept(surface, middle);
    let crossed = (kept.surface().floor() as i32).div_euclid(span) * span;
    [first[0], crossed - down * span, first[1]]
}

/// Checks every sample of the chunk at `level` whose minimum corner is
/// `min` against the voxel alone, and returns how many are carved and how
/// many its cells' corners decided.
fn chunk_against_alone(
    settings: &TerrainSettings,
    level: u8,
    min: [i32; 3],
) -> (u32, u32) {
    let surface = Surface::new(settings);
    let caves = Caves::new(settings);
    let mut tile = surface.empty_tile(level, [min[0], min[2]]);
    surface.work_out_tile(&mut tile);
    let inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
    let chunk = caves.chunk(&inputs, level, min);
    for sz in 0..32usize {
        for sx in 0..32usize {
            let at = tile.cell_column([sx as u32 + 1, sz as u32 + 1]);
            let (kept, fields) = kept(&surface, at);
            let column = cave_column(&caves, &kept, &fields);
            for sy in 0..32usize {
                let y = min[1] + ((sy as i32) << level);
                let position = [at[0] as i32, y, at[1] as i32];
                assert_eq!(
                    chunk.carved([sx, sy, sz]),
                    caves.carves(&column, position),
                    "the sample {position:?} of the chunk at level {level} from {min:?}"
                );
            }
        }
    }
    (chunk.count(), chunk.decided())
}

#[test]
fn every_voxel_of_a_chunk_is_what_it_is_alone_at_levels_0_to_3() {
    for (set, settings) in sets() {
        let surface = Surface::new(&settings);
        let mut carved = 0;
        let mut decided = 0;
        for level in 0..=3u8 {
            for (first, down) in [([0, 0], 0), ([-32 << level, 64], 1), ([256, -512], 2)]
            {
                let min = chunk_at(&surface, level, first, down);
                let (c, d) = chunk_against_alone(&settings, level, min);
                carved += c;
                decided += d;
            }
        }
        assert!(carved > 0, "{set} carves nothing");
        assert!(decided > 0, "{set} decides no cell by its corners");
    }
}

/// Returns plain settings, flat at 64 over a rectangle around the origin,
/// carved by `carvers`.
fn flat_with(carvers: Vec<CaveCarver>) -> TerrainSettings {
    let mut settings = stacks::plain(64.0, Vec::new(), [-512, -512], [512, 512]);
    settings.cave_carvers = carvers;
    settings
}

/// Every voxel of many cells the corners decide, their thresholds near the
/// noise's values, has the bits it has alone: rooms at openness 0.5, whose
/// threshold is the noise's middle, and fissures and tunnels at widths
/// near their noises' spread, at levels 0 and 1.
#[test]
fn every_voxel_of_cells_decided_near_their_thresholds_is_what_it_is_alone() {
    let rooms = cave_carver(
        501,
        CaveShape::Rooms {
            style: Style::Billow,
            openness: over_built_in(BuiltInInput::Height, &[(-64.0, 0.5), (64.0, 0.45)]),
        },
        24.0,
        1.0,
        2,
    );
    let fissures = cave_carver(
        502,
        CaveShape::Fissures {
            width: over_built_in(BuiltInInput::Depth, &[(0.0, 4.0), (128.0, 12.0)]),
        },
        32.0,
        0.5,
        1,
    );
    let tunnels =
        cave_carver(503, CaveShape::Tunnels { width: 6.0.into() }, 16.0, 1.0, 1);
    let mut decided = 0;
    for carvers in [vec![rooms], vec![fissures], vec![tunnels]] {
        let settings = flat_with(carvers);
        for level in 0..=1u8 {
            for min in [[0, 0, 0], [-32, -32, 32], [64, 32, -96]] {
                decided += chunk_against_alone(&settings, level, min).1;
            }
        }
    }
    assert!(decided > 10_000, "{decided} samples decided");
}

/// Returns, for each carver of `settings` by key, the voxels of a grid
/// through the band below its surface that it carves alone.
fn carved_by_each(settings: &TerrainSettings) -> Vec<(Uuid, Vec<[i32; 3]>)> {
    let surface = Surface::new(settings);
    let caves = Caves::new(settings);
    let mut carved = Vec::new();
    for carver in caves.carvers() {
        let mut voxels = Vec::new();
        for x in (-600..600).step_by(23) {
            for z in (-600..600).step_by(29) {
                let (kept, fields) = kept(&surface, [x, z]);
                let column = cave_column(&caves, &kept, &fields);
                let top = kept.surface().floor() as i32;
                for y in (top - 160..top).step_by(3) {
                    let position = [x as i32, y, z as i32];
                    if carver.carves(&column, position) {
                        voxels.push(position);
                    }
                }
            }
        }
        carved.push((carver.key(), voxels));
    }
    carved
}

#[test]
fn renaming_reordering_or_inserting_carvers_changes_no_voxel() {
    let settings = bar_weight_caves();
    let before = carved_by_each(&settings);
    assert!(before.iter().all(|(_, voxels)| !voxels.is_empty()));
    let mut changed = settings.clone();
    changed.cave_carvers.reverse();
    changed.cave_carvers[1].name = "renamed".into();
    changed.cave_carvers.insert(1, deep_caverns());
    let after = carved_by_each(&changed);
    for (key, voxels) in &before {
        let (_, again) = after.iter().find(|(k, _)| k == key).unwrap();
        assert_eq!(voxels, again, "{key}");
    }
}

#[test]
fn changing_a_carvers_seed_changes_only_its_caves() {
    let settings = bar_weight_caves();
    let before = carved_by_each(&settings);
    let mut changed = settings.clone();
    changed.cave_carvers[0].seed += 1;
    let after = carved_by_each(&changed);
    assert_ne!(before[0], after[0]);
    assert_eq!(before[1..], after[1..]);
}

#[test]
fn a_disabled_carver_carves_nothing_and_the_rest_carve_as_before() {
    let settings = bar_weight_caves();
    let mut changed = settings.clone();
    changed.cave_carvers[1].enabled = false;
    let caves = Caves::new(&changed);
    assert_eq!(caves.carvers().len(), 2);
    let before = carved_by_each(&settings);
    let after = carved_by_each(&changed);
    assert_eq!([before[0].clone(), before[2].clone()], after[..]);
}

#[test]
fn the_reach_is_where_openness_or_width_can_be_above_0() {
    let terrain = bar_weight_caves().seed;
    let carvers = bar_weight_carvers();
    let reach = |carver: &CaveCarver| Carver::new(carver, terrain).reach().unwrap();
    let [caverns, tunnels, fissures] = [0, 1, 2].map(|i| reach(&carvers[i]));
    assert_eq!([caverns.depth.least, caverns.depth.most], [0.0, 128.0]);
    assert_eq!(caverns.height.least, f64::NEG_INFINITY);
    assert_eq!(caverns.height.most, f64::INFINITY);
    // The tunnels' width follows continents beneath depth, and is above 0
    // somewhere at every depth above 128.
    assert_eq!(
        [tunnels.depth.least, tunnels.depth.most],
        [f64::NEG_INFINITY, 128.0]
    );
    assert_eq!([fissures.depth.least, fissures.depth.most], [24.0, 128.0]);
    let deep = reach(&deep_caverns());
    assert_eq!([deep.depth.least, deep.depth.most], [96.0, 320.0]);

    let mut nothing = cave_carver(
        600,
        CaveShape::Fissures {
            width: over_built_in(BuiltInInput::Depth, &[(0.0, 0.0), (10.0, 0.0)]),
        },
        32.0,
        1.0,
        1,
    );
    assert_eq!(Carver::new(&nothing, terrain).reach(), None);
    nothing.shape = CaveShape::Fissures { width: 0.0.into() };
    assert_eq!(Carver::new(&nothing, terrain).reach(), None);
    let numeric = Carver::new(
        &cave_carver(601, CaveShape::Fissures { width: 1.0.into() }, 32.0, 1.0, 1),
        terrain,
    )
    .reach()
    .unwrap();
    assert_eq!(numeric.depth.most, f64::INFINITY);
    assert_eq!(numeric.height.least, f64::NEG_INFINITY);
}

#[test]
fn the_hint_rule_reads_the_deepest_reach_and_every_carvers_heights() {
    let mut settings = bar_weight_caves();
    settings.cave_carvers.push(deep_caverns());
    let reach = Caves::new(&settings).reach();
    assert_eq!(reach.deepest, 320.0);
    assert_eq!(reach.heights.len(), 4);
    // A chunk wholly more than 320 below the lowest surface is spared.
    assert!(reach.spares(Some(0), -400, -368));
    assert!(!reach.spares(Some(0), -340, -308));
    let none = Caves::new(&stacks::bar_weight_materials()).reach();
    assert!(none.spares(Some(100), 0, 32));
    assert!(none.spares(None, 0, 32));
}

#[test]
fn a_tunnels_threshold_is_its_width_times_g_over_2() {
    let terrain = bar_weight_caves().seed;
    let carvers = bar_weight_carvers();
    let tunnels = Carver::new(&carvers[1], terrain);
    // One octave of wavelength 48: g = g₀/48.
    assert_eq!(tunnels.g(), G0 * (1.0 / 48.0) / 1.0);
    assert_eq!(tunnels.threshold(3.0), 3.0 * tunnels.g() / 2.0);
    let caverns = Carver::new(&carvers[0], terrain);
    assert_eq!(caverns.threshold(0.35), 1.0 - 2.0 * 0.35);
    // Two octaves of wavelengths 96 and 48, amplitudes 1 and 0.5.
    let (a, b): (f64, f64) = (1.0 / 96.0, 0.5 / 48.0);
    let expected = G0 * (a * a + b * b).sqrt() / 1.5;
    assert!((caverns.g() - expected).abs() < 1e-15);
}

/// Tunnels and fissures about as wide as their width, horizontally, in
/// horizontal slices, from their air's area A and its outline's length L,
/// which by Cauchy and Crofton is πE/4 from the E edges between air and
/// rock along x and z. A fissure's slice is a band, whose mean width is
/// 2A/L: within 10 % of the width, which checks g₀. A tunnel's is mostly
/// where two bands cross, about a square, whose side is 4A/L: within a
/// factor of 1.5 of the width. At widths 2, 4 and 8.
#[test]
fn tunnels_and_fissures_are_about_as_wide_as_their_width() {
    for width in [2.0, 4.0, 8.0] {
        for tunnels in [true, false] {
            let shape = match tunnels {
                true => CaveShape::Tunnels {
                    width: width.into(),
                },
                false => CaveShape::Fissures {
                    width: width.into(),
                },
            };
            let settings = flat_with(vec![cave_carver(700, shape, 64.0, 1.0, 1)]);
            let surface = Surface::new(&settings);
            let caves = Caves::new(&settings);
            let (kept, fields) = kept(&surface, [0, 0]);
            let column = cave_column(&caves, &kept, &fields);
            let (mut area, mut edges) = (0u32, 0u32);
            for y in [-40, -10, 20] {
                let air: Vec<Vec<bool>> = (0..600)
                    .map(|z| (0..600).map(|x| caves.carves(&column, [x, y, z])).collect())
                    .collect();
                for z in 0..600 {
                    for x in 0..600 {
                        area += u32::from(air[z][x]);
                        if x > 0 && air[z][x] != air[z][x - 1] {
                            edges += 1;
                        }
                        if z > 0 && air[z][x] != air[z - 1][x] {
                            edges += 1;
                        }
                    }
                }
            }
            let (across, within) = match tunnels {
                true => (4.0, 1.5),
                false => (2.0, 1.1),
            };
            let mean = across * 4.0 * f64::from(area)
                / (std::f64::consts::PI * f64::from(edges));
            assert!(
                mean > width / within && mean < width * within,
                "width {width}, tunnels {tunnels}: mean width {mean}"
            );
        }
    }
}

#[test]
fn the_warp_fold_is_0_without_a_warp_and_grows_with_its_strength() {
    let terrain = bar_weight_caves().seed;
    let carvers = bar_weight_carvers();
    assert_eq!(Carver::new(&carvers[1], terrain).warp_fold(), 0.0);
    let caverns = Carver::new(&carvers[0], terrain);
    // Strength 8, one warp octave of size 32 and vertical stretch 0.67:
    // steepest along y, at 1/(32·0.67) per voxel.
    let expected = 8.0 * DERIVATIVE / (32.0 * 0.67);
    assert!(
        (caverns.warp_fold() - expected).abs() < 1e-12,
        "{}",
        caverns.warp_fold()
    );
    let mut stronger = carvers[0].clone();
    stronger.warp_strength = 16.0;
    assert!((Carver::new(&stronger, terrain).warp_fold() - 2.0 * expected).abs() < 1e-12);
}

#[test]
fn the_room_spread_lies_within_minus_1_to_1_with_its_marks() {
    let settings = bar_weight_caves();
    let caves = Caves::new(&settings);
    let spread = room_spread(&caves.carvers()[0], [-2048, -2048], [2048, 2048]);
    assert_eq!(spread.count, 128 * 128 * 8);
    assert_eq!(spread.bins.iter().sum::<u32>(), spread.count);
    assert!(-1.0 < spread.marks[0] && spread.marks[0] < spread.marks[1]);
    assert!(spread.marks[1] < 1.0);
}

#[test]
fn a_voxel_on_a_grid_corner_reads_that_corner_alone() {
    let settings = bar_weight_caves();
    let caves = Caves::new(&settings);
    for carver in caves.carvers() {
        for position in [[0, 0, 0], [4, -8, 12], [-4, 16, -400]] {
            let [(i, _), (j, _), (k, _)] = grid_cell(position);
            assert_eq!(carver.interpolated(position), carver.corner([i, j, k]));
        }
    }
}

/// The voxels' heights the fixtures read in a column of surface `h`: just
/// below it, 20 and 100 below, a grid corner and a chunk border either
/// side of 0, and near the `i32` limit.
fn heights(h: f64) -> Vec<(&'static str, i32)> {
    let top = h.floor() as i32;
    vec![
        ("just below the surface", top.saturating_sub(1)),
        ("20 below", top.saturating_sub(20)),
        ("100 below", top.saturating_sub(100)),
        ("0", 0),
        ("-1", -1),
        ("-8", -8),
        ("32", 32),
        ("-33", -33),
        ("the least", i32::MIN),
    ]
}

/// Adds the entries of each carver of `caves` at the voxel `position` of
/// the column `column`, named `name`: its noises at the 8 corners of the
/// voxel's cell, its noises interpolated, its openness or width, and
/// whether it carves the voxel.
fn add_voxel(
    entries: &mut Entries,
    caves: &Caves,
    column: &CaveColumn<'_>,
    name: &str,
    position: [i32; 3],
) {
    let [(i, _), (j, _), (k, _)] = grid_cell(position);
    for (index, carver) in caves.carvers().iter().enumerate() {
        let noises = carver.noise_count();
        let mut corners = Vec::new();
        for dk in 0..2 {
            for dj in 0..2 {
                for di in 0..2 {
                    let corner = carver.corner([i + di, j + dj, k + dk]);
                    corners.extend(&corner[..noises]);
                }
            }
        }
        let interpolated = carver.interpolated(position);
        let height = f64::from(position[1]) + 0.5;
        let depth = column.surface - height;
        let amount = carver.amount(column, depth, height);
        let mut values = corners;
        values.extend(&interpolated[..noises]);
        values.push(amount);
        entries.numbers(format!("{name}: carver {index} at {position:?}"), values);
        entries.integers(
            format!("{name}: carver {index} carves {position:?}"),
            [u64::from(carver.carves(column, position))],
        );
    }
}

/// Adds the entries of `settings`'s carvers at the column `at`, named
/// `name`, at each of [`heights`].
fn add_column(
    entries: &mut Entries,
    surface: &Surface,
    caves: &Caves,
    name: &str,
    at: [i32; 2],
    few: bool,
) {
    let (kept, fields) = kept(surface, at.map(i64::from));
    let column = cave_column(caves, &kept, &fields);
    let heights = heights(kept.surface());
    let heights = match few {
        true => &heights[..3],
        false => &heights[..],
    };
    for (label, y) in heights {
        add_voxel(
            entries,
            caves,
            &column,
            &format!("{name} {label}"),
            [at[0], *y, at[1]],
        );
    }
}

/// Adds the entry of the whole chunk at `level` whose chunk column's first
/// column is `first`, one below the chunk the surface crosses at its
/// middle: each sample column's carved samples as a bit each, x fastest.
fn add_chunk(
    entries: &mut Entries,
    settings: &TerrainSettings,
    set: &str,
    level: u8,
    first: [i32; 2],
) {
    let surface = Surface::new(settings);
    let caves = Caves::new(settings);
    let min = chunk_at(&surface, level, first, 1);
    let mut tile = surface.empty_tile(level, first);
    surface.work_out_tile(&mut tile);
    let chunk = caves.chunk(&CaveInputs::of_tile(&tile, caves.kept_inputs()), level, min);
    let mut values = Vec::new();
    for sz in 0..32 {
        for sx in 0..32 {
            let bits = (0..32).filter(|sy| chunk.carved([sx, *sy, sz]));
            values.push(bits.fold(0u64, |bits, sy| bits | 1 << sy));
        }
    }
    entries.integers(
        format!("{set}: the chunk at level {level} from {min:?}"),
        values,
    );
}

/// The 3D basis's positions the fixture reads, past a lattice corner.
const OFFSETS: [(&str, [f64; 3]); 4] = [
    ("corner", [0.0, 0.0, 0.0]),
    ("middle", [0.5, 0.5, 0.5]),
    ("off", [0.3125, 0.8125, 0.0625]),
    ("near the most", [0.5, 0.3552567, 0.4814922]),
];

/// Adds the 3D basis's entries at the lattice corners `corners`.
fn add_basis(entries: &mut Entries, corners: &[f64]) {
    for (name, seed) in [("seed 0", Seed(0)), ("seed", SEED)] {
        for &i in corners {
            for &j in corners {
                for (label, offset) in OFFSETS {
                    let p = [i + offset[0], j + offset[1], -i + offset[2]];
                    entries.numbers(
                        format!("the basis with {name} {label} at {p:?}"),
                        [basis(seed, p)],
                    );
                }
            }
        }
    }
}

#[test]
fn the_caves_are_golden() {
    let mut entries = Entries::default();
    add_basis(
        &mut entries,
        &[f64::from(i32::MIN), -1.0, 0.0, 1.0, f64::from(i32::MAX)],
    );
    for (set, settings) in sets() {
        let surface = Surface::new(&settings);
        let caves = Caves::new(&settings);
        for (index, carver) in caves.carvers().iter().enumerate() {
            entries.numbers(format!("{set}: carver {index}'s g"), [carver.g()]);
        }
        for (label, at) in columns::golden_columns(&settings) {
            let name = format!("{set} at {label}");
            add_column(&mut entries, &surface, &caves, &name, at, false);
        }
        add_chunk(&mut entries, &settings, set, 0, [0, 0]);
        add_chunk(&mut entries, &settings, set, 3, [-512, 768]);
    }
    fixture!("caves").check(&entries);
}

/// The Miri subset's: the basis at a few positions, and both sets' carvers
/// at three heights of five of their golden columns, never a chunk.
#[test]
fn miri_the_caves_are_golden_at_a_few_positions() {
    let mut entries = Entries::default();
    add_basis(&mut entries, &[-1.0, 0.0]);
    for (set, settings) in sets() {
        let surface = Surface::new(&settings);
        let caves = Caves::new(&settings);
        for (label, at) in golden::a_few(columns::golden_columns(&settings)) {
            let name = format!("{set} at {label}");
            add_column(&mut entries, &surface, &caves, &name, at, true);
        }
    }
    fixture!("caves").check_some(&entries);
}
