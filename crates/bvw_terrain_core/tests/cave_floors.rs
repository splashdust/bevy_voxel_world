//! Cave floors and ceilings: depth below a cave and height above a cave,
//! how far a scan looks, a chunk at a time against each voxel alone, and
//! the golden fixtures.

#![cfg(feature = "precompute")]

mod columns;
mod common;
mod golden;
mod near;
mod noise;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::caves::{CaveInputs, Caves};
use bvw_terrain_core::column::{KeptColumn, fixed};
use bvw_terrain_core::materials::{Materials, NearCaves, topmost};
use bvw_terrain_core::settings::{CaveShape, Style, TerrainSettings};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{BuiltInInput, Setting};
use golden::{Entries, fixture};

use noise::over;
use stacks::{
    GRANITE, GRASS, GRAVEL, MOSS, SAND, STONE, bar_weight_cave_rules, cave_carver,
    deep_caverns, in_soil, material_rule, plain, range_over, soil_layer,
};

/// Returns flat settings at 100, over a base of stone with a topsoil of
/// grass 2 thick, carved by rooms at openness 0.35 at every depth and
/// height, with `rules`, bottom first.
fn flat(rules: Vec<bvw_terrain_core::settings::MaterialRule>) -> TerrainSettings {
    let mut settings = plain(100.0, Vec::new(), [-100, -100], [100, 100]);
    settings.base_material = STONE;
    settings.soil_layers = vec![soil_layer(1, GRASS, 2.0.into())];
    settings.material_rules = rules;
    settings.cave_carvers = vec![cave_carver(
        9,
        CaveShape::Rooms {
            style: Style::Fbm,
            openness: 0.35.into(),
        },
        64.0,
        1.0,
        1,
    )];
    settings
}

/// Returns the materials of a flat column of surface 100.
fn flat_column(materials: &Materials) -> bvw_terrain_core::materials::ColumnMaterials {
    let kept = KeptColumn::dry(
        fixed::steps(100.0, fixed::HEIGHT),
        fixed::steps(0.0, fixed::SLOPE),
    );
    materials.column(&kept, &[])
}

/// In a column whose cave air, as the caller says, is the voxels 50 to 52
/// and everything from 100 up, the surface at 100: depth below a cave
/// counts up to the lowest cave air above, from 0.5 on a cave floor, and
/// height above a cave down to the highest below, from 0.5 under a cave
/// ceiling; each infinite with none within what the rules need, and air at
/// or above the surface isn't cave air.
#[test]
fn each_input_measures_to_the_nearest_cave_air_in_its_column() {
    let n = |v: f64| Some(Setting::from(v));
    let settings = flat(vec![
        material_rule(
            1,
            MOSS,
            vec![range_over(BuiltInInput::HeightAboveCave, n(1.0), n(3.0))],
        ),
        material_rule(
            2,
            GRAVEL,
            vec![range_over(BuiltInInput::DepthBelowCave, None, n(1.0))],
        ),
        material_rule(
            3,
            SAND,
            vec![range_over(BuiltInInput::DepthBelowCave, n(2.0), n(3.0))],
        ),
    ]);
    let materials = Materials::new(&settings);
    let column = flat_column(&materials);
    let view = column.view();
    // A range to 3 needs the 3 voxels within 2.5, either way.
    assert_eq!(materials.scan_limits(view), [3, 3]);
    let carved = |y: i32| (50..=52).contains(&y) || y >= 100;
    let near = |y: i32| materials.near_caves(view, y, &mut |at| carved(at));
    let inf = f64::INFINITY;
    let expected = [
        (46, inf, inf),
        (47, 2.5, inf),
        (48, 1.5, inf),
        (49, 0.5, inf),
        // In the cave: the cave air above and below.
        (50, 0.5, inf),
        (51, 0.5, 0.5),
        (52, inf, 0.5),
        (53, inf, 0.5),
        (54, inf, 1.5),
        (55, inf, 2.5),
        (56, inf, inf),
        // Under the surface: the air above it isn't cave air.
        (99, inf, inf),
    ];
    for (y, depth_below, height_above) in expected {
        assert_eq!(
            near(y),
            NearCaves {
                depth_below,
                height_above
            },
            "y {y}"
        );
    }
    let material =
        |y: i32| materials.choices()[materials.choice(view, [0, y, 0], near(y)) as usize];
    assert_eq!(material(49), GRAVEL);
    assert_eq!(material(48), STONE);
    assert_eq!(material(47), SAND);
    assert_eq!(material(46), STONE);
    assert_eq!(material(53), STONE);
    assert_eq!(material(54), MOSS);
    assert_eq!(material(55), MOSS);
    assert_eq!(material(56), STONE);

    // An open upper end holds where the input is infinite, and a scan
    // looks only as far as the lower end: from 2, past 1.5.
    let settings = flat(vec![material_rule(
        1,
        SAND,
        vec![range_over(BuiltInInput::DepthBelowCave, n(2.0), None)],
    )]);
    let materials = Materials::new(&settings);
    let column = flat_column(&materials);
    let view = column.view();
    assert_eq!(materials.scan_limits(view), [2, 0]);
    let sand = |y: i32| {
        let near = materials.near_caves(view, y, &mut |at| carved(at));
        materials.choices()[materials.choice(view, [0, y, 0], near) as usize] == SAND
    };
    assert!(!sand(49) && !sand(48));
    assert!(sand(47) && sand(46) && sand(20));
    // Both ends open: no scan, and it always holds.
    let settings = flat(vec![material_rule(
        1,
        SAND,
        vec![range_over(BuiltInInput::HeightAboveCave, None, None)],
    )]);
    let materials = Materials::new(&settings);
    let column = flat_column(&materials);
    assert_eq!(materials.scan_limits(column.view()), [0, 0]);
    // A range's ends follow a column's input: to over the surface height.
    let settings = flat(vec![material_rule(
        1,
        SAND,
        vec![range_over(
            BuiltInInput::HeightAboveCave,
            None,
            Some(stacks::over_built_in(
                BuiltInInput::SurfaceHeight,
                &[(0.0, 1.0), (200.0, 5.0)],
            )),
        )],
    )]);
    let materials = Materials::new(&settings);
    let column = flat_column(&materials);
    assert_eq!(materials.scan_limits(column.view()), [0, 3]);
}

/// The reach the bar-weight reference terrain's carvers have: the deepest
/// any reaches below the surface, caverns and tunnels, 128 voxels; and the
/// least depth any carves at, 0. Their heights aren't bounded.
const DEEPEST: f64 = 128.0;

/// On the bar-weight reference terrain with its gravel on cave floors, a
/// range below 1, and the full reference terrain's stone over caves, a
/// range below 3: a scan from a voxel tests at most the one voxel above it
/// and the 3 below it, none at or above the surface going up, none deeper
/// than the carvers reach going down, and none at all from a voxel deeper
/// than that.
#[test]
fn a_scan_tests_no_voxel_past_its_rules_or_the_carvers_reach() {
    let settings = bar_weight_cave_rules();
    let surface = Surface::new(&settings);
    let materials = Materials::new(&settings);
    let caves = Caves::new(&settings);
    let (mut up, mut down, mut found, mut voxels) = (0, 0, 0, 0);
    let mut untested_deep = 0;
    for at in [[0, 0], [-700, 300], [96, 900], [400, -350], [-37, -1500]] {
        let (kept, fields) = near::kept_inputs(&surface, at);
        let column = materials.column(&kept, &fields);
        let view = column.view();
        let h = view.surface();
        let top = (h - 0.5).ceil() as i32 - 1;
        for y in top - 200..=top {
            voxels += 1;
            let mut tested = Vec::new();
            let near = near::alone_counted(
                &materials,
                &caves,
                &surface,
                view,
                [at[0], y, at[1]],
                &mut |t| tested.push(t),
            );
            if near.depth_below.is_finite() || near.height_above.is_finite() {
                found += 1;
            }
            let depth = |t: i32| h - (f64::from(t) + 0.5);
            for t in &tested {
                // Within the rules' needs, below the surface, and within
                // the carvers' reach.
                assert!(depth(*t) > 0.0, "{at:?}, {y}: tested {t}");
                assert!(depth(*t) <= DEEPEST, "{at:?}, {y}: tested {t}");
                if *t > y {
                    up += 1;
                    assert!(*t - y <= 1, "{at:?}, {y}: tested {t}");
                } else {
                    down += 1;
                    assert!(*t < y && y - *t <= 3, "{at:?}, {y}: tested {t}");
                }
            }
            if depth(y) > DEEPEST + 1.0 {
                assert!(tested.is_empty(), "{at:?}, {y}: tested {tested:?}");
                untested_deep += 1;
            }
        }
    }
    assert!(up > 0 && down > 0 && found > 0, "{up} {down} {found}");
    assert!(untested_deep > 0 && up + down < 4 * voxels);
}

/// Returns the terrains for the chunk checks.
///
/// The shared fixture uses cave moss and mouth stone. The reference
/// terrain combines gravel floors with stone ceilings and deep caverns.
/// The third set varies the range ends with the continents field.
fn sets() -> [(&'static str, TerrainSettings); 3] {
    let mut full = bar_weight_cave_rules();
    full.cave_carvers.push(deep_caverns());
    let mut following = bar_weight_cave_rules();
    let n = |v: f64| Some(Setting::from(v));
    let continents = following.noise_fields[0].key;
    following.material_rules.extend([
        material_rule(
            441,
            MOSS,
            vec![
                in_soil(&[], true),
                range_over(
                    BuiltInInput::DepthBelowCave,
                    n(1.0),
                    Some(over(continents, &[(-1.0, 2.0), (1.0, 5.0)])),
                ),
            ],
        ),
        material_rule(
            442,
            GRANITE,
            vec![
                in_soil(&[], true),
                range_over(
                    BuiltInInput::HeightAboveCave,
                    Some(over(continents, &[(-1.0, 1.0), (1.0, 4.5)])),
                    None,
                ),
                range_over(BuiltInInput::Depth, n(40.0), n(60.0)),
            ],
        ),
    ]);
    [
        ("the fixture", common::settings()),
        ("bar-weight", full),
        ("following", following),
    ]
}

/// Returns the minimum corner of a chunk at `level` whose chunk column's
/// first column is `first`, `down` chunks below the one the surface at its
/// middle crosses.
fn chunk_at(surface: &Surface, level: u8, first: [i32; 2], down: i32) -> [i32; 3] {
    let span = 32 << level;
    let middle = first.map(|c| c + (16 << level));
    let (kept, _) = near::kept_inputs(surface, middle);
    let crossed = (kept.surface().floor() as i32).div_euclid(span) * span;
    [first[0], crossed - down * span, first[1]]
}

/// What a chunk's check counted.
#[derive(Default, Debug)]
struct Seen {
    /// Voxels whose depth below a cave is finite, and of those, how many
    /// have their cave air above the chunk.
    below: u32,
    below_past: u32,
    /// The same for height above a cave, below the chunk.
    above: u32,
    above_past: u32,
    /// The materials of the cave rules chosen.
    chosen: std::collections::BTreeSet<u32>,
}

/// Checks each solid cell of the chunk at `level` whose minimum corner is
/// `min`, worked out a chunk at a time as the generator works it out,
/// against its topmost voxel worked out alone: its depth below a cave, its
/// height above a cave and its material, bit for bit.
fn chunk_against_alone(
    settings: &TerrainSettings,
    level: u8,
    min: [i32; 3],
    seen: &mut Seen,
) {
    let surface = Surface::new(settings);
    let materials = Materials::new(settings);
    let caves = Caves::new(settings);
    let first = [min[0], min[2]];
    let mut tile = surface.empty_tile(level, first);
    surface.work_out_tile(&mut tile);
    let worked = materials.tile(&tile);
    let inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
    let chunk = caves.chunk(&inputs, level, min);
    let top = i64::from(min[1]) + (32i64 << level);
    for j in 1..33u32 {
        for i in 1..33u32 {
            // Beyond the rectangle, the tile holds the fill column.
            let view = worked.column([i, j]);
            let at = tile.cell_column([i, j]).map(|c| c as i32);
            let ys: Vec<i32> = (0..32)
                .filter_map(|k| topmost(view.surface(), level, min[1] + (k << level)))
                .collect();
            let sample = [i as usize - 1, j as usize - 1];
            let near = near::in_chunk(
                &materials, &caves, &inputs, &chunk, level, min, sample, view, &ys,
            );
            let mut choices = vec![0; ys.len()];
            materials.column_choices(view, at, &ys, Some(&near), &mut choices);
            for ((y, near), choice) in ys.iter().zip(&near).zip(&choices) {
                let position = [at[0], *y, at[1]];
                let alone = near::alone(&materials, &caves, &surface, view, position);
                let place =
                    format!("{position:?} at level {level} in the chunk from {min:?}");
                assert_eq!(*near, alone, "{place}");
                assert_eq!(*choice, materials.choice(view, position, alone), "{place}");
                if near.depth_below.is_finite() {
                    seen.below += 1;
                    if i64::from(*y) + near.depth_below as i64 + 1 >= top {
                        seen.below_past += 1;
                    }
                }
                if near.height_above.is_finite() {
                    seen.above += 1;
                    if i64::from(*y) - (near.height_above as i64) - 1 < i64::from(min[1])
                    {
                        seen.above_past += 1;
                    }
                }
                if near.depth_below.is_finite() || near.height_above.is_finite() {
                    seen.chosen.insert(materials.choices()[*choice as usize]);
                }
            }
        }
    }
}

/// Each solid cell's depth below a cave, height above a cave and material,
/// in chunks at levels 0 to 3 through caves and across the surface, worked
/// out a chunk at a time, are the bits its topmost voxel's are alone: with
/// caves across the chunks' tops and bottoms, ranges with open and closed
/// ends, and ends that follow a noise field.
#[test]
fn a_chunk_at_a_time_gives_each_voxel_its_inputs_and_material_alone() {
    for (set, settings) in sets() {
        let surface = Surface::new(&settings);
        let mut seen = Seen::default();
        for level in 0..=3u8 {
            for (first, down) in [
                ([0, 0], 1),
                ([-32 << level, 64], 2),
                ([256, -512], 1),
                ([0, 0], 0),
            ] {
                let min = chunk_at(&surface, level, first, down);
                chunk_against_alone(&settings, level, min, &mut seen);
            }
        }
        assert!(
            seen.below > 0
                && seen.above > 0
                && seen.below_past > 0
                && seen.above_past > 0,
            "{set}: {seen:?}"
        );
        if set != "the fixture" {
            assert!(
                seen.chosen.contains(&GRAVEL) && seen.chosen.contains(&STONE),
                "{set}: {seen:?}"
            );
        }
        if set == "following" {
            assert!(
                seen.chosen.contains(&MOSS) && seen.chosen.contains(&GRANITE),
                "{set}: {seen:?}"
            );
        }
    }
}

/// Returns the shared fixture and the reference terrain with gravel
/// floors and stone ceilings for comparison with the golden fixtures.
fn golden_sets() -> [(&'static str, TerrainSettings); 2] {
    [
        ("the fixture", common::settings()),
        ("bar-weight", bar_weight_cave_rules()),
    ]
}

/// The voxels' heights the fixtures read in a column of surface `h`: just
/// below it, 20 and 100 below, a grid corner and a chunk border either
/// side of 0, and near the `i32` limit.
fn heights(h: f64) -> Vec<(String, i32)> {
    let top = h.floor() as i32;
    [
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
    .into_iter()
    .map(|(label, y)| (label.to_string(), y))
    .collect()
}

/// Adds the entries of `settings` at the column `at`, named `name`: its
/// scan limits and its rules' range ends over the cave inputs, then at
/// each of [`heights`], and, unless `few`, at the top voxel of each cave
/// floor and the bottom voxel of each cave ceiling within 160 voxels below
/// its surface: whether the voxel is carved, its depth below a cave and
/// height above a cave, and its material, carved or not.
fn add_column(
    entries: &mut Entries,
    surface: &Surface,
    materials: &Materials,
    caves: &Caves,
    name: &str,
    at: [i32; 2],
    few: bool,
) {
    let (kept, fields) = near::kept_inputs(surface, at);
    let column = materials.column(&kept, &fields);
    let view = column.view();
    entries.integers(
        format!("{name}: scan limits"),
        materials.scan_limits(view).map(u64::from),
    );
    entries.numbers(
        format!("{name}: cave ends"),
        view.cave_ends(materials).iter().copied(),
    );
    let cave_column = bvw_terrain_core::caves::CaveColumn {
        surface: kept.surface(),
        slope: kept.slope(),
        fields: &fields,
        kept: caves.kept_inputs(),
    };
    let carved = |y: i32| caves.carves(&cave_column, [at[0], y, at[1]]);
    let mut heights = heights(view.surface());
    if few {
        heights.truncate(3);
    } else {
        let top = view.surface().floor() as i32;
        for y in (top.saturating_sub(160)..top).rev() {
            if carved(y) {
                continue;
            }
            if carved(y + 1) {
                heights.push((format!("a cave floor at {y}"), y));
            }
            if y > i32::MIN && carved(y - 1) {
                heights.push((format!("a cave ceiling at {y}"), y));
            }
        }
    }
    for (label, y) in heights {
        let position = [at[0], y, at[1]];
        let near = near::alone(materials, caves, surface, view, position);
        let choice = materials.choice(view, position, near);
        entries.numbers(
            format!("{name} {label}: depth below and height above a cave"),
            [near.depth_below, near.height_above],
        );
        entries.integers(
            format!("{name} {label}: carved and material"),
            [
                u64::from(carved(y)),
                u64::from(materials.choices()[choice as usize]),
            ],
        );
    }
}

/// Adds the entry of the whole chunk at `level` whose chunk column's first
/// column is `first`, one below the chunk the surface crosses at its
/// middle. Each of its columns, x fastest, then z, is written as its runs
/// from the bottom up: the count of runs, then each run's first sample, its
/// material ID, 2⁶² where the carvers carve the cell and 2⁶³ where the
/// cells aren't solid, and its depth below a cave's and height above a
/// cave's bits.
fn add_chunk(
    entries: &mut Entries,
    settings: &TerrainSettings,
    set: &str,
    level: u8,
    first: [i32; 2],
) {
    let surface = Surface::new(settings);
    let materials = Materials::new(settings);
    let caves = Caves::new(settings);
    let min = chunk_at(&surface, level, first, 1);
    let mut tile = surface.empty_tile(level, first);
    surface.work_out_tile(&mut tile);
    let worked = materials.tile(&tile);
    let inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
    let chunk = caves.chunk(&inputs, level, min);
    let mut values = Vec::new();
    for j in 1..33u32 {
        for i in 1..33u32 {
            let view = worked.column([i, j]);
            let at = tile.cell_column([i, j]).map(|c| c as i32);
            let ys: Vec<i32> = (0..32)
                .filter_map(|k| topmost(view.surface(), level, min[1] + (k << level)))
                .collect();
            let sample = [i as usize - 1, j as usize - 1];
            let near = near::in_chunk(
                &materials, &caves, &inputs, &chunk, level, min, sample, view, &ys,
            );
            let mut choices = vec![0; ys.len()];
            materials.column_choices(view, at, &ys, Some(&near), &mut choices);
            let mut cells: Vec<[u64; 3]> = choices
                .iter()
                .zip(&near)
                .map(|(choice, near)| {
                    [
                        u64::from(materials.choices()[*choice as usize]),
                        near.depth_below.to_bits(),
                        near.height_above.to_bits(),
                    ]
                })
                .collect();
            cells.resize(32, [1 << 63, 0, 0]);
            for (k, cell) in cells.iter_mut().enumerate() {
                if chunk.carved([sample[0], k, sample[1]]) {
                    cell[0] = 1 << 62;
                }
            }
            let mut runs = Vec::new();
            for (k, cell) in cells.iter().enumerate() {
                if k == 0 || cells[k - 1] != *cell {
                    runs.push(k as u64);
                    runs.extend(cell);
                }
            }
            values.push(runs.len() as u64 / 4);
            values.extend(runs);
        }
    }
    entries.integers(
        format!("{set}: the chunk at level {level} from {min:?}"),
        values,
    );
}

#[test]
fn the_cave_floors_and_ceilings_are_golden() {
    let mut entries = Entries::default();
    for (set, settings) in golden_sets() {
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        let caves = Caves::new(&settings);
        for (label, at) in columns::golden_columns(&settings) {
            let name = format!("{set} at {label}");
            add_column(&mut entries, &surface, &materials, &caves, &name, at, false);
        }
        add_chunk(&mut entries, &settings, set, 0, [0, 0]);
        add_chunk(&mut entries, &settings, set, 3, [-512, 768]);
    }
    fixture!("cave_floors").check(&entries);
}

/// The Miri subset's: both sets' cave inputs and materials at three heights
/// of five of their golden columns, never a chunk.
#[test]
fn miri_the_cave_floors_and_ceilings_are_golden_at_a_few_positions() {
    let mut entries = Entries::default();
    for (set, settings) in golden_sets() {
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        let caves = Caves::new(&settings);
        for (label, at) in golden::a_few(columns::golden_columns(&settings)) {
            let name = format!("{set} at {label}");
            add_column(&mut entries, &surface, &materials, &caves, &name, at, true);
        }
    }
    fixture!("cave_floors").check_some(&entries);
}
