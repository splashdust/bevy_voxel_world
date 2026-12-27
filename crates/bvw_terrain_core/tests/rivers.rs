//! The rivers and lakes pass: its sea, lakes, rivers and seal, what it
//! leaves, its stage in the terrain precompute with its rerun rule, its kept
//! result, and its golden fixtures.

#![cfg(feature = "precompute")]
#![allow(
    clippy::needless_range_loop,
    reason = "the checks compare several planes at the same column index"
)]

mod common;
mod golden;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_terrain_core::column::fixed;
use bvw_terrain_core::precompute::{
    Input, Options, PrecomputedTerrain, Stage, StageProgress, StoredColumns,
    StoredHintBounds, StoredKeptResult, StoredParts, precompute, reach,
};
use bvw_terrain_core::rivers::{
    self, Input as PassInput, LAKE, NO_WATER, RIVER, SEA, Solved,
};
use bvw_terrain_core::settings::{
    Blend, Fill, SoilLayer, StackEntryKind, Style, TerrainSettings, Water,
};
use bvw_terrain_core::surface::Surface;
use bvw_world_file::Compression;
use bvw_world_file::painted_maps::ValueCells;
use bvw_world_file::part_index::ColumnsKey;

use noise::{field, key, over};

/// The region edge of the tests: the least a world file allows.
const EDGE: u32 = 32;

/// The size of the hand-made worlds.
const W: usize = 44;
const H: usize = 32;

/// Returns the water settings of the tests: rivers start at a flow of 100
/// columns, at least 3 voxels wide.
fn water() -> Water {
    let mut water = common::settings().water;
    water.river_start = 100.0;
    water.river_depth = 60.0;
    water.min_width = 3.0;
    water.max_width = 12.0;
    water.freeboard = 0.5;
    water.lake_min_depth = 2.0;
    water.lake_min_area = 64.0;
    // Courses that bend within the small worlds: a wavelength of 6 voxels
    // at least, from a width of 3, and meanders only below a drop of 0.02
    // a voxel.
    water.smoothing = 2;
    water.meander = 1.5;
    water.meander_length = 2.0;
    water.min_meander_length = 6.0;
    water.meander_slope = 0.02;
    water
}

/// Returns settings for straight courses between column centres.
fn straight() -> Water {
    let mut water = water();
    water.smoothing = 0;
    water.meander = 0.0;
    water
}

/// Returns a hand-made world's heights whose valley along the row z = 16
/// falls only 0.004 a voxel to the west edge, flat enough to meander.
fn flat_world() -> Vec<f64> {
    let mut heights = Vec::new();
    for z in 0..H {
        for x in 0..W {
            heights.push(10.0 + 0.004 * x as f64 + 0.3 * (z as f64 - 16.0).abs());
        }
    }
    heights
}

/// Returns a hand-made world's heights, in voxels, sloping up to the east
/// from a valley along the row z = 16 that drains west into a bay of the
/// sea at x < 6, with an inland pit below the sea level, a lake basin and a
/// shallow pit that's no lake.
fn world() -> Vec<f64> {
    let mut heights = Vec::new();
    for z in 0..H {
        for x in 0..W {
            let mut height = 0.5 * (x as f64 - 6.0) + 0.35 * (z as f64 - 16.0).abs();
            // An inland pit below the sea level, 4 × 4.
            if (30..34).contains(&x) && (4..8).contains(&z) {
                height = -3.0;
            }
            // A lake basin, 12 × 8, 7 deep.
            if (20..32).contains(&x) && (22..30).contains(&z) {
                height -= 7.0;
            }
            // A shallow pit, 3 × 3, deeper than nothing, shallower than a lake.
            if (12..15).contains(&x) && (4..7).contains(&z) {
                height -= 1.5;
            }
            heights.push(height);
        }
    }
    heights
}

/// Returns `heights` in 1/256 voxel.
fn steps(heights: &[f64]) -> Vec<i32> {
    heights
        .iter()
        .map(|h| fixed::steps(*h, fixed::HEIGHT))
        .collect()
}

/// Runs the pass over `surface`, sized W × H, with the sea level 0, with
/// `water` and a floor beyond at `fill_sea`.
fn solve(surface: &[i32], water: &Water, fill_sea: Option<i32>) -> Solved {
    solve_sized([W, H], surface, 0.0, water, fill_sea)
}

fn solve_sized(
    size: [usize; 2],
    surface: &[i32],
    sea_level: f64,
    water: &Water,
    fill_sea: Option<i32>,
) -> Solved {
    solve_at(size, [0, 0], surface, sea_level, water, fill_sea)
}

fn solve_at(
    size: [usize; 2],
    origin: [i64; 2],
    surface: &[i32],
    sea_level: f64,
    water: &Water,
    fill_sea: Option<i32>,
) -> Solved {
    rivers::work_out(
        PassInput {
            size,
            origin,
            surface,
            sea_level,
            fill_sea,
            water,
            guides: &[],
        },
        &mut || true,
        &mut || {},
    )
    .expect("it isn't cancelled")
}

const NEIGHBOURS: [(i64, i64); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
];

fn near(i: usize, (dx, dz): (i64, i64)) -> Option<usize> {
    let (x, z) = ((i % W) as i64 + dx, (i / W) as i64 + dz);
    (0 <= x && x < W as i64 && 0 <= z && z < H as i64)
        .then(|| z as usize * W + x as usize)
}

/// The surface after the pass.
fn after(surface: &[i32], solved: &Solved) -> Vec<i32> {
    surface
        .iter()
        .zip(&solved.change)
        .map(|(a, b)| a + b)
        .collect()
}

fn wet(solved: &Solved, i: usize) -> bool {
    solved.water.distance[i] == 0
}

/// The sea by a flood fill of its own: the columns below the sea level
/// joined to the edge across faces.
fn joined_below_sea(surface: &[i32], sea: i32) -> Vec<bool> {
    let mut sea_columns = vec![false; W * H];
    let mut stack = Vec::new();
    for i in 0..W * H {
        let (x, z) = (i % W, i / W);
        if (x == 0 || z == 0 || x == W - 1 || z == H - 1) && surface[i] < sea {
            sea_columns[i] = true;
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        for step in &NEIGHBOURS[..4] {
            if let Some(j) = near(i, *step)
                && !sea_columns[j]
                && surface[j] < sea
            {
                sea_columns[j] = true;
                stack.push(j);
            }
        }
    }
    sea_columns
}

/// The spill heights by relaxation, with no queue: each column the lowest
/// height water reaching it must climb to leave through the sea or the edge.
fn spill_heights(surface: &[i32], sea_columns: &[bool]) -> Vec<i32> {
    let mut fill = vec![i32::MAX; W * H];
    for i in 0..W * H {
        let (x, z) = (i % W, i / W);
        if sea_columns[i] || x == 0 || z == 0 || x == W - 1 || z == H - 1 {
            fill[i] = surface[i];
        }
    }
    loop {
        let mut changed = false;
        for i in 0..W * H {
            let lowest = NEIGHBOURS
                .iter()
                .filter_map(|step| near(i, *step))
                .map(|j| fill[j])
                .min()
                .unwrap();
            let value = surface[i].max(lowest);
            if value < fill[i] {
                fill[i] = value;
                changed = true;
            }
        }
        if !changed {
            return fill;
        }
    }
}

// The sea.

#[test]
fn the_sea_is_the_columns_below_the_sea_level_joined_to_the_edge() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let expected = joined_below_sea(&surface, 0);
    assert!(expected.iter().any(|sea| *sea), "the world has a sea");
    for i in 0..W * H {
        let sea = wet(&solved, i) && solved.water.kind[i] == SEA;
        assert_eq!(sea, expected[i], "column {i}");
        if sea {
            assert_eq!(solved.water.level[i], 0);
        }
    }
}

#[test]
fn a_pit_below_the_sea_level_that_isnt_joined_is_a_depression_like_any_other() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    for z in 4..8 {
        for x in 30..34 {
            let i = z * W + x;
            // It holds 16 columns, so it's no lake, and no sea.
            assert!(!wet(&solved, i), "column {i}");
            assert_ne!(solved.water.kind[i], SEA);
        }
    }
    // Given room enough, the same pit is a lake.
    let mut roomy = water();
    roomy.lake_min_area = 10.0;
    let solved = solve(&surface, &roomy, None);
    for z in 4..8 {
        for x in 30..34 {
            let i = z * W + x;
            assert!(wet(&solved, i), "column {i}");
            assert_eq!(solved.water.kind[i], LAKE);
        }
    }
}

#[test]
fn beyond_the_rectangle_a_floor_below_the_sea_level_is_sea_the_distance_counts() {
    // A rectangle of land, every column 5 high, with the sea level at 0.
    let surface = vec![5 * 256; W * H];
    let mut no_rivers = water();
    no_rivers.river_start = 1e12;
    let dry = solve(&surface, &no_rivers, None);
    assert!(
        dry.water
            .distance
            .iter()
            .all(|d| *d == fixed::BEYOND_THE_CAP)
    );
    assert!(dry.water.shield.iter().all(|s| s[0] == NO_WATER));
    let floor = -40 * 256;
    let wet_beyond = solve(&surface, &no_rivers, Some(floor));
    // The edge column is a column from the sea, a face away: 3 thirds.
    assert_eq!(wet_beyond.water.distance[W / 2], 3);
    assert_eq!(wet_beyond.water.kind[W / 2], SEA);
    assert_eq!(wet_beyond.water.level[W / 2], 0);
    // 8 voxels in is the cap.
    assert_eq!(wet_beyond.water.distance[7 * W + W / 2], 24);
    assert_eq!(
        wet_beyond.water.distance[8 * W + W / 2],
        fixed::BEYOND_THE_CAP
    );
    // The shield reaches the edge columns' neighbours within 2 columns of
    // the sea beyond: from 2 voxels under the floor to 2 above the sea.
    let shield = wet_beyond.water.shield[W + W / 2];
    assert_eq!(shield, [floor - 2 * 256, 2 * 256]);
    assert_eq!(wet_beyond.water.shield[2 * W + W / 2][0], NO_WATER);
    // The sea beyond is no column of the rectangle: nothing in it is wet.
    assert!(wet_beyond.change.iter().all(|c| *c == 0));
}

// Lakes.

#[test]
fn a_lakes_level_is_its_spill_height_and_other_depressions_stay_dry_or_breached() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let sea_columns = joined_below_sea(&surface, 0);
    let fill = spill_heights(&surface, &sea_columns);
    let mut lakes = 0;
    for i in 0..W * H {
        if solved.water.kind[i] == LAKE && wet(&solved, i) {
            lakes += 1;
            assert_eq!(solved.water.level[i], fill[i], "column {i}");
            assert!(fill[i] > surface[i]);
        }
    }
    assert!(lakes >= 64, "the basin holds a lake: {lakes}");
    // The shallow pit is 1.5 deep and no lake, with no river through it.
    for z in 4..7 {
        for x in 12..15 {
            assert_ne!(solved.water.kind[z * W + x], LAKE);
        }
    }
}

#[test]
fn a_lake_needs_its_min_depth_and_its_min_area() {
    let surface = steps(&world());
    let basin = 25 * W + 25;
    assert_eq!(solve(&surface, &water(), None).water.kind[basin], LAKE);
    let mut deep = water();
    deep.lake_min_depth = 8.0;
    assert_ne!(solve(&surface, &deep, None).water.kind[basin], LAKE);
    let mut wide = water();
    wide.lake_min_area = 200.0;
    assert_ne!(solve(&surface, &wide, None).water.kind[basin], LAKE);
}

// Flow.

#[test]
fn every_column_drains_through_the_sea_or_the_edge_so_their_flows_add_up_to_every_column()
{
    let surface = steps(&world());
    let mut none = water();
    none.river_start = 1e12;
    let solved = solve(&surface, &none, None);
    let sea_columns = joined_below_sea(&surface, 0);
    let mut total = 0i64;
    for i in 0..W * H {
        let (x, z) = (i % W, i / W);
        if sea_columns[i] || x == 0 || z == 0 || x == W - 1 || z == H - 1 {
            total += i64::from(solved.water.flow[i]);
        }
    }
    assert_eq!(total, (W * H) as i64);
    assert!(solved.water.flow.iter().all(|flow| *flow >= 1));
}

// Rivers.

/// The river columns along the valley's row, by x.
fn along_the_valley(solved: &Solved) -> Vec<(usize, i32)> {
    (0..W)
        .filter_map(|x| {
            let i = 16 * W + x;
            (wet(solved, i) && solved.water.kind[i] == RIVER)
                .then_some((x, solved.water.level[i]))
        })
        .collect()
}

#[test]
fn a_river_runs_where_the_flow_is_at_least_the_river_start_outside_the_sea_and_lakes() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let sea_columns = joined_below_sea(&surface, 0);
    let river = along_the_valley(&solved);
    assert!(river.len() >= 10, "the valley holds a river: {river:?}");
    for i in 0..W * H {
        if solved.water.kind[i] == RIVER && wet(&solved, i) {
            assert!(!sea_columns[i]);
        }
    }
    // None where the flow is below the start.
    let mut high = water();
    high.river_start = 1e12;
    let solved = solve(&surface, &high, None);
    assert!(along_the_valley(&solved).is_empty());
}

#[test]
fn a_river_never_rises_downstream() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let river = along_the_valley(&solved);
    // The valley drains west: levels don't fall going upstream.
    for pair in river.windows(2) {
        assert!(pair[0].1 <= pair[1].1, "{pair:?}");
    }
    // The first column of the valley's river stands the freeboard under the
    // surface it ran over, or lower.
    for &(x, level) in &river {
        assert!(
            level < surface[16 * W + x],
            "the river's level is below its ground"
        );
    }
}

#[test]
fn a_bed_is_carved_never_built_up_and_a_river_column_holds_its_levels_flow() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let mut carved = 0;
    for i in 0..W * H {
        if solved.water.kind[i] == RIVER && wet(&solved, i) {
            assert!(
                solved.change[i] <= 0,
                "column {i} is a river column the seal didn't raise"
            );
            if solved.change[i] < 0 {
                carved += 1;
            }
        }
    }
    assert!(carved > 10);
    // The deeper in a bigger river, the wider the bed.
    let wide = |solved: &Solved| {
        (0..H)
            .filter(|z| wet(solved, z * W + 10) && solved.water.kind[z * W + 10] == RIVER)
            .count()
    };
    let mut broad = water();
    broad.river_width = 5_000.0;
    broad.max_width = 20.0;
    assert!(wide(&solve(&surface, &broad, None)) > wide(&solved));
}

#[test]
fn a_river_is_as_wide_as_its_flow_gives_within_the_min_and_max_width() {
    // Flow 400 columns, a 4/10,000th of the reference flow: width
    // 16 · 0.02 = 0.32 is held to the min width 3.
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let width = |x: usize| {
        (0..H)
            .filter(|z| {
                let i = z * W + x;
                wet(&solved, i) && solved.water.kind[i] == RIVER
            })
            .count()
    };
    assert!((3..=4).contains(&width(10)), "{}", width(10));
}

// The seal.

#[test]
fn the_seal_holds_a_wet_columns_water_meets_a_dry_face_neighbour_only_at_its_height() {
    for fill_sea in [None, Some(-40 * 256)] {
        for mut settings in [water(), {
            let mut wide = water();
            wide.river_start = 30.0;
            wide.river_width = 400.0;
            wide.max_width = 9.0;
            wide.river_depth = 400.0;
            wide
        }] {
            settings.freeboard = 0.5;
            let surface = steps(&world());
            let solved = solve(&surface, &settings, fill_sea);
            let ground = after(&surface, &solved);
            let sea = 0;
            for i in 0..W * H {
                if !wet(&solved, i) {
                    continue;
                }
                let level = solved.water.level[i];
                assert!(
                    level > ground[i],
                    "a wet column has water above its surface"
                );
                for step in &NEIGHBOURS[..4] {
                    if let Some(j) = near(i, *step)
                        && !wet(&solved, j)
                    {
                        assert!(ground[j] >= level, "column {j} beside {i}");
                    }
                }
                let (x, z) = (i % W, i / W);
                let _ = (x, z, sea);
            }
            // Beyond the rectangle, the sea meets the edge columns at the
            // sea level.
            if fill_sea.is_some() {
                for i in 0..W * H {
                    let (x, z) = (i % W, i / W);
                    let edge = x == 0 || z == 0 || x == W - 1 || z == H - 1;
                    if edge && !wet(&solved, i) {
                        assert!(ground[i] >= sea);
                    }
                }
            }
        }
    }
}

// What it leaves.

#[test]
fn the_distance_to_water_is_a_3_4_chamfer_capped_at_8_voxels_with_its_water() {
    for fill_sea in [None, Some(-40 * 256)] {
        let surface = steps(&world());
        let solved = solve(&surface, &water(), fill_sea);
        let wets: Vec<usize> = (0..W * H).filter(|i| wet(&solved, *i)).collect();
        let sea_level = 0;
        for i in 0..W * H {
            let (x, z) = ((i % W) as i64, (i / W) as i64);
            let mut best = i64::MAX;
            for &j in &wets {
                let (a, b) = ((x - (j % W) as i64).abs(), (z - (j / W) as i64).abs());
                best = best.min(3 * (a + b) - 2 * a.min(b));
            }
            let beyond = fill_sea
                .map(|_| {
                    3 * [x + 1, W as i64 - x, z + 1, H as i64 - z]
                        .into_iter()
                        .min()
                        .unwrap()
                })
                .unwrap_or(i64::MAX);
            let brute = best.min(beyond);
            let expected = match brute <= 24 {
                true => brute as i32,
                false => fixed::BEYOND_THE_CAP,
            };
            assert_eq!(solved.water.distance[i], expected, "column {i}");
            if expected == fixed::BEYOND_THE_CAP {
                assert_eq!(solved.water.level[i], NO_WATER);
                assert_eq!(solved.water.kind[i], 0);
                continue;
            }
            // Some source at that distance has the column's level and kind.
            let mut sources: Vec<(i32, u8)> = wets
                .iter()
                .filter(|&&j| {
                    let (a, b) = ((x - (j % W) as i64).abs(), (z - (j / W) as i64).abs());
                    3 * (a + b) - 2 * a.min(b) == i64::from(expected)
                })
                .map(|&j| (solved.water.level[j], solved.water.kind[j]))
                .collect();
            if beyond == i64::from(expected) {
                sources.push((sea_level, SEA));
            }
            assert!(
                sources.contains(&(solved.water.level[i], solved.water.kind[i])),
                "column {i}"
            );
        }
    }
}

#[test]
fn the_cave_shield_reaches_from_2_voxels_below_the_wet_surface_to_2_above_the_water() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let ground = after(&surface, &solved);
    let mut any = false;
    for i in 0..W * H {
        let (x, z) = ((i % W) as i64, (i / W) as i64);
        let mut lowest = i32::MAX;
        let mut highest = i32::MIN;
        for dz in -2..=2 {
            for dx in -2..=2 {
                let (cx, cz) = (x + dx, z + dz);
                if cx < 0 || cz < 0 || cx >= W as i64 || cz >= H as i64 {
                    continue;
                }
                let j = cz as usize * W + cx as usize;
                if wet(&solved, j) {
                    lowest = lowest.min(ground[j]);
                    highest = highest.max(solved.water.level[j]);
                }
            }
        }
        let expected = match lowest {
            i32::MAX => [NO_WATER, NO_WATER],
            _ => {
                any = true;
                [lowest - 2 * 256, highest + 2 * 256]
            }
        };
        assert_eq!(solved.water.shield[i], expected, "column {i}");
    }
    assert!(any);
}

#[test]
fn a_column_is_dry_beyond_the_cap_with_flow_where_it_drains() {
    let surface = vec![5 * 256; W * H];
    let mut no_rivers = water();
    no_rivers.river_start = 1e12;
    let solved = solve(&surface, &no_rivers, None);
    assert!(solved.water.distance.iter().all(|d| *d == 25));
    assert!(solved.water.level.iter().all(|l| *l == NO_WATER));
    assert!(solved.water.kind.iter().all(|k| *k == 0));
    assert!(solved.change.iter().all(|c| *c == 0));
}

// Cancelling.

#[test]
fn it_stops_when_asked_and_reports_each_step() {
    let surface = steps(&world());
    let settings = water();
    let input = PassInput {
        size: [W, H],
        origin: [0, 0],
        surface: &surface,
        sea_level: 0.0,
        fill_sea: None,
        water: &settings,
        guides: &[],
    };
    let mut stepped = 0;
    rivers::work_out(input, &mut || true, &mut || stepped += 1).unwrap();
    assert_eq!(stepped, rivers::STEPS);
    let mut asked = 0;
    let stopped = rivers::work_out(
        input,
        &mut || {
            asked += 1;
            asked < 4
        },
        &mut || {},
    );
    assert!(stopped.is_none());
}

// Its kept result's encoding.

#[test]
fn its_encoding_round_trips_any_size_and_refuses_what_isnt_one() {
    let change = vec![0, -5, 300, 300, -1, 70_000, i32::MIN, i32::MAX];
    let bytes = rivers::encode([4, 2], &change);
    assert_eq!(rivers::decode(&bytes), Some(([4, 2], change)));
    let one = rivers::encode([1, 1], &[7]);
    assert_eq!(rivers::decode(&one), Some(([1, 1], vec![7])));
    assert_eq!(rivers::decode(&bytes[..bytes.len() - 1]), None);
    let mut more = bytes.clone();
    more.push(0);
    assert_eq!(rivers::decode(&more), None);
    assert_eq!(rivers::decode(&[0, 3]), None);
}

// Golden fixtures.

#[test]
fn golden_fixtures_hold_the_bits_of_every_plane_the_pass_leaves() {
    let mut entries = golden::Entries::default();
    let surface = steps(&world());
    let ints = |values: Vec<i32>| values.into_iter().map(|v| i64::from(v) as u64);
    for (name, fill_sea) in [
        ("no sea beyond", None),
        ("a floor under the sea", Some(-40 * 256)),
    ] {
        let solved = solve(&surface, &water(), fill_sea);
        planes(&mut entries, name, &solved);
        // Keep the straight courses as a reference for zero smoothing and meander.
        let solved = solve(&surface, &straight(), fill_sea);
        entries.integers(format!("{name}, straight: the change"), ints(solved.change));
        entries.integers(
            format!("{name}, straight: the water level"),
            ints(solved.water.level),
        );
    }
    // A valley flat enough to meander.
    let solved = solve(&steps(&flat_world()), &water(), None);
    planes(&mut entries, "a flat valley", &solved);
    golden::fixture!("rivers").check(&entries);
}

fn planes(entries: &mut golden::Entries, name: &str, solved: &Solved) {
    let ints = |values: Vec<i32>| values.into_iter().map(|v| i64::from(v) as u64);
    entries.integers(format!("{name}: the change"), ints(solved.change.clone()));
    entries.integers(
        format!("{name}: the water level"),
        ints(solved.water.level.clone()),
    );
    entries.integers(
        format!("{name}: the nearest water's kind"),
        solved.water.kind.iter().map(|k| u64::from(*k)),
    );
    entries.integers(format!("{name}: the flow"), ints(solved.water.flow.clone()));
    entries.integers(
        format!("{name}: the distance to water"),
        ints(solved.water.distance.clone()),
    );
    entries.integers(
        format!("{name}: the cave shield"),
        ints(solved.water.shield.iter().flatten().copied().collect()),
    );
}

// Its courses.

use bvw_terrain_core::rivers::course::{self, Point};

/// A course along x, `count` points a voxel apart, wobbling a little across
/// its way, falling `drop` a voxel, with a flow of 100 columns.
fn line_of(count: usize, drop: f64) -> Vec<Point> {
    (0..count)
        .map(|k| Point {
            x: 0.5 + k as f64,
            z: 20.5 + if k % 2 == 0 { 0.0 } else { 0.5 },
            level: 5.0 - drop * k as f64,
            flow: 100.0 + k as f64,
        })
        .collect()
}

#[test]
fn smoothing_cuts_corners_keeping_the_ends_and_mixing_level_and_flow_as_position() {
    let course = line_of(6, 0.001);
    for rounds in 0..5u64 {
        let smooth = course::smooth(&course, rounds);
        assert_eq!(smooth.first(), course.first());
        assert_eq!(smooth.last(), course.last());
    }
    let once = course::smooth(&course, 1);
    // The ends, then two points on each segment but at the ends.
    assert_eq!(once.len(), 2 * (course.len() - 2) + 2);
    assert_eq!(once[1], course[0].mix(course[1], 0.75));
    assert_eq!(once[2], course[1].mix(course[2], 0.25));
    assert_eq!(once[3], course[1].mix(course[2], 0.75));
    assert!(
        (once[2].flow - (0.75 * course[1].flow + 0.25 * course[2].flow)).abs() < 1e-9
    );
    assert!(
        (once[2].level - (0.75 * course[1].level + 0.25 * course[2].level)).abs() < 1e-9
    );
    let twice = course::smooth(&course, 2);
    assert_eq!(twice.len(), 2 * (once.len() - 2) + 2);
    assert_eq!(course::smooth(&course, 0), course);
}

#[test]
fn a_course_of_fewer_than_3_points_is_left_as_it_is() {
    for count in 0..3 {
        let course = line_of(count, 0.001);
        assert_eq!(course::smooth(&course, 3), course);
        let mut bent = course.clone();
        course::meander(&mut bent, &water(), course::seed(1, 2));
        assert_eq!(bent, course);
    }
}

#[test]
fn a_meander_bends_a_flat_course_sideways_and_keeps_its_ends() {
    let course = course::smooth(&line_of(40, 0.0005), 2);
    let mut bent = course.clone();
    course::meander(&mut bent, &water(), course::seed(7, 16));
    assert_eq!(bent.first(), course.first());
    assert_eq!(bent.last(), course.last());
    let moved = bent.iter().zip(&course).filter(|(a, b)| a != b).count();
    assert!(moved > course.len() / 2, "{moved} of {}", course.len());
    // Sideways only, and levels and flows stay.
    for (a, b) in bent.iter().zip(&course) {
        assert_eq!((a.level, a.flow), (b.level, b.flow));
    }
    let most = bent
        .iter()
        .zip(&course)
        .map(|(a, b)| (a.z - b.z).abs())
        .fold(0.0, |most, d| if d > most { d } else { most });
    assert!(most > 0.3 && most < 20.0, "{most}");
    // It's the course's first column that seeds it.
    let mut other = course.clone();
    course::meander(&mut other, &water(), course::seed(8, 16));
    assert_ne!(other, bent);
    let mut again = course.clone();
    course::meander(&mut again, &water(), course::seed(7, 16));
    assert_eq!(again, bent);
}

#[test]
fn the_bend_fades_out_over_half_a_wavelength_at_each_end() {
    let course = course::smooth(&line_of(60, 0.0), 0);
    let mut bent = course.clone();
    course::meander(&mut bent, &water(), course::seed(3, 3));
    // The wavelength is at least 6 voxels, so within 1 voxel of an end the
    // bend is under a smoothstep of 1/3 of its reach.
    let early = (bent[1].z - course[1].z).abs();
    let amplitude = 1.5 * 3.0;
    assert!(early < 0.3 * amplitude * 2.0, "{early}");
    let near_end = bent.len() - 2;
    assert!((bent[near_end].z - course[near_end].z).abs() < 0.3 * amplitude * 2.0);
}

#[test]
fn a_course_steeper_than_the_meander_slope_isnt_bent_and_a_gentler_one_bends_less() {
    let steep = course::smooth(&line_of(40, 0.5), 2);
    let mut bent = steep.clone();
    course::meander(&mut bent, &water(), course::seed(7, 16));
    assert_eq!(bent, steep);
    // A little steeper than the meander slope along the course.
    let just_steeper = course::smooth(&line_of(40, 0.03), 2);
    let mut bent = just_steeper.clone();
    course::meander(&mut bent, &water(), course::seed(7, 16));
    assert_eq!(bent, just_steeper);
    let bend = |drop: f64| {
        let course = course::smooth(&line_of(40, drop), 2);
        let mut bent = course.clone();
        course::meander(&mut bent, &water(), course::seed(7, 16));
        bent.iter()
            .zip(&course)
            .map(|(a, b)| (a.z - b.z).abs())
            .fold(0.0, |most, d| if d > most { d } else { most })
    };
    assert!(bend(0.0) > bend(0.01) && bend(0.01) > 0.0);
}

#[test]
fn no_meander_or_a_course_shorter_than_a_voxel_leaves_it_as_it_is() {
    let course = course::smooth(&line_of(40, 0.0), 2);
    let mut none = water();
    none.meander = 0.0;
    let mut bent = course.clone();
    course::meander(&mut bent, &none, course::seed(1, 1));
    assert_eq!(bent, course);
    let short: Vec<Point> = (0..5)
        .map(|k| Point {
            x: 3.5 + 0.1 * k as f64,
            z: 3.5,
            level: 1.0,
            flow: 500.0,
        })
        .collect();
    let mut bent = short.clone();
    course::meander(&mut bent, &water(), course::seed(1, 1));
    assert_eq!(bent, short);
}

#[test]
fn with_smoothing_0_and_meander_0_a_course_is_as_it_was() {
    let course = line_of(30, 0.001);
    assert_eq!(course::shaped(&course, &straight(), (4, 20)), course);
    assert_ne!(course::shaped(&course, &water(), (4, 20)), course);
}

#[test]
fn a_whole_pass_with_smoothing_0_and_meander_0_gives_the_straight_courses() {
    // The golden fixture records the straight courses under "straight".
    let surface = steps(&world());
    let bent = solve(&surface, &water(), None);
    let straight = solve(&surface, &straight(), None);
    assert_ne!(bent.change, straight.change);
    let mut only_meander = water();
    only_meander.meander = 0.0;
    let mut only_smooth = straight_settings_with_smoothing();
    only_smooth.meander = 0.0;
    assert_eq!(
        solve(&surface, &only_meander, None),
        solve(&surface, &only_smooth, None)
    );
}

fn straight_settings_with_smoothing() -> Water {
    let mut water = water();
    water.smoothing = 2;
    water
}

#[test]
fn a_steep_world_s_courses_are_only_smoothed_and_a_flat_one_meanders() {
    let steep = steps(&world());
    let mut smoothed = water();
    smoothed.meander = 0.0;
    assert_eq!(
        solve(&steep, &water(), None),
        solve(&steep, &smoothed, None),
        "every course of the valley world is steeper than the meander slope"
    );
    let flat = steps(&flat_world());
    let bent = solve(&flat, &water(), None);
    let calm = solve(&flat, &smoothed, None);
    assert_ne!(bent.water.kind, calm.water.kind);
    let rivers = |solved: &Solved| {
        (0..W * H)
            .filter(|&i| solved.water.kind[i] == RIVER && wet(solved, i))
            .count()
    };
    assert!(rivers(&bent) > 0 && rivers(&calm) > 0);
}

#[test]
fn growing_the_rectangle_away_from_a_course_leaves_its_bend_as_it_was() {
    // The flat valley, with rows added to its north edge that fall away
    // north, so that no water reaches the valley from them and the
    // original north row, an outlet of the small world, still sends none
    // there. The rows move the rectangle's minimum corner, but not the
    // drainage, so the course's first column stays the same world column.
    // The meander is hashed from it, so the course bends as it did.
    const PAD: usize = 6;
    let small = steps(&flat_world());
    let mut grown: Vec<i32> = (0..PAD)
        .flat_map(|row| {
            let height = 14.0 - 0.5 * (PAD - row) as f64;
            std::iter::repeat_n(fixed::steps(height, fixed::HEIGHT), W)
        })
        .collect();
    grown.extend_from_slice(&small);
    let before = solve(&small, &water(), None);
    let after = solve_at(
        [W, H + PAD],
        [0, -(PAD as i64)],
        &grown,
        0.0,
        &water(),
        None,
    );
    let wet = |solved: &Solved, i: usize| {
        solved.water.kind[i] == RIVER && solved.water.distance[i] == 0
    };
    let mut rivers = 0;
    for z in 0..H {
        for x in 0..W {
            let (a, b) = (z * W + x, (z + PAD) * W + x);
            assert_eq!(wet(&before, a), wet(&after, b), "column {x}, {z}");
            if wet(&before, a) {
                rivers += 1;
                assert_eq!(before.water.level[a], after.water.level[b], "{x}, {z}");
            }
        }
    }
    assert!(rivers > 20, "{rivers}");
    // Moving the world instead moves the bend.
    let moved = solve_at([W, H], [5, 9], &small, 0.0, &water(), None);
    assert_ne!(moved.water.kind, before.water.kind);
}

#[test]
fn a_bent_pass_still_holds_the_seal_and_the_sea_and_never_raises_a_river() {
    for heights in [world(), flat_world()] {
        let surface = steps(&heights);
        let solved = solve(&surface, &water(), None);
        let heights_after = after(&surface, &solved);
        for i in 0..W * H {
            if !wet(&solved, i) {
                continue;
            }
            let level = solved.water.level[i];
            for step in NEIGHBOURS {
                let Some(j) = near(i, step) else { continue };
                if step.0 != 0 && step.1 != 0 {
                    continue;
                }
                if wet(&solved, j) {
                    continue;
                }
                assert!(heights_after[j] >= level, "column {i} beside {j}");
            }
        }
    }
}

// Its stage.

/// The erosion step's key.
const STEP: u128 = 901;

/// The hills' noise field's key.
const HILLS: u128 = 801;

/// Returns hills from −20 to 60 over the sea level 0, with water on, over
/// the rectangle from `from` to `to`, with an erosion step if `eroded`.
fn hills(from: [i64; 2], to: [i64; 2], eroded: bool) -> TerrainSettings {
    let mut hills = field(HILLS, 7, Style::Fbm);
    hills.feature_size = 48.0;
    hills.octaves = 3;
    let mut stack = vec![stacks::layer(
        11,
        Blend::Add,
        over(hills.key, &[(-1.0, -20.0), (1.0, 60.0)]),
        1.0.into(),
        0.0.into(),
    )];
    if eroded {
        let mut step = common::settings()
            .stack
            .into_iter()
            .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
            .expect("the fixture has an erosion step");
        step.key = key(STEP);
        let StackEntryKind::ErosionStep(erosion) = &mut step.kind else {
            unreachable!()
        };
        erosion.stream_power.steps = 20;
        erosion.stream_power.node_spacing = 8.0;
        erosion.stream_power.erodibility = 0.006.into();
        erosion.gully_filter.enabled = false;
        erosion.gully_filter.strength = 12.0.into();
        erosion.gully_filter.weight = 0.5.into();
        erosion.gully_filter.detail = 1.5.into();
        stack.push(step);
    }
    let mut settings = stacks::plain(0.0, stack, from, to);
    settings.noise_fields = vec![hills];
    settings.sea_level = 0.0;
    settings.water = water();
    settings.water.river_start = 60.0;
    settings.water.lake_min_area = 20.0;
    settings
}

/// Returns hills over a small rectangle, not aligned to regions.
fn small(eroded: bool) -> TerrainSettings {
    hills([-50, -30], [50, 40], eroded)
}

fn input(settings: TerrainSettings) -> Input {
    Input {
        settings,
        materials: common::materials(),
        painted_maps: Vec::new(),
        region_edge: EDGE,
    }
}

/// Precomputes `settings` on `threads` threads from `previous`, if any.
fn run(
    settings: TerrainSettings,
    threads: usize,
    previous: Option<&PrecomputedTerrain>,
) -> PrecomputedTerrain {
    let options = Options {
        threads,
        on_thread_start: None,
        previous: previous.map(|previous| Arc::new(previous.clone())),
    };
    precompute(input(settings), options)
        .expect("the input is checked")
        .wait()
}

/// Returns the part of the kept result named `name`, inflated.
fn part(terrain: &PrecomputedTerrain, name: &str) -> Vec<u8> {
    let kept = terrain
        .kept_result(name)
        .unwrap_or_else(|| panic!("{name} is kept"));
    Compression::Deflate
        .decompress(kept.object().bytes().to_vec(), usize::MAX)
        .expect("the part inflates")
}

#[test]
fn with_water_enabled_its_stage_follows_each_erosion_steps_stream_power() {
    let eroded = small(true);
    let run_ = precompute(input(eroded), Options::default()).unwrap();
    assert_eq!(
        run_.stages(),
        [
            Stage::StreamPower(key(STEP)),
            Stage::RiversAndLakes,
            Stage::Columns
        ]
    );
    drop(run_);
    let plain = precompute(input(small(false)), Options::default()).unwrap();
    assert_eq!(plain.stages(), [Stage::RiversAndLakes, Stage::Columns]);
    drop(plain);
    let mut dry = small(true);
    dry.water.enabled = false;
    let run_ = precompute(input(dry.clone()), Options::default()).unwrap();
    assert_eq!(
        run_.stages(),
        [Stage::StreamPower(key(STEP)), Stage::Columns]
    );
    let terrain = run_.wait();
    assert!(terrain.kept_result("rivers-and-lakes").is_none());
    assert_eq!(
        Stage::named("rivers-and-lakes"),
        Some(Stage::RiversAndLakes)
    );
    assert_eq!(
        Stage::RiversAndLakes.name().as_deref(),
        Some("rivers-and-lakes")
    );
}

#[test]
fn it_reads_the_finished_surface_and_keeps_its_change_after_its_inputs_hash() {
    let settings = small(true);
    let terrain = run(settings.clone(), 2, None);
    let kept = terrain.kept_result("rivers-and-lakes").expect("it's kept");
    let bytes = part(&terrain, "rivers-and-lakes");
    assert_eq!(&bytes[..32], kept.inputs().unwrap().as_bytes());
    let (size, change) = rivers::decode(&bytes[32..]).expect("it decodes");
    assert_eq!(size, [100, 70]);
    assert_eq!(rivers::encode(size, &change), bytes[32..]);
    // Its change is the pass's over the surface of the whole stack after
    // the fill margin, stream power's change included.
    let mut surface = Surface::new(&settings);
    let stream = terrain
        .kept_result(&Stage::StreamPower(key(STEP)).name().unwrap())
        .unwrap();
    let stream_bytes = Compression::Deflate
        .decompress(stream.object().bytes().to_vec(), usize::MAX)
        .unwrap();
    let power =
        bvw_terrain_core::stream_power::Change::decode(&stream_bytes[32..]).unwrap();
    assert!(surface.set_stream_power(key(STEP), Arc::new(power)));
    let mut heights = Vec::new();
    for z in -30..40 {
        for x in -50..50 {
            heights.push(surface.column([x, z]).unwrap().kept.surface);
        }
    }
    let solved = solve_at(
        [100, 70],
        [-50, -30],
        &heights,
        0.0,
        &settings.water,
        Some(fixed::steps(-40.0, fixed::HEIGHT)),
    );
    assert_eq!(solved.change, change);
    assert!(change.iter().any(|c| *c != 0), "rivers carve beds");
}

#[test]
fn its_bits_are_the_same_on_1_2_and_all_threads() {
    let all = std::thread::available_parallelism().map_or(4, usize::from);
    let one = run(small(true), 1, None);
    for threads in [2, all] {
        let other = run(small(true), threads, None);
        assert_eq!(
            other.kept_results(),
            one.kept_results(),
            "{threads} threads"
        );
        assert_eq!(other.columns(), one.columns());
        assert_eq!(other.hint_bounds(), one.hint_bounds());
    }
}

#[test]
fn its_stage_reports_its_progress_and_lands_its_result() {
    let run_ = precompute(input(small(false)), Options::default()).unwrap();
    let terrain_run = run_;
    let landed_at = terrain_run.stages();
    assert_eq!(landed_at[0], Stage::RiversAndLakes);
    let terrain = terrain_run.wait();
    assert!(terrain.work().passes == 1);
    // A previous result kept it.
    let again = run(small(false), 2, Some(&terrain));
    assert!(again.work().is_none());
    let _ = StageProgress::Kept;
}

// The rerun rule.

/// A change to settings, named.
type Case = (&'static str, Box<dyn Fn(&mut TerrainSettings)>);

/// Returns the earliest stage that changing `settings` of `previous`'s
/// reaches.
fn reached(changed: TerrainSettings, previous: &PrecomputedTerrain) -> Option<Stage> {
    reach(&input(changed), previous).stage
}

#[test]
fn a_change_to_what_it_reads_reruns_from_the_pass_keeping_stream_power() {
    let settings = small(true);
    let previous = run(settings.clone(), 2, None);
    let cases: Vec<Case> = vec![
        ("river start", Box::new(|s| s.water.river_start += 1.0)),
        ("river width", Box::new(|s| s.water.river_width += 1.0)),
        (
            "width exponent",
            Box::new(|s| s.water.width_exponent += 0.1),
        ),
        ("river depth", Box::new(|s| s.water.river_depth += 1.0)),
        (
            "depth exponent",
            Box::new(|s| s.water.depth_exponent += 0.1),
        ),
        ("min width", Box::new(|s| s.water.min_width += 1.0)),
        ("max width", Box::new(|s| s.water.max_width += 1.0)),
        ("freeboard", Box::new(|s| s.water.freeboard += 0.25)),
        ("smoothing", Box::new(|s| s.water.smoothing += 1)),
        ("meander", Box::new(|s| s.water.meander += 0.5)),
        (
            "meander length",
            Box::new(|s| s.water.meander_length += 1.0),
        ),
        (
            "min meander length",
            Box::new(|s| s.water.min_meander_length += 1.0),
        ),
        ("meander slope", Box::new(|s| s.water.meander_slope += 0.01)),
        (
            "lake min depth",
            Box::new(|s| s.water.lake_min_depth += 1.0),
        ),
        ("lake min area", Box::new(|s| s.water.lake_min_area += 1.0)),
        ("fill height", Box::new(|s| s.fill_height -= 1.0)),
        ("fill", Box::new(|s| s.fill = Fill::None)),
        ("fill margin", Box::new(|s| s.fill_margin = 10.0)),
        ("rectangle", Box::new(|s| s.rectangle.to.x += 1)),
        (
            "a layer above the erosion step",
            Box::new(|s| {
                s.stack.push(stacks::layer(
                    14,
                    Blend::Add,
                    1.0.into(),
                    1.0.into(),
                    0.0.into(),
                ))
            }),
        ),
    ];
    for (name, change) in cases {
        let mut changed = settings.clone();
        change(&mut changed);
        let stage = reached(changed.clone(), &previous);
        let expected = match name {
            // Stream power reads the rectangle, and not the fill.
            "rectangle" => Stage::StreamPower(key(STEP)),
            _ => Stage::RiversAndLakes,
        };
        assert_eq!(stage, Some(expected), "{name}");
    }
}

#[test]
fn a_change_to_an_erosion_steps_gully_filter_reruns_the_pass_keeping_stream_power() {
    let mut settings = small(true);
    let StackEntryKind::ErosionStep(erosion) = &mut settings.stack[1].kind else {
        unreachable!()
    };
    erosion.gully_filter.enabled = true;
    let previous = run(settings.clone(), 2, None);
    type Change = Box<dyn Fn(&mut bvw_terrain_core::settings::GullyFilter)>;
    let changes: Vec<(&str, Change)> = vec![
        ("gully size", Box::new(|g| g.gully_size = 90.0)),
        ("strength", Box::new(|g| g.strength = 11.0.into())),
        ("weight", Box::new(|g| g.weight = 0.6.into())),
        ("wall softness", Box::new(|g| g.wall_softness = 0.7)),
    ];
    for (name, change) in changes {
        let mut changed = settings.clone();
        let StackEntryKind::ErosionStep(erosion) = &mut changed.stack[1].kind else {
            unreachable!()
        };
        change(&mut erosion.gully_filter);
        assert_eq!(
            reached(changed, &previous),
            Some(Stage::RiversAndLakes),
            "{name}"
        );
    }
    let mut seeded = settings.clone();
    let StackEntryKind::ErosionStep(erosion) = &mut seeded.stack[1].kind else {
        unreachable!()
    };
    erosion.seed += 1;
    assert_eq!(reached(seeded, &previous), Some(Stage::RiversAndLakes));
    // Turned off, it reads nothing of the filter's settings.
    let mut off = settings.clone();
    let StackEntryKind::ErosionStep(erosion) = &mut off.stack[1].kind else {
        unreachable!()
    };
    erosion.gully_filter.enabled = false;
    let off_previous = run(off.clone(), 2, None);
    let mut off_changed = off;
    let StackEntryKind::ErosionStep(erosion) = &mut off_changed.stack[1].kind else {
        unreachable!()
    };
    erosion.gully_filter.gain = 0.3;
    assert_eq!(reached(off_changed, &off_previous), None);
}

#[test]
fn the_sea_level_and_the_stack_below_the_pass_rerun_stream_power_too() {
    let settings = small(true);
    let previous = run(settings.clone(), 2, None);
    let mut changed = settings.clone();
    changed.sea_level = 3.0;
    assert_eq!(
        reached(changed, &previous),
        Some(Stage::StreamPower(key(STEP)))
    );
    // With no erosion step, only the pass reads it.
    let plain = run(small(false), 2, None);
    let mut changed = small(false);
    changed.sea_level = 3.0;
    assert_eq!(reached(changed, &plain), Some(Stage::RiversAndLakes));
}

#[test]
fn a_change_to_soil_layers_material_rules_cave_carvers_or_the_water_material_keeps_it() {
    // The fixture's own settings, over a small rectangle.
    let mut settings = common::settings();
    settings.rectangle = stacks::rectangle([-40, -30], [40, 30]);
    for entry in &mut settings.stack {
        if let StackEntryKind::ErosionStep(step) = &mut entry.kind {
            step.stream_power.steps = 10;
        }
    }
    let previous = run(settings.clone(), 2, None);
    let kept = |changed: TerrainSettings| {
        let stage = reached(changed, &previous);
        assert!(
            !matches!(stage, Some(Stage::RiversAndLakes | Stage::StreamPower(_))),
            "{stage:?}"
        );
    };
    let mut changed = settings.clone();
    changed.soil_layers.push(SoilLayer {
        enabled: true,
        ..changed.soil_layers[0].clone()
    });
    kept(changed);
    let mut changed = settings.clone();
    changed.material_rules.pop();
    kept(changed);
    let mut changed = settings.clone();
    changed.cave_carvers.pop();
    kept(changed);
    let mut changed = settings.clone();
    changed.water.material += 1;
    kept(changed);
    let mut changed = settings.clone();
    changed.name_the_unread();
    kept(changed);
}

trait Unread {
    fn name_the_unread(&mut self);
}

impl Unread for TerrainSettings {
    /// Renames every item, which no stage reads.
    fn name_the_unread(&mut self) {
        for entry in &mut self.stack {
            entry.name = "Renamed".into();
        }
    }
}

#[test]
fn a_water_guide_it_reads_reruns_it_and_a_disabled_one_doesnt() {
    use bvw_terrain_core::settings::{Position, WaterGuide, WaterGuideKind};
    let settings = small(false);
    let previous = run(settings.clone(), 2, None);
    let guide = |enabled| WaterGuide {
        key: key(77),
        name: "Spring".into(),
        enabled,
        kind: WaterGuideKind::Source {
            position: Position {
                x: 0.0,
                z: 0.0,
                other_fields: Default::default(),
            },
            area: 500.0,
        },
        other_fields: Default::default(),
    };
    let mut changed = settings.clone();
    changed.water_guides = vec![guide(true)];
    assert_eq!(reached(changed, &previous), Some(Stage::RiversAndLakes));
    let mut changed = settings.clone();
    changed.water_guides = vec![guide(false)];
    assert_eq!(reached(changed, &previous), None);
}

#[test]
fn a_run_from_the_previous_result_keeps_the_pass_and_gives_a_whole_runs_bits() {
    let settings = small(true);
    let previous = run(settings.clone(), 2, None);
    let again = run(settings.clone(), 2, Some(&previous));
    assert!(again.work().is_none());
    let mut changed = settings.clone();
    changed.water.freeboard = 1.25;
    let terrain = run(changed.clone(), 2, Some(&previous));
    let whole = run(changed, 2, None);
    // Stream power was kept, the pass ran.
    assert_eq!(terrain.work().passes, 1);
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_ne!(
        terrain.kept_result("rivers-and-lakes"),
        previous.kept_result("rivers-and-lakes")
    );
}

// What each region of columns reads.

#[test]
fn a_sea_level_change_updates_fill_columns_and_hint_bounds_at_every_level() {
    // At level 5 the region intersects the rectangle but all of its
    // sampled corners lie outside it and therefore take the fill.
    let mut settings = stacks::plain(50.0, Vec::new(), [1, 1], [31, 31]);
    settings.water.enabled = true;
    settings.sea_level = 0.0;
    let previous = run(settings.clone(), 2, None);

    settings.sea_level = 5.0;
    let updated = run(settings.clone(), 2, Some(&previous));
    let fresh = run(settings.clone(), 2, None);
    for (key, region) in fresh.columns() {
        assert!(
            updated.region(*key) == Some(region),
            "columns differ from a fresh run in {key:?}"
        );
    }
    assert_eq!(updated.hint_bounds(), fresh.hint_bounds());

    settings.water.enabled = false;
    let dry = run(settings.clone(), 2, Some(&updated));
    let fresh = run(settings.clone(), 2, None);
    assert_eq!(dry.columns(), fresh.columns());
    assert_eq!(dry.hint_bounds(), fresh.hint_bounds());

    settings.sea_level = 10.0;
    let still_dry = run(settings, 2, Some(&dry));
    assert!(still_dry.work().is_none());
}

/// Returns the small hills with the fixture's value map Calm, which a
/// noise layer above the hills follows, so painting it moves the surface.
fn calm_hills() -> TerrainSettings {
    let mut settings = hills([-60, -40], [100, 40], false);
    settings.painted_maps = common::settings()
        .painted_maps
        .into_iter()
        .filter(|map| map.key == painted::calm())
        .collect();
    settings.stack.push(stacks::layer(
        12,
        Blend::Add,
        over(painted::calm(), &[(0.0, 0.0), (1.0, 6.0)]),
        1.0.into(),
        0.0.into(),
    ));
    settings
}

fn calm_cells(cell: impl Fn([i64; 2]) -> u16) -> Vec<(ColumnsKey, ValueCells)> {
    painted::regions(EDGE, [-9, -6], [14, 6], cell)
}

fn run_painted(
    settings: &TerrainSettings,
    regions: &[(ColumnsKey, ValueCells)],
    previous: Option<&PrecomputedTerrain>,
) -> PrecomputedTerrain {
    let mut input = input(settings.clone());
    input.painted_maps = vec![painted::section(7, painted::calm(), regions)];
    let options = Options {
        threads: 2,
        on_thread_start: None,
        previous: previous.map(|previous| Arc::new(previous.clone())),
    };
    precompute(input, options)
        .expect("the input is checked")
        .wait()
}

#[test]
fn a_run_whose_water_changes_part_of_the_world_recomputes_only_the_regions_it_reaches() {
    let settings = calm_hills();
    let calm = |cell: [i64; 2]| match cell {
        [i, j] if (i - 12).abs() < 2 && (j - 4).abs() < 2 => 65_000,
        _ => 32_768,
    };
    let previous = run_painted(&settings, &calm_cells(|_| 32_768), None);
    let repainted = calm_cells(calm);
    let terrain = run_painted(&settings, &repainted, Some(&previous));
    let whole = run_painted(&settings, &repainted, None);
    assert_eq!(terrain.work().passes, 1);
    assert_ne!(
        terrain.kept_result("rivers-and-lakes"),
        previous.kept_result("rivers-and-lakes")
    );
    assert!(
        terrain.work().regions < terrain.columns().len(),
        "{} of {}",
        terrain.work().regions,
        terrain.columns().len()
    );
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
}

#[test]
fn after_a_reopen_a_run_whose_water_changes_in_one_place_recomputes_only_the_regions_it_reaches()
 {
    let settings = calm_hills();
    let before = calm_cells(|_| 32_768);
    let previous = run_painted(&settings, &before, None);
    let mut reopened = input(settings.clone());
    reopened.painted_maps = vec![painted::section(7, painted::calm(), &before)];
    let stored = stored_with(&previous, reopened);
    // The hashes read back from the stored columns are the worked-out
    // result's own.
    assert_eq!(stored.columns_inputs(), previous.columns_inputs());
    for (key, _) in previous.columns() {
        assert_eq!(stored.region_inputs(*key), previous.region_inputs(*key));
    }
    // A reopen with nothing changed recomputes nothing.
    let same = run_painted(&settings, &before, Some(&stored));
    assert!(same.work().is_none(), "{:?}", same.work());
    assert_eq!(same.columns(), previous.columns());
    // A change to the water in one place, which runs the pass again, reaches
    // only some regions.
    let repainted = calm_cells(|cell| match cell {
        [i, j] if (i - 12).abs() < 2 && (j - 4).abs() < 2 => 65_000,
        _ => 32_768,
    });
    let terrain = run_painted(&settings, &repainted, Some(&stored));
    let whole = run_painted(&settings, &repainted, None);
    assert_eq!(terrain.work().passes, 1);
    assert!(
        0 < terrain.work().regions && terrain.work().regions < terrain.columns().len(),
        "{} of {}",
        terrain.work().regions,
        terrain.columns().len()
    );
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
}

/// Returns `finished`'s stored parts with its kept results alone.
fn kept_alone(
    finished: &PrecomputedTerrain,
    settings: &TerrainSettings,
) -> PrecomputedTerrain {
    let stored = StoredParts {
        columns: None,
        hint_bounds: None,
        kept_results: finished
            .kept_results()
            .iter()
            .map(|kept| StoredKeptResult {
                name: kept.name().to_owned(),
                made_by: kept.made_by().to_owned(),
                part: kept.object().clone(),
            })
            .collect(),
    };
    PrecomputedTerrain::from_stored(&input(settings.clone()), stored)
        .expect("the parts fit")
}

#[test]
fn a_result_decoded_where_the_stored_columns_are_absent_needs_the_pass_worked_out_again()
{
    let settings = small(true);
    let finished = run(settings.clone(), 2, None);
    let alone = kept_alone(&finished, &settings);
    assert_eq!(
        reach(&input(settings.clone()), &alone).stage,
        Some(Stage::RiversAndLakes)
    );
    let terrain = run(settings, 2, Some(&alone));
    assert_eq!(terrain.work().passes, 1);
    assert_eq!(terrain.columns(), finished.columns());
    assert_eq!(terrain.hint_bounds(), finished.hint_bounds());
    assert_eq!(terrain.kept_results(), finished.kept_results());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn start_returns_without_working_the_pass_out_and_the_pass_runs_as_its_stage() {
    use std::sync::{Condvar, Mutex};

    let settings = small(true);
    let finished = run(settings.clone(), 2, None);
    let alone = kept_alone(&finished, &settings);
    // The run's threads wait at their start until the test lets them go.
    struct Gate(Mutex<bool>, Condvar);
    impl Gate {
        fn open(&self) {
            *self.0.lock().unwrap() = true;
            self.1.notify_all();
        }
    }
    struct Opens(Arc<Gate>);
    impl Drop for Opens {
        fn drop(&mut self) {
            self.0.open();
        }
    }
    let gate = Arc::new(Gate(Mutex::new(false), Condvar::new()));
    let hook: Arc<dyn Fn() + Send + Sync> = {
        let gate = Arc::clone(&gate);
        Arc::new(move || {
            let mut open = gate.0.lock().unwrap();
            while !*open {
                open = gate.1.wait(open).unwrap();
            }
        })
    };
    let _opens = Opens(Arc::clone(&gate));
    let options = Options {
        threads: 2,
        on_thread_start: Some(hook),
        previous: Some(Arc::new(alone)),
    };
    let run = precompute(input(settings), options).expect("the input is checked");
    let pass = run
        .stages()
        .iter()
        .position(|stage| *stage == Stage::RiversAndLakes)
        .expect("a stage of the pass");
    // Back from `start` with nothing worked out: the pass is the stage
    // to run, and nothing has landed.
    assert!(!run.is_finished());
    assert_eq!(run.progress().stage, pass);
    assert!(run.take_landed().is_empty());
    assert!(matches!(
        run.stage_progress()[pass],
        StageProgress::Running(_) | StageProgress::Waiting
    ));
    gate.open();
    let terrain = run.wait();
    assert_eq!(terrain.work().passes, 1);
    assert_eq!(terrain.columns(), finished.columns());
}

#[test]
fn a_value_map_the_stack_doesnt_follow_keeps_it() {
    let mut settings = calm_hills();
    settings.stack.pop();
    let previous = run_painted(&settings, &calm_cells(|_| 32_768), None);
    let terrain = run_painted(&settings, &calm_cells(|_| 9_000), Some(&previous));
    assert_eq!(terrain.work().passes, 0);
}

/// The key of the cue map Glint.
fn glint() -> uuid::Uuid {
    key(4_801)
}

/// The key of Glint's one cue.
fn glint_cue() -> uuid::Uuid {
    key(4_802)
}

/// Returns the small hills with a cue map, Glint, whose cue's weight a
/// noise layer above the hills follows, raising the surface by up to 6
/// voxels, so painting it moves the surface.
fn glint_hills() -> TerrainSettings {
    use bvw_terrain_core::settings::{CueMap, MapCue, PaintedMap, PaintedMapKind};
    let mut settings = hills([-60, -40], [100, 40], false);
    settings.painted_maps.push(PaintedMap {
        key: glint(),
        name: "Glint".into(),
        enabled: true,
        kind: PaintedMapKind::Cues(CueMap {
            seed: 4_803,
            edge_softness: 8.0,
            wobble_strength: 0.0,
            wobble_size: 100.0,
            outside: None,
            cues: vec![MapCue {
                key: glint_cue(),
                name: "Glinting".into(),
                colour: [200, 200, 20],
                slot: 1,
                other_fields: Default::default(),
            }],
        }),
        other_fields: Default::default(),
    });
    let weight = bvw_terrain_core::Setting::from(bvw_terrain_core::Curve {
        input: bvw_terrain_core::Input::Cue(bvw_terrain_core::CueReading {
            cue: glint_cue(),
            reading: bvw_terrain_core::Reading::Weight,
            other_fields: Default::default(),
        }),
        form: bvw_terrain_core::CurveForm::Points {
            points: [(0.0, 0.0), (1.0, 6.0)]
                .into_iter()
                .map(|(input, value)| bvw_terrain_core::CurvePoint {
                    input,
                    value: value.into(),
                    other_fields: Default::default(),
                })
                .collect(),
            repeat: false,
        },
        other_fields: Default::default(),
    });
    settings.stack.push(stacks::layer(
        13,
        Blend::Add,
        weight,
        1.0.into(),
        0.0.into(),
    ));
    settings
}

/// Returns Glint painted with a patch of its cue over cells 8 to 10 along
/// x and 0 to 3 along z, and one more cell along x if `wide`.
fn glint_cells(wide: bool) -> Vec<(ColumnsKey, bvw_world_file::painted_maps::CueCells)> {
    painted::cue_regions(EDGE, [-9, -6], [14, 6], |cell| match cell {
        [i, j]
            if (8..=if wide { 11 } else { 10 }).contains(&i) && (0..=3).contains(&j) =>
        {
            (1, 255)
        }
        _ => (0, 0),
    })
}

fn run_glint(
    settings: &TerrainSettings,
    regions: &[(ColumnsKey, bvw_world_file::painted_maps::CueCells)],
    previous: Option<&PrecomputedTerrain>,
) -> PrecomputedTerrain {
    let mut input = input(settings.clone());
    input.painted_maps = vec![painted::cue_section(8, glint(), regions)];
    let options = Options {
        threads: 2,
        on_thread_start: None,
        previous: previous.map(|previous| Arc::new(previous.clone())),
    };
    precompute(input, options)
        .expect("the input is checked")
        .wait()
}

#[test]
fn a_cue_map_the_stack_follows_reruns_the_pass_when_painted_and_matches_a_whole_run() {
    let settings = glint_hills();
    let previous = run_glint(&settings, &glint_cells(false), None);
    let terrain = run_glint(&settings, &glint_cells(true), Some(&previous));
    let whole = run_glint(&settings, &glint_cells(true), None);
    assert_eq!(terrain.work().passes, 1);
    assert_ne!(
        terrain.kept_result("rivers-and-lakes"),
        previous.kept_result("rivers-and-lakes")
    );
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
}

#[test]
fn a_cue_map_the_stack_doesnt_follow_keeps_the_pass() {
    let mut settings = glint_hills();
    settings.stack.pop();
    let previous = run_glint(&settings, &glint_cells(false), None);
    let terrain = run_glint(&settings, &glint_cells(true), Some(&previous));
    assert_eq!(terrain.work().passes, 0);
}

// Its kept result from stored parts.

#[test]
fn put_together_from_stored_parts_its_kept_result_is_taken_and_a_run_does_no_work() {
    let settings = small(false);
    let finished = run(settings.clone(), 2, None);
    let stored = StoredParts {
        columns: Some(StoredColumns {
            attributes: finished.columns_attributes().unwrap(),
            parts: finished.columns().to_vec(),
        }),
        hint_bounds: Some(StoredHintBounds {
            attributes: finished.hint_bounds_attributes().unwrap(),
            part: finished.hint_bounds().unwrap().clone(),
        }),
        kept_results: finished
            .kept_results()
            .iter()
            .map(|kept| StoredKeptResult {
                name: kept.name().to_owned(),
                made_by: kept.made_by().to_owned(),
                part: kept.object().clone(),
            })
            .collect(),
    };
    let rebuilt = PrecomputedTerrain::from_stored(&input(settings.clone()), stored)
        .expect("the parts fit");
    assert_eq!(rebuilt.kept_results(), finished.kept_results());
    // Only the change is kept, so the pass runs again and gives the same
    // columns: no region works anything out.
    let again = run(settings.clone(), 2, Some(&rebuilt));
    assert!(reach(&input(settings), &rebuilt).reaches_nothing());
    assert!(again.work().is_none());
    assert_eq!(again.columns(), finished.columns());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "a report, run by hand in release"]
fn report_the_pass_over_the_reference_world() {
    let settings = stacks::bar_weight();
    let every = std::thread::available_parallelism().map_or(1, usize::from);
    for threads in [1, every] {
        let options = Options {
            threads,
            on_thread_start: None,
            previous: None,
        };
        let started = std::time::Instant::now();
        let run_ = precompute(input(settings.clone()), options).unwrap();
        let landed = loop {
            if let Some(landed) = run_
                .take_landed()
                .into_iter()
                .find(|landed| landed.stage == Stage::RiversAndLakes)
            {
                break landed;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        println!(
            "the rivers and lakes pass over 4,096 × 4,096 columns on {threads} threads: {:?} \
             (stage time {:?})",
            started.elapsed(),
            landed.time.time
        );
        drop(run_);
    }
}

// Its water guides.

use bvw_terrain_core::rivers::guide;
use bvw_terrain_core::settings::{Position, WaterGuide, WaterGuideKind};

fn at(x: f64, z: f64) -> Position {
    Position {
        x,
        z,
        other_fields: Default::default(),
    }
}

fn guide_of(id: u128, kind: WaterGuideKind) -> WaterGuide {
    WaterGuide {
        key: key(id),
        name: "Guide".into(),
        enabled: true,
        kind,
        other_fields: Default::default(),
    }
}

fn source(id: u128, x: f64, z: f64, area: f64) -> WaterGuide {
    guide_of(
        id,
        WaterGuideKind::Source {
            position: at(x, z),
            area,
        },
    )
}

fn path_of(
    id: u128,
    points: &[(f64, f64)],
    width: f64,
    depth: f64,
    flow: f64,
) -> WaterGuide {
    guide_of(
        id,
        WaterGuideKind::Path {
            points: points.iter().map(|&(x, z)| at(x, z)).collect(),
            width,
            depth,
            flow,
        },
    )
}

fn lake_of(
    id: u128,
    outline: &[(f64, f64)],
    depth: f64,
    level: Option<f64>,
) -> WaterGuide {
    guide_of(
        id,
        WaterGuideKind::Lake {
            outline: outline.iter().map(|&(x, z)| at(x, z)).collect(),
            depth,
            level,
        },
    )
}

/// Returns a square outline from (`x`, `z`), `side` a side.
fn square(x: f64, z: f64, side: f64) -> Vec<(f64, f64)> {
    vec![(x, z), (x + side, z), (x + side, z + side), (x, z + side)]
}

/// Returns a world sloping down to the west with a shallow valley along
/// the row z = 16, which no lake or pit interrupts.
fn slope_world() -> Vec<f64> {
    let mut heights = Vec::new();
    for z in 0..H {
        for x in 0..W {
            heights.push(0.4 * x as f64 + 0.3 * (z as f64 - 16.0).abs() + 2.0);
        }
    }
    heights
}

/// Returns a hill of 12 voxels over a plain, whose peak stands at (22, 16).
fn hill_world() -> Vec<f64> {
    let mut heights = Vec::new();
    for z in 0..H {
        for x in 0..W {
            let (dx, dz) = (x as f64 - 22.0, z as f64 - 16.0);
            let mut height = 12.0 - 0.8 * (dx * dx + dz * dz).sqrt();
            if height < 0.0 {
                height = 0.0;
            }
            heights.push(height + 3.0 + 0.1 * x as f64);
        }
    }
    heights
}

/// Runs the pass over `heights` with `guides`.
fn solve_guided(heights: &[f64], guides: &[WaterGuide]) -> Solved {
    rivers::work_out(
        PassInput {
            size: [W, H],
            origin: [0, 0],
            surface: &steps(heights),
            sea_level: -50.0,
            fill_sea: None,
            water: &water(),
            guides,
        },
        &mut || true,
        &mut || {},
    )
    .expect("it isn't cancelled")
}

#[test]
fn disabling_every_guide_gives_the_pass_without_any() {
    let heights = world();
    let none = solve_guided(&heights, &[]);
    let mut guides = vec![
        source(1, 30.5, 10.5, 500.0),
        path_of(2, &[(40.5, 16.5), (10.5, 16.5)], 3.0, 2.0, 200.0),
        lake_of(3, &square(24.0, 6.0, 6.0), 2.0, None),
    ];
    for guide in &mut guides {
        guide.enabled = false;
    }
    assert_eq!(solve_guided(&heights, &guides), none);
    let mut enabled = guides.clone();
    for guide in &mut enabled {
        guide.enabled = true;
    }
    assert_ne!(solve_guided(&heights, &enabled).change, none.change);
}

#[test]
fn a_source_adds_its_area_where_it_stands_and_a_source_outside_adds_nothing() {
    let heights = slope_world();
    let none = solve_guided(&heights, &[]);
    let started = solve_guided(&heights, &[source(1, 30.9, 4.2, 500.0)]);
    let column = 4 * W + 30;
    assert_eq!(started.water.flow[column], none.water.flow[column] + 500);
    assert_eq!(started.water.kind[column], RIVER);
    assert_ne!(none.water.kind[column], RIVER);
    // Downstream, the area keeps adding.
    assert!(started.water.rivers.len() > none.water.rivers.len());
    let outside = solve_guided(
        &heights,
        &[source(1, -3.5, 4.0, 500.0), source(2, 30.0, 40.0, 500.0)],
    );
    assert_eq!(outside, none);
}

#[test]
fn precompute_applies_sources_to_the_correct_columns_of_a_clipped_rectangle() {
    let min = i64::from(i32::MIN);
    let mut settings = stacks::plain(20.0, vec![], [min - 1, 0], [min + 32, 32]);
    settings.water = straight();
    let without_sources = cells_at(&run(settings.clone(), 1, None), 0);

    settings.water_guides = vec![
        source(1, min as f64 + 0.5, 16.5, 500.0),
        source(2, (min + 31) as f64 + 0.5, 16.5, 500.0),
    ];
    let with_sources = cells_at(&run(settings, 1, None), 0);
    for x in [min, min + 31] {
        let column = [x, 16];
        assert_eq!(
            with_sources[&column].0.flow,
            without_sources[&column].0.flow + 500,
            "flow at {column:?}"
        );
    }
}

/// Returns the columns' heights the guides leave over `heights`.
fn carved(heights: &[f64], guides: &[WaterGuide]) -> (Vec<f64>, guide::Guided) {
    let mut heights = heights.to_vec();
    let guided = guide::carve(guides, &mut heights, [W, H], [0, 0]);
    (heights, guided)
}

#[test]
fn a_paths_floor_never_climbs_from_its_first_point_to_its_last() {
    let heights = hill_world();
    // Along the row z = 16 over the hill, on the columns' centres.
    let path = path_of(1, &[(3.5, 16.5), (40.5, 16.5)], 3.0, 1.0, 0.0);
    let (after, _) = carved(&heights, &[path]);
    let row: Vec<f64> = (3..41).map(|x| after[16 * W + x]).collect();
    for pair in row.windows(2) {
        assert!(pair[1] <= pair[0], "{pair:?}");
    }
    // Where the hill falls again, the floor stays as low as it got.
    let ground: Vec<f64> = (3..41).map(|x| heights[16 * W + x]).collect();
    let mut least = f64::INFINITY;
    for (x, g) in ground.iter().enumerate() {
        least = if *g < least { *g } else { least };
        assert_eq!(row[x], least - 1.0, "x = {}", x + 3);
    }
    // The hill's top is cut well below its ground.
    assert!(row[19] < heights[16 * W + 22] - 5.0);
}

#[test]
fn a_path_is_a_u_across_its_width_the_floor_at_its_middle_and_the_ground_at_its_edges() {
    let heights = hill_world();
    let width = 8.0;
    let path = path_of(1, &[(3.5, 16.5), (40.5, 16.5)], width, 1.0, 0.0);
    let (after, _) = carved(&heights, &[path]);
    let x = 22;
    let floor = after[16 * W + x];
    // Across the width, the carved ground rises with the square of the
    // distance, never above the ground, and nothing beyond half the width
    // changes.
    for dz in 1..6usize {
        let c = (16 + dz) * W + x;
        let d = dz as f64;
        if d <= width / 2.0 {
            let ratio = d / (width / 2.0);
            let excess = if heights[c] > floor {
                heights[c] - floor
            } else {
                0.0
            };
            let want = floor + excess * (ratio * ratio);
            assert!(after[c] <= heights[c] && after[c] >= floor);
            assert!(after[c] <= want + 1e-9, "dz = {dz}");
        } else {
            assert_eq!(after[c], heights[c], "dz = {dz}");
        }
    }
}

#[test]
fn a_paths_flow_joins_the_drainage_at_its_first_point_and_a_river_runs_along_it() {
    let heights = hill_world();
    let path = path_of(1, &[(40.5, 16.5), (3.5, 16.5)], 3.0, 1.0, 400.0);
    let solved = solve_guided(&heights, &[path]);
    let first = 16 * W + 40;
    assert!(solved.water.flow[first] >= 400);
    assert_eq!(solved.water.kind[first], RIVER);
    let along = (4..40)
        .filter(|&x| solved.water.kind[16 * W + x] == RIVER)
        .count();
    assert!(along >= 30, "a river runs along it: {along}");
}

#[test]
fn a_lake_guides_default_level_is_the_lowest_ground_along_its_outline() {
    let heights = slope_world();
    let outline: Vec<Position> = square(20.0, 8.0, 8.0)
        .into_iter()
        .map(|(x, z)| at(x, z))
        .collect();
    let level = guide::default_level(&outline, [W, H], [0, 0], &heights).unwrap();
    // The west edge crosses the bottom of the valley at (20, 16).
    assert_eq!(level, 10.0);
    // An outline wholly outside has none.
    let away: Vec<Position> = square(100.0, 100.0, 4.0)
        .into_iter()
        .map(|(x, z)| at(x, z))
        .collect();
    assert_eq!(guide::default_level(&away, [W, H], [0, 0], &heights), None);
}

#[test]
fn a_lake_guide_digs_a_bowl_inside_and_banks_the_ground_outside() {
    let heights = slope_world();
    let outline = square(20.0, 8.0, 8.0);
    let guide = lake_of(1, &outline, 3.0, Some(12.0));
    let (after, guided) = carved(&heights, &[guide]);
    let inside = |x: usize, z: usize| (20..28).contains(&x) && (8..16).contains(&z);
    for z in 0..H {
        for x in 0..W {
            let c = z * W + x;
            assert_eq!(guided.inside[c], inside(x, z), "({x}, {z})");
            if inside(x, z) {
                assert!(after[c] <= heights[c]);
                assert!(after[c] >= 12.0 - 3.0 - 1e-9);
            } else {
                assert!(after[c] >= heights[c], "nothing outside is lowered");
            }
        }
    }
    // The middle is the deepest, near the level less the depth.
    assert!(after[11 * W + 23] < 9.5 || after[12 * W + 24] < 9.5);
    // The ring just outside is raised to the level, and a bank falls away a
    // voxel a voxel after that.
    let ring = heights[12 * W + 19];
    assert_eq!(after[12 * W + 19], if ring > 12.0 { ring } else { 12.0 });
    assert_eq!(after[12 * W + 17], 10.5);
    assert_eq!(after[12 * W + 16], heights[12 * W + 16]);
}

#[test]
fn a_default_lake_guide_leaves_lower_ground_outside_its_outline_unchanged() {
    let mut heights = vec![20.0; W * H];
    let outside = 12 * W + 19;
    heights[outside] = 10.0;
    let outline = square(20.0, 8.0, 8.0);
    let (after, _) = carved(&heights, &[lake_of(1, &outline, 3.0, None)]);
    assert_eq!(after[outside], 10.0);
    assert_eq!(after[12 * W + 23], 17.0);
    let (after, _) = carved(&heights, &[lake_of(1, &outline, 3.0, Some(20.0))]);
    assert_eq!(after[outside], 20.0);
}

#[test]
fn a_path_still_carves_with_its_last_floor_after_leaving_the_rectangle() {
    let heights = vec![20.0; W * H];
    let path = path_of(1, &[(2.5, 6.5), (-0.5, 6.5), (-0.5, 12.5)], 4.0, 4.0, 0.0);
    let (after, _) = carved(&heights, &[path]);
    // The sample at (-0.5, 12.5) is one voxel from this column centre.
    assert_eq!(after[12 * W], 17.0);
}

#[test]
fn the_pass_can_cancel_while_reading_a_long_lake_outline() {
    let heights = vec![20.0; W * H];
    let guides = [lake_of(1, &square(100.0, 100.0, 30_000.0), 3.0, None)];
    let mut checks = 0;
    let mut completed = 0;
    let solved = rivers::work_out(
        PassInput {
            size: [W, H],
            origin: [0, 0],
            surface: &steps(&heights),
            sea_level: -50.0,
            fill_sea: None,
            water: &water(),
            guides: &guides,
        },
        &mut || {
            checks += 1;
            checks < 4
        },
        &mut || completed += 1,
    );
    assert!(solved.is_none());
    assert_eq!(completed, 0);
}

#[test]
fn a_lake_guides_depression_is_a_lake_even_smaller_than_the_lake_min_area() {
    let heights = slope_world();
    // 4 × 4 columns, far below the 64 of lake min area, 3 deep.
    let guides = [lake_of(1, &square(24.0, 6.0, 4.0), 3.0, Some(14.0))];
    let solved = solve_guided(&heights, &guides);
    let inside = 7 * W + 25;
    assert_eq!(solved.water.kind[inside], LAKE);
    assert!(solved.water.level[inside] > 0);
    // Without it, the same ground holds no lake.
    let plain = solve_guided(&heights, &[]);
    assert_ne!(plain.water.kind[inside], LAKE);
}

#[test]
fn a_path_through_a_lake_guides_bank_lowers_the_lake_to_the_paths_floor() {
    let heights = vec![20.0; W * H];
    let lake = lake_of(1, &square(14.0, 8.0, 12.0), 3.0, Some(25.0));
    let level_of = |solved: &Solved| {
        let at = 14 * W + 20;
        assert_eq!(solved.water.kind[at], LAKE);
        solved.water.level[at]
    };
    let held = level_of(&solve_guided(&heights, std::slice::from_ref(&lake)));
    assert_eq!(held, 25 * 256);
    // A path from the middle of the lake out through its bank, to the edge.
    let path = path_of(2, &[(20.5, 14.5), (43.5, 14.5)], 3.0, 2.0, 0.0);
    let drained = solve_guided(&heights, &[lake.clone(), path.clone()]);
    let at = 14 * W + 20;
    assert!(
        drained.water.kind[at] != LAKE || drained.water.level[at] < held,
        "the lake drops"
    );
    // Order matters not between lists: lakes carve first whichever is first.
    let swapped = solve_guided(&heights, &[path, lake]);
    assert_eq!(swapped, drained);
}

#[test]
fn guides_carve_lakes_then_paths_each_in_the_lists_order() {
    let heights = hill_world();
    let a = lake_of(1, &square(5.0, 5.0, 6.0), 2.0, Some(8.0));
    let b = lake_of(2, &square(8.0, 8.0, 6.0), 2.0, Some(9.0));
    let p = path_of(3, &[(2.5, 9.5), (30.5, 9.5)], 3.0, 1.0, 0.0);
    let (one, _) = carved(&heights, &[a.clone(), b.clone(), p.clone()]);
    let (two, _) = carved(&heights, &[p.clone(), a.clone(), b.clone()]);
    assert_eq!(one, two);
    let (three, _) = carved(&heights, &[b, a, p]);
    assert_ne!(one, three, "two lakes carve in the list's order");
}

#[test]
fn the_guides_leave_the_pass_the_same_bits_whatever_the_threads() {
    let all = std::thread::available_parallelism().map_or(4, usize::from);
    let guides = vec![
        source(1, 10.5, 10.5, 300.0),
        path_of(2, &[(40.5, 5.5), (0.5, 5.5)], 3.0, 2.0, 100.0),
        lake_of(3, &square(-10.0, -10.0, 8.0), 2.0, None),
    ];
    let mut settings = small(true);
    settings.water_guides = guides;
    let one = run(settings.clone(), 1, None);
    for threads in [2, all] {
        let other = run(settings.clone(), threads, None);
        assert_eq!(
            other.kept_results(),
            one.kept_results(),
            "{threads} threads"
        );
        assert_eq!(other.columns(), one.columns());
    }
    let plain = run(small(true), 1, None);
    assert_ne!(plain.kept_results(), one.kept_results());
}

#[test]
fn golden_fixtures_hold_the_bits_of_the_surface_and_the_pass_with_guides() {
    let mut entries = golden::Entries::default();
    let slope = slope_world();
    let hill = hill_world();
    let outline = square(20.0, 8.0, 8.0);
    let default_level = guide::default_level(
        &outline.iter().map(|&(x, z)| at(x, z)).collect::<Vec<_>>(),
        [W, H],
        [0, 0],
        &slope,
    )
    .unwrap();
    let cases: Vec<(&str, &[f64], Vec<WaterGuide>)> = vec![
        (
            "a source on a slope",
            &slope,
            vec![source(1, 30.5, 6.5, 500.0)],
        ),
        (
            "a path across a hill",
            &hill,
            vec![path_of(2, &[(40.5, 16.5), (3.5, 16.5)], 4.0, 1.5, 150.0)],
        ),
        (
            "a lake guide at its default level",
            &slope,
            vec![lake_of(3, &outline, 3.0, None)],
        ),
        (
            "a lake guide above it",
            &slope,
            vec![lake_of(4, &outline, 3.0, Some(default_level + 4.0))],
        ),
    ];
    for (name, heights, guides) in cases {
        let (after, guided) = carved(heights, &guides);
        entries.numbers(format!("{name}: the surface the guides leave"), after);
        entries.integers(
            format!("{name}: the columns inside a lake guide"),
            guided.inside.iter().map(|&inside| u64::from(inside)),
        );
        entries.numbers(
            format!("{name}: the flow they add"),
            guided.added.iter().flat_map(|&(c, a)| [c as f64, a]),
        );
        let solved = solve_guided(heights, &guides);
        planes(&mut entries, name, &solved);
        entries.integers(
            format!("{name}: the river columns"),
            solved.water.rivers.iter().map(|&column| column as u64),
        );
    }
    entries.numbers("a lake guide's default level", [default_level]);
    golden::fixture!("water_guides").check(&entries);
}

// What the columns hold of the pass's water, at every LOD level.

use std::collections::BTreeMap;

use bvw_world_file::precomputed_terrain::column_planes::{BuiltInPlane, PlaneName};
use bvw_world_file::precomputed_terrain::hint_bounds::BoundsPlane;
use glam::UVec2;

/// What a cell of the columns holds of the water.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    surface: i32,
    slope: i32,
    distance: i32,
    kind: i32,
    level: Option<i32>,
    flow: i32,
    shield: Option<[i32; 2]>,
}

/// Returns every cell of every region of `terrain` at `level`, by minimum
/// corner, with its river offset.
fn cells_at(
    terrain: &PrecomputedTerrain,
    level: u8,
) -> BTreeMap<[i64; 2], (Held, [i32; 2])> {
    let mut cells = BTreeMap::new();
    for (key, _) in terrain
        .columns()
        .iter()
        .filter(|(key, _)| key.level == level)
    {
        let planes = terrain
            .decode(*key)
            .expect("the region is listed")
            .expect("the region decodes");
        let value = |name: BuiltInPlane, at: UVec2| {
            planes
                .plane(&PlaneName::BuiltIn(name))
                .expect("a plane")
                .value(at)
        };
        for j in 0..EDGE {
            for i in 0..EDGE {
                let at = UVec2::new(i, j);
                let corner = [
                    i64::from(key.position.x) * i64::from(EDGE) + (i64::from(i) << level),
                    i64::from(key.position.y) * i64::from(EDGE) + (i64::from(j) << level),
                ];
                let present = |name| value(name, at).expect("a value");
                let held = Held {
                    surface: present(BuiltInPlane::Surface),
                    slope: present(BuiltInPlane::Slope),
                    distance: present(BuiltInPlane::DistanceToWater),
                    kind: present(BuiltInPlane::WaterKind),
                    level: value(BuiltInPlane::WaterLevel, at),
                    flow: present(BuiltInPlane::Flow),
                    shield: value(BuiltInPlane::CaveShieldFrom, at)
                        .zip(value(BuiltInPlane::CaveShieldTo, at))
                        .map(|(from, to)| [from, to]),
                };
                let offset = [
                    present(BuiltInPlane::RiverOffsetX),
                    present(BuiltInPlane::RiverOffsetZ),
                ];
                cells.insert(corner, (held, offset));
            }
        }
    }
    cells
}

/// The rectangle of the hills the water tests run over.
const FROM: [i64; 2] = [-50, -30];
const TO: [i64; 2] = [50, 40];

fn inside(column: [i64; 2]) -> bool {
    (0..2).all(|axis| FROM[axis] <= column[axis] && column[axis] < TO[axis])
}

fn wet_river(held: &Held) -> bool {
    held.distance == 0 && held.kind == 3
}

#[test]
fn the_columns_hold_the_passs_water_and_each_coarse_cell_its_corners_or_its_rivers() {
    let terrain = run(small(false), 2, None);
    let level_zero = cells_at(&terrain, 0);
    let wet = level_zero
        .values()
        .filter(|(held, _)| held.distance == 0)
        .count();
    let rivers = level_zero
        .values()
        .filter(|(held, _)| wet_river(held))
        .count();
    let kinds: Vec<i32> = (1..=3)
        .map(|kind| {
            level_zero
                .values()
                .filter(|(held, _)| held.kind == kind && held.distance == 0)
                .count() as i32
        })
        .collect();
    assert!(
        wet > 100 && rivers > 5,
        "wet {wet}, rivers {rivers}, kinds {kinds:?}"
    );
    assert!(kinds.iter().all(|count| *count > 0), "{kinds:?}");
    assert!(
        level_zero.values().any(|(held, _)| held.shield.is_some()),
        "the cave shield"
    );
    for (held, offset) in level_zero.values() {
        assert_eq!(*offset, [0, 0], "level 0");
        // The planes are as the kept values say.
        if held.distance > 24 {
            assert_eq!((held.kind, held.level), (0, None), "beyond the cap");
        }
    }
    let mut taken = 0;
    for level in 1..=5u8 {
        let stride = 1i64 << level;
        let cells = cells_at(&terrain, level);
        for (corner, (held, offset)) in &cells {
            if !inside(*corner) {
                continue;
            }
            // The river column of the footprint with the most flow, ties to
            // the lowest z and then x.
            let mut best: Option<([i64; 2], i32)> = None;
            for z in corner[1]..corner[1] + stride {
                for x in corner[0]..corner[0] + stride {
                    let Some((column, _)) = level_zero.get(&[x, z]) else {
                        continue;
                    };
                    if wet_river(column)
                        && best.is_none_or(|(_, flow)| column.flow > flow)
                    {
                        best = Some(([x, z], column.flow));
                    }
                }
            }
            let (source, expected) = match best {
                Some((column, _)) => (
                    column,
                    [0, 1].map(|axis| (column[axis] - corner[axis]) as i32),
                ),
                None => (*corner, [0, 0]),
            };
            assert_eq!(*offset, expected, "level {level}, the cell at {corner:?}");
            assert_eq!(
                *held, level_zero[&source].0,
                "level {level}, the cell at {corner:?}"
            );
            taken += usize::from(best.is_some());
        }
    }
    assert!(taken > 10, "cells a river runs through: {taken}");
}

/// The hint bounds' water tops are exact over each footprint, rounded
/// outward, and empty where every column is dry, or any is, for the lowest.
#[test]
fn the_stored_hint_bounds_carry_exact_water_tops() {
    for fill in [Fill::Floor, Fill::None] {
        let mut settings = small(false);
        settings.fill = fill;
        let terrain = run(settings, 2, None);
        let level_zero = cells_at(&terrain, 0);
        let bounds = terrain
            .decode_hint_bounds()
            .expect("a run gives hint bounds")
            .expect("they decode");
        let mut some_water = 0;
        for (level, stored) in bounds.levels().iter().enumerate().take(6) {
            let span = 32i64 << level;
            let counts = stored.counts();
            for j in 0..counts.y {
                for i in 0..counts.x {
                    let at = UVec2::new(i, j);
                    let first = [
                        (i64::from(stored.first().x) + i64::from(i)) * span,
                        (i64::from(stored.first().y) + i64::from(j)) * span,
                    ];
                    let mut highest: Option<i32> = None;
                    let mut lowest: Option<i32> = None;
                    let mut any_dry = false;
                    for z in first[1]..first[1] + span {
                        for x in first[0]..first[0] + span {
                            match level_zero.get(&[x, z]) {
                                Some((held, _)) if held.distance == 0 => {
                                    let w =
                                        held.level.expect("a wet column has its level");
                                    highest = highest.max(Some(w));
                                    lowest = Some(lowest.map_or(w, |l: i32| l.min(w)));
                                }
                                _ => any_dry = true,
                            }
                        }
                    }
                    // Beyond the rectangle the floor lies below the sea
                    // level: the fill is dry or the sea, never both here.
                    let value = |name| stored.plane(name).and_then(|p| p.value(at));
                    let up = |steps: i32| -(-i64::from(steps)).div_euclid(256) as i32;
                    let down = |steps: i32| i64::from(steps).div_euclid(256) as i32;
                    let all_inside = (0..2).all(|axis| {
                        FROM[axis] <= first[axis] && first[axis] + span <= TO[axis]
                    });
                    if all_inside {
                        assert_eq!(
                            value(BoundsPlane::HighestWaterTop),
                            highest.map(up),
                            "highest, level {level} at {first:?}"
                        );
                        assert_eq!(
                            value(BoundsPlane::LowestWaterTop),
                            (!any_dry).then(|| lowest.map(down)).flatten(),
                            "lowest, level {level} at {first:?}"
                        );
                    } else {
                        // Across the edge: never short of the columns within.
                        if let Some(highest) = highest {
                            assert!(
                                value(BoundsPlane::HighestWaterTop) >= Some(up(highest))
                            );
                        }
                        if let (Some(stored), Some(lowest)) =
                            (value(BoundsPlane::LowestWaterTop), lowest)
                        {
                            assert!(stored <= down(lowest));
                        }
                    }
                    some_water += usize::from(highest.is_some());
                }
            }
        }
        assert!(some_water > 4, "{fill:?}");
    }
}

/// A base top never lies above the highest water voxel of a wet column.
#[test]
fn a_wet_columns_base_top_lies_at_or_below_its_highest_water_voxel() {
    let settings = small(false);
    let terrain = run(settings.clone(), 2, None);
    let level_zero = cells_at(&terrain, 0);
    let materials = bvw_terrain_core::materials::Materials::new(&settings);
    let mut checked = 0;
    for (held, _) in level_zero.values().filter(|(held, _)| held.distance == 0) {
        let kept = bvw_terrain_core::column::KeptColumn {
            surface: held.surface,
            slope: held.slope,
            distance_to_water: held.distance,
            nearest_water: Some(bvw_terrain_core::settings::WaterKind::Lake),
            water_level: held.level,
            flow: held.flow,
            cave_shield: held.shield,
            river_offset: [0, 0],
        };
        let column = materials.column(&kept, &[]);
        let voxel = kept.highest_water_voxel().expect("wet");
        assert!(materials.base_top(column.view()) <= f64::from(voxel));
        checked += 1;
    }
    assert!(checked > 100);
}

// Its min/max pyramid and the change's gradient, for the editor's live
// columns.

#[test]
fn the_pyramids_bounds_contain_the_exact_extremes_over_any_box() {
    let surface = steps(&world());
    let solved = solve(&surface, &water(), None);
    let pyramid = rivers::Pyramid::build([0, 0], [W, H], &surface, &solved);
    let after: Vec<i64> = (0..W * H)
        .map(|i| i64::from(surface[i]) + i64::from(solved.change[i]))
        .collect();
    let step = fixed::HEIGHT;
    let mut tight = 0;
    let mut boxes = 0;
    for (a, b) in [(0usize, 0usize), (3, 5), (7, 2), (20, 9)] {
        for (w, h) in [(1usize, 1usize), (2, 3), (5, 5), (9, 4), (17, 17), (44, 32)] {
            let least = [a as i64, b as i64];
            let most = [(a + w - 1).min(W - 1) as i64, (b + h - 1).min(H - 1) as i64];
            let bounds = pyramid.bounds(least, most).expect("the box holds columns");
            boxes += 1;
            let mut exact_change = (i32::MAX, i32::MIN);
            let (mut depth, mut distance, mut flow) = (
                (i64::MAX, i64::MIN),
                (i32::MAX, i32::MIN),
                (i32::MAX, i32::MIN),
            );
            let mut levels: Option<(i32, i32)> = None;
            let mut fresh: Option<(i64, i64)> = None;
            let mut above: Option<(i64, i64)> = None;
            let mut any_dry = false;
            for z in least[1] as usize..=most[1] as usize {
                for x in least[0] as usize..=most[0] as usize {
                    let i = z * W + x;
                    exact_change = (
                        exact_change.0.min(solved.change[i]),
                        exact_change.1.max(solved.change[i]),
                    );
                    let wet = solved.water.distance[i] == 0;
                    let level = solved.water.level[i];
                    let d = if wet { i64::from(level) - after[i] } else { 0 };
                    depth = (depth.0.min(d), depth.1.max(d));
                    distance = (
                        distance.0.min(solved.water.distance[i]),
                        distance.1.max(solved.water.distance[i]),
                    );
                    flow = (
                        flow.0.min(solved.water.flow[i]),
                        flow.1.max(solved.water.flow[i]),
                    );
                    if wet {
                        levels = Some(levels.map_or((level, level), |l| {
                            (l.0.min(level), l.1.max(level))
                        }));
                        if matches!(solved.water.kind[i], LAKE | RIVER) {
                            fresh =
                                Some(fresh.map_or((d, d), |f| (f.0.min(d), f.1.max(d))));
                        }
                    } else {
                        any_dry = true;
                    }
                    if level != NO_WATER && solved.water.distance[i] <= 24 {
                        let h = after[i] - i64::from(level);
                        above = Some(above.map_or((h, h), |f| (f.0.min(h), f.1.max(h))));
                    }
                }
            }
            let holds = |bound: bvw_terrain_core::Bound, least: f64, most: f64| {
                bound.least <= least && most <= bound.most
            };
            assert!(holds(
                bounds.change,
                f64::from(exact_change.0) * step,
                f64::from(exact_change.1) * step
            ));
            assert!(holds(
                bounds.water_depth,
                depth.0 as f64 * step,
                depth.1 as f64 * step
            ));
            assert!(holds(
                bounds.distance_to_water,
                fixed::distance_to_water(distance.0),
                fixed::distance_to_water(distance.1)
            ));
            assert!(holds(bounds.flow, f64::from(flow.0), f64::from(flow.1)));
            if let Some((least, most)) = levels {
                let b = bounds.water_levels.expect("a wet column");
                assert!(holds(b, f64::from(least) * step, f64::from(most) * step));
            }
            if any_dry {
                assert!(bounds.any_dry);
            }
            if levels.is_none() {
                // Every column of the box dry: no water in its bounds
                // unless the box spreads beyond.
                tight += usize::from(bounds.water_levels.is_none());
            }
            if let Some((least, most)) = fresh {
                let b = bounds.fresh_depth.expect("fresh water");
                assert!(holds(b, least as f64 * step, most as f64 * step));
            }
            if let Some((least, most)) = above {
                let b = bounds.height_above_water.expect("a height above water");
                assert!(holds(b, least as f64 * step, most as f64 * step));
            }
        }
    }
    assert!(boxes > 20 && tight > 0, "{boxes} boxes, {tight} dry");
    // A box outside the rectangle holds nothing.
    assert!(pyramid.bounds([100, 100], [120, 120]).is_none());
}

#[test]
fn the_change_has_a_gradient_by_central_differences_and_is_0_beyond_the_rectangle() {
    let steps_ = Arc::new(vec![0, 256, 1024, 0, 512, 0, -256, 0, 0]);
    let change = rivers::Change::new([10, 20], [3, 3], steps_);
    assert_eq!(change.at([11, 20]), 256);
    assert_eq!(change.at([9, 20]), 0);
    assert_eq!(change.at([13, 22]), 0);
    // Along x at (11, 20): (1024 − 0) / 2 steps, a voxel is 256 of them.
    assert_eq!(
        change.gradient([11, 20]),
        [2.0, f64::from(change.at([11, 21])) / 512.0]
    );
    // At the edge, the column beyond reads 0.
    assert_eq!(change.gradient([10, 20])[0], 0.5);
}

#[test]
fn a_reopened_result_with_the_same_water_recomputes_nothing_and_a_new_cell_reads_the_stored_water()
 {
    let settings = small(true);
    let previous = run(settings.clone(), 2, None);
    // Put together from its stored parts, as a reopened file gives it: the
    // kept result holds the change alone.
    let stored = stored_from(&previous, &settings);
    let again = run(settings.clone(), 2, Some(&stored));
    assert!(again.work().is_none(), "{:?}", again.work());
    assert_eq!(again.columns(), previous.columns());
    // A noise field that a rule follows starts to be kept: every region is
    // worked out again, reading the water the stored columns hold, so the
    // pass doesn't run.
    let mut followed = settings.clone();
    followed.soil_layers = vec![stacks::soil_layer(
        3,
        stacks::GRASS,
        over(key(HILLS), &[(-1.0, 0.0), (1.0, 2.0)]),
    )];
    let terrain = run(followed.clone(), 2, Some(&stored));
    let whole = run(followed, 2, None);
    assert_eq!(terrain.work().passes, 0);
    assert_eq!(terrain.work().regions, terrain.columns().len());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
}

/// Returns `finished` put together from its stored parts, as a reopened
/// file gives it.
fn stored_from(
    finished: &PrecomputedTerrain,
    settings: &TerrainSettings,
) -> PrecomputedTerrain {
    stored_with(finished, input(settings.clone()))
}

/// Returns `finished` put together from its stored parts, made from
/// `input`.
fn stored_with(finished: &PrecomputedTerrain, input: Input) -> PrecomputedTerrain {
    let stored = StoredParts {
        columns: Some(StoredColumns {
            attributes: finished.columns_attributes().unwrap(),
            parts: finished.columns().to_vec(),
        }),
        hint_bounds: Some(StoredHintBounds {
            attributes: finished.hint_bounds_attributes().unwrap(),
            part: finished.hint_bounds().unwrap().clone(),
        }),
        kept_results: finished
            .kept_results()
            .iter()
            .map(|kept| StoredKeptResult {
                name: kept.name().to_owned(),
                made_by: kept.made_by().to_owned(),
                part: kept.object().clone(),
            })
            .collect(),
    };
    PrecomputedTerrain::from_stored(&input, stored).expect("the parts fit")
}

// The spreads of the water inputs.

use bvw_terrain_core::spread::{SPREAD_BINS, Spread};
use bvw_terrain_core::surface::Sampled;

fn kept_of(held: &Held) -> bvw_terrain_core::column::KeptColumn {
    use bvw_terrain_core::settings::WaterKind;
    bvw_terrain_core::column::KeptColumn {
        surface: held.surface,
        slope: held.slope,
        distance_to_water: held.distance,
        nearest_water: match held.kind {
            1 => Some(WaterKind::Sea),
            2 => Some(WaterKind::Lake),
            3 => Some(WaterKind::River),
            _ => None,
        },
        water_level: held.level,
        flow: held.flow,
        cave_shield: held.shield,
        river_offset: [0, 0],
    }
}

/// Returns the four water inputs' spreads over the grid of `settings`, read
/// from `terrain`'s level-0 columns.
fn water_spreads(
    settings: &TerrainSettings,
    terrain: &PrecomputedTerrain,
) -> Vec<(Sampled, Spread)> {
    let surface = Surface::new(settings);
    let level_zero = cells_at(terrain, 0);
    [
        Sampled::WaterDepth,
        Sampled::DistanceToWater,
        Sampled::HeightAboveWater,
        Sampled::Flow,
    ]
    .into_iter()
    .map(|sampled| {
        let samples: Vec<f64> = surface
            .grid()
            .samples()
            .filter_map(|column| sampled.of_kept(&kept_of(&level_zero[&column].0)))
            .collect();
        let spread = surface
            .spread_of(&sampled, samples)
            .expect("a built-in input");
        (sampled, spread)
    })
    .collect()
}

#[test]
fn the_water_inputs_spreads_have_the_ranges_graphs_draw() {
    let settings = small(false);
    let terrain = run(settings.clone(), 2, None);
    let spreads = water_spreads(&settings, &terrain);
    let [depth, distance, above, flow] = [0, 1, 2, 3].map(|at| &spreads[at].1);
    assert_eq!(depth.range.least, 0.0);
    assert!(depth.range.most >= 1.0);
    assert_eq!(
        distance.range,
        bvw_terrain_core::Bound {
            least: 0.0,
            most: 25.0 / 3.0
        }
    );
    assert!(above.range.least < above.range.most);
    assert_eq!(flow.range.least, 1.0);
    assert!(flow.range.most >= 2.0);
    // Flow's bins are equal on a logarithmic axis, and a flow of 0 counts in
    // the first.
    assert_eq!(flow.bins.iter().sum::<u32>(), flow.count);
    assert!(flow.bins[0] > 0 && flow.bins[SPREAD_BINS - 1] > 0);
    assert_eq!(above.bins.iter().sum::<u32>(), above.count);
    // Marks are by rank.
    assert!(flow.marks[0] <= flow.marks[1]);
    // The log axis: a sample at the 24th bin's start lands in the 24th.
    let range = bvw_terrain_core::Bound {
        least: 1.0,
        most: 65_536.0,
    };
    let middle = Spread::of_logarithmic(range, vec![0.0, 255.9, 256.1, 65_536.0]);
    assert_eq!(middle.bins[0], 1);
    assert_eq!(middle.bins[23], 1);
    assert_eq!(middle.bins[24], 1);
    assert_eq!(middle.bins[47], 1);
    // A dry terrain, or one whose water is disabled: all 0, all beyond the
    // cap.
    let mut dry = settings.clone();
    dry.water.enabled = false;
    let surface = Surface::new(&dry);
    for (sampled, value) in [
        (Sampled::WaterDepth, 0.0),
        (Sampled::Flow, 0.0),
        (Sampled::DistanceToWater, 25.0 / 3.0),
    ] {
        let spread = surface.spread(&sampled).expect("a built-in input");
        assert!(spread.count > 0);
        assert_eq!(spread.marks, [value, value]);
    }
    let spread = surface
        .spread(&Sampled::HeightAboveWater)
        .expect("an input");
    assert_eq!(spread.count, 0);
}

#[test]
fn the_water_inputs_spreads_are_golden() {
    let settings = small(false);
    let terrain = run(settings.clone(), 2, None);
    let mut entries = golden::Entries::default();
    for (sampled, spread) in water_spreads(&settings, &terrain) {
        let name = format!("{sampled:?}");
        entries.numbers(
            format!("{name}: the range and marks"),
            [
                spread.range.least,
                spread.range.most,
                spread.marks[0],
                spread.marks[1],
            ]
            .into_iter()
            .map(|v| if v.is_nan() { -1.0 } else { v }),
        );
        entries.integers(
            format!("{name}: the bins and count"),
            spread
                .bins
                .iter()
                .map(|b| u64::from(*b))
                .chain([u64::from(spread.count)]),
        );
    }
    golden::fixture!("spreads_water").check(&entries);
}
