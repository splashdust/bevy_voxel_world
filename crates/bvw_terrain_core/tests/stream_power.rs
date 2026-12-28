//! An erosion step's stream power: its grid of nodes, its solver, the
//! change it leaves and how columns read and bound it, its stage in the
//! terrain precompute with its rerun rule, its kept result, and its golden
//! fixtures.

#![cfg(feature = "precompute")]

mod common;
mod golden;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_terrain_core::Jet2;
use bvw_terrain_core::noise::ColumnBox;
#[cfg(not(target_arch = "wasm32"))]
use bvw_terrain_core::precompute::StageProgress;
use bvw_terrain_core::precompute::{
    Input, Object, Options, PrecomputedTerrain, Stage, StageResult, StoredColumns,
    StoredHintBounds, StoredKeptResult, StoredParts, precompute, reach,
};
use bvw_terrain_core::settings::{
    Blend, Rectangle, SoilLayer, StackEntry, StackEntryKind, StreamPower, Style,
    TerrainSettings,
};
use bvw_terrain_core::stream_power::{Change, NodeGrid, Solved, Solver, solve};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{MADE_BY, Setting};
use bvw_world_file::Compression;
use bvw_world_file::painted_maps::ValueCells;
use bvw_world_file::part_index::ColumnsKey;

use noise::{field, key, over};

/// The region edge of the tests: the least a world file allows, so that a
/// small rectangle is a few regions wide.
const EDGE: u32 = 32;

/// The erosion steps' keys.
const LOWER: u128 = 901;
const UPPER: u128 = 902;

/// The hills' noise field's key number, and the erodibility's.
const HILLS: u128 = 801;
const SOFT: u128 = 802;

/// Returns settings for a short stream power run on every target.
fn power() -> StreamPower {
    StreamPower {
        enabled: true,
        node_spacing: 8.0,
        erodibility: 0.006.into(),
        area_exponent: 0.5,
        time_step: 1.0,
        steps: 60,
        diffusivity: 2.0,
        uplift: 0.0,
        other_fields: Default::default(),
    }
}

/// Returns an erosion step keyed `number` with stream power `power` and
/// the gully filter off.
fn erosion(number: u128, power: StreamPower) -> StackEntry {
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
    step.stream_power = power;
    step.gully_filter.enabled = false;
    step.gully_filter.strength = 12.0.into();
    step.gully_filter.weight = 0.5.into();
    step.gully_filter.detail = 1.5.into();
    entry
}

/// Returns the stream power of the erosion step keyed `number` in
/// `settings`, to change it.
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

/// Returns hills from −20 to 60 over the base height 0, the sea level at
/// 0, eroded by one erosion step, keyed [`LOWER`], with stream power
/// `power`, over the rectangle from `from` to `to`.
fn hills(from: [i64; 2], to: [i64; 2], power: StreamPower) -> TerrainSettings {
    let mut hills = field(HILLS, 7, Style::Fbm);
    hills.feature_size = 96.0;
    hills.octaves = 3;
    let mut soft = field(SOFT, 8, Style::Fbm);
    soft.feature_size = 40.0;
    let stack = vec![
        stacks::layer(
            11,
            Blend::Add,
            over(hills.key, &[(-1.0, -20.0), (1.0, 60.0)]),
            1.0.into(),
            0.0.into(),
        ),
        erosion(LOWER, power),
    ];
    let mut settings = stacks::plain(0.0, stack, from, to);
    settings.noise_fields = vec![hills, soft];
    settings.sea_level = 0.0;
    // The rivers and lakes pass has its own tests.
    settings.water.enabled = false;
    settings
}

/// Returns hills over a small rectangle, 11 × 8 nodes at a spacing of 8,
/// not aligned to regions and across the origin.
fn small(power: StreamPower) -> TerrainSettings {
    hills([-40, -24], [40, 32], power)
}

/// Returns the hills with a noise layer added on top, keyed 13, and a
/// second erosion step, keyed [`UPPER`], between the two: the stack is the
/// hills, the lower step, a noise layer keyed 12, the upper step and the
/// layer on top.
fn two_steps() -> TerrainSettings {
    let mut settings = hills([-40, -20], [70, 50], power());
    let ridge = over(key(HILLS), &[(-1.0, 0.0), (0.5, 0.0), (1.0, 25.0)]);
    settings
        .stack
        .push(stacks::layer(12, Blend::Add, ridge, 1.0.into(), 0.0.into()));
    settings.stack.push(erosion(UPPER, power()));
    settings.stack.push(stacks::layer(
        13,
        Blend::Add,
        3.0.into(),
        1.0.into(),
        0.0.into(),
    ));
    settings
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

/// Returns the name of the kept result of the erosion step keyed `number`.
fn name(number: u128) -> String {
    format!("stream-power:{}", key(number))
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

/// Returns the change the erosion step keyed `number` keeps in `terrain`.
fn change_of(terrain: &PrecomputedTerrain, number: u128) -> Change {
    Change::decode(&part(terrain, &name(number))[32..]).expect("the change decodes")
}

/// Returns the grid of the erosion step keyed `number` in `settings`.
fn grid_of(settings: &TerrainSettings, number: u128) -> NodeGrid {
    Surface::new(settings)
        .stream_power_grid(key(number))
        .expect("the step has stream power on")
}

/// Returns the surface of `settings` with the change each erosion step's
/// stream power keeps in `terrain`.
fn eroded(settings: &TerrainSettings, terrain: &PrecomputedTerrain) -> Surface {
    let mut surface = Surface::new(settings);
    for number in [LOWER, UPPER] {
        if terrain.kept_result(&name(number)).is_some() {
            assert!(
                surface
                    .set_stream_power(key(number), Arc::new(change_of(terrain, number)))
            );
        }
    }
    surface
}

/// Returns each node's starting height and erodibility, worked out as the
/// pass works them out, below the erosion step keyed `number` of
/// `surface`.
fn sampled(
    surface: &Surface,
    settings: &TerrainSettings,
    number: u128,
) -> (Vec<f64>, Vec<f64>) {
    let grid = grid_of(settings, number);
    let [nx, nz] = grid.counts();
    let erodibility = power_of(&mut settings.clone(), number).erodibility.clone();
    let mut heights = Vec::new();
    let mut ks = Vec::new();
    for b in 0..nz {
        for a in 0..nx {
            let (height, k) = surface
                .below_step(key(number), grid.column([a, b]), &erodibility)
                .unwrap();
            heights.push(height);
            ks.push(k);
        }
    }
    (heights, ks)
}

/// Solves stream power over `starting` heights on `grid` with `power`,
/// each node's erodibility `ks`, and the sea level `sea`.
fn solved(
    grid: &NodeGrid,
    power: &StreamPower,
    ks: &[f64],
    sea: f64,
    starting: &[f64],
) -> Solved {
    let solver = Solver {
        grid,
        settings: power,
        erodibility: ks,
        sea_level: sea,
    };
    solve(solver, starting, &mut || true, &mut || {}).expect("it isn't cancelled")
}

// The node grid.

#[test]
fn the_reference_worlds_4096_voxels_at_spacing_8_give_513_by_513_nodes() {
    let rectangle = stacks::rectangle([-2048, -2048], [2048, 2048]);
    let grid = NodeGrid::new(&rectangle, 8.0);
    assert_eq!(grid.counts(), [513, 513]);
    assert_eq!(grid.column([0, 0]), [-2048, -2048]);
    assert_eq!(grid.column([1, 2]), [-2040, -2032]);
    assert_eq!(grid.column([512, 512]), [2048, 2048]);
}

#[test]
fn nodes_are_anchored_to_the_rectangle_and_cover_it() {
    let grid = NodeGrid::new(&stacks::rectangle([-37, 5], [30, 6]), 8.0);
    // ceil(67 / 8) + 1 and ceil(1 / 8) + 1.
    assert_eq!(grid.counts(), [10, 2]);
    assert_eq!(grid.column([9, 1]), [-37 + 72, 13]);
    assert_eq!(grid.coordinates([-37, 5]), [0.0, 0.0]);
    assert_eq!(grid.coordinates([-33, 9]), [0.5, 0.5]);
}

#[test]
fn a_nodes_starting_height_is_the_surface_below_its_step_before_the_fill_margin() {
    let mut settings = small(power());
    settings.fill_margin = 30.0;
    // A noise layer above the step changes nothing the step reads.
    settings.stack.push(stacks::layer(
        14,
        Blend::Add,
        100.0.into(),
        1.0.into(),
        0.0.into(),
    ));
    let surface = Surface::new(&settings);
    let mut below = small(power());
    below.stack.retain(|entry| entry.key != key(LOWER));
    below.fill_margin = 0.0;
    let below = Surface::new(&below);
    let grid = grid_of(&settings, LOWER);
    for node in [[0, 0], [3, 2], [10, 7], [5, 7]] {
        let column = grid.column(node);
        let (height, k) = surface
            .below_step(key(LOWER), column, &0.006.into())
            .unwrap();
        assert_eq!(k, 0.006);
        let expected = match below.column(column) {
            Some(values) => values.surface.value,
            // Beyond the rectangle, the stack is worked out all the same.
            None => {
                surface
                    .below_step(key(LOWER), column, &0.0.into())
                    .unwrap()
                    .0
            }
        };
        assert_eq!(height.to_bits(), expected.to_bits(), "at node {node:?}");
    }
}

// The solver's invariants.

/// The solver's cases over small grids: the fixture's settings, run
/// through the precompute, and hand-made heights, solved alone.
struct Case {
    name: &'static str,
    grid: NodeGrid,
    power: StreamPower,
    sea: f64,
    starting: Vec<f64>,
    ks: Vec<f64>,
    /// The change, as the precompute keeps it, where the case runs
    /// through it.
    kept: Option<Change>,
}

/// Returns a surface of hand-made heights over a grid of 13 × 9 nodes: a
/// slope up from the sea along the low x edge, with a pit inland whose
/// floor lies below the sea level, and a rise beyond it.
fn pit_heights(grid: &NodeGrid) -> Vec<f64> {
    let [nx, nz] = grid.counts();
    let mut heights = Vec::new();
    for b in 0..nz {
        for a in 0..nx {
            let (x, z) = (a as f64, b as f64);
            let slope = x * 4.0 - 6.0 + z * 0.75;
            let (dx, dz) = (x - 7.0, z - 4.0);
            let pit = 30.0 - (dx * dx + dz * dz) * 6.0;
            let pit = if pit > 0.0 { pit } else { 0.0 };
            heights.push(slope - pit);
        }
    }
    heights
}

/// Returns the cases solved alone: the sea and an inland pit below its
/// level, and the same with an area exponent other than 0.5.
fn hand_made_cases() -> Vec<Case> {
    let grid = NodeGrid::new(&stacks::rectangle([-50, 20], [46, 84]), 8.0);
    assert_eq!(grid.counts(), [13, 9]);
    let starting = pit_heights(&grid);
    let ks = vec![0.01; grid.len()];
    let mut exponent = power();
    exponent.area_exponent = 0.4;
    vec![
        Case {
            name: "the sea and an inland pit",
            grid,
            power: power(),
            sea: 0.0,
            starting: starting.clone(),
            ks: ks.clone(),
            kept: None,
        },
        Case {
            name: "an area exponent of 0.4",
            grid,
            power: exponent,
            sea: 0.0,
            starting,
            ks,
            kept: None,
        },
    ]
}

/// Returns the cases that run through the precompute, each over the small
/// hills: erodibility over a noise field, uplift, and diffusion at its
/// cap.
fn precomputed_cases() -> Vec<(Case, TerrainSettings)> {
    let mut over_field = power();
    over_field.erodibility = over(key(SOFT), &[(-1.0, 0.002), (1.0, 0.012)]);
    let mut uplift = power();
    uplift.uplift = 0.5;
    let mut capped = power();
    capped.diffusivity = 100.0;
    [
        ("erodibility over a noise field", over_field),
        ("uplift", uplift),
        ("diffusion at its cap", capped),
    ]
    .into_iter()
    .map(|(name, power)| {
        let settings = small(power.clone());
        let surface = Surface::new(&settings);
        let (starting, ks) = sampled(&surface, &settings, LOWER);
        let terrain = run(settings.clone(), 2, None);
        let case = Case {
            name,
            grid: grid_of(&settings, LOWER),
            power,
            sea: settings.sea_level,
            starting,
            ks,
            kept: Some(change_of(&terrain, LOWER)),
        };
        (case, settings)
    })
    .collect()
}

fn every_case() -> Vec<Case> {
    let mut cases = hand_made_cases();
    cases.extend(precomputed_cases().into_iter().map(|(case, _)| case));
    cases
}

#[test]
fn the_precomputes_change_is_the_solvers_over_the_sampled_surface() {
    for case in every_case() {
        let Some(kept) = &case.kept else { continue };
        let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
        let change = Change::between(case.grid.counts(), &case.starting, &solved.heights);
        assert_eq!(&change, kept, "{}", case.name);
    }
}

#[test]
fn outlets_keep_their_heights() {
    for case in every_case() {
        let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
        let [nx, nz] = case.grid.counts();
        let mut inland_outlets = 0;
        for i in 0..case.grid.len() {
            let (a, b) = (i % nx, i / nx);
            let edge = a == 0 || b == 0 || a == nx - 1 || b == nz - 1;
            let at_sea = case.starting[i] <= case.sea;
            assert_eq!(solved.outlets[i], edge || at_sea, "{} at {i}", case.name);
            if solved.outlets[i] {
                assert_eq!(solved.heights[i], case.starting[i], "{} at {i}", case.name);
            }
            inland_outlets += usize::from(at_sea && !edge);
        }
        if case.kept.is_none() {
            assert!(inland_outlets > 0, "{} has an inland outlet", case.name);
        }
    }
}

#[test]
fn every_node_that_isnt_an_outlet_drains_through_its_receivers_to_an_outlet() {
    for case in every_case() {
        let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
        for start in 0..case.grid.len() {
            let mut at = start;
            let mut steps = 0;
            while !solved.outlets[at] {
                at = solved.receivers[at].unwrap_or_else(|| {
                    panic!("{}: node {at} has no receiver", case.name)
                });
                steps += 1;
                assert!(
                    steps <= case.grid.len(),
                    "{}: a cycle from {start}",
                    case.name
                );
            }
        }
    }
}

#[test]
fn the_change_is_the_final_height_less_the_starting_one_rounded_to_a_256th() {
    for case in every_case() {
        let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
        let change = Change::between(case.grid.counts(), &case.starting, &solved.heights);
        let changed = change.steps().iter().filter(|steps| **steps != 0).count();
        assert!(changed > 0, "{} changes somewhere", case.name);
        for ((start, end), steps) in case
            .starting
            .iter()
            .zip(&solved.heights)
            .zip(change.steps())
        {
            let rounded = ((end - start) * 256.0).round();
            assert_eq!(f64::from(*steps), rounded, "{}", case.name);
        }
    }
}

#[test]
fn the_pit_below_the_sea_level_is_an_outlet_and_isnt_filled() {
    let case = hand_made_cases().remove(0);
    let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
    let pit = 4 * 13 + 7;
    assert!(case.starting[pit] < 0.0);
    assert!(solved.outlets[pit]);
    assert_eq!(solved.heights[pit], case.starting[pit]);
}

#[test]
fn uplift_raises_ground_above_the_sea_in_proportion_to_its_height() {
    let case = hand_made_cases().remove(0);
    let mut lifted = case.power.clone();
    lifted.uplift = 1.0;
    lifted.erodibility = 0.0.into();
    lifted.diffusivity = 0.0;
    lifted.steps = 3;
    let ks = vec![0.0; case.grid.len()];
    let solved = solved(&case.grid, &lifted, &ks, case.sea, &case.starting);
    let mut highest = f64::NEG_INFINITY;
    for height in &case.starting {
        if *height > highest {
            highest = *height;
        }
    }
    for i in 0..case.grid.len() {
        let rate = match case.starting[i] > 0.0 {
            true => case.starting[i] / highest,
            false => 0.0,
        };
        let expected = match solved.outlets[i] {
            true => case.starting[i],
            false => case.starting[i] + rate + rate + rate,
        };
        assert!(
            (solved.heights[i] - expected).abs() < 1e-12,
            "at {i}: {} against {expected}",
            solved.heights[i]
        );
    }
}

// Reading the change.

/// Returns a change over `grid` whose nodes hold hashed values, for
/// reading and bounding.
fn rough_change(grid: &NodeGrid) -> Change {
    let steps = (0..grid.len() as u64)
        .map(|i| {
            let mixed = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
            (mixed % 4001) as i32 - 2500
        })
        .collect();
    Change::new(grid.counts(), steps)
}

#[test]
fn a_column_on_a_node_reads_its_change_and_a_column_between_reads_catmull_rom() {
    let grid = NodeGrid::new(&stacks::rectangle([-50, 20], [46, 84]), 8.0);
    let change = rough_change(&grid);
    let [nx, _] = grid.counts();
    let node = |a: usize, b: usize| f64::from(change.steps()[b * nx + a]) / 256.0;
    assert_eq!(change.at(&grid, [-50 + 24, 20 + 16]).value, node(3, 2));
    // Half-way along x on a row of nodes, Catmull-Rom weighs the four
    // nodes −1/16, 9/16, 9/16 and −1/16.
    let half = change.at(&grid, [-50 + 28, 20 + 16]).value;
    let expected =
        (-node(2, 2) + 9.0 * node(3, 2) + 9.0 * node(4, 2) - node(5, 2)) / 16.0;
    assert!((half - expected).abs() < 1e-12, "{half} against {expected}");
    // Past the grid's edge, nodes are the edge's.
    let corner = change.at(&grid, [-50, 20]);
    assert_eq!(corner.value, node(0, 0));
}

#[test]
fn a_columns_gradient_is_the_change_s_own_slope() {
    let grid = NodeGrid::new(&stacks::rectangle([-50, 20], [46, 84]), 8.0);
    let change = rough_change(&grid);
    // Along a row of nodes the change is a cubic between nodes, so a
    // central difference of half a column is close to its derivative.
    for column in [[-45, 25], [-21, 51], [0, 59], [33, 79]] {
        let gradient = change.at(&grid, column).gradient;
        for axis in 0..2 {
            let value = |offset: f64| {
                // Read a fractional column through a finer grid's spacing.
                let fine = NodeGrid::new(&stacks::rectangle([-100, 40], [92, 168]), 16.0);
                let mut at = [column[0] as f64 * 2.0, column[1] as f64 * 2.0];
                at[axis] += offset * 2.0;
                change.at(&fine, [at[0] as i64, at[1] as i64]).value
            };
            let measured = value(0.5) - value(-0.5);
            assert!(
                (gradient[axis] - measured).abs() < 0.05 * (1.0 + measured.abs()),
                "at {column:?} along {axis}: {} against {measured}",
                gradient[axis]
            );
        }
    }
}

/// A small generator of numbers for boxes, the same on every target.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

/// Returns random chunk columns' footprints at levels 0 to 5, around and
/// across `rectangle`.
fn boxes(rectangle: &Rectangle) -> Vec<ColumnBox> {
    let mut numbers = Numbers(0x5EED_1234_5678_9ABC);
    let mut boxes = Vec::new();
    for level in 0..=5u32 {
        let size = 32i64 << level;
        for _ in 0..8 {
            let along = |from: i64, to: i64, numbers: &mut Numbers| {
                let span = (to - from + size) as u64;
                from - size + 1 + numbers.next(span) as i64
            };
            let x = along(rectangle.from.x, rectangle.to.x, &mut numbers);
            let z = along(rectangle.from.z, rectangle.to.z, &mut numbers);
            let size = size - 1;
            // Small boxes, which a chunk column's sub-boxes are, too.
            let size = if numbers.next(3) == 0 { size / 7 } else { size };
            boxes.push(ColumnBox {
                least: [x as i32, z as i32],
                most: [(x + size) as i32, (z + size) as i32],
            });
        }
    }
    boxes
}

/// Returns the columns of `columns` within `rectangle`.
fn within(columns: ColumnBox, rectangle: &Rectangle) -> Vec<[i64; 2]> {
    let mut within = Vec::new();
    let x0 = i64::from(columns.least[0]).max(rectangle.from.x);
    let x1 = i64::from(columns.most[0]).min(rectangle.to.x - 1);
    let z0 = i64::from(columns.least[1]).max(rectangle.from.z);
    let z1 = i64::from(columns.most[1]).min(rectangle.to.z - 1);
    for z in z0..=z1 {
        for x in x0..=x1 {
            within.push([x, z]);
        }
    }
    within
}

/// Returns the bound of `columns` clipped to `rectangle`, or none where it
/// misses it.
fn clipped(columns: ColumnBox, rectangle: &Rectangle) -> Option<ColumnBox> {
    let least = [
        i64::from(columns.least[0]).max(rectangle.from.x),
        i64::from(columns.least[1]).max(rectangle.from.z),
    ];
    let most = [
        i64::from(columns.most[0]).min(rectangle.to.x - 1),
        i64::from(columns.most[1]).min(rectangle.to.z - 1),
    ];
    (least[0] <= most[0] && least[1] <= most[1]).then(|| ColumnBox {
        least: least.map(|c| c as i32),
        most: most.map(|c| c as i32),
    })
}

#[test]
fn the_changes_bound_over_random_boxes_at_levels_0_to_5_holds_every_exact_value() {
    let rectangle = stacks::rectangle([-150, -90], [140, 110]);
    let grid = NodeGrid::new(&rectangle, 8.0);
    let change = rough_change(&grid);
    let mut tight = 0;
    for columns in boxes(&rectangle) {
        let Some(clip) = clipped(columns, &rectangle) else {
            continue;
        };
        let bound = change.bound(&grid, clip);
        let mut least = f64::INFINITY;
        for column in within(columns, &rectangle) {
            let Jet2 { value, gradient } = change.at(&grid, column);
            assert!(
                bound.value.contains(value),
                "{value} at {column:?}: {bound:?}"
            );
            for axis in 0..2 {
                assert!(
                    bound.gradient[axis].contains(gradient[axis]),
                    "{gradient:?} at {column:?}: {bound:?}"
                );
            }
            let length = (gradient[0] * gradient[0] + gradient[1] * gradient[1]).sqrt();
            assert!(length <= bound.slope, "{length} at {column:?}: {bound:?}");
            if value < least {
                least = value;
            }
        }
        // The hulls are near the values: within a node's worth.
        tight += usize::from(bound.value.least > least - 40.0);
    }
    assert!(tight > 10, "{tight} boxes bound closely");
}

#[test]
fn stream_power_bounds_hold_past_the_original_grid() {
    let grid = NodeGrid::new(&stacks::rectangle([0, 0], [8, 8]), 8.0);
    let change = Change::new([2, 2], vec![0, 256, 0, 256]);
    for column in [[-4, 4], [12, 4], [-20, 4], [28, 4]] {
        let at = change.at(&grid, column.map(i64::from));
        let bound = change.bound(
            &grid,
            ColumnBox {
                least: column,
                most: column,
            },
        );
        assert!(bound.value.contains(at.value), "value at {column:?}");
        assert!(
            bound.gradient[0].contains(at.gradient[0]),
            "gradient at {column:?}"
        );
    }
}

#[test]
fn the_surfaces_bound_over_random_boxes_holds_every_eroded_column() {
    let settings = hills([-150, -90], [140, 110], power());
    let mut surface = Surface::new(&settings);
    let grid = grid_of(&settings, LOWER);
    assert!(surface.set_stream_power(key(LOWER), Arc::new(rough_change(&grid))));
    for columns in boxes(&settings.rectangle) {
        let Some(bound) = surface.bound(columns) else {
            continue;
        };
        for column in within(columns, &settings.rectangle) {
            let at = column.map(|c| c as i32);
            let values = surface.column(at).unwrap();
            let kept = values.kept;
            assert!(
                bound.kept_surface.contains(kept.surface()),
                "{} at {column:?}: {:?}",
                kept.surface(),
                bound.kept_surface
            );
            assert!(
                bound.kept_slope.contains(kept.slope()),
                "{} at {column:?}: {:?}",
                kept.slope(),
                bound.kept_slope
            );
        }
    }
}

#[test]
fn the_tile_path_gives_the_bits_one_column_at_a_time_gives() {
    let settings = hills([-150, -90], [140, 110], power());
    let mut surface = Surface::new(&settings);
    let grid = grid_of(&settings, LOWER);
    assert!(surface.set_stream_power(key(LOWER), Arc::new(rough_change(&grid))));
    for (level, first) in [
        (0, [-32, -32]),
        (0, [96, 64]),
        (1, [-128, -64]),
        (2, [-128, -128]),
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

#[test]
fn the_change_is_added_to_the_surface_below_with_its_gradient() {
    let settings = small(power());
    let grid = grid_of(&settings, LOWER);
    let change = Arc::new(rough_change(&grid));
    let plain = Surface::new(&settings);
    let mut eroded = Surface::new(&settings);
    assert!(eroded.set_stream_power(key(LOWER), Arc::clone(&change)));
    for column in [[-40, -24], [0, 0], [-1, 7], [39, 31]] {
        let below = plain.column(column).unwrap().surface;
        let added = change.at(&grid, column.map(i64::from));
        let after = eroded.column(column).unwrap().surface;
        assert_eq!(after.value.to_bits(), (below.value + added.value).to_bits());
        for axis in 0..2 {
            assert_eq!(
                after.gradient[axis].to_bits(),
                (below.gradient[axis] + added.gradient[axis]).to_bits()
            );
        }
    }
}

#[test]
fn a_change_of_other_node_counts_isnt_taken() {
    let settings = small(power());
    let mut surface = Surface::new(&settings);
    let other = NodeGrid::new(&stacks::rectangle([0, 0], [8, 8]), 8.0);
    assert!(!surface.set_stream_power(key(LOWER), Arc::new(rough_change(&other))));
    assert!(!surface.set_stream_power(key(77), Arc::new(rough_change(&other))));
}

// The kept result's encoding.

#[test]
fn a_change_encodes_its_counts_then_one_plane_of_differences() {
    let change = Change::new([3, 2], vec![0, 2, -1, 300, 300, 1]);
    let bytes = change.encode();
    // 3, 2; then 0, +2, −3 along the first row; 300 from the row above's
    // first, 0, −299 along the second.
    assert_eq!(bytes, [3, 2, 0, 4, 5, 0xd8, 0x04, 0, 0xd5, 0x04]);
    assert_eq!(Change::decode(&bytes), Some(change));
    assert_eq!(Change::decode(&bytes[..9]), None, "it ends early");
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(Change::decode(&longer), None, "a byte is left over");
    assert_eq!(Change::decode(&[1, 2, 0, 0]), None, "one node along x");
}

// Its stage.

#[test]
fn each_erosion_step_with_stream_power_on_is_a_stage_from_the_lowest_up() {
    let settings = two_steps();
    let run = precompute(input(settings.clone()), Options::default()).unwrap();
    assert_eq!(
        run.stages(),
        [
            Stage::StreamPower(key(LOWER)),
            Stage::StreamPower(key(UPPER)),
            Stage::Columns
        ]
    );
    let terrain = run.wait();
    assert_eq!(terrain.work().passes, 2);
    let names: Vec<&str> = terrain
        .kept_results()
        .iter()
        .map(|kept| kept.name())
        .collect();
    assert_eq!(names, [name(LOWER), name(UPPER)]);
    assert_eq!(
        Stage::named(&name(LOWER)),
        Some(Stage::StreamPower(key(LOWER)))
    );
    assert_eq!(Stage::StreamPower(key(UPPER)).name(), Some(name(UPPER)));
    assert_eq!(Stage::named("stream-power:not-a-key"), None);
}

#[test]
fn the_upper_steps_stream_power_reads_the_surface_below_it_with_the_lower_steps_change() {
    let settings = two_steps();
    let terrain = run(settings.clone(), 2, None);
    let mut surface = Surface::new(&settings);
    assert!(surface.set_stream_power(key(LOWER), Arc::new(change_of(&terrain, LOWER))));
    let (starting, ks) = sampled(&surface, &settings, UPPER);
    let grid = grid_of(&settings, UPPER);
    let solved = solved(&grid, &power(), &ks, 0.0, &starting);
    let expected = Change::between(grid.counts(), &starting, &solved.heights);
    assert_eq!(change_of(&terrain, UPPER), expected);
}

#[test]
fn the_precomputed_columns_read_the_kept_changes_as_the_eroded_surface_gives_them() {
    let settings = two_steps();
    let terrain = run(settings.clone(), 2, None);
    let surface = eroded(&settings, &terrain);
    let plain = Surface::new(&settings);
    let mut differs = 0;
    for (key, _) in terrain.columns().iter().filter(|(key, _)| key.level <= 1) {
        let planes = terrain.decode(*key).unwrap().unwrap();
        let surfaces = planes
            .plane(&bvw_world_file::precomputed_terrain::column_planes::PlaneName::BuiltIn(
                bvw_world_file::precomputed_terrain::column_planes::BuiltInPlane::Surface,
            ))
            .unwrap();
        let span = 1i64 << key.level;
        for j in 0..EDGE {
            for i in 0..EDGE {
                let column = [
                    i64::from(key.position.x) * i64::from(EDGE) + i64::from(i) * span,
                    i64::from(key.position.y) * i64::from(EDGE) + i64::from(j) * span,
                ];
                let at = column.map(|c| c as i32);
                let Some(values) = surface.column(at) else {
                    continue;
                };
                let held = surfaces.value(glam::UVec2::new(i, j)).unwrap();
                assert_eq!(held, values.kept.surface, "at {column:?}");
                differs += usize::from(plain.column(at).unwrap().kept.surface != held);
            }
        }
    }
    assert!(differs > 100, "stream power changes the columns");
}

#[test]
fn with_stream_power_off_or_the_step_disabled_its_change_is_0_and_it_runs_no_stage() {
    let mut without = small(power());
    without.stack.retain(|entry| entry.key != key(LOWER));
    let expected = run(without, 2, None);
    let mut off = small(power());
    power_of(&mut off, LOWER).enabled = false;
    let mut disabled = small(power());
    disabled.stack[1].enabled = false;
    for settings in [off, disabled] {
        let run_ = precompute(input(settings.clone()), Options::default()).unwrap();
        assert_eq!(run_.stages(), [Stage::Columns]);
        let terrain = run_.wait();
        assert!(terrain.kept_results().is_empty());
        assert_eq!(terrain.columns(), expected.columns());
        assert_eq!(terrain.hint_bounds(), expected.hint_bounds());
    }
}

#[test]
fn one_two_and_every_thread_give_the_same_bits() {
    let settings = two_steps();
    let one = run(settings.clone(), 1, None);
    let every = std::thread::available_parallelism().map_or(1, usize::from);
    for threads in [2, every] {
        let other = run(settings.clone(), threads, None);
        assert_eq!(
            other.kept_results(),
            one.kept_results(),
            "{threads} threads"
        );
        assert_eq!(other.columns(), one.columns(), "{threads} threads");
        assert_eq!(other.hint_bounds(), one.hint_bounds(), "{threads} threads");
    }
}

// Its rerun rule.

/// Checks that `terrain` holds the parts a whole run of its settings
/// gives, its kept results included.
fn same_parts_as_a_whole_run(terrain: &PrecomputedTerrain) {
    let whole = run(terrain.settings().clone(), 2, None);
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.columns_inputs(), whole.columns_inputs());
    assert_eq!(terrain.hint_bounds_inputs(), whole.hint_bounds_inputs());
    for (key, _) in whole.columns() {
        assert_eq!(terrain.region_inputs(*key), whole.region_inputs(*key));
    }
}

/// Runs `changed` from a whole run of [`two_steps`], and checks it gives a
/// whole run's bits having run `passes` passes, with the earliest stage
/// the reach reports `stage`.
fn rerun(
    changed: TerrainSettings,
    passes: usize,
    stage: Option<Stage>,
) -> PrecomputedTerrain {
    let previous = run(two_steps(), 2, None);
    assert_eq!(reach(&input(changed.clone()), &previous).stage, stage);
    let terrain = run(changed, 2, Some(&previous));
    assert_eq!(terrain.work().passes, passes);
    same_parts_as_a_whole_run(&terrain);
    terrain
}

/// Returns the noise layer keyed `number` of `settings`, to change it.
fn layer_of(settings: &mut TerrainSettings, number: u128) -> &mut Setting {
    let entry = settings
        .stack
        .iter_mut()
        .find(|entry| entry.key == key(number))
        .unwrap();
    let StackEntryKind::NoiseLayer(layer) = &mut entry.kind else {
        panic!("a noise layer")
    };
    &mut layer.height
}

#[test]
fn a_change_below_the_lower_step_reruns_both() {
    let mut changed = two_steps();
    *layer_of(&mut changed, 11) = over(key(HILLS), &[(-1.0, -20.0), (1.0, 61.0)]);
    rerun(changed, 2, Some(Stage::StreamPower(key(LOWER))));
}

#[test]
fn a_change_of_the_sea_level_reruns_both() {
    let mut changed = two_steps();
    changed.sea_level = 4.0;
    rerun(changed, 2, Some(Stage::StreamPower(key(LOWER))));
}

#[test]
fn a_change_between_the_steps_keeps_the_lower_steps_result() {
    let mut changed = two_steps();
    *layer_of(&mut changed, 12) =
        over(key(HILLS), &[(-1.0, 0.0), (0.5, 0.0), (1.0, 30.0)]);
    let previous = run(two_steps(), 2, None);
    let terrain = rerun(changed, 1, Some(Stage::StreamPower(key(UPPER))));
    assert_eq!(
        terrain.kept_result(&name(LOWER)),
        previous.kept_result(&name(LOWER))
    );
}

/// A change to stream power's settings.
type Changing = fn(&mut StreamPower);

#[test]
fn each_of_the_upper_steps_settings_reruns_it_and_keeps_the_lower_steps_result() {
    let changes: Vec<(&str, Changing)> = vec![
        ("node spacing", |power| power.node_spacing = 7.0),
        ("erodibility", |power| power.erodibility = 0.007.into()),
        ("erodibility over a field", |power| {
            power.erodibility = over(key(SOFT), &[(-1.0, 0.002), (1.0, 0.01)]);
        }),
        ("area exponent", |power| power.area_exponent = 0.45),
        ("time step", |power| power.time_step = 1.5),
        ("steps", |power| power.steps = 61),
        ("diffusivity", |power| power.diffusivity = 1.0),
        ("uplift", |power| power.uplift = 0.25),
    ];
    for (what, change) in changes {
        let mut changed = two_steps();
        change(power_of(&mut changed, UPPER));
        let previous = run(two_steps(), 2, None);
        assert_eq!(
            reach(&input(changed.clone()), &previous).stage,
            Some(Stage::StreamPower(key(UPPER))),
            "{what}"
        );
        let terrain = run(changed, 2, Some(&previous));
        assert_eq!(terrain.work().passes, 1, "{what}");
        same_parts_as_a_whole_run(&terrain);
    }
}

#[test]
fn a_change_of_the_soft_field_reruns_only_the_step_whose_erodibility_follows_it() {
    let mut settings = two_steps();
    power_of(&mut settings, UPPER).erodibility =
        over(key(SOFT), &[(-1.0, 0.002), (1.0, 0.01)]);
    let previous = run(settings.clone(), 2, None);
    let mut changed = settings;
    changed.noise_fields[1].feature_size = 41.0;
    let terrain = run(changed, 2, Some(&previous));
    assert_eq!(terrain.work().passes, 1);
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_change_only_above_both_steps_keeps_their_results() {
    let mut changed = two_steps();
    *layer_of(&mut changed, 13) = 5.0.into();
    let terrain = rerun(changed, 0, Some(Stage::Columns));
    assert_eq!(terrain.work().regions, terrain.columns().len());
}

#[test]
fn a_change_of_soil_layers_material_rules_or_cave_carvers_keeps_the_results() {
    let mut soil = two_steps();
    soil.soil_layers.push(SoilLayer {
        key: key(950),
        name: "Soil".into(),
        enabled: true,
        material: 10,
        thickness: 3.0.into(),
        other_fields: Default::default(),
    });
    let mut rules = two_steps();
    rules.material_rules.push(stacks::rule(
        951,
        bvw_terrain_core::Input::BuiltIn(bvw_terrain_core::BuiltInInput::SurfaceHeight),
        10.0.into(),
    ));
    let mut carvers = two_steps();
    carvers.cave_carvers = vec![stacks::deep_caverns()];
    for changed in [soil, rules, carvers] {
        rerun(changed, 0, None);
    }
}

#[test]
fn names_and_the_gully_filter_reach_nothing() {
    let mut changed = two_steps();
    for entry in &mut changed.stack {
        entry.name.push_str(" renamed");
        if let StackEntryKind::ErosionStep(step) = &mut entry.kind {
            step.seed += 1;
            step.gully_filter.gain = 0.4;
        }
    }
    rerun(changed, 0, None);
}

#[test]
fn an_interior_region_reads_the_node_before_its_first_cell() {
    let grid = NodeGrid::new(&stacks::rectangle([0, 0], [128, 128]), 8.0);
    assert_eq!(grid.nodes_read(0, 32, 63), [3, 9]);
    assert_eq!(grid.nodes_read(0, -32, -1), [0, 1]);
    assert_eq!(grid.nodes_read(0, 128, 160), [15, 16]);
}

#[test]
fn a_change_to_a_regions_first_read_node_recomputes_its_columns() {
    let mut settings = hills([0, 0], [128, 128], power());
    let stream = power_of(&mut settings, LOWER);
    stream.erodibility = 0.0.into();
    stream.diffusivity = 0.0;

    // Seed a kept result with a change at x node 3. It contributes to
    // columns in the next 32-column region, which starts at x node 4.
    let clean = run(settings.clone(), 2, None);
    let change = change_of(&clean, LOWER);
    let [nx, _] = change.counts();
    let mut steps = change.steps().to_vec();
    steps[5 * nx + 3] += 20 * 256;
    let kept = clean.kept_result(&name(LOWER)).unwrap();
    let mut bytes = kept.inputs().unwrap().as_bytes().to_vec();
    bytes.extend(Change::new(change.counts(), steps).encode());
    let stored = StoredParts {
        kept_results: vec![StoredKeptResult {
            name: kept.name().to_owned(),
            made_by: kept.made_by().to_owned(),
            part: Object::new(Arc::from(Compression::Deflate.compress(bytes))),
        }],
        ..Default::default()
    };
    let kept_result =
        PrecomputedTerrain::from_stored(&input(settings.clone()), stored).unwrap();
    let previous = run(settings.clone(), 2, Some(&kept_result));
    let region = ColumnsKey {
        level: 0,
        position: glam::IVec2::ONE,
    };
    let part_of = |terrain: &PrecomputedTerrain| {
        terrain
            .columns()
            .iter()
            .find(|(key, _)| *key == region)
            .unwrap()
            .1
            .hash()
    };
    assert_ne!(part_of(&clean), part_of(&previous));

    // Rerun the pass with no height change, erasing just the seeded node.
    power_of(&mut settings, LOWER).steps += 1;
    let rerun = run(settings, 2, Some(&previous));
    assert_ne!(rerun.region_inputs(region), previous.region_inputs(region));
    assert_eq!(part_of(&rerun), part_of(&clean));
    assert!(rerun.work().regions < rerun.columns().len());
    same_parts_as_a_whole_run(&rerun);
}

#[test]
fn stream_power_that_changes_part_of_the_world_recomputes_only_the_regions_it_reaches() {
    // Islands of hills in a sea at its level: stream power changes nodes
    // only on and around them.
    let island = |uplift: f64| {
        let mut settings = hills([-200, -100], [312, 156], power());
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
    let previous = run(island(0.0), 2, None);
    let terrain = run(island(0.5), 2, Some(&previous));
    assert_eq!(terrain.work().passes, 1);
    let level_zero = terrain
        .columns()
        .iter()
        .filter(|(key, _)| key.level == 0)
        .count();
    let mut level_zero_worked_out = 0;
    for (key, object) in terrain.columns().iter().filter(|(key, _)| key.level == 0) {
        let at = previous
            .columns()
            .iter()
            .find(|(held, _)| held == key)
            .unwrap();
        level_zero_worked_out +=
            usize::from(terrain.region_inputs(*key) != previous.region_inputs(*key));
        if terrain.region_inputs(*key) == previous.region_inputs(*key) {
            assert_eq!(object, &at.1, "a region it doesn't reach keeps its part");
        }
    }
    assert!(
        level_zero_worked_out > 0,
        "stream power changes some regions"
    );
    assert!(
        level_zero_worked_out < level_zero,
        "{level_zero_worked_out} of {level_zero} regions are reached"
    );
    assert!(terrain.work().regions < terrain.columns().len());
    same_parts_as_a_whole_run(&terrain);
}

// Value maps.

/// Returns the small hills with the fixture's value map Calm, and the
/// erosion step's erodibility over it.
fn calm_hills() -> TerrainSettings {
    let mut settings = small(power());
    settings.painted_maps = common::settings()
        .painted_maps
        .into_iter()
        .filter(|map| map.key == painted::calm())
        .collect();
    assert_eq!(settings.painted_maps.len(), 1);
    power_of(&mut settings, LOWER).erodibility =
        over(painted::calm(), &[(0.0, 0.002), (1.0, 0.012)]);
    settings
}

/// Returns Calm's cells over the small hills, painted by `cell`.
fn calm_cells(cell: impl Fn([i64; 2]) -> u16) -> Vec<(ColumnsKey, ValueCells)> {
    painted::regions(EDGE, [-5, -3], [4, 3], cell)
}

/// Precomputes `settings` with Calm painted as `regions` on 2 threads,
/// from `previous`, if any.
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
fn an_erodibility_over_a_value_map_reads_its_painted_cells() {
    let settings = calm_hills();
    let regions = calm_cells(painted::wave);
    let terrain = run_painted(&settings, &regions, None);
    let maps = painted::maps(&[(painted::calm(), &regions)]);
    let surface = Surface::with_value_maps(&settings, &maps);
    let (starting, ks) = sampled(&surface, &settings, LOWER);
    assert!(ks.iter().any(|k| *k > 0.0025), "the painted cells are read");
    let grid = grid_of(&settings, LOWER);
    let power = power_of(&mut settings.clone(), LOWER).clone();
    let solved = solved(&grid, &power, &ks, 0.0, &starting);
    let expected = Change::between(grid.counts(), &starting, &solved.heights);
    assert_eq!(change_of(&terrain, LOWER), expected);
    let unpainted = run_painted(&settings, &[], None);
    assert_ne!(change_of(&unpainted, LOWER), expected);
}

#[test]
fn painting_a_value_map_it_reads_reruns_it_to_a_whole_runs_bits() {
    let settings = calm_hills();
    let previous = run_painted(&settings, &calm_cells(painted::wave), None);
    let repainted = calm_cells(|[i, j]| match [i, j] {
        [0, 0] => 60_000,
        _ => painted::wave([i, j]),
    });
    let terrain = run_painted(&settings, &repainted, Some(&previous));
    let whole = run_painted(&settings, &repainted, None);
    assert_eq!(terrain.work().passes, 1);
    assert_ne!(terrain.kept_results(), previous.kept_results());
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    // Painted the same, nothing reruns.
    let again = run_painted(&settings, &repainted, Some(&terrain));
    assert!(again.work().is_none());
}

#[test]
fn a_value_map_it_doesnt_read_keeps_its_result() {
    let mut settings = calm_hills();
    power_of(&mut settings, LOWER).erodibility = 0.006.into();
    let previous = run_painted(&settings, &calm_cells(painted::wave), None);
    let terrain = run_painted(&settings, &calm_cells(|_| 9_000), Some(&previous));
    assert_eq!(terrain.work().passes, 0);
    assert_eq!(terrain.kept_results(), previous.kept_results());
}

// Its kept result.

#[test]
fn its_kept_result_starts_with_its_inputs_hash_then_its_encoding() {
    let settings = two_steps();
    let terrain = run(settings.clone(), 2, None);
    for number in [LOWER, UPPER] {
        let kept = terrain.kept_result(&name(number)).unwrap();
        assert_eq!(kept.made_by(), MADE_BY);
        let bytes = part(&terrain, &name(number));
        assert_eq!(&bytes[..32], kept.inputs().unwrap().as_bytes());
        let change = Change::decode(&bytes[32..]).unwrap();
        assert_eq!(change.counts(), grid_of(&settings, number).counts());
        assert_eq!(change.encode(), bytes[32..]);
    }
}

#[test]
fn put_together_from_stored_parts_with_its_kept_results_a_run_from_it_does_no_work() {
    let settings = two_steps();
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
    let read = PrecomputedTerrain::from_stored(&input(settings.clone()), stored).unwrap();
    assert!(reach(&input(settings.clone()), &read).reaches_nothing());
    let again = run(settings.clone(), 2, Some(&read));
    assert!(again.work().is_none());
    assert_eq!(again.columns(), finished.columns());

    // A change above the lower step reruns the upper one only, reading
    // the lower one's kept result as it was read back.
    let mut changed = settings;
    *layer_of(&mut changed, 12) = 1.0.into();
    let terrain = run(changed, 2, Some(&read));
    assert_eq!(terrain.work().passes, 1);
    same_parts_as_a_whole_run(&terrain);
}

// Progress, pausing and handing over.

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn its_progress_is_the_steps_done_and_a_paused_run_holds_still() {
    let mut settings = hills([-300, -300], [300, 300], power());
    power_of(&mut settings, LOWER).steps = 600;
    let unpaused = run(settings.clone(), 2, None);
    let run_ = precompute(input(settings), Options::default()).unwrap();
    let started = std::time::Instant::now();
    loop {
        let progress = run_.stage_progress();
        if matches!(progress[0], StageProgress::Running(fraction) if fraction > 0.0) {
            break;
        }
        assert!(started.elapsed().as_secs() < 60, "stream power starts");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    run_.pause();
    std::thread::sleep(std::time::Duration::from_millis(50));
    let held = run_.stage_progress();
    let StageProgress::Running(fraction) = held[0] else {
        panic!("{held:?}")
    };
    let steps = fraction * 600.0;
    assert_eq!(steps, steps.round(), "a fraction of whole steps");
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(run_.stage_progress(), held, "no progress while paused");
    run_.resume();
    let terrain = run_.wait();
    assert_eq!(terrain.kept_results(), unpaused.kept_results());
    assert_eq!(terrain.columns(), unpaused.columns());
}

#[test]
fn its_result_is_handed_over_as_it_lands() {
    let run_ = precompute(input(two_steps()), Options::default()).unwrap();
    let mut landed = Vec::new();
    let terrain = loop {
        landed.extend(run_.take_landed());
        if run_.is_finished() {
            landed.extend(run_.take_landed());
            break run_.wait();
        }
        #[cfg(target_arch = "wasm32")]
        {
            landed.extend(run_.take_landed());
            break run_.wait();
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    if landed.is_empty() {
        // On wasm32 the work is done while waiting, and nothing is taken.
        return;
    }
    let stages: Vec<Stage> = landed.iter().map(|landed| landed.stage).collect();
    assert_eq!(
        stages,
        [
            Stage::StreamPower(key(LOWER)),
            Stage::StreamPower(key(UPPER)),
            Stage::Columns
        ]
    );
    let StageResult::Pass(kept) = &landed[0].result else {
        panic!("a pass's kept result")
    };
    assert_eq!(Some(kept), terrain.kept_result(&name(LOWER)));
}

// Golden fixtures.

/// The columns the fixtures read each case's change at: its grid's
/// corners and nodes, and columns between them.
fn golden_columns(grid: &NodeGrid) -> Vec<(String, [i64; 2])> {
    let [nx, nz] = grid.counts();
    let origin = grid.column([0, 0]).map(i64::from);
    let mut columns: Vec<(String, [i64; 2])> = [
        [0, 0],
        [1, 0],
        [3, 5],
        [12, 9],
        [17, 23],
        [31, 4],
        [40, 40],
        [61, 47],
    ]
    .into_iter()
    .map(|[x, z]| [origin[0] + x, origin[1] + z])
    .map(|column| (format!("{column:?}"), column))
    .collect();
    let last = grid.column([nx - 2, nz - 2]).map(i64::from);
    columns.push((format!("{last:?}"), last));
    columns
}

/// Adds `change`'s entries to `entries`: its steps and, at each of
/// `columns`, its value and gradient.
fn add_change(
    entries: &mut golden::Entries,
    case: &str,
    grid: &NodeGrid,
    change: &Change,
    columns: &[(String, [i64; 2])],
) {
    for (label, column) in columns {
        let Jet2 { value, gradient } = change.at(grid, *column);
        entries.numbers(
            format!("{case} at {label}"),
            [value, gradient[0], gradient[1]],
        );
    }
}

/// Returns each case's change as the precompute or the solver gives it.
fn golden_changes() -> Vec<(String, NodeGrid, Change)> {
    let mut changes = Vec::new();
    for case in hand_made_cases() {
        let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
        let change = Change::between(case.grid.counts(), &case.starting, &solved.heights);
        changes.push((case.name.to_owned(), case.grid, change));
    }
    for (case, _) in precomputed_cases() {
        changes.push((case.name.to_owned(), case.grid, case.kept.unwrap()));
    }
    changes
}

#[test]
fn stream_power_is_golden() {
    let mut entries = golden::Entries::default();
    for (case, grid, change) in golden_changes() {
        entries.numbers(
            format!("{case}: the change in 256ths"),
            change.steps().iter().map(|steps| f64::from(*steps)),
        );
        add_change(&mut entries, &case, &grid, &change, &golden_columns(&grid));
    }
    golden::fixture!("stream_power").check(&entries);
}

#[test]
fn miri_stream_power_is_golden_at_a_few_columns() {
    let mut entries = golden::Entries::default();
    for case in hand_made_cases() {
        let solved = solved(&case.grid, &case.power, &case.ks, case.sea, &case.starting);
        let change = Change::between(case.grid.counts(), &case.starting, &solved.heights);
        let columns = golden_columns(&case.grid);
        add_change(&mut entries, case.name, &case.grid, &change, &columns[2..4]);
    }
    golden::fixture!("stream_power").check_some(&entries);
}

// The reference world's time.

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "a report, run by hand in release"]
fn report_stream_power_over_the_reference_worlds_513_by_513_nodes() {
    let mut settings = stacks::bar_weight();
    let mut reference = power();
    reference.steps = 200;
    settings.stack.push(erosion(LOWER, reference));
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
                .find(|landed| landed.stage == Stage::StreamPower(key(LOWER)))
            {
                break landed;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        println!(
            "stream power over 513 × 513 nodes for 200 steps on {threads} threads: {:?} \
             (stage time {:?})",
            started.elapsed(),
            landed.time.time
        );
        drop(run_);
    }
}

// A row of nodes together.

#[test]
fn a_row_of_columns_below_a_step_gives_each_the_bits_it_gets_alone() {
    // Under the upper step: the lower step's stream power, as a rough
    // change, and its gully filter, which shares the pivots' surfaces.
    let mut settings = two_steps();
    let StackEntryKind::ErosionStep(lower) = &mut settings
        .stack
        .iter_mut()
        .find(|entry| entry.key == key(LOWER))
        .unwrap()
        .kind
    else {
        panic!("an erosion step");
    };
    lower.gully_filter.enabled = true;
    lower.gully_filter.gully_size = 24.0;
    lower.gully_filter.octaves = 2;
    // The upper step's erodibility follows a field.
    power_of(&mut settings, UPPER).erodibility =
        over(key(SOFT), &[(-1.0, 0.004), (1.0, 0.009)]);
    let mut surface = Surface::new(&settings);
    let grid = grid_of(&settings, LOWER);
    assert!(surface.set_stream_power(key(LOWER), Arc::new(rough_change(&grid))));
    let erodibility = power_of(&mut settings.clone(), UPPER).erodibility.clone();

    // A row of nodes, a column of them, and some scattered beyond the
    // rectangle.
    let upper = grid_of(&settings, UPPER);
    let [nx, nz] = upper.counts();
    let mut sets: Vec<Vec<[i32; 2]>> = vec![
        (0..nx).map(|a| upper.column([a, nz / 2])).collect(),
        (0..nz).map(|b| upper.column([nx / 3, b])).collect(),
        vec![[-300, 12], [7, -900], [5_000, 5_000], [-41, 33], [-41, 33]],
        Vec::new(),
    ];
    sets.push(vec![[3, 4]]);
    for columns in sets {
        let together = surface
            .below_step_columns(key(UPPER), &columns, &erodibility)
            .expect("the step is in the stack");
        assert_eq!(together.len(), columns.len());
        for (column, got) in columns.iter().zip(together) {
            let alone = surface
                .below_step(key(UPPER), *column, &erodibility)
                .expect("the step is in the stack");
            assert_eq!(
                (got.0.to_bits(), got.1.to_bits()),
                (alone.0.to_bits(), alone.1.to_bits()),
                "{column:?}"
            );
        }
    }
    assert!(
        surface
            .below_step_columns(key(1), &[[0, 0]], &erodibility)
            .is_none()
    );
}

// What a swap and a stroke reach.

#[test]
fn a_changes_differing_nodes_and_the_columns_that_read_them() {
    let grid = NodeGrid::new(&stacks::rectangle([-50, 20], [46, 84]), 8.0);
    let change = rough_change(&grid);
    // None where it's the same; against none, the box of the nonzero nodes.
    assert_eq!(change.differing(Some(&change.clone())), None);
    let [nx, nz] = grid.counts();
    let nonzero: Vec<[usize; 2]> = (0..nz)
        .flat_map(|b| (0..nx).map(move |a| [a, b]))
        .filter(|[a, b]| change.steps()[b * nx + a] != 0)
        .collect();
    let least = [0, 1].map(|axis| nonzero.iter().map(|n| n[axis]).min().unwrap());
    let most = [0, 1].map(|axis| nonzero.iter().map(|n| n[axis]).max().unwrap());
    assert_eq!(change.differing(None), Some([least, most]));
    let zero = Change::new(grid.counts(), vec![0; grid.len()]);
    assert_eq!(zero.differing(None), None);
    // Two nodes lifted by a step: their box, and no other.
    let mut steps = change.steps().to_vec();
    steps[3 * nx + 2] += 1;
    steps[5 * nx + 4] -= 1;
    let moved = Change::new(grid.counts(), steps);
    assert_eq!(moved.differing(Some(&change)), Some([[2, 3], [4, 5]]));
    // A change of another grid differs everywhere.
    let other = Change::new([nx + 1, nz], vec![0; (nx + 1) * nz]);
    assert_eq!(
        moved.differing(Some(&other)),
        Some([[0, 0], [nx - 1, nz - 1]])
    );
    // The columns that read nodes 2..=4 and 3..=5: from 2 nodes before the
    // first to 2 after the last, a node 8 columns on from the rectangle's.
    assert_eq!(
        grid.columns_reading([[2, 3], [4, 5]]),
        [[-50, 20 + 8], [-50 + 8 * 6, 20 + 8 * 7]]
    );
    // Before the grid's start, and past its end, nothing is clamped here.
    assert_eq!(
        grid.columns_reading([[0, 0], [0, 0]]),
        [[-50 - 16, 20 - 16], [-50 + 16, 20 + 16]]
    );
}

#[test]
fn a_kept_result_gives_its_erosion_steps_key_and_change() {
    let settings = small(power());
    let terrain = run(settings, 2, None);
    let kept = terrain.kept_result(&name(LOWER)).expect("a kept result");
    let (step, change) = kept.stream_power().expect("a stream power result");
    assert_eq!(step, key(LOWER));
    assert_eq!(*change, change_of(&terrain, LOWER));
}

#[test]
fn the_gully_filters_reach_over_a_change_is_1_5_gully_sizes_rounded_up_and_8_columns() {
    use bvw_terrain_core::precompute::{
        gully_invalidation_pad, gully_invalidation_reach,
    };
    let mut settings = two_steps();
    assert_eq!(gully_invalidation_reach(&settings), 0, "no gully filter on");
    for (number, size) in [(LOWER, 10.0), (UPPER, 40.5)] {
        let StackEntryKind::ErosionStep(step) = &mut settings
            .stack
            .iter_mut()
            .find(|entry| entry.key == key(number))
            .unwrap()
            .kind
        else {
            panic!("an erosion step");
        };
        step.gully_filter.enabled = true;
        step.gully_filter.gully_size = size;
    }
    // The largest: 1.5 × 40.5 = 60.75, up to 61, and 8.
    assert_eq!(gully_invalidation_reach(&settings), 69);
    // The hills' field is followed by the layer under both steps, and by the
    // layer between them, which only the upper step lies above.
    assert_eq!(gully_invalidation_pad(&settings, key(HILLS)), 69);
    // A disabled step reaches nothing, and a key nothing follows has none.
    settings
        .stack
        .iter_mut()
        .find(|entry| entry.key == key(UPPER))
        .unwrap()
        .enabled = false;
    assert_eq!(gully_invalidation_reach(&settings), 23);
    assert_eq!(gully_invalidation_pad(&settings, key(HILLS)), 23);
    assert_eq!(gully_invalidation_pad(&settings, key(999)), 0);
}

#[test]
fn painting_a_map_followed_by_a_lower_gully_filter_reaches_the_upper_filter() {
    use bvw_terrain_core::precompute::gully_invalidation_pad;

    let mut settings = two_steps();
    settings.painted_maps = calm_hills().painted_maps;
    for (number, size) in [(LOWER, 10.0), (UPPER, 40.5)] {
        let StackEntryKind::ErosionStep(step) = &mut settings
            .stack
            .iter_mut()
            .find(|entry| entry.key == key(number))
            .unwrap()
            .kind
        else {
            panic!("an erosion step");
        };
        step.gully_filter.enabled = true;
        step.gully_filter.gully_size = size;
    }
    let lower = settings
        .stack
        .iter()
        .position(|entry| entry.key == key(LOWER))
        .unwrap();
    let StackEntryKind::ErosionStep(step) = &settings.stack[lower].kind else {
        unreachable!();
    };
    let starting = step.gully_filter.clone();
    for index in 0..3 {
        let StackEntryKind::ErosionStep(step) = &mut settings.stack[lower].kind else {
            unreachable!();
        };
        step.gully_filter = starting.clone();
        let filter = &mut step.gully_filter;
        let (setting, ends) = [
            (&mut filter.strength, (6.0, 12.0)),
            (&mut filter.weight, (0.2, 0.5)),
            (&mut filter.detail, (0.5, 1.5)),
        ]
        .into_iter()
        .nth(index)
        .unwrap();
        *setting = over(painted::calm(), &[(0.0, ends.0), (1.0, ends.1)]);
        assert_eq!(gully_invalidation_pad(&settings, painted::calm()), 69);
    }

    settings.stack[lower].enabled = false;
    assert_eq!(gully_invalidation_pad(&settings, painted::calm()), 0);
}
