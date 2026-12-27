//! The terrain precompute: its entry point and its run, the precomputed
//! columns at every LOD level, the hint bounds, `PrecomputedTerrain`, and
//! the golden fixtures.

#![cfg(feature = "precompute")]

mod columns;
mod common;
mod golden;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_terrain_core::column::{
    KeptColumn, KeptInput, fixed, kept_fields, kept_inputs, kept_value_maps,
};
use bvw_terrain_core::materials::Materials;
use bvw_terrain_core::noise::ColumnBox;
use bvw_terrain_core::precompute::{
    Input, InputProblem, Options, PaintedMapCells, PrecomputedTerrain, Stage,
    columns_per_level, precompute,
};
use bvw_terrain_core::settings::{Fill, StackEntryKind, TerrainSettings};
use bvw_terrain_core::stream_power::Change;
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::value_map::ValueMaps;
use bvw_terrain_core::{
    MADE_BY, PaintedMapSection, PaintedMapSectionKind, PaintedMapSectionProblem,
};
use bvw_world_file::manifest::{SectionContent, SectionEntry};
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::{
    BuiltInPlane, ColumnPlanes, PlaneName,
};
use bvw_world_file::precomputed_terrain::hint_bounds::{BoundsPlane, HintBounds};
use bvw_world_file::precomputed_terrain::{CueReading, PlaneLists, planes_of};
use glam::{IVec2, UVec2};
use uuid::Uuid;

/// The region edge of most tests: the least a world file allows, so that a
/// small rectangle is a few regions wide.
const EDGE: u32 = 32;

/// Returns the fixture's settings over the rectangle from `from` to `to`,
/// with a fill margin of 12.
fn over(from: [i64; 2], to: [i64; 2]) -> TerrainSettings {
    let mut settings = common::settings();
    settings.rectangle = stacks::rectangle(from, to);
    settings.fill_margin = 12.0;
    // The rivers and lakes pass has its own tests: these read the columns
    // of a terrain without water.
    settings.water.enabled = false;
    settings
}

/// Returns the input of `settings` with the fixture's material table, no
/// painted maps and a region edge of `edge`.
fn input(settings: TerrainSettings, edge: u32) -> Input {
    Input {
        settings,
        materials: common::materials(),
        painted_maps: Vec::new(),
        region_edge: edge,
    }
}

/// Returns options of `threads` threads and no hook.
fn threads(threads: usize) -> Options {
    Options {
        threads,
        on_thread_start: None,
        previous: None,
    }
}

/// Precomputes `settings` at `edge` on `count` threads.
fn precomputed(settings: TerrainSettings, edge: u32, count: usize) -> PrecomputedTerrain {
    precompute(input(settings, edge), threads(count))
        .expect("the input is checked")
        .wait()
}

/// Returns the surface of `settings` with the change each erosion step's
/// stream power keeps in `terrain`, which its precomputed columns read.
fn eroded(settings: &TerrainSettings, terrain: &PrecomputedTerrain) -> Surface {
    eroded_with(settings, &ValueMaps::new(), terrain)
}

/// Returns [`eroded`]'s surface reading the value maps `maps`.
fn eroded_with(
    settings: &TerrainSettings,
    maps: &ValueMaps,
    terrain: &PrecomputedTerrain,
) -> Surface {
    let mut surface = Surface::with_value_maps(settings, maps);
    for kept in terrain.kept_results() {
        let Some(Stage::StreamPower(step)) = Stage::named(kept.name()) else {
            continue;
        };
        let part = bvw_world_file::Compression::Deflate
            .decompress(kept.object().bytes().to_vec(), usize::MAX)
            .expect("the kept result inflates");
        let change = Change::decode(&part[32..]).expect("the change decodes");
        assert!(surface.set_stream_power(step, Arc::new(change)));
    }
    surface
}

/// Returns the planes of the region of columns `key`.
fn decoded(terrain: &PrecomputedTerrain, key: ColumnsKey) -> ColumnPlanes {
    terrain
        .decode(key)
        .expect("the region is listed")
        .expect("the region decodes")
}

/// Returns the key of the region of columns at `position` at `level`.
fn key(position: [i32; 2], level: u8) -> ColumnsKey {
    ColumnsKey {
        position: IVec2::from_array(position),
        level,
    }
}

/// A cell's kept values, read from its region's planes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cell {
    kept: KeptColumn,
    river_offset: [i32; 2],
    fields: Vec<i32>,
}

/// Returns the cell `(i, j)` of `planes`.
fn cell(planes: &ColumnPlanes, fields: &[KeptInput], place: [u32; 2]) -> Cell {
    let at = UVec2::from_array(place);
    let value = |plane: BuiltInPlane| {
        planes
            .plane(&PlaneName::BuiltIn(plane))
            .expect("version 0 writes the plane")
            .value(at)
    };
    let present = |plane: BuiltInPlane| value(plane).expect("the plane holds a value");
    let shield = match (
        value(BuiltInPlane::CaveShieldFrom),
        value(BuiltInPlane::CaveShieldTo),
    ) {
        (Some(from), Some(to)) => Some([from, to]),
        _ => None,
    };
    assert_eq!(present(BuiltInPlane::WaterKind), 0, "every column is dry");
    Cell {
        kept: KeptColumn {
            surface: present(BuiltInPlane::Surface),
            slope: present(BuiltInPlane::Slope),
            distance_to_water: present(BuiltInPlane::DistanceToWater),
            nearest_water: None,
            water_level: value(BuiltInPlane::WaterLevel),
            flow: present(BuiltInPlane::Flow),
            cave_shield: shield,
            river_offset: [0, 0],
        },
        river_offset: [
            present(BuiltInPlane::RiverOffsetX),
            present(BuiltInPlane::RiverOffsetZ),
        ],
        fields: fields
            .iter()
            .map(|input| {
                let plane = match input {
                    KeptInput::Key(key) => planes
                        .plane(&PlaneName::Field(key.to_string()))
                        .or_else(|| planes.plane(&PlaneName::ValueMap(key.to_string()))),
                    KeptInput::Cue { cue, reading } => {
                        planes.plane(&PlaneName::CueReading(CueReading {
                            cue: cue.to_string(),
                            reading: reading.name().to_owned(),
                        }))
                    }
                };
                plane
                    .expect("a plane per kept input")
                    .value(at)
                    .expect("a field's value is present")
            })
            .collect(),
    }
}

/// Returns the cell that live columns' evaluation gives the column
/// `column` of `settings`: its own values within the rectangle, and the
/// fill column with its fields at 0 beyond it.
fn live(surface: &Surface, column: [i64; 2]) -> Cell {
    let at = column.map(|along| i32::try_from(along).expect("within an i32"));
    match surface.column(at) {
        Some(values) => Cell {
            kept: values.kept,
            river_offset: [0, 0],
            fields: values.kept_fields,
        },
        None => Cell {
            kept: surface.fill_column(),
            river_offset: [0, 0],
            fields: vec![0; surface.kept_inputs().len()],
        },
    }
}

/// Returns the column at the minimum corner of the cell `(i, j)` of the
/// region of columns `key`.
fn corner(key: ColumnsKey, [i, j]: [u32; 2], edge: u32) -> [i64; 2] {
    let along = |position: i32, cell: u32| {
        i64::from(position) * i64::from(edge) + (i64::from(cell) << key.level)
    };
    [along(key.position.x, i), along(key.position.y, j)]
}

// The entry point.

#[test]
fn input_the_checker_refuses_is_refused_listing_every_problem() {
    let mut settings = over([0, 0], [64, 64]);
    settings.fill_margin = -1.0;
    let painted_map = settings.painted_maps[0].key;
    let nowhere = Uuid::from_u128(7);
    let mut input = input(settings, 48);
    input.painted_maps = vec![
        PaintedMapCells {
            section: PaintedMapSection {
                id: 3,
                painted_map: nowhere,
                kind: PaintedMapSectionKind::ValueMap,
            },
            regions: Vec::new(),
        },
        PaintedMapCells {
            section: PaintedMapSection {
                id: 4,
                painted_map,
                kind: PaintedMapSectionKind::CueMap,
            },
            regions: Vec::new(),
        },
        PaintedMapCells {
            section: PaintedMapSection {
                id: 5,
                painted_map,
                kind: PaintedMapSectionKind::CueMap,
            },
            regions: Vec::new(),
        },
    ];
    let expected_settings = input.settings.check(Some(&input.materials));
    assert_eq!(expected_settings.len(), 1, "{expected_settings:?}");

    let problems = precompute(input, threads(2))
        .err()
        .expect("the input is refused");

    assert_eq!(
        problems[0],
        InputProblem::Settings(expected_settings[0].clone())
    );
    assert!(matches!(
        problems[1],
        InputProblem::PaintedMapSection(PaintedMapSectionProblem::NoPaintedMap {
            section: 3,
            ..
        })
    ));
    assert!(
        problems.iter().any(|problem| matches!(
            problem,
            InputProblem::PaintedMapSection(PaintedMapSectionProblem::SeveralSections {
                sections,
                ..
            }) if sections == &vec![4, 5]
        )),
        "{problems:?}"
    );
    assert_eq!(problems.last(), Some(&InputProblem::RegionEdge(48)));
    assert_eq!(
        problems.last().unwrap().to_string(),
        "the region edge is 48, where it must be a power of two of 32 or more"
    );
}

#[test]
fn precompute_requires_an_addressable_grid_only_when_stream_power_runs() {
    let settings = over([0, 0], [64, 64]);
    let index = settings
        .stack
        .iter()
        .position(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .expect("an erosion step");
    for spacing in [0.0_f64.next_up(), 0.000_000_01_f64] {
        let mut settings = settings.clone();
        let entry = &mut settings.stack[index];
        entry.enabled = true;
        let StackEntryKind::ErosionStep(erosion) = &mut entry.kind else {
            panic!("an erosion step");
        };
        erosion.stream_power.enabled = true;
        erosion.stream_power.node_spacing = spacing;
        let problems = precompute(input(settings.clone(), EDGE), threads(1))
            .err()
            .expect("the grid can't fit in the target's address space");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(!matches!(problems[0], InputProblem::Settings(_)));
        assert!(problems[0].to_string().contains("stream power grid"));

        settings.stack[index].enabled = false;
        let run = precompute(input(settings, EDGE), threads(1))
            .expect("a disabled erosion step needs no grid");
        assert_eq!(run.stages(), vec![Stage::Columns]);
        run.wait();
    }
}

#[test]
fn settings_of_a_version_this_release_doesnt_make_are_refused() {
    let mut settings = over([0, 0], [64, 64]);
    settings.algorithm_version = bvw_terrain_core::AlgorithmVersion(1);

    let problems = precompute(input(settings, EDGE), threads(1))
        .err()
        .expect("the input is refused");

    assert_eq!(
        problems,
        [InputProblem::AlgorithmVersion(
            bvw_terrain_core::AlgorithmVersion(1)
        )]
    );
}

#[test]
fn a_run_has_its_erosion_steps_stream_power_then_the_columns_stage_and_ends_at_its_end() {
    let mut settings = over([0, 0], [40, 40]);
    settings.water.enabled = true;
    let erosion = settings
        .stack
        .iter()
        .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .unwrap()
        .key;
    let run = precompute(input(settings, EDGE), threads(2)).unwrap();

    assert_eq!(
        run.stages(),
        [
            Stage::StreamPower(erosion),
            Stage::RiversAndLakes,
            Stage::Columns
        ]
    );
    let progress = run.progress();
    assert_eq!(progress.stage, 0);
    assert!((0.0..=1.0).contains(&progress.fraction), "{progress:?}");
    #[cfg(not(target_arch = "wasm32"))]
    {
        while !run.is_finished() {
            std::thread::yield_now();
        }
        assert_eq!(run.progress().fraction, 1.0);
    }
    run.wait();
}

#[test]
fn the_thread_count_defaults_to_the_hardware_threads() {
    let expected = std::thread::available_parallelism().map_or(1, usize::from);

    assert_eq!(Options::default().threads, expected);
    assert!(Options::default().on_thread_start.is_none());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn the_hook_runs_once_at_the_start_of_each_thread_before_its_work() {
    let started = Arc::new(std::sync::Mutex::new(Vec::new()));
    let hook = {
        let started = Arc::clone(&started);
        Arc::new(move || {
            started.lock().unwrap().push(std::thread::current().id());
        })
    };
    let options = Options {
        threads: 3,
        on_thread_start: Some(hook),
        previous: None,
    };

    let run = precompute(input(over([-64, -64], [64, 64]), EDGE), options).unwrap();
    run.wait();

    let started = started.lock().unwrap();
    assert_eq!(started.len(), 3);
    let mut distinct = started.clone();
    distinct.sort_by_key(|id| format!("{id:?}"));
    distinct.dedup();
    assert_eq!(distinct.len(), 3, "each thread runs it once");
    assert!(!started.contains(&std::thread::current().id()));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn dropping_the_run_stops_its_threads_within_a_second() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Counts down the threads alive when its thread exits.
    struct Alive(Arc<AtomicUsize>);
    impl Drop for Alive {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    thread_local! {
        static ALIVE: std::cell::RefCell<Option<Alive>> = const { std::cell::RefCell::new(None) };
    }
    let alive = Arc::new(AtomicUsize::new(0));
    let hook = {
        let alive = Arc::clone(&alive);
        Arc::new(move || {
            alive.fetch_add(1, Ordering::SeqCst);
            ALIVE.with(|slot| *slot.borrow_mut() = Some(Alive(Arc::clone(&alive))));
        })
    };
    let options = Options {
        threads: 4,
        on_thread_start: Some(hook),
        previous: None,
    };
    let run =
        precompute(input(over([-4096, -4096], [4096, 4096]), EDGE), options).unwrap();
    while alive.load(Ordering::SeqCst) < 4 || run.progress().fraction == 0.0 {
        std::thread::yield_now();
    }
    assert!(!run.is_finished());

    drop(run);
    let dropped = std::time::Instant::now();
    while alive.load(Ordering::SeqCst) > 0 {
        assert!(
            dropped.elapsed() < std::time::Duration::from_secs(1),
            "{} threads still run a second after the drop",
            alive.load(Ordering::SeqCst)
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

// The precomputed columns.

#[test]
fn every_region_of_columns_that_meets_the_rectangle_is_listed_at_every_level() {
    let terrain = precomputed(over([-40, -20], [30, 12]), EDGE, 2);

    assert_eq!(terrain.top_level(), 15);
    let at = |level: u8| -> Vec<[i32; 2]> {
        terrain
            .columns()
            .iter()
            .filter(|(key, _)| key.level == level)
            .map(|(key, _)| key.position.to_array())
            .collect()
    };
    // x from −40 to 30 meets the regions from −64 to 32, z from −20 to 12
    // those from −32 to 32.
    assert_eq!(
        at(0),
        [[-2, -1], [-1, -1], [0, -1], [-2, 0], [-1, 0], [0, 0]]
    );
    // A level-1 region spans 64 columns.
    assert_eq!(at(1), [[-2, -2], [0, -2], [-2, 0], [0, 0]]);
    assert_eq!(at(2), [[-4, -4], [0, -4], [-4, 0], [0, 0]]);
    assert_eq!(at(15), [[-32768, -32768], [0, -32768], [-32768, 0], [0, 0]]);
    assert_eq!(terrain.columns().len(), 6 + 15 * 4);
    let planes = decoded(&terrain, key([0, 0], 15));
    assert_eq!(planes.region_edge(), EDGE);
    for (_, plane) in planes.planes() {
        assert_eq!(plane.size(), UVec2::splat(EDGE));
    }
    assert!(terrain.decode(key([1, 0], 0)).is_none());
}

#[test]
fn each_cell_holds_its_minimum_corners_column_from_live_columns_evaluation() {
    let settings = over([-40, -20], [30, 12]);
    let fields = kept_inputs(&settings);
    assert!(!fields.is_empty());
    let terrain = precomputed(settings.clone(), EDGE, 3);
    let surface = eroded(&settings, &terrain);

    let mut inside = 0;
    for level in 0..=5 {
        for (key, _) in terrain
            .columns()
            .iter()
            .filter(|(key, _)| key.level == level)
        {
            let planes = decoded(&terrain, *key);
            for j in 0..EDGE {
                for i in 0..EDGE {
                    let column = corner(*key, [i, j], EDGE);
                    let expected = live(&surface, column);
                    if surface.contains(column) {
                        inside += 1;
                    }
                    assert_eq!(
                        cell(&planes, &fields, [i, j]),
                        expected,
                        "cell ({i}, {j}) of {key:?}"
                    );
                }
            }
        }
    }
    // Every column of the rectangle at level 0, and a quarter as many at
    // level 1, and so on.
    assert!(inside > 70 * 32, "{inside}");
}

#[test]
fn with_a_painted_value_map_each_cell_holds_live_columns_evaluation_of_its_cells() {
    let settings = over([-40, -20], [30, 12]);
    let calm = painted::calm();
    let regions = painted::regions(EDGE, [-6, -5], [3, 4], painted::wave);
    let maps = painted::maps(&[(calm, &regions)]);
    let fields = kept_inputs(&settings);
    let mut input = input(settings.clone(), EDGE);
    input.painted_maps = vec![painted::section(7, calm, &regions)];
    let terrain = precompute(input, threads(3))
        .expect("the input is checked")
        .wait();
    let surface = eroded_with(&settings, &maps, &terrain);
    assert_eq!(surface.kept_value_maps(), [calm]);
    assert_eq!(terrain.plane_lists().value_maps, [painted::CALM]);

    let mut painted_cells = 0;
    for level in 0..=5 {
        for (key, _) in terrain
            .columns()
            .iter()
            .filter(|(key, _)| key.level == level)
        {
            let planes = decoded(&terrain, *key);
            for j in 0..EDGE {
                for i in 0..EDGE {
                    let column = corner(*key, [i, j], EDGE);
                    let expected = live(&surface, column);
                    painted_cells += usize::from(expected.fields.last() != Some(&0));
                    assert_eq!(
                        cell(&planes, &fields, [i, j]),
                        expected,
                        "cell ({i}, {j}) of {key:?}"
                    );
                }
            }
        }
    }
    assert!(painted_cells > 1_000, "{painted_cells}");
}

#[test]
fn a_cell_beyond_the_rectangle_holds_a_floor_fills_column_whatever_the_fill() {
    let mut settings = over([0, 0], [40, 40]);
    settings.fill = Fill::None;
    settings.fill_height = 17.5;
    let fields = kept_inputs(&settings);
    let terrain = precomputed(settings, EDGE, 1);

    let planes = decoded(&terrain, key([1, 1], 0));

    let expected = Cell {
        kept: KeptColumn::dry(17 * 256 + 128, 0),
        river_offset: [0, 0],
        fields: vec![0; fields.len()],
    };
    assert_eq!(cell(&planes, &fields, [8, 8]), expected);
    assert_eq!(expected.kept.distance_to_water, 25);
    assert_eq!(expected.kept.flow, 0);
}

#[test]
fn the_built_in_planes_are_version_0s_ten_and_every_column_is_dry() {
    let terrain = precomputed(over([0, 0], [40, 40]), EDGE, 2);

    let names = [
        "surface",
        "slope",
        "distance_to_water",
        "water_kind",
        "water_level",
        "flow",
        "cave_shield_from",
        "cave_shield_to",
        "river_offset_x",
        "river_offset_z",
    ];
    assert_eq!(terrain.plane_lists().planes, names);
    let planes = decoded(&terrain, key([0, 0], 0));
    let plane = |name: BuiltInPlane| planes.plane(&PlaneName::BuiltIn(name)).unwrap();
    for name in [
        BuiltInPlane::WaterLevel,
        BuiltInPlane::CaveShieldFrom,
        BuiltInPlane::CaveShieldTo,
    ] {
        assert!(plane(name).values().iter().all(Option::is_none), "{name}");
    }
    for (name, value) in [
        (BuiltInPlane::DistanceToWater, 25),
        (BuiltInPlane::WaterKind, 0),
        (BuiltInPlane::Flow, 0),
        (BuiltInPlane::RiverOffsetX, 0),
        (BuiltInPlane::RiverOffsetZ, 0),
    ] {
        assert!(
            plane(name).values().iter().all(|v| *v == Some(value)),
            "{name}"
        );
    }
}

#[test]
fn a_plane_is_kept_per_field_the_runtime_half_follows_sorted_by_key() {
    let settings = over([0, 0], [40, 40]);
    let followed = kept_fields(&settings);
    let unfollowed: Vec<Uuid> = settings
        .noise_fields
        .iter()
        .map(|field| field.key)
        .filter(|key| !followed.contains(key))
        .collect();
    assert!(
        !unfollowed.is_empty(),
        "the fixture has a field only the stack follows"
    );
    let terrain = precomputed(settings, EDGE, 2);

    let lists = terrain.plane_lists();
    let mut sorted = lists.fields.clone();
    sorted.sort();
    assert_eq!(lists.fields, sorted);
    assert_eq!(
        lists.fields,
        followed.iter().map(Uuid::to_string).collect::<Vec<_>>()
    );
    // The cue readings the fixture's rules and carvers follow, sorted by
    // the cue's key and then the reading's name.
    let cues = bvw_terrain_core::column::kept_cue_readings(terrain.settings());
    assert!(!cues.is_empty());
    assert_eq!(
        lists
            .cue_readings
            .iter()
            .map(|reading| (reading.cue.clone(), reading.reading.clone()))
            .collect::<Vec<_>>(),
        cues.iter()
            .map(|(cue, reading)| (cue.to_string(), reading.name().to_owned()))
            .collect::<Vec<_>>()
    );
    let mut sorted = lists.cue_readings.clone();
    sorted.sort();
    assert_eq!(lists.cue_readings, sorted);
    // The fixture's value map Calm, which a material rule follows.
    assert_eq!(lists.value_maps.len(), 1);
    assert_eq!(
        lists.value_maps,
        kept_value_maps(terrain.settings())
            .iter()
            .map(Uuid::to_string)
            .collect::<Vec<_>>()
    );
    let planes = decoded(&terrain, key([0, 0], 0));
    for key in unfollowed {
        assert!(planes.plane(&PlaneName::Field(key.to_string())).is_none());
    }
}

#[test]
fn a_run_works_out_the_columns_its_count_per_level_gives() {
    for (from, to) in [
        ([-40, -20], [30, 12]),
        ([7, -3], [9, 70]),
        ([0, 0], [64, 64]),
    ] {
        let settings = over(from, to);
        let counted = columns_per_level(&settings);
        let terrain = precomputed(settings, EDGE, 2);

        assert_eq!(terrain.columns_worked_out(), counted, "{from:?} to {to:?}");
    }
    // Worked by hand: 70 × 32 columns at level 0; at level 1 the even
    // columns, 35 × 16; at level 2 the multiples of 4 from −40 to 28 and
    // −20 to 8, 18 × 8; and from level 6 the column (0, 0) alone.
    let counted = columns_per_level(&over([-40, -20], [30, 12]));
    assert_eq!(counted[..3], [70 * 32, 35 * 16, 18 * 8]);
    assert_eq!(counted[6..], [1; 10]);
}

#[test]
fn each_coarse_level_holds_level_0s_values_at_its_cells_minimum_corners() {
    let settings = over([-50, -30], [41, 33]);
    let fields = kept_inputs(&settings);
    let surface = Surface::new(&settings);
    let terrain = precomputed(settings, EDGE, 2);
    let level_zero = |column: [i64; 2]| {
        let position = column.map(|along| along.div_euclid(i64::from(EDGE)) as i32);
        let place = column.map(|along| along.rem_euclid(i64::from(EDGE)) as u32);
        cell(&decoded(&terrain, key(position, 0)), &fields, place)
    };

    let mut checked = 0;
    for level in 1..=5 {
        for (key, _) in terrain
            .columns()
            .iter()
            .filter(|(key, _)| key.level == level)
        {
            let planes = decoded(&terrain, *key);
            for j in 0..EDGE {
                for i in 0..EDGE {
                    let column = corner(*key, [i, j], EDGE);
                    if surface.contains(column) {
                        assert_eq!(
                            cell(&planes, &fields, [i, j]),
                            level_zero(column),
                            "cell ({i}, {j}) of {key:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 91 * 63 / 4, "{checked}");
}

#[test]
fn each_part_is_a_deflated_column_planes_part() {
    let terrain = precomputed(over([0, 0], [40, 40]), EDGE, 2);

    let (_, object) = &terrain.columns()[0];
    let raw = bvw_world_file::Compression::Deflate
        .decompress(object.bytes().to_vec(), usize::MAX)
        .unwrap();
    let planes = ColumnPlanes::decode(&raw, EDGE, terrain.plane_lists()).unwrap();
    assert_eq!(
        bvw_world_file::Compression::Deflate.compress(planes.encode()),
        &object.bytes()[..]
    );
    assert_eq!(
        object.hash(),
        bvw_world_file::ObjectHash::of(object.bytes())
    );
    assert_eq!(object.size(), object.bytes().len() as u64);
}

// The hint bounds.

/// Returns the exact hint bounds of the level-`level` chunk column at
/// `at`, worked out from the level-0 columns of its footprint, read from
/// `terrain`'s parts, with the fill beyond the rectangle.
fn exact_bounds(
    terrain: &PrecomputedTerrain,
    settings: &TerrainSettings,
    level: u8,
    at: [i64; 2],
) -> [Option<i32>; 5] {
    let fields = kept_inputs(settings);
    let materials = Materials::new(settings);
    let surface = Surface::new(settings);
    let span = 32i64 << level;
    let mut highest = f64::NEG_INFINITY;
    let mut lowest = f64::INFINITY;
    let mut base_top = f64::INFINITY;
    let mut beyond = false;
    let mut add = |kept: &KeptColumn, values: &[f64]| {
        let height = kept.surface();
        let column = materials.column(kept, values);
        let base = materials.base_top(column.view());
        if height > highest {
            highest = height;
        }
        if height < lowest {
            lowest = height;
        }
        if base < base_top || base.is_nan() {
            base_top = base;
        }
    };
    let mut regions = std::collections::BTreeMap::new();
    for z in at[1] * span..(at[1] + 1) * span {
        for x in at[0] * span..(at[0] + 1) * span {
            if !surface.contains([x, z]) {
                beyond = true;
                continue;
            }
            let position = [x, z].map(|along| along.div_euclid(i64::from(EDGE)) as i32);
            let place = [x, z].map(|along| along.rem_euclid(i64::from(EDGE)) as u32);
            let planes = regions
                .entry(position)
                .or_insert_with(|| decoded(terrain, key(position, 0)));
            let cell = cell(planes, &fields, place);
            let values: Vec<f64> = cell
                .fields
                .iter()
                .map(|v| fixed::value(*v, fixed::FIELD))
                .collect();
            add(&cell.kept, &values);
        }
    }
    let floor = |value: f64| match value == f64::NEG_INFINITY || value.is_nan() {
        true => i32::MIN,
        false => value.floor() as i32,
    };
    let mut bounds = [
        Some(highest.ceil() as i32),
        Some(floor(lowest)),
        None,
        None,
        Some(floor(base_top)),
    ];
    if beyond {
        match settings.fill {
            Fill::Floor => {
                let fill = KeptColumn::fill(settings);
                let base = materials
                    .base_top(materials.column(&fill, &vec![0.0; fields.len()]).view());
                let height = fill.surface();
                bounds[0] = bounds[0].max(Some(height.ceil() as i32));
                bounds[1] = bounds[1].min(Some(floor(height)));
                bounds[4] = bounds[4].min(Some(floor(base)));
            }
            Fill::None => {
                bounds[1] = Some(i32::MIN);
                bounds[4] = Some(i32::MIN);
            }
        }
    }
    bounds
}

/// Returns the stored hint bounds of the level-`level` chunk column at
/// `at`, or none where it isn't stored.
fn stored(bounds: &HintBounds, level: u8, at: [i64; 2]) -> Option<[Option<i32>; 5]> {
    let level = &bounds.levels()[level as usize];
    let place = [
        at[0] - i64::from(level.first().x),
        at[1] - i64::from(level.first().y),
    ];
    let counts = level.counts();
    let holds = (0..i64::from(counts.x)).contains(&place[0])
        && (0..i64::from(counts.y)).contains(&place[1]);
    holds.then(|| {
        let place = UVec2::new(place[0] as u32, place[1] as u32);
        BoundsPlane::ALL.map(|plane| level.plane(plane).unwrap().value(place))
    })
}

/// Returns the chunk columns at `level` that meet the rectangle from
/// `from` to `to`.
fn chunk_columns(from: [i64; 2], to: [i64; 2], level: u8) -> Vec<[i64; 2]> {
    let span = 32i64 << level;
    let mut columns = Vec::new();
    for z in from[1].div_euclid(span)..=(to[1] - 1).div_euclid(span) {
        for x in from[0].div_euclid(span)..=(to[0] - 1).div_euclid(span) {
            columns.push([x, z]);
        }
    }
    columns
}

#[test]
fn the_stored_hint_bounds_are_the_exact_bounds_of_each_footprint_rounded_outward() {
    for fill in [Fill::Floor, Fill::None] {
        let (from, to) = ([-70, -45], [53, 40]);
        let mut settings = over(from, to);
        settings.fill = fill;
        let terrain = precomputed(settings.clone(), EDGE, 2);
        let bounds = terrain
            .decode_hint_bounds()
            .expect("a run gives hint bounds")
            .unwrap();

        assert_eq!(bounds.levels().len(), 16);
        for level in 0..=5 {
            let expected = chunk_columns(from, to, level);
            let stored_level = &bounds.levels()[level as usize];
            assert_eq!(
                (stored_level.counts().x * stored_level.counts().y) as usize,
                expected.len()
            );
            for at in expected {
                assert_eq!(
                    stored(&bounds, level, at),
                    Some(exact_bounds(&terrain, &settings, level, at)),
                    "{fill:?}: the chunk column {at:?} at level {level}"
                );
            }
        }
        assert_eq!(bounds.levels()[15].counts(), UVec2::new(2, 2));
        assert_eq!(
            terrain.hint_bounds_planes(),
            [
                "highest_surface",
                "lowest_surface",
                "highest_water_top",
                "lowest_water_top",
                "base_top"
            ]
        );
    }
}

#[test]
fn along_every_edge_and_at_the_corners_stored_bounds_lie_within_bounds_over_a_box() {
    let (from, to) = ([-70, -45], [53, 40]);
    let settings = over(from, to);
    let materials = Materials::new(&settings);
    let terrain = precomputed(settings.clone(), EDGE, 2);
    let surface = eroded(&settings, &terrain);
    let bounds = terrain
        .decode_hint_bounds()
        .expect("a run gives hint bounds")
        .unwrap();
    let fill = KeptColumn::fill(&settings);
    let fill_base = materials.base_top(
        materials
            .column(&fill, &vec![0.0; kept_inputs(&settings).len()])
            .view(),
    );

    let mut across = 0;
    for level in 0..=3 {
        let span = 32i64 << level;
        for at in chunk_columns(from, to, level) {
            let footprint = [at[0] * span, at[1] * span];
            let crosses = (0..2).any(|axis| {
                footprint[axis] < from[axis] || footprint[axis] + span > to[axis]
            });
            if !crosses {
                continue;
            }
            across += 1;
            // Bounds over the box's columns within the rectangle, as a live
            // source gives them, and the fill's beyond.
            let clipped = ColumnBox {
                least: [0, 1].map(|axis| from[axis].max(footprint[axis]) as i32),
                most: [0, 1]
                    .map(|axis| (to[axis].min(footprint[axis] + span) - 1) as i32),
            };
            let live = surface.kept_bound(clipped).expect("part of it is within");
            let base = materials.base_top_over(&live);
            let height = fill.surface();
            let [highest, lowest, _, _, base_top] = stored(&bounds, level, at).unwrap();
            // Whole voxels, as the hint rule reads them, −∞ as `i32::MIN`.
            let up = |value: f64| value.ceil() as i32;
            let down = |value: f64| match value == f64::NEG_INFINITY {
                true => i32::MIN,
                false => value.floor() as i32,
            };
            let live_highest = up(live.surface.kept_surface.most).max(up(height));
            let live_lowest = down(live.surface.kept_surface.least).min(down(height));
            let base_down = down(base).min(down(fill_base));
            assert!(highest.unwrap() <= live_highest, "{at:?} at {level}");
            assert!(lowest.unwrap() >= live_lowest, "{at:?} at {level}");
            assert!(base_top.unwrap() >= base_down, "{at:?} at {level}");
        }
    }
    // Four edges at each of four levels, and their corners.
    assert!(across >= 16, "{across}");
}

// `PrecomputedTerrain`.

#[test]
fn identical_parts_are_kept_once_shared_by_hash() {
    let terrain = precomputed(over([0, 0], [40, 40]), EDGE, 4);

    // From level 6, a cell spans 64 columns, so each level's one region
    // holds the column (0, 0) in its first cell and the fill in the rest.
    let first = terrain.region(key([0, 0], 6)).unwrap();
    for level in 7..=15 {
        let object = terrain.region(key([0, 0], level)).unwrap();
        assert_eq!(object.hash(), first.hash(), "level {level}");
        assert!(Arc::ptr_eq(object.bytes(), first.bytes()), "level {level}");
    }
    assert_ne!(terrain.region(key([0, 0], 5)).unwrap().hash(), first.hash());
    let objects = terrain.objects();
    assert_eq!(objects.len(), terrain.columns().len() - 9);
    for (_, object) in terrain.columns() {
        assert!(Arc::ptr_eq(objects[&object.hash()].bytes(), object.bytes()));
    }
}

#[test]
fn the_sections_attributes_are_held_as_a_manifest_entry_writes_them() {
    let settings = over([0, 0], [40, 40]);
    let terrain = precomputed(settings.clone(), EDGE, 2);

    let columns = entry(terrain.columns_attributes().expect("a run gives columns"));
    let lists = PlaneLists::read(&columns).unwrap();
    assert_eq!(&lists, terrain.plane_lists());
    let attributes = columns.attributes();
    assert_eq!(attributes["top_level"], 15);
    assert_eq!(attributes["made_by"], "0.1.0");
    let bounds = entry(
        terrain
            .hint_bounds_attributes()
            .expect("a run gives hint bounds"),
    );
    assert_eq!(planes_of(&bounds).unwrap(), terrain.hint_bounds_planes());
    assert_eq!(bounds.attributes()["made_by"], "0.1.0");
    assert_eq!(terrain.made_by(), MADE_BY);
    assert_eq!(MADE_BY, env!("CARGO_PKG_VERSION"));
    assert_eq!(terrain.settings(), &settings);
    assert_eq!(terrain.materials(), &common::materials());
    assert_eq!(terrain.region_edge(), EDGE);
}

/// Returns a section entry with `attributes`.
fn entry(attributes: serde_json::Map<String, serde_json::Value>) -> SectionEntry {
    let mut entry = SectionEntry::new(
        1,
        "bvw:terrain-columns",
        "bvw:column-planes",
        "deflate",
        false,
        SectionContent::Unkeyed(bvw_world_file::ObjectRef {
            hash: bvw_world_file::ObjectHash::of(&[]),
            size: 0,
        }),
    );
    entry.set_attributes(attributes);
    entry
}

#[test]
fn a_decoded_regions_integers_turn_into_their_values_exactly() {
    let settings = over([0, 0], [40, 40]);
    let terrain = precomputed(settings.clone(), EDGE, 2);
    let surface = eroded(&settings, &terrain);

    let planes = decoded(&terrain, key([0, 0], 0));
    let values = surface.column([5, 7]).unwrap();
    let place = UVec2::new(5, 7);
    let height = planes
        .plane(&PlaneName::BuiltIn(BuiltInPlane::Surface))
        .unwrap()
        .value(place)
        .unwrap();
    let kept = fixed::value(height, fixed::HEIGHT);
    assert_eq!(kept, values.kept.surface());
    assert_eq!((kept * 256.0) as i32, height);
    assert_eq!(kept * 256.0, f64::from(height));
}

// Proving it.

#[test]
fn one_two_and_eight_threads_give_the_same_parts_bit_for_bit() {
    let settings = over([-75, -40], [60, 50]);

    let one = precomputed(settings.clone(), EDGE, 1);
    for count in [2, 8] {
        let other = precomputed(settings.clone(), EDGE, count);
        assert_eq!(other.columns(), one.columns(), "{count} threads");
        assert_eq!(other.hint_bounds(), one.hint_bounds(), "{count} threads");
    }
}

// Golden fixtures.

/// Returns the shared fixture on an unaligned rectangle with and without
/// gullies, and the materials settings on a rectangle aligned to regions.
fn golden_sets() -> [(&'static str, TerrainSettings); 3] {
    let mut fixture = common::settings();
    fixture.rectangle = stacks::rectangle([-40, -20], [30, 12]);
    fixture.fill_margin = 12.0;
    fixture.water.enabled = false;
    // The same, with its erosion step's gully filter on.
    let mut gullied = common::settings_with_gully_filters();
    gullied.rectangle = stacks::rectangle([-40, -20], [30, 12]);
    gullied.fill_margin = 12.0;
    gullied.water.enabled = false;
    let mut materials = stacks::materials_settings();
    materials.water.enabled = false;
    materials.rectangle = stacks::rectangle([0, 0], [64, 32]);
    materials.fill_margin = 10.0;
    [
        ("the fixture, unaligned", fixture),
        ("the fixture with its gully filter, unaligned", gullied),
        ("the materials set, aligned", materials),
    ]
}

#[test]
fn the_precompute_is_golden() {
    let mut entries = golden::Entries::default();
    for (set, settings) in golden_sets() {
        let surface = Surface::new(&settings);
        let terrain = precompute(input(settings, EDGE), Options::default())
            .unwrap()
            .wait();
        for level in 0..=15 {
            // The surface, the slope and the noise fields of every cell
            // within the rectangle, region by region: the cells beyond it
            // hold the fill column, and the built-in planes of the water
            // a dry column's, which the tests above check.
            let mut values = Vec::new();
            // Each region's planes whole, as the blake3 hash of their
            // encoding before compression, which covers every plane and
            // cell.
            let mut parts = Vec::new();
            for (key, _) in terrain
                .columns()
                .iter()
                .filter(|(key, _)| key.level == level)
            {
                let planes = decoded(&terrain, *key);
                let position = [key.position.x, key.position.y].map(|v| v as u32 as u64);
                values.extend(position);
                parts.extend(position);
                let hash = blake3::hash(&planes.encode());
                parts.extend(
                    hash.as_bytes()
                        .chunks(8)
                        .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap())),
                );
                let varying: Vec<_> = planes
                    .planes()
                    .iter()
                    .filter(|(name, _)| {
                        !matches!(name, PlaneName::BuiltIn(plane)
                            if ![BuiltInPlane::Surface, BuiltInPlane::Slope].contains(plane))
                    })
                    .collect();
                for j in 0..EDGE {
                    for i in 0..EDGE {
                        if !surface.contains(corner(*key, [i, j], EDGE)) {
                            continue;
                        }
                        for (_, plane) in &varying {
                            let value = plane.value(UVec2::new(i, j)).unwrap();
                            values.push(value as u32 as u64);
                        }
                    }
                }
            }
            entries.integers(
                format!("{set}: the surface, slope and fields at level {level}"),
                values,
            );
            entries.integers(format!("{set}: the parts at level {level}"), parts);
        }
        let bounds = terrain
            .decode_hint_bounds()
            .expect("a run gives hint bounds")
            .unwrap();
        let mut values = Vec::new();
        for level in bounds.levels() {
            values.extend([level.first().x, level.first().y].map(|v| v as u32 as u64));
            values.extend([level.counts().x, level.counts().y].map(u64::from));
            for (_, plane) in level.planes() {
                values.extend(
                    plane
                        .values()
                        .iter()
                        .map(|v| v.map_or(u64::MAX, |v| v as u32 as u64)),
                );
            }
        }
        entries.integers(format!("{set}: the hint bounds"), values);
    }
    golden::fixture!("precompute").check(&entries);
}

/// Precomputes 1,024 × 1,024 columns under a noise layer over one field of
/// 5 octaves, and prints the time and the parts' size. Run by hand, in
/// release:
///
/// ```text
/// cargo test --release -p bvw_terrain_core --features precompute \
///     --test precompute -- --ignored --nocapture report_
/// ```
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "a timing, run by hand in release"]
fn report_the_precompute_of_a_million_columns() {
    use bvw_terrain_core::settings::{Blend, Style};

    let mut field = noise::field(1, 7, Style::Fbm);
    field.octaves = 5;
    let height = noise::over(field.key, &[(-1.0, -60.0), (1.0, 60.0)]);
    let layer = stacks::layer(2, Blend::Add, height, 1.0.into(), 0.0.into());
    let mut settings = stacks::plain(0.0, vec![layer], [-512, -512], [512, 512]);
    settings.noise_fields = vec![field];
    report("1,024 × 1,024 columns, one field of 5 octaves", settings);
}

/// Precomputes the bar-weight reference terrain without erosion over its
/// rectangle, 4,096 a side, with no soil layers or rules, as the panel's
/// estimate takes it, then with them, and prints the time and the parts'
/// size of each. Run by
/// hand, in release, as the test above.
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "a timing, run by hand in release"]
fn report_the_precompute_of_the_bar_weight_reference_terrain() {
    report("the bar-weight reference terrain", stacks::bar_weight());
    report(
        "the bar-weight reference terrain with its soil layers and rules",
        stacks::bar_weight_materials(),
    );
}

/// Precomputes `settings` at a region edge of 128 on 8 threads, the count
/// the panel's estimate is given, and prints the time and the parts' size.
#[cfg(not(target_arch = "wasm32"))]
fn report(name: &str, settings: TerrainSettings) {
    let count = 8;
    let options = threads(count);
    let started = std::time::Instant::now();
    let terrain = precompute(input(settings, 128), options).unwrap().wait();
    let time = started.elapsed();
    let all: u64 = terrain
        .columns()
        .iter()
        .map(|(_, object)| object.size())
        .sum();
    let kept: u64 = terrain.objects().values().map(|object| object.size()).sum();
    println!(
        "{name}: {:.2} s on {count} threads; {} parts, {} distinct, {:.1} MB kept \
         ({:.1} MB listed), hint bounds {:.1} KB",
        time.as_secs_f64(),
        terrain.columns().len(),
        terrain.objects().len(),
        kept as f64 / 1e6,
        all as f64 / 1e6,
        terrain
            .hint_bounds()
            .expect("a run gives hint bounds")
            .size() as f64
            / 1e3,
    );
}
