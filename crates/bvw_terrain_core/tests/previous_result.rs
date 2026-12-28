//! The terrain precompute from a previous result: what a change of the
//! inputs reaches, the stages, regions of columns and hint bounds a run
//! keeps, and a previous result put together from stored parts. The tests
//! with a pass over the whole world are the crate's own, beside its test
//! pass.

#![cfg(feature = "precompute")]

mod common;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_terrain_core::column::kept_fields;
use bvw_terrain_core::precompute::{
    Input, Options, PrecomputedTerrain, Stage, StageProgress, StageResult, StoredColumns,
    StoredHintBounds, StoredParts, StoredPartsProblem, Work, precompute, reach,
};
use bvw_terrain_core::settings::{
    CaveCarver, CaveShape, ConditionKind, PaintedMap, PaintedMapKind, TerrainSettings,
};
use bvw_terrain_core::{AlgorithmVersion, BuiltInInput, Input as CurveInput, MADE_BY};
use bvw_world_file::painted_maps::ValueCells;
use bvw_world_file::part_index::ColumnsKey;

/// The region edge of the tests: the least a world file allows, so that a
/// small rectangle is a few regions wide.
const EDGE: u32 = 32;

/// Returns the materials set, with soil layers and material rules, over a
/// rectangle 5 × 3 regions of columns wide at level 0, not aligned to them.
fn settings() -> TerrainSettings {
    let mut settings = stacks::materials_settings();
    settings.rectangle = stacks::rectangle([-40, -20], [70, 50]);
    settings.fill_margin = 10.0;
    // The rivers and lakes pass has its own tests.
    settings.water.enabled = false;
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

/// Checks that `terrain` holds the parts a whole run of its settings gives.
fn same_parts_as_a_whole_run(terrain: &PrecomputedTerrain) {
    let whole = run(terrain.settings().clone(), 2, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.plane_lists(), whole.plane_lists());
    assert_eq!(terrain.columns_inputs(), whole.columns_inputs());
    assert_eq!(terrain.hint_bounds_inputs(), whole.hint_bounds_inputs());
    for (key, _) in whole.columns() {
        assert_eq!(terrain.region_inputs(*key), whole.region_inputs(*key));
    }
}

/// Returns the settings with the moss rule's depth range starting at 8
/// voxels rather than 6.
fn moss_deeper(mut settings: TerrainSettings) -> TerrainSettings {
    let moss = &mut settings.material_rules[1];
    let ConditionKind::Range { from, .. } = &mut moss.conditions[0].kind else {
        panic!("the moss rule starts with a range");
    };
    *from = Some(8.0.into());
    settings
}

#[test]
fn a_run_without_a_previous_result_works_out_everything() {
    let terrain = run(settings(), 2, None);

    let work = terrain.work();
    assert_eq!(work.regions, terrain.columns().len());
    assert_eq!(work.decoded, 0);
    assert!(work.hint_bounds);
    assert!(terrain.columns_inputs().is_some());
    assert!(terrain.hint_bounds_inputs().is_some());
    assert!(terrain.kept_results().is_empty());
    let (stage, time) = terrain.stage_times()[0];
    assert_eq!(stage, Stage::Columns);
    assert!(time.whole);
}

#[test]
fn a_run_whose_every_stage_matches_gives_the_previous_result_back_at_once() {
    let previous = run(settings(), 2, None);

    let options = Options {
        threads: 2,
        on_thread_start: None,
        previous: Some(Arc::new(previous.clone())),
    };
    let run = precompute(input(settings()), options).unwrap();
    assert!(run.is_finished(), "it ends as it starts");
    assert_eq!(run.stage_progress(), [StageProgress::Kept]);
    let landed = run.take_landed();
    assert_eq!(landed.len(), 1);
    assert!(matches!(landed[0].result, StageResult::Columns(_)));
    let terrain = run.wait();

    assert!(terrain.work().is_none());
    assert_eq!(terrain.columns(), previous.columns());
    assert_eq!(terrain.hint_bounds(), previous.hint_bounds());
    assert_eq!(terrain.stage_times(), previous.stage_times());
    assert!(reach(&input(settings()), &previous).reaches_nothing());
}

#[test]
fn names_the_order_of_noise_fields_and_a_soil_layers_material_reach_nothing() {
    let previous = run(settings(), 2, None);
    let mut changed = settings();
    changed.noise_fields.reverse();
    for field in &mut changed.noise_fields {
        field.name = format!("{} again", field.name);
    }
    let material = changed.soil_layers[1].material;
    for layer in &mut changed.soil_layers {
        layer.name.clear();
        layer.material = material;
    }
    changed.material_rules[0].name = "Granite, renamed".into();

    assert!(reach(&input(changed.clone()), &previous).reaches_nothing());
    let terrain = run(changed.clone(), 2, Some(&previous));
    assert!(terrain.work().is_none());
    assert_eq!(
        terrain.settings(),
        &changed,
        "the run's settings, as they are"
    );
}

#[test]
fn a_material_rules_range_reaches_only_the_hint_bounds() {
    let previous = run(settings(), 2, None);
    let changed = moss_deeper(settings());

    let reached = reach(&input(changed.clone()), &previous);
    assert_eq!(reached.stage, None);
    assert_eq!(reached.regions, Some(Vec::new()));
    assert!(reached.hint_bounds);

    let terrain = run(changed, 3, Some(&previous));
    let level_zero = previous
        .columns()
        .iter()
        .filter(|(key, _)| key.level == 0)
        .count();
    assert_eq!(
        terrain.work(),
        Work {
            passes: 0,
            regions: 0,
            decoded: level_zero,
            hint_bounds: true,
        }
    );
    for ((key, object), (_, kept)) in terrain.columns().iter().zip(previous.columns()) {
        assert!(
            Arc::ptr_eq(object.bytes(), kept.bytes()),
            "{key:?} keeps its object"
        );
    }
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_soil_layers_thickness_changes_the_hint_bounds_from_the_kept_columns() {
    // Without material rules, the base top is the surface less the soil
    // layers' thickness.
    let mut settings = settings();
    settings.material_rules.clear();
    let previous = run(settings.clone(), 2, None);
    let mut changed = settings;
    changed.soil_layers[3].thickness = 6.5.into();

    let terrain = run(changed, 2, Some(&previous));
    assert_eq!(terrain.work().regions, 0);
    assert!(terrain.work().decoded > 0);
    assert_ne!(terrain.hint_bounds(), previous.hint_bounds());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn following_a_noise_field_that_wasnt_kept_works_out_every_region() {
    let mut settings = settings();
    let unkept = noise::field(901, 17, bvw_terrain_core::settings::Style::Billow);
    let unkept_key = unkept.key;
    settings.noise_fields.push(unkept);
    let kept = kept_fields(&settings);
    assert!(!kept.contains(&unkept_key));
    let previous = run(settings.clone(), 2, None);
    let mut changed = settings;
    let moss = &mut changed.material_rules[1];
    moss.conditions.push(bvw_terrain_core::settings::Condition {
        kind: stacks::range(CurveInput::Key(unkept_key), Some(0.0.into()), None),
        other_fields: Default::default(),
    });

    let reached = reach(&input(changed.clone()), &previous);
    assert_eq!(reached.stage, Some(Stage::Columns));
    assert_eq!(reached.regions.unwrap().len(), previous.columns().len());

    let terrain = run(changed, 2, Some(&previous));
    assert_eq!(terrain.work().regions, previous.columns().len());
    assert_eq!(terrain.plane_lists().fields.len(), kept.len() + 1);
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_change_to_the_surface_works_out_every_region() {
    let previous = run(settings(), 2, None);
    let mut changed = settings();
    changed.base_height += 1.5;

    let terrain = run(changed, 2, Some(&previous));
    assert_eq!(terrain.work().regions, terrain.columns().len());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_change_of_the_rectangle_keeps_no_region_that_moved() {
    let previous = run(settings(), 2, None);
    let mut changed = settings();
    changed.rectangle = stacks::rectangle([-40, -20], [100, 50]);

    let terrain = run(changed, 2, Some(&previous));
    assert_eq!(terrain.work().regions, terrain.columns().len());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn one_two_and_eight_threads_from_a_previous_result_give_the_same_parts() {
    let previous = run(settings(), 2, None);
    let changed = moss_deeper(settings());

    let one = run(changed.clone(), 1, Some(&previous));
    for threads in [2, 8] {
        let other = run(changed.clone(), threads, Some(&previous));
        assert_eq!(other.columns(), one.columns(), "{threads} threads");
        assert_eq!(other.hint_bounds(), one.hint_bounds(), "{threads} threads");
    }
}

/// Returns the stored parts of `terrain`, as a world file holds them,
/// with the columns' and the hint bounds' `made_by` set to `made_by`.
fn stored(terrain: &PrecomputedTerrain, made_by: &str) -> StoredParts {
    let mut columns = terrain.columns_attributes().unwrap();
    columns.insert("made_by".into(), made_by.into());
    let mut bounds = terrain.hint_bounds_attributes().unwrap();
    bounds.insert("made_by".into(), made_by.into());
    StoredParts {
        columns: Some(StoredColumns {
            attributes: columns,
            parts: terrain.columns().to_vec(),
        }),
        hint_bounds: Some(StoredHintBounds {
            attributes: bounds,
            part: terrain.hint_bounds().unwrap().clone(),
        }),
        kept_results: Vec::new(),
    }
}

#[test]
fn put_together_from_a_finished_runs_parts_it_holds_the_runs_hashes_and_a_run_from_it_does_no_work()
 {
    let finished = run(settings(), 2, None);

    let read =
        PrecomputedTerrain::from_stored(&input(settings()), stored(&finished, MADE_BY))
            .unwrap();
    assert_eq!(read.columns(), finished.columns());
    assert_eq!(read.hint_bounds(), finished.hint_bounds());
    assert_eq!(read.plane_lists(), finished.plane_lists());
    assert_eq!(read.columns_inputs(), finished.columns_inputs());
    assert_eq!(read.hint_bounds_inputs(), finished.hint_bounds_inputs());
    for (key, _) in finished.columns() {
        assert_eq!(read.region_inputs(*key), finished.region_inputs(*key));
    }
    assert!(read.work().is_none());
    assert!(read.stage_times().is_empty());

    assert!(reach(&input(settings()), &read).reaches_nothing());
    let again = run(settings(), 2, Some(&read));
    assert!(again.work().is_none());
    assert_eq!(again.columns(), finished.columns());
    assert_eq!(again.hint_bounds(), finished.hint_bounds());
}

#[test]
fn put_together_from_columns_alone_it_works_out_only_the_hint_bounds() {
    let finished = run(settings(), 2, None);
    let mut parts = stored(&finished, MADE_BY);
    parts.hint_bounds = None;

    let read = PrecomputedTerrain::from_stored(&input(settings()), parts).unwrap();
    assert!(read.hint_bounds().is_none());
    assert!(read.decode_hint_bounds().is_none());
    assert!(read.hint_bounds_attributes().is_none());
    let reached = reach(&input(settings()), &read);
    assert_eq!((reached.stage, reached.hint_bounds), (None, true));

    let again = run(settings(), 2, Some(&read));
    assert_eq!(again.work().regions, 0);
    assert!(again.work().hint_bounds);
    same_parts_as_a_whole_run(&again);
}

#[test]
fn put_together_from_nothing_a_run_from_it_works_out_everything() {
    let read =
        PrecomputedTerrain::from_stored(&input(settings()), StoredParts::default())
            .unwrap();
    assert!(!read.has_columns());
    assert!(read.columns_attributes().is_none());
    assert_eq!(reach(&input(settings()), &read).stage, Some(Stage::Columns));

    let terrain = run(settings(), 2, Some(&read));
    assert_eq!(terrain.work().regions, terrain.columns().len());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn parts_an_earlier_release_made_are_held_as_they_are_and_count_as_no_previous_result() {
    let finished = run(settings(), 2, None);

    let read =
        PrecomputedTerrain::from_stored(&input(settings()), stored(&finished, "0.0.1"))
            .unwrap();
    assert_eq!(read.made_by(), "0.0.1");
    assert!(!read.made_by_this_release());
    assert_eq!(read.columns(), finished.columns());
    assert_eq!(read.columns_attributes().unwrap()["made_by"], "0.0.1");
    assert_eq!(read.columns_inputs(), None);

    let reached = reach(&input(settings()), &read);
    assert_eq!(reached.stage, Some(Stage::Columns));
    assert_eq!(reached.regions, None);
    let terrain = run(settings(), 2, Some(&read));
    assert_eq!(terrain.work().regions, terrain.columns().len());
    assert!(terrain.work().hint_bounds);
    assert_eq!(terrain.made_by(), MADE_BY);
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_previous_result_of_another_algorithm_version_counts_as_none() {
    let finished = run(settings(), 2, None);
    let mut other = settings();
    other.algorithm_version = AlgorithmVersion(7);
    let read = PrecomputedTerrain::from_stored(&input(other), stored(&finished, MADE_BY))
        .unwrap();

    assert_eq!(reach(&input(settings()), &read).stage, Some(Stage::Columns));
    let terrain = run(settings(), 2, Some(&read));
    assert_eq!(terrain.work().regions, terrain.columns().len());
}

#[test]
fn stored_attributes_that_dont_say_the_planes_are_refused() {
    let finished = run(settings(), 2, None);
    let mut parts = stored(&finished, MADE_BY);
    parts.columns.as_mut().unwrap().attributes.remove("fields");
    assert!(matches!(
        PrecomputedTerrain::from_stored(&input(settings()), parts),
        Err(StoredPartsProblem::ColumnsAttributes(_))
    ));

    let mut parts = stored(&finished, MADE_BY);
    parts
        .hint_bounds
        .as_mut()
        .unwrap()
        .attributes
        .remove("made_by");
    assert_eq!(
        PrecomputedTerrain::from_stored(&input(settings()), parts).unwrap_err(),
        StoredPartsProblem::Attribute("made_by")
    );
}

#[test]
fn the_keys_a_reach_lists_are_regions_of_the_rectangle() {
    let previous = run(settings(), 2, None);
    let mut changed = settings();
    changed.seed = bvw_terrain_core::TerrainSeed(changed.seed.0 + 1);

    let regions = reach(&input(changed), &previous).regions.unwrap();
    let listed: Vec<ColumnsKey> =
        previous.columns().iter().map(|(key, _)| *key).collect();
    assert_eq!(regions, listed);
}

/// Returns the settings with gravel on cave floors, a range over depth
/// below a cave with a to end of 1, their one material rule, so that the
/// base top lies just under the lowest cave air, and with no cave carver.
fn gravel_on_cave_floors() -> TerrainSettings {
    let mut settings = settings();
    settings
        .material_rules
        .retain(|rule| rule.key == noise::key(611));
    assert_eq!(settings.material_rules.len(), 1);
    settings.cave_carvers.clear();
    settings
}

/// Returns the bar-weight reference terrain's fissures, 24 to 128 voxels
/// down, whose width follows depth alone, so that the columns keep nothing
/// of them.
fn fissures() -> CaveCarver {
    let fissures = stacks::bar_weight_carvers().remove(2);
    assert_eq!(fissures.name, "fissures");
    fissures
}

#[test]
fn a_carvers_reach_reaches_the_hint_bounds_where_a_range_over_cave_air_has_a_to_end() {
    let previous = run(gravel_on_cave_floors(), 2, None);
    let mut changed = gravel_on_cave_floors();
    changed.cave_carvers.push(fissures());

    let reached = reach(&input(changed.clone()), &previous);
    assert_eq!(reached.stage, None);
    assert_eq!(reached.regions, Some(Vec::new()));
    assert!(reached.hint_bounds);
    let terrain = run(changed.clone(), 2, Some(&previous));
    assert_eq!(terrain.work().regions, 0);
    assert_ne!(terrain.hint_bounds(), previous.hint_bounds());
    same_parts_as_a_whole_run(&terrain);

    // Shallower fissures move the lowest cave air up.
    let mut shallower = changed;
    let CaveShape::Fissures { width } = &mut shallower.cave_carvers[0].shape else {
        panic!("fissures");
    };
    *width = stacks::over_built_in(
        BuiltInInput::Depth,
        &[(24.0, 0.0), (40.0, 2.0), (48.0, 2.0), (64.0, 0.0)],
    );
    assert!(reach(&input(shallower.clone()), &terrain).hint_bounds);
    let again = run(shallower, 2, Some(&terrain));
    assert_eq!(again.work().regions, 0);
    assert_ne!(again.hint_bounds(), terrain.hint_bounds());
    same_parts_as_a_whole_run(&again);
}

#[test]
fn a_carver_reaches_nothing_where_no_range_over_cave_air_has_a_to_end() {
    let mut settings = gravel_on_cave_floors();
    let ConditionKind::Range { to, .. } =
        &mut settings.material_rules[0].conditions[0].kind
    else {
        panic!("gravel on cave floors is a range");
    };
    *to = None;
    let previous = run(settings.clone(), 2, None);
    let mut changed = settings;
    changed.cave_carvers.push(fissures());

    assert!(reach(&input(changed.clone()), &previous).reaches_nothing());
    let terrain = run(changed, 2, Some(&previous));
    assert!(terrain.work().is_none());
    same_parts_as_a_whole_run(&terrain);
}

/// The key of the test's value map, Wetness.
fn wetness() -> uuid::Uuid {
    noise::key(4_601)
}

/// Returns the settings with a value map, Wetness, that the moss rule
/// follows through a range from 0.3, with its cells `cells`.
fn wet(cells: &[(ColumnsKey, ValueCells)]) -> Input {
    let mut settings = settings();
    settings.painted_maps.push(PaintedMap {
        key: wetness(),
        name: "Wetness".into(),
        enabled: true,
        kind: PaintedMapKind::Values,
        other_fields: Default::default(),
    });
    let moss = &mut settings.material_rules[1];
    moss.conditions.push(bvw_terrain_core::settings::Condition {
        kind: stacks::range(CurveInput::Key(wetness()), Some(0.3.into()), None),
        other_fields: Default::default(),
    });
    let mut input = input(settings);
    input.painted_maps = vec![painted::section(11, wetness(), cells)];
    input
}

/// Runs `input` on 2 threads from `previous`, if any.
fn run_input(input: Input, previous: Option<&PrecomputedTerrain>) -> PrecomputedTerrain {
    let options = Options {
        threads: 2,
        on_thread_start: None,
        previous: previous.map(|previous| Arc::new(previous.clone())),
    };
    precompute(input, options)
        .expect("the input is checked")
        .wait()
}

/// Checks that `terrain`, run from `input`, holds the parts a whole run of
/// `input` gives.
fn same_parts_as_a_whole_run_of(terrain: &PrecomputedTerrain, input: Input) {
    let whole = run_input(input, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.plane_lists(), whole.plane_lists());
    assert_eq!(terrain.columns_inputs(), whole.columns_inputs());
    assert_eq!(terrain.hint_bounds_inputs(), whole.hint_bounds_inputs());
    for (key, _) in whole.columns() {
        assert_eq!(terrain.region_inputs(*key), whole.region_inputs(*key));
    }
}

/// Wetness painted over cells −8 to 8 along each axis, columns −64 to 71,
/// with cell (2, 2) holding `centre`.
fn wet_cells(centre: u16) -> Vec<(ColumnsKey, ValueCells)> {
    painted::regions(EDGE, [-8, -8], [8, 8], |cell| match cell {
        [2, 2] => centre,
        _ => painted::wave(cell),
    })
}

/// Returns the level-0 regions of columns `terrain` worked out again, by
/// position.
fn level_zero_worked_out(
    terrain: &PrecomputedTerrain,
    previous: &PrecomputedTerrain,
) -> Vec<[i32; 2]> {
    terrain
        .columns()
        .iter()
        .zip(previous.columns())
        .filter(|((key, object), (_, kept))| {
            key.level == 0 && !Arc::ptr_eq(object.bytes(), kept.bytes())
        })
        .map(|((key, _), _)| key.position.to_array())
        .collect()
}

#[test]
fn painting_a_cell_of_a_value_map_works_out_only_the_regions_its_b_spline_reaches() {
    let previous = run_input(wet(&wet_cells(1_000)), None);
    assert_eq!(previous.plane_lists().value_maps, [wetness().to_string()]);
    let changed = wet(&wet_cells(60_000));

    let reached = reach(&changed, &previous);
    assert_eq!(reached.stage, Some(Stage::Columns));
    let regions = reached.regions.clone().unwrap();
    assert!(regions.len() < previous.columns().len(), "{regions:?}");
    assert!(reached.hint_bounds);

    let terrain = run_input(changed.clone(), Some(&previous));
    // Cell (2, 2)'s centre is column 20: its B-spline reaches columns 4 to
    // 35 along each axis, so the level-0 regions from 0 to 31 and from 32
    // to 63.
    assert_eq!(
        level_zero_worked_out(&terrain, &previous),
        [[0, 0], [1, 0], [0, 1], [1, 1]]
    );
    assert_eq!(terrain.work().regions, regions.len());
    let level_zero: Vec<_> = regions.iter().filter(|key| key.level == 0).collect();
    assert_eq!(level_zero.len(), 4);
    same_parts_as_a_whole_run_of(&terrain, changed);
}

#[test]
fn painting_cells_no_column_of_the_rectangle_reaches_reaches_nothing() {
    let cells = |far: u16| {
        let mut cells = wet_cells(1_000);
        // Columns 160 to 167: past the rectangle's 70 by more than the
        // B-spline reaches.
        cells.extend(painted::regions(EDGE, [20, 20], [20, 20], |_| far));
        cells
    };
    let previous = run_input(wet(&cells(5)), None);

    assert!(reach(&wet(&cells(50_000)), &previous).reaches_nothing());
    let terrain = run_input(wet(&cells(50_000)), Some(&previous));
    assert!(terrain.work().is_none());
}

#[test]
fn painting_a_value_map_that_only_a_disabled_rule_follows_reaches_nothing() {
    let disabled = |cells: &[(ColumnsKey, ValueCells)]| {
        let mut input = wet(cells);
        input.settings.material_rules[1].enabled = false;
        input
    };
    let previous = run_input(disabled(&wet_cells(1_000)), None);
    assert!(previous.plane_lists().value_maps.is_empty());

    assert!(reach(&disabled(&wet_cells(60_000)), &previous).reaches_nothing());
}

#[test]
fn disabling_a_value_map_works_out_every_region() {
    let previous = run_input(wet(&wet_cells(1_000)), None);
    let mut changed = wet(&wet_cells(1_000));
    changed.settings.painted_maps.last_mut().unwrap().enabled = false;

    let reached = reach(&changed, &previous);
    assert_eq!(reached.regions.unwrap().len(), previous.columns().len());
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().regions, terrain.columns().len());
    assert!(terrain.plane_lists().value_maps.is_empty());
    same_parts_as_a_whole_run_of(&terrain, changed);
}

#[test]
fn following_a_value_map_works_out_every_region_and_adds_its_plane() {
    let mut before = wet(&wet_cells(1_000));
    before.settings.material_rules[1].conditions.pop();
    let previous = run_input(before, None);
    assert!(previous.plane_lists().value_maps.is_empty());
    let changed = wet(&wet_cells(1_000));

    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().regions, terrain.columns().len());
    assert_eq!(terrain.plane_lists().value_maps, [wetness().to_string()]);
    same_parts_as_a_whole_run_of(&terrain, changed);
}

/// The key of the test's cue map, Sheen, and of its one cue.
fn sheen() -> uuid::Uuid {
    noise::key(4_701)
}

fn sheen_cue() -> uuid::Uuid {
    noise::key(4_702)
}

/// Returns the materials settings over a strip of columns 3,600 wide and 32
/// deep, longer than a cue map's reach of 1,088 voxels, with a cue map,
/// Sheen, whose one cue's weight the moss rule follows through a range from
/// 0.3, and Sheen's cells `cells`.
fn sheen_over_a_strip(
    cells: &[(ColumnsKey, bvw_world_file::painted_maps::CueCells)],
) -> Input {
    let mut settings = settings();
    settings.rectangle = stacks::rectangle([-1800, 0], [1800, 32]);
    settings.painted_maps.push(PaintedMap {
        key: sheen(),
        name: "Sheen".into(),
        enabled: true,
        kind: PaintedMapKind::Cues(bvw_terrain_core::settings::CueMap {
            seed: 4_703,
            edge_softness: 8.0,
            wobble_strength: 0.0,
            wobble_size: 100.0,
            outside: None,
            cues: vec![bvw_terrain_core::settings::MapCue {
                key: sheen_cue(),
                name: "Shiny".into(),
                colour: [200, 200, 20],
                slot: 1,
                other_fields: Default::default(),
            }],
        }),
        other_fields: Default::default(),
    });
    let moss = &mut settings.material_rules[1];
    moss.conditions.push(bvw_terrain_core::settings::Condition {
        kind: stacks::range(
            CurveInput::Cue(bvw_terrain_core::CueReading {
                cue: sheen_cue(),
                reading: bvw_terrain_core::Reading::Weight,
                other_fields: Default::default(),
            }),
            Some(0.3.into()),
            None,
        ),
        other_fields: Default::default(),
    });
    let mut input = input(settings);
    input.painted_maps = vec![painted::cue_section(21, sheen(), cells)];
    input
}

/// Sheen painted over cells −224 to −216 and 8 to 16 along x, columns
/// −1,792 to −1,720 and 64 to 135, and cells 0 to 3 along z, with cell
/// (−220, 1) unpainted if `hole`.
fn sheen_cells(hole: bool) -> Vec<(ColumnsKey, bvw_world_file::painted_maps::CueCells)> {
    painted::cue_regions(EDGE, [-224, 0], [16, 3], |cell| match cell {
        [-220, 1] if hole => (0, 0),
        [i, _] if (-224..=-216).contains(&i) || (8..=16).contains(&i) => (1, 255),
        _ => (0, 0),
    })
}

#[test]
fn painting_a_cell_of_a_cue_map_works_out_only_the_regions_its_readings_reach() {
    let previous = run_input(sheen_over_a_strip(&sheen_cells(false)), None);
    assert_eq!(previous.plane_lists().cue_readings.len(), 1);
    assert_eq!(
        previous.plane_lists().cue_readings[0].cue,
        sheen_cue().to_string()
    );
    let changed = sheen_over_a_strip(&sheen_cells(true));

    let reached = reach(&changed, &previous);
    assert_eq!(reached.stage, Some(Stage::Columns));
    let regions = reached.regions.clone().unwrap();
    assert!(!regions.is_empty() && regions.len() < previous.columns().len());
    assert!(reached.hint_bounds);

    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().regions, regions.len());
    // The cell's column is −1,759, and its readings reach 129 cells and
    // the blur's three, Catmull-Rom's two and the rounding's one, 135
    // cells, 1,088 voxels, each way.
    let worked = level_zero_worked_out(&terrain, &previous);
    assert!(!worked.is_empty());
    for [x, _] in &worked {
        // A region's position is in regions of 32 columns.
        let from = x * EDGE as i32;
        assert!((-1_824..=-1_759 + 1_088 + 8).contains(&from), "{from}");
    }
    assert!(worked.len() < previous.columns().len() / 2);
    same_parts_as_a_whole_run_of(&terrain, changed);
}

#[test]
fn a_cue_map_no_enabled_setting_follows_reaches_nothing_when_painted() {
    let unfollowed =
        |cells: &[(ColumnsKey, bvw_world_file::painted_maps::CueCells)]| {
            let mut input = sheen_over_a_strip(cells);
            input.settings.material_rules[1].enabled = false;
            input
        };
    let previous = run_input(unfollowed(&sheen_cells(false)), None);
    assert!(previous.plane_lists().cue_readings.is_empty());
    assert!(reach(&unfollowed(&sheen_cells(true)), &previous).reaches_nothing());
    let mut changed = unfollowed(&sheen_cells(true));
    changed.painted_maps =
        vec![painted::cue_section(21, sheen(), &sheen_cells(true)[1..])];
    assert!(reach(&changed, &previous).reaches_nothing());
}

#[test]
fn changing_what_a_cue_maps_readings_are_worked_out_from_works_out_every_region() {
    let previous = run_input(sheen_over_a_strip(&sheen_cells(false)), None);
    let all = previous.columns().len();
    let mut softer = sheen_over_a_strip(&sheen_cells(false));
    let PaintedMapKind::Cues(cues) =
        &mut softer.settings.painted_maps.last_mut().unwrap().kind
    else {
        panic!("a cue map");
    };
    cues.edge_softness = 40.0;
    let reached = reach(&softer, &previous);
    assert_eq!(reached.regions.unwrap().len(), all);
    let terrain = run_input(softer.clone(), Some(&previous));
    assert_eq!(terrain.work().regions, all);
    same_parts_as_a_whole_run_of(&terrain, softer);

    // A cue's name and colour aren't read.
    let mut renamed = sheen_over_a_strip(&sheen_cells(false));
    let PaintedMapKind::Cues(cues) =
        &mut renamed.settings.painted_maps.last_mut().unwrap().kind
    else {
        panic!("a cue map");
    };
    cues.cues[0].name = "Gleam".into();
    cues.cues[0].colour = [1, 2, 3];
    renamed.settings.painted_maps.last_mut().unwrap().name = "Another".into();
    assert!(reach(&renamed, &previous).reaches_nothing());
}

#[test]
fn a_rule_that_follows_a_cue_reading_changes_the_hint_bounds_with_the_rule() {
    let previous = run_input(sheen_over_a_strip(&sheen_cells(false)), None);
    let mut changed = sheen_over_a_strip(&sheen_cells(false));
    let moss = &mut changed.settings.material_rules[1];
    let ConditionKind::Range { from, .. } = &mut moss.conditions.last_mut().unwrap().kind
    else {
        panic!("a range over the cue's weight");
    };
    *from = Some(0.8.into());
    let reached = reach(&changed, &previous);
    assert_eq!(reached.stage, None);
    assert_eq!(reached.regions, Some(Vec::new()));
    assert!(reached.hint_bounds);
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().regions, 0);
    same_parts_as_a_whole_run_of(&terrain, changed);
}

/// Returns the strip with Sheen painted as `cells` has it, and a noise
/// layer, then an erosion step with a gully filter 100 columns in size if
/// `gully`, above it: the layer follows Sheen's cue's weight.
fn gully_over_sheen(
    cells: &[(ColumnsKey, bvw_world_file::painted_maps::CueCells)],
    gully: bool,
) -> Input {
    use bvw_terrain_core::settings::StackEntryKind;
    let mut input = sheen_over_a_strip(cells);
    let weight = bvw_terrain_core::Setting::from(bvw_terrain_core::Curve {
        input: CurveInput::Cue(bvw_terrain_core::CueReading {
            cue: sheen_cue(),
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
    input.settings.stack.push(stacks::layer(
        4_711,
        bvw_terrain_core::settings::Blend::Add,
        weight,
        1.0.into(),
        0.0.into(),
    ));
    let mut step = common::settings()
        .stack
        .into_iter()
        .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .expect("the fixture has an erosion step");
    step.key = noise::key(4_712);
    let StackEntryKind::ErosionStep(erosion) = &mut step.kind else {
        unreachable!()
    };
    erosion.stream_power.enabled = false;
    erosion.gully_filter.enabled = gully;
    erosion.gully_filter.gully_size = 100.0;
    erosion.gully_filter.strength = 12.0.into();
    erosion.gully_filter.weight = 0.5.into();
    erosion.gully_filter.detail = 1.5.into();
    erosion.stream_power.erodibility = 0.006.into();
    input.settings.stack.push(step);
    input
}

#[test]
fn a_gully_filter_widens_the_regions_a_cue_maps_painting_reaches_by_its_pad() {
    let reached = |gully: bool| {
        let previous = run_input(gully_over_sheen(&sheen_cells(false), gully), None);
        let changed = gully_over_sheen(&sheen_cells(true), gully);
        let regions = reach(&changed, &previous).regions.clone().unwrap();
        (previous, changed, regions)
    };
    let (_, _, plain) = reached(false);
    let (previous, changed, padded) = reached(true);
    // A gully filter's pivots lie 152 columns beyond a column, so a stroke
    // just outside the plain reach, within the pad, works its regions out.
    assert!(plain.iter().all(|region| padded.contains(region)));
    assert!(
        padded.len() > plain.len(),
        "{} of {}",
        padded.len(),
        plain.len()
    );
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().regions, padded.len());
    same_parts_as_a_whole_run_of(&terrain, changed);
}
