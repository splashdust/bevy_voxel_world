//! Tests of a run from a previous result with the crate's own test pass,
//! which stands for a pass over the whole world: the earliest stage a
//! change reaches, recomputing part of the world, handing results over,
//! the result so far after a cancel, and pausing and resuming

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_world_file::Compression;
use bvw_world_file::materials::MaterialTable;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::{BuiltInPlane, PlaneName};
use glam::{IVec2, UVec2};
use serde_json::{Value, json};

use super::*;
use crate::cue_map::PaintedMaps;
use crate::settings::{ColumnPosition, Rectangle};
use crate::{AlgorithmVersion, TerrainSettings};

/// The region edge of the tests: the least a world file allows.
const EDGE: u32 = 32;

/// The bytes of `bvw_world_file`'s `terrain` fixture's settings.
const SETTINGS: &[u8] = include_bytes!(
    "../../../bvw_world_file/fixtures/terrain/objects/9cc682959ae44d03cd7470fccb2ffa5dc7b078e7bc1565ae42c52f2e5d1aaa37.bin"
);

/// The bytes of the same fixture's material table.
const MATERIALS: &[u8] = include_bytes!(
    "../../../bvw_world_file/fixtures/terrain/objects/e349fbec2ef114b43739c27f531732ec3196ac07c9c44dfda64737550f33f80d.bin"
);

fn materials() -> MaterialTable {
    MaterialTable::parse(MATERIALS).expect("the fixture's table reads")
}

/// Returns the fixture's settings over the rectangle from `from` to `to`,
/// with the test pass `test_pass`.
fn settings_over(from: [i64; 2], to: [i64; 2], test_pass: Value) -> TerrainSettings {
    let mut settings =
        TerrainSettings::parse(SETTINGS, AlgorithmVersion::LATEST, Some(&materials()))
            .expect("the fixture's settings read");
    let position = |[x, z]: [i64; 2]| ColumnPosition {
        x,
        z,
        other_fields: Default::default(),
    };
    settings.rectangle = Rectangle {
        from: position(from),
        to: position(to),
        other_fields: Default::default(),
    };
    settings.fill_margin = 10.0;
    settings.other_fields.insert("test_pass".into(), test_pass);
    // The test pass stands alone for a pass over the whole world, and the
    // gully filter, which reads painted cells beyond a region's columns,
    // stays out of what these tests count.
    settings.water.enabled = false;
    for entry in &mut settings.stack {
        if let crate::settings::StackEntryKind::ErosionStep(step) = &mut entry.kind {
            step.stream_power.enabled = false;
            step.gully_filter.enabled = false;
        }
    }
    settings
}

/// Returns the fixture's settings over a rectangle 5 × 3 regions of
/// columns wide at level 0, with the test pass's `bumps`.
fn settings(bumps: Value) -> TerrainSettings {
    settings_over([-40, -20], [110, 50], json!({ "bumps": bumps, "steps": 3 }))
}

/// A bump of 3 voxels over most of the rectangle.
fn wide() -> Value {
    json!([[-30, -10, 90, 40, 768]])
}

/// Returns the fixture's settings over a rectangle of a quarter of a million
/// columns, whose precomputed columns take a while on a few threads, with
/// the test pass `test_pass`.
#[cfg(not(target_arch = "wasm32"))]
fn big(test_pass: Value) -> TerrainSettings {
    settings_over([-40, -20], [460, 480], test_pass)
}

fn input(settings: TerrainSettings) -> Input {
    Input {
        settings,
        materials: materials(),
        painted_maps: Vec::new(),
        region_edge: EDGE,
    }
}

fn start(
    settings: TerrainSettings,
    threads: usize,
    previous: Option<&PrecomputedTerrain>,
) -> Run {
    let options = Options {
        threads,
        on_thread_start: None,
        previous: previous.map(|previous| Arc::new(previous.clone())),
    };
    precompute(input(settings), options).expect("the input is checked")
}

fn run(
    settings: TerrainSettings,
    threads: usize,
    previous: Option<&PrecomputedTerrain>,
) -> PrecomputedTerrain {
    start(settings, threads, previous).wait()
}

/// Checks that `terrain` holds the parts a whole run of its settings gives.
fn same_parts_as_a_whole_run(terrain: &PrecomputedTerrain) {
    let whole = run(terrain.settings().clone(), 4, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_eq!(terrain.columns_inputs(), whole.columns_inputs());
    assert_eq!(terrain.hint_bounds_inputs(), whole.hint_bounds_inputs());
    for (key, _) in whole.columns() {
        assert_eq!(terrain.region_inputs(*key), whole.region_inputs(*key));
    }
}

/// Returns the regions of columns of `terrain` whose columns meet the
/// columns from `from` up to `to`.
fn meeting(
    terrain: &PrecomputedTerrain,
    from: [i64; 2],
    to: [i64; 2],
) -> Vec<ColumnsKey> {
    terrain
        .columns()
        .iter()
        .map(|(key, _)| *key)
        .filter(|key| {
            let span = i64::from(EDGE) << key.level;
            let first = [key.position.x, key.position.y]
                .map(|at| i64::from(at) * i64::from(EDGE));
            (0..2).all(|axis| from[axis] < first[axis] + span && first[axis] < to[axis])
        })
        .collect()
}

/// Returns the stored parts of `terrain`, each made by `made_by`.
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
        kept_results: terrain
            .kept_results()
            .iter()
            .map(|kept| StoredKeptResult {
                name: kept.name().into(),
                made_by: made_by.into(),
                part: kept.object().clone(),
            })
            .collect(),
    }
}

#[test]
fn a_run_with_the_test_pass_has_its_stage_before_the_columns_and_keeps_its_result() {
    let run = start(settings(wide()), 2, None);
    assert_eq!(run.stages(), [Stage::Test, Stage::Columns]);
    let terrain = run.wait();

    assert_eq!(terrain.work().passes, 1);
    let kept = terrain
        .kept_result("test-pass")
        .expect("the pass keeps its result");
    assert_eq!(kept.made_by(), crate::MADE_BY);
    let bytes = Compression::Deflate
        .decompress(kept.object().bytes().to_vec(), usize::MAX)
        .unwrap();
    let pass = super::test_pass::TestPass::of(terrain.settings()).unwrap();
    assert_eq!(
        &bytes[..32],
        pass.inputs(&PaintedMaps::new()).as_bytes(),
        "it starts with its inputs' hash"
    );
    assert_eq!(kept.inputs(), Some(pass.inputs(&PaintedMaps::new())));
    let encoding: Value = serde_json::from_slice(&bytes[32..]).unwrap();
    assert_eq!(encoding, json!({ "bumps": wide() }));
    let stages: Vec<Stage> = terrain
        .stage_times()
        .iter()
        .map(|(stage, _)| *stage)
        .collect();
    assert_eq!(stages, [Stage::Test, Stage::Columns]);
}

#[test]
fn the_columns_read_the_test_passs_result() {
    let flat = run(settings(json!([])), 2, None);
    let bumped = run(settings(wide()), 2, None);

    let key = ColumnsKey {
        position: IVec2::new(0, 0),
        level: 0,
    };
    let surface = |terrain: &PrecomputedTerrain| {
        let planes = terrain.decode(key).unwrap().unwrap();
        let name = PlaneName::BuiltIn(BuiltInPlane::Surface);
        planes
            .plane(&name)
            .unwrap()
            .value(UVec2::new(5, 5))
            .unwrap()
    };
    assert_eq!(surface(&bumped), surface(&flat) + 768);
}

#[test]
fn identical_settings_still_require_every_region_and_the_hint_bounds() {
    let source = input(settings(wide()));
    let mut previous = run(settings(wide()), 2, None);
    assert!(reach(&source, &previous).reaches_nothing());
    let first = previous.columns[0].0;
    let known = previous.region_inputs[0].take();
    let partial = reach(&source, &previous);
    assert_eq!(partial.stage, Some(Stage::Columns));
    assert_eq!(partial.regions, Some(vec![first]));
    previous.region_inputs[0] = known;
    previous.hint_bounds = None;
    assert!(reach(&source, &previous).hint_bounds);
}

#[test]
fn the_earliest_stage_a_change_reaches_is_asked_without_a_run() {
    let previous = run(settings(wide()), 2, None);

    assert!(reach(&input(settings(wide())), &previous).reaches_nothing());

    let moved = reach(&input(settings(json!([[0, 0, 10, 10, 256]]))), &previous);
    assert_eq!(moved.stage, Some(Stage::Test));
    assert_eq!(moved.regions, None);
    assert!(moved.hint_bounds);

    let mut higher = settings(wide());
    higher.base_height += 2.0;
    let surface = reach(&input(higher), &previous);
    assert_eq!(surface.stage, Some(Stage::Columns));
    assert_eq!(surface.regions.unwrap().len(), previous.columns().len());

    let mut thicker = settings(wide());
    thicker.soil_layers[0].thickness = 7.25.into();
    let soil = reach(&input(thicker), &previous);
    assert_eq!((soil.stage, soil.hint_bounds), (None, true));
    assert_eq!(soil.regions, Some(Vec::new()));
}

#[test]
fn a_change_the_test_pass_gives_a_few_regions_recomputes_those_alone() {
    let previous = run(settings(wide()), 2, None);
    let mut bumps = wide();
    bumps
        .as_array_mut()
        .unwrap()
        .push(json!([70, 35, 76, 41, 300]));

    let terrain = run(settings(bumps), 3, Some(&previous));
    let reached = meeting(&terrain, [70, 35], [76, 41]);
    assert_eq!(reached.len(), 16, "one region at each level");
    assert_eq!(terrain.work().passes, 1);
    assert_eq!(terrain.work().regions, reached.len());
    for ((key, object), (_, before)) in terrain.columns().iter().zip(previous.columns()) {
        if !reached.contains(key) {
            assert!(
                Arc::ptr_eq(object.bytes(), before.bytes()),
                "{key:?} is kept"
            );
        }
    }
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_pass_that_runs_again_and_reaches_no_region_ends_with_nothing_more_to_do() {
    let previous = run(settings(wide()), 2, None);
    let mut bumps = wide();
    bumps
        .as_array_mut()
        .unwrap()
        .push(json!([5_000_000, 0, 5_000_001, 1, 10]));

    for threads in [1, 3] {
        let terrain = run(settings(bumps.clone()), threads, Some(&previous));
        assert_eq!(
            terrain.work(),
            Work {
                passes: 1,
                ..Work::default()
            }
        );
        assert_eq!(terrain.columns(), previous.columns());
        same_parts_as_a_whole_run(&terrain);
    }
}

#[test]
fn a_change_to_the_columns_keeps_the_test_pass_and_recomputes_every_region() {
    let previous = run(settings(wide()), 2, None);
    let mut changed = settings(wide());
    changed.base_height -= 3.0;

    let run = start(changed, 2, Some(&previous));
    assert_eq!(run.stage_progress()[0], StageProgress::Kept);
    let terrain = run.wait();
    assert_eq!(terrain.work().passes, 0);
    assert_eq!(terrain.work().regions, terrain.columns().len());
    assert_eq!(terrain.kept_results(), previous.kept_results());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn a_change_that_reaches_nothing_recomputes_nothing() {
    let previous = run(settings(wide()), 2, None);
    let mut changed = settings(wide());
    changed.noise_fields.reverse();
    let pass = changed.other_fields.get_mut("test_pass").unwrap();
    pass.as_object_mut()
        .unwrap()
        .insert("steps".into(), 9.into());

    let terrain = run(changed, 2, Some(&previous));
    assert!(terrain.work().is_none());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn one_two_and_eight_threads_from_a_previous_result_give_the_same_parts() {
    let previous = run(settings(wide()), 2, None);
    let changed = settings(json!([[-30, -10, 20, 40, 768], [100, 0, 105, 5, -40]]));

    let one = run(changed.clone(), 1, Some(&previous));
    for threads in [2, 8] {
        let other = run(changed.clone(), threads, Some(&previous));
        assert_eq!(other.columns(), one.columns(), "{threads} threads");
        assert_eq!(other.hint_bounds(), one.hint_bounds(), "{threads} threads");
        assert_eq!(
            other.kept_results(),
            one.kept_results(),
            "{threads} threads"
        );
    }
    same_parts_as_a_whole_run(&one);
}

#[test]
fn an_earlier_releases_parts_recompute_every_stage_and_region() {
    let finished = run(settings(wide()), 2, None);
    let read = PrecomputedTerrain::from_stored(
        &input(settings(wide())),
        stored(&finished, "0.0.1"),
    )
    .unwrap();
    let kept = &read.kept_results()[0];
    assert_eq!(kept.made_by(), "0.0.1");
    assert_eq!(kept.inputs(), finished.kept_results()[0].inputs());

    assert_eq!(
        reach(&input(settings(wide())), &read).stage,
        Some(Stage::Test)
    );
    let terrain = run(settings(wide()), 2, Some(&read));
    assert_eq!(terrain.work().passes, 1);
    assert_eq!(terrain.work().regions, terrain.columns().len());
    same_parts_as_a_whole_run(&terrain);
}

#[test]
fn put_together_with_its_kept_results_a_finished_run_gives_a_run_with_no_work() {
    let finished = run(settings(wide()), 2, None);
    let read = PrecomputedTerrain::from_stored(
        &input(settings(wide())),
        stored(&finished, crate::MADE_BY),
    )
    .unwrap();
    assert_eq!(read.columns_inputs(), finished.columns_inputs());
    assert_eq!(read.hint_bounds_inputs(), finished.hint_bounds_inputs());
    assert!(reach(&input(settings(wide())), &read).reaches_nothing());
    assert!(run(settings(wide()), 2, Some(&read)).work().is_none());

    // With its kept result alone, the test pass is kept and the columns
    // are worked out.
    let alone = StoredParts {
        columns: None,
        hint_bounds: None,
        ..stored(&finished, crate::MADE_BY)
    };
    let read = PrecomputedTerrain::from_stored(&input(settings(wide())), alone).unwrap();
    let terrain = run(settings(wide()), 2, Some(&read));
    assert_eq!(terrain.work().passes, 0);
    assert_eq!(terrain.work().regions, terrain.columns().len());
    same_parts_as_a_whole_run(&terrain);

    // A stale kept result is compared by its inputs and worked out again,
    // and the columns that read it with it.
    let read = PrecomputedTerrain::from_stored(
        &input(settings(json!([[0, 0, 5, 5, 1]]))),
        stored(&finished, crate::MADE_BY),
    )
    .unwrap();
    assert_eq!(read.columns_inputs(), None);
    let terrain = run(settings(json!([[0, 0, 5, 5, 1]])), 2, Some(&read));
    assert_eq!(terrain.work().passes, 1);
    same_parts_as_a_whole_run(&terrain);
}

/// Takes what lands from `run` until it finishes, then its result.
#[cfg(not(target_arch = "wasm32"))]
fn landing(run: Run) -> (Vec<Landed>, PrecomputedTerrain) {
    let mut landed = Vec::new();
    while !run.is_finished() {
        landed.extend(run.take_landed());
        std::thread::yield_now();
    }
    landed.extend(run.take_landed());
    (landed, run.wait())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn each_stage_is_handed_over_as_it_lands_in_stage_order() {
    let (landed, terrain) = landing(start(settings(wide()), 2, None));

    let stages: Vec<Stage> = landed.iter().map(|landed| landed.stage).collect();
    assert_eq!(stages, [Stage::Test, Stage::Columns]);
    let StageResult::Pass(kept) = &landed[0].result else {
        panic!("the test pass hands over its kept result");
    };
    assert_eq!(kept, &terrain.kept_results()[0]);
    let StageResult::Columns(columns) = &landed[1].result else {
        panic!("the columns' stage hands over the finished terrain");
    };
    assert_eq!(columns.columns(), terrain.columns());
    assert_eq!(landed[1].time, terrain.stage_times()[1].1);

    // From a previous result whose test pass is kept, only the columns
    // land.
    let mut changed = settings(wide());
    changed.base_height += 1.0;
    let (landed, _) = landing(start(changed, 2, Some(&terrain)));
    let stages: Vec<Stage> = landed.iter().map(|landed| landed.stage).collect();
    assert_eq!(stages, [Stage::Columns]);
}

/// Waits until `done` holds, for at most 30 seconds.
#[cfg(not(target_arch = "wasm32"))]
fn until(mut done: impl FnMut() -> bool) {
    let start = std::time::Instant::now();
    while !done() {
        assert!(start.elapsed().as_secs() < 30, "it never came");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_cancelled_runs_result_so_far_keeps_the_stages_that_landed() {
    let previous = run(big(json!({ "bumps": wide() })), 8, None);
    let moved = json!({ "bumps": [[0, 0, 40, 40, 512]] });

    let run_ = start(big(moved.clone()), 1, Some(&previous));
    until(|| matches!(run_.stage_progress()[0], StageProgress::Landed(_)));
    run_.pause();
    assert!(
        !run_.is_finished(),
        "the columns are still being worked out"
    );
    let so_far = run_.result_so_far();
    drop(run_);

    let landed = so_far.kept_result("test-pass").unwrap();
    let pass = super::test_pass::TestPass::of(&big(moved.clone())).unwrap();
    assert_eq!(landed.inputs(), Some(pass.inputs(&PaintedMaps::new())));
    assert_eq!(
        so_far.columns(),
        previous.columns(),
        "the columns hadn't landed"
    );
    assert_eq!(so_far.settings(), &big(moved.clone()));

    // A newer change to the columns alone restarts from the columns: the
    // test pass that landed is kept.
    let mut newer = big(moved);
    newer.base_height += 0.5;
    assert_eq!(
        reach(&input(newer.clone()), &so_far).stage,
        Some(Stage::Columns)
    );
    let restarted = start(newer, 8, Some(&so_far));
    assert_eq!(restarted.stage_progress()[0], StageProgress::Kept);
    let terrain = restarted.wait();
    assert_eq!(terrain.work().passes, 0);
    same_parts_as_a_whole_run(&terrain);
}

/// Returns the progress of the paused `run` once the units of work under
/// way when it paused have finished: once it stays the same for a second,
/// longer than any unit takes, even under an emulator.
#[cfg(not(target_arch = "wasm32"))]
fn settled(run: &Run) -> Progress {
    let mut last = run.progress();
    let start = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let now = run.progress();
        if now == last {
            return now;
        }
        assert!(start.elapsed().as_secs() < 60, "a paused run never settles");
        last = now;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_paused_run_moves_no_progress_and_resumed_gives_an_unpaused_runs_bits() {
    let slow = settings_over(
        [-40, -20],
        [110, 50],
        json!({ "bumps": wide(), "steps": 40, "step_micros": 10_000 }),
    );
    let unpaused = run(slow.clone(), 2, None);

    let run_ = start(slow, 2, None);
    until(|| run_.progress().fraction > 0.1);
    run_.pause();
    assert!(run_.is_paused());
    let paused = settled(&run_);
    let stages = run_.stage_progress();
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(run_.progress(), paused);
    assert_eq!(run_.stage_progress(), stages);
    assert_eq!(paused.stage, 0);
    assert!(paused.fraction < 1.0);
    run_.resume();
    let terrain = run_.wait();
    assert_eq!(terrain.columns(), unpaused.columns());
    assert_eq!(terrain.hint_bounds(), unpaused.hint_bounds());
    assert_eq!(terrain.kept_results(), unpaused.kept_results());

    // Paused in the columns' stage.
    let big = big(json!({ "bumps": wide() }));
    let run_ = start(big.clone(), 2, None);
    until(|| run_.progress().stage == 1 && run_.progress().fraction > 0.05);
    run_.pause();
    let paused = settled(&run_);
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(run_.progress(), paused);
    assert!(!run_.is_finished());
    run_.resume();
    let terrain = run_.wait();
    let unpaused = run(big, 8, None);
    assert_eq!(terrain.columns(), unpaused.columns());
    assert_eq!(terrain.hint_bounds(), unpaused.hint_bounds());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn dropping_a_paused_run_cancels_it_and_its_threads_exit() {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Alive(Arc<AtomicUsize>);
    impl Drop for Alive {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    thread_local! {
        static ALIVE: RefCell<Option<Alive>> = const { RefCell::new(None) };
    }
    let alive = Arc::new(AtomicUsize::new(0));
    let hook: Arc<dyn Fn() + Send + Sync> = {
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
    let slow = big(json!({ "bumps": wide(), "steps": 1000, "step_micros": 1000 }));
    let run = precompute(input(slow), options).unwrap();
    until(|| alive.load(Ordering::SeqCst) == 4);
    run.pause();
    drop(run);
    let dropped = std::time::Instant::now();
    until(|| alive.load(Ordering::SeqCst) == 0);
    assert!(dropped.elapsed().as_secs_f64() < 1.0);
}

/// The key of the fixture's value map Calm, which its stack follows.
const CALM: &str = "931461b5-dbf6-43dd-8a09-a303beb3a15a";

/// Returns the input of `settings` with Calm's cells from (10, 2) to
/// (12, 4) `value`, columns 80 to 103 and 16 to 39, and every other cell
/// unpainted.
fn calm_input(settings: TerrainSettings, value: u16) -> Input {
    let mut high = vec![0; (EDGE * EDGE) as usize];
    let mut low = high.clone();
    for j in 2..=4 {
        for i in 10..=12 {
            let [h, l] = value.to_be_bytes();
            high[j * EDGE as usize + i] = h;
            low[j * EDGE as usize + i] = l;
        }
    }
    let cells = bvw_world_file::painted_maps::ValueCells::from_planes(EDGE, high, low);
    let region = ColumnsKey {
        position: IVec2::ZERO,
        level: 3,
    };
    let mut input = input(settings);
    input.painted_maps = vec![PaintedMapCells {
        section: PaintedMapSection {
            id: 2,
            painted_map: uuid::Uuid::parse_str(CALM).unwrap(),
            kind: crate::PaintedMapSectionKind::ValueMap,
        },
        regions: vec![(region, PaintedCells::Values(cells))],
    }];
    input
}

/// Runs `input` on 2 threads from `previous`.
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

#[test]
fn a_pass_that_reads_a_value_map_runs_again_when_its_cells_change() {
    let reading = || {
        settings_over(
            [-40, -20],
            [110, 50],
            json!({ "bumps": wide(), "steps": 3, "value_map": CALM }),
        )
    };
    let previous = run_input(calm_input(reading(), 10_000), None);
    assert!(reach(&calm_input(reading(), 10_000), &previous).reaches_nothing());

    let changed = calm_input(reading(), 20_000);
    assert_eq!(reach(&changed, &previous).stage, Some(Stage::Test));
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().passes, 1);
    let whole = run_input(changed, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_ne!(terrain.kept_results(), previous.kept_results());
}

#[test]
fn a_value_maps_cells_that_only_the_columns_read_keep_the_pass() {
    let previous = run_input(calm_input(settings(wide()), 10_000), None);

    let changed = calm_input(settings(wide()), 20_000);
    let reached = reach(&changed, &previous);
    assert_eq!(reached.stage, Some(Stage::Columns));
    let regions = reached.regions.unwrap();
    assert!(!regions.is_empty() && regions.len() < previous.columns().len());
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().passes, 0);
    assert_eq!(terrain.work().regions, regions.len());
    let whole = run_input(changed, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.kept_results(), previous.kept_results());
}

/// The key of the fixture's cue map Snow, which a noise field's steering
/// follows through its one cue, Snowy, and so do the columns: its steering
/// of Mountains, which the stack follows.
const SNOW: &str = "b91f8861-3923-422f-b0cd-d56a062841e4";

/// Returns the input of `settings` with Snow's cells from (10, 2) to (12, 4)
/// the cue in slot 1 at level `level`, columns 80 to 103 and 16 to 39, and
/// every other cell unpainted.
fn snow_input(settings: TerrainSettings, level: u8) -> Input {
    let mut slots = vec![0; (EDGE * EDGE) as usize];
    let mut levels = slots.clone();
    for j in 2..=4 {
        for i in 10..=12 {
            slots[j * EDGE as usize + i] = 1;
            levels[j * EDGE as usize + i] = level;
        }
    }
    let cells = bvw_world_file::painted_maps::CueCells::from_planes(EDGE, slots, levels);
    let region = ColumnsKey {
        position: IVec2::ZERO,
        level: 3,
    };
    let mut input = input(settings);
    input.painted_maps = vec![PaintedMapCells {
        section: PaintedMapSection {
            id: 3,
            painted_map: uuid::Uuid::parse_str(SNOW).unwrap(),
            kind: crate::PaintedMapSectionKind::CueMap,
        },
        regions: vec![(region, PaintedCells::Cues(cells))],
    }];
    input
}

#[test]
fn a_pass_that_reads_a_cue_map_runs_again_when_its_cells_change() {
    let reading = || {
        settings_over(
            [-40, -20],
            [110, 50],
            json!({ "bumps": wide(), "steps": 3, "cue_map": SNOW }),
        )
    };
    let previous = run_input(snow_input(reading(), 100), None);
    assert!(reach(&snow_input(reading(), 100), &previous).reaches_nothing());

    let changed = snow_input(reading(), 200);
    assert_eq!(reach(&changed, &previous).stage, Some(Stage::Test));
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().passes, 1);
    let whole = run_input(changed, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.kept_results(), whole.kept_results());
    assert_ne!(terrain.kept_results(), previous.kept_results());
}

#[test]
fn a_cue_maps_cells_that_only_the_columns_read_keep_the_pass() {
    let previous = run_input(snow_input(settings(wide()), 100), None);

    let changed = snow_input(settings(wide()), 200);
    let reached = reach(&changed, &previous);
    assert_eq!(reached.stage, Some(Stage::Columns));
    assert!(reached.regions.is_some());
    let terrain = run_input(changed.clone(), Some(&previous));
    assert_eq!(terrain.work().passes, 0);
    let whole = run_input(changed, None);
    assert_eq!(terrain.columns(), whole.columns());
    assert_eq!(terrain.hint_bounds(), whole.hint_bounds());
    assert_eq!(terrain.kept_results(), previous.kept_results());
}
