//! Live columns reading each erosion step's stream power: the same voxels
//! as stored columns once its result lands, the last result a step was
//! given standing until the next lands, only the columns a swap moves
//! invalidated, and the queries' stream power time, its estimate and the
//! gully filter's cost

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::math::IVec3;
use bevy::tasks::block_on;
use bevy_voxel_world::prelude::{ChunkKey, VoxelRange, VoxelWorldGenerator};
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::precompute::{Landed, PrecomputedTerrain, Stage, StageResult};
use bvw_terrain_core::settings::{ErosionStep, StackEntry, StackEntryKind};
use bvw_terrain_core::stream_power::Change;

use super::stored::{
    FROM, TO, around_the_surface, assert_same_voxels, chunk_columns, stored,
};
use super::stored_live::run;
use super::tiles_filled;
use super::{
    chunk, filled_hint_slots, fixture, hills, hint_bounds, key, live, lookup, over,
};
use crate::{Invalidated, LiveColumns, PieceCost, StreamPowerCost, Terrain};

/// The erosion step's key.
const STEP: u128 = 5_401;

/// How many steps the erosion step's stream power takes, so the tests stay
/// quick.
const STEPS: u64 = 40;

/// Returns the fixture's erosion step, keyed [`STEP`], with both parts on
/// and stream power's spacing 8.
pub(super) fn step() -> StackEntry {
    let mut entry = fixture()
        .stack
        .into_iter()
        .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .expect("the fixture has an erosion step");
    entry.key = key(STEP);
    if let StackEntryKind::ErosionStep(step) = &mut entry.kind {
        // The fixture's erosion step follows its own fields and cue: the
        // hills' field is the one these settings have.
        let hills = key(1);
        step.stream_power.enabled = true;
        step.stream_power.node_spacing = 8.0;
        step.stream_power.steps = STEPS;
        step.stream_power.uplift = 0.0;
        step.stream_power.erodibility = over(hills, &[(-1.0, 0.004), (1.0, 0.008)]);
        step.gully_filter.enabled = true;
        step.gully_filter.strength = over(hills, &[(-1.0, 6.0), (1.0, 16.0)]);
        step.gully_filter.weight = 0.5.into();
        step.gully_filter.detail = 1.5.into();
    }
    entry
}

/// Returns the hills over the small rectangle with the erosion step on top
/// of them, and no water: the rivers and lakes pass's result isn't read by
/// live columns.
fn eroded() -> TerrainSettings {
    let mut settings = hills(FROM, TO);
    settings.stack.push(step());
    settings.fill_margin = 24.0;
    settings.water.enabled = false;
    settings
}

/// Returns the erosion step of `settings`, to change it.
fn step_of(settings: &mut TerrainSettings) -> &mut ErosionStep {
    match &mut settings
        .stack
        .iter_mut()
        .find(|entry| entry.key == key(STEP))
        .expect("the step is in the stack")
        .kind
    {
        StackEntryKind::ErosionStep(step) => step,
        StackEntryKind::NoiseLayer(_) => panic!("an erosion step"),
    }
}

/// Returns `settings` with the erosion step's stream power off: what a
/// step that has been given no result reads.
fn without_stream_power(mut settings: TerrainSettings) -> TerrainSettings {
    step_of(&mut settings).stream_power.enabled = false;
    settings
}

/// Returns each stage's result of a run of `settings` as it landed, and the
/// last finished result.
fn landed(settings: &TerrainSettings) -> (Vec<Landed>, Arc<PrecomputedTerrain>) {
    let landed = run(settings.clone(), None);
    let result = landed
        .iter()
        .find_map(|landed| match &landed.result {
            StageResult::Columns(result) => Some(Arc::clone(result)),
            StageResult::Pass(_) => None,
        })
        .expect("the columns' stage landed");
    (landed, result)
}

/// Returns the stream power stage's landed result, which `landed` holds.
fn the_pass(landed: &[Landed]) -> &Landed {
    landed
        .iter()
        .find(|landed| landed.stage == Stage::StreamPower(key(STEP)))
        .expect("the stream power stage landed")
}

/// Returns the keys of every chunk around the surface of `terrain` at
/// `levels` within the small rectangle and across its edge.
fn keys(terrain: &Terrain<u32>, levels: std::ops::RangeInclusive<u8>) -> Vec<ChunkKey> {
    levels
        .flat_map(|level| {
            chunk_columns(level, FROM, TO)
                .into_iter()
                .flat_map(move |first| around_the_surface(terrain, level, first))
        })
        .collect()
}

/// Returns the number of voxels of `keys` that differ between `a` and `b`.
fn differing(a: &Terrain<u32>, b: &Terrain<u32>, keys: &[ChunkKey]) -> usize {
    let mut count = 0;
    for key in keys {
        let mut a = lookup(a, *key);
        let mut b = lookup(b, *key);
        count += super::cells(*key)
            .filter(|position| a(*position) != b(*position))
            .count();
    }
    count
}

/// Returns the stream power change of `landed`.
fn change_of(landed: &Landed) -> Arc<Change> {
    match &landed.result {
        StageResult::Pass(kept) => kept.stream_power().expect("a stream power result").1,
        StageResult::Columns(_) => panic!("a pass"),
    }
}

/// Returns `change` with the nodes from `from` to `to`, both included, a
/// voxel higher.
fn lifted(change: &Change, from: [usize; 2], to: [usize; 2]) -> Change {
    let [nx, nz] = change.counts();
    let mut steps = change.steps().to_vec();
    for b in from[1]..=to[1] {
        for a in from[0]..=to[0] {
            assert!(a < nx && b < nz, "the node lies in the grid");
            steps[b * nx + a] += 256;
        }
    }
    Change::new(change.counts(), steps)
}

/// With an erosion step with both parts on, live columns that hold the
/// stream power result its stage landed and `Terrain::precomputed` give the
/// same voxels, bit for bit, for every chunk at levels 0 to 5 within the
/// small rectangle and across its edge, from below the base top up past the
/// surface, and their hint bounds contain the exact ones; and the erosion
/// shows.
#[test]
fn live_columns_give_the_voxels_stored_columns_give_with_an_erosion_step() {
    let settings = eroded();
    let (landed, result) = landed(&settings);
    let stored_terrain = stored((*result).clone());

    // Live columns that took only the stream power stage's result, as they
    // do while the run goes on.
    let (live_terrain, handle) = live(settings.clone());
    let taken = handle
        .take_landed(the_pass(&landed).clone())
        .expect("taken");
    assert_eq!(taken, Invalidated::Columns);
    let keys = keys(&live_terrain, 0..=5);
    assert_same_voxels(&stored_terrain, &live_terrain, &keys, "erosion");
    for key in &keys {
        let (live, stored) = (
            hint_bounds(&live_terrain, *key),
            hint_bounds(&stored_terrain, *key),
        );
        assert!(live.highest_surface >= stored.highest_surface, "{key:?}");
        let lowest = match (live.lowest_surface, stored.lowest_surface) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(live), Some(stored)) => live <= stored,
        };
        assert!(lowest, "{key:?}");
    }

    // Live columns that took the finished result, as a file opens: its
    // kept result gives the same change.
    let (opened, handle) = live(settings.clone());
    handle.take_stored(Arc::clone(&result)).expect("taken");
    assert_same_voxels(&stored_terrain, &opened, &keys, "opened");

    // The erosion shows: with no result, live columns read the surface
    // without it.
    let (bare, _) = live(settings);
    assert!(differing(&bare, &live_terrain, &keys) > 0);
}

/// A step that has been given no result reads 0, so it's the surface with
/// stream power off, and the last result a step was given stands, through
/// changes of its settings, until the next lands.
#[test]
fn a_step_reads_the_last_result_it_was_given_or_none() {
    let settings = eroded();
    let (landed, _) = landed(&settings);
    let change = change_of(the_pass(&landed));

    // None given: the change is 0.
    let (terrain, handle) = live(settings.clone());
    let (off, _) = live(without_stream_power(settings.clone()));
    let keys = keys(&off, 0..=1);
    assert_eq!(differing(&terrain, &off, &keys), 0);

    // Given one, then a change to its steps: it keeps reading the result.
    handle
        .take_landed(the_pass(&landed).clone())
        .expect("taken");
    let mut slower = settings.clone();
    step_of(&mut slower).stream_power.steps += 10;
    handle.set(slower.clone()).expect("accepted");
    let (given, other) = live(slower);
    other.take_landed(the_pass(&landed).clone()).expect("taken");
    assert_eq!(differing(&terrain, &given, &keys), 0);
    assert!(differing(&terrain, &off, &keys) > 0);

    // Changing spacing leaves the old change in place until the new stage
    // lands, whether or not the new grid has the same number of nodes.
    for spacing in [8.25, 16.0] {
        let mut wider = settings.clone();
        step_of(&mut wider).stream_power.node_spacing = spacing;
        handle.set(wider).expect("accepted");
        assert_eq!(differing(&terrain, &given, &keys), 0, "spacing {spacing}");
    }
    handle.set(settings.clone()).expect("accepted");
    let (again, again_handle) = live(settings);
    again_handle
        .take_landed(the_pass(&landed).clone())
        .expect("taken");
    assert_eq!(differing(&terrain, &again, &keys), 0);
    assert!(differing(&terrain, &off, &keys) > 0);
    assert_eq!(change.counts(), [21, 16]);
}

/// A swap invalidates the columns whose rounded change differs, grown by
/// Catmull-Rom's 2 nodes and by the gully filter's reach, at every height,
/// and no others: the tiles and the hint slots wholly outside stand. A
/// result that rounds to the same change invalidates nothing.
#[test]
fn a_swap_invalidates_only_the_columns_its_change_moves() {
    let mut settings = eroded();
    let (landed, _) = landed(&settings);
    let change = change_of(the_pass(&landed));
    let lifted = Arc::new(lifted(&change, [10, 12], [11, 13]));

    for gully in [false, true] {
        step_of(&mut settings).gully_filter.enabled = gully;
        let (terrain, handle) = live(settings.clone());
        handle
            .take_change(key(STEP), Arc::clone(&change))
            .expect("taken");
        let everywhere = keys(&terrain, 0..=1);
        for key in &everywhere {
            let _ = lookup(&terrain, *key)(key.min_voxel());
        }
        let _ = terrain.take_invalidations();
        let (tiles, slots) = (tiles_filled(&terrain), filled_hint_slots(&terrain));

        // The same change again, as another allocation: nothing differs.
        let same = Arc::new(Change::new(change.counts(), change.steps().to_vec()));
        let taken = handle.take_change(key(STEP), same).expect("taken");
        assert_eq!(taken, Invalidated::Nothing);
        assert!(terrain.take_invalidations().is_empty());

        let taken = handle
            .take_change(key(STEP), Arc::clone(&lifted))
            .expect("taken");
        assert_eq!(taken, Invalidated::Columns);
        // Nodes 8 apart from the rectangle's from, 2 before the first and 2
        // after the last, and the gully filter's 1.5 gully sizes and 8.
        let reach = match gully {
            true => {
                let StackEntryKind::ErosionStep(erosion) = &step().kind else {
                    unreachable!()
                };
                (erosion.gully_filter.gully_size * 1.5).ceil() as i64 + 8
            }
            false => 0,
        };
        let x = [
            FROM[0] + 8 * (10 - 2) - reach,
            FROM[0] + 8 * (11 + 2) + reach,
        ];
        let z = [
            FROM[1] + 8 * (12 - 2) - reach,
            FROM[1] + 8 * (13 + 2) + reach,
        ];
        let clamp = |along: [i64; 2], axis: usize| {
            [
                along[0].max([FROM, TO][0][axis]),
                along[1].min([FROM, TO][1][axis]),
            ]
        };
        let (x, z) = (clamp(x, 0), clamp(z, 1));
        assert_eq!(
            terrain.take_invalidations(),
            vec![VoxelRange::new(
                IVec3::new(x[0] as i32, i32::MIN, z[0] as i32),
                IVec3::new(x[1] as i32, i32::MAX, z[1] as i32),
            )],
            "gully {gully}"
        );

        // Tiles and slots away from the columns stand, and those over them
        // are worked out again. With the gully filter's reach the columns
        // reach beyond the whole rectangle.
        if !gully {
            let far = chunk([2, 0, -2], 0);
            let _ = lookup(&terrain, far)(far.min_voxel());
            assert_eq!(tiles_filled(&terrain), tiles, "a far tile stands");
            // Some slots go with the tiles they read, and some stand.
            let standing = filled_hint_slots(&terrain);
            assert!(0 < standing && standing < slots, "{standing} of {slots}");
            let near = chunk([0, 0, 1], 0);
            let _ = lookup(&terrain, near)(near.min_voxel());
            assert!(
                tiles_filled(&terrain) > tiles,
                "a near tile is worked out again"
            );
        }
    }
}

#[test]
fn replacing_a_change_on_a_different_grid_invalidates_both_footprints() {
    let mut settings = eroded();
    step_of(&mut settings).gully_filter.enabled = false;
    let (terrain, handle) = live(settings.clone());
    let counts = [21, 16];
    let still = Change::new(counts, vec![0; counts.iter().product()]);
    handle
        .take_change(key(STEP), Arc::new(lifted(&still, [5, 5], [5, 5])))
        .expect("taken");
    step_of(&mut settings).stream_power.node_spacing = 8.25;
    handle.set(settings).expect("accepted");
    let _ = terrain.take_invalidations();

    // On the old eight-voxel grid the changed node reads from nodes 3 to
    // 7 in both directions. The new grid's change is far from that area.
    assert_eq!(
        handle
            .take_change(key(STEP), Arc::new(lifted(&still, [16, 9], [16, 9])))
            .expect("taken"),
        Invalidated::Columns
    );
    let invalidated = terrain.take_invalidations();
    assert_eq!(invalidated.len(), 2);
    assert!(invalidated.contains(&VoxelRange::new(
        IVec3::new(-46, i32::MIN, -21),
        IVec3::new(-14, i32::MAX, 11),
    )));
    assert!(invalidated.contains(&VoxelRange::new(
        IVec3::new(45, i32::MIN, 12),
        IVec3::new(79, i32::MAX, 46),
    )));
}

#[test]
fn replacing_a_change_invalidates_where_the_old_grid_edge_was_read() {
    let mut settings = eroded();
    step_of(&mut settings).gully_filter.enabled = false;
    let (terrain, handle) = live(settings.clone());
    let still = Change::new([21, 16], vec![0; 21 * 16]);
    handle
        .take_change(key(STEP), Arc::new(lifted(&still, [0, 15], [0, 15])))
        .expect("taken");

    settings.rectangle.from.x -= 64;
    settings.rectangle.to.z += 64;
    step_of(&mut settings).stream_power.node_spacing = 16.0;
    handle.set(settings).expect("accepted");
    let _ = terrain.take_invalidations();

    // The old left/top edge node continues into the expanded rectangle
    // until the new grid lands, even beyond its two-node interior reach.
    let replacement = Arc::new(Change::new([15, 13], vec![0; 15 * 13]));
    assert_eq!(
        handle.take_change(key(STEP), replacement).expect("taken"),
        Invalidated::Columns
    );
    assert_eq!(
        terrain.take_invalidations(),
        vec![VoxelRange::new(
            IVec3::new(-134, i32::MIN, 59),
            IVec3::new(-54, i32::MAX, 139),
        )],
    );
}

/// The result a swap lets go is dropped on the handle's own thread.
#[test]
fn the_result_a_swap_lets_go_is_dropped_off_the_calling_thread() {
    let settings = eroded();
    let (landed, _) = landed(&settings);
    let change = change_of(the_pass(&landed));
    let (_terrain, handle) = live(settings);
    handle
        .take_change(key(STEP), Arc::clone(&change))
        .expect("taken");
    let dropped = handle.dropped_off_thread();
    let again = lifted(&change, [3, 3], [4, 4]);
    handle
        .take_change(key(STEP), Arc::new(again))
        .expect("taken");
    let start = Instant::now();
    while handle.dropped_off_thread() == dropped {
        assert!(start.elapsed() < Duration::from_secs(10), "it's dropped");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn removing_an_erosion_step_releases_its_change_and_rejects_late_arrivals() {
    let settings = eroded();
    let (terrain, handle) = live(settings.clone());
    let (stages, result) = landed(&settings);
    let pass = the_pass(&stages);
    let held = Arc::downgrade(&change_of(pass));
    handle.take_landed(pass.clone()).expect("taken");
    handle.take_stored(result).expect("stored");
    drop(stages);

    let mut without = settings.clone();
    without.stack.retain(|entry| entry.key != key(STEP));
    handle.set(without).expect("accepted");

    let start = Instant::now();
    while held.strong_count() != 0 {
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "the removed change is released"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = terrain.take_invalidations();
    let count = handle.stages_taken();
    let (stages, result) = landed(&settings);
    assert_eq!(
        handle
            .take_landed(the_pass(&stages).clone())
            .expect("ignored"),
        Invalidated::Nothing
    );
    assert_eq!(
        handle.take_kept(&result).expect("ignored"),
        Invalidated::Nothing
    );
    assert_eq!(
        handle.take_stored(result).expect("ignored"),
        Invalidated::Nothing
    );
    assert_eq!(handle.stages_taken(), count);
    assert!(terrain.take_invalidations().is_empty());

    handle.set(settings.clone()).expect("accepted");
    let (unworked, _) = live(settings);
    assert_eq!(differing(&terrain, &unworked, &keys(&unworked, 0..=0)), 0);
    assert!(matches!(
        handle.stream_power_cost(key(STEP)).unwrap().value,
        StreamPowerCost::Estimated { .. }
    ));
}

/// The cost and node count must describe the same grid.
#[test]
fn stream_power_has_its_time_over_its_nodes_in_the_last_run() {
    let settings = eroded();
    let (landed, _) = landed(&settings);
    let (_terrain, handle) = live(settings.clone());
    let nodes = {
        let [nx, nz] = change_of(the_pass(&landed)).counts();
        (nx * nz) as u64
    };
    let before = handle.stream_power_cost(key(STEP)).expect("a cost").value;
    let StreamPowerCost::Estimated {
        time,
        nodes: counted,
    } = before
    else {
        panic!("no run yet: {before:?}");
    };
    assert_eq!(counted, nodes);
    let expected = nodes as f64 * STEPS as f64 * 131.0 / 1e9;
    assert!((time.as_secs_f64() - expected).abs() < 1e-9, "{time:?}");

    for landed in landed.iter().cloned() {
        handle.take_landed(landed).expect("taken");
    }
    let took = the_pass(&landed).time.time;
    assert_eq!(
        handle.stream_power_cost(key(STEP)).expect("a cost").value,
        StreamPowerCost::Ran { time: took, nodes }
    );
    // A step with stream power off has none.
    let (_, off) = live(without_stream_power(settings));
    assert!(off.stream_power_cost(key(STEP)).is_none());
    assert!(off.stream_power_cost(key(1)).is_none());
}

#[test]
fn stream_power_timing_keeps_its_node_count_after_an_older_result_is_restored() {
    let settings = eroded();
    let (first, original) = landed(&settings);
    let (_, handle) = live(settings.clone());
    handle
        .take_landed(the_pass(&first).clone())
        .expect("the first pass lands");

    let mut wider = settings.clone();
    step_of(&mut wider).stream_power.node_spacing = 16.0;
    handle.set(wider.clone()).expect("the spacing changes");
    let (second, current) = landed(&wider);
    let second = the_pass(&second);
    handle
        .take_landed(second.clone())
        .expect("the second pass lands");
    let [nx, nz] = change_of(second).counts();
    let measured = StreamPowerCost::Ran {
        time: second.time.time,
        nodes: (nx * nz) as u64,
    };

    handle.set(settings).expect("undo restores the spacing");
    handle.take_kept(&original).expect("the older pass returns");
    assert_eq!(handle.stream_power_cost(key(STEP)).unwrap().value, measured);
    handle
        .take_stored(current)
        .expect("the newer columns return");
    handle
        .take_stored(original)
        .expect("the older columns return");
    assert_eq!(handle.stream_power_cost(key(STEP)).unwrap().value, measured);
}

/// The initial estimate includes stream power on one thread regardless
/// of the number of threads available to the other stages.
#[test]
fn the_estimate_counts_stream_power_before_any_run() {
    let threads = NonZeroUsize::new(4).expect("4");
    let mut settings = eroded();
    step_of(&mut settings).stream_power.steps = 1_000_000;
    let (_terrain, handle) = live(settings.clone());
    let (_, off) = live(without_stream_power(settings.clone()));
    let [nx, nz] =
        bvw_terrain_core::stream_power::NodeGrid::new(&settings.rectangle, 8.0).counts();
    let stream = (nx * nz) as f64 * 1_000_000.0 * 131.0 / 1e9;
    let with = block_on(handle.estimate(threads)).value.as_secs_f64();
    let without = block_on(off.estimate(threads)).value.as_secs_f64();
    assert!(
        (with - without - stream).abs() < stream * 0.05 + 0.5,
        "{with} s against {without} s and {stream} s"
    );
}

/// The gully filter's time a column is timed as live columns work columns
/// out, by its erosion step's key, and starts afresh when its settings
/// change.
#[test]
fn the_gully_filters_time_a_column_is_measured_as_columns_are_worked_out() {
    let settings = eroded();
    let (terrain, handle) = live(settings.clone());
    let cost = |handle: &LiveColumns<u32>| handle.cost(key(STEP)).expect("a cost").value;
    assert_eq!(cost(&handle), PieceCost::NotMeasuredYet);
    let keys = keys(&terrain, 0..=0);
    for key in &keys {
        let _ = lookup(&terrain, *key)(key.min_voxel());
    }
    let PieceCost::Measured {
        nanos_per_column,
        tiles,
    } = cost(&handle)
    else {
        panic!("timed: {:?}", cost(&handle));
    };
    assert!(nanos_per_column > 0.0 && tiles > 0);

    // A change to the filter starts its figure afresh, and one to the step's
    // stream power doesn't touch it.
    let mut stronger = settings.clone();
    step_of(&mut stronger).gully_filter.strength = 20.0.into();
    handle.set(stronger).expect("accepted");
    assert_eq!(cost(&handle), PieceCost::NotMeasuredYet);
    handle.set(settings.clone()).expect("accepted");
    let mut other = settings.clone();
    step_of(&mut other).stream_power.steps += 1;
    for key in &keys {
        let _ = lookup(&terrain, *key)(key.min_voxel());
    }
    handle.set(other).expect("accepted");
    assert!(matches!(cost(&handle), PieceCost::Measured { .. }));

    // With the filter off, nothing works it out.
    let mut off = settings;
    step_of(&mut off).gully_filter.enabled = false;
    handle.set(off).expect("accepted");
    assert!(handle.cost(key(STEP)).is_none());
}
