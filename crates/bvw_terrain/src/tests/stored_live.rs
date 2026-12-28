//! Live columns reading stored columns: taking them from this release and
//! another, where they're current and where a change stops them being,
//! each stage's result as it lands, the old result dropped off the thread
//! that swapped it, the estimate from the last run's stage times, and
//! spreads read from stored columns

use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::math::IVec3;
use bevy::tasks::block_on;
use bevy_voxel_world::prelude::{ChunkKey, VoxelRange, VoxelWorldGenerator};
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::precompute::{
    self, Input, Landed, Options, PrecomputedTerrain, Stage, StoredColumns,
    StoredHintBounds, StoredParts,
};
use bvw_terrain_core::settings::{ConditionKind, Fill};
use bvw_terrain_core::surface::Sampled;
use serde_json::Value;

use super::stacks::bar_weight_materials;
use super::{cells, hint_bounds, live, lookup, materials, precomputed};
use crate::live::{
    dropped_here, stored_samples_read, stored_tiles_here, worked_out_here,
};
use crate::{Invalidated, Terrain};

/// The rectangle of these tests: from (−70, −45) to (90, 75), which spans
/// several regions of columns at level 0 with a region edge of 32.
const FROM: [i64; 2] = [-70, -45];
const TO: [i64; 2] = [90, 75];

/// The region edge of these tests: the least a world file allows.
const EDGE: u32 = 32;

/// Returns the bar-weight reference terrain's stack with its soil layers
/// and material rules over the small rectangle, with a floor at −40 and a
/// fill margin of 24.
fn small() -> TerrainSettings {
    let mut settings = bar_weight_materials();
    settings.rectangle = super::rectangle(FROM, TO);
    settings.fill = Fill::Floor;
    settings.fill_margin = 24.0;
    // Nothing reads the rivers and lakes pass's result into voxels yet, and
    // its stage is one these tests don't count.
    settings.water.enabled = false;
    settings
}

/// Returns `settings` with the chance of the gravel rule, its third, at
/// `chance`: a change of what the voxels and the hint bounds read, and of
/// nothing a column reads.
fn with_chance(mut settings: TerrainSettings, chance: f64) -> TerrainSettings {
    for condition in &mut settings.material_rules[2].conditions {
        if let ConditionKind::Chance { chance: setting } = &mut condition.kind {
            *setting = chance.into();
        }
    }
    settings
}

/// Returns `settings` with the base height raised by `by`: a change every
/// column reads.
fn raised(mut settings: TerrainSettings, by: f64) -> TerrainSettings {
    settings.base_height += by;
    settings
}

/// Returns the level-0 chunk keys of a few chunk columns within the
/// rectangle, from below the lowest surface to above the highest.
fn keys(terrain: &Terrain<u32>) -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    for first in [[-64, -32], [0, 0], [32, 32], [64, -32]] {
        let at = |y: i32| ChunkKey::new(IVec3::new(first[0] / 32, y, first[1] / 32), 0);
        let bounds = hint_bounds(terrain, at(0));
        let highest = bounds.highest_surface.unwrap_or(0).div_euclid(32) + 1;
        let lowest = bounds.base_top.unwrap_or(-40).min(-40).div_euclid(32) - 1;
        keys.extend((lowest..=highest).map(at));
    }
    keys
}

/// Asserts that every sample of each of `keys` is the same voxel in
/// `terrain` as in a fresh terrain over live columns of `settings`.
fn assert_live_voxels(
    terrain: &Terrain<u32>,
    settings: &TerrainSettings,
    keys: &[ChunkKey],
) {
    let (fresh, _) = live(settings.clone());
    for key in keys {
        let mut got = lookup(terrain, *key);
        let mut want = lookup(&fresh, *key);
        for position in cells(*key) {
            assert_eq!(got(position), want(position), "{key:?} at {position}");
        }
    }
}

/// Returns the result `settings` precompute to in another release: their
/// own result's parts, stamped with another `made_by`, put together as a
/// world file's stored parts are.
fn another_release(settings: &TerrainSettings) -> PrecomputedTerrain {
    let terrain = without_kept_passes(settings, Some("0.0.1-another"));
    assert!(!terrain.made_by_this_release());
    terrain
}

fn without_kept_passes(
    settings: &TerrainSettings,
    release: Option<&str>,
) -> PrecomputedTerrain {
    let result = precomputed(settings.clone(), EDGE);
    reopen_without_passes(&input(settings.clone()), &result, release)
}

pub(super) fn reopen_without_passes(
    input: &Input,
    result: &PrecomputedTerrain,
    release: Option<&str>,
) -> PrecomputedTerrain {
    let stamped = |attributes: Option<serde_json::Map<String, Value>>| {
        let mut attributes = attributes.expect("the result holds the section");
        if let Some(release) = release {
            attributes.insert("made_by".into(), release.into());
        }
        attributes
    };
    let parts = StoredParts {
        columns: Some(StoredColumns {
            attributes: stamped(result.columns_attributes()),
            parts: result.columns().to_vec(),
        }),
        hint_bounds: Some(StoredHintBounds {
            attributes: stamped(result.hint_bounds_attributes()),
            part: result
                .hint_bounds()
                .expect("the result has hint bounds")
                .clone(),
        }),
        kept_results: Vec::new(),
    };
    PrecomputedTerrain::from_stored(input, parts).expect("the parts read")
}

/// Returns the precompute's input of `settings`, with the fixture's table.
pub(super) fn input(settings: TerrainSettings) -> Input {
    Input {
        settings,
        materials: materials(),
        painted_maps: Vec::new(),
        region_edge: EDGE,
    }
}

/// Runs the precompute of `settings` from `previous` to its end, on 2
/// threads, and returns each stage's result as it landed.
pub(super) fn run(
    settings: TerrainSettings,
    previous: Option<Arc<PrecomputedTerrain>>,
) -> Vec<Landed> {
    let options = Options {
        threads: 2,
        on_thread_start: None,
        previous,
    };
    let run = precompute::precompute(input(settings), options).expect("accepted");
    let start = Instant::now();
    while !run.is_finished() {
        assert!(start.elapsed() < Duration::from_secs(60), "the run ends");
        std::thread::sleep(Duration::from_millis(5));
    }
    run.take_landed()
}

/// Returns whether `invalidations` reach every voxel.
fn everything(invalidations: &[VoxelRange]) -> bool {
    invalidations.contains(&VoxelRange::EVERYTHING)
}

#[test]
fn stored_columns_from_this_release_invalidate_nothing_and_fill_tiles_where_current() {
    let settings = small();
    let (terrain, handle) = live(settings.clone());
    // A chunk asked for before keeps its live tile and hint slot.
    let before = keys(&terrain);
    lookup(&terrain, before[0])(cells(before[0]).next().expect("a cell"));
    terrain.take_invalidations();

    let result = Arc::new(precomputed(settings.clone(), EDGE));
    let taken = handle.take_stored(Arc::clone(&result)).expect("taken");
    assert_eq!(taken, Invalidated::Nothing);
    assert!(terrain.take_invalidations().is_empty());
    assert!(Arc::ptr_eq(&handle.stored().expect("held"), &result));

    // Tiles and hint slots asked for from now on read the stored columns,
    // which give live columns' bits.
    let (tiles, bounds) = (stored_tiles_here(), worked_out_here());
    let keys = keys(&terrain);
    assert_live_voxels(&terrain, &settings, &keys);
    assert!(
        stored_tiles_here() > tiles,
        "tiles are read from the stored columns"
    );
    assert_eq!(
        worked_out_here(),
        bounds,
        "hint bounds are read, not worked out"
    );
}

#[test]
fn a_change_makes_regions_stop_being_current_where_it_reaches() {
    let settings = small();
    let (terrain, handle) = live(settings.clone());
    handle
        .take_stored(Arc::new(precomputed(settings.clone(), EDGE)))
        .expect("taken");

    // A rule's chance: every column reads the same, so every region stays
    // current, but the hint bounds read the rules, so they're worked out.
    let chance = with_chance(settings.clone(), 0.3);
    handle.set(chance.clone()).expect("accepted");
    let (tiles, bounds) = (stored_tiles_here(), worked_out_here());
    let keys = keys(&terrain);
    assert_live_voxels(&terrain, &chance, &keys);
    assert!(stored_tiles_here() > tiles, "the regions are still current");
    assert!(worked_out_here() > bounds, "the hint bounds aren't");

    // The base height reaches every column: none is current.
    let higher = raised(settings.clone(), 5.0);
    handle.set(higher.clone()).expect("accepted");
    let tiles = stored_tiles_here();
    assert_live_voxels(&terrain, &higher, &keys);
    assert_eq!(stored_tiles_here(), tiles, "no region is current");

    // Back to the settings they were made from, they're current again.
    handle.set(settings.clone()).expect("accepted");
    let (tiles, bounds) = (stored_tiles_here(), worked_out_here());
    assert_live_voxels(&terrain, &settings, &keys);
    assert!(stored_tiles_here() > tiles);
    for key in &keys {
        hint_bounds(&terrain, *key);
    }
    assert_eq!(worked_out_here(), bounds);
}

#[test]
fn stored_columns_another_release_made_invalidate_every_chunk_and_show_until_a_change() {
    let settings = small();
    let (terrain, handle) = live(settings.clone());
    terrain.take_invalidations();

    let taken = handle
        .take_stored(Arc::new(another_release(&settings)))
        .expect("taken");
    assert_eq!(taken, Invalidated::Everything);
    assert!(everything(&terrain.take_invalidations()));
    // Shown as they are, for the settings they were made from.
    let tiles = stored_tiles_here();
    let keys = keys(&terrain);
    for key in &keys {
        lookup(&terrain, *key)(cells(*key).next().expect("a cell"));
    }
    assert!(stored_tiles_here() > tiles);

    // Any change, even of a name, gives way to live columns' bits.
    let mut renamed = settings.clone();
    renamed.material_rules[0].name = "Renamed".into();
    handle.set(renamed.clone()).expect("accepted");
    assert!(everything(&terrain.take_invalidations()));
    let tiles = stored_tiles_here();
    assert_live_voxels(&terrain, &renamed, &keys);
    assert_eq!(stored_tiles_here(), tiles);

    // This release's own result, taken while another's isn't shown,
    // invalidates nothing.
    let taken = handle
        .take_stored(Arc::new(precomputed(renamed, EDGE)))
        .expect("taken");
    assert_eq!(taken, Invalidated::Nothing);
    assert!(terrain.take_invalidations().is_empty());
}

#[test]
fn the_old_result_is_dropped_on_the_handles_own_thread() {
    let settings = small();
    let (terrain, handle) = live(settings.clone());
    let dropped = dropped_here();
    for _ in 0..3 {
        handle
            .take_stored(Arc::new(precomputed(settings.clone(), EDGE)))
            .expect("taken");
    }
    handle.set(raised(settings.clone(), 3.0)).expect("accepted");
    handle
        .take_stored(Arc::new(another_release(&settings)))
        .expect("taken");
    for landed in run(settings, None) {
        handle.take_landed(landed).expect("taken");
    }
    // Five results were let go, none on this thread.
    let start = Instant::now();
    while handle.dropped_off_thread() < 5 {
        assert!(start.elapsed() < Duration::from_secs(10), "they're dropped");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(dropped_here(), dropped);
    // Nor are the last ones, with the terrain and its handle.
    drop((terrain, handle));
    assert_eq!(dropped_here(), dropped);
}

#[test]
fn the_estimate_is_the_last_whole_runs_stage_time_and_each_stage_has_its_time() {
    let threads = std::num::NonZeroUsize::new(2).expect("2");
    let settings = small();
    let (_terrain, handle) = live(settings.clone());
    assert!(handle.stage_times().is_empty());
    assert_eq!(handle.stages_taken(), 0);

    // A whole run's stage time replaces the estimate before any run.
    let landed = run(settings.clone(), None);
    let result = match &landed[0].result {
        precompute::StageResult::Columns(result) => Arc::clone(result),
        precompute::StageResult::Pass(_) => panic!("only the columns' stage"),
    };
    let whole = landed[0].time;
    assert!(whole.whole);
    for landed in landed {
        handle.take_landed(landed).expect("taken");
    }
    assert_eq!(handle.stages_taken(), 1);
    assert_eq!(handle.stage_times(), vec![(Stage::Columns, whole)]);
    assert_eq!(block_on(handle.estimate(threads)).value, whole.time);

    // A run from it that works out only the hint bounds isn't whole: the
    // stage's time is its own, and the estimate stays the whole run's.
    let chance = with_chance(settings, 0.3);
    handle.set(chance.clone()).expect("accepted");
    let landed = run(chance, Some(result));
    let part = landed[0].time;
    assert!(!part.whole);
    for landed in landed {
        handle.take_landed(landed).expect("taken");
    }
    assert_eq!(handle.stage_times(), vec![(Stage::Columns, part)]);
    assert_eq!(block_on(handle.estimate(threads)).value, whole.time);
}

#[test]
fn a_spread_read_from_stored_columns_is_the_one_live_columns_give() {
    let settings = small();
    let (_terrain, handle) = live(settings.clone());
    let (_fresh, fresh) = live(settings.clone());
    handle
        .take_stored(Arc::new(precomputed(settings, EDGE)))
        .expect("taken");
    for sampled in [Sampled::SurfaceHeight, Sampled::Slope] {
        let read = stored_samples_read();
        let stored = block_on(handle.spread(sampled).expect("a spread")).value;
        assert!(
            stored_samples_read() > read,
            "{sampled:?} reads stored columns"
        );
        let live = block_on(fresh.spread(sampled).expect("a spread")).value;
        assert_eq!(stored, live, "{sampled:?}");
    }
}

#[test]
fn the_stale_lake_uses_stored_water_before_any_pass_lands() {
    let mut settings = super::water::guided_lake_world();
    let (_, handle) = live(settings.clone());
    handle
        .take_stored(Arc::new(another_release(&settings)))
        .unwrap();
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let stored = sample();
    let depth = stored.water_depth[0];
    assert!(depth > 3.0);
    settings.base_height += 2.0;
    handle.set(settings).unwrap();
    let stale = sample();
    // Without the kept carve, the new flat bed is above the stored lake.
    assert_eq!(stale.water_depth[0], 0.0);
    assert_eq!(stale.ground.values[0], 2.0);
}

#[test]
fn the_water_review_preserves_fresh_stored_columns_without_kept_passes() {
    let mut settings = super::water::guided_lake_world();
    let precomputed = without_kept_passes(&settings, None);
    assert!(precomputed.made_by_this_release());
    let water = precomputed.rivers_and_lakes().expect("recovered water");
    let stored_height = water.finished_surface([16, 16]).unwrap() as f64 / 256.0;
    assert!(stored_height < -3.0);
    let (_, handle) = live(settings.clone());
    handle.take_stored(Arc::new(precomputed)).unwrap();
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;

    let fresh = sample();
    assert_eq!(fresh.ground.values[0], stored_height);
    assert_eq!(fresh.ground.values[0] + fresh.water_depth[0], 0.0);
    settings.base_height += 2.0;
    handle.set(settings).unwrap();
    let stale = sample();
    assert_eq!(stale.ground.values[0], 2.0);
    assert_eq!(stale.water_depth[0], 0.0);
}

#[test]
fn the_water_review_leaves_live_columns_untouched_when_a_stored_swap_is_refused() {
    use crate::hints::TABLE_ALLOCATIONS_LEFT;

    let settings = super::water::guided_lake_world();
    let (_, handle) = live(settings.clone());
    let stored = Arc::new(precomputed(settings, EDGE));
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let before = sample();
    assert_eq!(before.water_depth, vec![0.0]);
    // The incoming stored adapter can allocate. Only the subsequent
    // replacement live state fails.
    let limit = TABLE_ALLOCATIONS_LEFT.with(|limit| limit.replace(Some(1)));
    let swapped = handle.take_stored(stored);
    TABLE_ALLOCATIONS_LEFT.with(|cell| cell.set(limit));
    assert!(swapped.is_err());
    assert!(handle.stored().is_none());
    let after = sample();
    assert_eq!(after.ground.values, before.ground.values);
    assert_eq!(after.water_depth, before.water_depth);
}

#[test]
fn the_water_review_preserves_a_passless_bed_through_material_and_name_edits() {
    use bevy_voxel_world::prelude::WorldVoxel;
    use bvw_terrain_core::settings::{Condition, MaterialRule, WaterKind};

    let mut settings = super::water::guided_lake_world();
    let precomputed = without_kept_passes(&settings, None);
    let (terrain, handle) = live(settings.clone());
    handle.take_stored(Arc::new(precomputed)).unwrap();
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let original = sample();
    let y = |y| IVec3::new(16, y, 16);
    let key = ChunkKey::new(IVec3::new(0, -1, 0), 0);
    let stone = settings.base_material;
    let grass = 10;
    assert_ne!(settings.water.material, grass);

    settings.water.material = grass;
    handle.set(settings.clone()).unwrap();
    assert_eq!(sample().ground.values, original.ground.values);
    assert_eq!(sample().water_depth, original.water_depth);
    assert_eq!(lookup(&terrain, key)(y(-3)), WorldVoxel::Solid(grass));
    assert_eq!(lookup(&terrain, key)(y(-12)), WorldVoxel::Solid(stone));

    let height = settings.base_height;
    settings.base_height += 2.0;
    handle.set(settings.clone()).unwrap();
    assert_eq!(sample().ground.values, vec![2.0]);
    settings.base_height = height;
    handle.set(settings.clone()).unwrap();
    assert_eq!(sample().ground.values, original.ground.values);
    assert_eq!(sample().water_depth, original.water_depth);
    assert_eq!(lookup(&terrain, key)(y(-3)), WorldVoxel::Solid(grass));

    settings.water_guides[0].name = "Renamed lake".into();
    settings.material_rules.push(MaterialRule {
        key: uuid::Uuid::from_u128(55),
        name: "Lake bed".into(),
        enabled: true,
        material: grass,
        conditions: vec![Condition {
            kind: ConditionKind::NearestWater {
                water: vec![WaterKind::Lake],
            },
            other_fields: Default::default(),
        }],
        other_fields: Default::default(),
    });
    handle.set(settings).unwrap();
    assert_eq!(sample().ground.values, original.ground.values);
    assert_eq!(sample().water_depth, original.water_depth);
    assert_eq!(lookup(&terrain, key)(y(-12)), WorldVoxel::Solid(grass));
}

#[test]
fn the_water_review_does_not_mix_another_releases_bed_with_live_material_fields() {
    use bevy_voxel_world::prelude::WorldVoxel;

    let mut settings = super::water::guided_lake_world();
    let original_settings = settings.clone();
    let (terrain, handle) = live(settings.clone());
    handle
        .take_stored(Arc::new(another_release(&settings)))
        .unwrap();
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let original = sample();
    assert!(original.ground.values[0] < -3.0);

    let key = ChunkKey::new(IVec3::new(0, -1, 0), 0);
    let at = IVec3::new(16, -3, 16);
    let lake_water = WorldVoxel::Solid(settings.water.material);
    assert_eq!(lookup(&terrain, key)(at), lake_water);
    settings.water_guides[0].name = "Lake after opening".into();
    handle.set(settings).unwrap();
    let edited = sample();
    assert_eq!(edited.ground.values, vec![0.0]);
    // The live bed is now at the archived lake's waterline.
    assert_eq!(original.ground.values[0] + original.water_depth[0], 0.0);
    assert_eq!(edited.water_depth, vec![0.0]);
    assert_eq!(
        lookup(&terrain, key)(at),
        WorldVoxel::Solid(original_settings.base_material)
    );
    terrain.take_invalidations();

    handle.set(original_settings).unwrap();
    assert_eq!(sample().ground.values, original.ground.values);
    assert_eq!(sample().water_depth, original.water_depth);
    assert!(everything(&terrain.take_invalidations()));
    assert_eq!(lookup(&terrain, key)(at), lake_water);
}

#[test]
fn the_water_review_removing_a_disabled_step_keeps_a_newer_stored_lake_fresh() {
    use bevy_voxel_world::prelude::WorldVoxel;

    let mut settings = super::water::eroded_lake_world();
    let (terrain, handle) = live(settings.clone());
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let active = run(settings.clone(), None)
        .into_iter()
        .find(|landed| matches!(landed.stage, Stage::StreamPower(_)))
        .unwrap();
    handle.take_landed(active).unwrap();
    assert!(sample().ground.values[0] > 0.1);

    settings.stack[0].enabled = false;
    handle.set(settings.clone()).unwrap();
    assert_eq!(sample().ground.values, vec![0.0]);
    let stored = without_kept_passes(&settings, None);
    handle.take_stored(Arc::new(stored)).unwrap();
    let original = sample();
    assert!(original.ground.values[0] < -3.0);

    let water = WorldVoxel::Solid(settings.water.material);
    settings.stack.clear();
    handle.set(settings).unwrap();
    let key = ChunkKey::new(IVec3::new(0, -1, 0), 0);
    assert_eq!(lookup(&terrain, key)(IVec3::new(16, -3, 16)), water);
    assert_eq!(sample().ground.values, original.ground.values);
    assert_eq!(sample().water_depth, original.water_depth);
}
