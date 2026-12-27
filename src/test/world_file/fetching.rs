//! Tests of how a world file fetches its objects, fails and drops regions
//!
//! Each test scripts the [`ScriptedSource`] to hold, fail or corrupt reads,
//! and observes the fetches through the reads the source counts, the chunk
//! states and the voxels of the world. The tests that wait between retries
//! step the real time of the app by a fixed amount each frame.

use std::sync::Mutex;
use std::time::Duration;

use bevy::time::TimeUpdateStrategy;

use super::super::move_cameras;
use super::super::scripted_source::ReadFailure;
use super::*;
use crate::world_file::format::builder::WrittenFiles;
use crate::world_file::{PartKey, RegionKey};

/// The edge of the regions of [`slab`], one chunk.
const SLAB_EDGE: i32 = 32;

/// Builds a world file of 49 one-chunk regions in a slab at chunk height 0,
/// reaching three chunks from the origin along x and z. Each region holds one
/// stone voxel at a place of its own, so no two parts are one object.
fn slab() -> WrittenFiles {
    let regions = (-3..=3)
        .flat_map(|z| (-3..=3).map(move |x| IVec3::new(x, 0, z)))
        .collect();
    builder::build(&WorldFileContent {
        region_edge: SLAB_EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions,
            voxel: Box::new(|position| {
                let region = position.div_euclid(IVec3::splat(SLAB_EDGE));
                let mark = IVec3::new(region.x + 4, 0, region.z + 4);
                if position.rem_euclid(IVec3::splat(SLAB_EDGE)) == mark {
                    PaletteEntry::Material(STONE)
                } else {
                    PaletteEntry::Air
                }
            }),
        }),
        ..Default::default()
    })
}

/// Returns the paths of the region parts of `files`, as the source counts
/// them.
pub(super) fn parts_of(files: &WrittenFiles, table: &str) -> Vec<String> {
    files
        .keys()
        .filter(|path| path.ends_with(".bin") && !path.contains(table))
        .map(|path| format!("keep/{path}"))
        .collect()
}

/// Returns the path of the material table part of `files`, relative to its
/// directory: the one part a manifest names in an unkeyed section.
pub(super) fn table_of(files: &WrittenFiles) -> String {
    use crate::world_file::format::manifest::{Manifest, SectionContent};
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    manifest
        .sections()
        .iter()
        .find_map(|entry| match entry.content() {
            SectionContent::Unkeyed(part) => Some(part.hash.to_string()),
            SectionContent::Keyed { .. } => None,
        })
        .unwrap()
}

/// [`KeepWorld`], with at most two fetches in flight.
#[derive(Resource, Clone, Default)]
struct CappedWorld;

impl VoxelWorldConfig for CappedWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator().max_fetches(2)
    }
}

/// Holds every region part of `files` in `source`, runs `app` long enough
/// for the world to want them all, and returns the reads held at the end.
fn hold_every_region(
    app: &mut App,
    source: &ScriptedSource,
    files: &WrittenFiles,
) -> usize {
    let table = table_of(files);
    for part in parts_of(files, &table) {
        source.hold(part);
    }
    for _ in 0..60 {
        app.update();
    }
    source.held_reads()
}

#[test]
fn fetches_in_flight_never_pass_eight_by_default() {
    let files = slab();
    let (mut app, source) = app_serving::<KeepWorld, _>(files.clone());
    assert_eq!(hold_every_region(&mut app, &source, &files), 8);
    assert_eq!(source.most_held_reads(), 8);
}

#[test]
fn fetches_in_flight_never_pass_the_cap_the_generator_sets() {
    let files = slab();
    let (mut app, source) = app_serving::<CappedWorld, _>(files.clone());
    assert_eq!(hold_every_region(&mut app, &source, &files), 2);

    // Releasing the regions one at a time keeps the cap filled, and never
    // passes it.
    let table = table_of(&files);
    for part in parts_of(&files, &table) {
        source.release(part);
        app.update();
        assert!(source.held_reads() <= 2);
    }
    until_ready::<CappedWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(source.most_held_reads(), 2);
    assert_eq!(
        get_voxel::<CappedWorld>(&mut app, IVec3::new(4, 0, 4)),
        WorldVoxel::Solid(STONE_INDEX)
    );
}

/// Runs `app` with the real time stepping 500 ms each frame, so waits
/// between retries pass in few frames.
fn step_time(app: &mut App) {
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        500,
    )));
}

/// Returns the real time of `app`.
fn now(app: &App) -> Duration {
    app.world().resource::<Time<Real>>().elapsed()
}

/// Runs `app` for `frames` frames.
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

/// The part of the one region of the fixture `paletted-none`, at the origin.
const ORIGIN_REGION: &str =
    "keep/objects/6d7c31f9e886456af68e6c73d9324fa944ab8d91b2f04291dd04fdc679cd16c4.bin";

/// The part index of the voxels of the fixture `paletted-none`.
const VOXEL_INDEX: &str =
    "keep/objects/751d4d0dbec6c055ca77d2d30a38f60006d3d59a8ec558bbde1401387aba21be.json";

/// The hash of the origin region of `paletted-none`.
const ORIGIN_HASH: &str =
    "6d7c31f9e886456af68e6c73d9324fa944ab8d91b2f04291dd04fdc679cd16c4";

/// The hash of the part index of the voxels of `paletted-none`.
const INDEX_HASH: &str =
    "751d4d0dbec6c055ca77d2d30a38f60006d3d59a8ec558bbde1401387aba21be";

/// The ID of the voxels section of the files the builder builds.
const VOXEL_SECTION: u64 = 2;

/// What an object failure names: the section, the key and the hash, and
/// whether it is permanent.
type Named = (Option<u64>, Option<PartKey>, Option<String>, bool);

/// Returns what each object failure among `errors` names.
fn object_failures(errors: &Mutex<Vec<WorldFileError>>) -> Vec<Named> {
    let errors = errors.lock().unwrap();
    errors
        .iter()
        .filter_map(|error| match &error.error {
            WorldFileProblem::ObjectFailed(failure) => Some((
                failure.section,
                failure.key.clone(),
                failure.hash.clone(),
                failure.permanent,
            )),
            _ => None,
        })
        .collect()
}

/// Returns what the object failure of the origin region of `paletted-none`
/// names.
fn origin_region_failure(permanent: bool) -> Named {
    let key = RegionKey {
        position: IVec3::ZERO,
        level: 0,
    };
    (
        Some(VOXEL_SECTION),
        Some(PartKey::Region(key)),
        Some(ORIGIN_HASH.into()),
        permanent,
    )
}

/// A chunk whose lookup reads only regions that `paletted-none` doesn't
/// list.
const UNLISTED_CHUNK: IVec3 = IVec3::new(-3, 0, 0);

/// Checks that the origin region of `paletted-none`, fetched from `source`,
/// failed for good: the chunks beside it are ready, the region is never read
/// again, and its chunk shows a hole. The failure is reported once, and the
/// file stays ready.
fn assert_failed_for_good(app: &mut App, source: &ScriptedSource, what: &str) {
    let errors = record_errors(app);
    until_ready::<KeepWorld>(app, &[UNLISTED_CHUNK]);
    run(app, 30);
    assert_eq!(
        object_failures(&errors),
        [origin_region_failure(true)],
        "{what} is reported once"
    );
    assert_eq!(state_of(app), WorldFileState::Ready);
    assert_eq!(source.reads(ORIGIN_REGION), 1, "{what} is never retried");
    assert_eq!(
        chunk_status_of::<KeepWorld>(app, ChunkKey::new(IVec3::ZERO, 0)),
        Some(ChunkStatus::Pending),
        "the chunks of {what} wait for data"
    );
}

#[test]
fn a_region_that_is_not_found_fails_for_good_and_leaves_a_hole() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    source.fail(ORIGIN_REGION, ReadFailure::NotFound);
    assert_failed_for_good(&mut app, &source, "a region not found");
}

#[test]
fn a_region_whose_bytes_do_not_match_their_hash_fails_for_good() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    source.corrupt(ORIGIN_REGION);
    assert_failed_for_good(&mut app, &source, "a corrupt region");
}

#[test]
fn a_region_whose_verified_bytes_do_not_decode_fails_for_good() {
    // The table lacks brass, which the region holds, so its part names a
    // material the table doesn't have.
    let files = builder::build(&WorldFileContent {
        materials: Some(vec![(STONE, "stone")]),
        voxels: Some(VoxelsContent {
            compression: Compression::None,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(keep_voxel),
        }),
        ..Default::default()
    });
    let table = table_of(&files);
    let region = parts_of(&files, &table).pop().unwrap();
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    let errors = record_errors(&mut app);
    until_ready::<KeepWorld>(&mut app, &[UNLISTED_CHUNK]);
    run(&mut app, 30);
    assert_eq!(source.reads(&region), 1);
    let failures = object_failures(&errors);
    assert_eq!(failures.len(), 1);
    assert!(failures[0].3, "a part that doesn't decode fails for good");
    assert_eq!(
        chunk_status_of::<KeepWorld>(&mut app, ChunkKey::new(IVec3::ZERO, 0)),
        Some(ChunkStatus::Pending)
    );
}

/// Returns the real time of each read of `path` made while `app` runs, until
/// `reads` reads of it were made in all.
fn read_times(
    app: &mut App,
    source: &ScriptedSource,
    path: &str,
    reads: usize,
) -> Vec<Duration> {
    let mut times = Vec::new();
    let before = source.reads(path);
    update_until(app, "the reads to be made", |app| {
        if source.reads(path) > before + times.len() {
            times.push(now(app));
        }
        before + times.len() == reads
    });
    times
}

#[test]
fn a_region_failing_in_passing_is_retried_with_backoff_and_the_world_recovers() {
    for failure in [
        ReadFailure::Io,
        ReadFailure::Http(503),
        ReadFailure::Http(403),
    ] {
        let (mut app, source) =
            app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
        step_time(&mut app);
        let errors = record_errors(&mut app);
        source.fail(ORIGIN_REGION, failure);
        let times = read_times(&mut app, &source, ORIGIN_REGION, 8);
        assert_eq!(
            object_failures(&errors),
            [origin_region_failure(false)],
            "{failure:?}: the third failure is reported, once"
        );
        let waits: Vec<f32> = times
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).as_secs_f32())
            .collect();
        // Each wait is at least the backoff. It can be longer by the frames
        // the failure takes to land, which grow when tests run side by side,
        // so the upper bound is loose. Without the 30 s cap, the last wait
        // would be 64 s.
        for (wait, backoff) in waits.iter().zip([1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]) {
            assert!(
                (backoff..=backoff + 10.0).contains(wait),
                "{failure:?}: waits of {waits:?}"
            );
        }
        assert_eq!(
            chunk_status_of::<KeepWorld>(&mut app, ChunkKey::new(IVec3::ZERO, 0)),
            Some(ChunkStatus::Pending)
        );

        source.stop_failing(ORIGIN_REGION);
        until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
        assert_eq!(
            get_voxel::<KeepWorld>(&mut app, IVec3::new(40, 40, 40)),
            keep_voxel_bound(IVec3::new(40, 40, 40))
        );
        assert_eq!(
            errors.lock().unwrap().len(),
            1,
            "{failure:?}: recovering sends no message"
        );
    }
}

#[test]
fn two_failures_in_a_row_are_quiet_and_the_third_is_reported() {
    for (failures, reports) in [(2, 0), (3, 1)] {
        let (mut app, source) =
            app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
        step_time(&mut app);
        let errors = record_errors(&mut app);
        source.fail_next(ORIGIN_REGION, ReadFailure::Io, failures);
        until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
        assert_eq!(source.reads(ORIGIN_REGION), failures + 1);
        assert_eq!(
            object_failures(&errors),
            vec![origin_region_failure(false); reports],
            "after {failures} failures"
        );
    }
}

#[test]
fn a_missing_manifest_fails_the_file_at_once_and_is_never_fetched_again() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    step_time(&mut app);
    let errors = record_errors(&mut app);
    source.fail("keep/manifest.json", ReadFailure::NotFound);
    let WorldFileState::Failed(WorldFileProblem::ObjectFailed(failure)) =
        until_settled(&mut app)
    else {
        panic!("the file isn't failed by its manifest");
    };
    assert_eq!(
        (
            failure.section,
            failure.key,
            failure.hash,
            failure.permanent
        ),
        (None, None, None, true)
    );
    run(&mut app, 120);
    assert_eq!(source.reads("keep/manifest.json"), 1);
    assert_eq!(source.all_reads().len(), 1);
    assert_eq!(object_failures(&errors), [(None, None, None, true)]);
    assert_waits_for_data::<KeepWorld>(&mut app);
}

#[test]
fn a_flaky_manifest_leaves_the_file_loading_until_it_comes_back() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    step_time(&mut app);
    let errors = record_errors(&mut app);
    source.fail("keep/manifest.json", ReadFailure::Io);
    read_times(&mut app, &source, "keep/manifest.json", 3);
    update_until(&mut app, "the third failure to be reported", |_| {
        !errors.lock().unwrap().is_empty()
    });
    assert_eq!(object_failures(&errors), [(None, None, None, false)]);
    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();
    assert_eq!(file.state(), WorldFileState::Loading);

    source.stop_failing("keep/manifest.json");
    update_until(&mut app, "the file to be ready", |_| {
        file.state() == WorldFileState::Ready
    });
}

/// Returns the files of `paletted-none`, with its voxels section marked
/// optional when `required` is false.
fn paletted_none_with_voxels(required: bool) -> WrittenFiles {
    let mut files = read_fixture("paletted-none");
    let manifest = String::from_utf8(files["manifest.json"].clone()).unwrap();
    let manifest = manifest.replace(
        "\"required\": true, \"keys\"",
        &format!("\"required\": {required}, \"keys\""),
    );
    files.insert("manifest.json".into(), manifest.into_bytes());
    files
}

#[test]
fn a_failed_index_of_an_optional_section_is_left_out_and_the_file_loads() {
    let (mut app, source) = app_serving::<KeepWorld, _>(paletted_none_with_voxels(false));
    let errors = record_errors(&mut app);
    source.fail(VOXEL_INDEX, ReadFailure::NotFound);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
    assert_eq!(
        object_failures(&errors),
        [(Some(VOXEL_SECTION), None, Some(INDEX_HASH.into()), true)]
    );
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Unset
    );
    assert_eq!(source.reads(ORIGIN_REGION), 0);
}

#[test]
fn a_failed_index_of_a_required_section_fails_the_file() {
    let (mut app, source) = app_serving::<KeepWorld, _>(paletted_none_with_voxels(true));
    let errors = record_errors(&mut app);
    source.fail(VOXEL_INDEX, ReadFailure::NotFound);
    let WorldFileState::Failed(WorldFileProblem::ObjectFailed(failure)) =
        until_settled(&mut app)
    else {
        panic!("the file isn't failed by its index");
    };
    assert_eq!(failure.section, Some(VOXEL_SECTION));
    assert_eq!(failure.hash.as_deref(), Some(INDEX_HASH));
    assert!(failure.permanent);
    assert_eq!(object_failures(&errors).len(), 1);
    run(&mut app, 60);
    assert_eq!(source.reads(VOXEL_INDEX), 1);
    assert_eq!(
        chunk_status_of::<KeepWorld>(&mut app, ChunkKey::new(UNLISTED_CHUNK, 0)),
        Some(ChunkStatus::Pending)
    );
}

/// Returns a camera placement far from every region of the fixtures.
fn far_away() -> Transform {
    Transform::from_xyz(5000.0, 10.0, 10.0)
        .looking_at(Vec3::new(5000.0, 0.0, 0.0), Vec3::Y)
}

/// Returns the camera placement of
/// [`spawn_camera`](super::super::spawn_camera).
fn at_the_origin() -> Transform {
    Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y)
}

/// Moves the camera of `app` far away, and runs it until the chunk at the
/// origin despawns.
fn leave(app: &mut App) {
    move_cameras::<KeepWorld>(app, far_away());
    update_until(app, "the chunk at the origin to despawn", |app| {
        chunk_status_of::<KeepWorld>(app, ChunkKey::new(IVec3::ZERO, 0)).is_none()
    });
    run(app, 10);
}

#[test]
fn a_region_is_fetched_again_after_the_camera_leaves_and_returns() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    leave(&mut app);
    assert_eq!(source.reads(ORIGIN_REGION), 1);

    move_cameras::<KeepWorld>(&mut app, at_the_origin());
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(source.reads(ORIGIN_REGION), 2);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 3)),
        keep_voxel_bound(IVec3::new(3, 3, 3))
    );
}

#[test]
fn a_region_stays_while_the_reach_reaches_it() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    // No chunk waits for the region now, and the reach still holds it. A new
    // generator of the same path shares the loaded file, so regenerating
    // reads the region again with no fetch.
    run(&mut app, 30);
    crate::test::regenerate_from_config::<KeepWorld>(&mut app);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    assert_eq!(source.reads(ORIGIN_REGION), 1);
}

/// The level-0 chunk key at the origin, which [`HoldingWorld`] keeps wanted.
fn held() -> ChunkKey {
    ChunkKey::new(IVec3::ZERO, 0)
}

/// Whether the generator of [`HoldingWorld`] last answered [`held`] with
/// voxels.
static HELD_ANSWERED: Mutex<bool> = Mutex::new(false);

/// [`KeepWorld`], whose generator keeps [`held`] wanted, as a generator
/// wrapping another can do for chunks it reads itself, wherever the cameras
/// are.
#[derive(Resource, Clone, Default)]
struct HoldingWorld;

impl VoxelWorldConfig for HoldingWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        Holding(keep_generator())
    }
}

/// A generator that adds [`held`] to the wanted data it hands on, and asks
/// for its chunk each frame.
struct Holding<G>(G);

impl<G: VoxelWorldGenerator<u8>> VoxelWorldGenerator<u8> for Holding<G> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        self.0.chunk(key)
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        self.0.fill_hint(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        let mut wanted = wanted.to_vec();
        if !wanted.contains(&held()) {
            wanted.push(held());
        }
        self.0.want(&wanted);
        *HELD_ANSWERED.lock().unwrap() =
            matches!(self.0.chunk(held()), ChunkAnswer::Voxels(_));
    }

    fn reach(&self, reach: &StreamingReach) {
        self.0.reach(reach);
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        self.0.take_invalidations()
    }

    fn attach(&mut self, world: &mut World) {
        self.0.attach(world);
    }
}

#[test]
fn a_region_stays_decoded_while_a_wanted_key_reads_it_outside_the_reach() {
    let (mut app, source) = app_serving::<HoldingWorld, _>(read_fixture("paletted-none"));
    until_ready::<HoldingWorld>(&mut app, &[IVec3::ZERO]);
    move_cameras::<HoldingWorld>(&mut app, far_away());
    update_until(&mut app, "the chunk at the origin to despawn", |app| {
        chunk_status_of::<HoldingWorld>(app, held()).is_none()
    });
    run(&mut app, 30);
    assert!(
        *HELD_ANSWERED.lock().unwrap(),
        "the wanted key waits for data outside the reach"
    );
    assert_eq!(source.reads(ORIGIN_REGION), 1);

    move_cameras::<HoldingWorld>(&mut app, at_the_origin());
    until_ready::<HoldingWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(source.reads(ORIGIN_REGION), 1);
}

#[test]
fn a_region_that_lands_when_nothing_keeps_it_is_dropped() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    source.hold(ORIGIN_REGION);
    update_until(&mut app, "the region to be requested", |_| {
        source.held_reads() == 1
    });
    leave(&mut app);
    source.release(ORIGIN_REGION);
    run(&mut app, 30);

    move_cameras::<KeepWorld>(&mut app, at_the_origin());
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(source.reads(ORIGIN_REGION), 2);
}

#[test]
fn a_queued_region_nothing_wants_any_more_is_never_fetched() {
    let files = slab();
    let (mut app, source) = app_serving::<CappedWorld, _>(files.clone());
    assert_eq!(hold_every_region(&mut app, &source, &files), 2);
    move_cameras::<CappedWorld>(&mut app, far_away());
    run(&mut app, 30);
    let table = table_of(&files);
    for part in parts_of(&files, &table) {
        source.release(part);
    }
    run(&mut app, 30);
    let reads = parts_of(&files, &table)
        .iter()
        .filter(|part| source.reads(part) > 0)
        .count();
    assert_eq!(reads, 2);
}
