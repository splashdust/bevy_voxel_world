//! Tests of markers: up front, delivered by reach, and searched
//!
//! Each test serves a world file with markers from the [`ScriptedSource`],
//! and observes the markers through `MarkersArrived`, `MarkersLeft`, the
//! searches of the handle, the content reports, and the reads the source
//! counted.

use bevy::asset::uuid::Uuid;
use bevy::diagnostic::FrameCount;

use super::super::move_cameras;
use super::*;
use crate::world_file::format::builder::{
    marker_json, MarkersContent, MarkersParts, WrittenFiles,
};
use crate::world_file::format::fixtures::{
    beacon_marker, chest_marker, spawn_marker, streamed_parts, trigger_marker,
};
use crate::world_file::format::markers::{
    MalformedMarker, MarkerFault, MarkerName, MarkerRecord,
};
use crate::world_file::{
    MarkerLocation, MarkersArrived, MarkersLeft, PartKey, RegionKey,
};

/// What a world file told the game in one frame, and the IDs of the markers
/// its handle held when the game read it.
#[derive(Clone, Debug, PartialEq)]
enum Heard {
    Arrived(Vec<Uuid>),
    Left(Vec<Uuid>),
    Ready,
}

/// One message as [`record_markers`] records it.
#[derive(Clone, Debug)]
struct Seen {
    frame: u32,
    heard: Heard,
    held: Vec<Uuid>,
}

/// Returns the IDs of `markers`, sorted.
fn ids(markers: impl IntoIterator<Item = Uuid>) -> Vec<Uuid> {
    let mut ids: Vec<_> = markers.into_iter().collect();
    ids.sort();
    ids
}

/// Records every `MarkersArrived`, `MarkersLeft` and `WorldFileReady` of the
/// world file `bvw-test://keep`, with the markers its handle held then.
fn record_markers(app: &mut App) -> Arc<Mutex<Vec<Seen>>> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut arrived: MessageReader<MarkersArrived>,
              mut left: MessageReader<MarkersLeft>,
              mut ready: MessageReader<WorldFileReady>,
              frame: Res<FrameCount>,
              files: WorldFiles<u8>| {
            let mut heard: Vec<Heard> = arrived
                .read()
                .map(|message| {
                    Heard::Arrived(ids(message.markers.iter().map(|m| m.id())))
                })
                .collect();
            heard.extend(
                left.read()
                    .map(|message| Heard::Left(ids(message.ids.clone()))),
            );
            heard.extend(ready.read().map(|_| Heard::Ready));
            let Some(file) = files.get("bvw-test://keep") else {
                return;
            };
            let held = ids(file.markers().iter().map(|marker| marker.id()));
            record
                .lock()
                .unwrap()
                .extend(heard.into_iter().map(|heard| Seen {
                    frame: frame.0,
                    heard,
                    held: held.clone(),
                }));
        },
    );
    seen
}

/// Returns the IDs of every marker the handle of `bvw-test://keep` holds.
fn held(app: &mut App) -> Vec<Uuid> {
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            let file = files.get("bvw-test://keep").unwrap();
            ids(file.markers().iter().map(|marker| marker.id()))
        })
        .unwrap()
}

/// Returns the path of the one part that the first section of `kind` in
/// `files` names, as the source counts it.
fn unkeyed_part(files: &WrittenFiles) -> String {
    let manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let entry = manifest["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["kind"] == "bvw:markers")
        .unwrap();
    format!(
        "keep/objects/{}.bin",
        entry["part"]["hash"].as_str().unwrap()
    )
}

#[test]
fn unkeyed_markers_arrive_before_ready_and_ready_waits_for_them() {
    let files = read_fixture("markers-unkeyed");
    let part = unkeyed_part(&files);
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    let seen = record_markers(&mut app);
    source.hold(&part);
    update_until(&mut app, "the unkeyed markers to be requested", |_| {
        source.held_reads() == 1
    });
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(state_of(&mut app), WorldFileState::Loading);
    assert!(seen.lock().unwrap().is_empty());

    source.release(&part);
    update_until(&mut app, "the world file to be ready", |_| {
        seen.lock()
            .unwrap()
            .iter()
            .any(|seen| seen.heard == Heard::Ready)
    });
    let all = ids([
        spawn_marker().id(),
        chest_marker().id(),
        trigger_marker().id(),
    ]);
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert_eq!(seen[0].heard, Heard::Arrived(all.clone()));
    assert_eq!(seen[1].heard, Heard::Ready);
    assert!(seen[0].frame <= seen[1].frame);
    for seen in &seen {
        assert_eq!(seen.held, all, "the markers held at {:?}", seen.heard);
    }
}

/// Returns every ID that arrived in `seen`, in the order they arrived. An ID
/// that arrived twice is listed twice.
fn arrivals(seen: &Mutex<Vec<Seen>>) -> Vec<Uuid> {
    seen.lock()
        .unwrap()
        .iter()
        .flat_map(|seen| match &seen.heard {
            Heard::Arrived(ids) => ids.clone(),
            _ => Vec::new(),
        })
        .collect()
}

/// Returns every ID that left in `seen`.
fn leavings(seen: &Mutex<Vec<Seen>>) -> Vec<Uuid> {
    seen.lock()
        .unwrap()
        .iter()
        .flat_map(|seen| match &seen.heard {
            Heard::Left(ids) => ids.clone(),
            _ => Vec::new(),
        })
        .collect()
}

/// Returns the camera placement of
/// [`spawn_camera`](super::super::spawn_camera).
fn at_the_origin() -> Transform {
    Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y)
}

/// Returns a camera placement far from every region of the files of these
/// tests.
fn far_away() -> Transform {
    Transform::from_xyz(5000.0, 10.0, 10.0)
        .looking_at(Vec3::new(5000.0, 0.0, 0.0), Vec3::Y)
}

/// Returns the path of the part of `files` holding the markers of `marker`
/// alone, or with others, as the source counts it: the part whose JSON names
/// its ID.
fn part_holding(files: &WrittenFiles, marker: &MarkerRecord) -> String {
    let id = marker.id().hyphenated().to_string();
    let parts: Vec<_> = files
        .iter()
        .filter(|(path, bytes)| {
            path.ends_with(".bin") && String::from_utf8_lossy(bytes).contains(&id)
        })
        .map(|(path, _)| format!("keep/{path}"))
        .collect();
    assert_eq!(parts.len(), 1, "the parts holding {id}");
    parts[0].clone()
}

#[test]
fn region_parts_arrive_as_the_reach_covers_their_regions_and_leave_as_it_leaves() {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("markers-streamed"));
    let seen = record_markers(&mut app);
    // The camera is in the region at the origin, and one chunk from the
    // region at x = -1. The region at x = 1 and the beacon are farther than
    // the three chunks the world streams.
    let near = ids([
        chest_marker().id(),
        trigger_marker().id(),
        spawn_marker().id(),
    ]);
    update_until(&mut app, "the near markers to arrive", |app| {
        held(app) == near
    });
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(ids(arrivals(&seen)), near);
    assert!(leavings(&seen).is_empty());

    move_cameras::<KeepWorld>(&mut app, far_away());
    update_until(&mut app, "the markers to leave", |app| held(app).is_empty());
    assert_eq!(ids(leavings(&seen)), near);
    for seen in seen.lock().unwrap().iter() {
        if let Heard::Left(left) = &seen.heard {
            assert!(left.iter().all(|id| !seen.held.contains(id)));
        }
    }

    // Over the level-1 region of the beacon.
    move_cameras::<KeepWorld>(
        &mut app,
        Transform::from_xyz(100.0, 100.0, 300.0)
            .looking_at(Vec3::new(100.0, 0.0, 300.0), Vec3::Y),
    );
    update_until(&mut app, "the beacon to arrive", |app| {
        held(app) == [beacon_marker().id()]
    });
}

/// [`KeepWorld`], with the despawning of the crate by default, which retires
/// the chunks out of view.
#[derive(Resource, Clone, Default)]
struct TurningWorld;

impl VoxelWorldConfig for TurningWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAwayOrOutOfView
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator()
    }
}

#[test]
fn markers_stay_when_the_camera_turns_round() {
    let (mut app, _) = app_serving::<TurningWorld, _>(read_fixture("markers-streamed"));
    let seen = record_markers(&mut app);
    let near = ids([
        chest_marker().id(),
        trigger_marker().id(),
        spawn_marker().id(),
    ]);
    update_until(&mut app, "the near markers to arrive", |app| {
        held(app) == near
    });

    // Looking away from the region at x = -1, which holds the spawn point.
    move_cameras::<TurningWorld>(
        &mut app,
        Transform::from_xyz(10.0, 10.0, 10.0)
            .looking_at(Vec3::new(200.0, 10.0, 10.0), Vec3::Y),
    );
    for _ in 0..60 {
        app.update();
    }
    assert!(leavings(&seen).is_empty());
    assert_eq!(held(&mut app), near);
    assert_eq!(arrivals(&seen).len(), 3, "each marker arrived once");
}

/// Creates a marker of class `class` at `location`, with an ID made from `n`.
fn marker_at(n: u128, class: &str, location: MarkerLocation) -> MarkerRecord {
    record_at(Uuid::from_u128(n), class, location)
}

/// Builds a world file of region edge `region_edge`, with voxels if `voxels`
/// gives them, and a region-keyed markers section of `parts`.
fn markers_file(
    region_edge: u32,
    voxels: Option<VoxelsContent>,
    parts: Vec<(RegionKey, Vec<MarkerRecord>)>,
) -> WrittenFiles {
    let parts = parts
        .into_iter()
        .map(|(key, records)| (key, records.iter().map(marker_json).collect()))
        .collect();
    markers_file_json(region_edge, voxels, parts)
}

/// Builds the world file of [`markers_file`], with each marker given as its
/// JSON.
fn markers_file_json(
    region_edge: u32,
    voxels: Option<VoxelsContent>,
    parts: Vec<(RegionKey, Vec<String>)>,
) -> WrittenFiles {
    builder::build(&WorldFileContent {
        region_edge,
        materials: voxels
            .is_some()
            .then(|| vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels,
        markers: vec![MarkersContent {
            grid: None,
            parts: MarkersParts::Region(parts),
        }],
        ..Default::default()
    })
}

/// Returns the level-0 region at `x` along the x axis.
fn region(x: i32) -> RegionKey {
    RegionKey {
        position: IVec3::new(x, 0, 0),
        level: 0,
    }
}

/// Returns a one-chunk region at `x` along the x axis, holding one marker at
/// a voxel of the region, with an ID made from `x`.
fn one_marker_region(x: i32) -> (RegionKey, Vec<MarkerRecord>) {
    let marker = marker_at(
        (1000 + x) as u128,
        "post",
        MarkerLocation::Voxel(IVec3::new(x * 32 + 5, 5, 5)),
    );
    (region(x), vec![marker])
}

/// [`KeepWorld`] with one fetch in flight at most.
#[derive(Resource, Clone, Default)]
struct OneFetchWorld;

impl VoxelWorldConfig for OneFetchWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator().max_fetches(1)
    }
}

#[test]
fn parts_are_fetched_nearest_a_camera_first() {
    // The index lists them by x, so the order of the index isn't the order
    // of the fetches.
    let files = markers_file(32, None, (-3..=3).rev().map(one_marker_region).collect());
    let parts: Vec<String> = [0, -1, 1, -2, 2, -3, 3]
        .into_iter()
        .map(|x| part_holding(&files, &one_marker_region(x).1[0]))
        .collect();
    let (mut app, source) = app_serving::<OneFetchWorld, _>(files);
    // The camera spawns with its global transform at the origin, on the
    // border of the regions at x = -1 and x = 0, so place it.
    app.update();
    move_cameras::<OneFetchWorld>(&mut app, at_the_origin());
    update_until(&mut app, "every part to arrive", |app| held(app).len() == 7);
    let order: Vec<String> = source
        .read_order()
        .into_iter()
        .map(|path| path.to_str().unwrap().to_owned())
        .filter(|path| parts.contains(path))
        .collect();
    // The camera is at x = 10, so the region at x = -1 is 10 voxels away and
    // the region at x = 1 is 22 voxels away.
    assert_eq!(order, parts);
}

/// [`KeepWorld`] with two fetches in flight at most.
#[derive(Resource, Clone, Default)]
struct TwoFetchWorld;

impl VoxelWorldConfig for TwoFetchWorld {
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

#[test]
fn markers_keep_arriving_while_wanted_chunks_fill_the_other_fetches() {
    // A slab of one-chunk regions of voxels, and markers in seven of them.
    let regions: Vec<IVec3> = (-3..=3)
        .flat_map(|z| (-3..=3).map(move |x| IVec3::new(x, 0, z)))
        .collect();
    let voxels = VoxelsContent {
        compression: Compression::None,
        regions,
        voxel: Box::new(|position| {
            let region = position.div_euclid(IVec3::splat(32));
            if position.rem_euclid(IVec3::splat(32))
                == IVec3::new(region.x + 4, 0, region.z + 4)
            {
                PaletteEntry::Material(STONE)
            } else {
                PaletteEntry::Air
            }
        }),
    };
    let markers: Vec<_> = (-3..=3).map(one_marker_region).collect();
    let files = markers_file(32, Some(voxels), markers.clone());
    let marker_parts: Vec<String> = markers
        .iter()
        .map(|(_, records)| part_holding(&files, &records[0]))
        .collect();
    let table = super::fetching::table_of(&files);
    let voxel_parts: Vec<String> = super::fetching::parts_of(&files, &table)
        .into_iter()
        .filter(|part| !marker_parts.contains(part))
        .collect();
    let (mut app, source) = app_serving::<TwoFetchWorld, _>(files);
    // A camera flying on keeps voxel regions waiting, and holding every
    // voxel region stands in for that: both fetches go to voxel regions,
    // and stay there.
    for part in &voxel_parts {
        source.hold(part);
    }
    let reads = |source: &ScriptedSource| -> Vec<String> {
        voxel_parts
            .iter()
            .filter(|part| source.reads(part) > 0)
            .cloned()
            .collect()
    };
    update_until(&mut app, "both fetches to be held", |_| {
        source.held_reads() == 2
    });
    for _ in 0..10 {
        app.update();
    }
    assert!(held(&mut app).is_empty());

    // The slot one voxel region frees is kept for the markers, and stays
    // theirs until every marker arrived.
    let read = reads(&source);
    assert_eq!(read.len(), 2);
    source.release(&read[0]);
    update_until(&mut app, "every marker to arrive", |app| {
        held(app).len() == 7
    });
    // The frame the last marker lands, its slot goes to a voxel region.
    assert!(reads(&source).len() <= 3);
    for part in &voxel_parts {
        source.release(part);
    }
}

#[test]
fn a_part_that_lands_after_its_region_left_the_reach_is_dropped() {
    let files = read_fixture("markers-streamed");
    let origin = part_holding(&files, &chest_marker());
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    let seen = record_markers(&mut app);
    source.hold(&origin);
    update_until(&mut app, "the part to be requested", |_| {
        source.held_reads() == 1
    });
    move_cameras::<KeepWorld>(&mut app, far_away());
    update_until(&mut app, "the spawn point to leave", |app| {
        held(app).is_empty()
    });
    source.release(&origin);
    for _ in 0..30 {
        app.update();
    }
    assert!(!arrivals(&seen).contains(&chest_marker().id()));
    assert!(held(&mut app).is_empty());

    move_cameras::<KeepWorld>(&mut app, at_the_origin());
    update_until(&mut app, "the chest to arrive", |app| {
        held(app).contains(&chest_marker().id())
    });
    assert_eq!(source.reads(&origin), 2);
}

/// A world streaming six chunks around the camera, at level 0 within one
/// chunk of the camera and level 1 beyond.
#[derive(Resource, Clone, Default)]
struct CoarseWorld;

impl VoxelWorldConfig for CoarseWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        6
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn chunk_lod(&self, chunk: IVec3, _: Option<LodLevel>, camera: Vec3) -> LodLevel {
        let camera = (camera / 32.0).floor().as_ivec3();
        if chunk.distance_squared(camera) <= 1 {
            0
        } else {
            1
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator()
    }
}

#[test]
fn a_part_arrives_once_the_reach_reaches_its_region_at_its_level_or_finer() {
    // At x = 4, a level-0 part and a level-1 part over the same voxels.
    let fine = marker_at(1, "fine", MarkerLocation::Voxel(IVec3::new(130, 5, 5)));
    let coarse = marker_at(2, "coarse", MarkerLocation::Voxel(IVec3::new(131, 5, 5)));
    let level_1 = RegionKey {
        position: IVec3::new(4, 0, 0),
        level: 1,
    };
    let files = markers_file(
        32,
        None,
        vec![
            (region(4), vec![fine.clone()]),
            (level_1, vec![coarse.clone()]),
        ],
    );
    let (mut app, _) = app_serving::<CoarseWorld, _>(files);
    // Four chunks from the camera, the reach wants level 1.
    update_until(&mut app, "the coarse part to arrive", |app| {
        held(app) == [coarse.id()]
    });
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(held(&mut app), [coarse.id()]);

    move_cameras::<CoarseWorld>(
        &mut app,
        Transform::from_xyz(110.0, 10.0, 10.0)
            .looking_at(Vec3::new(130.0, 0.0, 0.0), Vec3::Y),
    );
    update_until(&mut app, "the fine part to arrive", |app| {
        held(app) == ids([fine.id(), coarse.id()])
    });
}

#[test]
fn copies_of_a_marker_arrive_once_and_leave_with_the_last_part_holding_one() {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("markers-streamed"));
    let seen = record_markers(&mut app);
    let errors = record_errors(&mut app);
    // On the border of the regions at x = 0 and x = 1, which both hold the
    // trigger.
    let border = |x: f32| {
        Transform::from_xyz(x, 10.0, 10.0).looking_at(Vec3::new(x, 0.0, 0.0), Vec3::Y)
    };
    // The camera spawns in the first frame, before the world file is ready.
    app.update();
    move_cameras::<KeepWorld>(&mut app, border(130.0));
    update_until(&mut app, "the trigger and chest to arrive", |app| {
        held(app) == ids([chest_marker().id(), trigger_marker().id()])
    });
    for _ in 0..30 {
        app.update();
    }
    let trigger = trigger_marker().id();
    let arrived = arrivals(&seen);
    assert_eq!(arrived.iter().filter(|&&id| id == trigger).count(), 1);

    // Past x = 1, the region at the origin leaves and its copy with it, and
    // the trigger stays in the region at x = 1.
    move_cameras::<KeepWorld>(&mut app, border(300.0));
    update_until(&mut app, "the chest to leave", |app| held(app) == [trigger]);
    assert_eq!(leavings(&seen), [chest_marker().id()]);
    move_cameras::<KeepWorld>(&mut app, far_away());
    update_until(&mut app, "the trigger to leave", |app| held(app).is_empty());
    assert!(errors.lock().unwrap().is_empty());
}

/// Returns the content problems among `errors`, each with its section.
fn reports(errors: &Mutex<Vec<WorldFileError>>) -> Vec<(u64, ContentProblem)> {
    errors
        .lock()
        .unwrap()
        .iter()
        .filter_map(|error| match &error.error {
            WorldFileProblem::Reported(report) => {
                Some((report.section, report.problem.clone()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn copies_that_differ_are_reported_once_and_the_first_to_arrive_is_kept() {
    let first = marker_at(7, "gate", MarkerLocation::Voxel(IVec3::new(5, 5, 5)));
    let mut second = first.clone();
    second.set_class("door");
    let files = markers_file(
        32,
        None,
        vec![(region(0), vec![first]), (region(1), vec![second])],
    );
    let (mut app, _) = app_serving::<OneFetchWorld, _>(files);
    let errors = record_errors(&mut app);
    // The region at the origin is nearer, so its copy arrives first.
    update_until(&mut app, "the report", |_| !reports(&errors).is_empty());
    let gate = |app: &mut App| {
        app.world_mut()
            .run_system_once(|files: WorldFiles<u8>| {
                let file = files.get("bvw-test://keep").unwrap();
                file.marker(Uuid::from_u128(7))
                    .map(|marker| marker.class().to_owned())
            })
            .unwrap()
    };
    assert_eq!(gate(&mut app).as_deref(), Some("gate"));

    // Leaving and coming back delivers both parts again, with no new report.
    move_cameras::<OneFetchWorld>(&mut app, far_away());
    update_until(&mut app, "the gate to leave", |app| held(app).is_empty());
    move_cameras::<OneFetchWorld>(&mut app, at_the_origin());
    update_until(&mut app, "the gate to arrive", |app| !held(app).is_empty());
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        reports(&errors),
        [(
            1,
            ContentProblem::MismatchedMarkerCopies {
                id: Uuid::from_u128(7)
            }
        )]
    );
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
}

#[test]
fn a_malformed_marker_is_skipped_and_reported_once_and_the_others_arrive() {
    let good = marker_at(1, "post", MarkerLocation::Voxel(IVec3::new(5, 5, 5)));
    let two_locations = format!(
        r#"{{"id":"{}","class":"post","voxel":[1,2,3],"point":[1,2,3]}}"#,
        Uuid::from_u128(2).hyphenated()
    );
    let files = markers_file_json(
        32,
        None,
        vec![(region(0), vec![marker_json(&good), two_locations])],
    );
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    let errors = record_errors(&mut app);
    update_until(&mut app, "the good marker to arrive", |app| {
        held(app) == [good.id()]
    });
    move_cameras::<KeepWorld>(&mut app, far_away());
    update_until(&mut app, "the good marker to leave", |app| {
        held(app).is_empty()
    });
    move_cameras::<KeepWorld>(&mut app, at_the_origin());
    update_until(&mut app, "the good marker to arrive again", |app| {
        held(app) == [good.id()]
    });
    let reports = reports(&errors);
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert_eq!(
        reports[0],
        (
            1,
            ContentProblem::MalformedMarker {
                key: PartKey::Region(region(0)),
                marker: MalformedMarker {
                    marker: MarkerName::Id(Uuid::from_u128(2)),
                    fault: MarkerFault::SeveralLocations(vec!["voxel", "point"]),
                },
            }
        )
    );
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
}

#[test]
fn a_marker_with_a_point_too_large_for_an_f32_is_skipped_and_reported() {
    let good = marker_at(1, "post", MarkerLocation::Voxel(IVec3::new(5, 5, 5)));
    // Finite as the f64 the format reads it as, and infinite as an f32.
    let far = format!(
        r#"{{"id":"{}","class":"beacon","point":[1e300,2,3]}}"#,
        Uuid::from_u128(2).hyphenated()
    );
    let files =
        markers_file_json(32, None, vec![(region(0), vec![marker_json(&good), far])]);
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    let errors = record_errors(&mut app);
    update_until(&mut app, "the good marker to arrive", |app| {
        held(app) == [good.id()]
    });
    assert_eq!(
        reports(&errors),
        [(
            1,
            ContentProblem::MarkerTooLarge {
                key: PartKey::Region(region(0)),
                id: Uuid::from_u128(2),
                field: "point",
            }
        )]
    );
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
}

#[test]
fn copies_that_differ_only_in_a_field_a_reader_does_not_read_are_reported() {
    let first = marker_at(7, "gate", MarkerLocation::Voxel(IVec3::new(5, 5, 5)));
    let second = format!(
        r#"{{"id":"{}","class":"gate","voxel":[5,5,5],"colour":"red"}}"#,
        Uuid::from_u128(7).hyphenated()
    );
    let files = markers_file_json(
        32,
        None,
        vec![
            (region(0), vec![marker_json(&first)]),
            (region(1), vec![second]),
        ],
    );
    let (mut app, _) = app_serving::<OneFetchWorld, _>(files);
    let errors = record_errors(&mut app);
    update_until(&mut app, "the report", |_| !reports(&errors).is_empty());
    assert_eq!(
        reports(&errors),
        [(
            1,
            ContentProblem::MismatchedMarkerCopies {
                id: Uuid::from_u128(7)
            }
        )]
    );
}

#[test]
fn the_searches_of_the_handle_find_markers_by_id_class_and_range() {
    let unknown = marker_at(9, "beacon", MarkerLocation::Unknown);
    let files = builder::build(&WorldFileContent {
        markers: vec![MarkersContent {
            grid: None,
            parts: MarkersParts::Unkeyed(
                [
                    spawn_marker(),
                    chest_marker(),
                    trigger_marker(),
                    unknown.clone(),
                ]
                .iter()
                .map(marker_json)
                .collect(),
            ),
        }],
        ..Default::default()
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    until_settled(&mut app);
    let found = app
        .world_mut()
        .run_system_once(move |files: WorldFiles<u8>| {
            let file = files.get("bvw-test://keep").unwrap();
            let in_range = |min: IVec3, max: IVec3| {
                ids(file
                    .markers_in(VoxelRange::new(min, max))
                    .iter()
                    .map(|m| m.id()))
            };
            let chest = file.marker(chest_marker().id()).unwrap();
            (
                ids(file.markers().iter().map(|m| m.id())),
                ids(file.markers_of_class("chest").iter().map(|m| m.id())),
                chest.class().to_owned(),
                chest.location(),
                chest.field::<Vec<String>>("mygame:loot").unwrap().unwrap(),
                chest.fields().len(),
                in_range(IVec3::new(0, 60, 0), IVec3::new(16, 70, 8)),
                in_range(IVec3::new(10, 64, -4), IVec3::new(11, 65, -3)),
                in_range(IVec3::new(135, 71, 7), IVec3::new(200, 80, 9)),
                in_range(IVec3::new(136, 60, 0), IVec3::new(200, 80, 9)),
                in_range(VoxelRange::EVERYTHING.min, VoxelRange::EVERYTHING.max).len(),
                file.marker(Uuid::from_u128(5)).is_none(),
            )
        })
        .unwrap();
    assert_eq!(
        found,
        (
            ids([
                spawn_marker().id(),
                chest_marker().id(),
                trigger_marker().id(),
                unknown.id()
            ]),
            vec![chest_marker().id()],
            "chest".to_owned(),
            MarkerLocation::Voxel(IVec3::new(12, 63, 4)),
            vec!["rope".to_owned(), "lamp oil".to_owned()],
            1,
            vec![chest_marker().id()],
            vec![spawn_marker().id()],
            vec![trigger_marker().id()],
            vec![],
            // The marker of unknown location is in no range.
            3,
            true,
        )
    );
}

#[test]
fn markers_on_another_grid_are_never_fetched_or_held() {
    let other = marker_at(3, "seat", MarkerLocation::Voxel(IVec3::new(1, 1, 1)));
    let files = builder::build(&WorldFileContent {
        markers: vec![
            MarkersContent {
                grid: Some("2c1e9f3a-6b0d-4e7a-9f45-0d6c3b8a1e27"),
                parts: MarkersParts::Unkeyed(vec![marker_json(&other)]),
            },
            MarkersContent {
                grid: None,
                parts: MarkersParts::Unkeyed(vec![marker_json(&chest_marker())]),
            },
        ],
        ..Default::default()
    });
    let other_part = part_holding(&files, &other);
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    assert_eq!(held(&mut app), [chest_marker().id()]);
    assert_eq!(source.reads(&other_part), 0);
}

/// Builds a world file with the unkeyed markers of `markers-unkeyed` and the
/// region-keyed markers of `markers-streamed`.
fn unkeyed_and_streamed() -> WrittenFiles {
    let parts = streamed_parts()
        .into_iter()
        .map(|(key, records)| (key, records.iter().map(marker_json).collect()))
        .collect();
    builder::build(&WorldFileContent {
        markers: vec![
            MarkersContent {
                grid: None,
                parts: MarkersParts::Unkeyed(vec![marker_json(&marker_at(
                    4,
                    "quest",
                    MarkerLocation::Voxel(IVec3::new(5, 5, 5)),
                ))]),
            },
            MarkersContent {
                grid: None,
                parts: MarkersParts::Region(parts),
            },
        ],
        ..Default::default()
    })
}

/// Worlds over `bvw-test://keep` that use no markers.
#[derive(Resource, Clone, Default)]
struct Quiet;

#[derive(Resource, Clone, Default)]
struct AlsoQuiet;

/// A world over `bvw-test://keep` that uses markers.
#[derive(Resource, Clone, Default)]
struct Loud;

macro_rules! world_with {
    ($config:ty, $generator:expr) => {
        impl VoxelWorldConfig for $config {
            type MaterialIndex = u8;
            type ChunkUserBundle = ();

            fn spawning_distance(&self) -> u32 {
                3
            }

            fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
                ChunkDespawnStrategy::FarAway
            }

            fn generator(&self) -> impl VoxelWorldGenerator<u8> {
                $generator
            }
        }
    };
}

world_with!(Quiet, keep_generator().without_markers());
world_with!(AlsoQuiet, keep_generator().without_markers());
world_with!(Loud, keep_generator());

/// Returns an app of the worlds `A` and `B`, each with a camera near the
/// origin, reading the world file `files` as `bvw-test://keep`.
fn two_worlds<A: VoxelWorldConfig, B: VoxelWorldConfig>(
    files: WrittenFiles,
) -> (App, ScriptedSource) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<A>::minimal(),
        VoxelWorldPlugin::<B>::minimal(),
    ))
    .add_systems(Startup, (spawn_camera::<A>, spawn_camera::<B>));
    (app, source)
}

#[test]
fn a_world_without_markers_fetches_none_and_hears_of_none() {
    let (mut app, source) = app_serving::<Quiet, _>(unkeyed_and_streamed());
    let seen = record_markers(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        source.all_reads().keys().collect::<Vec<_>>(),
        ["keep/manifest.json"]
    );
    assert!(seen
        .lock()
        .unwrap()
        .iter()
        .all(|seen| seen.heard == Heard::Ready));
    assert!(held(&mut app).is_empty());

    let (mut app, source) = two_worlds::<Quiet, AlsoQuiet>(unkeyed_and_streamed());
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(source.all_reads().len(), 1);
}

#[test]
fn markers_are_delivered_when_any_world_on_the_file_wants_them() {
    let (mut app, _) = two_worlds::<Quiet, Loud>(unkeyed_and_streamed());
    let near = ids([
        Uuid::from_u128(4),
        chest_marker().id(),
        trigger_marker().id(),
        spawn_marker().id(),
    ]);
    update_until(&mut app, "the markers to arrive", |app| held(app) == near);
}
