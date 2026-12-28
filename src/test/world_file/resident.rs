//! Tests of resident world files
//!
//! Each test serves a world file to a `minimal()` world whose generator asks
//! for the file with `.resident()`, mostly with no camera, as a headless
//! server runs. It observes `WorldFileReady` and the level-0 reader in the
//! frame the file is ready, the markers and parts the game hears, and the
//! reads the source counted and their order.
//!
//! The level-0 reader runs the generator where no chunk is published, as
//! lift, stamp and the fragment check do, so it is the read that would meet
//! a chunk that waits for data. `get_voxel` reads no further than the fill
//! hints.

use bevy::asset::uuid::Uuid;
use bevy::diagnostic::FrameCount;

use super::super::move_cameras;
use super::*;
use crate::world_file::format::builder::{
    marker_json, MarkersContent, MarkersParts, OwnedContent, OwnedParts, WrittenFiles,
};
use crate::world_file::format::fixtures::streamed_parts;
use crate::world_file::{
    MarkersArrived, MarkersLeft, PartArrived, PartKey, PartLeft, RegionKey,
    WorldFileReloaded,
};

/// The edge of the regions of [`scattered`], one chunk.
const EDGE: i32 = 32;

/// The regions of [`scattered`], far apart, so that no camera near one of
/// them reaches another.
const SCATTERED: [IVec3; 4] = [
    IVec3::new(0, 0, 0),
    IVec3::new(20, 0, 0),
    IVec3::new(-20, 1, 5),
    IVec3::new(3, -2, -40),
];

/// Returns the stone voxel of the region at `region` in [`scattered`], at a
/// place of its own, so that no two parts are one object.
fn mark_of(region: IVec3) -> IVec3 {
    region * EDGE + IVec3::new(region.x.rem_euclid(30), 1, region.z.rem_euclid(30))
}

/// Returns the voxel of [`scattered`] at `position`.
fn scattered_voxel(position: IVec3) -> PaletteEntry {
    let region = position.div_euclid(IVec3::splat(EDGE));
    if position == mark_of(region) {
        PaletteEntry::Material(STONE)
    } else {
        PaletteEntry::Air
    }
}

/// Builds a world file of the one-chunk regions of [`SCATTERED`], each air
/// but for one stone voxel.
fn scattered() -> WrittenFiles {
    builder::build(&WorldFileContent {
        region_edge: EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: SCATTERED.to_vec(),
            voxel: Box::new(scattered_voxel),
        }),
        ..Default::default()
    })
}

/// Returns the voxel of [`scattered`] at `position`, bound as [`KeepWorld`]
/// binds.
fn scattered_bound(position: IVec3) -> WorldVoxel {
    match scattered_voxel(position) {
        PaletteEntry::Material(STONE) => WorldVoxel::Solid(STONE_INDEX),
        _ => WorldVoxel::Air,
    }
}

/// Positions in every region of [`scattered`]: its stone voxel, and air
/// beside it.
fn sampled() -> Vec<IVec3> {
    SCATTERED
        .iter()
        .flat_map(|&region| [mark_of(region), mark_of(region) + IVec3::Y])
        .collect()
}

/// A headless world over `bvw-test://keep`, binding as [`KeepWorld`] does,
/// that holds the whole file resident.
#[derive(Resource, Clone, Default)]
struct Server;

impl VoxelWorldConfig for Server {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator().resident()
    }
}

/// Returns an app of world `C`, with no camera, reading the world file
/// `files` as `bvw-test://keep`, and the source serving it.
fn headless<C: VoxelWorldConfig>(files: WrittenFiles) -> (App, ScriptedSource) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<C>::minimal(),
    ));
    (app, source)
}

/// What the level-0 reader read at each of `positions` in the frame
/// `WorldFileReady` arrived, with `None` where it met voxels not loaded.
type ReadAtReady = Arc<Mutex<Option<Vec<(IVec3, Option<WorldVoxel>)>>>>;

/// Reads `positions` through the level-0 reader of world `C` in the frame
/// `WorldFileReady` arrives.
fn read_at_ready<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    positions: Vec<IVec3>,
) -> ReadAtReady {
    let read = ReadAtReady::default();
    let record = read.clone();
    app.add_systems(
        Update,
        move |mut ready: MessageReader<WorldFileReady>, voxel_world: VoxelWorld<C>| {
            if ready.read().count() == 0 {
                return;
            }
            let mut reader = voxel_world.level_0_reader();
            let reads = positions
                .iter()
                .map(|&p| (p, reader.read(p).ok()))
                .collect();
            *record.lock().unwrap() = Some(reads);
        },
    );
    read
}

/// Returns the region parts of [`scattered`] at `regions`, as the source
/// counts them.
fn region_parts(files: &WrittenFiles, regions: &[IVec3]) -> Vec<String> {
    use crate::world_file::format::manifest::{Manifest, SectionContent};
    use crate::world_file::format::part_index::RegionIndex;
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let voxels = manifest
        .sections()
        .iter()
        .find(|entry| entry.kind() == "bvw:voxels")
        .unwrap();
    let SectionContent::Keyed { index, .. } = voxels.content() else {
        panic!("the voxels are keyed");
    };
    let index = RegionIndex::parse(&files[&index.index_path()]).unwrap();
    regions
        .iter()
        .map(|&position| {
            let key = RegionKey { position, level: 0 };
            format!("keep/{}", index.get(&key).unwrap().part_path())
        })
        .collect()
}

#[test]
fn ready_waits_for_every_region_and_then_nothing_reads_not_yet() {
    let files = scattered();
    let (mut app, source) = headless::<Server>(files.clone());
    let held = region_parts(&files, &[SCATTERED[3]])[0].clone();
    source.hold(&held);
    let read = read_at_ready::<Server>(&mut app, sampled());
    update_until(&mut app, "the held region to be asked for", |_| {
        source.reads(&held) == 1
    });
    for _ in 0..20 {
        app.update();
    }
    assert!(
        read.lock().unwrap().is_none(),
        "ready came before every region"
    );

    source.release(&held);
    update_until(&mut app, "the file to be ready", |_| {
        read.lock().unwrap().is_some()
    });
    let expected: Vec<_> = sampled()
        .into_iter()
        .map(|p| (p, Some(scattered_bound(p))))
        .collect();
    assert_eq!(read.lock().unwrap().clone().unwrap(), expected);
    for part in region_parts(&files, &SCATTERED) {
        assert_eq!(source.reads(&part), 1, "the reads of {part}");
    }
}

/// [`Server`], streaming chunks around a camera, with one fetch in flight
/// at most, so its reads start in the order it asks for them.
#[derive(Resource, Clone, Default)]
struct Client;

impl VoxelWorldConfig for Client {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator().resident().max_fetches(1)
    }
}

/// Returns a camera placement looking down at the level-0 chunk at `chunk`.
fn over_chunk(chunk: IVec3) -> Transform {
    let centre = (chunk * EDGE + IVec3::splat(16)).as_vec3();
    Transform::from_translation(centre + Vec3::new(0.0, 10.0, 10.0))
        .looking_at(centre, Vec3::Y)
}

/// Returns an app of world `C`, with its camera at `camera`, reading the
/// world file `files` as `bvw-test://keep`, and the source serving it.
fn with_camera<C: VoxelWorldConfig>(
    files: WrittenFiles,
    camera: Transform,
) -> (App, ScriptedSource) {
    let (mut app, source) = headless::<C>(files);
    app.add_systems(Startup, move |mut commands: Commands| {
        commands.spawn((
            Camera3d::default(),
            camera,
            GlobalTransform::from(camera),
            VoxelWorldCamera::<C>::default(),
        ));
    });
    (app, source)
}

#[test]
fn the_regions_the_world_wants_come_first_and_resident_ones_are_never_dropped() {
    let files = scattered();
    let parts = region_parts(&files, &SCATTERED);
    // The camera is over the region listed last.
    let (mut app, source) = with_camera::<Client>(files, over_chunk(SCATTERED[3]));
    update_until(&mut app, "every region to be read", |_| {
        parts.iter().all(|part| source.reads(part) == 1)
    });
    let order: Vec<String> = source
        .read_order()
        .into_iter()
        .map(|path| path.to_string_lossy().into_owned())
        .filter(|path| parts.contains(path))
        .collect();
    assert_eq!(order[0], parts[3], "the region read first, of {order:?}");

    move_cameras::<Client>(&mut app, Transform::from_xyz(5000.0, 10.0, 10.0));
    for _ in 0..30 {
        app.update();
    }
    move_cameras::<Client>(&mut app, over_chunk(SCATTERED[0]));
    until_ready::<Client>(&mut app, &[SCATTERED[0]]);
    for part in &parts {
        assert_eq!(source.reads(part), 1, "the reads of {part}");
    }
}

/// [`Server`], with the sections of kind `mygame:chests` delivered too.
#[derive(Resource, Clone, Default)]
struct ChestServer;

impl VoxelWorldConfig for ChestServer {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator().resident().deliver_kind("mygame:chests")
    }
}

/// Returns the level-0 region at `x` along the x axis.
fn region(x: i32) -> RegionKey {
    RegionKey {
        position: IVec3::new(x, 0, 0),
        level: 0,
    }
}

/// Builds a world file with no voxels, the region-keyed markers of
/// [`streamed_parts`], and a region-keyed `mygame:chests` section with parts
/// at x = -1 and x = 40.
fn markers_and_chests() -> WrittenFiles {
    let markers = streamed_parts()
        .into_iter()
        .map(|(key, records)| (key, records.iter().map(marker_json).collect()))
        .collect();
    builder::build(&WorldFileContent {
        region_edge: 32,
        markers: vec![MarkersContent {
            grid: None,
            parts: MarkersParts::Region(markers),
        }],
        owned: vec![OwnedContent {
            kind: "mygame:chests",
            encoding: "application/octet-stream",
            compression: Compression::None,
            required: false,
            attributes: Vec::new(),
            parts: OwnedParts::Region(vec![
                (region(-1), b"west".to_vec()),
                (region(40), b"far".to_vec()),
            ]),
        }],
        ..Default::default()
    })
}

/// One message of the world file, as [`record`] records it.
#[derive(Clone, Debug, PartialEq)]
enum Heard {
    /// The IDs of the markers that arrived, sorted.
    Arrived(Vec<Uuid>),
    Left(Vec<Uuid>),
    PartArrived(PartKey),
    PartLeft(PartKey),
    /// Ready, with the IDs of the markers the handle held then, sorted.
    Ready(Vec<Uuid>),
}

/// Every message heard so far, each with its frame.
type Seen = Arc<Mutex<Vec<(u32, Heard)>>>;

/// Records the messages of `bvw-test://keep`.
fn record(app: &mut App) -> Seen {
    let seen = Seen::default();
    let record = seen.clone();
    let sorted = |ids: &mut dyn Iterator<Item = Uuid>| {
        let mut ids: Vec<Uuid> = ids.collect();
        ids.sort();
        ids
    };
    app.add_systems(
        Update,
        move |mut arrived: MessageReader<MarkersArrived>,
              mut left: MessageReader<MarkersLeft>,
              mut parts_arrived: MessageReader<PartArrived>,
              mut parts_left: MessageReader<PartLeft>,
              mut ready: MessageReader<WorldFileReady>,
              files: WorldFiles<u8>,
              frame: Res<FrameCount>| {
            let mut record = record.lock().unwrap();
            let mut push = |heard| record.push((frame.0, heard));
            for message in arrived.read() {
                push(Heard::Arrived(sorted(
                    &mut message.markers.iter().map(|marker| marker.id()),
                )));
            }
            for message in left.read() {
                push(Heard::Left(sorted(&mut message.ids.iter().copied())));
            }
            for message in parts_arrived.read() {
                push(Heard::PartArrived(message.key.clone()));
            }
            for message in parts_left.read() {
                push(Heard::PartLeft(message.key.clone()));
            }
            for _ in ready.read() {
                let file = files.get("bvw-test://keep").unwrap();
                let held = file
                    .markers()
                    .iter()
                    .map(|marker| marker.id())
                    .collect::<Vec<_>>();
                push(Heard::Ready(sorted(&mut held.into_iter())));
            }
        },
    );
    seen
}

#[test]
fn every_region_part_arrives_before_ready_and_never_leaves() {
    let (mut app, _) = headless::<ChestServer>(markers_and_chests());
    let seen = record(&mut app);
    update_until(&mut app, "the file to be ready", |_| {
        seen.lock()
            .unwrap()
            .iter()
            .any(|(_, heard)| matches!(heard, Heard::Ready(_)))
    });
    for _ in 0..30 {
        app.update();
    }

    let mut every: Vec<Uuid> = streamed_parts()
        .into_iter()
        .flat_map(|(_, records)| records.into_iter().map(|record| record.id()))
        .collect();
    every.sort();
    every.dedup();
    let seen = seen.lock().unwrap().clone();
    let ready_frame = seen
        .iter()
        .find_map(|(frame, heard)| match heard {
            Heard::Ready(held) => {
                assert_eq!(held, &every, "the markers held at ready");
                Some(*frame)
            }
            _ => None,
        })
        .unwrap();
    let mut arrived: Vec<Uuid> = Vec::new();
    let mut parts = Vec::new();
    for (frame, heard) in &seen {
        match heard {
            Heard::Arrived(ids) => arrived.extend(ids),
            Heard::PartArrived(key) => parts.push(key.clone()),
            Heard::Left(_) | Heard::PartLeft(_) => panic!("{heard:?} left, in {seen:?}"),
            Heard::Ready(_) => continue,
        }
        assert!(*frame <= ready_frame, "{heard:?} came after ready");
    }
    arrived.sort();
    assert_eq!(arrived, every, "each marker arrived once");
    parts.sort_by_key(|key| format!("{key:?}"));
    assert_eq!(
        parts,
        [PartKey::Region(region(-1)), PartKey::Region(region(40))]
    );
}

#[test]
fn a_file_is_resident_when_any_generator_on_its_path_asks() {
    let files = scattered();
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files.clone());
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<KeepWorld>::minimal(),
        VoxelWorldPlugin::<Server>::minimal(),
    ));
    let read = read_at_ready::<KeepWorld>(&mut app, sampled());
    update_until(&mut app, "the file to be ready", |_| {
        read.lock().unwrap().is_some()
    });
    let expected: Vec<_> = sampled()
        .into_iter()
        .map(|p| (p, Some(scattered_bound(p))))
        .collect();
    assert_eq!(read.lock().unwrap().clone().unwrap(), expected);
    for part in region_parts(&files, &SCATTERED) {
        assert_eq!(source.reads(&part), 1, "the reads of {part}");
    }
}

/// Returns the paths of the region parts of the section of kind `kind` in
/// `files`, as the source counts them.
fn parts_of_kind(files: &WrittenFiles, kind: &str) -> Vec<String> {
    use crate::world_file::format::manifest::{Manifest, SectionContent};
    use crate::world_file::format::part_index::RegionIndex;
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let entry = manifest
        .sections()
        .iter()
        .find(|entry| entry.kind() == kind)
        .unwrap();
    let SectionContent::Keyed { index, .. } = entry.content() else {
        panic!("the section is keyed");
    };
    RegionIndex::parse(&files[&index.index_path()])
        .unwrap()
        .parts()
        .map(|(_, part)| format!("keep/{}", part.part_path()))
        .collect()
}

#[test]
fn coarse_copies_still_stream_by_what_the_world_wants() {
    let files = read_fixture("coarse-voxels");
    let (mut app, source) = headless::<Server>(files.clone());
    let read = read_at_ready::<Server>(&mut app, Vec::new());
    update_until(&mut app, "the file to be ready", |_| {
        read.lock().unwrap().is_some()
    });
    for _ in 0..20 {
        app.update();
    }
    let level_0 = parts_of_kind(&files, "bvw:voxels");
    assert!(!level_0.is_empty());
    for part in level_0 {
        assert_eq!(source.reads(&part), 1, "the reads of {part}");
    }
    for part in parts_of_kind(&files, "bvw:coarse-voxels") {
        assert_eq!(source.reads(&part), 0, "the reads of {part}");
    }
}

/// Builds a revision of [`scattered`] with the materials `materials`, and
/// with the stone voxel of the region at `brass` made brass, if `brass` gives
/// one.
fn scattered_revision(
    materials: Vec<(u32, &'static str)>,
    brass: Option<IVec3>,
) -> WrittenFiles {
    builder::build(&WorldFileContent {
        region_edge: EDGE as u32,
        materials: Some(materials),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: SCATTERED.to_vec(),
            voxel: Box::new(move |position| {
                let region = position.div_euclid(IVec3::splat(EDGE));
                match scattered_voxel(position) {
                    PaletteEntry::Material(_) if Some(region) == brass => {
                        PaletteEntry::Material(BRASS)
                    }
                    entry => entry,
                }
            }),
        }),
        ..Default::default()
    })
}

/// Reads `positions` through the level-0 reader of world `C` in the frame
/// `WorldFileReloaded` arrives.
fn read_at_reload<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    positions: Vec<IVec3>,
) -> ReadAtReady {
    let read = ReadAtReady::default();
    let record = read.clone();
    app.add_systems(
        Update,
        move |mut reloaded: MessageReader<WorldFileReloaded>,
              voxel_world: VoxelWorld<C>| {
            if reloaded.read().count() == 0 {
                return;
            }
            let mut reader = voxel_world.level_0_reader();
            let reads = positions
                .iter()
                .map(|&p| (p, reader.read(p).ok()))
                .collect();
            *record.lock().unwrap() = Some(reads);
        },
    );
    read
}

#[test]
fn a_reload_stages_the_changed_regions_and_swaps_with_nothing_reading_not_yet() {
    let both = vec![(STONE, "stone"), (BRASS, "brass")];
    let first = scattered_revision(both.clone(), None);
    // A new region at x = 20, and a table without brass, under which no
    // region decoded for the first revision is kept.
    for (second, brass, reads) in [
        (
            scattered_revision(both, Some(SCATTERED[1])),
            Some(SCATTERED[1]),
            1,
        ),
        (scattered_revision(vec![(STONE, "stone")], None), None, 2),
    ] {
        let (mut app, source) = headless::<Server>(first.clone());
        let ready = read_at_ready::<Server>(&mut app, Vec::new());
        update_until(&mut app, "the file to be ready", |_| {
            ready.lock().unwrap().is_some()
        });
        let read = read_at_reload::<Server>(&mut app, sampled());
        source.insert_world_file("keep", second.clone());
        app.world_mut()
            .run_system_once(|files: WorldFiles<u8>| {
                files.get("bvw-test://keep").unwrap().reload()
            })
            .unwrap();
        update_until(&mut app, "the file to reload", |_| {
            read.lock().unwrap().is_some()
        });

        let expected: Vec<_> = sampled()
            .into_iter()
            .map(|p| {
                let voxel = match scattered_bound(p) {
                    WorldVoxel::Solid(_)
                        if Some(p.div_euclid(IVec3::splat(EDGE))) == brass =>
                    {
                        WorldVoxel::Solid(BRASS_INDEX)
                    }
                    voxel => voxel,
                };
                (p, Some(voxel))
            })
            .collect();
        assert_eq!(read.lock().unwrap().clone().unwrap(), expected);
        let unchanged: Vec<IVec3> = SCATTERED
            .into_iter()
            .filter(|&region| Some(region) != brass)
            .collect();
        for part in region_parts(&first, &unchanged) {
            assert_eq!(source.reads(&part), reads, "the reads of {part}");
        }
        if let Some(brass) = brass {
            let part = &region_parts(&second, &[brass])[0];
            assert_eq!(source.reads(part), 1, "the reads of the changed region");
        }
    }
}

#[test]
fn a_resident_reload_checks_the_size_of_an_already_decoded_region() {
    let mut files = scattered();
    let (mut app, source) = headless::<Server>(files.clone());
    let errors = record_errors(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();
    let first = file.identity();
    misstate_part_size(&mut files, "bvw:voxels");
    source.insert_world_file("keep", files);
    file.reload();
    update_until(&mut app, "the size mismatch to be reported", |_| {
        !errors.lock().unwrap().is_empty() || file.identity() != first
    });
    assert_eq!(file.identity(), first);
    assert_eq!(file.state(), WorldFileState::Ready);
    assert!(matches!(
        errors.lock().unwrap()[0].error,
        WorldFileProblem::ObjectFailed(_)
    ));
}

#[test]
fn a_staged_region_that_fails_for_good_leaves_the_old_revision_answering() {
    let first = scattered();
    let second =
        scattered_revision(vec![(STONE, "stone"), (BRASS, "brass")], Some(SCATTERED[1]));
    let (mut app, source) = headless::<Server>(first.clone());
    let errors = record_errors(&mut app);
    let ready = read_at_ready::<Server>(&mut app, Vec::new());
    update_until(&mut app, "the file to be ready", |_| {
        ready.lock().unwrap().is_some()
    });
    let reloaded = read_at_reload::<Server>(&mut app, Vec::new());
    let changed = region_parts(&second, &[SCATTERED[1]])[0].clone();
    source.fail(
        &changed,
        super::super::scripted_source::ReadFailure::NotFound,
    );
    source.insert_world_file("keep", second);
    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();
    file.reload();
    update_until(&mut app, "the failure to be reported", |_| {
        !errors.lock().unwrap().is_empty()
    });
    for _ in 0..20 {
        app.update();
    }
    let errors = errors.lock().unwrap().clone();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(matches!(errors[0].error, WorldFileProblem::ObjectFailed(_)));
    assert!(reloaded.lock().unwrap().is_none(), "the file swapped");
    assert_eq!(
        file.identity(),
        Some(WorldFileIdentity::of(&first["manifest.json"]))
    );
    assert_eq!(file.state(), WorldFileState::Ready);
}
