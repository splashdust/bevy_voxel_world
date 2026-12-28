//! Tests of the sections of kinds of the game: delivery by reach, pulls, and
//! what the handle tells of the sections
//!
//! Each test serves a world file from the [`ScriptedSource`], with sections
//! of a kind that belongs to an owner. It observes them through
//! `PartArrived`, `PartLeft`, `read_part`, `sections()` and the reads the
//! source counted.

use bevy::diagnostic::FrameCount;

use super::super::move_cameras;
use super::*;
use crate::world_file::format::builder::{OwnedContent, OwnedParts, WrittenFiles};
use crate::world_file::format::part_index::{
    ColumnsKey, IndexEntryProblem, NameFault, PartIndexProblem, PartKey, RegionKey,
};
use crate::world_file::{PartArrived, PartLeft, ReadPartError};

/// What a world file told the game in one frame.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Heard {
    Arrived(u64, PartKey, Vec<u8>),
    Left(u64, PartKey),
    Ready,
}

/// Records every `PartArrived`, `PartLeft` and `WorldFileReady` of the world
/// file `bvw-test://keep`, with the frame it was read in.
fn record_parts(app: &mut App) -> Arc<Mutex<Vec<(u32, Heard)>>> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut arrived: MessageReader<PartArrived>,
              mut left: MessageReader<PartLeft>,
              mut ready: MessageReader<WorldFileReady>,
              frame: Res<FrameCount>| {
            let mut record = record.lock().unwrap();
            for message in arrived.read() {
                assert_eq!(message.path.to_string(), "bvw-test://keep");
                let heard = Heard::Arrived(
                    message.section,
                    message.key.clone(),
                    message.bytes.clone(),
                );
                record.push((frame.0, heard));
            }
            for message in left.read() {
                record.push((frame.0, Heard::Left(message.section, message.key.clone())));
            }
            for _ in ready.read() {
                record.push((frame.0, Heard::Ready));
            }
        },
    );
    seen
}

/// Returns what was heard, without the frames.
fn heard(seen: &Mutex<Vec<(u32, Heard)>>) -> Vec<Heard> {
    seen.lock()
        .unwrap()
        .iter()
        .map(|(_, heard)| heard.clone())
        .collect()
}

/// Creates a section of the kind `kind`, uncompressed and optional, with no
/// attributes.
pub(super) fn owned(kind: &'static str, parts: OwnedParts) -> OwnedContent {
    OwnedContent {
        kind,
        encoding: "application/octet-stream",
        compression: Compression::None,
        required: false,
        attributes: Vec::new(),
        parts,
    }
}

/// Builds a world file of region edge 32 with the sections `owned`, and
/// nothing else.
pub(super) fn owned_file(owned: Vec<OwnedContent>) -> WrittenFiles {
    builder::build(&WorldFileContent {
        region_edge: 32,
        owned,
        ..Default::default()
    })
}

/// Returns the path of the part of `files` holding `bytes`, as the source
/// counts it.
pub(super) fn part_of(files: &WrittenFiles, bytes: &[u8]) -> String {
    let paths: Vec<_> = files
        .iter()
        .filter(|(path, stored)| path.ends_with(".bin") && stored.as_slice() == bytes)
        .map(|(path, _)| format!("keep/{path}"))
        .collect();
    assert_eq!(paths.len(), 1, "the parts holding {bytes:?}");
    paths[0].clone()
}

/// Returns the level-0 region at `x` along the x axis.
pub(super) fn region(x: i32) -> RegionKey {
    RegionKey {
        position: IVec3::new(x, 0, 0),
        level: 0,
    }
}

/// Returns the level-0 region of columns at `x` along the x axis.
fn columns(x: i32) -> ColumnsKey {
    ColumnsKey {
        position: IVec2::new(x, 0),
        level: 0,
    }
}

/// A world over `bvw-test://keep` asking for the kind `mygame:chests`.
#[derive(Resource, Clone, Default)]
struct ChestWorld;

/// A world over `bvw-test://keep` asking for no kind.
#[derive(Resource, Clone, Default)]
struct PlainWorld;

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

world_with!(ChestWorld, keep_generator().deliver_kind("mygame:chests"));
world_with!(PlainWorld, keep_generator());

#[test]
fn unkeyed_parts_of_a_delivered_kind_arrive_just_before_ready_and_ready_waits_for_them() {
    let files = owned_file(vec![
        owned("mygame:chests", OwnedParts::Unkeyed(b"loot table".to_vec())),
        owned("mygame:music", OwnedParts::Unkeyed(b"a tune".to_vec())),
    ]);
    let chests = part_of(&files, b"loot table");
    let music = part_of(&files, b"a tune");
    let (mut app, source) = app_serving::<ChestWorld, _>(files);
    let seen = record_parts(&mut app);
    source.hold(&chests);
    update_until(&mut app, "the chests to be requested", |_| {
        source.held_reads() == 1
    });
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(state_of(&mut app), WorldFileState::Loading);
    assert!(heard(&seen).is_empty());

    source.release(&chests);
    update_until(&mut app, "the world file to be ready", |_| {
        heard(&seen).contains(&Heard::Ready)
    });
    for _ in 0..10 {
        app.update();
    }
    let seen = seen.lock().unwrap().clone();
    assert_eq!(
        seen.iter()
            .map(|(_, heard)| heard.clone())
            .collect::<Vec<_>>(),
        [
            Heard::Arrived(1, PartKey::Unkeyed, b"loot table".to_vec()),
            Heard::Ready
        ]
    );
    assert_eq!(seen[0].0, seen[1].0);
    assert_eq!(source.reads(&music), 0);
}

/// Returns a camera placement far from every region of the files of these
/// tests.
fn far_away() -> Transform {
    Transform::from_xyz(5000.0, 10.0, 10.0)
        .looking_at(Vec3::new(5000.0, 0.0, 0.0), Vec3::Y)
}

/// Builds a world file with a region-keyed `mygame:chests` section of parts
/// at x = -1, 0 and 5, each holding its own bytes.
fn chests_by_region() -> WrittenFiles {
    owned_file(vec![owned(
        "mygame:chests",
        OwnedParts::Region(vec![
            (region(-1), b"west".to_vec()),
            (region(0), b"origin".to_vec()),
            (region(5), b"far".to_vec()),
        ]),
    )])
}

/// Returns the keys of the parts of `heard` that arrived, sorted by their x.
fn arrived_keys(heard: &[Heard]) -> Vec<(PartKey, Vec<u8>)> {
    let mut keys: Vec<_> = heard
        .iter()
        .filter_map(|heard| match heard {
            Heard::Arrived(_, key, bytes) => Some((key.clone(), bytes.clone())),
            _ => None,
        })
        .collect();
    keys.sort_by_key(|(key, _)| match key {
        PartKey::Region(key) => key.position.x,
        _ => i32::MIN,
    });
    keys
}

#[test]
fn region_parts_of_a_delivered_kind_arrive_and_leave_by_reach() {
    let files = chests_by_region();
    let far = part_of(&files, b"far");
    let (mut app, source) = app_serving::<ChestWorld, _>(files);
    let seen = record_parts(&mut app);
    let near = vec![
        (PartKey::Region(region(-1)), b"west".to_vec()),
        (PartKey::Region(region(0)), b"origin".to_vec()),
    ];
    update_until(&mut app, "the near parts to arrive", |_| {
        arrived_keys(&heard(&seen)) == near
    });
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(arrived_keys(&heard(&seen)), near);
    assert_eq!(source.reads(&far), 0);

    move_cameras::<ChestWorld>(&mut app, far_away());
    let left = |seen: &Mutex<Vec<(u32, Heard)>>| {
        let mut left: Vec<Heard> = heard(seen)
            .into_iter()
            .filter(|heard| matches!(heard, Heard::Left(..)))
            .collect();
        left.sort_by_key(|heard| format!("{heard:?}"));
        left
    };
    update_until(&mut app, "the near parts to leave", |_| {
        left(&seen).len() == 2
    });
    assert_eq!(
        left(&seen),
        [
            Heard::Left(1, PartKey::Region(region(-1))),
            Heard::Left(1, PartKey::Region(region(0))),
        ]
    );

    // Over the region at x = 5, whose voxels start at x = 160.
    move_cameras::<ChestWorld>(
        &mut app,
        Transform::from_xyz(170.0, 10.0, 10.0)
            .looking_at(Vec3::new(170.0, 0.0, 0.0), Vec3::Y),
    );
    update_until(&mut app, "the far part to arrive", |_| {
        heard(&seen).contains(&Heard::Arrived(
            1,
            PartKey::Region(region(5)),
            b"far".to_vec(),
        ))
    });
}

/// Builds a world file with a `columns`-keyed `mygame:chests` section of
/// parts at x = -1, 0 and 5, each holding its own bytes.
fn chests_by_columns() -> WrittenFiles {
    owned_file(vec![owned(
        "mygame:chests",
        OwnedParts::Columns(vec![
            (columns(-1), b"west".to_vec()),
            (columns(0), b"origin".to_vec()),
            (columns(5), b"far".to_vec()),
        ]),
    )])
}

/// Returns the keys of the regions of columns of `heard` that arrived, sorted
/// by their x.
fn arrived_columns(heard: &[Heard]) -> Vec<(PartKey, Vec<u8>)> {
    let mut keys: Vec<_> = heard
        .iter()
        .filter_map(|heard| match heard {
            Heard::Arrived(_, key, bytes) => Some((key.clone(), bytes.clone())),
            _ => None,
        })
        .collect();
    keys.sort_by_key(|(key, _)| match key {
        PartKey::Columns(key) => key.position.x,
        _ => i32::MIN,
    });
    keys
}

#[test]
fn parts_of_a_columns_keyed_delivered_kind_arrive_and_leave_by_reach_at_every_height() {
    let files = chests_by_columns();
    let far = part_of(&files, b"far");
    let (mut app, source) = app_serving::<ChestWorld, _>(files);
    let seen = record_parts(&mut app);
    let near = vec![
        (PartKey::Columns(columns(-1)), b"west".to_vec()),
        (PartKey::Columns(columns(0)), b"origin".to_vec()),
    ];
    update_until(&mut app, "the near parts to arrive", |_| {
        arrived_columns(&heard(&seen)) == near
    });

    // A region of columns covers every height, so a camera high over the
    // near parts still reaches them.
    move_cameras::<ChestWorld>(
        &mut app,
        Transform::from_xyz(10.0, 5000.0, 10.0)
            .looking_at(Vec3::new(10.0, 0.0, 10.0), Vec3::Z),
    );
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(arrived_columns(&heard(&seen)), near);
    assert!(!heard(&seen)
        .iter()
        .any(|heard| matches!(heard, Heard::Left(..))));
    assert_eq!(source.reads(&far), 0);

    move_cameras::<ChestWorld>(&mut app, far_away());
    let left = |seen: &Mutex<Vec<(u32, Heard)>>| {
        let mut left: Vec<Heard> = heard(seen)
            .into_iter()
            .filter(|heard| matches!(heard, Heard::Left(..)))
            .collect();
        left.sort_by_key(|heard| format!("{heard:?}"));
        left
    };
    update_until(&mut app, "the near parts to leave", |_| {
        left(&seen).len() == 2
    });
    assert_eq!(
        left(&seen),
        [
            Heard::Left(1, PartKey::Columns(columns(-1))),
            Heard::Left(1, PartKey::Columns(columns(0))),
        ]
    );

    // High over the region of columns at x = 5, whose columns start at
    // x = 160.
    move_cameras::<ChestWorld>(
        &mut app,
        Transform::from_xyz(170.0, -3000.0, 10.0)
            .looking_at(Vec3::new(170.0, 0.0, 10.0), Vec3::Z),
    );
    update_until(&mut app, "the far part to arrive", |_| {
        heard(&seen).contains(&Heard::Arrived(
            1,
            PartKey::Columns(columns(5)),
            b"far".to_vec(),
        ))
    });
}

#[test]
fn a_kind_no_world_asks_for_is_never_fetched_and_one_any_world_asks_for_is_delivered() {
    let files = chests_by_region();
    let parts: Vec<String> = [b"west".as_slice(), b"origin", b"far"]
        .iter()
        .map(|bytes| part_of(&files, bytes))
        .collect();
    let (mut app, source) = app_serving::<PlainWorld, _>(files.clone());
    let seen = record_parts(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    for _ in 0..30 {
        app.update();
    }
    assert!(parts.iter().all(|part| source.reads(part) == 0));
    assert_eq!(heard(&seen), [Heard::Ready]);

    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<PlainWorld>::minimal(),
        VoxelWorldPlugin::<ChestWorld>::minimal(),
    ))
    .add_systems(
        Startup,
        (spawn_camera::<PlainWorld>, spawn_camera::<ChestWorld>),
    );
    let seen = record_parts(&mut app);
    update_until(&mut app, "the near parts to arrive", |_| {
        arrived_keys(&heard(&seen)).len() == 2
    });
}

/// Reads the part of section `section` at `key` of `bvw-test://keep`, running
/// `app` until the read is answered.
fn read_part(
    app: &mut App,
    section: u64,
    key: PartKey,
) -> Result<Vec<u8>, ReadPartError> {
    // The generator opens the world file in the first frame.
    app.update();
    let read = app
        .world_mut()
        .run_system_once(move |files: WorldFiles<u8>| {
            files
                .get("bvw-test://keep")
                .unwrap()
                .read_part(section, key.clone())
        })
        .unwrap();
    let mut read = Box::pin(read);
    let mut answer = None;
    update_until(app, "the part to be read", |_| {
        answer = bevy::tasks::futures::check_ready(&mut read);
        answer.is_some()
    });
    answer.unwrap()
}

/// The grid of the sections on another grid in these tests.
const OTHER_GRID: &str = "2c1e9f3a-6b0d-4e7a-9f45-0d6c3b8a1e27";

/// Builds a world file with an unkeyed section, a region-keyed section on
/// another grid compressed with deflate, and a name-keyed section, all of
/// kinds no world asks for.
fn three_forms() -> WrittenFiles {
    owned_file(vec![
        owned("mygame:music", OwnedParts::Unkeyed(b"a tune".to_vec())),
        OwnedContent {
            kind: "mygame:chests",
            encoding: "application/octet-stream",
            compression: Compression::Deflate,
            required: false,
            attributes: vec![("grid", Value::from(OTHER_GRID))],
            parts: OwnedParts::Region(vec![(region(3), b"seat ".repeat(40))]),
        },
        owned(
            "mygame:textures",
            OwnedParts::Name(vec![
                ("textures/stone.png".into(), b"stone pixels".to_vec()),
                ("Textures/Stone.png".into(), b"other pixels".to_vec()),
            ]),
        ),
    ])
}

#[test]
fn read_part_gives_any_part_of_any_section_checked_and_decompressed() {
    let (mut app, source) = app_serving::<PlainWorld, _>(three_forms());
    assert_eq!(
        read_part(&mut app, 1, PartKey::Unkeyed),
        Ok(b"a tune".to_vec())
    );
    assert_eq!(
        read_part(&mut app, 2, PartKey::Region(region(3))),
        Ok(b"seat ".repeat(40))
    );
    let name = |name: &str| PartKey::Name(name.into());
    assert_eq!(
        read_part(&mut app, 3, name("textures/stone.png")),
        Ok(b"stone pixels".to_vec())
    );
    assert_eq!(
        read_part(&mut app, 3, name("Textures/Stone.png")),
        Ok(b"other pixels".to_vec())
    );
    assert_eq!(
        read_part(&mut app, 3, name("textures/Stone.png")),
        Err(ReadPartError::NoPart {
            section: 3,
            key: name("textures/Stone.png")
        })
    );
    assert_eq!(
        read_part(&mut app, 1, PartKey::Region(region(0))),
        Err(ReadPartError::NoPart {
            section: 1,
            key: PartKey::Region(region(0))
        })
    );
    assert_eq!(
        read_part(&mut app, 9, PartKey::Unkeyed),
        Err(ReadPartError::NoSection(9))
    );
    // Name-keyed parts are pull-only, and each read fetches its part again.
    assert_eq!(
        read_part(&mut app, 3, name("textures/stone.png")),
        Ok(b"stone pixels".to_vec())
    );
    let files = three_forms();
    assert_eq!(source.reads(part_of(&files, b"stone pixels")), 2);
}

#[test]
fn a_part_whose_bytes_do_not_match_its_hash_fails_the_read_for_good() {
    let files = three_forms();
    let music = part_of(&files, b"a tune");
    let (mut app, source) = app_serving::<PlainWorld, _>(files);
    source.corrupt(&music);
    let Err(ReadPartError::ObjectFailed(failure)) =
        read_part(&mut app, 1, PartKey::Unkeyed)
    else {
        panic!("the read of a corrupt part succeeded");
    };
    assert!(failure.permanent);
    assert_eq!(failure.section, Some(1));
    assert_eq!(failure.key, Some(PartKey::Unkeyed));
    assert!(matches!(
        read_part(&mut app, 1, PartKey::Unkeyed),
        Err(ReadPartError::ObjectFailed(_))
    ));
    assert_eq!(source.reads(&music), 1);
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
}

/// [`PlainWorld`] with one fetch in flight at most.
#[derive(Resource, Clone, Default)]
struct OneFetchWorld;

world_with!(OneFetchWorld, keep_generator().max_fetches(1));

#[test]
fn a_pull_is_fetched_after_the_up_front_pieces_and_before_any_region() {
    let files = builder::build(&WorldFileContent {
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: vec![IVec3::ZERO, IVec3::new(-1, 0, 0)],
            voxel: Box::new(keep_voxel),
        }),
        owned: vec![owned(
            "mygame:music",
            OwnedParts::Unkeyed(b"a tune".to_vec()),
        )],
        ..Default::default()
    });
    let music = part_of(&files, b"a tune");
    let table = super::fetching::table_of(&files);
    let regions: Vec<String> = super::fetching::parts_of(&files, &table)
        .into_iter()
        .filter(|part| *part != music)
        .collect();
    let (mut app, source) = app_serving::<OneFetchWorld, _>(files);
    // The read is asked for in the first frame, while the up-front pieces
    // load and before any region is fetched.
    assert_eq!(
        read_part(&mut app, 3, PartKey::Unkeyed),
        Ok(b"a tune".to_vec())
    );
    update_until(&mut app, "a region to be read", |_| {
        regions.iter().any(|region| source.reads(region) > 0)
    });
    let order: Vec<String> = source
        .read_order()
        .into_iter()
        .map(|path| path.to_str().unwrap().to_owned())
        .collect();
    let at = |path: &str| order.iter().position(|read| read == path);
    let music_at = at(&music).unwrap();
    assert!(regions
        .iter()
        .all(|region| at(region).is_none_or(|at| at > music_at)));
    assert!(at(&format!("keep/objects/{table}.bin")).unwrap() < music_at);
}

#[test]
fn sections_tells_each_section_its_form_and_the_key_and_hash_of_each_part() {
    let files = builder::build(&WorldFileContent {
        region_edge: 32,
        materials: Some(vec![(STONE, "stone")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(|_| PaletteEntry::Material(STONE)),
        }),
        fill_hints: Some(builder::FillHintsContent {
            compression: Compression::None,
            regions: None,
        }),
        owned: vec![
            OwnedContent {
                kind: "mygame:chests",
                encoding: "application/octet-stream",
                compression: Compression::None,
                required: true,
                attributes: vec![
                    ("grid", Value::from(OTHER_GRID)),
                    ("mygame:tier", Value::from(2)),
                ],
                parts: OwnedParts::Region(vec![(region(3), b"seat".to_vec())]),
            },
            owned(
                "mygame:textures",
                OwnedParts::Name(vec![("textures/stone.png".into(), b"pixels".to_vec())]),
            ),
        ],
        ..Default::default()
    });
    let hash_of = |bytes: &[u8]| ObjectHash::of(bytes).to_string();
    let (mut app, _) = app_serving::<PlainWorld, _>(files.clone());
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let sections = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("bvw-test://keep").unwrap().sections().unwrap()
        })
        .unwrap();
    let described: Vec<_> = sections
        .iter()
        .map(|section| {
            (
                section.id(),
                section.kind().to_owned(),
                section.encoding().to_owned(),
                section.compression().to_owned(),
                section.is_required(),
                section.is_derived(),
                section.is_stale(),
                section.attributes().clone(),
            )
        })
        .collect();
    let attributes = |pairs: &[(&str, Value)]| {
        pairs
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect::<serde_json::Map<_, _>>()
    };
    assert_eq!(
        described,
        [
            (
                1,
                "bvw:materials".into(),
                "application/json".into(),
                "none".into(),
                true,
                false,
                false,
                attributes(&[])
            ),
            (
                2,
                "bvw:voxels".into(),
                "bvw:paletted".into(),
                "deflate".into(),
                true,
                false,
                false,
                attributes(&[])
            ),
            (
                3,
                "bvw:fill-hints".into(),
                "bvw:hint-table".into(),
                "none".into(),
                false,
                true,
                false,
                attributes(&[])
            ),
            (
                4,
                "mygame:chests".into(),
                "application/octet-stream".into(),
                "none".into(),
                false,
                false,
                false,
                attributes(&[
                    ("grid", Value::from(OTHER_GRID)),
                    ("mygame:tier", Value::from(2))
                ])
            ),
            (
                5,
                "mygame:textures".into(),
                "application/octet-stream".into(),
                "none".into(),
                false,
                false,
                false,
                attributes(&[])
            ),
        ]
    );
    let parts: Vec<Option<Vec<(PartKey, String)>>> = sections
        .iter()
        .map(|section| {
            section.parts().map(|parts| {
                parts
                    .iter()
                    .map(|part| (part.key().clone(), part.hash().to_string()))
                    .collect()
            })
        })
        .collect();
    let manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let unkeyed_hash = |n: usize| {
        manifest["sections"][n]["part"]["hash"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let voxel_hash = {
        let index = manifest["sections"][1]["index"]["hash"].as_str().unwrap();
        let index: Value =
            serde_json::from_slice(&files[&format!("objects/{index}.json")]).unwrap();
        index["parts"][0]["hash"].as_str().unwrap().to_owned()
    };
    assert_eq!(
        parts,
        [
            Some(vec![(PartKey::Unkeyed, unkeyed_hash(0))]),
            Some(vec![(PartKey::Region(region(0)), voxel_hash)]),
            Some(vec![(PartKey::Unkeyed, unkeyed_hash(2))]),
            Some(vec![(PartKey::Region(region(3)), hash_of(b"seat"))]),
            Some(vec![(
                PartKey::Name("textures/stone.png".into()),
                hash_of(b"pixels")
            )]),
        ]
    );
}

#[test]
fn a_stale_derived_section_shows_as_stale() {
    let mut files = builder::build(&WorldFileContent {
        materials: Some(vec![(STONE, "stone")]),
        voxels: Some(VoxelsContent {
            compression: Compression::None,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(|_| PaletteEntry::Material(STONE)),
        }),
        fill_hints: Some(builder::FillHintsContent {
            compression: Compression::None,
            regions: None,
        }),
        ..Default::default()
    });
    edit_manifest(&mut files, |manifest| {
        manifest["sections"][2]["sources"][0]["hash"] = Value::from("0".repeat(64));
    });
    let (mut app, _) = app_serving::<PlainWorld, _>(files);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let stale = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            let sections = files.get("bvw-test://keep").unwrap().sections().unwrap();
            sections
                .iter()
                .map(|section| (section.is_derived(), section.is_stale()))
                .collect::<Vec<_>>()
        })
        .unwrap();
    assert_eq!(stale, [(false, false), (false, false), (true, true)]);
}

#[test]
fn a_name_keyed_index_with_an_invalid_name_is_reported_and_its_section_skipped() {
    let mut files = owned_file(vec![owned(
        "mygame:textures",
        OwnedParts::Name(vec![("stone.png".into(), b"pixels".to_vec())]),
    )]);
    // No edit gives a part a name a reader refuses, so rename it in the
    // JSON of the index.
    let manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let old = format!("objects/{}.json", manifest["sections"][0]["index"]["hash"])
        .replace('"', "");
    let mut index: Value = serde_json::from_slice(&files.remove(&old).unwrap()).unwrap();
    index["parts"][0]["name"] = "../stone.png".into();
    let index = serde_json::to_vec(&index).unwrap();
    let hash = ObjectHash::of(&index).to_string();
    let size = index.len();
    files.insert(format!("objects/{hash}.json"), index);
    edit_manifest(&mut files, |manifest| {
        sections(manifest)[0]["index"]["hash"] = hash.into();
        sections(manifest)[0]["index"]["size"] = size.into();
    });
    let (mut app, _) = app_serving::<PlainWorld, _>(files);
    let errors = record_errors(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let reports: Vec<_> = errors
        .lock()
        .unwrap()
        .iter()
        .filter_map(|error| match &error.error {
            WorldFileProblem::Reported(report) => {
                Some((report.section, report.problem.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        reports,
        [(
            1,
            ContentProblem::MalformedPartIndex(PartIndexProblem::Entry {
                place: 0,
                problem: IndexEntryProblem::InvalidName {
                    name: "../stone.png".into(),
                    why: NameFault::DotSegment(".."),
                },
            })
        )]
    );
    let parts = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("bvw-test://keep").unwrap().sections().unwrap()[0]
                .parts()
                .is_none()
        })
        .unwrap();
    assert!(parts);
    assert!(matches!(
        read_part(&mut app, 1, PartKey::Name("../stone.png".into())),
        Err(ReadPartError::MalformedPartIndex { section: 1, .. })
    ));
}

#[test]
fn region_range_and_region_at_place_region_keys_without_knowing_the_region_edge() {
    let (mut app, _) =
        app_serving::<PlainWorld, _>(builder::build(&WorldFileContent::default()));
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let placed = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            let file = files.get("bvw-test://keep").unwrap();
            let key = |x, y, z, level| RegionKey {
                position: IVec3::new(x, y, z),
                level,
            };
            (
                file.region_range(key(1, 0, -2, 1)),
                file.region_at(IVec3::new(-1, 5, 300), 0),
                file.region_at(IVec3::new(-1, 5, 300), 1),
                file.region_at(IVec3::new(255, 0, 0), 1),
                file.region_at(IVec3::new(256, 0, 0), 1),
            )
        })
        .unwrap();
    let key = |x, y, z, level| {
        Some(RegionKey {
            position: IVec3::new(x, y, z),
            level,
        })
    };
    assert_eq!(
        placed,
        (
            Some(VoxelRange::new(
                IVec3::new(128, 0, -256),
                IVec3::new(384, 256, 0)
            )),
            key(-1, 0, 2, 0),
            key(-2, 0, 2, 1),
            key(0, 0, 0, 1),
            key(2, 0, 0, 1),
        )
    );
}

#[test]
fn a_part_of_a_columns_keyed_section_is_pulled_and_the_handle_places_regions_of_columns()
{
    let files = builder::build(&WorldFileContent {
        owned: vec![owned(
            "mygame:moisture",
            OwnedParts::Columns(vec![
                (columns(0), b"damp".to_vec()),
                (
                    ColumnsKey {
                        position: IVec2::new(-8, 0),
                        level: 3,
                    },
                    b"marsh".to_vec(),
                ),
            ]),
        )],
        ..Default::default()
    });
    let (mut app, _) = app_serving::<PlainWorld, _>(files);
    let marsh = PartKey::Columns(ColumnsKey {
        position: IVec2::new(-8, 0),
        level: 3,
    });
    assert_eq!(read_part(&mut app, 1, marsh), Ok(b"marsh".to_vec()));
    assert_eq!(
        read_part(&mut app, 1, PartKey::Columns(columns(0))),
        Ok(b"damp".to_vec())
    );
    let missing = PartKey::Columns(columns(-1));
    assert_eq!(
        read_part(&mut app, 1, missing.clone()),
        Err(ReadPartError::NoPart {
            section: 1,
            key: missing
        })
    );
    let parts = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            let sections = files.get("bvw-test://keep").unwrap().sections().unwrap();
            let parts = sections[0].parts().unwrap();
            parts
                .iter()
                .map(|part| part.key().clone())
                .collect::<Vec<_>>()
        })
        .unwrap();
    assert_eq!(parts.len(), 2);
    assert!(parts.contains(&PartKey::Columns(columns(0))));

    // The level-0 regions of the file span 128 voxels.
    let placed = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            let file = files.get("bvw-test://keep").unwrap();
            let key = |x, z, level| ColumnsKey {
                position: IVec2::new(x, z),
                level,
            };
            (
                file.columns_range(key(1, -2, 1)),
                file.columns_range(key(-8, 8, 3)),
                file.columns_at(IVec2::new(-1, 300), 0),
                file.columns_at(IVec2::new(-1, 300), 3),
                file.columns_at(IVec2::new(1023, -1), 3),
                file.columns_at(IVec2::new(1024, -1), 3),
            )
        })
        .unwrap();
    let key = |x, z, level| {
        Some(ColumnsKey {
            position: IVec2::new(x, z),
            level,
        })
    };
    assert_eq!(
        placed,
        (
            Some(VoxelRange::new(
                IVec3::new(128, i32::MIN, -256),
                IVec3::new(384, i32::MAX, 0)
            )),
            Some(VoxelRange::new(
                IVec3::new(-1024, i32::MIN, 1024),
                IVec3::new(0, i32::MAX, 2048)
            )),
            key(-1, 2, 0),
            key(-8, 0, 3),
            key(0, -8, 3),
            key(8, -8, 3),
        )
    );
}

#[test]
fn an_unkeyed_and_a_keyed_section_with_the_same_id_refuse_the_manifest() {
    let mut files = three_forms();
    edit_manifest(&mut files, |m| {
        sections(m)[2]["id"] = 1.into();
    });
    let (mut app, _source) = app_serving::<PlainWorld, _>(files);
    assert_eq!(
        refusal_of(&mut app).reasons,
        [RefusalReason::Format(FormatReason::MalformedManifest(
            format::manifest::ManifestProblem::SectionIdTwice(1)
        ))]
    );
}

#[test]
fn simultaneous_pulls_of_one_object_respect_each_sections_compression() {
    let raw = b"abc abc abc abc".to_vec();
    let stored = Compression::Deflate.compress(raw.clone());
    let mut deflated = owned("mygame:compressed", OwnedParts::Unkeyed(raw.clone()));
    deflated.compression = Compression::Deflate;
    let files = owned_file(vec![
        deflated,
        owned("mygame:as_stored", OwnedParts::Unkeyed(stored.clone())),
    ]);
    let (mut app, _source) = app_serving::<PlainWorld, _>(files);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();
    let mut first = Box::pin(file.read_part(1, PartKey::Unkeyed));
    let mut second = Box::pin(file.read_part(2, PartKey::Unkeyed));
    let (mut a, mut b) = (None, None);
    update_until(&mut app, "both pulls to finish", |_| {
        if a.is_none() {
            a = bevy::tasks::futures::check_ready(&mut first);
        }
        if b.is_none() {
            b = bevy::tasks::futures::check_ready(&mut second);
        }
        a.is_some() && b.is_some()
    });
    assert_eq!(a.unwrap().unwrap(), raw);
    assert_eq!(b.unwrap().unwrap(), stored);
}

#[test]
fn a_reload_rechecks_a_columns_index_used_as_a_markers_index() {
    let part = read_fixture("markers-unkeyed")
        .into_iter()
        .find(|(name, _)| name.ends_with(".bin"))
        .unwrap()
        .1;
    let mut files = owned_file(vec![owned(
        "mygame:objects",
        OwnedParts::Columns(vec![(columns(0), part)]),
    )]);
    let (mut app, source) = app_serving::<PlainWorld, _>(files.clone());
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    edit_manifest(&mut files, |m| {
        let mut entry = sections(m)[0].clone();
        entry["id"] = 2.into();
        entry["keys"] = "region".into();
        entry["kind"] = "bvw:markers".into();
        entry["encoding"] = "application/json".into();
        sections(m).push(entry);
    });
    let handle = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();
    let errors = record_errors(&mut app);
    let identity = WorldFileIdentity::of(&files["manifest.json"]);
    source.insert_world_file("keep", files);
    handle.reload();
    update_until(&mut app, "the new revision to be installed", |_| {
        handle.identity() == Some(identity)
    });
    assert!(errors.lock().unwrap().iter().any(|error| {
        matches!(&error.error, WorldFileProblem::Reported(report)
            if report.section == 2 && matches!(report.problem, ContentProblem::MalformedPartIndex(_)))
    }));
    assert_eq!(handle.state(), WorldFileState::Ready);
    assert!(handle.markers().is_empty());
}

#[test]
fn a_bad_size_on_one_part_does_not_fail_a_pull_of_the_same_object_at_its_right_size() {
    let section = || owned("mygame:chests", OwnedParts::Unkeyed(b"loot".to_vec()));
    let mut files = owned_file(vec![section(), section()]);
    edit_manifest(&mut files, |m| sections(m)[0]["part"]["size"] = 1.into());
    let (mut app, _) = app_serving::<PlainWorld, _>(files);
    assert!(matches!(
        read_part(&mut app, 1, PartKey::Unkeyed),
        Err(ReadPartError::ObjectFailed(_))
    ));
    assert_eq!(
        read_part(&mut app, 2, PartKey::Unkeyed),
        Ok(b"loot".to_vec())
    );
}

#[test]
fn delivered_regions_of_one_object_respect_each_sections_compression() {
    let raw = b"abc abc abc abc".to_vec();
    let stored = Compression::Deflate.compress(raw.clone());
    let section = |x, bytes| {
        owned(
            "mygame:chests",
            OwnedParts::Region(vec![(region(x), bytes)]),
        )
    };
    let mut deflated = section(-1, raw.clone());
    deflated.compression = Compression::Deflate;
    let files = owned_file(vec![deflated, section(0, stored.clone())]);
    let (mut app, _) = app_serving::<ChestWorld, _>(files);
    let seen = record_parts(&mut app);
    update_until(&mut app, "both regions to arrive", |_| {
        arrived_keys(&heard(&seen)).len() == 2
    });
    assert_eq!(
        arrived_keys(&heard(&seen)),
        [
            (PartKey::Region(region(-1)), raw),
            (PartKey::Region(region(0)), stored),
        ]
    );
}

#[test]
fn a_reload_retries_a_missing_unkeyed_part_and_a_missing_index_of_delivered_kinds() {
    let files = owned_file(vec![
        owned("mygame:chests", OwnedParts::Unkeyed(b"loot".to_vec())),
        owned(
            "mygame:chests",
            OwnedParts::Region(vec![(region(0), b"rope".to_vec())]),
        ),
    ]);
    let mut incomplete = files.clone();
    incomplete.retain(|name, bytes| name == "manifest.json" || bytes == b"rope");
    let (mut app, source) = app_serving::<ChestWorld, _>(incomplete);
    let seen = record_parts(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    assert!(arrived_keys(&heard(&seen)).is_empty());
    source.insert_world_file("keep", files);
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("bvw-test://keep").unwrap().reload()
        })
        .unwrap();
    update_until(&mut app, "the restored parts to arrive", |_| {
        arrived_keys(&heard(&seen)).len() == 2
    });
    assert_eq!(
        arrived_keys(&heard(&seen)),
        [
            (PartKey::Unkeyed, b"loot".to_vec()),
            (PartKey::Region(region(0)), b"rope".to_vec()),
        ]
    );
}

#[test]
fn a_section_whose_source_is_missing_is_skipped() {
    let mut files = owned_file(vec![owned(
        "mygame:chests",
        OwnedParts::Unkeyed(b"stale".to_vec()),
    )]);
    edit_manifest(&mut files, |manifest| {
        sections(manifest)[0]["sources"] =
            serde_json::json!([{"section": 99, "hash": "0".repeat(64)}]);
    });
    let (mut app, _) = app_serving::<ChestWorld, _>(files);
    let seen = record_parts(&mut app);
    update_until(&mut app, "ready", |_| heard(&seen).contains(&Heard::Ready));
    assert_eq!(heard(&seen), [Heard::Ready]);
    assert_eq!(
        read_part(&mut app, 1, PartKey::Unkeyed),
        Err(ReadPartError::StaleSection(1))
    );
}
