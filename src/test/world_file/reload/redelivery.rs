//! Tests of what the game hears of markers and parts at a reload
//!
//! Each test serves a revision of [`strip`] with markers or sections of the
//! kind `mygame:chests`, writes a newer revision over it and reloads. It
//! observes `MarkersArrived`, `MarkersLeft`, `PartArrived`, `PartLeft` and
//! `WorldFileReloaded`, each with the frame it was read in, and the handle.

use bevy::asset::uuid::Uuid;
use bevy::diagnostic::FrameCount;
use serde_json::Value;

use super::*;
use crate::world_file::format::builder::{
    marker_json, MarkersContent, MarkersParts, OwnedContent, OwnedParts,
};
use crate::world_file::format::markers::MarkerRecord;
use crate::world_file::{
    ContentProblem, MarkerLocation, MarkersArrived, MarkersLeft, PartArrived, PartKey,
    PartLeft, RegionKey, WorldFileProblem,
};

recorded_world!(Delivering, "bvw-test://keep", |file: WorldFileGenerator<
    u8,
>| file
    .deliver_kind("mygame:chests"));

/// One message of the world file, as [`record`] records it.
#[derive(Clone, Debug, PartialEq)]
enum Heard {
    /// The markers that arrived, sorted by ID.
    Arrived(Vec<MarkerRecord>),
    /// The IDs of the markers that left, sorted.
    Left(Vec<Uuid>),
    PartArrived(u64, PartKey, Vec<u8>),
    PartLeft(u64, PartKey),
    Reloaded,
}

/// Every message heard so far, each with its frame.
type Seen = Arc<Mutex<Vec<(u32, Heard)>>>;

/// Records the messages of the world files of `app`.
fn record(app: &mut App) -> Seen {
    let seen = Seen::default();
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut arrived: MessageReader<MarkersArrived>,
              mut left: MessageReader<MarkersLeft>,
              mut parts_arrived: MessageReader<PartArrived>,
              mut parts_left: MessageReader<PartLeft>,
              mut reloaded: MessageReader<WorldFileReloaded>,
              frame: Res<FrameCount>| {
            let mut record = record.lock().unwrap();
            let mut push = |heard| record.push((frame.0, heard));
            for message in left.read() {
                let mut ids = message.ids.clone();
                ids.sort();
                push(Heard::Left(ids));
            }
            for message in arrived.read() {
                let mut markers: Vec<MarkerRecord> =
                    message.markers.iter().map(record_of).collect();
                markers.sort_by_key(|marker| marker.id());
                push(Heard::Arrived(markers));
            }
            for message in parts_left.read() {
                push(Heard::PartLeft(message.section, message.key.clone()));
            }
            for message in parts_arrived.read() {
                push(Heard::PartArrived(
                    message.section,
                    message.key.clone(),
                    message.bytes.clone(),
                ));
            }
            for _ in reloaded.read() {
                push(Heard::Reloaded);
            }
        },
    );
    seen
}

/// Returns the record of `marker`, as the game reads it.
fn record_of(marker: &crate::world_file::WorldFileMarker) -> MarkerRecord {
    let mut record = record_at(marker.id(), marker.class(), marker.location());
    for (key, value) in marker.fields() {
        record.set_field(key, value.clone()).unwrap();
    }
    record
}

/// Returns an app of [`Delivering`] reading `files`, recording its messages
/// from the start, run until every chunk of the strip is ready.
fn loaded_recording(files: WrittenFiles) -> (App, ScriptedSource, super::Heard, Seen) {
    let (mut app, source) = app_serving::<Delivering, _>(files);
    let heard = listen(&mut app);
    let seen = record(&mut app);
    until_ready::<Delivering>(&mut app, &STRIP_CHUNKS);
    (app, source, heard, seen)
}

/// Returns what was heard after the frame `after`, without the frames.
fn heard_after(seen: &Seen, after: u32) -> Vec<Heard> {
    seen.lock()
        .unwrap()
        .iter()
        .filter(|(frame, _)| *frame > after)
        .map(|(_, heard)| heard.clone())
        .collect()
}

/// Returns the frame of the last message heard, or 0 before any.
fn last_frame(seen: &Seen) -> u32 {
    seen.lock().unwrap().last().map_or(0, |(frame, _)| *frame)
}

/// Returns every message heard after the frame `after`, grouped by frame, in
/// order.
fn frames_after(seen: &Seen, after: u32) -> Vec<Vec<Heard>> {
    let mut frames: Vec<(u32, Vec<Heard>)> = Vec::new();
    for (frame, heard) in seen.lock().unwrap().iter() {
        if *frame <= after {
            continue;
        }
        match frames.last_mut() {
            Some((last, group)) if last == frame => group.push(heard.clone()),
            _ => frames.push((*frame, vec![heard.clone()])),
        }
    }
    frames.into_iter().map(|(_, group)| group).collect()
}

/// Creates a marker of class `class` with an ID made from `n`, at `voxel`,
/// with the field `mygame:note` holding `note`.
fn marker(n: u128, class: &str, voxel: IVec3, note: &str) -> MarkerRecord {
    let mut record = record_at(Uuid::from_u128(n), class, MarkerLocation::Voxel(voxel));
    record.set_field("mygame:note", Value::from(note)).unwrap();
    record
}

/// Returns `marker` over `range` rather than at a voxel.
fn spanning(mut marker: MarkerRecord, range: VoxelRange) -> MarkerRecord {
    let range = format::markers::VoxelRange::new(range.min, range.max);
    marker
        .set_location(format::markers::MarkerLocation::Range(range))
        .unwrap();
    marker
}

/// Returns the level-0 region at `x` along the x axis.
fn region(x: i32) -> RegionKey {
    RegionKey {
        position: IVec3::new(x, 0, 0),
        level: 0,
    }
}

/// Returns a voxel in the region at x = `x`.
fn in_region(x: i32) -> IVec3 {
    IVec3::new(x * STRIP_EDGE + 5, 10, 5)
}

/// What a revision of [`strip`] holds beside its voxels.
#[derive(Default)]
struct Extras {
    unkeyed: Option<Vec<MarkerRecord>>,
    regions: Option<Vec<(RegionKey, Vec<MarkerRecord>)>>,
    chests: Vec<OwnedParts>,
}

/// Builds a stone [`strip`] with `extras`: an unkeyed markers section, then a
/// region-keyed one, then a `mygame:chests` section for each of
/// `extras.chests`, in that order.
fn revision(extras: Extras) -> WrittenFiles {
    let json = |records: &[MarkerRecord]| records.iter().map(marker_json).collect();
    let mut content = strip(stone);
    if let Some(unkeyed) = extras.unkeyed {
        content.markers.push(MarkersContent {
            grid: None,
            parts: MarkersParts::Unkeyed(json(&unkeyed)),
        });
    }
    if let Some(regions) = extras.regions {
        content.markers.push(MarkersContent {
            grid: None,
            parts: MarkersParts::Region(
                regions
                    .iter()
                    .map(|(key, records)| (*key, json(records)))
                    .collect(),
            ),
        });
    }
    content.owned = extras
        .chests
        .into_iter()
        .map(|parts| OwnedContent {
            kind: "mygame:chests",
            encoding: "application/octet-stream",
            compression: Compression::None,
            required: false,
            attributes: Vec::new(),
            parts,
        })
        .collect();
    builder::build(&content)
}

/// Returns the path of the one object of `files` whose bytes contain `text`,
/// as the source counts it.
fn object_with(files: &WrittenFiles, text: &[u8]) -> String {
    let paths: Vec<_> = files
        .iter()
        .filter(|(path, bytes)| {
            path.ends_with(".bin") && bytes.windows(text.len()).any(|bytes| bytes == text)
        })
        .map(|(path, _)| format!("keep/{path}"))
        .collect();
    assert_eq!(paths.len(), 1, "the objects holding {text:?}");
    paths[0].clone()
}

/// Returns the ID of the marker `marker` as its JSON writes it.
fn id_text(marker: &MarkerRecord) -> Vec<u8> {
    marker.id().hyphenated().to_string().into_bytes()
}

/// Returns the IDs of the sections of `mygame:chests` in the file of `app`,
/// in the order of the manifest.
fn chest_sections(app: &mut App) -> Vec<u64> {
    keep_file(app)
        .sections()
        .unwrap()
        .iter()
        .filter(|section| section.kind() == "mygame:chests")
        .map(|section| section.id())
        .collect()
}

/// Returns the markers that the handle of the file of `app` holds, sorted by
/// ID.
fn held(app: &mut App) -> Vec<MarkerRecord> {
    let mut held: Vec<_> = keep_file(app).markers().iter().map(record_of).collect();
    held.sort_by_key(|marker| marker.id());
    held
}

/// Returns `records`, sorted by ID.
fn sorted(mut records: Vec<MarkerRecord>) -> Vec<MarkerRecord> {
    records.sort_by_key(|marker| marker.id());
    records
}

/// Returns the IDs of `records`, sorted.
fn ids_of(records: &[&MarkerRecord]) -> Vec<Uuid> {
    let mut ids: Vec<_> = records.iter().map(|marker| marker.id()).collect();
    ids.sort();
    ids
}

/// Writes `files` over the file of `app` and reloads it, then runs `app`
/// until the swap, and ten frames more.
fn reload(
    app: &mut App,
    source: &ScriptedSource,
    heard: &super::Heard,
    files: WrittenFiles,
) {
    let reloads = heard.reloaded();
    source.insert_world_file("keep", files);
    keep_file(app).reload();
    until_reloaded(app, heard, reloads + 1);
    run(app, 10);
}

#[test]
fn unkeyed_markers_are_compared_by_id_at_the_swap() {
    let kept = marker(1, "spawn", in_region(0), "kept");
    let chest = marker(2, "chest", in_region(1), "rope");
    let edited = marker(2, "chest", in_region(1), "lamp oil");
    let gone = marker(3, "trigger", in_region(2), "gone");
    let new = marker(4, "beacon", in_region(-1), "new");
    let first = revision(Extras {
        unkeyed: Some(vec![kept.clone(), chest.clone(), gone.clone()]),
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    run(&mut app, 3);
    let before = last_frame(&seen);

    reload(
        &mut app,
        &source,
        &heard,
        revision(Extras {
            unkeyed: Some(vec![kept.clone(), edited.clone(), new.clone()]),
            ..Default::default()
        }),
    );

    assert_eq!(
        frames_after(&seen, before),
        [vec![
            Heard::Left(ids_of(&[&chest, &gone])),
            Heard::Arrived(sorted(vec![edited.clone(), new.clone()])),
            Heard::Reloaded,
        ]]
    );
    assert_eq!(held(&mut app), sorted(vec![kept, edited, new]));
}

#[test]
fn unkeyed_deliveries_leave_at_the_swap_when_their_replacements_are_missing() {
    let spawn = marker(1, "spawn", in_region(0), "old");
    let mut files = revision(Extras {
        unkeyed: Some(vec![spawn.clone()]),
        chests: vec![OwnedParts::Unkeyed(b"old table".to_vec())],
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(files.clone());
    update_until(&mut app, "the first revision to be ready", |_| {
        heard.ready() == 1
    });
    let section = chest_sections(&mut app)[0];
    let before = last_frame(&seen);
    assert_eq!(held(&mut app), std::slice::from_ref(&spawn));
    edit_manifest(&mut files, |manifest| {
        for entry in sections(manifest) {
            match entry["kind"].as_str() {
                Some("bvw:markers") => entry["part"]["hash"] = "ab".repeat(32).into(),
                Some("mygame:chests") => entry["part"]["hash"] = "cd".repeat(32).into(),
                _ => {}
            }
        }
    });
    reload(&mut app, &source, &heard, files);
    assert_eq!(heard.errors().len(), 2);
    assert_eq!(
        frames_after(&seen, before),
        [vec![
            Heard::Left(vec![spawn.id()]),
            Heard::PartLeft(section, PartKey::Unkeyed),
            Heard::Reloaded,
        ]]
    );
    assert!(held(&mut app).is_empty());
}

#[test]
fn a_changed_region_part_keeps_its_old_markers_until_the_new_part_lands() {
    let kept = marker(1, "spawn", in_region(0), "kept");
    let chest = marker(2, "chest", in_region(0), "rope");
    let edited = marker(2, "chest", in_region(0), "lamp oil");
    let added = marker(3, "beacon", in_region(0), "new");
    let unlisted = marker(4, "trigger", in_region(1), "gone");
    let first = revision(Extras {
        regions: Some(vec![
            (region(0), vec![kept.clone(), chest.clone()]),
            (region(1), vec![unlisted.clone()]),
        ]),
        ..Default::default()
    });
    let second = revision(Extras {
        regions: Some(vec![(
            region(0),
            vec![kept.clone(), edited.clone(), added.clone()],
        )]),
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    let all = sorted(vec![kept.clone(), chest.clone(), unlisted.clone()]);
    update_until(&mut app, "the markers to arrive", |app| held(app) == all);
    run(&mut app, 3);
    let before = last_frame(&seen);

    let part = object_with(&second, &id_text(&added));
    source.hold(&part);
    reload(&mut app, &source, &heard, second);
    assert_eq!(
        frames_after(&seen, before),
        [vec![Heard::Left(ids_of(&[&unlisted])), Heard::Reloaded]],
        "only the unlisted part sends at the swap"
    );
    assert_eq!(held(&mut app), sorted(vec![kept.clone(), chest.clone()]));
    let swapped = last_frame(&seen);

    source.release(&part);
    update_until(&mut app, "the new part to land", |app| {
        held(app).contains(&added)
    });
    run(&mut app, 10);
    assert_eq!(
        frames_after(&seen, swapped),
        [vec![
            Heard::Left(ids_of(&[&chest])),
            Heard::Arrived(sorted(vec![edited.clone(), added.clone()])),
        ]]
    );
    assert_eq!(held(&mut app), sorted(vec![kept, edited, added]));
}

#[test]
fn a_marker_edited_across_two_changed_parts_leaves_and_arrives_once() {
    let across = VoxelRange::new(IVec3::new(20, 10, 5), IVec3::new(40, 12, 7));
    let gate = spanning(marker(1, "gate", IVec3::ZERO, "shut"), across);
    let edited = spanning(marker(1, "gate", IVec3::ZERO, "open"), across);
    let unchanged = spanning(marker(2, "fence", IVec3::ZERO, "low"), across);
    let parts = |gate: &MarkerRecord, note: &str| {
        Some(vec![
            (
                region(0),
                vec![
                    gate.clone(),
                    unchanged.clone(),
                    marker(3, "rock", in_region(0), note),
                ],
            ),
            (region(1), vec![gate.clone(), unchanged.clone()]),
        ])
    };
    let first = revision(Extras {
        regions: parts(&gate, "grey"),
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    update_until(&mut app, "the markers to arrive", |app| {
        held(app).len() == 3
    });
    run(&mut app, 3);
    let before = last_frame(&seen);

    reload(
        &mut app,
        &source,
        &heard,
        revision(Extras {
            regions: parts(&edited, "mossy"),
            ..Default::default()
        }),
    );
    update_until(&mut app, "the edited gate to show", |app| {
        held(app).contains(&edited)
            && held(app)
                .iter()
                .any(|m| m.other_fields()["mygame:note"] == "mossy")
    });
    run(&mut app, 10);

    let heard_now = heard_after(&seen, before);
    let left: Vec<Uuid> = heard_now
        .iter()
        .flat_map(|heard| match heard {
            Heard::Left(ids) => ids.clone(),
            _ => Vec::new(),
        })
        .collect();
    let arrived: Vec<MarkerRecord> = heard_now
        .iter()
        .flat_map(|heard| match heard {
            Heard::Arrived(markers) => markers.clone(),
            _ => Vec::new(),
        })
        .collect();
    let rock = marker(3, "rock", in_region(0), "mossy");
    assert_eq!(left, [gate.id(), rock.id()]);
    assert_eq!(sorted(arrived), sorted(vec![edited.clone(), rock.clone()]));
    let mismatched = heard.errors().into_iter().any(|error| {
        matches!(
            error.error,
            WorldFileProblem::Reported(report)
                if matches!(report.problem, ContentProblem::MismatchedMarkerCopies { .. })
        )
    });
    assert!(
        !mismatched,
        "an edited marker was reported as copies that differ"
    );
}

#[test]
fn a_changed_region_part_of_an_owners_kind_leaves_and_arrives_once_it_lands() {
    let first = revision(Extras {
        chests: vec![OwnedParts::Region(vec![
            (region(0), b"old chest".to_vec()),
            (region(1), b"same chest".to_vec()),
            (region(2), b"gone chest".to_vec()),
        ])],
        ..Default::default()
    });
    let second = revision(Extras {
        chests: vec![OwnedParts::Region(vec![
            (region(0), b"new chest".to_vec()),
            (region(1), b"same chest".to_vec()),
        ])],
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    update_until(&mut app, "the parts to arrive", |_| {
        heard_after(&seen, 0).len() == 3
    });
    run(&mut app, 3);
    let section = chest_sections(&mut app)[0];
    let before = last_frame(&seen);

    let part = object_with(&second, b"new chest");
    source.hold(&part);
    reload(&mut app, &source, &heard, second);
    assert_eq!(
        frames_after(&seen, before),
        [vec![
            Heard::PartLeft(section, PartKey::Region(region(2))),
            Heard::Reloaded
        ]]
    );
    let swapped = last_frame(&seen);

    source.release(&part);
    update_until(&mut app, "the new part to land", |_| {
        !heard_after(&seen, swapped).is_empty()
    });
    run(&mut app, 10);
    assert_eq!(
        frames_after(&seen, swapped),
        [vec![
            Heard::PartLeft(section, PartKey::Region(region(0))),
            Heard::PartArrived(
                section,
                PartKey::Region(region(0)),
                b"new chest".to_vec()
            ),
        ]]
    );
}

#[test]
fn unkeyed_parts_of_an_owners_kind_that_changed_or_went_leave_at_the_swap() {
    let first = revision(Extras {
        chests: vec![
            OwnedParts::Unkeyed(b"same table".to_vec()),
            OwnedParts::Unkeyed(b"old table".to_vec()),
            OwnedParts::Unkeyed(b"gone table".to_vec()),
        ],
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    run(&mut app, 3);
    let sections = chest_sections(&mut app);
    let before = last_frame(&seen);

    reload(
        &mut app,
        &source,
        &heard,
        revision(Extras {
            chests: vec![
                OwnedParts::Unkeyed(b"same table".to_vec()),
                OwnedParts::Unkeyed(b"new table".to_vec()),
            ],
            ..Default::default()
        }),
    );
    let mut frames = frames_after(&seen, before);
    for frame in &mut frames {
        frame.sort_by_key(|heard| format!("{heard:?}"));
    }
    assert_eq!(
        frames,
        [vec![
            Heard::PartArrived(sections[1], PartKey::Unkeyed, b"new table".to_vec()),
            Heard::PartLeft(sections[1], PartKey::Unkeyed),
            Heard::PartLeft(sections[2], PartKey::Unkeyed),
            Heard::Reloaded,
        ]]
    );
}

#[test]
fn name_keyed_parts_send_nothing_and_their_sections_show_the_new_hashes() {
    let named = |bytes: &[u8]| Extras {
        chests: vec![OwnedParts::Name(vec![("hall".into(), bytes.to_vec())])],
        ..Default::default()
    };
    let second = revision(named(b"new hall"));
    let (mut app, source, heard, seen) = loaded_recording(revision(named(b"old hall")));
    run(&mut app, 3);

    reload(&mut app, &source, &heard, second.clone());
    assert_eq!(heard_after(&seen, 0), [Heard::Reloaded]);
    let sections = keep_file(&mut app).sections().unwrap();
    let section = sections
        .iter()
        .find(|section| section.kind() == "mygame:chests")
        .unwrap();
    let hashes: Vec<String> = section
        .parts()
        .unwrap()
        .iter()
        .map(|part| part.hash().to_string())
        .collect();
    let path = object_with(&second, b"new hall");
    assert_eq!(
        hashes,
        [path["keep/objects/".len()..path.len() - 4].to_owned()]
    );
}

#[test]
fn a_manifest_replacing_the_first_load_sends_only_the_markers_that_changed() {
    let kept = marker(1, "spawn", in_region(0), "kept");
    let chest = marker(2, "chest", in_region(1), "rope");
    let edited = marker(2, "chest", in_region(1), "lamp oil");
    let gone = marker(3, "trigger", in_region(2), "gone");
    let first = revision(Extras {
        unkeyed: Some(vec![kept.clone(), chest.clone(), gone.clone()]),
        ..Default::default()
    });
    let index = voxel_index_path(&first);
    let (mut app, source) = app_serving::<Delivering, _>(first);
    let seen = record(&mut app);
    source.hold(&index);
    update_until(&mut app, "the unkeyed markers to arrive", |_| {
        !heard_after(&seen, 0).is_empty()
    });
    let before = last_frame(&seen);

    source.insert_world_file(
        "keep",
        revision(Extras {
            unkeyed: Some(vec![kept.clone(), edited.clone()]),
            ..Default::default()
        }),
    );
    keep_file(&mut app).reload();
    update_until(&mut app, "the edited chest to show", |app| {
        held(app).contains(&edited)
    });
    source.release(&index);
    until_ready::<Delivering>(&mut app, &STRIP_CHUNKS);
    run(&mut app, 10);

    assert_eq!(
        frames_after(&seen, before),
        [vec![
            Heard::Left(ids_of(&[&chest, &gone])),
            Heard::Arrived(vec![edited.clone()]),
        ]]
    );
    assert_eq!(held(&mut app), sorted(vec![kept, edited]));
}

#[test]
fn a_marker_moved_from_a_region_to_an_unkeyed_section_survives_reload() {
    let chest = marker(2, "chest", in_region(0), "rope");
    let edited = marker(2, "chest", in_region(0), "lamp oil");
    let first = revision(Extras {
        regions: Some(vec![(region(0), vec![chest.clone()])]),
        ..Default::default()
    });
    let second = revision(Extras {
        unkeyed: Some(vec![edited.clone()]),
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    update_until(&mut app, "the markers to arrive", |app| {
        held(app) == std::slice::from_ref(&chest)
    });
    let before = last_frame(&seen);
    reload(&mut app, &source, &heard, second);
    assert_eq!(
        frames_after(&seen, before),
        [vec![
            Heard::Left(vec![chest.id()]),
            Heard::Arrived(vec![edited.clone()]),
            Heard::Reloaded,
        ]]
    );
    assert_eq!(held(&mut app), [edited]);
}

#[test]
fn moving_one_marker_out_of_a_region_that_still_holds_others_keeps_both() {
    let chest = marker(2, "chest", in_region(0), "rope");
    let torch = marker(3, "torch", in_region(0), "lit");
    let changed = marker(3, "torch", in_region(0), "out");
    let first = revision(Extras {
        unkeyed: Some(vec![]),
        regions: Some(vec![(region(0), vec![chest.clone(), torch.clone()])]),
        ..Default::default()
    });
    let second = revision(Extras {
        unkeyed: Some(vec![chest.clone()]),
        regions: Some(vec![(region(0), vec![changed.clone()])]),
        ..Default::default()
    });
    let (mut app, source, heard, seen) = loaded_recording(first);
    update_until(&mut app, "both markers to arrive", |app| {
        held(app).len() == 2
    });
    let before = last_frame(&seen);
    let part = object_with(&second, &id_text(&torch));
    source.hold(&part);
    reload(&mut app, &source, &heard, second);
    assert_eq!(held(&mut app), [chest.clone(), torch.clone()]);
    assert_eq!(heard_after(&seen, before), [Heard::Reloaded]);

    let swapped = last_frame(&seen);
    source.release(&part);
    update_until(&mut app, "the replacement to land", |app| {
        held(app).contains(&changed)
    });
    assert_eq!(
        frames_after(&seen, swapped),
        [vec![
            Heard::Left(vec![torch.id()]),
            Heard::Arrived(vec![changed.clone()])
        ]]
    );
    assert_eq!(held(&mut app), [chest, changed]);
}
