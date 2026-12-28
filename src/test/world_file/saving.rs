//! Tests of saved edits over a world file
//!
//! A game saves the edits of a world over a world file with the edits
//! recipe, and records the identity of the file beside them. These tests
//! load such a save into a world over another revision of the file, before
//! the file has opened, and observe the published chunks, the edits of the
//! world and the messages of the file.

use std::sync::{Arc, Mutex};

use super::*;
use crate::test::{chunk_data, update_until};

/// The voxels the save changes, in the chunk at the origin, and what each
/// becomes.
const EDITS: [(IVec3, WorldVoxel); 2] = [
    (IVec3::new(3, 3, 3), WorldVoxel::Air),
    (IVec3::new(20, 31, 31), WorldVoxel::Solid(BRASS_INDEX)),
];

/// Returns the full delta of the chunk at the origin after [`EDITS`], made in
/// a world over the `paletted-none` fixture, with the identity of that file.
fn saved_over_paletted_none() -> (EditDelta<u8>, WorldFileIdentity) {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<KeepWorld>| {
            for (position, voxel) in EDITS {
                voxel_world.set_voxel(position, voxel);
            }
        })
        .unwrap();
    app.update();
    app.world_mut()
        .run_system_once(
            |voxel_world: VoxelWorld<KeepWorld>, files: WorldFiles<u8>| {
                let identity = files.get("bvw-test://keep").unwrap().identity().unwrap();
                (voxel_world.full_delta(IVec3::ZERO), identity)
            },
        )
        .unwrap()
}

#[test]
fn edits_applied_before_the_world_file_opens_show_from_the_first_chunk_over_any_revision()
{
    let (delta, saved_identity) = saved_over_paletted_none();
    let saved_seq = delta.seq;
    for (position, voxel) in EDITS {
        assert_ne!(keep_voxel_bound(position), voxel, "an edit at {position}");
    }

    // The world loads the save over the `paletted-deflate` fixture, which
    // holds the same voxels under another identity. Its manifest is held,
    // so the file hasn't opened when the save is applied.
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-deflate"));
    source.hold("keep/manifest.json");
    let applied = Arc::new(Mutex::new(None));
    let record = applied.clone();
    app.add_systems(
        Startup,
        move |mut voxel_world: VoxelWorld<KeepWorld>, files: WorldFiles<u8>| {
            let opened = files
                .get("bvw-test://keep")
                .and_then(|file| file.identity())
                .is_some();
            *record.lock().unwrap() =
                Some((opened, voxel_world.apply_delta(delta.clone())));
        },
    );
    let errors = Arc::new(Mutex::new(Vec::new()));
    let heard = errors.clone();
    app.add_systems(
        Update,
        move |mut messages: MessageReader<WorldFileError>| {
            heard.lock().unwrap().extend(messages.read().cloned());
        },
    );

    for _ in 0..10 {
        app.update();
    }
    assert_eq!(*applied.lock().unwrap(), Some((false, Ok(()))));
    assert!(chunk_data::<KeepWorld>(&mut app, IVec3::ZERO).is_none());

    source.release("keep/manifest.json");
    update_until(&mut app, "the chunk at the origin to publish", |app| {
        chunk_data::<KeepWorld>(app, IVec3::ZERO).is_some()
    });
    let first = chunk_data::<KeepWorld>(&mut app, IVec3::ZERO).unwrap();
    for (position, voxel) in EDITS {
        assert_eq!(
            first.get_voxel_at_world_position(position),
            Some(voxel),
            "the first published chunk at {position}"
        );
    }

    let identity = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("bvw-test://keep").unwrap().identity()
        })
        .unwrap();
    assert_ne!(identity, Some(saved_identity));
    let edited = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<KeepWorld>| voxel_world.edited_chunks())
        .unwrap();
    assert_eq!(edited, vec![(IVec3::ZERO, saved_seq)]);
    assert!(errors.lock().unwrap().is_empty());
}
