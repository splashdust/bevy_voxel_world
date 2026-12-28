//! Tests of how a world file reads its fill hints
//!
//! Each test serves [`row`], a row of one-chunk regions, and observes which
//! parts the source was asked for, the chunk states, the voxels of the world,
//! the fill hints of the generator, and the messages.

use super::super::scripted_source::ReadFailure;
use super::*;
use crate::world_file::format::builder::{FillHintsContent, WrittenFiles};
use crate::world_file::format::manifest::{Manifest, SectionContent};
use crate::world_file::format::part_index::RegionIndex;
use crate::world_file::{PartKey, RegionKey};

/// The edge of the regions of [`row`], one chunk.
const ROW_EDGE: i32 = 32;

/// Returns the voxel of [`row`] at `position`. Region x = 0 has a floor of
/// stone below y = 8 and air above it, region x = 1 is all brass, and every
/// other region is all air.
fn row_voxel(position: IVec3) -> PaletteEntry {
    match position.div_euclid(IVec3::splat(ROW_EDGE)).x {
        0 if position.y < 8 => PaletteEntry::Material(STONE),
        0 => PaletteEntry::Air,
        1 => PaletteEntry::Material(BRASS),
        _ => PaletteEntry::Air,
    }
}

/// Builds a world file of four one-chunk regions along x, from x = -1 to
/// x = 2, of [`row_voxel`], with fill hints listing `hinted` unless it is
/// `None`.
///
/// Only the region at x = 0 is mixed. The regions at x = -1 and x = 2 are one
/// object, all air, and the region at x = 1 is all brass.
fn row_with(hints: Option<FillHintsContent>) -> WrittenFiles {
    builder::build(&WorldFileContent {
        region_edge: ROW_EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: (-1..=2).map(|x| IVec3::new(x, 0, 0)).collect(),
            voxel: Box::new(row_voxel),
        }),
        fill_hints: hints,
        ..Default::default()
    })
}

/// Builds the world file of [`row_with`], with fill hints of every listed
/// region.
fn row() -> WrittenFiles {
    row_with(Some(FillHintsContent {
        compression: Compression::Deflate,
        regions: None,
    }))
}

/// Returns the path of the part of the region at `region`, as the source
/// counts it.
fn region_part(files: &WrittenFiles, region: IVec3) -> String {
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
    let key = RegionKey {
        position: region,
        level: 0,
    };
    format!("keep/{}", index.get(&key).unwrap().part_path())
}

/// Returns the path of the hint table part of `files`, relative to its
/// directory.
fn hint_part(files: &WrittenFiles) -> String {
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let hints = manifest
        .sections()
        .iter()
        .find(|entry| entry.kind() == "bvw:fill-hints")
        .unwrap();
    let SectionContent::Unkeyed(part) = hints.content() else {
        panic!("the fill hints are unkeyed");
    };
    part.part_path()
}

/// The chunks along the row, which the lookups of the world read.
const ROW_CHUNKS: [IVec3; 4] = [
    IVec3::new(-1, 0, 0),
    IVec3::ZERO,
    IVec3::new(1, 0, 0),
    IVec3::new(2, 0, 0),
];

/// Runs an app over `files` until the chunks along the row are ready, and
/// returns the reads of the brass part and of the air part.
fn reads_of_uniform_parts(files: WrittenFiles) -> (App, ScriptedSource, usize, usize) {
    let brass = region_part(&files, IVec3::new(1, 0, 0));
    let air = region_part(&files, IVec3::new(2, 0, 0));
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    until_ready::<KeepWorld>(&mut app, &ROW_CHUNKS);
    for _ in 0..10 {
        app.update();
    }
    let (brass, air) = (source.reads(brass), source.reads(air));
    (app, source, brass, air)
}

#[test]
fn a_chunk_the_fill_hints_give_as_uniform_is_answered_from_its_hint_with_no_fetch() {
    let files = row();
    let mixed = region_part(&files, IVec3::ZERO);
    let (mut app, source, brass, air) = reads_of_uniform_parts(files);
    assert_eq!((brass, air), (0, 0));
    assert_eq!(source.reads(mixed), 1);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(40, 3, 3)),
        WorldVoxel::Solid(BRASS_INDEX)
    );
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(70, 3, 3)),
        WorldVoxel::Air
    );
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Solid(STONE_INDEX)
    );
}

#[test]
fn without_fill_hints_every_listed_region_a_lookup_reads_is_fetched() {
    let (_, _, brass, air) = reads_of_uniform_parts(row_with(None));
    assert_eq!((brass, air), (1, 1));
}

#[test]
fn stale_fill_hints_are_never_read() {
    let mut files = row();
    let hints = hint_part(&files);
    edit_manifest(&mut files, |manifest| {
        let entry = sections(manifest)
            .iter_mut()
            .find(|entry| entry["kind"] == "bvw:fill-hints")
            .unwrap();
        entry["sources"][0]["hash"] = Value::from(
            "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7",
        );
    });
    let (_, source, brass, air) = reads_of_uniform_parts(files);
    assert_eq!((brass, air), (1, 1));
    assert_eq!(source.reads(format!("keep/{hints}")), 0);
}

#[test]
fn fill_hints_that_fail_are_reported_and_the_file_loads_without_them() {
    let files = row();
    let hints = hint_part(&files);
    let brass = region_part(&files, IVec3::new(1, 0, 0));
    let (mut app, source) = {
        let (app, serving) = app_serving::<KeepWorld, _>(files);
        serving.fail(format!("keep/{hints}"), ReadFailure::NotFound);
        (app, serving)
    };
    let errors = record_errors(&mut app);
    until_ready::<KeepWorld>(&mut app, &ROW_CHUNKS);
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
    assert_eq!(source.reads(brass), 1);
    let errors = errors.lock().unwrap();
    let [error] = errors.as_slice() else {
        panic!("one error, not {errors:?}");
    };
    let WorldFileProblem::ObjectFailed(failure) = &error.error else {
        panic!("an object failure, not {:?}", error.error);
    };
    assert_eq!(
        (failure.section, failure.key.as_ref(), failure.permanent),
        (Some(3), Some(&PartKey::Unkeyed), true)
    );
}

#[test]
fn a_hint_table_listing_a_region_twice_fails_and_is_reported() {
    let mut files = row();
    let old = hint_part(&files);
    // One region at [0, 0, 0], listed twice, each with one mixed chunk.
    let table = vec![0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let hash = ObjectHash::of(&table);
    files.remove(&old);
    files.insert(format!("objects/{hash}.bin"), table);
    edit_manifest(&mut files, |manifest| {
        let entry = sections(manifest)
            .iter_mut()
            .find(|entry| entry["kind"] == "bvw:fill-hints")
            .unwrap();
        entry["compression"] = Value::from("none");
        entry["part"] = serde_json::json!({ "hash": hash.to_string(), "size": 9 });
    });
    let brass = region_part(&files, IVec3::new(1, 0, 0));
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    let errors = record_errors(&mut app);
    until_ready::<KeepWorld>(&mut app, &ROW_CHUNKS);
    assert_eq!(source.reads(brass), 1);
    let errors = errors.lock().unwrap();
    assert!(
        matches!(
            errors.as_slice(),
            [WorldFileError {
                error: WorldFileProblem::ObjectFailed(failure),
                ..
            }] if failure.section == Some(3) && failure.permanent
        ),
        "{errors:?}"
    );
}

#[test]
fn chunks_wait_for_the_fill_hints_and_start_once_they_are_in() {
    let files = row();
    let hints = format!("keep/{}", hint_part(&files));
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    source.hold(&hints);
    let seen = record_ready(&mut app);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        chunk_status_of::<KeepWorld>(&mut app, ChunkKey::new(IVec3::ZERO, 0)),
        Some(ChunkStatus::Pending)
    );
    assert_eq!(state_of(&mut app), WorldFileState::Loading);
    assert!(seen.lock().unwrap().is_empty());

    source.release(&hints);
    until_ready::<KeepWorld>(&mut app, &ROW_CHUNKS);
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[test]
fn a_listed_region_the_table_lacks_has_no_hint_and_is_fetched() {
    let files = row_with(Some(FillHintsContent {
        compression: Compression::None,
        regions: Some(vec![IVec3::new(-1, 0, 0), IVec3::ZERO, IVec3::new(2, 0, 0)]),
    }));
    let (_, _, brass, air) = reads_of_uniform_parts(files);
    assert_eq!((brass, air), (1, 0));
}

#[test]
fn a_region_the_table_lists_and_the_voxels_do_not_is_ignored() {
    let files = builder::build(&WorldFileContent {
        region_edge: ROW_EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(|position| match position.div_euclid(IVec3::splat(32)) {
                IVec3::ZERO => row_voxel(position),
                _ => PaletteEntry::Material(BRASS),
            }),
        }),
        fill_hints: Some(FillHintsContent {
            compression: Compression::None,
            regions: Some(vec![IVec3::ZERO, IVec3::new(0, 0, 1)]),
        }),
        ..Default::default()
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::new(0, 0, 1)]);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 40)),
        WorldVoxel::Unset
    );
}

/// Returns the fill hint that `generator` gives `key`.
fn hint_at(
    generator: &WorldFileGenerator<u8>,
    position: IVec3,
    level: u8,
) -> FillHint<u8> {
    generator.fill_hint(ChunkKey::new(position, level))
}

/// Builds a world file of one region of edge 256 at the origin, eight chunks
/// on each side, all air but for a stone voxel in the chunk at `(7, 7, 7)`,
/// with fill hints unless `hints` is false. Returns an app serving it, and a
/// generator of it, attached and answering.
fn wide_air_region(hints: bool) -> (App, WorldFileGenerator<u8>) {
    let files = builder::build(&WorldFileContent {
        region_edge: 256,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(|position| {
                if position == IVec3::splat(230) {
                    PaletteEntry::Material(STONE)
                } else {
                    PaletteEntry::Air
                }
            }),
        }),
        fill_hints: hints.then_some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        ..Default::default()
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    app.update();
    let mut generator = keep_generator();
    generator.attach(app.world_mut());
    update_until(&mut app, "the world file to be ready", |_| {
        generator.world_file().unwrap().state() == WorldFileState::Ready
    });
    (app, generator)
}

const AIR: FillHint<u8> = FillHint::Uniform(WorldVoxel::Air);
const UNSET: FillHint<u8> = FillHint::Uniform(WorldVoxel::Unset);

#[test]
fn a_chunk_is_hinted_uniform_only_when_it_and_the_chunks_beside_it_are_that_voxel() {
    let (_app, generator) = wide_air_region(true);
    let hints = [
        hint_at(&generator, IVec3::splat(3), 0),
        hint_at(&generator, IVec3::new(0, 3, 3), 0),
        hint_at(&generator, IVec3::new(8, 3, 3), 0),
        hint_at(&generator, IVec3::new(9, 3, 3), 0),
        hint_at(&generator, IVec3::splat(7), 0),
        hint_at(&generator, IVec3::splat(6), 0),
    ];
    assert_eq!(
        hints,
        [
            AIR,
            FillHint::Unknown,
            FillHint::Unknown,
            UNSET,
            FillHint::Unknown,
            FillHint::Unknown
        ]
    );
}

#[test]
fn a_coarse_chunk_is_uniform_only_when_every_level_0_chunk_under_it_is_counting_unlisted_ones_unset(
) {
    let (_app, generator) = wide_air_region(true);
    let hints = [
        // Over level-0 chunks 0 to 6, all air.
        hint_at(&generator, IVec3::splat(2), 1),
        // Beside the chunk holding the stone voxel.
        hint_at(&generator, IVec3::splat(4), 1),
        // Beside unlisted regions.
        hint_at(&generator, IVec3::ZERO, 1),
        // The whole region, beside unlisted regions.
        hint_at(&generator, IVec3::ZERO, 3),
        // Over the region and unlisted regions at once.
        hint_at(&generator, IVec3::ZERO, 4),
        // Over and beside unlisted regions only.
        hint_at(&generator, IVec3::new(16, 0, 0), 3),
        hint_at(&generator, IVec3::new(32, 0, 0), 4),
        hint_at(&generator, IVec3::new(8, 0, 0), 3),
    ];
    assert_eq!(
        hints,
        [
            AIR,
            FillHint::Unknown,
            FillHint::Unknown,
            FillHint::Unknown,
            FillHint::Unknown,
            UNSET,
            UNSET,
            FillHint::Unknown,
        ]
    );
}

#[test]
fn a_coarse_key_whose_chunks_are_all_hinted_is_answered_from_the_hints() {
    let (_app, generator) = wide_air_region(true);
    let key = ChunkKey::new(IVec3::splat(2), 1);
    let ChunkAnswer::Voxels(mut lookup) = generator.chunk(key) else {
        panic!("the key is answered");
    };
    assert_eq!(lookup(IVec3::splat(100)), WorldVoxel::Air);
}

#[test]
fn without_fill_hints_listed_chunks_have_no_hint_and_unlisted_ones_are_unset() {
    let (_app, generator) = wide_air_region(false);
    let hints = [
        hint_at(&generator, IVec3::splat(3), 0),
        hint_at(&generator, IVec3::splat(2), 1),
        hint_at(&generator, IVec3::new(9, 3, 3), 0),
        hint_at(&generator, IVec3::new(16, 0, 0), 3),
    ];
    assert_eq!(hints, [FillHint::Unknown, FillHint::Unknown, UNSET, UNSET]);
}
