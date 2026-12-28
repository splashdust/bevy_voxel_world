//! Tests of how a world file answers coarse chunks
//!
//! Each test serves a world file of [`far_voxel`] over a slab of level-0
//! regions to a world whose chunks are all at LOD level 2, and observes the
//! data of the coarse chunks, the parts the source was asked for, and the
//! warnings logged. The files differ only in their coarse copies: at levels
//! 1 and 2, at level 1 alone, stale, or none.

use std::marker::PhantomData;
use std::sync::OnceLock;

use super::*;
use crate::world_file::format::builder::{
    CoarseVoxelsContent, FillHintsContent, WrittenFiles,
};
use crate::world_file::format::manifest::{Manifest, SectionContent};
use crate::world_file::format::part_index::RegionIndex;

/// The LOD level of every chunk of a [`FarWorld`].
const FAR_LEVEL: LodLevel = 2;

/// The edge of the regions of the far files: two chunks.
const FAR_EDGE: i32 = 64;

/// Returns whether the level-0 region at `region` is listed: a slab of four
/// by four regions at y = 0, from -128 to 128 along x and z.
fn far_listed(region: IVec3) -> bool {
    region.y == 0 && (-2..=1).contains(&region.x) && (-2..=1).contains(&region.z)
}

/// Returns the authored voxel of the far files at `position`. The far files
/// hold ground of stone whose height changes from one voxel to the next, so
/// each level samples different heights, with columns of brass, under air.
fn far_voxel(position: IVec3) -> PaletteEntry {
    let IVec3 { x, y, z } = position;
    let ground = 12 + 3 * x.rem_euclid(7) + 2 * z.rem_euclid(5) + x.div_euclid(32);
    if x.rem_euclid(9) == 3 && z.rem_euclid(11) == 4 && y < 50 {
        PaletteEntry::Material(BRASS)
    } else if y < ground {
        PaletteEntry::Material(STONE)
    } else {
        PaletteEntry::Air
    }
}

/// Builds the far file with coarse copies at `levels`, or with none for an
/// empty list, and with fill hints.
fn far_file(levels: &[u8]) -> WrittenFiles {
    let regions = (-2..=1)
        .flat_map(|z| (-2..=1).map(move |x| IVec3::new(x, 0, z)))
        .collect();
    builder::build(&WorldFileContent {
        region_edge: FAR_EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions,
            voxel: Box::new(far_voxel),
        }),
        fill_hints: Some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        coarse_voxels: (!levels.is_empty()).then(|| CoarseVoxelsContent {
            compression: Compression::Deflate,
            levels: levels.to_vec(),
        }),
        ..Default::default()
    })
}

/// Returns the far file with coarse copies at levels 1 and 2, built once.
fn far_file_with_copies() -> WrittenFiles {
    static FILES: OnceLock<WrittenFiles> = OnceLock::new();
    FILES.get_or_init(|| far_file(&[1, 2])).clone()
}

/// Returns the far file with coarse copies at levels 1 and 2, made stale by a
/// source hash that isn't the section hash of its voxels.
fn far_file_with_stale_copies() -> WrittenFiles {
    let mut files = far_file_with_copies();
    edit_manifest(&mut files, |manifest| {
        let entry = sections(manifest)
            .iter_mut()
            .find(|entry| entry["kind"] == "bvw:coarse-voxels")
            .unwrap();
        entry["sources"][0]["hash"] = Value::from(
            "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7",
        );
    });
    files
}

/// Returns the far file with no coarse copies, built once.
fn far_file_without_copies() -> WrittenFiles {
    static FILES: OnceLock<WrittenFiles> = OnceLock::new();
    FILES.get_or_init(|| far_file(&[])).clone()
}

/// What a [`FarWorld`] reads: a world file at a path of its own, or the
/// voxels of the far files straight from [`far_voxel`].
trait FarSource: Send + Sync + 'static {
    /// The name of the world file in the scripted source.
    const NAME: &'static str;
    /// Whether the chunks sample every other voxel at level 2, twice as
    /// densely as by default.
    const DENSE: bool = false;
    /// Whether the world reads [`far_voxel`] through `generator_fn` instead
    /// of the world file.
    const REFERENCE: bool = false;
}

macro_rules! far_source {
    ($name:ident, $file:literal $(, $constant:ident)*) => {
        struct $name;
        impl FarSource for $name {
            const NAME: &'static str = $file;
            $(const $constant: bool = true;)*
        }
    };
}

far_source!(WithCopies, "far-2");
far_source!(WithLevel1, "far-1");
far_source!(WithStaleCopies, "far-stale");
far_source!(WithoutCopies, "far-0");
far_source!(Reference, "far-reference", REFERENCE);
far_source!(DenseWithCopies, "far-dense", DENSE);
far_source!(DenseReference, "far-dense-reference", DENSE, REFERENCE);
far_source!(WarnedStale, "far-warned-stale");
far_source!(WarnedFresh, "far-warned-fresh");
far_source!(WarnedLacking, "far-warned-lacking");
far_source!(WithoutRegion, "far-without-region");
far_source!(Returning, "far-returning");
far_source!(Described, "far-described");
far_source!(SharingKeep, "keep");

/// A world whose chunks are all at level [`FAR_LEVEL`], streamed eight chunks
/// around the camera, over the world file `bvw-test://` + `F::NAME`.
#[derive(Resource)]
struct FarWorld<F: FarSource>(PhantomData<F>);

impl<F: FarSource> Clone for FarWorld<F> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<F: FarSource> Default for FarWorld<F> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Returns the voxel that the far files hold at `position`, bound as
/// [`KeepWorld`] binds, and unset outside the listed regions.
fn far_voxel_bound(position: IVec3) -> WorldVoxel {
    if !far_listed(position.div_euclid(IVec3::splat(FAR_EDGE))) {
        return WorldVoxel::Unset;
    }
    match far_voxel(position) {
        PaletteEntry::Air => WorldVoxel::Air,
        PaletteEntry::Material(STONE) => WorldVoxel::Solid(STONE_INDEX),
        PaletteEntry::Material(BRASS) => WorldVoxel::Solid(BRASS_INDEX),
        other => panic!("the far files hold no {other:?}"),
    }
}

impl<F: FarSource> VoxelWorldConfig for FarWorld<F> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        8
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn chunk_lod(&self, _: IVec3, _: Option<LodLevel>, _: Vec3) -> LodLevel {
        FAR_LEVEL
    }

    fn chunk_data_shape(&self, lod_level: LodLevel) -> UVec3 {
        if F::DENSE && lod_level == FAR_LEVEL {
            UVec3::splat(66)
        } else {
            UVec3::splat(34)
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        let file =
            WorldFileGenerator::new(format!("bvw-test://{}", F::NAME), |material| {
                match material.name() {
                    "stone" => Some(STONE_INDEX),
                    "brass" => Some(BRASS_INDEX),
                    _ => None,
                }
            });
        let reference = generator_fn(|_key| {
            |position: IVec3| {
                // A chunk that samples more densely than level 2 reads the
                // sample at its position rounded down to a multiple of 4.
                let sampled = if F::DENSE {
                    position.div_euclid(IVec3::splat(4)) * 4
                } else {
                    position
                };
                far_voxel_bound(sampled)
            }
        });
        let generator: Box<dyn VoxelWorldGenerator<u8>> = if F::REFERENCE {
            Box::new(reference)
        } else {
            Box::new(file)
        };
        generator
    }
}

/// The level-2 chunks over the slab, which every test waits for.
const FAR_KEYS: [IVec3; 4] = [
    IVec3::new(-4, 0, -4),
    IVec3::new(0, 0, -4),
    IVec3::new(-4, 0, 0),
    IVec3::ZERO,
];

/// Returns an app of `FarWorld<F>` reading `files` as `bvw-test://` +
/// `F::NAME`, run until the chunks at [`FAR_KEYS`] are ready, and the source
/// serving it.
fn far_app<F: FarSource>(files: WrittenFiles) -> (App, ScriptedSource) {
    let source = ScriptedSource::default();
    source.insert_world_file(F::NAME, files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<FarWorld<F>>::minimal(),
    ))
    .add_systems(Startup, spawn_camera::<FarWorld<F>>);
    update_until(&mut app, "the far chunks to be ready", |app| {
        FAR_KEYS.iter().all(|&position| {
            chunk_status_of::<FarWorld<F>>(app, ChunkKey::new(position, FAR_LEVEL))
                == Some(ChunkStatus::Ready)
        })
    });
    (app, source)
}

/// Returns the data voxels of each chunk at [`FAR_KEYS`], in data order.
fn far_chunks<F: FarSource>(app: &mut App) -> Vec<Vec<WorldVoxel>> {
    FAR_KEYS
        .iter()
        .map(|&position| {
            let key = ChunkKey::new(position, FAR_LEVEL);
            let data = app
                .world_mut()
                .run_system_once(move |world: VoxelWorld<FarWorld<F>>| {
                    world.get_chunk_data(key)
                })
                .unwrap()
                .unwrap();
            let shape = data.data_shape();
            (0..shape.z)
                .flat_map(|z| {
                    (0..shape.y)
                        .flat_map(move |y| (0..shape.x).map(move |x| UVec3::new(x, y, z)))
                })
                .map(|voxel| data.get_voxel(voxel))
                .collect()
        })
        .collect()
}

/// Returns the data of the far chunks of a world over `files`.
fn far_chunks_over<F: FarSource>(files: WrittenFiles) -> Vec<Vec<WorldVoxel>> {
    let (mut app, _) = far_app::<F>(files);
    far_chunks::<F>(&mut app)
}

#[test]
fn a_coarse_chunk_equals_one_generated_from_the_level_0_data_of_the_same_file() {
    let reference = far_chunks_over::<Reference>(WrittenFiles::new());
    assert!(
        reference
            .iter()
            .flatten()
            .any(|voxel| *voxel == WorldVoxel::Solid(BRASS_INDEX)),
        "the chunks sample the brass columns"
    );
    let read = [
        (
            "coarse copies at the level of the chunks",
            far_chunks_over::<WithCopies>(far_file_with_copies()),
        ),
        (
            "coarse copies a level finer",
            far_chunks_over::<WithLevel1>(far_file(&[1])),
        ),
        (
            "stale coarse copies",
            far_chunks_over::<WithStaleCopies>(far_file_with_stale_copies()),
        ),
        (
            "no coarse copies",
            far_chunks_over::<WithoutCopies>(far_file_without_copies()),
        ),
    ];
    for (what, chunks) in read {
        assert!(chunks == reference, "the chunks read with {what}");
    }
}

#[test]
fn a_chunk_that_samples_more_densely_than_its_coarse_copy_repeats_its_samples() {
    let reference = far_chunks_over::<DenseReference>(WrittenFiles::new());
    let read = far_chunks_over::<DenseWithCopies>(far_file_with_copies());
    assert!(read == reference);
}

/// Counts how many times the source was asked for a region part of the voxels
/// or of the coarse copies of `files`, served as `name`.
fn region_reads(source: &ScriptedSource, name: &str, files: &WrittenFiles) -> usize {
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    manifest
        .sections()
        .iter()
        .filter(|entry| matches!(entry.kind(), "bvw:voxels" | "bvw:coarse-voxels"))
        .flat_map(|entry| {
            let SectionContent::Keyed { index, .. } = entry.content() else {
                panic!("the voxels are keyed");
            };
            RegionIndex::parse(&files[&index.index_path()])
                .unwrap()
                .parts()
                .map(|(_, part)| part)
                .collect::<Vec<_>>()
        })
        .map(|part| source.reads(format!("{name}/{}", part.part_path())))
        .sum()
}

#[test]
fn with_coarse_copies_the_far_chunks_arrive_in_far_fewer_fetches() {
    let with = far_file_with_copies();
    let (_app, source) = far_app::<WithCopies>(with.clone());
    let with_copies = region_reads(&source, WithCopies::NAME, &with);

    let without = far_file_without_copies();
    let (_app, source) = far_app::<WithoutCopies>(without.clone());
    let without_copies = region_reads(&source, WithoutCopies::NAME, &without);

    // The four level-2 regions of 256 voxels cover the slab, which holds
    // sixteen level-0 regions.
    assert_eq!((with_copies, without_copies), (4, 16));
}

#[test]
fn stale_coarse_copies_and_fresh_ones_lacking_a_wanted_level_log_one_warning_and_complete_ones_none(
) {
    crate::test::warnings::warnings();
    let (mut app, _) = far_app::<WarnedStale>(far_file_with_stale_copies());
    for _ in 0..20 {
        app.update();
    }
    let (mut app, _) = far_app::<WarnedFresh>(far_file_with_copies());
    for _ in 0..20 {
        app.update();
    }
    let (mut app, _) = far_app::<WarnedLacking>(far_file(&[1]));
    for _ in 0..20 {
        app.update();
    }
    let coarse_warnings = |path: &str| {
        crate::test::warnings::warnings()
            .lock()
            .unwrap()
            .iter()
            .filter(|message| message.contains(path) && message.contains("coarse"))
            .count()
    };
    assert_eq!(coarse_warnings("bvw-test://far-warned-stale"), 1);
    assert_eq!(coarse_warnings("bvw-test://far-warned-fresh"), 0);
    assert_eq!(coarse_warnings("bvw-test://far-warned-lacking"), 1);
}

#[test]
fn a_region_the_coarse_copies_do_not_list_is_unauthored_and_never_fetched() {
    let mut files = far_file_with_copies();
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let entry = sections(&mut manifest)
        .iter_mut()
        .find(|entry| entry["kind"] == "bvw:coarse-voxels")
        .unwrap();
    let old = format!("objects/{}.json", entry["index"]["hash"].as_str().unwrap());
    let mut index: Value = serde_json::from_slice(&files[&old]).unwrap();
    index["parts"].as_array_mut().unwrap().retain(|part| {
        !(part["level"] == 2 && part["region"] == serde_json::json!([0, 0, 0]))
    });
    let bytes = serde_json::to_vec(&index).unwrap();
    let hash = ObjectHash::of(&bytes);
    entry["index"]["hash"] = Value::from(hash.to_string());
    entry["index"]["size"] = Value::from(bytes.len());
    files.insert(format!("objects/{hash}.json"), bytes);
    files.insert(
        "manifest.json".into(),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    );

    let (mut app, source) = far_app::<WithoutRegion>(files.clone());
    let key = ChunkKey::new(IVec3::ZERO, FAR_LEVEL);
    let data = app
        .world_mut()
        .run_system_once(move |world: VoxelWorld<FarWorld<WithoutRegion>>| {
            world.get_chunk_data(key)
        })
        .unwrap()
        .unwrap();
    // The data voxel at (5, 1, 5) is the voxel at (16, 0, 16), on the
    // ground of the region the copies leave out.
    assert_eq!(data.get_voxel(UVec3::new(5, 1, 5)), WorldVoxel::Unset);
    assert_eq!(region_reads(&source, WithoutRegion::NAME, &files), 3);
}

#[test]
fn a_coarse_region_stays_while_the_reach_reaches_it_and_is_fetched_again_after_the_camera_returns(
) {
    let files = far_file_with_copies();
    let (mut app, source) = far_app::<Returning>(files.clone());
    for _ in 0..30 {
        app.update();
    }
    // A new generator of the same path shares the loaded file, so
    // regenerating reads the coarse regions again with no fetch.
    crate::test::regenerate_from_config::<FarWorld<Returning>>(&mut app);
    let ready = |app: &mut App| {
        FAR_KEYS.iter().all(|&position| {
            chunk_status_of::<FarWorld<Returning>>(
                app,
                ChunkKey::new(position, FAR_LEVEL),
            ) == Some(ChunkStatus::Ready)
        })
    };
    update_until(&mut app, "the far chunks to be ready again", ready);
    assert_eq!(region_reads(&source, Returning::NAME, &files), 4);

    let camera = Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
    crate::test::move_cameras::<FarWorld<Returning>>(
        &mut app,
        Transform::from_xyz(100_000.0, 10.0, 0.0),
    );
    update_until(&mut app, "the far chunks to despawn", |app| {
        chunk_status_of::<FarWorld<Returning>>(app, ChunkKey::new(IVec3::ZERO, FAR_LEVEL))
            .is_none()
    });
    for _ in 0..10 {
        app.update();
    }
    crate::test::move_cameras::<FarWorld<Returning>>(&mut app, camera);
    update_until(
        &mut app,
        "the far chunks to be ready after returning",
        ready,
    );
    assert_eq!(region_reads(&source, Returning::NAME, &files), 8);
}

#[test]
fn sections_lists_the_coarse_parts_and_read_part_reads_one_without_fetching_the_index_again(
) {
    let files = far_file_with_copies();
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let coarse = manifest
        .sections()
        .iter()
        .find(|entry| entry.kind() == "bvw:coarse-voxels")
        .unwrap();
    let SectionContent::Keyed { index, .. } = coarse.content() else {
        panic!("the coarse copies are keyed");
    };
    let listed = RegionIndex::parse(&files[&index.index_path()]).unwrap();
    let (id, index_path) = (coarse.id(), index.index_path());
    let (mut app, source) = far_app::<Described>(files.clone());
    let path = "bvw-test://far-described";

    let parts = app
        .world_mut()
        .run_system_once(move |files: WorldFiles<u8>| {
            let sections = files.get(path).unwrap().sections().unwrap();
            let coarse = sections.iter().find(|section| section.id() == id).unwrap();
            coarse.parts().map(|parts| {
                parts
                    .iter()
                    .map(|part| part.key().clone())
                    .collect::<Vec<_>>()
            })
        })
        .unwrap()
        .expect("the coarse index is in");
    assert_eq!(parts.len(), listed.parts().len());

    let key = parts[0].clone();
    let read = app
        .world_mut()
        .run_system_once(move |files: WorldFiles<u8>| {
            files.get(path).unwrap().read_part(id, key.clone())
        })
        .unwrap();
    let mut read = Box::pin(read);
    let mut answer = None;
    update_until(&mut app, "the coarse part to be read", |_| {
        answer = bevy::tasks::futures::check_ready(&mut read);
        answer.is_some()
    });
    assert!(answer.unwrap().is_ok());
    let name = Described::NAME;
    assert_eq!(source.reads(format!("{name}/{index_path}")), 1);
}

/// Returns the path of the part index of the coarse copies in `files`, served
/// as `keep`, as the source counts it.
fn coarse_index_path(files: &WrittenFiles) -> String {
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let coarse = manifest
        .sections()
        .iter()
        .find(|entry| entry.kind() == "bvw:coarse-voxels")
        .unwrap();
    let SectionContent::Keyed { index, .. } = coarse.content() else {
        panic!("the coarse copies are keyed");
    };
    format!("keep/{}", index.index_path())
}

#[test]
fn level_0_chunks_and_the_bounds_do_not_wait_for_the_index_of_the_coarse_copies() {
    let files = far_file_with_copies();
    let held = coarse_index_path(&files);
    let identity = WorldFileIdentity::of(&files["manifest.json"]);
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    source.hold(&held);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<KeepWorld>::minimal(),
    ))
    .add_systems(Startup, spawn_camera::<KeepWorld>);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::new(-1, 0, -1)]);

    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();
    assert_eq!(file.state(), WorldFileState::Loading);
    assert_eq!(file.identity(), Some(identity));
    assert_eq!(
        file.bounds(),
        Some(VoxelRange::new(
            IVec3::new(-128, 0, -128),
            IVec3::new(128, 64, 128)
        ))
    );

    source.release(&held);
    update_until(&mut app, "the world file to be ready", |_| {
        file.state() == WorldFileState::Ready
    });
}

/// Builds a region part of edge 32 whose stored bytes read as one paletted
/// part uncompressed, and as another once inflated.
///
/// The bytes open with a final stored DEFLATE block of 255 bytes, whose
/// header `01 ff 00 00 ff` is also the offset 65281 of the one chunk of the
/// part read uncompressed. Inflated, the block is a part whose chunk is all
/// brass. Uncompressed, the chunk at offset 65281 is all stone.
fn twin_reading_part() -> Vec<u8> {
    let mut part = vec![0x01, 0xff, 0x00, 0x00, 0xff];
    let mut inflated = vec![0x04, 0x00, 0x00, 0x00, 0x01, 0xae, 0x02];
    inflated.resize(255, 0);
    part.extend(inflated);
    part.resize(65281, 0);
    part.extend([0x01, 0x02]);
    part
}

/// Builds a world file of region edge 32 that lists [`twin_reading_part`]
/// twice: as the level-0 region at the origin of its voxels, uncompressed,
/// and as the level-2 region at the origin of fresh coarse copies, compressed
/// with DEFLATE.
fn twin_reading_file() -> WrittenFiles {
    let mut files = builder::build(&WorldFileContent {
        region_edge: 32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        ..Default::default()
    });
    let part = twin_reading_part();
    let hash = ObjectHash::of(&part);
    files.insert(format!("objects/{hash}.bin"), part.clone());
    let mut index = |level: u8| {
        let bytes = format!(
            r#"{{"parts":[{{"region":[0,0,0],"level":{level},"hash":"{hash}","size":{}}}]}}"#,
            part.len()
        )
        .into_bytes();
        let index = serde_json::json!({
            "layout": "flat",
            "hash": ObjectHash::of(&bytes).to_string(),
            "size": bytes.len(),
        });
        files.insert(format!("objects/{}.json", ObjectHash::of(&bytes)), bytes);
        index
    };
    let (voxels_index, coarse_index) = (index(0), index(2));
    edit_manifest(&mut files, |manifest| {
        let voxels = serde_json::json!({
            "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted",
            "compression": "none", "required": true, "keys": "region",
            "index": voxels_index,
        });
        let source =
            crate::world_file::format::section_hash::of(voxels.as_object().unwrap());
        let coarse = serde_json::json!({
            "id": 3, "kind": "bvw:coarse-voxels", "encoding": "bvw:paletted",
            "compression": "deflate", "required": false,
            "attributes": { "levels": [2] },
            "sources": [{ "section": 2, "hash": source.to_string() }],
            "keys": "region", "index": coarse_index,
        });
        sections(manifest).extend([voxels, coarse]);
    });
    files
}

/// Checks that the far chunk reads the voxels rather than the coarse copies,
/// since the copies share their object with the voxels under another
/// compression.
#[test]
fn an_object_the_voxels_and_the_coarse_copies_list_under_different_compressions_reads_as_the_voxels_store_it(
) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", twin_reading_file());
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<KeepWorld>::minimal(),
        VoxelWorldPlugin::<FarWorld<SharingKeep>>::minimal(),
    ))
    .add_systems(
        Startup,
        (
            spawn_camera::<KeepWorld>,
            spawn_camera::<FarWorld<SharingKeep>>,
        ),
    );
    let (near, far) = (ChunkKey::new(IVec3::ZERO, 0), ChunkKey::new(IVec3::ZERO, 2));
    update_until(&mut app, "both chunks at the origin to be ready", |app| {
        chunk_status_of::<KeepWorld>(app, near) == Some(ChunkStatus::Ready)
            && chunk_status_of::<FarWorld<SharingKeep>>(app, far)
                == Some(ChunkStatus::Ready)
    });

    let inside = IVec3::new(8, 8, 8);
    let near_voxel = app
        .world_mut()
        .run_system_once(move |world: VoxelWorld<KeepWorld>| {
            world
                .get_chunk_data(near)?
                .get_voxel_at_world_position(inside)
        })
        .unwrap();
    let far_voxel = app
        .world_mut()
        .run_system_once(move |world: VoxelWorld<FarWorld<SharingKeep>>| {
            world
                .get_chunk_data(far)?
                .get_voxel_at_world_position(inside)
        })
        .unwrap();
    assert_eq!(
        (near_voxel, far_voxel),
        (
            Some(WorldVoxel::Solid(STONE_INDEX)),
            Some(WorldVoxel::Solid(STONE_INDEX))
        )
    );
}

#[test]
fn a_coarse_chunk_reads_padding_more_than_a_stored_region_away() {
    let files = builder::build(&WorldFileContent {
        region_edge: 32,
        materials: Some(vec![(STONE, "stone")]),
        voxels: Some(VoxelsContent {
            compression: Compression::None,
            regions: vec![IVec3::new(-2, 0, 0), IVec3::new(-4, 0, 0)],
            voxel: Box::new(|_| PaletteEntry::Material(STONE)),
        }),
        ..Default::default()
    });
    let (mut app, _source) = app_serving::<KeepWorld, _>(files);
    app.update();
    let mut generator = keep_generator();
    generator.attach(app.world_mut());
    let key = ChunkKey::new(IVec3::ZERO, 6);
    generator.want(&[key]);
    update_until(&mut app, "the level-6 chunk to have its regions", |_| {
        matches!(generator.chunk(key), ChunkAnswer::Voxels(_))
    });
    let ChunkAnswer::Voxels(mut at) = generator.chunk(key) else {
        panic!("the chunk lost its regions")
    };
    // Default sampling and a custom shape with half as many samples.
    assert_eq!(at(IVec3::new(-64, 0, 0)), WorldVoxel::Solid(STONE_INDEX));
    assert_eq!(at(IVec3::new(-128, 0, 0)), WorldVoxel::Solid(STONE_INDEX));
}
