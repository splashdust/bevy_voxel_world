//! Tests of reloading a world file
//!
//! Each test serves a revision of [`strip`], a row of four one-chunk regions,
//! then writes a newer revision into the [`ScriptedSource`] between frames,
//! as an editor writes over a world file, and reloads. It observes the
//! handle of the world file, its messages, the voxels of the world, the reads
//! the source counted, and the voxel ranges the generator reports through
//! `take_invalidations`, which a [`Recorded`] generator keeps.

use std::time::Duration;

use bevy::time::TimeUpdateStrategy;

use super::super::scripted_source::ReadFailure;
use super::*;
use crate::world_file::format::builder::{
    CoarseVoxelsContent, FillHintsContent, WrittenFiles,
};
use crate::world_file::{WorldFile, WorldFileReloaded};

/// The edge of the regions of [`strip`], one chunk.
const STRIP_EDGE: i32 = 32;

/// The chunks of [`strip`], one in each region, from x = -1 to x = 2.
const STRIP_CHUNKS: [IVec3; 4] = [
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 0, 0),
    IVec3::new(1, 0, 0),
    IVec3::new(2, 0, 0),
];

/// Builds a world file of four one-chunk regions along x, from x = -1 to
/// x = 2, with fresh fill hints. Each region holds a floor below y = 8 of the
/// entry `floor` gives for the x of its region, and air above it.
fn strip(floor: fn(i32) -> PaletteEntry) -> WorldFileContent {
    WorldFileContent {
        region_edge: STRIP_EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: STRIP_CHUNKS.to_vec(),
            voxel: Box::new(move |position| {
                if position.y < 8 {
                    floor(position.div_euclid(IVec3::splat(STRIP_EDGE)).x)
                } else {
                    PaletteEntry::Air
                }
            }),
        }),
        fill_hints: Some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        ..Default::default()
    }
}

/// Returns stone, the floor under every region.
fn stone(_: i32) -> PaletteEntry {
    PaletteEntry::Material(STONE)
}

/// Returns the floor under the region at `x`: brass at x = 1, and stone
/// elsewhere.
fn brass_at_one(x: i32) -> PaletteEntry {
    match x {
        1 => PaletteEntry::Material(BRASS),
        _ => PaletteEntry::Material(STONE),
    }
}

/// The voxels the region at x = 1 covers.
const REGION_AT_ONE: VoxelRange = VoxelRange {
    min: IVec3::new(32, 0, 0),
    max: IVec3::new(64, 32, 32),
};

/// A floor voxel in the region at x = 1.
const IN_REGION_AT_ONE: IVec3 = IVec3::new(40, 3, 3);

/// The material index lamps bind to, by name.
const LAMP_INDEX: u8 = 3;

/// A generator that passes everything on to the generator in it, and keeps
/// every voxel range it reports through `take_invalidations`.
pub(super) struct Recorded<G> {
    pub generator: G,
    pub ranges: Arc<Mutex<Vec<VoxelRange>>>,
}

impl<G: VoxelWorldGenerator<u8>> VoxelWorldGenerator<u8> for Recorded<G> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        self.generator.chunk(key)
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        self.generator.fill_hint(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        self.generator.want(wanted)
    }

    fn reach(&self, reach: &StreamingReach) {
        self.generator.reach(reach)
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        let ranges = self.generator.take_invalidations();
        self.ranges.lock().unwrap().extend(ranges.iter().copied());
        ranges
    }

    fn attach(&mut self, world: &mut World) {
        self.generator.attach(world)
    }
}

/// A world config over the world file at `$path`, binding as
/// [`KeepWorld`] does, whose generator is `$generator` applied to that
/// binding, kept in a [`Recorded`].
macro_rules! recorded_world {
    ($config:ident, $path:literal, $generator:expr) => {
        #[derive(Resource, Clone, Default)]
        struct $config {
            ranges: Arc<Mutex<Vec<VoxelRange>>>,
        }

        impl VoxelWorldConfig for $config {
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
                let file =
                    WorldFileGenerator::new($path, |material| match material.name() {
                        "stone" => Some(STONE_INDEX),
                        "brass" => Some(BRASS_INDEX),
                        "lamp" => Some(LAMP_INDEX),
                        _ => None,
                    });
                Recorded {
                    generator: ($generator)(file),
                    ranges: self.ranges.clone(),
                }
            }
        }
    };
}

fn unchanged(file: WorldFileGenerator<u8>) -> WorldFileGenerator<u8> {
    file
}

recorded_world!(Reloading, "bvw-test://keep", unchanged);
recorded_world!(Polling, "bvw-test://keep", |file: WorldFileGenerator<
    u8,
>| file.poll_manifest(true));
recorded_world!(
    NeverPolling,
    "bvw-test://keep",
    |file: WorldFileGenerator<u8>| file.poll_manifest(false)
);
recorded_world!(Twin, "bvw-test://keep", unchanged);

/// What a test watches of the world file of its app: how many of each
/// message arrived, and every error.
#[derive(Clone, Default)]
struct Heard {
    ready: Arc<Mutex<usize>>,
    reloaded: Arc<Mutex<usize>>,
    errors: Arc<Mutex<Vec<WorldFileError>>>,
}

impl Heard {
    fn ready(&self) -> usize {
        *self.ready.lock().unwrap()
    }

    fn reloaded(&self) -> usize {
        *self.reloaded.lock().unwrap()
    }

    fn errors(&self) -> Vec<WorldFileError> {
        self.errors.lock().unwrap().clone()
    }
}

/// Counts the messages of the world files of `app`.
fn listen(app: &mut App) -> Heard {
    let heard = Heard::default();
    let record = heard.clone();
    app.add_systems(
        Update,
        move |mut ready: MessageReader<WorldFileReady>,
              mut reloaded: MessageReader<WorldFileReloaded>,
              mut errors: MessageReader<WorldFileError>| {
            *record.ready.lock().unwrap() += ready.read().count();
            *record.reloaded.lock().unwrap() += reloaded.read().count();
            record.errors.lock().unwrap().extend(errors.read().cloned());
        },
    );
    heard
}

/// Returns the handle of the world file `bvw-test://keep`.
fn keep_file(app: &mut App) -> WorldFile<u8> {
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap()
}

/// Returns the voxel ranges that the world of `C` took from its generator so
/// far.
fn ranges<C: VoxelWorldConfig>(
    app: &App,
    of: impl Fn(&C) -> &Arc<Mutex<Vec<VoxelRange>>>,
) -> Vec<VoxelRange> {
    of(app.world().resource::<C>()).lock().unwrap().clone()
}

/// Returns the voxel ranges that the world of [`Reloading`] took from its
/// generator.
fn reloading_ranges(app: &App) -> Vec<VoxelRange> {
    ranges::<Reloading>(app, |config| &config.ranges)
}

/// Returns an app of world `C` reading `files`, run until every chunk of the
/// strip is ready, with what it heard.
fn loaded<C: VoxelWorldConfig>(files: WrittenFiles) -> (App, ScriptedSource, Heard) {
    let (mut app, source) = app_serving::<C, _>(files);
    let heard = listen(&mut app);
    until_ready::<C>(&mut app, &STRIP_CHUNKS);
    (app, source, heard)
}

/// Runs `app` until it heard of `reloads` reloads in all.
///
/// The voxel ranges of a swap go out at the next `take_invalidations`, so
/// it runs one frame more.
fn until_reloaded(app: &mut App, heard: &Heard, reloads: usize) {
    update_until(app, "the world file to reload", |_| {
        heard.reloaded() >= reloads
    });
    app.update();
}

/// Runs `app` for `frames` frames.
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

/// Returns the path of the region part at x = `x` in `files`, as the source
/// counts it.
fn region_path(files: &WrittenFiles, x: i32) -> String {
    use crate::world_file::format::manifest::{Manifest, SectionContent};
    use crate::world_file::format::part_index::RegionIndex;
    use crate::world_file::RegionKey;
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
        position: IVec3::new(x, 0, 0),
        level: 0,
    };
    format!("keep/{}", index.get(&key).unwrap().part_path())
}

/// Returns the path of the part index of the voxels in `files`, as the source
/// counts it.
fn voxel_index_path(files: &WrittenFiles) -> String {
    use crate::world_file::format::manifest::{Manifest, SectionContent};
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let voxels = manifest
        .sections()
        .iter()
        .find(|entry| entry.kind() == "bvw:voxels")
        .unwrap();
    let SectionContent::Keyed { index, .. } = voxels.content() else {
        panic!("the voxels are keyed");
    };
    format!("keep/{}", index.index_path())
}

/// Returns the identity of the revision `files`.
fn identity_of(files: &WrittenFiles) -> WorldFileIdentity {
    WorldFileIdentity::of(&files["manifest.json"])
}

/// Returns the voxel at `position` in the world of [`Reloading`].
fn voxel_at(app: &mut App, position: IVec3) -> WorldVoxel {
    get_voxel::<Reloading>(app, position)
}

#[test]
fn a_reload_of_an_unchanged_manifest_reads_it_again_and_swaps_nothing() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let identity = keep_file(&mut app).identity();
    keep_file(&mut app).reload();
    update_until(&mut app, "the manifest to be read again", |_| {
        source.reads("keep/manifest.json") == 2
    });
    run(&mut app, 10);
    assert_eq!(heard.reloaded(), 0);
    assert_eq!(heard.ready(), 1);
    assert_eq!(keep_file(&mut app).identity(), identity);
    assert_eq!(reloading_ranges(&app), []);
    assert_eq!(source.reads("keep/manifest.json"), 2, "the file polls");
}

#[test]
fn a_new_revision_swaps_in_and_only_the_changed_region_regenerates() {
    let first = builder::build(&strip(stone));
    let second = builder::build(&strip(brass_at_one));
    let (mut app, source, heard) = loaded::<Reloading>(first.clone());
    assert_eq!(
        voxel_at(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(STONE_INDEX)
    );

    source.insert_world_file("keep", second.clone());
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    update_until(&mut app, "the new floor to show", |app| {
        voxel_at(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(BRASS_INDEX)
    });
    run(&mut app, 10);

    assert_eq!(keep_file(&mut app).identity(), Some(identity_of(&second)));
    assert_eq!(reloading_ranges(&app), [REGION_AT_ONE]);
    assert_eq!(heard.reloaded(), 1);
    assert_eq!(heard.ready(), 1, "ready came twice");
    for x in [-1, 0, 2] {
        assert_eq!(
            source.reads(region_path(&first, x)),
            1,
            "the unchanged region at x = {x} was fetched again"
        );
    }
    assert_eq!(source.reads(region_path(&second, 1)), 1);
    assert_eq!(
        voxel_at(&mut app, IVec3::new(5, 3, 3)),
        WorldVoxel::Solid(STONE_INDEX)
    );
}

fn set_voxel(app: &mut App, position: IVec3, voxel: WorldVoxel) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<Reloading>| {
            voxel_world.set_voxel(position, voxel)
        })
        .unwrap();
}

fn edited_chunks(app: &mut App) -> Vec<(IVec3, u64)> {
    let mut edited = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<Reloading>| voxel_world.edited_chunks())
        .unwrap();
    edited.sort_by_key(|(chunk, _)| chunk.to_array());
    edited
}

#[test]
fn voxel_edits_are_never_dropped_or_moved_by_a_reload() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let in_changed = IVec3::new(41, 3, 3);
    let in_unchanged = IVec3::new(6, 12, 3);
    set_voxel(&mut app, in_changed, WorldVoxel::Air);
    set_voxel(&mut app, in_unchanged, WorldVoxel::Solid(BRASS_INDEX));
    run(&mut app, 3);
    let edited = edited_chunks(&mut app);

    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    update_until(&mut app, "the new floor to show", |app| {
        voxel_at(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(BRASS_INDEX)
    });

    assert_eq!(voxel_at(&mut app, in_changed), WorldVoxel::Air);
    assert_eq!(
        voxel_at(&mut app, in_unchanged),
        WorldVoxel::Solid(BRASS_INDEX)
    );
    assert_eq!(edited_chunks(&mut app), edited);
}

#[test]
fn the_old_revision_answers_in_full_until_the_new_up_front_pieces_are_in() {
    let first = builder::build(&strip(stone));
    let second = builder::build(&strip(brass_at_one));
    let (mut app, source, heard) = loaded::<Reloading>(first.clone());
    let index = voxel_index_path(&second);
    source.hold(&index);
    source.insert_world_file("keep", second.clone());
    keep_file(&mut app).reload();
    update_until(&mut app, "the new index to be asked for", |_| {
        source.reads(&index) == 1
    });
    run(&mut app, 20);

    let file = keep_file(&mut app);
    assert_eq!(file.state(), WorldFileState::Ready);
    assert_eq!(file.identity(), Some(identity_of(&first)));
    assert_eq!(heard.reloaded(), 0);
    assert_eq!(reloading_ranges(&app), []);
    assert_eq!(
        voxel_at(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(STONE_INDEX)
    );

    source.release(&index);
    until_reloaded(&mut app, &heard, 1);
    assert_eq!(keep_file(&mut app).identity(), Some(identity_of(&second)));
}

/// What a system saw of the handle when it read `WorldFileReloaded`.
#[derive(Clone, Debug, PartialEq)]
struct SeenAtReload {
    identity: Option<WorldFileIdentity>,
    materials: Vec<(u32, String, u8)>,
    title: Option<String>,
    bounds: Option<VoxelRange>,
    section_kinds: Vec<String>,
}

#[test]
fn the_handle_shows_the_new_revision_in_the_frame_the_reload_is_read() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut reloaded: MessageReader<WorldFileReloaded>, files: WorldFiles<u8>| {
            for message in reloaded.read() {
                let file = files.get(message.path.clone()).unwrap();
                record.lock().unwrap().push(SeenAtReload {
                    identity: file.identity(),
                    materials: file
                        .materials()
                        .unwrap()
                        .iter()
                        .map(|(material, index)| {
                            (material.id(), material.name().into(), index)
                        })
                        .collect(),
                    title: file.field::<String>("mygame:title").and_then(Result::ok),
                    bounds: file.bounds(),
                    section_kinds: file
                        .sections()
                        .unwrap()
                        .iter()
                        .map(|section| section.kind().to_owned())
                        .collect(),
                });
            }
        },
    );

    let mut content = strip(stone);
    content.fields = vec![("mygame:title", Value::from("The keep"))];
    content.materials = Some(vec![(STONE, "stone"), (BRASS, "brass"), (LAMP, "lamp")]);
    let voxels = content.voxels.as_mut().unwrap();
    voxels.regions.push(IVec3::new(3, 0, 0));
    content.fill_hints = None;
    let second = builder::build(&content);
    source.insert_world_file("keep", second.clone());
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);

    assert_eq!(
        *seen.lock().unwrap(),
        [SeenAtReload {
            identity: Some(identity_of(&second)),
            materials: vec![
                (STONE, "stone".into(), STONE_INDEX),
                (LAMP, "lamp".into(), LAMP_INDEX),
                (BRASS, "brass".into(), BRASS_INDEX),
            ],
            title: Some("The keep".into()),
            bounds: Some(VoxelRange::new(
                IVec3::new(-32, 0, 0),
                IVec3::new(128, 32, 32)
            )),
            section_kinds: vec!["bvw:materials".into(), "bvw:voxels".into()],
        }]
    );
}

#[test]
fn a_revision_that_changes_only_fields_reloads_and_invalidates_nothing() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    content.fields = vec![("mygame:title", Value::from("The keep"))];
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    run(&mut app, 10);
    assert_eq!(
        keep_file(&mut app)
            .field::<String>("mygame:title")
            .map(Result::unwrap),
        Some("The keep".into())
    );
    assert_eq!(reloading_ranges(&app), []);
}

#[test]
fn coarse_copies_that_change_invalidate_nothing() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    content.coarse_voxels = Some(CoarseVoxelsContent {
        compression: Compression::Deflate,
        levels: vec![1, 2],
    });
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    run(&mut app, 10);
    assert_eq!(reloading_ranges(&app), []);
}

#[test]
fn a_new_compression_invalidates_every_region() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    content.voxels.as_mut().unwrap().compression = Compression::None;
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    let mut ranges = reloading_ranges(&app);
    ranges.sort_by_key(|range| range.min.x);
    let expected: Vec<VoxelRange> = STRIP_CHUNKS
        .iter()
        .flat_map(|&chunk| {
            let range = VoxelRange::of_chunk(ChunkKey::new(chunk, 0));
            [range, range]
        })
        .collect();
    assert_eq!(ranges, expected, "each region of each revision");
}

#[test]
fn a_new_region_edge_invalidates_every_region_of_both_revisions() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    content.region_edge = 64;
    content.voxels.as_mut().unwrap().regions = vec![IVec3::new(-1, 0, 0), IVec3::ZERO];
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    let mut ranges = reloading_ranges(&app);
    ranges.sort_by_key(|range| (range.max.x - range.min.x, range.min.x));
    let mut expected: Vec<VoxelRange> = STRIP_CHUNKS
        .iter()
        .map(|&chunk| VoxelRange::of_chunk(ChunkKey::new(chunk, 0)))
        .collect();
    expected.extend([
        VoxelRange::new(IVec3::new(-64, 0, 0), IVec3::new(0, 64, 64)),
        VoxelRange::new(IVec3::ZERO, IVec3::splat(64)),
    ]);
    assert_eq!(ranges, expected);
}

/// The range covering every region of [`strip`].
const WHOLE_STRIP: VoxelRange = VoxelRange {
    min: IVec3::new(-32, 0, 0),
    max: IVec3::new(96, 32, 32),
};

#[test]
fn a_material_that_binds_to_another_index_invalidates_every_listed_region() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    // Stone keeps its ID, and is now named as brass, so it binds to the
    // index of brass.
    content.materials = Some(vec![(STONE, "brass"), (BRASS, "stone")]);
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    assert_eq!(reloading_ranges(&app), [WHOLE_STRIP]);
    update_until(&mut app, "the floor to show its new material", |app| {
        voxel_at(app, IVec3::new(5, 3, 3)) == WorldVoxel::Solid(BRASS_INDEX)
    });
}

#[test]
fn a_material_removed_from_the_table_invalidates_every_listed_region() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    content.materials = Some(vec![(STONE, "stone")]);
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    assert_eq!(reloading_ranges(&app), [WHOLE_STRIP]);
}

#[test]
fn a_new_material_invalidates_nothing() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let mut content = strip(stone);
    content.materials = Some(vec![(STONE, "stone"), (BRASS, "brass"), (LAMP, "lamp")]);
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    run(&mut app, 5);
    assert_eq!(reloading_ranges(&app), []);
    assert_eq!(keep_file(&mut app).materials().unwrap().len(), 3);
}

/// Returns the floor under the region at `x`: stone at x = 0, and air
/// elsewhere.
fn stone_at_zero(x: i32) -> PaletteEntry {
    match x {
        0 => PaletteEntry::Material(STONE),
        _ => PaletteEntry::Air,
    }
}

/// Returns the floor under the region at `x`: stone at x = 0 and x = 1, and
/// air elsewhere.
fn stone_at_zero_and_one(x: i32) -> PaletteEntry {
    match x {
        0 | 1 => PaletteEntry::Material(STONE),
        _ => PaletteEntry::Air,
    }
}

#[test]
fn without_fresh_hints_unchanged_regions_keep_theirs_and_are_never_fetched() {
    let first = builder::build(&strip(stone_at_zero));
    let (mut app, source, heard) = loaded::<Reloading>(first.clone());
    let mut content = strip(stone_at_zero_and_one);
    content.fill_hints = None;
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    update_until(&mut app, "the new floor to show", |app| {
        voxel_at(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(STONE_INDEX)
    });
    run(&mut app, 10);

    // Only the changed region: the chunks hinted air keep their hints.
    assert_eq!(reloading_ranges(&app), [REGION_AT_ONE]);
    for x in [-1, 2] {
        assert_eq!(
            source.reads(region_path(&first, x)),
            0,
            "the region at x = {x}, hinted all air, was fetched"
        );
    }
}

/// Builds a world file of 27 one-chunk regions of air, in a cube around the
/// chunk at the origin, with fill hints when `hinted`.
fn air_cube(hinted: bool) -> WorldFileContent {
    WorldFileContent {
        region_edge: STRIP_EDGE as u32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: (-1..=1)
                .flat_map(|z| {
                    (-1..=1).flat_map(move |y| (-1..=1).map(move |x| IVec3::new(x, y, z)))
                })
                .collect(),
            voxel: Box::new(|_| PaletteEntry::Air),
        }),
        fill_hints: hinted.then_some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        ..Default::default()
    }
}

#[test]
fn a_chunk_whose_fill_hint_changes_is_invalidated() {
    let (mut app, source) = app_serving::<Reloading, _>(builder::build(&air_cube(false)));
    let heard = listen(&mut app);
    until_ready::<Reloading>(&mut app, &[IVec3::ZERO]);
    // The same voxels, now with fill hints. Only the chunk at the origin has
    // its 26 neighbours in the cube, so only it is now hinted air.
    source.insert_world_file("keep", builder::build(&air_cube(true)));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    assert_eq!(
        reloading_ranges(&app),
        [VoxelRange::of_chunk(ChunkKey::new(IVec3::ZERO, 0))]
    );
}

/// Runs `app` with the real time stepping 250 ms each frame, so polls a
/// second apart come every four frames.
fn step_time(app: &mut App) {
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        250,
    )));
}

#[test]
fn a_file_polling_its_manifest_reloads_when_it_changes() {
    let (mut app, source, heard) = loaded::<Polling>(builder::build(&strip(stone)));
    step_time(&mut app);
    run(&mut app, 20);
    let reads = source.reads("keep/manifest.json");
    assert!(
        (4..=7).contains(&reads),
        "{reads} reads of the manifest in 5 s"
    );
    assert_eq!(heard.reloaded(), 0, "an unchanged manifest reloaded");

    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    until_reloaded(&mut app, &heard, 1);
    assert_eq!(
        ranges::<Polling>(&app, |config| &config.ranges),
        [REGION_AT_ONE]
    );
}

/// Returns an app of world `C` reading `files` with an asset server that
/// watches for changes.
fn watching_app<C: VoxelWorldConfig>(
    files: WrittenFiles,
) -> (App, ScriptedSource, Heard) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin {
            watch_for_changes_override: Some(true),
            ..default()
        },
        VoxelWorldPlugin::<C>::minimal(),
    ))
    .add_systems(Startup, spawn_camera::<C>);
    let heard = listen(&mut app);
    until_ready::<C>(&mut app, &STRIP_CHUNKS);
    step_time(&mut app);
    (app, source, heard)
}

#[test]
fn a_file_polls_while_the_asset_server_watches_for_changes() {
    let (mut app, source, heard) =
        watching_app::<Reloading>(builder::build(&strip(stone)));
    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    until_reloaded(&mut app, &heard, 1);
}

#[test]
fn a_file_forced_not_to_poll_never_reads_its_manifest_again() {
    let (mut app, source, heard) =
        watching_app::<NeverPolling>(builder::build(&strip(stone)));
    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    run(&mut app, 20);
    assert_eq!(source.reads("keep/manifest.json"), 1);
    assert_eq!(heard.reloaded(), 0);
}

#[test]
fn a_refused_revision_leaves_the_old_one_answering_and_polls_report_it_once() {
    let first = builder::build(&strip(stone));
    let (mut app, source, heard) = loaded::<Polling>(first.clone());
    step_time(&mut app);
    let mut content = strip(brass_at_one);
    content.materials = Some(vec![(STONE, "stone"), (BRASS, "brass"), (LAMP, "glass")]);
    source.insert_world_file("keep", builder::build(&content));
    update_until(&mut app, "the revision to be refused", |_| {
        !heard.errors().is_empty()
    });
    run(&mut app, 20);

    let errors = heard.errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    let WorldFileProblem::Refused(refusal) = &errors[0].error else {
        panic!("{:?} isn't a refusal", errors[0].error);
    };
    assert_eq!(
        refusal.reasons,
        [RefusalReason::UnboundMaterial {
            id: LAMP,
            name: "glass".into()
        }]
    );
    let file = keep_file(&mut app);
    assert_eq!(file.state(), WorldFileState::Ready);
    assert_eq!(file.identity(), Some(identity_of(&first)));
    assert_eq!(heard.reloaded(), 0);
    assert_eq!(
        get_voxel::<Polling>(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(STONE_INDEX)
    );
}

#[test]
fn a_staged_piece_that_fails_for_good_leaves_the_old_revision_answering() {
    let first = builder::build(&strip(stone));
    let second = builder::build(&strip(brass_at_one));
    let (mut app, source, heard) = loaded::<Reloading>(first.clone());
    source.fail(voxel_index_path(&second), ReadFailure::NotFound);
    source.insert_world_file("keep", second);
    keep_file(&mut app).reload();
    update_until(&mut app, "the failure to be reported", |_| {
        !heard.errors().is_empty()
    });
    run(&mut app, 10);
    let errors = heard.errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(matches!(errors[0].error, WorldFileProblem::ObjectFailed(_)));
    let file = keep_file(&mut app);
    assert_eq!(file.state(), WorldFileState::Ready);
    assert_eq!(file.identity(), Some(identity_of(&first)));
    assert_eq!(heard.reloaded(), 0);
}

#[test]
fn a_reload_retries_a_region_that_failed_for_good() {
    let files = builder::build(&strip(stone));
    let region = region_path(&files, 1);
    let (mut app, source) = app_serving::<Reloading, _>(files);
    source.fail(&region, ReadFailure::NotFound);
    let heard = listen(&mut app);
    update_until(&mut app, "the region to fail", |_| {
        !heard.errors().is_empty()
    });
    run(&mut app, 10);
    assert_eq!(source.reads(&region), 1);
    assert_eq!(
        chunk_status_of::<Reloading>(&mut app, ChunkKey::new(IVec3::X, 0)),
        Some(ChunkStatus::Pending)
    );

    source.stop_failing(&region);
    keep_file(&mut app).reload();
    until_ready::<Reloading>(&mut app, &[IVec3::X]);
    assert_eq!(
        voxel_at(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(STONE_INDEX)
    );
    assert_eq!(heard.reloaded(), 0);
}

#[test]
fn a_file_keeps_polling_after_its_manifest_fails_for_good() {
    let (mut app, source, heard) = loaded::<Polling>(builder::build(&strip(stone)));
    step_time(&mut app);
    source.fail("keep/manifest.json", ReadFailure::NotFound);
    update_until(&mut app, "the manifest to fail", |_| {
        !heard.errors().is_empty()
    });
    let reads = source.reads("keep/manifest.json");

    source.stop_failing("keep/manifest.json");
    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    until_reloaded(&mut app, &heard, 1);
    assert!(source.reads("keep/manifest.json") > reads);
    assert_eq!(heard.errors().len(), 1, "{:?}", heard.errors());
}

#[test]
fn a_reload_retries_a_manifest_that_failed_for_good() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    source.fail("keep/manifest.json", ReadFailure::NotFound);
    keep_file(&mut app).reload();
    update_until(&mut app, "the manifest to fail", |_| {
        !heard.errors().is_empty()
    });
    run(&mut app, 10);
    assert_eq!(keep_file(&mut app).state(), WorldFileState::Ready);

    source.stop_failing("keep/manifest.json");
    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    assert_eq!(reloading_ranges(&app), [REGION_AT_ONE]);
}

#[test]
fn a_new_revision_forgets_the_objects_that_failed_for_good() {
    let first = builder::build(&strip(stone));
    let region = region_path(&first, 1);
    let (mut app, source) = app_serving::<Reloading, _>(first);
    source.fail(&region, ReadFailure::NotFound);
    let heard = listen(&mut app);
    update_until(&mut app, "the region to fail", |_| {
        !heard.errors().is_empty()
    });

    source.stop_failing(&region);
    let mut content = strip(stone);
    content.fields = vec![("mygame:title", Value::from("The keep"))];
    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    until_ready::<Reloading>(&mut app, &STRIP_CHUNKS);
    assert_eq!(source.reads(&region), 2);
}

#[test]
fn a_reload_before_any_chunk_is_answered_replaces_the_loading_revision() {
    let first = builder::build(&strip(stone));
    let second = builder::build(&strip(brass_at_one));
    let (mut app, source) = app_serving::<Reloading, _>(first.clone());
    let heard = listen(&mut app);
    let index = voxel_index_path(&first);
    source.hold(&index);
    update_until(&mut app, "the first index to be asked for", |_| {
        source.reads(&index) == 1
    });
    source.insert_world_file("keep", second.clone());
    keep_file(&mut app).reload();
    // The old index stays held, so it can't land before the new manifest.
    until_ready::<Reloading>(&mut app, &STRIP_CHUNKS);
    source.release(&index);
    run(&mut app, 10);

    assert_eq!(heard.ready(), 1);
    assert_eq!(heard.reloaded(), 0);
    assert_eq!(keep_file(&mut app).identity(), Some(identity_of(&second)));
    assert_eq!(
        voxel_at(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(BRASS_INDEX)
    );
    assert_eq!(reloading_ranges(&app), []);
}

#[test]
fn a_newer_reload_while_staging_wins_and_shares_the_pieces_it_names_too() {
    let (mut app, source, heard) = loaded::<Reloading>(builder::build(&strip(stone)));
    let second = builder::build(&strip(brass_at_one));
    let index = voxel_index_path(&second);
    source.hold(&index);
    source.insert_world_file("keep", second);
    keep_file(&mut app).reload();
    update_until(&mut app, "the new index to be asked for", |_| {
        source.reads(&index) == 1
    });

    // The same voxels again, with a field.
    let mut content = strip(brass_at_one);
    content.fields = vec![("mygame:title", Value::from("The keep"))];
    let third = builder::build(&content);
    source.insert_world_file("keep", third.clone());
    keep_file(&mut app).reload();
    update_until(&mut app, "the newest manifest to be read", |_| {
        source.reads("keep/manifest.json") == 3
    });
    source.release(&index);
    until_reloaded(&mut app, &heard, 1);
    run(&mut app, 10);

    assert_eq!(heard.reloaded(), 1);
    assert_eq!(keep_file(&mut app).identity(), Some(identity_of(&third)));
    assert_eq!(source.reads(&index), 1);
    assert_eq!(reloading_ranges(&app), [REGION_AT_ONE]);
}

#[test]
fn a_region_in_flight_at_the_swap_lands_and_the_new_revision_shows() {
    let first = builder::build(&strip(stone));
    let second = builder::build(&strip(brass_at_one));
    let old_region = region_path(&first, 1);
    let (mut app, source) = app_serving::<Reloading, _>(first);
    let heard = listen(&mut app);
    source.hold(&old_region);
    update_until(&mut app, "the old region to be asked for", |_| {
        source.reads(&old_region) == 1
    });
    update_until(&mut app, "the world file to be ready", |_| {
        heard.ready() == 1
    });
    source.insert_world_file("keep", second.clone());
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    source.release(&old_region);
    update_until(&mut app, "the new floor to show", |app| {
        voxel_at(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(BRASS_INDEX)
    });
    assert_eq!(source.reads(&old_region), 1);
    assert_eq!(source.reads(region_path(&second, 1)), 1);
}

#[test]
fn every_generator_on_the_path_reports_the_same_ranges_to_its_own_world() {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", builder::build(&strip(stone)));
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<Reloading>::minimal(),
        VoxelWorldPlugin::<Twin>::minimal(),
    ))
    .add_systems(Startup, (spawn_camera::<Reloading>, spawn_camera::<Twin>));
    let heard = listen(&mut app);
    until_ready::<Reloading>(&mut app, &STRIP_CHUNKS);
    until_ready::<Twin>(&mut app, &STRIP_CHUNKS);

    source.insert_world_file("keep", builder::build(&strip(brass_at_one)));
    keep_file(&mut app).reload();
    until_reloaded(&mut app, &heard, 1);
    update_until(&mut app, "both worlds to show the new floor", |app| {
        voxel_at(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(BRASS_INDEX)
            && get_voxel::<Twin>(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(BRASS_INDEX)
    });
    assert_eq!(reloading_ranges(&app), [REGION_AT_ONE]);
    assert_eq!(
        ranges::<Twin>(&app, |config| &config.ranges),
        [REGION_AT_ONE]
    );
}

recorded_world!(Server, "bvw-test://server", unchanged);
recorded_world!(Client, "bvw-test://client", unchanged);

#[test]
fn a_client_a_revision_behind_applies_every_edit_delta_of_the_server() {
    let first = builder::build(&strip(stone));
    let second = builder::build(&strip(brass_at_one));
    let source = ScriptedSource::default();
    source.insert_world_file("server", second.clone());
    source.insert_world_file("client", first);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<Server>::minimal(),
        VoxelWorldPlugin::<Client>::minimal(),
    ))
    .add_systems(Startup, (spawn_camera::<Server>, spawn_camera::<Client>))
    .add_systems(
        Update,
        |mut committed: MessageReader<EditsCommitted<Server>>,
         mut client: VoxelWorld<Client>| {
            for message in committed.read() {
                client.apply_delta(message.delta.clone()).unwrap();
            }
        },
    );
    let heard = listen(&mut app);
    until_ready::<Server>(&mut app, &STRIP_CHUNKS);
    until_ready::<Client>(&mut app, &STRIP_CHUNKS);

    let edits = [
        (IVec3::new(41, 3, 3), WorldVoxel::Air),
        (IVec3::new(42, 9, 3), WorldVoxel::Solid(STONE_INDEX)),
        (IVec3::new(5, 3, 3), WorldVoxel::Solid(BRASS_INDEX)),
    ];
    for (position, voxel) in edits {
        app.world_mut()
            .run_system_once(move |mut server: VoxelWorld<Server>| {
                server.set_voxel(position, voxel)
            })
            .unwrap();
    }
    run(&mut app, 5);
    for (position, voxel) in edits {
        assert_eq!(
            get_voxel::<Client>(&mut app, position),
            voxel,
            "at {position}"
        );
    }
    // The client still shows its own revision where nothing is edited.
    assert_eq!(
        get_voxel::<Client>(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(STONE_INDEX)
    );

    source.insert_world_file("client", second);
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("bvw-test://client").unwrap().reload()
        })
        .unwrap();
    until_reloaded(&mut app, &heard, 1);
    update_until(&mut app, "the client to catch up", |app| {
        get_voxel::<Client>(app, IN_REGION_AT_ONE) == WorldVoxel::Solid(BRASS_INDEX)
    });
    for (position, voxel) in edits {
        assert_eq!(
            get_voxel::<Client>(&mut app, position),
            voxel,
            "at {position}"
        );
        assert_eq!(
            get_voxel::<Server>(&mut app, position),
            voxel,
            "at {position}"
        );
    }
}

#[test]
fn a_reload_retries_a_missing_unkeyed_markers_part() {
    let files = read_fixture("markers-unkeyed");
    let (mut app, source) =
        app_serving::<KeepWorld, _>(fixture_without("markers-unkeyed", ".bin"));
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let file = keep_file(&mut app);
    assert!(file.markers().is_empty());
    source.insert_world_file("keep", files);
    file.reload();
    update_until(&mut app, "the restored markers to arrive", |_| {
        !file.markers().is_empty()
    });
}

#[test]
fn a_reload_before_the_table_is_in_retries_a_failed_markers_part() {
    let markers = FIXTURES
        .iter()
        .find(|f| f.name == "markers-unkeyed")
        .unwrap();
    let files = builder::build(&WorldFileContent {
        materials: Some(vec![(STONE, "stone")]),
        ..(markers.content)()
    });
    let manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let part = |i: usize| {
        let hash = manifest["sections"][i]["part"]["hash"].as_str().unwrap();
        format!("keep/objects/{hash}.bin")
    };
    let (table, markers) = (part(0), part(1));
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    let heard = listen(&mut app);
    source.hold(&table);
    source.fail_next(&markers, ReadFailure::NotFound, 1);
    update_until(&mut app, "the markers part to fail", |_| {
        !heard.errors().is_empty()
    });

    let file = keep_file(&mut app);
    assert_eq!(file.state(), WorldFileState::Loading);
    file.reload();
    update_until(&mut app, "the restored markers to arrive", |_| {
        !file.markers().is_empty()
    });
    assert_eq!(source.reads(&markers), 2);
    source.release(&table);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
}

#[test]
fn a_reload_retries_a_missing_markers_index() {
    let files = read_fixture("markers-streamed");
    let mut incomplete = files.clone();
    incomplete.retain(|name, _| name == "manifest.json" || name.ends_with(".bin"));
    let (mut app, source) = app_serving::<KeepWorld, _>(incomplete);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let file = keep_file(&mut app);
    assert!(file.markers().is_empty());
    source.insert_world_file("keep", files);
    file.reload();
    update_until(&mut app, "the streamed markers to arrive", |_| {
        !file.markers().is_empty()
    });
}

#[test]
fn a_derived_markers_section_is_ignored_when_opening_or_reloading() {
    let mut files = read_fixture("markers-unkeyed");
    edit_manifest(&mut files, |m| {
        sections(m)[0]["sources"] =
            serde_json::json!([{"section": 10, "hash": "00".repeat(32)}])
    });
    let (mut app, source) = app_serving::<KeepWorld, _>(files.clone());
    let heard = listen(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    let file = keep_file(&mut app);
    assert!(file.markers().is_empty());
    source.insert_world_file("keep", read_fixture("markers-unkeyed"));
    file.reload();
    until_reloaded(&mut app, &heard, 1);
    assert!(!file.markers().is_empty());
    source.insert_world_file("keep", files);
    file.reload();
    until_reloaded(&mut app, &heard, 2);
    assert!(file.markers().is_empty());
}

#[test]
fn a_reload_after_failing_invalidates_chunks_the_failed_revision_already_answered() {
    let mut files = builder::build(&strip(stone));
    let markers = read_fixture("markers-streamed");
    let mut m: Value = serde_json::from_slice(&markers["manifest.json"]).unwrap();
    let mut entry = sections(&mut m)[0].clone();
    let index = format!(
        "keep/objects/{}.json",
        entry["index"]["hash"].as_str().unwrap()
    );
    entry["required"] = true.into();
    entry["id"] = 4.into();
    edit_manifest(&mut files, |m| sections(m).push(entry));
    let (mut app, source) = app_serving::<Reloading, _>(files);
    source.hold(&index);
    until_ready::<Reloading>(&mut app, &STRIP_CHUNKS);
    assert_eq!(
        voxel_at(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(STONE_INDEX)
    );
    source.release(&index);
    assert!(matches!(until_settled(&mut app), WorldFileState::Failed(_)));
    let next = builder::build(&strip(brass_at_one));
    let id = identity_of(&next);
    let handle = keep_file(&mut app);
    source.insert_world_file("keep", next);
    handle.reload();
    update_until(&mut app, "the corrected revision to be ready", |_| {
        handle.identity() == Some(id) && handle.state() == WorldFileState::Ready
    });
    update_until(&mut app, "the old chunks to be invalidated", |app| {
        !reloading_ranges(app).is_empty()
    });
    until_ready::<Reloading>(&mut app, &STRIP_CHUNKS);
    assert_eq!(
        voxel_at(&mut app, IN_REGION_AT_ONE),
        WorldVoxel::Solid(BRASS_INDEX)
    );
}

mod owners;
mod redelivery;
