//! Tests of the regions of columns a world file keeps resident for the kind
//! owner of its `bvw:terrain-columns` section
//!
//! Each test serves a terrain whose precomputed columns are regions of
//! columns of its own making, each one plane of a flat surface, to worlds
//! whose generator is a world-file generator with a [`ColumnsOwner`] and,
//! beneath it with `with_fallback`, an [`OverColumns`] generator. The owner
//! keeps the [`RegionsOfColumns`] handle each install gives it, and the
//! generator passes the `want` and the `reach` it gets to the handle, and
//! answers chunks from the regions of columns. A test asks for keys of its
//! own through [`Asking`], above both, as if the world wanted them, since a
//! headless world wants none.
//!
//! The tests observe the handle's answers, the reads the source counted and
//! their order, and the owner's [`Log`].

use std::collections::HashMap;

use super::super::move_cameras;
use super::super::scripted_source::ReadFailure;
use super::kind_owners::{fixture_content, Heard, Log, Taking, TERRAIN_KINDS};
use super::owned::part_of;
use super::*;
use crate::world_file::format::builder::{OwnedContent, OwnedParts, WrittenFiles};
use crate::world_file::format::geometry;
use crate::world_file::format::precomputed_terrain::{
    self as precomputed, COLUMNS_KIND, COLUMN_PLANES,
};
use crate::world_file::{
    BoundMaterials, BuiltInPlane, ColumnPlanes, ColumnsKey, KindOwner, ObjectFailure,
    OwnedSection, OwnedSections, PartKey, Plane, PlaneName, RegionOfColumns,
    RegionsOfColumns, WorldFile, WorldFileReloaded, WorldFileSection,
};

/// The edge of the regions of the files of these tests: one chunk, so a
/// level-0 key reads a 3 × 3 square of level-0 regions of columns.
const EDGE: u32 = 32;

/// The ID of the `bvw:terrain-columns` section of the terrain fixtures.
const COLUMNS: u64 = 5;

/// The material index of the terrain's stone, bound by material ID.
const STONE_INDEX: u8 = STONE as u8;

/// Returns the key of the region of columns at `[x, z]` at level `level`.
fn at(x: i32, z: i32, level: u8) -> ColumnsKey {
    ColumnsKey {
        position: IVec2::new(x, z),
        level,
    }
}

/// Returns the planes of a region of columns whose surface is flat at the
/// height `surface`, in voxels.
fn flat(surface: i32) -> ColumnPlanes {
    let cells = (EDGE * EDGE) as usize;
    ColumnPlanes::new(
        EDGE,
        vec![(
            PlaneName::BuiltIn(BuiltInPlane::Surface),
            Plane::present(UVec2::splat(EDGE), vec![surface * 256; cells]),
        )],
    )
}

/// The regions of columns of [`grid`]: every one at level 0 from `[-3, -3]`
/// to `[3, 3]`, and every one at level 1 from `[-4, -4]` to `[4, 4]`, each
/// flat at a height of its own.
fn grid() -> Vec<(ColumnsKey, ColumnPlanes)> {
    let mut regions = Vec::new();
    for z in -3..=3 {
        for x in -3..=3 {
            regions.push((at(x, z, 0), flat(100 + 10 * x + z)));
        }
    }
    for z in (-4..=4).step_by(2) {
        for x in (-4..=4).step_by(2) {
            regions.push((at(x, z, 1), flat(1000 + 10 * x + z)));
        }
    }
    regions
}

/// Builds the terrain fixture, with region edge [`EDGE`], whose fresh
/// precomputed columns are `regions`, uncompressed, at `top_level`, and
/// whose hint bounds are those of the `terrain-hint-bounds` fixture.
fn columns_file(regions: &[(ColumnsKey, ColumnPlanes)], top_level: u8) -> WrittenFiles {
    builder::build(&columns_content(regions, top_level))
}

/// Returns the content [`columns_file`] builds.
fn columns_content(
    regions: &[(ColumnsKey, ColumnPlanes)],
    top_level: u8,
) -> WorldFileContent {
    let mut content = fixture_content("terrain-columns");
    content.region_edge = EDGE;
    let hint_bounds = fixture_content("terrain-hint-bounds")
        .derived
        .pop()
        .unwrap();
    content.derived.push(hint_bounds);
    let columns = &mut content.derived[0].section;
    assert_eq!(columns.kind, COLUMNS_KIND);
    *columns = OwnedContent {
        kind: COLUMNS_KIND,
        encoding: COLUMN_PLANES,
        compression: Compression::None,
        required: false,
        attributes: vec![
            (
                precomputed::PLANES_ATTRIBUTE,
                serde_json::json!(["surface"]),
            ),
            (precomputed::FIELDS_ATTRIBUTE, serde_json::json!([])),
            (precomputed::CUE_READINGS_ATTRIBUTE, serde_json::json!([])),
            (precomputed::VALUE_MAPS_ATTRIBUTE, serde_json::json!([])),
            (precomputed::TOP_LEVEL_ATTRIBUTE, top_level.into()),
            (precomputed::MADE_BY_ATTRIBUTE, "0.1.0".into()),
        ],
        parts: OwnedParts::Columns(
            regions
                .iter()
                .map(|(key, planes)| (*key, planes.encode()))
                .collect(),
        ),
    };
    content
}

/// Returns the path of the part of the region of columns `planes` in
/// `files`, as the source counts it.
fn path_of(files: &WrittenFiles, planes: &ColumnPlanes) -> String {
    part_of(files, &planes.encode())
}

/// What the owner, the generator and the test of one world share.
#[derive(Clone, Default)]
struct Shared {
    log: Log,
    /// The handle the owner got at its last install.
    handle: Arc<Mutex<Option<RegionsOfColumns>>>,
    /// The keys the test asks for, after those the world wants.
    asked: Arc<Mutex<Vec<ChunkKey>>>,
}

impl Shared {
    /// Returns the handle the owner got, once it installed.
    fn handle(&self) -> Option<RegionsOfColumns> {
        self.handle.lock().unwrap().clone()
    }

    /// Asks for `keys` in place of the keys asked for before.
    fn ask(&self, keys: &[ChunkKey]) {
        *self.asked.lock().unwrap() = keys.to_vec();
    }

    /// Returns what the handle answers for `key`, or `NotYet` before the
    /// owner installed.
    fn region(&self, key: ColumnsKey) -> RegionOfColumns {
        self.handle()
            .map_or(RegionOfColumns::NotYet, |handle| handle.region(key))
    }
}

/// A kind owner of the terrain's kinds that judges and checks nothing, and
/// keeps the handle each install gives it, as the terrain's owner will.
struct ColumnsOwner(Shared);

impl OwnedSections<u8> for ColumnsOwner {
    type Checked = ();

    fn kinds(&self) -> Vec<String> {
        TERRAIN_KINDS.iter().map(|kind| kind.to_string()).collect()
    }

    fn judge(&self, _: &WorldFileSection) -> Result<(), String> {
        Ok(())
    }

    fn check(
        &self,
        _: &[u8],
        _: &WorldFileSection,
        _: &BoundMaterials<u8>,
    ) -> Result<(), Vec<String>> {
        Ok(())
    }

    fn install(
        &self,
        sections: Vec<OwnedSection<()>>,
        _: &BoundMaterials<u8>,
    ) -> Vec<VoxelRange> {
        let handle = sections.iter().find_map(|owned| owned.columns.clone());
        let installed = sections
            .iter()
            .map(|owned| (owned.section.id(), None))
            .collect();
        *self.0.handle.lock().unwrap() = handle;
        self.0.log.push(Heard::Installed(installed));
        Vec::new()
    }
}

/// A generator beneath the world file that passes the `want` and the
/// `reach` it gets to the handle of the owner, and answers each chunk from
/// the regions of columns it reads: stone below the surface, and air above.
/// A region of columns that isn't listed reads as a surface at 0.
struct OverColumns(Shared);

impl VoxelWorldGenerator<u8> for OverColumns {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let Some(handle) = self.0.handle() else {
            return ChunkAnswer::NotYet;
        };
        let Some(top_level) = handle.top_level() else {
            return ChunkAnswer::NotYet;
        };
        // The chunk and its padding lie within the chunk columns beside it,
        // and a region of columns is no smaller than a chunk column.
        let extent = key.voxel_extent();
        let first = IVec2::new(key.min_voxel().x, key.min_voxel().z) - extent;
        let level = key.lod_level.min(top_level);
        let mut regions = HashMap::new();
        for dz in [0, extent, 2 * extent, 3 * extent - 1] {
            for dx in [0, extent, 2 * extent, 3 * extent - 1] {
                let columns =
                    geometry::columns_at(first + IVec2::new(dx, dz), level, EDGE);
                let planes = match handle.region(columns) {
                    RegionOfColumns::Resident(planes) => Some(planes),
                    RegionOfColumns::Encoded(encoded) => {
                        Some(Arc::new(encoded.decode().unwrap()))
                    }
                    RegionOfColumns::NotListed => None,
                    RegionOfColumns::NotYet | RegionOfColumns::Failed => {
                        return ChunkAnswer::NotYet;
                    }
                };
                regions.insert(columns, planes);
            }
        }
        ChunkAnswer::Voxels(Box::new(move |position: IVec3| {
            let column = position.xz();
            let columns = geometry::columns_at(column, level, EDGE);
            let surface = match regions.get(&columns) {
                Some(Some(planes)) => {
                    let cell =
                        (column - columns.position * EDGE as i32) >> i32::from(level);
                    let surface =
                        planes.plane(&PlaneName::BuiltIn(BuiltInPlane::Surface));
                    surface.unwrap().value(cell.as_uvec2()).unwrap() / 256
                }
                _ => 0,
            };
            match position.y < surface {
                true => WorldVoxel::Solid(STONE_INDEX),
                false => WorldVoxel::Air,
            }
        }))
    }

    fn want(&self, wanted: &[ChunkKey]) {
        // `with_fallback` passes on only the keys the file leaves to it, so
        // the keys the test asks for come here too, whatever the file holds.
        let mut wanted = wanted.to_vec();
        for key in self.0.asked.lock().unwrap().iter() {
            if !wanted.contains(key) {
                wanted.push(*key);
            }
        }
        if let Some(handle) = self.0.handle() {
            handle.want(&wanted);
        }
    }

    fn reach(&self, reach: &StreamingReach) {
        if let Some(handle) = self.0.handle() {
            handle.reach(reach);
        }
    }
}

/// A generator that adds the keys a test asks for to those the world wants,
/// as if the world wanted them too.
struct Asking<G> {
    generator: G,
    asked: Arc<Mutex<Vec<ChunkKey>>>,
}

impl<G: VoxelWorldGenerator<u8>> VoxelWorldGenerator<u8> for Asking<G> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        self.generator.chunk(key)
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        self.generator.fill_hint(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        let mut wanted = wanted.to_vec();
        wanted.extend(self.asked.lock().unwrap().iter().copied());
        self.generator.want(&wanted);
    }

    fn reach(&self, reach: &StreamingReach) {
        self.generator.reach(reach)
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        self.generator.take_invalidations()
    }

    fn attach(&mut self, world: &mut World) {
        self.generator.attach(world)
    }
}

/// Returns the generator of `bvw-test://keep` of a world sharing `shared`:
/// the world file with a [`ColumnsOwner`] as `file` makes it, over
/// [`OverColumns`], with the keys the test asks for, logging the ranges it
/// takes.
fn generator(
    shared: &Shared,
    owner: &KindOwner<u8>,
    file: impl FnOnce(WorldFileGenerator<u8>) -> WorldFileGenerator<u8>,
) -> impl VoxelWorldGenerator<u8> {
    let file = file(WorldFileGenerator::new("bvw-test://keep", |material| {
        u8::try_from(material.id()).ok()
    }));
    let stacked = file
        .with_owner(owner.clone())
        .with_fallback(OverColumns(shared.clone()));
    Taking::new(
        Asking {
            generator: stacked,
            asked: shared.asked.clone(),
        },
        shared.log.clone(),
    )
}

/// A world config over `bvw-test://keep` with a [`ColumnsOwner`], whose
/// world-file generator `$file` sets up.
macro_rules! columns_world {
    ($config:ident, $file:expr) => {
        #[derive(Resource, Clone)]
        struct $config {
            shared: Shared,
            owner: KindOwner<u8>,
        }

        impl Default for $config {
            fn default() -> Self {
                let shared = Shared::default();
                let owner = KindOwner::new(ColumnsOwner(shared.clone()));
                Self { shared, owner }
            }
        }

        impl HasShared for $config {
            fn shared(&self) -> Shared {
                self.shared.clone()
            }
        }

        impl VoxelWorldConfig for $config {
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
                generator(&self.shared, &self.owner, $file)
            }
        }
    };
}

/// A world config with a [`Shared`].
trait HasShared {
    fn shared(&self) -> Shared;
}

columns_world!(Terrain, |file| file);
columns_world!(OneFetch, |file| file.max_fetches(1));
columns_world!(Server, |file| file.resident());
columns_world!(Left, |file| file);
columns_world!(Right, |file| file);

/// Returns an app of world `C` reading `files` as `bvw-test://keep`, with a
/// camera near the origin when `camera` is true and none otherwise, the
/// source serving it, and what the world shares with the test, whose log
/// listens.
fn columns_app<C: VoxelWorldConfig + HasShared>(
    files: WrittenFiles,
    camera: bool,
) -> (App, ScriptedSource, Shared) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<C>::minimal(),
    ));
    if camera {
        app.add_systems(Startup, spawn_camera::<C>);
    }
    let shared = app.world().resource::<C>().shared();
    shared.log.listen(&mut app);
    (app, source, shared)
}

/// Runs `app` until `shared`'s owner installed and the file is ready.
fn until_installed(app: &mut App, shared: &Shared) {
    update_until(app, "the owner to install and the file to be ready", |_| {
        shared.handle().is_some() && shared.log.heard().contains(&Heard::Ready)
    });
}

/// Runs `app` until the handle answers resident for every one of `keys`.
fn until_resident(app: &mut App, shared: &Shared, keys: &[ColumnsKey]) {
    update_until(app, "the regions of columns to be resident", |_| {
        keys.iter()
            .all(|&key| matches!(shared.region(key), RegionOfColumns::Resident(_)))
    });
}

/// Returns the decoded planes the handle answers for `key`.
fn resident(shared: &Shared, key: ColumnsKey) -> Arc<ColumnPlanes> {
    match shared.region(key) {
        RegionOfColumns::Resident(planes) => planes,
        other => panic!("{key:?} is {other:?}, not resident"),
    }
}

/// Runs `app` for `frames` frames.
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

/// Returns the handle of the world file `bvw-test://keep`.
fn keep_file(app: &mut App) -> WorldFile<u8> {
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap()
}

/// Returns the regions of columns of `regions` whose parts `source` read,
/// with how many times, as `files` names them.
fn read(
    source: &ScriptedSource,
    files: &WrittenFiles,
    regions: &[(ColumnsKey, ColumnPlanes)],
) -> Vec<(ColumnsKey, usize)> {
    regions
        .iter()
        .map(|(key, planes)| (*key, source.reads(path_of(files, planes))))
        .filter(|(_, reads)| *reads > 0)
        .collect()
}

/// Returns the keys of `regions` in the square from `[from, from]` to
/// `[to, to]` at level `level`.
fn square(from: i32, to: i32, level: u8) -> Vec<ColumnsKey> {
    let step = 1 << level;
    (from..=to)
        .step_by(step)
        .flat_map(|z| (from..=to).step_by(step).map(move |x| at(x, z, level)))
        .collect()
}

/// Sorts `keys` by level, then by z, then by x.
fn sorted(mut keys: Vec<ColumnsKey>) -> Vec<ColumnsKey> {
    keys.sort_by_key(|key| (key.level, key.position.y, key.position.x));
    keys
}

#[test]
fn a_wanted_key_fetches_the_3_by_3_regions_of_columns_under_it_at_its_level_and_no_others(
) {
    let regions = grid();
    let files = columns_file(&regions, 1);
    let (mut app, source, shared) = columns_app::<Terrain>(files.clone(), false);
    until_installed(&mut app, &shared);
    shared.ask(&[
        ChunkKey::new(IVec3::new(0, 5, 0), 0),
        ChunkKey::new(IVec3::new(0, -2, 0), 1),
    ]);
    // Level 0: the chunk columns from x = -1 to 1 lie in the regions of
    // columns -1 to 1. Level 1: the chunk columns of 64 columns from x = -2 to
    // 2 lie in the regions of columns -2 to 2, of 2 level-0 regions each.
    let mut expected = square(-1, 1, 0);
    expected.extend(square(-2, 2, 1));
    until_resident(&mut app, &shared, &expected);
    run(&mut app, 10);

    let read = read(&source, &files, &regions);
    assert_eq!(
        sorted(read.iter().map(|(key, _)| *key).collect()),
        sorted(expected)
    );
    assert!(read.iter().all(|(_, reads)| *reads == 1), "{read:?}");
}

#[test]
fn a_key_coarser_than_the_top_level_reads_the_top_level() {
    let regions = grid();
    let files = columns_file(&regions, 1);
    let (mut app, source, shared) = columns_app::<Terrain>(files.clone(), false);
    until_installed(&mut app, &shared);
    let handle = shared.handle().unwrap();
    assert_eq!(handle.top_level(), Some(1));
    assert_eq!(handle.columns_at(IVec2::new(70, -5), 3), Some(at(2, -2, 1)));
    assert_eq!(handle.columns_at(IVec2::new(70, -5), 0), Some(at(2, -1, 0)));

    // A level-3 chunk spans 256 columns, so the key's chunk columns span the
    // columns from -256 to 511, which hold every listed level-1 region of
    // columns.
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 3)]);
    let expected = square(-4, 4, 1);
    until_resident(&mut app, &shared, &expected);
    run(&mut app, 10);
    let read: Vec<ColumnsKey> = read(&source, &files, &regions)
        .into_iter()
        .map(|(key, _)| key)
        .collect();
    assert_eq!(sorted(read), sorted(expected));
}

#[test]
fn an_unlisted_region_of_columns_answers_not_listed_with_no_fetch() {
    let regions = grid();
    let files = columns_file(&regions, 1);
    let (mut app, source, shared) = columns_app::<Terrain>(files.clone(), false);
    until_installed(&mut app, &shared);
    shared.ask(&[ChunkKey::new(IVec3::new(40, 0, 40), 0)]);
    run(&mut app, 30);
    assert!(matches!(
        shared.region(at(40, 40, 0)),
        RegionOfColumns::NotListed
    ));
    assert_eq!(read(&source, &files, &regions), []);
}

#[test]
fn the_handle_answers_not_yet_before_a_region_of_columns_lands_and_resident_after() {
    let regions = grid();
    let files = columns_file(&regions, 1);
    let held = path_of(&files, &flat(100));
    let (mut app, source, shared) = columns_app::<Terrain>(files, false);
    until_installed(&mut app, &shared);
    source.hold(&held);
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 0)]);
    update_until(&mut app, "the region of columns to be asked for", |_| {
        source.held_reads() == 1
    });
    run(&mut app, 10);
    assert!(matches!(
        shared.region(at(0, 0, 0)),
        RegionOfColumns::NotYet
    ));

    source.release(&held);
    until_resident(&mut app, &shared, &[at(0, 0, 0)]);
    assert_eq!(*resident(&shared, at(0, 0, 0)), flat(100));
}

#[test]
fn a_region_of_columns_leaves_once_no_wanted_key_reads_it() {
    let files = columns_file(&grid(), 1);
    let (mut app, _, shared) = columns_app::<Terrain>(files, false);
    until_installed(&mut app, &shared);
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 0)]);
    until_resident(&mut app, &shared, &[at(0, 0, 0)]);

    shared.ask(&[]);
    update_until(&mut app, "the region of columns to leave", |_| {
        matches!(shared.region(at(0, 0, 0)), RegionOfColumns::NotYet)
    });
}

#[test]
fn a_region_of_columns_the_reach_holds_stays_until_the_camera_moves_away() {
    let files = columns_file(&grid(), 1);
    let (mut app, _, shared) = columns_app::<Terrain>(files, true);
    until_installed(&mut app, &shared);
    // The camera is near the origin, so the world wants the chunk there, and
    // its region of columns comes. Once every chunk is in, nothing is
    // wanted, and the reach holds it.
    until_ready::<Terrain>(&mut app, &[IVec3::ZERO, IVec3::new(1, 0, 1)]);
    assert_eq!(
        get_voxel::<Terrain>(&mut app, IVec3::new(5, 5, 5)),
        WorldVoxel::Solid(STONE_INDEX),
        "the chunk reads its region of columns, whose surface is at 100"
    );
    run(&mut app, 30);
    assert_eq!(*resident(&shared, at(0, 0, 0)), flat(100));

    let far = Transform::from_xyz(40_000.0, 10.0, 40_000.0)
        .looking_at(Vec3::new(40_000.0, 0.0, 40_010.0), Vec3::Y);
    move_cameras::<Terrain>(&mut app, far);
    update_until(&mut app, "the region of columns to leave", |_| {
        matches!(shared.region(at(0, 0, 0)), RegionOfColumns::NotYet)
    });
}

#[test]
fn identical_regions_of_columns_share_one_arc_and_one_fetch() {
    let mut regions = grid();
    for (key, planes) in &mut regions {
        if [at(0, 0, 0), at(1, 0, 0)].contains(key) {
            *planes = flat(7);
        }
    }
    let files = columns_file(&regions, 1);
    let (mut app, source, shared) = columns_app::<Terrain>(files.clone(), false);
    until_installed(&mut app, &shared);
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 0)]);
    until_resident(&mut app, &shared, &[at(0, 0, 0), at(1, 0, 0)]);
    assert!(Arc::ptr_eq(
        &resident(&shared, at(0, 0, 0)),
        &resident(&shared, at(1, 0, 0))
    ));
    run(&mut app, 10);
    assert_eq!(source.reads(path_of(&files, &flat(7))), 1);
}

#[test]
fn the_fetch_order_takes_the_files_wanted_keys_and_the_handles_in_turn() {
    // A region of voxels and a region of columns at x = 0 and at x = 10,
    // each alone in its square, so each of the two keys reads one of each.
    let regions = [(at(0, 0, 0), flat(5)), (at(10, 0, 0), flat(6))];
    let mut content = columns_content(&regions, 0);
    content.voxels = Some(VoxelsContent {
        compression: Compression::None,
        regions: vec![IVec3::ZERO, IVec3::new(10, 0, 0)],
        // Each region of voxels holds its own floor, so they are two parts.
        voxel: Box::new(|position| match position.y == position.x.signum() {
            true => PaletteEntry::Material(STONE),
            false => PaletteEntry::Air,
        }),
    });
    let files = builder::build(&content);
    let voxel_part = |x: i32| {
        let manifest =
            crate::world_file::format::manifest::Manifest::parse(&files["manifest.json"])
                .unwrap();
        let index = manifest.voxel_section().unwrap();
        let crate::world_file::format::manifest::SectionContent::Keyed { index, .. } =
            index.content()
        else {
            unreachable!("the voxels are keyed");
        };
        let index = crate::world_file::format::part_index::RegionIndex::parse(
            &files[&index.index_path()],
        )
        .unwrap();
        let part = index
            .get(&crate::world_file::RegionKey {
                position: IVec3::new(x, 0, 0),
                level: 0,
            })
            .unwrap();
        format!("keep/{}", part.part_path())
    };
    let order = [
        voxel_part(0),
        path_of(&files, &flat(5)),
        voxel_part(10),
        path_of(&files, &flat(6)),
    ];
    let (mut app, source, shared) = columns_app::<OneFetch>(files, false);
    until_installed(&mut app, &shared);
    shared.ask(&[
        ChunkKey::new(IVec3::ZERO, 0),
        ChunkKey::new(IVec3::new(10, 0, 0), 0),
    ]);
    update_until(&mut app, "every region to be read", |_| {
        order.iter().all(|path| source.reads(path) == 1)
    });
    let read: Vec<String> = source
        .read_order()
        .into_iter()
        .map(|path| path.to_str().unwrap().to_owned())
        .filter(|path| order.contains(path))
        .collect();
    assert_eq!(read, order);
}

#[test]
fn a_missing_region_of_columns_answers_failed_is_reported_and_is_fetched_again_at_a_reload(
) {
    let files = columns_file(&grid(), 1);
    let path = path_of(&files, &flat(100));
    let (mut app, source, shared) = columns_app::<Terrain>(files, false);
    source.fail(&path, ReadFailure::NotFound);
    until_installed(&mut app, &shared);
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 0)]);
    update_until(&mut app, "the region of columns to fail", |_| {
        matches!(shared.region(at(0, 0, 0)), RegionOfColumns::Failed)
    });
    // The others aren't held back.
    until_resident(&mut app, &shared, &[at(1, 1, 0), at(-1, 0, 0)]);
    run(&mut app, 5);
    let failures: Vec<ObjectFailure> = shared
        .log
        .errors()
        .into_iter()
        .filter_map(|problem| match problem {
            WorldFileProblem::ObjectFailed(failure) => Some(failure),
            _ => None,
        })
        .collect();
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert_eq!(failures[0].section, Some(COLUMNS));
    assert_eq!(failures[0].key, Some(PartKey::Columns(at(0, 0, 0))));
    assert!(failures[0].permanent);
    assert_eq!(source.reads(&path), 1);

    source.stop_failing(&path);
    keep_file(&mut app).reload();
    until_resident(&mut app, &shared, &[at(0, 0, 0)]);
    assert_eq!(source.reads(&path), 2);
}

/// Records, when the world file of `app` is ready, what the handle of
/// `Server` answers for each of `keys`: its planes, decoded from what the
/// file keeps as stored, or `None` for any other answer.
fn answers_at_ready(
    app: &mut App,
    keys: Vec<ColumnsKey>,
) -> Arc<Mutex<Option<Vec<Option<ColumnPlanes>>>>> {
    let seen = Arc::new(Mutex::new(None));
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut ready: MessageReader<WorldFileReady>, server: Res<Server>| {
            if ready.read().count() == 0 {
                return;
            }
            let answers = keys
                .iter()
                .map(|&key| match server.shared.region(key) {
                    RegionOfColumns::Encoded(encoded) => Some(encoded.decode().unwrap()),
                    _ => None,
                })
                .collect();
            *record.lock().unwrap() = Some(answers);
        },
    );
    seen
}

#[test]
fn a_resident_file_has_every_region_of_columns_before_it_is_ready_as_stored() {
    let regions = grid();
    let files = columns_file(&regions, 1);
    let (mut app, source, shared) = columns_app::<Server>(files.clone(), false);
    let keys: Vec<ColumnsKey> = regions.iter().map(|(key, _)| *key).collect();
    let seen = answers_at_ready(&mut app, keys);
    update_until(&mut app, "the world file to be ready", |_| {
        seen.lock().unwrap().is_some()
    });
    let seen = seen.lock().unwrap().clone().unwrap();
    let expected: Vec<Option<ColumnPlanes>> = regions
        .iter()
        .map(|(_, planes)| Some(planes.clone()))
        .collect();
    assert_eq!(seen, expected);
    assert_eq!(read(&source, &files, &regions).len(), regions.len());

    let handle = shared.handle().unwrap();
    let RegionOfColumns::Encoded(encoded) = handle.region(at(0, 0, 0)) else {
        panic!("not encoded");
    };
    assert_eq!(encoded.bytes(), flat(100).encode());
    assert_eq!(encoded.compression(), "none");
    assert_eq!(encoded.region_edge(), EDGE);
    assert_eq!(encoded.lists().planes, ["surface"]);
}

/// Returns the voxel ranges `log` heard taken after the frame `after`.
fn took_after(log: &Log, after: u32) -> Vec<VoxelRange> {
    log.heard_after(after)
        .into_iter()
        .filter_map(|heard| match heard {
            Heard::Took(ranges) => Some(ranges),
            _ => None,
        })
        .flatten()
        .collect()
}

/// The voxels of the level-0 region of columns at `[x, z]`: its columns at
/// every height.
fn footprint(x: i32, z: i32) -> VoxelRange {
    let edge = EDGE as i32;
    VoxelRange::new(
        IVec3::new(x * edge, i32::MIN, z * edge),
        IVec3::new((x + 1) * edge, i32::MAX, (z + 1) * edge),
    )
}

/// Returns [`grid`] with the region of columns at `[0, 0]` at level 0 flat
/// at 50 rather than 100.
fn changed_grid() -> Vec<(ColumnsKey, ColumnPlanes)> {
    let mut regions = grid();
    regions[24].1 = flat(50);
    assert_eq!(regions[24].0, at(0, 0, 0));
    regions
}

/// Serves `files` as the next revision of the file of `app` and reloads it,
/// then runs `app` until `log` heard of the reload. Returns the frame the
/// reload started in.
fn reload_to(
    app: &mut App,
    source: &ScriptedSource,
    log: &Log,
    files: WrittenFiles,
) -> u32 {
    let start = log.frame();
    source.insert_world_file("keep", files);
    keep_file(app).reload();
    update_until(app, "the world file to reload", |_| {
        log.heard_after(start).contains(&Heard::Reloaded)
    });
    start
}

#[test]
fn a_reload_invalidates_a_changed_region_of_columns_at_every_height_and_keeps_the_rest() {
    let files = columns_file(&grid(), 1);
    let (mut app, source, shared) = columns_app::<Terrain>(files, false);
    until_installed(&mut app, &shared);
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 0)]);
    until_resident(&mut app, &shared, &square(-1, 1, 0));
    let kept = resident(&shared, at(1, 0, 0));
    let handle = shared.handle().unwrap();

    let changed = columns_file(&changed_grid(), 1);
    let start = reload_to(&mut app, &source, &shared.log, changed);
    run(&mut app, 3);
    assert_eq!(took_after(&shared.log, start), [footprint(0, 0)]);
    assert!(Arc::ptr_eq(&resident(&shared, at(1, 0, 0)), &kept));
    // The handle of the first install answers from the new revision.
    update_until(&mut app, "the changed region of columns to land", |_| {
        matches!(handle.region(at(0, 0, 0)), RegionOfColumns::Resident(_))
    });
    let RegionOfColumns::Resident(planes) = handle.region(at(0, 0, 0)) else {
        unreachable!("resident");
    };
    assert_eq!(*planes, flat(50));
}

/// Records what the handle of `Server` answers for the region of columns
/// at `[0, 0]` when the file of `app` reloads: the planes it keeps as
/// stored, decoded.
fn answer_at_reload(app: &mut App) -> Arc<Mutex<Option<ColumnPlanes>>> {
    let seen = Arc::new(Mutex::new(None));
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut reloaded: MessageReader<WorldFileReloaded>, server: Res<Server>| {
            if reloaded.read().count() == 0 {
                return;
            }
            if let RegionOfColumns::Encoded(encoded) = server.shared.region(at(0, 0, 0)) {
                *record.lock().unwrap() = Some(encoded.decode().unwrap());
            }
        },
    );
    seen
}

#[test]
fn a_reload_checks_the_size_of_an_already_decoded_region_of_columns() {
    let key = at(0, 0, 0);
    let mut files = columns_file(&[(key, flat(100))], 0);
    let (mut app, source, shared) = columns_app::<Terrain>(files.clone(), false);
    until_installed(&mut app, &shared);
    shared.ask(&[ChunkKey::new(IVec3::ZERO, 0)]);
    until_resident(&mut app, &shared, &[key]);
    misstate_part_size(&mut files, COLUMNS_KIND);
    reload_to(&mut app, &source, &shared.log, files);
    update_until(&mut app, "the region of columns to fail", |_| {
        matches!(shared.region(key), RegionOfColumns::Failed)
    });
    assert!(matches!(
        shared.log.errors().as_slice(),
        [WorldFileProblem::ObjectFailed(_)]
    ));
}

#[test]
fn a_resident_reload_checks_the_size_of_an_already_stored_region_of_columns() {
    let key = at(0, 0, 0);
    let mut files = columns_file(&[(key, flat(100))], 0);
    let (mut app, source, shared) = columns_app::<Server>(files.clone(), false);
    until_installed(&mut app, &shared);
    let file = keep_file(&mut app);
    let first = file.identity();
    misstate_part_size(&mut files, COLUMNS_KIND);
    source.insert_world_file("keep", files);
    file.reload();
    update_until(&mut app, "the size mismatch to be reported", |_| {
        !shared.log.errors().is_empty() || file.identity() != first
    });
    assert_eq!(file.identity(), first);
    assert!(matches!(
        shared.log.errors().as_slice(),
        [WorldFileProblem::ObjectFailed(_)]
    ));
    assert!(matches!(shared.region(key), RegionOfColumns::Encoded(_)));
}

#[test]
fn a_resident_reload_fetches_the_changed_regions_of_columns_before_it_swaps() {
    let (mut app, source, shared) =
        columns_app::<Server>(columns_file(&grid(), 1), false);
    let seen = answer_at_reload(&mut app);
    until_installed(&mut app, &shared);
    let changed = columns_file(&changed_grid(), 1);
    let held = path_of(&changed, &flat(50));
    source.hold(&held);
    source.insert_world_file("keep", changed);
    let start = shared.log.frame();
    keep_file(&mut app).reload();
    update_until(
        &mut app,
        "the changed region of columns to be asked for",
        |_| source.held_reads() == 1,
    );
    run(&mut app, 20);
    assert!(!shared.log.heard_after(start).contains(&Heard::Reloaded));
    let RegionOfColumns::Encoded(old) = shared.region(at(0, 0, 0)) else {
        panic!("not encoded");
    };
    assert_eq!(old.decode().unwrap(), flat(100));

    source.release(&held);
    update_until(&mut app, "the world file to reload", |_| {
        shared.log.heard_after(start).contains(&Heard::Reloaded)
    });
    assert_eq!(seen.lock().unwrap().clone(), Some(flat(50)));
}

#[test]
fn two_worlds_on_one_file_keep_the_union_of_their_regions_of_columns_and_each_hears_a_reload(
) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", columns_file(&grid(), 1));
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<Left>::minimal(),
        VoxelWorldPlugin::<Right>::minimal(),
    ));
    let left = app.world().resource::<Left>().shared();
    let right = app.world().resource::<Right>().shared();
    left.log.listen(&mut app);
    right.log.listen(&mut app);
    until_installed(&mut app, &left);
    update_until(&mut app, "the second owner to install", |_| {
        right.handle().is_some()
    });

    left.ask(&[ChunkKey::new(IVec3::new(-2, 0, -2), 0)]);
    right.ask(&[ChunkKey::new(IVec3::new(2, 0, 2), 0)]);
    let (wests, easts) = (square(-3, -1, 0), square(1, 3, 0));
    for shared in [&left, &right] {
        until_resident(&mut app, shared, &wests);
        until_resident(&mut app, shared, &easts);
    }
    run(&mut app, 10);
    for shared in [&left, &right] {
        until_resident(&mut app, shared, &wests);
        until_resident(&mut app, shared, &easts);
    }

    let start = reload_to(
        &mut app,
        &source,
        &left.log,
        columns_file(&changed_grid(), 1),
    );
    run(&mut app, 3);
    for shared in [&left, &right] {
        assert_eq!(took_after(&shared.log, start), [footprint(0, 0)]);
    }
}

/// A lit world over `bvw-test://keep` with a [`ColumnsOwner`], whose chunks
/// start at LOD level 2 around the camera and are at level 3 beyond.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone)]
struct LitTerrain {
    shared: Shared,
    owner: KindOwner<u8>,
}

#[cfg(feature = "light_propagation")]
impl Default for LitTerrain {
    fn default() -> Self {
        let shared = Shared::default();
        let owner = KindOwner::new(ColumnsOwner(shared.clone()));
        Self { shared, owner }
    }
}

#[cfg(feature = "light_propagation")]
impl VoxelWorldConfig for LitTerrain {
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
        generator(&self.shared, &self.owner, |file| file)
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / 32.0).floor().as_ivec3();
        if chunk_position.distance_squared(camera_chunk) < 4 * 4 {
            2
        } else {
            3
        }
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation {
            sky_fill: None,
            ..default()
        })
    }
}

#[cfg(feature = "light_propagation")]
#[test]
fn light_settles_over_regions_of_columns_with_no_level_0_one_fetched_when_chunks_start_at_level_2(
) {
    use super::super::chunk_keys;
    // Level 0 is flat at 1, and every coarser level at 0, so their parts
    // differ.
    let mut regions: Vec<(ColumnsKey, ColumnPlanes)> = square(-3, 3, 0)
        .into_iter()
        .map(|key| (key, flat(1)))
        .collect();
    for level in 1..=3 {
        let reach = 16 << level;
        regions.extend(
            square(-reach, reach, level)
                .into_iter()
                .map(|key| (key, flat(0))),
        );
    }
    let files = columns_file(&regions, 3);
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files.clone());
    // As `meshing_app` builds it, with the source registered before the
    // asset plugin.
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        bevy::image::ImagePlugin::default(),
        bevy::mesh::MeshPlugin,
        TransformPlugin,
        bevy::camera::CameraPlugin,
    ))
    .init_asset::<bevy::shader::Shader>()
    .add_plugins(VoxelWorldPlugin::with_config(LitTerrain::default()))
    .add_systems(Startup, spawn_camera::<LitTerrain>);

    let mut still = 0;
    let mut keys = chunk_keys::<LitTerrain>(&mut app);
    update_until(
        &mut app,
        "the world to stream in and its light to settle",
        |app| {
            let now = chunk_keys::<LitTerrain>(app);
            let ready = !now.is_empty()
                && now.iter().all(|key| {
                    chunk_status_of::<LitTerrain>(app, *key) == Some(ChunkStatus::Ready)
                });
            still = if ready && now == keys { still + 1 } else { 0 };
            keys = now;
            still >= 20
                && app
                    .world_mut()
                    .run_system_once(|voxel_world: VoxelWorld<LitTerrain>| {
                        voxel_world.light_is_settled()
                    })
                    .unwrap()
        },
    );
    assert!(keys.iter().all(|key| key.lod_level >= 2), "{keys:?}");
    assert_eq!(
        source.reads(path_of(&files, &flat(1))),
        0,
        "a level-0 part was read"
    );
    assert_eq!(source.reads(path_of(&files, &flat(0))), 1);
}
