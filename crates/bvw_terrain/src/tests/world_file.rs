//! A terrain read from a world file: the two steps, the kind owner's
//! judging, checking and installing, the regions of columns it keeps
//! resident, a file with no terrain, and the same voxels as the
//! precomputed terrain the file was written from
//!
//! Each test writes a world file with `bvw_world_file`'s builder, from a
//! `PrecomputedTerrain` and the settings it was made from, and serves it
//! from memory to headless worlds through an asset source of their own.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy::asset::io::AssetSourceBuilder;
use bevy::asset::io::file::FileAssetReader;
use bevy::asset::io::memory::{Dir, MemoryAssetReader};
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy_voxel_world::lifecycle_bench;
use bevy_voxel_world::prelude::*;
use bevy_voxel_world::world_file::{
    PrecomputedSection, PrecomputedState, RefusalReason, WorldFileError,
    WorldFileGenerator, WorldFileProblem, WorldFileReloaded, WorldFileState, WorldFiles,
};
use bvw_terrain_core::precompute::PrecomputedTerrain;
use bvw_terrain_core::settings::Fill;
use bvw_world_file::builder::{
    self, DerivedContent, OwnedContent, OwnedParts, VoxelsContent, WorldFileContent,
    WrittenFiles,
};
use bvw_world_file::paletted::PaletteEntry;
use bvw_world_file::precomputed_terrain::{
    COLUMN_PLANES, COLUMNS_KIND, HINT_BOUNDS, HINT_BOUNDS_KIND,
};
use bvw_world_file::{Compression, TERRAIN_KIND};
use serde_json::{Map, Value};

use super::stored::{
    EDGE, FROM, TO, around_the_surface, assert_same_voxels, chunk_columns, small,
};
use super::{hills, plain, precomputed};
use crate::Terrain;
use crate::terrain::Shared;

/// The asset source the tests serve their world files from.
const SOURCE: &str = "terrain-test";

/// Returns the path of the world file `name` in [`SOURCE`].
pub(super) fn path(name: &str) -> String {
    format!("{SOURCE}://{name}")
}

/// Returns `text` for as long as the tests run.
fn leaked(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

/// Returns `attributes` as the builder takes them.
fn attributes_of(attributes: Map<String, Value>) -> Vec<(&'static str, Value)> {
    attributes
        .into_iter()
        .map(|(name, value)| (leaked(&name), value))
        .collect()
}

/// Returns the bytes of `object`, a part the precompute deflated, inflated.
fn inflated(object: &bvw_terrain_core::precompute::Object) -> Vec<u8> {
    Compression::Deflate
        .decompress(object.bytes().to_vec(), usize::MAX)
        .expect("the precompute's parts inflate")
}

/// Returns the content of a world file holding the terrain of `result`:
/// its material table, its `bvw:terrain` section with the settings it was
/// made from, and its precomputed columns and hint bounds, their sources
/// stamped by the builder from the terrain section as built.
pub(super) fn content_of(result: &PrecomputedTerrain) -> WorldFileContent {
    let materials = result
        .materials()
        .entries()
        .iter()
        .map(|entry| (entry.id(), leaked(entry.name())))
        .collect();
    let settings = OwnedContent {
        kind: TERRAIN_KIND,
        encoding: "application/json",
        compression: Compression::None,
        required: true,
        attributes: vec![("algorithm_version", Value::from(0))],
        parts: OwnedParts::Unkeyed(result.settings().to_bytes()),
    };
    let columns = OwnedContent {
        kind: COLUMNS_KIND,
        encoding: COLUMN_PLANES,
        compression: Compression::Deflate,
        required: false,
        attributes: attributes_of(
            result
                .columns_attributes()
                .expect("the result keeps columns"),
        ),
        parts: OwnedParts::Columns(
            result
                .columns()
                .iter()
                .map(|(key, object)| (*key, inflated(object)))
                .collect(),
        ),
    };
    let hint_bounds = OwnedContent {
        kind: HINT_BOUNDS_KIND,
        encoding: HINT_BOUNDS,
        compression: Compression::Deflate,
        required: false,
        attributes: attributes_of(
            result
                .hint_bounds_attributes()
                .expect("the result keeps hint bounds"),
        ),
        parts: OwnedParts::Unkeyed(inflated(
            result.hint_bounds().expect("the result keeps hint bounds"),
        )),
    };
    WorldFileContent {
        region_edge: result.region_edge(),
        materials: Some(materials),
        owned: vec![settings],
        derived: vec![
            DerivedContent {
                section: columns,
                sources: vec![0],
            },
            DerivedContent {
                section: hint_bounds,
                sources: vec![0],
            },
        ],
        ..WorldFileContent::default()
    }
}

/// Returns the world file of `result`'s terrain, built.
pub(super) fn file_of(result: &PrecomputedTerrain) -> WrittenFiles {
    builder::build(&content_of(result))
}

/// Makes the generator of a world.
type Make = Arc<dyn Fn() -> Box<dyn VoxelWorldGenerator<u32>> + Send + Sync>;

/// A world whose generator a test makes, `N` telling worlds of one app
/// apart: 4 chunks out, level 0 within 2 chunks of the camera, level 1
/// within 4 and level 2 beyond. World [`LIT`] propagates light, as the
/// plugin reads a config's light from its default.
#[derive(Resource, Clone, Default)]
pub(super) struct FileWorld<const N: u8> {
    make: Option<Make>,
}

/// The world `N` that propagates light, with `light_propagation`.
pub(super) const LIT: u8 = u8::MAX;

impl<const N: u8> VoxelWorldConfig for FileWorld<N> {
    type MaterialIndex = u32;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        4
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn chunk_lod(&self, position: IVec3, _: Option<LodLevel>, camera: Vec3) -> LodLevel {
        let camera = (camera / 32.0).floor().as_ivec3();
        match (position - camera).abs().max_element() {
            0..2 => 0,
            2..4 => 1,
            _ => 2,
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u32> {
        (self.make.as_ref().expect("the test makes the generator"))()
    }

    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        (N == LIT).then(LightPropagation::default)
    }
}

/// The world file problems an app heard, as sentences.
#[derive(Resource, Clone, Default)]
pub(super) struct Heard(Arc<Mutex<Vec<String>>>);

impl Heard {
    pub(super) fn sentences(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

/// What an app serves from [`SOURCE`], which a test writes a new revision
/// of a world file into.
#[derive(Resource, Clone)]
pub(super) struct Served(Dir);

impl Served {
    /// Writes `files` as the world file `name`, over whatever it held: its
    /// objects beside the old ones, and its manifest in place of the old.
    pub(super) fn insert(&self, name: &str, files: &WrittenFiles) {
        for (path, bytes) in files {
            self.0
                .insert_asset(&Path::new(name).join(path), bytes.clone());
        }
    }
}

/// How many times each app heard that one of its world files reloaded.
#[derive(Resource, Clone, Default)]
pub(super) struct Reloads(Arc<AtomicUsize>);

impl Reloads {
    pub(super) fn count(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// Returns an app with no world yet that serves `files`, each a world file
/// and its name, from [`SOURCE`], and hears every world file problem and
/// reload.
pub(super) fn app_serving(files: &[(&str, &WrittenFiles)]) -> App {
    let dir = Dir::default();
    let served = Served(dir.clone());
    for (name, written) in files {
        served.insert(name, written);
    }
    let mut app = app_over(AssetSourceBuilder::new(move || {
        Box::new(MemoryAssetReader { root: dir.clone() })
    }));
    app.insert_resource(served);
    app
}

/// Returns an app with no world yet that reads the world files in the
/// directory `root` on disk from [`SOURCE`], each named by its directory
/// there, and hears every world file problem and reload.
pub(super) fn app_reading(root: &Path) -> App {
    let root = root.to_owned();
    app_over(AssetSourceBuilder::new(move || {
        Box::new(FileAssetReader::new(&root))
    }))
}

/// Returns an app with no world yet whose asset source [`SOURCE`] `source`
/// builds, which hears every world file problem and reload.
fn app_over(source: AssetSourceBuilder) -> App {
    let mut app = App::new();
    app.register_asset_source(SOURCE, source);
    let heard = Heard::default();
    app.add_plugins((MinimalPlugins, TransformPlugin, AssetPlugin::default()))
        .insert_resource(heard)
        .insert_resource(Reloads::default())
        .add_systems(
            Update,
            |mut errors: MessageReader<WorldFileError>, heard: Res<Heard>| {
                for error in errors.read() {
                    heard.0.lock().unwrap().push(error.error.to_string());
                }
            },
        )
        .add_systems(
            Update,
            |mut reloaded: MessageReader<WorldFileReloaded>, reloads: Res<Reloads>| {
                for _ in reloaded.read() {
                    reloads.0.fetch_add(1, Ordering::Relaxed);
                }
            },
        );
    app
}

/// Adds to `app` a world `N` whose generator `make` makes, with a camera at
/// `camera` when there's one.
pub(super) fn add_world<const N: u8>(
    app: &mut App,
    make: impl Fn() -> Box<dyn VoxelWorldGenerator<u32>> + Send + Sync + 'static,
    camera: Option<Vec3>,
) {
    app.add_plugins(VoxelWorldPlugin::<FileWorld<N>>::minimal())
        .insert_resource(FileWorld::<N> {
            make: Some(Arc::new(make)),
        });
    if let Some(at) = camera {
        let transform = Transform::from_translation(at);
        app.world_mut().spawn((
            Camera3d::default(),
            transform,
            GlobalTransform::from(transform),
            VoxelWorldCamera::<FileWorld<N>>::default(),
        ));
    }
}

/// Runs `app` until `done`, for at most 10 minutes.
pub(super) fn update_until(
    app: &mut App,
    what: &str,
    mut done: impl FnMut(&mut App) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(600);
    loop {
        app.update();
        if done(app) {
            return;
        }
        assert!(Instant::now() < deadline, "{what} never came");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Returns the state of the world file `name` of `app`.
pub(super) fn state_of(app: &mut App, name: &str) -> WorldFileState {
    state_as::<u32>(app, name)
}

/// Returns the state of the world file `name` of `app`, opened by worlds
/// of the material index `I`.
pub(super) fn state_as<I: Copy + Send + Sync + 'static>(
    app: &mut App,
    name: &str,
) -> WorldFileState {
    let path = path(name);
    app.world_mut()
        .run_system_once(move |files: WorldFiles<I>| {
            files
                .get(path.clone())
                .map_or(WorldFileState::Loading, |file| file.state())
        })
        .unwrap()
}

/// Runs `app` until the world file `name` is ready or failed, and returns
/// its state.
pub(super) fn until_settled(app: &mut App, name: &str) -> WorldFileState {
    until_settled_as::<u32>(app, name)
}

/// Runs `app` until the world file `name`, opened by worlds of the material
/// index `I`, is ready or failed, and returns its state.
pub(super) fn until_settled_as<I: Copy + Send + Sync + 'static>(
    app: &mut App,
    name: &str,
) -> WorldFileState {
    let mut state = WorldFileState::Loading;
    update_until(app, "the world file to settle", |app| {
        state = state_as::<I>(app, name);
        state != WorldFileState::Loading
    });
    state
}

/// Returns the reasons the world file `name` of `app` is refused for.
pub(super) fn reasons_of(app: &mut App, name: &str) -> Vec<RefusalReason> {
    match until_settled(app, name) {
        WorldFileState::Failed(WorldFileProblem::Refused(refusal)) => refusal.reasons,
        other => panic!("the world file is {other:?}, not refused"),
    }
}

/// Runs `app` until nothing of world `N` is in flight for 3 frames running.
pub(super) fn until_streamed<const N: u8>(app: &mut App) {
    let mut quiet = 0;
    update_until(app, "the world to stream", |app| {
        quiet = match lifecycle_bench::in_flight::<FileWorld<N>>(app.world()) == (0, 0) {
            true => quiet + 1,
            false => 0,
        };
        quiet >= 3
    });
}

/// Returns the voxel at `position` of world `N` of `app`.
pub(super) fn get_voxel<const N: u8>(app: &mut App, position: IVec3) -> WorldVoxel<u32> {
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<FileWorld<N>>| {
            voxel_world.get_voxel(position)
        })
        .unwrap()
}

/// A terrain's answers counted: those with voxels, and the `NotYet`s, both
/// before its owner installed and after.
#[derive(Clone, Default)]
pub(super) struct Counts {
    pub voxels: Arc<AtomicUsize>,
    pub waiting: Arc<AtomicUsize>,
    pub not_yet: Arc<AtomicUsize>,
    /// Every key answered with voxels, in turn.
    pub answered: Arc<Mutex<Vec<ChunkKey>>>,
}

/// A terrain that counts its answers, and keeps every other call as the
/// terrain makes it.
pub(super) struct Counted {
    terrain: Terrain<u32>,
    counts: Counts,
}

impl Counted {
    pub(super) fn new(terrain: Terrain<u32>, counts: Counts) -> Self {
        Self { terrain, counts }
    }
}

impl VoxelWorldGenerator<u32> for Counted {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u32>> {
        let installed = self.terrain.shared_state().state_now().is_some();
        let answer = self.terrain.chunk(key);
        if let ChunkAnswer::Voxels(_) = &answer {
            self.counts.answered.lock().unwrap().push(key);
        }
        let count = match (&answer, installed) {
            (ChunkAnswer::Voxels(_), _) => &self.counts.voxels,
            (ChunkAnswer::NotYet, false) => &self.counts.waiting,
            (ChunkAnswer::NotYet, true) => &self.counts.not_yet,
        };
        count.fetch_add(1, Ordering::Relaxed);
        answer
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u32> {
        self.terrain.fill_hint(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        self.terrain.want(wanted);
    }

    fn reach(&self, reach: &StreamingReach) {
        self.terrain.reach(reach);
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        self.terrain.take_invalidations()
    }
}

/// Returns the generator of the world file `name`, binding each material
/// to its ID.
pub(super) fn file_generator(name: &str) -> WorldFileGenerator<u32> {
    WorldFileGenerator::new(path(name), |material| Some(material.id()))
}

/// A terrain's place, which a world's generator fills when it's made, so
/// that a test reads the terrain its world streams.
#[derive(Clone, Default)]
pub(super) struct Kept(Arc<Mutex<Option<Arc<Shared<u32>>>>>);

impl Kept {
    /// Keeps what `terrain` shares.
    pub(super) fn keep(&self, terrain: &Terrain<u32>) {
        *self.0.lock().unwrap() = Some(Arc::clone(terrain.shared_state()));
    }

    /// Returns a view of the kept terrain: a terrain answering as it does.
    pub(super) fn terrain(&self) -> Terrain<u32> {
        let shared = self
            .0
            .lock()
            .unwrap()
            .clone()
            .expect("the world made its terrain");
        Terrain::with_shared(shared)
    }
}

/// Returns a maker of the two steps over the world file `name`: the
/// terrain's owner registered on its generator, and the terrain beneath
/// it, counted into `counts` and kept in `kept`. The file is resident when
/// `resident` is.
pub(super) fn two_steps(
    name: &str,
    resident: bool,
    counts: Counts,
    kept: Kept,
) -> impl Fn() -> Box<dyn VoxelWorldGenerator<u32>> + Send + Sync + 'static {
    let name = name.to_owned();
    move || {
        let terrain = Terrain::new();
        kept.keep(&terrain);
        let mut file = file_generator(&name).with_owner(terrain.owner());
        if resident {
            file = file.resident();
        }
        Box::new(file.with_fallback(Counted::new(terrain, counts.clone())))
    }
}

/// Returns an app whose world 0 reads the world file `files`, named
/// `terrain`, through the two steps, resident when `resident` is, with a
/// camera at `camera` when there's one, and the terrain its world reads.
pub(super) fn terrain_app(
    files: &WrittenFiles,
    resident: bool,
    camera: Option<Vec3>,
) -> (App, Terrain<u32>, Counts) {
    let mut app = app_serving(&[("terrain", files)]);
    let (counts, kept) = (Counts::default(), Kept::default());
    add_world::<0>(
        &mut app,
        two_steps("terrain", resident, counts.clone(), kept.clone()),
        camera,
    );
    app.update();
    (app, kept.terrain(), counts)
}

/// Returns the first lookup `terrain` gives `key`, asking until it has its
/// voxels, running `app` meanwhile.
pub(super) fn lookup_when_in(
    app: &mut App,
    terrain: &Terrain<u32>,
    key: ChunkKey,
) -> VoxelLookupFn<u32> {
    let mut lookup = None;
    update_until(app, "the key's voxels", |_| {
        if let ChunkAnswer::Voxels(voxels) = terrain.chunk(key) {
            lookup = Some(voxels);
        }
        lookup.is_some()
    });
    lookup.unwrap()
}

/// Returns the bar-weight stack over the small rectangle with `fill`,
/// precomputed at the least region edge a world file allows.
pub(super) fn small_result(fill: Fill) -> PrecomputedTerrain {
    precomputed(small(fill), EDGE)
}

/// A file's terrain answers `NotYet` and hints `Unknown` until its owner
/// installs it, as `Terrain::new` does with no file; the file's own hints
/// go from `Unknown` to `Uniform` before the terrain answers any key; and
/// no key is answered with voxels before the install.
#[test]
fn until_its_owner_installs_the_terrain_answers_not_yet_and_hints_unknown() {
    let alone = Terrain::<u32>::new();
    let high = ChunkKey::new(IVec3::new(0, 40, 0), 0);
    assert!(matches!(alone.chunk(high), ChunkAnswer::NotYet));
    assert_eq!(alone.fill_hint(high), FillHint::Unknown);

    let (mut app, terrain, counts) = terrain_app(
        &file_of(&small_result(Fill::Floor)),
        false,
        Some(Vec3::new(5.0, 40.0, 5.0)),
    );
    let mut hints = Vec::new();
    update_until(&mut app, "the file to be ready", |app| {
        hints.push(terrain.fill_hint(high));
        state_of(app, "terrain") == WorldFileState::Ready
    });
    // Before the install, no key is answered with voxels, and the hint of a
    // chunk far above the terrain is `Unknown`, then `Uniform` once
    // installed, before any answer.
    assert_eq!(hints[0], FillHint::Unknown);
    let installed = hints
        .iter()
        .position(|hint| *hint != FillHint::Unknown)
        .unwrap_or(hints.len());
    assert!(
        hints[installed..]
            .iter()
            .all(|hint| *hint == FillHint::Uniform(WorldVoxel::Unset)),
        "{hints:?}"
    );
    assert!(
        counts.waiting.load(Ordering::Relaxed) > 0,
        "the terrain waited"
    );
    assert_eq!(
        terrain.fill_hint(high),
        FillHint::Uniform(WorldVoxel::Unset)
    );
    until_streamed::<0>(&mut app);
    assert!(counts.voxels.load(Ordering::Relaxed) > 0);
}

/// Over a world file written from a `PrecomputedTerrain`, `Terrain::new`
/// gives the voxels `Terrain::precomputed` gives over that result, bit for
/// bit, for every chunk at levels 0 to 5 within the small rectangle and
/// across its edge, from below the base top up past the surface, with a
/// `floor` fill and with `none`.
#[test]
fn a_world_files_terrain_gives_the_voxels_of_the_precomputed_terrain() {
    for fill in [Fill::Floor, Fill::None] {
        let result = small_result(fill);
        let (mut app, terrain, counts) = terrain_app(&file_of(&result), true, None);
        assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
        let precomputed = Terrain::precomputed(result, |material| Some(material.id()))
            .expect("the result is accepted");
        for level in 0..=5u8 {
            for first in chunk_columns(level, FROM, TO) {
                let keys = around_the_surface(&precomputed, level, first);
                let at = format!("{fill:?}, level {level}");
                assert_same_voxels(&terrain, &precomputed, &keys, &at);
                for key in keys {
                    assert_eq!(
                        terrain.fill_hint(key),
                        precomputed.fill_hint(key),
                        "{at}: {key:?}"
                    );
                }
            }
        }
        // A resident file's terrain never answers `NotYet` once installed.
        assert_eq!(counts.not_yet.load(Ordering::Relaxed), 0);
    }
}

/// The owner claims the terrain's three kinds, every call of `owner` gives
/// the one owner, and registering it on a second generator panics with the
/// panic of kind owners, naming both files.
#[test]
fn the_owner_claims_the_terrains_kinds_and_belongs_to_one_generator() {
    let terrain = Terrain::<u32>::new();
    let mut kinds = terrain.owner().kinds().to_vec();
    kinds.sort();
    assert_eq!(
        kinds,
        [
            "bvw:terrain",
            "bvw:terrain-columns",
            "bvw:terrain-hint-bounds"
        ]
    );
    let _first = file_generator("a").with_owner(terrain.owner());
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        file_generator("b").with_owner(terrain.owner())
    }))
    .err()
    .expect("a second registration panics");
    let message = panic.downcast_ref::<String>().unwrap();
    assert!(
        message.contains("terrain-test://a") && message.contains("terrain-test://b"),
        "{message}"
    );
}

/// A file with no `bvw:terrain` section gives an empty terrain: the file
/// is ready, and the terrain answers and hints `Unset` everywhere, so a
/// flat generator beneath it shows.
#[test]
fn a_file_with_no_terrain_gives_an_empty_terrain_the_generator_beneath_shows_through() {
    let content = WorldFileContent {
        materials: Some(vec![(0, "stone")]),
        ..WorldFileContent::default()
    };
    let files = builder::build(&content);
    let mut app = app_serving(&[("empty", &files)]);
    let kept = Kept::default();
    let keeping = kept.clone();
    add_world::<0>(
        &mut app,
        move || {
            let terrain = Terrain::new();
            keeping.keep(&terrain);
            let file = file_generator("empty").with_owner(terrain.owner());
            let flat = generator_fn(|_| {
                |position: IVec3| match position.y < 0 {
                    true => WorldVoxel::Solid(7),
                    false => WorldVoxel::Air,
                }
            });
            Box::new(file.with_fallback(terrain.with_fallback(flat)))
        },
        Some(Vec3::new(5.0, 10.0, 5.0)),
    );
    assert_eq!(until_settled(&mut app, "empty"), WorldFileState::Ready);
    let terrain = kept.terrain();
    for key in [
        ChunkKey::new(IVec3::new(0, -1, 0), 0),
        ChunkKey::new(IVec3::new(4, 4, -8), 2),
    ] {
        assert_eq!(terrain.fill_hint(key), FillHint::Uniform(WorldVoxel::Unset));
        let ChunkAnswer::Voxels(mut voxels) = terrain.chunk(key) else {
            panic!("the empty terrain answers {key:?}");
        };
        assert_eq!(voxels(key.min_voxel()), WorldVoxel::Unset);
    }
    until_streamed::<0>(&mut app);
    assert_eq!(
        get_voxel::<0>(&mut app, IVec3::new(3, -2, 3)),
        WorldVoxel::Solid(7)
    );
    assert_eq!(
        get_voxel::<0>(&mut app, IVec3::new(3, 2, 3)),
        WorldVoxel::Air
    );
}

/// A file with the section and no owner for it is refused, naming the
/// kind, with the terrain absent.
#[test]
fn a_file_with_a_terrain_and_no_owner_for_it_is_refused_naming_the_kind() {
    let files = file_of(&small_result(Fill::Floor));
    let mut app = app_serving(&[("terrain", &files)]);
    add_world::<0>(&mut app, || Box::new(file_generator("terrain")), None);
    let reasons = reasons_of(&mut app, "terrain");
    assert!(
        matches!(&reasons[..], [RefusalReason::NoKindOwner { kind, generator: 1, .. }]
            if kind == "bvw:terrain"),
        "{reasons:?}"
    );
}

/// Returns the entry of the section of `kind` in `manifest`.
pub(super) fn entry_of<'a>(manifest: &'a mut Value, kind: &str) -> &'a mut Value {
    manifest["sections"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|entry| entry["kind"] == kind)
        .unwrap()
}

/// Rewrites the manifest of `files` with `edit`.
pub(super) fn edit_manifest(files: &mut WrittenFiles, edit: impl FnOnce(&mut Value)) {
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    edit(&mut manifest);
    files.insert(
        "manifest.json".into(),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    );
}

/// Returns the reasons the world file `files` is refused for, read through
/// the two steps.
fn refused(files: &WrittenFiles) -> Vec<RefusalReason> {
    let (mut app, _, _) = terrain_app(files, false, None);
    reasons_of(&mut app, "terrain")
}

/// The owner judges the terrain's algorithm version, and refuses one it
/// doesn't make, naming both numbers.
#[test]
fn a_terrain_of_an_algorithm_version_this_release_doesnt_make_is_refused() {
    let mut content = content_of(&small_result(Fill::Floor));
    content.owned[0].attributes = vec![("algorithm_version", Value::from(1))];
    let reasons = refused(&builder::build(&content));
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert!(
        reasons[0].to_string().ends_with(
            "can't use it: needs terrain algorithm version 1, this reader makes 0"
        ),
        "{}",
        reasons[0]
    );
}

/// Columns lacking a plane this release reads are stale, and refuse the
/// file through the reason for a stale precomputed terrain.
#[test]
fn columns_lacking_a_plane_this_release_reads_are_stale() {
    for missing in ["flow", "river_offset_x", "river_offset_z"] {
        let mut files = file_of(&small_result(Fill::Floor));
        edit_manifest(&mut files, |manifest| {
            let planes = &mut entry_of(manifest, COLUMNS_KIND)["attributes"]["planes"];
            planes
                .as_array_mut()
                .unwrap()
                .retain(|plane| plane != missing);
        });
        let reasons = refused(&files);
        assert!(
            matches!(
                &reasons[..],
                [RefusalReason::StalePrecomputedTerrain {
                    columns: PrecomputedState::Stale,
                    hint_bounds: PrecomputedState::Fresh,
                    ..
                }]
            ),
            "missing {missing}: {reasons:?}"
        );
        let message = reasons[0].to_string();
        assert!(
            message.ends_with(
                "since the terrain's precomputed columns are stale: open the file \
                 in the editor to precompute them"
            ),
            "missing {missing}: {message}"
        );
    }
}

/// Settings the one checker refuses refuse the file, listing every problem
/// with where it is.
#[test]
fn settings_the_checker_refuses_refuse_the_file_listing_each_problem() {
    let result = small_result(Fill::Floor);
    let mut content = content_of(&result);
    let mut json: Value = serde_json::from_slice(&result.settings().to_bytes()).unwrap();
    let stack = json["stack"].as_array_mut().unwrap();
    let layer = stack
        .iter_mut()
        .find(|entry| entry["entry"] == "noise_layer")
        .expect("the stack has a noise layer");
    layer["name"] = "Hills".into();
    layer["opacity"] = 1.4.into();
    // The builder stamps the precomputed sections as made from the settings
    // as written, so only the settings are wrong.
    content.owned[0].parts = OwnedParts::Unkeyed(serde_json::to_vec(&json).unwrap());
    let reasons = refused(&builder::build(&content));
    assert!(
        matches!(&reasons[..], [RefusalReason::CheckProblems { kind, .. }] if kind == TERRAIN_KIND),
        "{reasons:?}"
    );
    assert!(
        reasons[0]
            .to_string()
            .ends_with("noise layer \"Hills\": opacity 1.4 is outside 0..1"),
        "{}",
        reasons[0]
    );
}

/// A soil layer whose thickness follows a noise field, and a file with
/// those settings but with columns made before the field was added.
fn missing_noise_field() -> (bvw_terrain_core::TerrainSettings, WrittenFiles) {
    // Columns made from settings with no noise field.
    let result = precomputed(plain(10.3, Vec::new(), [-100, -100], [100, 100]), EDGE);
    let mut settings = result.settings().clone();
    // A noise field, and a soil layer whose thickness follows it, which the
    // columns don't keep.
    settings.noise_fields = vec![super::noise_field(1, 7)];
    let thickness = super::over(super::key(1), &[(-1.0, 1.0), (1.0, 3.0)]);
    settings.soil_layers = vec![super::stacks::soil_layer(
        5,
        settings.base_material,
        thickness,
    )];
    let mut content = content_of(&result);
    content.owned[0].parts = OwnedParts::Unkeyed(settings.to_bytes());
    (settings, builder::build(&content))
}

/// Columns that keep no plane of a noise field the settings follow are
/// stale: a check problem of the settings that says so.
#[test]
fn columns_lacking_a_noise_field_the_settings_follow_are_stale() {
    let (_, files) = missing_noise_field();
    let reasons = refused(&files);
    assert!(
        matches!(&reasons[..], [RefusalReason::CheckProblems { kind, .. }] if kind == TERRAIN_KIND),
        "{reasons:?}"
    );
    let text = reasons[0].to_string();
    assert!(
        text.contains(
            "the terrain's precomputed columns are stale: they keep no noise field "
        ) && text.ends_with(
            "which the settings follow: open the file in the editor to precompute them"
        ),
        "{text}"
    );
}

#[test]
fn a_reload_validates_unchanged_settings_against_the_new_columns() {
    let (settings, bad) = missing_noise_field();
    let files = file_of(&precomputed(settings, EDGE));
    let (mut app, _, _) = terrain_app(&files, false, None);
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u32>| files.get(path("terrain")).unwrap())
        .unwrap();
    let identity = file.identity();
    app.world().resource::<Served>().insert("terrain", &bad);
    file.reload();
    update_until(&mut app, "a reload or a refusal", |app| {
        app.world().resource::<Reloads>().count() > 0
            || !app.world().resource::<Heard>().sentences().is_empty()
    });
    assert_eq!(file.identity(), identity);
    assert_eq!(app.world().resource::<Reloads>().count(), 0);
    let problems = app.world().resource::<Heard>().sentences();
    assert!(
        problems
            .iter()
            .any(|message| message.contains("no noise field")),
        "{problems:?}"
    );
}

/// Columns that keep no plane of a value map the settings follow are
/// stale, as for a noise field.
#[test]
fn columns_lacking_a_value_map_the_settings_follow_are_stale() {
    // Columns made from settings that follow no value map.
    let result = small_result(Fill::Floor);
    let mut content = content_of(&result);
    content.owned[0].parts = OwnedParts::Unkeyed(super::painting::wet().to_bytes());
    let reasons = refused(&builder::build(&content));
    let text = reasons[0].to_string();
    assert!(
        text.contains(&format!(
            "the terrain's precomputed columns are stale: they keep no value map {}, \
             which the settings follow",
            super::painting::wetness()
        )),
        "{text}"
    );
}

/// Over a world file written from a `PrecomputedTerrain` that keeps a
/// value map a material rule follows, and whose surface follows it too,
/// `Terrain::new` gives the voxels `Terrain::precomputed` gives, at levels
/// 0 to 2: the game reads the value map's plane, and needs none of its
/// cells.
#[test]
fn a_world_files_terrain_reads_its_kept_value_maps() {
    use super::painting::{painted, section, wet};
    let result = super::precomputed_with(wet(), vec![section(painted())], EDGE);
    assert_eq!(
        result.columns_attributes().expect("columns")["value_maps"],
        serde_json::json!([super::painting::wetness().to_string()])
    );
    let (mut app, terrain, _) = terrain_app(&file_of(&result), true, None);
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    let precomputed = Terrain::precomputed(result, |material| Some(material.id()))
        .expect("the result is accepted");
    for level in 0..=2u8 {
        for first in chunk_columns(level, FROM, TO) {
            let keys = around_the_surface(&precomputed, level, first);
            assert_same_voxels(&terrain, &precomputed, &keys, &format!("level {level}"));
        }
    }
}

/// Hint tables over a rectangle 2²⁰ voxels a side can't be made, and
/// refuse the file naming the size they need, rather than abort. The
/// tests can't count on so large an allocation failing, so their tables
/// are capped at 8 GiB.
#[test]
fn hint_tables_that_cant_be_made_refuse_the_file_naming_their_size() {
    let result = small_result(Fill::Floor);
    let mut settings = result.settings().clone();
    settings.rectangle = super::rectangle([0, 0], [1 << 20, 1 << 20]);
    let mut content = content_of(&result);
    content.owned[0].parts = OwnedParts::Unkeyed(settings.to_bytes());
    let reasons = refused(&builder::build(&content));
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert!(
        reasons[0].to_string().ends_with(
            "the terrain's hint tables need 63.0 GB, more than this machine can give"
        ),
        "{}",
        reasons[0]
    );
}

/// A file whose columns index object is missing is refused, naming the
/// failure, through BVW's reason for an unreadable precomputed terrain.
#[test]
fn a_file_whose_columns_index_is_missing_is_refused_naming_the_failure() {
    let mut files = file_of(&small_result(Fill::Floor));
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let hash = entry_of(&mut manifest, COLUMNS_KIND)["index"]["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    files.remove(&format!("objects/{hash}.json")).unwrap();
    let reasons = refused(&files);
    assert!(
        matches!(
            &reasons[..],
            [RefusalReason::UnreadablePrecomputedTerrain {
                which: PrecomputedSection::Columns,
                generator: 1,
                ..
            }]
        ),
        "{reasons:?}"
    );
    assert!(
        reasons[0].to_string().contains(&format!(
            "since the terrain's precomputed columns can't be read: object {hash} failed: "
        )),
        "{}",
        reasons[0]
    );
}

/// Two worlds that open one path with one material index share the file,
/// and each registers its own terrain's owner: each terrain gets its own
/// settings and tables, and neither answers from the other's state.
#[test]
fn two_worlds_on_one_file_each_get_their_own_terrain() {
    let files = file_of(&small_result(Fill::Floor));
    let mut app = app_serving(&[("terrain", &files)]);
    let kept = [Kept::default(), Kept::default()];
    let camera = Some(Vec3::new(5.0, 40.0, 5.0));
    add_world::<0>(
        &mut app,
        two_steps("terrain", false, Counts::default(), kept[0].clone()),
        camera,
    );
    add_world::<1>(
        &mut app,
        two_steps("terrain", false, Counts::default(), kept[1].clone()),
        camera,
    );
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    let terrains = kept.map(|kept| kept.terrain());
    let states = terrains
        .each_ref()
        .map(|terrain| terrain.shared_state().state_now().expect("installed"));
    assert!(!Arc::ptr_eq(&states[0], &states[1]));
    assert!(!Arc::ptr_eq(
        terrains[0].shared_state(),
        terrains[1].shared_state()
    ));
    let key = ChunkKey::new(IVec3::new(0, 0, 0), 0);
    let mut lookups = [0, 1].map(|n| lookup_when_in(&mut app, &terrains[n], key));
    for position in super::cells(key) {
        assert_eq!(lookups[0](position), lookups[1](position), "{position}");
    }
}

/// Beneath a file with no voxels of its own, which hints `Unset` over
/// everything, `WithFallback` never asks the file about most keys, and the
/// terrain's own `want` keeps the regions of columns they read resident:
/// keys answer `NotYet` until their regions of columns arrive, and every
/// chunk in view arrives.
#[test]
fn beneath_a_file_with_no_voxels_every_chunk_in_view_arrives() {
    let result = precomputed(hills([-300, -300], [300, 300]), EDGE);
    let (mut app, _, counts) =
        terrain_app(&file_of(&result), false, Some(Vec3::new(5.0, 60.0, 5.0)));
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    until_streamed::<0>(&mut app);
    let voxels = counts.voxels.load(Ordering::Relaxed);
    assert!(voxels > 20, "{voxels} keys answered");
    assert!(
        counts.not_yet.load(Ordering::Relaxed) > 0,
        "keys waited for their regions of columns"
    );
}

/// A region of columns whose object is missing fails for good and leaves a
/// hole: each key at level 0 that reads it answers `NotYet`, a key that
/// doesn't answers, and the world file reports the failure.
#[test]
fn a_region_of_columns_that_fails_for_good_leaves_a_hole() {
    let result = precomputed(hills([-300, -300], [300, 300]), EDGE);
    let mut files = file_of(&result);
    // The part of the level-0 region of columns at the origin.
    let manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let index_hash = manifest["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["kind"] == COLUMNS_KIND)
        .unwrap()["index"]["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let index: Value =
        serde_json::from_slice(&files[&format!("objects/{index_hash}.json")]).unwrap();
    let part = index["parts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|part| part["columns"] == serde_json::json!([0, 0]) && part["level"] == 0)
        .expect("the index lists the region")["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let paths: Vec<String> = files
        .keys()
        .filter(|path| path.starts_with(&format!("objects/{part}")))
        .cloned()
        .collect();
    assert_eq!(paths.len(), 1);
    files.remove(&paths[0]);

    let (mut app, terrain, _) =
        terrain_app(&files, false, Some(Vec3::new(5.0, 60.0, 5.0)));
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    // A key the world streams at level 1 reads regions of columns at level
    // 1, never the failed one at level 0.
    let away = ChunkKey::new(IVec3::new(2, 0, 2), 1);
    let _ = lookup_when_in(&mut app, &terrain, away);
    let heard = app.world().resource::<Heard>().clone();
    update_until(&mut app, "the failure to be reported", |_| {
        heard
            .sentences()
            .iter()
            .any(|sentence| sentence.contains(&part))
    });
    for _ in 0..10 {
        app.update();
    }
    for position in [
        IVec3::new(0, 0, 0),
        IVec3::new(-1, 0, 1),
        IVec3::new(1, -1, -1),
    ] {
        let key = ChunkKey::new(position, 0);
        assert!(
            matches!(terrain.chunk(key), ChunkAnswer::NotYet),
            "{key:?} reads the failed region"
        );
    }
}

/// Over a resident file, the terrain has every region of columns before
/// the file is ready, so a lift over it in a headless world with no camera,
/// where no chunk is published, finds it there.
#[test]
fn a_lift_over_a_resident_files_terrain_finds_it() {
    let result = precomputed(plain(10.3, Vec::new(), [-100, -100], [100, 100]), EDGE);
    let (mut app, _, counts) = terrain_app(&file_of(&result), true, None);
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    let lifted = app
        .world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<FileWorld<0>>| {
            voxel_world
                .lift(
                    Grid::World,
                    IVec3::new(0, 5, 0),
                    IVec3::new(4, 12, 4),
                    |_, voxel| matches!(voxel, WorldVoxel::Solid(_)),
                )
                .map(|_| ())
        })
        .unwrap();
    assert_eq!(lifted, Ok(()));
    assert_eq!(counts.not_yet.load(Ordering::Relaxed), 0);
}

/// Authored voxels in the file sit over the terrain: an authored voxel
/// above the surface, authored `Air` cutting into the terrain, and the
/// terrain's own voxels wherever the file holds `Unset`.
#[test]
fn authored_voxels_sit_over_the_terrain() {
    let result = precomputed(plain(10.3, Vec::new(), [-200, -200], [200, 200]), EDGE);
    let mut content = content_of(&result);
    content.voxels = Some(VoxelsContent {
        compression: Compression::Deflate,
        regions: vec![IVec3::ZERO],
        voxel: Box::new(|position| match position.to_array() {
            [3, 20, 3] => PaletteEntry::Material(10),
            [5, 5, 5] => PaletteEntry::Air,
            _ => PaletteEntry::Unset,
        }),
    });
    let (mut app, _, _) = terrain_app(
        &builder::build(&content),
        false,
        Some(Vec3::new(5.0, 20.0, 5.0)),
    );
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    until_streamed::<0>(&mut app);
    assert_eq!(
        get_voxel::<0>(&mut app, IVec3::new(3, 20, 3)),
        WorldVoxel::Solid(10)
    );
    assert_eq!(
        get_voxel::<0>(&mut app, IVec3::new(5, 5, 5)),
        WorldVoxel::Air
    );
    // The surface at 10.3 leaves the voxels up to y = 9 solid.
    assert_eq!(
        get_voxel::<0>(&mut app, IVec3::new(6, 9, 6)),
        WorldVoxel::Solid(0)
    );
    assert_eq!(
        get_voxel::<0>(&mut app, IVec3::new(6, 10, 6)),
        WorldVoxel::Unset
    );
}

/// Every position outside a chunk of a world file's terrain, in its padding
/// and beyond, is `Unset`, at every level, even where the ground is solid.
#[test]
fn a_world_files_terrain_answers_unset_outside_its_chunk() {
    let result = precomputed(plain(1_000.0, Vec::new(), [-200, -200], [200, 200]), EDGE);
    let (mut app, terrain, _) = terrain_app(&file_of(&result), true, None);
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    super::voxels::padding_is_unset(&terrain);
}
