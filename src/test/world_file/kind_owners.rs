//! Tests of kind owners: what a world file asks of the owners registered on
//! its generators, and what their answers do to the file
//!
//! Each test serves a world file from the [`ScriptedSource`] to worlds whose
//! generators carry a [`TestOwner`]. The owner writes each call the file
//! makes of it into a [`Log`], which records the messages of the file and the
//! invalidations each world takes beside them, each with its frame.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use bevy::diagnostic::FrameCount;

use super::owned::{owned, owned_file, part_of, region};
use super::*;
use crate::world_file::format::builder::{FillHintsContent, OwnedParts, WrittenFiles};
use crate::world_file::format::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND};
use crate::world_file::format::TERRAIN_KIND;
use crate::world_file::{
    BoundMaterials, ContentReport, KindOwner, OwnedSection, OwnedSections,
    PrecomputedSection, PrecomputedState, WorldFileReloaded, WorldFileSection,
};

/// What a test heard: a call of an owner, a message of the world file, or
/// the invalidations a world took.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Heard {
    /// An owner judged the section of this ID.
    Judged(u64),
    /// An owner checked the unkeyed part of the section of this ID, holding
    /// these bytes.
    Checked(u64, Vec<u8>),
    /// An owner installed a revision: these sections, each with the bytes its
    /// check gave its unkeyed part.
    Installed(Vec<(u64, Option<Vec<u8>>)>),
    Ready,
    Reloaded,
    Error(WorldFileProblem),
    /// A world took these voxel ranges from its generator.
    Took(Vec<VoxelRange>),
    /// A generator answered a key for the first time.
    Answered,
}

/// Everything a test heard, each with the frame it was heard in.
#[derive(Clone, Default)]
pub(super) struct Log {
    heard: Arc<Mutex<Vec<(u32, Heard)>>>,
    frame: Arc<AtomicU32>,
}

impl Log {
    pub(super) fn push(&self, heard: Heard) {
        let frame = self.frame.load(Ordering::Relaxed);
        self.heard.lock().unwrap().push((frame, heard));
    }

    /// Returns what was heard, without the frames.
    pub(super) fn heard(&self) -> Vec<Heard> {
        self.frames().into_iter().map(|(_, heard)| heard).collect()
    }

    /// Returns what was heard, with the frames.
    pub(super) fn frames(&self) -> Vec<(u32, Heard)> {
        self.heard.lock().unwrap().clone()
    }

    /// Returns what was heard after the frame `after`, without the frames.
    pub(super) fn heard_after(&self, after: u32) -> Vec<Heard> {
        self.frames()
            .into_iter()
            .filter(|(frame, _)| *frame > after)
            .map(|(_, heard)| heard)
            .collect()
    }

    /// Returns the frame the log is at.
    pub(super) fn frame(&self) -> u32 {
        self.frame.load(Ordering::Relaxed)
    }

    /// Returns the calls of owners heard, without the messages.
    pub(super) fn calls(&self) -> Vec<Heard> {
        self.heard()
            .into_iter()
            .filter(|heard| {
                matches!(
                    heard,
                    Heard::Judged(_) | Heard::Checked(..) | Heard::Installed(_)
                )
            })
            .collect()
    }

    /// Returns the sections each install took, in order.
    pub(super) fn installs(&self) -> Vec<Vec<(u64, Option<Vec<u8>>)>> {
        self.heard()
            .into_iter()
            .filter_map(|heard| match heard {
                Heard::Installed(sections) => Some(sections),
                _ => None,
            })
            .collect()
    }

    /// Returns the errors heard.
    pub(super) fn errors(&self) -> Vec<WorldFileProblem> {
        self.heard()
            .into_iter()
            .filter_map(|heard| match heard {
                Heard::Error(problem) => Some(problem),
                _ => None,
            })
            .collect()
    }

    /// Logs the frames of `app`, and the messages of its world files, from
    /// now on.
    pub(super) fn listen(&self, app: &mut App) {
        let frame = self.frame.clone();
        app.add_systems(First, move |count: Res<FrameCount>| {
            frame.store(count.0, Ordering::Relaxed);
        });
        let log = self.clone();
        app.add_systems(
            Update,
            move |mut ready: MessageReader<WorldFileReady>,
                  mut reloaded: MessageReader<WorldFileReloaded>,
                  mut errors: MessageReader<WorldFileError>| {
                for message in errors.read() {
                    log.push(Heard::Error(message.error.clone()));
                }
                for _ in ready.read() {
                    log.push(Heard::Ready);
                }
                for _ in reloaded.read() {
                    log.push(Heard::Reloaded);
                }
            },
        );
    }
}

/// A kind owner that writes each call into its log.
///
/// Its judge finds a section unusable when the section has the attribute
/// `unusable`, giving the attribute as its reason, a `bvw:terrain` section
/// whose `algorithm_version` isn't 0, and precomputed columns whose planes
/// lack `needs`. Its check finds the problems listed after `bad: ` in a part,
/// and `faults` in the part of a `bvw:terrain` section.
pub(super) struct TestOwner {
    kinds: Vec<String>,
    log: Log,
    /// The voxel ranges each install returns.
    ranges: Vec<VoxelRange>,
    needs: Option<&'static str>,
    faults: Vec<String>,
}

impl TestOwner {
    pub(super) fn new(kinds: &[&str], log: Log) -> Self {
        Self {
            kinds: kinds.iter().map(|kind| kind.to_string()).collect(),
            log,
            ranges: Vec::new(),
            needs: None,
            faults: Vec::new(),
        }
    }

    pub(super) fn returning(mut self, ranges: &[VoxelRange]) -> Self {
        self.ranges = ranges.to_vec();
        self
    }

    fn needing(mut self, plane: &'static str) -> Self {
        self.needs = Some(plane);
        self
    }

    fn faulting(mut self, faults: &[&str]) -> Self {
        self.faults = faults.iter().map(|fault| fault.to_string()).collect();
        self
    }
}

impl OwnedSections<u8> for TestOwner {
    type Checked = Vec<u8>;

    fn kinds(&self) -> Vec<String> {
        self.kinds.clone()
    }

    fn judge(&self, section: &WorldFileSection) -> Result<(), String> {
        self.log.push(Heard::Judged(section.id()));
        let attributes = section.attributes();
        if let Some(reason) = attributes.get("unusable") {
            return Err(reason.as_str().unwrap().to_owned());
        }
        let version = attributes.get("algorithm_version");
        if section.kind() == TERRAIN_KIND && version != Some(&Value::from(0)) {
            return Err(format!(
                "needs terrain algorithm version {}, this reader makes 0",
                version.unwrap()
            ));
        }
        if let (COLUMNS_KIND, Some(plane)) = (section.kind(), self.needs) {
            let planes = attributes["planes"].as_array().unwrap();
            if !planes.contains(&Value::from(plane)) {
                return Err(format!("lacks the plane {plane:?}"));
            }
        }
        Ok(())
    }

    fn check(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        _: &BoundMaterials<u8>,
    ) -> Result<Vec<u8>, Vec<String>> {
        self.log.push(Heard::Checked(section.id(), part.to_vec()));
        if let Some(problems) = part.strip_prefix(b"bad: ") {
            let problems = String::from_utf8(problems.to_vec()).unwrap();
            return Err(problems.split(", ").map(str::to_owned).collect());
        }
        if section.kind() == TERRAIN_KIND && !self.faults.is_empty() {
            return Err(self.faults.clone());
        }
        Ok(part.to_vec())
    }

    fn install(
        &self,
        sections: Vec<OwnedSection<Vec<u8>>>,
        _: &BoundMaterials<u8>,
    ) -> Vec<VoxelRange> {
        let installed = sections
            .iter()
            .map(|owned| {
                let checked = owned.checked.as_ref().map(|checked| checked.to_vec());
                (owned.section.id(), checked)
            })
            .collect();
        self.log.push(Heard::Installed(installed));
        self.ranges.clone()
    }
}

/// A generator that passes everything on to the generator in it, and logs
/// each voxel range it reports through `take_invalidations`, and the first
/// key it answers.
pub(super) struct Taking<G> {
    generator: G,
    log: Log,
    answered: AtomicBool,
}

impl<G> Taking<G> {
    pub(super) fn new(generator: G, log: Log) -> Self {
        Self {
            generator,
            log,
            answered: AtomicBool::new(false),
        }
    }
}

impl<G: VoxelWorldGenerator<u8>> VoxelWorldGenerator<u8> for Taking<G> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let answer = self.generator.chunk(key);
        if !matches!(answer, ChunkAnswer::NotYet)
            && !self.answered.swap(true, Ordering::Relaxed)
        {
            self.log.push(Heard::Answered);
        }
        answer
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
        if !ranges.is_empty() {
            self.log.push(Heard::Took(ranges.clone()));
        }
        ranges
    }

    fn attach(&mut self, world: &mut World) {
        self.generator.attach(world)
    }
}

/// A world config over `bvw-test://keep` whose generator carries one
/// [`TestOwner`], which `$owner` makes from the log of the world. `$bind`
/// binds the materials of the file, and the generator logs the ranges it
/// takes.
macro_rules! owned_world {
    ($config:ident, $owner:expr) => {
        owned_world!($config, $owner, keep_generator);
    };
    ($config:ident, $owner:expr, $file:expr) => {
        #[derive(Resource, Clone)]
        pub(super) struct $config {
            pub log: Log,
            owner: KindOwner<u8>,
        }

        impl Default for $config {
            fn default() -> Self {
                let log = Log::default();
                let owner = KindOwner::new(($owner)(log.clone()));
                Self { log, owner }
            }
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
                Taking::new(($file)().with_owner(self.owner.clone()), self.log.clone())
            }
        }
    };
}
pub(super) use owned_world;

/// The range the owner of `Chests` returns from each install.
pub(super) const CHEST_RANGE: VoxelRange = VoxelRange {
    min: IVec3::new(0, 0, 0),
    max: IVec3::new(4, 4, 4),
};

owned_world!(Chests, |log| TestOwner::new(&["mygame:chests"], log)
    .returning(&[CHEST_RANGE]));

/// Returns an app of world `C` reading `files` as `bvw-test://keep`, with
/// the log of the world listening, and the source serving it.
pub(super) fn owned_app<C: VoxelWorldConfig + HasLog>(
    files: WrittenFiles,
) -> (App, ScriptedSource, Log) {
    let (mut app, source) = app_serving::<C, _>(files);
    let log = app.world().resource::<C>().log();
    log.listen(&mut app);
    (app, source, log)
}

/// A world config with a log.
pub(super) trait HasLog {
    fn log(&self) -> Log;
}

macro_rules! has_log {
    ($($config:ty),*) => {
        $(impl HasLog for $config {
            fn log(&self) -> Log {
                self.log.clone()
            }
        })*
    };
}
pub(super) use has_log;

has_log!(Chests);

/// Asserts that `log` heard `first` before each of `then`.
pub(super) fn assert_before(log: &Log, first: &Heard, then: &[Heard]) {
    let heard = log.heard();
    let at = |wanted: &Heard| {
        heard
            .iter()
            .position(|heard| heard == wanted)
            .unwrap_or_else(|| panic!("{wanted:?} wasn't heard: {heard:?}"))
    };
    for then in then {
        assert!(
            at(first) < at(then),
            "{then:?} came before {first:?}: {heard:?}"
        );
    }
}

/// Runs `app` until `log` heard that the file is ready.
pub(super) fn until_heard_ready(app: &mut App, log: &Log) {
    update_until(app, "the world file to be ready", |_| {
        log.heard().contains(&Heard::Ready)
    });
}

/// Builds the world file of the chests: an unkeyed and a region-keyed
/// section of `mygame:chests`, and an unkeyed section of `mygame:music`
/// that no owner claims.
fn chests_file(unkeyed: &[u8]) -> WrittenFiles {
    owned_file(vec![
        owned("mygame:chests", OwnedParts::Unkeyed(unkeyed.to_vec())),
        owned(
            "mygame:chests",
            OwnedParts::Region(vec![(region(0), b"a chest".to_vec())]),
        ),
        owned("mygame:music", OwnedParts::Unkeyed(b"a tune".to_vec())),
    ])
}

#[test]
fn an_owner_judges_checks_and_installs_its_sections_before_the_file_is_ready() {
    let (mut app, source, log) = owned_app::<Chests>(chests_file(b"loot table"));
    until_heard_ready(&mut app, &log);
    update_until(&mut app, "a key to be answered", |_| {
        log.heard().contains(&Heard::Answered)
    });
    let installed = Heard::Installed(vec![(1, Some(b"loot table".to_vec())), (2, None)]);
    assert_eq!(
        log.calls(),
        [
            Heard::Judged(1),
            Heard::Judged(2),
            Heard::Checked(1, b"loot table".to_vec()),
            installed.clone(),
        ]
    );
    assert_before(&log, &installed, &[Heard::Ready, Heard::Answered]);
    let files = chests_file(b"loot table");
    assert_eq!(source.reads(part_of(&files, b"loot table")), 1);
    assert_eq!(source.reads(part_of(&files, b"a chest")), 0);
    assert_eq!(source.reads(part_of(&files, b"a tune")), 0);
}

#[test]
fn an_owner_receives_the_source_and_skips_a_fresh_alternative_encoding() {
    let mut files = owned_file(vec![
        owned("mygame:chests", OwnedParts::Unkeyed(b"loot".to_vec())),
        owned("mygame:chests", OwnedParts::Unkeyed(b"other".to_vec())),
    ]);
    let manifest = format::manifest::Manifest::parse(&files["manifest.json"]).unwrap();
    let hash = manifest.sections()[0].hash().to_string();
    edit_manifest(&mut files, |manifest| {
        sections(manifest)[1]["sources"] =
            serde_json::json!([{"section": 1, "hash": hash}]);
    });
    let other = part_of(&files, b"other");
    let (mut app, source, log) = owned_app::<Chests>(files);
    until_heard_ready(&mut app, &log);
    assert_eq!(log.installs(), [vec![(1, Some(b"loot".to_vec()))]]);
    assert_eq!(source.reads(other), 0);
}

#[test]
fn a_later_owner_installs_without_an_optional_part_that_failed_for_good() {
    let mut files = chests_file(b"loot table");
    let part = part_of(&files, b"loot table");
    remove_up_front_object(&mut files, 1);
    let (mut app, source, first) = owned_app::<Chests>(files);
    until_heard_ready(&mut app, &first);
    assert_eq!(first.installs(), [vec![(2, None)]]);

    let later = Chests::default();
    let mut generator = later.generator();
    generator.attach(app.world_mut());
    let key = ChunkKey::new(IVec3::ZERO, 0);
    update_until(&mut app, "the later generator to answer", |_| {
        !matches!(generator.chunk(key), ChunkAnswer::NotYet)
    });
    assert_eq!(later.log.installs(), first.installs());
    assert_eq!(source.reads(&part), 1);
}

#[test]
fn an_owned_part_comes_up_front_and_no_key_is_answered_until_its_owner_installs() {
    let files = chests_file(b"loot table");
    let part = part_of(&files, b"loot table");
    let (mut app, source, log) = owned_app::<Chests>(files);
    source.hold(&part);
    update_until(&mut app, "the part to be asked for", |_| {
        source.held_reads() == 1
    });
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(state_of(&mut app), WorldFileState::Loading);
    assert_eq!(log.heard(), [Heard::Judged(1), Heard::Judged(2)]);
    assert_eq!(
        chunk_status_of::<Chests>(&mut app, ChunkKey::new(IVec3::ZERO, 0)),
        Some(ChunkStatus::Pending),
        "the unauthored chunk at the origin waits for the owner"
    );

    source.release(&part);
    until_ready::<Chests>(&mut app, &[IVec3::ZERO]);
    assert!(log.heard().contains(&Heard::Ready));
}

#[test]
fn problems_in_a_section_of_the_game_skip_it_with_an_error_and_the_file_is_ready() {
    let mut files = chests_file(b"bad: no lid, two keys");
    edit_manifest(&mut files, |manifest| {
        sections(manifest)[1]["attributes"] = serde_json::json!({ "unusable": "locked" });
    });
    let (mut app, _, log) = owned_app::<Chests>(files);
    until_heard_ready(&mut app, &log);
    let skipped = |section, problems: &[&str]| {
        WorldFileProblem::Reported(ContentReport::new(
            section,
            ContentProblem::SkippedByOwner {
                kind: "mygame:chests".into(),
                generator: 1,
                problems: problems.iter().map(|problem| problem.to_string()).collect(),
            },
            Some("bvw_world_file 0.1.0".into()),
        ))
    };
    assert_eq!(
        log.errors(),
        [skipped(2, &["locked"]), skipped(1, &["no lid", "two keys"])]
    );
    assert_eq!(log.installs(), [vec![]]);
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
    assert_eq!(
        log.errors()[1].to_string(),
        "written by bvw_world_file 0.1.0, Section 1 (`mygame:chests`) is skipped by its \
         kind owner on generator 1 of the file: no lid and two keys"
    );
}

#[test]
fn a_file_with_no_section_of_an_owners_kinds_answers_before_its_owner_installs() {
    let files = owned_file(vec![owned(
        "mygame:music",
        OwnedParts::Unkeyed(b"a tune".to_vec()),
    )]);
    let (mut app, _, log) = owned_app::<Chests>(files);
    until_heard_ready(&mut app, &log);
    assert_eq!(log.calls(), [Heard::Installed(vec![])]);
}

// A world over `bvw-test://keep` with an owner of `mygame:chests` of its own,
// beside `East`.
owned_world!(West, |log| TestOwner::new(&["mygame:chests"], log)
    .returning(&[VoxelRange {
        min: IVec3::new(-8, 0, 0),
        max: IVec3::new(-4, 4, 4),
    }]));

// A second world like `West`, whose owner returns other ranges.
owned_world!(East, |log| TestOwner::new(&["mygame:chests"], log)
    .returning(&[VoxelRange {
        min: IVec3::new(4, 0, 0),
        max: IVec3::new(8, 4, 4),
    }]));

has_log!(West, East);

/// Returns an app of the worlds [`West`] and [`East`] reading `files` as
/// `bvw-test://keep`, with their logs listening, and the source serving it.
fn two_owned_worlds(files: WrittenFiles) -> (App, Log, Log) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<West>::minimal(),
        VoxelWorldPlugin::<East>::minimal(),
    ))
    .add_systems(Startup, (spawn_camera::<West>, spawn_camera::<East>));
    let west = app.world().resource::<West>().log.clone();
    let east = app.world().resource::<East>().log.clone();
    west.listen(&mut app);
    east.listen(&mut app);
    (app, west, east)
}

#[test]
fn worlds_sharing_a_file_each_get_their_own_owners_install_and_invalidations() {
    let (mut app, west, east) = two_owned_worlds(chests_file(b"loot table"));
    until_heard_ready(&mut app, &west);
    update_until(&mut app, "both worlds to take their invalidations", |_| {
        [&west, &east].iter().all(|log| {
            log.heard()
                .iter()
                .any(|heard| matches!(heard, Heard::Took(_)))
        })
    });
    for _ in 0..10 {
        app.update();
    }
    let took = |log: &Log| -> Vec<Vec<VoxelRange>> {
        log.heard()
            .into_iter()
            .filter_map(|heard| match heard {
                Heard::Took(ranges) => Some(ranges),
                _ => None,
            })
            .collect()
    };
    let installed = vec![vec![(1, Some(b"loot table".to_vec())), (2, None)]];
    assert_eq!(west.installs(), installed);
    assert_eq!(east.installs(), installed);
    assert_eq!(
        took(&west),
        [vec![VoxelRange {
            min: IVec3::new(-8, 0, 0),
            max: IVec3::new(-4, 4, 4),
        }]]
    );
    assert_eq!(
        took(&east),
        [vec![VoxelRange {
            min: IVec3::new(4, 0, 0),
            max: IVec3::new(8, 4, 4),
        }]]
    );
    for log in [&west, &east] {
        let checks = log
            .heard()
            .into_iter()
            .filter(|heard| matches!(heard, Heard::Checked(..)))
            .count();
        assert_eq!(checks, 1, "each owner runs its own check");
    }
}

#[test]
#[should_panic(
    expected = "a kind owner of mygame:chests is registered on a generator of the \
                           world file bvw-test://keep already, and an owner belongs to one \
                           generator, so it can't be registered on a generator of the world \
                           file bvw-test://other too"
)]
fn an_owner_registered_on_a_second_generator_panics_naming_both_paths() {
    let owner = KindOwner::new(TestOwner::new(&["mygame:chests"], Log::default()));
    let _first = keep_generator().with_owner(owner.clone());
    let _second =
        WorldFileGenerator::new("bvw-test://other", |_| Some(0u8)).with_owner(owner);
}

#[test]
fn an_owner_of_a_dropped_generator_can_be_registered_again() {
    let owner = KindOwner::new(TestOwner::new(&["mygame:chests"], Log::default()));
    drop(keep_generator().with_owner(owner.clone()));
    let _again = keep_generator().with_owner(owner);
}

#[test]
#[should_panic(
    expected = "two kind owners registered on a generator of the world file \
                           bvw-test://keep claim mygame:music, and a kind has one owner on a \
                           generator"
)]
fn two_owners_of_one_kind_on_a_generator_panic_naming_the_kind() {
    let chests = TestOwner::new(&["mygame:chests", "mygame:music"], Log::default());
    let music = TestOwner::new(&["mygame:music"], Log::default());
    let _ = keep_generator()
        .with_owner(KindOwner::new(chests))
        .with_owner(KindOwner::new(music));
}

#[test]
fn an_owner_of_a_kind_the_world_file_reads_itself_panics_naming_the_kind() {
    for kind in [
        "bvw:voxels",
        "bvw:coarse-voxels",
        "bvw:fill-hints",
        "bvw:materials",
        "bvw:markers",
        "bvw:images",
    ] {
        let owner = KindOwner::new(TestOwner::new(&[kind], Log::default()));
        let registering =
            std::panic::AssertUnwindSafe(|| keep_generator().with_owner(owner));
        let panic = std::panic::catch_unwind(registering)
            .err()
            .unwrap_or_else(|| panic!("an owner of {kind} is registered"));
        assert_eq!(
            panic.downcast_ref::<String>().unwrap(),
            &format!(
                "a kind owner registered on a generator of the world file bvw-test://keep \
                 claims {kind}, which the world file reads itself"
            )
        );
    }
}

/// The kinds of the terrain, which the owner of [`TerrainWorld`] claims.
pub(super) const TERRAIN_KINDS: [&str; 5] = [
    TERRAIN_KIND,
    "bvw:terrain-cue-map",
    "bvw:terrain-value-map",
    COLUMNS_KIND,
    HINT_BOUNDS_KIND,
];

/// The section IDs of the terrain fixtures: their `bvw:terrain` section, its
/// precomputed columns and, in [`fresh_terrain`], its hint bounds.
pub(super) const TERRAIN: u64 = 2;
const COLUMNS: u64 = 5;
const HINT_BOUNDS: u64 = 6;

/// Returns a generator of `bvw-test://keep` binding each material of the
/// terrain fixtures by its ID.
pub(super) fn terrain_generator() -> WorldFileGenerator<u8> {
    WorldFileGenerator::new("bvw-test://keep", |material| {
        u8::try_from(material.id()).ok()
    })
}

owned_world!(
    TerrainWorld,
    |log| TestOwner::new(&TERRAIN_KINDS, log),
    terrain_generator
);
owned_world!(
    NoTerrainOwner,
    |log| TestOwner::new(&["mygame:chests"], log),
    terrain_generator
);
owned_world!(
    NeedsGlaciers,
    |log| TestOwner::new(&TERRAIN_KINDS, log).needing("glaciers"),
    terrain_generator
);
owned_world!(
    FaultyTerrain,
    |log| TestOwner::new(&TERRAIN_KINDS, log)
        .faulting(&["the sea level is above the sky", "no biome is named"]),
    terrain_generator
);

has_log!(TerrainWorld, NoTerrainOwner, NeedsGlaciers, FaultyTerrain);

/// Returns the content of the fixture `name`.
pub(super) fn fixture_content(name: &str) -> WorldFileContent {
    let fixture = FIXTURES
        .iter()
        .find(|fixture| fixture.name == name)
        .unwrap();
    (fixture.content)()
}

/// Builds the terrain fixture with fresh precomputed columns and hint
/// bounds: the `terrain-columns` fixture with the hint bounds of the
/// `terrain-hint-bounds` fixture.
pub(super) fn fresh_terrain() -> WrittenFiles {
    let mut content = fixture_content("terrain-columns");
    let hint_bounds = fixture_content("terrain-hint-bounds")
        .derived
        .pop()
        .unwrap();
    content.derived.push(hint_bounds);
    builder::build(&content)
}

/// Returns the entry of section `id` of `manifest`.
fn entry_of(manifest: &mut Value, id: u64) -> &mut Value {
    sections(manifest)
        .iter_mut()
        .find(|entry| entry["id"] == id)
        .unwrap()
}

/// Returns the reasons the world file of `app` is refused for.
fn reasons_of(app: &mut App) -> Vec<RefusalReason> {
    refusal_of(app).reasons
}

#[test]
fn a_required_section_whose_generator_has_no_owner_for_it_refuses_the_file() {
    let (mut app, _, _) = owned_app::<NoTerrainOwner>(fresh_terrain());
    let refusal = refusal_of(&mut app);
    assert_eq!(
        refusal.reasons,
        [RefusalReason::NoKindOwner {
            section: TERRAIN,
            kind: TERRAIN_KIND.into(),
            generator: 1,
        }]
    );
    assert_eq!(
        refusal.reasons[0].to_string(),
        "Section 2 (`bvw:terrain`) is required, and generator 1 of the file has no kind \
         owner for it"
    );
}

#[test]
fn a_required_section_its_owner_judges_unusable_refuses_the_file_with_its_sentence() {
    let mut files = read_fixture("terrain");
    edit_manifest(&mut files, |manifest| {
        entry_of(manifest, TERRAIN)["attributes"]["algorithm_version"] = 1.into();
    });
    let (mut app, _, _) = owned_app::<TerrainWorld>(files);
    let reasons = reasons_of(&mut app);
    assert_eq!(
        reasons,
        [RefusalReason::JudgedUnusable {
            section: TERRAIN,
            kind: TERRAIN_KIND.into(),
            generator: 1,
            reason: "needs terrain algorithm version 1, this reader makes 0".into(),
        }]
    );
    assert_eq!(
        reasons[0].to_string(),
        "Section 2 (`bvw:terrain`) is required, and its kind owner on generator 1 of the \
         file can't use it: needs terrain algorithm version 1, this reader makes 0"
    );
}

/// Returns the reason that the terrain of the fixtures, as `app` serves it,
/// has precomputed columns and hint bounds in the states `columns` and
/// `hint_bounds`.
fn stale(columns: PrecomputedState, hint_bounds: PrecomputedState) -> RefusalReason {
    RefusalReason::StalePrecomputedTerrain {
        section: TERRAIN,
        generator: 1,
        columns,
        hint_bounds,
    }
}

#[test]
fn missing_hint_bounds_refuse_the_file() {
    let (mut app, _, _) = owned_app::<TerrainWorld>(read_fixture("terrain-columns"));
    let reasons = reasons_of(&mut app);
    assert_eq!(
        reasons,
        [stale(PrecomputedState::Fresh, PrecomputedState::Missing)]
    );
    assert_eq!(
        reasons[0].to_string(),
        "The kind owner on generator 1 of the file can't use section 2 (`bvw:terrain`), \
         since the terrain's hint bounds are missing: open the file in the editor to \
         precompute them"
    );
}

#[test]
fn stale_columns_refuse_the_file() {
    let mut files = fresh_terrain();
    // The columns were built from another terrain section.
    edit_manifest(&mut files, |manifest| {
        entry_of(manifest, COLUMNS)["sources"][0]["hash"] = "00".repeat(32).into();
    });
    let (mut app, _, _) = owned_app::<TerrainWorld>(files);
    let reasons = reasons_of(&mut app);
    assert_eq!(
        reasons,
        [stale(PrecomputedState::Stale, PrecomputedState::Fresh)]
    );
    assert_eq!(
        reasons[0].to_string(),
        "The kind owner on generator 1 of the file can't use section 2 (`bvw:terrain`), \
         since the terrain's precomputed columns are stale: open the file in the editor to \
         precompute them"
    );
}

#[test]
fn a_changed_terrain_makes_both_precomputed_sections_stale() {
    let mut files = fresh_terrain();
    edit_manifest(&mut files, |manifest| {
        entry_of(manifest, TERRAIN)["attributes"]["mygame:note"] = "edited".into();
    });
    let (mut app, _, _) = owned_app::<TerrainWorld>(files);
    let reasons = reasons_of(&mut app);
    assert_eq!(
        reasons,
        [stale(PrecomputedState::Stale, PrecomputedState::Stale)]
    );
    assert_eq!(
        reasons[0].to_string(),
        "The kind owner on generator 1 of the file can't use section 2 (`bvw:terrain`), \
         since the terrain's precomputed columns and hint bounds are stale: open the file \
         in the editor to precompute them"
    );
}

#[test]
fn columns_their_owner_judges_unusable_count_as_stale() {
    let (mut app, _, log) = owned_app::<NeedsGlaciers>(fresh_terrain());
    assert_eq!(
        reasons_of(&mut app),
        [stale(PrecomputedState::Stale, PrecomputedState::Fresh)]
    );
    assert!(log.calls().contains(&Heard::Judged(COLUMNS)));
}

#[test]
fn columns_whose_attributes_fail_to_read_count_as_stale_and_go_unjudged() {
    let mut files = fresh_terrain();
    edit_manifest(&mut files, |manifest| {
        entry_of(manifest, COLUMNS)["attributes"]["planes"] = "surface".into();
    });
    let (mut app, _, log) = owned_app::<TerrainWorld>(files);
    assert_eq!(
        reasons_of(&mut app),
        [stale(PrecomputedState::Stale, PrecomputedState::Fresh)]
    );
    assert!(!log.calls().contains(&Heard::Judged(COLUMNS)));
}

/// Removes from `files` the object of section `id` that the file reads up
/// front: its part index when it is keyed, its part when it is unkeyed, and
/// returns its hash.
fn remove_up_front_object(files: &mut WrittenFiles, id: u64) -> String {
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let entry = entry_of(&mut manifest, id);
    let hash = match entry.get("index") {
        Some(index) => index["hash"].as_str().unwrap().to_owned(),
        None => entry["part"]["hash"].as_str().unwrap().to_owned(),
    };
    let paths: Vec<String> = files
        .keys()
        .filter(|path| path.starts_with(&format!("objects/{hash}")))
        .cloned()
        .collect();
    assert_eq!(paths.len(), 1, "{paths:?}");
    files.remove(&paths[0]);
    hash
}

/// Returns the reason the terrain of the fixtures can't be read, with the
/// failure's own sentence, which `ends` ends.
fn unreadable(app: &mut App, which: PrecomputedSection, ends: &str) -> RefusalReason {
    let reasons = reasons_of(app);
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    let RefusalReason::UnreadablePrecomputedTerrain {
        section,
        generator,
        which: said,
        failure,
    } = &reasons[0]
    else {
        panic!("{reasons:?}");
    };
    assert_eq!((*section, *generator, *said), (TERRAIN, 1, which));
    assert!(failure.ends_with(ends), "{failure}");
    reasons[0].clone()
}

#[test]
fn a_columns_index_that_fails_for_good_refuses_the_file_naming_the_failure() {
    let mut files = fresh_terrain();
    let hash = remove_up_front_object(&mut files, COLUMNS);
    let (mut app, _, log) = owned_app::<TerrainWorld>(files);
    let reason = unreadable(&mut app, PrecomputedSection::Columns, "");
    let text = reason.to_string();
    let start = format!(
        "The kind owner on generator 1 of the file can't use section 2 (`bvw:terrain`), \
         since the terrain's precomputed columns can't be read: object {hash} failed: "
    );
    assert!(text.starts_with(&start), "{text}");
    // The owner never installs a revision without its columns.
    assert!(log.installs().is_empty());
}

#[test]
fn hint_bounds_whose_part_fails_for_good_refuse_the_file_naming_the_failure() {
    let mut files = fresh_terrain();
    let hash = remove_up_front_object(&mut files, HINT_BOUNDS);
    let (mut app, _, log) = owned_app::<TerrainWorld>(files);
    let reason = unreadable(&mut app, PrecomputedSection::HintBounds, "");
    assert!(
        reason.to_string().contains(&format!(
            "since the terrain's hint bounds can't be read: object {hash} failed: "
        )),
        "{reason}"
    );
    assert!(log.installs().is_empty());
}

#[test]
fn a_malformed_columns_index_refuses_the_file_naming_its_problem() {
    let mut files = fresh_terrain();
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let old = entry_of(&mut manifest, COLUMNS)["index"]["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    files.remove(&format!("objects/{old}.json")).unwrap();
    let index = br#"{"form": "flat", "key": "columns", "parts": 7}"#.to_vec();
    let hash = ObjectHash::of(&index).to_string();
    let size = index.len();
    files.insert(format!("objects/{hash}.json"), index);
    edit_manifest(&mut files, |manifest| {
        entry_of(manifest, COLUMNS)["index"]["hash"] = hash.into();
        entry_of(manifest, COLUMNS)["index"]["size"] = size.into();
    });
    let (mut app, _, _) = owned_app::<TerrainWorld>(files);
    let reason = unreadable(&mut app, PrecomputedSection::Columns, "");
    assert!(
        reason
            .to_string()
            .contains("precomputed columns can't be read: The part index of section 5: "),
        "{reason}"
    );
}

#[test]
fn a_refusal_lists_every_problem_an_owners_check_found() {
    let (mut app, _, _) = owned_app::<FaultyTerrain>(fresh_terrain());
    let reasons = reasons_of(&mut app);
    assert_eq!(
        reasons,
        [RefusalReason::CheckProblems {
            section: TERRAIN,
            kind: TERRAIN_KIND.into(),
            generator: 1,
            problems: vec![
                "the sea level is above the sky".into(),
                "no biome is named".into(),
            ],
        }]
    );
    assert_eq!(
        reasons[0].to_string(),
        "Section 2 (`bvw:terrain`) has problems that its kind owner on generator 1 of the \
         file found: the sea level is above the sky and no biome is named"
    );
}

#[test]
fn with_fresh_precomputed_sections_the_terrain_is_installed_and_the_file_is_ready() {
    let (mut app, _, log) = owned_app::<TerrainWorld>(fresh_terrain());
    until_heard_ready(&mut app, &log);
    let installed: Vec<Vec<(u64, bool)>> = log
        .installs()
        .into_iter()
        .map(|sections| {
            sections
                .into_iter()
                .map(|(id, checked)| (id, checked.is_some()))
                .collect()
        })
        .collect();
    // The settings and the hint bounds are unkeyed, so checked.
    assert_eq!(
        installed,
        [vec![
            (TERRAIN, true),
            (3, false),
            (4, false),
            (COLUMNS, false),
            (HINT_BOUNDS, true),
        ]]
    );
    assert_before(
        &log,
        &Heard::Installed(log.installs()[0].clone()),
        &[Heard::Ready],
    );
}

#[test]
fn a_shared_file_a_later_generator_has_no_owner_for_is_refused_for_both() {
    let (mut app, _, _) = owned_app::<TerrainWorld>(fresh_terrain());
    app.update();
    // A second world on the file, with no owner of the terrain.
    let mut later = terrain_generator();
    later.attach(app.world_mut());
    let reasons = reasons_of(&mut app);
    assert_eq!(
        reasons,
        [RefusalReason::NoKindOwner {
            section: TERRAIN,
            kind: TERRAIN_KIND.into(),
            generator: 2,
        }]
    );
    assert_eq!(
        later.world_file().unwrap().state(),
        WorldFileState::Failed(WorldFileProblem::Refused(refusal_of(&mut app)))
    );
}

#[test]
fn a_file_answers_not_yet_for_a_hinted_solid_chunk_until_its_owners_install() {
    // One region of stone, four chunks on each side. A chunk is hinted
    // uniform only when the chunks beside it are that voxel too, so the
    // chunk at (1, 1, 1) is.
    let mut content = WorldFileContent {
        region_edge: 128,
        materials: Some(vec![(STONE, "stone")]),
        voxels: Some(VoxelsContent {
            compression: Compression::None,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(|_| PaletteEntry::Material(STONE)),
        }),
        fill_hints: Some(FillHintsContent {
            compression: Compression::None,
            regions: None,
        }),
        ..Default::default()
    };
    content.owned.push(owned(
        "mygame:chests",
        OwnedParts::Unkeyed(b"loot table".to_vec()),
    ));
    let files = builder::build(&content);
    let part = part_of(&files, b"loot table");
    let (mut app, source, _) = owned_app::<Chests>(files);
    source.hold(&part);
    app.update();
    let owner = KindOwner::new(TestOwner::new(&["mygame:chests"], Log::default()));
    let mut generator = keep_generator()
        .with_owner(owner)
        .with_fallback(generator_fn(|_| |_| WorldVoxel::Solid(BRASS_INDEX)));
    generator.attach(app.world_mut());

    let key = ChunkKey::new(IVec3::ONE, 0);
    assert_eq!(generator.fill_hint(key), FillHint::Unknown);
    update_until(&mut app, "the chunk to be hinted solid", |_| {
        generator.fill_hint(key) == FillHint::Uniform(WorldVoxel::Solid(STONE_INDEX))
    });
    assert!(matches!(generator.chunk(key), ChunkAnswer::NotYet));
    for _ in 0..10 {
        app.update();
    }
    assert!(matches!(generator.chunk(key), ChunkAnswer::NotYet));

    source.release(&part);
    update_until(&mut app, "the chunk to be answered", |_| {
        !matches!(generator.chunk(key), ChunkAnswer::NotYet)
    });
}

/// An owner whose checked value depends on the ID and a namespaced field
/// of the section, neither of which contributes to the section hash.
struct CheckEntry(Log);

impl OwnedSections<u8> for CheckEntry {
    type Checked = Vec<u8>;

    fn kinds(&self) -> Vec<String> {
        vec!["mygame:chests".into()]
    }

    fn judge(&self, _: &WorldFileSection) -> Result<(), String> {
        Ok(())
    }

    fn check(
        &self,
        _: &[u8],
        section: &WorldFileSection,
        _: &BoundMaterials<u8>,
    ) -> Result<Vec<u8>, Vec<String>> {
        let count = section.field::<u8>("mygame:count").transpose().unwrap();
        Ok(vec![section.id() as u8, count.unwrap_or(0)])
    }

    fn install(
        &self,
        sections: Vec<OwnedSection<Vec<u8>>>,
        _: &BoundMaterials<u8>,
    ) -> Vec<VoxelRange> {
        let installed = sections
            .iter()
            .map(|owned| {
                let checked = owned.checked.as_ref().map(|checked| checked.to_vec());
                (owned.section.id(), checked)
            })
            .collect();
        self.0.push(Heard::Installed(installed));
        Vec::new()
    }
}

owned_world!(WithEntry, CheckEntry);
has_log!(WithEntry);

#[test]
fn a_reload_keeps_a_checked_value_only_for_the_same_id_and_entry_fields() {
    let section = || owned("mygame:chests", OwnedParts::Unkeyed(b"identical".to_vec()));
    let mut files = owned_file(vec![section(), section()]);
    let (mut app, source, log) = owned_app::<WithEntry>(files.clone());
    until_heard_ready(&mut app, &log);
    let initial = log.installs()[0].clone();
    assert_eq!(initial, vec![(1, Some(vec![1, 0])), (2, Some(vec![2, 0]))]);
    let file = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap();

    edit_manifest(&mut files, |m| m["mygame:title"] = "new".into());
    source.insert_world_file("keep", files.clone());
    file.reload();
    update_until(&mut app, "the title change to install", |_| {
        log.installs().len() == 2
    });
    assert_eq!(log.installs()[1], initial);

    edit_manifest(&mut files, |m| sections(m)[1]["mygame:count"] = 7.into());
    source.insert_world_file("keep", files);
    file.reload();
    update_until(&mut app, "the changed count to install", |_| {
        log.installs().len() == 3
    });
    assert_eq!(
        log.installs()[2],
        [(1, Some(vec![1, 0])), (2, Some(vec![2, 7]))]
    );
}

#[test]
fn a_shared_file_recovers_after_ready_without_announcing_ready_twice() {
    let (mut app, source, log) = owned_app::<TerrainWorld>(fresh_terrain());
    until_heard_ready(&mut app, &log);
    let mut later = terrain_generator();
    later.attach(app.world_mut());
    assert!(matches!(until_settled(&mut app), WorldFileState::Failed(_)));
    let file = later.world_file().unwrap();
    drop(later);
    let replacement = owned_file(vec![]);
    let identity = WorldFileIdentity::of(&replacement["manifest.json"]);
    source.insert_world_file("keep", replacement);
    file.reload();
    update_until(&mut app, "the corrected file to reload", |_| {
        log.heard().contains(&Heard::Reloaded)
    });
    assert_eq!(file.identity(), Some(identity));
    assert_eq!(file.state(), WorldFileState::Ready);
    assert_eq!(
        log.heard()
            .iter()
            .filter(|heard| **heard == Heard::Ready)
            .count(),
        1
    );
}
