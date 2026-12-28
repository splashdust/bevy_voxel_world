//! Tests of what kind owners do at a reload
//!
//! Each test serves a revision of [`strip`] with sections of the kind
//! `mygame:chests`, or of the terrain, to a world whose generator carries a
//! [`TestOwner`], writes a newer revision over it and reloads. It observes
//! the calls of the owner, the messages of the file and the voxel ranges the
//! world took, each with its frame, in the owner's [`Log`].

use super::super::kind_owners::{
    assert_before, fixture_content, has_log, owned_app, owned_world, terrain_generator,
    until_heard_ready, HasLog, Heard, Log, Taking, TestOwner, CHEST_RANGE, TERRAIN,
    TERRAIN_KINDS,
};
use super::*;
use crate::world_file::format::builder::{OwnedContent, OwnedParts};
use crate::world_file::{KindOwner, PrecomputedState, WorldFileProblem};

owned_world!(Chests, |log| TestOwner::new(&["mygame:chests"], log)
    .returning(&[CHEST_RANGE]));
owned_world!(
    Terrain,
    |log| TestOwner::new(&TERRAIN_KINDS, log),
    terrain_generator
);
has_log!(Chests, Terrain);

/// The ID of the first section of `mygame:chests` in [`chests`], after the
/// material table, the voxels and their fill hints.
const CHESTS: u64 = 4;

/// Builds a stone [`strip`], or one with brass at x = 1 when `brass` is
/// true, with an unkeyed section of `mygame:chests` for each of `chests`.
fn chests(brass: bool, chests: &[&[u8]]) -> WrittenFiles {
    let mut content = strip(if brass { brass_at_one } else { stone });
    content.owned = chests
        .iter()
        .map(|bytes| OwnedContent {
            kind: "mygame:chests",
            encoding: "application/octet-stream",
            compression: Compression::None,
            required: false,
            attributes: Vec::new(),
            parts: OwnedParts::Unkeyed(bytes.to_vec()),
        })
        .collect();
    builder::build(&content)
}

/// Returns an app of [`Chests`] reading `files`, run until it heard that the
/// file is ready and every chunk of the strip is ready, with the source and
/// the log.
fn loaded_chests(files: WrittenFiles) -> (App, ScriptedSource, Log) {
    let (mut app, source, log) = owned_app::<Chests>(files);
    until_ready::<Chests>(&mut app, &STRIP_CHUNKS);
    until_heard_ready(&mut app, &log);
    run(&mut app, 10);
    (app, source, log)
}

/// Serves `files` as the next revision of the file of `app` and reloads it,
/// then runs `app` until `log` heard of the reload, and ten frames more.
/// Returns the frame the reload started in.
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
    run(app, 10);
    start
}

/// Returns the frame `log` heard `heard` in after the frame `after`.
fn frame_of(log: &Log, after: u32, heard: &Heard) -> u32 {
    log.frames()
        .into_iter()
        .find(|(frame, seen)| *frame > after && seen == heard)
        .unwrap_or_else(|| panic!("{heard:?} wasn't heard"))
        .0
}

#[test]
fn an_owned_part_changed_at_a_reload_is_checked_and_installed_inside_the_swap() {
    let (mut app, source, log) = loaded_chests(chests(false, &[b"rope"]));
    let start = reload_to(&mut app, &source, &log, chests(true, &[b"lamp oil"]));

    let installed = Heard::Installed(vec![(CHESTS, Some(b"lamp oil".to_vec()))]);
    assert_eq!(
        log.heard_after(start),
        [
            Heard::Judged(CHESTS),
            Heard::Checked(CHESTS, b"lamp oil".to_vec()),
            installed.clone(),
            Heard::Reloaded,
            Heard::Took(vec![REGION_AT_ONE, CHEST_RANGE]),
        ]
    );
    let swap = frame_of(&log, start, &Heard::Reloaded);
    assert_eq!(frame_of(&log, start, &installed), swap);
    assert_eq!(
        frame_of(&log, start, &Heard::Took(vec![REGION_AT_ONE, CHEST_RANGE])),
        swap + 1,
        "the swap's ranges are taken at the next take_invalidations"
    );
}

#[test]
fn an_unchanged_owned_part_keeps_its_checked_value_at_a_reload() {
    let (mut app, source, log) = loaded_chests(chests(false, &[b"rope"]));
    let start = reload_to(&mut app, &source, &log, chests(true, &[b"rope"]));
    assert_eq!(
        log.heard_after(start),
        [
            Heard::Judged(CHESTS),
            Heard::Installed(vec![(CHESTS, Some(b"rope".to_vec()))]),
            Heard::Reloaded,
            Heard::Took(vec![REGION_AT_ONE, CHEST_RANGE]),
        ]
    );
}

#[test]
fn a_reload_that_removes_an_owned_section_installs_no_section_for_it() {
    let (mut app, source, log) = loaded_chests(chests(false, &[b"rope"]));
    reload_to(&mut app, &source, &log, chests(true, &[]));
    assert_eq!(
        log.installs(),
        [vec![(CHESTS, Some(b"rope".to_vec()))], vec![]]
    );
}

#[test]
fn a_check_problem_at_a_reload_gives_up_the_staged_revision_and_keeps_the_old_one() {
    let first = super::super::kind_owners::fresh_terrain();
    let mut content = fixture_content("terrain-columns");
    content.derived.push(
        fixture_content("terrain-hint-bounds")
            .derived
            .pop()
            .unwrap(),
    );
    // The precomputed sections are built from the new settings, so they stay
    // fresh.
    content.owned[0].parts = OwnedParts::Unkeyed(b"bad: no sea level, no sky".to_vec());
    let second = builder::build(&content);
    let (mut app, source, log) = owned_app::<Terrain>(first.clone());
    until_heard_ready(&mut app, &log);

    let start = log.frame();
    source.insert_world_file("keep", second);
    keep_file(&mut app).reload();
    update_until(&mut app, "the revision to be refused", |_| {
        !log.errors().is_empty()
    });
    run(&mut app, 20);

    let WorldFileProblem::Refused(refusal) = &log.errors()[0] else {
        panic!("{:?} isn't a refusal", log.errors());
    };
    assert_eq!(
        refusal.reasons,
        [RefusalReason::CheckProblems {
            section: TERRAIN,
            kind: "bvw:terrain".into(),
            generator: 1,
            problems: vec!["no sea level".into(), "no sky".into()],
        }]
    );
    assert_eq!(log.errors().len(), 1);
    assert!(!log.heard_after(start).contains(&Heard::Reloaded));
    assert_eq!(log.installs().len(), 1);
    let file = keep_file(&mut app);
    assert_eq!(file.state(), WorldFileState::Ready);
    assert_eq!(file.identity(), Some(identity_of(&first)));
}

#[test]
fn a_reload_whose_precomputed_terrain_is_stale_gives_up_the_staged_revision() {
    let first = super::super::kind_owners::fresh_terrain();
    let content = fixture_content("terrain-columns");
    let (mut app, source, log) = owned_app::<Terrain>(first.clone());
    until_heard_ready(&mut app, &log);

    source.insert_world_file("keep", builder::build(&content));
    keep_file(&mut app).reload();
    update_until(&mut app, "the revision to be refused", |_| {
        !log.errors().is_empty()
    });
    run(&mut app, 10);
    let WorldFileProblem::Refused(refusal) = &log.errors()[0] else {
        panic!("{:?} isn't a refusal", log.errors());
    };
    assert_eq!(
        refusal.reasons,
        [RefusalReason::StalePrecomputedTerrain {
            section: TERRAIN,
            generator: 1,
            columns: PrecomputedState::Fresh,
            hint_bounds: PrecomputedState::Missing,
        }]
    );
    assert_eq!(keep_file(&mut app).identity(), Some(identity_of(&first)));
}

#[test]
fn a_manifest_replacing_the_revision_before_any_answer_installs_before_it_answers() {
    let first = chests(false, &[b"rope"]);
    let second = chests(true, &[b"lamp oil"]);
    let (mut app, source, log) = owned_app::<Chests>(first.clone());
    let index = voxel_index_path(&first);
    source.hold(&index);
    update_until(&mut app, "the first index to be asked for", |_| {
        source.reads(&index) == 1
    });
    source.insert_world_file("keep", second.clone());
    keep_file(&mut app).reload();
    // The old index stays held, so it can't land before the new manifest.
    until_ready::<Chests>(&mut app, &STRIP_CHUNKS);
    source.release(&index);
    run(&mut app, 10);

    let installed = Heard::Installed(vec![(CHESTS, Some(b"lamp oil".to_vec()))]);
    assert_eq!(log.installs(), [vec![(CHESTS, Some(b"lamp oil".to_vec()))]]);
    assert_before(&log, &installed, &[Heard::Answered, Heard::Ready]);
    assert!(!log.heard().contains(&Heard::Reloaded));
    assert_eq!(keep_file(&mut app).identity(), Some(identity_of(&second)));
}

#[test]
fn owners_on_a_file_two_worlds_share_each_install_in_the_swap_for_their_own_world() {
    let owner = |log: &Log| {
        KindOwner::new(
            TestOwner::new(&["mygame:chests"], log.clone()).returning(&[CHEST_RANGE]),
        )
    };
    let (mut app, source, log) = loaded_chests(chests(false, &[b"rope"]));
    // A second world's generator on the file, with an owner of its own.
    let other = Log::default();
    let mut later =
        Taking::new(keep_generator().with_owner(owner(&other)), other.clone());
    later.attach(app.world_mut());
    update_until(&mut app, "the later owner to install", |_| {
        !other.installs().is_empty()
    });

    let start = reload_to(&mut app, &source, &log, chests(true, &[b"lamp oil"]));
    assert_eq!(
        other.installs(),
        [
            vec![(CHESTS, Some(b"rope".to_vec()))],
            vec![(CHESTS, Some(b"lamp oil".to_vec()))]
        ]
    );
    assert_eq!(log.installs(), other.installs());
    // Each owner's ranges go to its own generator alone. Nothing takes the
    // later generator's, so they wait in it.
    let took: Vec<Heard> = log
        .heard_after(start)
        .into_iter()
        .filter(|heard| matches!(heard, Heard::Took(_)))
        .collect();
    assert_eq!(took, [Heard::Took(vec![REGION_AT_ONE, CHEST_RANGE])]);
    assert_eq!(
        later.take_invalidations(),
        [CHEST_RANGE, REGION_AT_ONE, CHEST_RANGE]
    );
}
