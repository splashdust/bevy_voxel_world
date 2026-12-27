//! Tests of voxel edits: light follows the voxels a game sets, settling on the
//! reference for the edited world, within two frames for a single voxel, and
//! with no relight where the edit touches no light. Sky fill is off in all of
//! them.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::reference::Reference;
use super::sky_light::{chunk_light, light_is_settled, settled_but, sky_light, spawned};
use super::voxel_light::{app, light_at, Hold, LampWorld, DIM_LAMP, LAMP, STONE};
use crate::chunk_map::ChunkMap;
use crate::edits::{voxel_index, Voxels};
use crate::light::LightSettings;
use crate::prelude::*;
use crate::voxel_edits::VoxelEdits;

/// A lamp in the floor of the cavern of [`cavern`].
const FLOOR_LAMP: IVec3 = IVec3::new(-6, 3, 2);

/// Stone below y = 40 and air above, with a cavern 12 voxels high under the
/// origin chunk, from y = 4 to 16 and from -12 to 44 along x and z. A 1×1
/// shaft at x = 8, z = 8 and a roof hole 3 voxels wide at x and z from 20 to
/// 23 open its roof to the sky. A lamp sits in its floor, and a sealed pocket
/// of air lies in the stone above it.
pub(super) fn cavern(p: IVec3) -> WorldVoxel {
    let cavern =
        (-12..44).contains(&p.x) && (4..16).contains(&p.y) && (-12..44).contains(&p.z);
    let shaft = p.x == 8 && p.z == 8 && (16..40).contains(&p.y);
    let hole =
        (20..23).contains(&p.x) && (20..23).contains(&p.z) && (16..40).contains(&p.y);
    if p == FLOOR_LAMP {
        WorldVoxel::Solid(LAMP)
    } else if p.y >= 40 || cavern || shaft || hole || in_pocket(p) {
        WorldVoxel::Air
    } else {
        WorldVoxel::Solid(STONE)
    }
}

/// Whether `p` is in the sealed pocket of [`cavern`], which no light reaches.
fn in_pocket(p: IVec3) -> bool {
    (26..32).contains(&p.x) && (22..30).contains(&p.y) && (2..8).contains(&p.z)
}

/// The voxels of [`cavern`] with `edits` set over them.
pub(super) fn edited(
    edits: &[(IVec3, WorldVoxel)],
) -> impl Fn(IVec3) -> WorldVoxel + use<'_> {
    let edits: HashMap<IVec3, WorldVoxel> = edits.iter().copied().collect();
    move |p| edits.get(&p).copied().unwrap_or_else(|| cavern(p))
}

pub(super) fn world() -> LampWorld {
    LampWorld {
        scene: Arc::new(cavern),
        light: Some(sky_light(Sky::default(), 30)),
        ..default()
    }
}

/// The reference sky light and voxel light of `voxel_at`, in a box reaching
/// far enough past `chunks` that light from outside it can't reach them.
pub(super) fn reference(
    chunks: &[IVec3],
    voxel_at: impl Fn(IVec3) -> WorldVoxel,
) -> (Reference, Reference) {
    reference_under(&Sky::default(), chunks, voxel_at)
}

/// [`reference`] with sky light entering under `sky`.
pub(super) fn reference_under(
    sky: &Sky,
    chunks: &[IVec3],
    voxel_at: impl Fn(IVec3) -> WorldVoxel,
) -> (Reference, Reference) {
    let margin = IVec3::splat(31);
    let min = chunks.iter().fold(IVec3::MAX, |min, chunk| min.min(*chunk)) * 32 - margin;
    let max =
        chunks.iter().fold(IVec3::MIN, |max, chunk| max.max(*chunk)) * 32 + 32 + margin;
    let sky = Reference::sky_light(min, max, 30, LightShape::Round, sky, &voxel_at);
    let voxel =
        Reference::voxel_light(min, max, 14, LightShape::Round, &voxel_at, |material| {
            match material {
                LAMP => Some(15.0),
                DIM_LAMP => Some(8.0),
                _ => None,
            }
        });
    (sky, voxel)
}

/// The reference of the unedited [`cavern`] for the origin chunk.
fn origin_reference() -> &'static (Reference, Reference) {
    static REFERENCE: OnceLock<(Reference, Reference)> = OnceLock::new();
    REFERENCE.get_or_init(|| reference(&[IVec3::ZERO], cavern))
}

pub(super) fn set_voxels(app: &mut App, edits: &[(IVec3, WorldVoxel)]) {
    let edits = edits.to_vec();
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LampWorld>| {
            for (position, voxel) in &edits {
                voxel_world.set_voxel(*position, *voxel);
            }
        })
        .unwrap();
}

/// Runs `app` until every spawned chunk is Ready and light has settled, for a
/// few frames in a row.
pub(super) fn settle(app: &mut App, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut frames_done = 0;
    while frames_done < 3 {
        assert!(Instant::now() < deadline, "timed out waiting: {what}");
        app.update();
        frames_done = if settled_but(app, None) {
            frames_done + 1
        } else {
            0
        };
    }
}

/// Fails unless every voxel of `chunks` reads the light of `reference`.
pub(super) fn assert_matches(
    app: &mut App,
    chunks: &[IVec3],
    reference: &(Reference, Reference),
    when: &str,
) {
    let spawned = spawned(app);
    for chunk in chunks {
        let boxed = (-1..=1).all(|z| {
            (-1..=1).all(|y| {
                (-1..=1).all(|x| spawned.contains(&(*chunk + IVec3::new(x, y, z))))
            })
        });
        assert!(boxed, "the box of {chunk} isn't loaded");
        let light =
            chunk_light(app, *chunk).unwrap_or_else(|| panic!("{chunk} has no light"));
        for (p, levels) in light {
            assert_eq!(
                (levels.sky, levels.voxel),
                (
                    reference.0.read(reference.0.sky_at(p)),
                    reference.1.read(reference.1.voxel_at(p))
                ),
                "at {p} in {chunk} {when}"
            );
        }
    }
}

/// Streams [`cavern`], then sets `edits`, and then sets the voxels back. Light
/// in `chunks` must match the reference once settled at each step.
fn edit_and_undo(chunks: &[IVec3], edits: &[(IVec3, WorldVoxel)]) {
    // A chunk beside the origin needs a wider spawning distance to have its
    // whole box loaded.
    let spawning_distance = if chunks == [IVec3::ZERO] { 2 } else { 3 };
    let mut app = app(LampWorld {
        spawning_distance,
        ..world()
    });
    settle(&mut app, "the world to stream in");
    let before = if chunks == [IVec3::ZERO] {
        origin_reference()
    } else {
        &reference(chunks, cavern)
    };
    assert_matches(&mut app, chunks, before, "before the edit");

    set_voxels(&mut app, edits);
    settle(&mut app, "light to settle after the edit");
    let after = reference(chunks, edited(edits));
    assert_matches(&mut app, chunks, &after, "after the edit");

    let undo: Vec<(IVec3, WorldVoxel)> =
        edits.iter().map(|(p, _)| (*p, cavern(*p))).collect();
    set_voxels(&mut app, &undo);
    settle(&mut app, "light to settle after the undo");
    assert_matches(&mut app, chunks, before, "after the undo");
}

pub(super) fn place(p: IVec3) -> (IVec3, WorldVoxel) {
    (p, WorldVoxel::Solid(STONE))
}

pub(super) fn dig(p: IVec3) -> (IVec3, WorldVoxel) {
    (p, WorldVoxel::Air)
}

#[test]
fn edits_where_light_is_match_the_reference() {
    // Lit by sky light from the shaft, and by the lamp.
    edit_and_undo(&[IVec3::ZERO], &[place(IVec3::new(2, 10, 3))]);
    edit_and_undo(&[IVec3::ZERO], &[place(IVec3::new(-4, 5, 2))]);
}

#[test]
fn edits_against_chunk_faces_match_the_reference() {
    let chunks = [IVec3::ZERO, IVec3::X];
    edit_and_undo(&chunks, &[place(IVec3::new(31, 6, 8))]);
    edit_and_undo(&chunks, &[place(IVec3::new(32, 6, 8))]);
    edit_and_undo(&[IVec3::ZERO, IVec3::NEG_Y], &[dig(IVec3::new(10, 0, 10))]);
}

#[test]
fn placing_and_removing_a_torch_matches_the_reference() {
    edit_and_undo(
        &[IVec3::ZERO],
        &[(IVec3::new(16, 10, 28), WorldVoxel::Solid(LAMP))],
    );
    // The lamp in the floor, removed and put back.
    edit_and_undo(&[IVec3::ZERO], &[place(FLOOR_LAMP)]);
}

#[test]
fn digs_match_the_reference() {
    // The cavern's floor, and its roof.
    edit_and_undo(&[IVec3::ZERO], &[dig(IVec3::new(14, 3, 12))]);
    edit_and_undo(&[IVec3::ZERO], &[dig(IVec3::new(14, 16, 12))]);
}

#[test]
fn placing_in_a_shafts_pool_matches_the_reference() {
    edit_and_undo(&[IVec3::ZERO], &[place(IVec3::new(9, 4, 8))]);
    edit_and_undo(&[IVec3::ZERO], &[place(IVec3::new(8, 4, 8))]);
}

#[test]
fn capping_and_uncapping_a_shaft_matches_the_reference() {
    // The shaft's top, in the chunk above the origin.
    edit_and_undo(&[IVec3::ZERO], &[place(IVec3::new(8, 39, 8))]);
}

#[test]
fn capping_and_uncapping_a_roof_hole_matches_the_reference() {
    let cap: Vec<(IVec3, WorldVoxel)> = (20..23)
        .flat_map(|z| (20..23).map(move |x| place(IVec3::new(x, 39, z))))
        .collect();
    edit_and_undo(&[IVec3::ZERO], &cap);
}

#[test]
fn a_radius_8_bomb_and_its_undo_match_the_reference() {
    let centre = IVec3::new(16, 16, 16);
    let bomb: Vec<(IVec3, WorldVoxel)> = (-8..=8)
        .flat_map(|z| {
            (-8..=8).flat_map(move |y| (-8..=8).map(move |x| IVec3::new(x, y, z)))
        })
        .filter(|offset| offset.length_squared() <= 64)
        .map(|offset| dig(centre + offset))
        .collect();
    edit_and_undo(&[IVec3::ZERO], &bomb);
}

/// Returns the voxels of [`cavern`] with its floor lamp turned to stone and
/// its shaft filled.
fn dark_cavern(p: IVec3) -> WorldVoxel {
    let shaft = p.x == 8 && p.z == 8 && (16..40).contains(&p.y);
    if p == FLOOR_LAMP || shaft {
        WorldVoxel::Solid(STONE)
    } else {
        cavern(p)
    }
}

/// Hands the world of `app` `generator` through `set_generator`.
fn set_generator(app: &mut App, generator: impl VoxelWorldGenerator<u8>) {
    let mut generator = Some(generator);
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.set_generator(generator.take().unwrap())
        })
        .unwrap();
}

fn edited_chunks(app: &mut App) -> Vec<(IVec3, u64)> {
    app.world_mut()
        .run_system_once(|voxel_world: VoxelWorld<LampWorld>| voxel_world.edited_chunks())
        .unwrap()
}

fn get_voxel(app: &mut App, position: IVec3) -> WorldVoxel {
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.get_voxel(position)
        })
        .unwrap()
}

#[test]
fn switching_generators_and_back_with_edits_settles_on_the_reference_of_each() {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    let edit = place(IVec3::new(2, 10, 3));
    set_voxels(&mut app, &[edit]);
    settle(&mut app, "light to settle after the edit");
    let sequences = edited_chunks(&mut app);

    // A generator of another type, over voxels that change the emissive
    // voxels and the occupancy of the chunk but none of its voxel edits.
    set_generator(&mut app, generator_fn(|_key| dark_cavern));
    assert!(
        !light_is_settled(&mut app),
        "light settled before the new generator was installed"
    );
    settle(&mut app, "light to settle on the new generator");
    assert_eq!(get_voxel(&mut app, FLOOR_LAMP), WorldVoxel::Solid(STONE));
    assert_eq!(get_voxel(&mut app, edit.0), edit.1);
    assert_eq!(edited_chunks(&mut app), sequences);
    let dark = reference(&[IVec3::ZERO], |p| {
        if p == edit.0 {
            edit.1
        } else {
            dark_cavern(p)
        }
    });
    assert_matches(&mut app, &[IVec3::ZERO], &dark, "on the new generator");

    set_generator(&mut app, world().generator());
    settle(&mut app, "light to settle on the first generator again");
    assert_eq!(get_voxel(&mut app, FLOOR_LAMP), WorldVoxel::Solid(LAMP));
    assert_eq!(get_voxel(&mut app, edit.0), edit.1);
    assert_eq!(edited_chunks(&mut app), sequences);
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], edited(&[edit])),
        "back on the first generator",
    );
}

/// Edits across the origin chunk and the chunk above it: a placed stone and
/// a dug floor where light is, a torch, the floor lamp turned to stone, and
/// the shaft capped, and a second shaft dug through the roof.
fn edits_to_remove() -> Vec<(IVec3, WorldVoxel)> {
    let mut edits = vec![
        place(IVec3::new(2, 10, 3)),
        dig(IVec3::new(14, 3, 12)),
        (IVec3::new(16, 10, 28), WorldVoxel::Solid(LAMP)),
        place(FLOOR_LAMP),
        place(IVec3::new(8, 39, 8)),
    ];
    edits.extend((16..40).map(|y| dig(IVec3::new(-4, y, -4))));
    edits
}

/// Streams [`cavern`], sets `edits`, then runs `remove` and checks that
/// light settles back on the unedited cavern.
fn remove_edits(
    what: &str,
    edits: Vec<(IVec3, WorldVoxel)>,
    remove: impl FnMut(VoxelWorld<LampWorld>) + Send + Sync + 'static,
) {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    set_voxels(&mut app, &edits);
    settle(&mut app, "light to settle after the edits");
    let after = reference(&[IVec3::ZERO], edited(&edits));
    assert_matches(&mut app, &[IVec3::ZERO], &after, "after the edits");

    app.world_mut().run_system_once(remove).unwrap();
    settle(&mut app, &format!("light to settle after {what}"));
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        origin_reference(),
        &format!("after {what}"),
    );
}

#[test]
fn clearing_edits_matches_the_reference() {
    remove_edits(
        "clearing the edits",
        edits_to_remove(),
        |mut voxel_world| {
            voxel_world.clear_voxels_in(IVec3::splat(-32), IVec3::splat(64));
        },
    );
}

#[test]
fn forgetting_edits_matches_the_reference() {
    remove_edits(
        "forgetting the edits",
        edits_to_remove(),
        |mut voxel_world| {
            voxel_world.forget_edits();
        },
    );
}

#[test]
fn light_is_settled_goes_false_on_a_forget_until_its_light_lands() {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    set_voxels(&mut app, &[place(IVec3::new(2, 10, 3))]);
    settle(&mut app, "light to settle after the edit");
    assert!(light_is_settled(&mut app));

    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.forget_edits();
        })
        .unwrap();
    assert!(!light_is_settled(&mut app), "settled with a forget waiting");
    settle(&mut app, "light to settle after the forget");
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        origin_reference(),
        "after the forget",
    );
}

#[test]
fn a_commit_moving_only_a_chunks_edit_sequence_brings_its_light_up_to_it() {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    // A voxel of the cavern's air, edited to the air it already is.
    let at = IVec3::new(2, 10, 3);
    let delta = |seq: u64, voxel: WorldVoxel| EditDelta {
        chunk: IVec3::ZERO,
        seq,
        full: false,
        voxels: Voxels::Sparse(vec![(voxel_index(at) as u16, voxel)]),
    };
    apply_deltas(&mut app, vec![delta(1, WorldVoxel::Air)]);
    settle(&mut app, "light to settle after the first delta");

    // Stone and back to air in one frame: the commit changes no voxel, and
    // moves the chunk's edit sequence from 1 to 3.
    apply_deltas(
        &mut app,
        vec![
            delta(2, WorldVoxel::Solid(STONE)),
            delta(3, WorldVoxel::Air),
        ],
    );
    settle(&mut app, "light to settle after the deltas");

    let stamp = app
        .world()
        .resource::<VoxelEdits<LampWorld, u8>>()
        .edit_stamp(IVec3::ZERO);
    let held = app
        .world()
        .resource::<LightSettings<LampWorld>>()
        .view
        .read()
        .get(&IVec3::ZERO)
        .map(|chunk| chunk.edits);
    assert_eq!(held, Some(stamp), "light holds the origin at an old stamp");
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        origin_reference(),
        "after the deltas",
    );
}

#[test]
fn clearing_a_block_of_thousands_of_edits_matches_the_reference() {
    // Stone filling the cavern from the floor up 8 voxels, over 24 x 16
    // voxels of the origin chunk, and the floor lamp put out.
    let (min, max) = (IVec3::new(0, 4, 0), IVec3::new(24, 12, 16));
    let mut edits: Vec<_> = (min.z..max.z)
        .flat_map(|z| {
            (min.y..max.y).flat_map(move |y| {
                (min.x..max.x).map(move |x| place(IVec3::new(x, y, z)))
            })
        })
        .collect();
    edits.push(place(FLOOR_LAMP));
    remove_edits("clearing the block", edits, move |mut voxel_world| {
        voxel_world.clear_voxels_in(min, max);
        voxel_world.clear_voxels_in(FLOOR_LAMP, FLOOR_LAMP + 1);
    });
}

/// Returns stone below y = 72 and air above, with a cave from y = 4 up to a
/// roof at y = 64. The roof lies wholly in the chunks two above the origin, so an edit
/// of the roof leaves the voxels and padding of the origin chunk as they are.
fn roofed_cave(p: IVec3) -> WorldVoxel {
    let cave =
        (-12..44).contains(&p.x) && (4..64).contains(&p.y) && (-12..44).contains(&p.z);
    if p.y >= 72 || cave {
        WorldVoxel::Air
    } else {
        WorldVoxel::Solid(STONE)
    }
}

#[test]
fn clearing_a_hole_of_hundreds_of_edits_dug_through_a_roof_matches_the_reference() {
    // A hole of 6 x 6 columns dug through the roof of [`roofed_cave`], more
    // removed edits in the chunk of the roof than one commit looks up the
    // generated voxels of. Each column it opens already has sky below.
    let edits: Vec<_> = (4..10)
        .flat_map(|z| {
            (64..72).flat_map(move |y| (4..10).map(move |x| dig(IVec3::new(x, y, z))))
        })
        .collect();
    assert!(edits.len() > 256);
    let chunks = [IVec3::ZERO];
    let mut app = app(LampWorld {
        scene: Arc::new(roofed_cave),
        ..world()
    });
    settle(&mut app, "the world to stream in");
    let set: HashMap<IVec3, WorldVoxel> = edits.iter().copied().collect();
    let edited = |p| set.get(&p).copied().unwrap_or_else(|| roofed_cave(p));
    set_voxels(&mut app, &edits);
    settle(&mut app, "light to settle after the edits");
    assert_matches(
        &mut app,
        &chunks,
        &reference(&chunks, edited),
        "after the edits",
    );

    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.clear_voxels_in(IVec3::new(0, 64, 0), IVec3::new(32, 96, 32));
        })
        .unwrap();
    settle(&mut app, "light to settle after clearing the edits");
    assert_matches(
        &mut app,
        &chunks,
        &reference(&chunks, roofed_cave),
        "after clearing the edits",
    );
}

/// The edit deltas the sender world of
/// [`a_receiver_of_edit_deltas_settles_on_the_reference`] committed.
#[derive(Resource, Default)]
struct Sent(Vec<EditDelta<u8>>);

type Sender = crate::test::FloorWorld;

fn record_sent(
    mut sent: ResMut<Sent>,
    mut messages: MessageReader<EditsCommitted<Sender>>,
) {
    sent.0
        .extend(messages.read().map(|message| message.delta.clone()));
}

fn apply_deltas(app: &mut App, deltas: Vec<EditDelta<u8>>) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LampWorld>| {
            for delta in &deltas {
                voxel_world.apply_delta(delta.clone()).unwrap();
            }
        })
        .unwrap();
}

#[test]
fn a_receiver_of_edit_deltas_settles_on_the_reference() {
    // A sender world with no camera, which only commits edits, beside the
    // receiver that renders the cavern.
    let mut app = app(world());
    app.add_plugins(VoxelWorldPlugin::<Sender>::minimal())
        .init_resource::<Sent>()
        .add_systems(Update, record_sent);
    settle(&mut app, "the world to stream in");

    let edits = [
        place(IVec3::new(2, 10, 3)),
        dig(IVec3::new(14, 3, 12)),
        (IVec3::new(16, 10, 28), WorldVoxel::Solid(LAMP)),
    ];
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<Sender>| {
            for (position, voxel) in edits {
                voxel_world.set_voxel(position, voxel);
            }
        })
        .unwrap();
    app.update();
    let deltas = std::mem::take(&mut app.world_mut().resource_mut::<Sent>().0);
    assert_eq!(deltas.len(), 1);
    apply_deltas(&mut app, deltas);
    settle(&mut app, "light to settle after the deltas");
    let after = reference(&[IVec3::ZERO], edited(&edits));
    assert_matches(&mut app, &[IVec3::ZERO], &after, "after the deltas");

    // An edit of the receiver's own, which the sender's full delta then
    // removes. The sender's next edit sets a voxel to the stone it already
    // is, so its full delta is as new as the receiver's edits.
    set_voxels(&mut app, &[place(IVec3::new(9, 4, 8))]);
    settle(&mut app, "light to settle after the receiver's edit");
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<Sender>| {
            voxel_world.set_voxel(IVec3::new(0, 30, 0), WorldVoxel::Solid(STONE));
        })
        .unwrap();
    app.update();
    let full = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<Sender>| {
            voxel_world.full_delta(IVec3::ZERO)
        })
        .unwrap();
    apply_deltas(&mut app, vec![full]);
    settle(&mut app, "light to settle after the full delta");
    assert_matches(&mut app, &[IVec3::ZERO], &after, "after the full delta");
}

pub(super) fn relights_started(app: &App) -> u64 {
    app.world()
        .resource::<LightSettings<LampWorld>>()
        .counters()
        .relights
        .load(Ordering::Relaxed)
}

/// One app update, after waiting as long as a frame at 50 frames a second
/// takes, so tasks started on the frame before have had time to finish.
pub(super) fn paced_update(app: &mut App) {
    std::thread::sleep(Duration::from_millis(20));
    app.update();
}

/// Whether every chunk task, relight and probe running in `app` has finished.
fn tasks_finished(app: &mut App) -> bool {
    use crate::chunk_lifecycle::{ChunkState, ChunkStateOf};
    use crate::light::{fill::driver::SkyFillWork, probe::SkyProbes, relight::LightWork};

    let world = app.world_mut();
    let chunks_finished =
        world
            .query::<&ChunkStateOf<LampWorld>>()
            .iter(world)
            .all(|state| match state {
                ChunkState::Generating { task, .. } => task.is_finished(),
                _ => true,
            });
    chunks_finished
        && world.resource::<LightWork<LampWorld>>().tasks_finished()
        && world
            .get_resource::<SkyProbes<LampWorld>>()
            .is_none_or(|probes| probes.tasks_finished())
        && world
            .get_resource::<SkyFillWork<LampWorld>>()
            .is_none_or(|fill| fill.tasks_finished())
}

/// One app update, once every task running has finished, as a frame long
/// enough for the tasks started on the frame before.
///
/// The task pool is shared by every test in the process, so a fixed wait can
/// end before a task even starts.
pub(super) fn framed_update(app: &mut App) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !tasks_finished(app) {
        assert!(Instant::now() < deadline, "timed out waiting for tasks");
        std::thread::sleep(Duration::from_millis(1));
    }
    app.update();
}

#[test]
fn a_single_voxel_edits_light_lands_within_2_frames() {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    for _ in 0..5 {
        framed_update(&mut app);
    }
    let edit = [place(IVec3::new(9, 4, 8))];
    set_voxels(&mut app, &edit);
    // Frame 0, which commits the edit.
    app.update();
    let mut frames = 0;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(frames <= 2, "the edit's light hasn't landed by frame 2");
        framed_update(&mut app);
    }
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], edited(&edit)),
        "after the edit",
    );
}

#[test]
fn an_edit_in_a_dark_cave_starts_no_relight() {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    let before = relights_started(&app);

    // A stone placed in the sealed pocket, and a voxel of its wall dug.
    let edits = [place(IVec3::new(28, 25, 4)), dig(IVec3::new(25, 25, 4))];
    for edit in edits {
        set_voxels(&mut app, &[edit]);
        settle(&mut app, "the edit to settle");
    }
    assert_eq!(relights_started(&app), before);
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], edited(&edits)),
        "after the edits",
    );
}

/// The voxel at `p` in the published chunk holding it.
fn published_voxel(app: &mut App, p: IVec3) -> Option<WorldVoxel> {
    app.world_mut()
        .run_system_once(move |chunk_map: Res<ChunkMap<LampWorld, u8>>| {
            let map = chunk_map.get_read_lock();
            map.get(&ChunkKey::new(p.div_euclid(IVec3::splat(32)), 0))?
                .get_voxel_at_world_position(p)
        })
        .unwrap()
}

#[test]
fn after_placing_a_block_the_old_floor_face_never_reads_the_new_solids_0_for_a_frame() {
    let _holding = Hold::exclusive();
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    // On the cavern's floor, in sky light from the roof hole.
    let placed = IVec3::new(16, 4, 16);
    let lit = light_at(&mut app, placed).unwrap();
    assert!(lit.sky > 0.0);

    // The origin's new mesh waits, so its light lands first.
    let hold = Hold::new(IVec3::ZERO);
    app.world_mut().resource_mut::<LampWorld>().mesh_hold = Some(hold.clone());
    set_voxels(&mut app, &[place(placed)]);
    for _ in 0..30 {
        paced_update(&mut app);
        assert_eq!(published_voxel(&mut app, placed), Some(WorldVoxel::Air));
        assert_eq!(
            light_at(&mut app, placed),
            Some(lit),
            "the old floor face reads the placed block's light"
        );
    }

    hold.release();
    let deadline = Instant::now() + Duration::from_secs(20);
    while published_voxel(&mut app, placed) == Some(WorldVoxel::Air) {
        assert!(Instant::now() < deadline, "timed out waiting for the mesh");
        app.update();
    }
    // The new mesh and the new light landed in the same frame.
    let above = placed + IVec3::Y;
    let truth = reference(&[IVec3::ZERO], edited(&[place(placed)]));
    assert_eq!(
        light_at(&mut app, above).unwrap().sky,
        truth.0.sky_at(above) as f32
    );
    settle(&mut app, "light to settle");
    assert_matches(&mut app, &[IVec3::ZERO], &truth, "after the edit");
}

#[test]
fn digging_every_frame_keeps_light_moving_and_light_settles_once_digging_stops() {
    let mut app = app(LampWorld {
        spawning_distance: 3,
        ..world()
    });
    settle(&mut app, "the world to stream in");

    // A tunnel along -x from the cavern's wall at y = 4, beside the lamp's
    // side of the cavern, a voxel a frame.
    let tunnel: Vec<(IVec3, WorldVoxel)> =
        (13..33).map(|x| dig(IVec3::new(-x, 4, 2))).collect();
    let first = tunnel[0].0;
    for edit in &tunnel {
        set_voxels(&mut app, &[*edit]);
        paced_update(&mut app);
    }
    // The first voxels dug have their light while digging goes on.
    let read = light_at(&mut app, first);
    let published = published_voxel(&mut app, first);
    assert!(read.unwrap().voxel > 0.0, "{read:?} {published:?}");
    assert!(!light_is_settled(&mut app) || relights_started(&app) > 0);

    settle(&mut app, "light to settle once digging stops");
    let chunks = [IVec3::ZERO, IVec3::NEG_X];
    assert_matches(
        &mut app,
        &chunks,
        &reference(&chunks, edited(&tunnel)),
        "after digging",
    );
}

#[test]
fn light_is_settled_goes_false_on_an_edit_and_true_once_everything_lands() {
    let mut app = app(world());
    settle(&mut app, "the world to stream in");
    assert!(light_is_settled(&mut app));

    let edit = [place(IVec3::new(2, 10, 3))];
    set_voxels(&mut app, &edit);
    assert!(!light_is_settled(&mut app), "settled with an edit waiting");
    app.update();
    assert!(!light_is_settled(&mut app), "settled on the edit's frame");
    settle(&mut app, "light to settle");
    assert!(light_is_settled(&mut app));
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], edited(&edit)),
        "after the edit",
    );
}
