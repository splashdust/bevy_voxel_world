use bevy::prelude::*;

use super::scripted_generator::ScriptedGenerator;
use super::{spawn_camera, test_plugins, update_until};
use crate::prelude::*;

/// Returns the voxel `generator` gives at `position` from its lookup for
/// `key`, or `None` when it answers `NotYet`.
fn voxel_at(
    generator: &impl VoxelWorldGenerator<u8>,
    key: ChunkKey,
    position: IVec3,
) -> Option<WorldVoxel> {
    match generator.chunk(key) {
        ChunkAnswer::Voxels(mut lookup) => Some(lookup(position)),
        ChunkAnswer::NotYet => None,
    }
}

/// Returns solid material 2 below y = 2 and air above it, where x is 0 to 15,
/// and unset everywhere else.
fn authored_area(position: IVec3) -> WorldVoxel {
    if !(0..16).contains(&position.x) {
        WorldVoxel::Unset
    } else if position.y < 2 {
        WorldVoxel::Solid(2)
    } else {
        WorldVoxel::Air
    }
}

/// Returns solid material 1 below y = 4, and air above it.
fn terrain(position: IVec3) -> WorldVoxel {
    if position.y < 4 {
        WorldVoxel::Solid(1)
    } else {
        WorldVoxel::Air
    }
}

#[test]
fn the_fallback_answers_where_the_first_generator_is_unset_and_authored_air_keeps_it_out()
{
    let composite =
        generator_fn(|_key| authored_area).with_fallback(generator_fn(|_key| terrain));
    let key = ChunkKey::new(IVec3::ZERO, 0);
    let voxels: Vec<_> = [
        IVec3::new(4, 1, 4),
        IVec3::new(4, 3, 4),
        IVec3::new(20, 3, 4),
        IVec3::new(20, 5, 4),
    ]
    .into_iter()
    .map(|position| voxel_at(&composite, key, position))
    .collect();
    assert_eq!(
        voxels,
        [
            Some(WorldVoxel::Solid(2)),
            Some(WorldVoxel::Air),
            Some(WorldVoxel::Solid(1)),
            Some(WorldVoxel::Air),
        ]
    );
}

/// Returns the key of the level-0 chunk at chunk position `(x, 0, 0)`.
fn key_at(x: i32) -> ChunkKey {
    ChunkKey::new(IVec3::new(x, 0, 0), 0)
}

/// Returns the hint the first generator gives in the hint tests: all of
/// material 2 at chunk x = 0, all unset at x = 1, and unknown everywhere else.
fn first_hint(key: ChunkKey) -> FillHint {
    match key.position.x {
        0 => FillHint::Uniform(WorldVoxel::Solid(2)),
        1 => FillHint::Uniform(WorldVoxel::Unset),
        _ => FillHint::Unknown,
    }
}

/// Returns a first generator hinted by [`first_hint`], and a fallback hinted
/// all of material 1, neither of which has any key released yet.
fn hinted_pair() -> (ScriptedGenerator, ScriptedGenerator) {
    let first = ScriptedGenerator::new(authored_area);
    first.set_hint(first_hint);
    let fallback = ScriptedGenerator::new(terrain);
    fallback.set_hint(|_| FillHint::Uniform(WorldVoxel::Solid(1)));
    (first, fallback)
}

#[test]
fn a_uniform_hint_of_the_first_generator_is_the_hint_and_only_the_first_is_consulted() {
    let (first, fallback) = hinted_pair();
    let composite = first.clone().with_fallback(fallback);
    first.release(key_at(0));

    assert_eq!(
        composite.fill_hint(key_at(0)),
        FillHint::Uniform(WorldVoxel::Solid(2))
    );
    // The fallback answers `NotYet`, and isn't asked.
    assert_eq!(
        voxel_at(&composite, key_at(0), IVec3::new(4, 1, 4)),
        Some(WorldVoxel::Solid(2))
    );
}

#[test]
fn a_uniform_unset_hint_of_the_first_generator_hands_the_key_to_the_fallback() {
    let (first, fallback) = hinted_pair();
    let composite = first.with_fallback(fallback.clone());
    fallback.release(key_at(1));

    assert_eq!(
        composite.fill_hint(key_at(1)),
        FillHint::Uniform(WorldVoxel::Solid(1))
    );
    // The first generator answers `NotYet`, and isn't asked. Its lookup would
    // give material 2 here.
    assert_eq!(
        voxel_at(&composite, key_at(1), IVec3::new(4, 1, 4)),
        Some(WorldVoxel::Solid(1))
    );
}

#[test]
fn an_unknown_hint_of_the_first_generator_consults_both_and_waits_for_either() {
    let (first, fallback) = hinted_pair();
    let composite = first.clone().with_fallback(fallback.clone());
    let key = key_at(2);
    assert_eq!(composite.fill_hint(key), FillHint::Unknown);

    first.release(key);
    assert_eq!(voxel_at(&composite, key, IVec3::new(20, 3, 4)), None);

    fallback.release(key);
    assert_eq!(
        voxel_at(&composite, key, IVec3::new(20, 3, 4)),
        Some(WorldVoxel::Solid(1))
    );

    first.hold(key);
    assert_eq!(voxel_at(&composite, key, IVec3::new(20, 3, 4)), None);
}

#[test]
fn each_wanted_key_goes_in_order_to_the_parts_consulted_for_it() {
    let (first, fallback) = hinted_pair();
    let composite = first.clone().with_fallback(fallback.clone());
    composite.want(&[key_at(2), key_at(0), key_at(1), key_at(3)]);
    assert_eq!(first.wanted(), [key_at(2), key_at(0), key_at(3)]);
    assert_eq!(fallback.wanted(), [key_at(2), key_at(1), key_at(3)]);
}

#[test]
fn the_invalidations_of_both_parts_are_reported_unfiltered() {
    let (first, fallback) = hinted_pair();
    let composite = first.clone().with_fallback(fallback.clone());
    let of_first = VoxelRange::of_chunk(key_at(5));
    // The first generator hints this chunk uniform, so the fallback never
    // answers in it, yet its range is still reported.
    let of_fallback = VoxelRange::of_chunk(key_at(0));
    first.invalidate(of_first);
    fallback.invalidate(of_fallback);
    assert_eq!(composite.take_invalidations(), [of_first, of_fallback]);
    assert_eq!(composite.take_invalidations(), []);
}

/// A world whose generator is an authored area over terrain the game loads,
/// streamed all around the camera.
#[derive(Resource, Clone)]
struct AuthoredWorld {
    first: ScriptedGenerator,
    fallback: ScriptedGenerator,
}

impl Default for AuthoredWorld {
    /// Creates a world whose first generator has all of its data, and hints
    /// chunks from chunk x = 0 on all material 2, chunks below x = -1 all
    /// unset, and the chunks at x = -1 unknown. The fallback has no data yet.
    fn default() -> Self {
        let first = ScriptedGenerator::new(authored_area);
        first.release_all();
        first.set_hint(|key| match key.position.x {
            0.. => FillHint::Uniform(WorldVoxel::Solid(2)),
            -1 => FillHint::Unknown,
            _ => FillHint::Uniform(WorldVoxel::Unset),
        });
        Self {
            first,
            fallback: ScriptedGenerator::new(terrain),
        }
    }
}

impl VoxelWorldConfig for AuthoredWorld {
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

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.first.clone().with_fallback(self.fallback.clone())
    }
}

fn authored_app() -> (App, AuthoredWorld) {
    let config = AuthoredWorld::default();
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<AuthoredWorld>::minimal()))
        .insert_resource(config.clone())
        .add_systems(Startup, spawn_camera::<AuthoredWorld>);
    (app, config)
}

#[test]
fn a_fallback_that_loads_its_data_is_never_asked_for_a_key_the_first_generator_hints_uniform(
) {
    let (mut app, world) = authored_app();
    update_until(
        &mut app,
        "the fallback to be asked for keys at chunk x = -1 and below it",
        |_| {
            let wanted = world.fallback.wanted();
            wanted.iter().any(|key| key.position.x == -1)
                && wanted.iter().any(|key| key.position.x < -1)
        },
    );
    for _ in 0..10 {
        app.update();
    }
    let first = world.first.wanted();
    let fallback = world.fallback.wanted();
    assert!(
        fallback.iter().all(|key| key.position.x < 0),
        "the fallback was asked for a key hinted uniform: {fallback:?}"
    );
    assert!(
        first.iter().all(|key| key.position.x == -1),
        "the first generator was asked for a key hinted unset: {first:?}"
    );
    // Both parts are asked for the unknown keys, in the same order.
    let unknown: Vec<_> = fallback
        .iter()
        .copied()
        .filter(|key| key.position.x == -1)
        .collect();
    assert_eq!(first, unknown);
}

#[test]
fn both_parts_receive_the_streaming_reach() {
    let (mut app, world) = authored_app();
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(world.first.reaches(), 3);
    assert_eq!(world.fallback.reaches(), 3);
}

/// The names of the generators attached so far, in order.
#[derive(Resource, Default)]
struct Attached(Vec<&'static str>);

/// A generator that gives unset voxels, and notes its name in [`Attached`]
/// when it is attached.
struct Named(&'static str);

impl VoxelWorldGenerator<u8> for Named {
    fn chunk(&self, _key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        ChunkAnswer::Voxels(Box::new(|_| WorldVoxel::Unset))
    }

    fn attach(&mut self, world: &mut World) {
        world.get_resource_or_init::<Attached>().0.push(self.0);
    }
}

#[derive(Resource, Clone, Default)]
struct NamedWorld;

impl VoxelWorldConfig for NamedWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        Named("a")
            .with_fallback(Named("b"))
            .with_fallback(Named("c"))
    }
}

#[test]
fn every_part_of_a_chain_is_attached_in_order() {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<NamedWorld>::minimal()));
    app.update();
    assert_eq!(app.world().resource::<Attached>().0, ["a", "b", "c"]);
}

#[test]
fn fallbacks_chain_in_order_and_unset_through_the_whole_chain_stays_unset() {
    let composite = generator_fn(|_key| {
        |position: IVec3| match position.x {
            0 => WorldVoxel::Solid(1),
            _ => WorldVoxel::Unset,
        }
    })
    .with_fallback(generator_fn(|_key| {
        |position: IVec3| match position.x {
            0 | 1 => WorldVoxel::Solid(2),
            _ => WorldVoxel::Unset,
        }
    }))
    .with_fallback(generator_fn(|_key| {
        |position: IVec3| match position.x {
            0..=2 => WorldVoxel::Solid(3),
            _ => WorldVoxel::Unset,
        }
    }));
    let key = ChunkKey::new(IVec3::ZERO, 0);
    let voxels: Vec<_> = (0..4)
        .map(|x| voxel_at(&composite, key, IVec3::new(x, 0, 0)))
        .collect();
    assert_eq!(
        voxels,
        [
            Some(WorldVoxel::Solid(1)),
            Some(WorldVoxel::Solid(2)),
            Some(WorldVoxel::Solid(3)),
            Some(WorldVoxel::Unset),
        ]
    );
}
