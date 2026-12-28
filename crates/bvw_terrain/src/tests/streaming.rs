//! A lit headless world over the bar-weight reference terrain's stack,
//! streamed in a debug build: no generated chunk disagrees with its hint
//!
//! The same world with every hint `Unknown` streams beside it, and the
//! test prints what each generated and how long each took to settle.

use std::fmt::Debug;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

use bevy::ecs::system::SystemState;
use bevy::log::tracing::field::{Field, Visit};
use bevy::log::tracing::{self, Event, Subscriber};
use bevy::log::tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use bevy::log::tracing_subscriber::registry;
use bevy::prelude::*;
use bevy_voxel_world::prelude::*;
use bevy_voxel_world::{lifecycle_bench, light_bench};
use bvw_terrain_core::surface::Surface;

use super::materials;
use super::stacks::bar_weight;
use crate::Terrain;

/// How many of BVW's warnings that a generated chunk disagrees with its
/// hint were logged in this test binary.
static MISMATCHES: AtomicUsize = AtomicUsize::new(0);

/// Counts BVW's warning that a generated chunk was hinted other voxels.
struct Mismatches;

impl<S: Subscriber> Layer<S> for Mismatches {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        let mut message = Message(String::new());
        event.record(&mut message);
        if message.0.contains("but generated other voxels") {
            MISMATCHES.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// An event's message.
struct Message(String);

impl Visit for Message {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

/// Counts the warnings of every world in the binary, from now on.
fn count_mismatches() {
    static SET: Once = Once::new();
    SET.call_once(|| {
        tracing::subscriber::set_global_default(registry().with(Mismatches))
            .expect("nothing else in the tests sets a subscriber");
    });
}

/// The terrain over the bar-weight stack, which counts the chunks it
/// generates, and hints them by the hint rule or, without `HINTED`,
/// `Unknown` throughout.
struct Counted<const HINTED: bool> {
    terrain: Terrain<u8>,
    generated: Arc<AtomicUsize>,
}

impl<const HINTED: bool> VoxelWorldGenerator<u8> for Counted<HINTED> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let answer = self.terrain.chunk(key);
        if matches!(answer, ChunkAnswer::Voxels(_)) {
            self.generated.fetch_add(1, Ordering::Relaxed);
        }
        answer
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        match HINTED {
            true => self.terrain.fill_hint(key),
            false => FillHint::Unknown,
        }
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        self.terrain.take_invalidations()
    }
}

/// A lit world of the terrain, 6 chunks out, level 0 within 3 chunks of
/// the camera and level 1 beyond.
#[derive(Resource, Clone, Default)]
struct Lit<const HINTED: bool> {
    generated: Arc<AtomicUsize>,
}

impl<const HINTED: bool> VoxelWorldConfig for Lit<HINTED> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        6
    }

    // Generated chunks within it are checked against their hints whatever
    // they're hinted, down below the surface.
    fn min_despawn_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn chunk_lod(&self, position: IVec3, _: Option<LodLevel>, camera: Vec3) -> LodLevel {
        let camera = (camera / 32.0).floor().as_ivec3();
        match (position - camera).abs().max_element() < 3 {
            true => 0,
            false => 1,
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        let (terrain, _) = Terrain::live(bar_weight(), materials(), |_| Some(1))
            .expect("the settings are accepted");
        Counted::<HINTED> {
            terrain,
            generated: Arc::clone(&self.generated),
        }
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }
}

/// Streams a headless world of `Lit<HINTED>` from a camera 40 voxels above
/// the surface at the origin until nothing is in flight and light has
/// settled, with no relight waiting, for 3 frames, and returns how many chunks it generated and how
/// long it took.
fn stream<const HINTED: bool>() -> (usize, Duration) {
    let surface = Surface::new(&bar_weight())
        .column([0, 0])
        .expect("within the rectangle")
        .kept
        .surface();
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, VoxelWorldPlugin::<Lit<HINTED>>::minimal()))
        .add_systems(Startup, move |mut commands: Commands| {
            let transform = Transform::from_xyz(5.0, surface as f32 + 40.0, 5.0);
            commands.spawn((
                Camera3d::default(),
                transform,
                GlobalTransform::from(transform),
                VoxelWorldCamera::<Lit<HINTED>>::default(),
            ));
        });
    let start = Instant::now();
    let deadline = start + Duration::from_secs(600);
    let mut voxel_world = SystemState::<VoxelWorld<Lit<HINTED>>>::new(app.world_mut());
    let mut settled = 0;
    while settled < 3 {
        app.update();
        let lit = voxel_world.get(app.world()).unwrap().light_is_settled();
        let world = app.world();
        let generated = world
            .resource::<Lit<HINTED>>()
            .generated
            .load(Ordering::Relaxed);
        let quiet = lifecycle_bench::in_flight::<Lit<HINTED>>(world) == (0, 0)
            && light_bench::relights_are_settled::<Lit<HINTED>>(world)
            && lit;
        settled = match quiet && generated > 0 {
            true => settled + 1,
            false => 0,
        };
        assert!(Instant::now() < deadline, "the world never settled");
    }
    let generated = app
        .world()
        .resource::<Lit<HINTED>>()
        .generated
        .load(Ordering::Relaxed);
    (generated, start.elapsed())
}

/// The hinted world streams with no chunk that disagrees with its hint, and
/// generates fewer chunks than the one hinted `Unknown`.
#[test]
fn a_lit_world_streams_with_no_chunk_that_disagrees_with_its_hint() {
    count_mismatches();
    let (hinted, hinted_time) = stream::<true>();
    assert_eq!(MISMATCHES.load(Ordering::Relaxed), 0, "a chunk disagreed");
    let (unknown, unknown_time) = stream::<false>();
    println!(
        "Hinted: {hinted} chunks generated, settled in {hinted_time:.2?}. \
         Unknown: {unknown} chunks generated, settled in {unknown_time:.2?}."
    );
    assert!(hinted < unknown, "{hinted} chunks against {unknown}");
    assert_eq!(MISMATCHES.load(Ordering::Relaxed), 0, "a chunk disagreed");
}
