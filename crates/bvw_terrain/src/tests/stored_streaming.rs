//! A headless world streams a `Terrain::precomputed` until nothing is
//! pending, and no key answers `NotYet`

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy_voxel_world::lifecycle_bench;
use bevy_voxel_world::prelude::*;

use super::{hills, precomputed};
use crate::Terrain;

/// A precomputed terrain that counts the keys it answers with voxels and
/// those it answers `NotYet`.
struct Counted {
    terrain: Terrain<u8>,
    counts: Counts,
}

/// How many keys a world's terrain answered with voxels, and how many
/// `NotYet`.
#[derive(Clone, Default)]
struct Counts {
    voxels: Arc<AtomicUsize>,
    not_yet: Arc<AtomicUsize>,
}

impl VoxelWorldGenerator<u8> for Counted {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let answer = self.terrain.chunk(key);
        let count = match answer {
            ChunkAnswer::Voxels(_) => &self.counts.voxels,
            ChunkAnswer::NotYet => &self.counts.not_yet,
        };
        count.fetch_add(1, Ordering::Relaxed);
        answer
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        self.terrain.fill_hint(key)
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        self.terrain.take_invalidations()
    }
}

/// A world of a precomputed hilly terrain, 6 chunks out, level 0 within 2
/// chunks of the camera, level 1 within 4 and level 2 beyond.
#[derive(Resource, Clone, Default)]
struct Precomputed {
    counts: Counts,
}

impl VoxelWorldConfig for Precomputed {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        6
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

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        let result = precomputed(hills([-300, -300], [300, 300]), 128);
        let terrain =
            Terrain::precomputed(result, |_| Some(1)).expect("the result is accepted");
        Counted {
            terrain,
            counts: self.counts.clone(),
        }
    }
}

/// Streams the world from a camera over the rectangle's centre until
/// nothing is in flight for 3 frames, and no key answered `NotYet`.
#[test]
fn a_precomputed_terrain_streams_with_no_key_not_yet() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, VoxelWorldPlugin::<Precomputed>::minimal()))
        .add_systems(Startup, |mut commands: Commands| {
            let transform = Transform::from_xyz(5.0, 60.0, 5.0);
            commands.spawn((
                Camera3d::default(),
                transform,
                GlobalTransform::from(transform),
                VoxelWorldCamera::<Precomputed>::default(),
            ));
        });
    let deadline = Instant::now() + Duration::from_secs(600);
    let mut quiet = 0;
    while quiet < 3 {
        app.update();
        let world = app.world();
        let answered = world
            .resource::<Precomputed>()
            .counts
            .voxels
            .load(Ordering::Relaxed);
        quiet = match lifecycle_bench::in_flight::<Precomputed>(world) == (0, 0)
            && answered > 0
        {
            true => quiet + 1,
            false => 0,
        };
        assert!(Instant::now() < deadline, "the world never settled");
    }
    let counts = &app.world().resource::<Precomputed>().counts;
    let answered = counts.voxels.load(Ordering::Relaxed);
    assert!(answered > 20, "{answered} keys answered");
    assert_eq!(counts.not_yet.load(Ordering::Relaxed), 0);
}
