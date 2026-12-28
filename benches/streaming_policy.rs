//! Streaming policy bench
//!
//! This bench times what asking every camera costs the streaming policy. A
//! chunk takes the finest LOD level that any camera reaching it wants, so
//! each frame the policy asks `chunk_lod_for_view` once for each camera
//! reaching each chunk it checks. The bench times the plan of one settled
//! frame of a world with four levels of detail, under one perspective camera
//! and under four cameras at one spot, as a voxel editor might show one
//! scene: a perspective camera, and orthographic cameras looking down, along
//! Z and along X, each as wide as the spawning distance across.
//! Every chunk exists and is air, so the plan checks every chunk for
//! retiring and spawns nothing.
//!
//!     cargo bench --bench streaming_policy
//!
//! It prints the median time of the plan of a frame for each set of cameras,
//! the chunks it checked, and the time per chunk. It gates nothing.

use std::time::{Duration, Instant};

use bevy::camera::{CameraProjection, ScalingMode};
use bevy::prelude::*;
use bevy_voxel_world::policy_bench::PolicyFrames;
use bevy_voxel_world::prelude::*;

const SPAWNING_DISTANCE: u32 = 24;
const VIEWPORT: UVec2 = UVec2::new(1280, 720);
const FRAMES: usize = 50;

#[derive(Resource, Clone, Default)]
struct LodWorld;

impl VoxelWorldConfig for LodWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn max_spawn_per_frame(&self) -> usize {
        100_000
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        generator_fn(|_| |_| WorldVoxel::Air)
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / 32.0).floor();
        match chunk_position.as_vec3().distance(camera_chunk) {
            distance if distance < 4.0 => 0,
            distance if distance < 10.0 => 1,
            distance if distance < 18.0 => 2,
            _ => 3,
        }
    }
}

fn perspective(eye: Vec3) -> (Transform, Mat4, UVec2) {
    let projection = PerspectiveProjection {
        aspect_ratio: VIEWPORT.x as f32 / VIEWPORT.y as f32,
        ..default()
    };
    (
        Transform::from_translation(eye).looking_to(Vec3::new(1.0, -0.3, 0.2), Vec3::Y),
        projection.get_clip_from_view(),
        VIEWPORT,
    )
}

/// An orthographic camera looking along `direction`, as wide as the
/// spawning distance across, with its near plane far behind it.
fn orthographic(eye: Vec3, direction: Vec3, up: Vec3) -> (Transform, Mat4, UVec2) {
    let mut projection = OrthographicProjection {
        near: -10_000.0,
        far: 10_000.0,
        scaling_mode: ScalingMode::FixedHorizontal {
            viewport_width: (2 * SPAWNING_DISTANCE * 32) as f32,
        },
        ..OrthographicProjection::default_3d()
    };
    projection.update(VIEWPORT.x as f32, VIEWPORT.y as f32);
    (
        Transform::from_translation(eye).looking_to(direction, up),
        projection.get_clip_from_view(),
        VIEWPORT,
    )
}

/// Settles the world for `cameras`, then times `FRAMES` plans. Returns the
/// median plan time and the chunks that exist.
fn time_plans(cameras: &[(Transform, Mat4, UVec2)]) -> (Duration, usize) {
    let mut frames = PolicyFrames::new(LodWorld, cameras);
    let chunks = frames.settle(1_000);
    let mut times: Vec<Duration> = (0..FRAMES)
        .map(|_| {
            let start = Instant::now();
            let planned = frames.plan();
            let time = start.elapsed();
            std::hint::black_box(planned);
            time
        })
        .collect();
    times.sort();
    (times[FRAMES / 2], chunks)
}

fn main() {
    let eye = Vec3::new(16.0, 16.0, 16.0);
    let rows = [
        ("one_perspective", vec![perspective(eye)]),
        (
            "editor_four_views",
            vec![
                perspective(eye),
                orthographic(eye, Vec3::NEG_Y, Vec3::NEG_Z),
                orthographic(eye, Vec3::NEG_Z, Vec3::Y),
                orthographic(eye, Vec3::NEG_X, Vec3::Y),
            ],
        ),
    ];
    for (name, cameras) in rows {
        let (median, chunks) = time_plans(&cameras);
        println!(
            "{name}: {:.3} ms a frame over {chunks} chunks, {:.3} µs a chunk",
            median.as_secs_f64() * 1e3,
            median.as_secs_f64() * 1e6 / chunks.max(1) as f64,
        );
    }
}
