//! The world of the `noise_terrain_lod` example
//!
//! This module holds `TerrainLodWorld`, the world of the `noise_terrain_lod`
//! example, and `TERRAIN_LOD_CAMERA`, where the camera of that example
//! starts. The `lod_scale` row of `chunk_lifecycle` streams this world. A
//! bench of another crate can include this file with `#[path]` to stream the
//! same world beside its own.
//!
//! `TERRAIN_LOD_CAMERA` is a `CameraStart` of the shared harness. So a bench
//! that includes this file also includes `harness.rs`, as a module named
//! `harness` at the root of the bench. The world sets light propagation,
//! which needs `bevy_voxel_world` built with `light_propagation`. So a bench
//! includes this file only with a feature of that name.

use std::collections::HashMap;
use std::sync::Arc;

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

use crate::harness::CameraStart;

/// The world of the `noise_terrain_lod` example: a noise terrain streamed
/// out to 500 chunks in six levels of detail, with fill hints for the rock
/// below it and the air above it, lit with the default light settings when
/// `LIT`. Its camera starts where the example's does and stays there.
#[derive(Resource, Clone)]
pub struct TerrainLodWorld<const LIT: bool> {
    noise: Arc<noise::HybridMulti<noise::Perlin>>,
}

impl<const LIT: bool> Default for TerrainLodWorld<LIT> {
    fn default() -> Self {
        let mut noise = noise::HybridMulti::<noise::Perlin>::new(1234);
        noise.octaves = 5;
        noise.frequency = 1.1;
        noise.lacunarity = 2.8;
        noise.persistence = 0.4;
        Self {
            noise: Arc::new(noise),
        }
    }
}

impl<const LIT: bool> TerrainLodWorld<LIT> {
    pub fn bar_generator(&self) -> impl VoxelWorldGenerator<u8> + use<LIT> {
        let chunk_noise = Arc::clone(&self.noise);
        generator_fn(move |key: ChunkKey| -> VoxelLookupFn {
            if let FillHint::Uniform(voxel) = terrain_lod_fill(key) {
                return Box::new(move |_| voxel);
            }
            let chunk_min = key.position * 32;
            let chunk_max = chunk_min + IVec3::splat(32 << key.lod_level);
            let skirt_enabled = key.lod_level == 1;
            let noise = Arc::clone(&chunk_noise);
            let mut cache = HashMap::<(i32, i32), f64>::new();
            Box::new(move |pos: IVec3| {
                if skirt_enabled
                    && (pos.cmplt(chunk_min).any() || pos.cmpge(chunk_max).any())
                {
                    return WorldVoxel::Unset;
                }
                if pos.y < 0 {
                    return WorldVoxel::Solid(3);
                }
                let sample = *cache
                    .entry((pos.x, pos.z))
                    .or_insert_with(|| surface_height(&noise, pos.x, pos.z));
                if (pos.y as f64) < sample {
                    WorldVoxel::Solid(0)
                } else {
                    WorldVoxel::Air
                }
            })
        })
        .with_fill_hint(terrain_lod_fill)
    }

    /// Returns the surface beneath a camera column, with rock up to y = 0.
    #[allow(dead_code)]
    pub fn surface_height(&self, x: i32, z: i32) -> f64 {
        surface_height(&self.noise, x, z).max(0.0)
    }
}

fn surface_height(noise: &noise::HybridMulti<noise::Perlin>, x: i32, z: i32) -> f64 {
    use noise::NoiseFn;
    noise.get([f64::from(x) / 1000.0, f64::from(z) / 1000.0]) * 50.0
}

/// The camera of the `noise_terrain_lod` example.
pub const TERRAIN_LOD_CAMERA: CameraStart = CameraStart {
    at: Vec3::new(-200.0, 260.0, -200.0),
    target: Vec3::new(0.0, 170.0, 0.0),
};

/// What fills the chunk at `key` of `TerrainLodWorld` when no terrain
/// crosses it, as in the `noise_terrain_lod` example.
fn terrain_lod_fill(key: ChunkKey) -> FillHint<u8> {
    if key.position.y + key.extent() <= -1 {
        FillHint::Uniform(WorldVoxel::Solid(3))
    } else if key.position.y > 5 {
        FillHint::Uniform(WorldVoxel::Air)
    } else {
        FillHint::Unknown
    }
}

impl<const LIT: bool> VoxelWorldConfig for TerrainLodWorld<LIT> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        500
    }

    fn min_despawn_distance(&self) -> u32 {
        1
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.bar_generator()
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / 32.0).floor();
        match chunk_position.as_vec3().distance(camera_chunk) {
            distance if distance < 30.0 => 0,
            distance if distance < 70.0 => 1,
            distance if distance < 150.0 => 2,
            distance if distance < 200.0 => 3,
            distance if distance < 300.0 => 4,
            _ => 5,
        }
    }

    fn attach_chunks_to_root(&self) -> bool {
        false
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        LIT.then(LightPropagation::default)
    }
}
