//! Reference cost of generating a chunk
//!
//! This module times the lookup from the `noise_terrain_lod` example.
//! Live columns express costs relative to the same lookup on the same
//! machine and build. All terrains in the process share the measurement.
//!
//! The reference uses five octaves of `HybridMulti<Perlin>` with seed 1234,
//! frequency 1.1, lacunarity 2.8 and persistence 0.4. The lookup caches
//! heights by column within each chunk. It samples at (x / 1000, z / 1000)
//! and multiplies the result by 50. Ground below y = 0 is always solid.
//!
//! The reference samples eight chunk columns. Each lookup covers the
//! 34 × 34 × 34 padded positions of the level-0 chunk containing the surface
//! at the centre of its column. The innermost loop follows x and the
//! outermost loop follows z. The reference time per chunk is the shortest
//! of five rounds divided by eight.

use std::time::Duration;

use crate::once::Once;

/// The eight reference positions in level-0 chunk coordinates.
pub(crate) const CHUNK_COLUMNS: [[i32; 2]; 8] = [
    [0, 0],
    [37, -12],
    [-55, 80],
    [120, 33],
    [-200, -150],
    [300, 410],
    [-90, 260],
    [500, -333],
];

/// The number of rounds used to measure a chunk.
pub(crate) const ROUNDS: usize = 5;

/// The reference time shared by all terrains in the process.
static REFERENCE: Once<Duration> = Once::new();

/// Counts measurements across all handles in this process.
#[cfg(test)]
pub(crate) static TIMINGS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns the reference time, measuring it on the first request.
pub(crate) async fn duration() -> Duration {
    REFERENCE.get(time).await
}

/// Times the lookup used by `noise_terrain_lod`.
///
/// The measurement uses the same noise functions and Bevy map as the
/// example. Neither affects the voxels generated for the terrain.
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the reference lookup affects timing only"
)]
fn time() -> Duration {
    use std::hint::black_box;
    use std::sync::Arc;

    use bevy::math::IVec3;
    use bevy::platform::collections::HashMap;
    use bevy::platform::time::Instant;
    use bevy_voxel_world::prelude::{ChunkKey, FillHint, VoxelLookupFn, WorldVoxel};
    use noise::{HybridMulti, NoiseFn, Perlin};

    #[cfg(test)]
    TIMINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    const CHUNK_SIZE: i32 = 32;
    const LOWEST_TERRAIN_CHUNK: i32 = -1;
    const HIGHEST_TERRAIN_CHUNK: i32 = 5;

    let mut noise = HybridMulti::<Perlin>::new(1234);
    noise.octaves = 5;
    noise.frequency = 1.1;
    noise.lacunarity = 2.8;
    noise.persistence = 0.4;
    let noise = Arc::new(noise);

    // The example's fill hint, which its lookup reads first.
    let terrain_fill = |key: ChunkKey| -> FillHint<u8> {
        if key.position.y + key.extent() <= LOWEST_TERRAIN_CHUNK {
            FillHint::Uniform(WorldVoxel::Solid(3))
        } else if key.position.y > HIGHEST_TERRAIN_CHUNK {
            FillHint::Uniform(WorldVoxel::Air)
        } else {
            FillHint::Unknown
        }
    };
    // The example's lookup for the chunk `key`.
    let lookup = |key: ChunkKey| -> VoxelLookupFn<u8> {
        if let FillHint::Uniform(voxel) = terrain_fill(key) {
            return Box::new(move |_| voxel);
        }
        let ChunkKey {
            position: chunk_pos,
            lod_level,
        } = key;
        let chunk_min = chunk_pos * CHUNK_SIZE;
        let chunk_max = chunk_min + IVec3::splat(CHUNK_SIZE << lod_level);
        let skirt_enabled = lod_level == 1;
        let noise = Arc::clone(&noise);
        let mut cache = HashMap::<(i32, i32), f64>::new();
        Box::new(move |pos: IVec3| {
            if skirt_enabled {
                let outside = pos.x < chunk_min.x
                    || pos.x >= chunk_max.x
                    || pos.y < chunk_min.y
                    || pos.y >= chunk_max.y
                    || pos.z < chunk_min.z
                    || pos.z >= chunk_max.z;
                if outside {
                    return WorldVoxel::Unset;
                }
            }
            if pos.y < 0 {
                return WorldVoxel::Solid(3);
            }
            let [x, y, z] = pos.as_dvec3().to_array();
            let is_ground = y < match cache.get(&(pos.x, pos.z)) {
                Some(sample) => *sample,
                None => {
                    let sample = noise.get([x / 1000.0, z / 1000.0]) * 50.0;
                    cache.insert((pos.x, pos.z), sample);
                    sample
                }
            };
            if is_ground {
                WorldVoxel::Solid(0)
            } else {
                WorldVoxel::Air
            }
        })
    };

    // Sample the surface at the centre of each chunk column. The ground
    // stays solid below y = 0 even when the noise gives a lower height.
    let chunks = CHUNK_COLUMNS.map(|[x, z]| {
        let middle = [x, z].map(|along| f64::from(along * CHUNK_SIZE + CHUNK_SIZE / 2));
        let height = noise.get([middle[0] / 1000.0, middle[1] / 1000.0]) * 50.0;
        let y = (height.max(0.0).floor() as i32).div_euclid(CHUNK_SIZE);
        ChunkKey::new(IVec3::new(x, y, z), 0)
    });

    let mut best = Duration::MAX;
    for _ in 0..ROUNDS {
        let start = Instant::now();
        for key in chunks {
            let mut voxel = lookup(key);
            let first = key.position * CHUNK_SIZE - IVec3::ONE;
            for z in 0..CHUNK_SIZE + 2 {
                for y in 0..CHUNK_SIZE + 2 {
                    for x in 0..CHUNK_SIZE + 2 {
                        black_box(voxel(first + IVec3::new(x, y, z)));
                    }
                }
            }
        }
        best = best.min(start.elapsed());
    }
    best / CHUNK_COLUMNS.len() as u32
}
