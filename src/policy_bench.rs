//! Streaming policy benchmarks
//!
//! This module lets the `streaming_policy` benchmark time the work of
//! planning one frame for a given set of cameras. It is internal to the
//! benchmark harness.

use std::sync::Arc;

use bevy::{platform::collections::HashMap, prelude::*};
use rand::{rngs::StdRng, SeedableRng};

use crate::{
    chunk::{ChunkKey, MAX_LOD_LEVEL},
    configuration::{LodLevel, VoxelWorldConfig},
    generator::SharedGenerator,
    material_table::MaterialTable,
    streaming_policy::{
        plan_for, CameraSnapshot, ChunkLookup, FloodMemory, Occupancy, RayPoints,
    },
};

/// The streaming policy of a world with `C`, over chunks it spawned itself,
/// each published as air the moment it spawns.
pub struct PolicyFrames<C: VoxelWorldConfig> {
    config: C,
    generator: SharedGenerator<C::MaterialIndex>,
    materials: MaterialTable<C::MaterialIndex>,
    cameras: Vec<CameraSnapshot>,
    chunks: Chunks,
    points: RayPoints,
    flood: FloodMemory,
    rng: StdRng,
}

impl<C: VoxelWorldConfig> PolicyFrames<C> {
    /// A world with `config` and no chunks, for `cameras`: each the transform
    /// of a camera, its projection matrix and its viewport in physical pixels.
    pub fn new(config: C, cameras: &[(Transform, Mat4, UVec2)]) -> Self {
        Self {
            generator: Arc::new(config.generator()),
            materials: MaterialTable::of_config(&config, 0),
            config,
            cameras: cameras
                .iter()
                .map(|(transform, clip_from_view, viewport)| {
                    CameraSnapshot::new(
                        transform.compute_affine(),
                        *clip_from_view,
                        *viewport,
                    )
                })
                .collect(),
            chunks: Chunks::default(),
            points: RayPoints::default(),
            flood: FloodMemory::default(),
            rng: StdRng::seed_from_u64(1),
        }
    }

    /// Plans and applies frames until one changes nothing, or for at most
    /// `frames`. Returns how many chunks exist then.
    pub fn settle(&mut self, frames: usize) -> usize {
        for _ in 0..frames {
            let (spawn, retire) = self.plan_keys(usize::MAX);
            if spawn.is_empty() && retire.is_empty() {
                break;
            }
            for key in retire {
                self.chunks.0.remove(&key);
            }
            for key in spawn {
                self.chunks.0.insert(key, Occupancy::Open);
            }
        }
        self.chunks.0.len()
    }

    /// Plans one frame without applying it, with no chunks wanted beyond what
    /// the spawning rays find. Returns how many chunks it would spawn and
    /// retire.
    pub fn plan(&mut self) -> (usize, usize) {
        let (spawn, retire) = self.plan_keys(0);
        (spawn.len(), retire.len())
    }

    fn plan_keys(&mut self, wanted: usize) -> (Vec<ChunkKey>, Vec<ChunkKey>) {
        let plan = plan_for(
            &self.config,
            self.generator.as_ref(),
            &self.materials,
            &self.cameras,
            self.chunks.0.keys().copied().collect::<Vec<_>>(),
            &self.chunks,
            wanted,
            &mut self.points,
            &mut self.flood,
            &mut self.rng,
        );
        (plan.spawn, plan.retire)
    }
}

#[derive(Default)]
struct Chunks(HashMap<ChunkKey, Occupancy>);

impl ChunkLookup for Chunks {
    fn covering(&self, chunk_position: IVec3) -> Option<(ChunkKey, Occupancy)> {
        (0..=MAX_LOD_LEVEL).find_map(|lod_level| {
            let key = ChunkKey::containing_chunk(chunk_position, lod_level);
            self.0.get(&key).map(|occupancy| (key, *occupancy))
        })
    }

    fn occupancy(&self, key: ChunkKey) -> Occupancy {
        self.0.get(&key).copied().unwrap_or(Occupancy::Missing)
    }

    fn is_retiring(&self, _key: ChunkKey) -> bool {
        false
    }

    fn coarsest_level(&self) -> LodLevel {
        self.0.keys().map(|key| key.lod_level).max().unwrap_or(0)
    }

    fn edits_reach(&self, _key: ChunkKey) -> bool {
        false
    }
}
