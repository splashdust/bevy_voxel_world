//! Chunk activity for benchmarks
//!
//! This module counts pending and generating chunks so streaming benchmarks
//! can detect when work settles. It is internal to the benchmark harness.

use bevy::platform::collections::HashSet;
use bevy::prelude::*;

use super::{ChunkIndex, ChunkStateOf};
use crate::configuration::VoxelWorldConfig;

/// How many chunks of the voxel world `C` are in flight, as
/// `(pending, generating)`, over every grid of the world: its streamed
/// chunks and, with `sub_grids`, its sub-grids' chunks.
///
/// `pending` counts the Pending chunks, each once, whether waiting for data
/// or for a chunk task to start, with or without priority. `generating`
/// counts the Generating chunks, whose chunk task runs, remeshes included.
/// Ready and Retiring chunks aren't in flight.
///
/// It reads the world's chunks without changing them.
///
/// # Panics
///
/// If `world` has no voxel world `C`.
pub fn in_flight<C: VoxelWorldConfig>(world: &World) -> (usize, usize) {
    let index = world.resource::<ChunkIndex<C>>();
    // The priority queue can hold a chunk twice, and chunks that have since
    // moved on, so only the live chunks still Pending with priority count,
    // each once. A chunk spawned this frame has no state component until
    // commands apply, and is Pending with the priority it spawned with.
    let with_priority: HashSet<Entity> = index
        .priority
        .iter()
        .copied()
        .filter(|entity| {
            index.keys.contains_key(entity)
                && world
                    .get::<ChunkStateOf<C>>(*entity)
                    .is_none_or(|state| state.has_priority())
        })
        .collect();
    (
        index.pending.len() + with_priority.len(),
        index.generating.len(),
    )
}
