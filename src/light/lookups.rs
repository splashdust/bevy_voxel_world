//! Light reads of the generated layer
//!
//! This module holds the reads light makes of the generator of the world
//! outside chunk tasks: [`level_0_lookup`] for one level-0 chunk position,
//! and [`ChunkLookups`](crate::level_0_reader::ChunkLookups) for a read
//! session over many. Both give `None` where the generator answers
//! [`ChunkAnswer::NotYet`].
//!
//! Light never reads voxels the generator doesn't have as `Unset`. An `Unset`
//! voxel is open, so reading a missing chunk as `Unset` would prove columns
//! clear over voxels that may be solid, and the sky record would keep that
//! wrong answer once the voxels arrive. So each caller leaves what a missing
//! read would decide unsettled: columns stay provisional and wait for a sky
//! probe, a probe stays queued, and `light_at` answers `None`.

use bevy::prelude::*;

use crate::chunk::ChunkKey;
use crate::generator::{ChunkAnswer, SharedGenerator, VoxelLookupFn};

/// Returns the voxel lookup of the level-0 chunk at `position` from
/// `generator`, or `None` while the generator doesn't have its voxels.
pub(crate) fn level_0_lookup<I: 'static>(
    generator: &SharedGenerator<I>,
    position: IVec3,
) -> Option<VoxelLookupFn<I>> {
    match generator.chunk(ChunkKey::new(position, 0)) {
        ChunkAnswer::Voxels(lookup) => Some(lookup),
        ChunkAnswer::NotYet => None,
    }
}
