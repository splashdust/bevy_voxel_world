//! Counting how often a world's shown light changes after chunks first show
//! it, and why, for the `chunk_lifecycle` bench. A world counts only once
//! [`light_bench::count_changes`](super::bench::count_changes) turns it on,
//! since comparing light voxel by voxel costs more than landing it.
//!
//! A chunk's light is visible where an open voxel touches a solid voxel by a
//! face, since a mesh's faces show the light in front of them. A change is
//! put down to one cause:
//!
//! - a neighbour arriving: a relight that a chunk task's light landing
//!   started, or that rippled on from one;
//! - a column found out: a relight started because a chunk's direct sky
//!   changed, when sky probes proved or disproved a column it had guessed;
//! - a shell filling in: light landing in a chunk's border voxels in front of
//!   a loaded neighbour's solid voxels, which that neighbour's faces show;
//! - anything else, such as sky fill or a voxel edit.
//!
//! Changes are counted in batches: at most one of each kind per chunk per
//! frame, after the frame its own light first landed.

use bevy::platform::collections::HashMap;
use bevy::prelude::*;

use super::faces::Face;
use super::inputs::{LightInputs, Occupancy};
use super::solver::{ChunkLevels, ChunkLight};
use super::view::ViewMaps;
use crate::chunk::CHUNK_SIZE_U;
use crate::grid::GridKey;

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// Why a chunk's light was solved again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Cause {
    /// A neighbour's chunk task landed light that could reach it.
    Arrival,
    /// Its direct sky changed as sky probes found out its columns.
    Column,
    #[default]
    Other,
}

/// What changed a chunk's shown light, as counted in [`ChangeCensus`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    Own(Cause),
    Shell,
}

/// Counts of changes to shown light, by cause.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChangeCounts {
    /// Level-0 chunks whose chunk task's light landed for the first time.
    pub arrivals: u64,
    /// Of those, the chunks with a voxel whose light is visible.
    pub shown: u64,
    /// Relights that landed light other than the chunk's.
    pub changed_relights: u64,
    /// Frames after a chunk's arrival in which its light changed, summed
    /// over chunks.
    pub changed_batches: u64,
    /// Frames after a chunk's arrival in which a relight changed its
    /// visible light, summed over chunks, by cause.
    pub visible_from_arrival: u64,
    pub visible_from_column: u64,
    pub visible_from_other: u64,
    /// Frames after a chunk's arrival in which its visible light or the light
    /// in front of its solid voxels on its faces changed, summed over chunks.
    pub visible_with_shells: u64,
    /// Of those, the frames in which only the light in front of its faces
    /// changed.
    pub visible_from_shell: u64,
}

/// The kinds of change counted at most once per chunk per frame.
#[derive(Clone, Copy)]
enum Batch {
    Changed,
    OwnVisible,
    Visible,
}

/// Each chunk's frames of note, and the counts so far.
#[derive(Default)]
pub(crate) struct ChangeCensus {
    frame: u64,
    arrived: HashMap<GridKey, u64>,
    changed: HashMap<GridKey, u64>,
    own_visible: HashMap<GridKey, u64>,
    visible: HashMap<GridKey, u64>,
    pub counts: ChangeCounts,
}

impl ChangeCensus {
    /// Starts a frame of landing.
    pub fn next_frame(&mut self) {
        self.frame += 1;
    }

    /// Notes that the chunk at `key` retired.
    pub fn forget(&mut self, key: GridKey) {
        self.arrived.remove(&key);
        self.changed.remove(&key);
        self.own_visible.remove(&key);
        self.visible.remove(&key);
    }

    /// Counts a level-0 chunk's light landing at `key`: `old` is the
    /// light it replaced, `None` on the chunk's arrival, and `cause` why it
    /// was solved again. `view` holds the chunks around it.
    pub fn landed(
        &mut self,
        key: GridKey,
        old: Option<&ChunkLight>,
        new: &ChunkLight,
        cause: Cause,
        view: &ViewMaps,
    ) {
        match old {
            None => {
                self.arrived.insert(key, self.frame);
                self.counts.arrivals += 1;
                if visible_voxels(&new.inputs).iter().any(|c| *c != 0) {
                    self.counts.shown += 1;
                }
            }
            Some(old) => {
                if old.same_light(new) {
                    return;
                }
                self.counts.changed_relights += 1;
                if self.is_new_batch(key, Batch::Changed) {
                    self.counts.changed_batches += 1;
                }
                if own_change_shows(old, new) {
                    self.count_visible(key, Change::Own(cause));
                }
            }
        }
        for face in Face::ALL {
            let beside = key + face.offset();
            let Some(neighbour) =
                view.chunks.get(&beside).filter(|chunk| !chunk.is_entry())
            else {
                continue;
            };
            let solid = neighbour.light.inputs.solid();
            if shell_change_shows(old, new, face, solid) {
                self.count_visible(beside, Change::Shell);
            }
        }
    }

    /// Whether this frame comes after the arrival of the chunk at `key`
    /// and is the first with a change of `batch`'s kind.
    fn is_new_batch(&mut self, key: GridKey, batch: Batch) -> bool {
        let Some(arrived) = self.arrived.get(&key) else {
            return false;
        };
        if *arrived == self.frame {
            return false;
        }
        let last = match batch {
            Batch::Changed => &mut self.changed,
            Batch::OwnVisible => &mut self.own_visible,
            Batch::Visible => &mut self.visible,
        };
        last.insert(key, self.frame) != Some(self.frame)
    }

    fn count_visible(&mut self, key: GridKey, change: Change) {
        if let Change::Own(cause) = change {
            if self.is_new_batch(key, Batch::OwnVisible) {
                let counts = &mut self.counts;
                *match cause {
                    Cause::Arrival => &mut counts.visible_from_arrival,
                    Cause::Column => &mut counts.visible_from_column,
                    Cause::Other => &mut counts.visible_from_other,
                } += 1;
            }
        }
        if self.is_new_batch(key, Batch::Visible) {
            self.counts.visible_with_shells += 1;
            if change == Change::Shell {
                self.counts.visible_from_shell += 1;
            }
        }
    }
}

/// Returns the voxels in front of the faces of the chunk with `inputs`, one
/// `u32` column along z at `x + y × 32`. Those are the voxels holding no
/// material that touch a solid voxel by a face, and the translucent voxels
/// that touch an opaque one, whose light the face of the opaque voxel shows.
fn visible_voxels(inputs: &LightInputs) -> Vec<u32> {
    let mut visible = in_front_of(inputs.solid());
    if inputs.filters.is_some() {
        for (column, opaque) in visible.iter_mut().zip(in_front_of(inputs.opaque())) {
            *column |= opaque;
        }
    }
    visible
}

/// Returns the voxels outside `set` touching a voxel of it by a face, one
/// `u32` column along z at `x + y × 32`.
fn in_front_of(set: &Occupancy) -> Vec<u32> {
    let Occupancy::Mixed(set) = set else {
        return vec![0; CHUNK * CHUNK];
    };
    let mut visible = vec![0; CHUNK * CHUNK];
    for y in 0..CHUNK {
        for x in 0..CHUNK {
            let column = set[x + y * CHUNK];
            let mut touching = column << 1 | column >> 1;
            if x > 0 {
                touching |= set[x - 1 + y * CHUNK];
            }
            if x + 1 < CHUNK {
                touching |= set[x + 1 + y * CHUNK];
            }
            if y > 0 {
                touching |= set[x + (y - 1) * CHUNK];
            }
            if y + 1 < CHUNK {
                touching |= set[x + (y + 1) * CHUNK];
            }
            visible[x + y * CHUNK] = touching & !column;
        }
    }
    visible
}

/// Whether light changed between `old` and `new` at a voxel that the faces of
/// the chunk itself show.
///
/// A change counts if the sky light level, the voxel light level or the light
/// colour of the voxel light differs there.
fn own_change_shows(old: &ChunkLight, new: &ChunkLight) -> bool {
    let levels = old.sky != new.sky || old.voxel != new.voxel;
    let colors = old.color != new.color;
    if !levels && !colors {
        return false;
    }
    let visible = visible_voxels(&new.inputs);
    visible.iter().enumerate().any(|(column, bits)| {
        let (x, y) = (column % CHUNK, column / CHUNK);
        let mut bits = *bits;
        while bits != 0 {
            let z = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if old.sky.at(x, y, z) != new.sky.at(x, y, z)
                || old.voxel.at(x, y, z) != new.voxel.at(x, y, z)
                || (colors && color_changed(old, new, x, y, z))
            {
                return true;
            }
        }
        false
    })
}

/// Whether the light colour of the voxel light at voxel `x`, `y`, `z` of the
/// chunk differs between `old` and `new`.
///
/// It counts only where `new` has voxel light, since a voxel without voxel
/// light shows no light colour.
fn color_changed(
    old: &ChunkLight,
    new: &ChunkLight,
    x: usize,
    y: usize,
    z: usize,
) -> bool {
    new.voxel.at(x, y, z) != 0
        && old.color.packed_at(x, y, z) != new.color.packed_at(x, y, z)
}

/// Whether light changed between `old` and `new` at a voxel on `face` that
/// isn't opaque and lies in front of a solid voxel of the neighbour across
/// that face.
///
/// `solid` holds the solid voxels of that neighbour. A change counts if the sky
/// light level, the voxel light level or the light colour of the voxel light
/// differs there. With `old` as `None`, the levels before count as 0, and
/// light colours aren't compared.
fn shell_change_shows(
    old: Option<&ChunkLight>,
    new: &ChunkLight,
    face: Face,
    solid: &Occupancy,
) -> bool {
    let level = |light: &ChunkLight, kind: fn(&ChunkLight) -> &ChunkLevels, x, y, z| {
        kind(light).at(x, y, z)
    };
    let kinds: [fn(&ChunkLight) -> &ChunkLevels; 2] =
        [|light| &light.sky, |light| &light.voxel];
    (0..CHUNK).any(|v| {
        (0..CHUNK).any(|u| {
            let (x, y, z) = face.voxel(u, v);
            let (ax, ay, az) = face.opposite().voxel(u, v);
            if new.inputs.opaque().holds(x, y, z) || !solid.holds(ax, ay, az) {
                return false;
            }
            kinds.iter().any(|kind| {
                let before = old.map_or(0, |old| level(old, *kind, x, y, z));
                before != level(new, *kind, x, y, z)
            }) || old.is_some_and(|old| color_changed(old, new, x, y, z))
        })
    })
}
