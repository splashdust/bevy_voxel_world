//! A scripted test generator
//!
//! This module holds [`ScriptedGenerator`], a test double for a game whose
//! generator loads its data. A test decides which chunk keys the generator
//! has data for, and reads back what the world told it: the wanted list and
//! the streaming reach. It can change its voxels and fill hints, and report
//! the change as an invalidation. It uses only the public generator trait, so
//! it sees the world as the generator of a game does.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use bevy::prelude::*;

use super::floor_voxel;
use crate::prelude::*;

/// A generator that answers [`ChunkAnswer::NotYet`] for the chunk keys a test
/// hasn't released, records what the world told it, and reports the voxel
/// ranges a test invalidates.
///
/// Clones share one script, so a config can hold one clone and hand another
/// out from `generator()`, while the test drives the first.
#[derive(Clone)]
pub(super) struct ScriptedGenerator {
    script: Arc<Mutex<Script>>,
}

struct Script {
    voxels: fn(IVec3) -> WorldVoxel,
    hint: fn(ChunkKey) -> FillHint,
    /// Whether every key is released, except those in `held`.
    all_released: bool,
    released: HashSet<ChunkKey>,
    /// Keys held back even when `all_released` is set.
    held: HashSet<ChunkKey>,
    /// Bit `L` is set while every key at LOD level `L` is held back, but
    /// those in `released`.
    held_levels: u16,
    /// The list of the last `want` call.
    wanted: Vec<ChunkKey>,
    /// How many times `want` was called.
    want_calls: usize,
    /// The streaming reach of the last `reach` call.
    last_reach: Option<StreamingReach>,
    /// How many times `reach` was called.
    reaches: usize,
    /// The ranges `take_invalidations` reports next.
    invalidations: Vec<VoxelRange>,
    /// How many times `take_invalidations` was called.
    invalidation_calls: usize,
}

impl Script {
    fn has(&self, key: ChunkKey) -> bool {
        let level_held = self.held_levels & (1 << key.lod_level) != 0;
        !self.held.contains(&key)
            && (self.released.contains(&key) || (self.all_released && !level_held))
    }
}

impl Default for ScriptedGenerator {
    /// Creates a generator that gives the voxels of [`floor_voxel`] for every
    /// key, as a generator does that has all of its data.
    fn default() -> Self {
        let generator = Self::new(floor_voxel);
        generator.release_all();
        generator
    }
}

impl ScriptedGenerator {
    /// Creates a generator that gives `voxels` for the keys a test releases,
    /// and answers `NotYet` for every key until then.
    pub fn new(voxels: fn(IVec3) -> WorldVoxel) -> Self {
        Self {
            script: Arc::new(Mutex::new(Script {
                voxels,
                hint: |_| FillHint::Unknown,
                all_released: false,
                released: HashSet::new(),
                held: HashSet::new(),
                held_levels: 0,
                wanted: Vec::new(),
                want_calls: 0,
                last_reach: None,
                reaches: 0,
                invalidations: Vec::new(),
                invalidation_calls: 0,
            })),
        }
    }

    fn script(&self) -> std::sync::MutexGuard<'_, Script> {
        self.script.lock().unwrap()
    }

    /// Gives the voxels of `key` from now on.
    pub fn release(&self, key: ChunkKey) {
        let mut script = self.script();
        script.held.remove(&key);
        script.released.insert(key);
    }

    /// Gives the voxels of every key from now on, except those held with
    /// [`hold`](Self::hold) or [`hold_level`](Self::hold_level) after this
    /// call.
    pub fn release_all(&self) {
        let mut script = self.script();
        script.held.clear();
        script.held_levels = 0;
        script.all_released = true;
    }

    /// Answers `NotYet` for `key` from now on, as a generator does once it
    /// has dropped the data of the key.
    pub fn hold(&self, key: ChunkKey) {
        let mut script = self.script();
        script.released.remove(&key);
        script.held.insert(key);
    }

    /// Answers `NotYet` for every key at LOD level `lod_level` from now on,
    /// except those released with [`release`](Self::release) after this
    /// call, as a generator does that has no data at that level.
    #[cfg_attr(not(feature = "light_propagation"), allow(dead_code))]
    pub fn hold_level(&self, lod_level: LodLevel) {
        let mut script = self.script();
        script.released.retain(|key| key.lod_level != lod_level);
        script.held_levels |= 1 << lod_level;
    }

    /// Returns whether the generator gives the voxels of `key` now.
    #[cfg_attr(not(feature = "light_propagation"), allow(dead_code))]
    pub fn gives(&self, key: ChunkKey) -> bool {
        self.script().has(key)
    }

    /// Gives `voxels` from now on, for the lookups made after this call.
    pub fn set_voxels(&self, voxels: fn(IVec3) -> WorldVoxel) {
        self.script().voxels = voxels;
    }

    /// Gives `hint` as the fill hint of every key from now on. Until this is
    /// called, every hint is [`FillHint::Unknown`].
    pub fn set_hint(&self, hint: fn(ChunkKey) -> FillHint) {
        self.script().hint = hint;
    }

    /// Reports `range` from the next `take_invalidations` call.
    pub fn invalidate(&self, range: VoxelRange) {
        self.script().invalidations.push(range);
    }

    /// Returns how many times the world called `take_invalidations`.
    pub fn invalidation_calls(&self) -> usize {
        self.script().invalidation_calls
    }

    /// Returns the list of the last `want` call.
    pub fn wanted(&self) -> Vec<ChunkKey> {
        self.script().wanted.clone()
    }

    /// Returns how many times the world called `want`.
    pub fn want_calls(&self) -> usize {
        self.script().want_calls
    }

    /// Returns the last streaming reach the world handed over, if any.
    pub fn last_reach(&self) -> Option<StreamingReach> {
        self.script().last_reach.clone()
    }

    /// Returns how many times the world has handed over a streaming reach.
    pub fn reaches(&self) -> usize {
        self.script().reaches
    }
}

impl VoxelWorldGenerator<u8> for ScriptedGenerator {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let script = self.script();
        if script.has(key) {
            ChunkAnswer::Voxels(Box::new(script.voxels))
        } else {
            ChunkAnswer::NotYet
        }
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint {
        (self.script().hint)(key)
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        let mut script = self.script();
        script.invalidation_calls += 1;
        std::mem::take(&mut script.invalidations)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        let mut script = self.script();
        script.wanted = wanted.to_vec();
        script.want_calls += 1;
    }

    fn reach(&self, reach: &StreamingReach) {
        let mut script = self.script();
        script.last_reach = Some(reach.clone());
        script.reaches += 1;
    }
}
