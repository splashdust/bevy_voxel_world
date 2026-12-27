//! Shared column tiles
//!
//! This module lets chunk lookups reuse column tiles across heights so that
//! chunks above one another share the work of preparing their columns.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use bvw_terrain_core::column::ColumnTile;
use bvw_terrain_core::materials::MaterialTile;

/// The maximum number of column tiles to keep.
///
/// Each tile stores inputs and material ranges for 1,156 columns.
/// The cache evicts the least recently used tile when it fills up.
pub const TILE_CACHE_SIZE: usize = 1_024;

/// Which tile: the LOD level and the first column of its chunk column.
pub(crate) type TileKey = (u8, [i32; 2]);

/// A tile worked out: its kept inputs, and its columns' soil layers'
/// depths and rules' range ends and chances.
pub(crate) struct Worked {
    pub tile: ColumnTile,
    pub materials: MaterialTile,
}

/// A place for one value, which whoever first needs it fills, and every
/// other reader waits for and reads.
pub(crate) type Slot<V> = Arc<OnceLock<V>>;

/// The tiles a terrain keeps, under one set of settings.
pub(crate) type TileCache = LruSlots<TileKey, Option<Arc<Worked>>>;

/// Slots kept by key, at most `bound` of them, with the order they were
/// last used in: past the bound, the one used least recently is dropped.
pub(crate) struct LruSlots<K, V> {
    /// How many slots it keeps, at most.
    bound: usize,
    /// Each kept slot, and when it was used last.
    slots: BTreeMap<K, (Slot<V>, u64)>,
    /// The kept slots' keys, by when they were used last.
    by_use: BTreeMap<u64, K>,
    /// The count of uses so far, which orders them.
    clock: u64,
}

impl<K: Ord + Copy, V> LruSlots<K, V> {
    /// Returns no slots, keeping at most `bound` of them, and at least one.
    pub fn new(bound: usize) -> Self {
        Self {
            bound: bound.max(1),
            slots: BTreeMap::new(),
            by_use: BTreeMap::new(),
            clock: 0,
        }
    }

    /// Returns the slot of `key`, kept or new, and marks it used last. A
    /// new slot past the bound drops the slot used least recently; a reader
    /// that holds its slot keeps reading it.
    pub fn slot(&mut self, key: K) -> Slot<V> {
        self.clock += 1;
        let now = self.clock;
        if let Some((slot, used)) = self.slots.get_mut(&key) {
            self.by_use.remove(used);
            *used = now;
            self.by_use.insert(now, key);
            return Arc::clone(slot);
        }
        let slot = Slot::<V>::default();
        self.slots.insert(key, (Arc::clone(&slot), now));
        self.by_use.insert(now, key);
        if self.slots.len() > self.bound
            && let Some((_, oldest)) = self.by_use.pop_first()
        {
            self.slots.remove(&oldest);
        }
        slot
    }
}

impl<K: Ord + Copy, V> LruSlots<K, V> {
    /// Returns the slots whose values are filled and whose keys `keep`
    /// takes, shared with these, in the order they were last used, under
    /// the same bound.
    #[cfg(feature = "precompute")]
    pub fn carried(&self, keep: impl Fn(&K) -> bool) -> Self {
        let mut carried = Self::new(self.bound);
        for key in self.by_use.values() {
            let (slot, _) = &self.slots[key];
            if slot.get().is_some() && keep(key) {
                carried.clock += 1;
                carried
                    .slots
                    .insert(*key, (Arc::clone(slot), carried.clock));
                carried.by_use.insert(carried.clock, *key);
            }
        }
        carried
    }
}

impl Default for TileCache {
    fn default() -> Self {
        Self::new(TILE_CACHE_SIZE)
    }
}
