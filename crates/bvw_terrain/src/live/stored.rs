//! Reusing stored columns
//!
//! This module checks which stored regions still match the live settings,
//! material table and painted maps. A region can supply tiles when both its
//! local input hash and the hash of shared inputs match. A paint stroke
//! therefore invalidates only the regions it reaches. The hint bounds depend
//! on all region hashes.
//!
//! When hashes from another release cannot be compared, the stored columns
//! and hint bounds are usable together only with their original inputs.
//! Restoring those inputs makes them usable again.

use std::collections::BTreeSet;
use std::sync::Arc;

use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::precompute::{self, Input, PrecomputedTerrain};
use bvw_world_file::materials::MaterialTable;
use bvw_world_file::part_index::ColumnsKey;

use super::painting::Painted;
use crate::REGION_CACHE_SIZE;
use crate::stored::{PrecomputedSupply, StoredSource};

/// A `PrecomputedTerrain` live columns' handle holds as its stored columns,
/// with the stored adapter over it.
pub(crate) struct Stored {
    /// The result.
    pub result: Arc<PrecomputedTerrain>,
    /// The stored adapter over its regions and hint bounds, or none where
    /// it holds no columns, or not every noise field its settings keep.
    pub source: Option<Arc<StoredSource>>,
    /// Whether this release made every part it holds.
    pub this_release: bool,
}

impl Stored {
    /// Returns the stored columns of `result`.
    pub fn new(result: Arc<PrecomputedTerrain>) -> Self {
        let source = match result.has_columns() {
            true => {
                let bounds = result.decode_hint_bounds();
                let bounds = bounds.as_ref().and_then(|bounds| bounds.as_ref().ok());
                StoredSource::new(
                    result.settings(),
                    Box::new(PrecomputedSupply::new(&result, REGION_CACHE_SIZE)),
                    bounds,
                )
                .ok()
                .map(Arc::new)
            }
            false => None,
        };
        let this_release = result.made_by_this_release();
        Self {
            result,
            source,
            this_release,
        }
    }
}

#[cfg(test)]
impl Drop for Stored {
    fn drop(&mut self) {
        DROPPED_HERE.with(|count| count.set(count.get() + 1));
    }
}

#[cfg(test)]
thread_local! {
    /// How many stored columns have been dropped on this thread, for the
    /// tests.
    static DROPPED_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns how many stored columns have been dropped on the calling thread,
/// for the tests.
#[cfg(test)]
pub(crate) fn dropped_here() -> usize {
    DROPPED_HERE.with(std::cell::Cell::get)
}

/// Which regions of columns of stored columns are current for one set of
/// settings, and whether their hint bounds are.
pub(crate) struct Overlay {
    pub stored: Arc<Stored>,
    regions: Regions,
    /// Whether the stored hint bounds are current.
    pub hint_bounds: bool,
    stored_water_only: bool,
}

/// Which regions of columns are current.
enum Regions {
    None,
    Every,
    /// Every one but these, each by its level, z and x.
    AllBut(BTreeSet<(u8, i32, i32)>),
}

impl Overlay {
    /// Returns where `stored` is current for `settings`, whose material
    /// table is `materials`, with the painted maps' cells `painted`.
    pub fn of(
        stored: Arc<Stored>,
        settings: &TerrainSettings,
        materials: &MaterialTable,
        painted: &Painted,
    ) -> Self {
        let result = &stored.result;
        let maps = painted.cells();
        let stored_water_only = result.stored_water_matches(settings, materials, &maps);
        let (regions, hint_bounds) = if stored.source.is_none() {
            (Regions::None, false)
        } else if stored_water_only {
            (Regions::Every, true)
        } else if !stored.this_release {
            let same = result.stored_inputs_match(settings, materials, &maps);
            match same {
                true => (Regions::Every, true),
                false => (Regions::None, false),
            }
        } else {
            let input = Input {
                settings: settings.clone(),
                materials: materials.clone(),
                painted_maps: Vec::new(),
                region_edge: result.region_edge(),
            };
            let reach = precompute::reach_with_painted_maps(&input, &maps, result);
            let regions = match reach.regions {
                None => Regions::None,
                Some(stale) if stale.is_empty() => Regions::Every,
                Some(stale) => Regions::AllBut(stale.into_iter().map(order).collect()),
            };
            (regions, !reach.hint_bounds)
        };
        Self {
            stored,
            regions,
            hint_bounds,
            stored_water_only,
        }
    }

    /// Returns whether the region of columns `key` is current.
    pub fn current(&self, key: ColumnsKey) -> bool {
        match &self.regions {
            Regions::None => false,
            Regions::Every => true,
            Regions::AllBut(stale) => !stale.contains(&order(key)),
        }
    }

    pub fn all_current(&self) -> bool {
        matches!(self.regions, Regions::Every)
    }

    /// Returns whether any region of columns is current.
    pub fn any_current(&self) -> bool {
        !matches!(self.regions, Regions::None)
    }

    /// Whether current stored columns can differ from live columns: an
    /// older release made them, or the kept rivers and lakes pass is missing.
    pub fn differs_from_live(&self) -> bool {
        (!self.stored.this_release || self.stored_water_only) && self.any_current()
    }
}

/// Returns `key` as its level, z and x, which order regions of columns.
fn order(key: ColumnsKey) -> (u8, i32, i32) {
    (key.level, key.position.y, key.position.x)
}
