//! Terrain material indices
//!
//! This module binds the material IDs in terrain settings to game material
//! indices and reports any missing bindings.

#![cfg_attr(
    not(feature = "precompute"),
    allow(
        dead_code,
        reason = "only terrains built in code bind materials themselves"
    )
)]

use std::sync::Arc;

use bvw_terrain_core::TerrainSettings;
use bvw_world_file::materials::{MaterialEntry, MaterialTable};

use crate::refusal::TerrainRefusal;

/// A material binding: the game's material index of a material table's
/// entry, or `None` where the game leaves it unbound. It has the shape
/// `WorldFileGenerator::new` takes.
pub(crate) type Binding<I> = Arc<dyn Fn(&MaterialEntry) -> Option<I> + Send + Sync>;

/// The game's material index of every material ID a terrain's settings
/// name, worked out once, when the settings land, so that no voxel calls
/// the binding.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MaterialIndexes<I> {
    /// The material IDs the settings name, sorted, each once.
    ids: Vec<u32>,
    /// The game's index of each of `ids`.
    indexes: Vec<I>,
}

impl<I: Copy> MaterialIndexes<I> {
    /// Binds every material ID `settings` name, through the entries of
    /// `table`, with `bind`, which it calls once for each.
    ///
    /// It refuses each material `bind` leaves unbound. The checker has
    /// already refused an ID the table lacks, so every ID has an entry.
    pub fn bind(
        settings: &TerrainSettings,
        table: &MaterialTable,
        bind: &Binding<I>,
    ) -> Result<Self, Vec<TerrainRefusal>> {
        let ids = named_materials(settings);
        let mut indexes = Vec::with_capacity(ids.len());
        let mut unbound = Vec::new();
        for &id in &ids {
            let entry = table
                .entry(id)
                .expect("the checker refuses a material ID the table lacks");
            match bind(entry) {
                Some(index) => indexes.push(index),
                None => unbound.push(TerrainRefusal::UnboundMaterial {
                    id,
                    name: entry.name().to_owned(),
                }),
            }
        }
        if unbound.is_empty() {
            Ok(Self { ids, indexes })
        } else {
            Err(unbound)
        }
    }

    /// Maps every material ID `settings` name with `index`, the game's
    /// index of a material ID, as a world file's bound material table gives
    /// it, calling it once for each. None where it gives none for one.
    pub fn of(
        settings: &TerrainSettings,
        index: impl Fn(u32) -> Option<I>,
    ) -> Option<Self> {
        let ids = named_materials(settings);
        let indexes = ids.iter().map(|&id| index(id)).collect::<Option<_>>()?;
        Some(Self { ids, indexes })
    }

    /// Returns the game's index of the material ID `id`.
    ///
    /// # Panics
    ///
    /// If the settings don't name `id`.
    pub fn index(&self, id: u32) -> I {
        let at = self
            .ids
            .binary_search(&id)
            .expect("the settings name the material");
        self.indexes[at]
    }
}

/// Returns every material ID `settings` name, sorted, each once: the base
/// material, the water's, and each soil layer's and material rule's,
/// enabled or not, as the checker checks them against the table.
fn named_materials(settings: &TerrainSettings) -> Vec<u32> {
    let mut ids = vec![settings.base_material, settings.water.material];
    ids.extend(settings.soil_layers.iter().map(|layer| layer.material));
    ids.extend(settings.material_rules.iter().map(|rule| rule.material));
    ids.sort_unstable();
    ids.dedup();
    ids
}
