//! Roles and freshness of derived sections
//!
//! This module decides, from the manifest alone, what a reader may do with
//! each derived section. A derived section names its sources with the
//! section hash each had when it was built. It is fresh while every source is
//! still in the manifest with that section hash, and stale otherwise.
//!
//! Format version 1 uses a derived section only in the roles of
//! [`DerivedRole`], judged by its kind and the kinds of its sources. Any other
//! derived section is skipped, fresh or not, and a stale one is used in no
//! role. [`Manifest::parse`] records the [`Derivation`] of every entry, so the
//! loader and the handle read it without working it out again.
//!
//! Each role but one has one source. The precomputed terrain has several:
//! the file's `bvw:terrain` section and every painted map section in it, so
//! that a painted map can't be left out of what the precomputed columns were
//! made from.

use super::manifest::{Manifest, SectionEntry};
use super::painted_maps::{CUE_MAP_KIND, VALUE_MAP_KIND};
use super::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND};
use super::{COARSE_VOXELS_KIND, FILL_HINTS_KIND, TERRAIN_KIND, VOXELS_KIND};

/// What a reader of format version 1 may use a derived section as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivedRole {
    /// The content of its one source, of the same kind, in another encoding.
    /// Format version 1 has one encoding per kind, so it always reads the
    /// source instead.
    AlternativeEncoding,
    /// `bvw:coarse-voxels` built from one `bvw:voxels` section.
    CoarseCopies,
    /// `bvw:fill-hints` built from one `bvw:voxels` section.
    FillHints,
    /// `bvw:terrain-columns` or `bvw:terrain-hint-bounds` built from the
    /// file's one `bvw:terrain` section and every painted map section in it,
    /// `bvw:terrain-cue-map` and `bvw:terrain-value-map`, each once, and
    /// nothing else.
    PrecomputedTerrain,
}

/// What the manifest says of a derived section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Derivation {
    /// The role of the section, or `None` for a section format version 1
    /// skips.
    pub role: Option<DerivedRole>,
    /// Whether every source is still in the manifest with the section hash
    /// the section recorded.
    pub fresh: bool,
}

impl Derivation {
    /// Returns the derivation of `entry` among `sections`, or `None` for a
    /// section with no sources.
    pub(super) fn of(entry: &SectionEntry, sections: &[SectionEntry]) -> Option<Self> {
        if !entry.is_derived() {
            return None;
        }
        let source = |id: u64| sections.iter().find(|section| section.id == id);
        let fresh = entry.sources().iter().all(|recorded| {
            source(recorded.section).is_some_and(|source| source.hash == recorded.hash)
        });
        let role = match entry.sources() {
            _ if is_precomputed_terrain(entry, sections) => {
                Some(DerivedRole::PrecomputedTerrain)
            }
            [only] => source(only.section).and_then(|source| {
                match (entry.kind.as_str(), source.kind.as_str()) {
                    (COARSE_VOXELS_KIND, VOXELS_KIND) => Some(DerivedRole::CoarseCopies),
                    (FILL_HINTS_KIND, VOXELS_KIND) => Some(DerivedRole::FillHints),
                    (kind, source_kind) if kind == source_kind => {
                        Some(DerivedRole::AlternativeEncoding)
                    }
                    _ => None,
                }
            }),
            _ => None,
        };
        Some(Self { role, fresh })
    }
}

/// Returns whether the derived section `entry` among `sections` is in the
/// role of the precomputed terrain: of either kind, built from one source
/// `bvw:terrain` section and every source painted map section of
/// `sections`, each named once, and from nothing else.
fn is_precomputed_terrain(entry: &SectionEntry, sections: &[SectionEntry]) -> bool {
    if ![COLUMNS_KIND, HINT_BOUNDS_KIND].contains(&entry.kind.as_str()) {
        return false;
    }
    let is_source = |section: &&SectionEntry, kinds: &[&str]| {
        kinds.contains(&section.kind.as_str()) && !section.is_derived()
    };
    let painted_maps: Vec<u64> = sections
        .iter()
        .filter(|section| is_source(section, &[CUE_MAP_KIND, VALUE_MAP_KIND]))
        .map(|section| section.id)
        .collect();
    let mut terrains = 0;
    let mut named = Vec::new();
    for recorded in entry.sources() {
        let Some(source) = sections
            .iter()
            .find(|section| section.id == recorded.section)
        else {
            return false;
        };
        if named.contains(&source.id) {
            return false;
        }
        named.push(source.id);
        if is_source(&source, &[TERRAIN_KIND]) {
            terrains += 1;
        } else if !painted_maps.contains(&source.id) {
            return false;
        }
    }
    terrains == 1 && painted_maps.iter().all(|id| named.contains(id))
}

impl Manifest {
    /// Returns the fill hints this reader reads for the voxels of section
    /// `source`: the first fresh `bvw:fill-hints` section built from it alone,
    /// in a form this reader can use.
    pub fn fill_hints_for(&self, source: u64) -> Option<&SectionEntry> {
        self.sections.iter().find(|entry| {
            entry.derivation
                == Some(Derivation {
                    role: Some(DerivedRole::FillHints),
                    fresh: true,
                })
                && entry.sources()[0].section == source
                && entry.blockers().is_empty()
        })
    }

    /// Returns the grid the content of `entry` is on, as its `grid` attribute
    /// writes it, or `None` for the grid of the world.
    ///
    /// A derived section of a kind of BVW takes the grid of its first source
    /// and ignores its own `grid`, or, in the role of the precomputed
    /// terrain, the grid of its `bvw:terrain` source. One whose source has
    /// left the manifest keeps its own.
    pub fn grid_of(&self, entry: &SectionEntry) -> Option<String> {
        let precomputed = matches!(
            entry.derivation,
            Some(Derivation {
                role: Some(DerivedRole::PrecomputedTerrain),
                ..
            })
        );
        let source = match precomputed {
            true => self.terrain_source(entry),
            false => entry.sources().first().map(|source| source.section),
        };
        let source = source
            .filter(|_| entry.is_bvw())
            .and_then(|source| self.sections.iter().find(|s| s.id == source));
        // The roles of format version 1 build only on source sections, so
        // the grid of a source is its own.
        match source {
            Some(source) => source.grid(),
            None => entry.grid(),
        }
    }
}
