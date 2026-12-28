//! Saving precomputed terrain
//!
//! This module prepares the `bvw:terrain-columns` and
//! `bvw:terrain-hint-bounds` sections that accompany terrain settings and
//! painted maps in a world file. [`PrecomputedTerrain::sections`] returns
//! both entries and all the stored objects they reference. Each source
//! records the section hash of the corresponding input.

use std::fmt;
use std::sync::Arc;

use bvw_world_file::manifest::{SectionContent, SectionEntry, SectionSource};
use bvw_world_file::painted_maps::{CUE_MAP_KIND, VALUE_MAP_KIND};
use bvw_world_file::part_index::{COLUMNS_KEYS, ColumnsIndex, FLAT};
use bvw_world_file::precomputed_terrain::{
    COLUMN_PLANES, COLUMNS_KIND, HINT_BOUNDS, HINT_BOUNDS_KIND,
};
use bvw_world_file::{Compression, ObjectHash, ObjectRef, TERRAIN_KIND};

use super::result::{Object, PrecomputedTerrain};
use crate::settings::AlgorithmVersion;

/// A precomputed terrain's two derived sections, for a world file: their
/// entries, each derived from the sections it was made from, and every
/// object they name.
#[derive(Clone, Debug)]
pub struct TerrainSections {
    /// The `bvw:terrain-columns` section's entry, keyed by `columns`, with
    /// its attributes and sources.
    pub columns: SectionEntry,
    /// The `bvw:terrain-hint-bounds` section's entry, with its one part,
    /// its attributes and sources.
    pub hint_bounds: SectionEntry,
    /// Every object the two entries name, each once: the columns' part
    /// index, the parts of the regions of columns and the hint bounds' part.
    pub objects: Vec<SectionObject>,
}

/// An object of a world file: its path relative to the world file's
/// directory, as `objects/<hex>.bin` for a part and `objects/<hex>.json`
/// for a part index, and its bytes as stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionObject {
    pub path: String,
    pub bytes: Arc<[u8]>,
}

/// Why a precomputed terrain can't give its sections for the sections
/// passed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SectionsProblem {
    /// It holds no precomputed columns, as a run's result so far may not.
    NoColumns,
    /// It holds no hint bounds.
    NoHintBounds,
    /// No section passed is a `bvw:terrain` section.
    NoTerrain,
    /// Two sections passed are `bvw:terrain` sections.
    TwoTerrains([u64; 2]),
    /// A section passed is neither a source `bvw:terrain` section nor a
    /// source painted map section.
    NotASource {
        /// Its ID.
        section: u64,
        /// Its kind.
        kind: String,
    },
    /// The `bvw:terrain` section's entry names another algorithm version
    /// than the settings the terrain was made from, or none.
    AlgorithmVersion {
        /// The version its `algorithm_version` attribute names, if any.
        named: Option<AlgorithmVersion>,
        /// The settings' version.
        made: AlgorithmVersion,
    },
    /// An ID given to one of the two sections is taken: by a section
    /// passed, or by the other one.
    IdTaken(u64),
}

impl fmt::Display for SectionsProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoColumns => f.write_str("the precomputed terrain holds no columns"),
            Self::NoHintBounds => {
                f.write_str("the precomputed terrain holds no hint bounds")
            }
            Self::NoTerrain => f.write_str("no section passed is a bvw:terrain section"),
            Self::TwoTerrains([first, second]) => write!(
                f,
                "sections {first} and {second} are both bvw:terrain sections"
            ),
            Self::NotASource { section, kind } => write!(
                f,
                "section {section}, of kind {kind}, is no source bvw:terrain or painted map \
                 section"
            ),
            Self::AlgorithmVersion {
                named: Some(named),
                made,
            } => write!(
                f,
                "the bvw:terrain section names algorithm version {}, where the terrain was \
                 made under version {}",
                named.0, made.0
            ),
            Self::AlgorithmVersion { named: None, made } => write!(
                f,
                "the bvw:terrain section names no algorithm version, where the terrain was \
                 made under version {}",
                made.0
            ),
            Self::IdTaken(id) => write!(f, "the section ID {id} is taken"),
        }
    }
}

impl std::error::Error for SectionsProblem {}

impl PrecomputedTerrain {
    /// Returns its `bvw:terrain-columns` and `bvw:terrain-hint-bounds`
    /// sections, for a world file, with the IDs `columns` and `hint_bounds`,
    /// derived from `sources`: the entries of the file's `bvw:terrain`
    /// section, which holds the settings it was made from, and of every
    /// painted map section in it.
    ///
    /// Each entry is a derived section of the precomputed terrain's role,
    /// optional, with the attributes [`columns_attributes`] and
    /// [`hint_bounds_attributes`] give, and sources stamped with each
    /// source's section hash as `sources` give it. The `algorithm_version`
    /// attribute is part of the `bvw:terrain` section's hash, so its entry
    /// must name the version the settings were made under. Its parts are
    /// compressed with `deflate`, as BVW's writer writes them.
    ///
    /// The caller writes [`TerrainSections::objects`], then a manifest
    /// holding the two entries beside the sources, as
    /// `bvw_world_file::directory` writes a world file: every painted map
    /// section the file holds must be among `sources`, or the sections are
    /// stale as soon as they're read.
    ///
    /// [`columns_attributes`]: Self::columns_attributes
    /// [`hint_bounds_attributes`]: Self::hint_bounds_attributes
    pub fn sections<'a>(
        &self,
        columns: u64,
        hint_bounds: u64,
        sources: impl IntoIterator<Item = &'a SectionEntry>,
    ) -> Result<TerrainSections, SectionsProblem> {
        let sources: Vec<&SectionEntry> = sources.into_iter().collect();
        let stamped = self.stamped(columns, hint_bounds, &sources)?;
        let column_attributes = self
            .columns_attributes()
            .ok_or(SectionsProblem::NoColumns)?;
        let (Some(bounds), Some(bound_attributes)) =
            (self.hint_bounds(), self.hint_bounds_attributes())
        else {
            return Err(SectionsProblem::NoHintBounds);
        };

        let mut objects = Vec::new();
        let mut index = ColumnsIndex::default();
        for (key, object) in self.columns() {
            index
                .insert(*key, object_ref(object))
                .expect("a precomputed region of columns has a key a reader reads");
        }
        // Distinct by their hashes, which name them.
        for object in self.objects().into_values() {
            objects.push(SectionObject {
                path: object_ref(object).part_path(),
                bytes: Arc::clone(object.bytes()),
            });
        }
        let index_bytes = index.to_bytes();
        let index_ref = ObjectRef {
            hash: ObjectHash::of(&index_bytes),
            size: index_bytes.len() as u64,
        };
        push_object(&mut objects, index_ref.index_path(), index_bytes.into());
        let bounds_ref = object_ref(bounds);
        push_object(
            &mut objects,
            bounds_ref.part_path(),
            Arc::clone(bounds.bytes()),
        );

        let deflate = Compression::Deflate.name();
        let mut columns_entry = SectionEntry::new(
            columns,
            COLUMNS_KIND,
            COLUMN_PLANES,
            deflate,
            false,
            SectionContent::Keyed {
                keys: COLUMNS_KEYS.into(),
                layout: FLAT.into(),
                index: index_ref,
            },
        );
        columns_entry.set_attributes(column_attributes);
        columns_entry.set_sources(stamped.clone());
        let mut bounds_entry = SectionEntry::new(
            hint_bounds,
            HINT_BOUNDS_KIND,
            HINT_BOUNDS,
            deflate,
            false,
            SectionContent::Unkeyed(bounds_ref),
        );
        bounds_entry.set_attributes(bound_attributes);
        bounds_entry.set_sources(stamped);
        Ok(TerrainSections {
            columns: columns_entry,
            hint_bounds: bounds_entry,
            objects,
        })
    }

    /// Returns the sources of its sections, with the IDs `columns` and
    /// `hint_bounds`, from the entries `sources`, or why they can't be.
    fn stamped(
        &self,
        columns: u64,
        hint_bounds: u64,
        sources: &[&SectionEntry],
    ) -> Result<Vec<SectionSource>, SectionsProblem> {
        if columns == hint_bounds {
            return Err(SectionsProblem::IdTaken(columns));
        }
        let mut terrain: Option<&SectionEntry> = None;
        for source in sources {
            if [columns, hint_bounds].contains(&source.id()) {
                return Err(SectionsProblem::IdTaken(source.id()));
            }
            let not_a_source = || SectionsProblem::NotASource {
                section: source.id(),
                kind: source.kind().to_owned(),
            };
            if !source.sources().is_empty() {
                return Err(not_a_source());
            }
            match source.kind() {
                TERRAIN_KIND => match terrain {
                    Some(first) => {
                        return Err(SectionsProblem::TwoTerrains([
                            first.id(),
                            source.id(),
                        ]));
                    }
                    None => terrain = Some(source),
                },
                CUE_MAP_KIND | VALUE_MAP_KIND => {}
                _ => return Err(not_a_source()),
            }
        }
        let terrain = terrain.ok_or(SectionsProblem::NoTerrain)?;
        let made = self.settings().algorithm_version;
        let named = AlgorithmVersion::from_attributes(terrain.attributes());
        if named != Some(made) {
            return Err(SectionsProblem::AlgorithmVersion { named, made });
        }
        Ok(sources
            .iter()
            .map(|source| SectionSource::new(source.id(), source.hash()))
            .collect())
    }
}

/// Returns how a manifest or a part index names `object`.
fn object_ref(object: &Object) -> ObjectRef {
    ObjectRef {
        hash: object.hash(),
        size: object.size(),
    }
}

/// Adds the object `bytes` at `path` to `objects`, unless it's there.
fn push_object(objects: &mut Vec<SectionObject>, path: String, bytes: Arc<[u8]>) {
    if !objects.iter().any(|object| object.path == path) {
        objects.push(SectionObject { path, bytes });
    }
}
