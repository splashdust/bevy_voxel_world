//! Records as read, and the edits the crate allows them
//!
//! This module holds what every record shares: the methods that keep and
//! edit the fields a reader doesn't read, and the [`EditRefusal`] that an
//! edit is refused with. Every object of a world file that can grow is a
//! format record: the manifest and its section entries, with their `part`,
//! `index` and `sources` items; a part index and its entries; the material
//! table and its entries; and a markers part and its markers, with the
//! `range` of each marker. A record is read and checked once, and holds:
//!
//! - its typed fields, which its getters give and which can't fail;
//! - the value as written of each field that a reader reads differently,
//!   beside what the reader makes of it, such as the `emission` of a
//!   material;
//! - every other key, unknown un-prefixed and namespaced alike, as its
//!   `other_fields`.
//!
//! So a record written back holds everything it was read with. A number
//! comes back as the same value, not the same text: `1e2` is written back
//! as `100.0`.
//!
//! Edits are per field. A record refuses, with an [`EditRefusal`], an edit
//! that would make a reader refuse the file or report its content, so
//! nothing the crate encodes is refused or reported, except what it kept as
//! read. The `set_field` and `remove_field` methods of a record write only
//! namespaced fields, which belong to a game. An un-prefixed field belongs
//! to the format.

use std::fmt;

use glam::{IVec2, IVec3};
use serde_json::{Map, Value};
use uuid::Uuid;

use super::ObjectRef;
use super::field::MAX_ID_OR_SIZE;
use super::part_index::NameFault;
use super::refusal::RefusalReason;

/// Why the crate refuses an edit of a record.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EditRefusal {
    /// The manifest would be refused, for these reasons.
    Refused(Vec<RefusalReason>),
    /// A section with this ID is already in the manifest.
    SectionIdTaken(u64),
    /// An ID of a section or a source exceeds the format limit.
    SectionIdTooLarge(u64),
    /// The size of an object exceeds the format limit.
    ObjectTooLarge(u64),
    /// The manifest has no section with this ID.
    NoSection(u64),
    /// The `region_edge` isn't a power of two of at least 32.
    RegionEdge(u32),
    /// A material with this ID is already in the table.
    MaterialIdTaken(u32),
    /// A material with this name is already in the table.
    MaterialNameTaken(String),
    /// The table has no material with this ID.
    NoMaterial(u32),
    /// A marker with this ID is already in the part.
    MarkerIdTaken(Uuid),
    /// The location of a marker can't be set to an unknown one.
    UnknownLocation,
    /// A rotation can only be set on a point.
    RotationWithoutPoint,
    /// The rotation isn't a unit quaternion.
    NonUnitRotation,
    /// The `range` of a marker would hold no voxel.
    EmptyRange { min: IVec3, max: IVec3 },
    /// The field would hold a number that isn't finite.
    NotFinite(&'static str),
    /// The level of a region key is above 30.
    Level(u8),
    /// The position of a region key isn't a multiple of `2^level`.
    Misaligned { position: IVec3, level: u8 },
    /// The position of the key of a region of columns isn't a multiple of
    /// `2^level`.
    MisalignedColumns { position: IVec2, level: u8 },
    /// A part name breaks a rule of part names.
    InvalidName { name: String, why: NameFault },
    /// The field isn't namespaced, as `namespace:name`, so it isn't for a
    /// game to set or remove.
    NotNamespaced(String),
}

impl fmt::Display for EditRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(reasons) => {
                f.write_str("A reader would refuse the file: ")?;
                for (i, reason) in reasons.iter().enumerate() {
                    if i > 0 {
                        f.write_str("; ")?;
                    }
                    write!(f, "{reason}")?;
                }
                Ok(())
            }
            Self::SectionIdTaken(id) => {
                write!(f, "The manifest already has a section {id}")
            }
            Self::SectionIdTooLarge(id) => {
                write!(f, "Section ID {id} exceeds the limit of {MAX_ID_OR_SIZE}")
            }
            Self::ObjectTooLarge(size) => {
                write!(
                    f,
                    "An object of {size} bytes exceeds the limit of {MAX_ID_OR_SIZE}"
                )
            }
            Self::NoSection(id) => write!(f, "The manifest has no section {id}"),
            Self::RegionEdge(edge) => write!(
                f,
                "A `region_edge` of {edge} isn't a power of two of at least 32"
            ),
            Self::MaterialIdTaken(id) => {
                write!(f, "The material table already has material ID {id}")
            }
            Self::MaterialNameTaken(name) => {
                write!(f, "The material table already has a material {name:?}")
            }
            Self::NoMaterial(id) => {
                write!(f, "The material table has no material ID {id}")
            }
            Self::MarkerIdTaken(id) => {
                write!(f, "The markers part already has a marker {id}")
            }
            Self::UnknownLocation => {
                f.write_str("A marker can't be given a location a reader doesn't know")
            }
            Self::RotationWithoutPoint => f.write_str("Only a point can have a rotation"),
            Self::NonUnitRotation => f.write_str("A rotation must be a unit quaternion"),
            Self::EmptyRange { min, max } => write!(
                f,
                "A marker's `range` from {min} to {max} would hold no voxel"
            ),
            Self::NotFinite(field) => {
                write!(f, "Its `{field}` would hold a number that isn't finite")
            }
            Self::Level(level) => {
                write!(f, "A region's `level` of {level} is above 30")
            }
            Self::Misaligned { position, level } => write!(
                f,
                "A region's position {position} isn't a multiple of 2^{level}, as its \
                 `level` of {level} needs"
            ),
            Self::MisalignedColumns { position, level } => write!(
                f,
                "A region of columns' position {position} isn't a multiple of 2^{level}, \
                 as its `level` of {level} needs"
            ),
            Self::InvalidName { name, why } => write!(f, "The part name {name:?} {why}"),
            Self::NotNamespaced(name) => write!(
                f,
                "The field `{name}` isn't namespaced, as `namespace:name`, so it isn't a \
                 game's to set"
            ),
        }
    }
}

impl std::error::Error for EditRefusal {}

impl ObjectRef {
    pub(crate) fn check_size(self) -> Result<(), EditRefusal> {
        if self.size > MAX_ID_OR_SIZE {
            return Err(EditRefusal::ObjectTooLarge(self.size));
        }
        Ok(())
    }
}

/// Returns whether `key` is namespaced, as `namespace:name`.
pub(crate) fn is_namespaced(key: &str) -> bool {
    key.contains(':')
}

/// Returns the fields of `record` whose keys are namespaced.
pub(crate) fn namespaced(record: &Map<String, Value>) -> Map<String, Value> {
    record
        .iter()
        .filter(|(key, _)| is_namespaced(key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Returns the fields of `record` whose keys aren't among `read`, the keys
/// its reader reads.
pub(crate) fn others(record: &Map<String, Value>, read: &[&str]) -> Map<String, Value> {
    record
        .iter()
        .filter(|(key, _)| !read.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Sets the namespaced field `name` of `fields` to `value`, returning the
/// value it replaces.
pub(crate) fn set_field(
    fields: &mut Map<String, Value>,
    name: &str,
    value: Value,
) -> Result<Option<Value>, EditRefusal> {
    if !is_namespaced(name) {
        return Err(EditRefusal::NotNamespaced(name.to_owned()));
    }
    Ok(fields.insert(name.to_owned(), value))
}

/// Removes the namespaced field `name` of `fields`, returning its value.
pub(crate) fn remove_field(
    fields: &mut Map<String, Value>,
    name: &str,
) -> Result<Option<Value>, EditRefusal> {
    if !is_namespaced(name) {
        return Err(EditRefusal::NotNamespaced(name.to_owned()));
    }
    Ok(fields.remove(name))
}

/// Writes the `set_field`, `remove_field`, `other_fields` and
/// `namespaced_fields` methods of a record whose other keys are its field
/// `$other`.
macro_rules! other_fields {
    ($other:ident) => {
        /// Returns every field this record holds and a reader doesn't read:
        /// its unknown un-prefixed fields and its namespaced fields.
        pub fn other_fields(&self) -> &serde_json::Map<String, serde_json::Value> {
            &self.$other
        }

        /// Returns the namespaced fields of this record, kept for their
        /// owners.
        pub fn namespaced_fields(&self) -> serde_json::Map<String, serde_json::Value> {
            $crate::edit::namespaced(&self.$other)
        }

        /// Sets the namespaced field `name` to `value`, returning the value
        /// it replaces. A field that isn't namespaced is refused.
        pub fn set_field(
            &mut self,
            name: &str,
            value: serde_json::Value,
        ) -> Result<Option<serde_json::Value>, $crate::edit::EditRefusal> {
            $crate::edit::set_field(&mut self.$other, name, value)
        }

        /// Removes the namespaced field `name`, returning its value. A field
        /// that isn't namespaced is refused.
        pub fn remove_field(
            &mut self,
            name: &str,
        ) -> Result<Option<serde_json::Value>, $crate::edit::EditRefusal> {
            $crate::edit::remove_field(&mut self.$other, name)
        }
    };
}

pub(crate) use other_fields;
