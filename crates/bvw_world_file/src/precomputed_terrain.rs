//! Precomputed terrain sections
//!
//! This module reads and writes two sections derived from the terrain
//! settings and every painted map. [`COLUMNS_KIND`] stores one part per
//! region of columns at each LOD level. [`HINT_BOUNDS_KIND`] stores the
//! bounds for all chunk columns in a single part.
//!
//! Both have the role
//! [`DerivedRole::PrecomputedTerrain`](super::derived::DerivedRole).
//! [`Manifest::precomputed_terrain_for`] reports whether the sections are
//! fresh, stale or missing. See
//! `docs/world-file-format/kinds/bvw-terrain-columns.md` and
//! `bvw-terrain-hint-bounds.md` for their layouts.
//!
//! The parts are planes of integers. [`column_planes`] reads and writes a
//! part of `bvw:column-planes`, one region of columns' planes, and
//! [`hint_bounds`] the part of `bvw:hint-bounds`, laid out as
//! `docs/world-file-format/encodings/bvw-column-planes.md` and
//! `bvw-hint-bounds.md` say. Both write each plane as a [`Plane`], in row
//! order, x fastest, as zigzag varints of differences, and a plane whose
//! values can be absent in the form that marks them. The planes a part
//! holds are named by the section's attributes, which [`PlaneLists::read`]
//! and [`planes_of`] read.
//!
//! What the values mean, and what a reader works out from them, is
//! `bvw_terrain`'s: nothing here reads the settings.

use std::fmt;

use glam::UVec2;
use serde_json::{Map, Value};

use super::TERRAIN_KIND;
use super::derived::{Derivation, DerivedRole};
use super::field::{BadField, Expected};
use super::manifest::{Manifest, SectionEntry};

pub mod column_planes;
pub mod hint_bounds;

/// The kind of the section that holds a terrain's precomputed columns.
pub const COLUMNS_KIND: &str = "bvw:terrain-columns";

/// The kind of the section that holds every chunk column's hint bounds.
pub const HINT_BOUNDS_KIND: &str = "bvw:terrain-hint-bounds";

/// The encoding of the precomputed columns, [`COLUMNS_KIND`]'s one encoding.
pub const COLUMN_PLANES: &str = "bvw:column-planes";

/// The encoding of the hint bounds, [`HINT_BOUNDS_KIND`]'s one encoding.
pub const HINT_BOUNDS: &str = "bvw:hint-bounds";

/// The attribute of either kind naming its built-in planes, in their order
/// in each part.
pub const PLANES_ATTRIBUTE: &str = "planes";

/// The attribute of [`COLUMNS_KIND`] listing the keys of the noise fields it
/// keeps.
pub const FIELDS_ATTRIBUTE: &str = "fields";

/// The attribute of [`COLUMNS_KIND`] listing the cue readings it keeps.
pub const CUE_READINGS_ATTRIBUTE: &str = "cue_readings";

/// The attribute of [`COLUMNS_KIND`] listing the keys of the value maps it
/// keeps.
pub const VALUE_MAPS_ATTRIBUTE: &str = "value_maps";

/// The attribute of [`COLUMNS_KIND`] giving the highest LOD level it keeps.
pub const TOP_LEVEL_ATTRIBUTE: &str = "top_level";

/// The attribute of either kind giving the version of `bvw_terrain` that
/// made it, such as `"0.1.0"`, which the editor reads to tell another
/// release's columns. A game ignores it.
pub const MADE_BY_ATTRIBUTE: &str = "made_by";

/// A cue reading a section of [`COLUMNS_KIND`] keeps: a map cue's key and
/// the name of its reading, such as `weight`, as the settings of
/// `bvw:terrain` name a cue reading.
///
/// Cue readings sort by the cue's key, then by the reading's name, the
/// order writers list them in.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CueReading {
    /// The key of the map cue.
    pub cue: String,
    /// The name of the reading.
    pub reading: String,
}

/// The lists of planes a section of [`COLUMNS_KIND`] names in its
/// attributes, which say the planes each of its parts holds, in order.
///
/// Writers sort `fields`, `cue_readings` and `value_maps`, so that
/// reordering them in an editor rewrites no part. A reader takes the planes
/// in the order the lists give, sorted or not.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PlaneLists {
    /// The names of the built-in planes, as `planes` lists them, including
    /// any this reader doesn't know.
    pub planes: Vec<String>,
    /// The keys of the noise fields, as `fields` lists them.
    pub fields: Vec<String>,
    /// The cue readings, as `cue_readings` lists them.
    pub cue_readings: Vec<CueReading>,
    /// The keys of the value maps, as `value_maps` lists them.
    pub value_maps: Vec<String>,
}

impl PlaneLists {
    /// Reads the four lists from the attributes of `entry`. It fails, naming
    /// the attribute, when one is missing, isn't the form its page gives, or
    /// lists a name, a key or a cue reading twice.
    pub fn read(entry: &SectionEntry) -> Result<Self, AttributeProblem> {
        let attributes = entry.attributes();
        let cue_readings = list(attributes, CUE_READINGS_ATTRIBUTE, |item| {
            let item = item.as_object()?;
            let text = |key: &str| item.get(key)?.as_str().map(str::to_owned);
            Some(CueReading {
                cue: text("cue")?,
                reading: text("reading")?,
            })
        })?;
        Ok(Self {
            planes: planes_of(entry)?,
            fields: strings(attributes, FIELDS_ATTRIBUTE)?,
            cue_readings,
            value_maps: strings(attributes, VALUE_MAPS_ATTRIBUTE)?,
        })
    }
}

/// Reads the `planes` attribute of a section of either kind: the names of
/// the planes of its parts, in their order. It fails when the attribute is
/// missing, isn't an array of strings, or lists a name twice.
pub fn planes_of(entry: &SectionEntry) -> Result<Vec<String>, AttributeProblem> {
    strings(entry.attributes(), PLANES_ATTRIBUTE)
}

/// Reads the attribute `attribute` as an array of strings.
fn strings(
    attributes: &Map<String, Value>,
    attribute: &'static str,
) -> Result<Vec<String>, AttributeProblem> {
    list(attributes, attribute, |item| {
        item.as_str().map(str::to_owned)
    })
}

/// Reads the attribute `attribute` as an array, each item read by `item`,
/// which gives `None` for an item of the wrong form. It fails when any item
/// is of the wrong form or listed twice.
fn list<T: PartialEq + ListedItem>(
    attributes: &Map<String, Value>,
    attribute: &'static str,
    item: impl Fn(&Value) -> Option<T>,
) -> Result<Vec<T>, AttributeProblem> {
    let field = attribute_field(attribute);
    let value = attributes.get(attribute);
    let items = value
        .and_then(Value::as_array)
        .and_then(|items| items.iter().map(&item).collect::<Option<Vec<T>>>())
        .ok_or_else(|| {
            AttributeProblem::Bad(BadField::new(field, expected(attribute), value))
        })?;
    for (place, listed) in items.iter().enumerate() {
        if items[..place].contains(listed) {
            return Err(AttributeProblem::Twice {
                field,
                item: listed.as_written(),
            });
        }
    }
    Ok(items)
}

/// An item of a list attribute, as a problem names it.
trait ListedItem {
    fn as_written(&self) -> String;
}

impl ListedItem for String {
    fn as_written(&self) -> String {
        format!("{self:?}")
    }
}

impl ListedItem for CueReading {
    fn as_written(&self) -> String {
        format!(
            "{{ \"cue\": {:?}, \"reading\": {:?} }}",
            self.cue, self.reading
        )
    }
}

/// Returns the field of the entry that holds the attribute `attribute`, as a
/// problem names it.
fn attribute_field(attribute: &'static str) -> &'static str {
    match attribute {
        PLANES_ATTRIBUTE => "attributes.planes",
        FIELDS_ATTRIBUTE => "attributes.fields",
        CUE_READINGS_ATTRIBUTE => "attributes.cue_readings",
        VALUE_MAPS_ATTRIBUTE => "attributes.value_maps",
        _ => unreachable!("`{attribute}` is no list of planes"),
    }
}

/// Returns what the attribute `attribute` holds.
fn expected(attribute: &'static str) -> Expected {
    match attribute {
        CUE_READINGS_ATTRIBUTE => Expected::CueReadings,
        _ => Expected::Strings,
    }
}

/// Why the attributes of a section of [`COLUMNS_KIND`] or
/// [`HINT_BOUNDS_KIND`] don't say which planes its parts hold.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AttributeProblem {
    /// An attribute is missing, or isn't the form its page gives.
    Bad(BadField),
    /// An attribute lists one item twice.
    Twice {
        /// The attribute, as a field of the entry, such as
        /// `attributes.planes`.
        field: &'static str,
        /// The item, as JSON.
        item: String,
    },
}

impl fmt::Display for AttributeProblem {
    /// Says "its `attributes.planes` is missing" or "its `attributes.fields`
    /// lists "…" twice": a clause, which goes after the name of the section.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bad(field) => field.fmt(f),
            Self::Twice { field, item } => write!(f, "its `{field}` lists {item} twice"),
        }
    }
}

/// One plane of a part: a value, or none, for each place of a grid, in row
/// order, x fastest. A plane of `bvw:column-planes` is `region_edge` places
/// on each side, one per cell of its region of columns, and a plane of
/// `bvw:hint-bounds` one per chunk column of its level.
///
/// The values are the integers the part holds, such as a height in 1/256
/// voxel. A value is absent only in a plane whose page says it can be.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Plane {
    size: UVec2,
    values: Vec<Option<i32>>,
}

impl Plane {
    /// The plane of `size.x` by `size.y` places holding `values`, in row
    /// order, x fastest, `None` for an absent value.
    ///
    /// # Panics
    ///
    /// When `values` doesn't hold a value for each place.
    pub fn new(size: UVec2, values: Vec<Option<i32>>) -> Self {
        let places = size.x as usize * size.y as usize;
        assert_eq!(values.len(), places, "the values of {places} places");
        Self { size, values }
    }

    /// The plane of `size.x` by `size.y` places holding `values`, every one
    /// present, in row order, x fastest.
    ///
    /// # Panics
    ///
    /// When `values` doesn't hold a value for each place.
    pub fn present(size: UVec2, values: Vec<i32>) -> Self {
        Self::new(size, values.into_iter().map(Some).collect())
    }

    /// Returns the places on each side: along x, then along z.
    pub fn size(&self) -> UVec2 {
        self.size
    }

    /// Returns the value of each place, in row order, x fastest, `None`
    /// where it is absent.
    pub fn values(&self) -> &[Option<i32>] {
        &self.values
    }

    /// Returns the value at `place`, `(i, j)` along x and z, or `None` where
    /// it is absent.
    ///
    /// # Panics
    ///
    /// When `place` is outside the plane.
    pub fn value(&self, place: UVec2) -> Option<i32> {
        assert!(
            place.cmplt(self.size).all(),
            "place {place} of a plane of {}",
            self.size
        );
        self.values[place.x as usize + place.y as usize * self.size.x as usize]
    }

    /// Returns whether any value is absent.
    pub fn has_absent(&self) -> bool {
        self.values.iter().any(Option::is_none)
    }

    /// Writes the plane after `bytes` in `form`: each row's values as zigzag
    /// varints of their differences.
    ///
    /// # Panics
    ///
    /// When a value is absent and `form` doesn't allow it.
    fn encode(&self, form: Form, bytes: &mut Vec<u8>) {
        let width = self.size.x as usize;
        if width == 0 {
            return;
        }
        // The first value of the row above, for a plane in `Form::Present`.
        let mut row_above = 0;
        for row in self.values.chunks(width) {
            // The left neighbour, or the previous present value in the row.
            let mut previous = match form {
                Form::Present => row_above,
                Form::MayBeAbsent => 0,
            };
            for (i, value) in row.iter().enumerate() {
                let Some(value) = *value else {
                    assert_eq!(
                        form,
                        Form::MayBeAbsent,
                        "an absent value in a plane whose values can't be absent"
                    );
                    write_varint(bytes, 0);
                    continue;
                };
                let delta = zigzag(i64::from(value) - i64::from(previous));
                write_varint(
                    bytes,
                    match form {
                        Form::Present => delta,
                        Form::MayBeAbsent => delta + 1,
                    },
                );
                if i == 0 && form == Form::Present {
                    row_above = value;
                }
                previous = value;
            }
        }
    }

    /// Reads a plane of `size` places in `form` from `reader`.
    fn decode(reader: &mut Reader, size: UVec2, form: Form) -> Result<Self, PlanesError> {
        let places = size.x as usize * size.y as usize;
        let mut values = Vec::with_capacity(places);
        // The first value of the row above, for a plane in `Form::Present`.
        let mut row_above = 0;
        for _ in 0..size.y {
            // The left neighbour, or the previous present value in the row.
            let mut previous = match form {
                Form::Present => row_above,
                Form::MayBeAbsent => 0,
            };
            for i in 0..size.x {
                let at = reader.at;
                let delta = match (form, reader.varint()?) {
                    (Form::MayBeAbsent, 0) => {
                        values.push(None);
                        continue;
                    }
                    (Form::MayBeAbsent, varint) => unzigzag(varint - 1),
                    (Form::Present, varint) => unzigzag(varint),
                };
                let value = value_at(at, i128::from(previous) + i128::from(delta))?;
                if i == 0 && form == Form::Present {
                    row_above = value;
                }
                previous = value;
                values.push(Some(value));
            }
        }
        Ok(Self { size, values })
    }

    /// Reads past a plane of `places` values whose form this reader doesn't
    /// know: as many varints.
    fn skip(reader: &mut Reader, places: usize) -> Result<(), PlanesError> {
        for _ in 0..places {
            reader.varint()?;
        }
        Ok(())
    }
}

/// How a plane writes its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// Every value is present: each the difference from its left neighbour,
    /// a row's first from the first of the row above, and the plane's first
    /// as it is.
    Present,
    /// A value can be absent: 0 for an absent value, and one more than the
    /// zigzag of the difference from the previous present value in the row,
    /// or from 0 for the row's first, for a present one.
    MayBeAbsent,
}

/// Returns `value`, read from the varint at byte `at`, as an `i32`, or the
/// failure of a value outside one.
fn value_at(at: usize, value: i128) -> Result<i32, PlanesError> {
    i32::try_from(value).map_err(|_| PlanesError::PastI32 { at, value })
}

/// Maps a signed integer to an unsigned one, so that small values of either
/// sign stay small: `2·v` for `v ≥ 0`, and `−2·v − 1` below.
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

/// The inverse of [`zigzag`].
fn unzigzag(value: u64) -> i64 {
    (value >> 1) as i64 ^ -((value & 1) as i64)
}

/// Writes `value` as an unsigned LEB128 varint, in its shortest form.
fn write_varint(bytes: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        bytes.push((value & 0x7f) as u8 | 0x80);
        value >>= 7;
    }
    bytes.push(value as u8);
}

/// Reads a part from its start.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// Returns the bytes left after the place read up to.
    fn left(&self) -> usize {
        self.bytes.len() - self.at
    }

    /// Reads an unsigned LEB128 varint. It fails when the part ends first,
    /// and when the varint is longer than its value allows: longer than its
    /// shortest form, or past a `u64`.
    fn varint(&mut self) -> Result<u64, PlanesError> {
        let start = self.at;
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self.bytes.get(self.at).ok_or(PlanesError::EndsEarly)?;
            self.at += 1;
            let low = u64::from(byte & 0x7f);
            if shift == 63 && low > 1 {
                break;
            }
            value |= low << shift;
            if byte & 0x80 == 0 {
                if byte == 0 && shift > 0 {
                    break;
                }
                return Ok(value);
            }
        }
        Err(PlanesError::LongVarint { at: start })
    }

    /// Fails when bytes are left after the place read up to.
    fn finish(&self) -> Result<(), PlanesError> {
        match self.left() {
            0 => Ok(()),
            bytes => Err(PlanesError::LeftOver { bytes }),
        }
    }
}

/// Why a part of `bvw:column-planes` or `bvw:hint-bounds` doesn't decode.
/// Each fails the part for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PlanesError {
    /// The part ends before its last value.
    EndsEarly,
    /// The part has bytes left over after its last value.
    LeftOver {
        /// How many.
        bytes: usize,
    },
    /// The varint starting at byte `at` of the part is longer than its value
    /// allows: longer than its shortest form.
    LongVarint { at: usize },
    /// The value read from the varint at byte `at` of the part is `value`,
    /// outside a 32-bit signed integer.
    PastI32 { at: usize, value: i128 },
    /// A `bvw:hint-bounds` part counts more levels than its bytes could hold.
    LevelCount {
        /// The count of levels.
        count: u64,
    },
    /// A level of a `bvw:hint-bounds` part has an extent that doesn't fit
    /// the part: its chunk columns run past a 32-bit signed integer, or its
    /// planes hold more values than the bytes left in the part.
    Extent {
        /// The level.
        level: usize,
        /// The counts of chunk columns along x and z.
        counts: [u64; 2],
    },
}

impl fmt::Display for PlanesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EndsEarly => f.write_str("The part ends before its last value"),
            Self::LeftOver { bytes } => {
                write!(
                    f,
                    "The part has {bytes} bytes left over after its last value"
                )
            }
            Self::LongVarint { at } => write!(
                f,
                "The varint at byte {at} of the part is longer than its value allows"
            ),
            Self::PastI32 { at, value } => write!(
                f,
                "The value at byte {at} of the part is {value}, outside a 32-bit signed \
                 integer"
            ),
            Self::LevelCount { count } => write!(
                f,
                "The part counts {count} levels, more than its bytes could hold"
            ),
            Self::Extent {
                level,
                counts: [x, z],
            } => write!(
                f,
                "Level {level} of the part has {x} by {z} chunk columns, more than fit the \
                 part"
            ),
        }
    }
}

impl std::error::Error for PlanesError {}

/// What a section of [`COLUMNS_KIND`] or [`HINT_BOUNDS_KIND`] is for a
/// `bvw:terrain` section, as [`Manifest::precomputed_terrain_for`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Precomputed<'a> {
    /// The first section of the kind in the precomputed terrain's role,
    /// fresh, built from the terrain section, that this reader can use.
    Fresh(&'a SectionEntry),
    /// None is fresh, but a section of the kind names the terrain section
    /// among its sources.
    Stale,
    /// No section of the kind names the terrain section among its sources.
    Missing,
}

/// A `bvw:terrain` section's precomputed columns and hint bounds, each
/// fresh, stale or missing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecomputedSections<'a> {
    /// The section of [`COLUMNS_KIND`].
    pub columns: Precomputed<'a>,
    /// The section of [`HINT_BOUNDS_KIND`].
    pub hint_bounds: Precomputed<'a>,
}

impl Manifest {
    /// Returns the precomputed columns and the hint bounds this reader reads
    /// for the terrain of section `terrain`, a `bvw:terrain` section, each
    /// fresh, stale or missing.
    ///
    /// A game can use the terrain only when both are fresh. The file is
    /// still valid without them, so nothing here refuses it.
    pub fn precomputed_terrain_for(&self, terrain: u64) -> PrecomputedSections<'_> {
        PrecomputedSections {
            columns: self.precomputed(COLUMNS_KIND, terrain),
            hint_bounds: self.precomputed(HINT_BOUNDS_KIND, terrain),
        }
    }

    /// Returns the section of `kind` that is the precomputed terrain of the
    /// terrain section `terrain`, or whether it is stale or missing.
    fn precomputed(&self, kind: &str, terrain: u64) -> Precomputed<'_> {
        let of_kind = || self.sections.iter().filter(|entry| entry.kind == kind);
        let in_role = Some(Derivation {
            role: Some(DerivedRole::PrecomputedTerrain),
            fresh: true,
        });
        let fresh = of_kind().find(|entry| {
            entry.derivation == in_role
                && self.terrain_source(entry) == Some(terrain)
                && entry.blockers().is_empty()
        });
        let named = || {
            of_kind().any(|entry| {
                entry
                    .sources()
                    .iter()
                    .any(|source| source.section == terrain)
            })
        };
        match fresh {
            Some(entry) => Precomputed::Fresh(entry),
            None if named() => Precomputed::Stale,
            None => Precomputed::Missing,
        }
    }

    /// Returns the first `bvw:terrain` section among the sources of `entry`
    /// that is in the manifest.
    pub(crate) fn terrain_source(&self, entry: &SectionEntry) -> Option<u64> {
        entry
            .sources()
            .iter()
            .map(|source| source.section)
            .find(|&id| {
                self.section(id)
                    .is_some_and(|source| source.kind == TERRAIN_KIND)
            })
    }
}
