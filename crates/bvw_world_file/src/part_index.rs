//! Part indexes in the `flat` layout
//!
//! This module reads a region-keyed part index into a [`RegionIndex`], a
//! `columns`-keyed one into a [`ColumnsIndex`], and a name-keyed one into a
//! [`NameIndex`]. A part index is never compressed, and is read whole before
//! any of the parts of its section.
//!
//! One index never mixes key types. So an entry of a region-keyed index that
//! gives a `name`, one of a name-keyed index that gives a `region`, and one
//! of a `columns`-keyed index that gives either make the index malformed.

use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::fmt;
use std::hash::Hash;

use glam::{IVec2, IVec3};
use serde_json::{Map, Value};

use super::edit::{EditRefusal, other_fields, others};
use super::field::{BadField, Expected, JsonError, capitalized, number};
use super::manifest::{object_ref, read};
use super::{ObjectRef, encode};

/// The name of the one part index layout of format version 1.
pub const FLAT: &str = "flat";

/// The key type of a section whose parts are keyed by region, read as a
/// [`RegionIndex`].
pub const REGION_KEYS: &str = "region";

/// The key type of a section whose parts are keyed by name, read as a
/// [`NameIndex`].
pub const NAME_KEYS: &str = "name";

/// The key type of a section whose parts are keyed by region of columns,
/// read as a [`ColumnsIndex`].
pub const COLUMNS_KEYS: &str = "columns";

/// The address of a region of a world file: its position on the region
/// grid, and its LOD level.
///
/// The position is in level-0 regions, and is a multiple of `2^level` on
/// each axis. So the region at `[2, 0, -4]` at level 1 spans two level-0
/// regions on each axis, from the level-0 region at `[2, 0, -4]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegionKey {
    /// The position on the region grid, in level-0 regions.
    pub position: IVec3,
    /// The LOD level.
    pub level: u8,
}

/// The address of a region of columns of a world file: its position on the
/// region grid seen from above, and its LOD level. It covers every height of
/// its columns.
///
/// The position is `[x, z]` in level-0 regions, as [`IVec3::xz`](glam::Vec3Swizzles::xz) gives it, so
/// its `y` is the z axis. It is a multiple of `2^level` on each axis. So the
/// region of columns at `[2, -4]` at level 1 spans two level-0 regions on
/// each axis, from the level-0 region at x = 2 and z = -4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnsKey {
    /// The position on the region grid, `[x, z]` in level-0 regions.
    pub position: IVec2,
    /// The LOD level.
    pub level: u8,
}

/// The key of a part of a section of a world file.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PartKey {
    /// The one part of a section with no part index.
    Unkeyed,
    /// A part keyed by a name, such as `textures/stone.png`.
    Name(String),
    /// A part keyed by the region it holds.
    Region(RegionKey),
    /// A part keyed by the region of columns it holds.
    Columns(ColumnsKey),
}

impl std::fmt::Display for PartKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unkeyed => f.write_str("its one part"),
            Self::Name(name) => write!(f, "the part {name:?}"),
            Self::Region(key) => {
                write!(f, "the region {} at level {}", key.position, key.level)
            }
            Self::Columns(key) => write!(
                f,
                "the region of columns {} at level {}",
                key.position, key.level
            ),
        }
    }
}

/// An entry of a part index: the object it names, and its other fields.
#[derive(Clone, Debug, PartialEq)]
struct IndexEntry {
    object: ObjectRef,
    other: Map<String, Value>,
}

impl IndexEntry {
    /// Returns the entry as JSON, with `key` as the fields of its key.
    fn to_json(&self, key: impl IntoIterator<Item = (&'static str, Value)>) -> Value {
        let mut entry = self.other.clone();
        entry.extend(
            key.into_iter()
                .map(|(name, value)| (name.to_owned(), value)),
        );
        entry.insert("hash".into(), self.object.hash.to_string().into());
        entry.insert("size".into(), self.object.size.into());
        Value::Object(entry)
    }
}

/// A region-keyed part index, as read: the object of each region a section
/// lists.
///
/// It lists its regions in the order it read them, with any added since
/// after them. It is written with its entries sorted by key, by level and
/// then by z, y and x, so that the same regions give the same bytes.
#[derive(Clone, Debug, Default)]
pub struct RegionIndex {
    entries: HashMap<RegionKey, IndexEntry>,
    order: Vec<RegionKey>,
    other: Map<String, Value>,
}

impl PartialEq for RegionIndex {
    /// Two indexes are equal when they list the same regions, entries and
    /// fields, in whatever order.
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.other == other.other
    }
}

impl RegionIndex {
    /// Reads a region-keyed part index in the `flat` layout.
    ///
    /// The index is malformed when an entry has no region key, or a region
    /// position that isn't a multiple of `2^level`, or when it lists a key
    /// twice. It gives every problem it finds.
    pub fn parse(bytes: &[u8]) -> Result<Self, Vec<PartIndexProblem>> {
        let (entries, order, other) =
            parse_index(bytes, region_entry, PartIndexProblem::RegionTwice)?;
        Ok(Self {
            entries,
            order,
            other,
        })
    }

    /// Returns the number of regions the index lists.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns whether the index lists no region.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Returns the object of the region `key`, if the index lists it.
    pub fn get(&self, key: &RegionKey) -> Option<ObjectRef> {
        self.entries.get(key).map(|entry| entry.object)
    }

    /// Returns whether the index lists the region `key`.
    pub fn contains(&self, key: &RegionKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns the regions the index lists, in the order it read them, with
    /// any added since after them.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = RegionKey> + '_ {
        self.order.iter().copied()
    }

    /// Returns each region the index lists with its object, in the order of
    /// [`keys`](Self::keys).
    pub fn parts(&self) -> impl ExactSizeIterator<Item = (RegionKey, ObjectRef)> + '_ {
        self.order
            .iter()
            .map(|key| (*key, self.entries[key].object))
    }

    /// Returns the fields of the entry of the region `key` that a reader
    /// doesn't read.
    pub fn entry_other_fields(&self, key: &RegionKey) -> Option<&Map<String, Value>> {
        self.entries.get(key).map(|entry| &entry.other)
    }

    other_fields!(other);

    /// Lists `object` as the part of the region `key`, returning the object
    /// it replaces. An entry that was listed keeps its other fields, since
    /// no field of the format depends on the content of a part. It is refused
    /// when the level of the key is above 30, or its position isn't a multiple
    /// of `2^level`. The size of the object must be below 2^53 bytes.
    pub fn insert(
        &mut self,
        key: RegionKey,
        object: ObjectRef,
    ) -> Result<Option<ObjectRef>, EditRefusal> {
        check_region_key(key)?;
        object.check_size()?;
        match self.entries.get_mut(&key) {
            Some(entry) => Ok(Some(std::mem::replace(&mut entry.object, object))),
            None => {
                let other = Map::new();
                self.entries.insert(key, IndexEntry { object, other });
                self.order.push(key);
                Ok(None)
            }
        }
    }

    /// Removes the region `key` from the index, returning its object.
    pub fn remove(&mut self, key: &RegionKey) -> Option<ObjectRef> {
        let entry = self.entries.remove(key)?;
        self.order.retain(|listed| listed != key);
        Some(entry.object)
    }

    /// Returns the index as JSON, its entries sorted by level, and then by
    /// z, y and x.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut keys = self.order.clone();
        keys.sort_by_key(|key| {
            (key.level, key.position.z, key.position.y, key.position.x)
        });
        let parts = keys
            .iter()
            .map(|key| {
                let position = key.position.to_array().map(Value::from).to_vec();
                self.entries[key].to_json([
                    ("region", Value::Array(position)),
                    ("level", key.level.into()),
                ])
            })
            .collect();
        let mut index = self.other.clone();
        index.insert("parts".into(), Value::Array(parts));
        index
    }

    /// Returns the bytes of the index, as [`encode::part_index`] writes
    /// them.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode::part_index(&self.to_json())
    }
}

/// Checks that `key` is a region key a reader reads.
fn check_region_key(key: RegionKey) -> Result<(), EditRefusal> {
    if key.level > 30 {
        return Err(EditRefusal::Level(key.level));
    }
    if key.position.rem_euclid(IVec3::splat(1 << key.level)) != IVec3::ZERO {
        return Err(EditRefusal::Misaligned {
            position: key.position,
            level: key.level,
        });
    }
    Ok(())
}

/// Reads an entry of a region-keyed index.
fn region_entry(entry: &Value) -> Result<(RegionKey, IndexEntry), IndexEntryProblem> {
    let record = entry.as_object().ok_or(IndexEntryProblem::NotObject)?;
    if record.contains_key("name") {
        return Err(IndexEntryProblem::NameInRegionIndex);
    }
    let position = read(record, "region", Expected::ThreeIntegers, |position| {
        let position = position.as_array().filter(|position| position.len() == 3)?;
        let axis = |i: usize| {
            position[i]
                .as_i64()
                .and_then(|axis| i32::try_from(axis).ok())
        };
        Some(IVec3::new(axis(0)?, axis(1)?, axis(2)?))
    })
    .map_err(IndexEntryProblem::Field)?;
    let level = read(record, "level", Expected::Level, |level| {
        u8::try_from(level.as_u64()?)
            .ok()
            .filter(|&level| level <= 30)
    })
    .map_err(IndexEntryProblem::Field)?;
    if position.rem_euclid(IVec3::splat(1 << level)) != IVec3::ZERO {
        return Err(IndexEntryProblem::Misaligned { position, level });
    }
    let object =
        object_ref(entry, ["", "hash", "size"]).map_err(IndexEntryProblem::Field)?;
    let other = others(record, &["region", "level", "hash", "size"]);
    Ok((RegionKey { position, level }, IndexEntry { object, other }))
}

/// A `columns`-keyed part index, as read: the object of each region of
/// columns a section lists.
///
/// It lists its regions of columns in the order it read them, with any added
/// since after them. It is written with its entries sorted by key, by level
/// and then by z and x, so that the same regions of columns give the same
/// bytes.
#[derive(Clone, Debug, Default)]
pub struct ColumnsIndex {
    entries: HashMap<ColumnsKey, IndexEntry>,
    order: Vec<ColumnsKey>,
    other: Map<String, Value>,
}

impl PartialEq for ColumnsIndex {
    /// Two indexes are equal when they list the same regions of columns,
    /// entries and fields, in whatever order.
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.other == other.other
    }
}

impl ColumnsIndex {
    /// Reads a `columns`-keyed part index in the `flat` layout.
    ///
    /// The index is malformed when an entry has no `columns` key, a position
    /// that isn't a multiple of `2^level`, or a `region` or `name`, or when it
    /// lists a key twice. It gives every problem it finds.
    pub fn parse(bytes: &[u8]) -> Result<Self, Vec<PartIndexProblem>> {
        let (entries, order, other) =
            parse_index(bytes, columns_entry, PartIndexProblem::ColumnsTwice)?;
        Ok(Self {
            entries,
            order,
            other,
        })
    }

    /// Returns the number of regions of columns the index lists.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns whether the index lists no region of columns.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Returns the object of the region of columns `key`, if the index lists
    /// it.
    pub fn get(&self, key: &ColumnsKey) -> Option<ObjectRef> {
        self.entries.get(key).map(|entry| entry.object)
    }

    /// Returns whether the index lists the region of columns `key`.
    pub fn contains(&self, key: &ColumnsKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns the regions of columns the index lists, in the order it read
    /// them, with any added since after them.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = ColumnsKey> + '_ {
        self.order.iter().copied()
    }

    /// Returns each region of columns the index lists with its object, in the
    /// order of [`keys`](Self::keys).
    pub fn parts(&self) -> impl ExactSizeIterator<Item = (ColumnsKey, ObjectRef)> + '_ {
        self.order
            .iter()
            .map(|key| (*key, self.entries[key].object))
    }

    /// Returns the fields of the entry of the region of columns `key` that a
    /// reader doesn't read.
    pub fn entry_other_fields(&self, key: &ColumnsKey) -> Option<&Map<String, Value>> {
        self.entries.get(key).map(|entry| &entry.other)
    }

    other_fields!(other);

    /// Lists `object` as the part of the region of columns `key`, returning
    /// the object it replaces. An entry that was listed keeps its other
    /// fields. It is refused when the level of the key is above 30, or its
    /// position isn't a multiple of `2^level`. The size of the object must be
    /// below 2^53 bytes.
    pub fn insert(
        &mut self,
        key: ColumnsKey,
        object: ObjectRef,
    ) -> Result<Option<ObjectRef>, EditRefusal> {
        check_columns_key(key)?;
        object.check_size()?;
        match self.entries.get_mut(&key) {
            Some(entry) => Ok(Some(std::mem::replace(&mut entry.object, object))),
            None => {
                let other = Map::new();
                self.entries.insert(key, IndexEntry { object, other });
                self.order.push(key);
                Ok(None)
            }
        }
    }

    /// Removes the region of columns `key` from the index, returning its
    /// object.
    pub fn remove(&mut self, key: &ColumnsKey) -> Option<ObjectRef> {
        let entry = self.entries.remove(key)?;
        self.order.retain(|listed| listed != key);
        Some(entry.object)
    }

    /// Returns the index as JSON, its entries sorted by level, and then by z
    /// and x.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut keys = self.order.clone();
        keys.sort_by_key(|key| (key.level, key.position.y, key.position.x));
        let parts = keys
            .iter()
            .map(|key| {
                let position = key.position.to_array().map(Value::from).to_vec();
                self.entries[key].to_json([
                    ("columns", Value::Array(position)),
                    ("level", key.level.into()),
                ])
            })
            .collect();
        let mut index = self.other.clone();
        index.insert("parts".into(), Value::Array(parts));
        index
    }

    /// Returns the bytes of the index, as [`encode::part_index`] writes
    /// them.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode::part_index(&self.to_json())
    }
}

/// Checks that `key` is the key of a region of columns a reader reads.
fn check_columns_key(key: ColumnsKey) -> Result<(), EditRefusal> {
    if key.level > 30 {
        return Err(EditRefusal::Level(key.level));
    }
    if key.position.rem_euclid(IVec2::splat(1 << key.level)) != IVec2::ZERO {
        return Err(EditRefusal::MisalignedColumns {
            position: key.position,
            level: key.level,
        });
    }
    Ok(())
}

/// Reads an entry of a `columns`-keyed index.
fn columns_entry(entry: &Value) -> Result<(ColumnsKey, IndexEntry), IndexEntryProblem> {
    let record = entry.as_object().ok_or(IndexEntryProblem::NotObject)?;
    if record.contains_key("region") {
        return Err(IndexEntryProblem::RegionInColumnsIndex);
    }
    if record.contains_key("name") {
        return Err(IndexEntryProblem::NameInColumnsIndex);
    }
    let position = read(record, "columns", Expected::TwoIntegers, |position| {
        let position = position.as_array().filter(|position| position.len() == 2)?;
        let axis = |i: usize| {
            position[i]
                .as_i64()
                .and_then(|axis| i32::try_from(axis).ok())
        };
        Some(IVec2::new(axis(0)?, axis(1)?))
    })
    .map_err(IndexEntryProblem::Field)?;
    let level = read(record, "level", Expected::Level, |level| {
        u8::try_from(level.as_u64()?)
            .ok()
            .filter(|&level| level <= 30)
    })
    .map_err(IndexEntryProblem::Field)?;
    if position.rem_euclid(IVec2::splat(1 << level)) != IVec2::ZERO {
        return Err(IndexEntryProblem::MisalignedColumns { position, level });
    }
    let object =
        object_ref(entry, ["", "hash", "size"]).map_err(IndexEntryProblem::Field)?;
    let other = others(record, &["columns", "level", "hash", "size"]);
    Ok((ColumnsKey { position, level }, IndexEntry { object, other }))
}

/// A name-keyed part index, as read: the object of each name a section
/// lists.
///
/// It lists its names in the order it read them, with any added since after
/// them. It is written with its entries sorted by name, in the order JSON
/// keys sort, so that the same names give the same bytes.
#[derive(Clone, Debug, Default)]
pub struct NameIndex {
    entries: HashMap<String, IndexEntry>,
    order: Vec<String>,
    other: Map<String, Value>,
}

impl PartialEq for NameIndex {
    /// Two indexes are equal when they list the same names, entries and
    /// fields, in whatever order.
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.other == other.other
    }
}

impl NameIndex {
    /// Reads a name-keyed part index in the `flat` layout.
    ///
    /// The index is malformed when an entry has no name, a name that breaks a
    /// rule of `check_name`, or a region key, or when it lists a name twice.
    /// It gives every problem it finds.
    pub fn parse(bytes: &[u8]) -> Result<Self, Vec<PartIndexProblem>> {
        let (entries, order, other) =
            parse_index(bytes, name_entry, PartIndexProblem::NameTwice)?;
        Ok(Self {
            entries,
            order,
            other,
        })
    }

    /// Returns the number of names the index lists.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns whether the index lists no name.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Returns the object of the part `name`, if the index lists it.
    pub fn get(&self, name: &str) -> Option<ObjectRef> {
        self.entries.get(name).map(|entry| entry.object)
    }

    /// Returns each name the index lists with its object, in the order it
    /// read them, with any added since after them.
    pub fn parts(&self) -> impl ExactSizeIterator<Item = (&str, ObjectRef)> + '_ {
        self.order
            .iter()
            .map(|name| (name.as_str(), self.entries[name].object))
    }

    /// Returns the fields of the entry of the part `name` that a reader
    /// doesn't read.
    pub fn entry_other_fields(&self, name: &str) -> Option<&Map<String, Value>> {
        self.entries.get(name).map(|entry| &entry.other)
    }

    other_fields!(other);

    /// Lists `object` as the part `name`, returning the object it replaces.
    /// An entry that was listed keeps its other fields. It is refused when
    /// the name breaks a rule of part names. The size of the object must be
    /// below 2^53 bytes.
    pub fn insert(
        &mut self,
        name: &str,
        object: ObjectRef,
    ) -> Result<Option<ObjectRef>, EditRefusal> {
        if let Some(why) = name_fault(name) {
            let name = name.to_owned();
            return Err(EditRefusal::InvalidName { name, why });
        }
        object.check_size()?;
        match self.entries.get_mut(name) {
            Some(entry) => Ok(Some(std::mem::replace(&mut entry.object, object))),
            None => {
                let other = Map::new();
                self.entries
                    .insert(name.to_owned(), IndexEntry { object, other });
                self.order.push(name.to_owned());
                Ok(None)
            }
        }
    }

    /// Removes the part `name` from the index, returning its object.
    pub fn remove(&mut self, name: &str) -> Option<ObjectRef> {
        let entry = self.entries.remove(name)?;
        self.order.retain(|listed| listed != name);
        Some(entry.object)
    }

    /// Returns the index as JSON, its entries sorted by name in the order
    /// JSON keys sort, by UTF-16 code units.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut names: Vec<&String> = self.order.iter().collect();
        names.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
        let parts = names
            .into_iter()
            .map(|name| self.entries[name].to_json([("name", name.clone().into())]))
            .collect();
        let mut index = self.other.clone();
        index.insert("parts".into(), Value::Array(parts));
        index
    }

    /// Returns the bytes of the index, as [`encode::part_index`] writes
    /// them.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode::part_index(&self.to_json())
    }
}

/// Reads an entry of a name-keyed index.
fn name_entry(entry: &Value) -> Result<(String, IndexEntry), IndexEntryProblem> {
    let record = entry.as_object().ok_or(IndexEntryProblem::NotObject)?;
    if record.contains_key("region") {
        return Err(IndexEntryProblem::RegionInNameIndex);
    }
    let name = read(record, "name", Expected::String, Value::as_str)
        .map_err(IndexEntryProblem::Field)?;
    if let Some(why) = name_fault(name) {
        return Err(IndexEntryProblem::InvalidName {
            name: name.to_owned(),
            why,
        });
    }
    let object =
        object_ref(entry, ["", "hash", "size"]).map_err(IndexEntryProblem::Field)?;
    let other = others(record, &["name", "hash", "size"]);
    Ok((name.to_owned(), IndexEntry { object, other }))
}

/// Returns the rule that `name` breaks, if it isn't a valid part name:
/// relative and `/`-separated, with no empty, `.` or `..` segment, and no
/// `#`, `\` or `://`.
///
/// An empty segment covers a name that is empty, that starts or ends with
/// `/`, or that has `//` in it. A segment such as `..hidden` is fine, since
/// only a segment that is exactly `.` or `..` would walk the directories.
fn name_fault(name: &str) -> Option<NameFault> {
    if let Some(found) = ["#", "\\", "://"]
        .into_iter()
        .find(|found| name.contains(*found))
    {
        return Some(NameFault::Contains(found));
    }
    name.split('/').find_map(|segment| match segment {
        "" => Some(NameFault::EmptySegment),
        "." => Some(NameFault::DotSegment(".")),
        ".." => Some(NameFault::DotSegment("..")),
        _ => None,
    })
}

/// What is wrong with a part index, making it malformed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PartIndexProblem {
    /// The part index isn't JSON.
    NotJson(JsonError),
    /// `parts` is missing, or isn't an array.
    Field(BadField),
    /// An entry of `parts` is malformed.
    Entry {
        /// The place of the entry in `parts`, from 0.
        place: usize,
        /// What is wrong with it.
        problem: IndexEntryProblem,
    },
    /// The part index lists this region twice.
    RegionTwice(RegionKey),
    /// The part index lists this name twice.
    NameTwice(String),
    /// The part index lists this region of columns twice.
    ColumnsTwice(ColumnsKey),
}

impl PartIndexProblem {
    /// Returns the problem as a sentence naming the part index as that of
    /// `section`, as in "The part index of section 2 lists …".
    pub fn in_section(&self, section: u64) -> impl fmt::Display + '_ {
        Sentence(self, Some(section))
    }
}

impl fmt::Display for PartIndexProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Sentence(self, None).fmt(f)
    }
}

/// A part index problem as a sentence, naming the part index by its
/// section when the section is known.
struct Sentence<'a>(&'a PartIndexProblem, Option<u64>);

impl fmt::Display for Sentence<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let index = match self.1 {
            Some(section) => format!("the part index of section {section}"),
            None => "the part index".to_owned(),
        };
        match self.0 {
            PartIndexProblem::NotJson(error) => {
                capitalized(f, format_args!("{index} {error}"))
            }
            PartIndexProblem::Field(field) => {
                capitalized(f, format_args!("{index}: {field}"))
            }
            PartIndexProblem::Entry { place, problem } => {
                write!(f, "Entry number {} of {index}: {problem}", number(*place))
            }
            PartIndexProblem::RegionTwice(key) => capitalized(
                f,
                format_args!(
                    "{index} lists the region {} at level {} twice",
                    key.position, key.level
                ),
            ),
            PartIndexProblem::NameTwice(name) => {
                capitalized(f, format_args!("{index} lists the part {name:?} twice"))
            }
            PartIndexProblem::ColumnsTwice(key) => capitalized(
                f,
                format_args!(
                    "{index} lists the region of columns {} at level {} twice",
                    key.position, key.level
                ),
            ),
        }
    }
}

/// What is wrong with an entry of a part index.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IndexEntryProblem {
    /// The entry isn't a JSON object.
    NotObject,
    /// A field of the entry is missing, or holds the wrong thing.
    Field(BadField),
    /// The entry of a region-keyed index has a `name`.
    NameInRegionIndex,
    /// The entry of a name-keyed index has a `region`.
    RegionInNameIndex,
    /// The position of the region isn't a multiple of `2^level` on every
    /// axis.
    Misaligned { position: IVec3, level: u8 },
    /// The name breaks a rule of part names.
    InvalidName {
        /// The name, as written.
        name: String,
        /// The rule it breaks.
        why: NameFault,
    },
    /// The entry of a `columns`-keyed index has a `region`.
    RegionInColumnsIndex,
    /// The entry of a `columns`-keyed index has a `name`.
    NameInColumnsIndex,
    /// The position of the region of columns, `[x, z]`, isn't a multiple of
    /// `2^level` on both axes.
    MisalignedColumns { position: IVec2, level: u8 },
}

impl fmt::Display for IndexEntryProblem {
    /// Says what is wrong as a clause, such as "its `level` is missing",
    /// which goes after the name of the entry.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotObject => f.write_str("it isn't a JSON object"),
            Self::Field(field) => field.fmt(f),
            Self::NameInRegionIndex => {
                f.write_str("it has a `name`, in an index whose keys are regions")
            }
            Self::RegionInNameIndex => {
                f.write_str("it has a `region`, in an index whose keys are names")
            }
            Self::Misaligned { position, level } => write!(
                f,
                "its `region` {position} isn't a multiple of 2^{level}, as its `level` of \
                 {level} needs"
            ),
            Self::InvalidName { name, why } => write!(f, "its `name` {name:?} {why}"),
            Self::RegionInColumnsIndex => f.write_str(
                "it has a `region`, in an index whose keys are regions of columns",
            ),
            Self::NameInColumnsIndex => f.write_str(
                "it has a `name`, in an index whose keys are regions of columns",
            ),
            Self::MisalignedColumns { position, level } => write!(
                f,
                "its `columns` {position} isn't a multiple of 2^{level}, as its `level` of \
                 {level} needs"
            ),
        }
    }
}

/// A rule of part names that a name breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NameFault {
    /// The name contains `#`, `\` or `://`, which this holds.
    Contains(&'static str),
    /// The name has an empty segment: it is empty, starts or ends with `/`,
    /// or has `//` in it.
    EmptySegment,
    /// The name has a segment that is exactly `.` or `..`, which this holds.
    DotSegment(&'static str),
}

impl fmt::Display for NameFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contains(found) => write!(f, "contains `{found}`"),
            Self::EmptySegment => f.write_str("has an empty segment"),
            Self::DotSegment(segment) => write!(f, "has a `{segment}` segment"),
        }
    }
}

/// The entries of a flat index, their order as read and the index's other fields.
type Entries<K> = (HashMap<K, IndexEntry>, Vec<K>, Map<String, Value>);

/// Reads every entry and reports each repeated key once, at its first repeat.
fn parse_index<K: Clone + Eq + Hash>(
    bytes: &[u8],
    read_entry: impl Fn(&Value) -> Result<(K, IndexEntry), IndexEntryProblem>,
    twice: impl Fn(K) -> PartIndexProblem,
) -> Result<Entries<K>, Vec<PartIndexProblem>> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|error| vec![PartIndexProblem::NotJson(error.into())])?;
    let parts = value.get("parts");
    let (Some(Value::Array(parts)), Some(index)) = (parts, value.as_object()) else {
        return Err(vec![PartIndexProblem::Field(BadField::new(
            "parts",
            Expected::Array,
            parts,
        ))]);
    };

    let mut entries = HashMap::with_capacity(parts.len());
    let mut order = Vec::with_capacity(parts.len());
    let mut repeated = HashSet::new();
    let mut problems = Vec::new();
    for (place, part) in parts.iter().enumerate() {
        match read_entry(part) {
            Err(problem) => problems.push(PartIndexProblem::Entry { place, problem }),
            Ok((key, entry)) => match entries.entry(key) {
                Entry::Vacant(slot) => {
                    order.push(slot.key().clone());
                    slot.insert(entry);
                }
                Entry::Occupied(slot) => {
                    if repeated.insert(slot.key().clone()) {
                        problems.push(twice(slot.key().clone()));
                    }
                }
            },
        }
    }
    if problems.is_empty() {
        Ok((entries, order, others(index, &["parts"])))
    } else {
        Err(problems)
    }
}
