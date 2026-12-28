//! World file markers
//!
//! This module reads one part of a markers section into its markers. A part
//! is JSON, laid out as `docs/world-file-format/kinds/bvw-markers.md` says.
//!
//! Each marker is read on its own, so a malformed marker never fails the
//! part. A reader skips it, and the part lists it among its problems for the
//! loader to report, and keeps it as written, so that writing the part back
//! keeps it. Only a part that isn't a JSON object with a `markers` array
//! fails to decode.

use std::collections::HashSet;
use std::fmt;

use glam::{DQuat, DVec3, IVec3};
use serde_json::{Map, Value};
use uuid::Uuid;

use super::edit::{EditRefusal, other_fields, others};
use super::encode;
use super::field::{BadField, Expected, JsonError, capitalized, number};

/// The kind of a markers section.
pub const KIND: &str = "bvw:markers";

/// The location keys this reader knows.
const LOCATION_KEYS: [&str; 3] = ["voxel", "range", "point"];

/// The fields of a marker that a reader reads.
const MARKER_FIELDS: [&str; 6] = ["id", "class", "voxel", "range", "point", "rotation"];

/// Where a marker is, in the level-0 voxel coordinates of its grid.
///
/// A location never changes how it is read, so a world file with a newer
/// shape of location gives that shape a new name. A marker whose location
/// this version of the crate doesn't know is [`Unknown`](Self::Unknown).
///
/// A point is kept as the `f64`s written. A reader that narrows it, as
/// `bevy_voxel_world` does to `f32`, says what it makes of it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MarkerLocation {
    /// The one voxel at this position.
    Voxel(IVec3),
    /// The voxels of this range, which is never empty.
    Range(VoxelRange),
    /// A point in space. The voxel at `[x, y, z]` spans `x` to `x + 1` on
    /// the x axis, and so on.
    Point(DVec3),
    /// A location this version of the crate doesn't know, such as one
    /// written by a newer editor. The marker has no place in the world, so
    /// no search by range finds it. Its key and value are among the
    /// [other fields](MarkerRecord::other_fields) of the marker.
    Unknown,
}

pub use super::geometry::VoxelRange;

/// One marker of a part, as read.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkerRecord {
    id: Uuid,
    class: String,
    location: MarkerLocation,
    rotation: Option<DQuat>,
    /// The other fields of a `range` location.
    range_other: Map<String, Value>,
    other: Map<String, Value>,
}

impl MarkerRecord {
    /// A new marker of the ID `id` and the class `class`, at `location`,
    /// with no rotation and no other fields. A location that is unknown, an
    /// empty range or a point that isn't finite is refused.
    pub fn new(
        id: Uuid,
        class: impl Into<String>,
        location: MarkerLocation,
    ) -> Result<Self, EditRefusal> {
        check_location(location)?;
        Ok(Self {
            id,
            class: class.into(),
            location,
            rotation: None,
            range_other: Map::new(),
            other: Map::new(),
        })
    }

    /// Returns the ID of the marker.
    pub fn id(&self) -> Uuid {
        self.id
    }

    /// Returns the class of the marker.
    pub fn class(&self) -> &str {
        &self.class
    }

    /// Returns where the marker is.
    pub fn location(&self) -> MarkerLocation {
        self.location
    }

    /// Returns the orientation the marker gives its location, as it wrote
    /// the quaternion, or `None` for no rotation. A reader applies it to a
    /// point only.
    pub fn rotation(&self) -> Option<DQuat> {
        self.rotation
    }

    /// Returns the fields of a `range` location that a reader doesn't read.
    pub fn range_other_fields(&self) -> &Map<String, Value> {
        &self.range_other
    }

    other_fields!(other);

    /// Sets the class of the marker.
    pub fn set_class(&mut self, class: impl Into<String>) {
        self.class = class.into();
    }

    /// Moves the marker to `location`. A location that is unknown, an empty
    /// range or a point that isn't finite is refused. A range moved to
    /// another range keeps its other fields. Only a point keeps its rotation.
    pub fn set_location(&mut self, location: MarkerLocation) -> Result<(), EditRefusal> {
        check_location(location)?;
        if !matches!(location, MarkerLocation::Range(_)) {
            self.range_other.clear();
        }
        if !matches!(location, MarkerLocation::Point(_)) {
            self.rotation = None;
        }
        self.location = location;
        Ok(())
    }

    /// Sets the rotation of a point to a unit quaternion, or clears it with `None`.
    pub fn set_rotation(&mut self, rotation: Option<DQuat>) -> Result<(), EditRefusal> {
        if let Some(rotation) = rotation {
            if !rotation.is_finite() {
                return Err(EditRefusal::NotFinite("rotation"));
            }
            if !matches!(self.location, MarkerLocation::Point(_)) {
                return Err(EditRefusal::RotationWithoutPoint);
            }
            if !rotation.is_normalized() {
                return Err(EditRefusal::NonUnitRotation);
            }
        }
        self.rotation = rotation;
        Ok(())
    }

    /// Returns the marker as JSON, as its part holds it.
    pub fn to_json(&self) -> Map<String, Value> {
        let numbers = |numbers: &[f64]| {
            Value::Array(numbers.iter().map(|&number| Value::from(number)).collect())
        };
        let integers = |v: IVec3| Value::from(v.to_array().to_vec());
        let mut marker = self.other.clone();
        marker.insert("id".into(), self.id.hyphenated().to_string().into());
        marker.insert("class".into(), self.class.clone().into());
        match self.location {
            MarkerLocation::Voxel(voxel) => {
                marker.insert("voxel".into(), integers(voxel));
            }
            MarkerLocation::Range(range) => {
                let mut object = self.range_other.clone();
                object.insert("min".into(), integers(range.min));
                object.insert("max".into(), integers(range.max));
                marker.insert("range".into(), Value::Object(object));
            }
            MarkerLocation::Point(point) => {
                marker.insert("point".into(), numbers(&point.to_array()));
            }
            MarkerLocation::Unknown => {}
        }
        if let Some(rotation) = self.rotation {
            marker.insert("rotation".into(), numbers(&rotation.to_array()));
        }
        marker
    }
}

/// Checks that a marker may be moved to `location`.
fn check_location(location: MarkerLocation) -> Result<(), EditRefusal> {
    match location {
        MarkerLocation::Unknown => Err(EditRefusal::UnknownLocation),
        MarkerLocation::Range(range) if range.max.cmple(range.min).any() => {
            Err(EditRefusal::EmptyRange {
                min: range.min,
                max: range.max,
            })
        }
        MarkerLocation::Point(point) if !point.is_finite() => {
            Err(EditRefusal::NotFinite("point"))
        }
        _ => Ok(()),
    }
}

/// A markers part, as read: its markers, and the markers a reader skips,
/// each kept as written with its problem, in the order of the part.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MarkersPart {
    markers: Vec<PartMarker>,
    other: Map<String, Value>,
}

/// A marker of a part: one a reader reads, or one it skips, kept as written.
#[derive(Clone, Debug, PartialEq)]
enum PartMarker {
    Read(MarkerRecord),
    Kept {
        marker: Value,
        problem: MarkerProblem,
    },
}

impl MarkersPart {
    /// Reads a markers part.
    ///
    /// The part fails to decode only when it isn't a JSON object with a
    /// `markers` array. A malformed marker in it is skipped, and so is a
    /// marker repeating the ID of an earlier one. Both are kept as written.
    pub fn parse(bytes: &[u8]) -> Result<Self, MarkersPartError> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|error| MarkersPartError::NotJson(error.into()))?;
        let (entries, top) = match (value.get("markers"), value.as_object()) {
            (Some(Value::Array(entries)), Some(top)) => (entries, top),
            _ => {
                let found = value.get("markers");
                let field = BadField::new("markers", Expected::Array, found);
                return Err(MarkersPartError::Field(field));
            }
        };
        let mut part = Self {
            markers: Vec::with_capacity(entries.len()),
            other: others(top, &["markers"]),
        };
        let mut ids = HashSet::new();
        for (place, entry) in entries.iter().enumerate() {
            let kept = |problem| PartMarker::Kept {
                marker: entry.clone(),
                problem,
            };
            part.markers.push(match marker(entry) {
                Ok(marker) if !ids.insert(marker.id) => {
                    kept(MarkerProblem::Duplicate(marker.id))
                }
                Ok(marker) => PartMarker::Read(marker),
                Err(fault) => {
                    let id = entry
                        .get("id")
                        .and_then(Value::as_str)
                        .and_then(lowercase_uuid);
                    let marker = match id {
                        Some(id) => MarkerName::Id(id),
                        None => MarkerName::Place(place),
                    };
                    kept(MarkerProblem::Malformed(MalformedMarker { marker, fault }))
                }
            });
        }
        Ok(part)
    }

    /// Returns the markers a reader reads, in the order of the part.
    pub fn markers(&self) -> impl Iterator<Item = &MarkerRecord> + '_ {
        self.markers.iter().filter_map(|marker| match marker {
            PartMarker::Read(marker) => Some(marker),
            PartMarker::Kept { .. } => None,
        })
    }

    /// Returns the problem of each marker a reader skips, in the order of
    /// the part.
    pub fn problems(&self) -> impl Iterator<Item = &MarkerProblem> + '_ {
        self.kept().map(|(_, problem)| problem)
    }

    /// Returns each marker a reader skips, as written, with its problem, in
    /// the order of the part.
    pub fn kept(&self) -> impl Iterator<Item = (&Value, &MarkerProblem)> + '_ {
        self.markers.iter().filter_map(|marker| match marker {
            PartMarker::Kept { marker, problem } => Some((marker, problem)),
            PartMarker::Read(_) => None,
        })
    }

    /// Returns the marker of the ID `id`, if a reader reads it.
    pub fn marker(&self, id: Uuid) -> Option<&MarkerRecord> {
        self.markers().find(|marker| marker.id == id)
    }

    /// Returns the marker of the ID `id`, to edit it.
    pub fn marker_mut(&mut self, id: Uuid) -> Option<&mut MarkerRecord> {
        self.markers.iter_mut().find_map(|marker| match marker {
            PartMarker::Read(marker) if marker.id == id => Some(marker),
            _ => None,
        })
    }

    other_fields!(other);

    /// Adds `marker` after the others. It is refused when the part has a
    /// marker of its ID.
    pub fn insert(&mut self, marker: MarkerRecord) -> Result<(), EditRefusal> {
        if self.marker(marker.id).is_some() {
            return Err(EditRefusal::MarkerIdTaken(marker.id));
        }
        self.markers.push(PartMarker::Read(marker));
        Ok(())
    }

    /// Removes the marker of the ID `id`, returning it. A marker kept as
    /// written, which a reader skips, stays.
    pub fn remove(&mut self, id: Uuid) -> Option<MarkerRecord> {
        let place = self.markers.iter().position(
            |marker| matches!(marker, PartMarker::Read(marker) if marker.id == id),
        )?;
        match self.markers.remove(place) {
            PartMarker::Read(marker) => Some(marker),
            PartMarker::Kept { .. } => unreachable!(),
        }
    }

    /// Returns the part as JSON, every marker kept as written in its place.
    pub fn to_json(&self) -> Map<String, Value> {
        let markers = self
            .markers
            .iter()
            .map(|marker| match marker {
                PartMarker::Read(marker) => Value::Object(marker.to_json()),
                PartMarker::Kept { marker, .. } => marker.clone(),
            })
            .collect();
        let mut part = self.other.clone();
        part.insert("markers".into(), Value::Array(markers));
        part
    }

    /// Returns the bytes of the part before compression, as
    /// [`encode::json_part`] writes them.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode::json_part(&self.to_json())
    }
}

/// A marker of a part that a reader skips.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MarkerProblem {
    /// The marker is malformed.
    Malformed(MalformedMarker),
    /// The marker repeats the ID of an earlier marker of the part, and only
    /// the first copy is kept.
    Duplicate(Uuid),
}

impl fmt::Display for MarkerProblem {
    /// Says what is wrong as a sentence naming the marker, such as "Marker
    /// number 3: its `class` is missing".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(marker) => marker.fmt(f),
            Self::Duplicate(id) => {
                write!(f, "Marker {id}: an earlier marker of the part has its ID")
            }
        }
    }
}

/// A malformed marker: which marker it is, and what is wrong with it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MalformedMarker {
    /// The marker.
    pub marker: MarkerName,
    /// What is wrong with it.
    pub fault: MarkerFault,
}

impl fmt::Display for MalformedMarker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        capitalized(f, format_args!("{}: {}", self.marker, self.fault))
    }
}

/// A marker, as a problem names it: by its ID when it has one a reader can
/// read, and otherwise by its place in the `markers` of the part, from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarkerName {
    /// The marker of this ID.
    Id(Uuid),
    /// The marker at this place in `markers`, from 0.
    Place(usize),
}

impl fmt::Display for MarkerName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Id(id) => write!(f, "marker {id}"),
            Self::Place(place) => write!(f, "marker number {}", number(*place)),
        }
    }
}

/// What is wrong with a malformed marker.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MarkerFault {
    /// The marker isn't a JSON object.
    NotObject,
    /// A field of the marker is missing, or holds the wrong thing.
    Field(BadField),
    /// The `range` of the marker holds no voxel, since `max` isn't above `min`
    /// on some axis.
    EmptyRange { min: IVec3, max: IVec3 },
    /// The marker has several of the locations a reader knows, which it
    /// names in the order `voxel`, `range`, `point`.
    SeveralLocations(Vec<&'static str>),
}

impl fmt::Display for MarkerFault {
    /// Says what is wrong as a clause, such as "its `class` is missing",
    /// which goes after the name of the marker.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotObject => f.write_str("it isn't a JSON object"),
            Self::Field(field) => field.fmt(f),
            Self::EmptyRange { min, max } => {
                let empty = max.cmple(*min);
                let axis = [(empty.x, "x"), (empty.y, "y"), (empty.z, "z")]
                    .into_iter()
                    .find_map(|(empty, axis)| empty.then_some(axis))
                    .unwrap_or("any axis");
                write!(
                    f,
                    "its `range` is empty, since `max` isn't above `min` on {axis}"
                )
            }
            Self::SeveralLocations(keys) => {
                let keys: Vec<String> =
                    keys.iter().map(|key| format!("`{key}`")).collect();
                write!(f, "it has several locations: {}", keys.join(" and "))
            }
        }
    }
}

/// What keeps a markers part from decoding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MarkersPartError {
    /// The part isn't JSON.
    NotJson(JsonError),
    /// `markers` is missing, or isn't an array.
    Field(BadField),
}

impl fmt::Display for MarkersPartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotJson(error) => write!(f, "The markers part {error}"),
            Self::Field(field) => write!(f, "The markers part: {field}"),
        }
    }
}

/// Reads a markers part: see [`MarkersPart::parse`].
pub fn parse(bytes: &[u8]) -> Result<MarkersPart, MarkersPartError> {
    MarkersPart::parse(bytes)
}

/// Reads one marker, or says what is wrong with it.
fn marker(entry: &Value) -> Result<MarkerRecord, MarkerFault> {
    let record = entry.as_object().ok_or(MarkerFault::NotObject)?;
    let field = |key, expected, read: fn(&Value) -> bool| {
        let value = record.get(key);
        match value.is_some_and(read) {
            true => Ok(()),
            false => Err(MarkerFault::Field(BadField::new(key, expected, value))),
        }
    };
    field("id", Expected::Uuid, |id| {
        id.as_str().and_then(lowercase_uuid).is_some()
    })?;
    let id = lowercase_uuid(record["id"].as_str().unwrap()).unwrap();
    field("class", Expected::String, Value::is_string)?;
    let class = record["class"].as_str().unwrap().to_owned();
    let known: Vec<&'static str> = LOCATION_KEYS
        .into_iter()
        .filter(|key| record.contains_key(*key))
        .collect();
    let rotation = match record.get("rotation") {
        None => None,
        Some(rotation) => Some(DQuat::from_array(numbers::<4>(rotation).ok_or_else(
            || {
                MarkerFault::Field(BadField::new(
                    "rotation",
                    Expected::FourFiniteNumbers,
                    Some(rotation),
                ))
            },
        )?)),
    };
    let location = match known.as_slice() {
        [] => MarkerLocation::Unknown,
        ["voxel"] => {
            let voxel = &record["voxel"];
            MarkerLocation::Voxel(integers(voxel).ok_or_else(|| {
                MarkerFault::Field(BadField::new(
                    "voxel",
                    Expected::ThreeIntegers,
                    Some(voxel),
                ))
            })?)
        }
        ["range"] => MarkerLocation::Range(range(&record["range"])?),
        ["point"] => {
            let point = &record["point"];
            MarkerLocation::Point(DVec3::from_array(numbers::<3>(point).ok_or_else(
                || {
                    MarkerFault::Field(BadField::new(
                        "point",
                        Expected::ThreeFiniteNumbers,
                        Some(point),
                    ))
                },
            )?))
        }
        _ => return Err(MarkerFault::SeveralLocations(known)),
    };
    let range_other = match location {
        MarkerLocation::Range(_) => {
            others(record["range"].as_object().unwrap(), &["min", "max"])
        }
        _ => Map::new(),
    };
    Ok(MarkerRecord {
        id,
        class,
        location,
        rotation,
        range_other,
        other: others(record, &MARKER_FIELDS),
    })
}

/// Reads the UUID `text` names, if it is written hyphenated and lowercase,
/// the one form the format allows. `Uuid` itself also reads uppercase and
/// other forms.
fn lowercase_uuid(text: &str) -> Option<Uuid> {
    let id = Uuid::try_parse(text).ok()?;
    (id.hyphenated().to_string() == text).then_some(id)
}

/// Reads the `N` finite numbers of the array `value`.
fn numbers<const N: usize>(value: &Value) -> Option<[f64; N]> {
    let array = value.as_array().filter(|array| array.len() == N)?;
    let mut numbers = [0.0; N];
    for (number, value) in numbers.iter_mut().zip(array) {
        *number = value.as_f64()?;
        if !number.is_finite() {
            return None;
        }
    }
    Some(numbers)
}

/// Reads the position of the array `value` of three integers, each fitting
/// an `i32`.
fn integers(value: &Value) -> Option<IVec3> {
    let array = value.as_array().filter(|array| array.len() == 3)?;
    let axis = |i: usize| array[i].as_i64().and_then(|axis| i32::try_from(axis).ok());
    Some(IVec3::new(axis(0)?, axis(1)?, axis(2)?))
}

/// Reads the range of a `range` location, which must hold at least one
/// voxel.
fn range(value: &Value) -> Result<VoxelRange, MarkerFault> {
    if !value.is_object() {
        let field = BadField::new("range", Expected::Object, Some(value));
        return Err(MarkerFault::Field(field));
    }
    let corner = |key: &str, name: &'static str| {
        let corner = value.get(key);
        corner.and_then(integers).ok_or_else(|| {
            MarkerFault::Field(BadField::new(name, Expected::ThreeIntegers, corner))
        })
    };
    let (min, max) = (corner("min", "range.min")?, corner("max", "range.max")?);
    if max.cmple(min).any() {
        return Err(MarkerFault::EmptyRange { min, max });
    }
    Ok(VoxelRange::new(min, max))
}
