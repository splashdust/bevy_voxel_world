//! The markers a loaded world file holds
//!
//! This module holds [`WorldFileMarker`], the public view of one marker, and
//! [`MarkerStore`], the markers a loaded world file holds for the handle to
//! search: every marker of its unkeyed markers sections, and every marker
//! of a delivered region part that hasn't left.
//!
//! A region-keyed section puts a copy of a marker in the part of every region
//! the marker overlaps, so the store keeps one copy per ID, the first to
//! arrive, and counts the parts holding it. The marker leaves once the last
//! of them leaves. Any other marker with an ID the store holds already is a
//! duplicate, and is skipped.
//!
//! At a reload, the store replaces parts rather than letting go of them and
//! taking in the new ones, so that it can compare their markers by ID. A
//! marker the new revision holds alike then sends nothing, and only the
//! markers that changed leave and arrive again. A changed marker that spans
//! several regions has copies in old parts and new parts at once, until
//! every new part lands. So a newer copy replaces an older one, rather than
//! being reported as a copy that differs.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bevy::asset::uuid::Uuid;
use bevy::math::{IVec3, Quat, Vec3};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::format::markers::{self, MarkerProblem, MarkerRecord, MarkersPart};
use super::format::part_index::{PartKey, RegionKey};
use super::ContentProblem;
use crate::prelude::VoxelRange;

/// Where a marker is, in the level-0 voxel coordinates of its grid.
///
/// A location never changes how it is read, so a world file with a newer
/// shape of location gives that shape a new name. A marker whose location
/// this version of the crate doesn't know is [`Unknown`](Self::Unknown).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MarkerLocation {
    /// The one voxel at this position.
    Voxel(IVec3),
    /// The voxels of this range, which is never empty.
    Range(VoxelRange),
    /// A point in space. The voxel at `[x, y, z]` spans `x` to `x + 1` on
    /// the x axis, and so on.
    Point {
        /// Where the point is.
        pos: Vec3,
        /// The orientation the file gives the point, as it wrote the
        /// quaternion, or `None` for no rotation.
        rotation: Option<Quat>,
    },
    /// A location this version of the crate doesn't know, such as one
    /// written by a newer editor. The marker has no place in the world, so
    /// no search by range finds it.
    Unknown,
}

impl MarkerLocation {
    /// Reads the location of `record` as BVW holds it, narrowing a point and
    /// its rotation to `f32`. Returns the field holding a finite number too
    /// large for an `f32`, if one does: `point` or `rotation`.
    fn of(record: &MarkerRecord) -> Result<Self, &'static str> {
        let rotation = match record.rotation() {
            None => None,
            Some(rotation) => {
                let rotation = rotation.as_quat();
                if !rotation.is_finite() {
                    return Err("rotation");
                }
                Some(rotation)
            }
        };
        Ok(match record.location() {
            markers::MarkerLocation::Voxel(voxel) => Self::Voxel(voxel),
            markers::MarkerLocation::Range(range) => {
                Self::Range(VoxelRange::new(range.min, range.max))
            }
            markers::MarkerLocation::Point(point) => {
                let pos = point.as_vec3();
                if !pos.is_finite() {
                    return Err("point");
                }
                Self::Point { pos, rotation }
            }
            _ => Self::Unknown,
        })
    }
}

/// A marker of a world file: something an author placed in the world, such
/// as a spawn point, a chest or a trigger, with a class saying what sort of
/// thing it is. Cloning it is cheap.
///
/// The world file keeps a marker and hands it back, but never reads its
/// class or its fields, which are for the game.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldFileMarker(Arc<Marker>);

/// A marker as read, with its location and fields as BVW gives them.
#[derive(Debug, PartialEq)]
struct Marker {
    record: MarkerRecord,
    location: MarkerLocation,
    /// The namespaced fields of the marker, which belong to the game.
    fields: Map<String, Value>,
}

impl WorldFileMarker {
    /// The marker `record`, or the field holding a finite number too large
    /// for an `f32`, if one does.
    pub(crate) fn new(record: MarkerRecord) -> Result<Self, &'static str> {
        let location = MarkerLocation::of(&record)?;
        let fields = record.namespaced_fields();
        Ok(Self(Arc::new(Marker {
            record,
            location,
            fields,
        })))
    }

    /// Returns the record of the marker, as read.
    pub(crate) fn record(&self) -> &MarkerRecord {
        &self.0.record
    }

    /// Returns the ID of the marker. It never names another marker, and a
    /// marker keeps its ID when an editor moves or changes it, so a game can
    /// store the ID to remember, for example, that a chest was opened.
    pub fn id(&self) -> Uuid {
        self.0.record.id()
    }

    /// Returns what sort of thing the marker is, such as `"spawn"` or
    /// `"chest"`. Many markers share a class.
    pub fn class(&self) -> &str {
        self.0.record.class()
    }

    /// Returns where the marker is, in the level-0 voxel coordinates of the
    /// world.
    pub fn location(&self) -> MarkerLocation {
        self.0.location
    }

    /// Returns the namespaced fields of the marker, such as `"mygame:loot"`.
    ///
    /// These are user data, which the world file keeps for the game and
    /// never reads.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.0.fields
    }

    /// Returns the namespaced field `key` of the marker, read as a `T`, or
    /// `None` when the marker has no such field.
    ///
    /// ```no_run
    /// # use bevy_voxel_world::world_file::WorldFileMarker;
    /// # fn loot(chest: &WorldFileMarker) -> Vec<String> {
    /// chest
    ///     .field::<Vec<String>>("mygame:loot")
    ///     .and_then(Result::ok)
    ///     .unwrap_or_default()
    /// # }
    /// ```
    pub fn field<T: DeserializeOwned>(
        &self,
        key: &str,
    ) -> Option<Result<T, serde_json::Error>> {
        self.0.fields.get(key).map(T::deserialize)
    }

    /// Returns whether the location of the marker shares a voxel with
    /// `range`, or for a point, lies within it. A marker of unknown location
    /// is never in a range.
    fn is_in(&self, range: VoxelRange) -> bool {
        match self.location() {
            MarkerLocation::Voxel(voxel) => range.contains(voxel),
            MarkerLocation::Range(location) => {
                location.min.cmplt(range.max).all() && range.min.cmplt(location.max).all()
            }
            MarkerLocation::Point { pos, .. } => {
                pos.cmpge(range.min.as_vec3()).all()
                    && pos.cmplt(range.max.as_vec3()).all()
            }
            MarkerLocation::Unknown => false,
        }
    }
}

/// The markers a loaded world file holds.
#[derive(Default)]
pub(crate) struct MarkerStore {
    held: HashMap<Uuid, Held>,
    /// The IDs each part holds, its first copies and its later ones, by
    /// section and region key, or `None` for the one part of an unkeyed
    /// section.
    by_part: HashMap<(u64, Option<RegionKey>), Vec<Uuid>>,
    /// How many times the file swapped to a new revision.
    swaps: u64,
}

/// One marker the store holds.
struct Held {
    marker: WorldFileMarker,
    /// The section the marker came from.
    section: u64,
    /// Whether the marker came from a region part, rather than from the part
    /// of an unkeyed section.
    keyed: bool,
    /// How many parts hold a copy of the marker.
    parts: usize,
    /// The value of [`MarkerStore::swaps`] when the copy held arrived.
    arrived_after_swaps: u64,
}

/// What a change to the parts of a store sends to the game.
#[derive(Default)]
pub(crate) struct MarkerChanges {
    pub arrived: Vec<WorldFileMarker>,
    pub left: Vec<Uuid>,
    /// Each problem found, with the section of its part.
    pub problems: Vec<(u64, ContentProblem)>,
}

impl MarkerStore {
    /// Notes that the file swapped to a new revision.
    ///
    /// A region part that arrives from then on may hold a newer copy of a
    /// marker that parts of the old revision still hold. That copy replaces
    /// the one held, and the marker leaves and arrives again, rather than
    /// being reported as a copy that differs.
    pub fn revise(&mut self) {
        self.swaps += 1;
    }

    /// Takes in the markers of `part`, the unkeyed part of section `section`
    /// for a `key` of `None`, or its region part at `key`, and returns what
    /// the game hears of them.
    ///
    /// The problems are the markers the part skipped, the duplicates of
    /// markers held already, and the copies that differ from the copy held.
    pub fn arrive(
        &mut self,
        section: u64,
        key: Option<RegionKey>,
        part: &MarkersPart,
    ) -> MarkerChanges {
        let mut changes = MarkerChanges::default();
        self.take_in(section, key, part, &mut changes);
        changes
    }

    /// Lets go of the parts `gone`, takes in the parts `new` in their place,
    /// and returns what the game hears of the change.
    ///
    /// The markers are compared by ID:
    ///
    /// - a marker that only `gone` held leaves;
    /// - a marker that only `new` holds arrives;
    /// - a marker that `new` holds with other content leaves and arrives
    ///   again;
    /// - a marker that `new` holds alike sends nothing.
    pub fn replace(
        &mut self,
        gone: &[(u64, Option<RegionKey>)],
        new: &[(u64, Option<RegionKey>, &MarkersPart)],
        replacing: impl Iterator<Item = (u64, RegionKey)>,
    ) -> MarkerChanges {
        let mut taken: HashMap<Uuid, WorldFileMarker> = HashMap::new();
        for &(section, key) in gone {
            taken.extend(self.let_go(section, key));
        }
        // The new revision may move a marker into an unkeyed part while
        // its old region still awaits a replacement. Withdraw only those
        // copies now. Other markers in the region stay until its part lands.
        let mut replacing = replacing.peekable();
        if !new.is_empty() && replacing.peek().is_some() {
            let incoming: HashSet<_> = new
                .iter()
                .flat_map(|(_, _, part)| part.markers())
                .map(MarkerRecord::id)
                .collect();
            let mut moved = Vec::new();
            for (section, region) in replacing {
                if let Some(ids) = self.by_part.get_mut(&(section, Some(region))) {
                    moved.extend(ids.extract_if(.., |id| incoming.contains(id)));
                }
            }
            taken.extend(self.release(moved));
        }
        let mut changes = MarkerChanges::default();
        let mut arrived = MarkerChanges::default();
        for &(section, key, part) in new {
            self.take_in(section, key, part, &mut arrived);
        }
        changes.problems = arrived.problems;
        changes.left = arrived.left;
        for marker in arrived.arrived {
            match taken.remove(&marker.id()) {
                Some(old) if old == marker => {}
                Some(_) => {
                    changes.left.push(marker.id());
                    changes.arrived.push(marker);
                }
                None => changes.arrived.push(marker),
            }
        }
        changes.left.extend(taken.into_keys());
        changes
    }

    /// Lets go of the region part of section `section` at `key`, and returns
    /// the IDs of the markers that leave with it: those no other part holds.
    pub fn leave(&mut self, section: u64, key: RegionKey) -> Vec<Uuid> {
        self.let_go(section, Some(key))
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Lets go of the part of section `section` at `key`, and returns the
    /// markers no other part holds, which the store no longer holds either.
    fn let_go(
        &mut self,
        section: u64,
        key: Option<RegionKey>,
    ) -> Vec<(Uuid, WorldFileMarker)> {
        let ids = self.by_part.remove(&(section, key)).unwrap_or_default();
        self.release(ids)
    }

    /// Drops one copy for every ID and returns markers whose last copy left.
    fn release(&mut self, ids: Vec<Uuid>) -> Vec<(Uuid, WorldFileMarker)> {
        let mut left = Vec::new();
        for id in ids {
            let Some(held) = self.held.get_mut(&id) else {
                continue;
            };
            held.parts -= 1;
            if held.parts == 0 {
                let held = self.held.remove(&id).unwrap();
                left.push((id, held.marker));
            }
        }
        left
    }

    /// Takes in the markers of a part, as [`arrive`](Self::arrive) says, and
    /// adds what the game hears of them to `changes`.
    ///
    /// A region-keyed section puts a copy of a marker in every region part
    /// the marker overlaps, so a copy in another part of the same section
    /// counts that part. When the copy held arrived before the last swap and
    /// differs, the marker changed in the new revision, so the new copy
    /// replaces it, and the marker leaves and arrives again.
    fn take_in(
        &mut self,
        section: u64,
        key: Option<RegionKey>,
        part: &MarkersPart,
        changes: &mut MarkerChanges,
    ) {
        let part_key = key.map_or(PartKey::Unkeyed, PartKey::Region);
        for problem in part.problems() {
            let problem = match problem {
                MarkerProblem::Malformed(marker) => ContentProblem::MalformedMarker {
                    key: part_key.clone(),
                    marker: marker.clone(),
                },
                MarkerProblem::Duplicate(id) => ContentProblem::DuplicateMarker {
                    key: part_key.clone(),
                    id: *id,
                },
            };
            changes.problems.push((section, problem));
        }
        let swaps = self.swaps;
        for record in part.markers() {
            let id = record.id();
            let marker = match WorldFileMarker::new(record.clone()) {
                Ok(marker) => marker,
                Err(field) => {
                    let key = part_key.clone();
                    let problem = ContentProblem::MarkerTooLarge { key, id, field };
                    changes.problems.push((section, problem));
                    continue;
                }
            };
            match self.held.get_mut(&id) {
                None => {
                    changes.arrived.push(marker.clone());
                    self.held.insert(
                        id,
                        Held {
                            marker,
                            section,
                            keyed: key.is_some(),
                            parts: 1,
                            arrived_after_swaps: swaps,
                        },
                    );
                }
                Some(held) if held.section == section && held.keyed && key.is_some() => {
                    held.parts += 1;
                    // The copies are compared whole, the fields a reader
                    // doesn't read included.
                    if held.marker.record() == record {
                        held.arrived_after_swaps = swaps;
                    } else if held.arrived_after_swaps < swaps {
                        held.marker = marker;
                        held.arrived_after_swaps = swaps;
                        changes.left.push(id);
                        changes.arrived.push(held.marker.clone());
                    } else {
                        let problem = ContentProblem::MismatchedMarkerCopies { id };
                        changes.problems.push((section, problem));
                    }
                }
                Some(_) => {
                    let problem = ContentProblem::DuplicateMarker {
                        key: part_key.clone(),
                        id,
                    };
                    changes.problems.push((section, problem));
                    continue;
                }
            }
            self.by_part.entry((section, key)).or_default().push(id);
        }
    }

    /// Returns the marker of ID `id`, if the store holds it.
    pub fn get(&self, id: Uuid) -> Option<WorldFileMarker> {
        self.held.get(&id).map(|held| held.marker.clone())
    }

    /// Returns the markers held that `keep` keeps.
    pub fn filter(
        &self,
        keep: impl Fn(&WorldFileMarker) -> bool,
    ) -> Vec<WorldFileMarker> {
        self.held
            .values()
            .map(|held| &held.marker)
            .filter(|marker| keep(marker))
            .cloned()
            .collect()
    }

    /// Returns the markers held whose location is in `range`.
    pub fn in_range(&self, range: VoxelRange) -> Vec<WorldFileMarker> {
        self.filter(|marker| marker.is_in(range))
    }
}
