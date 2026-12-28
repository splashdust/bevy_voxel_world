//! Delivering region parts by the streaming reach
//!
//! This module holds [`Delivery`], which decides when each region part of a
//! delivered section arrives and leaves, and each part keyed by region of
//! columns, which covers its columns at every height. A part arrives once
//! the streaming reach of some world first reaches its region, or its region
//! of columns, at the level of the part or a finer one. It leaves once
//! [`StreamingReach::still_reaches`] says that no world holds it any more.
//! Only the distance from the cameras counts, so a part stays when a camera
//! turns round, and its arrival never waits for a chunk.
//!
//! A part goes through three states:
//!
//! 1. out of reach, where nothing is fetched for it;
//! 2. wanted, once the reach covers its region, while its object is fetched;
//! 3. delivered, once its object landed while the part was still wanted.
//!
//! A wanted part that leaves the reach before its object lands is out again,
//! so the object is dropped when it lands, and never delivered.
//!
//! At a reload, [`Delivery::revise`] follows the parts of the new revision.
//! A delivered part whose object changed is replacing: the game keeps what
//! the old object gave it while the new object is fetched. Once the new
//! object lands, the loader hands the owner the difference. A delivered part
//! that the new revision no longer lists leaves at once.
//!
//! Parts are fetched by their object reference and compression, so identical parts, such
//! as two regions holding only copies of one big marker, are fetched once.
//! The decoded content of an object stays while a delivered part holds it,
//! so another part with the same object arrives with no fetch.
//!
//! What a part holds depends on the kind of its section, which the
//! [`Payload`] says. The loader hands each arrival and leaving to the owner
//! of that kind: the markers of a `bvw:markers` part go to the marker store,
//! and the game gets the bytes of each part of its own kinds.
//!
//! Each section is followed by the reaches of the worlds that want its kind,
//! so a world that opted out of markers, or never asked for a kind of the
//! game, brings none of its parts.
//!
//! Only markers stay decoded while their parts are delivered. A part of a
//! kind of the game hands its bytes to the game, and nothing of them is
//! kept, so a second part with the same object is fetched again.

use std::collections::HashMap;
use std::sync::Arc;

use super::format::geometry;
use super::format::manifest::SectionEntry;
use super::format::markers::{self, MarkersPart};
use super::format::part_index::{ColumnsKey, PartKey, RegionKey};
use super::format::{Compression, FormatError, ObjectRef};
use super::handle::SectionPart;
use crate::prelude::{StreamingReach, VoxelRange};

/// The decoded content of a delivered part.
#[derive(Clone)]
pub(crate) enum Payload {
    /// The markers of a part of a `bvw:markers` section.
    Markers(Arc<MarkersPart>),
    /// The bytes of a part of a kind of the game, checked and decompressed.
    Bytes(Arc<[u8]>),
}

/// What the parts of a delivered section decode to, which tells apart the
/// fetches of two sections that hold one object as different content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PayloadKind {
    Markers,
    Bytes,
}

/// The longest a markers part can be once decompressed, which bounds a
/// corrupt one.
pub(super) const MARKERS_LIMIT: usize = 1 << 26;

/// The longest a part of a kind of the game can be once decompressed, which
/// bounds a corrupt one.
pub(super) const OWNED_LIMIT: usize = 1 << 30;

impl PayloadKind {
    /// Returns what the delivered parts of `section` decode to: markers for a
    /// markers section, and bytes for a section of a kind of the game.
    pub fn of(section: &SectionEntry) -> Self {
        if section.kind() == markers::KIND {
            Self::Markers
        } else {
            Self::Bytes
        }
    }

    /// Returns whether the parts decode to markers.
    pub fn is_markers(self) -> bool {
        self == Self::Markers
    }

    /// Returns the longest a part can be once decompressed.
    pub fn limit(self) -> usize {
        match self {
            Self::Markers => MARKERS_LIMIT,
            Self::Bytes => OWNED_LIMIT,
        }
    }

    /// Decodes `bytes`, a part checked and decompressed, into its payload.
    /// A markers part is parsed, and the bytes of any other part are kept as
    /// they are.
    pub fn decode(self, bytes: Vec<u8>) -> Result<Payload, FormatError> {
        Ok(match self {
            Self::Markers => Payload::Markers(Arc::new(markers::parse(&bytes)?)),
            Self::Bytes => Payload::Bytes(bytes.into()),
        })
    }
}

impl Payload {
    pub fn kind(&self) -> PayloadKind {
        match self {
            Self::Markers(_) => PayloadKind::Markers,
            Self::Bytes(_) => PayloadKind::Bytes,
        }
    }
}

/// The inputs to checking and decompressing a part. Two sections can
/// interpret the very same stored bytes with different compressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PartObject {
    pub object: ObjectRef,
    pub compression: Compression,
}

impl PartObject {
    pub fn of(section: &SectionEntry, object: ObjectRef) -> Self {
        Self {
            object,
            compression: compression_of(section),
        }
    }
}

/// Returns the compression of a section this reader can use.
pub(super) fn compression_of(section: &SectionEntry) -> Compression {
    Compression::named(section.compression())
        .expect("a usable section has a compression this reader knows")
}

/// A part and the kind of content it decodes to.
pub(super) type DeliveredObject = (PayloadKind, PartObject);

/// The key of a delivered part, which places it on the grid: a region, or a
/// region of columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PlacedKey {
    Region(RegionKey),
    Columns(ColumnsKey),
}

impl PlacedKey {
    /// Returns the placed key of the part key `key`, or `None` for the key of
    /// an unkeyed part or a name, which has no place on the grid.
    pub fn of(key: &PartKey) -> Option<Self> {
        match key {
            PartKey::Region(key) => Some(Self::Region(*key)),
            PartKey::Columns(key) => Some(Self::Columns(*key)),
            PartKey::Unkeyed | PartKey::Name(_) => None,
        }
    }

    /// Returns the key as the key of its part.
    pub fn part_key(self) -> PartKey {
        match self {
            Self::Region(key) => PartKey::Region(key),
            Self::Columns(key) => PartKey::Columns(key),
        }
    }

    /// Returns the region key of a part of a markers section, which is
    /// always keyed by region.
    pub fn markers_region(self) -> RegionKey {
        match self {
            Self::Region(key) => key,
            Self::Columns(_) => unreachable!("a markers section is keyed by region"),
        }
    }

    /// Returns the LOD level of the key.
    fn level(self) -> u8 {
        match self {
            Self::Region(key) => key.level,
            Self::Columns(key) => key.level,
        }
    }

    /// Returns the voxels the key covers, for level-0 regions of edge
    /// `region_edge`.
    fn range(self, region_edge: u32) -> VoxelRange {
        match self {
            Self::Region(key) => region_range(key, region_edge),
            Self::Columns(key) => columns_range(key, region_edge),
        }
    }
}

/// The parts of the delivered sections of a loaded file, keyed by region or
/// by region of columns, and where each part is in its delivery.
#[derive(Default)]
pub(crate) struct Delivery {
    /// The sections in the order of the manifest.
    sections: Vec<DeliveredSection>,
    /// The objects that just landed and the markers of delivered parts.
    decoded: HashMap<DeliveredObject, Payload>,
}

struct DeliveredSection {
    id: u64,
    /// The kind of the section, which the reaches that follow it want.
    kind: String,
    payload: PayloadKind,
    /// The parts in the order of the part index.
    parts: Vec<DeliveredPart>,
}

struct DeliveredPart {
    key: PlacedKey,
    object: PartObject,
    /// The voxels the region, or the region of columns, of the part covers.
    range: VoxelRange,
    state: PartState,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartState {
    Out,
    Wanted,
    Delivered,
    /// Delivered with the object of an older revision, while the object the
    /// part lists now is fetched.
    Replacing,
}

/// A part of a delivered section, as the section ID and its key.
pub(crate) type DeliveredKey = (u64, PlacedKey);

/// What a frame of [`Delivery::follow`] changed.
#[derive(Default)]
pub(crate) struct Followed {
    /// The parts that arrived from content decoded already.
    pub arrived: Vec<(DeliveredKey, Payload)>,
    /// The replacing parts whose new content was decoded already.
    pub replaced: Vec<(DeliveredKey, Payload)>,
    /// The parts that left, each with what its section decodes to.
    pub left: Vec<(DeliveredKey, PayloadKind)>,
    /// The objects of the wanted parts that aren't decoded, nearest a camera
    /// first, each once, with the section of the first part wanting it.
    pub waiting: Vec<(u64, PlacedKey, PartObject)>,
}

impl Delivery {
    /// Adds the section `entry` with `parts`, the parts its part
    /// index lists, each out of reach. `region_edge` is the edge of a level-0
    /// region in voxels. Only parts keyed by region or by region of columns
    /// are delivered.
    pub fn add_section(
        &mut self,
        entry: &SectionEntry,
        parts: &[SectionPart],
        region_edge: u32,
    ) {
        let parts = parts
            .iter()
            .filter_map(|part| {
                let key = PlacedKey::of(&part.key)?;
                Some(DeliveredPart {
                    key,
                    object: PartObject::of(entry, part.object),
                    range: key.range(region_edge),
                    state: PartState::Out,
                })
            })
            .collect();
        self.sections.push(DeliveredSection {
            id: entry.id(),
            kind: entry.kind().to_owned(),
            payload: PayloadKind::of(entry),
            parts,
        });
    }

    /// Moves each part along its delivery by `reaches`, the streaming reach
    /// of each world with the kinds the world wants delivered. A section
    /// follows only the reaches of the worlds that want its kind.
    ///
    /// With `everywhere`, as for a resident file, every part counts as
    /// reached and never leaves, whatever the reaches say.
    ///
    /// The waiting objects are in order of the distance from the nearest
    /// camera to their region, and in the order of the manifest and the part
    /// indexes where no camera gives a distance.
    ///
    /// The cost grows with the listed parts times the cameras of every reach.
    pub fn follow(
        &mut self,
        reaches: &[(StreamingReach, Vec<String>)],
        everywhere: bool,
    ) -> Followed {
        let mut followed = Followed::default();
        let mut waiting = Vec::new();
        for section in &mut self.sections {
            let reaches: Vec<&StreamingReach> = reaches
                .iter()
                .filter(|(_, kinds)| kinds.contains(&section.kind))
                .map(|(reach, _)| reach)
                .collect();
            for part in &mut section.parts {
                let key = (section.id, part.key);
                let stays = |part: &DeliveredPart| {
                    everywhere
                        || reaches.iter().any(|reach| {
                            reach.still_reaches(part.range, part.key.level())
                        })
                };
                match part.state {
                    PartState::Out => {
                        let reached = everywhere
                            || reaches.iter().any(|reach| {
                                reach
                                    .finest_level_in(part.range)
                                    .is_some_and(|level| level <= part.key.level())
                            });
                        if !reached {
                            continue;
                        }
                        part.state = PartState::Wanted;
                    }
                    PartState::Wanted if !stays(part) => part.state = PartState::Out,
                    PartState::Delivered | PartState::Replacing if !stays(part) => {
                        part.state = PartState::Out;
                        followed.left.push((key, section.payload));
                    }
                    PartState::Wanted | PartState::Replacing | PartState::Delivered => {}
                }
                if part.wants() {
                    if let Some(payload) =
                        self.decoded.get(&(section.payload, part.object))
                    {
                        let deliveries = if part.state == PartState::Replacing {
                            &mut followed.replaced
                        } else {
                            &mut followed.arrived
                        };
                        part.state = PartState::Delivered;
                        deliveries.push((key, payload.clone()));
                        continue;
                    }
                    let distance = reaches
                        .iter()
                        .filter_map(|reach| reach.distance_to(part.range))
                        .reduce(f32::min)
                        .unwrap_or(f32::INFINITY);
                    waiting.push((
                        distance,
                        section.id,
                        section.payload,
                        part.key,
                        part.object,
                    ));
                }
            }
        }
        // A stable sort keeps the order of the index among equal distances.
        waiting.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut seen = std::collections::HashSet::new();
        followed.waiting = waiting
            .into_iter()
            .filter(|(_, _, payload, _, object)| seen.insert((*payload, *object)))
            .map(|(_, section, _, key, object)| (section, key, object))
            .collect();
        let held: std::collections::HashSet<DeliveredObject> = self
            .sections
            .iter()
            .flat_map(|section| {
                section
                    .parts
                    .iter()
                    .filter(|part| part.state == PartState::Delivered)
                    .map(|part| (section.payload, part.object))
            })
            .collect();
        self.decoded
            .retain(|object, _| object.0.is_markers() && held.contains(object));
        followed
    }

    /// Returns whether every part is delivered, but for those whose object
    /// `failed` says failed for good.
    pub fn is_complete(&self, failed: impl Fn(DeliveredObject) -> bool) -> bool {
        self.sections.iter().all(|section| {
            section.parts.iter().all(|part| {
                part.state == PartState::Delivered
                    || failed((section.payload, part.object))
            })
        })
    }

    /// Returns whether a part wanting the object `object` is still wanted.
    pub fn wants(&self, object: DeliveredObject) -> bool {
        self.sections
            .iter()
            .filter(|section| section.payload == object.0)
            .flat_map(|section| &section.parts)
            .any(|part| part.wants() && part.object == object.1)
    }

    /// Keeps the decoded object until [`follow`](Self::follow) checks the
    /// current reach. The previous frame may have wanted a part that just left.
    pub fn land(&mut self, object: PartObject, payload: Payload) {
        self.decoded.insert((payload.kind(), object), payload);
    }

    /// Follows the parts of `new`, the sections of a new revision, each part
    /// out of reach, in place of the parts of the revision before. Returns
    /// the parts that leave at once.
    ///
    /// A part of `new` takes the state of the part at the same key of the
    /// same section before, when that section was of the same kind:
    ///
    /// - a delivered part whose object is unchanged stays delivered;
    /// - a delivered part whose object changed is replacing;
    /// - a replacing part goes on replacing, and a wanted part stays wanted.
    ///
    /// A delivered or replacing part that `new` doesn't list leaves. The
    /// decoded content carries over for parts with matching compression.
    pub fn revise(&mut self, mut new: Delivery) -> Vec<(DeliveredKey, PayloadKind)> {
        let mut old: HashMap<DeliveredKey, (PayloadKind, &str, PartObject, PartState)> =
            HashMap::new();
        for section in &self.sections {
            for part in &section.parts {
                old.insert(
                    (section.id, part.key),
                    (section.payload, &section.kind, part.object, part.state),
                );
            }
        }
        for section in &mut new.sections {
            for part in &mut section.parts {
                let Some((payload, kind, object, state)) =
                    old.remove(&(section.id, part.key))
                else {
                    continue;
                };
                if payload != section.payload || kind != section.kind {
                    old.insert((section.id, part.key), (payload, kind, object, state));
                    continue;
                }
                part.state = match state {
                    PartState::Delivered if object == part.object => PartState::Delivered,
                    PartState::Delivered | PartState::Replacing => PartState::Replacing,
                    state => state,
                };
            }
        }
        let left = old
            .into_iter()
            .filter(|(_, (_, _, _, state))| {
                matches!(state, PartState::Delivered | PartState::Replacing)
            })
            .map(|(key, (payload, ..))| (key, payload))
            .collect();
        new.decoded = std::mem::take(&mut self.decoded);
        *self = new;
        left
    }

    /// Region parts whose old markers are still held until a replacement lands.
    pub fn replacing_markers(&self) -> impl Iterator<Item = (u64, RegionKey)> + '_ {
        self.sections
            .iter()
            .filter(|section| section.payload.is_markers())
            .flat_map(|section| {
                section
                    .parts
                    .iter()
                    .filter(|part| part.state == PartState::Replacing)
                    .map(|part| (section.id, part.key.markers_region()))
            })
    }

    /// Lets go of every part, and returns those delivered, or replacing, which
    /// leave.
    pub fn clear(&mut self) -> Vec<(DeliveredKey, PayloadKind)> {
        let left = self
            .sections
            .iter()
            .flat_map(|section| {
                section
                    .parts
                    .iter()
                    .filter(|part| part.holds())
                    .map(|part| ((section.id, part.key), section.payload))
            })
            .collect();
        *self = Delivery::default();
        left
    }
}

impl DeliveredPart {
    /// Returns whether the part waits for its object to be fetched.
    fn wants(&self) -> bool {
        matches!(self.state, PartState::Wanted | PartState::Replacing)
    }

    /// Returns whether the owner holds content of the part.
    fn holds(&self) -> bool {
        matches!(self.state, PartState::Delivered | PartState::Replacing)
    }
}

#[test]
fn a_part_that_lands_in_the_frame_it_leaves_reach_never_arrives() {
    use super::format::fixtures::read_fixture;
    use super::format::manifest::{Manifest, SectionContent};
    use super::format::part_index::RegionIndex;

    let files = read_fixture("markers-streamed");
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let entry = manifest.marker_sections().next().unwrap();
    let SectionContent::Keyed { index, .. } = entry.content() else {
        unreachable!();
    };
    let regions = RegionIndex::parse(&files[&index.index_path()]).unwrap();
    let (key, part) = regions.parts().next().unwrap();
    let mut delivery = Delivery::default();
    let section_part = SectionPart::new(PartKey::Region(key), part);
    delivery.add_section(entry, &[section_part], manifest.region_edge());
    let wanted = delivery.follow(&[], true).waiting;
    assert_eq!(wanted.len(), 1);

    // The loader collects completed fetches before it follows the new reach.
    let markers = PayloadKind::Markers
        .decode(files[&part.part_path()].clone())
        .unwrap();
    delivery.land(wanted[0].2, markers);
    let outside = delivery.follow(&[], false);
    assert!(outside.arrived.is_empty());
    assert!(outside.left.is_empty());
    assert!(outside.waiting.is_empty());
    assert_eq!(delivery.follow(&[], true).waiting, wanted);
}

/// Returns the voxels the region `key` covers, for level-0 regions of edge
/// `region_edge`, as [`geometry`] in the format crate gives them.
pub(crate) fn region_range(key: RegionKey, region_edge: u32) -> VoxelRange {
    let range = geometry::region_range(key, region_edge);
    VoxelRange::new(range.min, range.max)
}

/// Returns the voxels the region of columns `key` covers, at every height,
/// for level-0 regions of edge `region_edge`, as [`geometry`] in the format
/// crate gives them.
pub(crate) fn columns_range(key: ColumnsKey, region_edge: u32) -> VoxelRange {
    let range = geometry::columns_range(key, region_edge);
    VoxelRange::new(range.min, range.max)
}
