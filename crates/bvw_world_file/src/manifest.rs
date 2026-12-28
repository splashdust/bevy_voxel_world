//! The manifest and its section entries
//!
//! This module reads `manifest.json` into a [`Manifest`], a record as the
//! [`edit`](crate::edit) module describes. It parses the JSON into a
//! `serde_json::Value` and walks it, rather than deserialising into typed
//! structs, so that it keeps every field it doesn't read, and so that a
//! reader can name every problem it finds rather than stopping at the first
//! one serde meets.

use std::collections::HashSet;
use std::fmt;
use std::sync::LazyLock;

use serde_json::{Map, Value};

use super::derived::Derivation;
use super::edit::{EditRefusal, other_fields, others};
use super::field::{BadField, Expected, JsonError, MAX_ID_OR_SIZE, capitalized, number};
use super::refusal::{Refusal, RefusalReason, section_refusals};
use super::section_hash;
use super::{ObjectHash, ObjectRef, encode};

/// The newest format version this reader reads.
pub(crate) const FORMAT_VERSION: u64 = 1;

/// The fields of the top level of a manifest that a reader reads.
const MANIFEST_FIELDS: [&str; 5] = [
    "format_version",
    "hash_algorithm",
    "region_edge",
    "writer",
    "sections",
];

/// The fields of a section entry that a reader reads.
const ENTRY_FIELDS: [&str; 10] = [
    "id",
    "kind",
    "encoding",
    "compression",
    "required",
    "part",
    "keys",
    "index",
    "sources",
    "attributes",
];

/// An empty map, which a record lacking an optional object gives.
static EMPTY: LazyLock<Map<String, Value>> = LazyLock::new(Map::new);

/// The manifest of a world file, as read.
///
/// Parsing checks the hash algorithm, which is always `blake3`, so it isn't
/// kept. The `writer` is kept for diagnostics, and whoever writes the
/// manifest names its own: see [`to_bytes`](Self::to_bytes).
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub(crate) format_version: u64,
    pub(crate) region_edge: u32,
    pub(crate) writer: Option<String>,
    pub(crate) sections: Vec<SectionEntry>,
    pub(crate) other: Map<String, Value>,
}

/// One entry of the `sections` of the manifest, as read.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionEntry {
    pub(crate) id: u64,
    pub(crate) hash: ObjectHash,
    pub(crate) kind: String,
    pub(crate) encoding: String,
    pub(crate) compression: String,
    pub(crate) required: bool,
    /// `None` when the entry has no `attributes`, which differs from an
    /// empty object in the section hash.
    pub(crate) attributes: Option<Map<String, Value>>,
    /// `None` when the entry has no `sources`, which differs from an empty
    /// array in the section hash.
    pub(crate) sources: Option<Vec<SectionSource>>,
    pub(crate) derivation: Option<Derivation>,
    pub(crate) content: SectionContent,
    /// The other fields of the `part` or `index` of the entry.
    pub(crate) content_other: Map<String, Value>,
    pub(crate) other: Map<String, Value>,
}

/// Where a section keeps its parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionContent {
    /// One part, with no part index.
    Unkeyed(ObjectRef),
    /// A part index, listing parts under keys of the type `keys` names, such
    /// as [`REGION_KEYS`](crate::part_index::REGION_KEYS). A key type or
    /// layout this reader doesn't know is kept as written.
    Keyed {
        keys: String,
        layout: String,
        index: ObjectRef,
    },
}

impl SectionContent {
    /// Returns whether the parts are keyed by region.
    pub fn is_region_keyed(&self) -> bool {
        matches!(self, Self::Keyed { keys, .. } if keys == crate::part_index::REGION_KEYS)
    }

    /// Returns whether the parts are keyed by name.
    pub fn is_name_keyed(&self) -> bool {
        matches!(self, Self::Keyed { keys, .. } if keys == crate::part_index::NAME_KEYS)
    }

    /// Returns whether the parts are keyed by region of columns.
    pub fn is_columns_keyed(&self) -> bool {
        matches!(self, Self::Keyed { keys, .. } if keys == crate::part_index::COLUMNS_KEYS)
    }
}

/// An item of the `sources` of a derived section: the ID of a section and its
/// section hash at the time the derived section was built.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionSource {
    pub(crate) section: u64,
    pub(crate) hash: ObjectHash,
    pub(crate) other: Map<String, Value>,
}

impl SectionSource {
    /// The source `section`, at its section hash `hash`.
    pub fn new(section: u64, hash: ObjectHash) -> Self {
        Self {
            section,
            hash,
            other: Map::new(),
        }
    }

    /// Returns the ID of the source section.
    pub fn section(&self) -> u64 {
        self.section
    }

    /// Returns the section hash the source had when the derived section was
    /// built.
    pub fn hash(&self) -> ObjectHash {
        self.hash
    }

    other_fields!(other);

    fn to_json(&self) -> Value {
        let mut source = self.other.clone();
        source.insert("section".into(), self.section.into());
        source.insert("hash".into(), self.hash.to_string().into());
        Value::Object(source)
    }
}

impl SectionEntry {
    /// Checks the sizes and IDs supplied by an editor before the manifest
    /// accepts the entry.
    fn check_ids_and_size(&self) -> Result<(), EditRefusal> {
        for id in std::iter::once(self.id)
            .chain(self.sources().iter().map(SectionSource::section))
        {
            if id > MAX_ID_OR_SIZE {
                return Err(EditRefusal::SectionIdTooLarge(id));
            }
        }
        match self.content {
            SectionContent::Unkeyed(part) => part.check_size(),
            SectionContent::Keyed { index, .. } => index.check_size(),
        }
    }

    /// A new section entry, with no attributes, no sources and no other
    /// fields.
    pub fn new(
        id: u64,
        kind: impl Into<String>,
        encoding: impl Into<String>,
        compression: impl Into<String>,
        required: bool,
        content: SectionContent,
    ) -> Self {
        let mut entry = Self {
            id,
            hash: ObjectHash([0; 32]),
            kind: kind.into(),
            encoding: encoding.into(),
            compression: compression.into(),
            required,
            attributes: None,
            sources: None,
            derivation: None,
            content,
            content_other: Map::new(),
            other: Map::new(),
        };
        entry.rehash();
        entry
    }

    /// Returns the ID that names the section.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the section hash, which derived sections record of their
    /// sources.
    pub fn hash(&self) -> ObjectHash {
        self.hash
    }

    /// Returns the kind of the content of the section.
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// Returns the encoding of each part.
    pub fn encoding(&self) -> &str {
        &self.encoding
    }

    /// Returns the name of the compression of each part.
    pub fn compression(&self) -> &str {
        &self.compression
    }

    /// Returns whether the entry says `required: true`. Whether a reader
    /// treats it as required is [`is_required`](Self::is_required).
    pub fn required(&self) -> bool {
        self.required
    }

    /// Returns the attributes of the section, empty when it has none.
    pub fn attributes(&self) -> &Map<String, Value> {
        self.attributes.as_ref().unwrap_or(&EMPTY)
    }

    /// Returns the sections a derived section was built from, empty for a
    /// source section.
    pub fn sources(&self) -> &[SectionSource] {
        self.sources.as_deref().unwrap_or_default()
    }

    /// Returns the role and freshness of a derived section in its manifest,
    /// or `None` for a source section, or for an entry in no manifest.
    pub fn derivation(&self) -> Option<Derivation> {
        self.derivation
    }

    /// Returns where the section keeps its parts.
    pub fn content(&self) -> &SectionContent {
        &self.content
    }

    /// Returns the fields of the `part` or `index` of the entry that a reader
    /// doesn't read.
    pub fn content_other_fields(&self) -> &Map<String, Value> {
        &self.content_other
    }

    other_fields!(other);

    /// Sets whether the entry says `required: true`.
    pub fn set_required(&mut self, required: bool) {
        self.required = required;
        self.rehash();
    }

    /// Sets the compression of each part.
    pub fn set_compression(&mut self, compression: impl Into<String>) {
        self.compression = compression.into();
        self.rehash();
    }

    /// Sets where the section keeps its parts. The other fields of its
    /// `part` or `index` are kept when the section keeps its parts in the
    /// same way, keyed or unkeyed, since no field of the format depends on
    /// the content of a part.
    pub fn set_content(&mut self, content: SectionContent) {
        if std::mem::discriminant(&content) != std::mem::discriminant(&self.content) {
            self.content_other.clear();
        }
        self.content = content;
        self.rehash();
    }

    /// Sets the attributes of the section. An empty map leaves `attributes`
    /// out.
    pub fn set_attributes(&mut self, attributes: Map<String, Value>) {
        self.attributes = (!attributes.is_empty()).then_some(attributes);
        self.rehash();
    }

    /// Sets the sections a derived section was built from. An empty list
    /// leaves `sources` out, which makes the section a source section.
    pub fn set_sources(&mut self, sources: Vec<SectionSource>) {
        self.sources = (!sources.is_empty()).then_some(sources);
        self.rehash();
    }

    /// Returns the entry as JSON, as it is written in the manifest.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut entry = self.other.clone();
        entry.insert("id".into(), self.id.into());
        entry.insert("kind".into(), self.kind.clone().into());
        entry.insert("encoding".into(), self.encoding.clone().into());
        entry.insert("compression".into(), self.compression.clone().into());
        entry.insert("required".into(), self.required.into());
        let mut object = self.content_other.clone();
        let object_ref = |object: &mut Map<String, Value>, of: &ObjectRef| {
            object.insert("hash".into(), of.hash.to_string().into());
            object.insert("size".into(), of.size.into());
        };
        match &self.content {
            SectionContent::Unkeyed(part) => {
                object_ref(&mut object, part);
                entry.insert("part".into(), Value::Object(object));
            }
            SectionContent::Keyed {
                keys,
                layout,
                index,
            } => {
                object_ref(&mut object, index);
                object.insert("layout".into(), layout.clone().into());
                entry.insert("keys".into(), keys.clone().into());
                entry.insert("index".into(), Value::Object(object));
            }
        }
        if let Some(sources) = &self.sources {
            let sources = sources.iter().map(SectionSource::to_json).collect();
            entry.insert("sources".into(), Value::Array(sources));
        }
        if let Some(attributes) = &self.attributes {
            entry.insert("attributes".into(), Value::Object(attributes.clone()));
        }
        entry
    }

    /// Works the section hash out again, after an edit.
    fn rehash(&mut self) {
        self.hash = section_hash::of(&self.to_json());
    }

    /// Returns whether the content of this section is on the grid of the
    /// world, which it is when its `grid` attribute is absent.
    pub fn on_world_grid(&self) -> bool {
        !self.attributes().contains_key("grid")
    }
}

impl Manifest {
    /// A new manifest of format version 1, with no sections, or a refusal
    /// when `region_edge` isn't a power of two of at least 32.
    pub fn new(region_edge: u32) -> Result<Self, EditRefusal> {
        if !region_edge.is_power_of_two() || region_edge < 32 {
            return Err(EditRefusal::RegionEdge(region_edge));
        }
        Ok(Self {
            format_version: FORMAT_VERSION,
            region_edge,
            writer: None,
            sections: Vec::new(),
            other: Map::new(),
        })
    }

    /// Reads a manifest from its bytes.
    ///
    /// It refuses a newer format version on the version alone. Otherwise it
    /// refuses bytes that aren't a JSON object, a missing or ill-typed field
    /// of the skeleton, a repeated section ID and an unknown hash algorithm,
    /// listing every problem it finds. A refusal also lists what
    /// [`refusals`](Self::refusals) finds in the section entries that did read.
    pub fn parse(bytes: &[u8]) -> Result<Self, Refusal> {
        let malformed =
            |problem| Refusal::new(vec![RefusalReason::MalformedManifest(problem)], None);
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|error| malformed(ManifestProblem::NotJson(error.into())))?;
        let Some(top) = value.as_object() else {
            return Err(malformed(ManifestProblem::NotObject));
        };
        let writer = top.get("writer").and_then(Value::as_str).map(str::to_owned);

        let mut problems = Vec::new();
        let format_version =
            match read(top, "format_version", Expected::PositiveInteger, |value| {
                value.as_u64().filter(|&version| version > 0)
            }) {
                Err(field) => {
                    problems.push(ManifestProblem::Field(field));
                    None
                }
                Ok(version) if version > FORMAT_VERSION => {
                    let newer = RefusalReason::NewerFormat {
                        needs: version,
                        reads: FORMAT_VERSION,
                    };
                    return Err(Refusal::new(vec![newer], writer));
                }
                Ok(version) => Some(version),
            };
        let mut reasons = Vec::new();
        match string(top, "hash_algorithm") {
            Err(field) => problems.push(ManifestProblem::Field(field)),
            Ok(algorithm) if algorithm == ObjectHash::ALGORITHM => {}
            Ok(other) => reasons.push(RefusalReason::UnknownHashAlgorithm(other)),
        }
        let region_edge = read(top, "region_edge", Expected::RegionEdge, |edge| {
            u32::try_from(edge.as_u64()?)
                .ok()
                .filter(|edge| edge.is_power_of_two() && *edge >= 32)
        })
        .map_err(|field| problems.push(ManifestProblem::Field(field)))
        .ok();
        let mut sections = Vec::new();
        match read(top, "sections", Expected::Array, Value::as_array) {
            Err(field) => problems.push(ManifestProblem::Field(field)),
            Ok(entries) => {
                let mut ids = HashSet::with_capacity(entries.len());
                let mut repeated = HashSet::new();
                for (place, entry) in entries.iter().enumerate() {
                    let id = entry.get("id").and_then(Value::as_u64);
                    if let Some(id) = id
                        && !ids.insert(id)
                        && repeated.insert(id)
                    {
                        problems.push(ManifestProblem::SectionIdTwice(id));
                    }
                    match SectionEntry::parse(entry) {
                        Ok(entry) => sections.push(entry),
                        Err(entry_problems) => {
                            let name = match id {
                                Some(id) => SectionName::Id(id),
                                None => SectionName::Place(place),
                            };
                            problems.extend(entry_problems.into_iter().map(|problem| {
                                ManifestProblem::Section {
                                    entry: name,
                                    problem,
                                }
                            }));
                        }
                    }
                }
            }
        }

        reasons.splice(
            0..0,
            problems.into_iter().map(RefusalReason::MalformedManifest),
        );
        match (format_version, region_edge) {
            (Some(format_version), Some(region_edge)) if reasons.is_empty() => {
                let mut manifest = Self {
                    format_version,
                    region_edge,
                    writer,
                    sections,
                    other: others(top, &MANIFEST_FIELDS),
                };
                manifest.derive();
                Ok(manifest)
            }
            _ => {
                reasons.extend(section_refusals(&sections, region_edge));
                Err(Refusal::new(reasons, writer))
            }
        }
    }

    /// Returns the format version the manifest says.
    pub fn format_version(&self) -> u64 {
        self.format_version
    }

    /// Returns the width of a level-0 region in voxels: a power of two, at
    /// least 32.
    pub fn region_edge(&self) -> u32 {
        self.region_edge
    }

    /// Returns what wrote the file, as read, for diagnostics only.
    pub fn writer(&self) -> Option<&str> {
        self.writer.as_deref()
    }

    /// Returns the section entries, in the order of the manifest.
    pub fn sections(&self) -> &[SectionEntry] {
        &self.sections
    }

    /// Returns the entry of the section `id`.
    pub fn section(&self, id: u64) -> Option<&SectionEntry> {
        self.sections.iter().find(|entry| entry.id == id)
    }

    other_fields!(other);

    /// Returns the reasons the sections of the manifest refuse the file,
    /// which `section_refusals` gives.
    pub fn refusals(&self) -> Vec<RefusalReason> {
        section_refusals(&self.sections, Some(self.region_edge))
    }

    /// Returns the IDs of the sections that say `required: true` and read as
    /// optional, since they are derived or of a kind of the game.
    pub fn read_as_optional(&self) -> Vec<u64> {
        self.sections
            .iter()
            .filter(|entry| entry.required && !entry.is_required())
            .map(|entry| entry.id)
            .collect()
    }

    /// Adds `entry` after the other sections. It is refused when its ID is
    /// taken, or when a reader would refuse the manifest with it.
    pub fn push_section(&mut self, entry: SectionEntry) -> Result<(), EditRefusal> {
        entry.check_ids_and_size()?;
        if self.section(entry.id).is_some() {
            return Err(EditRefusal::SectionIdTaken(entry.id));
        }
        let mut sections = self.sections.clone();
        sections.push(entry);
        self.set_sections(sections)
    }

    /// Puts `entry` in the place of the section of its ID, returning the
    /// entry it replaces. It is refused when the manifest has no such
    /// section, or when a reader would refuse the manifest with it.
    pub fn replace_section(
        &mut self,
        entry: SectionEntry,
    ) -> Result<SectionEntry, EditRefusal> {
        entry.check_ids_and_size()?;
        let place = self.place_of(entry.id)?;
        let mut sections = self.sections.clone();
        let old = std::mem::replace(&mut sections[place], entry);
        self.set_sections(sections)?;
        Ok(old)
    }

    /// Removes the section `id`, returning its entry. It is refused when the
    /// manifest has no such section, or when a reader would refuse the
    /// manifest without it.
    pub fn remove_section(&mut self, id: u64) -> Result<SectionEntry, EditRefusal> {
        let place = self.place_of(id)?;
        let mut sections = self.sections.clone();
        let old = sections.remove(place);
        self.set_sections(sections)?;
        Ok(old)
    }

    /// Returns the manifest as JSON, with `writer` as its writer.
    pub fn to_json(&self, writer: &str) -> Map<String, Value> {
        let mut manifest = self.other.clone();
        manifest.insert("format_version".into(), self.format_version.into());
        manifest.insert("hash_algorithm".into(), ObjectHash::ALGORITHM.into());
        manifest.insert("region_edge".into(), self.region_edge.into());
        manifest.insert("writer".into(), writer.into());
        let sections = self
            .sections
            .iter()
            .map(|entry| Value::Object(entry.to_json()))
            .collect();
        manifest.insert("sections".into(), Value::Array(sections));
        manifest
    }

    /// Returns the bytes of the manifest, with `writer` as its writer, as
    /// [`encode::manifest`] writes them.
    pub fn to_bytes(&self, writer: &str) -> Vec<u8> {
        encode::manifest(&self.to_json(writer))
    }

    fn place_of(&self, id: u64) -> Result<usize, EditRefusal> {
        self.sections
            .iter()
            .position(|entry| entry.id == id)
            .ok_or(EditRefusal::NoSection(id))
    }

    /// Takes `sections` as the sections of the manifest, unless a reader would
    /// refuse the manifest with them for a reason it doesn't have now.
    fn set_sections(&mut self, sections: Vec<SectionEntry>) -> Result<(), EditRefusal> {
        let now = self.refusals();
        let new: Vec<RefusalReason> = section_refusals(&sections, Some(self.region_edge))
            .into_iter()
            .filter(|reason| !now.contains(reason))
            .collect();
        if !new.is_empty() {
            return Err(EditRefusal::Refused(new));
        }
        self.sections = sections;
        self.derive();
        Ok(())
    }

    /// Works out the role and freshness of every derived section.
    fn derive(&mut self) {
        let derivations: Vec<_> = self
            .sections
            .iter()
            .map(|entry| Derivation::of(entry, &self.sections))
            .collect();
        for (entry, derivation) in self.sections.iter_mut().zip(derivations) {
            entry.derivation = derivation;
        }
    }
}

impl SectionEntry {
    /// Reads a section entry, or lists every field of its skeleton that is
    /// missing or of the wrong type.
    fn parse(value: &Value) -> Result<Self, Vec<SectionEntryProblem>> {
        let Some(entry) = value.as_object() else {
            return Err(vec![SectionEntryProblem::NotObject]);
        };
        let mut problems = Vec::new();
        let mut take = Problems(&mut problems);

        let id = take.field(read(entry, "id", Expected::IdOrSize, id_or_size));
        let kind = take.field(string(entry, "kind"));
        let encoding = take.field(string(entry, "encoding"));
        let compression = take.field(string(entry, "compression"));
        let required =
            take.field(read(entry, "required", Expected::Boolean, Value::as_bool));
        let content = match (entry.get("part"), entry.get("keys"), entry.get("index")) {
            (Some(part), None, None) => take
                .field(object_ref(part, ["part", "part.hash", "part.size"]))
                .map(|object| {
                    let other = others(part.as_object().unwrap(), &["hash", "size"]);
                    (SectionContent::Unkeyed(object), other)
                }),
            (None, Some(_), Some(index)) => {
                let keys = take.field(string(entry, "keys"));
                let layout = take.field(match index.as_object() {
                    Some(index) => read_named(
                        index,
                        "layout",
                        "index.layout",
                        Expected::String,
                        |layout| layout.as_str().map(str::to_owned),
                    ),
                    None => Err(BadField::new("index", Expected::Object, Some(index))),
                });
                let object = match layout {
                    Some(_) => take
                        .field(object_ref(index, ["index", "index.hash", "index.size"])),
                    None => None,
                };
                match (keys, layout, object) {
                    (Some(keys), Some(layout), Some(object)) => {
                        let other = others(
                            index.as_object().unwrap(),
                            &["layout", "hash", "size"],
                        );
                        let content = SectionContent::Keyed {
                            keys,
                            layout,
                            index: object,
                        };
                        Some((content, other))
                    }
                    _ => None,
                }
            }
            (part, keys, index) => {
                take.0.push(SectionEntryProblem::NoContent {
                    part: part.is_some(),
                    keys: keys.is_some(),
                    index: index.is_some(),
                });
                None
            }
        };
        let sources = match entry.get("sources") {
            None => Some(None),
            Some(sources) => match sources.as_array() {
                None => take.field(Err(BadField::new(
                    "sources",
                    Expected::Array,
                    Some(sources),
                ))),
                Some(sources) => {
                    let mut parsed = Vec::with_capacity(sources.len());
                    for (place, source) in sources.iter().enumerate() {
                        let fault =
                            |problem| SectionEntryProblem::Source { place, problem };
                        let Some(source) = source.as_object() else {
                            take.0.push(fault(SourceProblem::NotObject));
                            continue;
                        };
                        let fields =
                            read(source, "section", Expected::IdOrSize, id_or_size)
                                .and_then(|section| {
                                    Ok(SectionSource {
                                        section,
                                        hash: hash(source, "hash")?,
                                        other: others(source, &["section", "hash"]),
                                    })
                                });
                        match fields {
                            Ok(source) => parsed.push(source),
                            Err(field) => take.0.push(fault(SourceProblem::Field(field))),
                        }
                    }
                    (parsed.len() == sources.len()).then_some(Some(parsed))
                }
            },
        };
        let attributes = match entry.get("attributes") {
            None => Some(None),
            Some(attributes) => {
                take.field(attributes.as_object().cloned().map(Some).ok_or_else(|| {
                    BadField::new("attributes", Expected::Object, Some(attributes))
                }))
            }
        };

        match (
            id,
            kind,
            encoding,
            compression,
            required,
            content,
            sources,
            attributes,
        ) {
            (
                Some(id),
                Some(kind),
                Some(encoding),
                Some(compression),
                Some(required),
                Some((content, content_other)),
                Some(sources),
                Some(attributes),
            ) if problems.is_empty() => Ok(Self {
                id,
                hash: section_hash::of(entry),
                kind,
                encoding,
                compression,
                required,
                attributes,
                sources,
                derivation: None,
                content,
                content_other,
                other: others(entry, &ENTRY_FIELDS),
            }),
            _ => Err(problems),
        }
    }
}

/// Collects the problems of the fields of a section entry as it reads them.
struct Problems<'a>(&'a mut Vec<SectionEntryProblem>);

impl Problems<'_> {
    /// Returns the value of a field, or `None` after noting why it can't be
    /// read.
    fn field<T>(&mut self, result: Result<T, BadField>) -> Option<T> {
        result
            .map_err(|field| self.0.push(SectionEntryProblem::Field(field)))
            .ok()
    }
}

/// What is wrong with a manifest, making it malformed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ManifestProblem {
    /// The manifest isn't JSON.
    NotJson(JsonError),
    /// The manifest is JSON, but not a JSON object.
    NotObject,
    /// A field of the top level of the manifest is missing, or holds the
    /// wrong thing.
    Field(BadField),
    /// Two or more entries of `sections` have this ID.
    SectionIdTwice(u64),
    /// An entry of `sections` is malformed.
    Section {
        /// The entry.
        entry: SectionName,
        /// What is wrong with it.
        problem: SectionEntryProblem,
    },
}

impl fmt::Display for ManifestProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotJson(error) => write!(f, "The manifest {error}"),
            Self::NotObject => f.write_str("The manifest isn't a JSON object"),
            Self::Field(field) => write!(f, "The manifest: {field}"),
            Self::SectionIdTwice(id) => {
                write!(f, "The manifest lists section ID {id} twice")
            }
            Self::Section { entry, problem } => {
                capitalized(f, format_args!("{entry}: {problem}"))
            }
        }
    }
}

/// A section entry of a manifest, as a problem names it: by its ID when it
/// has one, and otherwise by its place in `sections`, from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionName {
    /// The entry whose `id` this is.
    Id(u64),
    /// The entry at this place in `sections`, from 0, which has no `id` a
    /// reader can read.
    Place(usize),
}

impl fmt::Display for SectionName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Id(id) => write!(f, "section {id}"),
            Self::Place(place) => write!(f, "section entry number {}", number(*place)),
        }
    }
}

/// What is wrong with a section entry of a manifest.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SectionEntryProblem {
    /// The entry isn't a JSON object.
    NotObject,
    /// A field of the entry is missing, or holds the wrong thing.
    Field(BadField),
    /// The entry has neither `part`, nor both `keys` and `index`. Each flag
    /// says whether the entry has that field.
    NoContent { part: bool, keys: bool, index: bool },
    /// An item of `sources` is malformed.
    Source {
        /// The place of the item in `sources`, from 0.
        place: usize,
        /// What is wrong with it.
        problem: SourceProblem,
    },
}

impl fmt::Display for SectionEntryProblem {
    /// Says what is wrong as a clause, such as "its `kind` is missing",
    /// which goes after the name of the entry.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotObject => f.write_str("it isn't a JSON object"),
            Self::Field(field) => field.fmt(f),
            Self::NoContent { part, keys, index } => {
                f.write_str("it has neither `part`, nor both `keys` and `index`")?;
                match (part, keys, index) {
                    (_, true, false) => f.write_str(": it has `keys` alone"),
                    (_, false, true) => f.write_str(": it has `index` alone"),
                    (true, _, _) => f.write_str(": it has `part` beside them"),
                    _ => Ok(()),
                }
            }
            Self::Source { place, problem } => {
                write!(f, "in its source number {}, {problem}", number(*place))
            }
        }
    }
}

/// What is wrong with an item of the `sources` of a section entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SourceProblem {
    /// The item isn't a JSON object.
    NotObject,
    /// A field of the item is missing, or holds the wrong thing.
    Field(BadField),
}

impl fmt::Display for SourceProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotObject => f.write_str("it isn't a JSON object"),
            Self::Field(field) => field.fmt(f),
        }
    }
}

/// Reads the object a `{ "hash", "size" }` names. `names` are the names
/// a problem gives the object, its hash and its size, such as
/// `["part", "part.hash", "part.size"]`.
pub(crate) fn object_ref(
    value: &Value,
    names: [&'static str; 3],
) -> Result<ObjectRef, BadField> {
    let [object, hash, size] = names;
    let record = value
        .as_object()
        .ok_or_else(|| BadField::new(object, Expected::Object, Some(value)))?;
    Ok(ObjectRef {
        hash: read_named(record, "hash", hash, Expected::Hash, read_hash)?,
        size: read_named(record, "size", size, Expected::IdOrSize, id_or_size)?,
    })
}

/// Reads the field `key` of `record` with `read`, which gives `None` when
/// the value isn't what `expected` says.
pub(crate) fn read<'a, T>(
    record: &'a Map<String, Value>,
    key: &'static str,
    expected: Expected,
    read: impl FnOnce(&'a Value) -> Option<T>,
) -> Result<T, BadField> {
    read_named(record, key, key, expected, read)
}

/// Reads the field `key` of `record` as [`read`] does, naming it `name` in
/// a problem, such as `index.layout` for the `layout` of an `index`.
pub(crate) fn read_named<'a, T>(
    record: &'a Map<String, Value>,
    key: &str,
    name: &'static str,
    expected: Expected,
    read: impl FnOnce(&'a Value) -> Option<T>,
) -> Result<T, BadField> {
    let value = record.get(key);
    value
        .and_then(read)
        .ok_or_else(|| BadField::new(name, expected, value))
}

pub(crate) fn string(
    record: &Map<String, Value>,
    key: &'static str,
) -> Result<String, BadField> {
    read(record, key, Expected::String, |value| {
        value.as_str().map(str::to_owned)
    })
}

fn id_or_size(value: &Value) -> Option<u64> {
    value.as_u64().filter(|&value| value <= MAX_ID_OR_SIZE)
}

fn hash(record: &Map<String, Value>, key: &'static str) -> Result<ObjectHash, BadField> {
    read(record, key, Expected::Hash, read_hash)
}

fn read_hash(value: &Value) -> Option<ObjectHash> {
    value.as_str().and_then(ObjectHash::parse)
}
