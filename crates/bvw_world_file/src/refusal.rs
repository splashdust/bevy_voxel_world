//! Refusals, and the sections format version 1 can use
//!
//! This module holds [`Refusal`], the reasons the format gives for refusing
//! a world file, and the rules that decide which sections of a manifest a
//! reader can use. The manifest, the material table and the part indexes of
//! required sections each add their reasons, and a reader refuses the file
//! once, with every reason, so that its user learns everything wrong with a
//! file at once. A reader may refuse a file for reasons of its own as well,
//! such as the material binding of BVW, and lists them beside these.
//!
//! A newer format version is the exception: a reader can't know what the
//! fields of a newer manifest mean, so that reason stands alone.

use std::collections::HashSet;
use std::fmt;

use serde_json::Value;

use super::manifest::Manifest;
use super::manifest::{ManifestProblem, SectionContent, SectionEntry};
use super::materials::MaterialTableProblem;
use super::part_index::{COLUMNS_KEYS, FLAT, NAME_KEYS, PartIndexProblem, REGION_KEYS};
use super::{COARSE_VOXELS_KIND, FILL_HINTS_KIND, TERRAIN_KIND, VOXELS_KIND};
use super::{
    Compression, images, is_bvw_kind, markers, materials, painted_maps,
    precomputed_terrain,
};

/// The widest region whose chunk offsets fit in a `bvw:paletted` part.
const WIDEST_PALETTED_EDGE: u32 = 16384;

/// Why a world file was refused: every reason it can't be read, listed at
/// once.
///
/// A file of a newer format version has that as its one reason. Otherwise
/// the refusal lists every reason it found in the manifest, the material
/// table and the part indexes of required sections. It displays the reasons
/// alone. [`writer`](Self::writer) gives the writer the manifest names, for
/// a log line to add.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Refusal {
    /// The reasons, at least one.
    pub reasons: Vec<RefusalReason>,
    writer: Option<String>,
}

impl Refusal {
    pub fn new(reasons: Vec<RefusalReason>, writer: Option<String>) -> Self {
        Self { reasons, writer }
    }

    /// Returns the writer the manifest names, if it names one.
    pub fn writer(&self) -> Option<&str> {
        self.writer.as_deref()
    }
}

impl fmt::Display for Refusal {
    /// Lists the reasons, without the writer, which a log line adds.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Refused: ")?;
        for (i, reason) in self.reasons.iter().enumerate() {
            if i > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{reason}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Refusal {}

/// One reason a world file was refused.
///
/// Its `Display` is a sentence for the user of an editor, naming the record and
/// the field, such as "The manifest: its `region_edge` is missing". It
/// names no writer: whoever logs it adds that.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RefusalReason {
    /// The file needs a newer format version than this reader reads.
    NewerFormat {
        /// The format version of the file.
        needs: u64,
        /// The newest format version this reader reads.
        reads: u64,
    },
    /// The manifest isn't valid JSON, or lacks a field every manifest has.
    MalformedManifest(ManifestProblem),
    /// The manifest names a hash algorithm this reader doesn't know, as
    /// written.
    UnknownHashAlgorithm(String),
    /// A required section that this reader can't use.
    UnusableSection {
        /// The section ID.
        section: u64,
        /// The kind of the section.
        kind: String,
        /// What keeps this reader from using it.
        blockers: Vec<SectionBlocker>,
    },
    /// Several sections of authored voxels on one grid, where a file may
    /// have one. Sections built from other sections don't count.
    TwoVoxelSources {
        /// The grid, as the sections name it, or `None` for the grid of
        /// the world.
        grid: Option<String>,
        /// The section IDs.
        sections: Vec<u64>,
    },
    /// Several `bvw:terrain` sections, on any grids, where a file may have
    /// one. Sections built from other sections don't count.
    TwoTerrainSections {
        /// The section IDs.
        sections: Vec<u64>,
    },
    /// Several source material tables would give the same material ID
    /// more than one meaning.
    TwoMaterialTables {
        /// The section IDs in manifest order.
        sections: Vec<u64>,
    },
    /// The file has voxels and no material table, so its voxels name no
    /// material.
    VoxelsWithoutMaterials,
    /// The file has a `bvw:terrain` section and no material table, so the
    /// terrain's settings name no material, though they always name a base
    /// material.
    TerrainWithoutMaterials,
    /// The material table is malformed, for example with a material ID or a
    /// name listed twice.
    MalformedMaterialTable(MaterialTableProblem),
    /// The part index of a required section is malformed, for example with
    /// a key listed twice.
    MalformedPartIndex {
        /// The section ID.
        section: u64,
        /// What is wrong with the part index.
        problem: PartIndexProblem,
    },
    /// A required `bvw:paletted` section can't address its chunks.
    ///
    /// A region part starts with a 4-byte offset for each of its chunks, and
    /// the offsets are 32-bit. At a `region_edge` of 32768, a region holds
    /// 1024³ chunks, whose offsets alone take the 4 GiB that 32-bit offsets
    /// reach. This limit belongs to the encoding, not the manifest.
    RegionEdgeTooWide {
        /// The `region_edge` of the manifest.
        edge: u32,
        /// The widest `region_edge` the encoding can address.
        widest: u32,
    },
}

impl fmt::Display for RefusalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NewerFormat { needs, reads } => write!(
                f,
                "The manifest: its `format_version` is {needs}, newer than the {reads} this \
                 reader reads"
            ),
            Self::MalformedManifest(problem) => problem.fmt(f),
            Self::UnknownHashAlgorithm(name) => write!(
                f,
                "The manifest: its `hash_algorithm` is {name:?}, which this reader doesn't \
                 know"
            ),
            Self::UnusableSection {
                section,
                kind,
                blockers,
            } => {
                write!(
                    f,
                    "Section {section} (`{kind}`) is required, and this reader can't use "
                )?;
                write_blockers(f, blockers)
            }
            Self::TwoVoxelSources { grid, sections } => {
                match grid {
                    None => f.write_str("The grid of the world")?,
                    Some(grid) => write!(f, "The grid {grid:?}")?,
                }
                f.write_str(" has the voxels of sections ")?;
                write_sections(f, sections)?;
                f.write_str(", where it may have one")
            }
            Self::TwoTerrainSections { sections } => {
                f.write_str("The file has the terrain settings of sections ")?;
                write_sections(f, sections)?;
                f.write_str(", where it may have one")
            }
            Self::TwoMaterialTables { sections } => {
                f.write_str("The file has the material tables of sections ")?;
                write_sections(f, sections)?;
                f.write_str(", where it may have one")
            }
            Self::VoxelsWithoutMaterials => f.write_str(
                "The file has voxels and no material table, so its voxels name no material",
            ),
            Self::TerrainWithoutMaterials => f.write_str(
                "The file has a terrain and no material table, so the terrain's settings name \
                 no material",
            ),
            Self::MalformedMaterialTable(problem) => problem.fmt(f),
            Self::MalformedPartIndex { section, problem } => {
                problem.in_section(*section).fmt(f)
            }
            Self::RegionEdgeTooWide { edge, widest } => write!(
                f,
                "A `region_edge` of {edge} is wider than the {widest} that `bvw:paletted` \
                 can address"
            ),
        }
    }
}

/// Writes the section IDs `sections` as a list, such as "2, 5 and 6".
fn write_sections(f: &mut fmt::Formatter<'_>, sections: &[u64]) -> fmt::Result {
    for (i, section) in sections.iter().enumerate() {
        match i {
            0 => {}
            i if i + 1 == sections.len() => f.write_str(" and ")?,
            _ => f.write_str(", ")?,
        }
        write!(f, "{section}")?;
    }
    Ok(())
}

/// Writes `blockers` as a list, such as "its encoding `x` or its
/// compression `y`".
pub fn write_blockers(
    f: &mut fmt::Formatter<'_>,
    blockers: &[SectionBlocker],
) -> fmt::Result {
    for (i, blocker) in blockers.iter().enumerate() {
        match i {
            0 => {}
            i if i + 1 == blockers.len() => f.write_str(" or ")?,
            _ => f.write_str(", ")?,
        }
        write!(f, "{blocker}")?;
    }
    Ok(())
}

/// What keeps a reader from using a section: a form it doesn't know, or a
/// place it can't hold the content in. Each holds the value as written.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SectionBlocker {
    /// A kind this reader doesn't know.
    Kind(String),
    /// An encoding the kind isn't read in.
    Encoding(String),
    /// A compression this reader doesn't know.
    Compression(String),
    /// A key type the kind isn't read with, or `none` for a section with one
    /// part where the kind needs a part index.
    KeyType(String),
    /// A part index layout this reader doesn't know.
    IndexLayout(String),
    /// A grid other than the grid of the world, as the section names it.
    /// This reader reads the sections of BVW only on the grid of the world.
    Grid(String),
}

impl fmt::Display for SectionBlocker {
    /// Names the blocker as that of a section, such as "its encoding `x`".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kind(kind) => write!(f, "its kind `{kind}`"),
            Self::Encoding(encoding) => write!(f, "its encoding `{encoding}`"),
            Self::Compression(compression) => {
                write!(f, "its compression `{compression}`")
            }
            Self::KeyType(keys) => write!(f, "its key type `{keys}`"),
            Self::IndexLayout(layout) => write!(f, "its part index layout `{layout}`"),
            Self::Grid(grid) => write!(f, "its grid {grid:?}"),
        }
    }
}

/// How a kind of BVW stores its parts.
enum Keys {
    Unkeyed,
    Region,
    /// One part per name.
    Name,
    /// A part per region of columns.
    Columns,
    /// One part, or a part per region.
    Either,
}

impl Keys {
    /// Returns whether a section with a part index of the key type `keys` is
    /// keyed as the kind is read.
    fn takes(&self, keys: &str) -> bool {
        match self {
            Self::Unkeyed => false,
            Self::Region | Self::Either => keys == REGION_KEYS,
            Self::Columns => keys == COLUMNS_KEYS,
            Self::Name => keys == NAME_KEYS,
        }
    }
}

/// Returns the encoding and key type of each kind format version 1 defines.
fn kind_form(kind: &str) -> Option<(&'static str, Keys)> {
    match kind {
        materials::KIND => Some(("application/json", Keys::Unkeyed)),
        images::KIND => Some((images::PNG_ENCODING, Keys::Name)),
        VOXELS_KIND | COARSE_VOXELS_KIND => Some(("bvw:paletted", Keys::Region)),
        FILL_HINTS_KIND => Some(("bvw:hint-table", Keys::Unkeyed)),
        markers::KIND => Some(("application/json", Keys::Either)),
        TERRAIN_KIND => Some(("application/json", Keys::Unkeyed)),
        painted_maps::CUE_MAP_KIND => Some((painted_maps::CUE_CELLS, Keys::Columns)),
        painted_maps::VALUE_MAP_KIND => Some((painted_maps::VALUE_CELLS, Keys::Columns)),
        precomputed_terrain::COLUMNS_KIND => {
            Some((precomputed_terrain::COLUMN_PLANES, Keys::Columns))
        }
        precomputed_terrain::HINT_BOUNDS_KIND => {
            Some((precomputed_terrain::HINT_BOUNDS, Keys::Unkeyed))
        }
        _ => None,
    }
}

impl SectionEntry {
    /// Returns whether the section is of a kind of BVW.
    pub fn is_bvw(&self) -> bool {
        is_bvw_kind(&self.kind)
    }

    /// Returns whether the section is derived from others, so always
    /// optional.
    pub fn is_derived(&self) -> bool {
        self.sources.is_some()
    }

    /// Returns whether a reader must use the section to read the file. Only
    /// a kind of BVW can be required, and a derived section never is, so
    /// `required: true` on any other section reads as optional.
    pub fn is_required(&self) -> bool {
        self.required && self.is_bvw() && !self.is_derived()
    }

    /// Returns the grid the section names, as its `grid` attribute writes
    /// it, or `None` for the grid of the world. A grid that isn't a string
    /// is named by its JSON.
    pub fn grid(&self) -> Option<String> {
        self.attributes().get("grid").map(|grid| match grid {
            Value::String(grid) => grid.clone(),
            other => other.to_string(),
        })
    }

    /// Returns what keeps this reader from using the section, or nothing
    /// when it can.
    ///
    /// A section of a kind of the game is never blocked here, since only the
    /// game reads it.
    pub fn blockers(&self) -> Vec<SectionBlocker> {
        if !self.is_bvw() {
            return Vec::new();
        }
        let Some((encoding, keys)) = kind_form(&self.kind) else {
            return vec![SectionBlocker::Kind(self.kind.clone())];
        };
        let mut blockers = Vec::new();
        if self.encoding != encoding {
            blockers.push(SectionBlocker::Encoding(self.encoding.clone()));
        }
        if Compression::named(&self.compression).is_none() {
            blockers.push(SectionBlocker::Compression(self.compression.clone()));
        }
        match (&self.content, keys) {
            (SectionContent::Unkeyed(_), Keys::Unkeyed | Keys::Either) => {}
            (SectionContent::Unkeyed(_), Keys::Region | Keys::Columns | Keys::Name) => {
                blockers.push(SectionBlocker::KeyType("none".into()));
            }
            (SectionContent::Keyed { keys, layout, .. }, expected) => {
                if !expected.takes(keys) {
                    blockers.push(SectionBlocker::KeyType(keys.clone()));
                }
                if layout != FLAT {
                    blockers.push(SectionBlocker::IndexLayout(layout.clone()));
                }
            }
        }
        // A derived section takes its grid from its source.
        if let (Some(grid), false) = (self.grid(), self.is_derived()) {
            blockers.push(SectionBlocker::Grid(grid));
        }
        blockers
    }

    /// Returns what keeps this reader from reading the parts of the section
    /// as bytes: an unknown compression, key type or part index layout.
    ///
    /// Unlike [`blockers`](Self::blockers), it ignores the kind, the
    /// encoding and the grid, since the bytes of any part can be read
    /// without knowing what they mean or where they go, whether they are
    /// keyed by region, by region of columns or by name. So it is what
    /// decides whether a reader can hand a game the parts of a section of
    /// a kind of the game.
    pub fn read_blockers(&self) -> Vec<SectionBlocker> {
        let mut blockers = Vec::new();
        if Compression::named(&self.compression).is_none() {
            blockers.push(SectionBlocker::Compression(self.compression.clone()));
        }
        if let SectionContent::Keyed { keys, layout, .. } = &self.content {
            if ![REGION_KEYS, COLUMNS_KEYS, NAME_KEYS].contains(&keys.as_str()) {
                blockers.push(SectionBlocker::KeyType(keys.clone()));
            }
            if layout != FLAT {
                blockers.push(SectionBlocker::IndexLayout(layout.clone()));
            }
        }
        blockers
    }
}

impl Manifest {
    /// Returns the section a reader reads voxels from: the first
    /// `bvw:voxels` section on the grid of the world, with no sources, that
    /// this reader can use.
    ///
    /// A file whose voxels the reader can't use has none here. A required
    /// voxel section it can't use refuses the file, and an optional one is
    /// skipped.
    pub fn voxel_section(&self) -> Option<&SectionEntry> {
        if self.region_edge > WIDEST_PALETTED_EDGE {
            return None;
        }
        self.sections().iter().find(|entry| {
            entry.kind == VOXELS_KIND
                && !entry.is_derived()
                && entry.on_world_grid()
                && entry.blockers().is_empty()
        })
    }

    /// Returns whether voxels or terrain require a usable material table,
    /// regardless of the table's own `required` flag.
    pub fn requires_materials(&self) -> bool {
        requires_materials(self.sections())
    }

    /// Returns the source material table if the file has exactly one and
    /// this reader can use it.
    pub fn material_section(&self) -> Option<&SectionEntry> {
        let mut tables = self
            .sections()
            .iter()
            .filter(|entry| is_material_table(entry));
        let table = tables.next()?;
        (tables.next().is_none() && table.blockers().is_empty()).then_some(table)
    }

    /// Returns the source `bvw:markers` sections this reader can use on the
    /// grid of the world, in the order of the manifest.
    pub fn marker_sections(&self) -> impl Iterator<Item = &SectionEntry> {
        self.sections().iter().filter(|entry| {
            entry.kind == markers::KIND
                && !entry.is_derived()
                && entry.blockers().is_empty()
        })
    }
}

fn is_material_table(entry: &SectionEntry) -> bool {
    entry.kind == materials::KIND && !entry.is_derived()
}

fn requires_materials(sections: &[SectionEntry]) -> bool {
    sections
        .iter()
        .any(|entry| matches!(entry.kind(), VOXELS_KIND | TERRAIN_KIND))
}

/// Returns every reason for refusing a file that a reader can find in the
/// section entries alone.
///
/// A material table is required whenever the file has voxels or a
/// `bvw:terrain` section, whatever its `required` says, since the voxels and
/// the terrain's settings name their materials through it.
pub(crate) fn section_refusals(
    sections: &[SectionEntry],
    region_edge: Option<u32>,
) -> Vec<RefusalReason> {
    let has = |kind: &str| sections.iter().any(|entry| entry.kind == kind);
    let table_required = requires_materials(sections);
    let mut reasons: Vec<RefusalReason> = sections
        .iter()
        .filter(|entry| {
            entry.is_required() || (table_required && is_material_table(entry))
        })
        .filter_map(|entry| {
            let blockers = entry.blockers();
            (!blockers.is_empty()).then(|| RefusalReason::UnusableSection {
                section: entry.id,
                kind: entry.kind.clone(),
                blockers,
            })
        })
        .collect();

    if let Some(edge) = region_edge
        && edge > WIDEST_PALETTED_EDGE
        && sections.iter().any(|entry| {
            entry.kind == VOXELS_KIND
                && entry.encoding == "bvw:paletted"
                && entry.is_required()
        })
    {
        reasons.push(RefusalReason::RegionEdgeTooWide {
            edge,
            widest: WIDEST_PALETTED_EDGE,
        });
    }

    let mut sources: Vec<(Option<String>, Vec<u64>)> = Vec::new();
    for entry in sections
        .iter()
        .filter(|entry| entry.kind == VOXELS_KIND && !entry.is_derived())
    {
        let grid = entry.grid();
        match sources.iter_mut().find(|(other, _)| *other == grid) {
            Some((_, ids)) => ids.push(entry.id),
            None => sources.push((grid, vec![entry.id])),
        }
    }
    reasons.extend(
        sources
            .into_iter()
            .filter(|(_, ids)| ids.len() > 1)
            .map(|(grid, sections)| RefusalReason::TwoVoxelSources { grid, sections }),
    );

    let source_ids = |kind: &str| {
        let mut ids: Vec<_> = sections
            .iter()
            .filter(|entry| entry.kind == kind && !entry.is_derived())
            .map(|entry| entry.id)
            .collect();
        if ids.len() > 1 {
            // The manifest reports repeated IDs separately. Name each
            // section once, in manifest order.
            let mut seen = HashSet::new();
            ids.retain(|id| seen.insert(*id));
        }
        ids
    };
    let terrains = source_ids(TERRAIN_KIND);
    if terrains.len() > 1 {
        reasons.push(RefusalReason::TwoTerrainSections { sections: terrains });
    }

    let tables = source_ids(materials::KIND);
    let has_table = !tables.is_empty();
    if tables.len() > 1 {
        reasons.push(RefusalReason::TwoMaterialTables { sections: tables });
    }
    if !has_table && has(VOXELS_KIND) {
        reasons.push(RefusalReason::VoxelsWithoutMaterials);
    }
    if !has_table && has(TERRAIN_KIND) {
        reasons.push(RefusalReason::TerrainWithoutMaterials);
    }
    reasons
}
