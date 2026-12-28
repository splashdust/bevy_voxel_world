//! The world file format of `bevy_voxel_world`
//!
//! This crate is the one implementation of the format. The loader of
//! `bevy_voxel_world` reads world files through it, and editors build on it.
//!
//! It turns the bytes of a world file into typed values. It reads the
//! manifest, part indexes, material tables, markers, images, and the parts
//! of `bvw:paletted`, `bvw:hint-table`, `bvw:cue-cells`, `bvw:value-cells`,
//! `bvw:column-planes` and `bvw:hint-bounds`, and it checks every object
//! against the hash and size that name it. Its callers fetch the bytes and
//! hand them in, so it does no IO. The exception is the `directory` module,
//! behind the feature of that name, which reads and writes a world file on
//! disk.
//!
//! Its math types come from `glam` and its marker IDs from `uuid`, at the
//! versions Bevy uses, so in a Bevy build they are the types of Bevy.
//!
//! The format itself is described in the
//! [format spec](https://github.com/splashdust/bevy_voxel_world/tree/main/docs/world-file-format),
//! which is normative. Each module reads one of the forms described there:
//!
//! - [`manifest`]: the manifest and its section entries;
//! - [`part_index`]: the `flat` part index layout, keyed by region, by
//!   region of columns or by name;
//! - [`materials`] and [`material_properties`] read the `bvw:materials` table
//!   and its texture, colour and translucency fields.
//! - [`markers`]: the parts of `bvw:markers` sections;
//! - [`images`]: the images of `bvw:images`, decoded from `image/png`, and
//!   whether a texture can use one;
//! - [`paletted`]: the `bvw:paletted` encoding, read-only for a game and
//!   editable for an editor;
//! - [`hint_table`]: the `bvw:hint-table` encoding of fill hints, and a
//!   table rebuilt from an old one for the regions that changed;
//! - [`fill_hints`]: the hints a reader gives each chunk, at every level;
//! - [`painted_maps`]: the kinds of a terrain's painted maps' cells, and
//!   the parts of `bvw:cue-cells` and `bvw:value-cells`, each a region of
//!   columns' cells;
//! - [`precomputed_terrain`]: the kinds of a terrain's precomputed columns
//!   and their hint bounds, the parts of `bvw:column-planes` and
//!   `bvw:hint-bounds`, and whether a terrain's are fresh, stale or missing;
//! - [`coarse`]: the coarse copies of the voxels, which stored level
//!   answers each LOD level, and their parts built in full or patched from
//!   old ones;
//! - [`geometry`]: the voxels of regions, chunks and samples, the columns
//!   and cells of regions of columns, and the regions the location of a
//!   marker overlaps;
//! - [`section_hash`] and [`derived`]: the section hash, and the roles and
//!   freshness of derived sections;
//! - [`refusal`]: the reasons a file is refused, and which sections a reader
//!   can use.
//!
//! Each object that can grow reads into a record, which keeps every field it
//! doesn't read and writes itself back, and allows only edits that a reader
//! takes: see [`edit`]. [`encode`] writes the manifest, JSON parts and part
//! indexes, [`paletted::EditableRegion`] encodes region parts, and
//! [`Compression::compress`] compresses parts, so that the same
//! content gives the same bytes from the same build.
//!
//! A writer derives fill hints with `chunk_hints` on a decoded or editable
//! region and [`HintTable::rebuilt`](hint_table::HintTable::rebuilt), and
//! coarse copies with [`coarse::build_part`] and [`coarse::patch_part`]. They
//! are pure: the caller fetches and decodes the parts they read, so a save
//! reads only the level-0 regions that changed.
//!
//! # What it leaves out
//!
//! The crate holds every rule of the format pages that a reader needs, and
//! nothing about reading a world file into a running world. So it leaves to
//! `bevy_voxel_world`:
//!
//! - fetching objects, through Bevy assets or otherwise;
//! - streaming, delivery and residency: which regions and parts a world
//!   holds, and when;
//! - reloading a changed world file;
//! - the public `WorldFile*` handles and messages a game reads;
//! - the material binding, which turns the entries of a material table into
//!   the materials of a game, and its refusal reason for a material it
//!   leaves unbound.
//!
//! Its callers choose how far a part may decompress, as an argument of
//! [`Compression::decompress`], and how much memory an image may take to
//! decode, as an argument of [`images::decode_png`], except for a region part, whose limit
//! follows from its encoding and is [`paletted::longest_region_part`].
//!
//! The `serde` feature adds `Serialize` and `Deserialize` to [`ObjectHash`], as
//! its 64 hex digits, and reading the namespaced fields of a material entry as
//! any type with `MaterialEntry::field`.
//!
//! The `directory` feature adds the `directory` module, which reads
//! and writes the directory of a world file over `std::fs` by the rules for
//! editors. It is for editors, and the build of a game leaves it off.
//!
//! The `test_support` feature adds `builder`, which builds a world file from
//! scratch through the encoders of the crate for tests, and `fixtures`, the
//! committed fixtures and the content each was built from. They are for
//! tests, and never public API of a normal build. It turns on `directory`.

use std::fmt;

#[cfg(any(test, feature = "test_support"))]
pub mod builder;
pub mod coarse;
pub mod derived;
#[cfg(any(test, feature = "directory"))]
pub mod directory;
pub mod edit;
pub mod encode;
pub mod field;
pub mod fill_hints;
#[cfg(any(test, feature = "test_support"))]
pub mod fixtures;
pub mod geometry;
pub mod hint_table;
pub mod images;
pub mod manifest;
pub mod markers;
pub mod material_properties;
pub mod materials;
pub mod painted_maps;
pub mod paletted;
pub mod part_index;
pub mod precomputed_terrain;
pub mod refusal;
pub mod section_hash;
#[cfg(test)]
mod tests;

/// The kind of the voxels of the world.
pub const VOXELS_KIND: &str = "bvw:voxels";

/// The kind of the coarse copies of the voxels.
pub(crate) const COARSE_VOXELS_KIND: &str = "bvw:coarse-voxels";

/// The kind of the fill hints.
pub(crate) const FILL_HINTS_KIND: &str = "bvw:fill-hints";

/// The kind of a terrain's settings, which `bvw_terrain` reads. This crate
/// knows only its form and the rules the manifest alone decides.
pub const TERRAIN_KIND: &str = "bvw:terrain";

/// The kind of the images that sections name, such as the texture of a
/// material.
#[cfg(any(test, feature = "test_support"))]
pub(crate) const IMAGES_KIND: &str = images::KIND;

/// Returns whether `kind` belongs to BVW, rather than to the game.
pub fn is_bvw_kind(kind: &str) -> bool {
    kind.starts_with("bvw:")
}

/// The content hash of an object or of a manifest: BLAKE3, with its default
/// 32-byte digest, the one hash algorithm of format version 1.
///
/// The hash of a manifest is the identity of the world file, since the
/// manifest names every other file by its hash. A hash displays, parses and,
/// with the `serde` feature, serialises as 64 lowercase hex digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjectHash([u8; 32]);

impl ObjectHash {
    /// The name of the one hash algorithm of format version 1.
    pub const ALGORITHM: &'static str = "blake3";

    /// Returns the hash of `bytes`.
    pub fn of(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    /// Reads a hash written as 64 lowercase hex digits, the only form the
    /// format allows. Uppercase digits are refused, although `blake3` itself
    /// would read them.
    pub fn parse(hex: &str) -> Option<Self> {
        let lowercase = hex.len() == 64
            && hex
                .bytes()
                .all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f'));
        if !lowercase {
            return None;
        }
        blake3::Hash::from_hex(hex)
            .ok()
            .map(|hash| Self(*hash.as_bytes()))
    }
}

impl fmt::Display for ObjectHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(blake3::Hash::from_bytes(self.0).to_hex().as_str())
    }
}

impl std::str::FromStr for ObjectHash {
    type Err = ParseHashError;

    /// Reads a hash from 64 lowercase hex digits, as [`parse`](Self::parse)
    /// does.
    fn from_str(hex: &str) -> Result<Self, Self::Err> {
        Self::parse(hex).ok_or(ParseHashError)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for ObjectHash {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ObjectHash {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        let hex = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        hex.parse().map_err(serde::de::Error::custom)
    }
}

/// The error of parsing an [`ObjectHash`] from a string that isn't 64
/// lowercase hex digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseHashError;

impl fmt::Display for ParseHashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("A hash is 64 lowercase hex digits")
    }
}

impl std::error::Error for ParseHashError {}

impl fmt::Debug for ObjectHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ObjectHash({self})")
    }
}

/// An object as a manifest or a part index names it: its hash and its size
/// in bytes, both of its bytes as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectRef {
    pub hash: ObjectHash,
    pub size: u64,
}

impl ObjectRef {
    /// Returns the path of a part, relative to the directory of the world
    /// file.
    pub fn part_path(&self) -> String {
        format!("objects/{}.bin", self.hash)
    }

    /// Returns the path of a part index, relative to the directory of the
    /// world file.
    pub fn index_path(&self) -> String {
        format!("objects/{}.json", self.hash)
    }

    /// Checks that `bytes` are the bytes of this object, by size and then by hash.
    pub fn verify(&self, bytes: &[u8]) -> Result<(), ObjectMismatch> {
        if bytes.len() as u64 != self.size {
            return Err(ObjectMismatch::Size {
                listed: self.size,
                found: bytes.len() as u64,
            });
        }
        let hash = ObjectHash::of(bytes);
        if hash != self.hash {
            return Err(ObjectMismatch::Hash {
                listed: self.hash,
                found: hash,
            });
        }
        Ok(())
    }
}

/// How each part of a section is compressed, as its `compression` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compression {
    /// `none`: the bytes as they are.
    None,
    /// `deflate`: raw DEFLATE, with no zlib or gzip wrapper.
    Deflate,
}

impl Compression {
    /// Returns the compression named `name`, if format version 1 defines it.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "deflate" => Some(Self::Deflate),
            _ => None,
        }
    }

    /// Returns the name that the `compression` of a section entry gives this
    /// compression.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Deflate => "deflate",
        }
    }

    /// Returns the bytes of a part as they were before compression.
    ///
    /// `limit` caps the size of the result, so a small part that inflates
    /// to gigabytes fails instead of filling memory.
    pub fn decompress(
        self,
        stored: Vec<u8>,
        limit: usize,
    ) -> Result<Vec<u8>, InflateError> {
        match self {
            Self::None => Ok(stored),
            Self::Deflate => {
                miniz_oxide::inflate::decompress_to_vec_with_limit(&stored, limit)
                    .map_err(|error| InflateError::of(error.status, limit))
            }
        }
    }
}

/// An object whose bytes aren't those its listing names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ObjectMismatch {
    /// The object has another size than the one listed.
    Size { listed: u64, found: u64 },
    /// The bytes of the object have another hash than the one that names it.
    Hash {
        listed: ObjectHash,
        found: ObjectHash,
    },
}

impl fmt::Display for ObjectMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Size { listed, found } => write!(
                f,
                "The object is {found} bytes, where its listing says {listed}"
            ),
            Self::Hash { listed, found } => write!(
                f,
                "The object's bytes hash to {found}, where its listing names {listed}"
            ),
        }
    }
}

/// Why a `deflate` part doesn't inflate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InflateError {
    /// The part inflates past `limit` bytes, the most its caller allows.
    PastLimit { limit: usize },
    /// The DEFLATE stream of the part ends before it is complete.
    EndsEarly,
    /// The bytes of the part aren't a DEFLATE stream.
    Corrupt,
}

impl InflateError {
    fn of(status: miniz_oxide::inflate::TINFLStatus, limit: usize) -> Self {
        use miniz_oxide::inflate::TINFLStatus;
        match status {
            TINFLStatus::HasMoreOutput => Self::PastLimit { limit },
            TINFLStatus::FailedCannotMakeProgress | TINFLStatus::NeedsMoreInput => {
                Self::EndsEarly
            }
            _ => Self::Corrupt,
        }
    }
}

impl fmt::Display for InflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PastLimit { limit } => write!(
                f,
                "The part inflates past the {limit} bytes a reader allows it"
            ),
            Self::EndsEarly => {
                f.write_str("The part doesn't inflate: its DEFLATE stream ends early")
            }
            Self::Corrupt => {
                f.write_str("The part doesn't inflate: its bytes aren't DEFLATE")
            }
        }
    }
}

/// Why an object couldn't be read as the form it should hold: its bytes
/// don't match its listing, don't inflate, or don't decode in its encoding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FormatError {
    Mismatch(ObjectMismatch),
    Inflate(InflateError),
    Paletted(paletted::PalettedError),
    HintTable(hint_table::HintTableError),
    Markers(markers::MarkersPartError),
    /// A part of `bvw:column-planes` or `bvw:hint-bounds` that doesn't
    /// decode.
    Planes(precomputed_terrain::PlanesError),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch(error) => error.fmt(f),
            Self::Inflate(error) => error.fmt(f),
            Self::Paletted(error) => error.fmt(f),
            Self::HintTable(error) => error.fmt(f),
            Self::Markers(error) => error.fmt(f),
            Self::Planes(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for FormatError {}

macro_rules! from_error {
    ($($variant:ident($error:ty)),*) => {$(
        impl From<$error> for FormatError {
            fn from(error: $error) -> Self {
                Self::$variant(error)
            }
        }
    )*};
}

from_error!(
    Mismatch(ObjectMismatch),
    Inflate(InflateError),
    Paletted(paletted::PalettedError),
    HintTable(hint_table::HintTableError),
    Markers(markers::MarkersPartError),
    Planes(precomputed_terrain::PlanesError)
);
