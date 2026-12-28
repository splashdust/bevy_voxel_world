//! The messages a loaded world file sends
//!
//! This module holds the messages the systems serving world files write.
//! Each names its world file by the path its generator opened it with. A
//! system that reads one of them from a frame sees the new state of the
//! file through its [`WorldFile`](super::WorldFile) handle already.

use bevy::asset::AssetPath;
use bevy::prelude::*;

use bevy::asset::uuid::Uuid;

use super::{PartKey, WorldFileMarker, WorldFileProblem};

/// Sent once, when a world file is ready: its manifest, its bound material
/// table and its part indexes are in, and so are its unkeyed markers, unless
/// no world on the file wants markers. The unkeyed part of each section of a
/// kind a world asked for has arrived with [`PartArrived`] too.
///
/// From then on [`WorldFile::state`](super::WorldFile::state) is
/// [`WorldFileState::Ready`](super::WorldFileState::Ready), and the handle
/// tells the identity, the materials and the bounds of the file.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct WorldFileReady {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
}

/// Sent when a world file swaps to a new revision, after
/// [`WorldFileReady`].
///
/// A world file reloads when the game calls
/// [`WorldFile::reload`](super::WorldFile::reload), or when it polls its
/// manifest and finds it changed. It keeps answering from the revision it
/// has while the new one loads, and swaps to the new one in a single frame,
/// once the manifest, the material table, the part indexes and the fill
/// hints of the new revision are in. The handle shows the new revision when
/// the game reads this, and the chunks whose voxels changed regenerate from
/// then on.
///
/// A swap before the file is ready sends no `WorldFileReloaded`, and
/// [`WorldFileReady`] follows once. A game that adopted the emissions or the
/// fields of the file adopts them again here, which is harmless when they
/// are unchanged.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct WorldFileReloaded {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
}

/// Sent when something is wrong with a world file: it is refused, an object
/// of it failed, or some content of an optional section is malformed.
///
/// A refused file, and a file missing an object it can't do without, are
/// failed: [`WorldFile::state`](super::WorldFile::state) is then
/// [`WorldFileState::Failed`](super::WorldFileState::Failed), with the same
/// problem. A failed file answers no chunk, so every chunk of its world waits
/// for data. A content report leaves the state as it was.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct WorldFileError {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
    /// What is wrong. It displays the program that wrote the file, when the
    /// file names one.
    pub error: WorldFileProblem,
}

/// Sent when markers of a world file arrive: its unkeyed markers, once,
/// before [`WorldFileReady`], and the markers of each region-keyed part as
/// the streaming reach of the world first reaches its region.
///
/// Each frame sends at most one per world file, listing every marker that
/// arrived in the frame. The searches of [`WorldFile`](super::WorldFile)
/// find the markers already when the game reads this.
///
/// At a reload, only the markers that changed arrive. A marker the new
/// revision changed, keeping its ID, is in a [`MarkersLeft`] of the same
/// frame too. So a game that spawns something for each marker reads
/// `MarkersLeft` first, then this.
///
/// A marker arrives whatever the state of the chunks under it. A game that
/// needs the voxels under a marker waits for the
/// [`ChunkWillSpawn`](crate::prelude::ChunkWillSpawn) of its chunk.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct MarkersArrived {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
    /// The markers that arrived.
    pub markers: Vec<WorldFileMarker>,
}

/// Sent when markers of a world file leave: once the streaming reach of
/// every world on the file no longer reaches any region whose part holds
/// them, or at a reload.
///
/// Each frame sends at most one per world file, listing every marker that
/// left in the frame. The searches of [`WorldFile`](super::WorldFile) no
/// longer find the markers when the game reads this, unless they arrived
/// again in a [`MarkersArrived`] of the same frame.
///
/// A reload compares the markers of the new revision with those held by
/// ID:
///
/// - a marker the new revision no longer holds leaves;
/// - a marker it holds with other content leaves, and arrives again in the
///   same frame;
/// - a marker it holds alike sends nothing.
///
/// Unkeyed markers leave only at a reload. A region part whose content
/// changed keeps its old markers until its new content lands, and a region
/// part that the new revision no longer lists lets go of its markers at the
/// reload.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct MarkersLeft {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
    /// The IDs of the markers that left.
    pub ids: Vec<Uuid>,
}

/// Sent when a part of a section of a kind the game asked for arrives, with
/// its bytes.
///
/// A generator asks for a kind with
/// [`WorldFileGenerator::deliver_kind`](super::WorldFileGenerator::deliver_kind).
/// A section of that kind on the grid of the world is then delivered by its
/// parts:
///
/// - the one part of an unkeyed section arrives once, in the frame before
///   [`WorldFileReady`] or the same frame, and leaves only at a reload;
/// - each part of a region-keyed section arrives as the streaming reach of
///   the world first reaches its region, at the level of the part or a finer
///   one, and leaves with [`PartLeft`] once the reach no longer holds the
///   region;
/// - each part of a section keyed by region of columns arrives and leaves
///   in the same way, by the reach of its columns at every height;
/// - a name-keyed section is never delivered, and
///   [`WorldFile::read_part`](super::WorldFile::read_part) reads its parts.
///
/// The bytes are checked against the hash of the part and decompressed. The
/// world file keeps nothing of them, so a game that needs them later keeps
/// them itself, or reads them again with `read_part`. The message carries no
/// voxel range, and
/// [`WorldFile::region_range`](super::WorldFile::region_range) gives the
/// voxels a region key covers, and
/// [`WorldFile::columns_range`](super::WorldFile::columns_range) those of a
/// region of columns.
///
/// At a reload, a part whose content changed arrives again, with a
/// [`PartLeft`] in the same frame. A game reads `PartLeft` first, then
/// this. An unkeyed part sends both at the reload. A part keyed by region or
/// by region of columns sends both once its new content lands, and the game
/// keeps what it made of the old bytes until then. A part whose content is
/// unchanged sends nothing.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct PartArrived {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
    /// The ID of the section of the part.
    pub section: u64,
    /// The key of the part: [`PartKey::Unkeyed`] for the one part of an
    /// unkeyed section, [`PartKey::Region`] or [`PartKey::Columns`].
    pub key: PartKey,
    /// The bytes of the part, decompressed.
    pub bytes: Vec<u8>,
}

/// Sent when a part of a section of a kind the game asked for leaves.
///
/// It follows a [`PartArrived`] of the same part, and is sent when:
///
/// - the streaming reach of every world that asked for the kind no longer
///   reaches the region of a region part, or the region of columns of a part
///   keyed by one, which arrives again when a camera comes back;
/// - a reload removes the part, or its section;
/// - a reload changes the content of the part, which then arrives again in
///   a `PartArrived` of the same frame.
#[derive(Message, Clone, Debug)]
#[non_exhaustive]
pub struct PartLeft {
    /// The path of the world file, as its generator opened it, with `./`
    /// segments removed.
    pub path: AssetPath<'static>,
    /// The ID of the section of the part.
    pub section: u64,
    /// The key of the part: [`PartKey::Unkeyed`] for the one part of an
    /// unkeyed section, which leaves only at a reload, [`PartKey::Region`] or
    /// [`PartKey::Columns`].
    pub key: PartKey,
}
