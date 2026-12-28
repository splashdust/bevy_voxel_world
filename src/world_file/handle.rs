//! The handle of a loaded world file
//!
//! This module holds what a game reads a loaded world file through:
//! [`WorldFiles`], the system param that finds a file by its path, and
//! [`WorldFile`], the handle it returns, with the types the methods of the
//! handle return.

use std::collections::HashMap;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use bevy::asset::AssetPath;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;

use bevy::asset::uuid::Uuid;

use super::delivery::{columns_range, region_range};
use super::format::derived::Derivation;
use super::format::geometry;
use super::format::manifest::SectionEntry;
use super::format::ObjectRef;
use super::loader::{LoadedFile, WorldFileRegistry};
use super::{
    world_file_path, ColumnsKey, ContentHash, PartKey, ReadPartError, RegionKey,
    WorldFileIdentity, WorldFileMarker, WorldFileMaterial, WorldFileProblem,
};
#[cfg(feature = "light_propagation")]
use crate::prelude::Emission;
use crate::prelude::VoxelRange;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

/// Finds the loaded world files of material index `I` by their paths.
///
/// A world file is loaded once the [`WorldFileGenerator`] of a world opens it,
/// at startup.
///
/// [`WorldFileGenerator`]: super::WorldFileGenerator
#[derive(SystemParam)]
pub struct WorldFiles<'w, I: Copy + Send + Sync + 'static> {
    registry: Res<'w, WorldFileRegistry<I>>,
}

impl<I: Copy + Send + Sync + 'static> WorldFiles<'_, I> {
    /// Returns the handle of the world file at `path`, or `None` when no
    /// generator has opened it.
    ///
    /// `path` names the file as its generator does. `./keep` names the same
    /// file as `keep`.
    pub fn get(&self, path: impl Into<AssetPath<'static>>) -> Option<WorldFile<I>> {
        self.registry
            .get(&world_file_path(path))
            .map(|file| WorldFile { file })
    }
}

/// A handle to a loaded world file. Cloning it is cheap, and every clone
/// reads the same file.
///
/// The handle keeps the loaded file alive, so a game that holds one keeps
/// the decoded regions of the file in memory too.
pub struct WorldFile<I> {
    file: Arc<LoadedFile<I>>,
}

impl<I> Clone for WorldFile<I> {
    fn clone(&self) -> Self {
        Self {
            file: self.file.clone(),
        }
    }
}

impl<I: Copy + Send + Sync + 'static> WorldFile<I> {
    pub(crate) fn new(file: Arc<LoadedFile<I>>) -> Self {
        Self { file }
    }

    /// Returns the path of the world file, as its generator opened it, with
    /// `./` segments removed.
    pub fn path(&self) -> &AssetPath<'static> {
        self.file.path()
    }

    /// Returns whether the world file is still loading, ready, or failed.
    pub fn state(&self) -> WorldFileState {
        self.file.state()
    }

    /// Returns the identity of the world file, or `None` until its manifest is
    /// in.
    ///
    /// It is known before the file is ready. Two loads of the same files
    /// give the same identity, and any change to the file gives a new one,
    /// so a game can store it beside what it saves to tell which revision
    /// of the file that was made over.
    pub fn identity(&self) -> Option<WorldFileIdentity> {
        self.file.identity()
    }

    /// Returns the material table of the world file, bound to the material
    /// index, or `None` until it is in.
    pub fn materials(&self) -> Option<BoundMaterials<I>> {
        self.file.materials()
    }

    /// Returns the namespaced fields of the manifest, such as `"mygame:title"`,
    /// or `None` until the manifest is in.
    ///
    /// These are user data, which the world file keeps for the game and
    /// never reads. Each call clones the fields, which are meant to be small
    /// values.
    pub fn fields(&self) -> Option<Map<String, Value>> {
        self.file.fields()
    }

    /// Returns the namespaced field `key` of the manifest, read as a `T`, or
    /// `None` when the manifest has no such field or isn't in yet.
    ///
    /// ```no_run
    /// # use bevy_voxel_world::world_file::WorldFile;
    /// # fn title(file: &WorldFile<u8>) -> Option<String> {
    /// file.field::<String>("mygame:title")?.ok()
    /// # }
    /// ```
    pub fn field<T: DeserializeOwned>(
        &self,
        key: &str,
    ) -> Option<Result<T, serde_json::Error>> {
        field_of(&self.fields()?, key)
    }

    /// Returns the voxels that the voxels of the world file may cover: every
    /// level-0 region the file lists.
    ///
    /// Outside these bounds the world file answers only
    /// [`WorldVoxel::Unset`](crate::prelude::WorldVoxel::Unset). Inside them
    /// it can answer `Unset` too, where its voxels are unauthored.
    ///
    /// It is `None` until the file answers for chunks, once its material
    /// table is bound and the part index of its voxels and its fill hints
    /// are in. It is `None` too when the file lists no region. The coarse
    /// copies of the file don't hold it back.
    pub fn bounds(&self) -> Option<VoxelRange> {
        self.file.bounds()
    }

    /// Returns the marker of ID `id`, if the world file holds it.
    ///
    /// The world file holds every marker of its unkeyed markers sections,
    /// and every marker of a region-keyed section that has arrived and not
    /// left, as [`MarkersArrived`](super::MarkersArrived) and
    /// [`MarkersLeft`](super::MarkersLeft) tell. The searches of the handle
    /// find only the markers it holds.
    pub fn marker(&self, id: Uuid) -> Option<WorldFileMarker> {
        self.file.marker(id)
    }

    /// Returns every marker the world file holds, in no particular order.
    ///
    /// Each search of the handle looks at every marker held, so its cost
    /// grows with them.
    pub fn markers(&self) -> Vec<WorldFileMarker> {
        self.file.markers_where(|_| true)
    }

    /// Returns the markers the world file holds whose location is in `range`: a
    /// voxel in it, a range sharing a voxel with it, or a point within it. A
    /// marker of unknown location is in no range.
    pub fn markers_in(&self, range: VoxelRange) -> Vec<WorldFileMarker> {
        self.file.markers_in(range)
    }

    /// Returns the markers the world file holds of class `class`, such as
    /// `"chest"`.
    pub fn markers_of_class(&self, class: &str) -> Vec<WorldFileMarker> {
        self.file.markers_where(|marker| marker.class() == class)
    }

    /// Returns every section of the world file, in the order of its manifest,
    /// or `None` until the manifest is in.
    ///
    /// It lists every section, including those the world file skips or
    /// can't use, such as a section of an unknown kind of the crate or one
    /// on another grid. Each [`WorldFileSection`] tells the kind, the form and
    /// the parts of its section. Each call clones the description of every
    /// section, but the lists of parts are shared.
    pub fn sections(&self) -> Option<Vec<WorldFileSection>> {
        self.file.sections()
    }

    /// Reads the part of section `section` at `key`, and gives its bytes,
    /// checked against the hash of the part and decompressed.
    ///
    /// It reads source sections and fresh derived sections on any grid,
    /// including parts of a name-keyed section, which is never delivered
    /// any other way:
    ///
    /// ```no_run
    /// # use bevy::tasks::IoTaskPool;
    /// # use bevy_voxel_world::world_file::{PartKey, WorldFile};
    /// # fn load(file: &WorldFile<u8>) {
    /// let read = file.read_part(4, PartKey::Name("textures/stone.png".into()));
    /// IoTaskPool::get()
    ///     .spawn(async move {
    ///         match read.await {
    ///             Ok(bytes) => println!("{} bytes", bytes.len()),
    ///             Err(error) => println!("{error}"),
    ///         }
    ///     })
    ///     .detach();
    /// # }
    /// ```
    ///
    /// The part is fetched from the call on, whether or not the future is
    /// polled yet, and dropping the future stops the fetch unless it is in
    /// flight already. A part is fetched after the manifest, the material
    /// table and the part indexes, and before any region of voxels. Two reads
    /// of one part at once share one fetch, and nothing of the part is kept
    /// once the future has its bytes.
    ///
    /// The systems that serve world files answer the future, in the
    /// `PreUpdate` schedule, so awaiting it on the main thread with
    /// `block_on` would wait forever. Await it in a task, or poll it from a
    /// system each frame.
    ///
    /// A read waits while the world file is still loading what it needs,
    /// and while a fetch fails in passing. It gives an error when the world
    /// file failed, when the section or the key isn't listed, when the
    /// section is stale or stores its parts in a form this reader can't read,
    /// or when the part or the part index of its section fails for good.
    pub fn read_part(
        &self,
        section: u64,
        key: PartKey,
    ) -> impl std::future::Future<Output = Result<Vec<u8>, ReadPartError>> + Send + 'static
    {
        self.file.read_part(section, key)
    }

    /// Reads `manifest.json` of the world file again, and loads the revision
    /// it names. It returns at once, and the outcome arrives as messages.
    ///
    /// - A new revision loads beside the one the world file has, which keeps
    ///   answering until every up-front piece of the new one is in. The file
    ///   then swaps to it in one frame, and sends [`WorldFileReloaded`]. Only
    ///   the chunks whose voxels or fill hints changed regenerate, and they
    ///   keep showing their old meshes until their new voxels arrive. Voxel
    ///   edits stay as they are.
    /// - A revision that is refused, or misses a piece it can't do without,
    ///   leaves the world file on the revision it has, with one
    ///   [`WorldFileError`] saying why. [`state`](Self::state) and
    ///   [`identity`](Self::identity) stay as they were.
    /// - An unchanged manifest reloads nothing, but the world file forgets
    ///   which files failed for good, and fetches them again where the world
    ///   still needs them. So a reload is also a retry, for example after a
    ///   missing file is restored.
    ///
    /// Before the world file answers any chunk, a new revision replaces the
    /// one loading, with no swap. A world file also reloads by itself when
    /// it polls its manifest, as
    /// [`WorldFileGenerator::poll_manifest`](super::WorldFileGenerator::poll_manifest)
    /// describes.
    ///
    /// [`WorldFileReloaded`]: super::WorldFileReloaded
    /// [`WorldFileError`]: super::WorldFileError
    pub fn reload(&self) {
        self.file.reload();
    }

    /// Returns the voxels the region of `key` covers, or `None` until the
    /// manifest is in.
    ///
    /// A region key is a position on the region grid of the world file, and
    /// an LOD level. Its region spans a number of voxels on each axis that
    /// the world file sets, times `2^level`. So in a world file whose level-0
    /// regions span 128 voxels, the region at `[1, 0, -2]` at level 1 covers
    /// the voxels from `[128, 0, -256]` up to, but not including,
    /// `[384, 256, 0]`.
    ///
    /// A game reads the voxels a [`PartArrived`](super::PartArrived) of a
    /// region-keyed part belongs to with this, since the message carries
    /// only the key.
    pub fn region_range(&self, key: RegionKey) -> Option<VoxelRange> {
        Some(region_range(key, self.file.region_edge()?))
    }

    /// Returns the key of the region at LOD level `level` that holds the voxel
    /// `position`, or `None` until the manifest is in.
    ///
    /// It is the region that [`region_range`](Self::region_range) gives the
    /// voxel in. So in a world file whose level-0 regions span 128 voxels,
    /// the voxel `[-1, 5, 300]` is in the region at `[-1, 0, 2]` at level 0,
    /// and in the region at `[-2, 0, 2]` at level 1.
    pub fn region_at(&self, position: IVec3, level: u8) -> Option<RegionKey> {
        Some(geometry::region_at(
            position,
            level,
            self.file.region_edge()?,
        ))
    }

    /// Returns the voxels the region of columns of `key` covers, at every
    /// height, or `None` until the manifest is in.
    ///
    /// A region of columns is a square of the region grid of the world file
    /// seen from above, at an LOD level, and its key gives its position
    /// `[x, z]` on the grid. It spans the columns of a region on each axis,
    /// times `2^level`, and its y runs from `i32::MIN` up to `i32::MAX`. So
    /// in a world file whose level-0 regions span 128 voxels, the region of
    /// columns at `[1, -2]` at level 1 covers the voxels from
    /// `[128, i32::MIN, -256]` up to, but not including,
    /// `[384, i32::MAX, 0]`.
    ///
    /// A game reads the columns a [`PartArrived`](super::PartArrived) of a
    /// part keyed by region of columns belongs to with this, since the
    /// message carries only the key.
    pub fn columns_range(&self, key: ColumnsKey) -> Option<VoxelRange> {
        Some(columns_range(key, self.file.region_edge()?))
    }

    /// Returns the key of the region of columns at LOD level `level` that
    /// holds the column `column`, or `None` until the manifest is in.
    ///
    /// A column is the voxels at one `[x, z]`, at every height, and
    /// `column` gives its x and its z, as [`IVec3::xz`](bevy::math::Vec3Swizzles::xz) does. It is the
    /// region of columns that [`columns_range`](Self::columns_range) gives
    /// the column in. So in a world file whose level-0 regions span 128
    /// voxels, the column `[-1, 300]` is in the region of columns at
    /// `[-1, 2]` at level 0, and in the one at `[-8, 0]` at level 3.
    pub fn columns_at(&self, column: IVec2, level: u8) -> Option<ColumnsKey> {
        Some(geometry::columns_at(
            column,
            level,
            self.file.region_edge()?,
        ))
    }
}

/// A section of a world file, as [`WorldFile::sections`] describes it.
///
/// A section is one unit of the content of a world file, with one kind and
/// one encoding. Its content is in parts, which
/// [`WorldFile::read_part`] reads by their keys.
#[derive(Clone, Debug)]
pub struct WorldFileSection {
    id: u64,
    kind: String,
    encoding: String,
    compression: String,
    required: bool,
    derivation: Option<Derivation>,
    attributes: Map<String, Value>,
    fields: Map<String, Value>,
    parts: Option<Arc<[SectionPart]>>,
}

impl WorldFileSection {
    pub(crate) fn new(entry: &SectionEntry, parts: Option<Arc<[SectionPart]>>) -> Self {
        Self {
            id: entry.id(),
            kind: entry.kind().to_owned(),
            encoding: entry.encoding().to_owned(),
            compression: entry.compression().to_owned(),
            required: entry.is_required(),
            derivation: entry.derivation(),
            attributes: entry.attributes().clone(),
            fields: entry.namespaced_fields(),
            parts,
        }
    }

    /// Returns the section ID, unique within the world file.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the kind of the section, as `namespace:name`, such as
    /// `bvw:voxels` or `mygame:chests`.
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// Returns how the content of the section is laid out as bytes: a
    /// namespaced name, such as `bvw:paletted`, or a media type, such as
    /// `application/json`.
    pub fn encoding(&self) -> &str {
        &self.encoding
    }

    /// Returns how each part of the section is compressed, such as `none` or
    /// `deflate`. [`WorldFile::read_part`] gives the bytes decompressed.
    pub fn compression(&self) -> &str {
        &self.compression
    }

    /// Returns whether a reader must be able to use the section to read the
    /// world file at all.
    ///
    /// Only a source section of a kind of the crate can be required. A
    /// section of any other kind, or a derived section, reads as optional,
    /// whatever the file says.
    pub fn is_required(&self) -> bool {
        self.required
    }

    /// Returns whether the section is derived: built from other sections of the
    /// file, such as coarse copies of its voxels.
    pub fn is_derived(&self) -> bool {
        self.derivation.is_some()
    }

    /// Returns whether the section is derived and stale: a section it was built
    /// from has changed since, or is gone. The world file never reads a stale
    /// section. A section that isn't derived is never stale.
    pub fn is_stale(&self) -> bool {
        self.derivation.is_some_and(|derivation| !derivation.fresh)
    }

    /// Returns the attributes of the section: the small values its kind
    /// defines, such as the grid its content is on.
    pub fn attributes(&self) -> &Map<String, Value> {
        &self.attributes
    }

    /// Returns the namespaced fields of the entry of the section in the
    /// manifest.
    ///
    /// These are user data, which the world file keeps for the game and
    /// never reads.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.fields
    }

    /// Returns the namespaced field `key` of the entry of the section, read as
    /// a `T`, or `None` when the entry has no such field.
    pub fn field<T: DeserializeOwned>(
        &self,
        key: &str,
    ) -> Option<Result<T, serde_json::Error>> {
        field_of(&self.fields, key)
    }

    /// Returns the parts of the section, in the order the world file lists
    /// them, or `None` while they aren't known.
    ///
    /// An unkeyed section has one part, of key [`PartKey::Unkeyed`]. The
    /// parts of a keyed section are listed in its part index, which the
    /// world file reads before it is ready. They are `None` when that index
    /// isn't read:
    ///
    /// - the index failed to load, or is malformed;
    /// - the section stores its parts in a form this reader doesn't know;
    /// - the section is of a kind of the crate that the world file doesn't
    ///   read, such as markers in a world that opted out of them. Reading a
    ///   part of the section with [`WorldFile::read_part`] reads its index
    ///   too.
    pub fn parts(&self) -> Option<&[SectionPart]> {
        self.parts.as_deref()
    }
}

/// A part of a section of a world file: its key and the hash of its content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionPart {
    pub(crate) key: PartKey,
    pub(crate) object: ObjectRef,
}

impl SectionPart {
    pub(crate) fn new(key: PartKey, object: ObjectRef) -> Self {
        Self { key, object }
    }

    /// Returns the key of the part, by which [`WorldFile::read_part`] reads it.
    pub fn key(&self) -> &PartKey {
        &self.key
    }

    /// Returns the hash of the content of the part, as stored.
    ///
    /// Two parts with the same hash hold the same bytes, so a game that
    /// keeps what it read by this hash reads each content once.
    pub fn hash(&self) -> ContentHash {
        self.object.hash
    }
}

/// Whether a world file is still loading, ready, or failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorldFileState {
    /// The manifest, the material table, the part indexes, the unkeyed
    /// markers or the unkeyed parts of a delivered kind of the world file
    /// aren't in yet. Its chunks wait for data until the table and the part
    /// index of the voxels are in.
    Loading,
    /// The manifest, the bound material table, the part indexes, the unkeyed
    /// markers and the unkeyed parts of each delivered kind are in, and every
    /// kind owner checked its unkeyed parts and installed the revision.
    /// [`WorldFileReady`](super::WorldFileReady) was sent.
    Ready,
    /// The world file can't be read, for the reason the problem gives. A
    /// [`WorldFileError`](super::WorldFileError) carrying the same problem was
    /// sent.
    ///
    /// A failed file answers no chunk and gives no fill hint, so every chunk
    /// of its world waits for data, and the world never shows a voxel the
    /// file may not hold. The game decides what to do, for example by
    /// telling the player, or by giving the world another generator.
    Failed(WorldFileProblem),
}

/// Returns the light the material table entry `material` suggests, or
/// `None` for no light.
#[cfg(feature = "light_propagation")]
fn suggested_emission(material: &WorldFileMaterial) -> Option<Emission> {
    let level = material.emission().filter(|&level| level > 0.0)?;
    let emission = Emission::level(level);
    Some(match material.light_color() {
        Some([r, g, b]) => emission.with_color(Color::linear_rgb(r, g, b)),
        None => emission,
    })
}

/// Reads the field `key` of `fields` as a `T`.
fn field_of<T: DeserializeOwned>(
    fields: &Map<String, Value>,
    key: &str,
) -> Option<Result<T, serde_json::Error>> {
    fields.get(key).map(T::deserialize)
}

/// The material table of a world file, each entry beside the material index
/// that the binding of the game gave it. Cloning it is cheap.
pub struct BoundMaterials<I> {
    entries: Arc<[(WorldFileMaterial, I)]>,
    /// Whether [`emissive_materials`](Self::emissive_materials) warned of
    /// conflicting emissions, which it does once per table.
    warned: Arc<AtomicBool>,
}

impl<I> Clone for BoundMaterials<I> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            warned: self.warned.clone(),
        }
    }
}

impl<I: Copy> BoundMaterials<I> {
    pub(crate) fn new(entries: Vec<(WorldFileMaterial, I)>) -> Self {
        Self {
            entries: entries.into(),
            warned: Arc::default(),
        }
    }

    /// Returns the emission each material index gets from the suggestions of
    /// the table, ready to return from
    /// [`VoxelWorldConfig::emissive_materials`](crate::prelude::VoxelWorldConfig::emissive_materials).
    ///
    /// A world reads emissions only from its config, so the suggestions of the
    /// file change no light until the game adopts them:
    ///
    /// ```no_run
    /// # use bevy::prelude::*;
    /// # use bevy_voxel_world::prelude::*;
    /// # use bevy_voxel_world::world_file::{WorldFileReady, WorldFiles};
    /// # #[derive(Resource, Clone, Default)]
    /// # struct Keep { emissive: Vec<(u8, Emission)> }
    /// fn adopt_emissions(
    ///     mut ready: MessageReader<WorldFileReady>,
    ///     files: WorldFiles<u8>,
    ///     mut config: ResMut<Keep>,
    /// ) {
    ///     for message in ready.read() {
    ///         let materials = files.get(message.path.clone()).and_then(|file| file.materials());
    ///         if let Some(materials) = materials {
    ///             config.emissive = materials.emissive_materials();
    ///         }
    ///     }
    /// }
    /// ```
    ///
    /// Each emission is built from the [`emission`](WorldFileMaterial::emission)
    /// and the [`light_color`](WorldFileMaterial::light_color) of its entry.
    /// An index that no entry suggests any light for is left out.
    ///
    /// Several entries bound to one index may suggest different emissions.
    /// The index then takes the suggestion of the entry with the lowest
    /// material ID, and the first call logs one warning naming the entries.
    #[cfg(feature = "light_propagation")]
    pub fn emissive_materials(&self) -> Vec<(I, Emission)>
    where
        I: PartialEq,
    {
        let mut by_id: Vec<_> = self.entries.iter().collect();
        by_id.sort_by_key(|(material, _)| material.id());
        let mut chosen: Vec<(I, Option<Emission>, &WorldFileMaterial)> = Vec::new();
        let mut conflicts = Vec::new();
        for (material, index) in by_id {
            let emission = suggested_emission(material);
            match chosen.iter().find(|(chosen, ..)| chosen == index) {
                Some((_, first, winner)) if *first != emission => {
                    conflicts.push(format!(
                        "{:?} (ID {}) takes the emission of {:?} (ID {})",
                        material.name(),
                        material.id(),
                        winner.name(),
                        winner.id()
                    ))
                }
                Some(_) => {}
                None => chosen.push((*index, emission, material)),
            }
        }
        if !conflicts.is_empty()
            && !self.warned.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            warn!(
                "world file materials bound to one material index suggest different \
                 emissions, and the lowest material ID wins: {}",
                conflicts.join(", ")
            );
        }
        chosen
            .into_iter()
            .filter_map(|(index, emission, _)| Some((index, emission?)))
            .collect()
    }

    /// Iterates over the entries of the table with their material indices, in
    /// the order of the table.
    pub fn iter(&self) -> impl Iterator<Item = (&WorldFileMaterial, I)> {
        self.entries
            .iter()
            .map(|(material, index)| (material, *index))
    }

    /// Returns the material index of material ID `id`, if the table has it.
    pub fn index_of(&self, id: u32) -> Option<I> {
        self.iter()
            .find(|(material, _)| material.id() == id)
            .map(|(_, index)| index)
    }

    /// Returns how many entries the table has.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the table has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the material index of each material ID.
    pub(crate) fn by_id(&self) -> HashMap<u32, I> {
        self.iter()
            .map(|(material, index)| (material.id(), index))
            .collect()
    }
}
