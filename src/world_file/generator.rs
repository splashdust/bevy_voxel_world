//! The world-file generator
//!
//! This module holds [`WorldFileGenerator`], the generator that answers a
//! world from a world file. It is a thin layer over the loaded file it
//! shares with every generator that opened the same path, which does the
//! fetching and keeps the decoded regions.

use std::sync::Arc;

use bevy::asset::{AssetPath, AssetServer};
use bevy::prelude::*;

use super::format::is_bvw_kind;
use super::handle::WorldFile;
use super::loader::{Opener, Opening, Polling, WorldFileRegistry, DEFAULT_MAX_FETCHES};
use super::owners::{KindOwner, READ_BY_BVW};
use super::world_file_path;
use super::WorldFileMaterial;
use crate::prelude::{
    ChunkAnswer, ChunkKey, FillHint, StreamingReach, VoxelLookupFn, VoxelRange,
    VoxelWorldGenerator,
};

/// A generator that answers a world with the authored voxels of a world
/// file, which it reads through the asset source of the game.
///
/// [`new`](Self::new) takes the path of the directory of the world file and the
/// binding of its materials. A config returns it from
/// [`VoxelWorldConfig::generator`](crate::prelude::VoxelWorldConfig::generator),
/// and the world starts loading the file at startup. The [module
/// docs](super) say what the world reads and when.
///
/// Until the material table of the file is bound, and the part index of its
/// voxels and its fill hints are in, every chunk waits for data, and every
/// fill hint is [`FillHint::Unknown`]. Chunks above LOD level 0 wait for the
/// part index of the coarse copies of the file too. A file whose fill hints
/// or coarse copies are missing, stale or fail to load is read without them.
/// From then on:
///
/// - a chunk in a region the file doesn't list reads as
///   [`WorldVoxel::Unset`](crate::prelude::WorldVoxel::Unset), with no fetch,
///   so it shows as air, or as the fallback of the generator;
/// - a chunk the fill hints of the file give as all one voxel reads as that
///   voxel, with no fetch;
/// - any other chunk waits for data until the regions it reads are fetched.
///
/// A file whose sections a [kind owner](super#kind-owners) claims answers
/// every chunk `NotYet` until its owners have installed it, while its fill
/// hints go on as above.
///
/// The generator hints a chunk [`FillHint::Uniform`] only when the chunk and
/// the 26 chunks beside it are all the same voxel, and `Unknown` otherwise.
/// So at the edge of authored content, a fallback under the file answers
/// the border voxels the file leaves unset, and the file answers the ones it
/// holds. Chunks above LOD level 0 are hinted in the same way.
///
/// A chunk above LOD level 0 reads the coarse copies of the file: the
/// voxels a far chunk samples, stored at coarse levels, so the far field
/// arrives in a handful of fetches. A file whose coarse copies are stale or
/// missing still reads every chunk exactly from finer levels. With a region
/// edge of 128, a level-5 chunk spans 512 level-0 regions even before its
/// border is counted. The generator logs one
/// warning per world file when that happens. A tool that writes world files
/// should write fresh coarse copies, as `bvw:coarse-voxels`, with every
/// revision.
///
/// A file that can't be read is failed, and answers no chunk and no fill
/// hint, so every chunk waits for data. The [module docs](super) list what
/// refuses a file.
///
/// It keeps the promise of
/// [`want`](crate::prelude::VoxelWorldGenerator::want): it keeps a decoded
/// region while any wanted key reads it, as well as while the streaming
/// reach reaches it, and never fetches it again meanwhile.
pub struct WorldFileGenerator<I> {
    path: AssetPath<'static>,
    /// The binding, until `attach` hands it to the loaded file.
    bind: Option<Arc<Binding<I>>>,
    max_fetches: usize,
    /// When the file polls its manifest.
    polling: Polling,
    markers: bool,
    /// The kinds of the game that the world wants delivered.
    kinds: Vec<String>,
    resident: bool,
    /// The kind owners registered on the generator.
    owners: Vec<KindOwner<I>>,
    file: Option<Opener<I>>,
}

/// The binding a game gives [`WorldFileGenerator::new`].
type Binding<I> = dyn Fn(&WorldFileMaterial) -> Option<I> + Send + Sync;

impl<I: Copy + Send + Sync + 'static> WorldFileGenerator<I> {
    /// Creates a generator of the world file whose directory is at `path`,
    /// binding each entry of its material table with `bind`.
    ///
    /// `path` is an asset path, such as `"levels/keep"` in the default
    /// source or `"levels://keep"` in a source named `levels`. It names a
    /// directory, so it has no label.
    ///
    /// `bind` runs once for each entry of the material table, when the table
    /// loads, and returns the material index of the game for the entry.
    /// Several entries can bind to one index. Binding by name or by material
    /// ID is one line:
    ///
    /// ```no_run
    /// # use bevy_voxel_world::world_file::WorldFileGenerator;
    /// let by_name = WorldFileGenerator::new("levels/keep", |material| {
    ///     ["stone", "brass"].iter().position(|name| *name == material.name())
    /// });
    /// let by_id = WorldFileGenerator::new("levels/keep", |material| Some(material.id()));
    /// ```
    ///
    /// An entry `bind` returns `None` for is unbound. A file with an unbound
    /// entry is refused, with one [`WorldFileError`] that names every unbound
    /// entry, and its chunks wait for data. A game that would rather load
    /// the file anyway returns a stand-in material for the entries it doesn't
    /// know.
    ///
    /// `bind` must be a pure function of the entry: it gives the same index
    /// for the same entry in every world and every run, never indices handed
    /// out in the order entries are seen. The edits of a world name voxels by
    /// their material index, so two worlds that bind one file differently
    /// would read the same edits as different materials. It binds by the
    /// name or ID of the entry, never by its properties or the fields of its
    /// material look, which can change between revisions of the file while the
    /// material stays the same.
    ///
    /// `bind` takes the record of the entry in the format crate as it is, so
    /// the editor binary of a game can hand the same binding to its editor.
    ///
    /// Generators on the same path share one loaded world file, and the
    /// binding of the generator that opens it first is the one used. A later
    /// binding runs over the table too, and a warning names every entry it
    /// gives another index.
    ///
    /// [`WorldFileError`]: super::WorldFileError
    ///
    /// # Panics
    ///
    /// Panics on a path that doesn't parse as an asset path, or that has a
    /// label, after a `#`.
    pub fn new(
        path: impl Into<AssetPath<'static>>,
        bind: impl Fn(&WorldFileMaterial) -> Option<I> + Send + Sync + 'static,
    ) -> Self {
        Self {
            path: world_file_path(path),
            bind: Some(Arc::new(bind)),
            max_fetches: DEFAULT_MAX_FETCHES,
            polling: Polling::WhileWatching,
            markers: true,
            kinds: Vec::new(),
            resident: false,
            owners: Vec::new(),
            file: None,
        }
    }

    /// Sets how many files of the world file are fetched at once, at most.
    /// It is 8 unless set, and at least 1.
    ///
    /// Every fetch counts until its file is checked and decoded. On the web,
    /// decoding runs on the main thread between frames, so a lower cap keeps
    /// each burst of decoding short, and a higher one loads a fast
    /// connection sooner.
    ///
    /// When several generators open the same world file, the first one to
    /// open it sets the cap they share. A later generator that sets another
    /// cap is logged with a warning.
    pub fn max_fetches(mut self, n: usize) -> Self {
        self.max_fetches = n.max(1);
        self
    }

    /// Stops the world file fetching and delivering markers for this world,
    /// for a world that doesn't use them.
    ///
    /// When several generators open the same world file, the file fetches
    /// and delivers markers unless every one of them calls this. Markers then
    /// arrive and leave by the streaming reach of the worlds that want them.
    pub fn without_markers(mut self) -> Self {
        self.markers = false;
        self
    }

    /// Forces the world file to poll its manifest, with `true`, or never to
    /// poll it, with `false`.
    ///
    /// Unless forced, the world file polls while the asset server of Bevy
    /// watches for changes, as it does with the `file_watcher` feature, or
    /// with `watch_for_changes_override` on the `AssetPlugin`. Polling reads
    /// `manifest.json` again about once a second, and reloads when its bytes
    /// changed, as [`WorldFile::reload`] does. It works on every asset
    /// source, the web included, and needs no watcher. On the web, the host
    /// must serve `manifest.json` with caching off, or the browser answers a
    /// poll with the manifest it read before.
    ///
    /// A poll that finds a manifest the world file refuses reports it once,
    /// and the world file goes on answering from the revision it has. A poll
    /// that finds the manifest unchanged does nothing.
    ///
    /// When several generators open the same world file, the first one to
    /// open it decides. A later generator that asks for something else is
    /// logged with a warning.
    pub fn poll_manifest(mut self, poll: bool) -> Self {
        self.polling = if poll {
            Polling::Always
        } else {
            Polling::Never
        };
        self
    }

    /// Delivers the sections of kind `kind` to the game, by the streaming
    /// reach of this world, as [`PartArrived`] and [`PartLeft`] messages.
    ///
    /// `kind` is a kind of the game, such as `"mygame:chests"`. Every section
    /// of that kind on the grid of the world is delivered by its parts:
    ///
    /// - the one part of an unkeyed section arrives before
    ///   [`WorldFileReady`], which waits for it;
    /// - each part of a region-keyed section arrives as the reach first
    ///   reaches its region, and leaves once the reach no longer holds it, as
    ///   markers do;
    /// - each part of a section keyed by region of columns arrives and
    ///   leaves in the same way, by the reach of its columns at every height;
    /// - a name-keyed section isn't delivered.
    ///
    /// The world file keeps nothing of the bytes it delivers. Any part of any
    /// section, on any grid, can also be read when the game needs it, with
    /// [`WorldFile::read_part`]. A kind of the crate, under `bvw:`, isn't
    /// delivered this way, and is ignored with a warning.
    ///
    /// When several generators open the same world file, a kind is delivered
    /// if any of them asks for it, by the reaches of the worlds that asked.
    /// Call this once for each kind.
    ///
    /// [`PartArrived`]: super::PartArrived
    /// [`PartLeft`]: super::PartLeft
    /// [`WorldFileReady`]: super::WorldFileReady
    pub fn deliver_kind(mut self, kind: impl Into<String>) -> Self {
        let kind = kind.into();
        if is_bvw_kind(&kind) {
            warn!(
                "world file {}: the kind {kind} belongs to the crate, and isn't delivered \
                 with deliver_kind",
                self.path
            );
        } else if !self.kinds.contains(&kind) {
            self.kinds.push(kind);
        }
        self
    }

    /// Holds the whole world file in memory, for a world that streams no
    /// chunks but reads its voxels, such as a headless server built with
    /// [`VoxelWorldPlugin::minimal`](crate::prelude::VoxelWorldPlugin::minimal).
    ///
    /// Such a world has no camera, so it wants no chunks, and a lift, a stamp
    /// or a check for dislodged fragments over a file that isn't resident
    /// meets voxels that aren't loaded. A resident file loads them all:
    ///
    /// - every region of authored voxels is fetched, once the manifest and
    ///   the indexes are in, and kept until the file reloads. Regions the
    ///   world wants for its chunks are still fetched first;
    /// - every region part of a delivered section, markers included, arrives
    ///   as if the cameras reached the whole file, and never leaves but at a
    ///   reload;
    /// - [`WorldFileReady`] arrives only once every region and every part is
    ///   in, so from then on the file leaves no chunk waiting for data, except
    ///   over a region that failed for good;
    /// - a reload loads every region that changed before the file switches to
    ///   the new revision, so the switch, in one frame, leaves nothing
    ///   waiting either.
    ///
    /// The coarse copies of the file still load by what the cameras reach,
    /// since a world with no camera reads none of them.
    ///
    /// The memory a resident file takes grows with all of its regions, so it
    /// suits a server, or a small level behind a loading screen that should
    /// show no holes once it shows.
    ///
    /// A region or part that fails for good doesn't hold back
    /// [`WorldFileReady`]. The file reports it with a [`WorldFileError`] and
    /// becomes ready without it. The chunks of a failed region then wait for
    /// data after ready, and show a hole, as they do in a streamed file, until
    /// a reload loads the region. A region failing in passing is retried, and
    /// holds back [`WorldFileReady`] until it loads.
    ///
    /// When several generators open the same world file, the file is
    /// resident if any of them calls this.
    ///
    /// [`WorldFileReady`]: super::WorldFileReady
    /// [`WorldFileError`]: super::WorldFileError
    pub fn resident(mut self) -> Self {
        self.resident = true;
        self
    }

    /// Registers `owner` on the generator, so that it reads the sections of
    /// its kinds for the world of this generator, as the [module
    /// docs](super#kind-owners) say.
    ///
    /// A generator takes any number of owners, each claiming kinds of its
    /// own. A kind may be owned and delivered with
    /// [`deliver_kind`](Self::deliver_kind) too, and each then works as if
    /// the other weren't there.
    ///
    /// # Panics
    ///
    /// Panics, naming what clashed:
    ///
    /// - when `owner`, or a clone of it, is registered on another generator,
    ///   which may be on another world file. An owner belongs to the one
    ///   generator it is registered on, until that generator is dropped;
    /// - when another owner on this generator claims a kind `owner` claims;
    /// - when `owner` claims a kind the world file reads itself: `bvw:voxels`,
    ///   `bvw:coarse-voxels`, `bvw:fill-hints`, `bvw:materials`, `bvw:markers`
    ///   or `bvw:images`.
    pub fn with_owner(mut self, owner: KindOwner<I>) -> Self {
        for kind in owner.kinds() {
            assert!(
                !READ_BY_BVW.contains(&kind.as_str()),
                "a kind owner registered on a generator of the world file {} claims {kind}, \
                 which the world file reads itself",
                self.path
            );
            assert!(
                !self.owners.iter().any(|other| other.kinds().contains(kind)),
                "two kind owners registered on a generator of the world file {} claim \
                 {kind}, and a kind has one owner on a generator",
                self.path
            );
        }
        owner.register(&self.path);
        self.owners.push(owner);
        self
    }

    /// Returns the handle of the world file of the generator, or `None` until
    /// the world attaches the generator, at startup.
    pub fn world_file(&self) -> Option<WorldFile<I>> {
        self.file
            .as_ref()
            .map(|opener| WorldFile::new(opener.file().clone()))
    }
}

impl<I: Copy + PartialEq + Send + Sync + 'static> VoxelWorldGenerator<I>
    for WorldFileGenerator<I>
{
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        match &self.file {
            Some(opener) => opener.chunk(key),
            None => ChunkAnswer::NotYet,
        }
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        match &self.file {
            Some(opener) => opener.file().fill_hint(key),
            None => FillHint::Unknown,
        }
    }

    fn want(&self, wanted: &[ChunkKey]) {
        if let Some(file) = &self.file {
            file.want(wanted);
        }
    }

    fn reach(&self, reach: &StreamingReach) {
        if let Some(file) = &self.file {
            file.reach(reach);
        }
    }

    /// Returns the voxel ranges that the last swaps of the world file to a
    /// new revision changed. Every generator on the file returns the same
    /// ranges, each to its own world.
    fn take_invalidations(&self) -> Vec<VoxelRange> {
        match &self.file {
            Some(opener) => opener.take_invalidations(),
            None => Vec::new(),
        }
    }

    /// Opens the world file, or finds it open already when another
    /// generator opened its path with the same material index, and starts
    /// fetching its manifest.
    ///
    /// # Panics
    ///
    /// Panics when the app has no `AssetServer`, which the `AssetPlugin` of
    /// Bevy adds.
    fn attach(&mut self, world: &mut World) {
        if self.file.is_some() {
            return;
        }
        let server = world
            .get_resource::<AssetServer>()
            .cloned()
            .unwrap_or_else(|| {
                panic!(
                "the world file {} is read through Bevy's AssetServer, and the app has \
                 none: add AssetPlugin, which DefaultPlugins has",
                self.path
            )
            });
        let bind = self.bind.take().expect("the binding is taken only here");
        let check = bind.clone();
        let opening = Opening {
            bind: Box::new(move |material| bind(material)),
            check: Box::new(move |material, first| check(material) == first),
            max_fetches: self.max_fetches,
            polling: self.polling,
            markers: self.markers,
            kinds: self.kinds.clone(),
            resident: self.resident,
            owners: self.owners.clone(),
        };
        let mut registry = world.get_resource_or_init::<WorldFileRegistry<I>>();
        self.file = Some(registry.open(self.path.clone(), &server, opening));
    }
}

/// A generator that is dropped lets go of its kind owners, so that another
/// generator can take them.
impl<I> Drop for WorldFileGenerator<I> {
    fn drop(&mut self) {
        for owner in &self.owners {
            owner.release();
        }
    }
}
