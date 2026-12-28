//! Loading a world file through the asset source of the game
//!
//! This module holds [`LoadedFile`], one world file as the generators that
//! opened it share it, and [`WorldFileRegistry`], which finds the loaded
//! file of a path. A loaded file fetches the files it needs straight through
//! the reader of the asset source, on the IO task pool of Bevy, and
//! [`WorldFileRegistry::serve`] polls those fetches once per frame on the
//! main thread.
//!
//! # Fetching
//!
//! A loaded file has at most `max_fetches` fetches in flight. A fetch holds
//! its slot from the request until its bytes are checked against their hash
//! and decoded, since each fetch task does both. On the web the task runs on
//! the main thread, so the cap also bounds how long a burst of decoding
//! stalls a frame.
//!
//! Each free slot goes to the first of these with something waiting:
//!
//! 1. the up-front pieces, of the current revision and then of a staged one:
//!    the manifest, then the material table, the part
//!    index of the voxels, the hint table of their fill hints and the part
//!    index of their coarse copies, once the manifest names them, then the
//!    part index of each section of a kind of the game. When a world wants
//!    markers, the part indexes and the unkeyed parts of the markers sections
//!    come up front too, and so do the unkeyed parts of each kind of the game
//!    that a world asks for. The unkeyed parts of the sections that kind
//!    owners take come last, after the material table their checks need,
//!    with the part index of the precomputed columns an owner takes;
//! 2. the parts that pulls read, in the order the game asked for them, and
//!    the part index of a section that a pull reads, when no up-front piece
//!    brings it;
//! 3. the regions that the wanted chunk keys read, at level 0 or in the
//!    coarse copies, and the regions of columns that the keys wanted through
//!    a [`RegionsOfColumns`] handle read, in the order of the wanted lists.
//!    Each generator on the file passes on the list of its own world, and
//!    each handle has a list of its own. The lists are taken in turn: the
//!    first key of each list, then the second key of each, and so on;
//! 4. in a resident file, every other level-0 region of the voxels, in the
//!    order of their part index, then every region of columns, as stored,
//!    then the level-0 regions and the changed regions of columns of a
//!    staged revision that the swap can't carry over;
//! 5. the parts of delivered sections, keyed by region or by region of
//!    columns, that the streaming reach wants, nearest a camera first, as
//!    [`Delivery`] decides.
//!
//! Regions never take the last free slot while a delivered part waits with
//! none in flight. Without that, a camera flying on keeps every slot busy
//! with the chunks it wants next, and markers stop arriving.
//!
//! Nothing is fetched that no wanted key, delivered part or pull needs. A
//! region still waiting when no key wants it any more is never requested. A
//! fetch in flight always runs to its end, since dropping its task would
//! cancel it. A region or a part that lands when nothing keeps it is dropped
//! without being checked or decoded.
//!
//! # Delivery
//!
//! The delivered sections are the markers sections, when a world wants
//! markers, and the sections of each kind of the game that a world asks for
//! with `deliver_kind`, on the grid of the world. Their unkeyed parts are
//! up-front pieces, so the file is ready only once they arrived. Their region
//! parts arrive and leave by the reaches of the worlds that want them, and
//! only once the file is ready, so unkeyed parts always arrive first.
//!
//! The markers of both are kept in a [`MarkerStore`] for the handle to
//! search. The bytes of a part of a kind of the game go to the game as a
//! message, and nothing of them is kept. A world whose generator opted out
//! of markers, or never asked for a kind, passes on no reach for its
//! sections, and a file that no world wants a section of never fetches its
//! parts.
//!
//! # Pulls
//!
//! A pull is the game reading one part with `read_part`. The handle hands
//! the game a future, and the loaded file keeps a weak [`Pull`] beside it, so
//! a game that drops the future stops the fetch. Each frame, every pull is
//! resolved against what the file knows: it waits for the manifest or the
//! part index of its section, fails, or needs its object fetched. Pulls of
//! one object with the same size and compression share one fetch, and
//! nothing of the bytes is kept once the pulls are answered.
//!
//! # Failures
//!
//! A fetch fails for good when its object isn't there, when its bytes don't
//! match their hash, or when its bytes don't decode. The object is then never
//! fetched again. Any other failure, of the operating system or the network,
//! is retried while something still needs the object, after a wait that
//! starts at 1 s and doubles up to 30 s. A piece waiting to be retried holds
//! no slot. A failure for good is reported at once, and a passing failure on
//! its third time in a row, with a [`WorldFileError`].
//!
//! What a failure for good does depends on the object:
//!
//! - the manifest, or an up-front piece of a required section, fails the
//!   whole file;
//! - an up-front piece of an optional section is left out, and the file
//!   loads without its section;
//! - the chunks of a failed region keep waiting for data, so they show a
//!   hole, never voxels that the file doesn't hold;
//! - a failed region of columns answers failed through its handle until a
//!   reload forgets the failure, and counts as done in a resident file;
//! - the part index of the precomputed columns fails as an owned part does:
//!   its owners install the revision without the section.
//!
//! # Eviction
//!
//! A decoded region stays while a wanted key of any world reads it, or while
//! the streaming reach of any world still reaches a key that reads it, at a
//! level that reads the stored level of the region. It is dropped otherwise,
//! so the memory the regions take follows the cameras. A lookup already
//! built for a chunk holds the regions it reads, so dropping a region never
//! takes voxels from a chunk task.
//!
//! A decoded region of columns stays while a key wanted through a handle
//! reads it, or while the reach a handle was given still holds a key that
//! reads it. A key reads the regions of columns of its own level, or of the
//! top level when it is coarser, so a region of columns at the top level is
//! held by the reach at every coarser level too. Identical regions of
//! columns share one decoded copy, by object reference.
//!
//! # Resident files
//!
//! A file is resident when any generator on it asks, for a world that reads
//! its generator but streams no chunks, such as a headless server. Such a
//! world wants no keys and reaches nothing, so without residency nothing
//! would ever be fetched for it. A resident file keeps every listed level-0
//! region, so none is dropped. It delivers every keyed part as if the
//! reaches covered the whole file, from the moment its up-front pieces are
//! in, and it is ready only once every level-0 region is decoded and every
//! part delivered. A region or a part that failed for good counts as in, as
//! a hole, so one bad object never holds ready back. Coarse regions stream as
//! in any file, since a world with no camera reads none. Every region of
//! columns is fetched too, before ready, and kept as stored: only checked
//! against its hash, never decoded, so a server holds the precomputed
//! columns at their stored size.
//!
//! # Kind owners
//!
//! The kind owners of each generator on the file judge each manifest as it
//! is read, and those of a generator that opens the file later judge the
//! revisions it has then. What each owner takes of a revision is kept in
//! the revision, by owner, in [`Owned`]: the sections it took and where the
//! check of each unkeyed part is. A part is kept from when it lands until
//! every owner taking it started its check, which runs on the IO pool and is
//! polled each frame. The revision the file answers from is installed in
//! each owner, with no lock held, once it is ready to be ready, and the
//! revision answers no key until every owner that claims a section of it
//! installed it. A staged revision swaps in once its checks are done, and
//! its owners install it right after, in the same frame, so their
//! invalidations go out with those of the swap, each to the demand of its
//! own generator.
//!
//! # Refusing a file
//!
//! The manifest, the material table, the binding, the part index of the
//! voxels and the kind owners can each give reasons to refuse the file. The
//! loaded file collects them until the table and the index are in, and the
//! checks of the owned parts are done, then refuses the file once, with
//! every reason, so a game learns everything wrong with a file at once. A
//! reason the owners of a generator that opens the file once it is ready
//! give refuses it then.
//! A manifest that can't be read at all, or that needs a newer format
//! version, is refused at once, since nothing else can be read without it.
//!
//! # Reload
//!
//! A loaded file holds its current [`Revision`], which answers the chunks,
//! and at most one staged revision, which loads beside it. A manifest read
//! again, by `reload` or by polling, is compared by identity with the last
//! one read:
//!
//! - A manifest read by polling that is unchanged does nothing. An explicit
//!   reload forgets the failures for good, and loads the same manifest again
//!   when the current revision failed or left an optional piece out.
//! - While the file answers no chunks, a new manifest replaces the current
//!   revision outright. If a failed revision already answered chunks, the
//!   next revision invalidates them all when it starts answering.
//! - Otherwise a new manifest becomes the staged revision, replacing any
//!   staged one. Its up-front pieces are fetched after those of the current
//!   revision, and the pieces both name and decode alike are carried over.
//!
//! Once every up-front piece of the staged revision is in,
//! `swap_when_staged` makes it current in one frame. A resident file waits
//! as well for every level-0 region of the staged revision. A region that
//! decodes alike under both revisions and is decoded already carries over.
//! Every other one is fetched as a [`Piece::StagedRegion`], decoded under the
//! staged revision and kept in it until the swap, so the new revision answers
//! every key from its first frame. A resident file also stages the changed
//! regions of columns. A permanent failure of either kind of staged region
//! leaves the old revision in place.
//!
//! The functions in `reload` compare the hash and size of each part in both
//! revisions. The changed voxel ranges go to every demand for
//! `take_invalidations`. The footprints of changed regions of columns go
//! only to generators whose owners take the section. A decoded region
//! carries over when the new revision lists it and decodes it the same way.
//! Otherwise the epoch counter moves on, and a region fetch spawned before
//! the swap is dropped when it lands, since it would decode under the old
//! table. A staged revision that is refused, or whose required piece fails
//! for good, is dropped with one error, and the current one goes on.
//!
//! The owners of delivered sections hear only what changed. A staged
//! revision fetches the unkeyed parts that differ from those delivered, and
//! hands them over at the swap. An unkeyed part that the new revision
//! omits after a failure leaves at the swap. Region parts are compared by object and
//! compression at the swap, as [`Delivery::revise`] says, and a changed one
//! keeps its old content until its new object lands. The marker store
//! compares the markers of an old part and its new part by ID, so that an
//! unchanged marker sends nothing.
//!
//! A manifest that replaces the revision outright compares the unkeyed parts
//! the same way, each as its new part lands. The keyed parts delivered
//! before leave at once, since the new revision delivers none until it is
//! ready.
//!
//! # Locks
//!
//! Chunk tasks read [`LoadedFile::revision`] from any thread, through the
//! generator, so it sits behind a `RwLock` that the main thread holds only
//! while it stores a result or drops regions. The fetches in flight sit
//! behind a `Mutex` of their own, and so does the demand of each generator,
//! its wanted list and reach. Only the main thread takes them, the fetches
//! before the demands. The bindings of later generators sit behind one more
//! `Mutex`, which the main thread takes when a generator opens the file and
//! when the table is bound. The generators on the file and their owners sit
//! behind another, which is taken alone.
//!
//! The staged revision sits behind a `Mutex` that is always taken last,
//! after the fetches and the current revision, and nothing else is taken
//! while it is held.
//!
//! A pull is added under the fetches `Mutex` from any thread a system of the
//! game runs on, and answered by the main thread with no lock held, since
//! answering wakes the task that awaits it.
//!
//! No lock is held while a fetch or a check is spawned, or while a kind
//! owner installs. Without the `multi_threaded` feature of Bevy, spawning
//! runs the task to completion before the spawn returns.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use bevy::asset::io::{AssetReaderError, Reader};
use bevy::asset::{AssetPath, AssetServer};
use bevy::prelude::*;
use bevy::tasks::{futures::check_ready, IoTaskPool, Task};
use weak_table::WeakValueHashMap;

use super::delivery::{
    compression_of, DeliveredKey, DeliveredObject, Delivery, PartObject, Payload,
    PayloadKind, PlacedKey, MARKERS_LIMIT, OWNED_LIMIT,
};
use super::format::coarse::{CoarseIndex, MissingCopies};
use super::format::hint_table::HintTable;
use super::format::manifest::{Manifest, SectionContent, SectionEntry};
use super::format::markers::{self, MarkersPart};
use super::format::materials::MaterialTable;
use super::format::paletted::{self, PalettedRegion, CHUNK_SAMPLES};
use super::format::part_index::{
    ColumnsIndex, NameIndex, PartIndexProblem, PartKey, RegionIndex, RegionKey,
    COLUMNS_KEYS, FLAT, NAME_KEYS, REGION_KEYS,
};
use super::format::refusal::{self as format_refusal, SectionBlocker};
use super::format::{materials, Compression, FormatError, ObjectHash, ObjectRef};
use super::handle::{BoundMaterials, SectionPart, WorldFileSection, WorldFileState};
use super::markers::{MarkerChanges, MarkerStore, WorldFileMarker};
use super::material_set::{FetchedImage, FileMaterials, MaterialImages};
use super::owners::{Checked, KindOwner};
use super::refusal::{PrecomputedSection, PrecomputedState, Refusal, RefusalReason};
use super::reload::{self, Compared};
use super::voxels::VoxelAnswers;
use super::{
    ContentProblem, ContentReport, MarkersArrived, MarkersLeft, ObjectFailure,
    ObjectFailureReason, PartArrived, PartLeft, ReadPartError, WorldFileError,
    WorldFileProblem, WorldFileReady, WorldFileReloaded,
};
use super::{WorldFileIdentity, WorldFileMaterial};
use crate::prelude::{
    ChunkAnswer, ChunkKey, FillHint, StreamingReach, VoxelLookupFn, VoxelRange,
};
use bevy::asset::uuid::Uuid;

mod columns;
mod delivering;
mod fetch;
mod images;
mod owning;
mod residency;
mod staging;
mod storing;

use columns::*;
use delivering::*;
use fetch::*;
use images::*;
use owning::*;
use residency::*;
pub(crate) use staging::Polling;
use staging::*;
use storing::*;

/// How a generator binds a material table entry to the material
/// index of the game.
pub(crate) type Bind<I> = Box<dyn Fn(&WorldFileMaterial) -> Option<I> + Send + Sync>;

/// A binding of a generator that opened a file already bound by another.
/// It returns whether the binding gives an entry of the table the index that
/// the first binding gave it.
pub(crate) type BindingCheck<I> =
    Box<dyn Fn(&WorldFileMaterial, Option<I>) -> bool + Send + Sync>;

/// What a generator opens a world file with.
pub(crate) struct Opening<I> {
    /// The binding, used when the generator is the first to open the file.
    pub bind: Bind<I>,
    /// The same binding, checked against the first when the file is open
    /// already.
    pub check: BindingCheck<I>,
    pub max_fetches: usize,
    /// When the file polls its manifest.
    pub polling: Polling,
    /// Whether the world of the generator wants the markers of the file.
    pub markers: bool,
    /// The kinds of the game that the world of the generator wants
    /// delivered.
    pub kinds: Vec<String>,
    /// Whether the generator holds the whole file resident.
    pub resident: bool,
    /// The kind owners registered on the generator.
    pub owners: Vec<KindOwner<I>>,
}

/// The cap on the fetches in flight of a loaded file, unless the generator
/// that opened it sets another.
pub(crate) const DEFAULT_MAX_FETCHES: usize = 8;

/// The wait before the first retry of an object after a passing failure.
const FIRST_BACKOFF: Duration = Duration::from_secs(1);

/// The longest wait between retries of an object. Each failure in a row
/// doubles the wait, up to this.
const MOST_BACKOFF: Duration = Duration::from_secs(30);

/// The passing failure in a row of an object that is reported. The ones
/// before it are retried quietly.
const REPORTED_FAILURE: u32 = 3;

/// The loaded world files of material index `I`, by path.
///
/// It holds them weakly: a loaded file lives as long as a generator or a
/// handle holds it.
#[derive(Resource)]
pub(crate) struct WorldFileRegistry<I> {
    files: WeakValueHashMap<AssetPath<'static>, Weak<LoadedFile<I>>>,
}

impl<I> Default for WorldFileRegistry<I> {
    fn default() -> Self {
        Self {
            files: WeakValueHashMap::with_hasher(Default::default()),
        }
    }
}

impl<I: Copy + Send + Sync + 'static> WorldFileRegistry<I> {
    /// Returns the loaded file of `path`, if a generator has opened it.
    pub fn get(&self, path: &AssetPath<'static>) -> Option<Arc<LoadedFile<I>>> {
        self.files.get(path)
    }
}

impl<I: Copy + PartialEq + Send + Sync + 'static> WorldFileRegistry<I> {
    /// Opens the loaded file of `path` for one generator, with the binding
    /// and the cap of `opening` if no generator has opened the path yet.
    ///
    /// An open file keeps the binding and the cap of the generator that
    /// opened it first. A later generator whose binding gives any entry
    /// another index, or that asks for another cap, is logged, and shares
    /// what the open file has.
    pub fn open(
        &mut self,
        path: AssetPath<'static>,
        server: &AssetServer,
        opening: Opening<I>,
    ) -> Opener<I> {
        let (markers, kinds) = (opening.markers, opening.kinds.clone());
        let owners = opening.owners.clone();
        let file = match self.files.get(&path) {
            Some(file) => {
                file.join(opening);
                file
            }
            None => {
                let file = LoadedFile::open(path.clone(), server.clone(), opening);
                self.files.insert(path, file.clone());
                file
            }
        };
        let demand = Arc::new(Mutex::new(Demand {
            markers,
            kinds,
            ..Default::default()
        }));
        let number = {
            let mut loading = file.loading.lock().unwrap();
            loading.demands.push(Arc::downgrade(&demand));
            loading.opened += 1;
            loading.opened
        };
        let on_file = Arc::new(OnFile {
            number,
            owners,
            demand: Arc::downgrade(&demand),
            columns: ColumnsLink::handle(&file, &demand),
        });
        file.generators
            .lock()
            .unwrap()
            .push(Arc::downgrade(&on_file));
        file.take_in(&on_file);
        file.fetch_delivered();
        Opener {
            file,
            demand,
            on_file,
        }
    }

    /// Polls the fetches of every loaded file, stores what arrived, starts
    /// the fetches each file needs next, and sends the messages.
    pub fn serve(registry: Res<Self>, time: Res<Time<Real>>, messages: Messages) {
        let Messages {
            mut ready,
            mut reloaded,
            mut errors,
            mut arrived,
            mut left,
            mut parts_arrived,
            mut parts_left,
        } = messages;
        for (_, file) in registry.files.iter() {
            let served = file.serve(time.elapsed());
            errors.write_batch(served.errors);
            let path = || file.path.clone();
            if !served.arrived.is_empty() {
                arrived.write(MarkersArrived {
                    path: path(),
                    markers: served.arrived,
                });
            }
            if !served.left.is_empty() {
                left.write(MarkersLeft {
                    path: path(),
                    ids: served.left,
                });
            }
            parts_arrived.write_batch(served.parts_arrived.into_iter().map(
                |(section, key, bytes)| PartArrived {
                    path: path(),
                    section,
                    key,
                    bytes,
                },
            ));
            parts_left.write_batch(served.parts_left.into_iter().map(
                |(section, key)| PartLeft {
                    path: path(),
                    section,
                    key,
                },
            ));
            if served.reloaded {
                reloaded.write(WorldFileReloaded { path: path() });
            }
            if served.ready {
                ready.write(WorldFileReady { path: path() });
            }
        }
    }
}

/// The writers of every message a loaded file sends.
#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct Messages<'w> {
    ready: MessageWriter<'w, WorldFileReady>,
    reloaded: MessageWriter<'w, WorldFileReloaded>,
    errors: MessageWriter<'w, WorldFileError>,
    arrived: MessageWriter<'w, MarkersArrived>,
    left: MessageWriter<'w, MarkersLeft>,
    parts_arrived: MessageWriter<'w, PartArrived>,
    parts_left: MessageWriter<'w, PartLeft>,
}

/// One generator on a loaded file, which passes on the wanted chunk keys and
/// the streaming reach of its world.
///
/// The loaded file holds the demand of each generator weakly, so a generator
/// that is dropped stops asking for anything.
pub(crate) struct Opener<I> {
    file: Arc<LoadedFile<I>>,
    demand: Arc<Mutex<Demand>>,
    /// The generator as the file knows it, with its kind owners.
    on_file: Arc<OnFile<I>>,
}

impl<I> Opener<I> {
    /// Returns the loaded file the generator opened.
    pub fn file(&self) -> &Arc<LoadedFile<I>> {
        &self.file
    }

    /// Returns the answer of the generator for `key`: `NotYet` while the
    /// revision the file answers from waits for its kind owners to install
    /// it, or for the owners of this generator.
    pub fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>>
    where
        I: Copy + Send + Sync + 'static,
    {
        let revision = self.file.revision.read().unwrap();
        match &revision.voxels {
            Some(voxels) if revision.owned.answers_for(&self.on_file.owners) => {
                voxels.chunk(key)
            }
            _ => ChunkAnswer::NotYet,
        }
    }

    /// Takes the chunk keys the world wants, most wanted first, in place of
    /// the last list.
    pub fn want(&self, wanted: &[ChunkKey]) {
        let mut demand = self.demand.lock().unwrap();
        demand.wanted.clear();
        demand.wanted.extend_from_slice(wanted);
    }

    /// Takes the streaming reach of the world, in place of the last one.
    pub fn reach(&self, reach: &StreamingReach) {
        self.demand.lock().unwrap().reach = Some(reach.clone());
    }

    /// Takes the voxel ranges that the swaps to new revisions changed since
    /// the last call.
    pub fn take_invalidations(&self) -> Vec<VoxelRange> {
        std::mem::take(&mut self.demand.lock().unwrap().invalidations)
    }
}

/// What the world of one generator asks of a loaded file.
#[derive(Default)]
struct Demand {
    /// The chunk keys the world wants, most wanted first.
    wanted: Vec<ChunkKey>,
    /// The streaming reach of the world, from the last frame that passed one.
    reach: Option<StreamingReach>,
    /// Whether the world wants the markers of the file.
    markers: bool,
    /// The kinds of the game the world wants delivered.
    kinds: Vec<String>,
    /// The voxel ranges that swaps to new revisions changed, and those that
    /// the kind owners of the generator returned, until the world takes them.
    invalidations: Vec<VoxelRange>,
    /// The chunk keys that the generator's owner of `bvw:terrain-columns`
    /// passed on through its handle, most wanted first.
    columns_wanted: Vec<ChunkKey>,
    /// The streaming reach that owner passed on through its handle.
    columns_reach: Option<StreamingReach>,
}

impl Demand {
    /// Returns the kinds whose sections the world wants delivered,
    /// `bvw:markers` among them when it wants markers.
    fn delivered_kinds(&self) -> Vec<String> {
        let mut kinds = self.kinds.clone();
        if self.markers {
            kinds.push(markers::KIND.to_owned());
        }
        kinds
    }
}

/// One world file, as every generator that opened its path shares it.
pub(crate) struct LoadedFile<I> {
    path: AssetPath<'static>,
    server: AssetServer,
    bind: Bind<I>,
    bindings: Mutex<LaterBindings<I>>,
    /// The revision the file answers from.
    revision: RwLock<Revision<I>>,
    /// The newer revision whose up-front pieces are loading, until the file
    /// swaps to it or gives it up.
    staged: Mutex<Option<Revision<I>>>,
    loading: Mutex<Loading>,
    /// Each generator on the file, in the order they opened it, with its
    /// kind owners. A generator that is dropped is gone from it.
    generators: Mutex<Vec<Weak<OnFile<I>>>>,
}

/// The bindings of the generators that opened the file after the first,
/// which are checked against the first binding each time a table is bound.
struct LaterBindings<I> {
    /// Each entry of the material table bound last, with the index the first
    /// binding gave it.
    table: Option<Vec<(WorldFileMaterial, Option<I>)>>,
    checks: Vec<BindingCheck<I>>,
}

/// The revision of the file a piece is stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// The revision the file answers from.
    Current,
    /// The newer revision being staged.
    Staged,
}

/// What the loaded file knows of one revision of the world file: one
/// manifest, and what it read of the pieces the manifest names.
struct Revision<I> {
    state: WorldFileState,
    identity: Option<WorldFileIdentity>,
    manifest: Option<Manifest>,
    materials: Option<BoundMaterials<I>>,
    /// The part index of the voxels. An empty one stands in for a file with
    /// no voxels.
    voxel_index: Option<RegionIndex>,
    bounds: Option<VoxelRange>,
    /// The fill hints of the voxels, from the hint table of a fresh
    /// `bvw:fill-hints` section.
    hint_index: HintIndex,
    /// The coarse copies of the voxels.
    coarse: CoarseState,
    /// Set once the table is bound, and the index and the hint index are in.
    /// The index of the coarse copies may follow later.
    voxels: Option<VoxelAnswers<I>>,
    /// The unkeyed markers, and the markers of the delivered parts.
    markers: MarkerStore,
    /// The unkeyed parts of delivered sections that landed while the
    /// revision was staged, which go to their owners at the swap.
    unkeyed: HashMap<Piece, Payload>,
    /// The parts of each keyed section whose part index was read, or why it
    /// couldn't be, by section ID.
    parts: HashMap<u64, SectionParts>,
    /// The reasons to refuse the file found so far, which wait for the
    /// up-front pieces still being fetched.
    reasons: Vec<RefusalReason>,
    /// How many of the up-front pieces are still to be stored: the material
    /// table and the part index of the voxels.
    awaiting: usize,
    /// The up-front pieces that the manifest names and that aren't stored
    /// yet, in the order they are fetched.
    up_front: Vec<Piece>,
    /// Whether an up-front piece of an optional section failed for good, so
    /// the revision was read without it.
    left_out: bool,
    /// The level-0 regions that a resident file decoded for the revision
    /// while it was staged, by object reference, which go to its answers at the
    /// swap.
    staged_regions: HashMap<ObjectRef, Arc<PalettedRegion>>,
    /// The materials of the revision, once a world adopts them and
    /// every image they name is in.
    material_set: Option<Arc<FileMaterials<I>>>,
    /// What the kind owners of the file make of the revision.
    owned: Owned,
    /// The regions of columns of the `bvw:terrain-columns` section the kind
    /// owners take, once its part index is in.
    columns: Option<ColumnsState>,
}

impl<I> Revision<I> {
    /// Starts a revision whose manifest isn't read yet.
    fn new() -> Self {
        Self {
            state: WorldFileState::Loading,
            identity: None,
            manifest: None,
            materials: None,
            voxel_index: None,
            hint_index: HintIndex::Without,
            coarse: CoarseState::Without(MissingCopies::Absent),
            bounds: None,
            voxels: None,
            markers: MarkerStore::default(),
            unkeyed: HashMap::new(),
            parts: HashMap::new(),
            reasons: Vec::new(),
            awaiting: 0,
            up_front: Vec::new(),
            left_out: false,
            staged_regions: HashMap::new(),
            material_set: None,
            owned: Owned::default(),
            columns: None,
        }
    }
}

impl<I: Copy + Send + Sync + 'static> Revision<I> {
    /// Notes what the revision knows of its coarse copies now, and passes it
    /// on to its answers once they have started.
    ///
    /// Coarse copies that share an object with the voxels under another
    /// compression are left unread: see [`decode_apart`].
    fn set_coarse(&mut self, mut coarse: CoarseState) {
        let index = match (&self.voxels, &self.voxel_index) {
            (Some(voxels), _) => Some(voxels.index()),
            (None, index) => index.as_ref(),
        };
        if let (Some(manifest), Some(index), CoarseState::Read(copies)) =
            (&self.manifest, index, &coarse)
        {
            if decode_apart(manifest, index, copies) {
                coarse = CoarseState::Without(MissingCopies::Unusable);
            }
        }
        if let Some(voxels) = &mut self.voxels {
            match &coarse {
                CoarseState::Fetching => {}
                CoarseState::Read(index) => voxels.set_coarse(index.clone()),
                CoarseState::Without(_) => voxels.set_coarse(CoarseIndex::default()),
            }
        }
        self.coarse = coarse;
    }
}

/// Returns whether the coarse copies `copies` list an object that the voxels
/// list in `index` too, while the two sections name different compressions.
///
/// Decoded regions are kept by object reference, so the object would be decoded
/// once, under one of the two compressions, and read wrongly for the other
/// section. The stored bytes of such an object rarely decode under both, but
/// a file can be made so that they do. Coarse copies are derived, so a reader
/// can leave them unread and read finer levels exactly instead.
fn decode_apart(manifest: &Manifest, index: &RegionIndex, copies: &CoarseIndex) -> bool {
    let (Some(voxels), Some((coarse, _))) =
        (manifest.voxel_section(), coarse_section(manifest))
    else {
        return false;
    };
    if voxels.compression() == coarse.compression() {
        return false;
    }
    let listed: HashSet<ObjectRef> = index.parts().map(|(_, part)| part).collect();
    copies.parts.values().any(|part| listed.contains(part))
}

/// The coarse copies of the voxels of a revision.
enum CoarseState {
    /// Their part index is being fetched.
    Fetching,
    /// Their part index, read.
    Read(CoarseIndex),
    /// The file has no coarse copies this reader reads, for this reason, so
    /// coarse keys read finer levels.
    Without(MissingCopies),
}

/// The fill-hint index of a revision.
enum HintIndex {
    /// The hint table is being fetched.
    Fetching,
    /// The hint table, read.
    Read(HintTable),
    /// The file has no fresh fill hints this reader can use, or their part
    /// failed, so listed regions have no hints.
    Without,
}

/// What the loaded file knows of the parts of a keyed section.
enum SectionParts {
    /// The parts its part index lists, in the order of the index.
    Listed(Arc<[SectionPart]>),
    /// The part index failed for good.
    Failed(ObjectFailure),
    /// The part index is malformed, for the reason given.
    Malformed(Vec<PartIndexProblem>),
}

/// A part index read by the key type of its section.
#[derive(Clone)]
enum ParsedIndex {
    Region(RegionIndex),
    Columns(ColumnsIndex),
    Name(NameIndex),
}

impl ParsedIndex {
    /// Returns the parts the index lists, in its order.
    fn parts(&self) -> Arc<[SectionPart]> {
        match self {
            Self::Region(index) => region_parts(index),
            Self::Columns(index) => index
                .parts()
                .map(|(key, object)| SectionPart::new(PartKey::Columns(key), object))
                .collect(),
            Self::Name(index) => index
                .parts()
                .map(|(name, object)| {
                    SectionPart::new(PartKey::Name(name.to_owned()), object)
                })
                .collect(),
        }
    }
}

/// Returns the parts `index` lists, in its order.
fn region_parts(index: &RegionIndex) -> Arc<[SectionPart]> {
    index
        .parts()
        .map(|(key, object)| SectionPart::new(PartKey::Region(key), object))
        .collect()
}

/// The fetches of a loaded file, which only the main thread touches.
struct Loading {
    max_fetches: usize,
    in_flight: Vec<InFlight>,
    /// What the world of each generator on the file asks of it, in the order
    /// the generators opened it.
    demands: Vec<Weak<Mutex<Demand>>>,
    /// The pieces failing in passing, until they are fetched.
    retries: HashMap<Piece, Retry>,
    /// The pieces that failed for good, which aren't fetched again until a
    /// new revision or a reload forgets them.
    failed: HashSet<Piece>,
    ready_sent: bool,
    /// The failed revision could already have supplied chunks, and we no
    /// longer have its answers to compare with the next revision.
    invalidate_on_recovery: bool,
    /// Whether the file swapped to a new revision this frame, after it was
    /// ready.
    reloaded: bool,
    /// The reads of the manifest, for reloads and polls.
    manifest: ManifestReads,
    /// How many swaps changed how regions are decoded. A region fetch spawned
    /// before the last such swap is dropped when it lands.
    epoch: u64,
    /// Whether the file has warned that its coarse copies are stale or
    /// missing, which it does once.
    coarse_warned: bool,
    /// Whether the markers sections were put among the up-front pieces,
    /// which they are once the manifest is in and a world wants markers.
    markers_fetched: bool,
    /// The region parts of the markers sections, as they arrive and leave.
    delivery: Delivery,
    /// The unkeyed part each delivered section handed its owner, by section ID.
    unkeyed: HashMap<u64, DeliveredObject>,
    /// The content problems reported, each with its section, which are never
    /// reported again.
    reported: HashSet<(u64, ContentProblem)>,
    /// The errors to send this frame.
    errors: Vec<WorldFileError>,
    /// The markers that arrived this frame, and the IDs of those that left.
    arrived: Vec<WorldFileMarker>,
    left: Vec<Uuid>,
    /// The kinds of the game whose sections were put among the delivered
    /// sections, which they are once the manifest is in and a world asks for
    /// the kind.
    kinds_delivered: HashSet<String>,
    /// The parts of the kinds of the game that arrived this frame, and those
    /// that left.
    parts_arrived: Vec<(u64, PartKey, Vec<u8>)>,
    parts_left: Vec<(u64, PartKey)>,
    /// Whether any generator on the file holds it resident, so that every
    /// listed level-0 region is fetched and kept, and every keyed part of a
    /// delivered section is delivered whatever the reaches.
    resident: bool,
    /// The parts the game asked for with `read_part`, in the order it asked.
    pulls: Vec<Pull>,
    /// The failure of each pulled object that failed for good.
    pull_failures: HashMap<PartObject, ObjectFailure>,
    /// The images of the materials that worlds adopt from this file.
    images: MaterialImages,
    /// How many generators opened the file, which numbers each.
    opened: usize,
    /// The checks of owned parts in flight.
    checks: Vec<CheckInFlight>,
}

/// What a loaded file tells the game after a frame of serving.
struct Served {
    /// Whether the file is ready for the first time.
    ready: bool,
    /// Whether the file swapped to a new revision after it was ready.
    reloaded: bool,
    errors: Vec<WorldFileError>,
    arrived: Vec<WorldFileMarker>,
    left: Vec<Uuid>,
    parts_arrived: Vec<(u64, PartKey, Vec<u8>)>,
    parts_left: Vec<(u64, PartKey)>,
}

/// An object a section names: its part index, or its one part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SectionObject {
    /// The ID of the section.
    section: u64,
    hash: ObjectHash,
}

impl SectionObject {
    fn new(section: u64, hash: ObjectHash) -> Self {
        Self { section, hash }
    }
}

/// A flat part index with the key type its section expects. An index
/// is always verified against its full reference before it is parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SectionIndex {
    section: u64,
    index: ObjectRef,
    keys: &'static str,
}

impl SectionIndex {
    fn of(entry: &SectionEntry) -> Option<Self> {
        let SectionContent::Keyed {
            index,
            keys,
            layout,
        } = entry.content()
        else {
            return None;
        };
        let keys = match keys.as_str() {
            REGION_KEYS => REGION_KEYS,
            COLUMNS_KEYS => COLUMNS_KEYS,
            NAME_KEYS => NAME_KEYS,
            _ => return None,
        };
        (layout == FLAT).then_some(Self {
            section: entry.id(),
            index: *index,
            keys,
        })
    }

    fn readable(entry: &SectionEntry) -> Self {
        Self::of(entry).expect("a section with a readable part index")
    }
}

/// A piece of a world file that the loaded file fetches.
///
/// Only matching pieces share a fetch. Where a section determines how to
/// read the object, the piece includes that information too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Piece {
    Manifest,
    /// The material table.
    Materials(PartObject),
    /// The part index of the voxels.
    VoxelIndex(ObjectRef),
    /// The hint table and the edge of a region it describes.
    FillHints(PartObject, u32),
    /// The part index of the coarse copies of the voxels.
    CoarseIndex(ObjectRef),
    /// A region of the voxels, shared by every key with the same object reference.
    Region(ObjectRef),
    /// A level-0 region of the staged revision of a resident file. It decodes
    /// under the staged revision, so the current revision fetches separately.
    StagedRegion(ObjectRef),
    /// The part index of a markers section.
    MarkerIndex(SectionIndex),
    /// The one part of an unkeyed markers section.
    UnkeyedMarkers(u64, PartObject),
    /// The part index of a section, read only for the parts it lists: a
    /// section of a kind of the game, or one a pull reads.
    Index(SectionIndex),
    /// The one part of an unkeyed section of a delivered kind of the game.
    UnkeyedPart(u64, PartObject),
    /// The one part of an unkeyed section that a kind owner takes.
    OwnedPart(u64, PartObject),
    /// A region of columns of the section the kind owners take, decoded
    /// under its entry in a revision.
    Columns(u64, ObjectRef),
    /// A region of columns of a resident file, kept as stored.
    EncodedColumns(ObjectRef),
    /// A part a pull reads.
    Pulled(PartObject),
    /// An image part named by an adopted material.
    Image(PartObject),
    /// A keyed part of a delivered section, by what it decodes to.
    Delivered(PayloadKind, PartObject),
}

/// A fetch in flight.
struct InFlight {
    piece: Piece,
    object: FailedObject,
    /// Whether something still keeps the piece. The main thread clears it
    /// once nothing does, and the task then drops the bytes undecoded.
    needed: Arc<AtomicBool>,
    /// The epoch of the file when the fetch was spawned.
    epoch: u64,
    task: Task<Result<Fetched, FetchError>>,
}

/// A fetch, ready to be spawned.
struct Request {
    piece: Piece,
    object: FailedObject,
    /// The path of the file within the directory of the world file.
    relative: String,
    process: Process,
}

/// The passing failures in a row of a piece.
struct Retry {
    failures: u32,
    /// When the piece may be fetched again, in the real time of the app.
    at: Duration,
}

/// A fetched piece, checked and decoded.
///
/// It is `Clone` because two revisions that name one object both store it.
#[derive(Clone)]
enum Fetched {
    Manifest(Vec<u8>),
    /// A material table, or the reasons it is malformed.
    Materials(Result<MaterialTable, Vec<format_refusal::RefusalReason>>),
    /// A part index whose bytes match its hash, or why it is malformed.
    VoxelIndex(Result<RegionIndex, Vec<PartIndexProblem>>),
    FillHints(HintTable),
    /// The part index of the coarse copies, or why it is malformed.
    CoarseIndex(Result<RegionIndex, Vec<PartIndexProblem>>),
    Region(ObjectRef, Arc<PalettedRegion>),
    /// A level-0 region decoded for the staged revision of this identity.
    StagedRegion(WorldFileIdentity, ObjectRef, Arc<PalettedRegion>),
    MarkerIndex(u64, Result<RegionIndex, Vec<PartIndexProblem>>),
    UnkeyedMarkers(u64, MarkersPart),
    Index(u64, Result<ParsedIndex, Vec<PartIndexProblem>>),
    UnkeyedPart(u64, Arc<[u8]>),
    OwnedPart(PartObject, Arc<[u8]>),
    /// A region of columns, decoded as `decoding` says.
    Columns(
        Arc<crate::world_file::columns::ColumnsDecoding>,
        ObjectRef,
        Arc<crate::world_file::format::precomputed_terrain::column_planes::ColumnPlanes>,
    ),
    /// A region of columns as stored, checked against its hash.
    EncodedColumns(ObjectRef, Arc<[u8]>),
    Pulled(PartObject, Arc<[u8]>),
    Image(PartObject, FetchedImage),
    Delivered(PartObject, Payload),
    /// A piece that nothing kept by the time its bytes arrived, so they were
    /// dropped undecoded.
    Unneeded,
}

/// How a fetch failed.
enum FetchError {
    /// The object isn't there, or its bytes don't match their hash or don't
    /// decode. Fetching it again would fail the same way.
    Permanent(ObjectFailureReason),
    /// The operating system or the network failed, which may pass.
    Transient(String),
}

/// What a fetch task does with the bytes it read.
type Process = Box<dyn FnOnce(Vec<u8>) -> Result<Fetched, FormatError> + Send>;

/// The object of a world file that a fetch reads, as a failure names it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum FailedObject {
    /// The `manifest.json` of the file.
    Manifest,
    /// The part index of a section.
    Index(SectionObject),
    /// The one part of an unkeyed section.
    Unkeyed(SectionObject),
    /// The part of a region-keyed section at a region.
    Region {
        section: u64,
        key: RegionKey,
        hash: ObjectHash,
    },
    /// A part of any section, by its key.
    Part {
        section: u64,
        key: PartKey,
        hash: ObjectHash,
    },
}

impl FailedObject {
    /// Builds the object failure that reports this object, with the writer the
    /// manifest names.
    fn failure(
        &self,
        permanent: bool,
        reason: ObjectFailureReason,
        writer: Option<String>,
    ) -> ObjectFailure {
        let (section, key, hash) = match self {
            Self::Manifest => (None, None, None),
            Self::Index(object) => (Some(object.section), None, Some(object.hash)),
            Self::Unkeyed(object) => (
                Some(object.section),
                Some(PartKey::Unkeyed),
                Some(object.hash),
            ),
            Self::Region { section, key, hash } => {
                (Some(*section), Some(PartKey::Region(*key)), Some(*hash))
            }
            Self::Part { section, key, hash } => {
                (Some(*section), Some(key.clone()), Some(*hash))
            }
        };
        let hash = hash.map(|hash| hash.to_string());
        ObjectFailure::new(section, key, hash, permanent, reason, writer)
    }
}

/// Returns the fill hints of the voxel section of a manifest: the first fresh
/// `bvw:fill-hints` section built from it that this reader can use. Stale fill
/// hints are never read.
fn fill_hint_section(manifest: &Manifest) -> Option<&SectionEntry> {
    manifest.fill_hints_for(manifest.voxel_section()?.id())
}

/// Returns the section of `manifest` with the ID `id`.
fn section_of(manifest: &Manifest, id: u64) -> Option<&SectionEntry> {
    manifest.sections().iter().find(|entry| entry.id() == id)
}

/// Returns the coarse copies of the voxel section of a manifest, with their
/// stored levels: the first fresh `bvw:coarse-voxels` section built from it
/// that this reader can use.
pub(super) fn coarse_section(manifest: &Manifest) -> Option<(&SectionEntry, Vec<u8>)> {
    manifest
        .coarse_copies_for(manifest.voxel_section()?.id())
        .ok()
}

/// Returns whether `entry` is a section of a kind of the game whose part index
/// this reader reads up front, for the parts it lists.
fn reads_index_of(entry: &SectionEntry) -> bool {
    !entry.is_bvw()
        && !entry.is_derived()
        && matches!(entry.content(), SectionContent::Keyed { .. })
        && entry
            .read_blockers()
            .iter()
            .all(|blocker| matches!(blocker, SectionBlocker::Compression(_)))
}

/// Returns whether the parts of `entry` are delivered when its kind is: a
/// section of a kind of the game on the grid of the world, unkeyed or keyed
/// by region or by region of columns, that this reader can read.
fn deliverable(entry: &SectionEntry) -> bool {
    let keys = match entry.content() {
        SectionContent::Unkeyed(_) => true,
        content => content.is_region_keyed() || content.is_columns_keyed(),
    };
    keys && game_source(entry)
}

/// Games receive source sections automatically. A fresh alternative
/// encoding is available only through an explicit request for its bytes.
fn game_source(entry: &SectionEntry) -> bool {
    !entry.is_bvw()
        && !entry.is_derived()
        && entry.on_world_grid()
        && entry.read_blockers().is_empty()
}

/// What a pull needs next, given what the file knows.
enum Resolution {
    /// The pull can't be answered yet, and needs nothing fetched for it.
    Wait,
    /// The pull fails with this error.
    Fail(ReadPartError),
    /// The part index of this section, which lists the part.
    Index(u64),
    /// The object of the part.
    Part {
        section: u64,
        key: PartKey,
        object: PartObject,
    },
}

/// A part the game asked for with `read_part`, until it is answered or the
/// game drops the future.
struct Pull {
    section: u64,
    key: PartKey,
    slot: Weak<PullSlot>,
}

/// Where the answer of a pull goes, which the future of `read_part` holds.
#[derive(Default)]
pub(crate) struct PullSlot(Mutex<PullState>);

#[derive(Default)]
struct PullState {
    answer: Option<Result<Vec<u8>, ReadPartError>>,
    waker: Option<Waker>,
}

impl PullSlot {
    /// Stores the answer, and wakes the task waiting for it.
    fn answer(&self, answer: Result<Vec<u8>, ReadPartError>) {
        let waker = {
            let mut state = self.0.lock().unwrap();
            state.answer = Some(answer);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// The future of [`WorldFile::read_part`](super::WorldFile::read_part),
/// which the serving system answers through its [`PullSlot`].
pub(crate) struct PartRead(Arc<PullSlot>);

impl Future for PartRead {
    type Output = Result<Vec<u8>, ReadPartError>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.0 .0.lock().unwrap();
        match state.answer.take() {
            Some(answer) => Poll::Ready(answer),
            None => {
                state.waker = Some(context.waker().clone());
                Poll::Pending
            }
        }
    }
}

impl<I: Copy + Send + Sync + 'static> LoadedFile<I> {
    /// Opens the world file at `path` with the binding, the cap and the
    /// polling of `opening`. Its manifest is fetched at the first serve.
    fn open(
        path: AssetPath<'static>,
        server: AssetServer,
        opening: Opening<I>,
    ) -> Arc<Self> {
        Arc::new(Self {
            path,
            server,
            bind: opening.bind,
            bindings: Mutex::new(LaterBindings {
                table: None,
                checks: Vec::new(),
            }),
            revision: RwLock::new(Revision::new()),
            staged: Mutex::new(None),
            loading: Mutex::new(Loading {
                max_fetches: opening.max_fetches,
                in_flight: Vec::new(),
                demands: Vec::new(),
                retries: HashMap::new(),
                failed: HashSet::new(),
                ready_sent: false,
                invalidate_on_recovery: false,
                reloaded: false,
                manifest: ManifestReads {
                    polling: opening.polling,
                    next_poll: None,
                    wanted: true,
                    reload_asked: false,
                    last: None,
                    failing: false,
                },
                epoch: 0,
                coarse_warned: false,
                markers_fetched: false,
                delivery: Delivery::default(),
                unkeyed: HashMap::new(),
                reported: HashSet::new(),
                errors: Vec::new(),
                arrived: Vec::new(),
                left: Vec::new(),
                kinds_delivered: HashSet::new(),
                parts_arrived: Vec::new(),
                parts_left: Vec::new(),
                resident: opening.resident,
                pulls: Vec::new(),
                pull_failures: HashMap::new(),
                images: MaterialImages::default(),
                opened: 0,
                checks: Vec::new(),
            }),
            generators: Mutex::new(Vec::new()),
        })
    }

    pub fn path(&self) -> &AssetPath<'static> {
        &self.path
    }

    pub fn state(&self) -> WorldFileState {
        self.revision.read().unwrap().state.clone()
    }

    pub fn identity(&self) -> Option<WorldFileIdentity> {
        self.revision.read().unwrap().identity
    }

    pub fn materials(&self) -> Option<BoundMaterials<I>> {
        self.revision.read().unwrap().materials.clone()
    }

    pub fn bounds(&self) -> Option<VoxelRange> {
        self.revision.read().unwrap().bounds
    }

    pub fn fields(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        let revision = self.revision.read().unwrap();
        revision
            .manifest
            .as_ref()
            .map(|manifest| manifest.namespaced_fields())
    }

    /// Returns the edge of a level-0 region in voxels, once the manifest is in.
    pub fn region_edge(&self) -> Option<u32> {
        let revision = self.revision.read().unwrap();
        revision
            .manifest
            .as_ref()
            .map(|manifest| manifest.region_edge())
    }

    /// Returns every section of the manifest, once it is in, with the parts of
    /// each section whose parts are known.
    pub fn sections(&self) -> Option<Vec<WorldFileSection>> {
        let revision = self.revision.read().unwrap();
        let manifest = revision.manifest.as_ref()?;
        let sections = manifest
            .sections()
            .iter()
            .map(|entry| section_view(&revision, entry))
            .collect();
        Some(sections)
    }

    /// Asks for the part of section `section` at `key`, and returns the
    /// future that the serving system answers.
    pub fn read_part(&self, section: u64, key: PartKey) -> PartRead {
        let slot = Arc::new(PullSlot::default());
        self.loading.lock().unwrap().pulls.push(Pull {
            section,
            key,
            slot: Arc::downgrade(&slot),
        });
        PartRead(slot)
    }

    /// Returns the marker of ID `id`, if the file holds it.
    pub fn marker(&self, id: Uuid) -> Option<WorldFileMarker> {
        self.revision.read().unwrap().markers.get(id)
    }

    /// Returns the markers the file holds that `keep` keeps.
    pub fn markers_where(
        &self,
        keep: impl Fn(&WorldFileMarker) -> bool,
    ) -> Vec<WorldFileMarker> {
        self.revision.read().unwrap().markers.filter(keep)
    }

    /// Returns the markers the file holds whose location is in `range`.
    pub fn markers_in(&self, range: VoxelRange) -> Vec<WorldFileMarker> {
        self.revision.read().unwrap().markers.in_range(range)
    }

    /// Returns the fill hint of the generator for `key`.
    pub fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        match &self.revision.read().unwrap().voxels {
            Some(voxels) => voxels.fill_hint(key),
            None => FillHint::Unknown,
        }
    }

    /// Asks for the manifest to be read again. The file reloads from it even
    /// when it is unchanged, which forgets the objects that failed for good.
    pub fn reload(&self) {
        let mut loading = self.loading.lock().unwrap();
        loading.manifest.wanted = true;
        loading.manifest.reload_asked = true;
    }
}

/// Serving a file compares the bindings of revisions, so it needs indices
/// that compare.
impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Takes in a generator that opens the file after the first. Its cap
    /// and its polling are logged if they differ, and its binding is checked
    /// against each table bound.
    fn join(&self, opening: Opening<I>) {
        let (open_cap, open_poll) = {
            let mut loading = self.loading.lock().unwrap();
            loading.resident |= opening.resident;
            (loading.max_fetches, loading.manifest.polling)
        };
        if open_cap != opening.max_fetches {
            warn!(
                "world file {} is open with at most {open_cap} fetches in flight, so a \
                 later generator asking for {} shares that cap",
                self.path, opening.max_fetches
            );
        }
        if open_poll != opening.polling {
            warn!(
                "world file {} is open with poll_manifest {}, so a later generator \
                 asking for {} shares that",
                self.path,
                open_poll.name(),
                opening.polling.name()
            );
        }
        let mut bindings = self.bindings.lock().unwrap();
        if let Some(table) = &bindings.table {
            self.check_binding(table, &opening.check);
        }
        bindings.checks.push(opening.check);
    }

    /// Logs once if `check` binds any entry of `table` other than the first
    /// binding did. The first binding is kept either way.
    fn check_binding(
        &self,
        table: &[(WorldFileMaterial, Option<I>)],
        check: &BindingCheck<I>,
    ) {
        let differing: Vec<String> = table
            .iter()
            .filter(|(material, first)| !check(material, *first))
            .map(|(material, _)| format!("{} ({})", material.id(), material.name()))
            .collect();
        if !differing.is_empty() {
            warn!(
                "world file {}: a later generator binds materials {} differently, and \
                 the binding of the generator that opened the file first is kept",
                self.path,
                differing.join(", ")
            );
        }
    }

    /// Polls the fetches, stores what arrived, swaps to a staged revision
    /// once its up-front pieces are in, drops the regions nothing keeps, and
    /// starts the fetches that the file needs next. Returns what the game
    /// hears of this frame.
    ///
    /// `now` is the real time of the app, which the waits between retries
    /// and between polls go by.
    fn serve(&self, now: Duration) -> Served {
        self.follow_polling(now);
        let finished: Vec<_> = {
            let mut loading = self.loading.lock().unwrap();
            let mut finished = Vec::new();
            loading
                .in_flight
                .retain_mut(|fetch| match check_ready(&mut fetch.task) {
                    Some(result) => {
                        finished.push((
                            fetch.piece,
                            fetch.object.clone(),
                            fetch.epoch,
                            result,
                        ));
                        false
                    }
                    None => true,
                });
            finished
        };

        for (piece, object, epoch, result) in finished {
            match result {
                Ok(fetched) => {
                    let mut loading = self.loading.lock().unwrap();
                    loading.retries.remove(&piece);
                    if piece == Piece::Manifest {
                        loading.manifest.next_poll = Some(now + POLL_INTERVAL);
                    }
                    drop(loading);
                    self.store(piece, epoch, fetched);
                }
                Err(FetchError::Permanent(reason)) => {
                    if piece == Piece::Manifest {
                        self.loading.lock().unwrap().manifest.next_poll =
                            Some(now + POLL_INTERVAL);
                    }
                    self.fail_for_good(piece, object, reason);
                }
                Err(FetchError::Transient(reason)) => {
                    let reason = ObjectFailureReason::Fetch(reason);
                    self.fail_in_passing(piece, object, reason, now);
                }
            }
        }
        self.follow_checks();
        self.forget_dropped_owners();
        self.start_checks();
        self.swap_when_staged();

        let regions = self.keep_regions();
        let delivered = self.follow_delivery();
        let pulled = self.follow_pulls();
        let images = self.follow_images();
        let (requests, epoch) =
            self.requests(&regions, &pulled, &images, &delivered, now);
        // Spawning can run the task to its end, so no lock is held here.
        let spawned: Vec<_> = requests
            .into_iter()
            .map(|request| self.spawn(request, epoch))
            .collect();

        self.loading.lock().unwrap().in_flight.extend(spawned);
        self.install_when_ripe();

        let mut loading = self.loading.lock().unwrap();
        let mut revision = self.revision.write().unwrap();
        // The file is ready once it answers for chunks and every up-front
        // piece is in, the unkeyed markers and the owned parts among them,
        // and every kind owner installed it. A resident file waits for every
        // level-0 region and every delivered part too.
        let became_ready = matches!(revision.state, WorldFileState::Loading)
            && ripe(&loading, &revision)
            && revision.owned.installed();
        let ready = became_ready && !loading.ready_sent;
        if became_ready {
            revision.state = WorldFileState::Ready;
            loading.reloaded |= loading.ready_sent;
            loading.ready_sent = true;
        }
        Served {
            ready,
            reloaded: std::mem::take(&mut loading.reloaded),
            errors: std::mem::take(&mut loading.errors),
            arrived: std::mem::take(&mut loading.arrived),
            left: std::mem::take(&mut loading.left),
            parts_arrived: std::mem::take(&mut loading.parts_arrived),
            parts_left: std::mem::take(&mut loading.parts_left),
        }
    }

    /// Returns the program that wrote the file, if the manifest is in and names
    /// one.
    fn writer(&self) -> Option<String> {
        let revision = self.revision.read().unwrap();
        revision
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.writer().map(str::to_owned))
    }

    /// Logs `problem`, and queues the error message that reports it.
    fn send_error(&self, problem: WorldFileProblem) {
        error!("world file {}: {problem}", self.path);
        self.loading.lock().unwrap().errors.push(WorldFileError {
            path: self.path.clone(),
            error: problem,
        });
    }

    /// Fails the file with `problem`, so that it answers no chunk and fetches
    /// nothing but its manifest, and reports the problem. A revision being
    /// staged is given up too.
    fn fail(&self, problem: WorldFileProblem) {
        {
            let mut loading = self.loading.lock().unwrap();
            let mut revision = self.revision.write().unwrap();
            revision.state = WorldFileState::Failed(problem.clone());
            if revision.voxels.take().is_some() {
                loading.invalidate_on_recovery = true;
                loading.epoch += 1;
            }
            revision.bounds = None;
        }
        *self.staged.lock().unwrap() = None;
        self.send_error(problem);
    }

    /// Fails the file, or gives up the staged revision, with `problem`, as
    /// `target` says. A staged revision given up leaves the file answering
    /// from the revision it had, with one error.
    fn reject(&self, target: Target, problem: WorldFileProblem) {
        match target {
            Target::Current => self.fail(problem),
            Target::Staged => {
                *self.staged.lock().unwrap() = None;
                self.send_error(problem);
            }
        }
    }

    /// Runs `edit` on the revision of `target`, or returns `None` when no
    /// revision is staged.
    ///
    /// The staged revision sits behind a lock that is taken last, so `edit`
    /// takes no other lock of the file.
    fn edit<R>(
        &self,
        target: Target,
        edit: impl FnOnce(&mut Revision<I>) -> R,
    ) -> Option<R> {
        match target {
            Target::Current => Some(edit(&mut self.revision.write().unwrap())),
            Target::Staged => self.staged.lock().unwrap().as_mut().map(edit),
        }
    }

    /// Runs `view` on the revision of `target`, as [`edit`](Self::edit) does.
    fn view<R>(
        &self,
        target: Target,
        view: impl FnOnce(&Revision<I>) -> Option<R>,
    ) -> Option<R> {
        match target {
            Target::Current => view(&self.revision.read().unwrap()),
            Target::Staged => self.staged.lock().unwrap().as_ref().and_then(view),
        }
    }
}

impl Loading {
    /// Queues the markers that arrive and leave in `changes` for this frame,
    /// and returns the content problems of `changes` never reported before.
    fn hear(&mut self, changes: MarkerChanges) -> Vec<(u64, ContentProblem)> {
        self.arrived.extend(changes.arrived);
        self.left.extend(changes.left);
        changes
            .problems
            .into_iter()
            .filter(|problem| self.reported.insert(problem.clone()))
            .collect()
    }
}
