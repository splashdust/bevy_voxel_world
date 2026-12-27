//! The generator API
//!
//! This module holds what a game implements or builds to give a voxel world
//! its generated layer. [`VoxelWorldGenerator`] is the trait itself. A game
//! implements it on a type of its own, or builds one from a closure with
//! [`generator_fn`]. Two combinators build on any generator:
//! [`with_fill_hint`](VoxelWorldGeneratorExt::with_fill_hint) gives it fill
//! hints, and [`with_fallback`](VoxelWorldGeneratorExt::with_fallback) puts it
//! over a fallback generator. The fallback answers wherever the generator over
//! it gives an unset voxel.
//! [`VoxelRange`] names a block of voxel positions, and [`StreamingReach`]
//! tells a generator where the world wants chunks, and at which LOD level.
//!
//! The world builds its generator once, from
//! [`VoxelWorldConfig::generator`](crate::prelude::VoxelWorldConfig::generator),
//! attaches it on the main thread, and then shares it with every chunk task
//! and light task as [`SharedGenerator`]. The generator is never rebuilt when
//! the config resource changes, so a generator can keep the data it has
//! loaded until a game replaces it through
//! [`VoxelWorld::set_generator`](crate::prelude::VoxelWorld::set_generator).
//! A replacement is attached in the same way before any task reads it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bevy::prelude::*;

use crate::chunk::ChunkKey;
use crate::chunk_lifecycle::{ChunkIndex, ChunkRequests};
use crate::configuration::{FillHint, VoxelWorldConfig};
pub use crate::streaming_policy::StreamingReach;
use crate::streaming_policy::{CameraPosition, CameraSnapshot};
use crate::voxel::WorldVoxel;
use crate::voxel_edits::EditedBox;
use crate::voxel_world::ConfigCopy;
use crate::voxel_world_internal::CameraInfo;

/// A lookup from a voxel position to the voxel the generator makes there.
///
/// A generator returns one from [`VoxelWorldGenerator::chunk`] for each chunk
/// it answers. `Box::new(move |pos| ...)` makes one, with the type of `pos`
/// inferred.
pub type VoxelLookupFn<I = u8> = Box<dyn FnMut(IVec3) -> WorldVoxel<I> + Send>;

/// A lookup used for coarse chunk meshes. A generator may keep the exact
/// top of a liquid within the coarse voxel that contains it. This changes
/// the mesh only, never voxel queries, occupancy, or light.
pub enum MeshLookup<I> {
    /// Each solid voxel fills its cell.
    Cubes(VoxelLookupFn<I>),
    /// The voxel and how many level-0 voxels to lower its top by. Return
    /// zero for a full cell. Only exposed translucent cells of the
    /// default 32-cell grid use offsets, which must be less than the cell width.
    LoweredTops(Box<dyn FnMut(IVec3) -> (WorldVoxel<I>, u16) + Send>),
}

impl<I> MeshLookup<I> {
    fn sample(&mut self, position: IVec3) -> (WorldVoxel<I>, u16) {
        match self {
            Self::Cubes(lookup) => (lookup(position), 0),
            Self::LoweredTops(lookup) => lookup(position),
        }
    }
}

/// What a generator answers when the world asks for the voxels of a chunk.
pub enum ChunkAnswer<L> {
    /// The lookup that gives the voxels of the chunk.
    Voxels(L),
    /// The generator doesn't have the voxels of the chunk yet.
    ///
    /// Giving this answer is cheap and starts no work, and a generator can
    /// give it any number of times. Only a generator that loads its data
    /// gives it, and it loads what [`VoxelWorldGenerator::want`] lists.
    ///
    /// What the world does with the answer depends on the chunk:
    ///
    /// - A chunk with no voxels of its own waits for data. It stays
    ///   [`ChunkStatus::Pending`](crate::prelude::ChunkStatus::Pending),
    ///   shows nothing, and keeps no other chunk from starting. The world asks
    ///   again on a later frame.
    /// - A chunk that has voxels of its own, such as one that updates after
    ///   a voxel edit, starts on the voxels it has. So an edit shows at once,
    ///   even where the generator has dropped the data of the chunk. A remesh
    ///   never asks the generator at all.
    NotYet,
}

/// What makes the generated layer of a voxel world: the voxel at every
/// position, and, where it knows, that a chunk is all one voxel.
///
/// A world gets its generator from
/// [`VoxelWorldConfig::generator`](crate::prelude::VoxelWorldConfig::generator).
/// A game implements this trait on a type of its own, or turns a closure or
/// a named function into a generator with [`generator_fn`]. A
/// `Box<dyn VoxelWorldGenerator<I>>` is a generator too, so a config can pick
/// one at runtime.
///
/// Only [`chunk`](Self::chunk) has to be written. Every other method has a
/// default that does nothing, or that knows nothing.
///
/// # The contract
///
/// - The world shares its generator with chunk tasks and light tasks.
///   [`chunk`](Self::chunk) and [`fill_hint`](Self::fill_hint) are
///   synchronous, and can be called from any thread at any time.
/// - A [`ChunkAnswer::Voxels`] lookup owns what it reads, such as an `Arc` of
///   the data of the generator. The lookup never blocks, and gives the same
///   voxel for a position every time it is asked. It stays valid after the
///   generator drops its own copy of the data.
/// - The lookup for a key may be asked about the voxels of the chunk and of
///   the 26 chunks beside it at the same level, since chunks read a border
///   of voxels around them. [`VoxelRange::sampled_by`] gives that range.
/// - A generator whose data changes reports the voxels that changed from
///   [`take_invalidations`](Self::take_invalidations), and only those. Its
///   cost grows with the chunks a change reaches, so a large change made
///   often belongs in voxel edits. Data that arrives for the first time is no
///   change.
/// - A generator answers only for the generated layer. It never bakes voxel
///   edits into its answers: when an edit is cleared, the world shows the
///   generated voxel again, and a generator that held the edit would show the
///   edit instead.
/// - A generator is never told which grid it answers for. Its answers are
///   the generated layer of the world grid, and sub-grids don't read it.
/// - A generator never carries material properties, such as textures,
///   emission or light colours. Those belong to the config of the world.
/// - A generator that spawns tasks of its own never spawns one while it holds
///   one of its own locks. Without the `multi_threaded` feature of Bevy,
///   spawning a task runs the task to completion before the spawn returns,
///   so a task that takes the same lock deadlocks.
///
/// # The determinism rule
///
/// A generator gives the same voxel and the same fill hint for a position
/// every time it is asked, unless an invalidation since then reaches the
/// position: see [`take_invalidations`](VoxelWorldGenerator::take_invalidations).
/// Light depends on this: sky light judges a column open or blocked from the
/// voxels the generator gave it, and remembers that judgement.
///
/// There is one exception. The fill hints of a generator may go from
/// [`FillHint::Unknown`] to [`FillHint::Uniform`] only before the generator
/// has answered any key with [`ChunkAnswer::Voxels`]. So a generator that
/// loads its hints can hint `Unknown`, and answer `NotYet`, until they are in.
///
/// A generator that breaks the rule leaves light wrong at the positions whose
/// voxels changed, until an invalidation reaches them.
///
/// # Attaching
///
/// The world calls [`attach`](Self::attach) once, on the main thread, before
/// it shares the generator with any task. That holds for the generator from
/// the config, and for each generator handed to
/// [`VoxelWorld::set_generator`](crate::prelude::VoxelWorld::set_generator).
///
/// `attach` hands out handles: it can clone what it needs from the world,
/// such as the `AssetServer`, and insert a resource of its own. It doesn't
/// add systems. A generator that needs work on the main thread each frame
/// gets it from a plugin of its own, which finds the generator through the
/// resource that `attach` inserted.
///
/// Such a resource has two catches:
///
/// 1. It stays in the world when the world replaces its generator with one
///    of another type.
/// 2. Two worlds whose generators have the same type share it, since
///    `attach` can't tell which world it is attaching to.
#[diagnostic::on_unimplemented(
    note = "a closure becomes one through `generator_fn(|key| ...)`"
)]
pub trait VoxelWorldGenerator<I>: Send + Sync + 'static {
    /// Returns the voxels of the chunk at `key`, as a lookup from voxel
    /// position to voxel, or [`ChunkAnswer::NotYet`] when the generator
    /// doesn't have them yet.
    ///
    /// The world asks once per chunk task. Light asks about keys too, for
    /// the columns above the chunks it lights, at the LOD level of the chunk
    /// it lights. So only the light of a coarse chunk asks about keys above
    /// level 0.
    ///
    /// # Above level 0
    ///
    /// At LOD level `L`, the voxel a lookup returns stands for a cell `1 << L`
    /// voxels wide, for meshing and for light. So a pane of glass or a canopy
    /// one voxel thick shows far away only where a lookup lands on it. A
    /// generator that wants thin glass and canopies to last far away thickens
    /// them at the levels of the keys it is given. A cell of a translucent
    /// material dims light as much as the voxels it stands for.
    ///
    /// The padding of a chunk is the ring of voxels just outside it, which the
    /// mesher reads to decide the faces at its border. A face of a translucent
    /// voxel beside `Unset` shows, so padding left `Unset` gives a translucent
    /// voxel at the border its outer face, as a skirt. A generator that wants
    /// no skirt returns the translucent voxel in the padding too.
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>>;

    /// As [`chunk`](Self::chunk), with optional liquid surface heights
    /// for the coarse grid. The voxels and availability must agree with
    /// `chunk`. The world uses this in place of `chunk` when generating a
    /// coarse mesh, so an answer describes a single snapshot.
    fn chunk_for_mesh(&self, key: ChunkKey) -> ChunkAnswer<MeshLookup<I>> {
        match self.chunk(key) {
            ChunkAnswer::Voxels(lookup) => ChunkAnswer::Voxels(MeshLookup::Cubes(lookup)),
            ChunkAnswer::NotYet => ChunkAnswer::NotYet,
        }
    }

    /// Returns what the generator knows about the voxels of the chunk at
    /// `key` before the world asks for them.
    ///
    /// Returns [`FillHint::Uniform`] when every voxel in the chunk is the
    /// same, and [`FillHint::Unknown`] otherwise, which is the default. Hints
    /// are an optional speed-up: the world works fully without them, and a
    /// hint never fills the data of a chunk.
    ///
    /// Spawning rays pass through missing chunks hinted air and stop at
    /// missing chunks hinted opaque, and spawn neither. A world that hints
    /// where it is air and where it is opaque therefore streams only the
    /// chunks in between. Where no chunk covers a voxel,
    /// [`get_voxel`](crate::prelude::VoxelWorld::get_voxel) and
    /// [`raycast`](crate::prelude::VoxelWorld::raycast) answer from the hint
    /// of the level-0 chunk holding the voxel.
    ///
    /// A chunk hinted to be one translucent material throughout still spawns
    /// and generates, since it has faces to draw. Spawning rays pass through
    /// it as through air, before and after it spawns, so every chunk of a
    /// hinted lake spawns along with the floor below it.
    ///
    /// Chunks within `min_despawn_distance` of a camera spawn whatever their
    /// hint. In debug builds, a generated chunk whose voxels disagree with
    /// its hint logs a warning, once per world. A chunk reached by a voxel
    /// edit is treated as `Unknown`, since the hint doesn't know about voxel
    /// edits.
    ///
    /// The world calls this for every missing chunk a spawning ray passes
    /// through. In a world with translucent materials, it also calls it for
    /// every chunk a ray reaches that is spawned but not yet published.
    /// Keep it cheap, for example by comparing coordinates on the key.
    ///
    /// With [`ChunkSpawnStrategy::Close`](crate::prelude::ChunkSpawnStrategy::Close),
    /// the flood fill also calls this around hinted chunks as it crosses
    /// them to reach chunks farther away. It remembers the chunks it has
    /// crossed while the cameras stay still. When a camera moves, it
    /// revisits a bounded number each frame, so chunks beyond them that
    /// no spawning ray reaches may spawn a few frames later.
    ///
    /// A voxel edit reopens the search around that chunk. Changes to the
    /// config or materials, a generator switch and generator invalidations
    /// restart the search across the spawning distance.
    ///
    /// The hint must hold at every LOD level: a chunk above level 0 is
    /// uniform only when its whole extent is.
    fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        let _ = key;
        FillHint::Unknown
    }

    /// Takes every chunk key the world is waiting on the generator for, most
    /// wanted first.
    ///
    /// The world calls it once per frame, on the main thread. The list holds
    /// these keys, in this order:
    ///
    /// 1. every chunk waiting for data, that is, every chunk answered
    ///    [`ChunkAnswer::NotYet`] that has no voxels of its own. Chunks near a
    ///    camera come first, then the chunks largest on screen, which is the
    ///    order the world starts chunks in;
    /// 2. with light propagation on, the keys whose voxels light waits for,
    ///    to work out sky light above the chunks it lights. Light asks at the
    ///    LOD level of the chunk it lights, so only the light of a coarse
    ///    chunk lists keys above level 0. These keys need not be chunks the
    ///    world shows, and the world spawns no chunk for them. A key already
    ///    listed isn't listed again.
    ///
    /// Each call replaces the list of the call before. A key that drops out
    /// is no longer wanted, for example because its chunk despawned, so the
    /// generator can stop loading it. The generator decides itself how many
    /// loads it runs at once.
    ///
    /// A generator that loads its data keeps the data of a key while the key
    /// stays wanted, whatever the [streaming reach](Self::reach) says, so
    /// that [`chunk`](Self::chunk) can answer it. So a generator that wraps
    /// another can add keys of its own to the list it hands on, such as the
    /// chunks a tool reads where no camera is, and ask for them each frame
    /// until they answer with voxels. A lookup owns what it reads, so once it
    /// has one, it can drop the key.
    fn want(&self, wanted: &[ChunkKey]) {
        let _ = wanted;
    }

    /// Takes where the world wants chunks, and at which LOD level, going by
    /// distance from its cameras alone.
    ///
    /// The world calls this once per frame, after [`want`](Self::want), from
    /// a system rather than a task. A generator asks the reach which of its
    /// data the world may soon show, and holds that data while
    /// [`StreamingReach::still_reaches`] says it should stay. The reach
    /// ignores the view of the cameras, so data held by it stays when a
    /// camera turns round.
    ///
    /// A generator fed by a server can forward the reach to the server, as
    /// the interest area of its client. Only a world builds a reach, so the
    /// reach always comes from the cameras of a world.
    fn reach(&self, reach: &StreamingReach) {
        let _ = reach;
    }

    /// Returns the voxel ranges whose voxels or fill hints have changed since
    /// the last call.
    ///
    /// The world calls this once per frame, on the main thread, right after
    /// it commits voxel edits and before any chunk task or light task of the
    /// frame starts. By the time a range is returned,
    /// [`chunk`](Self::chunk) and [`fill_hint`](Self::fill_hint) must already
    /// give the new answers throughout it.
    ///
    /// For each range, the world does the following:
    ///
    /// - Every spawned chunk, at any LOD level, whose voxels or border touch
    ///   the range regenerates. A chunk keeps showing its old mesh until its
    ///   new voxels arrive, so the world doesn't flicker. A chunk whose task
    ///   is running lets that task finish, then regenerates.
    /// - The fill hints in the range are read again, so a chunk kept from
    ///   spawning by its hint can spawn once its hint changes.
    /// - Voxel edits stay as they are, and nothing is sent to other worlds.
    ///   An edit that now equals the voxel under it stays an edit.
    ///
    /// With light propagation, light relights around each range as the
    /// regenerated chunks land, a few frames after a voxel edit would, and
    /// settles again, as
    #[cfg_attr(
        feature = "light_propagation",
        doc = "[`light_is_settled`](crate::prelude::VoxelWorld::light_is_settled)"
    )]
    #[cfg_attr(
        not(feature = "light_propagation"),
        doc = "`VoxelWorld::light_is_settled`"
    )]
    /// tells. The rest of the world keeps its light.
    ///
    /// The cost of a range grows with the chunks it reaches, at every LOD
    /// level, coarse chunks under its footprint included, plus the light around
    /// them, and not with the loaded world. So small ranges are fine even every
    /// frame, such as those of an editor while a stroke goes on, or a new
    /// revision of the data that changes a few places. A large change made
    /// often, such as a player digging across the world, belongs in voxel
    /// edits, which also show at once.
    ///
    /// Only a real change of data is an invalidation. Data that arrives for
    /// the first time isn't one: the chunks that wait for it, having been
    /// answered [`ChunkAnswer::NotYet`], ask again by themselves.
    ///
    /// A generator fed by a server turns each chunk the server sends again
    /// into one range. Since the chunks beside it read its voxels too, the
    /// range is [`VoxelRange::sampled_by`] the key of the chunk.
    fn take_invalidations(&self) -> Vec<VoxelRange> {
        Vec::new()
    }

    /// Prepares the generator to run in `world`, once, on the main thread,
    /// before the world shares the generator with any task.
    ///
    /// See [Attaching](Self#attaching) for what belongs here.
    fn attach(&mut self, world: &mut World) {
        let _ = world;
    }
}

impl<I, G: VoxelWorldGenerator<I> + ?Sized> VoxelWorldGenerator<I> for Box<G> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        (**self).chunk(key)
    }

    fn chunk_for_mesh(&self, key: ChunkKey) -> ChunkAnswer<MeshLookup<I>> {
        (**self).chunk_for_mesh(key)
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        (**self).fill_hint(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        (**self).want(wanted)
    }

    fn reach(&self, reach: &StreamingReach) {
        (**self).reach(reach)
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        (**self).take_invalidations()
    }

    fn attach(&mut self, world: &mut World) {
        (**self).attach(world)
    }
}

/// Returns a generator that makes the lookup for each chunk key with
/// `make_lookup`.
///
/// Rust infers the types of both closures, so
/// `generator_fn(|key| move |pos| ...)` needs nothing written out. A named
/// function that takes a [`ChunkKey`] and returns a lookup works too:
/// `generator_fn(terrain)`. The generator always has the voxels, and hints
/// [`FillHint::Unknown`] until
/// [`with_fill_hint`](VoxelWorldGeneratorExt::with_fill_hint) gives it hints.
pub fn generator_fn<I, F, L>(make_lookup: F) -> GeneratorFn<F>
where
    F: Fn(ChunkKey) -> L + Send + Sync + 'static,
    L: FnMut(IVec3) -> WorldVoxel<I> + Send + 'static,
{
    GeneratorFn(make_lookup)
}

/// A generator made from a closure by [`generator_fn`].
pub struct GeneratorFn<F>(F);

impl<I, F, L> VoxelWorldGenerator<I> for GeneratorFn<F>
where
    F: Fn(ChunkKey) -> L + Send + Sync + 'static,
    L: FnMut(IVec3) -> WorldVoxel<I> + Send + 'static,
{
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        ChunkAnswer::Voxels(Box::new((self.0)(key)))
    }
}

/// The combinators every generator has.
///
/// These are the only combinators the crate provides. A generator that needs
/// another kind of composition, such as clipping one generator to a voxel
/// range, implements [`VoxelWorldGenerator`] itself.
pub trait VoxelWorldGeneratorExt<I>: VoxelWorldGenerator<I> + Sized {
    /// Returns this generator with `hint` giving its fill hints in place of
    /// its own.
    ///
    /// `hint` follows the rules of [`VoxelWorldGenerator::fill_hint`].
    fn with_fill_hint<H>(self, hint: H) -> WithFillHint<Self, H>
    where
        H: Fn(ChunkKey) -> FillHint<I> + Send + Sync + 'static,
    {
        WithFillHint {
            generator: self,
            hint,
        }
    }

    /// Returns this generator with `fallback` answering wherever this
    /// generator gives [`WorldVoxel::Unset`].
    ///
    /// This is how a game puts an authored area over its own terrain:
    /// `authored.with_fallback(terrain)`. Each voxel comes from this
    /// generator, unless this generator gives `Unset` there, and then it comes
    /// from `fallback`. [`WorldVoxel::Air`] from this generator is a voxel
    /// like any other, so it keeps `fallback` out. Where both give `Unset`,
    /// the voxel stays `Unset`, which the world shows as air.
    ///
    /// Fallbacks chain: in `a.with_fallback(b).with_fallback(c)`, `a` answers
    /// first, then `b`, then `c`.
    ///
    /// # Which generator is asked
    ///
    /// The fill hint of this generator decides, for each chunk key, which of
    /// the two generators the result asks for voxels, and what the result
    /// hints:
    ///
    /// - [`FillHint::Uniform`] of a voxel other than `Unset`: only this
    ///   generator is asked, and the result hints the same.
    /// - `FillHint::Uniform(WorldVoxel::Unset)`: only `fallback` is asked, and
    ///   the result hints what `fallback` hints.
    /// - [`FillHint::Unknown`]: both are asked, and the result hints
    ///   `Unknown`.
    ///
    /// The result answers [`ChunkAnswer::NotYet`] when a generator it asks
    /// does. A wanted key goes to [`want`](VoxelWorldGenerator::want) only on
    /// the generators asked for it, in the order the world listed it. So a
    /// `fallback` that loads its data loads nothing for a chunk that this
    /// generator hints uniform.
    ///
    /// The lookup for a key also gives the border voxels around its chunk,
    /// and only the generators asked for the key answer there. So beside a
    /// chunk that this generator hints uniform, a border voxel comes from one
    /// generator alone, even where that generator gives `Unset`. To have both
    /// answer at the edge of an authored area, hint `Unknown` for the chunks
    /// along the edge.
    ///
    /// [`attach`](VoxelWorldGenerator::attach) and
    /// [`reach`](VoxelWorldGenerator::reach) go to both generators.
    /// [`take_invalidations`](VoxelWorldGenerator::take_invalidations)
    /// returns the ranges of both, those of this generator first, including
    /// ranges where the other generator is never asked.
    ///
    /// ```
    /// # use bevy::prelude::*;
    /// # use bevy_voxel_world::prelude::*;
    /// // Stone in the 16 voxels across from x = 0, and nothing elsewhere.
    /// let authored = generator_fn(|_key| {
    ///     |pos: IVec3| {
    ///         if (0..16).contains(&pos.x) {
    ///             WorldVoxel::Solid(1)
    ///         } else {
    ///             WorldVoxel::Unset
    ///         }
    ///     }
    /// });
    /// let terrain = generator_fn(|_key| {
    ///     |pos: IVec3| {
    ///         if pos.y < 0 {
    ///             WorldVoxel::Solid(0)
    ///         } else {
    ///             WorldVoxel::Air
    ///         }
    ///     }
    /// });
    /// let generator = authored.with_fallback(terrain);
    /// # fn uses(_generator: impl VoxelWorldGenerator<u8>) {}
    /// # uses(generator);
    /// ```
    fn with_fallback<B>(self, fallback: B) -> WithFallback<Self, B>
    where
        B: VoxelWorldGenerator<I>,
    {
        WithFallback {
            first: self,
            fallback,
        }
    }
}

impl<I, G: VoxelWorldGenerator<I>> VoxelWorldGeneratorExt<I> for G {}

/// A generator whose fill hints come from a closure, made by
/// [`with_fill_hint`](VoxelWorldGeneratorExt::with_fill_hint).
pub struct WithFillHint<G, H> {
    generator: G,
    hint: H,
}

impl<I, G, H> VoxelWorldGenerator<I> for WithFillHint<G, H>
where
    G: VoxelWorldGenerator<I>,
    H: Fn(ChunkKey) -> FillHint<I> + Send + Sync + 'static,
{
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        self.generator.chunk(key)
    }

    fn chunk_for_mesh(&self, key: ChunkKey) -> ChunkAnswer<MeshLookup<I>> {
        self.generator.chunk_for_mesh(key)
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        (self.hint)(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        self.generator.want(wanted)
    }

    fn reach(&self, reach: &StreamingReach) {
        self.generator.reach(reach)
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        self.generator.take_invalidations()
    }

    fn attach(&mut self, world: &mut World) {
        self.generator.attach(world)
    }
}

/// A generator over a fallback, which answers where the generator gives
/// [`WorldVoxel::Unset`], made by
/// [`with_fallback`](VoxelWorldGeneratorExt::with_fallback).
pub struct WithFallback<A, B> {
    first: A,
    fallback: B,
}

/// The parts of a [`WithFallback`] that it asks about one chunk key.
enum Consulted {
    First,
    Fallback,
    Both,
}

impl<A, B> WithFallback<A, B> {
    /// Returns the parts asked about `key`, which the fill hint of the first
    /// part decides. Every method that takes a key goes through it, so
    /// `chunk` and `want` never disagree about which part covers a key.
    fn consulted<I>(&self, key: ChunkKey) -> Consulted
    where
        A: VoxelWorldGenerator<I>,
    {
        match self.first.fill_hint(key) {
            FillHint::Uniform(WorldVoxel::Unset) => Consulted::Fallback,
            FillHint::Uniform(_) => Consulted::First,
            FillHint::Unknown => Consulted::Both,
        }
    }
}

impl<I: 'static, A, B> VoxelWorldGenerator<I> for WithFallback<A, B>
where
    A: VoxelWorldGenerator<I>,
    B: VoxelWorldGenerator<I>,
{
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        match self.consulted(key) {
            Consulted::First => self.first.chunk(key),
            Consulted::Fallback => self.fallback.chunk(key),
            Consulted::Both => {
                // Both are asked before either answer is used, so a chunk
                // waits until both parts have its data.
                let (ChunkAnswer::Voxels(mut first), ChunkAnswer::Voxels(mut fallback)) =
                    (self.first.chunk(key), self.fallback.chunk(key))
                else {
                    return ChunkAnswer::NotYet;
                };
                ChunkAnswer::Voxels(Box::new(move |position| match first(position) {
                    WorldVoxel::Unset => fallback(position),
                    voxel => voxel,
                }))
            }
        }
    }

    fn chunk_for_mesh(&self, key: ChunkKey) -> ChunkAnswer<MeshLookup<I>> {
        use MeshLookup::{Cubes, LoweredTops};
        match self.consulted(key) {
            Consulted::First => self.first.chunk_for_mesh(key),
            Consulted::Fallback => self.fallback.chunk_for_mesh(key),
            Consulted::Both => {
                let (ChunkAnswer::Voxels(first), ChunkAnswer::Voxels(fallback)) = (
                    self.first.chunk_for_mesh(key),
                    self.fallback.chunk_for_mesh(key),
                ) else {
                    return ChunkAnswer::NotYet;
                };
                ChunkAnswer::Voxels(match (first, fallback) {
                    (Cubes(mut first), Cubes(mut fallback)) => {
                        Cubes(Box::new(move |p| match first(p) {
                            WorldVoxel::Unset => fallback(p),
                            voxel => voxel,
                        }))
                    }
                    (mut first, mut fallback) => {
                        LoweredTops(Box::new(move |p| match first.sample(p) {
                            (WorldVoxel::Unset, _) => fallback.sample(p),
                            voxel => voxel,
                        }))
                    }
                })
            }
        }
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        match self.first.fill_hint(key) {
            FillHint::Uniform(WorldVoxel::Unset) => self.fallback.fill_hint(key),
            hint => hint,
        }
    }

    fn want(&self, wanted: &[ChunkKey]) {
        let mut first = Vec::with_capacity(wanted.len());
        let mut fallback = Vec::with_capacity(wanted.len());
        for &key in wanted {
            match self.consulted(key) {
                Consulted::First => first.push(key),
                Consulted::Fallback => fallback.push(key),
                Consulted::Both => {
                    first.push(key);
                    fallback.push(key);
                }
            }
        }
        self.first.want(&first);
        self.fallback.want(&fallback);
    }

    fn reach(&self, reach: &StreamingReach) {
        self.first.reach(reach);
        self.fallback.reach(reach);
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        let mut ranges = self.first.take_invalidations();
        ranges.extend(self.fallback.take_invalidations());
        ranges
    }

    fn attach(&mut self, world: &mut World) {
        self.first.attach(world);
        self.fallback.attach(world);
    }
}

/// A block of level-0 voxel positions on the world grid. It holds `min` and
/// stops short of `max`, as a Rust `Range` does.
///
/// For example, the range from `(0, 0, 0)` to `(32, 32, 32)` holds the
/// voxels of the level-0 chunk at the origin, and not the voxel at
/// `(32, 0, 0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VoxelRange {
    /// The minimum corner, which is in the range.
    pub min: IVec3,
    /// The maximum corner, which isn't in the range.
    pub max: IVec3,
}

impl VoxelRange {
    /// Every voxel position, from `IVec3::MIN` up to `IVec3::MAX`.
    pub const EVERYTHING: Self = Self {
        min: IVec3::MIN,
        max: IVec3::MAX,
    };

    /// The range from `min` up to, but not including, `max`.
    pub const fn new(min: IVec3, max: IVec3) -> Self {
        Self { min, max }
    }

    /// Returns the range of the voxels of the chunk at `key`, at any LOD
    /// level.
    pub fn of_chunk(key: ChunkKey) -> Self {
        let min = key.min_voxel();
        Self::new(min, min.saturating_add(IVec3::splat(key.voxel_extent())))
    }

    /// Returns the range of the voxels the lookup for `key` may be asked
    /// about: those of the chunk and of the 26 chunks beside it at the same
    /// level.
    ///
    /// A chunk reads a border of voxels around it, whose depth depends on its
    /// data shape. A generator can't see the data shape, so this range is the
    /// deepest the border can be. For data stored in blocks aligned with
    /// chunks, it touches the same blocks as the exact border.
    pub fn sampled_by(key: ChunkKey) -> Self {
        let extent = IVec3::splat(key.voxel_extent());
        let min = key.min_voxel();
        Self::new(min.saturating_sub(extent), min.saturating_add(extent * 2))
    }

    /// Returns whether `position` is in the range.
    pub fn contains(&self, position: IVec3) -> bool {
        position.cmpge(self.min).all() && position.cmplt(self.max).all()
    }
}

/// A generator as the world holds it: type-erased, and shared with every task
/// that reads the generated layer.
pub(crate) type SharedGenerator<I> = Arc<dyn VoxelWorldGenerator<I>>;

/// The generator of world `C`, built and attached at startup by
/// [`install`](Self::install), and replaced by [`switch`](Self::switch).
#[derive(Resource)]
pub(crate) struct WorldGenerator<C: VoxelWorldConfig> {
    pub generator: SharedGenerator<C::MaterialIndex>,
    /// The generator `VoxelWorld::set_generator` was last given, until
    /// `switch` installs it. It waits here because `attach` needs the whole
    /// world, which `VoxelWorld` can't borrow.
    next: Mutex<Option<Box<dyn VoxelWorldGenerator<C::MaterialIndex>>>>,
    /// Set by `switch`, so that the next `take_invalidations` invalidates
    /// [`VoxelRange::EVERYTHING`].
    switched: AtomicBool,
}

impl<C: VoxelWorldConfig> WorldGenerator<C> {
    /// Builds the generator from the config resource, attaches it, and
    /// inserts it as this resource.
    ///
    /// It runs as a startup system after the config copy follows a config
    /// inserted after the plugin, so the generator comes from the config the
    /// world starts with.
    pub fn install(world: &mut World) {
        let generator = Self::attached(world, world.resource::<C>().generator());
        world.insert_resource(generator);
    }

    /// Keeps `generator` for [`switch`](Self::switch) to install on the next
    /// run of the chunk lifecycle, in place of any generator kept before.
    pub fn set(&self, generator: Box<dyn VoxelWorldGenerator<C::MaterialIndex>>) {
        *self.next.lock().unwrap() = Some(generator);
    }

    /// Returns whether a generator waits for [`switch`](Self::switch).
    pub fn has_next(&self) -> bool {
        self.next.lock().unwrap().is_some()
    }

    /// Attaches the generator kept by [`set`](Self::set) and installs it, so
    /// that every chunk task and light task started from now on reads it.
    ///
    /// The old generator is dropped with the ranges it hadn't reported. The
    /// next [`take_invalidations`](Self::take_invalidations), right after it
    /// in the same frame, invalidates every voxel instead.
    pub fn switch(world: &mut World) {
        let Some(mut generator) = world.resource::<Self>().next.lock().unwrap().take()
        else {
            return;
        };
        generator.attach(world);
        let mut installed = world.resource_mut::<Self>();
        installed.generator = Arc::from(generator);
        *installed.switched.get_mut() = true;
    }

    /// Takes the ranges the generator invalidated since the last frame, and
    /// regenerates the chunks they reach. On the frame of a
    /// [`switch`](Self::switch), it takes the ranges of the new generator and
    /// invalidates [`VoxelRange::EVERYTHING`] in their place.
    ///
    /// It runs right after voxel edits are committed, before the light chain
    /// and before chunk requests are applied. So light follows the ranges
    /// later in the same frame, and every chunk task and light task that starts
    /// this frame reads the new answers of the generator.
    ///
    /// Each range asks every spawned chunk, at any LOD level, whose padded
    /// voxels touch the range to regenerate. A regenerated chunk starts from
    /// scratch, so it waits for data like a new chunk, and keeps its mesh
    /// until its new voxels are published. Voxel edits aren't touched.
    ///
    /// In a lit world, light relights around the ranges, and only
    /// [`VoxelRange::EVERYTHING`], from a switch, resets it. Coarse chunks
    /// never relight, so every coarse chunk whose walk for sky light passes a
    /// range regenerates too. Finding them costs a test per spawned chunk and
    /// range.
    pub fn take_invalidations(
        generator: Res<Self>,
        requests: Res<ChunkRequests<C>>,
        #[cfg(feature = "light_propagation")] light: Option<
            Res<crate::light::LightSettings<C>>,
        >,
        #[cfg(feature = "light_propagation")] index: Res<ChunkIndex<C>>,
        #[cfg(feature = "light_propagation")] config: Res<C>,
    ) {
        let mut ranges = generator.generator.take_invalidations();
        if generator.switched.swap(false, Ordering::Relaxed) {
            ranges = vec![VoxelRange::EVERYTHING];
        }
        ranges.retain(|range| range.min.cmplt(range.max).all());
        if ranges.is_empty() {
            return;
        }
        requests.regenerate_boxes(
            ranges
                .iter()
                .map(|range| EditedBox::world(range.min, range.max - IVec3::ONE)),
        );
        #[cfg(feature = "light_propagation")]
        if let Some(light) = light {
            let coarse = light.coarse_walks_passing(&ranges, index.world_keys(), &config);
            requests.regenerate_keys(coarse.into_iter().map(crate::grid::GridKey::world));
            light.invalidate(&ranges);
        }
    }

    /// Makes the calls the world makes on its generator each frame once the
    /// chunk tasks of the frame have started: [`want`](VoxelWorldGenerator::want)
    /// and then [`reach`](VoxelWorldGenerator::reach). The third call,
    /// [`take_invalidations`](VoxelWorldGenerator::take_invalidations), comes
    /// earlier in the frame, from [`take_invalidations`](Self::take_invalidations).
    ///
    /// It runs after chunk tasks start, and after light starts its work in a
    /// lit world, so the chunks that wait for data this frame are known. The
    /// calls come in this order:
    ///
    /// 1. [`want`](VoxelWorldGenerator::want) gets the chunks waiting for
    ///    data, in the start order from the cameras as they are now. A chunk
    ///    that retired this frame is no longer Pending, so it is left out.
    ///    In a lit world, the keys light waits for follow. Each is at the LOD
    ///    level of the chunk whose light waits for it. Those of sky probes
    ///    come first, then those the walks of chunk tasks found missing, then
    ///    those the walks of coarse chunks found missing, then those of fill
    ///    probes. Only the walks of coarse chunks ask above level 0. A key
    ///    already in the list isn't listed again.
    /// 2. [`reach`](VoxelWorldGenerator::reach) gets the streaming reach,
    ///    from the positions of the cameras of the world. While there is no
    ///    camera, the generator gets the reach of the last frame that had one
    ///    again, since the chunks stay as that frame left them too.
    ///
    /// It costs a sort of the chunks waiting for data.
    #[allow(clippy::too_many_arguments)]
    pub fn hand_over_wanted_and_reach(
        generator: Res<Self>,
        index: Res<ChunkIndex<C>>,
        config: Res<ConfigCopy<C>>,
        cameras: CameraInfo<C>,
        mut last_reach: Local<Option<StreamingReach>>,
        #[cfg(feature = "light_propagation")] probes: Option<
            Res<crate::light::probe::SkyProbes<C>>,
        >,
        #[cfg(feature = "light_propagation")] fill: Option<
            Res<crate::light::fill::driver::SkyFillWork<C>>,
        >,
        #[cfg(feature = "light_propagation")] work: Option<
            Res<crate::light::relight::LightWork<C>>,
        >,
    ) {
        let snapshots: Vec<_> = cameras
            .iter()
            .filter(|(camera, _)| camera.is_active)
            .map(|(camera, transform)| CameraSnapshot::of(camera, transform))
            .collect();
        let positions: Vec<_> = snapshots.iter().map(CameraPosition::from).collect();

        #[allow(unused_mut)]
        let mut wanted =
            index.waiting_for_data(&positions, config.0.min_despawn_distance());
        #[cfg(feature = "light_propagation")]
        {
            // Everything but the walks of coarse chunks lights level-0 chunks,
            // so it waits for level-0 keys. The walks of coarse chunks give
            // keys at the level of their chunk.
            let level_0 = |position| ChunkKey::new(position, 0);
            let light = probes
                .iter()
                .flat_map(|probes| probes.wanted())
                .map(level_0)
                .chain(work.iter().flat_map(|work| work.coarse_wanted()))
                .chain(fill.iter().flat_map(|fill| fill.wanted()).map(level_0));
            let mut listed: bevy::platform::collections::HashSet<ChunkKey> =
                wanted.iter().copied().collect();
            for key in light {
                if listed.insert(key) {
                    wanted.push(key);
                }
            }
        }
        generator.generator.want(&wanted);

        if !positions.is_empty() || last_reach.is_none() {
            *last_reach = Some(StreamingReach::new(config.0.clone(), &snapshots));
        }
        if let Some(reach) = last_reach.as_ref() {
            generator.generator.reach(reach);
        }
    }

    /// Attaches `generator` to `world`, and returns it.
    fn attached(
        world: &mut World,
        generator: impl VoxelWorldGenerator<C::MaterialIndex>,
    ) -> Self {
        let mut generator: Box<dyn VoxelWorldGenerator<C::MaterialIndex>> =
            Box::new(generator);
        generator.attach(world);
        Self {
            generator: Arc::from(generator),
            next: Mutex::new(None),
            switched: AtomicBool::new(false),
        }
    }

    /// Returns the generator of `config`, attached to no world, for unit
    /// tests that run a part of the world without an app.
    #[cfg(test)]
    pub fn of(config: &C) -> SharedGenerator<C::MaterialIndex> {
        Arc::new(config.generator())
    }
}
