//! The terrain of `bevy_voxel_world`: a generator that streams a terrain
//!
//! [`Terrain`] is a [`VoxelWorldGenerator`] like any other, so it goes
//! anywhere in a stack of generators through `with_fallback`. It answers
//! each chunk from the precomputed columns of its chunk column, which it
//! reads through a terrain column source: the stored columns of a world
//! file that [`Terrain::new`] reads through its kind owner, as § A game
//! reads a world file says. With `precompute`, it has two more: the live
//! columns that `Terrain::live` works out from settings built in code, and
//! the stored columns of a `PrecomputedTerrain` that `Terrain::precomputed`
//! streams. All give the same voxels for the same settings, bit for bit.
//! Its voxels are:
//!
//! - solid below the terrain surface, and `Unset` above it, so that a
//!   generator stacked beneath the terrain shows there. A voxel (x, y, z)
//!   lies below the surface when its centre does: y + 0.5 below its
//!   column's kept surface;
//! - each solid voxel's material, from the soil layers, the base material
//!   and the material rules, as `bvw_terrain_core`'s `materials` module
//!   works it out from the column's kept inputs, through the material IDs
//!   mapped to the game's indexes when the settings land. A chunk's
//!   materials are worked out a column at a time, as runs down the column.
//!   A rule over depth below a cave or height above a cave reads them as
//!   running counts down and up the column, from the chunk's caves, with
//!   each voxel past the chunk's samples worked out alone, only as far as
//!   the rules need;
//! - `Air` below the surface wherever an enabled cave carver carves, as
//!   `bvw_terrain_core`'s `caves` module works it out. Carvers never choose
//!   materials, so a cave wall shows the soil layers at its own depth. A
//!   chunk's caves are worked out for the whole chunk when its first solid
//!   cell is asked for, over the samples of its cave band, each carver's
//!   noises at the corners of a grid of 4 × 8 × 4 cells and interpolated
//!   between them, skipping the cells whose corners decide them. Caves
//!   carve beyond the rectangle too, under a `floor` fill;
//! - beyond the terrain rectangle, the terrain fill: with `floor`, solid
//!   below the fill height, with the fill column's soil layers and rules,
//!   and `Unset` above it, and with `none`, `Unset` throughout;
//! - at a coarse LOD level, in each cell, solid where level 0 is at the
//!   cell's minimum corner, and carved where level 0 is carved there, with
//!   the material level 0 gives the cell's topmost voxel, carved or not:
//!   the highest of the cell, in its minimum corner's column, whose centre
//!   lies below the surface. So a thin soil layer still shows far away, and
//!   finding it costs no cave evaluation, though a rule over the cave
//!   inputs scans the caves from it at level 0's voxels;
//! - `Unset` in the padding except where there is water. Solid terrain
//!   draws a skirt at the chunk border to close seams between levels.
//!   Neighbouring water cells hide the wall between them.
//!
//! The default mesher places exposed translucent water at the top of
//! its highest level-0 water voxel. The surface of a flat sea thus meets
//! at the same height across LOD levels, even within a coarse cell.
//!
//! # Fill hints
//!
//! The terrain hints air close over its surface and the base material
//! close under it, so a world's spawning rays pass through the air and
//! stop at the rock, and only the chunks the surface crosses are
//! generated. Every chunk column at every LOD level from 0 to 15 has
//! **hint bounds**: five heights over its whole footprint at level 0, since
//! BVW counts a coarse chunk as uniform only when its whole level-0 extent
//! is. They are the highest and the lowest terrain surface, the highest and
//! the lowest water top, and the base top, below which only the base
//! material lies. Each may lie beyond its exact value, never short of it,
//! rounded outward to whole voxels, so a hint from them is never wrong.
//! Until the terrain has water its water tops are empty. The base top is
//! the soil layers' and the material rules': the lowest surface less the
//! most the soil layers add up to, lowered to the lowest any rule can match
//! within the footprint, and none where a rule can match at any depth. A
//! rule over depth below a cave or height above a cave can match no lower
//! than its range reaches under the lowest cave air can be.
//!
//! The hint rule answers `fill_hint` for a key from its chunk column's hint
//! bounds at its LOD level: `Uniform(Unset)` where the chunk's whole
//! level-0 extent lies at or above both the highest surface and the highest
//! water top, so a generator stacked beneath the terrain shows there; the
//! base material where its top is at or below the base top, strictly below
//! the lowest surface and beyond the reach of caves. This keeps the top
//! face visible when the surface falls on a chunk boundary. Other chunks
//! get `Unknown`.
//!
//! A chunk is out of the carvers' reach when it lies wholly below the
//! lowest surface less the deepest any enabled carver reaches, or wholly
//! outside every enabled carver's heights. These are the depths and heights
//! at which its openness or width can be above 0, worked out once when the
//! settings land. A carver whose openness or width follows neither depth
//! nor height reaches everywhere, so then no chunk below the surface is
//! hinted the base material. The hint bounds themselves stay free of caves.
//! The terrain never sets a sky ceiling.
//!
//! Hint bounds sit in a flat table per LOD level over the terrain
//! rectangle, the level-0 table over the whole of it, read with no lock and
//! no hash, since a world asks for hints many millions of times a stream.
//! They're allocated up front, at about 44 bytes a chunk column at level 0
//! and a third more for the coarser levels. The rectangle has no cap, so
//! settings whose tables can't be allocated are refused with
//! [`TerrainRefusal::HintTables`], which gives the bytes they need.
//! Live columns fill each slot the first time it's asked for, from the
//! bounds over the chunk column's footprint on the surface and on the kept
//! inputs the soil layers and rules read, and a change of settings that
//! invalidates everything empties every slot. Beyond the rectangle the
//! bounds are the fill column's constants: with `floor`, the fill height
//! for both surfaces, and the fill column's own base top, worked out once
//! when the settings land; with `none`, nothing at all, so every chunk
//! there is air.
//!
//! With `precompute`, live columns' handle has two calls for an editor
//! whose view goes a few LOD levels coarser while a setting is dragged:
//! `LiveColumns::hinted_columns` lists the chunk columns, by LOD level,
//! whose slots the tables hold, which the editor calls as the drag begins;
//! and `LiveColumns::work_out_hint_bounds` returns a task on Bevy's async
//! compute pool that works out the hint bounds of the chunk columns it's
//! given, for the settings the handle holds, and fills their slots, which
//! the editor calls after the release with that list, and refines its view
//! once the task is done. A slot filled meanwhile is left as it is, and
//! once the handle lets those settings go, the task fills nothing more.
//!
//! # Painted maps
//!
//! With `precompute`, live columns' handle takes the painted maps' cells:
//! `LiveColumns::set_painted_map` a whole map, and
//! `LiveColumns::change_painted_map` the regions of columns a stroke
//! changed. Until it holds the cells of every painted map the settings
//! list, every chunk within the rectangle is `NotYet`; a map handed over
//! with no region counts as held, and reads unpainted. It takes each change
//! off the main thread, in the order handed over, and where something the
//! voxels read follows a value map whose cells changed, it invalidates only
//! the columns whose readings changed, grown by the B-spline's reach of 2
//! cells, at every height, keeping every tile and hint slot outside them.
//! Stored columns the handle holds are current only where they were
//! precomputed from the cells it holds, so a stroke leaves the regions of
//! columns it reaches stale. Cue maps' cells are held, and read by nothing
//! yet.
//!
//! # A game reads a world file
//!
//! A game opens a world file that holds a terrain, and streams the
//! file's authored voxels on top of it. It writes the stack in two steps,
//! with no plugin and no shortcut: [`Terrain::new`] is the generator,
//! placed anywhere in the stack through `with_fallback`, and
//! [`Terrain::owner`] is its kind owner, registered with `with_owner` on the
//! `WorldFileGenerator` of the file that holds the terrain's sections:
//!
//! ```no_run
//! # use bevy_voxel_world::prelude::*;
//! # use bevy_voxel_world::world_file::WorldFileGenerator;
//! # use bvw_terrain::Terrain;
//! # let bind = |material: &bevy_voxel_world::world_file::WorldFileMaterial| {
//! #     u8::try_from(material.id()).ok()
//! # };
//! let terrain = Terrain::new();
//! WorldFileGenerator::new("levels/island.bvw", bind)
//!     .with_owner(terrain.owner())
//!     .with_fallback(terrain)
//! # ;
//! ```
//!
//! A later stack repeats the two steps for each generator that reads
//! sections of its own, each in its own place: the terrain may sit directly
//! beneath its file, under another layer, or beneath another file. An owner
//! belongs to the one generator it's registered on, and registering it on a
//! second panics, naming both. Worlds that open one path with one material
//! index share the file, and each registers its own terrain's owner, so
//! each terrain holds its own settings and tables.
//!
//! The owner claims `bvw:terrain` and `bvw:terrain-hint-bounds`, and
//! `bvw:terrain-columns` through its handle to the regions of columns the
//! file keeps resident, and nothing of the painted maps, which a game
//! skips. The world file calls it:
//!
//! - **to judge** each section's entry from the manifest: the terrain's
//!   `algorithm_version`, and the columns' `planes`, which must hold every
//!   built-in plane this release reads;
//! - **to check**, on the IO pool, the terrain's settings with the one
//!   checker against the file's bound material table, and the hint bounds
//!   with `bvw_world_file`'s decoder. Checking the settings also makes the
//!   hint tables over their rectangle;
//! - **to install** them when the file becomes ready: the terrain maps
//!   every material ID the settings name to the game's index once, from the
//!   bound table, and fills its hint tables from the hint bounds, a lowest
//!   surface or base top stored as `i32::MIN` read as nothing.
//!
//! Until its owner installs, the terrain answers every key `NotYet` and
//! hints `Unknown`, and the file answers no key either. Its stored columns
//! then read regions of columns through the owner's handle: the terrain
//! passes the handle the `want` and `reach` it gets for exactly the keys
//! it's asked about, and BVW's world file module keeps the regions they
//! read resident. A key whose regions of columns aren't in yet answers
//! `NotYet`, and a region of columns that fails for good leaves a hole,
//! every key that reads it answering `NotYet`, as the module reports. A
//! resident file holds every region before it's ready, and the terrain
//! decodes them in its lookups, into a cache, so it never answers `NotYet`.
//!
//! **What refuses a file**, each reason naming why:
//!
//! - a `bvw:terrain` section with no kind owner for it on the generator;
//! - an algorithm version this release doesn't make, as in "needs terrain
//!   algorithm version 1, this reader makes 0";
//! - precomputed columns or hint bounds that are stale or missing, as in
//!   "the terrain's precomputed columns are stale: open the file in the
//!   editor to precompute them". Columns lacking a plane this release reads,
//!   or a noise field or value map the settings follow, count as stale;
//! - precomputed columns whose part index, or hint bounds whose part, fail
//!   for good, as in "the terrain's precomputed columns can't be read: …";
//! - every problem the one checker finds in the settings, with where it is,
//!   as in "noise layer "Hills": opacity 1.4 is outside 0..1", and hint
//!   bounds that don't decode;
//! - hint tables that can't be made, as in "the terrain's hint tables need
//!   3.1 GB, more than this machine can give".
//!
//! A file with no `bvw:terrain` section gives an empty terrain, which
//! answers and hints `Unset` everywhere once the file is ready, so the
//! generators beneath it show. A game that needs a terrain checks the
//! manifest itself.
//!
//! **A reload changes only what it reaches.** When the file reloads, as
//! when the editor saves while a game watches it, the owner installs the
//! new revision inside the reload's swap, and its hint bounds go into the
//! flat tables in that frame. What it regenerates:
//!
//! - each region of columns whose part changed, came or went: BVW's world
//!   file module diffs the columns' parts by hash and invalidates each one's
//!   footprint at every height, keeping the regions that didn't change. So a
//!   stroke on a value map that only material rules follow regenerates, and
//!   relights, only around the stroke;
//! - everything, which resets light, when anything else the terrain reads
//!   of the settings changed: the soil layers, the material rules, the cave
//!   carvers, the base material, the water's material and whether it's
//!   enabled, the terrain seed, the sea level, the rectangle, the fill and
//!   the fill height, or the game's index a material they name binds to;
//! - nothing more after a rename, or a change to the stack or the noise
//!   fields, whose columns the diff covers;
//! - everything when the reload adds or removes the `bvw:terrain` section.
//!
//! A revision the owner can't use, judged unusable or refused by its check,
//! is given up with one error, and the world keeps the revision it has.
//!
//! # A game that precomputes
//!
//! With `precompute`, a game that builds a terrain's settings itself, such
//! as a new world from options its player picks, precomputes them with
//! `precompute()`, re-exported from `bvw_terrain_core` with its
//! `Options`, the rest of its module as the module `precompute`, and
//! `PrecomputedTerrain` and `MADE_BY`, so that it names only this
//! crate. `Terrain::precomputed(result, bind)` then streams the result, a
//! generator of its own, the world's or a fallback anywhere in a stack,
//! with no world file. `bind` has the shape `WorldFileGenerator::new`
//! takes, and runs once for each material the settings name.
//!
//! Its stored columns fill each column tile from the regions of
//! precomputed columns under the chunk column and beside it, at the key's
//! LOD level, or at the top level for a coarser key, a region that doesn't
//! meet the rectangle reading as the fill. A `PrecomputedTerrain` holds
//! every region in its file encoding, and decodes each in the lookup that
//! first needs it, into a cache shared by every lookup, by the hash of the
//! region's part, so identical regions, such as the many that hold only
//! the fill, cost one copy. The cache keeps the `REGION_CACHE_SIZE`
//! regions used last. So the terrain never answers `NotYet`. Its hint
//! bounds are read into the flat tables when it's made, a lowest surface
//! or base top stored as `i32::MIN` as nothing, below every height.
//!
//! **To keep the world**, a game writes the result into a world file and
//! reads it back like any other, through the two steps.
//! `PrecomputedTerrain::sections` gives its `bvw:terrain-columns` and
//! `bvw:terrain-hint-bounds` sections: their entries, derived from the
//! entries of the file's `bvw:terrain` section and of every painted map
//! section in it, which the game passes, each source stamped with its
//! section hash, and every object they name, as stored. The `bvw:terrain`
//! entry names the settings' version in its `algorithm_version` attribute,
//! which is part of its section hash. The game writes them with
//! `bvw_world_file`'s public pieces, its `directory` feature on: the
//! material table, the settings as their JSON part, each painted map's
//! cells through `ValueCells` and `CueCells`, then the two sections'
//! objects, then the manifest holding every entry. The
//! `terrain_world_file` example does so.
//!
//! Nothing precomputes stale or missing columns by itself: opening such a
//! file is refused, naming why. A game that wants to precompute instead
//! reads the manifest, the settings and the painted maps with the
//! directory reader, outside BVW's loader, precomputes, writes the result
//! into the file or a copy of it somewhere writable, and opens that. That's
//! native only: on the web, a game precomputes from settings it builds and
//! streams them with `Terrain::precomputed`.
//!
//! # Live columns and stored columns
//!
//! With `precompute`, an editor that runs the terrain precompute as its
//! author works hands live columns' handle each run's results.
//! `LiveColumns::take_stored` takes a `PrecomputedTerrain` as the handle's
//! stored columns, and `LiveColumns::take_landed` takes each stage's
//! result, a `Landed`, as it lands, swapping it in, in the call, and saying
//! what the swap invalidates, an `Invalidated`. The precomputed columns'
//! stage's result is the finished `PrecomputedTerrain`, taken as stored
//! columns. The result the handle lets go is dropped on a thread the handle
//! keeps for that, never on the thread that swapped it, since freeing a
//! large result on an editor's main thread costs it a frame.
//!
//! A region of columns is current for the settings the handle holds when
//! the hash of what every column reads and the region's own hash, as the
//! precompute recorded them, match those settings, their material table
//! and the painted maps, as `precompute::reach` compares them. Where every
//! region a tile reads is current, live columns fill the tile from them,
//! through the stored adapter, and where the stored hint bounds' own hash
//! matches, they fill hint slots from them. Elsewhere they work columns out
//! and bound hints over a box, as before. A change of settings makes
//! regions stop being current exactly where it reaches, and their tiles
//! and hint slots go back to live columns' own.
//!
//! Stored columns this release made give the bits live columns give with
//! the same stream power and rivers and lakes results. Taking them can
//! invalidate the columns reached by the passes whose results they replace.
//! Stored columns another
//! release made carry no hashes this release can compare, and may give
//! other bits. They're current, every region and the hint bounds, for
//! exactly the settings and material table they were made from, so a world
//! opened from them shows them as they are until the author changes
//! anything. Taking them, and the first change after, invalidates every
//! voxel.
//!
//! An erosion step's stream power gives live columns a change of the
//! surface, which the stage works out over the whole world. The handle
//! holds the change of the last result it was given for each erosion step,
//! by the step's key, taken from a stage as it lands, `take_landed`, from
//! the kept results of a `PrecomputedTerrain` that `take_stored` takes, or
//! from those of one `take_kept` takes, as a file opens whose columns are
//! stale. The surface adds the change in every column, under the step's
//! gully filter, as the precomputed columns do, so live and precomputed
//! columns give the same bits wherever the change is the one the columns
//! were made with. A step that has been given none reads a change of 0;
//! one whose stream power settings have changed samples the previous
//! change on its original grid until the stage lands with another. A result
//! read from a file uses the current grid when the node counts match. A
//! change's pyramid of hulls, which bounds a box, is built on the run's
//! threads or where a file is read. A swap invalidates the columns whose
//! rounded change differs on the same grid, or the footprints of both
//! changes when the grid changes. Those columns are grown by Catmull-Rom's
//! 2 nodes and by the gully filters'
//! reach, 1.5 times the largest gully size, rounded up, and 8 columns, at
//! every height, an `Invalidated::Columns`: every tile and hint slot wholly
//! outside them stands. A stroke on a painted map grows its columns by
//! that reach too, where an enabled erosion step with the gully filter on
//! lies above what follows the map.
//!
//! Once the handle holds stored columns, the spreads of the built-in
//! inputs, the surface height and the slope, read the values they hold at
//! level 0 on the spreads' grid wherever their regions are current, and
//! live values elsewhere.
//!
//! `LiveColumns::stage_times` reports how long each stage last took and whether
//! it covered every region. The precompute estimate adds the time of the
//! last complete run of each stage. A stage that has never run in full
//! contributes its initial estimate. For stream power,
//! `LiveColumns::stream_power_cost` also reports the node count.
//!
//! The rivers and lakes pass also gives live columns a surface change,
//! beside its water planes and river columns at coarse LOD levels. While
//! the pass reruns, live columns keep the last river and lake levels
//! wherever the edited ground remains below them. Rising ground displaces
//! the water. A provisional sea covers ground below sea level. Stored
//! water supplies the levels until the first pass lands.
//!
//! # The settings
//!
//! The settings, their JSON and the one checker are `bvw_terrain_core`'s,
//! re-exported here, so that games and editors name only this crate:
//! [`TerrainSettings`], [`settings`], [`curve`] and [`problem`], with the
//! [`Bound`] and [`BoxBound`] a setting's bounds come as. A terrain
//! takes its settings with the material table they name materials from,
//! and a binding of the shape `WorldFileGenerator::new` takes, which turns
//! each material the settings name into the game's material index, once,
//! when settings land.
//!
//! # Column tiles
//!
//! A chunk's lookup reads the column tile of its chunk column at its LOD
//! level: the 34 × 34 cells its samples stand on, its padding included.
//! Tiles are shared between lookups in a cache behind a lock, so whichever
//! lookup of a chunk column first needs its tile works it out, once, and
//! every other lookup reads it through an `Arc`. The cache keeps the 1,024
//! tiles used last.
//!
//! # Terrain panel queries
//!
//! With `precompute`, the live handle answers queries for the terrain panel.
//! Queries for noise costs, warp folds, cave reach and rules that cannot
//! match return immediately. Sampling spreads and pictures, estimating precompute
//! time, and measuring chunk, material and cave costs return a Bevy `Task`.
//! Dropping the task cancels it.
//!
//! Each `Answer` carries a count that advances when the settings change.
//! An editor can use this count to discard answers for older settings.
//!
//! - **Noise costs.** A `PieceCost` gives the mean time per column over up
//!   to 64 tiles since a field or layer last changed. This includes the warp
//!   for a field and the curves and blend for a layer. Live columns read the
//!   Bevy clock at each boundary between pieces. A change to a dependency
//!   resets only the affected timings. Disabled layers and fields that no
//!   column reads are unused.
//! - **Reference chunk.** `reference_chunk_time` measures the time per
//!   level-0 chunk for the `noise_terrain_lod` lookup. All terrain handles
//!   in a process share this measurement.
//! - **Streaming cost.** `relative_streaming_cost` divides the lookup time
//!   for the central surface chunk by the reference time. It repeats the
//!   measurement when settings that affect voxels change. Several chunks
//!   share a decoded region, so the estimate excludes decoding.
//! - **Precompute estimate.** Each stage uses the time of its last complete
//!   run when available. Before that, the estimator samples the central
//!   tile for costs it has not measured. It counts noise layers, gully
//!   filters and noise fields at every stored level, and the base top at
//!   level zero. It divides this work across the available threads. Stream
//!   power uses a single-thread estimate based on nodes and steps. The
//!   estimate excludes encoding the columns.
//! - **Each enabled soil layer's and material rule's cost**, a
//!   `MaterialCosts`: the time a game pays for it per chunk, over the
//!   level-0 chunk the surface crosses at the rectangle's centre column.
//!   The chunk's materials are worked out with the soil layers and rules as
//!   held, then with each enabled one disabled in turn, the median of 9
//!   runs each, and an item's cost is the difference, never below 0. It's
//!   timed again whenever the settings a game's voxels read change.
//! - **Each enabled cave carver's cost**, a `CarverCosts`: the time a game
//!   pays for it per chunk, over the level-0 chunks of the chunk column at
//!   the rectangle's centre, from the one the surface crosses down through
//!   the deepest any enabled carver reaches, at most 8. Their caves are
//!   worked out with the carvers as held, then with each enabled one
//!   disabled in turn, the median of 9 runs each, and a carver's cost is
//!   the difference over the chunks' count, never below 0. It's timed
//!   again whenever the settings a game's voxels read change.
//! - **A room carver's noise spread**, a histogram of 48 bins over −1..1
//!   of its noise after its style and its warp, with its 2 % and 98 %
//!   marks, sampled on a grid of 128 × 128 cells over the terrain
//!   rectangle at 8 heights spaced by its feature size times its vertical
//!   stretch from 0 down; and **a cave carver's warp fold**, its warp
//!   strength times the most any partial derivative of its warp's noises
//!   can be per voxel, 0 without a warp. Past 1, the warp can fold the
//!   caves over.
//! - **The rules that can match nothing**, each with a typed reason, a
//!   `NoMatchReason`, and the condition it comes from, from the settings
//!   alone.
//! - **Spreads** of a noise field, the slope, the surface height and the
//!   surface below a stack entry, each a histogram of 48 bins over the
//!   input's range with its 2 % and 98 % marks, sampled on a grid of
//!   256 × 256 cells over the terrain rectangle; **pictures** of a noise
//!   field or of the surface after a stack entry; and **a noise field's
//!   warp fold**. These are `bvw_terrain_core`'s, worked out from the
//!   settings alone.
//!
//! # The arithmetic
//!
//! Everything here that reaches a voxel gives the same bits on every
//! platform, as everything in `bvw_terrain_core` does. The crate's
//! `clippy.toml` bans what doesn't, as that crate's does, with Bevy's float
//! maths banned method by method, since its glue holds Bevy's vectors.
//!
//! # Features
//!
//! The terrain kind owner uses the `world_file` feature of
//! `bevy_voxel_world` in every build.
//!
//! Enable `precompute` to build terrain in memory with `bvw_terrain_core`,
//! stream the result with `Terrain::precomputed` or evaluate live columns.
//! This feature also provides terrain panel queries and uses `noise` for the
//! reference chunk. Games that only read world files can leave it off.
//!
//! `light_propagation`, off by default, forwards `bevy_voxel_world`'s, for
//! the examples' lit worlds:
//! `cargo run -p bvw_terrain --example live_terrain --features precompute,light_propagation`,
//! and `precomputed_terrain`, which precomputes a terrain built in code and
//! streams its result, with the same features.
//!
//! [`VoxelWorldGenerator`]: bevy_voxel_world::prelude::VoxelWorldGenerator

#[cfg(feature = "precompute")]
mod dropper;
mod hints;
#[cfg(feature = "precompute")]
mod live;
mod materials;
#[cfg(feature = "precompute")]
mod once;
#[cfg(feature = "precompute")]
mod reference_chunk;
mod refusal;
mod source;
mod stored;
mod terrain;
#[cfg(all(test, feature = "precompute"))]
mod tests;
// `bvw_terrain_core`'s test helpers, which its `stacks` module, included
// by the tests, names from the crate's root.
#[cfg(all(test, feature = "precompute"))]
#[path = "../../bvw_terrain_core/tests/common/mod.rs"]
mod common;
#[cfg(all(test, feature = "precompute"))]
#[path = "../../bvw_terrain_core/tests/noise/mod.rs"]
mod noise;
mod tiles;
mod world_file;

#[cfg(feature = "precompute")]
pub use bvw_terrain_core::MADE_BY;
#[cfg(feature = "precompute")]
pub use bvw_terrain_core::power;
#[cfg(feature = "precompute")]
pub use bvw_terrain_core::precompute::{self, Options, PrecomputedTerrain, precompute};
pub use bvw_terrain_core::{
    AlgorithmVersion, Bound, BoxBound, BuiltInInput, CueReading, Curve, CurveForm,
    CurvePoint, Input, PaintedMapSection, PaintedMapSectionKind,
    PaintedMapSectionProblem, PathStep, Reading, Setting, SettingsFault, SettingsItem,
    SettingsProblem, Terraces, TerrainSeed, TerrainSettings, curve,
    painted_map_section_problems, problem, settings,
};
#[cfg(feature = "precompute")]
pub use bvw_terrain_core::{
    materials::{NoMatch, NoMatchReason},
    rivers::guide::{along as water_guide_samples, outline_crosses},
    spread::{SPREAD_BINS, Spread},
    surface::{Picture, Sampled},
};
pub use bvw_world_file::materials::{MaterialEntry, MaterialTable};
#[cfg(feature = "precompute")]
pub use live::{
    Answer, CarverCosts, ChunkColumns, Invalidated, LiveColumns, MaterialCosts,
    PaintedMapPicture, PaintedMapPixels, PieceCost, StreamPowerCost, TIMED_TILES,
    WaterCost, WaterSurfacePicture,
};
pub use refusal::TerrainRefusal;
#[cfg(feature = "precompute")]
pub use stored::REGION_CACHE_SIZE;
pub use terrain::{ClampedValues, Terrain};
pub use tiles::TILE_CACHE_SIZE;
