//! The terrain of `bevy_voxel_world`, with no Bevy dependency
//!
//! This crate holds a terrain's settings and the rules that decide its
//! voxels from precomputed columns. With the `precompute` feature it also
//! works out those columns from the settings and painted maps.
//!
//! `bvw_terrain` builds on this crate, re-exports what games and editors
//! use of it, and streams the terrain into a voxel world through Bevy.
//!
//! This crate holds:
//!
//! - [`TerrainSettings`] and the records it's made of, in [`settings`], and
//!   the settings that can vary across the world, in [`curve`]: each a
//!   number, or a curve over an input;
//! - their JSON, the part of a `bvw:terrain` section, which
//!   [`TerrainSettings::parse`] reads and [`TerrainSettings::to_bytes`]
//!   writes, as the kind's page in the world file format spec lays it out;
//! - the one checker, which says everything a reader refuses in them: see
//!   [`problem`]. Every reader of a world file, in a game or in an editor,
//!   refuses the same settings for the same reasons;
//! - [`hash()`], the crate's one integer hash, and the [`Seed`]s that derive
//!   from stable keys: a piece's effective seed is the hash of the terrain
//!   seed and its seed number, never of a position in a list;
//! - what each setting gives over the values of its inputs, which its
//!   caller hands it: its value with its gradient, through
//!   [`Setting::value`] and a [`Jet`] such as [`Jet2`], a [`Bound`] on its
//!   value over bounds on its inputs, through [`Setting::bound`], and
//!   [`BoxBound`]s on its value and its derivatives over a box of columns,
//!   through [`Setting::box_bound`]. Curves interpolate their points by
//!   Steffen's method, repeat, or make terraces;
//! - with `precompute`, the noise fields, in `noise`: each a value from −1
//!   to 1 for every column, with its gradient and second derivatives, worked
//!   out a column or a tile at a time, and bounds on it over any box of
//!   columns;
//! - what a precomputed column keeps, in [`column`](mod@column): its
//!   built-in values and the noise fields it keeps, in the fixed point of
//!   their steps, the fill column beyond the terrain rectangle, and the
//!   column tiles a chunk column reads;
//! - with `precompute`, the terrain surface, in `surface`: the stack of
//!   noise layers over the base height, blended into the terrain fill over
//!   the fill margin, and the slope, worked out a column or a column tile
//!   at a time into the kept values a precomputed column holds, as the
//!   editor's live columns work them out, and bounded over any box of
//!   columns. A tile's evaluation names each noise field and noise layer
//!   as it finishes across the tile, for its caller to time, since this
//!   crate reads no clock;
//! - the soil layers and material rules, in [`materials`]: which material
//!   each solid voxel below the surface is, from its column's kept inputs,
//!   a voxel alone or in runs down a column, and the coarse cell's topmost
//!   voxel, and a column's base top, which a chunk's hint rule compares
//!   with. With `precompute`, the base top over a box of columns, and the
//!   rules that can match nothing, for the editor's panel to flag;
//! - the cave carvers, in [`caves`]: which voxels below the surface are
//!   cave air, from each enabled carver's 3D noise of rooms, tunnels or
//!   fissures on a grid of 4 × 8 × 4 cells, a voxel alone or a chunk at a
//!   time, and how deep and at what heights each can carve, which a
//!   chunk's hint rule reads. With `precompute`, a room carver's noise
//!   spread, for an editor's panel;
//! - with `precompute`, what an editor's panel shows of the surface's
//!   inputs over the terrain rectangle, each a pure function of the
//!   settings: their spreads, sampled on a grid, in `spread`,
//!   pictures of a noise field or of the surface after a stack entry, and a
//!   noise field's warp fold, through `Surface`;
//! - with `precompute`, an erosion step's stream power, in `stream_power`:
//!   its grid of nodes over the terrain rectangle, Braun and Willett's
//!   implicit solver, and the change of height it leaves at each node,
//!   which every column reads by bicubic Catmull-Rom with its gradient and
//!   a box bounds through a pyramid of hulls; and the crate's own power
//!   function, with its exponential and logarithm, in `power`;
//! - with `precompute`, an erosion step's gully filter, in `gully`: an offset
//!   built octave by octave that cuts branching gullies down every slope in
//!   every column, from the surface stream power leaves, with its
//!   approximate gradient, and the crate's own sine and cosine of a turn it
//!   works in, in `cosine`;
//! - with `precompute`, the terrain precompute, in `precompute`: from the
//!   settings, their material table and the painted maps' cells, every
//!   precomputed column of the terrain rectangle at every LOD level and
//!   every chunk column's hint bounds, worked out on threads of its own
//!   into a `PrecomputedTerrain`, the parts of the world file sections that
//!   keep them, or from a previous result, working out again only what a
//!   change reaches; and [`MADE_BY`], the release that a precomputed
//!   terrain records it was made by.
//!
//! # Records
//!
//! Every JSON object of the settings is a record, as the format's are. Each
//! type of the crate that one reads into keeps every key it doesn't read,
//! unknown un-prefixed and namespaced alike, in its `other_fields`, and
//! writes them back. A namespaced field, such as `mygame:note`, is user
//! data, read there by its key. Numbers come back as the same value, read
//! with `serde_json`'s `float_roundtrip`, and the part is written through
//! `bvw_world_file`'s JSON part encoder, so the same settings always give
//! the same bytes.
//!
//! # The algorithm version
//!
//! Settings name the [`AlgorithmVersion`] that makes their voxels. In a
//! world file it's an attribute of the section's entry, not a field of the
//! JSON, so reading takes it beside the part. Settings built in code name
//! it themselves, and nothing defaults to it.
//!
//! # The arithmetic
//!
//! Everything here that reaches a voxel gives the same bits on every
//! platform, so the crate computes with only the operations whose results
//! IEEE 754 fixes exactly, and hashes fixed-width integers only. Its
//! `clippy.toml` bans the rest, with the reason for each.
//!
//! # Golden fixtures
//!
//! The tests prove that version 0's values are the same on every platform
//! with golden fixtures, files under the crate's `tests/fixtures/`. Each
//! entry holds a name, the `blake3` hash of some values' bits, each `-0.0`
//! as `+0.0`, and the values themselves, one a line, for a person to read
//! when a hash differs. The tests include the files when they're built, so
//! they run unchanged on every target, and check the hashes. A NaN fails,
//! naming its entry.
//!
//! When version 0's values change on purpose, run the native tests with
//! `BVW_TERRAIN_BLESS=1`:
//!
//! ```text
//! BVW_TERRAIN_BLESS=1 cargo test -p bvw_terrain_core --features precompute
//! ```
//!
//! They rewrite the fixture files instead of checking them, so the change
//! shows as a diff of the fixtures. A frozen version's fixtures will never
//! be rewritten.
//!
//! `test-targets.sh`, beside the crate's `Cargo.toml`, runs the tests in
//! debug and in release natively, on `wasm32-unknown-unknown` in Node and on
//! ARM64 under `qemu-aarch64-static`, and checks for the tools it needs
//! first. Run it after any change to the crate.
//!
//! # The Miri subset
//!
//! A test is in the Miri subset when its name starts with `miri_`. BVW's
//! weekly CI job runs the subset under Miri, whose extra rounding of every
//! operation IEEE 754 doesn't fix makes a stray maths call fail a fixture:
//!
//! ```text
//! cargo miri test -p bvw_terrain_core --features precompute miri_
//! ```
//!
//! A subset test is a per-column fixture at a few positions: the origin, a
//! negative position, a chunk border, a lattice corner and a position near
//! the `i32` limits. It makes those entries of the fixture and checks them
//! against its file, which a full test writes. It's never a whole chunk, a
//! tile or the precompute, each of which takes minutes under Miri. Each
//! per-column fixture added to the crate gets a subset test beside it.
//!
//! # Features
//!
//! `precompute`, off by default, is to add the terrain precompute, which
//! turns settings and painted maps into precomputed columns. So far it adds
//! the noise fields, in `noise`, the value maps' readings, in `value_map`,
//! the terrain surface, in `surface`, which only the precompute and an
//! editor's live columns evaluate, stream power, in `stream_power`, the
//! gully filter, in `gully`, the power function and the cosine, in `power`
//! and `cosine`, the rivers and lakes pass, in `rivers`, the spreads an
//! editor shows, in `spread`, and the terrain precompute itself, in
//! `precompute`. A game that only reads world files leaves it off.

mod bound;
pub mod caves;
mod check;
pub mod column;
#[cfg(feature = "precompute")]
pub mod cosine;
#[cfg(feature = "precompute")]
pub mod cue_map;
pub mod curve;
mod exact;
#[cfg(feature = "precompute")]
pub mod gully;
mod hash;
mod jet;
pub mod materials;
#[cfg(feature = "precompute")]
pub mod noise;
#[cfg(feature = "precompute")]
pub mod power;
#[cfg(feature = "precompute")]
pub mod precompute;
pub mod problem;
mod read;
#[cfg(feature = "precompute")]
pub mod rivers;
pub mod settings;
#[cfg(feature = "precompute")]
pub mod spread;
#[cfg(feature = "precompute")]
pub mod stream_power;
#[cfg(feature = "precompute")]
pub mod surface;
#[cfg(feature = "precompute")]
pub mod value_map;
mod write;

pub use bound::{Bound, BoxBound};
pub use check::painted_map_section_problems;
pub use curve::{
    BuiltInInput, CueReading, Curve, CurveForm, CurvePoint, Input, Reading, Setting,
    Terraces,
};
pub use hash::{FixedWidth, Seed, hash};
pub use jet::{Jet, Jet2};
pub use problem::{
    PaintedMapSection, PaintedMapSectionKind, PaintedMapSectionProblem, PathStep,
    SettingsFault, SettingsItem, SettingsProblem,
};
pub use settings::{AlgorithmVersion, TerrainSeed, TerrainSettings};

/// The version of `bvw_terrain` that this crate is released with, as a
/// precomputed terrain's `made_by` attribute gives it, such as `0.1.0`.
///
/// `bvw_terrain_core` and `bvw_terrain` are released together under one
/// version number, so this is this crate's own version. The terrain
/// precompute writes it, and a reader that tells another release's
/// precomputed terrain, such as an editor, compares `made_by` with it.
pub const MADE_BY: &str = env!("CARGO_PKG_VERSION");
