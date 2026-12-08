//! Chunk lifecycle benchmarks
//!
//! This module runs scripted scenarios against a headless App, with no window
//! and no GPU, that still exercises the full chunk lifecycle: spawn, generate,
//! mesh, publish, retire and despawn. Each scenario records its metrics under
//! its own name. `compare` sets the metrics of two builds side by side and
//! fails on a regression in the metrics that `gate` gates, or in the on gate,
//! `ON_GATE`. A scenario can also check thresholds of its own as it runs. It
//! prints each threshold it missed on stderr and counts it in its
//! `gate_failures`, which `compare` only reports.
//!
//! # Recording and comparing
//!
//! Record a run of every scenario, or only of those listed:
//!     cargo bench --bench chunk_lifecycle -- run <label> [<scenario>,…]
//! Compare recorded runs. The command exits non-zero if a gated metric
//! regressed. Each side may be a comma-separated list of labels, combined by
//! their median:
//!     cargo bench --bench chunk_lifecycle -- compare <before>[,<before>…] <after>[,<after>…]
//! A metric found on one side only prints as `new` (after only) or `gone`
//! (before only) and gates nothing, so a scenario that one build lacks still
//! shows. Ratio lines, listed in `RATIO_LINES`, print the ratio of two metrics
//! within the before build and within the after build, and the change between
//! them. They gate nothing either.
//!
//! Background load on a desktop drifts by more than the gates over minutes, so
//! a comparison alternates the two builds instead of reusing an old recording:
//!     cargo bench --bench chunk_lifecycle -- save-binary baseline   # on the baseline commit
//!     cargo bench --bench chunk_lifecycle -- ab baseline [<scenario>,…]   # on the candidate
//! `ab` runs the saved baseline binary and this build alternately, `AB_ROUNDS`
//! times each, then compares them. With a list, both builds run only the
//! listed scenarios, and a scenario the baseline doesn't know prints as `new`.
//! A run with a list is a quick check. The run without a list, over every
//! scenario, is the binding one.
//!
//! Scenarios behind a cargo feature run only in a build with it, so pick the
//! features of an A/B by what the change touches. A change touching sub-grids
//! or fragment detection runs its A/B with
//! `--features sub_grids,dislodged_fragments`, adding `light_propagation`
//! when it touches light.
//!
//! Results and saved binaries are written to `target/bench/chunk_lifecycle/`
//! in the checkout the binary was built in, which the binary finds through
//! `CARGO_MANIFEST_DIR`. A saved baseline binary keeps writing there when `ab`
//! runs it from another checkout or worktree. Before running `ab` from such a
//! checkout, make its `target/bench/chunk_lifecycle` a link to the folder of
//! the baseline.
//!
//! `[profile.bench]` in Cargo.toml builds both sides with one codegen unit.
//! The generic code of the voxel world is compiled inside this crate, and how
//! the default sixteen units group that code can move the generation
//! throughput of flat terrain by more than the gates. It does so even between
//! builds that differ only in code the bench never runs. One unit makes such
//! builds identical. A baseline from a commit older than that setting needs
//! it from the environment:
//!     CARGO_PROFILE_BENCH_CODEGEN_UNITS=1 cargo bench --bench chunk_lifecycle -- save-binary baseline
//!
//! To see what the slow frames of a scenario are doing, run it once under
//! Tracy. Start the Tracy profiler (or `tracy-capture -o <file>.tracy`) first,
//! then:
//!     cargo bench --bench chunk_lifecycle --features trace_tracy -- profile <scenario>
//! The Tracy version must match the protocol of the `tracy-client` crate that
//! Bevy uses. See the version table in the `tracy-client` README.
//!
//! # Edits and their light
//!
//! Three scenarios time the light of single voxel edits: `edits_lit` on the
//! sine terrain, `edits_lamps` beside the lamps of the lamp world, and the
//! paced edits of `vehicle_lit` on a sub-grid. Each counts the frames from an
//! edit to its last light change, which is the last frame in which a relight
//! landed that changed the level or the light colour of a voxel. Light can
//! settle later, on relights that change nothing, so the frames to settle are
//! reported beside them.
//!
//! These scenarios repeat their edits over several runs. The frames and the
//! main thread of each edit are the median over the runs, and the 1 ms gate
//! on main thread binds that median. The main thread of the worst run is
//! reported beside it, as `max_main_thread_us_worst_run`, and gates nothing.
//!
//! # The fresh-solve check
//!
//! `caves`, its recolour steps and `edits_lamps` end with the fresh-solve
//! check. The check solves every chunk and light entry again from the world
//! view, and compares the result voxel by voxel with the light that chunk or
//! light entry holds: levels exactly, and light colours within a step of their packing. Those
//! that differ are reported as `stale_chunks` and listed on stderr. Every row
//! that runs the check gates at no stale chunk.
//!
//! # Coloured rows
//!
//! A coloured row runs the world of a white row with lamps of several light
//! colours, each lamp taking its light colour by a hash of its position. It
//! runs interleaved with its white row in the same bench run:
//!
//! - `caves` runs `caves_3_colors` and `caves_8_colors`.
//! - `edits_lamps` runs `edits_lamps_3_colors` and `edits_lamps_8_colors`.
//! - `vehicle_lit` runs `vehicle_lit_3_colors`, in which each lamp of the
//!   hull takes one of three light colours.
//!
//! A coloured row holds its counts of work against white in the same run, so
//! that machine load and the cost of white itself don't read as the cost of
//! colour. What a player sees holds as absolute limits. The gates are these:
//!
//! - Counts of work hold as ratios to white, of the medians over the runs:
//!   solves per arrival in `caves`, and mean relights per edit in
//!   `edits_lamps`. The bench checks them and counts a miss in
//!   `gate_failures`. They also print as ratio lines.
//! - In `caves`, a shown chunk changes the light its faces show, a level or
//!   a light colour, no more often than the limit for white allows.
//! - The most main thread that light takes in a frame holds at 1 ms, as the
//!   median over the runs. In `caves`, the frames of white itself can take
//!   more than 1 ms while the world streams in, so a coloured row there also
//!   passes within its ratio to white in `COLORED_CAVE_RATIO_GATES`. The worst
//!   run is reported beside it as `main_thread_max_frame_ms_worst_run`.
//! - The last light change of a coloured edit lands within 2 frames, or
//!   within the frames of white for the same edit where those are more.
//!
//! The frames of white in `edits_lamps` only report. There, light that the
//! relight ripple carries to chunks farther off takes a frame for each face
//! it crosses: see `scenario_edits_lamps`.
//!
//! `vehicle_lit_3_colors` also holds every gate that `vehicle_lit` holds.
//!
//! `caves` also runs two recolour steps. They report relights, frames to
//! settle and the main thread of the worst frame, and gate only
//! `stale_chunks`:
//!
//! - `caves_recolor`: once the three-colour row has settled, one of its lamp
//!   materials takes another light colour.
//! - `caves_first_flip`: once the white row has settled, its lamp material
//!   takes a light colour, the first in the world that isn't white.
//!
//! `stream_in_lod_lamps` and `stream_in_lod_colored` stream the world of
//! `stream_in_lod` with a lamp on one in `LOD_LAMP_EVERY` surface voxels, in
//! white and in three light colours, until its light settles. They only
//! report. The cost of a coarse solve, `coarse_solve_us_per_chunk`, is read
//! by hand, and a ratio line compares the coloured row with the white row.
//!
//! # Glass scenes
//!
//! Five rows stream the worlds of `glass_scenes` at a spawning distance of
//! 25, in which leaves, glass or water let light through. Each runs beside
//! its opaque twin, the same world with every material opaque, interleaved
//! in the same bench run, as a coloured row runs beside white. The twin of
//! each row is named after it with `_opaque` added.
//!
//! - `forest_lit` streams the forest, with cutout leaves that dim light,
//!   until light settles, as `caves` streams.
//! - `lake_lit` streams the lake, with fill hints and coloured water, until
//!   light settles.
//! - `cathedral_edits` streams the cathedral, then makes single voxel edits
//!   beside its stained windows and under its glass roof.
//! - `cathedral_fly` streams the cathedral, then circles the camera around
//!   it, so that its blended faces sort again as the camera moves.
//! - `forest_unlit` streams the forest unlit, as `stream_in` streams.
//!
//! A row holds its counts of work and its stream time as ratios to its twin,
//! in its `TwinCaps`, so that machine load and the cost of the twin itself
//! don't read as the cost of translucency. The counts are the solves per
//! arrival, and the relights per edit of `cathedral_edits`. Each ratio is
//! reported as `<metric>_to_opaque`.
//!
//! The four lit rows and their twins end each run with the fresh-solve
//! check, and each counts in `gate_failures` every limit of a lit row it
//! misses:
//!
//! - no chunk or light entry is stale;
//! - `visible_per_shown` holds at the limit of `caves`;
//! - light takes at most 1 ms of main thread in a frame, as the median over
//!   the runs;
//! - the last light change of an edit lands within 2 frames.
//!
//! # The vehicle with glass
//!
//! `vehicle_glass` flies the hull of `vehicle_lit` with glass in it:
//! coloured glass fills the door of the gondola, and a band of clear windows
//! runs round the envelope. The windows face every way round the curve, so
//! their blended faces sort again while the hull tumbles. Its paced edits
//! set coloured glass on the surface. It runs interleaved with `vehicle_lit`
//! and `vehicle_lit_3_colors` in the same bench run, and `vehicle_lit` is
//! its opaque row.
//!
//! It holds its counts of work and the time to build and light the hull as
//! ratios to `vehicle_lit`, in `VEHICLE_GLASS_CAPS`, as a glass scene holds
//! to its twin. The counts are the solves of the build, the relights per
//! paced edit, and the relights of the edits every frame. It also holds
//! every limit of a lit row listed above:
//!
//! - The main thread limit binds the frames of each phase in which the hull
//!   only moves, and of each paced edit. The build lands the light of the
//!   whole hull in one frame, which takes more than 1 ms in `vehicle_lit`
//!   too, so a frame of the build passes within its ratio to `vehicle_lit`
//!   instead, as coloured `caves` passes within its ratio to white.
//! - The light of a new sub-grid chunk lands by relight, which the change
//!   counts of `lit_stream` don't see, so `visible_per_shown` bounds the
//!   changes from above by the relights of the build: see
//!   `build_lit_vehicle`.
//! - Each run ends with the fresh-solve check.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use bevy::app::{TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy};
use bevy::camera::{CameraProjection, RenderTargetInfo};
use bevy::ecs::system::SystemState;
use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

#[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
#[path = "common/light_scene.rs"]
mod light_scene;

#[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
use light_scene::{SceneTable, SCENE_TOP};

#[cfg(feature = "dislodged_fragments")]
#[path = "common/fragment_sites.rs"]
mod fragment_sites;

#[cfg(feature = "light_propagation")]
#[path = "common/fill_worlds.rs"]
mod fill_worlds;

#[cfg(feature = "light_propagation")]
use fill_worlds::FILL_SCENES;

#[cfg(feature = "sub_grids")]
#[path = "common/vehicle_hull.rs"]
mod vehicle_hull;

#[cfg(feature = "sub_grids")]
#[path = "common/lift_pieces.rs"]
mod lift_pieces;

#[path = "common/glass_scenes.rs"]
mod glass_scenes;

use glass_scenes::{GlassKind, GlassScene, Hint};

/// Pool sizes are pinned so the machine's core count can't skew comparisons, and
/// kept, with the main thread, below the M1 Max's 8 performance cores so
/// background work has room to run beside the benchmark rather than on top of it.
const ASYNC_COMPUTE_THREADS: usize = 3;
const COMPUTE_THREADS: usize = 2;
const IO_THREADS: usize = 1;
/// One-minute load average above which a run is flagged as likely noisy.
const NOISY_LOAD: f64 = 8.0;
const AB_ROUNDS: usize = 3;
const SPAWNING_DISTANCE: i32 = 10;
/// Chunks within this distance of the camera are the near ones, whose time to
/// become Ready says how soon the player sees ground.
const NEAR_DISTANCE: i32 = 4;
/// How many frames in a row without any lifecycle change end `stream_in`.
const SETTLE_FRAMES: u32 = 30;
const MAX_FRAMES: u32 = 5000;
/// How long a stream into a world that spawns only the chunks in view may
/// take: see `Tracker::in_view`.
const IN_VIEW_CAP: std::time::Duration = std::time::Duration::from_secs(120);

/// For scenarios whose run-to-run spread sits close to the gates.
const MANY_RUNS: usize = 9;
const RUNS: usize = 5;
/// `islands_lod` streams thousands of chunks out to a spawning distance of
/// 50 each run, then rests and flies.
const ISLANDS_RUNS: usize = 3;
/// `caves` samples its scene once per process and streams thousands of
/// chunks at sky reach 30 each run.
#[cfg(feature = "light_propagation")]
const CAVE_RUNS: usize = 3;
/// Runs of each world for comparing the models of sky fill.
#[cfg(feature = "light_propagation")]
const FILL_RUNS: usize = 3;
const IDLE_FRAMES: usize = 2000;
/// Frames a lit world is left at rest to check that its light starts no work.
#[cfg(feature = "light_propagation")]
const IDLE_LIGHT_FRAMES: usize = 200;
const FLY_FRAMES: usize = 1200;
/// Camera speed in voxels per second of wall-clock time, just under the speed
/// `stream_in` can keep up with.
const FLY_SPEED: f32 = 180.0;
const CAMERA_START: Vec3 = Vec3::new(16.0, 30.0, 16.0);
const STORM_FRAMES: u32 = 300;
/// Far enough that no chunk around the start stays wanted after the jump.
const TELEPORT: Vec3 = Vec3::new(1000.0, 0.0, 0.0);
/// Frames slower than these count as stutters.
const STUTTER_MS: [u32; 2] = [4, 8];

/// Set by `profile`: apps also send their traces to Tracy.
static PROFILING: AtomicBool = AtomicBool::new(false);

const SINE: u8 = 0;
const FLAT: u8 = 1;

#[derive(Resource, Clone, Default)]
struct BenchWorld<const TERRAIN: u8, const IN_VIEW: bool>;

type SineWorld = BenchWorld<SINE, false>;
type FlatWorld = BenchWorld<FLAT, false>;
type InViewWorld = BenchWorld<SINE, true>;

impl<const TERRAIN: u8, const IN_VIEW: bool> VoxelWorldConfig
    for BenchWorld<TERRAIN, IN_VIEW>
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        if IN_VIEW {
            ChunkSpawnStrategy::CloseAndInView
        } else {
            ChunkSpawnStrategy::Close
        }
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        if IN_VIEW {
            ChunkDespawnStrategy::FarAwayOrOutOfView
        } else {
            ChunkDespawnStrategy::FarAway
        }
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| {
            Box::new(|pos: IVec3, _| {
                let height = match TERRAIN {
                    FLAT => 0,
                    _ => {
                        (8.0 * (pos.x as f32 / 23.0).sin()
                            + 8.0 * (pos.z as f32 / 17.0).cos())
                            as i32
                    }
                };
                if pos.y < height {
                    WorldVoxel::Solid(if pos.y < height - 3 { 1 } else { 0 })
                } else {
                    WorldVoxel::Air
                }
            })
        })
    }
}

/// The sine terrain with a lamp on one in 64 surface voxels, lit with the
/// default light settings when `LIT`.
///
/// With `COLORS` at 1 the lamps are white. With more, each lamp takes one of
/// that many light colours, as `lamp_material` picks. `stream_in_lamps` and
/// `stream_in_lamps_unlit` stream it to report what solving light in chunk
/// tasks costs, against the same world unlit, and gate nothing. `edits_lamps`
/// edits beside its lamps.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone, Default)]
struct LampWorld<const LIT: bool, const COLORS: usize = 1>;

/// The material of white lamps, and of the lamps of the first light colour.
#[cfg(feature = "light_propagation")]
const LAMP: u8 = 2;

/// The light colours of the lamps in coloured rows. A row of three light
/// colours takes the first three, and a row of eight takes them all.
#[cfg(feature = "light_propagation")]
const LAMP_COLORS: [[f32; 3]; 8] = [
    [1.0, 0.5, 0.15],
    [1.0, 0.15, 0.1],
    [0.2, 1.0, 0.25],
    [0.25, 0.35, 1.0],
    [0.1, 0.85, 0.8],
    [0.7, 0.2, 1.0],
    [1.0, 0.9, 0.3],
    [1.0, 0.45, 0.75],
];

/// Returns the material of a lamp at `position` in a world of `colors` light
/// colours.
///
/// In a white world the material is `LAMP`. With more light colours it is
/// `LAMP` plus an index below `colors`, picked by a hash of the position, so
/// a lamp takes the same light colour in every run.
#[cfg(feature = "light_propagation")]
fn lamp_material(position: IVec3, colors: usize) -> u8 {
    if colors <= 1 {
        return LAMP;
    }
    let hash = (position.x as u32).wrapping_mul(73_856_093)
        ^ (position.y as u32).wrapping_mul(19_349_663)
        ^ (position.z as u32).wrapping_mul(83_492_791);
    LAMP + ((hash >> 7) as usize % colors) as u8
}

/// Returns the emissive materials of a world of `colors` light colours, each
/// glowing at level 15.
///
/// A white world has the one material `LAMP`, glowing white. A coloured world
/// has one material for each of the first `colors` light colours of
/// `LAMP_COLORS`, numbered up from `LAMP`.
#[cfg(feature = "light_propagation")]
fn lamp_emission(colors: usize) -> Vec<(u8, Emission)> {
    if colors <= 1 {
        return vec![(LAMP, Emission::level(15.0))];
    }
    LAMP_COLORS[..colors]
        .iter()
        .enumerate()
        .map(|(index, [red, green, blue])| {
            let color = LinearRgba::rgb(*red, *green, *blue);
            (LAMP + index as u8, Emission::level(15.0).with_color(color))
        })
        .collect()
}

#[cfg(feature = "light_propagation")]
impl<const LIT: bool, const COLORS: usize> VoxelWorldConfig for LampWorld<LIT, COLORS> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| {
            Box::new(|pos: IVec3, _| {
                let height = (8.0 * (pos.x as f32 / 23.0).sin()
                    + 8.0 * (pos.z as f32 / 17.0).cos())
                    as i32;
                let hash = (pos.x.wrapping_mul(73_856_093)
                    ^ pos.z.wrapping_mul(19_349_663)) as u32;
                if pos.y == height - 1 && hash.is_multiple_of(64) {
                    WorldVoxel::Solid(lamp_material(pos, COLORS))
                } else if pos.y < height {
                    WorldVoxel::Solid(if pos.y < height - 3 { 1 } else { 0 })
                } else {
                    WorldVoxel::Air
                }
            })
        })
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        LIT.then(LightPropagation::default)
    }

    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        lamp_emission(COLORS)
    }
}

/// The world of `stream_in`, or of `stream_in_flat` when `TERRAIN` is `FLAT`,
/// lit with the default light settings.
///
/// `stream_in_lit` and `stream_in_flat_lit` stream it to report what light
/// costs on those worlds. The on gate, `ON_GATE`, holds their time until
/// relights settle against the unlit stream of the before build. `edits_lit`
/// and `vehicle_lit` edit it.
///
/// With `LAMPS`, the materials of `lamp_emission(COLORS)` glow at level 15,
/// which is `LAMP` alone when `COLORS` is 1. The terrain holds none of them,
/// so only the voxels a scenario sets with them are lamps.
///
/// With `GLASS`, the glass materials of the vehicle hull are translucent, as
/// `vehicle_hull::glass_materials` declares them, so that `vehicle_glass` can
/// fly the hull with glass in it. The terrain holds none of them either.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone, Default)]
struct LitBenchWorld<
    const TERRAIN: u8,
    const LAMPS: bool = false,
    const COLORS: usize = 1,
    const GLASS: bool = false,
>;

#[cfg(feature = "light_propagation")]
impl<const TERRAIN: u8, const LAMPS: bool, const COLORS: usize, const GLASS: bool>
    VoxelWorldConfig for LitBenchWorld<TERRAIN, LAMPS, COLORS, GLASS>
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        BenchWorld::<TERRAIN, false>.voxel_lookup_delegate()
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }

    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        if LAMPS {
            lamp_emission(COLORS)
        } else {
            Vec::new()
        }
    }

    fn translucent_materials(&self) -> Vec<(Self::MaterialIndex, Translucency)> {
        #[cfg(feature = "sub_grids")]
        if GLASS {
            return vehicle_hull::glass_materials();
        }
        Vec::new()
    }
}

/// The sine terrain with floating islands over it, lit with the default
/// light settings: slabs of stone 8 voxels thick and 64 wide, from y = 64 to
/// 72, every 128 voxels along x and z. The ground under them gets its light
/// from sky fill, which neither bench world shows.
///
/// With `HINTS` at [`ABOVE_HIGHEST_SOLID`] or [`EVERY_ALL_AIR_POSITION`] its
/// fill hints say where chunk positions are air, and the streaming policy
/// spawns none of those outside the protected radius.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone, Default)]
struct IslandWorld<const HINTS: u8 = NO_HINTS>;

#[cfg(feature = "light_propagation")]
const NO_HINTS: u8 = 0;
/// Air hints at every chunk position above the highest solid of its
/// footprint.
#[cfg(feature = "light_propagation")]
const ABOVE_HIGHEST_SOLID: u8 = 1;
/// Air hints at every chunk position whose voxels are all air, under the
/// islands too.
#[cfg(feature = "light_propagation")]
const EVERY_ALL_AIR_POSITION: u8 = 2;

#[cfg(feature = "light_propagation")]
impl<const HINTS: u8> VoxelWorldConfig for IslandWorld<HINTS> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        let terrain = SineWorld::default().voxel_lookup_delegate();
        Box::new(move |position, lod, previous| {
            let mut terrain = terrain(position, lod, previous);
            Box::new(move |pos: IVec3, previous| {
                let island = (64..72).contains(&pos.y)
                    && pos.x.rem_euclid(128) < 64
                    && pos.z.rem_euclid(128) < 64;
                if island {
                    WorldVoxel::Solid(1)
                } else {
                    terrain(pos, previous)
                }
            })
        })
    }

    fn chunk_fill_hint(&self, key: ChunkKey) -> FillHint<Self::MaterialIndex> {
        // The terrain lies within 16 voxels of y = 0, and the islands fill
        // the chunk positions at y = 2 of their footprints.
        let position = key.position;
        let under_island = key.lod_level == 0
            && position.x.rem_euclid(4) < 2
            && position.z.rem_euclid(4) < 2;
        let air = match HINTS {
            ABOVE_HIGHEST_SOLID if under_island => position.y >= 3,
            ABOVE_HIGHEST_SOLID => position.y >= 1,
            EVERY_ALL_AIR_POSITION => {
                position.y >= 1 && !(under_island && position.y == 2)
            }
            _ => false,
        };
        if air && key.lod_level == 0 {
            FillHint::Uniform(WorldVoxel::Air)
        } else {
            FillHint::Unknown
        }
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }
}

/// One of the worlds for comparing the models of sky fill, the one in
/// `FILL_SCENES` at index `SCENE`, lit with the default light settings but
/// with sky fill under paths when `MODEL` is [`PATHS`] and under sky openness
/// when it's [`OPENNESS`], each at its defaults. With `CEILING`, sky light
/// enters below a sky ceiling at y = 192, over every solid of the islands,
/// in place of the sky clearance.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone, Default)]
struct FillWorld<const SCENE: usize, const MODEL: u8, const CEILING: bool = false>;

#[cfg(feature = "light_propagation")]
const PATHS: u8 = 0;
#[cfg(feature = "light_propagation")]
const OPENNESS: u8 = 1;

#[cfg(feature = "light_propagation")]
impl<const SCENE: usize, const MODEL: u8, const CEILING: bool> VoxelWorldConfig
    for FillWorld<SCENE, MODEL, CEILING>
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| {
            Box::new(|pos: IVec3, _| {
                if FILL_SCENES[SCENE].solid(pos) {
                    WorldVoxel::Solid(1)
                } else {
                    WorldVoxel::Air
                }
            })
        })
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        let fill = match MODEL {
            PATHS => SkyFill::Paths(PathFill::default()),
            _ => SkyFill::Openness(OpenFill::default()),
        };
        Some(LightPropagation {
            sky: if CEILING {
                Sky::Ceiling { y: 192 }
            } else {
                Sky::default()
            },
            sky_fill: Some(fill),
            ..default()
        })
    }
}

/// The world of `stream_in`, lit, with light settings that `settings_lit`
/// changes while it runs.
///
/// It declares `SETTINGS_GLASS` translucent with the light filter `glass`, so
/// that `settings_lit` can change a light filter. The terrain holds no voxel
/// of that material. A change of light filter relights every chunk that
/// holds a solid voxel all the same, so the step costs what it would in a
/// world with glass in every chunk.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone)]
struct SettingsWorld {
    light: LightPropagation,
    glass: LightFilter,
}

/// The translucent material of `SettingsWorld`, which its terrain never holds.
#[cfg(feature = "light_propagation")]
const SETTINGS_GLASS: u8 = 2;

#[cfg(feature = "light_propagation")]
impl Default for SettingsWorld {
    fn default() -> Self {
        Self {
            light: LightPropagation::default(),
            glass: LightFilter::dim(1.0),
        }
    }
}

#[cfg(feature = "light_propagation")]
impl VoxelWorldConfig for SettingsWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        BenchWorld::<SINE, false>.voxel_lookup_delegate()
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(self.light.clone())
    }

    fn translucent_materials(&self) -> Vec<(Self::MaterialIndex, Translucency)> {
        vec![(
            SETTINGS_GLASS,
            Translucency::cutout().with_light_filter(self.glass),
        )]
    }
}

/// The sine terrain streamed out to `LOD_SPAWNING_DISTANCE` chunks in four
/// levels of detail, lit with the default light settings. With `HINTED`, fill
/// hints declare the rock below the terrain and the air above it. Its
/// scenarios report what the light of coarse chunks costs. `stream_in_lod`
/// gates on its times as the other streams do, and its lamp rows only report.
///
/// With `LAMPS` above 0, one in `LOD_LAMP_EVERY` surface voxels is a lamp.
/// The lamps are white when `LAMPS` is 1. With more, each lamp takes one of
/// that many light colours, as `lamp_material` picks. A surface voxel is a
/// solid voxel with air above it, found from the voxels themselves, so the
/// lamps follow whatever the terrain holds.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone, Default)]
struct LodWorld<const HINTED: bool, const LAMPS: usize = 0>;

/// One in this many surface voxels of `LodWorld` holds a lamp, picked by a
/// hash of the position.
#[cfg(feature = "light_propagation")]
const LOD_LAMP_EVERY: u32 = 32;

#[cfg(feature = "light_propagation")]
const LOD_SPAWNING_DISTANCE: u32 = 48;

#[cfg(feature = "light_propagation")]
impl<const HINTED: bool, const LAMPS: usize> VoxelWorldConfig
    for LodWorld<HINTED, LAMPS>
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        LOD_SPAWNING_DISTANCE
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        let terrain = SineWorld::default().voxel_lookup_delegate();
        if LAMPS == 0 {
            return terrain;
        }
        Box::new(move |position, lod, previous| {
            let mut terrain = terrain(position, lod, previous);
            Box::new(move |pos: IVec3, previous| {
                let voxel = terrain(pos, previous);
                let hash = (pos.x as u32).wrapping_mul(73_856_093)
                    ^ (pos.y as u32).wrapping_mul(19_349_663)
                    ^ (pos.z as u32).wrapping_mul(83_492_791);
                let lamp = matches!(voxel, WorldVoxel::Solid(_))
                    && hash.is_multiple_of(LOD_LAMP_EVERY)
                    && terrain(pos + IVec3::Y, None) == WorldVoxel::Air;
                if lamp {
                    WorldVoxel::Solid(lamp_material(pos, LAMPS))
                } else {
                    voxel
                }
            })
        })
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / 32.0).floor();
        match chunk_position.as_vec3().distance(camera_chunk) {
            distance if distance < 4.0 => 0,
            distance if distance < 10.0 => 1,
            distance if distance < 24.0 => 2,
            _ => 3,
        }
    }

    fn chunk_fill_hint(&self, key: ChunkKey) -> FillHint<Self::MaterialIndex> {
        // The terrain lies within 16 voxels of y = 0.
        if !HINTED {
            FillHint::Unknown
        } else if key.position.y + key.extent() <= -1 {
            FillHint::Uniform(WorldVoxel::Solid(1))
        } else if key.position.y >= 1 {
            FillHint::Uniform(WorldVoxel::Air)
        } else {
            FillHint::Unknown
        }
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }

    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        if LAMPS == 0 {
            Vec::new()
        } else {
            lamp_emission(LAMPS)
        }
    }
}

/// The spawning distance of `IslandsLodWorld`, at the far end of the distances
/// games stream at.
const ISLANDS_LOD_SPAWNING_DISTANCE: u32 = 50;

/// The distances in chunks within which a chunk of `IslandsLodWorld` is at
/// level 0 and at level 1. Beyond the last, it is at level 2.
const ISLANDS_LOD_LEVELS: [f32; 2] = [12.0, 25.0];

/// How far past the edge of its level a chunk of `IslandsLodWorld` keeps the
/// level, in chunks, so that a camera moving to and fro by a little doesn't
/// change it.
const ISLANDS_LOD_HYSTERESIS: f32 = 0.75;

/// The sine terrain with the floating slabs of `IslandWorld` over it, in the
/// levels of detail of `ISLANDS_LOD_LEVELS` out to
/// `ISLANDS_LOD_SPAWNING_DISTANCE`, with `Close` spawning and a protected
/// radius of 3. It is unlit, so that its frames time the chunk lifecycle
/// alone.
///
/// Its fill hints declare every chunk, at any level, whose extent is all air
/// or all rock: the air above the slabs, the air between the slabs and the
/// terrain, and the rock below the terrain. The flood fill of `Close`
/// spawning crosses those chunks without spawning them, so the scenarios of
/// this world time what the flood costs where a fill hint stands for most of
/// the chunks within the spawning distance.
#[derive(Resource, Clone, Default)]
struct IslandsLodWorld;

/// Where the camera of `IslandsLodWorld` starts: between the terrain and the
/// slabs, looking along +x and a little down. It has the x of `CAMERA_START`,
/// so that `Flight` flies it on from there.
const ISLANDS_LOD_CAMERA: CameraStart = CameraStart {
    at: Vec3::new(CAMERA_START.x, 40.0, 16.0),
    target: Vec3::new(400.0, 24.0, 96.0),
};

/// Whether the chunks from `min` to `min + extent`, along x or z, reach a
/// column of the slabs of `IslandsLodWorld`. The slabs cover the first two
/// chunks of every four.
fn reaches_island_columns(min: i32, extent: i32) -> bool {
    extent >= 4 || (min..min + extent).any(|chunk| chunk.rem_euclid(4) < 2)
}

impl VoxelWorldConfig for IslandsLodWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        ISLANDS_LOD_SPAWNING_DISTANCE
    }

    fn min_despawn_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        let terrain = SineWorld::default().voxel_lookup_delegate();
        Box::new(move |position, lod, previous| {
            let mut terrain = terrain(position, lod, previous);
            Box::new(move |pos: IVec3, previous| {
                let island = (64..72).contains(&pos.y)
                    && pos.x.rem_euclid(128) < 64
                    && pos.z.rem_euclid(128) < 64;
                if island {
                    WorldVoxel::Solid(1)
                } else {
                    terrain(pos, previous)
                }
            })
        })
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        // The distance in chunks from the camera to the nearest point of the
        // chunk. Each level edge moves out by `ISLANDS_LOD_HYSTERESIS` for a
        // chunk at that level or finer, and in for a coarser one.
        let min = chunk_position.as_vec3() * 32.0;
        let nearest = camera_position.clamp(min, min + 32.0);
        let distance = nearest.distance(camera_position) / 32.0;
        let mut level = 0;
        for (index, within) in ISLANDS_LOD_LEVELS.into_iter().enumerate() {
            let edge = within
                + match previous_lod {
                    Some(previous) if previous as usize <= index => {
                        ISLANDS_LOD_HYSTERESIS
                    }
                    Some(_) => -ISLANDS_LOD_HYSTERESIS,
                    None => 0.0,
                };
            if distance >= edge {
                level = index as LodLevel + 1;
            }
        }
        level
    }

    fn chunk_fill_hint(&self, key: ChunkKey) -> FillHint<Self::MaterialIndex> {
        // In chunks along y, the terrain lies in -1 and 0, and the slabs in 2.
        let (min, extent) = (key.position, key.extent());
        let (bottom, top) = (min.y, min.y + extent);
        if top <= -1 {
            return FillHint::Uniform(WorldVoxel::Solid(1));
        }
        let terrain = bottom < 1 && top > -1;
        let slabs = bottom <= 2
            && top > 2
            && reaches_island_columns(min.x, extent)
            && reaches_island_columns(min.z, extent);
        if terrain || slabs {
            FillHint::Unknown
        } else {
            FillHint::Uniform(WorldVoxel::Air)
        }
    }
}

/// The light reference scene around the foot of its deep shaft, lit with the
/// default light settings: caves, shafts and a deep cavern under hills, with
/// emissive voxels on one in 32 exposed floors and on the floors of its torch
/// columns. Its voxels are read from [`cave_table`].
///
/// With `COLORS` at 1 its emissive voxels are white lamps. With more, each
/// takes one of that many light colours, as `lamp_material` picks. A scenario
/// changes their light colours through `emissive`, as a game would through
/// its config resource.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone)]
struct CaveWorld<const COLORS: usize = 1> {
    emissive: Vec<(u8, Emission)>,
}

#[cfg(feature = "light_propagation")]
impl<const COLORS: usize> Default for CaveWorld<COLORS> {
    fn default() -> Self {
        Self {
            emissive: lamp_emission(COLORS),
        }
    }
}

/// Where `caves` starts its camera: at the foot of the reference scene's
/// deep shaft, in the deep cavern, looking at the shaft.
#[cfg(feature = "light_propagation")]
const CAVE_CAMERA: CameraStart = CameraStart {
    at: Vec3::new(34.0, -196.0, 34.0),
    target: Vec3::new(0.5, -210.0, 0.5),
};

/// The reference scene sampled around `CAVE_CAMERA`: every chunk within
/// `SPAWNING_DISTANCE` of the camera's chunk and the voxels padding them,
/// from below the lowest up to the height above which the scene is air, so
/// the columns walks and sky probes read are in it too. Sampled once per
/// process, before the first `caves` run.
#[cfg(feature = "light_propagation")]
fn cave_table() -> Arc<SceneTable> {
    static TABLE: std::sync::OnceLock<Arc<SceneTable>> = std::sync::OnceLock::new();
    TABLE
        .get_or_init(|| {
            let started = Instant::now();
            let camera = (CAVE_CAMERA.at / 32.0).floor().as_ivec3();
            let reach = IVec3::splat(SPAWNING_DISTANCE + 1);
            let min = (camera - reach) * 32;
            let max = ((camera + reach + IVec3::ONE) * 32).with_y(SCENE_TOP);
            let table = SceneTable::new(min, max, 8);
            eprintln!(
                "sampled the reference scene from {min} to {max} in {:.1?}",
                started.elapsed()
            );
            Arc::new(table)
        })
        .clone()
}

#[cfg(feature = "light_propagation")]
impl<const COLORS: usize> VoxelWorldConfig for CaveWorld<COLORS> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        let table = cave_table();
        Box::new(move |_, _, _| {
            let table = table.clone();
            Box::new(move |pos: IVec3, _| {
                if table.open(pos) {
                    WorldVoxel::Air
                } else if table.emissive(pos) {
                    WorldVoxel::Solid(lamp_material(pos, COLORS))
                } else {
                    WorldVoxel::Solid(1)
                }
            })
        })
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }

    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        self.emissive.clone()
    }
}

/// The light reference scene around `FRAGMENT_CAMERA`, unlit, with every
/// solid voxel of one material. With `detect`, it detects dislodged
/// fragments with the default settings and only reports them, or with
/// `auto_lift` lifts each of them too. Its voxels are read from
/// [`fragment_table`].
#[cfg(feature = "dislodged_fragments")]
#[derive(Resource, Clone, Default)]
struct FragmentWorld {
    detect: bool,
    #[cfg(feature = "sub_grids")]
    auto_lift: bool,
}

/// Where `fragments` starts its camera: beside the reference scene's slab,
/// which sticks out of its mesa, looking up at the slab's edge.
#[cfg(feature = "dislodged_fragments")]
const FRAGMENT_CAMERA: CameraStart = CameraStart {
    at: Vec3::new(0.5, 50.0, 420.0),
    target: Vec3::new(0.5, 78.0, 370.0),
};

/// The reference scene sampled around `FRAGMENT_CAMERA`, as [`cave_table`]
/// samples it around `CAVE_CAMERA`. Sampled once per process, before the
/// first `fragments` run.
#[cfg(feature = "dislodged_fragments")]
fn fragment_table() -> Arc<SceneTable> {
    static TABLE: std::sync::OnceLock<Arc<SceneTable>> = std::sync::OnceLock::new();
    TABLE
        .get_or_init(|| {
            let started = Instant::now();
            let camera = (FRAGMENT_CAMERA.at / 32.0).floor().as_ivec3();
            let reach = IVec3::splat(SPAWNING_DISTANCE + 1);
            let min = (camera - reach) * 32;
            let max = ((camera + reach + IVec3::ONE) * 32).with_y(SCENE_TOP);
            let table = SceneTable::new(min, max, 8);
            eprintln!(
                "sampled the reference scene from {min} to {max} in {:.1?}",
                started.elapsed()
            );
            Arc::new(table)
        })
        .clone()
}

/// Where `fragments` digs and cuts, found in [`fragment_table`] once per
/// process.
#[cfg(feature = "dislodged_fragments")]
fn fragment_sites() -> &'static fragment_sites::Sites {
    static SITES: std::sync::OnceLock<fragment_sites::Sites> = std::sync::OnceLock::new();
    SITES.get_or_init(|| {
        let started = Instant::now();
        let sites = fragment_sites::find(&fragment_table(), FRAGMENT_CAMERA.at);
        let pieces: Vec<u32> = sites.cuts.iter().map(|cut| cut.piece).collect();
        eprintln!(
            "found {} digs, cuts around pieces of {pieces:?} voxels and a limit cut \
             at {} in {:.1?}",
            sites.digs.len(),
            sites.limit_cut.min,
            started.elapsed()
        );
        sites
    })
}

#[cfg(feature = "dislodged_fragments")]
impl VoxelWorldConfig for FragmentWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        SPAWNING_DISTANCE as u32
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        let table = fragment_table();
        Box::new(move |_, _, _| {
            let table = table.clone();
            Box::new(move |pos: IVec3, _| {
                if table.open(pos) {
                    WorldVoxel::Air
                } else {
                    WorldVoxel::Solid(1)
                }
            })
        })
    }

    fn detect_dislodged_fragments(&self) -> Option<FragmentDetection<u8>> {
        self.detect.then(|| FragmentDetection {
            #[cfg(feature = "sub_grids")]
            auto_lift: self.auto_lift,
            ..default()
        })
    }
}

/// The world of the `noise_terrain_lod` example: a noise terrain streamed
/// out to 500 chunks in six levels of detail, with fill hints for the rock
/// below it and the air above it, lit with the default light settings when
/// `LIT`. Its camera starts where the example's does and stays there.
#[cfg(feature = "light_propagation")]
#[derive(Resource, Clone)]
struct TerrainLodWorld<const LIT: bool> {
    noise: Arc<noise::HybridMulti<noise::Perlin>>,
}

#[cfg(feature = "light_propagation")]
impl<const LIT: bool> Default for TerrainLodWorld<LIT> {
    fn default() -> Self {
        let mut noise = noise::HybridMulti::<noise::Perlin>::new(1234);
        noise.octaves = 5;
        noise.frequency = 1.1;
        noise.lacunarity = 2.8;
        noise.persistence = 0.4;
        Self {
            noise: Arc::new(noise),
        }
    }
}

/// The camera of the `noise_terrain_lod` example.
#[cfg(feature = "light_propagation")]
const TERRAIN_LOD_CAMERA: CameraStart = CameraStart {
    at: Vec3::new(-200.0, 260.0, -200.0),
    target: Vec3::new(0.0, 170.0, 0.0),
};

/// What fills the chunk at `key` of `TerrainLodWorld` when no terrain
/// crosses it, as in the `noise_terrain_lod` example.
#[cfg(feature = "light_propagation")]
fn terrain_lod_fill(key: ChunkKey) -> FillHint<u8> {
    if key.position.y + key.extent() <= -1 {
        FillHint::Uniform(WorldVoxel::Solid(3))
    } else if key.position.y > 5 {
        FillHint::Uniform(WorldVoxel::Air)
    } else {
        FillHint::Unknown
    }
}

#[cfg(feature = "light_propagation")]
impl<const LIT: bool> VoxelWorldConfig for TerrainLodWorld<LIT> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        500
    }

    fn min_despawn_distance(&self) -> u32 {
        1
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        use noise::NoiseFn;

        let chunk_noise = Arc::clone(&self.noise);
        Box::new(move |chunk_pos, lod_level, _| {
            if let FillHint::Uniform(voxel) =
                terrain_lod_fill(ChunkKey::new(chunk_pos, lod_level))
            {
                return Box::new(move |_, _| voxel);
            }
            let chunk_min = chunk_pos * 32;
            let chunk_max = chunk_min + IVec3::splat(32 << lod_level);
            let skirt_enabled = lod_level == 1;
            let noise = Arc::clone(&chunk_noise);
            let mut cache = HashMap::<(i32, i32), f64>::new();
            Box::new(move |pos: IVec3, _| {
                if skirt_enabled
                    && (pos.cmplt(chunk_min).any() || pos.cmpge(chunk_max).any())
                {
                    return WorldVoxel::Unset;
                }
                if pos.y < 0 {
                    return WorldVoxel::Solid(3);
                }
                let sample = *cache.entry((pos.x, pos.z)).or_insert_with(|| {
                    noise.get([pos.x as f64 / 1000.0, pos.z as f64 / 1000.0]) * 50.0
                });
                if (pos.y as f64) < sample {
                    WorldVoxel::Solid(0)
                } else {
                    WorldVoxel::Air
                }
            })
        })
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / 32.0).floor();
        match chunk_position.as_vec3().distance(camera_chunk) {
            distance if distance < 30.0 => 0,
            distance if distance < 70.0 => 1,
            distance if distance < 150.0 => 2,
            distance if distance < 200.0 => 3,
            distance if distance < 300.0 => 4,
            _ => 5,
        }
    }

    fn chunk_fill_hint(&self, key: ChunkKey) -> FillHint<Self::MaterialIndex> {
        terrain_lod_fill(key)
    }

    fn attach_chunks_to_root(&self) -> bool {
        false
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        LIT.then(LightPropagation::default)
    }
}

/// The spawning distance of the worlds of `glass_scenes`, at which games
/// typically stream.
const GLASS_SPAWNING_DISTANCE: u32 = 25;

const FOREST: u8 = 0;
const LAKE: u8 = 1;
const CATHEDRAL: u8 = 2;

/// The scene of `glass_scenes` numbered `SCENE`, one of [`FOREST`], [`LAKE`]
/// and [`CATHEDRAL`], lit with the default light settings when `LIT`.
///
/// With `TRANSLUCENT`, the materials of `GlassScene::glass` are translucent,
/// each with its light filter. Without it, every material is opaque, so the
/// world is the opaque twin of the translucent one.
///
/// The world spawns the chunks in view within `GLASS_SPAWNING_DISTANCE`, as a
/// game would. Streaming every chunk within that distance would take most of
/// the run to generate air and stone far from any camera.
#[derive(Resource, Clone, Default)]
struct GlassWorld<const SCENE: u8, const LIT: bool, const TRANSLUCENT: bool>;

impl<const SCENE: u8, const LIT: bool, const TRANSLUCENT: bool>
    GlassWorld<SCENE, LIT, TRANSLUCENT>
{
    const SCENE: GlassScene = match SCENE {
        FOREST => GlassScene::Forest,
        LAKE => GlassScene::Lake,
        CATHEDRAL => GlassScene::Cathedral,
        _ => panic!("no glass scene has this number"),
    };

    /// Returns where the camera of the scene starts.
    fn camera() -> CameraStart {
        let (at, target) = Self::SCENE.camera();
        CameraStart { at, target }
    }
}

impl<const SCENE: u8, const LIT: bool, const TRANSLUCENT: bool> VoxelWorldConfig
    for GlassWorld<SCENE, LIT, TRANSLUCENT>
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        GLASS_SPAWNING_DISTANCE
    }

    fn translucent_materials(&self) -> Vec<(Self::MaterialIndex, Translucency)> {
        if !TRANSLUCENT {
            return Vec::new();
        }
        Self::SCENE
            .glass()
            .iter()
            .map(|glass| {
                let translucency = match glass.kind {
                    GlassKind::Cutout => Translucency::cutout(),
                    GlassKind::Blended => Translucency::blended(),
                };
                let filter = LightFilter::dim(glass.dim);
                let filter = match glass.color {
                    Some([red, green, blue]) => {
                        filter.with_color(Color::srgb(red, green, blue))
                    }
                    None => filter,
                };
                (glass.material, translucency.with_light_filter(filter))
            })
            .collect()
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|chunk, _, _| {
            let mut sample = Self::SCENE.sampler(chunk);
            Box::new(move |pos: IVec3, _| {
                sample(pos).map_or(WorldVoxel::Air, WorldVoxel::Solid)
            })
        })
    }

    fn chunk_fill_hint(&self, key: ChunkKey) -> FillHint<Self::MaterialIndex> {
        if key.lod_level != 0 {
            return FillHint::Unknown;
        }
        match Self::SCENE.hint(key.position) {
            Hint::Unknown => FillHint::Unknown,
            Hint::Air => FillHint::Uniform(WorldVoxel::Air),
            Hint::Solid(material) => FillHint::Uniform(WorldVoxel::Solid(material)),
        }
    }

    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        LIT.then(LightPropagation::default)
    }

    #[cfg(feature = "light_propagation")]
    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        glass_scenes::LAMPS
            .iter()
            .map(|&(material, level, [red, green, blue])| {
                (
                    material,
                    Emission::level(level).with_color(Color::srgb(red, green, blue)),
                )
            })
            .collect()
    }
}

// --- Lifecycle observation -------------------------------------------------

/// The message that marks a chunk's voxel data as published.
type PublishMessage<C> = ChunkPublished<C>;

#[derive(Resource, Default)]
struct Tracker {
    frame: u32,
    publishes: u64,
    /// Chunks whose data has been published, and that have not been retired since.
    ready: HashMap<IVec3, Entity>,
    /// Frame of the latest lifecycle change of any kind.
    last_change: u32,
    /// Whether the world spawns only the chunks in view.
    ///
    /// The spawning rays of such a world find the next chunks only once the
    /// chunks in front of them have published. Generating those takes longer
    /// than `SETTLE_FRAMES` frames that have nothing else to do, so a stream
    /// is quiet only once every spawned chunk has published. Frames that
    /// wait for chunks are fast, so `stream_in` caps the stream at
    /// `IN_VIEW_CAP` of wall-clock time rather than at `MAX_FRAMES`.
    in_view: bool,
}

fn track<C: VoxelWorldConfig>(
    mut tracker: ResMut<Tracker>,
    mut published: MessageReader<PublishMessage<C>>,
    mut despawned: MessageReader<ChunkWillDespawn<C>>,
    mut remeshed: MessageReader<ChunkWillRemesh<C>>,
) {
    tracker.frame += 1;
    let frame = tracker.frame;
    let mut changed = remeshed.read().count() > 0;
    for msg in published.read() {
        tracker.publishes += 1;
        tracker.ready.insert(msg.chunk_key.position, msg.entity);
        changed = true;
    }
    for msg in despawned.read() {
        tracker.ready.remove(&msg.chunk_key.position);
        changed = true;
    }
    if changed {
        tracker.last_change = frame;
    }
}

/// When the camera started flying along +X. Paced by wall-clock time, not per
/// frame, so a faster frame loop doesn't also mean a faster camera.
#[derive(Resource, Default)]
struct Flight(Option<Instant>);

fn move_camera<C: VoxelWorldConfig>(
    flight: Res<Flight>,
    mut cameras: Query<(&mut Transform, &mut GlobalTransform), With<VoxelWorldCamera<C>>>,
) {
    let Some(start) = flight.0 else {
        return;
    };
    for (mut transform, mut global) in &mut cameras {
        transform.translation.x =
            CAMERA_START.x + FLY_SPEED * start.elapsed().as_secs_f32();
        *global = GlobalTransform::from(*transform);
    }
}

fn teleport_camera<C: VoxelWorldConfig>(app: &mut App, offset: Vec3) {
    let world = app.world_mut();
    let mut cameras =
        world.query_filtered::<(&mut Transform, &mut GlobalTransform), With<VoxelWorldCamera<C>>>();
    for (mut transform, mut global) in cameras.iter_mut(world) {
        transform.translation += offset;
        *global = GlobalTransform::from(*transform);
    }
}

/// Voxel edits issued every frame while active.
#[derive(Resource, Default)]
struct EditStorm {
    active: bool,
    tick: u32,
}

fn storm_positions() -> impl Iterator<Item = IVec3> {
    // 8x8 voxels straddling the chunk corner at the origin: touches 4 chunks
    // directly and their padding neighbours.
    (-4..4).flat_map(|x| (-4..4).map(move |z| IVec3::new(x, 0, z)))
}

/// A distinct material per tick, never used by the terrain, so neither terrain nor
/// a stale publish of an earlier tick can pass for the final edit.
fn storm_value(tick: u32) -> WorldVoxel<u8> {
    WorldVoxel::Solid(10 + (tick % 200) as u8)
}

fn edit_storm<C: VoxelWorldConfig<MaterialIndex = u8>>(
    mut storm: ResMut<EditStorm>,
    mut voxel_world: VoxelWorld<C>,
) {
    if !storm.active {
        return;
    }
    storm.tick += 1;
    let value = storm_value(storm.tick);
    for pos in storm_positions() {
        voxel_world.set_voxel(pos, value);
    }
}

// --- App -------------------------------------------------------------------

/// Asks the scheduler to keep the calling thread on a performance core. Without
/// this, macOS moves busy default-priority threads to the efficiency cores.
fn prefer_performance_cores() {
    #[cfg(target_os = "macos")]
    // SAFETY: only changes the calling thread's QoS class.
    unsafe {
        libc::pthread_set_qos_class_self_np(
            libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
            0,
        );
    }
}

fn pool(threads: usize) -> TaskPoolThreadAssignmentPolicy {
    TaskPoolThreadAssignmentPolicy {
        min_threads: threads,
        max_threads: threads,
        percent: 1.0,
        on_thread_spawn: Some(Arc::new(prefer_performance_cores)),
        on_thread_destroy: None,
    }
}

fn build_app<C: VoxelWorldConfig<MaterialIndex = u8>>(config: C) -> App {
    let mut app = App::new();
    // Bevy gives each system its span as the system is added, so the
    // profiler's subscriber must be in place before any plugin adds one.
    if PROFILING.load(Ordering::Relaxed) {
        add_profiling(&mut app);
    }
    let threads = IO_THREADS + ASYNC_COMPUTE_THREADS + COMPUTE_THREADS;
    let task_pool_options = TaskPoolOptions {
        min_total_threads: threads,
        max_total_threads: threads,
        io: pool(IO_THREADS),
        async_compute: pool(ASYNC_COMPUTE_THREADS),
        compute: pool(COMPUTE_THREADS),
    };
    app.add_plugins(MinimalPlugins.set(TaskPoolPlugin { task_pool_options }))
        .add_plugins((
            bevy::asset::AssetPlugin::default(),
            bevy::image::ImagePlugin::default(),
            bevy::mesh::MeshPlugin,
            TransformPlugin,
            bevy::camera::CameraPlugin,
        ))
        // Normally registered by RenderPlugin; the voxel material loads a shader.
        .init_asset::<bevy::shader::Shader>()
        .add_plugins(VoxelWorldPlugin::with_config(config))
        .init_resource::<Tracker>()
        .init_resource::<Flight>()
        .init_resource::<EditStorm>()
        .add_systems(Startup, spawn_camera::<C>)
        .add_systems(First, move_camera::<C>)
        .add_systems(Update, edit_storm::<C>)
        .add_systems(Last, track::<C>);
    app.finish();
    app.cleanup();
    app
}

#[cfg(feature = "trace_tracy")]
fn add_profiling(app: &mut App) {
    // Rendering normally marks frame boundaries for Tracy; there is no renderer here.
    fn frame_mark() {
        bevy::log::info!(message = "finished frame", tracy.frame_mark = true);
    }
    app.add_plugins(bevy::log::LogPlugin::default())
        .add_systems(Last, frame_mark);
}

#[cfg(not(feature = "trace_tracy"))]
fn add_profiling(_: &mut App) {}

/// The time spent in the spans of a few systems of the crate, which a build
/// with the `trace` feature times.
///
/// A frame time includes the time the schedule waits to wake the threads of
/// the task pool. On macOS that wait grows when a build leaves the pool idle,
/// so a build that does less work in a frame can show slower frames. The time
/// within a span is the work of that system alone. Under `trace_tracy` the
/// profiler takes the spans instead, and none of them are timed.
#[cfg(all(feature = "trace", not(feature = "trace_tracy")))]
mod span_times {
    use bevy::log::{
        tracing::{span, subscriber::set_global_default, Subscriber},
        tracing_subscriber::{
            layer::{Context, SubscriberExt},
            registry::LookupSpan,
            Layer, Registry,
        },
    };
    use std::{
        sync::atomic::{AtomicU64, Ordering},
        time::Instant,
    };

    /// The spans timed, with the nanoseconds spent in each since it was last
    /// taken.
    static TIMED: [(&str, AtomicU64); 2] = [
        ("stream_chunks", AtomicU64::new(0)),
        ("streaming_policy_plan", AtomicU64::new(0)),
    ];

    /// When a timed span was last entered.
    struct Entered(Instant);

    struct SpanTimer;

    impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for SpanTimer {
        fn on_enter(&self, id: &span::Id, ctx: Context<'_, S>) {
            if let Some(span) = ctx.span(id) {
                if timed(span.name()).is_some() {
                    span.extensions_mut().replace(Entered(Instant::now()));
                }
            }
        }

        fn on_exit(&self, id: &span::Id, ctx: Context<'_, S>) {
            let Some(span) = ctx.span(id) else {
                return;
            };
            let Some(total) = timed(span.name()) else {
                return;
            };
            let entered = span.extensions_mut().remove::<Entered>();
            if let Some(Entered(at)) = entered {
                total.fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
    }

    fn timed(name: &str) -> Option<&'static AtomicU64> {
        TIMED
            .iter()
            .find(|(timed, _)| *timed == name)
            .map(|(_, total)| total)
    }

    /// Starts timing the spans, for the rest of the process.
    pub fn install() {
        set_global_default(Registry::default().with(SpanTimer))
            .expect("no other subscriber");
    }

    /// Returns the milliseconds spent in the span `name` since the last call,
    /// and starts counting again.
    pub fn take_ms(name: &str) -> f64 {
        let total = timed(name).expect("a timed span");
        total.swap(0, Ordering::Relaxed) as f64 / 1e6
    }
}

/// Collects, frame by frame, the time spent in each span `span_times` times,
/// and adds its metrics: `<span>_p50_ms`, `<span>_p95_ms` and `<span>_mean_ms`
/// of each frame. Without the span timer it adds nothing.
#[derive(Default)]
struct SpanFrames(Vec<(&'static str, Vec<f64>)>);

impl SpanFrames {
    /// Forgets what the spans spent so far, so that the next frame counts
    /// from here.
    fn start() -> Self {
        let mut frames = Self::default();
        frames.frame();
        frames.0.clear();
        frames
    }

    /// Records what each span spent since the last frame.
    fn frame(&mut self) {
        #[cfg(all(feature = "trace", not(feature = "trace_tracy")))]
        for name in ["stream_chunks", "streaming_policy_plan"] {
            let ms = span_times::take_ms(name);
            match self.0.iter_mut().find(|(span, _)| *span == name) {
                Some((_, times)) => times.push(ms),
                None => self.0.push((name, vec![ms])),
            }
        }
    }

    fn add_metrics(&self, prefix: &str, metrics: &mut Metrics) {
        for (span, times) in &self.0 {
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            metrics.insert(format!("{prefix}.{span}_mean_ms"), mean);
            metrics.insert(format!("{prefix}.{span}_p50_ms"), percentile(times, 0.5));
            metrics.insert(format!("{prefix}.{span}_p95_ms"), percentile(times, 0.95));
        }
    }

    /// Adds `<span>_total_ms`, the time each span spent over every frame.
    fn add_totals(&self, prefix: &str, metrics: &mut Metrics) {
        for (span, times) in &self.0 {
            metrics.insert(format!("{prefix}.{span}_total_ms"), times.iter().sum());
        }
    }
}

/// Where a scenario's camera starts and what it looks at, in place of
/// `CAMERA_START` looking along the diagonal of the sine terrain.
#[derive(Resource, Clone, Copy)]
struct CameraStart {
    at: Vec3,
    target: Vec3,
}

fn spawn_camera<C: VoxelWorldConfig>(
    mut commands: Commands,
    start: Option<Res<CameraStart>>,
) {
    // Positive coordinates throughout, so chunk rounding conventions agree.
    let start = start.map_or(
        CameraStart {
            at: CAMERA_START,
            target: Vec3::new(116.0, 0.0, 116.0),
        },
        |start| *start,
    );
    let transform =
        Transform::from_translation(start.at).looking_at(start.target, Vec3::Y);
    let projection = PerspectiveProjection {
        aspect_ratio: 1280.0 / 720.0,
        ..default()
    };
    // Without a render target nothing computes these, and viewport rays degenerate.
    let mut camera = Camera::default();
    camera.computed.target_info = Some(RenderTargetInfo {
        physical_size: UVec2::new(1280, 720),
        scale_factor: 1.0,
    });
    camera.computed.clip_from_view = projection.get_clip_from_view();
    commands.spawn((
        camera,
        Camera3d::default(),
        Projection::Perspective(projection),
        transform,
        GlobalTransform::from(transform),
        VoxelWorldCamera::<C>::default(),
    ));
}

fn chunk_count<C: VoxelWorldConfig>(app: &mut App) -> usize {
    let world = app.world_mut();
    world.query::<&Chunk<C>>().iter(world).count()
}

/// Writes the keys of the chunks that exist to `path`, one a line, sorted, so
/// that two builds whose `chunk_digest` differs can be diffed.
fn write_chunk_keys<C: VoxelWorldConfig>(app: &mut App, path: &Path) {
    let world = app.world_mut();
    let mut keys: Vec<_> = world
        .query::<&Chunk<C>>()
        .iter(world)
        .map(|chunk| {
            let key = chunk.key();
            let p = key.position;
            (key.lod_level, p.x, p.y, p.z)
        })
        .collect();
    keys.sort();
    let lines: Vec<_> = keys
        .iter()
        .map(|(lod, x, y, z)| format!("{lod} {x} {y} {z}"))
        .collect();
    std::fs::write(path, lines.join("\n")).unwrap();
}

/// A digest of the keys of the chunks that exist, the same for the same set
/// of keys in any order. Two builds that end a phase with the same digest
/// hold the same chunks, not only as many.
///
/// It keeps 32 bits, so that the metric holds it exactly.
fn chunk_digest<C: VoxelWorldConfig>(app: &mut App) -> f64 {
    let world = app.world_mut();
    let digest = world
        .query::<&Chunk<C>>()
        .iter(world)
        .map(|chunk| {
            let key = chunk.key();
            let p = key.position.as_uvec3();
            let mut h = ((p.x as u64) << 40) ^ ((p.y as u64) << 20) ^ (p.z as u64);
            h ^= (key.lod_level as u64) << 60;
            // The finalizer of splitmix64, so that nearby keys spread.
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^ (h >> 31)
        })
        .fold(0, |digest, h| digest ^ h);
    (digest >> 32) as f64
}

/// Fraction of chunks within spawning distance of the camera that are Ready.
fn coverage<C: VoxelWorldConfig>(app: &mut App, offsets: &[IVec3]) -> f64 {
    let world = app.world_mut();
    let camera = world
        .query_filtered::<&GlobalTransform, With<VoxelWorldCamera<C>>>()
        .single(world)
        .unwrap()
        .translation();
    let camera_chunk = (camera / 32.0).floor().as_ivec3();
    let tracker = world.resource::<Tracker>();
    let ready = offsets
        .iter()
        .filter(|offset| {
            tracker
                .ready
                .get(&(camera_chunk + **offset))
                .is_some_and(|entity| world.get_entity(*entity).is_ok())
        })
        .count();
    ready as f64 / offsets.len() as f64
}

fn wanted_offsets() -> Vec<IVec3> {
    offsets_within(SPAWNING_DISTANCE)
}

fn near_offsets() -> Vec<IVec3> {
    offsets_within(NEAR_DISTANCE)
}

fn offsets_within(r: i32) -> Vec<IVec3> {
    let mut offsets = Vec::new();
    for x in -r..=r {
        for y in -r..=r {
            for z in -r..=r {
                let offset = IVec3::new(x, y, z);
                if offset.length_squared() <= r * r {
                    offsets.push(offset);
                }
            }
        }
    }
    offsets
}

// --- Scenarios -------------------------------------------------------------

type Metrics = BTreeMap<String, f64>;

/// A scenario that takes the prefix of its metrics' names.
#[cfg(feature = "light_propagation")]
type Scenario = fn(&str) -> Metrics;

struct StreamIn {
    time_ms: f64,
    /// Time until every chunk within `NEAR_DISTANCE` of the camera was Ready, or
    /// `time_ms` if that never happened.
    near_time_ms: f64,
    frames: u32,
    /// Duration of each frame up to the last lifecycle change.
    frame_times: Vec<f64>,
}

/// Runs frames until the lifecycle has been quiet for `SETTLE_FRAMES`, for
/// at most `MAX_FRAMES`, or for at most `IN_VIEW_CAP` of wall-clock time in a
/// world that spawns only the chunks in view.
fn stream_in<C: VoxelWorldConfig>(app: &mut App) -> StreamIn {
    let start = Instant::now();
    let near = near_offsets();
    let in_view = app.world().resource::<Tracker>().in_view;
    let mut near_time_ms = None;
    let mut frame_times = Vec::new();
    let mut last_count = chunk_count::<C>(app);
    let mut last_change = (0, 0.0);
    let max_frames = if in_view { u32::MAX } else { MAX_FRAMES };
    for frame in 1..=max_frames {
        let frame_start = Instant::now();
        app.update();
        frame_times.push(frame_start.elapsed().as_secs_f64() * 1000.0);
        if near_time_ms.is_none() && coverage::<C>(app, &near) >= 1.0 {
            near_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        let count = chunk_count::<C>(app);
        let tracker = app.world().resource::<Tracker>();
        let waiting = tracker.in_view && count != tracker.ready.len();
        if count != last_count || tracker.last_change == tracker.frame || waiting {
            last_change = (frame, start.elapsed().as_secs_f64() * 1000.0);
        }
        last_count = count;
        if count > 0 && frame - last_change.0 >= SETTLE_FRAMES {
            break;
        }
        if in_view && start.elapsed() >= IN_VIEW_CAP {
            break;
        }
    }
    frame_times.truncate(last_change.0 as usize);
    StreamIn {
        frames: last_change.0,
        time_ms: last_change.1,
        near_time_ms: near_time_ms.unwrap_or(last_change.1),
        frame_times,
    }
}

fn timed_frames(
    app: &mut App,
    frames: usize,
    mut after: impl FnMut(&mut App),
) -> Vec<f64> {
    let mut times = Vec::with_capacity(frames);
    for _ in 0..frames {
        let start = Instant::now();
        app.update();
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        after(app);
    }
    times
}

fn percentile(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn frame_metrics(prefix: &str, times: &[f64], metrics: &mut Metrics) {
    for (name, p) in [("p50_ms", 0.5), ("p95_ms", 0.95), ("p99_ms", 0.99)] {
        metrics.insert(format!("{prefix}.{name}"), percentile(times, p));
    }
    // p99 is the 12th-slowest of 1200 frames, so a short burst of long frames
    // barely moves it. The worst-1% mean, the maximum and the stutter counts
    // below reflect every slow frame.
    let mut slowest = times.to_vec();
    slowest.sort_by(|a, b| b.total_cmp(a));
    let worst = &slowest[..times.len().div_ceil(100)];
    metrics.insert(
        format!("{prefix}.worst_1pct_ms"),
        worst.iter().sum::<f64>() / worst.len() as f64,
    );
    metrics.insert(format!("{prefix}.max_ms"), slowest[0]);
    for limit in STUTTER_MS {
        let count = times.iter().filter(|t| **t > limit as f64).count();
        metrics.insert(format!("{prefix}.over_{limit}ms"), count as f64);
    }
}

fn scenario_stream_in<C: VoxelWorldConfig<MaterialIndex = u8> + Default>(
    prefix: &str,
) -> Metrics {
    stream_in_metrics::<C>(&mut build_app(C::default()), prefix)
}

/// Streams `app` in as `stream_in` does, and returns what an unlit stream
/// reports, under `prefix`.
fn stream_in_metrics<C: VoxelWorldConfig>(app: &mut App, prefix: &str) -> Metrics {
    let result = stream_in::<C>(app);
    let ready = app.world().resource::<Tracker>().ready.len();
    let publishes = app.world().resource::<Tracker>().publishes;
    let mut metrics = Metrics::new();
    metrics.insert(format!("{prefix}.time_ms"), result.time_ms);
    metrics.insert(format!("{prefix}.near_time_ms"), result.near_time_ms);
    metrics.insert(format!("{prefix}.frames"), result.frames as f64);
    metrics.insert(format!("{prefix}.ready_chunks"), ready as f64);
    metrics.insert(format!("{prefix}.publishes"), publishes as f64);
    metrics.insert(
        format!("{prefix}.chunks_per_s"),
        ready as f64 / (result.time_ms / 1000.0),
    );
    metrics.insert(
        format!("{prefix}.coverage"),
        coverage::<C>(app, &wanted_offsets()),
    );
    frame_metrics(prefix, &result.frame_times, &mut metrics);
    metrics
}

#[cfg(feature = "light_propagation")]
fn light_is_settled<C: VoxelWorldConfig>(app: &mut App) -> bool {
    let mut state = SystemState::<VoxelWorld<C>>::new(app.world_mut());
    state.get(app.world()).unwrap().light_is_settled()
}

/// Runs frames after a stream until the world's light is settled, for at
/// most a minute. Returns how long that took, in milliseconds.
#[cfg(feature = "light_propagation")]
fn settle_light<C: VoxelWorldConfig>(app: &mut App) -> f64 {
    let start = Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(60) {
        if light_is_settled::<C>(app) {
            break;
        }
        app.update();
    }
    assert!(light_is_settled::<C>(app), "light didn't settle");
    start.elapsed().as_secs_f64() * 1000.0
}

/// How a stream into a lit world went, up to its light settling.
#[cfg(feature = "light_propagation")]
struct LitStreamIn {
    /// As `stream_in`'s.
    stream: StreamIn,
    /// Time until the chunk lifecycle was quiet and light settled, whichever
    /// came later.
    settled_ms: f64,
    /// Time until the lifecycle was quiet and no relight was queued, running
    /// or waiting to land, whichever came later: `settled_ms` without the
    /// sky probes and fill probes that run on after the stream.
    relit_ms: f64,
    /// Whether the wall-clock cap ended the run before light settled.
    capped: bool,
}

/// Runs frames until the lifecycle has been quiet and light settled for
/// `SETTLE_FRAMES`, or for at most `cap` of wall-clock time. Relights and
/// sky and fill probes count, and so do the remeshes they cause.
///
/// Calls `at_quiet` once, on the first frame the lifecycle has been quiet for
/// `SETTLE_FRAMES`, where `stream_in` would have stopped.
#[cfg(feature = "light_propagation")]
fn stream_in_settled<C: VoxelWorldConfig>(
    app: &mut App,
    cap: std::time::Duration,
    mut at_quiet: impl FnMut(&mut App),
) -> LitStreamIn {
    let start = Instant::now();
    let near = near_offsets();
    let mut settled_state = SystemState::<VoxelWorld<C>>::new(app.world_mut());
    let mut near_time_ms = None;
    let mut frame_times = Vec::new();
    let mut last_count = chunk_count::<C>(app);
    let mut last_change = (0, 0.0);
    // The frame light last settled on, and the time at its end.
    let mut settled_at: Option<(u32, f64)> = None;
    let mut relit_at: Option<f64> = None;
    let mut frame = 0;
    let mut was_quiet = false;
    let capped = loop {
        frame += 1;
        let frame_start = Instant::now();
        app.update();
        frame_times.push(frame_start.elapsed().as_secs_f64() * 1000.0);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        if near_time_ms.is_none() && coverage::<C>(app, &near) >= 1.0 {
            near_time_ms = Some(elapsed_ms);
        }
        let count = chunk_count::<C>(app);
        let tracker = app.world().resource::<Tracker>();
        let waiting = tracker.in_view && count != tracker.ready.len();
        if count != last_count || tracker.last_change == tracker.frame || waiting {
            last_change = (frame, elapsed_ms);
        }
        last_count = count;
        let settled = settled_state.get(app.world()).unwrap().light_is_settled();
        let relit = bevy_voxel_world::light_bench::relights_are_settled::<C>(app.world());
        relit_at = match (relit, relit_at) {
            (false, _) => None,
            (true, None) => Some(elapsed_ms),
            (true, at) => at,
        };
        settled_at = match (settled, settled_at) {
            (false, _) => None,
            (true, None) => Some((frame, elapsed_ms)),
            (true, at) => at,
        };
        let quiet = count > 0 && frame - last_change.0 >= SETTLE_FRAMES;
        if quiet && !was_quiet {
            was_quiet = true;
            at_quiet(app);
        }
        if quiet && settled_at.is_some_and(|(at, _)| frame - at >= SETTLE_FRAMES) {
            break false;
        }
        if start.elapsed() >= cap {
            break true;
        }
    };
    let settled_ms = settled_at.map_or(f64::NAN, |(_, ms)| ms.max(last_change.1));
    let last_frame = last_change.0.max(settled_at.map_or(frame, |(at, _)| at));
    frame_times.truncate(last_frame as usize);
    LitStreamIn {
        stream: StreamIn {
            frames: last_frame,
            time_ms: last_change.1,
            near_time_ms: near_time_ms.unwrap_or(last_change.1),
            frame_times,
        },
        settled_ms,
        relit_ms: relit_at.map_or(f64::NAN, |ms| ms.max(last_change.1)),
        capped,
    }
}

/// `stream_in` on a lit world, with what working out its direct sky and
/// solving its light cost in chunk tasks, what sky fill cost, and how long
/// sky probes and fill probes take to bring its light to rest after the
/// stream. Light at rest starts no work.
#[cfg(feature = "light_propagation")]
fn scenario_stream_in_lit<C: VoxelWorldConfig<MaterialIndex = u8> + Default>(
    prefix: &str,
) -> Metrics {
    use bevy_voxel_world::light_bench::light_stats;

    let mut app = build_app(C::default());
    let mut streamed = None;
    let lit =
        stream_in_settled::<C>(&mut app, std::time::Duration::from_secs(120), |app| {
            streamed = light_stats::<C>(app.world());
        });
    let result = &lit.stream;
    let streamed = streamed.expect("a lit world");
    settle_light::<C>(&mut app);
    let rest_ms = (lit.settled_ms - result.time_ms).max(0.0);
    let stats = light_stats::<C>(app.world()).expect("a lit world");
    for _ in 0..IDLE_LIGHT_FRAMES {
        app.update();
    }
    let idle = light_stats::<C>(app.world()).expect("a lit world");
    let mut metrics = Metrics::new();
    metrics.insert(format!("{prefix}.rest_ms"), rest_ms);
    metrics.insert(format!("{prefix}.probes_in_stream"), streamed.probes as f64);
    metrics.insert(format!("{prefix}.probes"), stats.probes as f64);
    metrics.insert(
        format!("{prefix}.probe_lookups"),
        stats.probe_lookups as f64,
    );
    metrics.insert(
        format!("{prefix}.probes_discarded"),
        stats.probes_discarded as f64,
    );
    metrics.insert(
        format!("{prefix}.record_kib"),
        stats.record_bytes as f64 / 1024.0,
    );
    metrics.insert(
        format!("{prefix}.field_kib"),
        stats.field_bytes as f64 / 1024.0,
    );
    metrics.insert(
        format!("{prefix}.idle_probes"),
        (idle.probes - stats.probes) as f64,
    );
    metrics.insert(
        format!("{prefix}.idle_relights"),
        (idle.relights - stats.relights) as f64,
    );
    metrics.insert(format!("{prefix}.time_ms"), result.time_ms);
    metrics.insert(format!("{prefix}.settled_ms"), lit.settled_ms);
    metrics.insert(format!("{prefix}.relit_ms"), lit.relit_ms);
    metrics.insert(format!("{prefix}.near_time_ms"), result.near_time_ms);
    metrics.insert(format!("{prefix}.frames"), result.frames as f64);
    let solves = stats.solves.max(1) as f64;
    metrics.insert(format!("{prefix}.solves"), stats.solves as f64);
    metrics.insert(
        format!("{prefix}.pool_solve_us_per_chunk"),
        stats.solve_ms * 1000.0 / solves,
    );
    metrics.insert(
        format!("{prefix}.column_us_per_chunk"),
        stats.column_ms * 1000.0 / solves,
    );
    metrics.insert(format!("{prefix}.walks"), stats.walks as f64);
    metrics.insert(format!("{prefix}.walk_lookups"), stats.walk_lookups as f64);
    metrics.insert(format!("{prefix}.relights"), stats.relights as f64);
    // Hinted air's cost: relight CPU for light entries against all of it,
    // and what the light entries and hinted air keep at rest.
    metrics.insert(format!("{prefix}.relight_ms"), stats.relight_ms);
    metrics.insert(
        format!("{prefix}.entry_relights"),
        stats.entry_relights as f64,
    );
    metrics.insert(format!("{prefix}.entry_relight_ms"), stats.entry_relight_ms);
    metrics.insert(format!("{prefix}.entries"), stats.entries as f64);
    metrics.insert(
        format!("{prefix}.entry_kib"),
        stats.entry_bytes as f64 / 1024.0,
    );
    metrics.insert(
        format!("{prefix}.air_positions"),
        stats.air_positions as f64,
    );
    metrics.insert(
        format!("{prefix}.publishes"),
        app.world().resource::<Tracker>().publishes as f64,
    );
    metrics.insert(
        format!("{prefix}.main_thread_total_ms"),
        stats.main_thread_ms,
    );
    // Sky fill's gates on the bench's worlds: no seeded solves, no relights
    // from fill, and field updates of at most 2 µs per chunk during the
    // stream. Checked by hand; nothing compares them.
    let chunks = app.world().resource::<Tracker>().publishes.max(1) as f64;
    metrics.insert(format!("{prefix}.fill_seeded"), stats.fill_seeded as f64);
    metrics.insert(
        format!("{prefix}.fill_seed_us_per_seeded"),
        stats.fill_seed_ms * 1000.0 / stats.fill_seeded.max(1) as f64,
    );
    metrics.insert(
        format!("{prefix}.fill_relights"),
        stats.fill_relights as f64,
    );
    metrics.insert(
        format!("{prefix}.fill_relights_skipped"),
        stats.fill_relights_skipped as f64,
    );
    metrics.insert(
        format!("{prefix}.fill_update_us_per_chunk_in_stream"),
        streamed.fill_update_ms * 1000.0 / chunks,
    );
    metrics.insert(
        format!("{prefix}.fill_update_us_per_chunk"),
        stats.fill_update_ms * 1000.0 / chunks,
    );
    metrics.insert(
        format!("{prefix}.fill_main_thread_us_per_chunk_in_stream"),
        streamed.fill_main_thread_ms * 1000.0 / chunks,
    );
    metrics.insert(format!("{prefix}.fill_probes"), stats.fill_probes as f64);
    metrics.insert(
        format!("{prefix}.idle_fill_probes"),
        (idle.fill_probes - stats.fill_probes) as f64,
    );
    metrics
}

/// `stream_in` on a world with levels of detail, with what coarse chunks'
/// light cost: their solves in chunk tasks, their walks' lookups, the slots
/// they took and the copies of their slots they keep.
///
/// The cost gate for a coarse chunk's solve, walk included, is 250 µs a
/// chunk in `coarse_solve_us_per_chunk`, set from the first runs in real
/// chunk tasks at about 150 µs. It's checked by hand; nothing compares it.
#[cfg(feature = "light_propagation")]
fn scenario_stream_in_lod<C: VoxelWorldConfig<MaterialIndex = u8> + Default>(
    prefix: &str,
) -> Metrics {
    let mut app = build_app(C::default());
    let result = stream_in::<C>(&mut app);
    lod_metrics::<C>(prefix, &mut app, &result)
}

/// How long `stream_in_lod_lamps` and `stream_in_lod_colored` let their world
/// stream before they report its light as unsettled.
#[cfg(feature = "light_propagation")]
const LOD_LAMPS_CAP: std::time::Duration = std::time::Duration::from_secs(120);

/// Runs `scenario_stream_in_lod` on a world with lamps, streaming until its
/// light settles, as `caves` streams, so that the solve of every coarse chunk
/// counts.
///
/// A world whose chunks hold lamps solves them more slowly, so its lifecycle
/// goes quiet before its light settles. `stream_in` stops once the lifecycle
/// is quiet, with many coarse chunks still unsolved.
///
/// It reports what `scenario_stream_in_lod` reports, and two more metrics:
/// `settled_ms`, the time until light settled, and `capped`, whether
/// `LOD_LAMPS_CAP` ended the stream first. It only reports.
#[cfg(feature = "light_propagation")]
fn scenario_stream_in_lod_lamps<C: VoxelWorldConfig<MaterialIndex = u8> + Default>(
    prefix: &str,
) -> Metrics {
    let mut app = build_app(C::default());
    let streamed = stream_in_settled::<C>(&mut app, LOD_LAMPS_CAP, |_| {});
    if streamed.capped {
        eprintln!("{prefix}: light didn't settle");
    }
    let mut metrics = lod_metrics::<C>(prefix, &mut app, &streamed.stream);
    metrics.insert(format!("{prefix}.settled_ms"), streamed.settled_ms);
    metrics.insert(format!("{prefix}.capped"), streamed.capped as u8 as f64);
    metrics
}

/// Returns what `scenario_stream_in_lod` reports of world `C` in `app` under
/// `prefix`, once the stream `result` is done.
#[cfg(feature = "light_propagation")]
fn lod_metrics<C: VoxelWorldConfig>(
    prefix: &str,
    app: &mut App,
    result: &StreamIn,
) -> Metrics {
    use bevy_voxel_world::light_bench::light_stats;

    let stats = light_stats::<C>(app.world()).expect("a lit world");
    let coarse = stats.coarse_solves.max(1) as f64;
    let mut metrics = Metrics::new();
    metrics.insert(format!("{prefix}.time_ms"), result.time_ms);
    metrics.insert(format!("{prefix}.chunks"), chunk_count::<C>(app) as f64);
    metrics.insert(format!("{prefix}.solves"), stats.solves as f64);
    metrics.insert(
        format!("{prefix}.coarse_solves"),
        stats.coarse_solves as f64,
    );
    metrics.insert(
        format!("{prefix}.coarse_solve_us_per_chunk"),
        stats.coarse_solve_ms * 1000.0 / coarse,
    );
    metrics.insert(
        format!("{prefix}.coarse_lookups_per_chunk"),
        stats.coarse_lookups as f64 / coarse,
    );
    metrics.insert(
        format!("{prefix}.slot_allocations"),
        stats.slot_allocations as f64,
    );
    metrics.insert(format!("{prefix}.evictions"), stats.evictions as f64);
    metrics.insert(
        format!("{prefix}.coarse_copy_mib"),
        stats.coarse_copy_bytes as f64 / (1024.0 * 1024.0),
    );
    frame_metrics(prefix, &result.frame_times, &mut metrics);
    metrics
}

/// The wall-clock cap on one run of `caves`.
#[cfg(feature = "light_propagation")]
const CAVE_CAP: std::time::Duration = std::time::Duration::from_secs(120);

/// The bytes of GPU a slot takes: 34³ voxels of one byte.
#[cfg(feature = "light_propagation")]
const SLOT_BYTES: f64 = 39_304.0;

/// The thresholds of `caves`, each the most a metric may reach: see
/// `scenario_caves`.
///
/// The two counts sit a margin above a run on an idle machine, so a change
/// that makes light change more often after chunks show it fails. The two
/// costs are infinite, so they only report. No chunk or light entry may be
/// stale once light has settled.
#[cfg(feature = "light_propagation")]
const CAVE_GATES: [(&str, f64); 5] = [
    ("solves_per_arrival", CAVE_SOLVES_PER_ARRIVAL),
    ("visible_per_shown", CAVE_VISIBLE_PER_SHOWN),
    ("pool_solve_us_per_chunk", CAVE_SOLVE_US),
    ("relight_us_per_relight", CAVE_RELIGHT_US),
    ("stale_chunks", 0.0),
];
#[cfg(feature = "light_propagation")]
const CAVE_SOLVES_PER_ARRIVAL: f64 = 5.5;
#[cfg(feature = "light_propagation")]
const CAVE_VISIBLE_PER_SHOWN: f64 = 2.4;
#[cfg(feature = "light_propagation")]
const CAVE_SOLVE_US: f64 = f64::INFINITY;
#[cfg(feature = "light_propagation")]
const CAVE_RELIGHT_US: f64 = f64::INFINITY;

/// The thresholds of each run of a coloured `caves` row.
///
/// What a player sees holds as an absolute limit: a shown chunk may change
/// its visible light, a level or a light colour, no more often than the limit
/// for white allows.
/// No chunk or light entry may be stale. The solves per arrival hold against
/// white instead, in `COLORED_CAVE_RATIO_GATES`. The most main thread light
/// takes in a frame gates on the median over the runs: see
/// `main_thread_gate`.
#[cfg(feature = "light_propagation")]
const COLORED_CAVE_GATES: [(&str, f64); 2] = [
    ("visible_per_shown", CAVE_VISIBLE_PER_SHOWN),
    ("stale_chunks", 0.0),
];

/// The most that the solves per arrival of each coloured `caves` row may be,
/// as a ratio to white in the same bench run.
///
/// Where the most main thread of a coloured row in a frame is over 1 ms, it
/// holds to the same ratio: see `main_thread_gate`.
#[cfg(feature = "light_propagation")]
const COLORED_CAVE_RATIO_GATES: [(&str, f64); 2] =
    [("caves_3_colors", 1.2), ("caves_8_colors", 1.3)];

/// Runs `caves` in white, in three light colours and in eight, interleaved
/// `runs` times so background load weighs on each alike, with the recolour
/// steps. The runs of each row are summed up as `run_repeatedly` sums the
/// runs of a scenario.
///
/// - `caves` has white lamps, and `CAVE_GATES` gates each run.
/// - `caves_3_colors` and `caves_8_colors` give each lamp one of three or
///   eight light colours by a hash of its position. `COLORED_CAVE_GATES`
///   gates each run. Their solves per arrival are gated by
///   `COLORED_CAVE_RATIO_GATES`, as the ratio of their median to the median
///   of white, and reported as `solves_per_arrival_to_white`. Their most main
///   thread in a frame, `main_thread_max_frame_ms`, is gated by
///   `main_thread_gate`.
/// - `caves_recolor` changes the light colour of the first lamp material of
///   the three-colour row, once that row has settled.
/// - `caves_first_flip` gives the lamp material of the white row a light
///   colour, the first in the world that isn't white, once that row has
///   settled.
///
/// The recolour steps report as `recolor_step` does, and gate only
/// `stale_chunks`.
#[cfg(feature = "light_propagation")]
fn scenario_cave_rows(runs: usize) -> Metrics {
    let mut white = Vec::new();
    let mut three = Vec::new();
    let mut eight = Vec::new();
    for _ in 0..runs {
        let (mut metrics, mut app) = scenario_caves::<1>("caves", &CAVE_GATES);
        metrics.extend(recolor_step::<1>(&mut app, "caves_first_flip", |world| {
            let [red, green, blue] = LAMP_COLORS[0];
            world.emissive[0].1 =
                Emission::level(15.0).with_color(LinearRgba::rgb(red, green, blue));
        }));
        drop(app);
        white.push(metrics);

        let (mut metrics, mut app) =
            scenario_caves::<3>("caves_3_colors", &COLORED_CAVE_GATES);
        metrics.extend(recolor_step::<3>(&mut app, "caves_recolor", |world| {
            let [red, green, blue] = LAMP_COLORS[3];
            world.emissive[0].1 =
                Emission::level(15.0).with_color(LinearRgba::rgb(red, green, blue));
        }));
        drop(app);
        three.push(metrics);

        let (metrics, _) = scenario_caves::<8>("caves_8_colors", &COLORED_CAVE_GATES);
        eight.push(metrics);
    }
    let mut metrics = Metrics::new();
    for samples in [&white, &three, &eight] {
        metrics.extend(summarise(samples));
    }
    for ((row, most), samples) in
        COLORED_CAVE_RATIO_GATES.into_iter().zip([&three, &eight])
    {
        main_thread_gate(&mut metrics, row, samples, &white, most);
    }
    for (row, most) in COLORED_CAVE_RATIO_GATES {
        ratio_gate(&mut metrics, "caves", row, "solves_per_arrival", most);
    }
    metrics
}

/// Gates `main_thread_max_frame_ms` of the coloured `caves` row `row`, the
/// median over its runs `samples`. Counts a failure in the `gate_failures` of
/// `row` unless the median is within `EDIT_MAIN_THREAD_GATE_US`, or its ratio
/// to white in the same runs, `white`, is within `most`.
///
/// An absolute limit alone would fail before colour adds anything, since the
/// frames of white `caves` can take more than 1 ms of main thread while the
/// world streams in. The ratio is taken run by run, since the rows interleave
/// and a load spike weighs on both rows of one run. The median of the ratios
/// is reported as `main_thread_max_frame_ms_to_white`. The frame of the worst
/// run is reported as `main_thread_max_frame_ms_worst_run`, and gates
/// nothing.
#[cfg(feature = "light_propagation")]
fn main_thread_gate(
    metrics: &mut Metrics,
    row: &str,
    samples: &[Metrics],
    white: &[Metrics],
    most: f64,
) {
    let key = format!("{row}.main_thread_max_frame_ms");
    let white_key = "caves.main_thread_max_frame_ms";
    let worst = samples.iter().map(|s| s[&key]).fold(0.0, f64::max);
    metrics.insert(format!("{key}_worst_run"), worst);
    let mut ratios: Vec<f64> = samples
        .iter()
        .zip(white)
        .map(|(row, white)| row[&key] / white[white_key])
        .collect();
    ratios.sort_by(f64::total_cmp);
    let ratio = ratios[ratios.len() / 2];
    metrics.insert(format!("{key}_to_white"), ratio);
    let median = metrics[&key];
    let limit = EDIT_MAIN_THREAD_GATE_US / 1000.0;
    if median > limit && (ratio > most || ratio.is_nan()) {
        eprintln!(
            "{row}: main_thread_max_frame_ms is {median:.3}, over {limit}, \
             and {ratio:.3} of white's, over {most}"
        );
        *metrics.entry(format!("{row}.gate_failures")).or_default() += 1.0;
    }
}

/// Puts the ratio of the metric `name` of `row` to the same metric of `white`
/// into `metrics`, as `{row}.{name}_to_white`. Counts a failure in the
/// `gate_failures` of `row` where the ratio is over `most` or isn't a number.
#[cfg(feature = "light_propagation")]
fn ratio_gate(metrics: &mut Metrics, white: &str, row: &str, name: &str, most: f64) {
    let ratio = metrics[&format!("{row}.{name}")] / metrics[&format!("{white}.{name}")];
    metrics.insert(format!("{row}.{name}_to_white"), ratio);
    if ratio > most || ratio.is_nan() {
        eprintln!("{row}: {name} is {ratio:.3} of {white}'s, over {most}");
        *metrics.entry(format!("{row}.gate_failures")).or_default() += 1.0;
    }
}

/// Changes the light colours of the `CaveWorld` in `app` with `change` once
/// its light has settled, as a game system would through the config resource,
/// then runs paced frames until light settles again. Reports under `prefix`:
///
/// - `relights`: the relights started.
/// - `frames_to_settle`: the frames from the frame of the change until light
///   settled.
/// - `max_main_thread_us`: the most main thread light took in one frame.
/// - `landed_changing_colors`: the relight landings that changed light
///   colours but no level.
/// - `stale_chunks`: what the fresh-solve check found once light settled.
///
/// Only `stale_chunks` gates, reported as `gate_failures`.
#[cfg(feature = "light_propagation")]
fn recolor_step<const COLORS: usize>(
    app: &mut App,
    prefix: &str,
    change: impl FnOnce(&mut CaveWorld<COLORS>),
) -> Metrics {
    use bevy_voxel_world::light_bench::{fresh_solve_check, light_stats};
    let stats = |app: &App| light_stats::<CaveWorld<COLORS>>(app.world()).unwrap();
    let before = stats(app);
    change(&mut app.world_mut().resource_mut::<CaveWorld<COLORS>>());
    let mut frames = 0;
    let mut worst_us: f64 = 0.0;
    loop {
        let start = Instant::now();
        let main = stats(app).main_thread_ms;
        app.update();
        worst_us = worst_us.max((stats(app).main_thread_ms - main) * 1000.0);
        if light_is_settled::<CaveWorld<COLORS>>(app) {
            break;
        }
        frames += 1;
        assert!(frames < MAX_FRAMES, "{prefix}: light didn't settle");
        std::thread::sleep(PACED_FRAME.saturating_sub(start.elapsed()));
    }
    let after = stats(app);
    let fresh = fresh_solve_check::<CaveWorld<COLORS>>(app.world());
    report_stale(prefix, &fresh);

    let mut metrics = Metrics::new();
    let mut put = |name: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}"), value);
    };
    put("relights", (after.relights - before.relights) as f64);
    put("frames_to_settle", frames as f64);
    put("max_main_thread_us", worst_us);
    put(
        "landed_changing_colors",
        (after.landed_changing_colors - before.landed_changing_colors) as f64,
    );
    put("stale_chunks", fresh.stale.len() as f64);
    put("gate_failures", (!fresh.stale.is_empty()) as u8 as f64);
    metrics
}

/// Streams into the caves of the reference scene at the default light
/// settings, sky reach 30 with round `LightShape`, until light has settled,
/// and reports what `lit_stream` reports. It ends with the fresh-solve check,
/// reported as `stale_chunks`: the chunks and light entries whose light
/// differs from a fresh solve of the settled world.
///
/// The thresholds are in `gates`. `threshold_gates` checks them, and that
/// light settled within `CAVE_CAP`. Returns the metrics and the settled app.
#[cfg(feature = "light_propagation")]
fn scenario_caves<const COLORS: usize>(
    prefix: &str,
    gates: &[(&str, f64)],
) -> (Metrics, App) {
    use bevy_voxel_world::light_bench::fresh_solve_check;

    cave_table();
    let mut app = build_app(CaveWorld::<COLORS>::default());
    app.insert_resource(CAVE_CAMERA);
    let (mut metrics, capped) =
        lit_stream::<CaveWorld<COLORS>>(&mut app, prefix, CAVE_CAP);
    let fresh = fresh_solve_check::<CaveWorld<COLORS>>(app.world());
    report_stale(prefix, &fresh);
    metrics.insert(format!("{prefix}.stale_chunks"), fresh.stale.len() as f64);
    threshold_gates(&mut metrics, prefix, gates, capped);
    (metrics, app)
}

/// Streams a lit world into `app` until light has settled, for at most
/// `cap`, then runs `IDLE_LIGHT_FRAMES` more frames. Returns its metrics
/// under `prefix`, and whether the cap ended the stream. It reports how often
/// light changes after chunks first show it, and why:
///
/// - `solves_per_arrival`: the solves in chunk tasks and relights, per chunk
///   whose light landed.
/// - `changed_batches_per_arrival`: the frames after the arrival of a chunk
///   in which its light changed, per arrival.
/// - `visible_per_shown`: the frames after the arrival of a chunk in which a
///   relight changed light that its own faces show, a level or a light
///   colour, per chunk with any such voxel, as `count_changes` counts them.
///   `visible_with_shells_per_shown` also counts the frames in which only
///   light in front of its faces, from a neighbour, changed.
/// - `visible_from_*_per_shown`: the frames of either, by cause. The causes
///   are a neighbour arriving, a column found out by sky probes, a shell
///   filling in in front of the solid voxels of the chunk, and anything else.
///   A frame with changes of several causes counts for the first.
///
/// It also reports what the solves cost in chunk tasks, emissive scan
/// included, and the slots and memory light took at their peak. It counts the
/// relight landings by whether they changed the level of a voxel, only its
/// light colour, or nothing.
#[cfg(feature = "light_propagation")]
fn lit_stream<C: VoxelWorldConfig>(
    app: &mut App,
    prefix: &str,
    cap: std::time::Duration,
) -> (Metrics, bool) {
    use bevy_voxel_world::light_bench::{change_counts, count_changes, light_stats};

    count_changes::<C>(app.world_mut());
    let result = stream_in_settled::<C>(app, cap, |_| {});
    let stats = light_stats::<C>(app.world()).expect("a lit world");
    let counts = change_counts::<C>(app.world()).expect("counted");
    for _ in 0..IDLE_LIGHT_FRAMES {
        app.update();
    }
    let idle = light_stats::<C>(app.world()).expect("a lit world");

    let mut metrics = Metrics::new();
    let mut put = |name: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}"), value);
    };
    put(
        "landed_changing_levels",
        stats.landed_changing_levels as f64,
    );
    put(
        "landed_changing_colors",
        stats.landed_changing_colors as f64,
    );
    put(
        "landed_changing_nothing",
        stats.landed_changing_nothing as f64,
    );
    let arrivals = counts.arrivals.max(1) as f64;
    let shown = counts.shown.max(1) as f64;
    put("time_ms", result.stream.time_ms);
    put("settled_ms", result.settled_ms);
    put("relit_ms", result.relit_ms);
    put(
        "rest_ms",
        (result.settled_ms - result.stream.time_ms).max(0.0),
    );
    put("capped", result.capped as u8 as f64);
    put("arrivals", counts.arrivals as f64);
    put("shown", counts.shown as f64);
    put("solves", stats.solves as f64);
    put("relights", stats.relights as f64);
    // Every solve, a chunk task's or a relight's; relights stopped before
    // solving aren't solves.
    put("solves_per_arrival", stats.solves as f64 / arrivals);
    put("changed_relights", counts.changed_relights as f64);
    put(
        "changed_batches_per_arrival",
        counts.changed_batches as f64 / arrivals,
    );
    // A chunk's own relights, which the probes counted, and the same with
    // its shell filling in.
    let visible = counts.visible_from_arrival
        + counts.visible_from_column
        + counts.visible_from_other;
    put("visible_per_shown", visible as f64 / shown);
    put(
        "visible_with_shells_per_shown",
        counts.visible_with_shells as f64 / shown,
    );
    put(
        "visible_from_arrival_per_shown",
        counts.visible_from_arrival as f64 / shown,
    );
    put(
        "visible_from_column_per_shown",
        counts.visible_from_column as f64 / shown,
    );
    put(
        "visible_from_shell_per_shown",
        counts.visible_from_shell as f64 / shown,
    );
    put(
        "visible_from_other_per_shown",
        counts.visible_from_other as f64 / shown,
    );
    put("emissive_scans", stats.emissive_scans as f64);
    put("color_runs", stats.color_runs as f64);
    put("reach_runs", stats.reach_runs as f64);
    put("colors_skipped", stats.colors_skipped as f64);
    put("voxel_boxes_culled", stats.voxel_boxes_culled as f64);
    put("color_allocations", stats.color_allocations as f64);
    put(
        "pool_solve_us_per_chunk",
        stats.solve_ms * 1000.0 / stats.solves.max(1) as f64,
    );
    put(
        "relight_us_per_relight",
        stats.relight_ms * 1000.0 / stats.relights.max(1) as f64,
    );
    put("main_thread_total_ms", stats.main_thread_ms);
    put("main_thread_max_frame_ms", stats.max_frame_ms);
    put("probes", stats.probes as f64);
    put("fill_seeded", stats.fill_seeded as f64);
    put("fill_relights", stats.fill_relights as f64);
    put("fill_probes", stats.fill_probes as f64);
    put("idle_relights", (idle.relights - stats.relights) as f64);
    put("idle_probes", (idle.probes - stats.probes) as f64);
    put(
        "idle_fill_probes",
        (idle.fill_probes - stats.fill_probes) as f64,
    );
    put("slot_allocations", stats.slot_allocations as f64);
    put("peak_slots", stats.peak_slots as f64);
    put("evictions", stats.evictions as f64);
    put("starved", stats.starved as f64);
    put(
        "gpu_light_mib_at_peak",
        stats.peak_slots as f64 * SLOT_BYTES / (1024.0 * 1024.0),
    );
    put(
        "cpu_light_mib",
        stats.light_bytes as f64 / (1024.0 * 1024.0),
    );
    put(
        "cpu_light_bytes_per_mixed_voxel",
        stats.light_bytes as f64 / (stats.mixed_chunks.max(1) as f64 * 32768.0),
    );
    put("record_kib", stats.record_bytes as f64 / 1024.0);
    frame_metrics(prefix, &result.stream.frame_times, &mut metrics);
    (metrics, result.capped)
}

/// Counts in the `gate_failures` under `prefix` each threshold of `gates`
/// that a metric under `prefix` is over, and a stream the cap ended, as
/// `capped`. Prints what it counted.
#[cfg(feature = "light_propagation")]
fn threshold_gates(
    metrics: &mut Metrics,
    prefix: &str,
    gates: &[(&str, f64)],
    capped: bool,
) {
    let failures: Vec<String> = gates
        .iter()
        .filter(|(name, most)| metrics[&format!("{prefix}.{name}")] > *most)
        .map(|(name, most)| format!("{name} > {most}"))
        .collect();
    if !failures.is_empty() || capped {
        eprintln!(
            "{prefix}: missed its thresholds: {failures:?}{}",
            if capped { " (capped)" } else { "" }
        );
    }
    metrics.insert(
        format!("{prefix}.gate_failures"),
        (failures.len() + capped as usize) as f64,
    );
}

/// How many frames `lod_scale` times at rest.
#[cfg(feature = "light_propagation")]
const SCALE_REST_FRAMES: usize = 300;

/// The world of the `noise_terrain_lod` example, streamed from the
/// example's camera, unlit and then lit at the default light settings.
/// Reports the chunks streamed, what coarse chunks' solves cost, and frame
/// times at rest for both, so light's cost per frame at rest shows as the
/// difference, with the relights, probes and main thread light took at rest.
///
/// It runs only when named, as it streams tens of thousands of chunks.
#[cfg(feature = "light_propagation")]
fn scenario_lod_scale() -> Metrics {
    use bevy_voxel_world::light_bench::light_stats;

    let prefix = "lod_scale";
    let cap = std::time::Duration::from_secs(600);
    let mut metrics = Metrics::new();

    let mut unlit = build_app(TerrainLodWorld::<false>::default());
    unlit.insert_resource(TERRAIN_LOD_CAMERA);
    let streamed = stream_in_settled::<TerrainLodWorld<false>>(&mut unlit, cap, |_| {});
    metrics.insert(format!("{prefix}.unlit_time_ms"), streamed.stream.time_ms);
    metrics.insert(
        format!("{prefix}.unlit_chunks"),
        chunk_count::<TerrainLodWorld<false>>(&mut unlit) as f64,
    );
    let times = timed_frames(&mut unlit, SCALE_REST_FRAMES, |_| {});
    frame_metrics(&format!("{prefix}.unlit_rest"), &times, &mut metrics);
    drop(unlit);

    type Lit = TerrainLodWorld<true>;
    let mut lit = build_app(Lit::default());
    lit.insert_resource(TERRAIN_LOD_CAMERA);
    let result = stream_in_settled::<Lit>(&mut lit, cap, |_| {});
    let stats = light_stats::<Lit>(lit.world()).expect("a lit world");
    let mut frame_ms = Vec::with_capacity(SCALE_REST_FRAMES);
    let mut last = stats.main_thread_ms;
    let times = timed_frames(&mut lit, SCALE_REST_FRAMES, |app| {
        let now = light_stats::<Lit>(app.world()).unwrap().main_thread_ms;
        frame_ms.push(now - last);
        last = now;
    });
    let idle = light_stats::<Lit>(lit.world()).expect("a lit world");
    let mut put = |name: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}"), value);
    };
    put("lit_time_ms", result.stream.time_ms);
    put("lit_settled_ms", result.settled_ms);
    put("lit_capped", result.capped as u8 as f64);
    put("lit_chunks", chunk_count::<Lit>(&mut lit) as f64);
    put("solves", stats.solves as f64);
    put("coarse_solves", stats.coarse_solves as f64);
    put(
        "coarse_solve_us_per_chunk",
        stats.coarse_solve_ms * 1000.0 / stats.coarse_solves.max(1) as f64,
    );
    put(
        "coarse_lookups_per_chunk",
        stats.coarse_lookups as f64 / stats.coarse_solves.max(1) as f64,
    );
    put(
        "pool_solve_us_per_chunk",
        stats.solve_ms * 1000.0 / stats.solves.max(1) as f64,
    );
    put("relights", stats.relights as f64);
    put("slot_allocations", stats.slot_allocations as f64);
    put("peak_slots", stats.peak_slots as f64);
    put("evictions", stats.evictions as f64);
    put("starved", stats.starved as f64);
    put(
        "coarse_copy_mib",
        stats.coarse_copy_bytes as f64 / (1024.0 * 1024.0),
    );
    put(
        "shell_copy_mib",
        stats.shell_copy_bytes as f64 / (1024.0 * 1024.0),
    );
    put("main_planes_built", stats.planes_built as f64);
    put(
        "cpu_light_mib",
        stats.light_bytes as f64 / (1024.0 * 1024.0),
    );
    put(
        "gpu_light_mib_at_peak",
        stats.peak_slots as f64 * SLOT_BYTES / (1024.0 * 1024.0),
    );
    put("rest_relights", (idle.relights - stats.relights) as f64);
    put("rest_probes", (idle.probes - stats.probes) as f64);
    put(
        "rest_fill_probes",
        (idle.fill_probes - stats.fill_probes) as f64,
    );
    put(
        "rest_light_main_thread_us_per_frame",
        frame_ms.iter().sum::<f64>() * 1000.0 / frame_ms.len() as f64,
    );
    frame_metrics(&format!("{prefix}.lit_rest"), &times, &mut metrics);
    metrics
}

/// How long a frame of `edits_lit` takes at least, as at 60 frames a second,
/// so relights started on one frame have had a frame's time to run.
#[cfg(feature = "light_propagation")]
const PACED_FRAME: std::time::Duration = std::time::Duration::from_micros(16_667);

/// The gate on a single voxel edit's light on native: it lands within this
/// many frames after the edit's frame...
#[cfg(feature = "light_propagation")]
const EDIT_FRAMES_GATE: u32 = 2;
/// ...and light takes at most this much main thread in any frame, in
/// microseconds, as the median over the runs of a scenario that repeats its
/// edits. `main_thread_gate` holds the coloured `caves` rows to the same
/// limit.
#[cfg(feature = "light_propagation")]
const EDIT_MAIN_THREAD_GATE_US: f64 = 1000.0;

/// The height of the sine terrain's surface at `x`, `z`: the first voxel of
/// air above it.
#[cfg(any(feature = "light_propagation", feature = "sub_grids"))]
fn sine_height(x: i32, z: i32) -> i32 {
    (8.0 * (x as f32 / 23.0).sin() + 8.0 * (z as f32 / 17.0).cos()) as i32
}

/// The light of one edit in one run of an edit scenario. Frames count from
/// the frame of the edit, frame 0, paced at 60 a second.
#[cfg(feature = "light_propagation")]
#[derive(Clone, Copy, Debug)]
struct EditRun {
    /// The frame of the last light change of the edit: the last frame in which a
    /// relight landed that changed the level or the light colour of a voxel. 0 if
    /// none did.
    frames: u32,
    /// The frame in which light settled.
    settled: u32,
    /// The most main thread light took in one frame, in microseconds.
    main_thread_us: f64,
    /// `main_thread_us` of the worst run, once `edit_medians` has summed up the
    /// runs. In one run, the same as `main_thread_us`.
    main_thread_worst_run_us: f64,
    /// The relights started from the edit until light settled.
    relights: u64,
}

/// Makes `edits` in world `C`, then runs paced frames until its light settles.
#[cfg(feature = "light_propagation")]
fn run_edit<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    edits: &[(IVec3, WorldVoxel<u8>)],
) -> EditRun {
    use bevy_voxel_world::light_bench::light_stats;

    let stats = |app: &App| light_stats::<C>(app.world()).unwrap();
    {
        let mut state = SystemState::<VoxelWorld<C>>::new(app.world_mut());
        let mut voxel_world = state.get_mut(app.world_mut()).unwrap();
        for (position, voxel) in edits {
            voxel_world.set_voxel(*position, *voxel);
        }
    }
    let started = stats(app);
    let mut run = EditRun {
        frames: 0,
        settled: 0,
        main_thread_us: 0.0,
        main_thread_worst_run_us: 0.0,
        relights: 0,
    };
    loop {
        let start = Instant::now();
        let before = stats(app);
        app.update();
        let after = stats(app);
        run.main_thread_us = run
            .main_thread_us
            .max((after.main_thread_ms - before.main_thread_ms) * 1000.0);
        if after.landed_changing_levels > before.landed_changing_levels
            || after.landed_changing_colors > before.landed_changing_colors
        {
            run.frames = run.settled;
        }
        if light_is_settled::<C>(app) {
            break;
        }
        run.settled += 1;
        assert!(run.settled < MAX_FRAMES, "the edit's light didn't land");
        std::thread::sleep(PACED_FRAME.saturating_sub(start.elapsed()));
    }
    run.relights = stats(app).relights - started.relights;
    run.main_thread_worst_run_us = run.main_thread_us;
    // Rests for one paced frame before the next edit, as a game runs a frame
    // between two edits.
    std::thread::sleep(PACED_FRAME);
    run
}

/// Returns the runs of each edit summed up, from `runs[run][edit]`. The
/// frames, frames to settle, relights and main thread of an edit take the
/// median over the runs, and `main_thread_worst_run_us` takes the main thread
/// of the worst run.
#[cfg(feature = "light_propagation")]
fn edit_medians(runs: &[Vec<EditRun>]) -> Vec<EditRun> {
    (0..runs[0].len())
        .map(|edit| {
            let of = |field: fn(&EditRun) -> f64| -> Vec<f64> {
                runs.iter().map(|run| field(&run[edit])).collect()
            };
            EditRun {
                frames: percentile(&of(|e| e.frames as f64), 0.5) as u32,
                settled: percentile(&of(|e| e.settled as f64), 0.5) as u32,
                main_thread_us: percentile(&of(|e| e.main_thread_us), 0.5),
                main_thread_worst_run_us: percentile(&of(|e| e.main_thread_us), 1.0),
                relights: percentile(&of(|e| e.relights as f64), 0.5) as u64,
            }
        })
        .collect()
}

/// Puts the summary of the edits `edits` of an edit scenario into `metrics`
/// under `prefix`, and returns how many missed the gate.
///
/// An edit misses the gate when its frames are over its own limit in
/// `frame_limits`, if that is given, or when its main thread is over
/// `EDIT_MAIN_THREAD_GATE_US`. The main thread of the worst run,
/// `max_main_thread_us_worst_run`, only reports.
#[cfg(feature = "light_propagation")]
fn put_edits(
    prefix: &str,
    edits: &[EditRun],
    frame_limits: Option<&[u32]>,
    metrics: &mut Metrics,
) -> usize {
    let frames: Vec<f64> = edits.iter().map(|e| e.frames as f64).collect();
    let settled: Vec<f64> = edits.iter().map(|e| e.settled as f64).collect();
    let main_thread: Vec<f64> = edits.iter().map(|e| e.main_thread_us).collect();
    let worst_run: Vec<f64> = edits.iter().map(|e| e.main_thread_worst_run_us).collect();
    let relights: Vec<f64> = edits.iter().map(|e| e.relights as f64).collect();
    let max = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
    let mut put = |name: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}"), value);
    };
    put("edits", edits.len() as f64);
    put("max_frames_to_land", max(&frames));
    put("p50_frames_to_land", percentile(&frames, 0.5));
    put("max_frames_to_settle", max(&settled));
    put("p50_frames_to_settle", percentile(&settled, 0.5));
    put("max_main_thread_us", max(&main_thread));
    put("p50_main_thread_us", percentile(&main_thread, 0.5));
    put("max_main_thread_us_worst_run", max(&worst_run));
    put("max_relights", max(&relights));
    put("p50_relights", percentile(&relights, 0.5));
    put(
        "mean_relights",
        relights.iter().sum::<f64>() / relights.len() as f64,
    );
    let failures = edits
        .iter()
        .enumerate()
        .filter(|(index, e)| {
            frame_limits.is_some_and(|limits| e.frames > limits[*index])
                || e.main_thread_us > EDIT_MAIN_THREAD_GATE_US
        })
        .count();
    if failures > 0 {
        eprintln!(
            "{prefix}: {failures} of {} single voxel edits missed the gate \
             (frames {frames:?}, main thread µs {main_thread:?})",
            edits.len()
        );
    }
    failures
}

/// Prints the chunks and light entries the fresh-solve check found stale, if
/// any.
#[cfg(feature = "light_propagation")]
fn report_stale(prefix: &str, fresh: &bevy_voxel_world::light_bench::FreshSolve) {
    if !fresh.stale.is_empty() {
        eprintln!(
            "{prefix}: {} of {} chunks and light entries differ from a fresh solve, \
             {} in light colour only, as (position, light entry): {:?}",
            fresh.stale.len(),
            fresh.checked,
            fresh.colors_only,
            fresh.stale
        );
    }
}

/// Returns how many runs a scenario that repeats itself makes: `runs`, or 1
/// when profiling.
fn repeats(runs: usize) -> usize {
    if PROFILING.load(Ordering::Relaxed) {
        1
    } else {
        runs
    }
}

/// Makes single voxel edits on the lit sine terrain once its light is at
/// rest: placing a block on its surface and digging one from it, each
/// followed by its undo, mid-chunk and against chunk faces, then a radius-8
/// bomb and its undo. Reports for each edit the frames to its last light
/// change and to settle, the most main thread light took in any frame, and
/// the relights it started: see `EditRun`. The world is built and edited
/// `runs` times, and `edit_medians` sums up the runs of each edit.
///
/// Gate, checked here and reported as `gate_failures`: the last light change
/// of each single voxel edit lands within `EDIT_FRAMES_GATE` frames, and
/// light takes at most `EDIT_MAIN_THREAD_GATE_US` of main thread in any
/// frame, as the median over the runs. The frame limit holds for these edits,
/// not for every edit: see `scenario_edits_lamps`. The bomb has no gate.
#[cfg(feature = "light_propagation")]
fn scenario_edits_lit(runs: usize) -> Metrics {
    type Lit = LitBenchWorld<SINE>;
    let prefix = "edits_lit";

    let mut sites = Vec::new();
    for (x, z) in [(16, 16), (48, 20), (80, 72), (31, 40), (32, 40), (100, 63)] {
        let height = sine_height(x, z);
        let surface = IVec3::new(x, height - 1, z);
        let above = IVec3::new(x, height, z);
        sites.push(vec![(above, WorldVoxel::Solid(0))]);
        sites.push(vec![(above, WorldVoxel::Air)]);
        sites.push(vec![(surface, WorldVoxel::Air)]);
        sites.push(vec![(surface, WorldVoxel::Solid(0))]);
    }
    let centre = IVec3::new(48, sine_height(48, 48) - 2, 48);
    let bomb: Vec<IVec3> = (-8..=8)
        .flat_map(|z| {
            (-8..=8).flat_map(move |y| (-8..=8).map(move |x| IVec3::new(x, y, z)))
        })
        .filter(|offset| offset.length_squared() <= 64)
        .map(|offset| centre + offset)
        .collect();
    let dug: Vec<(IVec3, WorldVoxel<u8>)> =
        bomb.iter().map(|p| (*p, WorldVoxel::Air)).collect();
    let undo: Vec<(IVec3, WorldVoxel<u8>)> = bomb
        .iter()
        .map(|p| {
            let voxel = if p.y < sine_height(p.x, p.z) {
                WorldVoxel::Solid(if p.y < sine_height(p.x, p.z) - 3 {
                    1
                } else {
                    0
                })
            } else {
                WorldVoxel::Air
            };
            (*p, voxel)
        })
        .collect();
    let singles = sites.len();
    sites.push(dug);
    sites.push(undo);

    let runs: Vec<Vec<EditRun>> = (0..runs)
        .map(|_| {
            let mut app = build_app(Lit::default());
            stream_in::<Lit>(&mut app);
            settle_light::<Lit>(&mut app);
            sites
                .iter()
                .map(|edit| run_edit::<Lit>(&mut app, edit))
                .collect()
        })
        .collect();
    let edits = edit_medians(&runs);
    let (singles, bombs) = edits.split_at(singles);

    let mut metrics = Metrics::new();
    let failures = put_edits(
        prefix,
        singles,
        Some(&vec![EDIT_FRAMES_GATE; singles.len()]),
        &mut metrics,
    );
    metrics.insert(format!("{prefix}.gate_failures"), failures as f64);
    for (name, edit) in [("bomb", bombs[0]), ("bomb_undo", bombs[1])] {
        metrics.insert(
            format!("{prefix}.{name}_frames_to_land"),
            edit.frames as f64,
        );
        metrics.insert(
            format!("{prefix}.{name}_frames_to_settle"),
            edit.settled as f64,
        );
        metrics.insert(
            format!("{prefix}.{name}_main_thread_us"),
            edit.main_thread_us,
        );
        metrics.insert(
            format!("{prefix}.{name}_main_thread_us_worst_run"),
            edit.main_thread_worst_run_us,
        );
    }
    metrics
}

/// How long `edits_lamps` lets the lamp world stream before it reports the
/// light as unsettled.
#[cfg(feature = "light_propagation")]
const LAMP_EDITS_CAP: std::time::Duration = std::time::Duration::from_secs(120);

/// The most that the mean relights per edit of each coloured `edits_lamps`
/// row may be, as a ratio to white in the same bench run.
#[cfg(feature = "light_propagation")]
const COLORED_EDIT_RATIO_GATES: [(&str, f64); 2] = [
    ("edits_lamps_3_colors", 1.3),
    ("edits_lamps_8_colors", 1.75),
];

/// Makes single voxel edits, as `edits_lit` does, on the lamp world,
/// `LampWorld`, each beside a lamp so that it relights voxel light. At each
/// of six sites it places a block on the ground beside the lamp, replaces the
/// lamp with plain ground, and undoes each. The world streams until its light
/// settles, as `caves` streams. Reports as `edits_lit` does, and ends each run
/// with the fresh-solve check. `stale_chunks` reports the most that any run
/// found.
///
/// It runs in three rows, interleaved `runs` times so background load weighs
/// on each alike:
///
/// - `edits_lamps` has white lamps.
/// - `edits_lamps_3_colors` and `edits_lamps_8_colors` give each lamp one of
///   three or eight light colours by a hash of its position.
///
/// The gates are checked here and reported as the `gate_failures` of each
/// row. In every row, light takes at most `EDIT_MAIN_THREAD_GATE_US` of main
/// thread in any frame, as the median over the runs. The stream settles
/// within `LAMP_EDITS_CAP`, and no chunk or light entry is stale. A coloured
/// row also holds two gates against white:
///
/// - The last light change of each edit lands within `EDIT_FRAMES_GATE`
///   frames, or within the frames of white for the same edit where those are
///   more.
/// - The mean relights per edit hold against white in
///   `COLORED_EDIT_RATIO_GATES`, as a ratio of the medians, reported as
///   `mean_relights_to_white`.
///
/// The frames of white only report. On a settled world, an edit at first
/// relights only the chunk that holds it and the chunks within
/// `FILL_RUN_REACH` voxels of it. A chunk farther off that still holds the
/// edit in its light box gets the new light through the relight ripple, one
/// face neighbour a frame.
#[cfg(feature = "light_propagation")]
fn scenario_edits_lamps(runs: usize) -> Metrics {
    let mut white = Vec::new();
    let mut three = Vec::new();
    let mut eight = Vec::new();
    for _ in 0..runs {
        white.push(edits_lamps_run::<1>("edits_lamps"));
        three.push(edits_lamps_run::<3>("edits_lamps_3_colors"));
        eight.push(edits_lamps_run::<8>("edits_lamps_8_colors"));
    }
    let mut metrics = Metrics::new();
    let white = put_lamp_edits("edits_lamps", &white, None, &mut metrics);
    let limits: Vec<u32> = white
        .iter()
        .map(|edit| edit.frames.max(EDIT_FRAMES_GATE))
        .collect();
    put_lamp_edits("edits_lamps_3_colors", &three, Some(&limits), &mut metrics);
    put_lamp_edits("edits_lamps_8_colors", &eight, Some(&limits), &mut metrics);
    for (row, most) in COLORED_EDIT_RATIO_GATES {
        ratio_gate(&mut metrics, "edits_lamps", row, "mean_relights", most);
    }
    metrics
}

/// The results of one run of an `edits_lamps` row.
#[cfg(feature = "light_propagation")]
struct LampEditsRun {
    edits: Vec<EditRun>,
    /// Whether the light of the stream didn't settle within `LAMP_EDITS_CAP`.
    capped: bool,
    /// How many chunks and light entries the fresh-solve check found stale.
    stale: usize,
    /// The runs of voxel light the stream made, one light colour at a time, as
    /// `color_runs` of `LightStats` counts them. `reach_runs` counts the reach
    /// runs of the stream alike.
    color_runs: u64,
    reach_runs: u64,
}

/// Puts the summary of the runs `runs` of an `edits_lamps` row into `metrics`
/// under `prefix`, gating frames by `frame_limits` as `put_edits` does. Its
/// `gate_failures` also counts a stream whose light didn't settle, and any
/// stale chunk. Returns the runs of each edit summed up by `edit_medians`.
#[cfg(feature = "light_propagation")]
fn put_lamp_edits(
    prefix: &str,
    runs: &[LampEditsRun],
    frame_limits: Option<&[u32]>,
    metrics: &mut Metrics,
) -> Vec<EditRun> {
    let edits: Vec<Vec<EditRun>> = runs.iter().map(|run| run.edits.clone()).collect();
    let edits = edit_medians(&edits);
    let failures = put_edits(prefix, &edits, frame_limits, metrics);
    let capped = runs.iter().any(|run| run.capped);
    let stale = runs.iter().map(|run| run.stale).max().unwrap_or(0);
    if capped {
        eprintln!("{prefix}: the lamp world's light didn't settle");
    }
    let median = |field: fn(&LampEditsRun) -> u64| {
        let values: Vec<f64> = runs.iter().map(|run| field(run) as f64).collect();
        percentile(&values, 0.5)
    };
    metrics.insert(format!("{prefix}.color_runs"), median(|run| run.color_runs));
    metrics.insert(format!("{prefix}.reach_runs"), median(|run| run.reach_runs));
    metrics.insert(format!("{prefix}.capped"), capped as u8 as f64);
    metrics.insert(format!("{prefix}.stale_chunks"), stale as f64);
    metrics.insert(
        format!("{prefix}.gate_failures"),
        (failures + capped as usize + (stale > 0) as usize) as f64,
    );
    edits
}

/// Streams the lamp world of `COLORS` light colours until its light settles,
/// makes the `edits_lamps` edits, and ends with the fresh-solve check.
#[cfg(feature = "light_propagation")]
fn edits_lamps_run<const COLORS: usize>(prefix: &str) -> LampEditsRun {
    use bevy_voxel_world::light_bench::{fresh_solve_check, light_stats};

    type Lit<const N: usize> = LampWorld<true, N>;
    let is_lamp = |x: i32, z: i32| {
        let hash = (x.wrapping_mul(73_856_093) ^ z.wrapping_mul(19_349_663)) as u32;
        hash.is_multiple_of(64)
    };
    let mut sites = Vec::new();
    for (x, z) in [(16, 16), (48, 20), (80, 72), (31, 40), (32, 40), (100, 63)] {
        // Finds the lamp nearest the site, in squares growing around it.
        let lamp = (0..32)
            .flat_map(|r: i32| {
                (-r..=r).flat_map(move |dz| (-r..=r).map(move |dx| (x + dx, z + dz)))
            })
            .find(|&(lx, lz)| is_lamp(lx, lz))
            .expect("a lamp near the site");
        let lamp = IVec3::new(lamp.0, sine_height(lamp.0, lamp.1) - 1, lamp.1);
        let beside = IVec3::new(lamp.x + 1, sine_height(lamp.x + 1, lamp.z), lamp.z);
        sites.push(vec![(beside, WorldVoxel::Solid(0))]);
        sites.push(vec![(beside, WorldVoxel::Air)]);
        sites.push(vec![(lamp, WorldVoxel::Solid(0))]);
        sites.push(vec![(lamp, WorldVoxel::Solid(lamp_material(lamp, COLORS)))]);
    }

    let mut app = build_app(Lit::<COLORS>::default());
    let streamed = stream_in_settled::<Lit<COLORS>>(&mut app, LAMP_EDITS_CAP, |_| {});
    let stats = light_stats::<Lit<COLORS>>(app.world()).expect("a lit world");
    let edits = sites
        .iter()
        .map(|edit| run_edit::<Lit<COLORS>>(&mut app, edit))
        .collect();
    let fresh = fresh_solve_check::<Lit<COLORS>>(app.world());
    report_stale(prefix, &fresh);
    LampEditsRun {
        edits,
        capped: streamed.capped,
        stale: fresh.stale.len(),
        color_runs: stats.color_runs,
        reach_runs: stats.reach_runs,
    }
}

/// Makes changes of light settings on the lit sine terrain once its light is
/// at rest. Each change goes through the config resource, as a system of a
/// game would make it. The changes, in order:
///
/// - `sky_reach` shortens the sky reach.
/// - `voxel_reach` shortens the voxel reach.
/// - `sky_ceiling` puts a sky ceiling in place of the clearance.
/// - `sky_off` turns sky light off, and `sky_on` turns it back on.
/// - `light_filter` makes the light filter of `SETTINGS_GLASS` dim more.
///
/// Reports for each how long light took to settle, in frames run as fast as
/// they go, how many relights it started, and the most main thread light
/// took in one frame.
#[cfg(feature = "light_propagation")]
fn scenario_settings_lit() -> Metrics {
    use bevy_voxel_world::light_bench::light_stats;

    let prefix = "settings_lit";
    let mut app = build_app(SettingsWorld::default());
    stream_in::<SettingsWorld>(&mut app);
    settle_light::<SettingsWorld>(&mut app);

    type Change = (&'static str, fn(&mut SettingsWorld));
    let changes: [Change; 6] = [
        ("sky_reach", |world| world.light.sky_reach = 16),
        ("voxel_reach", |world| world.light.voxel_reach = 8),
        ("sky_ceiling", |world| {
            world.light.sky = Sky::Ceiling { y: 64 }
        }),
        ("sky_off", |world| world.light.sky = Sky::Off),
        ("sky_on", |world| world.light.sky = Sky::default()),
        ("light_filter", |world| world.glass = LightFilter::dim(2.0)),
    ];
    let mut metrics = Metrics::new();
    for (name, change) in changes {
        let stats = |app: &App| light_stats::<SettingsWorld>(app.world()).unwrap();
        let before = stats(&app);
        change(&mut app.world_mut().resource_mut::<SettingsWorld>());
        let start = Instant::now();
        let mut frames = 0;
        let mut worst_ms: f64 = 0.0;
        loop {
            let main = stats(&app).main_thread_ms;
            app.update();
            worst_ms = worst_ms.max(stats(&app).main_thread_ms - main);
            frames += 1;
            if light_is_settled::<SettingsWorld>(&mut app) {
                break;
            }
            assert!(frames < MAX_FRAMES, "light didn't settle after {name}");
        }
        let settle_ms = start.elapsed().as_secs_f64() * 1000.0;
        let after = stats(&app);
        metrics.insert(format!("{prefix}.{name}.settle_ms"), settle_ms);
        metrics.insert(format!("{prefix}.{name}.frames"), frames as f64);
        metrics.insert(
            format!("{prefix}.{name}.relights"),
            (after.relights - before.relights) as f64,
        );
        metrics.insert(
            format!("{prefix}.{name}.probes"),
            (after.probes - before.probes) as f64,
        );
        metrics.insert(format!("{prefix}.{name}.max_main_thread_ms"), worst_ms);
    }
    metrics.insert(
        format!("{prefix}.chunks"),
        chunk_count::<SettingsWorld>(&mut app) as f64,
    );
    metrics
}

/// `stream_in` on the world with lamps, lit, with what solving its light
/// cost: in chunk tasks and relight tasks on the pool, against the same chunks
/// solved one after another on one thread, and on the main thread landing
/// light and starting relights.
#[cfg(feature = "light_propagation")]
fn scenario_stream_in_lamps() -> Metrics {
    use bevy_voxel_world::light_bench::{light_stats, solve_published_serially};

    type Lit = LampWorld<true>;
    let prefix = "stream_in_lamps";
    let mut metrics = scenario_stream_in::<Lit>(prefix);
    let mut app = build_app(Lit::default());
    stream_in::<Lit>(&mut app);
    let rest_ms = settle_light::<Lit>(&mut app);
    metrics.insert(format!("{prefix}.rest_ms"), rest_ms);
    let stats = light_stats::<Lit>(app.world()).expect("a lit world");
    let (serial_solves, serial_ms) = solve_published_serially::<Lit>(app.world());
    metrics.insert(format!("{prefix}.solves"), stats.solves as f64);
    metrics.insert(
        format!("{prefix}.emissive_scans"),
        stats.emissive_scans as f64,
    );
    metrics.insert(
        format!("{prefix}.pool_solve_us_per_chunk"),
        stats.solve_ms * 1000.0 / stats.solves.max(1) as f64,
    );
    metrics.insert(
        format!("{prefix}.serial_solve_us_per_chunk"),
        serial_ms * 1000.0 / serial_solves.max(1) as f64,
    );
    metrics.insert(format!("{prefix}.snapshot_total_ms"), stats.snapshot_ms);
    metrics.insert(format!("{prefix}.relights"), stats.relights as f64);
    metrics.insert(
        format!("{prefix}.relights_per_solve"),
        stats.relights as f64 / stats.solves.max(1) as f64,
    );
    metrics.insert(
        format!("{prefix}.main_thread_total_ms"),
        stats.main_thread_ms,
    );
    metrics.insert(
        format!("{prefix}.main_thread_max_frame_ms"),
        stats.max_frame_ms,
    );
    for (name, count) in [
        ("slot_allocations", stats.slot_allocations),
        ("late_allocations", stats.late_allocations),
        ("slots_given_back", stats.slots_given_back),
        ("evictions", stats.evictions),
        ("plane_writes", stats.plane_writes),
        ("full_writes", stats.full_writes),
        ("color_plane_writes", stats.color_plane_writes),
        ("color_full_writes", stats.color_full_writes),
    ] {
        metrics.insert(format!("{prefix}.{name}"), count as f64);
    }
    metrics
}

/// Every chunk around the camera becomes unwanted, and a whole new area wanted, on
/// the same frame.
fn scenario_teleport() -> Metrics {
    let mut app = build_app(SineWorld::default());
    stream_in::<SineWorld>(&mut app);
    teleport_camera::<SineWorld>(&mut app, TELEPORT);
    let result = stream_in::<SineWorld>(&mut app);
    let mut metrics = Metrics::new();
    metrics.insert("teleport.time_ms".into(), result.time_ms);
    metrics.insert("teleport.near_time_ms".into(), result.near_time_ms);
    metrics.insert("teleport.frames".into(), result.frames as f64);
    metrics.insert(
        "teleport.coverage".into(),
        coverage::<SineWorld>(&mut app, &wanted_offsets()),
    );
    frame_metrics("teleport", &result.frame_times, &mut metrics);
    metrics
}

fn scenario_idle() -> Metrics {
    let mut app = build_app(SineWorld::default());
    stream_in::<SineWorld>(&mut app);
    let times = timed_frames(&mut app, IDLE_FRAMES, |_| {});
    let mut metrics = Metrics::new();
    frame_metrics("idle", &times, &mut metrics);
    metrics
}

fn scenario_fly_through<C: VoxelWorldConfig<MaterialIndex = u8> + Default>(
    prefix: &str,
) -> Metrics {
    let mut app = build_app(C::default());
    stream_in::<C>(&mut app);
    app.insert_resource(Flight(Some(Instant::now())));
    let offsets = wanted_offsets();
    let mut coverage_sum = 0.0;
    let times = timed_frames(&mut app, FLY_FRAMES, |app| {
        coverage_sum += coverage::<C>(app, &offsets);
    });
    let mut metrics = Metrics::new();
    frame_metrics(prefix, &times, &mut metrics);
    metrics.insert(
        format!("{prefix}.coverage"),
        coverage_sum / FLY_FRAMES as f64,
    );
    metrics
}

/// Frames `islands_lod` times at rest, after its cold load.
const ISLANDS_REST_FRAMES: usize = 200;
/// Frames `islands_lod` times in flight, after its frames at rest.
const ISLANDS_FLY_FRAMES: usize = 400;
/// How far the camera of `islands_lod` flies along +x each frame, in voxels.
/// It is paced by frame rather than by wall-clock time, so that both builds
/// of an A/B fly the same path.
const ISLANDS_FLY_STEP: f32 = 3.0;
/// The wall-clock time of each frame of the flight of `islands_lod`. A frame
/// that takes less waits out the rest, as a game at a fixed frame rate does.
/// Both builds of an A/B then give the chunk tasks about the same time each
/// frame, and fall as far behind the camera. A build that fell further behind
/// would pass through other levels of detail on the way, and could settle
/// with other chunks where a level edge keeps either level.
const ISLANDS_FLY_FRAME: std::time::Duration = std::time::Duration::from_micros(33_333);
/// Frames `islands_lod` runs after its flight once no chunk changes, so that a
/// flood fill that catches up over several frames has caught up.
const ISLANDS_SETTLE_FRAMES: usize = 200;

/// Streams `IslandsLodWorld` from cold, leaves it at rest, then flies its
/// camera along +x, and times the frames of each phase. Last, it lets the
/// world settle where the flight ended.
///
/// The metrics of each phase go under a prefix of its own:
/// `islands_lod_stream` for the cold load, `islands_lod_rest`,
/// `islands_lod_fly` and `islands_lod_settled`. Each phase reports how many
/// chunks exist at its end, and the `chunk_digest` of their keys, so that two
/// builds can be checked to stream the same chunks. With `ISLANDS_LOD_KEYS`
/// set to a folder, each phase also writes the keys there, as
/// `<prefix>.txt`. A build with the `trace` feature also reports the time
/// spent in `stream_chunks` and in the plan of the streaming policy: see
/// `span_times`.
fn scenario_islands_lod() -> Metrics {
    type World = IslandsLodWorld;
    let mut app = build_app(World::default());
    app.insert_resource(ISLANDS_LOD_CAMERA);
    let mut metrics = Metrics::new();
    let end_of_phase = |app: &mut App, prefix: &str, metrics: &mut Metrics| {
        metrics.insert(format!("{prefix}.chunks"), chunk_count::<World>(app) as f64);
        metrics.insert(format!("{prefix}.chunk_digest"), chunk_digest::<World>(app));
        if let Some(folder) = std::env::var_os("ISLANDS_LOD_KEYS") {
            write_chunk_keys::<World>(
                app,
                &Path::new(&folder).join(format!("{prefix}.txt")),
            );
        }
    };

    let mut spans = SpanFrames::start();
    let streamed = stream_in::<World>(&mut app);
    spans.frame();
    let prefix = "islands_lod_stream";
    metrics.insert(format!("{prefix}.time_ms"), streamed.time_ms);
    metrics.insert(format!("{prefix}.frames"), streamed.frames as f64);
    end_of_phase(&mut app, prefix, &mut metrics);
    frame_metrics(prefix, &streamed.frame_times, &mut metrics);
    spans.add_totals(prefix, &mut metrics);

    let mut spans = SpanFrames::start();
    let times = timed_frames(&mut app, ISLANDS_REST_FRAMES, |_| spans.frame());
    let prefix = "islands_lod_rest";
    end_of_phase(&mut app, prefix, &mut metrics);
    frame_metrics(prefix, &times, &mut metrics);
    spans.add_metrics(prefix, &mut metrics);

    let mut spans = SpanFrames::start();
    let mut frame_end = Instant::now();
    let times = timed_frames(&mut app, ISLANDS_FLY_FRAMES, |app| {
        spans.frame();
        teleport_camera::<World>(app, Vec3::X * ISLANDS_FLY_STEP);
        frame_end += ISLANDS_FLY_FRAME;
        match frame_end.checked_duration_since(Instant::now()) {
            Some(rest) => std::thread::sleep(rest),
            None => frame_end = Instant::now(),
        }
    });
    let prefix = "islands_lod_fly";
    end_of_phase(&mut app, prefix, &mut metrics);
    frame_metrics(prefix, &times, &mut metrics);
    spans.add_metrics(prefix, &mut metrics);

    let settled = stream_in::<World>(&mut app);
    timed_frames(&mut app, ISLANDS_SETTLE_FRAMES, |_| {});
    let prefix = "islands_lod_settled";
    metrics.insert(format!("{prefix}.frames"), settled.frames as f64);
    end_of_phase(&mut app, prefix, &mut metrics);
    metrics
}

fn edits_published(app: &mut App, expected: WorldVoxel<u8>) -> bool {
    let mut state = SystemState::<VoxelWorld<SineWorld>>::new(app.world_mut());
    let voxel_world = state.get_mut(app.world_mut()).unwrap();
    storm_positions().all(|pos| {
        let (chunk_pos, _) = get_chunk_voxel_position(pos);
        voxel_world
            .get_chunk_data(ChunkKey::new(chunk_pos, 0))
            .and_then(|data| data.get_voxel_at_world_position(pos))
            == Some(expected)
    })
}

fn scenario_edit_storm() -> Metrics {
    let mut app = build_app(SineWorld::default());
    stream_in::<SineWorld>(&mut app);
    app.world_mut().resource_mut::<EditStorm>().active = true;
    let times = timed_frames(&mut app, STORM_FRAMES as usize, |_| {});
    let mut storm = app.world_mut().resource_mut::<EditStorm>();
    storm.active = false;
    let expected = storm_value(storm.tick);

    // Gate on wall-clock time: frames here are far shorter than in a rendering
    // app, so a frame count mostly reflects how fast the frame loop spins.
    let start = Instant::now();
    let mut frames_to_publish = MAX_FRAMES;
    for frame in 1..=MAX_FRAMES {
        app.update();
        if edits_published(&mut app, expected) {
            frames_to_publish = frame;
            break;
        }
    }
    let mut metrics = Metrics::new();
    frame_metrics("edit_storm", &times, &mut metrics);
    metrics.insert(
        "edit_storm.time_to_publish_ms".into(),
        start.elapsed().as_secs_f64() * 1000.0,
    );
    metrics.insert(
        "edit_storm.frames_to_publish".into(),
        frames_to_publish as f64,
    );
    metrics
}

/// Runs of `fragments`, each of which streams the reference scene twice.
#[cfg(feature = "dislodged_fragments")]
const FRAGMENT_RUNS: usize = 3;

/// The most frames `fragments` waits for a cut's check to land.
#[cfg(feature = "dislodged_fragments")]
const CUT_FRAME_CAP: u32 = 600;

/// Frames in a row with no change to a world's fragment counters, once a
/// check has finished, after which `fragments` takes its checks to have
/// landed.
#[cfg(feature = "dislodged_fragments")]
const QUIET_CHECK_FRAMES: u32 = 10;

/// The threshold of `fragments`: the most voxels a check of a dig that cuts
/// nothing may visit on average, about 20% above its first run. The digs
/// and the order a check floods in are fixed, so machine load doesn't move
/// it.
#[cfg(feature = "dislodged_fragments")]
const FRAGMENT_DIG_VISITED_PER_CHECK: f64 = 22.0;

/// Every dislodged fragment received so far, as its box's lowest corner,
/// its box's highest corner, exclusive, and its voxel count.
#[cfg(feature = "dislodged_fragments")]
#[derive(Resource, Default)]
struct Dislodged(Vec<(IVec3, IVec3, u32)>);

#[cfg(feature = "dislodged_fragments")]
fn record_dislodged<C: VoxelWorldConfig>(
    mut dislodged: ResMut<Dislodged>,
    mut messages: MessageReader<FragmentDislodged<C>>,
) {
    dislodged.0.extend(
        messages
            .read()
            .map(|fragment| (fragment.min, fragment.max, fragment.voxel_count)),
    );
}

/// An app of `world`, recording the fragments it reports, streamed in
/// around `FRAGMENT_CAMERA`.
#[cfg(feature = "dislodged_fragments")]
fn fragments_app(world: FragmentWorld) -> App {
    let mut app = build_app(world);
    app.insert_resource(FRAGMENT_CAMERA)
        .init_resource::<Dislodged>()
        .add_systems(Update, record_dislodged::<FragmentWorld>);
    #[cfg(feature = "sub_grids")]
    app.init_resource::<FragmentLifts>()
        .add_systems(Update, record_fragment_lifts::<FragmentWorld>);
    stream_in::<FragmentWorld>(&mut app);
    app
}

/// The fragment counters of `app`'s world, all zero in a world that
/// doesn't detect dislodged fragments.
#[cfg(feature = "dislodged_fragments")]
fn fragment_counters(app: &App) -> bevy_voxel_world::grid_bench::FragmentStats {
    bevy_voxel_world::grid_bench::fragment_stats::<FragmentWorld>(app.world())
        .unwrap_or_default()
}

/// What the counters counted from `before` to `after`.
#[cfg(feature = "dislodged_fragments")]
fn counted_since(
    after: bevy_voxel_world::grid_bench::FragmentStats,
    before: bevy_voxel_world::grid_bench::FragmentStats,
) -> bevy_voxel_world::grid_bench::FragmentStats {
    bevy_voxel_world::grid_bench::FragmentStats {
        checks: after.checks - before.checks,
        voxels_visited: after.voxels_visited - before.voxels_visited,
        reruns: after.reruns - before.reruns,
        task_micros: after.task_micros - before.task_micros,
    }
}

/// Sets the voxels at `positions` to air, to commit in the next frame.
#[cfg(feature = "dislodged_fragments")]
fn dig_voxels(app: &mut App, positions: &[IVec3]) {
    let mut state = SystemState::<VoxelWorld<FragmentWorld>>::new(app.world_mut());
    let mut voxel_world = state.get_mut(app.world_mut()).unwrap();
    for position in positions {
        voxel_world.set_voxel(*position, WorldVoxel::Air);
    }
}

/// Runs frames until the fragment counters have not changed for
/// `QUIET_CHECK_FRAMES` in a row, or for at most `CUT_FRAME_CAP` frames.
#[cfg(feature = "dislodged_fragments")]
fn settle_fragment_checks(app: &mut App) {
    let mut last = fragment_counters(app);
    let mut quiet = 0;
    for _ in 0..CUT_FRAME_CAP {
        app.update();
        let now = fragment_counters(app);
        quiet = if now == last { quiet + 1 } else { 0 };
        last = now;
        if quiet >= QUIET_CHECK_FRAMES {
            return;
        }
    }
}

/// Part 1 of `fragments`: digs at `digs`, one a frame, then waits for the
/// checks to land. Reports, as `name`, the frames' metrics, the checks run,
/// the voxels visited and task µs per check, the reruns, and how many digs
/// wrote a `FragmentDislodged` within a voxel of the fragment's box.
#[cfg(feature = "dislodged_fragments")]
fn fragment_digs(app: &mut App, name: &str, digs: &[IVec3], metrics: &mut Metrics) {
    let before = fragment_counters(app);
    let seen = app.world().resource::<Dislodged>().0.len();
    dig_voxels(app, &digs[..1]);
    let mut next = 1;
    let times = timed_frames(app, digs.len(), |app| {
        if let Some(position) = digs.get(next) {
            dig_voxels(app, &[*position]);
            next += 1;
        }
    });
    settle_fragment_checks(app);
    let counted = counted_since(fragment_counters(app), before);
    let written = &app.world().resource::<Dislodged>().0[seen..];
    let dislodging = digs
        .iter()
        .filter(|dig| {
            written.iter().any(|(min, max, _)| {
                dig.cmpge(*min - 1).all() && dig.cmplt(*max + 1).all()
            })
        })
        .count();

    frame_metrics(name, &times, metrics);
    let checks = counted.checks.max(1) as f64;
    let mut put = |metric: &str, value: f64| {
        metrics.insert(format!("{name}.{metric}"), value);
    };
    put("checks", counted.checks as f64);
    put("reruns", counted.reruns as f64);
    put(
        "voxels_visited_per_check",
        counted.voxels_visited as f64 / checks,
    );
    put("task_us_per_check", counted.task_micros as f64 / checks);
    put("dislodging_digs", dislodging as f64);
}

/// What one cut of `fragments` did.
#[cfg(feature = "dislodged_fragments")]
struct CutReport {
    /// Frames from the cut's frame to the one its check landed in.
    frames: u32,
    counted: bevy_voxel_world::grid_bench::FragmentStats,
    /// The voxel count of each fragment it reported.
    dislodged: Vec<u32>,
    /// Whether its check hadn't landed after `CUT_FRAME_CAP` frames.
    capped: bool,
}

/// Makes `cut` and runs frames until its check lands.
///
/// A check that reports a fragment has landed in the frame the report
/// arrives. One that reports none is taken to have landed in the frame
/// after the counters last changed, once they show it finished and stay
/// unchanged for `QUIET_CHECK_FRAMES`.
#[cfg(feature = "dislodged_fragments")]
fn fragment_cut(app: &mut App, cut: &fragment_sites::Cut) -> CutReport {
    fragment_cut_by(app, |app| dig_voxels(app, &cut.dug))
}

/// Cuts with `dig`, which sets voxels to commit in the next frame, and runs
/// frames until the cut's check lands, as [`fragment_cut`] does.
#[cfg(feature = "dislodged_fragments")]
fn fragment_cut_by(app: &mut App, dig: impl FnOnce(&mut App)) -> CutReport {
    let before = fragment_counters(app);
    let seen = app.world().resource::<Dislodged>().0.len();
    dig(app);
    let mut last = before;
    let mut changed_at = 0;
    for frame in 1..=CUT_FRAME_CAP {
        app.update();
        let now = fragment_counters(app);
        let written = &app.world().resource::<Dislodged>().0[seen..];
        if !written.is_empty() {
            return CutReport {
                frames: frame,
                counted: counted_since(now, before),
                dislodged: written.iter().map(|(_, _, count)| *count).collect(),
                capped: false,
            };
        }
        if now != last {
            last = now;
            changed_at = frame;
        }
        let finished = now.voxels_visited > before.voxels_visited;
        if finished && frame - changed_at >= QUIET_CHECK_FRAMES {
            return CutReport {
                frames: changed_at + 1,
                counted: counted_since(now, before),
                dislodged: Vec::new(),
                capped: false,
            };
        }
    }
    CutReport {
        frames: CUT_FRAME_CAP,
        counted: counted_since(fragment_counters(app), before),
        dislodged: Vec::new(),
        capped: true,
    }
}

/// Part 2 of `fragments`: makes each cut of `sites` in turn, waiting for its
/// check to land, then the limit cut. Reports each cut as `cut_NN` and their
/// sum as `cuts`: frames to land, the check's task µs, voxels visited and
/// reruns, and the voxels dislodged. `cuts_without_report` counts the cuts
/// that wrote no `FragmentDislodged`, and `limit_cut` reports the same as a
/// cut. Returns how many cuts were capped.
#[cfg(feature = "dislodged_fragments")]
fn fragment_cuts(
    app: &mut App,
    prefix: &str,
    sites: &fragment_sites::Sites,
    metrics: &mut Metrics,
) -> usize {
    let mut put = |name: &str, report: &CutReport| {
        let mut put = |metric: &str, value: f64| {
            metrics.insert(format!("{prefix}.{name}.{metric}"), value);
        };
        put("frames", report.frames as f64);
        put("task_us", report.counted.task_micros as f64);
        put("voxels_visited", report.counted.voxels_visited as f64);
        put("reruns", report.counted.reruns as f64);
        put(
            "dislodged_voxels",
            report.dislodged.iter().sum::<u32>() as f64,
        );
    };
    let mut total = CutReport {
        frames: 0,
        counted: default(),
        dislodged: Vec::new(),
        capped: false,
    };
    let mut without_report = 0;
    let mut capped = 0;
    for (i, cut) in sites.cuts.iter().enumerate() {
        let report = fragment_cut(app, cut);
        if report.dislodged != [cut.piece] {
            eprintln!(
                "{prefix}: the cut at {} dislodged {:?} voxels, not its piece of {}",
                cut.min, report.dislodged, cut.piece
            );
        }
        put(&format!("cut_{:02}", i + 1), &report);
        without_report += report.dislodged.is_empty() as usize;
        capped += report.capped as usize;
        total.frames += report.frames;
        total.counted.task_micros += report.counted.task_micros;
        total.counted.voxels_visited += report.counted.voxels_visited;
        total.counted.reruns += report.counted.reruns;
        total.dislodged.extend(report.dislodged);
    }
    put("cuts", &total);
    let limit = fragment_cut(app, &sites.limit_cut);
    if !limit.dislodged.is_empty() {
        eprintln!(
            "{prefix}: the limit cut dislodged {:?} voxels",
            limit.dislodged
        );
    }
    put("limit_cut", &limit);
    capped += limit.capped as usize;
    metrics.insert(
        format!("{prefix}.cuts_without_report"),
        without_report as f64,
    );
    capped
}

/// The sub-grid each `FragmentDislodged` received so far was lifted into,
/// in the order they arrived, and the sub-grid of each `Lifted`.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
#[derive(Resource, Default)]
struct FragmentLifts {
    lifted: Vec<Option<Entity>>,
    landed: Vec<Entity>,
}

#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
fn record_fragment_lifts<C: VoxelWorldConfig>(
    mut lifts: ResMut<FragmentLifts>,
    mut dislodged: MessageReader<FragmentDislodged<C>>,
    mut landed: MessageReader<Lifted<C>>,
) {
    let lifts = &mut *lifts;
    lifts
        .lifted
        .extend(dislodged.read().map(|fragment| fragment.lifted));
    lifts
        .landed
        .extend(landed.read().map(|lifted| lifted.sub_grid));
}

/// What one cut of `fragments` made with auto-lift on did.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
struct LiftCutReport {
    /// Frames from the cut's frame to the one its check landed in.
    frames_to_report: u32,
    /// Frames from the cut's frame to the one the handover of the lifts of
    /// its fragments landed in.
    frames: u32,
    /// The voxel count of each fragment it reported.
    dislodged: Vec<u32>,
    /// Whether each fragment it reported was lifted and its `Lifted`
    /// arrived.
    landed: bool,
    /// Whether that hadn't happened after `CUT_FRAME_CAP` frames.
    capped: bool,
}

/// Makes `cut` in a world that lifts each fragment, and runs frames until
/// the fragments it reports have all been lifted and their `Lifted` has
/// arrived.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
fn fragment_lift_cut(app: &mut App, cut: &fragment_sites::Cut) -> LiftCutReport {
    let seen = app.world().resource::<Dislodged>().0.len();
    let seen_lifts = app.world().resource::<FragmentLifts>().lifted.len();
    dig_voxels(app, &cut.dug);
    let mut report = LiftCutReport {
        frames_to_report: CUT_FRAME_CAP,
        frames: CUT_FRAME_CAP,
        dislodged: Vec::new(),
        landed: false,
        capped: true,
    };
    for frame in 1..=CUT_FRAME_CAP {
        app.update();
        let written = &app.world().resource::<Dislodged>().0[seen..];
        if written.is_empty() {
            continue;
        }
        if report.dislodged.is_empty() {
            report.frames_to_report = frame;
            report.dislodged = written.iter().map(|(_, _, count)| *count).collect();
        }
        let lifts = app.world().resource::<FragmentLifts>();
        let lifted = &lifts.lifted[seen_lifts..];
        let landed = lifted
            .iter()
            .all(|sub_grid| sub_grid.is_some_and(|s| lifts.landed.contains(&s)));
        if landed || lifted.contains(&None) {
            report.frames = frame;
            report.landed = landed;
            report.capped = false;
            break;
        }
    }
    report
}

/// Part 3 of `fragments`, with `sub_grids`: sets the voxels part 2's cuts
/// dug back to what they were, turns `auto_lift` on, and makes the same
/// cuts again, one at a time. Reports each as `lift_cut_NN`, and their sum
/// as `lift_cuts`: frames to the `FragmentDislodged`, frames to its lift's
/// handover landing and the voxels dislodged, with the handovers that
/// landed and their chunks per handover. `lifts_without_landing` counts the
/// cuts whose fragments weren't all lifted, or whose `Lifted` never came.
/// Turns `auto_lift` off again after. Returns how many cuts were capped.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
fn fragment_lift_cuts(
    app: &mut App,
    prefix: &str,
    sites: &fragment_sites::Sites,
    metrics: &mut Metrics,
) -> usize {
    {
        let mut state = SystemState::<VoxelWorld<FragmentWorld>>::new(app.world_mut());
        let mut voxel_world = state.get_mut(app.world_mut()).unwrap();
        for position in sites.cuts.iter().flat_map(|cut| &cut.dug) {
            voxel_world.set_voxel(*position, WorldVoxel::Solid(1));
        }
    }
    settle_fragment_checks(app);
    app.world_mut().resource_mut::<FragmentWorld>().auto_lift = true;

    let handovers = |app: &App| {
        bevy_voxel_world::grid_bench::handover_stats::<FragmentWorld>(app.world())
            .unwrap_or_default()
    };
    let before = handovers(app);
    let mut put = |name: &str, metric: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}.{metric}"), value);
    };
    let (mut frames_to_report, mut frames, mut dislodged) = (0, 0, 0);
    let (mut without_landing, mut capped) = (0, 0);
    for (i, cut) in sites.cuts.iter().enumerate() {
        let report = fragment_lift_cut(app, cut);
        if report.dislodged != [cut.piece] {
            eprintln!(
                "{prefix}: the lifted cut at {} dislodged {:?} voxels, not its piece of {}",
                cut.min, report.dislodged, cut.piece
            );
        }
        let name = format!("lift_cut_{:02}", i + 1);
        let voxels = report.dislodged.iter().sum::<u32>();
        put(&name, "frames_to_report", report.frames_to_report as f64);
        put(&name, "frames", report.frames as f64);
        put(&name, "dislodged_voxels", voxels as f64);
        frames_to_report += report.frames_to_report;
        frames += report.frames;
        dislodged += voxels;
        without_landing += !report.landed as usize;
        capped += report.capped as usize;
    }
    let landed = handovers(app);
    let handovers = landed.handovers - before.handovers;
    let chunks = landed.chunks - before.chunks;
    put("lift_cuts", "frames_to_report", frames_to_report as f64);
    put("lift_cuts", "frames", frames as f64);
    put("lift_cuts", "dislodged_voxels", dislodged as f64);
    put("lift_cuts", "handovers", handovers as f64);
    put(
        "lift_cuts",
        "chunks_per_handover",
        chunks as f64 / handovers.max(1) as f64,
    );
    metrics.insert(
        format!("{prefix}.lifts_without_landing"),
        without_landing as f64,
    );

    app.world_mut().resource_mut::<FragmentWorld>().auto_lift = false;
    settle_fragment_checks(app);
    capped
}

/// Where part 4 of `fragments` spawns the vehicle hull: in the air above
/// the reference scene, near `FRAGMENT_CAMERA`.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
const FRAGMENT_HULL_AT: Vec3 = Vec3::new(-48.0, 200.0, 200.0);

/// The plane of air part 4 of `fragments` cuts the hull with, at this z in
/// the hull's sub-grid: across the envelope, ahead of the gondola.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
const HULL_CUT_Z: i32 = 64;

/// Part 4 of `fragments`, with `sub_grids`: builds the vehicle hull in a
/// sub-grid of the world, lets its chunks settle, and cuts it in two with a
/// plane of air across a whole cross-section of the box holding it, at
/// `HULL_CUT_Z`. A sub-grid is checked with no limit, so the check floods
/// until the smaller half runs out. Reports `hull_cut` as part 2 reports a
/// cut, with the hull's solid voxels. Returns whether the cut was capped.
#[cfg(all(feature = "dislodged_fragments", feature = "sub_grids"))]
fn fragment_hull_cut(app: &mut App, prefix: &str, metrics: &mut Metrics) -> usize {
    let (hull, built) = spawn_hull::<FragmentWorld>(
        app,
        Transform::from_translation(FRAGMENT_HULL_AT),
        |position| vehicle_hull::hull_voxel(position, None),
    );
    let ready = settle_hull::<FragmentWorld>(app, hull);
    if ready != built.chunks.len() {
        eprintln!(
            "{prefix}: {ready} hull chunks are Ready, but the hull should have {}",
            built.chunks.len()
        );
    }
    settle_fragment_checks(app);
    let (min, max) = (vehicle_hull::MIN, vehicle_hull::MAX);
    let mut piece = 0;
    for z in min.z..HULL_CUT_Z {
        for y in min.y..max.y {
            for x in min.x..max.x {
                piece +=
                    vehicle_hull::hull_voxel(IVec3::new(x, y, z), None).is_some() as u32;
            }
        }
    }

    let report = fragment_cut_by(app, |app| {
        let mut state = SystemState::<VoxelWorld<FragmentWorld>>::new(app.world_mut());
        let mut voxel_world = state.get_mut(app.world_mut()).unwrap();
        voxel_world
            .grid_mut(Grid::SubGrid(hull))
            .unwrap()
            .set_voxels_in(min.with_z(HULL_CUT_Z), max.with_z(HULL_CUT_Z + 1), |_| {
                Some(WorldVoxel::Air)
            });
    });
    if report.dislodged != [piece] {
        eprintln!(
            "{prefix}: the hull cut dislodged {:?} voxels, not its smaller half of {piece}",
            report.dislodged
        );
    }
    let mut put = |metric: &str, value: f64| {
        metrics.insert(format!("{prefix}.hull_cut.{metric}"), value);
    };
    put("solid_voxels", built.solid_voxels as f64);
    put("frames", report.frames as f64);
    put("task_us", report.counted.task_micros as f64);
    put("voxels_visited", report.counted.voxels_visited as f64);
    put("reruns", report.counted.reruns as f64);
    put(
        "dislodged_voxels",
        report.dislodged.iter().sum::<u32>() as f64,
    );
    report.capped as usize
}

/// What detecting dislodged fragments costs in the light reference scene,
/// unlit, in a world that detects them with the default settings and only
/// reports them. `fragment_sites` finds where it digs and cuts.
///
/// 1. 200 digs that cut nothing, into slopes and cave walls, one a frame.
///    `digs` reports their frames, the checks run, voxels visited and task
///    µs per check, reruns, and the digs that wrote a `FragmentDislodged`.
///    `digs_not_opted_in` reports the same digs in a fresh app of the same
///    world not opted in, and `RATIO_LINES` prints the frame time of one
///    against the other.
/// 2. A dozen cuts, each around a piece of a few hundred to a few thousand
///    voxels with air under it, as in a cave ceiling, an overhang or an
///    arch, then a cut around more voxels than a check floods by default;
///    see `fragment_cuts`.
/// 3. With `sub_grids`, the same dozen cuts again with auto-lift on, in the
///    same app, timed to their lifts' handovers landing; see
///    `fragment_lift_cuts`.
/// 4. With `sub_grids`, the `vehicle` hull built in a sub-grid and cut in
///    two, which a check floods with no limit; see `fragment_hull_cut`.
///
/// Threshold, checked here and reported as `gate_failures`: voxels visited
/// per check in `digs` at most `FRAGMENT_DIG_VISITED_PER_CHECK`. A cut whose
/// check, or whose lifts' handover, hasn't landed within `CUT_FRAME_CAP`
/// frames also counts. Timings have no threshold.
#[cfg(feature = "dislodged_fragments")]
fn scenario_fragments() -> Metrics {
    let prefix = "fragments";
    let sites = fragment_sites();
    let mut metrics = Metrics::new();

    let mut app = fragments_app(FragmentWorld {
        detect: true,
        #[cfg(feature = "sub_grids")]
        auto_lift: false,
    });
    fragment_digs(
        &mut app,
        &format!("{prefix}.digs"),
        &sites.digs,
        &mut metrics,
    );
    #[allow(unused_mut)]
    let mut capped = fragment_cuts(&mut app, prefix, sites, &mut metrics);
    #[cfg(feature = "sub_grids")]
    {
        capped += fragment_lift_cuts(&mut app, prefix, sites, &mut metrics);
        capped += fragment_hull_cut(&mut app, prefix, &mut metrics);
    }
    drop(app);

    let mut app = fragments_app(FragmentWorld::default());
    fragment_digs(
        &mut app,
        &format!("{prefix}.digs_not_opted_in"),
        &sites.digs,
        &mut metrics,
    );
    drop(app);

    let visited = metrics[&format!("{prefix}.digs.voxels_visited_per_check")];
    let mut failures = capped;
    if visited > FRAGMENT_DIG_VISITED_PER_CHECK {
        eprintln!(
            "{prefix}: voxels visited per check {visited} > {FRAGMENT_DIG_VISITED_PER_CHECK}"
        );
        failures += 1;
    }
    if capped > 0 {
        eprintln!("{prefix}: {capped} cuts didn't land within {CUT_FRAME_CAP} frames");
    }
    metrics.insert(format!("{prefix}.gate_failures"), failures as f64);
    metrics
}

/// Frames in each of `vehicle`'s phases: upright flight, tumbling, and
/// tumbling while edited. The flight is one lap of its circle.
#[cfg(feature = "sub_grids")]
const VEHICLE_PHASE_FRAMES: u32 = 600;

/// The centre of the circle the hull's centre flies around, high enough
/// above the sine terrain that the tumbling hull never reaches it.
#[cfg(feature = "sub_grids")]
const VEHICLE_ORBIT_CENTRE: Vec3 = Vec3::new(16.0, 220.0, 16.0);

#[cfg(feature = "sub_grids")]
const VEHICLE_ORBIT_RADIUS: f32 = 160.0;

/// How far the tumbling hull turns each frame about its x, y and z axes,
/// in radians.
#[cfg(feature = "sub_grids")]
const VEHICLE_TUMBLE_RATES: Vec3 = Vec3::new(0.011, 0.019, 0.027);

/// The first of the materials `vehicle` sets at the hull's edit sites, a
/// different one at each visit to a site. The hull uses none of them, so a
/// publish showing one can only come from its edit.
#[cfg(feature = "sub_grids")]
const VEHICLE_EDIT: u8 = 10;

/// The most frames `vehicle` runs after its edited phase, still tumbling,
/// for its last edits to publish.
#[cfg(feature = "sub_grids")]
const VEHICLE_DRAIN_FRAMES: u32 = 120;

/// The hull a scenario moves, and the frame of its motion.
#[cfg(feature = "sub_grids")]
#[derive(Resource, Default)]
struct VehicleMotion {
    hull: Option<Entity>,
    tumbling: bool,
    frame: u32,
}

/// The hull's transform at `frame` of its flight, or of its tumbling when
/// `tumbling`.
///
/// In flight the hull stays upright and circles `VEHICLE_ORBIT_CENTRE`,
/// facing along its path. Tumbling, it turns about its centre at the point
/// where the flight starts and ends.
#[cfg(feature = "sub_grids")]
fn vehicle_pose(tumbling: bool, frame: u32) -> Transform {
    let (centre, rotation) = if tumbling {
        let angles = VEHICLE_TUMBLE_RATES * frame as f32;
        (
            VEHICLE_ORBIT_CENTRE + VEHICLE_ORBIT_RADIUS * Vec3::X,
            Quat::from_euler(EulerRot::XYZ, angles.x, angles.y, angles.z),
        )
    } else {
        let angle = std::f32::consts::TAU * frame as f32 / VEHICLE_PHASE_FRAMES as f32;
        (
            VEHICLE_ORBIT_CENTRE
                + VEHICLE_ORBIT_RADIUS * Vec3::new(angle.cos(), 0.0, angle.sin()),
            Quat::from_rotation_y(-angle),
        )
    };
    Transform {
        translation: centre - rotation * vehicle_hull::CENTRE,
        rotation,
        scale: Vec3::ONE,
    }
}

/// Sets the hull's transform from the frame of its motion, then moves on a
/// frame. Driven per frame, not by wall-clock time, so every run shows the
/// same poses.
#[cfg(feature = "sub_grids")]
fn move_vehicle(
    mut motion: ResMut<VehicleMotion>,
    mut transforms: Query<&mut Transform>,
) {
    let Some(hull) = motion.hull else {
        return;
    };
    if let Ok(mut transform) = transforms.get_mut(hull) {
        *transform = vehicle_pose(motion.tumbling, motion.frame);
    }
    motion.frame += 1;
}

/// The chunk positions of the hull's chunks published since the scenario
/// last took them.
#[cfg(feature = "sub_grids")]
#[derive(Resource, Default)]
struct HullPublishes {
    hull: Option<Entity>,
    chunks: Vec<IVec3>,
}

#[cfg(feature = "sub_grids")]
fn record_hull_publishes<C: VoxelWorldConfig>(
    mut publishes: ResMut<HullPublishes>,
    mut messages: MessageReader<PublishMessage<C>>,
) {
    let Some(hull) = publishes.hull else {
        messages.read().for_each(drop);
        return;
    };
    let published: Vec<IVec3> = messages
        .read()
        .filter(|message| message.grid == Grid::SubGrid(hull))
        .map(|message| message.chunk_key.position)
        .collect();
    publishes.chunks.extend(published);
}

/// Spawns a sub-grid at `transform` and builds in it the vehicle hull whose
/// voxels `voxel` returns, as `vehicle_hull::build` builds it. Returns the
/// entity of the sub-grid and what the hull holds. The hull commits in the
/// next frame.
#[cfg(feature = "sub_grids")]
fn spawn_hull<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    transform: Transform,
    voxel: impl Fn(IVec3) -> Option<u8> + Copy + Send + Sync + 'static,
) -> (Entity, vehicle_hull::Hull) {
    use bevy::ecs::system::RunSystemOnce;
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<C>| {
            let hull = voxel_world.spawn_sub_grid(transform);
            let mut grid = voxel_world.grid_mut(Grid::SubGrid(hull)).unwrap();
            (hull, vehicle_hull::build(&mut grid, voxel))
        })
        .unwrap()
}

/// How many chunks the sub-grid `hull` has, and how many of them are Ready.
#[cfg(feature = "sub_grids")]
fn hull_chunks<C: VoxelWorldConfig>(app: &mut App, hull: Entity) -> (usize, usize) {
    let world = app.world_mut();
    let keys: Vec<ChunkKey> = world
        .query::<(&Chunk<C>, &ChildOf)>()
        .iter(world)
        .filter(|(_, parent)| parent.parent() == hull)
        .map(|(chunk, _)| chunk.key())
        .collect();
    let mut state = SystemState::<VoxelWorld<C>>::new(world);
    let voxel_world = state.get(world).unwrap();
    let grid = voxel_world.grid(Grid::SubGrid(hull)).unwrap();
    let ready = keys
        .iter()
        .filter(|key| grid.chunk_state(**key) == Some(ChunkStatus::Ready))
        .count();
    (keys.len(), ready)
}

/// Runs frames until every chunk of the sub-grid `hull` has been Ready for
/// `SETTLE_FRAMES` frames in a row, or for at most `MAX_FRAMES`, and
/// returns how many of its chunks are Ready.
#[cfg(feature = "sub_grids")]
fn settle_hull<C: VoxelWorldConfig>(app: &mut App, hull: Entity) -> usize {
    let mut settled = 0;
    for _ in 0..MAX_FRAMES {
        app.update();
        let (chunks, ready) = hull_chunks::<C>(app, hull);
        settled = if chunks > 0 && ready == chunks {
            settled + 1
        } else {
            0
        };
        if settled >= SETTLE_FRAMES {
            break;
        }
    }
    hull_chunks::<C>(app, hull).1
}

/// A voxel `vehicle` set in the hull that hasn't published yet.
#[cfg(feature = "sub_grids")]
struct PendingEdit {
    position: IVec3,
    voxel: WorldVoxel<u8>,
    set_at: Instant,
    frames: u32,
}

/// Adds what the vehicle scenarios need to an app of world `C`: the hull's
/// motion and the record of its chunks' publishes.
#[cfg(feature = "sub_grids")]
fn add_vehicle<C: VoxelWorldConfig>(app: &mut App) {
    app.init_resource::<VehicleMotion>()
        .init_resource::<HullPublishes>()
        .add_systems(Update, move_vehicle)
        .add_systems(Last, record_hull_publishes::<C>);
}

/// Builds the vehicle hull in a new sub-grid at the start of its flight. Runs
/// frames until the chunks of the hull are Ready, reports its solid voxels
/// and Ready chunks under `prefix`, and returns the entity of the sub-grid.
///
/// Prints a warning when the Ready chunks differ from the prediction of
/// `vehicle_hull`.
#[cfg(feature = "sub_grids")]
fn build_vehicle<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    prefix: &str,
    metrics: &mut Metrics,
) -> Entity {
    let (hull, built) = spawn_hull::<C>(app, vehicle_pose(false, 0), |position| {
        vehicle_hull::hull_voxel(position, None)
    });
    let ready = settle_hull::<C>(app, hull);
    if ready != built.chunks.len() {
        eprintln!(
            "{prefix}: {ready} hull chunks are Ready, but the hull should have {}",
            built.chunks.len()
        );
    }
    metrics.insert(format!("{prefix}.solid_voxels"), built.solid_voxels as f64);
    metrics.insert(format!("{prefix}.ready_chunks"), ready as f64);
    hull
}

/// Starts the motion of `hull` from its first frame, in flight or
/// tumbling. With no hull, the hull stays where it is.
#[cfg(feature = "sub_grids")]
fn set_motion(app: &mut App, hull: Option<Entity>, tumbling: bool) {
    *app.world_mut().resource_mut::<VehicleMotion>() = VehicleMotion {
        hull,
        tumbling,
        frame: 0,
    };
}

/// Edits the sub-grid `hull` every frame for `VEHICLE_PHASE_FRAMES` frames
/// while it keeps its motion, and reports under `name` the frames' metrics
/// and how long the edits took to publish. Calls `after` after each frame,
/// outside the frame's time.
///
/// The edits visit `vehicle_hull::edit_sites`, one in each hull chunk, in
/// turn, setting a material from `VEHICLE_EDIT` up on even frames and
/// digging on odd ones, so each site alternates between the two. An edit
/// has published on the first frame its chunk's `ChunkPublished` arrives
/// with data holding it or a later edit at its site: a chunk task that
/// starts after several edits publishes them all at once. A dug site reads
/// air whichever dig it shows, so air counts as the earliest dig waiting.
///
/// Reports the median and worst frames and time from setting an edit to its
/// publish. An edit that hasn't published `VEHICLE_DRAIN_FRAMES` after the
/// phase, which keeps the motion with no edits, counts as unpublished.
#[cfg(feature = "sub_grids")]
fn edit_vehicle_every_frame<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    hull: Entity,
    name: &str,
    metrics: &mut Metrics,
    mut after: impl FnMut(&mut App),
) {
    let sites = vehicle_hull::edit_sites();
    let site_in_chunk: HashMap<IVec3, IVec3> = sites
        .iter()
        .map(|site| (vehicle_hull::chunk_of(*site), *site))
        .collect();
    *app.world_mut().resource_mut::<HullPublishes>() = HullPublishes {
        hull: Some(hull),
        chunks: Vec::new(),
    };
    let mut state = SystemState::<VoxelWorld<C>>::new(app.world_mut());
    let mut pending: Vec<PendingEdit> = Vec::new();
    let mut frames_to_publish = Vec::new();
    let mut times_to_publish = Vec::new();
    let mut times = Vec::new();
    for frame in 0..VEHICLE_PHASE_FRAMES + VEHICLE_DRAIN_FRAMES {
        if frame < VEHICLE_PHASE_FRAMES {
            let position = sites[frame as usize % sites.len()];
            let visit = frame as usize / sites.len();
            let voxel = if frame % 2 == 0 {
                WorldVoxel::Solid(VEHICLE_EDIT + (visit % 200) as u8)
            } else {
                WorldVoxel::Air
            };
            let mut voxel_world = state.get_mut(app.world_mut()).unwrap();
            voxel_world
                .grid_mut(Grid::SubGrid(hull))
                .unwrap()
                .set_voxel(position, voxel);
            state.apply(app.world_mut());
            pending.push(PendingEdit {
                position,
                voxel,
                set_at: Instant::now(),
                frames: 0,
            });
        } else if pending.is_empty() {
            break;
        }

        let start = Instant::now();
        app.update();
        if frame < VEHICLE_PHASE_FRAMES {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        after(app);

        let mut published =
            std::mem::take(&mut app.world_mut().resource_mut::<HullPublishes>().chunks);
        published.sort_by_key(|chunk| chunk.to_array());
        published.dedup();
        let voxel_world = state.get(app.world()).unwrap();
        let grid = voxel_world.grid(Grid::SubGrid(hull)).unwrap();
        let mut landed = vec![false; pending.len()];
        for chunk in published {
            let Some(site) = site_in_chunk.get(&chunk) else {
                continue;
            };
            let Some(shown) = grid
                .get_chunk_data(ChunkKey::new(chunk, 0))
                .and_then(|data| data.get_voxel_at_world_position(*site))
            else {
                continue;
            };
            // The site's waiting edits, oldest first: the data holds the
            // first one that matches what it shows, and every one before.
            let waiting: Vec<usize> = (0..pending.len())
                .filter(|index| pending[*index].position == *site)
                .collect();
            if let Some(shown) = waiting
                .iter()
                .position(|index| pending[*index].voxel == shown)
            {
                for index in &waiting[..=shown] {
                    landed[*index] = true;
                }
            }
        }
        let mut landed = landed.into_iter();
        pending.retain_mut(|edit| {
            edit.frames += 1;
            let landed = landed.next().unwrap();
            if landed {
                frames_to_publish.push(edit.frames as f64);
                times_to_publish.push(edit.set_at.elapsed().as_secs_f64() * 1000.0);
            }
            !landed
        });
    }
    let unpublished = pending.len();

    frame_metrics(name, &times, metrics);
    metrics.insert(format!("{name}.edits"), VEHICLE_PHASE_FRAMES as f64);
    metrics.insert(format!("{name}.sites"), sites.len() as f64);
    metrics.insert(format!("{name}.unpublished_edits"), unpublished as f64);
    if frames_to_publish.is_empty() {
        eprintln!("{name}: no edit published");
        frames_to_publish.push(f64::INFINITY);
        times_to_publish.push(f64::INFINITY);
    }
    metrics.insert(
        format!("{name}.frames_to_publish"),
        percentile(&frames_to_publish, 0.5),
    );
    metrics.insert(
        format!("{name}.max_frames_to_publish"),
        percentile(&frames_to_publish, 1.0),
    );
    metrics.insert(
        format!("{name}.time_to_publish_ms"),
        percentile(&times_to_publish, 0.5),
    );
    metrics.insert(
        format!("{name}.max_time_to_publish_ms"),
        percentile(&times_to_publish, 1.0),
    );
}

/// A large, editable sub-grid that moves: the vehicle hull, built by voxel
/// edits before timing starts, flies upright for `VEHICLE_PHASE_FRAMES`
/// over the streamed sine world, tumbles on all three axes for as many, and
/// tumbles for as many again while one voxel of it is set or dug every
/// frame, as `edit_vehicle_every_frame` says. The camera stays still, so
/// the world's chunks stay put.
///
/// Reports the hull's solid voxels and its Ready level-0 chunks, frame
/// metrics for each phase, and the median and worst frames and time from
/// setting an edit to its publish. Timings have no threshold.
#[cfg(feature = "sub_grids")]
fn scenario_vehicle() -> Metrics {
    let prefix = "vehicle";
    let mut app = build_app(SineWorld::default());
    add_vehicle::<SineWorld>(&mut app);
    stream_in::<SineWorld>(&mut app);

    let mut metrics = Metrics::new();
    let hull = build_vehicle::<SineWorld>(&mut app, prefix, &mut metrics);

    set_motion(&mut app, Some(hull), false);
    let times = timed_frames(&mut app, VEHICLE_PHASE_FRAMES as usize, |_| {});
    frame_metrics(&format!("{prefix}.flight"), &times, &mut metrics);

    set_motion(&mut app, Some(hull), true);
    let times = timed_frames(&mut app, VEHICLE_PHASE_FRAMES as usize, |_| {});
    frame_metrics(&format!("{prefix}.tumble"), &times, &mut metrics);

    edit_vehicle_every_frame::<SineWorld>(
        &mut app,
        hull,
        &format!("{prefix}.edited"),
        &mut metrics,
        |_| {},
    );
    metrics
}

/// Frames `vehicle_lit` hovers before it flies.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
const VEHICLE_HOVER_FRAMES: u32 = 60;

/// The thresholds of `vehicle_lit`'s tag map counts, as (metric, the most it
/// may reach), each about 20% above its first run. The hull's path is the
/// same every run, so machine load moves them little.
///
/// The world air around the hull's path is open sky at one level, so it
/// needs no slot, and any slot it takes is over.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
const VEHICLE_TAG_MAP_GATES: [(&str, f64); 2] = [
    ("tumble.tag_entries_written_per_frame", 21.0),
    ("tumble.air_slots", 0.0),
];

/// Runs frames until light is settled and the tag map has written no entry
/// for `SETTLE_FRAMES` frames in a row, or for at most `MAX_FRAMES`.
///
/// `light_is_settled` doesn't wait for the tag map: the column answers of
/// hinted air it holds land from tasks of their own, and an answer that
/// changes its position's entry writes it.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn settle_tag_map<C: VoxelWorldConfig>(app: &mut App) {
    let written = |app: &App| {
        bevy_voxel_world::grid_bench::tag_map_stats::<C>(app.world())
            .map_or(0, |stats| stats.entries_written)
    };
    let mut quiet = 0;
    let mut last = written(app);
    for _ in 0..MAX_FRAMES {
        if quiet >= SETTLE_FRAMES && light_is_settled::<C>(app) {
            return;
        }
        app.update();
        let now = written(app);
        quiet = if now == last { quiet + 1 } else { 0 };
        last = now;
    }
    eprintln!("the tag map didn't settle in {MAX_FRAMES} frames");
}

/// Light work in a lit world over one frame or a span of frames, as
/// `LightWatch` records it.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
#[derive(Clone, Copy, Default)]
struct LightFrame {
    /// Whether `light_is_settled` held after the frame.
    settled: bool,
    /// Solves of every grid, in chunk tasks and relights.
    solves: u64,
    /// Relights of every grid started.
    relights: u64,
    /// Of those, the relights of sub-grid chunks.
    sub_grid_relights: u64,
    /// Sub-grid chunks solved in their chunk tasks.
    sub_grid_chunk_solves: u64,
    /// Whether a relight landed that changed the level or the light colour of a
    /// voxel, in the frame or in any frame of a span.
    changed: bool,
    /// Main thread spent landing light and starting relights, in
    /// microseconds: in a frame, or the most in any frame of a span.
    main_thread_us: f64,
    /// The positions the tag map held after the frame, or the most after any
    /// frame of a span. 0 before the world's first sub-grid.
    tag_entries: u64,
    /// Entries written into the tag map's texture, each entry of a full
    /// rewrite counting.
    tag_entries_written: u64,
    /// Times the tag map's whole texture was written.
    tag_full_rewrites: u64,
    /// Main thread spent on the tag map's upkeep, in microseconds.
    tag_upkeep_us: f64,
    /// Slots held by world chunks of air the tag map holds, after the frame,
    /// or the most after any frame of a span.
    air_slots: u64,
}

#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
impl LightFrame {
    /// The relights started for the world's own chunks.
    fn world_relights(&self) -> u64 {
        self.relights - self.sub_grid_relights
    }

    /// The sub-grid solves and relights started, each a light solve of a
    /// sub-grid chunk.
    fn sub_grid_work(&self) -> u64 {
        self.sub_grid_relights + self.sub_grid_chunk_solves
    }
}

/// The light work of a lit world `C`, frame by frame, in named phases.
///
/// A scenario starts each phase with `start` and calls `frame` after each
/// frame it runs, outside the frame's time. A phase runs from its start to
/// the next phase's. The counts come from `light_stats`, so work a chunk
/// task or relight task does off the main thread shows in the frame it
/// finished by.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
struct LightWatch<C> {
    frames: Vec<LightFrame>,
    /// Each phase's name and its first frame's index in `frames`.
    phases: Vec<(&'static str, usize)>,
    last: bevy_voxel_world::light_bench::LightStats,
    last_tag_map: bevy_voxel_world::grid_bench::TagMapStats,
    world: std::marker::PhantomData<C>,
}

#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
impl<C: VoxelWorldConfig> LightWatch<C> {
    fn new(app: &App) -> Self {
        Self {
            frames: Vec::new(),
            phases: Vec::new(),
            last: Self::stats(app),
            last_tag_map: Self::tag_map_stats(app),
            world: std::marker::PhantomData,
        }
    }

    fn stats(app: &App) -> bevy_voxel_world::light_bench::LightStats {
        bevy_voxel_world::light_bench::light_stats::<C>(app.world()).unwrap()
    }

    /// The tag map's stats, all 0 while the world has no tag map.
    fn tag_map_stats(app: &App) -> bevy_voxel_world::grid_bench::TagMapStats {
        bevy_voxel_world::grid_bench::tag_map_stats::<C>(app.world()).unwrap_or_default()
    }

    /// Starts the phase `name`, ending the one before.
    fn start(&mut self, name: &'static str) {
        self.phases.push((name, self.frames.len()));
    }

    /// Records the frame just run.
    fn frame(&mut self, app: &mut App) {
        let now = Self::stats(app);
        let last = self.last;
        let tag_map = Self::tag_map_stats(app);
        let last_tag_map = self.last_tag_map;
        self.frames.push(LightFrame {
            settled: light_is_settled::<C>(app),
            solves: now.solves - last.solves,
            relights: now.relights - last.relights,
            sub_grid_relights: now.sub_grid_relights - last.sub_grid_relights,
            sub_grid_chunk_solves: now.sub_grid_chunk_solves - last.sub_grid_chunk_solves,
            changed: now.landed_changing_levels > last.landed_changing_levels
                || now.landed_changing_colors > last.landed_changing_colors,
            main_thread_us: (now.main_thread_ms - last.main_thread_ms) * 1000.0,
            tag_entries: tag_map.entries,
            tag_entries_written: tag_map.entries_written - last_tag_map.entries_written,
            tag_full_rewrites: tag_map.full_rewrites - last_tag_map.full_rewrites,
            tag_upkeep_us: (tag_map.upkeep_micros - last_tag_map.upkeep_micros) as f64,
            air_slots: tag_map.air_slots,
        });
        self.last = now;
        self.last_tag_map = tag_map;
    }

    /// Runs and records frames until light is settled, or for at most
    /// `MAX_FRAMES`.
    fn settle(&mut self, app: &mut App) {
        for _ in 0..MAX_FRAMES {
            if light_is_settled::<C>(app) {
                return;
            }
            app.update();
            self.frame(app);
        }
        eprintln!("light didn't settle in {MAX_FRAMES} frames");
    }

    /// The index in `frames` of the phase `name`'s first frame, and of the
    /// next phase's.
    fn phase(&self, name: &str) -> (usize, usize) {
        let index = self
            .phases
            .iter()
            .position(|(phase, _)| *phase == name)
            .unwrap();
        let end = self
            .phases
            .get(index + 1)
            .map_or(self.frames.len(), |(_, first)| *first);
        (self.phases[index].1, end)
    }

    /// The light work of the frames from `first` up to `end`, exclusive.
    fn sum(&self, first: usize, end: usize) -> LightFrame {
        let frames = &self.frames[first..end];
        LightFrame {
            settled: frames.last().is_some_and(|frame| frame.settled),
            solves: frames.iter().map(|frame| frame.solves).sum(),
            relights: frames.iter().map(|frame| frame.relights).sum(),
            sub_grid_relights: frames.iter().map(|frame| frame.sub_grid_relights).sum(),
            sub_grid_chunk_solves: frames
                .iter()
                .map(|frame| frame.sub_grid_chunk_solves)
                .sum(),
            changed: frames.iter().any(|frame| frame.changed),
            main_thread_us: frames
                .iter()
                .map(|frame| frame.main_thread_us)
                .fold(0.0, f64::max),
            tag_entries: frames
                .iter()
                .map(|frame| frame.tag_entries)
                .max()
                .unwrap_or(0),
            tag_entries_written: frames
                .iter()
                .map(|frame| frame.tag_entries_written)
                .sum(),
            tag_full_rewrites: frames.iter().map(|frame| frame.tag_full_rewrites).sum(),
            tag_upkeep_us: frames.iter().map(|frame| frame.tag_upkeep_us).sum(),
            air_slots: frames
                .iter()
                .map(|frame| frame.air_slots)
                .max()
                .unwrap_or(0),
        }
    }

    /// The light work of the phase `name`.
    fn in_phase(&self, name: &str) -> LightFrame {
        let (first, end) = self.phase(name);
        self.sum(first, end)
    }

    /// The frames from the start of the phase `name` until light was
    /// settled, counting the frame it settled on, which may come in a later
    /// phase, and the light work of those frames. Light that never settled
    /// counts every frame recorded, with a warning.
    fn until_settled(&self, name: &str) -> (usize, LightFrame) {
        let (first, _) = self.phase(name);
        let end = match self.frames[first..].iter().position(|frame| frame.settled) {
            Some(settled) => first + settled + 1,
            None => {
                eprintln!("{name}: light didn't settle");
                self.frames.len()
            }
        };
        (end - first, self.sum(first, end))
    }

    /// Reports the phase `name`'s frames until light settled and their light
    /// work under `{prefix}.{name}`. Returns that light work.
    fn report_until_settled(
        &self,
        prefix: &str,
        name: &str,
        metrics: &mut Metrics,
    ) -> LightFrame {
        let (frames, work) = self.until_settled(name);
        let name = format!("{prefix}.{name}");
        metrics.insert(format!("{name}.frames_to_settled"), frames as f64);
        metrics.insert(format!("{name}.solves"), work.solves as f64);
        metrics.insert(format!("{name}.relights"), work.relights as f64);
        metrics.insert(
            format!("{name}.world_relights"),
            work.world_relights() as f64,
        );
        metrics.insert(
            format!("{name}.sub_grid_relights"),
            work.sub_grid_relights as f64,
        );
        metrics.insert(
            format!("{name}.sub_grid_chunk_solves"),
            work.sub_grid_chunk_solves as f64,
        );
        metrics.insert(format!("{name}.max_main_thread_us"), work.main_thread_us);
        work
    }

    /// Reports the sub-grid light work of the phase `name`, in which none
    /// should start, under `{prefix}.{name}`. Returns how much started.
    fn report_still(&self, prefix: &str, name: &str, metrics: &mut Metrics) -> u64 {
        let work = self.in_phase(name);
        let name = format!("{prefix}.{name}");
        metrics.insert(
            format!("{name}.sub_grid_relights"),
            work.sub_grid_relights as f64,
        );
        metrics.insert(
            format!("{name}.sub_grid_chunk_solves"),
            work.sub_grid_chunk_solves as f64,
        );
        metrics.insert(format!("{name}.max_main_thread_us"), work.main_thread_us);
        work.sub_grid_work()
    }

    /// The tag map's entries written per frame in the phase `name`, on
    /// average.
    fn tag_entries_written_per_frame(&self, name: &str) -> f64 {
        let (first, end) = self.phase(name);
        self.sum(first, end).tag_entries_written as f64 / (end - first).max(1) as f64
    }

    /// Reports what the tag map did in the phase `name` under
    /// `{prefix}.{name}`: the most entries it held after a frame, entries
    /// written per frame and full rewrites, upkeep per frame, and the most
    /// slots world chunks of air in it held after a frame. Returns the work
    /// of the phase.
    fn report_tag_map(
        &self,
        prefix: &str,
        name: &str,
        metrics: &mut Metrics,
    ) -> LightFrame {
        let (first, end) = self.phase(name);
        let work = self.sum(first, end);
        let frames = (end - first).max(1) as f64;
        let name = format!("{prefix}.{name}");
        metrics.insert(format!("{name}.tag_entries"), work.tag_entries as f64);
        metrics.insert(
            format!("{name}.tag_entries_written_per_frame"),
            work.tag_entries_written as f64 / frames,
        );
        metrics.insert(
            format!("{name}.tag_full_rewrites"),
            work.tag_full_rewrites as f64,
        );
        metrics.insert(
            format!("{name}.tag_upkeep_us_per_frame"),
            work.tag_upkeep_us / frames,
        );
        metrics.insert(format!("{name}.air_slots"), work.air_slots as f64);
        work
    }
}

#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
impl<C: VoxelWorldConfig> BurstWatch for LightWatch<C> {
    /// Lets light settle before every phase but `moving`, so each phase's
    /// light work is its own, and starts the phase. The pieces start moving
    /// right after the lift lands, as a game's would.
    fn phase(&mut self, app: &mut App, name: &'static str) {
        if name != "moving" {
            self.settle(app);
        }
        self.start(name);
    }

    fn frame(&mut self, app: &mut App) {
        LightWatch::frame(self, app);
    }
}

/// Returns the edits `vehicle_lit` makes to the hull one at a time, in order,
/// with frames paced at 60 a second. They are the edits of `edits_lit`, on
/// the hull: at each site, a block set on the surface and its undo, then the
/// surface voxel dug and its undo.
///
/// The sites are on the top of the envelope and the floor of the cabin, in
/// the middle of a chunk and against chunk faces. Each dig leaves the wall
/// under it closed, so the hull stays enclosed. `voxel` returns the voxels
/// of the hull as `vehicle_hull::build` built it, so the edits read the hull
/// as it is. The block set on the surface is of the material `placed`, or of
/// the surface material when `placed` is `None`.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn paced_hull_edits(
    voxel: impl Fn(IVec3) -> Option<u8>,
    placed: Option<u8>,
) -> Vec<(IVec3, WorldVoxel<u8>)> {
    let first_solid_down = |from: IVec3| {
        (0..=from.y)
            .map(|down| from - IVec3::Y * down)
            .find(|position| voxel(*position).is_some())
            .unwrap()
    };
    let top = vehicle_hull::MAX.y - 1;
    // The cabin's inside reaches up to y 34; x 44 misses the lamps.
    let cabin = 33;
    let surfaces = [
        first_solid_down(IVec3::new(48, top, 112)),
        first_solid_down(IVec3::new(31, top, 112)),
        first_solid_down(IVec3::new(48, top, 128)),
        first_solid_down(IVec3::new(44, cabin, 116)),
        first_solid_down(IVec3::new(44, cabin, 127)),
        first_solid_down(IVec3::new(44, cabin, 128)),
    ];
    let mut edits = Vec::new();
    for surface in surfaces {
        let material = voxel(surface).unwrap();
        let above = surface + IVec3::Y;
        edits.push((above, WorldVoxel::Solid(placed.unwrap_or(material))));
        edits.push((above, WorldVoxel::Air));
        edits.push((surface, WorldVoxel::Air));
        edits.push((surface, WorldVoxel::Solid(material)));
    }
    edits
}

/// The results of one run of a `vehicle_lit` row: its metrics, and the light
/// of each paced edit, which the row gates once its runs are summed up.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
struct VehicleLitRun {
    metrics: Metrics,
    edits: Vec<EditRun>,
}

/// Mesh assets modified since the scenario last read the count. While no
/// edit lands, the only meshes modified are blended meshes sorted again for
/// the camera: the first sort of a mesh copies it into a new asset instead.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
#[derive(Resource, Default)]
struct MeshRewrites(u64);

#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn count_mesh_rewrites(
    mut rewrites: ResMut<MeshRewrites>,
    mut events: MessageReader<AssetEvent<Mesh>>,
) {
    rewrites.0 += events
        .read()
        .filter(|event| matches!(event, AssetEvent::Modified { .. }))
        .count() as u64;
}

/// Builds the hull whose voxels `voxel` returns in a new sub-grid at the
/// start of its flight, in the lit world `C`, and runs frames until its
/// chunks are Ready and light is settled. Returns the entity of the
/// sub-grid.
///
/// It reports under `prefix`:
///
/// - `solid_voxels` and `ready_chunks`, as `build_vehicle` reports them.
/// - `hull_relit_ms`: the time from building the hull to the frame from
///   which its chunks stayed Ready and light stayed settled for
///   `SETTLE_FRAMES` frames.
/// - `build.solves`, `build.relights`, `build.sub_grid_relights`,
///   `build.sub_grid_chunk_solves` and `build.max_main_thread_us`: the light
///   work of the build, and the most main thread light took in one of its
///   frames.
/// - `visible_per_shown`: the relights of hull chunks beyond the first
///   relight of each, per Ready chunk. It bounds from above the frames in
///   which a chunk of the hull changed the light it shows after it first
///   showed light, which `lit_stream` reports under the same name.
///
/// The light of a new sub-grid chunk lands by relight, not from its chunk
/// task, so the change counts of `lit_stream` never see it arrive. That is
/// why `visible_per_shown` counts relights instead.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn build_lit_vehicle<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    prefix: &str,
    voxel: impl Fn(IVec3) -> Option<u8> + Copy + Send + Sync + 'static,
    metrics: &mut Metrics,
) -> Entity {
    let mut watch = LightWatch::<C>::new(app);
    watch.start("build");
    let start = Instant::now();
    let (hull, built) = spawn_hull::<C>(app, vehicle_pose(false, 0), voxel);
    let mut settled_from: Option<(u32, f64)> = None;
    for frame in 0..MAX_FRAMES {
        app.update();
        watch.frame(app);
        let (chunks, ready) = hull_chunks::<C>(app, hull);
        if chunks > 0 && ready == chunks && light_is_settled::<C>(app) {
            settled_from.get_or_insert((frame, start.elapsed().as_secs_f64() * 1000.0));
        } else {
            settled_from = None;
        }
        if settled_from.is_some_and(|(first, _)| frame - first >= SETTLE_FRAMES) {
            break;
        }
    }
    let relit_ms = settled_from.map_or_else(
        || {
            eprintln!("{prefix}: the hull didn't settle in {MAX_FRAMES} frames");
            f64::INFINITY
        },
        |(_, ms)| ms,
    );
    let ready = hull_chunks::<C>(app, hull).1;
    if ready != built.chunks.len() {
        eprintln!(
            "{prefix}: {ready} hull chunks are Ready, but the hull should have {}",
            built.chunks.len()
        );
    }

    let work = watch.in_phase("build");
    // Each chunk needs one relight to show its first light, and each relight
    // after that changes what the chunk shows in one frame at most.
    let shown = ready.max(1) as f64;
    let after_first = (work.sub_grid_relights as f64 - shown).max(0.0);
    let mut put = |name: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}"), value);
    };
    put("solid_voxels", built.solid_voxels as f64);
    put("ready_chunks", ready as f64);
    put("hull_relit_ms", relit_ms);
    put("build.solves", work.solves as f64);
    put("build.relights", work.relights as f64);
    put("build.sub_grid_relights", work.sub_grid_relights as f64);
    put(
        "build.sub_grid_chunk_solves",
        work.sub_grid_chunk_solves as f64,
    );
    put("build.max_main_thread_us", work.main_thread_us);
    put("visible_per_shown", after_first / shown);
    hull
}

/// Runs three rows of the vehicle hull, interleaved `runs` times so that
/// background load weighs on each alike:
///
/// - `vehicle_lit`, with white lamps;
/// - `vehicle_lit_3_colors`, where each lamp of the hull takes one of three
///   light colours by a hash of its position;
/// - `vehicle_glass`, with white lamps and the glass of
///   `vehicle_hull::glass_hull_voxel`, whose paced edits set coloured glass
///   on the surface.
///
/// The world itself holds no lamps. The runs of each row are summed up as
/// `run_repeatedly` sums the runs of a scenario. `vehicle_lit_run` makes
/// each run and checks its gates.
///
/// The paced edits gate on their runs summed up by `edit_medians`, reported
/// as `put_edits` reports them under `{row}.paced`. In white and in glass,
/// the last light change of each edit lands within `EDIT_FRAMES_GATE`
/// frames. In the coloured row, it lands within `EDIT_FRAMES_GATE` frames,
/// or within the frames of white for the same edit where those are more. In
/// every row, light takes at most `EDIT_MAIN_THREAD_GATE_US` of main thread
/// in any frame, as the median over the runs. Each edit that misses counts
/// once in the `gate_failures` of its row.
///
/// `vehicle_glass` also holds to `vehicle_lit` by `VEHICLE_GLASS_CAPS`, as a
/// translucent row holds to its opaque twin. Light takes at most
/// `EDIT_MAIN_THREAD_GATE_US` of main thread in a frame of each phase in
/// which the hull only moves, as the median over the runs. A frame of the
/// build passes that limit or `VEHICLE_GLASS_BUILD_MAIN_THREAD_CAP`.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn scenario_vehicle_lit_rows(runs: usize) -> Metrics {
    let (mut white, mut three, mut glass) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..runs {
        white.push(vehicle_lit_run::<1, false>("vehicle_lit"));
        three.push(vehicle_lit_run::<3, false>("vehicle_lit_3_colors"));
        glass.push(vehicle_lit_run::<1, true>("vehicle_glass"));
    }
    let mut metrics = Metrics::new();
    let white_edits = put_vehicle_lit("vehicle_lit", &white, None, &mut metrics);
    let limits: Vec<u32> = white_edits
        .iter()
        .map(|edit| edit.frames.max(EDIT_FRAMES_GATE))
        .collect();
    put_vehicle_lit("vehicle_lit_3_colors", &three, Some(&limits), &mut metrics);

    let (row, twin) = ("vehicle_glass", "vehicle_lit");
    put_vehicle_lit(row, &glass, None, &mut metrics);
    let runs_of = |runs: &[VehicleLitRun]| -> Vec<Metrics> {
        runs.iter().map(|run| run.metrics.clone()).collect()
    };
    let (glass, white) = (runs_of(&glass), runs_of(&white));
    twin_gates(&mut metrics, row, twin, &glass, &white, &VEHICLE_GLASS_CAPS);
    for phase in ["hover", "flight", "tumble"] {
        let name = format!("{phase}.max_main_thread_us");
        median_gate(&mut metrics, row, &name, EDIT_MAIN_THREAD_GATE_US);
    }

    // The relights of the whole hull land in one frame of the build, which
    // takes more than 1 ms of main thread in `vehicle_lit` too, so the build
    // also passes within its ratio to `vehicle_lit`, as coloured `caves`
    // passes within its ratio to white.
    let name = "build.max_main_thread_us";
    let key = format!("{row}.{name}");
    let ratios: Vec<f64> = glass
        .iter()
        .zip(&white)
        .map(|(glass, white)| glass[&key] / white[&format!("{twin}.{name}")])
        .collect();
    let ratio = percentile(&ratios, 0.5);
    metrics.insert(format!("{key}_to_opaque"), ratio);
    let (median, most) = (metrics[&key], VEHICLE_GLASS_BUILD_MAIN_THREAD_CAP);
    if median > EDIT_MAIN_THREAD_GATE_US && (ratio > most || ratio.is_nan()) {
        eprintln!(
            "{row}: {name} is {median:.0}, over {EDIT_MAIN_THREAD_GATE_US}, \
             and {ratio:.3} of {twin}, over {most}"
        );
        *metrics.entry(format!("{row}.gate_failures")).or_default() += 1.0;
    }
    metrics
}

/// The most the main thread of a frame of the build of `vehicle_glass` may
/// be as a ratio to `vehicle_lit`, the median of the ratios of each run,
/// where it is over `EDIT_MAIN_THREAD_GATE_US`.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
const VEHICLE_GLASS_BUILD_MAIN_THREAD_CAP: f64 = 1.4;

/// The caps of `vehicle_glass` to `vehicle_lit`: see `twin_gates`.
///
/// The relights of the edits every frame depend on how many edits a chunk
/// task or relight gathers before it starts, which varies with timing, so
/// their cap takes the margin of a time.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
const VEHICLE_GLASS_CAPS: TwinCaps = TwinCaps {
    counts: &[
        ("build.solves", 1.25),
        ("paced.mean_relights", 1.35),
        ("edited.relights", 1.15),
    ],
    times: &[("hull_relit_ms", 1.75)],
};

/// Puts the summary of the runs `runs` of a `vehicle_lit` row into `metrics`
/// under `prefix`. Their metrics are summed up as `run_repeatedly` sums them
/// up. The paced edits are put as `put_edits` puts them, gated by
/// `frame_limits`, which holds a limit for each edit, or by
/// `EDIT_FRAMES_GATE` when it isn't given. Returns the runs of each paced
/// edit summed up by `edit_medians`.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn put_vehicle_lit(
    prefix: &str,
    runs: &[VehicleLitRun],
    frame_limits: Option<&[u32]>,
    metrics: &mut Metrics,
) -> Vec<EditRun> {
    let samples: Vec<Metrics> = runs.iter().map(|run| run.metrics.clone()).collect();
    metrics.extend(summarise(&samples));
    let edits: Vec<Vec<EditRun>> = runs.iter().map(|run| run.edits.clone()).collect();
    let edits = edit_medians(&edits);
    let limits = frame_limits.map_or_else(
        || vec![EDIT_FRAMES_GATE; edits.len()],
        |limits| limits.to_vec(),
    );
    let missed = put_edits(&format!("{prefix}.paced"), &edits, Some(&limits), metrics);
    *metrics
        .entry(format!("{prefix}.gate_failures"))
        .or_default() += missed as f64;
    edits
}

/// Flies the vehicle hull, with lamps in its cabin, over the lit sine world,
/// for one run of a `vehicle_lit` row under `prefix`.
///
/// The lamps are white when `COLORS` is 1. With more, each lamp takes one of
/// that many light colours, as `lamp_material` picks. With `GLASS`, the hull
/// holds the glass of `vehicle_hull::glass_hull_voxel`, and its paced edits
/// set `vehicle_hull::DOOR_GLASS` on the surface. The hull is built by voxel
/// edits, as `build_lit_vehicle` builds and reports it, and its light and
/// tag map settle before timing starts: see `settle_tag_map`. It hovers for `VEHICLE_HOVER_FRAMES`, then flies and
/// tumbles as in `vehicle`. Still tumbling, it takes the edits of
/// `paced_hull_edits` one at a time, with frames paced at 60 a second as in
/// `edits_lit`, and then an edit every frame as in `vehicle`.
///
/// It reports:
///
/// - For each phase, its frame metrics, and what
///   `LightWatch::report_tag_map` reports: the entries of the tag map, the
///   entries written per frame, full rewrites, upkeep per frame, and the
///   slots that world chunks of air around the hull hold.
/// - For each phase with no edits, `mesh_rewrites_per_frame`: the blended
///   meshes sorted again per frame, as `MeshRewrites` counts them.
/// - For each phase with no edits, the sub-grid solves and relights it
///   started, and the most main thread light took in a frame.
/// - For the paced edits, their frames and time to publish, counting the
///   frame of the edit. Their light is returned as `EditRun`s, which count
///   the frames to the last light change as `run_edit` does.
/// - For the edits every frame, what `edit_vehicle_every_frame` reports, and
///   the relights and most main thread in a frame from the start of the phase
///   until light settled.
///
/// Gate, checked here and reported as `gate_failures`: no sub-grid solve or
/// relight starts while the hull hovers, flies or tumbles with no edit, and
/// no tag map entry is written while it hovers. Each solve, relight and entry
/// written counts once. While the hull tumbles, its entries written per frame
/// and the slots of the air chunks stay within `VEHICLE_TAG_MAP_GATES`, and
/// each one over counts once. With `GLASS`, the run ends with the
/// fresh-solve check and holds `GLASS_GATES`, as `glass_gates` checks them.
/// The paced edits gate once the runs of the row are summed up: see
/// `scenario_vehicle_lit_rows`. The edits every frame have no gate, and no
/// timing has a threshold.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn vehicle_lit_run<const COLORS: usize, const GLASS: bool>(
    prefix: &str,
) -> VehicleLitRun {
    type Lit<const N: usize, const G: bool> = LitBenchWorld<SINE, true, N, G>;
    let lamp: fn(IVec3) -> u8 = |position| lamp_material(position, COLORS);
    let voxel = move |position| {
        if GLASS {
            vehicle_hull::glass_hull_voxel(position, Some(lamp))
        } else {
            vehicle_hull::hull_voxel(position, Some(lamp))
        }
    };
    let mut app = build_app(Lit::<COLORS, GLASS>::default());
    add_vehicle::<Lit<COLORS, GLASS>>(&mut app);
    app.init_resource::<MeshRewrites>()
        .add_systems(Last, count_mesh_rewrites);
    stream_in::<Lit<COLORS, GLASS>>(&mut app);
    settle_light::<Lit<COLORS, GLASS>>(&mut app);

    let mut metrics = Metrics::new();
    let hull =
        build_lit_vehicle::<Lit<COLORS, GLASS>>(&mut app, prefix, voxel, &mut metrics);
    settle_light::<Lit<COLORS, GLASS>>(&mut app);
    settle_tag_map::<Lit<COLORS, GLASS>>(&mut app);
    let mut watch = LightWatch::<Lit<COLORS, GLASS>>::new(&app);

    let mut still = 0;
    for (name, motion, frames) in [
        ("hover", None, VEHICLE_HOVER_FRAMES),
        ("flight", Some(false), VEHICLE_PHASE_FRAMES),
        ("tumble", Some(true), VEHICLE_PHASE_FRAMES),
    ] {
        set_motion(&mut app, motion.map(|_| hull), motion == Some(true));
        watch.start(name);
        app.world_mut().resource_mut::<MeshRewrites>().0 = 0;
        let times = timed_frames(&mut app, frames as usize, |app| watch.frame(app));
        frame_metrics(&format!("{prefix}.{name}"), &times, &mut metrics);
        let rewrites = app.world().resource::<MeshRewrites>().0;
        metrics.insert(
            format!("{prefix}.{name}.mesh_rewrites_per_frame"),
            rewrites as f64 / frames as f64,
        );
        still += watch.report_still(prefix, name, &mut metrics);
        watch.report_tag_map(prefix, name, &mut metrics);
    }
    if still > 0 {
        eprintln!("{prefix}: {still} sub-grid solves and relights while the hull moved");
    }
    let hovered = watch.in_phase("hover").tag_entries_written;
    if hovered > 0 {
        eprintln!("{prefix}: {hovered} tag map entries written while the hull hovered");
    }
    let over: Vec<String> = VEHICLE_TAG_MAP_GATES
        .iter()
        .filter(|(name, most)| metrics[&format!("{prefix}.{name}")] > *most)
        .map(|(name, most)| format!("{name} > {most}"))
        .collect();
    if !over.is_empty() {
        eprintln!("{prefix}: missed its thresholds: {over:?}");
    }

    // Still tumbling.
    watch.start("paced");
    *app.world_mut().resource_mut::<HullPublishes>() = HullPublishes {
        hull: Some(hull),
        chunks: Vec::new(),
    };
    let mut state = SystemState::<VoxelWorld<Lit<COLORS, GLASS>>>::new(app.world_mut());
    let edits = paced_hull_edits(voxel, GLASS.then_some(vehicle_hull::DOOR_GLASS));
    let mut times = Vec::new();
    let mut runs = Vec::new();
    let mut frames_to_publish = Vec::new();
    let mut times_to_publish = Vec::new();
    let mut unpublished = 0;
    for (position, voxel) in &edits {
        let mut voxel_world = state.get_mut(app.world_mut()).unwrap();
        voxel_world
            .grid_mut(Grid::SubGrid(hull))
            .unwrap()
            .set_voxel(*position, *voxel);
        state.apply(app.world_mut());
        let set_at = Instant::now();
        let first = watch.frames.len();
        let chunk = vehicle_hull::chunk_of(*position);
        let mut changed = 0;
        let mut settled = None;
        let mut published = None;
        for frame in 1..=MAX_FRAMES {
            let start = Instant::now();
            app.update();
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            watch.frame(&mut app);
            let chunks = std::mem::take(
                &mut app.world_mut().resource_mut::<HullPublishes>().chunks,
            );
            if published.is_none() && chunks.contains(&chunk) {
                let voxel_world = state.get(app.world()).unwrap();
                let shown = voxel_world
                    .grid(Grid::SubGrid(hull))
                    .unwrap()
                    .get_chunk_data(ChunkKey::new(chunk, 0))
                    .and_then(|data| data.get_voxel_at_world_position(*position));
                if shown == Some(*voxel) {
                    published = Some((frame, set_at.elapsed().as_secs_f64() * 1000.0));
                }
            }
            let last = watch.frames.last().unwrap();
            if settled.is_none() && last.changed {
                changed = frame - 1;
            }
            if settled.is_none() && last.settled {
                settled = Some(frame - 1);
            }
            if settled.is_some() && published.is_some() {
                break;
            }
            std::thread::sleep(PACED_FRAME.saturating_sub(start.elapsed()));
        }
        // A frame's rest, as a game's frame would give the edit's frame.
        std::thread::sleep(PACED_FRAME);
        let work = watch.sum(first, watch.frames.len());
        runs.push(match settled {
            Some(settled) => EditRun {
                frames: changed,
                settled,
                main_thread_us: work.main_thread_us,
                main_thread_worst_run_us: work.main_thread_us,
                relights: work.relights,
            },
            None => {
                eprintln!("{prefix}: a paced edit's light didn't settle");
                EditRun {
                    frames: MAX_FRAMES,
                    settled: MAX_FRAMES,
                    main_thread_us: work.main_thread_us,
                    main_thread_worst_run_us: work.main_thread_us,
                    relights: work.relights,
                }
            }
        });
        match published {
            Some((frames, ms)) => {
                frames_to_publish.push(frames as f64);
                times_to_publish.push(ms);
            }
            None => unpublished += 1,
        }
    }
    let paced = format!("{prefix}.paced");
    frame_metrics(&paced, &times, &mut metrics);
    let max = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
    metrics.insert(format!("{paced}.unpublished_edits"), unpublished as f64);
    if frames_to_publish.is_empty() {
        frames_to_publish.push(f64::INFINITY);
        times_to_publish.push(f64::INFINITY);
    }
    metrics.insert(
        format!("{paced}.frames_to_publish"),
        percentile(&frames_to_publish, 0.5),
    );
    metrics.insert(
        format!("{paced}.max_frames_to_publish"),
        max(&frames_to_publish),
    );
    metrics.insert(
        format!("{paced}.time_to_publish_ms"),
        percentile(&times_to_publish, 0.5),
    );
    metrics.insert(
        format!("{paced}.max_time_to_publish_ms"),
        max(&times_to_publish),
    );
    watch.report_tag_map(prefix, "paced", &mut metrics);

    watch.start("edited");
    edit_vehicle_every_frame::<Lit<COLORS, GLASS>>(
        &mut app,
        hull,
        &format!("{prefix}.edited"),
        &mut metrics,
        |app| watch.frame(app),
    );
    watch.settle(&mut app);
    watch.report_until_settled(prefix, "edited", &mut metrics);
    watch.report_tag_map(prefix, "edited", &mut metrics);

    let failures = (still as usize + hovered as usize + over.len()) as f64;
    if GLASS {
        // `glass_gates` counts its own misses in `gate_failures`, so the
        // misses above are added after it.
        glass_gates::<Lit<COLORS, GLASS>>(&app, prefix, false, &mut metrics);
    }
    *metrics
        .entry(format!("{prefix}.gate_failures"))
        .or_default() += failures;
    VehicleLitRun {
        metrics,
        edits: runs,
    }
}

/// Frames `lift_burst`'s pieces move between their lift and their stamp.
#[cfg(feature = "sub_grids")]
const BURST_MOVE_FRAMES: u32 = 300;

/// How far a moving piece rises, in voxels, at the middle of its path.
#[cfg(feature = "sub_grids")]
const BURST_RISE: f32 = 24.0;

/// How far a moving piece turns, in radians, at the middle of its path.
#[cfg(feature = "sub_grids")]
const BURST_TURN: f32 = 0.6;

/// How far a piece ends its path from its start pose: turned by
/// `BURST_END_TURN` radians, about 3 degrees, and moved by
/// `BURST_END_DRIFT` voxels. The stamp snaps both away, so the piece lands
/// where it was lifted from.
#[cfg(feature = "sub_grids")]
const BURST_END_TURN: f32 = 0.05;
#[cfg(feature = "sub_grids")]
const BURST_END_DRIFT: Vec3 = Vec3::new(0.3, 0.2, -0.25);

/// The sub-grids whose `Lifted` and `Stamped` have arrived since a burst
/// phase started.
#[cfg(feature = "sub_grids")]
#[derive(Resource, Default)]
struct BurstLanded {
    lifted: Vec<Entity>,
    stamped: Vec<Entity>,
}

#[cfg(feature = "sub_grids")]
fn record_burst_landed<C: VoxelWorldConfig>(
    mut landed: ResMut<BurstLanded>,
    mut lifted: MessageReader<Lifted<C>>,
    mut stamped: MessageReader<Stamped<C>>,
) {
    landed
        .lifted
        .extend(lifted.read().map(|message| message.sub_grid));
    landed
        .stamped
        .extend(stamped.read().map(|message| message.sub_grid));
}

/// A piece lifted out of the world, as it was when its lift landed.
#[cfg(feature = "sub_grids")]
#[derive(Clone, Copy)]
struct LiftedPiece {
    sub_grid: Entity,
    /// The sub-grid's translation under the world's root when lifted.
    start: Vec3,
    /// The centre of the box holding the sub-grid's solid voxels, on its
    /// own grid, which the piece turns about.
    pivot: Vec3,
    /// The sub-grid's level-0 chunks.
    chunks: usize,
}

/// How a burst of lifts or stamps landed, from the frame of the calls to
/// the frame the last `Lifted` or `Stamped` arrived.
#[cfg(feature = "sub_grids")]
struct BurstLanding {
    frames: u32,
    time_ms: f64,
    worst_frame_ms: f64,
    /// Handovers that landed in the span, and the chunks they held.
    handovers: u64,
    chunks: u64,
    errors: usize,
}

#[cfg(feature = "sub_grids")]
impl BurstLanding {
    fn report(&self, prefix: &str, metrics: &mut Metrics) {
        metrics.insert(format!("{prefix}.frames"), self.frames as f64);
        metrics.insert(format!("{prefix}.time_ms"), self.time_ms);
        metrics.insert(format!("{prefix}.worst_frame_ms"), self.worst_frame_ms);
        metrics.insert(format!("{prefix}.handovers"), self.handovers as f64);
        metrics.insert(
            format!("{prefix}.chunks_per_handover"),
            if self.handovers == 0 {
                0.0
            } else {
                self.chunks as f64 / self.handovers as f64
            },
        );
        metrics.insert(format!("{prefix}.errors"), self.errors as f64);
    }
}

/// What a burst scenario watches beside what `lift_burst_metrics` times:
/// told as each phase starts, before its calls, and after each frame it
/// runs, outside the frame's time and the phase's.
///
/// The phases are `lift`, `moving`, `stamp`, `relift` and `despawn`.
#[cfg(feature = "sub_grids")]
trait BurstWatch {
    fn phase(&mut self, _app: &mut App, _name: &'static str) {}

    fn frame(&mut self, _app: &mut App) {}
}

/// Watches nothing.
#[cfg(feature = "sub_grids")]
impl BurstWatch for () {}

/// Runs `calls`, which returns how many sub-grids should land and how many
/// calls failed, then runs frames until `landed` counts that many, or for
/// at most `MAX_FRAMES`. The first frame's time includes the calls'.
#[cfg(feature = "sub_grids")]
fn land_burst<C: VoxelWorldConfig>(
    app: &mut App,
    calls: impl FnOnce(&mut App) -> (usize, usize),
    landed: impl Fn(&BurstLanded) -> usize,
    watch: &mut dyn BurstWatch,
) -> BurstLanding {
    let stats = |app: &App| {
        bevy_voxel_world::grid_bench::handover_stats::<C>(app.world()).unwrap()
    };
    *app.world_mut().resource_mut::<BurstLanded>() = BurstLanded::default();
    let before = stats(app);
    let start = Instant::now();
    let (expected, errors) = calls(app);
    let mut frame_start = start;
    let mut frames = 0;
    let mut worst_frame_ms: f64 = 0.0;
    let mut watched = std::time::Duration::ZERO;
    while frames < MAX_FRAMES {
        app.update();
        frames += 1;
        worst_frame_ms = worst_frame_ms.max(frame_start.elapsed().as_secs_f64() * 1000.0);
        let watch_start = Instant::now();
        watch.frame(app);
        watched += watch_start.elapsed();
        frame_start = Instant::now();
        if landed(app.world().resource::<BurstLanded>()) >= expected {
            break;
        }
    }
    let time_ms = (start.elapsed() - watched).as_secs_f64() * 1000.0;
    let landed = landed(app.world().resource::<BurstLanded>());
    if landed < expected {
        eprintln!("{landed} of {expected} sub-grids landed in {MAX_FRAMES} frames");
    }
    let after = stats(app);
    BurstLanding {
        frames,
        time_ms,
        worst_frame_ms,
        handovers: after.handovers - before.handovers,
        chunks: after.chunks - before.chunks,
        errors,
    }
}

/// Lifts every piece out of the world in one frame, each with every solid
/// voxel in its box, and runs frames until every lift has landed. Returns
/// the pieces that lifted, in the order of `pieces`, and how the burst
/// landed.
#[cfg(feature = "sub_grids")]
fn lift_burst<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    pieces: &[lift_pieces::Piece],
    watch: &mut dyn BurstWatch,
) -> (Vec<LiftedPiece>, BurstLanding) {
    use bevy::ecs::system::RunSystemOnce;
    let boxes: Vec<(IVec3, IVec3)> =
        pieces.iter().map(|piece| (piece.min, piece.max)).collect();
    let mut sub_grids = Vec::new();
    let landing = land_burst::<C>(
        app,
        |app| {
            let results = app
                .world_mut()
                .run_system_once(move |mut voxel_world: VoxelWorld<C>| {
                    boxes
                        .iter()
                        .map(|(min, max)| {
                            voxel_world.lift(Grid::World, *min, *max, |_, voxel| {
                                matches!(voxel, WorldVoxel::Solid(_))
                            })
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap();
            sub_grids = results.iter().filter_map(|result| result.ok()).collect();
            (sub_grids.len(), results.len() - sub_grids.len())
        },
        |landed| landed.lifted.len(),
        watch,
    );

    let world = app.world_mut();
    let mut chunks: HashMap<Entity, usize> = HashMap::new();
    for (_, parent) in world.query::<(&Chunk<C>, &ChildOf)>().iter(world) {
        *chunks.entry(parent.parent()).or_default() += 1;
    }
    let mut state = SystemState::<VoxelWorld<C>>::new(world);
    let voxel_world = state.get(world).unwrap();
    let pivots: Vec<Vec3> = sub_grids
        .iter()
        .map(|sub_grid| {
            let (min, max) = voxel_world
                .grid(Grid::SubGrid(*sub_grid))
                .and_then(|grid| grid.bounds())
                .unwrap_or_default();
            (min + max).as_vec3() / 2.0
        })
        .collect();
    let lifted = sub_grids
        .iter()
        .zip(pivots)
        .map(|(sub_grid, pivot)| LiftedPiece {
            sub_grid: *sub_grid,
            start: world.get::<Transform>(*sub_grid).unwrap().translation,
            pivot,
            chunks: chunks.get(sub_grid).copied().unwrap_or(0),
        })
        .collect();
    (lifted, landing)
}

/// The transform of the `index`th lifted piece at `frame` of its path,
/// from 1 to `BURST_MOVE_FRAMES`, under the world's root.
///
/// The piece rises by up to `BURST_RISE` and turns by up to `BURST_TURN`
/// about its pivot, on an axis of its own, and comes back down, ending
/// `BURST_END_TURN` and `BURST_END_DRIFT` from its start pose.
#[cfg(feature = "sub_grids")]
fn burst_pose(index: usize, piece: &LiftedPiece, frame: u32) -> Transform {
    let t = frame as f32 / BURST_MOVE_FRAMES as f32;
    let arc = (std::f32::consts::PI * t).sin();
    let axis = Vec3::new((index as f32).sin(), 2.0, (index as f32).cos()).normalize();
    let rotation = Quat::from_axis_angle(axis, BURST_TURN * arc + BURST_END_TURN * t);
    let pivot =
        piece.start + piece.pivot + BURST_RISE * arc * Vec3::Y + BURST_END_DRIFT * t;
    Transform {
        translation: pivot - rotation * piece.pivot,
        rotation,
        scale: Vec3::ONE,
    }
}

/// Moves every lifted piece along its path for `BURST_MOVE_FRAMES` frames,
/// setting its transform before each frame, and returns the frames' times.
#[cfg(feature = "sub_grids")]
fn move_burst(
    app: &mut App,
    pieces: &[LiftedPiece],
    watch: &mut dyn BurstWatch,
) -> Vec<f64> {
    let mut times = Vec::with_capacity(BURST_MOVE_FRAMES as usize);
    for frame in 1..=BURST_MOVE_FRAMES {
        let start = Instant::now();
        for (index, piece) in pieces.iter().enumerate() {
            if let Some(mut transform) =
                app.world_mut().get_mut::<Transform>(piece.sub_grid)
            {
                *transform = burst_pose(index, piece, frame);
            }
        }
        app.update();
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        watch.frame(app);
    }
    times
}

/// Stamps every lifted piece back into the world in one frame, writing
/// every voxel it holds, and runs frames until every stamp has landed.
#[cfg(feature = "sub_grids")]
fn stamp_burst<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    pieces: &[LiftedPiece],
    watch: &mut dyn BurstWatch,
) -> BurstLanding {
    use bevy::ecs::system::RunSystemOnce;
    let sub_grids: Vec<Entity> = pieces.iter().map(|piece| piece.sub_grid).collect();
    land_burst::<C>(
        app,
        |app| {
            let errors = app
                .world_mut()
                .run_system_once(move |mut voxel_world: VoxelWorld<C>| {
                    sub_grids
                        .iter()
                        .filter(|sub_grid| {
                            voxel_world
                                .stamp(**sub_grid, Grid::World, incoming_replaces)
                                .is_err()
                        })
                        .count()
                })
                .unwrap();
            (pieces.len() - errors, errors)
        },
        |landed| landed.stamped.len(),
        watch,
    )
}

/// Despawns every lifted piece in one frame and returns that frame's time,
/// the calls included.
#[cfg(feature = "sub_grids")]
fn despawn_burst<C: VoxelWorldConfig>(
    app: &mut App,
    pieces: &[LiftedPiece],
    watch: &mut dyn BurstWatch,
) -> f64 {
    use bevy::ecs::system::RunSystemOnce;
    let sub_grids: Vec<Entity> = pieces.iter().map(|piece| piece.sub_grid).collect();
    let start = Instant::now();
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<C>| {
            for sub_grid in &sub_grids {
                voxel_world.despawn_sub_grid(*sub_grid);
            }
        })
        .unwrap();
    app.update();
    let time_ms = start.elapsed().as_secs_f64() * 1000.0;
    watch.frame(app);
    time_ms
}

/// A burst of lifts and stamps in a streamed world with its camera still:
/// every piece of `lift_pieces` lifted in one frame, moved every frame for
/// `BURST_MOVE_FRAMES`, stamped back in one frame, lifted again, and
/// despawned in one frame. The app must hold `BurstLanded` and run
/// `record_burst_landed` for the world `C`.
///
/// Reports how many pieces lifted into sub-grids of one chunk, of 2 to 4,
/// and of more, and how many cross a chunk corner of the world. For the
/// first lift, the stamp and the second lift (`relift`), it reports frames
/// and time from the calls to the last sub-grid landing, the worst frame
/// in that span, the handovers that landed and their chunks per handover,
/// and the calls that returned an error. Pieces lifted in one frame share
/// world chunks and fold into fewer handovers, which the handover count
/// shows. Then frame metrics while the pieces move, and the time of the
/// frame that despawns the second lift's pieces.
///
/// Each piece's path ends near its start pose, so the stamp snaps it back
/// to where it was lifted from and the second lift takes the same voxels.
/// A sub-grid whose chunk count differs from its piece's, or a second lift
/// that starts somewhere else, prints a warning.
///
/// `watch` is told of each phase and frame. The time it takes counts in no
/// timing reported here.
#[cfg(feature = "sub_grids")]
fn lift_burst_metrics<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    prefix: &str,
    watch: &mut dyn BurstWatch,
) -> Metrics {
    let pieces = lift_pieces::pieces(sine_height);
    let mut metrics = Metrics::new();

    watch.phase(app, "lift");
    let (lifted, landing) = lift_burst::<C>(app, &pieces, watch);
    landing.report(&format!("{prefix}.lift"), &mut metrics);
    let mut counts = [0; 3];
    for (index, (piece, sub_grid)) in pieces.iter().zip(&lifted).enumerate() {
        if sub_grid.chunks != piece.chunks {
            eprintln!(
                "{prefix}: piece {index} has {} chunks, but should have {}",
                sub_grid.chunks, piece.chunks
            );
        }
        counts[match sub_grid.chunks {
            0 | 1 => 0,
            2..=4 => 1,
            _ => 2,
        }] += 1;
    }
    metrics.insert(format!("{prefix}.pieces"), lifted.len() as f64);
    for (name, count) in [
        "pieces_1_chunk",
        "pieces_2_to_4_chunks",
        "pieces_over_4_chunks",
    ]
    .into_iter()
    .zip(counts)
    {
        metrics.insert(format!("{prefix}.{name}"), count as f64);
    }
    metrics.insert(
        format!("{prefix}.pieces_on_chunk_corners"),
        pieces
            .iter()
            .filter(|piece| piece.crosses_chunk_corner())
            .count() as f64,
    );
    metrics.insert(
        format!("{prefix}.sub_grid_chunks"),
        lifted.iter().map(|piece| piece.chunks).sum::<usize>() as f64,
    );

    watch.phase(app, "moving");
    let times = move_burst(app, &lifted, watch);
    frame_metrics(&format!("{prefix}.moving"), &times, &mut metrics);

    watch.phase(app, "stamp");
    let landing = stamp_burst::<C>(app, &lifted, watch);
    landing.report(&format!("{prefix}.stamp"), &mut metrics);

    watch.phase(app, "relift");
    let (relifted, landing) = lift_burst::<C>(app, &pieces, watch);
    landing.report(&format!("{prefix}.relift"), &mut metrics);
    let moved = lifted
        .iter()
        .zip(&relifted)
        .filter(|(first, second)| {
            first.start != second.start || first.chunks != second.chunks
        })
        .count();
    if moved > 0 || relifted.len() != lifted.len() {
        eprintln!(
            "{prefix}: {} pieces lifted again, {moved} of them not as first lifted",
            relifted.len()
        );
    }

    watch.phase(app, "despawn");
    metrics.insert(
        format!("{prefix}.despawn_frame_ms"),
        despawn_burst::<C>(app, &relifted, watch),
    );
    metrics
}

/// `lift_burst_metrics` in the unlit sine world.
#[cfg(feature = "sub_grids")]
fn scenario_lift_burst() -> Metrics {
    let mut app = build_app(SineWorld::default());
    app.init_resource::<BurstLanded>()
        .add_systems(Last, record_burst_landed::<SineWorld>);
    stream_in::<SineWorld>(&mut app);
    lift_burst_metrics::<SineWorld>(&mut app, "lift_burst", &mut ())
}

/// `lift_burst_metrics` in the lit sine world, once its light is at rest,
/// with the light work of each phase, then the same voxels dug in a fresh
/// app of the world, for comparing a lift with the digs it stands for.
///
/// Light settles before every phase but `moving`, which starts right after
/// the lift lands. For `lift`, `stamp`, `relift` and `despawn`, it reports
/// the frames from the calls until light is settled, counting the frame it
/// settles on, and in those frames the solves, the relights of the world's
/// chunks and of sub-grid chunks, sub-grid chunks solved in their chunk
/// tasks, and the most main thread light took in a frame. For `moving`, the
/// sub-grid solves and relights, the most main thread in a frame, and the
/// tag map's entries written per frame while the pieces move. For `digs`,
/// the same as for `lift`. Ratio lines compare the lift with the digs.
///
/// Gate, checked here and reported as `gate_failures`, each solve or relight
/// against it counting once: no sub-grid solve or relight starts while the
/// pieces move, counted from the frame after every lift has landed; each
/// lift solves each new sub-grid chunk once, its first solve being a
/// relight; and the first lift starts no more relights of the world's
/// chunks than the digs.
#[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
fn scenario_lift_burst_lit() -> Metrics {
    use bevy::ecs::system::RunSystemOnce;

    type Lit = LitBenchWorld<SINE>;
    let prefix = "lift_burst_lit";
    let mut app = build_app(Lit::default());
    app.init_resource::<BurstLanded>()
        .add_systems(Last, record_burst_landed::<Lit>);
    stream_in::<Lit>(&mut app);
    settle_light::<Lit>(&mut app);
    let mut watch = LightWatch::<Lit>::new(&app);
    let mut metrics = lift_burst_metrics::<Lit>(&mut app, prefix, &mut watch);
    watch.settle(&mut app);
    drop(app);

    let new_chunks = metrics[&format!("{prefix}.sub_grid_chunks")] as u64;
    let mut failures = watch.report_still(prefix, "moving", &mut metrics);
    metrics.insert(
        format!("{prefix}.moving.tag_entries_written_per_frame"),
        watch.tag_entries_written_per_frame("moving"),
    );
    let mut lift = LightFrame::default();
    for name in ["lift", "stamp", "relift", "despawn"] {
        let work = watch.report_until_settled(prefix, name, &mut metrics);
        if name == "lift" || name == "relift" {
            let again = work.sub_grid_work().saturating_sub(new_chunks);
            if again > 0 {
                eprintln!("{prefix}: {name} solved sub-grid chunks {again} more times than it has");
            }
            failures += again;
        }
        if name == "lift" {
            lift = work;
        }
    }

    let mut app = build_app(Lit::default());
    stream_in::<Lit>(&mut app);
    settle_light::<Lit>(&mut app);
    let mut digs = LightWatch::<Lit>::new(&app);
    digs.start("digs");
    let solids: Vec<IVec3> = lift_pieces::pieces(sine_height)
        .iter()
        .flat_map(|piece| {
            let (min, max) = (piece.min, piece.max);
            (min.z..max.z).flat_map(move |z| {
                (min.y..max.y)
                    .flat_map(move |y| (min.x..max.x).map(move |x| IVec3::new(x, y, z)))
            })
        })
        .filter(|position| position.y < sine_height(position.x, position.z))
        .collect();
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<Lit>| {
            for position in &solids {
                voxel_world.set_voxel(*position, WorldVoxel::Air);
            }
        })
        .unwrap();
    app.update();
    digs.frame(&mut app);
    digs.settle(&mut app);
    let dug = digs.report_until_settled(prefix, "digs", &mut metrics);

    let beyond = lift.world_relights().saturating_sub(dug.world_relights());
    if beyond > 0 {
        eprintln!(
            "{prefix}: the lift started {} world relights, {beyond} more than the digs",
            lift.world_relights()
        );
    }
    if failures > 0 {
        eprintln!("{prefix}: {failures} sub-grid solves and relights missed the gate");
    }
    metrics.insert(
        format!("{prefix}.gate_failures"),
        (failures + beyond) as f64,
    );
    metrics
}

/// Combines repeated samples of the same metrics into one, key by key.
fn combine(samples: &[Metrics], pick: impl Fn(&str, &[f64]) -> f64) -> Metrics {
    samples[0]
        .keys()
        .map(|key| {
            let values: Vec<f64> = samples.iter().map(|s| s[key]).collect();
            (key.clone(), pick(key, &values))
        })
        .collect()
}

/// Runs `scenario` `runs` times within one process, and sums the runs up.
///
/// Interference only ever slows a run down, so whole-run totals take their
/// best run. Everything else, already summarised over many frames, takes the
/// median. `gate_failures`, `errors` and `stale_chunks` take the worst run: a
/// promise of a scenario must hold in every run, and the median would read 0
/// for a promise broken in fewer than half.
fn run_repeatedly(runs: usize, scenario: impl Fn() -> Metrics) -> Metrics {
    let samples: Vec<Metrics> = (0..runs).map(|_| scenario()).collect();
    summarise(&samples)
}

/// Sums up the `samples` of repeated runs as `run_repeatedly` describes.
fn summarise(samples: &[Metrics]) -> Metrics {
    combine(samples, |key, values| {
        match key.rsplit('.').next().unwrap() {
            "time_ms" | "near_time_ms" | "settled_ms" | "relit_ms" => {
                percentile(values, 0.0)
            }
            "chunks_per_s" | "gate_failures" | "errors" | "stale_chunks" => {
                percentile(values, 1.0)
            }
            _ => percentile(values, 0.5),
        }
    })
}

fn load_average() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut load = [0.0f64; 1];
        // SAFETY: writes at most one value into `load`.
        if unsafe { libc::getloadavg(load.as_mut_ptr(), 1) } == 1 {
            return Some(load[0]);
        }
    }
    None
}

fn warn_if_noisy() {
    if let Some(load) = load_average().filter(|load| *load > NOISY_LOAD) {
        eprintln!(
            "warning: load average is {load:.1} (> {NOISY_LOAD}); results are likely noisy"
        );
    }
}

/// Runs every scenario, or only those named in `only` (comma-separated). When
/// profiling, each runs once, without a warm-up.
fn run_all(only: Option<&str>) -> Metrics {
    let profiling = PROFILING.load(Ordering::Relaxed);
    if !profiling {
        warn_if_noisy();
        // Unrecorded: the first scenario after a build or idle period runs measurably off.
        eprintln!("warm-up...");
        scenario_stream_in::<SineWorld>("warm_up");
    }

    let mut metrics = Metrics::new();
    let named = |name: &str| only.is_some_and(|only| only.split(',').any(|s| s == name));
    let mut step = |name: &str, runs: usize, scenario: &dyn Fn() -> Metrics| {
        // The worlds for comparing the models of sky fill run only when
        // named, alone or all together as `fill_worlds`.
        let wanted = if name.starts_with("fill_") {
            named(name) || named("fill_worlds")
        } else {
            only.is_none() || named(name)
        };
        if !wanted {
            return;
        }
        let runs = if profiling { 1 } else { runs };
        eprintln!("{name} ({runs} runs)...");
        metrics.extend(run_repeatedly(runs, scenario));
    };
    step("stream_in", MANY_RUNS, &|| {
        scenario_stream_in::<SineWorld>("stream_in")
    });
    step("stream_in_flat", MANY_RUNS, &|| {
        scenario_stream_in::<FlatWorld>("stream_in_flat")
    });
    step("idle", MANY_RUNS, &scenario_idle);
    step("fly_through", MANY_RUNS, &|| {
        scenario_fly_through::<SineWorld>("fly_through")
    });
    step("teleport", MANY_RUNS, &scenario_teleport);
    step("edit_storm", RUNS, &scenario_edit_storm);
    step("in_view_fly_through", RUNS, &|| {
        scenario_fly_through::<InViewWorld>("in_view_fly_through")
    });
    step("islands_lod", ISLANDS_RUNS, &scenario_islands_lod);
    #[cfg(feature = "light_propagation")]
    step("stream_in_lamps", RUNS, &scenario_stream_in_lamps);
    #[cfg(feature = "light_propagation")]
    step("stream_in_lamps_unlit", RUNS, &|| {
        scenario_stream_in::<LampWorld<false>>("stream_in_lamps_unlit")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_lit", RUNS, &|| {
        scenario_stream_in_lit::<LitBenchWorld<SINE>>("stream_in_lit")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_flat_lit", RUNS, &|| {
        scenario_stream_in_lit::<LitBenchWorld<FLAT>>("stream_in_flat_lit")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_islands", RUNS, &|| {
        scenario_stream_in_lit::<IslandWorld>("stream_in_islands")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_islands_hinted_above", RUNS, &|| {
        scenario_stream_in_lit::<IslandWorld<ABOVE_HIGHEST_SOLID>>(
            "stream_in_islands_hinted_above",
        )
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_islands_hinted_air", RUNS, &|| {
        scenario_stream_in_lit::<IslandWorld<EVERY_ALL_AIR_POSITION>>(
            "stream_in_islands_hinted_air",
        )
    });
    #[cfg(feature = "light_propagation")]
    {
        let fill_worlds: [(&str, Scenario); 12] = [
            (
                "fill_islands_paths",
                scenario_stream_in_lit::<FillWorld<0, PATHS>>,
            ),
            (
                "fill_islands_openness",
                scenario_stream_in_lit::<FillWorld<0, OPENNESS>>,
            ),
            (
                "fill_islands_ceiling_paths",
                scenario_stream_in_lit::<FillWorld<0, PATHS, true>>,
            ),
            (
                "fill_islands_ceiling_openness",
                scenario_stream_in_lit::<FillWorld<0, OPENNESS, true>>,
            ),
            (
                "fill_arches_paths",
                scenario_stream_in_lit::<FillWorld<1, PATHS>>,
            ),
            (
                "fill_arches_openness",
                scenario_stream_in_lit::<FillWorld<1, OPENNESS>>,
            ),
            (
                "fill_caves_paths",
                scenario_stream_in_lit::<FillWorld<2, PATHS>>,
            ),
            (
                "fill_caves_openness",
                scenario_stream_in_lit::<FillWorld<2, OPENNESS>>,
            ),
            (
                "fill_pebbles_paths",
                scenario_stream_in_lit::<FillWorld<3, PATHS>>,
            ),
            (
                "fill_pebbles_openness",
                scenario_stream_in_lit::<FillWorld<3, OPENNESS>>,
            ),
            (
                "fill_interiors_paths",
                scenario_stream_in_lit::<FillWorld<4, PATHS>>,
            ),
            (
                "fill_interiors_openness",
                scenario_stream_in_lit::<FillWorld<4, OPENNESS>>,
            ),
        ];
        for (name, scenario) in fill_worlds {
            step(name, FILL_RUNS, &|| scenario(name));
        }
    }
    #[cfg(feature = "light_propagation")]
    step("stream_in_lod", RUNS, &|| {
        scenario_stream_in_lod::<LodWorld<false>>("stream_in_lod")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_lod_hinted", RUNS, &|| {
        scenario_stream_in_lod::<LodWorld<true>>("stream_in_lod_hinted")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_lod_lamps", RUNS, &|| {
        scenario_stream_in_lod_lamps::<LodWorld<false, 1>>("stream_in_lod_lamps")
    });
    #[cfg(feature = "light_propagation")]
    step("stream_in_lod_colored", RUNS, &|| {
        scenario_stream_in_lod_lamps::<LodWorld<false, 3>>("stream_in_lod_colored")
    });
    #[cfg(feature = "light_propagation")]
    // `caves` runs its own repeats, interleaving its white and coloured rows.
    step("caves", 1, &|| scenario_cave_rows(repeats(CAVE_RUNS)));
    #[cfg(feature = "light_propagation")]
    if only.is_some_and(|only| only.split(',').any(|s| s == "lod_scale")) {
        step("lod_scale", 1, &scenario_lod_scale);
    }
    #[cfg(feature = "light_propagation")]
    // The edit scenarios run their own repeats, so that each edit can be summed
    // up over the runs: see `edit_medians`. `edits_lamps` interleaves its white
    // and coloured rows.
    step("edits_lit", 1, &|| scenario_edits_lit(repeats(RUNS)));
    #[cfg(feature = "light_propagation")]
    step("edits_lamps", 1, &|| scenario_edits_lamps(repeats(RUNS)));
    #[cfg(feature = "light_propagation")]
    step("settings_lit", RUNS, &scenario_settings_lit);
    #[cfg(feature = "dislodged_fragments")]
    step("fragments", FRAGMENT_RUNS, &scenario_fragments);
    #[cfg(feature = "sub_grids")]
    step("vehicle", RUNS, &scenario_vehicle);
    #[cfg(feature = "sub_grids")]
    step("lift_burst", RUNS, &scenario_lift_burst);
    #[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
    // `vehicle_lit` runs its own repeats, interleaving its white and coloured
    // rows, so that each paced edit can be summed up over the runs: see
    // `edit_medians`.
    step("vehicle_lit", 1, &|| {
        scenario_vehicle_lit_rows(repeats(RUNS))
    });
    #[cfg(all(feature = "light_propagation", feature = "sub_grids"))]
    step("lift_burst_lit", RUNS, &scenario_lift_burst_lit);
    // The rows of the glass scenes run their own repeats, interleaving each
    // translucent row with its opaque twin, so that each edit can be summed
    // up over the runs.
    step("forest_unlit", 1, &|| {
        scenario_glass_unlit::<FOREST>("forest_unlit", repeats(RUNS), &FOREST_UNLIT_CAPS)
    });
    #[cfg(feature = "light_propagation")]
    step("forest_lit", 1, &|| {
        scenario_glass_stream::<FOREST>(
            "forest_lit",
            repeats(GLASS_RUNS),
            &FOREST_LIT_CAPS,
        )
    });
    #[cfg(feature = "light_propagation")]
    step("lake_lit", 1, &|| {
        scenario_glass_stream::<LAKE>("lake_lit", repeats(GLASS_RUNS), &LAKE_LIT_CAPS)
    });
    #[cfg(feature = "light_propagation")]
    step("cathedral_edits", 1, &|| {
        scenario_cathedral_edits(
            "cathedral_edits",
            repeats(GLASS_RUNS),
            &CATHEDRAL_EDITS_CAPS,
        )
    });
    #[cfg(feature = "light_propagation")]
    step("cathedral_fly", 1, &|| {
        scenario_cathedral_fly("cathedral_fly", repeats(GLASS_RUNS), &CATHEDRAL_FLY_CAPS)
    });
    metrics
}

// --- Glass scenes and their opaque twins -----------------------------------

/// How many times the lit rows of the glass scenes repeat their runs.
#[cfg(feature = "light_propagation")]
const GLASS_RUNS: usize = 3;

/// The thresholds of each run of a lit glass scene, each the most a metric
/// may reach. A shown chunk may change its visible light no more often than
/// in `caves`, and no chunk or light entry may be stale.
#[cfg(feature = "light_propagation")]
const GLASS_GATES: [(&str, f64); 2] = [
    ("visible_per_shown", CAVE_VISIBLE_PER_SHOWN),
    ("stale_chunks", 0.0),
];

/// The ratio caps of a translucent row to its opaque twin in the same bench
/// run, each as a metric and the most its ratio may be: see `twin_gates`.
///
/// Each cap sits a margin above the ratios of the first runs. A count of
/// work moves little between runs, so its margin is smaller than the margin
/// of a time.
struct TwinCaps {
    /// Counts of work, held as the ratio of the medians over the runs.
    counts: &'static [(&'static str, f64)],
    /// Times, held as the median of the ratios of each run.
    times: &'static [(&'static str, f64)],
}

/// The caps of `forest_lit` to `forest_lit_opaque`.
#[cfg(feature = "light_propagation")]
const FOREST_LIT_CAPS: TwinCaps = TwinCaps {
    counts: &[("solves_per_arrival", 1.6)],
    times: &[("relit_ms", 3.0)],
};

/// The caps of `lake_lit` to `lake_lit_opaque`.
#[cfg(feature = "light_propagation")]
const LAKE_LIT_CAPS: TwinCaps = TwinCaps {
    counts: &[("solves_per_arrival", 1.8)],
    times: &[("relit_ms", 5.3)],
};

/// The caps of `cathedral_edits` to `cathedral_edits_opaque`.
#[cfg(feature = "light_propagation")]
const CATHEDRAL_EDITS_CAPS: TwinCaps = TwinCaps {
    counts: &[("solves_per_arrival", 1.65), ("mean_relights", 2.4)],
    times: &[("relit_ms", 4.1)],
};

/// The caps of `cathedral_fly` to `cathedral_fly_opaque`.
#[cfg(feature = "light_propagation")]
const CATHEDRAL_FLY_CAPS: TwinCaps = TwinCaps {
    counts: &[("solves_per_arrival", 1.6), ("fly_solves_per_arrival", 1.5)],
    times: &[("relit_ms", 2.4)],
};

/// The caps of `forest_unlit` to `forest_unlit_opaque`.
const FOREST_UNLIT_CAPS: TwinCaps = TwinCaps {
    counts: &[],
    times: &[("time_ms", 1.5)],
};

/// The point the camera of `cathedral_fly` circles and looks at.
#[cfg(feature = "light_propagation")]
const GLASS_ORBIT_CENTRE: Vec3 = Vec3::new(0.0, 30.0, 0.0);
/// The radius of the circle of the camera of `cathedral_fly`. The circle
/// clears the cathedral by 30 voxels at its nearest.
#[cfg(feature = "light_propagation")]
const GLASS_ORBIT_RADIUS: f32 = 80.0;
/// The height of the circle of the camera of `cathedral_fly`.
#[cfg(feature = "light_propagation")]
const GLASS_ORBIT_HEIGHT: f32 = 40.0;

/// Returns an app of the glass world `GlassWorld<SCENE, LIT, TRANSLUCENT>`,
/// with its camera where the scene starts it.
fn glass_app<const SCENE: u8, const LIT: bool, const TRANSLUCENT: bool>() -> App {
    let mut app = build_app(GlassWorld::<SCENE, LIT, TRANSLUCENT>);
    app.insert_resource(GlassWorld::<SCENE, LIT, TRANSLUCENT>::camera());
    app.world_mut().resource_mut::<Tracker>().in_view = true;
    app
}

/// Returns the name of the opaque twin of the translucent row `row`.
fn twin_of(row: &str) -> String {
    format!("{row}_opaque")
}

/// Returns the runs of the translucent row `row` and of its opaque twin,
/// each summed up as `run_repeatedly` sums up runs.
fn summarise_twins(rows: &[Metrics], twins: &[Metrics]) -> Metrics {
    let mut metrics = summarise(twins);
    metrics.extend(summarise(rows));
    metrics
}

/// Holds the translucent row `row` to its opaque twin, the row `twin`, by
/// `caps`, in `metrics`, which holds both rows summed up. The lists `rows`
/// and `twins` hold the runs of each in the order they ran, interleaved, so
/// that run `i` of each saw the same load.
///
/// The ratio of each metric of `caps` is reported as `<name>_to_opaque`.
/// Each ratio over its cap, or not a number, counts in the `gate_failures`
/// of `row`. A count of work holds as the ratio of the medians, as the
/// coloured rows hold theirs to white. A time holds as the median of the
/// ratios of each run, since a load spike weighs on both rows of one run
/// alike.
fn twin_gates(
    metrics: &mut Metrics,
    row: &str,
    twin: &str,
    rows: &[Metrics],
    twins: &[Metrics],
    caps: &TwinCaps,
) {
    metrics.entry(format!("{row}.gate_failures")).or_default();
    let put = |metrics: &mut Metrics, name: &str, ratio: f64, most: f64| {
        metrics.insert(format!("{row}.{name}_to_opaque"), ratio);
        if ratio > most || ratio.is_nan() {
            eprintln!("{row}: {name} is {ratio:.3} of {twin}, over {most}");
            *metrics.entry(format!("{row}.gate_failures")).or_default() += 1.0;
        }
    };
    for &(name, most) in caps.counts {
        let ratio =
            metrics[&format!("{row}.{name}")] / metrics[&format!("{twin}.{name}")];
        put(metrics, name, ratio, most);
    }
    for &(name, most) in caps.times {
        let (key, twin_key) = (format!("{row}.{name}"), format!("{twin}.{name}"));
        let ratios: Vec<f64> = rows
            .iter()
            .zip(twins)
            .map(|(row, twin)| row[&key] / twin[&twin_key])
            .collect();
        put(metrics, name, percentile(&ratios, 0.5), most);
    }
}

/// Streams the unlit glass world of `SCENE`, as the translucent row `row`
/// and as its opaque twin, interleaved `runs` times. Reports for each what
/// `stream_in` reports, and holds the row to its twin by `caps`.
fn scenario_glass_unlit<const SCENE: u8>(
    row: &str,
    runs: usize,
    caps: &TwinCaps,
) -> Metrics {
    let twin = twin_of(row);
    let (mut twins, mut rows) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        twins.push(stream_in_metrics::<GlassWorld<SCENE, false, false>>(
            &mut glass_app::<SCENE, false, false>(),
            &twin,
        ));
        rows.push(stream_in_metrics::<GlassWorld<SCENE, false, true>>(
            &mut glass_app::<SCENE, false, true>(),
            row,
        ));
    }
    let mut metrics = summarise_twins(&rows, &twins);
    twin_gates(&mut metrics, row, &twin, &rows, &twins, caps);
    metrics
}

/// Ends a run of a lit glass scene with the fresh-solve check, reported as
/// `stale_chunks`, and counts the thresholds of `GLASS_GATES` that the run
/// missed in its `gate_failures`. A stream the cap ended, as `capped`, counts
/// as a failure too.
#[cfg(feature = "light_propagation")]
fn glass_gates<C: VoxelWorldConfig>(
    app: &App,
    prefix: &str,
    capped: bool,
    metrics: &mut Metrics,
) {
    let fresh = bevy_voxel_world::light_bench::fresh_solve_check::<C>(app.world());
    report_stale(prefix, &fresh);
    metrics.insert(format!("{prefix}.stale_chunks"), fresh.stale.len() as f64);
    threshold_gates(metrics, prefix, &GLASS_GATES, capped);
}

/// Counts a failure in the `gate_failures` under `prefix` when the metric
/// `name` under `prefix`, the median over the runs, is over `most`.
#[cfg(feature = "light_propagation")]
fn median_gate(metrics: &mut Metrics, prefix: &str, name: &str, most: f64) {
    let value = metrics[&format!("{prefix}.{name}")];
    if value > most || value.is_nan() {
        eprintln!("{prefix}: {name} is {value:.3}, over {most}");
        *metrics
            .entry(format!("{prefix}.gate_failures"))
            .or_default() += 1.0;
    }
}

/// Holds the translucent row `row` and its opaque twin each at
/// `EDIT_MAIN_THREAD_GATE_US` of main thread in a frame of the stream, as
/// the median over the runs. The ratio of the row to its twin is reported as
/// `main_thread_max_frame_ms_to_opaque`, and gates nothing.
#[cfg(feature = "light_propagation")]
fn stream_main_thread_gates(metrics: &mut Metrics, row: &str) {
    let twin = twin_of(row);
    let name = "main_thread_max_frame_ms";
    let most = EDIT_MAIN_THREAD_GATE_US / 1000.0;
    for prefix in [row, &twin] {
        median_gate(metrics, prefix, name, most);
    }
    let ratio = metrics[&format!("{row}.{name}")] / metrics[&format!("{twin}.{name}")];
    metrics.insert(format!("{row}.{name}_to_opaque"), ratio);
}

/// Streams the lit glass world of `SCENE` until light has settled, and
/// reports what `lit_stream` reports, under `prefix`. The run ends with the
/// fresh-solve check and holds `GLASS_GATES`.
#[cfg(feature = "light_propagation")]
fn glass_stream_run<const SCENE: u8, const TRANSLUCENT: bool>(prefix: &str) -> Metrics {
    let mut app = glass_app::<SCENE, true, TRANSLUCENT>();
    let (mut metrics, capped) =
        lit_stream::<GlassWorld<SCENE, true, TRANSLUCENT>>(&mut app, prefix, IN_VIEW_CAP);
    glass_gates::<GlassWorld<SCENE, true, TRANSLUCENT>>(
        &app,
        prefix,
        capped,
        &mut metrics,
    );
    metrics
}

/// Streams the lit glass world of `SCENE` as the translucent row `row` and
/// as its opaque twin, interleaved `runs` times, and reports for each what
/// `glass_stream_run` reports, summed up over the runs.
///
/// The row holds to its twin by `caps`. Each row holds `GLASS_GATES` in
/// each run, and the main thread limit of `stream_main_thread_gates`.
#[cfg(feature = "light_propagation")]
fn scenario_glass_stream<const SCENE: u8>(
    row: &str,
    runs: usize,
    caps: &TwinCaps,
) -> Metrics {
    let twin = twin_of(row);
    let (mut twins, mut rows) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        twins.push(glass_stream_run::<SCENE, false>(&twin));
        rows.push(glass_stream_run::<SCENE, true>(row));
    }
    let mut metrics = summarise_twins(&rows, &twins);
    twin_gates(&mut metrics, row, &twin, &rows, &twins, caps);
    stream_main_thread_gates(&mut metrics, row);
    metrics
}

/// Streams the lit cathedral until light has settled, then makes the single
/// voxel edits of `cathedral_edits`, each followed by its undo, and ends with
/// the fresh-solve check. Returns what `glass_stream_run` reports of the
/// stream, under `prefix`, and the light of each edit.
#[cfg(feature = "light_propagation")]
fn cathedral_edits_run<const TRANSLUCENT: bool>(prefix: &str) -> (Metrics, Vec<EditRun>) {
    let sites: Vec<(IVec3, WorldVoxel<u8>)> = glass_scenes::cathedral_edits()
        .into_iter()
        .map(|(at, material)| (at, material.map_or(WorldVoxel::Air, WorldVoxel::Solid)))
        .collect();
    let mut app = glass_app::<CATHEDRAL, true, TRANSLUCENT>();
    let (mut metrics, capped) = lit_stream::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(
        &mut app,
        prefix,
        IN_VIEW_CAP,
    );
    let edits = sites
        .iter()
        .map(|site| {
            run_edit::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(
                &mut app,
                std::slice::from_ref(site),
            )
        })
        .collect();
    glass_gates::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(
        &app,
        prefix,
        capped,
        &mut metrics,
    );
    (metrics, edits)
}

/// Runs `cathedral_edits_run` as the translucent row `row` and as its opaque
/// twin, interleaved `runs` times.
///
/// It reports for each row what `scenario_glass_stream` reports of the
/// stream, and holds the same gates. It reports the edits as `edits_lit`
/// does, and holds their gates in each row. The last light change of each
/// edit lands within `EDIT_FRAMES_GATE` frames, and light takes at most
/// `EDIT_MAIN_THREAD_GATE_US` of main thread in any frame. Both hold as the
/// median over the runs. The row also holds its mean relights per edit to
/// its twin by `caps`.
#[cfg(feature = "light_propagation")]
fn scenario_cathedral_edits(row: &str, runs: usize, caps: &TwinCaps) -> Metrics {
    let twin = twin_of(row);
    let (mut twins, mut rows) = (Vec::new(), Vec::new());
    let (mut twin_edits, mut row_edits) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        let (metrics, edits) = cathedral_edits_run::<false>(&twin);
        twins.push(metrics);
        twin_edits.push(edits);
        let (metrics, edits) = cathedral_edits_run::<true>(row);
        rows.push(metrics);
        row_edits.push(edits);
    }
    let mut metrics = summarise_twins(&rows, &twins);
    for (prefix, edits) in [(twin.as_str(), &twin_edits), (row, &row_edits)] {
        let edits = edit_medians(edits);
        let limits = vec![EDIT_FRAMES_GATE; edits.len()];
        let failures = put_edits(prefix, &edits, Some(&limits), &mut metrics);
        *metrics
            .entry(format!("{prefix}.gate_failures"))
            .or_default() += failures as f64;
    }
    twin_gates(&mut metrics, row, &twin, &rows, &twins, caps);
    stream_main_thread_gates(&mut metrics, row);
    metrics
}

/// Streams the lit cathedral until light has settled, then circles the
/// camera once around the cathedral in `FLY_FRAMES` frames, looking at it,
/// and lets light settle again. It ends with the fresh-solve check.
///
/// The camera turns by the same angle each frame, so each run spawns the
/// same chunks and the counts of work compare between runs. It reports what
/// `glass_stream_run` reports of the stream, under `prefix`. Of the circle
/// it reports:
///
/// - `fly.*`: the times of its frames, as `fly_through` reports them.
/// - `fly_main_thread_max_us`: the most main thread light took in a frame.
/// - `fly_arrivals`, `fly_solves` and `fly_relights`: the chunks whose light
///   landed, the solves, and the relights started.
/// - `fly_solves_per_arrival`: the solves per arrival.
#[cfg(feature = "light_propagation")]
fn cathedral_fly_run<const TRANSLUCENT: bool>(prefix: &str) -> Metrics {
    use bevy_voxel_world::light_bench::{change_counts, light_stats};

    let stats = |app: &App| {
        light_stats::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(app.world())
            .expect("a lit world")
    };
    let arrivals = |app: &App| {
        change_counts::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(app.world())
            .expect("counted")
            .arrivals
    };
    let mut app = glass_app::<CATHEDRAL, true, TRANSLUCENT>();
    let (mut metrics, capped) = lit_stream::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(
        &mut app,
        prefix,
        IN_VIEW_CAP,
    );
    let (before, arrived) = (stats(&app), arrivals(&app));
    let mut worst_us: f64 = 0.0;
    let mut times = Vec::with_capacity(FLY_FRAMES);
    for frame in 1..=FLY_FRAMES {
        let angle = std::f32::consts::TAU * frame as f32 / FLY_FRAMES as f32;
        let at = GLASS_ORBIT_CENTRE.with_y(GLASS_ORBIT_HEIGHT)
            + GLASS_ORBIT_RADIUS * Vec3::new(angle.sin(), 0.0, -angle.cos());
        place_camera::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(
            &mut app,
            at,
            GLASS_ORBIT_CENTRE,
        );
        let main = stats(&app).main_thread_ms;
        let start = Instant::now();
        app.update();
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        worst_us = worst_us.max((stats(&app).main_thread_ms - main) * 1000.0);
    }
    let (after, landed) = (stats(&app), arrivals(&app) - arrived);
    settle_light::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(&mut app);
    frame_metrics(&format!("{prefix}.fly"), &times, &mut metrics);
    let solves = (after.solves - before.solves) as f64;
    let mut put = |name: &str, value: f64| {
        metrics.insert(format!("{prefix}.{name}"), value);
    };
    put("fly_main_thread_max_us", worst_us);
    put("fly_arrivals", landed as f64);
    put("fly_solves", solves);
    put("fly_relights", (after.relights - before.relights) as f64);
    put("fly_solves_per_arrival", solves / landed.max(1) as f64);
    glass_gates::<GlassWorld<CATHEDRAL, true, TRANSLUCENT>>(
        &app,
        prefix,
        capped,
        &mut metrics,
    );
    metrics
}

/// Runs `cathedral_fly_run` as the translucent row `row` and as its opaque
/// twin, interleaved `runs` times.
///
/// It reports for each row what `scenario_glass_stream` reports of the
/// stream, and holds the same gates. The most main thread light took in a
/// frame of the circle, `fly_main_thread_max_us`, holds at
/// `EDIT_MAIN_THREAD_GATE_US` as the median over the runs, in each row. The
/// row holds its solves per arrival on the circle to its twin by `caps`. The
/// ratio of the median frame of the circle, `fly.p50_ms_to_opaque`, only
/// reports.
#[cfg(feature = "light_propagation")]
fn scenario_cathedral_fly(row: &str, runs: usize, caps: &TwinCaps) -> Metrics {
    let twin = twin_of(row);
    let (mut twins, mut rows) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        twins.push(cathedral_fly_run::<false>(&twin));
        rows.push(cathedral_fly_run::<true>(row));
    }
    let mut metrics = summarise_twins(&rows, &twins);
    twin_gates(&mut metrics, row, &twin, &rows, &twins, caps);
    stream_main_thread_gates(&mut metrics, row);
    for prefix in [row, &twin] {
        median_gate(
            &mut metrics,
            prefix,
            "fly_main_thread_max_us",
            EDIT_MAIN_THREAD_GATE_US,
        );
    }
    let frame =
        |metrics: &Metrics, prefix: &str| metrics[&format!("{prefix}.fly.p50_ms")];
    let ratio = frame(&metrics, row) / frame(&metrics, &twin);
    metrics.insert(format!("{row}.fly.p50_ms_to_opaque"), ratio);
    metrics
}

/// Moves the camera of world `C` to `at`, looking at `target`.
#[cfg(feature = "light_propagation")]
fn place_camera<C: VoxelWorldConfig>(app: &mut App, at: Vec3, target: Vec3) {
    let world = app.world_mut();
    let mut cameras = world
        .query_filtered::<(&mut Transform, &mut GlobalTransform), With<VoxelWorldCamera<C>>>();
    for (mut transform, mut global) in cameras.iter_mut(world) {
        *transform = Transform::from_translation(at).looking_at(target, Vec3::Y);
        *global = GlobalTransform::from(*transform);
    }
}

// --- Gating ----------------------------------------------------------------

enum Gate {
    /// Lower is better: a regression when the relative increase exceeds the limit.
    Lower(f64),
    /// Like `Lower`, for small counts: a regression also needs an increase of
    /// more than `min`.
    LowerCount {
        limit: f64,
        min: f64,
    },
    /// Higher is better: a regression when the relative decrease exceeds the limit.
    Higher(f64),
    ReportOnly,
}

fn gate(key: &str) -> Gate {
    if key.starts_with("in_view_fly_through.")
        || key.starts_with("stream_in_lamps")
        || key.starts_with("stream_in_lit")
        || key.starts_with("stream_in_flat_lit")
        || key.starts_with("stream_in_islands")
        // The lamp rows of `stream_in_lod` are read by hand. `stream_in_lod` itself
        // gates on its times.
        || key.starts_with("stream_in_lod_lamps")
        || key.starts_with("stream_in_lod_colored")
        || key.starts_with("edits_lit")
        // The prefix also covers `edits_lamps_3_colors` and `edits_lamps_8_colors`.
        // Their ratios to white gate in the bench, as `gate_failures`.
        || key.starts_with("edits_lamps")
        || key.starts_with("settings_lit")
        // The prefix also covers `caves_3_colors` and `caves_8_colors`, whose gates
        // against white run in the bench, as `gate_failures`. It covers the recolour
        // steps `caves_recolor` and `caves_first_flip` too.
        || key.starts_with("caves")
        || key.starts_with("lod_scale")
        || key.starts_with("fragments")
        || key.starts_with("vehicle")
        || key.starts_with("lift_burst")
        || key.starts_with("vehicle_lit")
        || key.starts_with("lift_burst_lit")
        // The lit rows of the glass scenes gate in the bench, as `gate_failures`.
        || key.starts_with("forest_lit")
        || key.starts_with("lake_lit")
        || key.starts_with("cathedral_")
    {
        return Gate::ReportOnly;
    }
    match key.rsplit('.').next().unwrap() {
        "p50_ms" | "time_ms" => Gate::Lower(0.05),
        "p99_ms" | "time_to_publish_ms" | "near_time_ms" => Gate::Lower(0.10),
        // Stutter metrics rest on a handful of frames; with identical code they
        // still move by up to about 10% (worst 1%) and 5 frames (counts).
        "worst_1pct_ms" => Gate::Lower(0.15),
        suffix if suffix.starts_with("over_") => Gate::LowerCount {
            limit: 0.20,
            min: 5.0,
        },
        "chunks_per_s" | "coverage" => Gate::Higher(0.05),
        _ => Gate::ReportOnly,
    }
}

/// The relative change from `b` to `a`, with no change between two zeros.
fn relative_change(b: f64, a: f64) -> f64 {
    match (b, a) {
        (0.0, 0.0) => 0.0,
        (0.0, _) => f64::INFINITY,
        _ => (a - b) / b,
    }
}

/// Prints every metric of either side, the on gate and the ratio lines, and
/// returns whether no gated metric regressed.
///
/// A metric on one side only prints as `new` (after only) or `gone` (before
/// only) and gates nothing, so a scenario one build lacks still shows.
fn compare(before: &Metrics, after: &Metrics) -> bool {
    let mut ok = true;
    println!(
        "{:<38} {:>12} {:>12} {:>9}  gate",
        "metric", "before", "after", "change"
    );
    let keys: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    for key in keys {
        let (b, a) = match (before.get(key), after.get(key)) {
            (Some(b), Some(a)) => (b, a),
            (None, Some(a)) => {
                println!("{key:<38} {:>12} {a:>12.3} {:>9}  report", "-", "new");
                continue;
            }
            (Some(b), None) => {
                println!("{key:<38} {b:>12.3} {:>12} {:>9}  report", "-", "gone");
                continue;
            }
            (None, None) => unreachable!(),
        };
        let change = relative_change(*b, *a);
        let verdict = match gate(key) {
            Gate::Lower(limit) if change > limit => "REGRESSED",
            Gate::LowerCount { limit, min } if change > limit && a - b > min => {
                "REGRESSED"
            }
            Gate::Higher(limit) if -change > limit => "REGRESSED",
            Gate::ReportOnly => "report",
            _ => "ok",
        };
        ok &= verdict != "REGRESSED";
        println!(
            "{key:<38} {b:>12.3} {a:>12.3} {:>+8.1}%  {verdict}",
            change * 100.0
        );
    }
    for (unlit, lit, gated) in ON_GATE {
        let (Some(b), Some(a)) = (before.get(unlit), after.get(lit)) else {
            continue;
        };
        let change = (a - b) / b;
        let verdict = if !gated {
            "report"
        } else if change > ON_GATE_LIMIT || a.is_nan() {
            "REGRESSED"
        } else {
            "ok"
        };
        ok &= verdict != "REGRESSED";
        println!(
            "{:<38} {b:>12.3} {a:>12.3} {:>+8.1}%  on gate {verdict}",
            format!("{lit} vs {unlit}"),
            change * 100.0
        );
    }
    for (top, bottom) in RATIO_LINES {
        let ratio = |metrics: &Metrics| Some(metrics.get(top)? / metrics.get(bottom)?);
        let (b, a) = (ratio(before), ratio(after));
        let cell =
            |ratio: Option<f64>| ratio.map_or("-".to_string(), |r| format!("{r:.3}"));
        let change = match (b, a) {
            (None, None) => continue,
            (Some(b), Some(a)) => format!("{:+.1}%", relative_change(b, a) * 100.0),
            _ => String::new(),
        };
        println!(
            "{:<38} {:>12} {:>12} {change:>9}  ratio report",
            format!("{top} / {bottom}"),
            cell(b),
            cell(a),
        );
    }
    ok
}

/// Ratio lines: two metrics of one build, as (numerator, denominator).
/// `compare` prints the ratio within the before build and within the after
/// build, and the change between them, and gates nothing.
///
/// A side lacking either metric prints `-`, so a ratio between scenarios only
/// the after build runs still shows. A pair neither side has prints nothing.
const RATIO_LINES: [(&str, &str); 16] = [
    (
        "stream_in_lod_colored.coarse_solve_us_per_chunk",
        "stream_in_lod_lamps.coarse_solve_us_per_chunk",
    ),
    (
        "caves_3_colors.solves_per_arrival",
        "caves.solves_per_arrival",
    ),
    (
        "caves_8_colors.solves_per_arrival",
        "caves.solves_per_arrival",
    ),
    (
        "edits_lamps_3_colors.mean_relights",
        "edits_lamps.mean_relights",
    ),
    (
        "edits_lamps_8_colors.mean_relights",
        "edits_lamps.mean_relights",
    ),
    (
        "fragments.digs.p50_ms",
        "fragments.digs_not_opted_in.p50_ms",
    ),
    (
        "lift_burst_lit.lift.frames_to_settled",
        "lift_burst_lit.digs.frames_to_settled",
    ),
    (
        "lift_burst_lit.lift.world_relights",
        "lift_burst_lit.digs.world_relights",
    ),
    (
        "lift_burst_lit.lift.max_main_thread_us",
        "lift_burst_lit.digs.max_main_thread_us",
    ),
    (
        "forest_lit.solves_per_arrival",
        "forest_lit_opaque.solves_per_arrival",
    ),
    ("vehicle_glass.build.solves", "vehicle_lit.build.solves"),
    (
        "vehicle_glass.paced.mean_relights",
        "vehicle_lit.paced.mean_relights",
    ),
    (
        "lake_lit.solves_per_arrival",
        "lake_lit_opaque.solves_per_arrival",
    ),
    (
        "cathedral_edits.mean_relights",
        "cathedral_edits_opaque.mean_relights",
    ),
    (
        "cathedral_fly.fly_solves_per_arrival",
        "cathedral_fly_opaque.fly_solves_per_arrival",
    ),
    ("forest_unlit.time_ms", "forest_unlit_opaque.time_ms"),
];

/// The on gate: a lit stream against the same stream unlit in the before
/// build, `light-baseline` for the gate, as (unlit, lit, gated). The gate
/// binds the time until relights alone have settled. The time until
/// `light_is_settled`, which adds the sky probes and fill probes running on
/// after the stream, is only reported.
const ON_GATE: [(&str, &str, bool); 4] = [
    ("stream_in.time_ms", "stream_in_lit.relit_ms", true),
    (
        "stream_in_flat.time_ms",
        "stream_in_flat_lit.relit_ms",
        true,
    ),
    ("stream_in.time_ms", "stream_in_lit.settled_ms", false),
    (
        "stream_in_flat.time_ms",
        "stream_in_flat_lit.settled_ms",
        false,
    ),
];
/// How much longer the on gate lets a lit stream take.
const ON_GATE_LIMIT: f64 = 0.25;

// --- Storage ---------------------------------------------------------------

fn bench_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bench/chunk_lifecycle")
}

fn results_path(label: &str) -> PathBuf {
    bench_dir().join(format!("{label}.json"))
}

fn binary_path(name: &str) -> PathBuf {
    bench_dir().join(format!("{name}-bin"))
}

fn save(label: &str, metrics: &Metrics) {
    let path = results_path(label);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let body: Vec<String> = metrics
        .iter()
        .map(|(key, value)| format!("  \"{key}\": {value}"))
        .collect();
    std::fs::write(&path, format!("{{\n{}\n}}\n", body.join(",\n"))).unwrap();
    eprintln!("wrote {}", path.display());
}

/// Reads the flat `{"key": number}` files written by `save`.
fn load(label: &str) -> Metrics {
    let path = results_path(label);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("can't read {}: {e}", path.display()));
    text.trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split(',')
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| {
            let (key, value) = entry.split_once(':').unwrap();
            (
                key.trim().trim_matches('"').to_string(),
                value.trim().parse().unwrap(),
            )
        })
        .collect()
}

/// Loads a comma-separated list of labels and takes the median of each metric. Now
/// and then a whole process runs well off the rest, so separate processes take the
/// median, not the best, which would let one fast outlier decide.
fn load_all(labels: &str) -> Metrics {
    let samples: Vec<Metrics> = labels.split(',').map(load).collect();
    combine(&samples, |_, values| percentile(values, 0.5))
}

fn save_binary(name: &str) {
    let path = binary_path(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::copy(std::env::current_exe().unwrap(), &path).unwrap();
    eprintln!("wrote {}", path.display());
}

/// Runs `binary` as `run <label>`, passing `only` on as its scenario list.
fn run_binary(binary: &Path, label: &str, only: Option<&str>) {
    eprintln!("== {} run {label}", binary.display());
    let status = Command::new(binary)
        .args(["run", label])
        .args(only)
        .status()
        .unwrap();
    assert!(status.success(), "{} failed: {status}", binary.display());
}

/// Runs the saved `baseline` binary and this build alternately, then compares them.
/// The order flips every round (ABBAAB…) so drift over the session hits both sides
/// alike.
///
/// With `only`, a comma-separated list, both builds run only the listed
/// scenarios. A scenario the baseline doesn't know records nothing there and
/// prints as `new`.
fn ab(baseline: &str, only: Option<&str>) -> bool {
    let baseline = binary_path(baseline);
    let this = std::env::current_exe().unwrap();
    let mut before = Vec::new();
    let mut after = Vec::new();
    for round in 1..=AB_ROUNDS {
        let before_label = format!("ab-before-{round}");
        let after_label = format!("ab-after-{round}");
        if round % 2 == 1 {
            run_binary(&baseline, &before_label, only);
            run_binary(&this, &after_label, only);
        } else {
            run_binary(&this, &after_label, only);
            run_binary(&baseline, &before_label, only);
        }
        before.push(before_label);
        after.push(after_label);
    }
    compare(&load_all(&before.join(",")), &load_all(&after.join(",")))
}

fn main() {
    prefer_performance_cores();
    #[cfg(all(feature = "trace", not(feature = "trace_tracy")))]
    span_times::install();
    // Cargo passes `--bench` to custom harnesses.
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["run", label, rest @ ..] if rest.len() <= 1 => {
            let metrics = run_all(rest.first().copied());
            for (key, value) in &metrics {
                println!("{key:<38} {value:>12.3}");
            }
            save(label, &metrics);
        }
        ["compare", before, after] => {
            if !compare(&load_all(before), &load_all(after)) {
                std::process::exit(1);
            }
        }
        ["profile", scenario] => {
            if !cfg!(feature = "trace_tracy") {
                eprintln!("profile needs a Tracy build: add `--features trace_tracy`");
                std::process::exit(2);
            }
            PROFILING.store(true, Ordering::Relaxed);
            for (key, value) in &run_all(Some(scenario)) {
                println!("{key:<38} {value:>12.3}");
            }
        }
        ["save-binary", name] => save_binary(name),
        ["ab", baseline, rest @ ..] if rest.len() <= 1 => {
            if !ab(baseline, rest.first().copied()) {
                std::process::exit(1);
            }
        }
        [] => {}
        _ => {
            eprintln!(
                "usage: chunk_lifecycle run <label> [<scenario>,…] | compare <before> <after> \
                 | save-binary <name> | ab <baseline> [<scenario>,…] | profile <scenario>\n\
                 \n\
                 `ab` with a scenario list runs only those scenarios in both builds, as a quick \
                 check; the run without a list is the binding one. `compare` and `ab` print a \
                 metric found in one build only as `new` (after only) or `gone` (before only), \
                 and print the ratio lines in `RATIO_LINES`; neither kind gates anything."
            );
            std::process::exit(2);
        }
    }
}
