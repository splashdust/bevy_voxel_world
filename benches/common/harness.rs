//! The harness the streaming benches share
//!
//! This module holds what a bench needs to stream a world the way
//! `chunk_lifecycle` streams its own: the headless app with its pinned
//! pools, the camera, streaming in and settling light, repeated runs and
//! interleaved twin rows, and the command line that records runs, compares
//! them and alternates two builds. `chunk_lifecycle` includes this file with
//! `#[path]`, as it includes its scenes. A bench of another crate can include
//! it the same way, so that a world streams alike in both benches. The file
//! names only `bevy`, `bevy_voxel_world` and `std`, which every such bench
//! has.
//!
//! A bench hands its `main` over to [`main`], with a [`Bench`] that holds what
//! the harness can't know: the scenarios, how their metrics gate, where the
//! results go, and the hooks that need dependencies or features of the bench
//! itself. The module doc of `chunk_lifecycle` describes the command line.
//!
//! Settling light, and streaming until light settles, need
//! `bevy_voxel_world` built with `light_propagation`. They are built only
//! with a feature of that name of the crate whose bench includes them.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bevy::app::{TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy};
use bevy::camera::{CameraProjection, RenderTargetInfo};
#[cfg(feature = "light_propagation")]
use bevy::ecs::system::SystemState;
use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

/// What a bench gives the harness, from its `main`.
pub struct Bench {
    /// The name of the bench, as `cargo bench --bench` takes it.
    pub name: &'static str,
    /// The directory the bench's results and saved binaries are written to,
    /// and read from.
    pub results: PathBuf,
    /// Runs every scenario, or only those named in the comma-separated list,
    /// and returns their metrics.
    pub run: fn(Option<&str>) -> Metrics,
    /// How `compare` gates a metric, by the name of the metric.
    pub gate: fn(&str) -> Gate,
    /// Ratio lines: two metrics of one build, as (numerator, denominator).
    /// `compare` prints the ratio within the before build and within the
    /// after build, and the change between them, and gates nothing.
    pub ratio_lines: &'static [(&'static str, &'static str)],
    /// The on gate: a lit stream against the same stream unlit in the before
    /// build, as (unlit, lit, gated).
    pub on_gate: &'static [(&'static str, &'static str, bool)],
    /// How much longer the on gate lets a lit stream take.
    pub on_gate_limit: f64,
    /// Runs first on the main thread, then on each thread of the task pools
    /// of an app as that thread starts.
    pub on_thread_start: fn(),
    /// Adds a profiler to an app, for `profile`, or `None` in a build that
    /// can't profile.
    pub profiler: Option<fn(&mut App)>,
}

/// The `on_thread_start` of the bench, which `build_app` gives each thread of
/// the task pools.
static THREAD_START: OnceLock<fn()> = OnceLock::new();

/// The profiler of the bench, set by `profile`. `build_app` adds it to each
/// app.
static PROFILER: OnceLock<fn(&mut App)> = OnceLock::new();

/// Returns whether this is a run of `profile`, in which each scenario runs
/// once, without a warm-up.
pub fn profiling() -> bool {
    PROFILER.get().is_some()
}

/// Pool sizes are pinned so the machine's core count can't skew comparisons, and
/// kept, with the main thread, below the M1 Max's 8 performance cores so
/// background work has room to run beside the benchmark rather than on top of it.
const ASYNC_COMPUTE_THREADS: usize = 3;
const COMPUTE_THREADS: usize = 2;
const IO_THREADS: usize = 1;
/// How many times `ab` runs each build.
const AB_ROUNDS: usize = 3;
/// Chunks within this distance of the camera are the near ones, whose time to
/// become Ready says how soon the player sees ground.
const NEAR_DISTANCE: i32 = 4;
/// How many frames in a row without any lifecycle change end `stream_in`.
pub const SETTLE_FRAMES: u32 = 30;
pub const MAX_FRAMES: u32 = 5000;
/// How long a stream into a world that spawns only the chunks in view may
/// take: see `Tracker::in_view`.
pub const IN_VIEW_CAP: std::time::Duration = std::time::Duration::from_secs(120);

/// Camera speed in voxels per second of wall-clock time, just under the speed
/// `stream_in` can keep up with.
const FLY_SPEED: f32 = 180.0;
const CAMERA_START: Vec3 = Vec3::new(16.0, 30.0, 16.0);

// --- Lifecycle observation -------------------------------------------------

/// The message that marks a chunk's voxel data as published.
pub type PublishMessage<C> = ChunkPublished<C>;

#[derive(Resource, Default)]
pub struct Tracker {
    pub frame: u32,
    pub publishes: u64,
    /// Chunks whose data has been published, and that have not been retired since.
    pub ready: HashMap<IVec3, Entity>,
    /// Frame of the latest lifecycle change of any kind.
    pub last_change: u32,
    /// Whether the world spawns only the chunks in view.
    ///
    /// The spawning rays of such a world find the next chunks only once the
    /// chunks in front of them have published. Generating those takes longer
    /// than `SETTLE_FRAMES` frames that have nothing else to do, so a stream
    /// is quiet only once every spawned chunk has published. Frames that
    /// wait for chunks are fast, so `stream_in` caps the stream at
    /// `IN_VIEW_CAP` of wall-clock time rather than at `MAX_FRAMES`.
    pub in_view: bool,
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
pub struct Flight(pub Option<Instant>);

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

/// Voxel edits issued every frame while active.
#[derive(Resource, Default)]
pub struct EditStorm {
    pub active: bool,
    pub tick: u32,
}

pub fn storm_positions() -> impl Iterator<Item = IVec3> {
    // 8x8 voxels straddling the chunk corner at the origin: touches 4 chunks
    // directly and their padding neighbours.
    (-4..4).flat_map(|x| (-4..4).map(move |z| IVec3::new(x, 0, z)))
}

/// A distinct material per tick, never used by the terrain, so neither terrain nor
/// a stale publish of an earlier tick can pass for the final edit.
pub fn storm_value(tick: u32) -> WorldVoxel<u8> {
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

fn pool(threads: usize) -> TaskPoolThreadAssignmentPolicy {
    TaskPoolThreadAssignmentPolicy {
        min_threads: threads,
        max_threads: threads,
        percent: 1.0,
        on_thread_spawn: THREAD_START
            .get()
            .map(|&start| -> Arc<dyn Fn() + Send + Sync> { Arc::new(start) }),
        on_thread_destroy: None,
    }
}

pub fn build_app<C: VoxelWorldConfig<MaterialIndex = u8>>(config: C) -> App {
    build_app_with(config, |_| {})
}

/// Builds the same headless app with asset sources registered before AssetPlugin.
pub fn build_app_with<C: VoxelWorldConfig<MaterialIndex = u8>>(
    config: C,
    configure: impl FnOnce(&mut App),
) -> App {
    let mut app = App::new();
    configure(&mut app);
    // Bevy gives each system its span as the system is added, so the
    // profiler's subscriber must be in place before any plugin adds one.
    if let Some(add_profiler) = PROFILER.get() {
        add_profiler(&mut app);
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

/// Where a scenario's camera starts and what it looks at, in place of
/// `CAMERA_START` looking along the diagonal of the sine terrain.
#[derive(Resource, Clone, Copy)]
pub struct CameraStart {
    pub at: Vec3,
    pub target: Vec3,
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

pub fn chunk_count<C: VoxelWorldConfig>(app: &mut App) -> usize {
    let world = app.world_mut();
    world.query::<&Chunk<C>>().iter(world).count()
}

/// Fraction of chunks within spawning distance of the camera that are Ready.
pub fn coverage<C: VoxelWorldConfig>(app: &mut App, offsets: &[IVec3]) -> f64 {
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

fn near_offsets() -> Vec<IVec3> {
    offsets_within(NEAR_DISTANCE)
}

pub fn offsets_within(r: i32) -> Vec<IVec3> {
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

// --- Streaming -------------------------------------------------------------

pub type Metrics = BTreeMap<String, f64>;

pub struct StreamIn {
    pub time_ms: f64,
    /// Time until every chunk within `NEAR_DISTANCE` of the camera was Ready, or
    /// `time_ms` if that never happened.
    pub near_time_ms: f64,
    pub frames: u32,
    /// Duration of each frame up to the last lifecycle change.
    pub frame_times: Vec<f64>,
}

/// Runs frames until the lifecycle has been quiet for `SETTLE_FRAMES`, for
/// at most `MAX_FRAMES`, or for at most `IN_VIEW_CAP` of wall-clock time in a
/// world that spawns only the chunks in view.
pub fn stream_in<C: VoxelWorldConfig>(app: &mut App) -> StreamIn {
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

pub fn percentile(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[cfg(feature = "light_propagation")]
pub fn light_is_settled<C: VoxelWorldConfig>(app: &mut App) -> bool {
    let mut state = SystemState::<VoxelWorld<C>>::new(app.world_mut());
    state.get(app.world()).unwrap().light_is_settled()
}

/// Runs frames after a stream until the world's light is settled, for at
/// most a minute. Returns how long that took, in milliseconds.
#[cfg(feature = "light_propagation")]
pub fn settle_light<C: VoxelWorldConfig>(app: &mut App) -> f64 {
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
pub struct LitStreamIn {
    /// As `stream_in`'s.
    pub stream: StreamIn,
    /// Time until the chunk lifecycle was quiet and light settled, whichever
    /// came later.
    pub settled_ms: f64,
    /// Time until the lifecycle was quiet and no relight was queued, running
    /// or waiting to land, whichever came later: `settled_ms` without the
    /// sky probes and fill probes that run on after the stream.
    pub relit_ms: f64,
    /// Whether the wall-clock cap ended the run before light settled.
    pub capped: bool,
}

/// Runs frames until the lifecycle has been quiet and light settled for
/// `SETTLE_FRAMES`, or for at most `cap` of wall-clock time. Relights and
/// sky and fill probes count, and so do the remeshes they cause.
///
/// Calls `at_quiet` once, on the first frame the lifecycle has been quiet for
/// `SETTLE_FRAMES`, where `stream_in` would have stopped.
#[cfg(feature = "light_propagation")]
pub fn stream_in_settled<C: VoxelWorldConfig>(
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

// --- Repeated runs and twin rows -------------------------------------------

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
pub fn run_repeatedly(runs: usize, scenario: impl Fn() -> Metrics) -> Metrics {
    let samples: Vec<Metrics> = (0..runs).map(|_| scenario()).collect();
    summarise(&samples)
}

/// Sums up the `samples` of repeated runs as `run_repeatedly` describes.
pub fn summarise(samples: &[Metrics]) -> Metrics {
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

/// The ratio caps of a translucent row to its opaque twin in the same bench
/// run, each as a metric and the most its ratio may be: see `twin_gates`.
///
/// The caps allow more variation in elapsed time than in counts of work.
pub struct TwinCaps {
    /// Counts of work, held as the ratio of the medians over the runs.
    pub counts: &'static [(&'static str, f64)],
    /// Times, held as the median of the ratios of each run.
    pub times: &'static [(&'static str, f64)],
}

/// Returns the name of the opaque twin of the translucent row `row`.
pub fn twin_of(row: &str) -> String {
    format!("{row}_opaque")
}

/// Returns the runs of the translucent row `row` and of its opaque twin,
/// each summed up as `run_repeatedly` sums up runs.
pub fn summarise_twins(rows: &[Metrics], twins: &[Metrics]) -> Metrics {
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
pub fn twin_gates(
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

// --- Gating ----------------------------------------------------------------

/// How `compare` gates a metric.
pub enum Gate {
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
fn compare(bench: &Bench, before: &Metrics, after: &Metrics) -> bool {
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
        let verdict = match (bench.gate)(key) {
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
    for &(unlit, lit, gated) in bench.on_gate {
        let (Some(b), Some(a)) = (before.get(unlit), after.get(lit)) else {
            continue;
        };
        let change = (a - b) / b;
        let verdict = if !gated {
            "report"
        } else if change > bench.on_gate_limit || a.is_nan() {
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
    for &(top, bottom) in bench.ratio_lines {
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

// --- Storage ---------------------------------------------------------------

/// Returns the file in `dir` that holds the results of the run `label`.
fn results_path(dir: &Path, label: &str) -> PathBuf {
    dir.join(format!("{label}.json"))
}

/// Returns the file in `dir` that holds the binary saved as `name`.
fn binary_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}-bin"))
}

fn save(dir: &Path, label: &str, metrics: &Metrics) {
    let path = results_path(dir, label);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let body: Vec<String> = metrics
        .iter()
        .map(|(key, value)| format!("  \"{key}\": {value}"))
        .collect();
    std::fs::write(&path, format!("{{\n{}\n}}\n", body.join(",\n"))).unwrap();
    eprintln!("wrote {}", path.display());
}

/// Reads the flat `{"key": number}` files written by `save`.
fn load(dir: &Path, label: &str) -> Metrics {
    let path = results_path(dir, label);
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
fn load_all(dir: &Path, labels: &str) -> Metrics {
    let samples: Vec<Metrics> = labels.split(',').map(|label| load(dir, label)).collect();
    combine(&samples, |_, values| percentile(values, 0.5))
}

fn save_binary(dir: &Path, name: &str) {
    let path = binary_path(dir, name);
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
fn ab(bench: &Bench, baseline: &str, only: Option<&str>) -> bool {
    let baseline = binary_path(&bench.results, baseline);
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
    compare(
        bench,
        &load_all(&bench.results, &before.join(",")),
        &load_all(&bench.results, &after.join(",")),
    )
}

// --- Command line ----------------------------------------------------------

/// Runs the command line of `bench`: see its usage below.
pub fn main(bench: Bench) {
    THREAD_START.get_or_init(|| bench.on_thread_start);
    (bench.on_thread_start)();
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
            let metrics = (bench.run)(rest.first().copied());
            for (key, value) in &metrics {
                println!("{key:<38} {value:>12.3}");
            }
            save(&bench.results, label, &metrics);
        }
        ["compare", before, after] => {
            let before = load_all(&bench.results, before);
            let after = load_all(&bench.results, after);
            if !compare(&bench, &before, &after) {
                std::process::exit(1);
            }
        }
        ["profile", scenario] => {
            let Some(profiler) = bench.profiler else {
                eprintln!("profile needs a Tracy build: add `--features trace_tracy`");
                std::process::exit(2);
            };
            PROFILER.get_or_init(|| profiler);
            for (key, value) in &(bench.run)(Some(scenario)) {
                println!("{key:<38} {value:>12.3}");
            }
        }
        ["save-binary", name] => save_binary(&bench.results, name),
        ["ab", baseline, rest @ ..] if rest.len() <= 1 => {
            if !ab(&bench, baseline, rest.first().copied()) {
                std::process::exit(1);
            }
        }
        [] => {}
        _ => {
            eprintln!(
                "usage: {} run <label> [<scenario>,…] | compare <before> <after> \
                 | save-binary <name> | ab <baseline> [<scenario>,…] | profile <scenario>\n\
                 \n\
                 `ab` with a scenario list runs only those scenarios in both builds, as a quick \
                 check; the run without a list is the binding one. `compare` and `ab` print a \
                 metric found in one build only as `new` (after only) or `gone` (before only), \
                 and print the ratio lines of the bench; neither kind gates anything.",
                bench.name
            );
            std::process::exit(2);
        }
    }
}
