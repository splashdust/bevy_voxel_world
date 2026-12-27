//! Running the terrain precompute
//!
//! This module schedules the stages on worker threads and hands completed
//! results to the caller. A run can pause and resume. Dropping it cancels the
//! remaining work.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use bvw_world_file::precomputed_terrain::column_planes::BuiltInPlane;
use bvw_world_file::precomputed_terrain::{CueReading, PlaneLists};

use super::bounds::hint_bounds;
use super::pass::{KeptResult, Pass, PassResult, passes};
use super::plan::{ColumnsPlan, PassStage, earlier, keep_passes, plan_columns, usable};
use super::region::{Exact, Job, RegionOutput, regions, within_i32};
use super::result::{Object, PrecomputedTerrain, StageTime, Work};
use super::{Input, Options, Stage, TOP_LEVEL, painted_maps};
use crate::cue_map::PaintedMaps;

/// A run of the terrain precompute, started by
/// [`precompute`](super::precompute).
///
/// It goes through its [stages](Self::stages) in order, and hands over each
/// stage's result as it lands, through [`take_landed`](Self::take_landed).
/// [`result_so_far`](Self::result_so_far) gives what it has at any time.
/// [`pause`](Self::pause) and [`resume`](Self::resume) hold its threads
/// between units of work. Dropping it cancels it: its threads stop at their
/// next unit of work and exit.
pub struct Run {
    shared: Arc<Shared>,
    /// Whether the run's work is the waiting thread's, since the run has no
    /// thread of its own.
    on_wait: bool,
}

/// How far a run has come.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    /// The stage it's in, as an index into [`Run::stages`].
    pub stage: usize,
    /// How far through that stage it is, from 0 to 1.
    pub fraction: f64,
}

/// Where a stage of a run is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StageProgress {
    /// Its result is the previous result's, taken as it is.
    Kept,
    /// It waits for the stages before it.
    Waiting,
    /// It's running, and is this far through, from 0 to 1.
    Running(f64),
    /// It has landed, and took this time.
    Landed(StageTime),
}

/// A stage's result, as a run hands it over when it lands.
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "a stage's result lands once, and boxing a kept result would change this public enum"
)]
pub enum StageResult {
    /// A pass over the whole world's kept result.
    Pass(KeptResult),
    /// The precomputed columns' stage's: the finished terrain.
    Columns(Arc<PrecomputedTerrain>),
}

/// A stage that has landed, with its result.
#[derive(Clone, Debug)]
pub struct Landed {
    /// The stage.
    pub stage: Stage,
    /// Its result.
    pub result: StageResult,
    /// How long it took, or for a columns' stage that had nothing to work
    /// out, the time its previous result records.
    pub time: StageTime,
}

/// What a run's threads share.
struct Shared {
    input: Input,
    /// The cells of the value maps the input's settings enable.
    painted: PaintedMaps,
    /// The previous result, when the run may take it as one.
    previous: Option<Arc<PrecomputedTerrain>>,
    passes: Vec<Pass>,
    stages: Vec<Stage>,
    /// How many threads a pass may work on.
    threads: usize,
    cancelled: AtomicBool,
    paused: Mutex<bool>,
    resumed: Condvar,
    state: Mutex<State>,
    /// Told when the stage moves on or the run ends.
    changed: Condvar,
    /// The steps of the running pass done.
    steps: AtomicUsize,
    columns: OnceLock<ColumnsWork>,
}

/// Where a run is.
struct State {
    /// The stage it's in, an index into the stages, or their count once
    /// it has ended.
    stage: usize,
    /// Whether a thread works the running pass out.
    claimed: bool,
    /// Each pass's stage's result, once kept or landed.
    passes: Vec<Option<PassStage>>,
    landed: VecDeque<Landed>,
    finish: Finish,
}

/// Where a run's result is.
enum Finish {
    Working,
    Done(Arc<PrecomputedTerrain>),
    /// A thread panicked, so no result comes.
    Failed,
}

/// The precomputed columns' stage's work.
struct ColumnsWork {
    plan: ColumnsPlan,
    /// The job, unless there's nothing to work out.
    job: Option<Job>,
    items: Vec<Item>,
    outputs: Vec<OnceLock<ItemOutput>>,
    next: AtomicUsize,
    done: AtomicUsize,
    clock: Clock,
}

/// A unit of the columns' stage's work, by the region of columns' place in
/// the plan.
#[derive(Clone, Copy)]
enum Item {
    /// Work the region out.
    WorkOut(usize),
    /// Decode a level-0 region kept from the previous result, for its
    /// chunk columns' bounds.
    Decode(usize),
}

/// What a unit of the columns' stage's work gives.
enum ItemOutput {
    WorkedOut(RegionOutput),
    Decoded(Vec<Option<Exact>>),
}

impl Run {
    /// Starts the run of checked `input`.
    pub(super) fn start(input: Input, options: Options) -> Self {
        let previous = usable(&input, options.previous.clone());
        let passes = passes(&input.settings);
        let mut stages: Vec<Stage> = passes.iter().map(Pass::stage).collect();
        stages.push(Stage::Columns);
        let mut kept = vec![None; passes.len()];
        let painted = painted_maps(&input);
        let first = keep_passes(&passes, &painted, previous.as_deref(), &mut kept, 0);
        let shared = Arc::new(Shared {
            input,
            painted,
            previous,
            passes,
            stages,
            threads: match cfg!(target_arch = "wasm32") {
                true => 1,
                false => options.threads.max(1),
            },
            cancelled: AtomicBool::new(false),
            paused: Mutex::new(false),
            resumed: Condvar::new(),
            state: Mutex::new(State {
                stage: first,
                claimed: false,
                passes: kept,
                landed: VecDeque::new(),
                finish: Finish::Working,
            }),
            changed: Condvar::new(),
            steps: AtomicUsize::new(0),
            columns: OnceLock::new(),
        });
        // A run whose passes are all kept starts with the columns' stage,
        // which may have nothing to work out: it then ends at once.
        let units = if first == shared.passes.len() {
            let work = shared.columns.get_or_init(|| shared.plan_columns());
            if work.items.is_empty() {
                shared.finish_columns(work);
                return Self {
                    shared,
                    on_wait: false,
                };
            }
            work.items.len()
        } else {
            regions(
                within_i32(&shared.input.settings.rectangle),
                shared.input.region_edge,
            )
            .len()
        };
        let mut spawned = 0;
        if cfg!(not(target_arch = "wasm32")) {
            let threads = options.threads.clamp(1, units.max(1));
            for _ in 0..threads {
                let shared = Arc::clone(&shared);
                let hook = options.on_thread_start.clone();
                let thread = std::thread::Builder::new()
                    .name("bvw terrain precompute".into())
                    .spawn(move || {
                        if let Some(hook) = hook {
                            hook();
                        }
                        shared.work();
                    });
                if thread.is_ok() {
                    spawned += 1;
                }
            }
        }
        Self {
            shared,
            on_wait: spawned == 0,
        }
    }

    /// Returns the run's stages, in order: the passes over the whole world,
    /// then the precomputed columns.
    pub fn stages(&self) -> &[Stage] {
        &self.shared.stages
    }

    /// Returns how far the run has come: the stage it's in, and how far
    /// through it, from 0 to 1. A finished run is at the end of its last
    /// stage. It doesn't move while the run is paused.
    pub fn progress(&self) -> Progress {
        let shared = &self.shared;
        let state = shared.state();
        let last = shared.stages.len() - 1;
        if !matches!(state.finish, Finish::Working) {
            return Progress {
                stage: last,
                fraction: 1.0,
            };
        }
        Progress {
            stage: state.stage.min(last),
            fraction: shared.fraction(&state),
        }
    }

    /// Returns where each of the run's stages is, in stage order.
    pub fn stage_progress(&self) -> Vec<StageProgress> {
        let shared = &self.shared;
        let state = shared.state();
        let mut progress: Vec<StageProgress> = state
            .passes
            .iter()
            .enumerate()
            .map(|(at, stage)| match stage {
                Some(stage) if stage.landed => StageProgress::Landed(
                    stage.time.expect("a landed stage has its time"),
                ),
                Some(_) => StageProgress::Kept,
                None if at == state.stage => {
                    StageProgress::Running(shared.fraction(&state))
                }
                None => StageProgress::Waiting,
            })
            .collect();
        let columns = match &state.finish {
            Finish::Done(terrain) => {
                let time = terrain
                    .stage_times
                    .iter()
                    .find(|(stage, _)| *stage == Stage::Columns)
                    .map(|(_, time)| *time);
                match (terrain.work.regions > 0 || terrain.work.hint_bounds, time) {
                    (true, Some(time)) => StageProgress::Landed(time),
                    _ => StageProgress::Kept,
                }
            }
            _ if state.stage == shared.passes.len() => {
                StageProgress::Running(shared.fraction(&state))
            }
            _ => StageProgress::Waiting,
        };
        progress.push(columns);
        progress
    }

    /// Returns the results of the stages that have landed since it was last
    /// called, in stage order, each once. A pass's stage gives its kept
    /// result, and the precomputed columns' stage the finished
    /// [`PrecomputedTerrain`], which it always gives, even when it had
    /// nothing to work out. A pass kept from the previous result doesn't
    /// land.
    pub fn take_landed(&self) -> Vec<Landed> {
        self.shared.state().landed.drain(..).collect()
    }

    /// Returns its result so far: the previous result, if the run may take
    /// it as one, with every stage's result that has landed in place of its
    /// own, under the run's settings. Once the run has finished, it's the
    /// result. A new run given it as its previous result keeps the stages
    /// that landed.
    pub fn result_so_far(&self) -> PrecomputedTerrain {
        let shared = &self.shared;
        let state = shared.state();
        if let Finish::Done(terrain) = &state.finish {
            return PrecomputedTerrain::clone(terrain);
        }
        let mut so_far = match &shared.previous {
            Some(previous) => PrecomputedTerrain::clone(previous),
            None => PrecomputedTerrain::nothing(&shared.input),
        };
        so_far.settings = shared.input.settings.clone();
        so_far.materials = shared.input.materials.clone();
        so_far.work = Work::default();
        so_far.worked_out = vec![0; usize::from(TOP_LEVEL) + 1];
        for (pass, stage) in shared.passes.iter().zip(&state.passes) {
            let Some(stage) = stage.as_ref().filter(|stage| stage.landed) else {
                continue;
            };
            so_far.work.passes += 1;
            let name = &stage.kept.name;
            match so_far
                .kept_results
                .iter_mut()
                .find(|kept| kept.name == *name)
            {
                Some(kept) => *kept = stage.kept.clone(),
                None => so_far.kept_results.push(stage.kept.clone()),
            }
            let timed = pass.stage();
            so_far.stage_times.retain(|(stage, _)| *stage != timed);
            if let Some(time) = stage.time {
                so_far.stage_times.push((timed, time));
            }
        }
        so_far
    }

    /// Pauses the run: each of its threads finishes the unit of work it's
    /// on, a region of columns or a pass's step, then waits, without
    /// spinning, until the run is resumed or dropped.
    pub fn pause(&self) {
        *self.shared.paused() = true;
    }

    /// Resumes a paused run.
    pub fn resume(&self) {
        *self.shared.paused() = false;
        self.shared.resumed.notify_all();
    }

    /// Returns whether the run is paused.
    pub fn is_paused(&self) -> bool {
        *self.shared.paused()
    }

    /// Returns whether the run has finished, so [`wait`](Self::wait)
    /// returns at once. A run with no thread of its own finishes only when
    /// waited for, unless it had nothing to work out.
    pub fn is_finished(&self) -> bool {
        !matches!(self.shared.state().finish, Finish::Working)
    }

    /// Waits for the run's result. On a target without threads, it does the
    /// run's work on this thread, in the order one thread of the run would,
    /// and resumes a paused run first, since it couldn't go on.
    ///
    /// # Panics
    ///
    /// If one of the run's threads panicked.
    pub fn wait(self) -> PrecomputedTerrain {
        if self.on_wait {
            self.resume();
            self.shared.work();
        }
        let mut state = self.shared.state();
        loop {
            match &state.finish {
                Finish::Done(terrain) => return PrecomputedTerrain::clone(terrain),
                Finish::Working => {
                    state = self
                        .shared
                        .changed
                        .wait(state)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
                Finish::Failed => panic!("a thread of the terrain precompute panicked"),
            }
        }
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.shared.cancel();
    }
}

/// Marks the run failed if its thread panics.
struct PanicGuard<'a>(&'a Shared);

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.state().finish = Finish::Failed;
            self.0.cancel();
        }
    }
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn paused(&self) -> MutexGuard<'_, bool> {
        self.paused
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Cancels the run, waking every thread that waits.
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        // Taking each lock before telling its waiters means none of them
        // can miss the cancel between checking for it and waiting.
        drop(self.paused());
        self.resumed.notify_all();
        drop(self.state());
        self.changed.notify_all();
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Waits while the run is paused. Returns whether it goes on, rather
    /// than being cancelled.
    fn proceed(&self) -> bool {
        let mut paused = self.paused();
        while *paused && !self.is_cancelled() {
            paused = self
                .resumed
                .wait(paused)
                .unwrap_or_else(|poison| poison.into_inner());
        }
        !self.is_cancelled()
    }

    /// Returns how far through the stage it's in the run is.
    fn fraction(&self, state: &State) -> f64 {
        if state.stage < self.passes.len() {
            let steps = self.passes[state.stage].steps().max(1);
            return self.steps.load(Ordering::Relaxed).min(steps) as f64 / steps as f64;
        }
        match self.columns.get() {
            Some(work) if !work.items.is_empty() => {
                let total = work.items.len();
                let done = work.done.load(Ordering::Relaxed).min(total);
                // The last share is putting the parts together.
                done as f64 / total as f64 * 0.99
            }
            _ => 0.0,
        }
    }

    /// Works until the run ends, is cancelled or has no work left for this
    /// thread.
    fn work(&self) {
        let _guard = PanicGuard(self);
        loop {
            if !self.proceed() {
                return;
            }
            let mut state = self.state();
            if self.is_cancelled() || !matches!(state.finish, Finish::Working) {
                return;
            }
            if state.stage < self.passes.len() {
                if state.claimed {
                    // Another thread works the pass out: wait for the next
                    // stage.
                    drop(
                        self.changed
                            .wait(state)
                            .unwrap_or_else(|poison| poison.into_inner()),
                    );
                    continue;
                }
                state.claimed = true;
                let at = state.stage;
                let earlier: Vec<PassResult> =
                    earlier(&state.passes[..at]).into_iter().cloned().collect();
                drop(state);
                self.run_pass(at, &earlier);
                continue;
            }
            drop(state);
            if !self.columns_unit() {
                return;
            }
        }
    }

    /// Works out the pass at `at`, given the results before it, and lands
    /// it, unless the run is cancelled meanwhile.
    fn run_pass(&self, at: usize, earlier: &[PassResult]) {
        let pass = &self.passes[at];
        let earlier: Vec<&PassResult> = earlier.iter().collect();
        let clock = Clock::start();
        self.steps.store(0, Ordering::Relaxed);
        let inputs = pass.inputs(&earlier, &self.painted);
        let result = pass.work_out(
            &earlier,
            &self.painted,
            self.threads,
            &|| self.proceed(),
            &|| {
                self.steps.fetch_add(1, Ordering::Relaxed);
            },
        );
        let Some(result) = result else {
            return;
        };
        let time = StageTime {
            time: clock.elapsed(),
            whole: true,
        };
        let stage = pass.stage();
        let kept = KeptResult::new(stage, inputs, result);
        let mut state = self.state();
        state.passes[at] = Some(PassStage {
            kept: kept.clone(),
            time: Some(time),
            landed: true,
        });
        state.landed.push_back(Landed {
            stage,
            result: StageResult::Pass(kept),
            time,
        });
        let next = keep_passes(
            &self.passes,
            &self.painted,
            self.previous.as_deref(),
            &mut state.passes,
            at + 1,
        );
        state.stage = next;
        state.claimed = false;
        self.steps.store(0, Ordering::Relaxed);
        drop(state);
        self.changed.notify_all();
    }

    /// Returns the columns' stage's work, from the passes' results.
    fn plan_columns(&self) -> ColumnsWork {
        let results: Vec<PassResult> =
            earlier(&self.state().passes).into_iter().cloned().collect();
        let refs: Vec<&PassResult> = results.iter().collect();
        let plan =
            plan_columns(&self.input, &self.painted, self.previous.as_deref(), &refs);
        let mut items: Vec<Item> = (0..plan.regions.len())
            .filter(|at| !plan.kept[*at])
            .map(Item::WorkOut)
            .collect();
        if !plan.hint_bounds_kept {
            items.extend(
                (0..plan.regions.len())
                    .filter(|at| plan.kept[*at] && plan.regions[*at].level == 0)
                    .map(Item::Decode),
            );
        }
        let job = (!items.is_empty()).then(|| {
            Job::new(
                &self.input.settings,
                &self.painted,
                self.input.region_edge,
                results,
            )
        });
        ColumnsWork {
            outputs: items.iter().map(|_| OnceLock::new()).collect(),
            plan,
            job,
            items,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            clock: Clock::start(),
        }
    }

    /// Does one unit of the columns' stage's work, and puts the result
    /// together after the last. Returns whether there may be more.
    fn columns_unit(&self) -> bool {
        let mut planned = false;
        let work = self.columns.get_or_init(|| {
            planned = true;
            self.plan_columns()
        });
        let total = work.items.len();
        if total == 0 {
            // A pass ran again and changed nothing the columns read: the
            // thread that planned the stage puts the result together.
            if planned && !self.is_cancelled() {
                self.finish_columns(work);
            }
            return false;
        }
        let at = work.next.fetch_add(1, Ordering::Relaxed);
        if at >= total {
            return false;
        }
        let job = work.job.as_ref().expect("work to do has its job");
        let output = match work.items[at] {
            Item::WorkOut(region) => {
                ItemOutput::WorkedOut(job.region(work.plan.regions[region]))
            }
            Item::Decode(region) => {
                let key = work.plan.regions[region];
                let decoded = self
                    .previous
                    .as_ref()
                    .and_then(|previous| previous.decode(key))
                    .and_then(Result::ok)
                    .and_then(|planes| job.chunk_columns_of(key, &planes));
                match decoded {
                    Some(chunk_columns) => ItemOutput::Decoded(chunk_columns),
                    // A part that doesn't decode is worked out again.
                    None => ItemOutput::WorkedOut(job.region(key)),
                }
            }
        };
        let _ = work.outputs[at].set(output);
        if work.done.fetch_add(1, Ordering::AcqRel) + 1 == total {
            self.finish_columns(work);
            return false;
        }
        true
    }

    /// Puts the result together, from the previous result's parts and the
    /// work's outputs, and lands it.
    fn finish_columns(&self, work: &ColumnsWork) {
        let plan = &work.plan;
        let previous = self.previous.as_deref();
        let mut outputs: Vec<Option<&ItemOutput>> = vec![None; plan.regions.len()];
        for (item, output) in work.items.iter().zip(&work.outputs) {
            let (Item::WorkOut(region) | Item::Decode(region)) = *item;
            outputs[region] = output.get();
        }
        let mut shared: BTreeMap<bvw_world_file::ObjectHash, Object> = BTreeMap::new();
        let mut columns = Vec::with_capacity(plan.regions.len());
        let mut region_clamped = Vec::with_capacity(plan.regions.len());
        let mut worked_out = vec![0u64; usize::from(TOP_LEVEL) + 1];
        let mut level_zero = Vec::new();
        let mut regions_worked_out = 0;
        let mut decoded = 0;
        for (place, key) in plan.regions.iter().enumerate() {
            let kept = || {
                let previous = previous.expect("a kept region has its previous result");
                let at = previous.place_of(*key).expect("a kept region is listed");
                (previous.columns[at].1.clone(), previous.region_clamped[at])
            };
            let (object, clamped) = match outputs[place] {
                Some(ItemOutput::WorkedOut(output)) => {
                    regions_worked_out += 1;
                    worked_out[usize::from(key.level)] += u64::from(output.worked_out);
                    if key.level == 0 {
                        level_zero.push((*key, output.chunk_columns.as_slice()));
                    }
                    (
                        Object::new(Arc::from(output.bytes.as_slice())),
                        output.clamped,
                    )
                }
                Some(ItemOutput::Decoded(chunk_columns)) => {
                    decoded += 1;
                    level_zero.push((*key, chunk_columns.as_slice()));
                    kept()
                }
                None => kept(),
            };
            let object = shared.entry(object.hash()).or_insert(object).clone();
            columns.push((*key, object));
            region_clamped.push(clamped);
        }
        let (hint_bounds_object, bounds_planes) = match (&work.job, plan.hint_bounds_kept)
        {
            (Some(job), false) => {
                let bounds = hint_bounds(job, &level_zero);
                let object = Object::new(Arc::from(
                    bvw_world_file::Compression::Deflate
                        .compress(bounds.encode())
                        .as_slice(),
                ));
                (object, bounds.plane_names())
            }
            _ => {
                let previous =
                    previous.expect("kept hint bounds have their previous result");
                (
                    previous
                        .hint_bounds
                        .clone()
                        .expect("kept hint bounds are held"),
                    previous.bounds_planes.clone(),
                )
            }
        };
        let lists = match &work.job {
            Some(job) => PlaneLists {
                planes: BuiltInPlane::ALL
                    .iter()
                    .map(|plane| plane.name().to_owned())
                    .collect(),
                fields: job
                    .surface
                    .kept_fields()
                    .iter()
                    .map(|key| key.to_string())
                    .collect(),
                cue_readings: job
                    .surface
                    .kept_cue_readings()
                    .into_iter()
                    .map(|(cue, reading)| CueReading {
                        cue: cue.to_string(),
                        reading: reading.name().to_owned(),
                    })
                    .collect(),
                value_maps: job
                    .surface
                    .kept_value_maps()
                    .iter()
                    .map(|key| key.to_string())
                    .collect(),
            },
            None => previous
                .expect("a run with nothing to work out has its previous result")
                .lists
                .clone(),
        };
        let mut kept_results = Vec::new();
        let mut stage_times = Vec::new();
        let mut passes_run = 0;
        let stages = self.state().passes.clone();
        for (pass, stage) in self.passes.iter().zip(&stages) {
            let stage_result = stage.as_ref().expect("every pass has its result");
            passes_run += usize::from(stage_result.landed);
            kept_results.push(stage_result.kept.clone());
            if let Some(time) = stage_result.time {
                stage_times.push((pass.stage(), time));
            }
        }
        let columns_time = match work.items.is_empty() {
            true => previous.and_then(|previous| {
                previous
                    .stage_times
                    .iter()
                    .find(|(stage, _)| *stage == Stage::Columns)
                    .map(|(_, time)| *time)
            }),
            false => Some(StageTime {
                time: work.clock.elapsed(),
                whole: regions_worked_out == plan.regions.len(),
            }),
        };
        if let Some(time) = columns_time {
            stage_times.push((Stage::Columns, time));
        }
        let terrain = Arc::new(PrecomputedTerrain {
            settings: self.input.settings.clone(),
            materials: self.input.materials.clone(),
            region_edge: self.input.region_edge,
            columns,
            region_inputs: plan.region_inputs.iter().copied().map(Some).collect(),
            region_clamped,
            columns_inputs: Some(plan.every_column),
            columns_made_by: crate::MADE_BY.to_owned(),
            lists,
            top_level: TOP_LEVEL,
            hint_bounds: Some(hint_bounds_object),
            bounds_planes,
            hint_bounds_inputs: Some(plan.hint_bounds_inputs),
            hint_bounds_made_by: crate::MADE_BY.to_owned(),
            kept_results,
            stored_water: None,
            stored_paint: None,
            stage_times,
            worked_out,
            work: Work {
                passes: passes_run,
                regions: regions_worked_out,
                decoded,
                hint_bounds: !plan.hint_bounds_kept,
            },
        });
        let mut state = self.state();
        state.landed.push_back(Landed {
            stage: Stage::Columns,
            result: StageResult::Columns(Arc::clone(&terrain)),
            time: columns_time.unwrap_or(StageTime {
                time: Duration::ZERO,
                whole: false,
            }),
        });
        state.stage = self.stages.len();
        state.finish = Finish::Done(terrain);
        drop(state);
        self.changed.notify_all();
    }
}

/// A clock for a stage's time. On `wasm32-unknown-unknown`, which has no
/// clock, every time is 0.
#[derive(Clone, Copy)]
struct Clock {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl Clock {
    fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed = self.start.elapsed();
        #[cfg(target_arch = "wasm32")]
        let elapsed = Duration::ZERO;
        elapsed
    }
}
