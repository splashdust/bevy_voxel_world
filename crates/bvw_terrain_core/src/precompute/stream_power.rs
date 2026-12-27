//! Precomputing stream power
//!
//! This module samples the surface below an erosion step and solves for the
//! change in height at each node. [`inputs`](StreamPowerPass::inputs) hashes
//! those samples, including earlier erosion, with the stream power settings,
//! noise fields used by erodibility and sea level.
//!
//! For each region of columns, [`region`](StreamPowerResult::region) hashes
//! the nodes needed for interpolation. On each axis they extend one node
//! before the first cell and two beyond the last.

use std::sync::Arc;

use bvw_world_file::part_index::ColumnsKey;
use uuid::Uuid;

use super::inputs::{InputsHash, Writing};
use super::pass::PassResult;
use crate::cue_map::PaintedMaps;
use crate::settings::{StackEntryKind, StreamPower, TerrainSettings};
use crate::stream_power::{Change, NodeGrid, Solver, solve};
use crate::surface::Surface;

/// An erosion step's stream power, as a pass over the whole world.
#[derive(Clone, Debug)]
pub(crate) struct StreamPowerPass {
    /// The erosion step's key.
    step: Uuid,
    settings: Arc<TerrainSettings>,
    power: StreamPower,
    grid: NodeGrid,
}

/// What stream power gives: its erosion step's key, and its change.
#[derive(Clone, Debug)]
pub(crate) struct StreamPowerResult {
    pub step: Uuid,
    pub grid: NodeGrid,
    pub change: Arc<Change>,
}

/// Returns the stream power passes of `settings`, one per enabled erosion
/// step with stream power on, from the lowest in the stack up.
pub(crate) fn passes(settings: &TerrainSettings) -> Vec<StreamPowerPass> {
    let shared = Arc::new(settings.clone());
    settings
        .stack
        .iter()
        .filter(|entry| entry.enabled)
        .filter_map(|entry| match &entry.kind {
            StackEntryKind::ErosionStep(step) if step.stream_power.enabled => {
                Some(StreamPowerPass {
                    step: entry.key,
                    settings: Arc::clone(&shared),
                    power: step.stream_power.clone(),
                    grid: NodeGrid::new(
                        &settings.rectangle,
                        step.stream_power.node_spacing,
                    ),
                })
            }
            _ => None,
        })
        .collect()
}

/// Returns the grid of the erosion step `step`'s stream power in
/// `settings`, if it's an enabled erosion step with stream power on.
pub(crate) fn grid_of(settings: &TerrainSettings, step: Uuid) -> Option<NodeGrid> {
    settings.stack.iter().find_map(|entry| match &entry.kind {
        StackEntryKind::ErosionStep(erosion)
            if entry.key == step && entry.enabled && erosion.stream_power.enabled =>
        {
            NodeGrid::checked(&settings.rectangle, erosion.stream_power.node_spacing)
        }
        _ => None,
    })
}

impl StreamPowerPass {
    /// Returns its erosion step's key.
    pub fn step(&self) -> Uuid {
        self.step
    }

    /// Returns how many steps it works in.
    pub fn steps(&self) -> usize {
        usize::try_from(self.power.steps).unwrap_or(usize::MAX)
    }

    /// Returns the hash of what it reads, given the results of the passes
    /// before it, `earlier`: see [`super::inputs::stream_power`].
    pub fn inputs(&self, earlier: &[&PassResult], maps: &PaintedMaps) -> InputsHash {
        super::inputs::stream_power(&self.settings, self.step, earlier, maps, &self.grid)
    }

    /// Returns whether `result` fits its grid, so a run may take it as its
    /// kept result.
    pub fn fits(&self, result: &StreamPowerResult) -> bool {
        result.step == self.step && result.grid == self.grid
    }

    /// Works it out, given the results of the passes before it and the
    /// cells of the value maps the settings enable, `maps`: samples
    /// its nodes, on up to `threads` threads, then runs its steps, calling
    /// `proceed` before each row it samples, through each step, and
    /// `stepped` after each step. Gives none when `proceed` returns false.
    pub fn work_out(
        &self,
        earlier: &[&PassResult],
        maps: &PaintedMaps,
        threads: usize,
        proceed: &(dyn Fn() -> bool + Sync),
        stepped: &dyn Fn(),
    ) -> Option<StreamPowerResult> {
        let mut surface = Surface::with_painted_maps(&self.settings, maps);
        for result in earlier {
            if let Some(result) = result.stream_power() {
                surface.set_stream_power(result.step, Arc::clone(&result.change));
            }
        }
        let (starting, erodibility) = self.sample(&surface, threads, proceed)?;
        let solver = Solver {
            grid: &self.grid,
            settings: &self.power,
            erodibility: &erodibility,
            sea_level: self.settings.sea_level,
        };
        let solved = solve(solver, &starting, &mut || proceed(), &mut || stepped())?;
        let change = Change::between(self.grid.counts(), &starting, &solved.heights);
        Some(StreamPowerResult {
            step: self.step,
            grid: self.grid,
            change: Arc::new(change),
        })
    }

    /// Returns each node's starting height and erodibility, in rows along
    /// x, worked out on up to `threads` threads, a row of nodes together as
    /// a tile works its columns out, each node getting the bits it gets
    /// alone, so the count changes no bit, or none if `proceed` returns
    /// false before a row.
    fn sample(
        &self,
        surface: &Surface,
        threads: usize,
        proceed: &(dyn Fn() -> bool + Sync),
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let [nx, nz] = self.grid.counts();
        let stopped = std::sync::atomic::AtomicBool::new(false);
        let row = |b: usize, heights: &mut [f64], erodibility: &mut [f64]| {
            if stopped.load(std::sync::atomic::Ordering::Relaxed) || !proceed() {
                stopped.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            // The row's nodes together, as live columns work a tile out, so
            // the gully filters below share the surfaces at their pivots.
            let columns: Vec<[i32; 2]> =
                (0..nx).map(|a| self.grid.column([a, b])).collect();
            let sampled = surface
                .below_step_columns(self.step, &columns, &self.power.erodibility)
                .expect("the pass's step is in the stack");
            for (a, (height, k)) in sampled.into_iter().enumerate() {
                heights[a] = height;
                erodibility[a] = k;
            }
        };
        let mut heights = vec![0.0; nx * nz];
        let mut erodibility = vec![0.0; nx * nz];
        let threads = threads.clamp(1, nz);
        if cfg!(target_arch = "wasm32") || threads == 1 {
            for (b, (heights, erodibility)) in heights
                .chunks_mut(nx)
                .zip(erodibility.chunks_mut(nx))
                .enumerate()
            {
                row(b, heights, erodibility);
            }
        } else {
            let rows_each = nz.div_ceil(threads);
            std::thread::scope(|scope| {
                for (part, (heights, erodibility)) in heights
                    .chunks_mut(nx * rows_each)
                    .zip(erodibility.chunks_mut(nx * rows_each))
                    .enumerate()
                {
                    let row = &row;
                    scope.spawn(move || {
                        for (at, (heights, erodibility)) in heights
                            .chunks_mut(nx)
                            .zip(erodibility.chunks_mut(nx))
                            .enumerate()
                        {
                            row(part * rows_each + at, heights, erodibility);
                        }
                    });
                }
            });
        }
        match stopped.into_inner() {
            true => None,
            false => Some((heights, erodibility)),
        }
    }
}

impl StreamPowerResult {
    /// Returns the hash of the changes that the region of columns `key`
    /// reads, in `settings`: at the nodes from one before its columns'
    /// cells to two after them on each axis, its columns being those
    /// within the terrain rectangle.
    pub fn region(
        &self,
        key: ColumnsKey,
        region_edge: u32,
        settings: &TerrainSettings,
    ) -> InputsHash {
        let mut writing = Writing::new("bvw_terrain stream power: one region");
        let Some(grid) = grid_of(settings, self.step) else {
            return writing.finish();
        };
        let span = i64::from(region_edge) << key.level;
        let from = [key.position.x, key.position.y]
            .map(|along| i64::from(along) * i64::from(region_edge));
        let rectangle = &settings.rectangle;
        let clip = |axis: usize, least: i64, most: i64| {
            let first = from[axis].max(least);
            let last = (from[axis] + span - 1).min(most - 1);
            (first <= last).then_some([first, last])
        };
        let (Some(x), Some(z)) = (
            clip(0, rectangle.from.x, rectangle.to.x),
            clip(1, rectangle.from.z, rectangle.to.z),
        ) else {
            return writing.finish();
        };
        // The gully filters above the step read the surface it leaves at the
        // columns that hold their pivots, which lie farther from the region's
        // columns than the columns themselves.
        let at = settings
            .stack
            .iter()
            .position(|entry| entry.key == self.step)
            .unwrap_or(settings.stack.len());
        let pad = super::inputs::gully_reach(settings, at, settings.stack.len());
        let [a0, a1] = grid.nodes_read(0, x[0] - pad, x[1] + pad);
        let [b0, b1] = grid.nodes_read(1, z[0] - pad, z[1] + pad);
        writing
            .number(a0 as i64)
            .number(a1 as i64)
            .number(b0 as i64)
            .number(b1 as i64);
        let [nx, _] = self.change.counts();
        let steps = self.change.steps();
        let mut bytes = Vec::with_capacity((a1 - a0 + 1) * (b1 - b0 + 1) * 4);
        for b in b0..=b1 {
            for value in &steps[b * nx + a0..=b * nx + a1] {
                bytes.extend(value.to_le_bytes());
            }
        }
        writing.bytes(&bytes).finish()
    }
}
