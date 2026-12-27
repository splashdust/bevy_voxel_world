//! Reusing precomputed results
//!
//! This module plans which stages and regions can reuse previous results and
//! which need new calculations.

use std::sync::Arc;

use bvw_world_file::part_index::ColumnsKey;

use super::inputs::{self, InputsHash};
use super::pass::{KeptResult, Pass, PassResult, passes};
use super::region::{regions, within_i32};
use super::result::{PrecomputedTerrain, StageTime};
use super::{Input, Stage};
use crate::cue_map::PaintedMaps;
use crate::value_map::Within;

/// Returns `previous` if a run of `input` may take it as its previous
/// result: this release made every part it holds, and its settings name
/// the algorithm version `input`'s do.
pub(super) fn usable(
    input: &Input,
    previous: Option<Arc<PrecomputedTerrain>>,
) -> Option<Arc<PrecomputedTerrain>> {
    previous.filter(|previous| {
        previous.made_by_this_release()
            && previous.settings.algorithm_version == input.settings.algorithm_version
    })
}

/// A pass's stage's result, taken from the previous result or landed.
#[derive(Clone, Debug)]
pub(super) struct PassStage {
    pub kept: KeptResult,
    pub time: Option<StageTime>,
    /// Whether this run worked it out.
    pub landed: bool,
}

impl PassStage {
    /// Returns its result, decoded.
    pub fn result(&self) -> &PassResult {
        self.kept
            .decoded
            .as_ref()
            .expect("a pass's stage holds a result this release decodes")
    }
}

/// Takes the results of `passes`, which read the value maps' cells `maps`,
/// from `previous`, from the pass at `from` on, as long as each one's inputs, given the results before it in
/// `results`, match its kept result's there, and it holds what the columns
/// read of it: a rivers and lakes result decoded from its kept change alone
/// doesn't, so that pass runs. Returns where the first pass that runs is, or
/// the count of passes when none does.
pub(super) fn keep_passes(
    passes: &[Pass],
    maps: &PaintedMaps,
    previous: Option<&PrecomputedTerrain>,
    results: &mut [Option<PassStage>],
    from: usize,
) -> usize {
    keep_passes_with(passes, maps, previous, results, (from, false))
}

/// Takes the results of `passes` as [`keep_passes`] does, from the pass at
/// the first of `(from, dry)`, and where `dry` is true, takes a rivers and
/// lakes result that holds the change alone too.
pub(super) fn keep_passes_with(
    passes: &[Pass],
    maps: &PaintedMaps,
    previous: Option<&PrecomputedTerrain>,
    results: &mut [Option<PassStage>],
    (from, dry): (usize, bool),
) -> usize {
    let Some(previous) = previous else {
        return from;
    };
    for at in from..passes.len() {
        let pass = &passes[at];
        let inputs = pass.inputs(&earlier(&results[..at]), maps);
        let stage = pass.stage();
        let name = stage.name().unwrap_or_default();
        let kept = previous.kept_result(&name).filter(|kept| {
            kept.usable(inputs)
                .is_some_and(|result| pass.fits(result, dry))
        });
        let Some(kept) = kept else {
            return at;
        };
        let time = previous
            .stage_times
            .iter()
            .find(|(timed, _)| *timed == stage)
            .map(|(_, time)| *time);
        results[at] = Some(PassStage {
            kept: kept.clone(),
            time,
            landed: false,
        });
    }
    passes.len()
}

/// Returns the results of the passes `results` holds, in stage order.
pub(super) fn earlier(results: &[Option<PassStage>]) -> Vec<&PassResult> {
    results
        .iter()
        .map(|stage| {
            stage
                .as_ref()
                .expect("every earlier pass has its result")
                .result()
        })
        .collect()
}

/// What the precomputed columns' stage keeps of a previous result, and what
/// it works out again.
#[derive(Clone, Debug)]
pub(super) struct ColumnsPlan {
    /// The hash of what every column reads.
    pub every_column: InputsHash,
    /// Every region of columns that meets the rectangle, in a run's order.
    pub regions: Vec<ColumnsKey>,
    /// Each region's own hash.
    pub region_inputs: Vec<InputsHash>,
    /// Whether each region keeps its part from the previous result.
    pub kept: Vec<bool>,
    /// The hash of what the hint bounds read.
    pub hint_bounds_inputs: InputsHash,
    /// Whether the hint bounds keep the previous result's.
    pub hint_bounds_kept: bool,
}

/// Returns the plan of the columns' stage of `input`, whose value maps'
/// cells are `maps`, given the passes' results, `passes`, and the previous
/// result, if any.
pub(super) fn plan_columns(
    input: &Input,
    maps: &PaintedMaps,
    previous: Option<&PrecomputedTerrain>,
    passes: &[&PassResult],
) -> ColumnsPlan {
    let every_column = inputs::every_column(input, passes);
    let rectangle = within_i32(&input.settings.rectangle);
    let regions = regions(rectangle, input.region_edge);
    let read = inputs::maps_read(&input.settings, maps);
    let within = Within::new(rectangle[0], rectangle[1]);
    let region_inputs: Vec<InputsHash> = regions
        .iter()
        .map(|key| inputs::region(*key, input, passes, (&read, &within)))
        .collect();
    let kept = regions
        .iter()
        .zip(&region_inputs)
        .map(|(key, hash)| {
            previous.is_some_and(|previous| {
                previous.columns_inputs == Some(every_column)
                    && previous.region_inputs(*key) == Some(*hash)
            })
        })
        .collect();
    let listed: Vec<(ColumnsKey, InputsHash)> = regions
        .iter()
        .copied()
        .zip(region_inputs.iter().copied())
        .collect();
    let hint_bounds_inputs = inputs::hint_bounds(&input.settings, every_column, &listed);
    let hint_bounds_kept = previous.is_some_and(|previous| {
        previous.hint_bounds.is_some()
            && previous.hint_bounds_inputs == Some(hint_bounds_inputs)
    });
    ColumnsPlan {
        every_column,
        regions,
        region_inputs,
        kept,
        hint_bounds_inputs,
        hint_bounds_kept,
    }
}

/// How far a change of a run's inputs reaches into a previous result: see
/// [`reach`](super::reach).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reach {
    /// The earliest stage that works anything out: a pass whose inputs
    /// differ, or the precomputed columns' stage when a region of columns
    /// does. None when no stage does.
    pub stage: Option<Stage>,
    /// The regions of columns the columns' stage works out again, when no
    /// pass runs before it. When one does, which regions its result reaches
    /// isn't known until it lands, and this is none.
    pub regions: Option<Vec<ColumnsKey>>,
    /// Whether the hint bounds are worked out again: when a pass runs,
    /// they're counted as reached.
    pub hint_bounds: bool,
}

impl Reach {
    /// Returns whether the change reaches nothing, so a run gives the
    /// previous result back at once, with no work.
    pub fn reaches_nothing(&self) -> bool {
        self.stage.is_none() && !self.hint_bounds
    }
}

/// Returns how far `input` reaches into `previous`.
pub(super) fn reach(
    input: &Input,
    maps: &PaintedMaps,
    previous: &PrecomputedTerrain,
) -> Reach {
    if let Some(problem) = super::unavailable_stream_power_grids(&input.settings).next() {
        return Reach {
            stage: Some(Stage::StreamPower(problem.step)),
            regions: None,
            hint_bounds: true,
        };
    }
    let passes = passes(&input.settings);
    let first_stage = || passes.first().map_or(Stage::Columns, Pass::stage);
    let usable = previous.made_by_this_release()
        && previous.settings.algorithm_version == input.settings.algorithm_version;
    if !usable {
        return Reach {
            stage: Some(first_stage()),
            regions: None,
            hint_bounds: true,
        };
    }
    let mut results = vec![None; passes.len()];
    let first = keep_passes(&passes, maps, Some(previous), &mut results, 0);
    if first < passes.len() {
        return Reach {
            stage: Some(passes[first].stage()),
            regions: None,
            hint_bounds: true,
        };
    }
    // Opening a freshly saved world or landing its columns asks this
    // question on the frame that installs the result. All passes above
    // were kept. With identical settings and no painted cells there are
    // no other inputs to compare. Check coverage, including partial files,
    // without walking the erosion and water grids again for every region.
    if input.settings.painted_maps.is_empty()
        && input.region_edge == previous.region_edge
        && input.settings == previous.settings
        && input.materials == previous.materials
        && previous.columns_inputs.is_some()
        && previous.hint_bounds.is_some()
        && previous.hint_bounds_inputs.is_some()
        && regions(within_i32(&input.settings.rectangle), input.region_edge)
            .iter()
            .all(|key| previous.region_inputs(*key).is_some())
    {
        return Reach {
            stage: None,
            regions: Some(Vec::new()),
            hint_bounds: false,
        };
    }
    let plan = plan_columns(input, maps, Some(previous), &earlier(&results));
    let regions: Vec<ColumnsKey> = plan
        .regions
        .iter()
        .zip(&plan.kept)
        .filter(|(_, kept)| !**kept)
        .map(|(key, _)| *key)
        .collect();
    Reach {
        stage: (!regions.is_empty()).then_some(Stage::Columns),
        regions: Some(regions),
        hint_bounds: !plan.hint_bounds_kept,
    }
}
