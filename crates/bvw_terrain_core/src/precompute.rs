//! Terrain precompute
//!
//! This module checks terrain settings, the material table and painted maps
//! before [`precompute`] builds the columns and hint bounds on worker
//! threads. The run covers the terrain rectangle at LOD levels 0 through 15.
//!
//! The resulting [`PrecomputedTerrain`] holds the attributes and compressed
//! parts of the `bvw:terrain-columns` and `bvw:terrain-hint-bounds` sections
//! in world file format.
//!
//! # The run
//!
//! A [`Run`] goes in [`Stage`]s, which [`Run::stages`] lists in order: the
//! passes over the whole world, so far each enabled erosion step's stream
//! power, from the lowest in the stack up, then the precomputed columns
//! with their hint bounds. [`Run::progress`] says
//! which one it's in and how far through it it is, and
//! [`Run::stage_progress`] where each one is. [`Run::take_landed`] hands
//! over each stage's result as it lands, in stage order: a pass's
//! [`KeptResult`], then the finished [`PrecomputedTerrain`], with each
//! stage's time, which the result records. [`Run::pause`] holds its
//! threads once each has finished the unit of work it's on, a region of
//! columns or a pass's step, until [`Run::resume`]. Dropping a run cancels
//! it, paused or not: its threads stop at their next unit of work and exit.
//! [`Run::wait`] waits for its result.
//!
//! Its [`Options`] give the number of its threads, by default the machine's
//! hardware threads, and a hook it calls at the start of each of them,
//! before any work, which may lower the thread's priority: this crate makes
//! no call to the operating system for it. On `wasm32-unknown-unknown`,
//! which has no threads, the count is 1 and the run spawns nothing:
//! [`Run::wait`] does the work on the waiting thread, in the order one
//! thread of the run would.
//!
//! # From a previous result
//!
//! An editor's run starts from a previous result, [`Options::previous`],
//! which a game never needs. A [`PrecomputedTerrain`] records the hash of
//! what each of its parts read, an [`InputsHash`]: each pass's inputs,
//! which its kept result holds; what every precomputed column reads, the
//! settings the surface and the kept noise fields read, the kept fields'
//! keys, the region edge, every painted map's cells and each pass's result
//! that gives no hash per region; each region of columns' own, of the part
//! of each pass's result its columns read, such as the changes of the
//! nodes of an erosion step's stream power that its columns' Catmull-Rom
//! reaches; and the hint bounds', of the
//! columns, the soil layers' and material rules' bounds, and the cave
//! carvers' reach where a rule's range over cave air has a to end. Names,
//! the order of the noise fields, disabled items, a soil layer's material
//! and what no stage reads enter none of them.
//!
//! The run compares its own inputs with the previous result's, stage by
//! stage. It keeps every pass whose inputs match, up to the first that
//! differs, which runs, as do the later ones whose inputs then differ. The
//! columns' stage keeps every region of columns whose hashes match, and
//! works out the rest, and works the hint bounds out again only when their
//! own inputs differ, decoding the level-0 regions it kept. A run whose
//! every stage, region and hint bound matches gives the previous result
//! back at once. [`reach`] asks the same without a run. A previous result
//! that another release made, or of another algorithm version, counts as
//! none. [`Run::result_so_far`] is a previous result too, so a run
//! cancelled by a newer change restarts from the earlier of the stage the
//! change reaches and the stage it was in. [`PrecomputedTerrain::from_stored`]
//! puts one together from a world file's stored parts.
//!
//! # The same parts on every target and with any number of threads
//!
//! Each region of columns is worked out alone, by the evaluation live
//! columns run, in the crate's exact arithmetic, and encoded alone. A pass
//! over the whole world works its steps in fixed orders, and its threads
//! only work out values each alone, such as stream power's nodes' starting
//! heights. The
//! hint bounds are minimums and maximums of integers. No sum gathers across
//! threads, and the parts are put in a fixed order whatever order the
//! threads finish in, so the same inputs give the same parts, bit for bit.
//!
//! # The precomputed columns
//!
//! A level-L region of columns that meets the rectangle holds
//! `region_edge²` cells, one every 2^L columns, x fastest, each holding its
//! minimum corner's column, with river offsets (0, 0), worked out as
//! [`Surface`] works a tile out. A cell whose minimum corner lies beyond the
//! rectangle holds the fill column, [`KeptColumn::fill`], with its noise
//! fields and value maps at 0, whatever the fill, since a reader never
//! reads it. Each part
//! holds version 0's ten built-in planes, then a plane for each noise field
//! of [`kept_fields`], sorted by key, then a plane for each value map of
//! [`kept_value_maps`], sorted by key. Until the rivers and lakes pass gives
//! the terrain water, every column is dry: distance to water 25, water kind
//! 0, flow 0, and no water level or cave shield.
//!
//! # The hint bounds
//!
//! Every chunk column that meets the rectangle, at every level from 0 to
//! 15, has five hint bounds over its whole level-0 footprint: the highest
//! and the lowest kept surface, the highest and the lowest water top, both
//! absent while every column is dry, and the base top, the lowest of
//! [`Materials::base_top`] over the footprint's columns. They're exact, a
//! min/max pyramid from level 0, before they're rounded outward to whole
//! voxels.
//!
//! A chunk column across the rectangle's edge is bounded over the columns
//! within the rectangle, as a bound over a box is, and over the fill beyond
//! it, as a reader's hint rule bounds it: with the fill `floor`, the fill
//! column's surface and base top join them; with `none`, which has no
//! ground, the lowest surface and the base top are `i32::MIN`, below every
//! height, as a base top of −∞ is.
//!
//! # Into a world file
//!
//! [`PrecomputedTerrain::sections`] gives the result's two derived
//! sections, `bvw:terrain-columns` and `bvw:terrain-hint-bounds`, as
//! [`TerrainSections`]: their entries, stamped with the section hash of each
//! source entry its caller passes, the file's `bvw:terrain` section and
//! every painted map section in it, and every object they name, each with
//! the path it's stored at. The `bvw:terrain` entry must name the settings'
//! algorithm version in its `algorithm_version` attribute, which is part of
//! its section hash; a [`SectionsProblem`] says what's wrong with the
//! sources or the IDs otherwise.
//!
//! [`Surface`]: crate::surface::Surface
//! [`KeptColumn::fill`]: crate::column::KeptColumn::fill
//! [`kept_fields`]: crate::column::kept_fields
//! [`kept_value_maps`]: crate::column::kept_value_maps
//! [`Materials::base_top`]: crate::materials::Materials::base_top

mod bounds;
mod inputs;
mod pass;
mod plan;
mod region;
mod result;
mod rivers;
mod run;
mod sections;
mod stored;
mod stream_power;
#[cfg(test)]
mod test_pass;
#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use bvw_world_file::materials::MaterialTable;
use bvw_world_file::painted_maps::{CueCells, ValueCells};
use bvw_world_file::part_index::ColumnsKey;
use uuid::Uuid;

use crate::cue_map::{CueMap, CueMaps, PaintedMaps};
use crate::problem::{PaintedMapSection, PaintedMapSectionProblem, SettingsProblem};
use crate::settings::{
    AlgorithmVersion, PaintedMapKind, StackEntryKind, TerrainSettings,
};
use crate::stream_power::NodeGrid;
use crate::value_map::{ValueMap, ValueMaps};
pub use inputs::{InputsHash, gully_invalidation_pad, gully_invalidation_reach};
pub use pass::KeptResult;
pub use plan::Reach;
pub use result::{Object, PrecomputedTerrain, RegionDecodeError, StageTime, Work};
pub use rivers::{RiversResult, rivers_sample_time, same_rivers_settings};
pub use run::{Landed, Progress, Run, StageProgress, StageResult};
pub use sections::{SectionObject, SectionsProblem, TerrainSections};
pub use stored::{
    StoredColumns, StoredHintBounds, StoredKeptResult, StoredParts, StoredPartsProblem,
};

/// What the name of an erosion step's stream power's kept result starts
/// with, before the step's key.
const STREAM_POWER: &str = "stream-power:";

/// The name of the rivers and lakes pass's kept result.
const RIVERS_AND_LAKES: &str = "rivers-and-lakes";

/// The highest LOD level the precompute keeps, BVW's highest: the
/// `top_level` of every [`PrecomputedTerrain`].
pub const TOP_LEVEL: u8 = 15;

/// What the terrain precompute works from.
#[derive(Clone, Debug)]
pub struct Input {
    /// The terrain's settings.
    pub settings: TerrainSettings,
    /// The material table the settings name materials from.
    pub materials: MaterialTable,
    /// The painted maps' cells, one item per painted map section.
    pub painted_maps: Vec<PaintedMapCells>,
    /// The width of a level-0 region of columns in voxels, as a world
    /// file's manifest gives it: a power of two, at least 32. BVW's writer
    /// writes 128.
    pub region_edge: u32,
}

/// One painted map's cells, as a painted map section holds them: by region
/// of columns at level 3, beside the section, which names the painted map's
/// key and the section's kind, and an ID by which a problem names it, its
/// ID in a world file's manifest or any number its caller picks.
#[derive(Clone, Debug)]
pub struct PaintedMapCells {
    /// The section's ID, the key of its painted map and its kind.
    pub section: PaintedMapSection,
    /// The cells, by region of columns.
    pub regions: Vec<(ColumnsKey, PaintedCells)>,
}

/// The cells of one region of columns of a painted map.
#[derive(Clone, Debug)]
pub enum PaintedCells {
    /// A cue map's.
    Cues(CueCells),
    /// A value map's.
    Values(ValueCells),
}

/// The options of a run of the terrain precompute.
#[derive(Clone)]
pub struct Options {
    /// How many threads the run works on: by default the machine's hardware
    /// threads. On `wasm32-unknown-unknown` it's always 1, and the run has
    /// no thread of its own.
    pub threads: usize,
    /// Called once at the start of each of the run's threads, before any
    /// work on it, such as to lower the thread's priority.
    pub on_thread_start: Option<Arc<dyn Fn() + Send + Sync>>,
    /// A previous result to start from, which a game never needs: the run
    /// takes from it every stage, region of columns and the hint bounds
    /// whose inputs match its own, and works out the rest. A previous
    /// result that another release of `bvw_terrain` made, or whose settings
    /// name another algorithm version, counts as none. With none, the run
    /// works out everything.
    pub previous: Option<Arc<PrecomputedTerrain>>,
}

impl Default for Options {
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        Self {
            threads,
            on_thread_start: None,
            previous: None,
        }
    }
}

impl fmt::Debug for Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Options")
            .field("threads", &self.threads)
            .field("on_thread_start", &self.on_thread_start.is_some())
            .field("previous", &self.previous.is_some())
            .finish()
    }
}

/// A stage of a run, in the order [`Run::stages`] lists them: the passes
/// over the whole world, each of which keeps a result by its name, then the
/// precomputed columns.
///
/// # Stream power's rerun rule
///
/// An erosion step's stream power reads the surface below its step, the
/// earlier steps' kept changes included, the sea level and its own stream
/// power settings, so a change to any of them reruns it, keeping the
/// results of the steps below the change. A change only above it, or to
/// soil layers, material rules or cave carvers, keeps its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Stage {
    /// The stream power of the erosion step of this key.
    StreamPower(Uuid),
    /// The rivers and lakes pass, with water enabled.
    RiversAndLakes,
    /// The crate's tests' own pass over the whole world.
    #[cfg(test)]
    Test,
    /// The precomputed columns of every LOD level, with their hint bounds.
    Columns,
}

impl Stage {
    /// Returns the name of the stage's kept result, or none for the
    /// precomputed columns, which keep none.
    pub fn name(self) -> Option<String> {
        match self {
            Self::StreamPower(step) => Some(format!("{STREAM_POWER}{step}")),
            Self::RiversAndLakes => Some(RIVERS_AND_LAKES.to_owned()),
            #[cfg(test)]
            Self::Test => Some("test-pass".into()),
            Self::Columns => None,
        }
    }

    /// Returns the stage whose kept result is named `name`, if this release
    /// has one.
    pub fn named(name: &str) -> Option<Self> {
        if let Some(step) = name.strip_prefix(STREAM_POWER) {
            let step = Uuid::parse_str(step).ok()?;
            // Only the key's own form names it.
            return (step.to_string() == name[STREAM_POWER.len()..])
                .then_some(Self::StreamPower(step));
        }
        match name {
            RIVERS_AND_LAKES => Some(Self::RiversAndLakes),
            #[cfg(test)]
            "test-pass" => Some(Self::Test),
            _ => None,
        }
    }
}

/// Returns how far a run of `input` given `previous` as its previous
/// result would reach, without starting it: the earliest stage that works
/// anything out, the regions of columns it works out again where that's
/// known, and whether the hint bounds are worked out again. A change that
/// reaches nothing [`Reach::reaches_nothing`]. A previous result that a run
/// can't take, from another release or algorithm version, is reached
/// whole.
///
/// It reads `input` as the run would. An enabled stream power grid that
/// exceeds the target's address space is reported as a stage that would
/// need work, with no regions determined.
pub fn reach(input: &Input, previous: &PrecomputedTerrain) -> Reach {
    plan::reach(input, &painted_maps(input), previous)
}

/// Returns how far a run would reach, as [`reach`] does, with the painted
/// maps' cells `maps` in place of the painted map sections of `input`,
/// which it doesn't read: for a holder of the cells as maps, such as live
/// columns' handle.
pub fn reach_with_painted_maps(
    input: &Input,
    maps: &PaintedMaps,
    previous: &PrecomputedTerrain,
) -> Reach {
    plan::reach(input, maps, previous)
}

/// Returns how many columns a run of `settings` works out at each LOD level
/// from 0 to [`TOP_LEVEL`]: at level L, the cells of its regions of columns
/// whose minimum corners lie within the terrain rectangle, and within the
/// columns an `i32` holds, one every 2^L columns on each axis. Level 0's
/// columns also have their base top worked out.
///
/// A run's [`PrecomputedTerrain::columns_worked_out`] counts the same as it
/// works, so an estimate of a run's time counts its columns here.
pub fn columns_per_level(settings: &TerrainSettings) -> Vec<u64> {
    let rectangle = region::within_i32(&settings.rectangle);
    (0..=TOP_LEVEL)
        .map(|level| {
            let spacing = 1i64 << level;
            let along = |axis: usize| {
                let [from, to] = [rectangle[0][axis], rectangle[1][axis]];
                // The multiples of the spacing from `from` up to `to`.
                let first = -(-from).div_euclid(spacing);
                let last = (to - 1).div_euclid(spacing);
                (last - first + 1).max(0) as u64
            };
            along(0) * along(1)
        })
        .collect()
}

/// A problem with the input that refuses it before any work starts.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum InputProblem {
    /// The one checker refuses the settings, with the material table.
    Settings(SettingsProblem),
    /// The one checker refuses a painted map section, beside the settings.
    PaintedMapSection(PaintedMapSectionProblem),
    /// The settings name an algorithm version this crate doesn't make.
    AlgorithmVersion(AlgorithmVersion),
    /// An enabled stream power grid exceeds the target's address space.
    StreamPowerGrid(StreamPowerGridTooLarge),
    /// The region edge isn't a power of two of 32 or more.
    RegionEdge(u32),
}

impl fmt::Display for InputProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Settings(problem) => problem.fmt(f),
            Self::PaintedMapSection(problem) => problem.fmt(f),
            Self::AlgorithmVersion(version) => write!(
                f,
                "the settings name algorithm version {}, which this release doesn't make",
                version.0
            ),
            Self::StreamPowerGrid(problem) => problem.fmt(f),
            Self::RegionEdge(edge) => write!(
                f,
                "the region edge is {edge}, where it must be a power of two of 32 or more"
            ),
        }
    }
}

/// A stream power grid that exceeds addressable capacity on this platform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamPowerGridTooLarge {
    /// The key of the erosion step.
    pub step: Uuid,
    /// The name of the erosion step.
    pub name: String,
}

impl fmt::Display for StreamPowerGridTooLarge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the stream power grid for {:?} is too large for this platform",
            self.name
        )
    }
}

/// Finds enabled stream power grids that exceed addressable capacity on
/// this platform. Call with settings that pass the format checker.
pub fn unavailable_stream_power_grids(
    settings: &TerrainSettings,
) -> impl Iterator<Item = StreamPowerGridTooLarge> + '_ {
    settings.stack.iter().filter_map(|entry| match &entry.kind {
        StackEntryKind::ErosionStep(erosion)
            if entry.enabled && erosion.stream_power.enabled =>
        {
            NodeGrid::checked(&settings.rectangle, erosion.stream_power.node_spacing)
                .is_none()
                .then(|| StreamPowerGridTooLarge {
                    step: entry.key,
                    name: entry.name.clone(),
                })
        }
        _ => None,
    })
}

/// Checks `input` and starts the terrain precompute on it, with `options`.
///
/// Input that the one checker refuses, settings with their material table
/// and the painted map sections beside them, is refused before any work
/// starts, with every problem found, and so are settings of an algorithm
/// version this crate doesn't make, a region edge that isn't a power of
/// two of 32 or more, and enabled stream power grids that exceed the
/// target's address space.
pub fn precompute(input: Input, options: Options) -> Result<Run, Vec<InputProblem>> {
    let problems = check(&input);
    if !problems.is_empty() {
        return Err(problems);
    }
    Ok(Run::start(input, options))
}

/// Returns every problem with `input`.
fn check(input: &Input) -> Vec<InputProblem> {
    let mut problems: Vec<InputProblem> = input
        .settings
        .check(Some(&input.materials))
        .into_iter()
        .map(InputProblem::Settings)
        .collect();
    if problems.is_empty() {
        problems.extend(
            unavailable_stream_power_grids(&input.settings)
                .map(InputProblem::StreamPowerGrid),
        );
    }
    let sections: Vec<PaintedMapSection> =
        input.painted_maps.iter().map(|map| map.section).collect();
    problems.extend(
        crate::painted_map_section_problems(Some(&input.settings), &sections)
            .into_iter()
            .map(InputProblem::PaintedMapSection),
    );
    if !input.settings.algorithm_version.is_made() {
        problems.push(InputProblem::AlgorithmVersion(
            input.settings.algorithm_version,
        ));
    }
    let edge = input.region_edge;
    if edge < 32 || !edge.is_power_of_two() {
        problems.push(InputProblem::RegionEdge(edge));
    }
    problems
}

/// Returns the keys of the value maps a column of `settings` reads, sorted:
/// each enabled value map that an enabled noise layer of the stack follows,
/// or a noise field one follows, or that a column keeps, at any depth. A
/// change of the cells of any other value map changes no column, live or
/// precomputed.
pub fn value_maps_read(settings: &TerrainSettings) -> Vec<uuid::Uuid> {
    inputs::read_value_maps(settings)
}

/// Returns the keys of the cue maps a column of `settings` reads, sorted:
/// each enabled cue map one of whose cues' readings an enabled noise layer
/// of the stack follows, or a noise field one follows, or one of its field
/// steerings, or that a column keeps, at any depth. A change of the cells of
/// any other cue map changes no column, live or precomputed.
pub fn cue_maps_read(settings: &TerrainSettings) -> Vec<uuid::Uuid> {
    inputs::read_cue_maps(settings)
}

/// Returns the cells of `input`'s painted maps that its settings enable,
/// each from its painted map sections' cells, ready to read, with the cue
/// maps' readings worked out.
pub(crate) fn painted_maps(input: &Input) -> PaintedMaps {
    let mut values = ValueMaps::new();
    let mut cues = CueMaps::new();
    for map in input.settings.painted_maps.iter().filter(|map| map.enabled) {
        let regions = input
            .painted_maps
            .iter()
            .filter(|cells| cells.section.painted_map == map.key)
            .flat_map(|cells| &cells.regions);
        match map.kind {
            PaintedMapKind::Values => {
                let regions = regions.filter_map(|(key, cells)| match cells {
                    PaintedCells::Values(cells) => Some((*key, cells)),
                    PaintedCells::Cues(_) => None,
                });
                values.insert(map.key, Arc::new(ValueMap::of_regions(regions)));
            }
            PaintedMapKind::Cues(_) => {
                let regions = regions.filter_map(|(key, cells)| match cells {
                    PaintedCells::Cues(cells) => Some((*key, cells)),
                    PaintedCells::Values(_) => None,
                });
                cues.insert(map.key, Arc::new(CueMap::of_regions(regions)));
            }
        }
    }
    PaintedMaps::of_cells(&input.settings, values, &cues)
}
