//! Loading precomputed terrain
//!
//! This module assembles precomputed terrain from the stored column parts and
//! hint bounds of a world file.

use std::fmt;

use bvw_world_file::manifest::{SectionContent, SectionEntry};
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::{
    AttributeProblem, COLUMN_PLANES, COLUMNS_KIND, MADE_BY_ATTRIBUTE, PlaneLists,
    TOP_LEVEL_ATTRIBUTE, planes_of,
};
use bvw_world_file::{ObjectHash, ObjectRef};
use serde_json::{Map, Value};

use super::Input;
use super::pass::KeptResult;
use super::pass::PassResult;
use super::plan::{earlier, keep_passes_with, plan_columns};
use super::result::{Object, PrecomputedTerrain};
use crate::column::Clamped;

/// A world file's stored parts of a precomputed terrain, each as its
/// object, as [`PrecomputedTerrain::from_stored`] puts them together.
#[derive(Clone, Debug, Default)]
pub struct StoredParts {
    /// The `bvw:terrain-columns` section's parts and attributes, if any.
    pub columns: Option<StoredColumns>,
    /// The `bvw:terrain-hint-bounds` section's part and attributes, if
    /// any.
    pub hint_bounds: Option<StoredHintBounds>,
    /// The passes' kept results, any of them.
    pub kept_results: Vec<StoredKeptResult>,
}

/// The precomputed columns' stored parts.
#[derive(Clone, Debug)]
pub struct StoredColumns {
    /// The section's attributes: `planes`, `fields`, `cue_readings`,
    /// `value_maps`, `top_level` and `made_by`.
    pub attributes: Map<String, Value>,
    /// Each region of columns' part, by its key.
    pub parts: Vec<(ColumnsKey, Object)>,
}

/// The hint bounds' stored part.
#[derive(Clone, Debug)]
pub struct StoredHintBounds {
    /// The section's attributes: `planes` and `made_by`.
    pub attributes: Map<String, Value>,
    /// The part.
    pub part: Object,
}

/// A pass's stored kept result.
#[derive(Clone, Debug)]
pub struct StoredKeptResult {
    /// Its name, such as `rivers-and-lakes`.
    pub name: String,
    /// The version of `bvw_terrain` that made it.
    pub made_by: String,
    /// Its part.
    pub part: Object,
}

/// Why stored parts don't put together into a [`PrecomputedTerrain`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StoredPartsProblem {
    /// The columns' attributes don't say which planes their parts hold.
    ColumnsAttributes(AttributeProblem),
    /// The hint bounds' attributes don't say which planes their part
    /// holds.
    HintBoundsAttributes(AttributeProblem),
    /// A section's `made_by` or the columns' `top_level` is missing or
    /// isn't the form its page gives: it names the attribute.
    Attribute(&'static str),
}

impl fmt::Display for StoredPartsProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ColumnsAttributes(problem) => {
                write!(f, "the precomputed columns' section: {problem}")
            }
            Self::HintBoundsAttributes(problem) => {
                write!(f, "the hint bounds' section: {problem}")
            }
            Self::Attribute(attribute) => {
                write!(
                    f,
                    "a section's `attributes.{attribute}` is missing or malformed"
                )
            }
        }
    }
}

impl std::error::Error for StoredPartsProblem {}

impl PrecomputedTerrain {
    /// Puts a precomputed terrain together from `stored`, the parts of a
    /// world file's `bvw:terrain-columns`, `bvw:terrain-hint-bounds` and the
    /// passes' kept results, made from `input`: the settings, the material
    /// table, the painted maps' cells and the region edge the columns and
    /// the hint bounds were made from. Give only fresh columns and hint
    /// bounds: they're taken to be made from `input`. Kept results may be
    /// stale, since each is compared by the hash of the inputs it holds.
    ///
    /// It holds the inputs' hashes a run of `input` records, so a run given
    /// it as its previous result with the same inputs works out nothing, and
    /// with others, only the regions they reach. Its columns' hashes are
    /// known only when every pass's kept result matches `input`, since the
    /// columns read the passes' results, and, for a rivers and lakes result,
    /// when the columns hold the rest of what the pass left, which they read
    /// it from, since its kept result holds the change alone. Without that,
    /// a run works the pass out again as its stage. Parts that
    /// another release made are held as they are, for a reader to show, and
    /// make it count as no previous result. If an enabled stream power
    /// grid exceeds the target's address space, the supplied parts are
    /// kept without deriving reuse hashes.
    pub fn from_stored(
        input: &Input,
        stored: StoredParts,
    ) -> Result<Self, StoredPartsProblem> {
        let mut terrain = Self::nothing(input);
        terrain.kept_results = stored
            .kept_results
            .into_iter()
            .map(|kept| {
                KeptResult::stored(kept.name, kept.made_by, kept.part, &input.settings)
            })
            .collect();
        if let Some(columns) = &stored.columns {
            let entry = entry(&columns.attributes);
            terrain.lists = PlaneLists::read(&entry)
                .map_err(StoredPartsProblem::ColumnsAttributes)?;
            terrain.columns_made_by = made_by(&columns.attributes)?;
            terrain.top_level = columns
                .attributes
                .get(TOP_LEVEL_ATTRIBUTE)
                .and_then(Value::as_u64)
                .and_then(|level| u8::try_from(level).ok())
                .ok_or(StoredPartsProblem::Attribute(TOP_LEVEL_ATTRIBUTE))?;
            let mut parts = columns.parts.clone();
            parts.sort_by_key(|(key, _)| (key.level, key.position.y, key.position.x));
            terrain.region_inputs = vec![None; parts.len()];
            terrain.region_clamped = vec![Clamped::default(); parts.len()];
            terrain.columns = parts;
        }
        if let Some(bounds) = &stored.hint_bounds {
            terrain.bounds_planes = planes_of(&entry(&bounds.attributes))
                .map_err(StoredPartsProblem::HintBoundsAttributes)?;
            terrain.hint_bounds_made_by = made_by(&bounds.attributes)?;
            terrain.hint_bounds = Some(bounds.part.clone());
        }
        let maps = super::painted_maps(input);
        let retain_unverified_columns = |terrain: &mut PrecomputedTerrain| {
            if terrain.has_columns() {
                terrain.stored_paint =
                    Some(super::inputs::stored_paint(&input.settings, &maps));
                terrain.stored_water =
                    super::RiversResult::from_stored_columns(terrain, &maps);
            }
        };
        if !terrain.made_by_this_release()
            || super::unavailable_stream_power_grids(&input.settings)
                .next()
                .is_some()
        {
            retain_unverified_columns(&mut terrain);
            return Ok(terrain);
        }
        // The inputs' hashes, as a run of `input` records them, where every
        // pass's kept result is this input's.
        let passes = super::pass::passes(&input.settings);
        let mut results = vec![None; passes.len()];
        if keep_passes_with(&passes, &maps, Some(&terrain), &mut results, (0, true))
            < passes.len()
        {
            retain_unverified_columns(&mut terrain);
            return Ok(terrain);
        }
        // A kept rivers and lakes result holds the change alone, and the
        // columns the rest of what the pass left. The columns given are
        // fresh and made from `input`, and the kept results match it, so
        // the water is read back from them. Where it can't be, the columns'
        // hashes stay unknown and a run works the pass out again.
        for stage in results.iter_mut().flatten() {
            let PassResult::Rivers(rivers) = stage.result() else {
                continue;
            };
            if rivers.water.is_some() {
                continue;
            }
            let Some(rebuilt) = terrain
                .has_columns()
                .then(|| rivers.with_water_from(&terrain, &maps, false))
                .flatten()
            else {
                retain_unverified_columns(&mut terrain);
                return Ok(terrain);
            };
            let rebuilt = PassResult::Rivers(rebuilt);
            stage.kept.decoded = Some(rebuilt.clone());
            if let Some(kept) = terrain
                .kept_results
                .iter_mut()
                .find(|kept| kept.name == stage.kept.name)
            {
                kept.decoded = Some(rebuilt);
            }
        }
        let plan = plan_columns(input, &maps, None, &earlier(&results));
        if terrain.has_columns() {
            terrain.columns_inputs = Some(plan.every_column);
            for (key, hash) in plan.regions.iter().zip(&plan.region_inputs) {
                if let Some(at) = terrain.place_of(*key) {
                    terrain.region_inputs[at] = Some(*hash);
                }
            }
        }
        if terrain.hint_bounds.is_some() {
            terrain.hint_bounds_inputs = Some(plan.hint_bounds_inputs);
        }
        Ok(terrain)
    }
}

/// Returns the `made_by` attribute of `attributes`.
fn made_by(attributes: &Map<String, Value>) -> Result<String, StoredPartsProblem> {
    attributes
        .get(MADE_BY_ATTRIBUTE)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or(StoredPartsProblem::Attribute(MADE_BY_ATTRIBUTE))
}

/// Returns a section entry with `attributes`, for `bvw_world_file`'s
/// readers of them.
fn entry(attributes: &Map<String, Value>) -> SectionEntry {
    let mut entry = SectionEntry::new(
        0,
        COLUMNS_KIND,
        COLUMN_PLANES,
        "deflate",
        false,
        SectionContent::Unkeyed(ObjectRef {
            hash: ObjectHash::of(&[]),
            size: 0,
        }),
    );
    entry.set_attributes(attributes.clone());
    entry
}
