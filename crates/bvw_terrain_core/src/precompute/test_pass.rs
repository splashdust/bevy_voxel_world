//! A controllable pass for precompute tests
//!
//! This module lets tests change heights in selected rectangles and pause
//! or cancel a pass between steps. The `test_pass` field enables the pass
//! with settings of this form.
//!
//! ```json
//! { "bumps": [[x0, z0, x1, z1, steps], …], "steps": 4, "step_micros": 0,
//!   "value_map": "<key>", "cue_map": "<key>" }
//! ```
//!
//! Its result is its bumps: each raises the kept surface of every column
//! from (x0, z0) up to, not including, (x1, z1) by `steps` 1/256 voxels.
//! It works in `steps` steps, each sleeping `step_micros` microseconds
//! natively, so a test can pause it or cancel it part way. It reads only its
//! bumps and, where `value_map` or `cue_map` names one, that map's painted
//! cells within the terrain rectangle, as a pass that reads a painted map
//! would, so its inputs' hash is theirs, and it gives a hash per region of
//! columns of the bumps that meet the region's columns.

use bvw_world_file::part_index::ColumnsKey;
use serde_json::{Map, Value};

use super::inputs::{InputsHash, Writing, write_cells, write_cue_cells};
use crate::column::KeptColumn;
use crate::cue_map::PaintedMaps;
use crate::settings::TerrainSettings;
use crate::value_map::Within;
use uuid::Uuid;

/// A bump: the columns from `from` up to `to`, and how far it raises their
/// kept surface.
type Bump = ([i64; 2], [i64; 2], i32);

/// The test pass, as the settings give it.
#[derive(Clone, Debug)]
pub(crate) struct TestPass {
    bumps: Vec<Bump>,
    /// The value map it reads, if any.
    value_map: Option<Uuid>,
    /// The cue map it reads, if any.
    cue_map: Option<Uuid>,
    /// The terrain rectangle, within which it reads the value map.
    within: Within,
    steps: usize,
    #[cfg(not(target_arch = "wasm32"))]
    step_micros: u64,
}

/// What the test pass gives: its bumps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TestResult {
    bumps: Vec<Bump>,
}

impl TestPass {
    /// Returns the test pass of `settings`, if they hold one.
    pub fn of(settings: &TerrainSettings) -> Option<Self> {
        let json = settings.other_fields.get("test_pass")?.as_object()?;
        let number = |key: &str| json.get(key).and_then(Value::as_u64).unwrap_or(0);
        let bumps = bumps_of(json.get("bumps"));
        let value_map = json
            .get("value_map")
            .and_then(Value::as_str)
            .and_then(|key| Uuid::parse_str(key).ok());
        let cue_map = json
            .get("cue_map")
            .and_then(Value::as_str)
            .and_then(|key| Uuid::parse_str(key).ok());
        let rectangle = &settings.rectangle;
        Some(Self {
            bumps,
            value_map,
            cue_map,
            within: Within::new(
                [rectangle.from.x, rectangle.from.z],
                [rectangle.to.x, rectangle.to.z],
            ),
            steps: (number("steps") as usize).max(1),
            #[cfg(not(target_arch = "wasm32"))]
            step_micros: number("step_micros"),
        })
    }

    /// Returns the hash of what it reads: its bumps, and the painted cells
    /// within the rectangle of the value map it reads, of `maps`.
    pub fn inputs(&self, maps: &PaintedMaps) -> InputsHash {
        let mut writing = Writing::new("bvw_terrain test pass");
        let mut json = Map::new();
        json.insert("bumps".into(), bumps_json(&self.bumps));
        writing.json(&json);
        if let Some(key) = self.value_map {
            let [from, to] = self.within.rectangle;
            let last = [to[0] - 1, to[1] - 1];
            if let (Some(map), Some(([least, most], _))) =
                (maps.values().get(key), self.within.reach(from, last))
            {
                write_cells(&mut writing, map, least, most);
            }
        }
        if let Some(key) = self.cue_map
            && let (Some(readings), Some([least, most])) =
                (maps.readings(key), self.within.cell_range())
        {
            write_cue_cells(&mut writing, readings.cells(), least, most);
        }
        writing.finish()
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Works it out in its steps, as [`Pass::work_out`] says.
    ///
    /// [`Pass::work_out`]: super::pass::Pass::work_out
    pub fn work_out(
        &self,
        proceed: &(dyn Fn() -> bool + Sync),
        stepped: &dyn Fn(),
    ) -> Option<TestResult> {
        for _ in 0..self.steps {
            if !proceed() {
                return None;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_micros(self.step_micros));
            stepped();
        }
        Some(TestResult {
            bumps: self.bumps.clone(),
        })
    }
}

impl TestResult {
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let json: Value = serde_json::from_slice(bytes).ok()?;
        Some(Self {
            bumps: bumps_of(json.get("bumps")),
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut json = Map::new();
        json.insert("bumps".into(), bumps_json(&self.bumps));
        bvw_world_file::encode::json_part(&json)
    }

    /// Returns the hash of the bumps that meet the columns of the region of
    /// columns `key`.
    pub fn region(&self, key: ColumnsKey, region_edge: u32) -> InputsHash {
        let span = i64::from(region_edge) << key.level;
        let from = [key.position.x, key.position.y]
            .map(|along| i64::from(along) * i64::from(region_edge));
        let mut writing = Writing::new("bvw_terrain test pass: one region");
        for (bump_from, bump_to, steps) in &self.bumps {
            let meets = (0..2).all(|axis| {
                bump_from[axis] < from[axis] + span && from[axis] < bump_to[axis]
            });
            if meets {
                writing
                    .number(bump_from[0])
                    .number(bump_from[1])
                    .number(bump_to[0])
                    .number(bump_to[1])
                    .number(i64::from(*steps));
            }
        }
        writing.finish()
    }

    /// Raises the kept surface of the column at `column` by every bump over
    /// it.
    pub fn apply(&self, column: [i64; 2], kept: &mut KeptColumn) {
        for (from, to, steps) in &self.bumps {
            if (0..2).all(|axis| from[axis] <= column[axis] && column[axis] < to[axis]) {
                kept.surface = kept.surface.saturating_add(*steps);
            }
        }
    }
}

/// Returns the bumps `json` lists, leaving out any not of five integers.
fn bumps_of(json: Option<&Value>) -> Vec<Bump> {
    let Some(bumps) = json.and_then(Value::as_array) else {
        return Vec::new();
    };
    bumps
        .iter()
        .filter_map(|bump| {
            let n: Vec<i64> = bump
                .as_array()?
                .iter()
                .map(Value::as_i64)
                .collect::<Option<_>>()?;
            (n.len() == 5).then(|| ([n[0], n[1]], [n[2], n[3]], n[4] as i32))
        })
        .collect()
}

fn bumps_json(bumps: &[Bump]) -> Value {
    Value::Array(
        bumps
            .iter()
            .map(|(from, to, steps)| {
                Value::Array(vec![
                    from[0].into(),
                    from[1].into(),
                    to[0].into(),
                    to[1].into(),
                    (*steps).into(),
                ])
            })
            .collect(),
    )
}
