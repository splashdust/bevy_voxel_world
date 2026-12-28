//! Inputs to each stage
//!
//! This module hashes the inputs each stage reads so a later run can reuse
//! unchanged work. Each BLAKE3 input starts with a tag and prefixes each
//! piece with its length. The settings use the world file JSON encoding with
//! names blank and unused entries and fields omitted.
//!
//! Earlier stages contribute their hashes. A region of columns includes only
//! the painted cells within reach of its B-spline samples. A stroke therefore
//! changes only hashes for nearby regions. Hint bounds depend on cave carvers
//! only through their numeric reach.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use bvw_world_file::part_index::ColumnsKey;
use serde_json::{Map, Value};
use uuid::Uuid;

use super::Input;
use super::pass::PassResult;
use crate::caves::Caves;
use crate::column::{
    KeptInput, kept_cue_readings, kept_fields, kept_inputs, kept_value_maps, walk,
};
use crate::cue_map::{CELL, CueMap, PaintedMaps, Plan};
use crate::curve::{BuiltInInput, Input as CurveInput, Reading, Setting};
use crate::settings::{
    Condition, ConditionKind, ErosionStep, NoiseField, PaintedMapKind, StackEntryKind,
    TerrainSettings,
};
use crate::stream_power::NodeGrid;
use crate::value_map::{ValueMap, Within};

/// The `blake3` hash of what a stage, or a part of its result, read: its
/// inputs. Equal hashes mean the same inputs, so the same result.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InputsHash([u8; 32]);

impl InputsHash {
    /// Returns the hash's 32 bytes.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Returns the hash whose bytes are `bytes`.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl fmt::Debug for InputsHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "InputsHash(")?;
        for byte in &self.0[..8] {
            write!(f, "{byte:02x}")?;
        }
        write!(f, "…)")
    }
}

/// A writing being hashed.
pub(super) struct Writing(blake3::Hasher);

impl Writing {
    /// Starts a writing of what `tag` names.
    pub fn new(tag: &str) -> Self {
        let mut writing = Self(blake3::Hasher::new());
        writing.bytes(tag.as_bytes());
        writing
    }

    /// Writes `bytes`, after their length.
    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.0.update(&(bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
        self
    }

    /// Writes `value`.
    pub fn number(&mut self, value: i64) -> &mut Self {
        self.0.update(&value.to_le_bytes());
        self
    }

    /// Writes `value`'s bits.
    pub fn float(&mut self, value: f64) -> &mut Self {
        self.0.update(&value.to_bits().to_le_bytes());
        self
    }

    /// Writes `json` as `bvw_world_file`'s JSON part encoder lays it out.
    pub fn json(&mut self, json: &Map<String, Value>) -> &mut Self {
        self.bytes(&bvw_world_file::encode::json_part(json))
    }

    /// Writes `hash`.
    pub fn hash(&mut self, hash: InputsHash) -> &mut Self {
        self.0.update(&hash.0);
        self
    }

    /// Writes a region of columns' key.
    pub fn key(&mut self, key: ColumnsKey) -> &mut Self {
        self.number(i64::from(key.position.x))
            .number(i64::from(key.position.y))
            .number(i64::from(key.level))
    }

    /// Returns the hash of what was written.
    pub fn finish(&self) -> InputsHash {
        InputsHash(*self.0.finalize().as_bytes())
    }
}

/// Returns the hash of what every precomputed column reads of `input`,
/// beside the results of the passes `passes`: the settings the surface and
/// the kept noise fields and value maps read, the keys of the noise fields
/// and value maps the columns keep, which value maps they read, the region
/// edge, every cue map's cells, and the content of each pass's result that
/// gives no hash per region of columns, which so counts as read by every
/// column. A value map's cells are read by each region of columns: see
/// [`region`].
pub(super) fn every_column(input: &Input, passes: &[&PassResult]) -> InputsHash {
    let mut writing = Writing::new("bvw_terrain precomputed columns: every column");
    writing
        .json(&columns_read(&input.settings))
        .number(i64::from(input.region_edge));
    // Once the count of the cue maps whose cells every column read, which
    // each region of columns reads for itself now.
    writing.number(0);
    for pass in passes {
        if !pass.by_region() {
            writing.hash(pass.content());
        }
    }
    writing.finish()
}

/// What the columns of a run read of the painted maps: the value maps and the
/// cue maps they read, each with its cells.
pub(super) struct MapsRead {
    /// The value maps read, by key.
    pub values: Vec<(Uuid, Arc<ValueMap>)>,
    /// The cue maps read, by key.
    pub cues: Vec<CueMapRead>,
}

/// A cue map the columns read: its cells, and how far a region of columns
/// reads them beyond its own.
pub(super) struct CueMapRead {
    pub key: Uuid,
    pub cells: Arc<CueMap>,
    /// How many cells beyond a column's cell its readings reach.
    pub reach: i64,
}

/// Returns the hash of what the region of columns `key` reads beyond what
/// every column reads: the part of each pass's result that its columns
/// read, for each pass that gives one, and the painted cells of each value
/// map of `maps`, the ones the columns read, that its columns' readings
/// reach within `within`, the terrain rectangle.
pub(super) fn region(
    key: ColumnsKey,
    input: &Input,
    passes: &[&PassResult],
    (read, within): (&MapsRead, &Within),
) -> InputsHash {
    let mut writing = Writing::new("bvw_terrain precomputed columns: one region");
    writing.key(key);
    for pass in passes {
        if let Some(hash) = pass.region(key, input.region_edge, &input.settings) {
            writing.hash(hash);
        }
    }
    let region_edge = input.region_edge;
    let span = i64::from(region_edge) << key.level;
    let least = [key.position.x, key.position.y]
        .map(|along| i64::from(along) * i64::from(region_edge));
    let most = least.map(|along| along + span - 1);
    // A gully filter reads the surface below it at the columns that hold
    // its pivots, which lie a little farther from the region's columns than
    // the columns themselves: so each value map and cue map that a layer
    // below one follows is read that far out.
    let (pads, cue_pads) = gully_pads(&input.settings, input.settings.stack.len());
    for (map_key, map) in &read.values {
        let pad = pads.get(map_key).copied().unwrap_or(0);
        let reach = within.reach(
            least.map(|along| along - pad),
            most.map(|along| along + pad),
        );
        if let Some(([from, to], _)) = reach {
            writing.bytes(map_key.as_bytes());
            write_cells(&mut writing, map, from, to);
        }
    }
    if let (Some(_), Some([first, last])) =
        (within.reach(least, most), within.cell_range())
    {
        for map in &read.cues {
            writing.bytes(map.key.as_bytes());
            // The cells a column's readings reach: its cell and the cells
            // within the map's reach of it, within the rectangle's cells.
            // A gully filter below a layer that follows it moves the columns
            // read that many columns farther out.
            let pad = cue_pads.get(&map.key).copied().unwrap_or(0);
            let from = [0, 1].map(|axis| {
                ((least[axis] - pad).div_euclid(CELL) - map.reach).max(first[axis])
            });
            let to = [0, 1].map(|axis| {
                ((most[axis] + pad).div_euclid(CELL) + map.reach).min(last[axis])
            });
            write_cue_cells(&mut writing, &map.cells, from, to);
        }
    }
    writing.finish()
}

/// Writes the painted cells of the cue map `map` from `least` to `most`,
/// both included, along x and along z: each one's place, slot and level, and
/// how many.
pub(super) fn write_cue_cells(
    writing: &mut Writing,
    map: &CueMap,
    least: [i64; 2],
    most: [i64; 2],
) {
    let mut count = 0;
    map.painted_cells(least, most, &mut |cell, slot, level| {
        writing
            .number(cell[0])
            .number(cell[1])
            .number(i64::from(slot))
            .number(i64::from(level));
        count += 1;
    });
    writing.number(count);
}

/// Writes the painted cells of `map` from `least` to `most`, both included,
/// along x and along z: each one's place and value, and how many.
pub(super) fn write_cells(
    writing: &mut Writing,
    map: &ValueMap,
    least: [i64; 2],
    most: [i64; 2],
) {
    let mut count = 0;
    map.painted_cells(least, most, &mut |cell, value| {
        writing
            .number(cell[0])
            .number(cell[1])
            .number(i64::from(value));
        count += 1;
    });
    writing.number(count);
}

/// Returns the painted maps that every precomputed column of `settings`
/// reads, each with its cells in `maps`: the enabled value maps and cue maps
/// that an enabled noise layer of the stack, a field one follows or a kept
/// input follows, at any depth, or that the columns keep. A map `maps`
/// doesn't hold reads as unpainted.
pub(super) fn maps_read(settings: &TerrainSettings, maps: &PaintedMaps) -> MapsRead {
    let values = read_value_maps(settings)
        .into_iter()
        .map(|key| (key, maps.values().get(key).cloned().unwrap_or_default()))
        .collect();
    let cues = read_cue_maps(settings)
        .into_iter()
        .filter_map(|key| {
            let plan = Plan::of(settings, key)?;
            let Some(PaintedMapKind::Cues(cue_map)) = settings
                .painted_maps
                .iter()
                .find(|map| map.key == key)
                .map(|map| &map.kind)
            else {
                return None;
            };
            // The blur and the distance's reach, Catmull-Rom's two cells
            // and the one it's rounded up by, and the wobble's.
            let wobble = (cue_map.wobble_strength / CELL as f64).ceil();
            let wobble = if wobble.is_finite() && wobble < 1.0e12 {
                wobble as i64
            } else {
                1_000_000_000_000
            };
            Some(CueMapRead {
                key,
                cells: maps.cue_cells(key).cloned().unwrap_or_default(),
                reach: plan.reach() + 3 + wobble + 1,
            })
        })
        .collect();
    MapsRead { values, cues }
}

/// A stored snapshot's painted inputs when its region hashes cannot be rebuilt.
pub(super) fn stored_paint(settings: &TerrainSettings, maps: &PaintedMaps) -> InputsHash {
    let read = maps_read(settings, maps);
    let mut writing = Writing::new("bvw_terrain stored columns: painted cells");
    // Authored cell coordinates come from i32 region keys. Allow their
    // full extent without overflowing the subtraction in the cell iterators.
    let [least, most] = [[i64::MIN / 2; 2], [i64::MAX / 2; 2]];
    writing.number(read.values.len() as i64);
    for (key, map) in read.values {
        writing.bytes(key.as_bytes());
        write_cells(&mut writing, &map, least, most);
    }
    writing.number(read.cues.len() as i64);
    for map in read.cues {
        writing.bytes(map.key.as_bytes());
        write_cue_cells(&mut writing, &map.cells, least, most);
    }
    writing.finish()
}

/// Returns the keys of the value maps every precomputed column of
/// `settings` reads, sorted: see [`maps_read`].
pub(super) fn read_value_maps(settings: &TerrainSettings) -> Vec<Uuid> {
    let followed = followed(settings, &kept_inputs(settings));
    settings
        .painted_maps
        .iter()
        .filter(|map| {
            map.enabled
                && matches!(map.kind, PaintedMapKind::Values)
                && followed.keys.contains(&map.key)
        })
        .map(|map| map.key)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Returns the keys of the cue maps every precomputed column of `settings`
/// reads, sorted: see [`maps_read`].
pub(super) fn read_cue_maps(settings: &TerrainSettings) -> Vec<Uuid> {
    let followed = followed(settings, &kept_inputs(settings));
    settings
        .painted_maps
        .iter()
        .filter(|map| match &map.kind {
            PaintedMapKind::Cues(cues) => {
                map.enabled
                    && cues.cues.iter().any(|cue| {
                        followed
                            .cues
                            .iter()
                            .any(|(followed, _)| *followed == cue.key)
                    })
            }
            PaintedMapKind::Values => false,
        })
        .map(|map| map.key)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Returns the hash of what the hint bounds read: the columns, through
/// `every_column` and each region of columns' own hash, in `regions`'
/// order, and the soil layers' and material rules' bounds and the cave
/// carvers' reach, which the base top follows.
pub(super) fn hint_bounds(
    settings: &TerrainSettings,
    every_column: InputsHash,
    regions: &[(ColumnsKey, InputsHash)],
) -> InputsHash {
    let mut writing = Writing::new("bvw_terrain hint bounds");
    writing.hash(every_column).number(regions.len() as i64);
    for (key, hash) in regions {
        writing.key(*key).hash(*hash);
    }
    writing.json(&hint_bounds_read(settings));
    write_cave_reach(settings, &mut writing);
    writing.finish()
}

/// Writes what the base top reads of the enabled cave carvers' reaches,
/// where an enabled material rule of a material other than the base
/// material has a range over depth below a cave or height above a cave
/// with a to end: whether any carver can carve, the most depth any
/// reaches and the least height, which set the lowest cave air can be.
/// Otherwise the base top reads nothing of the carvers, and nothing of
/// them is written.
fn write_cave_reach(settings: &TerrainSettings, writing: &mut Writing) {
    let closed_over_caves = |condition: &Condition| {
        matches!(
            &condition.kind,
            ConditionKind::Range {
                input: CurveInput::BuiltIn(
                    BuiltInInput::DepthBelowCave | BuiltInInput::HeightAboveCave
                ),
                to: Some(_),
                ..
            }
        )
    };
    let read = settings.material_rules.iter().any(|rule| {
        rule.enabled
            && rule.material != settings.base_material
            && rule.conditions.iter().any(closed_over_caves)
    });
    if !read {
        writing.number(0);
        return;
    }
    let reach = Caves::new(settings).reach();
    let mut lowest_height = f64::INFINITY;
    for height in &reach.heights {
        if height.least < lowest_height {
            lowest_height = height.least;
        }
    }
    writing
        .number(1)
        .number(i64::from(!reach.heights.is_empty()))
        .float(reach.deepest)
        .float(lowest_height);
}

/// Returns the hash of what an erosion step's stream power reads, the
/// step `step` of `settings`, given the results of the passes before it,
/// `earlier`, each an earlier erosion step's stream power's: the algorithm
/// version, the base height, the seed, the rectangle, which anchors its
/// nodes, the sea level, the enabled entries of the stack from the bottom
/// up to and including the step, the noise fields that their noise layers
/// and their stream power's erodibility follow, at any depth, in the order
/// of their keys, the content of each earlier result, and the painted
/// cells its nodes read of each enabled value map that they follow.
///
/// The hash ignores names. Earlier gully filters affect the surface
/// sampled by this step. Its own filter runs after stream power, so it
/// does not affect the hash. Fill, soil layers, material rules, cave
/// carvers and water also lie outside this calculation.
pub(super) fn stream_power(
    settings: &TerrainSettings,
    step: Uuid,
    earlier: &[&PassResult],
    maps: &PaintedMaps,
    grid: &NodeGrid,
) -> InputsHash {
    let mut read = settings.clone();
    if let Some(end) = read.stack.iter().position(|entry| entry.key == step) {
        read.stack.truncate(end + 1);
    }
    read.stack.retain(|entry| entry.enabled);
    let mut keys = Vec::new();
    let mut cues = Vec::new();
    // The gully filters of the steps before it, which shape the surface its
    // nodes sample, are read; its own, which comes after, is not.
    let gullies: Vec<bool> = read
        .stack
        .iter()
        .map(|entry| match &entry.kind {
            StackEntryKind::ErosionStep(erosion) => {
                entry.key != step && erosion.gully_filter.enabled
            }
            StackEntryKind::NoiseLayer(_) => false,
        })
        .collect();
    for entry in &mut read.stack {
        entry.name.clear();
        let mut follow = |setting: &Setting| {
            walk(setting, &mut |input: &CurveInput| match input {
                CurveInput::Key(key) => keys.push(*key),
                CurveInput::Cue(cue) => cues.push((cue.cue, cue.reading)),
                CurveInput::BuiltIn(_) => {}
            });
        };
        match &entry.kind {
            StackEntryKind::NoiseLayer(layer) => {
                for setting in [&layer.height, &layer.smoothness, &layer.opacity] {
                    follow(setting);
                }
            }
            StackEntryKind::ErosionStep(erosion) => {
                if erosion.stream_power.enabled {
                    follow(&erosion.stream_power.erodibility);
                }
                if entry.key != step && erosion.gully_filter.enabled {
                    for setting in gully_settings(erosion) {
                        follow(setting);
                    }
                }
            }
        }
    }
    let followed = closure(settings, keys, cues);
    let read_cues = cue_maps_followed(settings, &followed);
    read.noise_fields
        .retain(|field| followed.keys.contains(&field.key));
    read.noise_fields.sort_by_key(|field| field.key);
    for field in &mut read.noise_fields {
        field.name.clear();
    }
    let json = read.to_json();
    let mut written = Map::new();
    if !read_cues.is_empty() {
        written.insert("cue_maps".into(), cue_maps_json(settings, &read_cues));
    }
    for key in [
        "base_height",
        "seed",
        "rectangle",
        "sea_level",
        "noise_fields",
        "stack",
    ] {
        if let Some(value) = json.get(key) {
            written.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(Value::Array(stack)) = written.get_mut("stack") {
        for (entry, gully) in stack.iter_mut().zip(gullies) {
            if let Value::Object(entry) = entry
                && entry.get("entry") == Some(&Value::from("erosion_step"))
                && !gully
            {
                entry.remove("seed");
                entry.remove("gully_filter");
            }
        }
    }
    written.insert(
        "algorithm_version".into(),
        settings.algorithm_version.0.into(),
    );
    let mut writing = Writing::new("bvw_terrain stream power");
    writing.json(&written).number(earlier.len() as i64);
    for result in earlier {
        writing.hash(result.content());
    }
    // The painted cells of each enabled value map it reads that its nodes'
    // readings reach within the rectangle.
    let read_maps: BTreeSet<Uuid> = settings
        .painted_maps
        .iter()
        .filter(|map| {
            map.enabled
                && matches!(map.kind, PaintedMapKind::Values)
                && followed.keys.contains(&map.key)
        })
        .map(|map| map.key)
        .collect();
    let rectangle = &settings.rectangle;
    let within = Within::new(
        [rectangle.from.x, rectangle.from.z],
        [rectangle.to.x, rectangle.to.z],
    );
    let [nx, nz] = grid.counts();
    // The nodes' columns, and the pivots of the earlier gully filters
    // around them.
    let step_at = settings
        .stack
        .iter()
        .position(|entry| entry.key == step)
        .unwrap_or(settings.stack.len());
    let (pads, _) = gully_pads(settings, step_at);
    let first = grid.column([0, 0]).map(i64::from);
    let last = grid.column([nx - 1, nz - 1]).map(i64::from);
    writing.number(read_maps.len() as i64);
    for key in read_maps {
        writing.bytes(key.as_bytes());
        let pad = pads.get(&key).copied().unwrap_or(0);
        let reach = within.reach(
            first.map(|along| along - pad),
            last.map(|along| along + pad),
        );
        match (maps.values().get(key), reach) {
            (Some(map), Some(([least, most], _))) => {
                write_cells(&mut writing, map, least, most);
            }
            _ => {
                writing.number(0);
            }
        }
    }
    // The painted cells of each cue map it reads, within the rectangle's
    // cells, written only where there are any, so a terrain with none hashes
    // as it did before.
    if let Some([least, most]) = within.cell_range() {
        for key in &read_cues {
            writing.bytes(key.as_bytes());
            match maps.cue_cells(*key) {
                Some(cells) => write_cue_cells(&mut writing, cells, least, most),
                None => {
                    writing.number(0);
                }
            }
        }
    }
    writing.finish()
}

/// Returns the keys of the enabled cue maps one of whose cues' readings
/// `followed` holds, sorted.
fn cue_maps_followed(settings: &TerrainSettings, followed: &Followed) -> Vec<Uuid> {
    settings
        .painted_maps
        .iter()
        .filter(|map| match &map.kind {
            PaintedMapKind::Cues(cues) => {
                map.enabled
                    && cues
                        .cues
                        .iter()
                        .any(|cue| followed.cues.iter().any(|(held, _)| *held == cue.key))
            }
            PaintedMapKind::Values => false,
        })
        .map(|map| map.key)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Returns the settings of the cue maps `keys`, sorted by key, as JSON,
/// with their names and their cues' names and colours blank: all a reading
/// is worked out from but the cells.
fn cue_maps_json(settings: &TerrainSettings, keys: &[Uuid]) -> Value {
    let mut maps = settings.clone();
    maps.painted_maps.retain(|map| keys.contains(&map.key));
    maps.painted_maps.sort_by_key(|map| map.key);
    for map in &mut maps.painted_maps {
        map.name.clear();
        if let PaintedMapKind::Cues(cues) = &mut map.kind {
            for cue in &mut cues.cues {
                cue.name.clear();
                cue.colour = [0; 3];
            }
        }
    }
    maps.to_json()
        .get("painted_maps")
        .cloned()
        .unwrap_or(Value::Null)
}

/// Returns the hash of what the rivers and lakes pass reads, given the
/// results of the passes before it, `earlier`, each an erosion step's
/// stream power's: the surface the whole stack and the fill margin leave,
/// the sea level, the water settings and the enabled water guides, the
/// rectangle, and the fill with its height.
///
/// That is the algorithm version, the base height, the seed, the
/// rectangle, the sea level, the fill, its height and margin, the enabled
/// noise layers of the stack in order with an enabled erosion step with
/// stream power or the gully filter on marked as the columns' hash marks it
/// (its key, its node spacing, and its gully filter and seed), since what
/// its stream power changes is read through the content of each earlier
/// result, the noise
/// fields that the noise layers follow, at any depth, in the order of their
/// keys, the water settings but the water material, the enabled guides, and
/// the painted cells that the stack reads of each enabled value map it
/// follows, over the whole rectangle. Names are blank. Soil layers,
/// material rules and cave carvers aren't read, so a change to them reruns
/// nothing.
pub(super) fn rivers(
    settings: &TerrainSettings,
    earlier: &[&PassResult],
    maps: &PaintedMaps,
) -> InputsHash {
    let mut read = settings.clone();
    read.stack.retain(|entry| {
        entry.enabled
            && match &entry.kind {
                StackEntryKind::NoiseLayer(_) => true,
                StackEntryKind::ErosionStep(step) => {
                    step.stream_power.enabled || step.gully_filter.enabled
                }
            }
    });
    for entry in &mut read.stack {
        entry.name.clear();
    }
    // The stack's own noise layers, as no soil layer, rule or carver follows
    // anything it reads.
    let followed = followed(settings, &[]);
    let read_cues = cue_maps_followed(settings, &followed);
    read.noise_fields
        .retain(|field| followed.keys.contains(&field.key));
    read.noise_fields.sort_by_key(|field| field.key);
    for field in &mut read.noise_fields {
        field.name.clear();
    }
    read.water.material = 0;
    read.water_guides.retain(|guide| guide.enabled);
    for guide in &mut read.water_guides {
        guide.name.clear();
    }
    let json = read.to_json();
    let mut written = Map::new();
    if !read_cues.is_empty() {
        written.insert("cue_maps".into(), cue_maps_json(settings, &read_cues));
    }
    for key in [
        "base_height",
        "seed",
        "rectangle",
        "sea_level",
        "fill",
        "fill_height",
        "fill_margin",
        "noise_fields",
        "stack",
        "water",
        "water_guides",
    ] {
        if let Some(value) = json.get(key) {
            written.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(Value::Array(stack)) = written.get_mut("stack") {
        for entry in stack {
            if let Value::Object(object) = entry
                && object.get("entry") == Some(&Value::from("erosion_step"))
            {
                let marker = erosion_marker(object);
                *entry = Value::Object(marker);
            }
        }
    }
    written.insert(
        "algorithm_version".into(),
        settings.algorithm_version.0.into(),
    );
    let mut writing = Writing::new("bvw_terrain rivers and lakes");
    writing.json(&written).number(earlier.len() as i64);
    for result in earlier {
        writing.hash(result.content());
    }
    let read_maps: BTreeSet<Uuid> = settings
        .painted_maps
        .iter()
        .filter(|map| {
            map.enabled
                && matches!(map.kind, PaintedMapKind::Values)
                && followed.keys.contains(&map.key)
        })
        .map(|map| map.key)
        .collect();
    let rectangle = &settings.rectangle;
    let from = [rectangle.from.x, rectangle.from.z];
    let to = [rectangle.to.x, rectangle.to.z];
    let within = Within::new(from, to);
    writing.number(read_maps.len() as i64);
    for key in read_maps {
        writing.bytes(key.as_bytes());
        match (
            maps.values().get(key),
            within.reach(from, [to[0] - 1, to[1] - 1]),
        ) {
            (Some(map), Some(([least, most], _))) => {
                write_cells(&mut writing, map, least, most);
            }
            _ => {
                writing.number(0);
            }
        }
    }
    // The painted cells of each cue map it reads, within the rectangle's
    // cells, written only where there are any, so a terrain with none hashes
    // as it did before.
    if let Some([least, most]) = within.cell_range() {
        for key in &read_cues {
            writing.bytes(key.as_bytes());
            match maps.cue_cells(*key) {
                Some(cells) => write_cue_cells(&mut writing, cells, least, most),
                None => {
                    writing.number(0);
                }
            }
        }
    }
    writing.finish()
}

/// Returns what a stage that reads the surface the stack leaves reads of
/// an erosion step written as `object`: its key, its node spacing where its
/// stream power is on, and, where its gully filter is on, its seed and the
/// filter's settings.
fn erosion_marker(object: &Map<String, Value>) -> Map<String, Value> {
    let mut marker = Map::new();
    for key in ["entry", "key"] {
        if let Some(value) = object.get(key) {
            marker.insert(key.to_owned(), value.clone());
        }
    }
    let power = object.get("stream_power");
    if power.and_then(|power| power.get("enabled")) == Some(&Value::Bool(true)) {
        let spacing = power
            .and_then(|power| power.get("node_spacing"))
            .cloned()
            .unwrap_or(Value::Null);
        marker.insert("node_spacing".into(), spacing);
    }
    let gully = object.get("gully_filter");
    if gully.and_then(|gully| gully.get("enabled")) == Some(&Value::Bool(true)) {
        for key in ["seed", "gully_filter"] {
            if let Some(value) = object.get(key) {
                marker.insert(key.to_owned(), value.clone());
            }
        }
    }
    marker
}

/// Returns what every precomputed column reads of `settings`, as JSON: the
/// algorithm version, the base height, the seed, the rectangle, the fill,
/// its height and margin, the enabled noise layers and erosion steps with
/// stream power or the gully filter on of the stack in order, the noise
/// fields that one of the noise layers, a gully filter or a kept noise
/// field or value map follows, at any depth, in the order of their keys,
/// the keys of the kept noise fields, and,
/// where there are any, the keys of the value maps the columns read and of
/// those they keep.
///
/// Names are blank. Of an erosion step, its key is written, with its node
/// spacing where its stream power is on, where it reads its change: the
/// change itself, which each region of columns reads in part, enters each
/// region's own hash. Where its gully filter is on, its seed and the
/// filter's settings are written too, which every column reads. The water,
/// the sea level and the painted maps' other settings are passed over, which
/// no column reads until the rivers and lakes pass and the cue maps'
/// readings. A value map read is an enabled one, so its key says all a
/// column reads of its settings.
fn columns_read(settings: &TerrainSettings) -> Map<String, Value> {
    let kept = kept_inputs(settings);
    let kept_maps = kept_value_maps(settings);
    let read_maps = read_value_maps(settings);
    let read_cues = read_cue_maps(settings);
    let kept_cues = kept_cue_readings(settings);
    let mut read = settings.clone();
    read.stack.retain(|entry| {
        entry.enabled
            && match &entry.kind {
                StackEntryKind::NoiseLayer(_) => true,
                StackEntryKind::ErosionStep(step) => {
                    step.stream_power.enabled || step.gully_filter.enabled
                }
            }
    });
    for entry in &mut read.stack {
        entry.name.clear();
    }
    let followed = followed(settings, &kept);
    read.noise_fields
        .retain(|field| followed.keys.contains(&field.key));
    read.noise_fields.sort_by_key(|field| field.key);
    for field in &mut read.noise_fields {
        field.name.clear();
    }
    let json = read.to_json();
    let mut written = Map::new();
    for key in [
        "base_height",
        "seed",
        "rectangle",
        "fill",
        "fill_height",
        "fill_margin",
        "noise_fields",
        "stack",
    ] {
        if let Some(value) = json.get(key) {
            written.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(Value::Array(stack)) = written.get_mut("stack") {
        for entry in stack {
            if let Value::Object(object) = entry
                && object.get("entry") == Some(&Value::from("erosion_step"))
            {
                let marker = erosion_marker(object);
                *entry = Value::Object(marker);
            }
        }
    }
    written.insert(
        "algorithm_version".into(),
        settings.algorithm_version.0.into(),
    );
    let keys = |keys: &[Uuid]| -> Value {
        Value::Array(keys.iter().map(|key| key.to_string().into()).collect())
    };
    written.insert("kept_fields".into(), keys(&kept_fields(settings)));
    // Left out where there are none, so a terrain with no value maps hashes
    // as it did before they were read.
    if !read_maps.is_empty() {
        written.insert("value_maps".into(), keys(&read_maps));
        written.insert("kept_value_maps".into(), keys(&kept_maps));
    }
    // Likewise a terrain with no cue maps hashes as it did before they were
    // read. A cue map's settings are what its readings are worked out from,
    // so all of them are read but its names and colours.
    if !read_cues.is_empty() {
        let mut maps = settings.clone();
        maps.painted_maps.retain(|map| read_cues.contains(&map.key));
        maps.painted_maps.sort_by_key(|map| map.key);
        for map in &mut maps.painted_maps {
            map.name.clear();
            if let PaintedMapKind::Cues(cues) = &mut map.kind {
                for cue in &mut cues.cues {
                    cue.name.clear();
                    cue.colour = [0; 3];
                }
            }
        }
        if let Some(painted) = maps.to_json().get("painted_maps") {
            written.insert("cue_maps".into(), painted.clone());
        }
        written.insert(
            "kept_cue_readings".into(),
            Value::Array(
                kept_cues
                    .iter()
                    .map(|(cue, reading)| {
                        Value::String(format!("{cue} {}", reading.name()))
                    })
                    .collect(),
            ),
        );
    }
    written
}

/// Returns what the hint bounds read of `settings` beyond the columns, as
/// JSON: the enabled soil layers, in order, and the enabled material
/// rules, in order, each with its name blank. A soil layer's material isn't
/// read, and of a rule's material only whether it's the base material,
/// since a rule of the base material doesn't lower the base top.
fn hint_bounds_read(settings: &TerrainSettings) -> Map<String, Value> {
    let mut read = settings.clone();
    read.soil_layers.retain(|layer| layer.enabled);
    for layer in &mut read.soil_layers {
        layer.name.clear();
        layer.material = 0;
    }
    read.material_rules.retain(|rule| rule.enabled);
    let base: Vec<bool> = read
        .material_rules
        .iter()
        .map(|rule| rule.material == settings.base_material)
        .collect();
    for rule in &mut read.material_rules {
        rule.name.clear();
        rule.material = 0;
    }
    let json = read.to_json();
    let mut written = Map::new();
    for key in ["soil_layers", "material_rules"] {
        if let Some(value) = json.get(key) {
            written.insert(key.to_owned(), value.clone());
        }
    }
    written.insert(
        "rules_of_the_base_material".into(),
        Value::Array(base.into_iter().map(Value::Bool).collect()),
    );
    written
}

/// What the columns follow: noise fields' and value maps' keys, and map
/// cues' readings.
struct Followed {
    keys: BTreeSet<Uuid>,
    cues: BTreeSet<(Uuid, Reading)>,
}

/// Returns what an enabled noise layer of the stack or a kept input follows,
/// directly, through a curve at any depth, or through a followed field's
/// settings and field steerings: the keys, those of noise fields and of value
/// maps alike, and the cue readings, a steering's cue's weight among them.
fn followed(settings: &TerrainSettings, kept: &[KeptInput]) -> Followed {
    let mut keys: Vec<Uuid> = Vec::new();
    let mut cues: Vec<(Uuid, Reading)> = Vec::new();
    for input in kept {
        match input {
            KeptInput::Key(key) => keys.push(*key),
            KeptInput::Cue { cue, reading } => cues.push((*cue, *reading)),
        }
    }
    let follow =
        |setting: &Setting, keys: &mut Vec<Uuid>, cues: &mut Vec<(Uuid, Reading)>| {
            walk(setting, &mut |input: &CurveInput| match input {
                CurveInput::Key(key) => keys.push(*key),
                CurveInput::Cue(cue) => cues.push((cue.cue, cue.reading)),
                CurveInput::BuiltIn(_) => {}
            });
        };
    for entry in settings.stack.iter().filter(|entry| entry.enabled) {
        match &entry.kind {
            StackEntryKind::NoiseLayer(layer) => {
                for setting in [&layer.height, &layer.smoothness, &layer.opacity] {
                    follow(setting, &mut keys, &mut cues);
                }
            }
            StackEntryKind::ErosionStep(step) if step.gully_filter.enabled => {
                for setting in gully_settings(step) {
                    follow(setting, &mut keys, &mut cues);
                }
            }
            StackEntryKind::ErosionStep(_) => {}
        }
    }
    closure(settings, keys, cues)
}

/// Returns the settings of an erosion step's gully filter that can follow
/// noise fields and value maps.
fn gully_settings(step: &ErosionStep) -> [&Setting; 3] {
    let filter = &step.gully_filter;
    [&filter.strength, &filter.weight, &filter.detail]
}

/// Returns how far, in columns, a pivot of the gully filter of the erosion
/// step at the stack index `index` of `settings` lies from the column that
/// reads it: the coarsest octave's 1.5 cells, a column's width and the
/// rounding of its pivot's column. 0 where it isn't an enabled erosion step
/// with the gully filter on.
fn gully_reach_of(settings: &TerrainSettings, index: usize) -> i64 {
    let Some(entry) = settings.stack.get(index) else {
        return 0;
    };
    match &entry.kind {
        StackEntryKind::ErosionStep(step)
            if entry.enabled && step.gully_filter.enabled =>
        {
            let reach = step.gully_filter.gully_size * 1.5 + 2.0;
            // No column is farther than an `i32` holds.
            let most = f64::from(i32::MAX);
            (if reach < most { reach } else { most }).ceil() as i64
        }
        _ => 0,
    }
}

/// Returns how far, in columns, the surface below the gully filters of the
/// enabled erosion steps of `settings` from the stack index `from` up to
/// `to` is read from a column: the farthest [`gully_reach_of`] any gives,
/// or 0 where none is enabled.
///
/// A column's offset reads the surface below the filter at the columns that
/// hold its pivots, so what a column reads of the world, such as stream
/// power's nodes, reaches this far beyond the column.
pub(super) fn gully_reach(settings: &TerrainSettings, from: usize, to: usize) -> i64 {
    (from..to.min(settings.stack.len()))
        .map(|index| gully_reach_of(settings, index))
        .fold(0, i64::max)
}

/// Returns how far, in columns, a change of a column's readings of the
/// enabled gully filters of `settings` reaches the surface the editor shows
/// from it, whatever it changes: 1.5 times the largest gully size of those
/// filters, rounded up, and 8 columns more, or 0 where none is enabled.
pub fn gully_invalidation_reach(settings: &TerrainSettings) -> i64 {
    (0..settings.stack.len())
        .map(|index| invalidation_reach_of(settings, index))
        .fold(0, i64::max)
}

/// Returns how far, in columns, a change of the cells of the painted map
/// `key` reaches the surface beyond the columns whose readings it changes,
/// through the enabled gully filters above anything in the stack that
/// follows the map: the largest reach, as `gully_invalidation_reach` gives it, of such a filter,
/// or 0 where there's none.
pub fn gully_invalidation_pad(settings: &TerrainSettings, key: Uuid) -> i64 {
    let (values, cues) = pads_by(settings, settings.stack.len(), invalidation_reach_of);
    values
        .get(&key)
        .or_else(|| cues.get(&key))
        .copied()
        .unwrap_or(0)
}

/// Returns how far, in columns, the gully filter at the stack index `index`
/// of `settings` reaches a changed surface: 1.5 times its gully size,
/// rounded up, and 8 columns. 0 where it isn't an enabled erosion step with
/// the gully filter on.
fn invalidation_reach_of(settings: &TerrainSettings, index: usize) -> i64 {
    match settings.stack.get(index) {
        Some(entry) => match &entry.kind {
            StackEntryKind::ErosionStep(step)
                if entry.enabled && step.gully_filter.enabled =>
            {
                let reach = (step.gully_filter.gully_size * 1.5).ceil() + 8.0;
                // No column is farther than an `i32` holds.
                let most = f64::from(i32::MAX);
                (if reach < most { reach } else { most }) as i64
            }
            _ => 0,
        },
        None => 0,
    }
}

/// Returns how far beyond a column each value map and each cue map is read,
/// in columns. A filter reads the surface at its pivots, including maps
/// that the noise layers and gully filters below it follow, directly or
/// through noise fields. Take the farthest [`gully_reach_of`] any such filter
/// among the first `end` stack entries gives. The first map is keyed by
/// value map, the second by cue map.
fn gully_pads(settings: &TerrainSettings, end: usize) -> (GullyPads, GullyPads) {
    pads_by(settings, end, gully_reach_of)
}

/// [`gully_pads`] with the reach of each filter as `reach_of` gives it.
fn pads_by(
    settings: &TerrainSettings,
    end: usize,
    reach_of: fn(&TerrainSettings, usize) -> i64,
) -> (GullyPads, GullyPads) {
    let mut pads = GullyPads::new();
    let mut cue_pads = GullyPads::new();
    for index in 0..end.min(settings.stack.len()) {
        let reach = reach_of(settings, index);
        if reach == 0 {
            continue;
        }
        let mut keys = Vec::new();
        let mut cues = Vec::new();
        for entry in settings.stack[..index].iter().filter(|entry| entry.enabled) {
            let settings = match &entry.kind {
                StackEntryKind::NoiseLayer(layer) => {
                    [&layer.height, &layer.smoothness, &layer.opacity]
                }
                StackEntryKind::ErosionStep(step) if step.gully_filter.enabled => {
                    gully_settings(step)
                }
                StackEntryKind::ErosionStep(_) => continue,
            };
            for setting in settings {
                walk(setting, &mut |input: &CurveInput| match input {
                    CurveInput::Key(key) => keys.push(*key),
                    CurveInput::Cue(cue) => cues.push((cue.cue, cue.reading)),
                    CurveInput::BuiltIn(_) => {}
                });
            }
        }
        let followed = closure(settings, keys, cues);
        for key in followed.keys {
            let pad: &mut i64 = pads.entry(key).or_insert(0);
            if reach > *pad {
                *pad = reach;
            }
        }
        for (cue, _) in followed.cues {
            let owner = settings.painted_maps.iter().find(|map| match &map.kind {
                PaintedMapKind::Cues(cues) => {
                    cues.cues.iter().any(|held| held.key == cue)
                }
                PaintedMapKind::Values => false,
            });
            if let Some(owner) = owner {
                let pad: &mut i64 = cue_pads.entry(owner.key).or_insert(0);
                if reach > *pad {
                    *pad = reach;
                }
            }
        }
    }
    (pads, cue_pads)
}

/// How far beyond a column a painted map is read, by the map's key.
type GullyPads = std::collections::BTreeMap<Uuid, i64>;

/// Returns what `keys` and `cues` follow with every noise field that one of
/// the keys names follows, through its settings or its steerings, at any
/// depth.
fn closure(
    settings: &TerrainSettings,
    mut keys: Vec<Uuid>,
    mut cues: Vec<(Uuid, Reading)>,
) -> Followed {
    let follow =
        |setting: &Setting, keys: &mut Vec<Uuid>, cues: &mut Vec<(Uuid, Reading)>| {
            walk(setting, &mut |input: &CurveInput| match input {
                CurveInput::Key(key) => keys.push(*key),
                CurveInput::Cue(cue) => cues.push((cue.cue, cue.reading)),
                CurveInput::BuiltIn(_) => {}
            });
        };
    let mut followed = Followed {
        keys: BTreeSet::new(),
        cues: BTreeSet::new(),
    };
    while let Some(key) = keys.pop() {
        if !followed.keys.insert(key) {
            continue;
        }
        let fields = settings.noise_fields.iter();
        for field in fields.filter(|field: &&NoiseField| field.key == key) {
            for setting in [
                &field.roughness,
                &field.valley_smoothing,
                &field.slope_smoothing,
                &field.warp_strength,
            ] {
                follow(setting, &mut keys, &mut cues);
            }
            for steering in &field.steerings {
                cues.push((steering.cue, Reading::Weight));
                follow(&steering.target, &mut keys, &mut cues);
                follow(&steering.strength, &mut keys, &mut cues);
            }
        }
    }
    followed.cues.extend(cues);
    followed
}
