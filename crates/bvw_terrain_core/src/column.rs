//! Column inputs and tiles
//!
//! This module stores the inputs needed to generate voxels in a chunk column.
//! Each column keeps its surface, slope and water, along with the noise
//! fields and value maps used by soil layers, material rules and cave
//! carvers.
//!
//! Both live and precomputed columns round these values before any voxel
//! reads them. Each integer counts steps of the size defined in [`fixed`] for
//! the algorithm version. This gives both paths identical inputs to the
//! surface cut, material selection and carving.
//!
//! - [`KeptColumn`] is a column's built-in values, and [`kept_fields`] and
//!   [`kept_value_maps`] the noise fields and value maps a column keeps
//!   beside them, by key: its kept inputs, [`kept_inputs`].
//! - [`Clamped`] counts the kept values that didn't fit an `i32` of their
//!   steps, or were NaN, by kind, for the author to be told.
//! - [`KeptColumn::fill`] is the fill column, every column beyond the
//!   terrain rectangle, a function of the settings alone.
//! - [`ColumnTile`] is the 34 × 34 cells a chunk column's samples stand on
//!   at an LOD level, its padding included, each holding a column's kept
//!   inputs.
//!
//! These are always compiled, since the runtime half reads them. Working
//! them out is the terrain precompute's, behind `precompute`, in
//! `surface`.

use uuid::Uuid;

use crate::curve::{CurveForm, Input, Reading, Setting};
use crate::settings::{
    CaveShape, ConditionKind, Fill, PaintedMapKind, TerrainSettings, WaterKind,
};

/// The fixed point a precomputed column keeps its values in
///
/// Every kept value is a whole multiple of its step, rounded to the
/// nearest, halves away from zero, as `f64::round` does, and held as an
/// `i32`. Each step but the distance to water's is a power of two, so the
/// value a whole number of them stands for is an `f64` exactly, at any
/// `i32`. A value beyond what an `i32` holds of its steps, such as a
/// surface more than 8,388,608 voxels from 0, keeps the nearest one it
/// holds, and a NaN keeps 0. Nothing is clamped without the author
/// knowing: [`keep`](fixed::keep) counts each such value, and the precompute
/// and the live columns both keep their values through it.
pub mod fixed {
    /// The step of a height, a surface, a water level or the ends of the
    /// cave shield's range: 1/256 voxel.
    pub const HEIGHT: f64 = 1.0 / 256.0;

    /// The step of a slope: 1/256 degree.
    pub const SLOPE: f64 = 1.0 / 256.0;

    /// The step of a noise field's, a value map's, or a cue reading's weight
    /// or level: 2⁻¹⁵.
    pub const FIELD: f64 = 1.0 / 32_768.0;

    /// The step of a cue reading's distance in: 1/256 voxel.
    pub const DISTANCE_IN: f64 = 1.0 / 256.0;

    /// The step of a flow: one column.
    pub const FLOW: f64 = 1.0;

    /// How many steps of the distance to water make a voxel: it's kept in
    /// thirds of a voxel, which a 3-4 chamfer gives exactly.
    pub const DISTANCE_TO_WATER_PER_VOXEL: i32 = 3;

    /// The distance to water within its cap of 8 voxels: 0 to 24 thirds.
    pub const DISTANCE_TO_WATER_CAP: i32 = 24;

    /// The distance to water a column keeps when no wet column lies within
    /// the cap: 25.
    pub const BEYOND_THE_CAP: i32 = 25;

    /// Returns `value` as a whole number of `step`s, rounded to the
    /// nearest, halves away from zero.
    ///
    /// Every step here but the distance to water's is a power of two, so
    /// `value / step` is exact and only the rounding rounds.
    pub fn steps(value: f64, step: f64) -> i32 {
        keep(value, step, &mut 0)
    }

    /// Returns `value` as a whole number of `step`s, as [`steps`] does, and
    /// adds 1 to `clamped` where it doesn't fit an `i32` of them and keeps
    /// the nearest one, or is NaN and keeps 0.
    pub fn keep(value: f64, step: f64, clamped: &mut u32) -> i32 {
        let steps = (value / step).round();
        // A NaN fits nowhere.
        let fits = f64::from(i32::MIN) <= steps && steps <= f64::from(i32::MAX);
        if !fits {
            *clamped = clamped.saturating_add(1);
        }
        steps as i32
    }

    /// Returns the value that `steps` whole `step`s stand for: exactly, for
    /// a step that is a power of two.
    pub fn value(steps: i32, step: f64) -> f64 {
        f64::from(steps) * step
    }

    /// Returns a distance to water within the cap, kept in thirds of a
    /// voxel, in voxels: the nearest `f64` to it, which is exact for whole
    /// voxels. A third of a voxel has no `f64` of its own.
    pub fn distance_to_water(thirds: i32) -> f64 {
        f64::from(thirds) / f64::from(DISTANCE_TO_WATER_PER_VOXEL)
    }
}

/// The height of the highest water voxel of a column whose water level is
/// `level` voxels: the voxel whose centre lies the highest below it,
/// ⌈w − 0.5⌉ − 1.
pub fn highest_water_voxel(level: f64) -> i32 {
    ((level - 0.5).ceil() as i64 - 1).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
        as i32
}

/// How many [`fixed::HEIGHT`]s the cave shield reaches beyond its water and
/// its ground: 2 voxels.
const SHIELD_STEPS: i32 = 2 * 256;

/// A precomputed column's built-in values, each a whole number of its
/// [`fixed`] step: what the column keeps besides its noise fields.
///
/// Until the rivers and lakes pass fills them, every column's water is a
/// dry column's: no water within the cap, so its distance to water is
/// [`fixed::BEYOND_THE_CAP`] with no nearest water and no water level; its
/// flow 0; and an empty cave shield.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KeptColumn {
    /// The terrain surface, in [`fixed::HEIGHT`]s.
    pub surface: i32,
    /// The slope, in [`fixed::SLOPE`]s: 0 for flat to 23,040 for 90°.
    pub slope: i32,
    /// The distance to the nearest wet column, in thirds of a voxel, from 0
    /// to 24, or [`fixed::BEYOND_THE_CAP`].
    pub distance_to_water: i32,
    /// The kind of the nearest water, or none beyond the cap.
    pub nearest_water: Option<WaterKind>,
    /// The nearest water's level, in [`fixed::HEIGHT`]s, or none beyond the
    /// cap.
    pub water_level: Option<i32>,
    /// How many columns drain through the column, its own included.
    pub flow: i32,
    /// The cave shield's range, from and to, in [`fixed::HEIGHT`]s, or none
    /// where it's empty.
    pub cave_shield: Option<[i32; 2]>,
    /// Where the column lies within its cell at a coarse LOD level, along x
    /// and z, in level-0 columns: (0, 0) for a cell's minimum corner and at
    /// level 0, and the offset of the river column that a cell a river runs
    /// through takes.
    pub river_offset: [i32; 2],
}

impl KeptColumn {
    /// Returns a dry column of the kept `surface` and `slope`.
    pub fn dry(surface: i32, slope: i32) -> Self {
        Self {
            surface,
            slope,
            distance_to_water: fixed::BEYOND_THE_CAP,
            nearest_water: None,
            water_level: None,
            flow: 0,
            cave_shield: None,
            river_offset: [0, 0],
        }
    }

    /// Returns the water level of the column's own water, in
    /// [`fixed::HEIGHT`]s: none where it's dry. A wet column is one at
    /// distance 0.
    pub fn own_water_level(&self) -> Option<i32> {
        match self.distance_to_water {
            0 => self.water_level,
            _ => None,
        }
    }

    /// Returns the height of the column's highest water voxel, at
    /// y = ⌈w − 0.5⌉ − 1 for its water level w, or none where it's dry.
    pub fn highest_water_voxel(&self) -> Option<i32> {
        self.own_water_level()
            .map(|level| highest_water_voxel(fixed::value(level, fixed::HEIGHT)))
    }

    /// Returns the column's water depth: its water level less its surface,
    /// 0 where it's dry.
    pub fn water_depth(&self) -> f64 {
        match self.own_water_level() {
            Some(level) => fixed::value(level, fixed::HEIGHT) - self.surface(),
            None => 0.0,
        }
    }

    /// Returns the column's distance to water in voxels: 8⅓ beyond the cap.
    pub fn distance(&self) -> f64 {
        fixed::distance_to_water(self.distance_to_water)
    }

    /// Returns the column's height above water: its surface less the
    /// nearest water's level, or none where no wet column lies within the
    /// cap.
    pub fn height_above_water(&self) -> Option<f64> {
        let level = self
            .water_level
            .filter(|_| self.distance_to_water <= fixed::DISTANCE_TO_WATER_CAP)?;
        Some(self.surface() - fixed::value(level, fixed::HEIGHT))
    }

    /// Returns whether the cave shield keeps the voxel at height `y` solid:
    /// its centre lies within the shield's range, ends included.
    pub fn shields(&self, y: i32) -> bool {
        self.cave_shield.is_some_and(|[from, to]| {
            let centre = f64::from(y) + 0.5;
            fixed::value(from, fixed::HEIGHT) <= centre
                && centre <= fixed::value(to, fixed::HEIGHT)
        })
    }

    /// Returns the fill column of `settings`: every column beyond the
    /// terrain rectangle, whatever the fill. Its surface is the fill height,
    /// its slope 0, its flow 0 and its water a dry column's, and each noise
    /// field it keeps is 0.
    ///
    /// Beyond the rectangle the generator puts it in every cell, and decides
    /// what a voxel there is: with the fill `none`, none is terrain.
    pub fn fill(settings: &TerrainSettings) -> Self {
        let surface = fixed::steps(settings.fill_height, fixed::HEIGHT);
        match Self::fill_sea(settings) {
            Some(sea) => Self {
                distance_to_water: 0,
                nearest_water: Some(WaterKind::Sea),
                water_level: Some(sea),
                cave_shield: Some([
                    surface.saturating_sub(SHIELD_STEPS),
                    sea.saturating_add(SHIELD_STEPS),
                ]),
                ..Self::dry(surface, 0)
            },
            None => Self::dry(surface, 0),
        }
    }

    /// Returns the sea level in [`fixed::HEIGHT`]s where the fill column is
    /// under the sea: water is enabled and the fill is a floor lying below
    /// the sea level.
    pub fn fill_sea(settings: &TerrainSettings) -> Option<i32> {
        (settings.water.enabled
            && settings.fill == Fill::Floor
            && settings.fill_height < settings.sea_level)
            .then(|| fixed::steps(settings.sea_level, fixed::HEIGHT))
    }

    /// Returns how many of the fill column's values were clamped, as
    /// [`fill`](Self::fill) keeps them: its surface, where the fill height
    /// lies beyond what an `i32` of 1/256 voxels holds. Each cell its caller
    /// puts it in holds that many.
    pub fn fill_clamped(settings: &TerrainSettings) -> Clamped {
        let mut clamped = Clamped::default();
        fixed::keep(settings.fill_height, fixed::HEIGHT, &mut clamped.surface);
        clamped
    }

    /// Returns the terrain surface, in voxels.
    pub fn surface(&self) -> f64 {
        fixed::value(self.surface, fixed::HEIGHT)
    }

    /// Returns the slope, in degrees.
    pub fn slope(&self) -> f64 {
        fixed::value(self.slope, fixed::SLOPE)
    }
}

/// How many kept values, of each kind, didn't fit an `i32` of their
/// [`fixed`] steps and kept the nearest one it holds, or were NaN and kept
/// 0: over a column, or over the cells of a [`ColumnTile`] worked out.
///
/// The precompute and the live columns count through [`fixed::keep`]
/// alike. The values the rivers and lakes pass keeps are a dry column's
/// until it fills them, so none of them is counted yet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Clamped {
    /// Terrain surfaces.
    pub surface: u32,
    /// Slopes.
    pub slope: u32,
    /// Kept noise fields' values, every field's together.
    pub noise_fields: u32,
}

impl Clamped {
    /// Returns whether any value was clamped.
    pub fn any(&self) -> bool {
        *self != Self::default()
    }

    /// Adds `other`'s counts to these.
    pub fn add(&mut self, other: Clamped) {
        self.surface = self.surface.saturating_add(other.surface);
        self.slope = self.slope.saturating_add(other.slope);
        self.noise_fields = self.noise_fields.saturating_add(other.noise_fields);
    }
}

/// Returns the keys of the noise fields a column of `settings` keeps,
/// sorted: each noise field that an enabled soil layer, material rule or
/// cave carver follows, directly or through a curve at any depth of
/// nesting, and no other. A disabled one is skipped and costs nothing, so
/// a field only disabled ones follow isn't kept. A key that names a value
/// map, or nothing, isn't a noise field's.
pub fn kept_fields(settings: &TerrainSettings) -> Vec<Uuid> {
    let mut keys = followed_by_the_runtime_half(settings);
    keys.retain(|key| settings.noise_fields.iter().any(|field| field.key == *key));
    keys.sort();
    keys.dedup();
    keys
}

/// Returns the keys of the value maps a column of `settings` keeps, sorted:
/// each enabled value map that an enabled soil layer, material rule or cave
/// carver follows, directly or through a curve at any depth of nesting, as
/// [`kept_fields`] keeps noise fields. A disabled value map reads 0
/// everywhere, so it isn't kept.
pub fn kept_value_maps(settings: &TerrainSettings) -> Vec<Uuid> {
    let mut keys = followed_by_the_runtime_half(settings);
    keys.retain(|key| {
        settings.painted_maps.iter().any(|map| {
            map.key == *key && map.enabled && matches!(map.kind, PaintedMapKind::Values)
        })
    });
    keys.sort();
    keys.dedup();
    keys
}

/// One input a column keeps beside its built-in values: a noise field's or a
/// value map's value by its key, or a cue's reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeptInput {
    /// The value of the noise field or the value map of this key.
    Key(Uuid),
    /// A reading of a map cue.
    Cue {
        /// The map cue's key.
        cue: Uuid,
        /// Which reading of it.
        reading: Reading,
    },
}

impl KeptInput {
    /// The fixed-point step of this input, in its own units.
    pub(crate) fn step(self) -> f64 {
        match self {
            Self::Cue {
                reading: Reading::DistanceIn,
                ..
            } => fixed::DISTANCE_IN,
            _ => fixed::FIELD,
        }
    }

    /// Returns the key of the noise field or the value map this input is the
    /// value of, or none for a cue reading.
    pub fn key(self) -> Option<Uuid> {
        match self {
            Self::Key(key) => Some(key),
            Self::Cue { .. } => None,
        }
    }

    /// Returns whether `input`, an input of a curve, is this kept input.
    pub fn is(&self, input: &Input) -> bool {
        match (self, input) {
            (Self::Key(kept), Input::Key(key)) => kept == key,
            (Self::Cue { cue, reading }, Input::Cue(followed)) => {
                *cue == followed.cue && *reading == followed.reading
            }
            _ => false,
        }
    }
}

/// Returns the cue readings a column of `settings` keeps, sorted by the
/// cue's key and then by the reading's name: each reading of a map cue of an
/// enabled cue map that an enabled soil layer, material rule or cave carver
/// follows, directly or through a curve at any depth of nesting, as
/// [`kept_fields`] keeps noise fields. A cue of a disabled cue map, or of no
/// cue map, reads 0 everywhere, so it isn't kept.
pub fn kept_cue_readings(settings: &TerrainSettings) -> Vec<(Uuid, Reading)> {
    let mut readings = Vec::new();
    for_each_followed_input(settings, &mut |input| {
        if let Input::Cue(reading) = input {
            readings.push((reading.cue, reading.reading));
        }
    });
    readings.retain(|(cue, _)| {
        settings.painted_maps.iter().any(|map| match &map.kind {
            PaintedMapKind::Cues(cues) => {
                map.enabled && cues.cues.iter().any(|held| held.key == *cue)
            }
            PaintedMapKind::Values => false,
        })
    });
    readings.sort_by(|a, b| (a.0, a.1.name()).cmp(&(b.0, b.1.name())));
    readings.dedup();
    readings
}

/// Returns everything a column of `settings` keeps beside its built-in
/// values, in the order a [`ColumnTile`] holds them: the noise fields of
/// [`kept_fields`], then the cue readings of [`kept_cue_readings`], then the
/// value maps of [`kept_value_maps`].
pub fn kept_inputs(settings: &TerrainSettings) -> Vec<KeptInput> {
    let mut kept: Vec<KeptInput> = kept_fields(settings)
        .into_iter()
        .map(KeptInput::Key)
        .collect();
    kept.extend(
        kept_cue_readings(settings)
            .into_iter()
            .map(|(cue, reading)| KeptInput::Cue { cue, reading }),
    );
    kept.extend(kept_value_maps(settings).into_iter().map(KeptInput::Key));
    kept
}

/// Returns the place of the curve input `input` among `kept`, a column's
/// kept inputs in the order of [`kept_inputs`], if it's there.
pub fn kept_place(kept: &[KeptInput], input: &Input) -> Option<usize> {
    kept.iter().position(|held| held.is(input))
}

/// Returns the key of every noise field and value map that an enabled soil
/// layer, material rule or cave carver of `settings` follows, directly or
/// through a curve at any depth of nesting, in no order, some more than
/// once.
fn followed_by_the_runtime_half(settings: &TerrainSettings) -> Vec<Uuid> {
    let mut keys = Vec::new();
    for_each_followed_input(settings, &mut |input| {
        if let Input::Key(key) = input {
            keys.push(*key);
        }
    });
    keys
}

/// Calls `visit` with every input that an enabled soil layer, material
/// rule or cave carver of `settings` follows, directly or through a curve
/// at any depth of nesting, in no order, some more than once.
fn for_each_followed_input(settings: &TerrainSettings, visit: &mut impl FnMut(&Input)) {
    let mut follow = |input: &Input| visit(input);
    for soil_layer in settings.soil_layers.iter().filter(|layer| layer.enabled) {
        walk(&soil_layer.thickness, &mut follow);
    }
    for rule in settings.material_rules.iter().filter(|rule| rule.enabled) {
        for condition in &rule.conditions {
            match &condition.kind {
                ConditionKind::Range { input, from, to } => {
                    follow(input);
                    for end in [from, to].into_iter().flatten() {
                        walk(end, &mut follow);
                    }
                }
                ConditionKind::Chance { chance } => walk(chance, &mut follow),
                ConditionKind::SoilLayers { .. } | ConditionKind::NearestWater { .. } => {
                }
            }
        }
    }
    for carver in settings.cave_carvers.iter().filter(|carver| carver.enabled) {
        match &carver.shape {
            CaveShape::Rooms { openness, .. } => walk(openness, &mut follow),
            CaveShape::Tunnels { width } | CaveShape::Fissures { width } => {
                walk(width, &mut follow);
            }
        }
    }
}

/// Calls `visit` with the input of every curve of `setting`, its nested
/// curves' included.
pub(crate) fn walk(setting: &Setting, visit: &mut impl FnMut(&Input)) {
    let Setting::Curve(curve) = setting else {
        return;
    };
    visit(&curve.input);
    match &curve.form {
        CurveForm::Points { points, .. } => {
            for point in points {
                walk(&point.value, visit);
            }
        }
        CurveForm::Terraces(terraces) => {
            walk(&terraces.step_height, visit);
            walk(&terraces.sharpness, visit);
        }
    }
}

/// How many cells a column tile has along each axis: a chunk's 32 samples
/// and one of padding on each side.
pub const TILE_EDGE: u32 = 34;

/// A column tile: the 34 × 34 cells a chunk column's samples stand on at an
/// LOD level, its padding included, each holding a precomputed column's
/// kept inputs.
///
/// At level L, cell (i, j)'s minimum corner is the column of the chunk
/// column's first column less 2^L, plus (i, j)·2^L, and the cell holds that
/// column's values: so a coarse level's cell holds exactly level 0's values
/// at its minimum corner. Its kept inputs, noise fields then value maps,
/// are those of [`kept_inputs`], in their order. It counts the values [`Clamped`] in the cells worked out;
/// the fill column's own count is [`KeptColumn::fill_clamped`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnTile {
    level: u8,
    first_column: [i32; 2],
    fields: Vec<KeptInput>,
    columns: Vec<KeptColumn>,
    field_values: Vec<i32>,
    clamped: Clamped,
}

impl ColumnTile {
    /// Returns the tile of the chunk column whose first column is
    /// `first_column`, at LOD level `level`, keeping the inputs `fields`,
    /// noise fields then value maps, with every cell holding `fill` and
    /// each of its kept inputs
    /// at 0: the fill column, until something works its cells out.
    ///
    /// # Panics
    ///
    /// If `level` is 32 or more.
    pub fn new(
        level: u8,
        first_column: [i32; 2],
        fields: Vec<KeptInput>,
        fill: KeptColumn,
    ) -> Self {
        assert!(level < 32, "an LOD level is below 32");
        let cells = (TILE_EDGE * TILE_EDGE) as usize;
        Self {
            level,
            first_column,
            columns: vec![fill; cells],
            field_values: vec![0; cells * fields.len()],
            fields,
            clamped: Clamped::default(),
        }
    }

    /// Returns the tile's LOD level.
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Returns the first column of the tile's chunk column, in level-0
    /// voxels: the minimum corner of the cell (1, 1).
    pub fn first_column(&self) -> [i32; 2] {
        self.first_column
    }

    /// Returns the keys of the inputs the tile's cells keep, noise fields
    /// then value maps, in their
    /// order.
    pub fn fields(&self) -> &[KeptInput] {
        &self.fields
    }

    /// Returns the column at the minimum corner of `cell`, in level-0
    /// voxels. Padding cells may lie beyond what an `i32` holds.
    pub fn cell_column(&self, [i, j]: [u32; 2]) -> [i64; 2] {
        let spacing = 1i64 << self.level;
        let along =
            |first: i32, cell: u32| i64::from(first) + (i64::from(cell) - 1) * spacing;
        [
            along(self.first_column[0], i),
            along(self.first_column[1], j),
        ]
    }

    /// Returns how many values were clamped in the cells worked out: none
    /// in a new tile, whose cells hold the fill column.
    pub fn clamped(&self) -> Clamped {
        self.clamped
    }

    /// Returns the built-in values of `cell`.
    ///
    /// # Panics
    ///
    /// If `cell` lies outside the tile.
    pub fn column(&self, cell: [u32; 2]) -> &KeptColumn {
        &self.columns[Self::index(cell)]
    }

    /// Returns the kept values of a cell so a pass can apply its readings
    /// without rewriting the cell's fields or clamped counts.
    pub fn kept_mut(&mut self, cell: [u32; 2]) -> &mut KeptColumn {
        &mut self.columns[Self::index(cell)]
    }

    /// Returns the inputs `cell` keeps, noise fields then value maps, in the
    /// order of [`fields`](Self::fields), in each input's fixed-point step.
    ///
    /// # Panics
    ///
    /// If `cell` lies outside the tile.
    pub fn field_values(&self, cell: [u32; 2]) -> &[i32] {
        let count = self.fields.len();
        let at = Self::index(cell) * count;
        &self.field_values[at..at + count]
    }

    /// Puts `column` and its kept inputs `fields`, in the order of
    /// [`fields`](Self::fields), in `cell`, and adds the values `clamped`
    /// working the column out clamped to the tile's count: none for a
    /// column read from a precomputed terrain's stored columns. A cell is
    /// set once.
    ///
    /// # Panics
    ///
    /// If `cell` lies outside the tile, or `fields` doesn't hold a value
    /// for each of the tile's kept inputs.
    pub fn set(
        &mut self,
        cell: [u32; 2],
        column: KeptColumn,
        fields: &[i32],
        clamped: Clamped,
    ) {
        let at = Self::index(cell);
        self.clamped.add(clamped);
        self.columns[at] = column;
        let count = self.fields.len();
        self.field_values[at * count..(at + 1) * count].copy_from_slice(fields);
    }

    /// Returns the index of `cell` among the cells, in rows along x.
    fn index([i, j]: [u32; 2]) -> usize {
        assert!(i < TILE_EDGE && j < TILE_EDGE, "a cell of a column tile");
        (j * TILE_EDGE + i) as usize
    }
}
