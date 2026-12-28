//! Terrain settings
//!
//! This module groups the settings for one terrain in [`TerrainSettings`].
//! They describe noise fields, painted maps and cues, the stack of layers and
//! erosion steps, soil layers, material rules, cave carvers, water and its
//! guides. The `bvw:terrain` format page defines their names, meanings and
//! ranges.
//!
//! The types hold any value, so that settings can be built in code. The one
//! checker, [`TerrainSettings::check`], says everything a reader refuses in
//! them, and reading a part checks it as it reads.
//!
//! Every type here that a JSON object reads into keeps the object's other
//! keys in its `other_fields`, and writes them back.
//!
//! A key is a random version 4 UUID, fixed when its item is created, unique
//! within the terrain and kept through renames, reorders and edits. A
//! reference names an item by its key.

use serde_json::{Map, Value};
use uuid::Uuid;

use crate::curve::{Input, Setting};

/// The version of the algorithm that makes a terrain's voxels, from its
/// settings.
///
/// Within one release, the same settings give the same voxels on every
/// platform, in an editor and in a game alike, at every LOD level. Version 0
/// is the only version, and it's unstable: another release may give other
/// voxels for the same settings.
///
/// Freezing a version is a later effort. A frozen version will promise:
///
/// - no change that alters any voxel that any settings the version accepts
///   give, at any LOD level, on any platform. That includes reordering
///   operations, and changing a constant, a hash, a seed's derivation or a
///   default. A fix to a bug that changes voxels goes into a new version, and
///   the old one keeps the bug;
/// - that speed, light and which fill hints are given may change, as long as
///   each stays true, and so may a panic, if no output that didn't panic
///   changes;
/// - the same of the terrain precompute: the same inputs give the same
///   precomputed columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AlgorithmVersion(pub u64);

impl AlgorithmVersion {
    /// The latest version, 0. Settings built in code name a version
    /// explicitly, and nothing defaults to this one.
    pub const LATEST: Self = Self(0);

    /// The attribute of a `bvw:terrain` section's entry that names the
    /// version.
    pub const ATTRIBUTE: &'static str = "algorithm_version";

    /// Returns whether this crate makes the voxels of this version. Only
    /// version 0 is made.
    pub fn is_made(self) -> bool {
        self == Self::LATEST
    }

    /// Returns the version that the attributes of a `bvw:terrain` section's
    /// entry name, or `None` when they name none: the attribute is missing,
    /// or isn't an integer of 0 or more. A reader can't use the section
    /// then.
    pub fn from_attributes(attributes: &Map<String, Value>) -> Option<Self> {
        attributes.get(Self::ATTRIBUTE)?.as_u64().map(Self)
    }
}

/// A terrain seed: the 64-bit number that every noise field, erosion step,
/// cave carver and cue map mixes with its own seed number. Settings hold it
/// as 16 lowercase hex digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TerrainSeed(pub u64);

impl TerrainSeed {
    /// Reads a seed written as 16 lowercase hex digits, the one form the
    /// settings allow.
    pub fn parse(hex: &str) -> Option<Self> {
        let lowercase = hex.len() == 16
            && hex
                .bytes()
                .all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f'));
        if !lowercase {
            return None;
        }
        u64::from_str_radix(hex, 16).ok().map(Self)
    }
}

impl std::fmt::Display for TerrainSeed {
    /// Writes the seed as 16 lowercase hex digits.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// A terrain's settings.
///
/// It has no `Default`, so settings built in code name their algorithm
/// version.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainSettings {
    /// The algorithm that makes the settings' voxels. In a world file it's
    /// the `algorithm_version` attribute of the section's entry, and no field
    /// of the part.
    pub algorithm_version: AlgorithmVersion,
    /// The height the terrain surface starts from, beneath the stack.
    pub base_height: f64,
    /// The material of solid voxels below the last soil layer, where no
    /// material rule gives another.
    pub base_material: u32,
    /// The terrain seed.
    pub seed: TerrainSeed,
    /// The height of the sea.
    pub sea_level: f64,
    /// The terrain rectangle.
    pub rectangle: Rectangle,
    /// What lies beyond the rectangle.
    pub fill: Fill,
    /// The height of the floor beyond the rectangle, which the surface blends
    /// toward inside its edge with either fill.
    pub fill_height: f64,
    /// How far inside the rectangle's edge the surface blends toward the fill
    /// height, 0 or more. 0 turns the blend off.
    pub fill_margin: f64,
    /// The settings of the sea, lakes and rivers.
    pub water: Water,
    /// Named noises that settings can follow. Their order changes no voxel.
    pub noise_fields: Vec<NoiseField>,
    /// Maps painted cell by cell over the rectangle, that settings can
    /// follow. Their order changes no voxel.
    pub painted_maps: Vec<PaintedMap>,
    /// What builds the terrain surface, bottom first.
    pub stack: Vec<StackEntry>,
    /// What lies beneath the surface, from the surface down.
    pub soil_layers: Vec<SoilLayer>,
    /// What picks solid voxels' materials over the soil layers, bottom first,
    /// so that a later rule wins.
    pub material_rules: Vec<MaterialRule>,
    /// What carves the caves. Their order changes no voxel.
    pub cave_carvers: Vec<CaveCarver>,
    /// What steers the water. Lake guides are carved first, then paths, each
    /// in the list's order.
    pub water_guides: Vec<WaterGuide>,
    /// Every top-level field that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The terrain rectangle: the columns from `from` up to, but not including,
/// `to`, on both axes.
#[derive(Clone, Debug, PartialEq)]
pub struct Rectangle {
    pub from: ColumnPosition,
    pub to: ColumnPosition,
    /// Every field of the rectangle that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A column, in whole level-0 voxels, as a corner of the terrain rectangle.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnPosition {
    pub x: i64,
    pub z: i64,
    /// Every field of the position that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A point seen from above, in level-0 voxels, as a water guide places it.
#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    pub x: f64,
    pub z: f64,
    /// Every field of the position that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// What a terrain has beyond its terrain rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fill {
    /// `floor`: a flat floor at the fill height, under the sea wherever it
    /// lies below the sea level and water is enabled.
    Floor,
    /// `none`: nothing, so the terrain ends in a cut.
    None,
}

/// A pair of numbers, such as the slopes over which gullies grow.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub from: f64,
    pub to: f64,
    /// Every field of the pair that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The water settings: the sea, lakes and rivers. None of them vary.
#[derive(Clone, Debug, PartialEq)]
pub struct Water {
    /// Whether the terrain has a sea, lakes and rivers.
    pub enabled: bool,
    /// The water material, for the sea, lakes and rivers alike.
    pub material: u32,
    /// The flow, in columns, at which a river starts.
    pub river_start: f64,
    /// A river's width where its flow is 1,000,000 columns.
    pub river_width: f64,
    /// How a river's width grows with its flow.
    pub width_exponent: f64,
    /// A river's depth where its flow is 1,000,000 columns.
    pub river_depth: f64,
    /// How a river's depth grows with its flow.
    pub depth_exponent: f64,
    /// The narrowest a river is, at most `max_width`.
    pub min_width: f64,
    /// The widest a river is.
    pub max_width: f64,
    /// How far a river's water stands below the surface it runs over.
    pub freeboard: f64,
    /// How many rounds of corner cutting smooth a river's course, from 0
    /// to 8.
    pub smoothing: u64,
    /// How far a river's course bends sideways, in river widths.
    pub meander: f64,
    /// The wavelength of the bends, in river widths.
    pub meander_length: f64,
    /// The shortest wavelength of the bends.
    pub min_meander_length: f64,
    /// The steepness, in height per voxel, above which a course doesn't
    /// bend.
    pub meander_slope: f64,
    /// How deep a depression must be to be a lake.
    pub lake_min_depth: f64,
    /// How many columns a depression must hold to be a lake.
    pub lake_min_area: f64,
    /// Every field of the water settings that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A noise field: a named 2D noise giving each column a value from −1 to 1,
/// which settings can follow.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseField {
    /// Its key, by which inputs name the field.
    pub key: Uuid,
    pub name: String,
    /// The field's own seed number.
    pub seed: u32,
    /// How each octave's noise is shaped.
    pub style: Style,
    /// The wavelength of the first octave.
    pub feature_size: f64,
    /// How many octaves of noise it sums.
    pub octaves: u64,
    /// Each octave's amplitude against the one before it.
    pub roughness: Setting,
    /// What each octave's wavelength is divided by against the one before
    /// it.
    pub lacunarity: f64,
    /// How much fine detail fades where the field is low.
    pub valley_smoothing: Setting,
    /// How much fine detail fades where the field is steep.
    pub slope_smoothing: Setting,
    /// How far the warp moves the field. 0 is no warp.
    pub warp_strength: Setting,
    /// The wavelength of the warp's noise.
    pub warp_size: f64,
    /// How many octaves the warp's noise sums.
    pub warp_octaves: u64,
    /// Map cues that move the field's value where they're painted.
    pub steerings: Vec<FieldSteering>,
    /// Every field of the noise field that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// How each octave of a noise is shaped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Style {
    /// `fbm`: as it is.
    Fbm,
    /// `ridged`: into sharp crests.
    Ridged,
    /// `billow`: into rounded lumps.
    Billow,
}

/// A field steering, which moves its noise field's value toward a target
/// wherever its map cue is painted.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldSteering {
    /// The map cue that steers the field, of any cue map.
    pub cue: Uuid,
    /// The value the field moves toward, from −1 to 1.
    pub target: Setting,
    /// How far the field moves toward the target, times the cue's weight,
    /// from 0 to 1.
    pub strength: Setting,
    /// Every field of the steering that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A painted map, which the author paints cell by cell over the terrain
/// rectangle. These are its settings: its cells are sections of their own.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintedMap {
    /// Its key, by which inputs name a value map, and the sections of its
    /// cells name their map.
    pub key: Uuid,
    pub name: String,
    /// Whether the map counts. A disabled one reads as unpainted everywhere.
    pub enabled: bool,
    /// A value map or a cue map, with the cue map's settings.
    pub kind: PaintedMapKind,
    /// Every field of the painted map that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The kind of a painted map.
#[derive(Clone, Debug, PartialEq)]
pub enum PaintedMapKind {
    /// `values`: a value map, holding a value in each cell.
    Values,
    /// `cues`: a cue map, holding one of its own map cues, or none, and a
    /// level in each cell.
    Cues(CueMap),
}

/// The settings of a cue map.
#[derive(Clone, Debug, PartialEq)]
pub struct CueMap {
    /// The map's own seed number, for the wobble of its borders.
    pub seed: u32,
    /// How far its cues' weights blur over their edges, above 0.
    pub edge_softness: f64,
    /// How far its borders wobble, 0 or more.
    pub wobble_strength: f64,
    /// The wavelength of the wobble, above 0.
    pub wobble_size: f64,
    /// The cue that everything beyond the rectangle counts as, for a cue's
    /// distance in: one of the map's own cues, or none.
    pub outside: Option<Uuid>,
    /// The map's own cues.
    pub cues: Vec<MapCue>,
}

/// A map cue: one of a cue map's own entries, such as Mountains or Lake.
#[derive(Clone, Debug, PartialEq)]
pub struct MapCue {
    /// Its key, by which field steerings, cue readings and its map's
    /// `outside` name the cue.
    pub key: Uuid,
    pub name: String,
    /// The colour an editor shows the cue in: red, green and blue, in sRGB.
    pub colour: [u8; 3],
    /// The number its map's cells name it by, from 1 to 255, one cue to a
    /// slot within its map.
    pub slot: u8,
    /// Every field of the cue that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// An entry of the stack, which builds the terrain surface: a noise layer
/// or an erosion step.
#[derive(Clone, Debug, PartialEq)]
pub struct StackEntry {
    /// Its key, which identifies the entry through renames and reorders.
    pub key: Uuid,
    pub name: String,
    /// Whether the entry counts. A disabled one is skipped.
    pub enabled: bool,
    /// What the entry is, with its own settings.
    pub kind: StackEntryKind,
    /// Every field of the entry that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// What an entry of the stack is.
#[derive(Clone, Debug, PartialEq)]
pub enum StackEntryKind {
    /// `noise_layer`.
    NoiseLayer(NoiseLayer),
    /// `erosion_step`, boxed since it holds far more than a noise layer.
    ErosionStep(Box<ErosionStep>),
}

/// A noise layer's settings, which combine its height with the surface
/// below it.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseLayer {
    /// The layer's height.
    pub height: Setting,
    /// How it combines with the surface below.
    pub blend: Blend,
    /// How far `max` and `min` round off where the two meet, 0 or more.
    pub smoothness: Setting,
    /// How much of the blend's result the layer keeps, from 0 to 1.
    pub opacity: Setting,
}

/// How a noise layer combines its height with the surface below.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Blend {
    /// `add`: adds its height.
    Add,
    /// `max`: raises the surface to it.
    Max,
    /// `min`: cuts the surface down to it.
    Min,
    /// `replace`: puts it in the surface's place.
    Replace,
}

/// An erosion step's settings: stream power over the whole world, then the
/// gully filter in every column.
#[derive(Clone, Debug, PartialEq)]
pub struct ErosionStep {
    /// The step's own seed number, for its gully filter's pivots.
    pub seed: u32,
    pub stream_power: StreamPower,
    pub gully_filter: GullyFilter,
}

/// Stream power's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamPower {
    /// Whether stream power runs.
    pub enabled: bool,
    /// The distance between its grid's nodes, above 0.
    pub node_spacing: f64,
    /// How readily the ground erodes, 0 or more.
    pub erodibility: Setting,
    /// How strongly the area draining through a node speeds its erosion.
    pub area_exponent: f64,
    /// Each step's length, above 0.
    pub time_step: f64,
    /// How many steps it runs, 1 or more.
    pub steps: u64,
    /// How strongly slopes spread each step.
    pub diffusivity: f64,
    /// How much ground rises over the run, in proportion to its height above
    /// the sea level.
    pub uplift: f64,
    /// Every field of `stream_power` that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The gully filter's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct GullyFilter {
    /// Whether the gully filter runs.
    pub enabled: bool,
    /// The spacing of the first octave's gullies, above 0.
    pub gully_size: f64,
    /// How many octaves of gullies it builds, 1 or more.
    pub octaves: u64,
    /// What each octave's spacing is divided by against the one before it,
    /// above 1.
    pub lacunarity: f64,
    /// Each octave's amplitude against the one before it.
    pub gain: f64,
    /// How deep gullies cut, above 0.
    pub strength: Setting,
    /// The gullies against the fade target. Below 1 keeps peaks pointed.
    pub weight: Setting,
    /// Above 1, finer gullies reach gentler ground.
    pub detail: Setting,
    /// The slope's weight in an octave's direction, against the bends of the
    /// gully walls before it.
    pub slope_weight: f64,
    /// The slopes, in height per voxel, over which gullies grow from none to
    /// full strength.
    pub slopes: Pair,
    /// How far the fade target reaches, from 0 to 1.
    pub fade_amount: f64,
    /// How sharply an octave's ridges and creases stop finer gullies.
    pub crest_sharpness: f64,
    /// The surface heights that map to fade targets −1 and 1.
    pub fade_heights: Pair,
    /// How far a pivot strays from its cell's centre, from 0 to 1.
    pub jitter: f64,
    /// How much the sign of the gully walls' bends softens, from 0 to 1.
    pub wall_softness: f64,
    /// Every field of `gully_filter` that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A soil layer: a material and a thickness beneath the terrain surface.
#[derive(Clone, Debug, PartialEq)]
pub struct SoilLayer {
    /// Its key, by which a soil layers condition names it.
    pub key: Uuid,
    pub name: String,
    /// Whether the soil layer counts. A disabled one is skipped, and the
    /// ones below it move up.
    pub enabled: bool,
    /// Its material.
    pub material: u32,
    /// How thick it is, 0 or more. It may be fractional.
    pub thickness: Setting,
    /// Every field of the soil layer that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A material rule, which picks the material of every solid voxel that
/// meets all its conditions, over what the soil layers and the base material
/// give.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialRule {
    /// Its key, which a chance condition hashes with each voxel's position.
    pub key: Uuid,
    pub name: String,
    /// Whether the rule counts. A disabled one is skipped.
    pub enabled: bool,
    /// The material it gives.
    pub material: u32,
    /// What a voxel must meet, all of it. An empty list matches every solid
    /// voxel.
    pub conditions: Vec<Condition>,
    /// Every field of the rule that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// A condition of a material rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Condition {
    /// What the condition is.
    pub kind: ConditionKind,
    /// Every field of the condition that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// What a condition of a material rule is.
#[derive(Clone, Debug, PartialEq)]
pub enum ConditionKind {
    /// `range`: a voxel whose input lies from `from` up to, but not
    /// including, `to`. Where the ends meet or cross, it's empty.
    Range {
        /// What the range is over.
        input: Input,
        /// The lowest value it matches, or `None` for no lower end.
        from: Option<Setting>,
        /// The value its matches lie below, or `None` for no upper end.
        to: Option<Setting>,
    },
    /// `soil_layers`: a voxel that lies in one of these soil layers, or
    /// below every soil layer when `base` is set.
    SoilLayers {
        /// The soil layers' keys.
        soil_layers: Vec<Uuid>,
        /// Whether it matches a voxel below every soil layer too.
        base: bool,
    },
    /// `nearest_water`: a voxel whose column's nearest water is of one of
    /// these kinds.
    NearestWater {
        /// The kinds of water it matches.
        water: Vec<WaterKind>,
    },
    /// `chance`: a share of voxels, picked by a hash of each voxel's
    /// position and the rule's key.
    Chance {
        /// The share it matches, from 0 to 1.
        chance: Setting,
    },
}

/// A kind of water, as a nearest water condition names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaterKind {
    /// `sea`.
    Sea,
    /// `lake`.
    Lake,
    /// `river`.
    River,
}

/// A cave carver: a 3D noise shaped as rooms, tunnels or fissures, which
/// carves air out of the solid below the terrain surface. Its noise settings
/// are plain numbers. Only its openness or width can vary.
#[derive(Clone, Debug, PartialEq)]
pub struct CaveCarver {
    /// Its key, which identifies the carver through renames and reorders.
    pub key: Uuid,
    pub name: String,
    /// Whether the carver counts. A disabled one carves nothing.
    pub enabled: bool,
    /// Its shape, with the settings only that shape has.
    pub shape: CaveShape,
    /// The carver's own seed number.
    pub seed: u32,
    /// The horizontal wavelength of the first octave, above 0.
    pub feature_size: f64,
    /// How much taller than wide the noise is, above 0. Below 1 is flatter.
    pub vertical_stretch: f64,
    /// How many octaves of noise it sums, 1 or more.
    pub octaves: u64,
    /// Each octave's amplitude against the one before it, 0 or more.
    pub roughness: f64,
    /// What each octave's wavelength is divided by against the one before
    /// it, above 1.
    pub lacunarity: f64,
    /// How far the warp moves the noise. 0 is no warp.
    pub warp_strength: f64,
    /// The wavelength of the warp's noise, above 0.
    pub warp_size: f64,
    /// How many octaves the warp's noise sums, 1 or more.
    pub warp_octaves: u64,
    /// Every field of the carver that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The shape of a cave carver, with the settings only that shape has.
#[derive(Clone, Debug, PartialEq)]
pub enum CaveShape {
    /// `rooms`: blobs and galleries.
    Rooms {
        /// How each octave's noise is shaped.
        style: Style,
        /// How much of the noise is air, from 0, nothing, to 1, all of it.
        openness: Setting,
    },
    /// `tunnels`: tunnels that wind where two noises' zero surfaces cross.
    Tunnels {
        /// Their typical width across, 0 or more. 0 carves nothing.
        width: Setting,
    },
    /// `fissures`: thin sheets along one noise's zero surface.
    Fissures {
        /// Their typical width across, 0 or more. 0 carves nothing.
        width: Setting,
    },
}

/// A water guide: a source, a path or a lake that steers the water.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterGuide {
    /// Its key, which identifies the guide through renames and reorders.
    pub key: Uuid,
    pub name: String,
    /// Whether the guide counts. A disabled one is skipped.
    pub enabled: bool,
    /// What the guide is, with its own settings.
    pub kind: WaterGuideKind,
    /// Every field of the guide that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// What a water guide is.
#[derive(Clone, Debug, PartialEq)]
pub enum WaterGuideKind {
    /// `source`: starts or grows a river where it stands.
    Source {
        /// Where it stands.
        position: Position,
        /// The columns it adds to the flow there, 0 or more.
        area: f64,
    },
    /// `path`: carves a valley along a line, whose floor never climbs.
    Path {
        /// The line, from its first point: at least 2 points.
        points: Vec<Position>,
        /// The valley's width, above 0.
        width: f64,
        /// How far its floor lies below the lowest ground reached so far
        /// along the line, above 0.
        depth: f64,
        /// The columns it adds to the flow at its first point, 0 or more.
        flow: f64,
    },
    /// `lake`: digs a bowl and holds water inside a shore.
    Lake {
        /// The shore: a closed outline through its points in order, back to
        /// the first, of at least 3 points, which doesn't cross itself.
        outline: Vec<Position>,
        /// How deep the bowl is dug below the water level, above 0.
        depth: f64,
        /// The water level, or `None` for the lowest ground along the
        /// outline.
        level: Option<f64>,
    },
}
