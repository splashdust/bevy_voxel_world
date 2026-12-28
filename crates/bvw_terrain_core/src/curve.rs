//! Settings and curves
//!
//! This module lets a [`Setting`] hold either a number or a [`Curve`] over an
//! [`Input`]. Curves use points or terraces. Each value inside a curve is
//! itself a setting, so a point on a height curve can follow a second noise
//! field.
//!
//! Each setting takes only some inputs, and a curve nested inside it takes
//! the same: the surface below only within a noise layer, for one. The one
//! checker refuses an input that a setting can't follow, as an unknown value
//! there.
//!
//! A setting gives its value, with its gradient, and a bound on its value,
//! over the values of its inputs, which its caller hands it: see
//! [`Setting::value`] and [`Setting::bound`]. So a curve knows nothing of
//! where its inputs come from.

mod evaluate;

use serde_json::{Map, Value};
use uuid::Uuid;

/// A setting that can vary across the world: a number, or a curve.
#[derive(Clone, Debug, PartialEq)]
pub enum Setting {
    /// The same number everywhere.
    Number(f64),
    /// A curve over an input.
    Curve(Box<Curve>),
}

impl From<f64> for Setting {
    fn from(number: f64) -> Self {
        Self::Number(number)
    }
}

impl From<Curve> for Setting {
    fn from(curve: Curve) -> Self {
        Self::Curve(Box::new(curve))
    }
}

/// A curve: a setting that follows an input.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    /// What the curve is over.
    pub input: Input,
    /// How the input becomes the curve's value.
    pub form: CurveForm,
    /// Every field of the curve's object that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The form of a curve, which says how its input becomes its value.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveForm {
    /// Control points, by rising input, passed through by Steffen's
    /// monotone interpolation, with the first and last points' values held
    /// beyond them.
    Points {
        /// The control points, by rising input.
        points: Vec<CurvePoint>,
        /// Whether the points describe one period, from the first point's
        /// input to the last's, that repeats along the input, rising by the
        /// last value less the first each period.
        repeat: bool,
    },
    /// The input turned into steps.
    Terraces(Terraces),
}

/// A control point of a points curve.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvePoint {
    /// Where the point stands on the curve's input.
    pub input: f64,
    /// The curve's value there, which can vary itself.
    pub value: Setting,
    /// Every field of the point's object that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// The settings of a terraces curve.
#[derive(Clone, Debug, PartialEq)]
pub struct Terraces {
    /// The height of each step, above 0.
    pub step_height: Setting,
    /// How sharp each step is, from 0, a straight ramp, to 1, flat treads.
    pub sharpness: Setting,
    /// Every field of the `terraces` object that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// What a curve is over.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// The noise field or value map of this key.
    Key(Uuid),
    /// An input the terrain works out itself, by its name.
    BuiltIn(BuiltInInput),
    /// A reading of a map cue.
    Cue(CueReading),
}

/// An input the terrain works out itself, named in the settings by its
/// name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BuiltInInput {
    /// `surface_below`: the surface the stack's entries beneath a noise
    /// layer left.
    SurfaceBelow,
    /// `height`: the height of a voxel's centre.
    Height,
    /// `depth`: how far a voxel's centre lies below its column's terrain
    /// surface.
    Depth,
    /// `slope`: the terrain surface's slope at the column's centre, in
    /// degrees.
    Slope,
    /// `surface_height`: the column's terrain surface.
    SurfaceHeight,
    /// `depth_below_cave`: how far a voxel lies below the nearest cave air
    /// above it.
    DepthBelowCave,
    /// `height_above_cave`: how far a voxel lies above the nearest cave air
    /// below it.
    HeightAboveCave,
    /// `water_depth`: the column's water level less its surface.
    WaterDepth,
    /// `distance_to_water`: how far the nearest wet column is.
    DistanceToWater,
    /// `height_above_water`: the column's surface less the nearest wet
    /// column's water level.
    HeightAboveWater,
    /// `flow`: how many columns drain through the column.
    Flow,
}

impl BuiltInInput {
    /// Every built-in input.
    pub const ALL: [Self; 11] = [
        Self::SurfaceBelow,
        Self::Height,
        Self::Depth,
        Self::Slope,
        Self::SurfaceHeight,
        Self::DepthBelowCave,
        Self::HeightAboveCave,
        Self::WaterDepth,
        Self::DistanceToWater,
        Self::HeightAboveWater,
        Self::Flow,
    ];

    /// Returns the input's name, as the settings name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::SurfaceBelow => "surface_below",
            Self::Height => "height",
            Self::Depth => "depth",
            Self::Slope => "slope",
            Self::SurfaceHeight => "surface_height",
            Self::DepthBelowCave => "depth_below_cave",
            Self::HeightAboveCave => "height_above_cave",
            Self::WaterDepth => "water_depth",
            Self::DistanceToWater => "distance_to_water",
            Self::HeightAboveWater => "height_above_water",
            Self::Flow => "flow",
        }
    }

    /// Returns the built-in input of the name `name`.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|input| input.name() == name)
    }
}

/// A reading of a map cue at a column.
#[derive(Clone, Debug, PartialEq)]
pub struct CueReading {
    /// The map cue's key.
    pub cue: Uuid,
    /// Which reading of it.
    pub reading: Reading,
    /// Every field of the input's object that a reader doesn't read.
    pub other_fields: Map<String, Value>,
}

/// One of the three readings every map cue gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reading {
    /// `weight`, from 0 to 1: how much of the cue is painted nearby.
    Weight,
    /// `distance_in`, from 0 to 1,024 voxels: how far inside the cue's
    /// painted area the column lies.
    DistanceIn,
    /// `level`, from 0 to 1: the level painted in the cue's own cells
    /// nearby.
    Level,
}

impl Reading {
    /// Every reading, in the order a cue map works them out.
    pub const ALL: [Self; 3] = [Self::Weight, Self::DistanceIn, Self::Level];

    /// Returns the reading's name, as the settings name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::DistanceIn => "distance_in",
            Self::Level => "level",
        }
    }
}
