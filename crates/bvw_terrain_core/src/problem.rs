//! Terrain settings problems
//!
//! This module describes the problems found while reading terrain settings or
//! checking them with
//! [`TerrainSettings::check`](crate::TerrainSettings::check). The checker
//! reports all problems together, so a missing field cannot hide an opacity
//! outside its range. A game refuses a file with malformed settings. An
//! editor reports the failed part.
//!
//! Each problem is a [`SettingsProblem`]: where it is, as a [`path`] into the
//! part and the [`SettingsItem`] it's in, and what's wrong, as a
//! [`SettingsFault`]. Its `Display` is a sentence for an editor's user that
//! names the item and the setting, such as "noise layer "Hills": opacity 1.4
//! is outside 0..1". It starts in lowercase, as `bvw_world_file`'s reasons
//! word what they hold, so that a refusal or an editor can put it after
//! words of its own. Settings are named in words, as an editor's panel names
//! them. A problem inside a curve says which point it's under, from 1, and a
//! problem inside a curve at a point of another curve names both points,
//! outermost first, as in "height 300 at point 3's point 1".
//!
//! Problems come in the order of the part as the JSON part encoder writes
//! it, with every object's keys sorted: by their paths, a missing field where
//! it would be. A problem that involves several places, such as a cycle
//! between noise fields, is at the first of them.
//!
//! The painted map sections of a file have problems of their own, as
//! [`PaintedMapSectionProblem`]s.
//!
//! [`path`]: SettingsProblem::path

use std::fmt;

use bvw_world_file::field::{FoundValue, JsonError};
use serde_json::Number;
use uuid::Uuid;

use crate::curve::BuiltInInput;

/// A step of the path from the top level of a terrain's settings to a value
/// within them: a key of an object, or an index of an array, from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PathStep {
    /// The field of this key.
    Field(&'static str),
    /// The item at this index, from 0.
    Index(usize),
}

/// An item of the settings that a problem is in or names: one with a key,
/// such as a noise layer, or the terrain's own settings or its water
/// settings.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SettingsItem {
    /// What the item is.
    pub kind: ItemKind,
    /// Its name, or `None` when it has none a reader can read.
    pub name: Option<String>,
    /// Where it is, from the top level of the settings.
    pub path: Vec<PathStep>,
}

impl SettingsItem {
    /// The terrain's own settings, at the top level.
    pub(crate) fn terrain() -> Self {
        Self {
            kind: ItemKind::Terrain,
            name: None,
            path: Vec::new(),
        }
    }
}

impl fmt::Display for SettingsItem {
    /// Says "noise layer "Hills"", or "noise layer number 3" when it has no
    /// name, or "the terrain".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            ItemKind::Terrain => return f.write_str("the terrain"),
            ItemKind::Water => return f.write_str("the water"),
            kind => kind.words(),
        };
        match self.name.as_deref() {
            Some(name) if !name.is_empty() => write!(f, "{kind} {name:?}"),
            _ => match self.path.last() {
                Some(PathStep::Index(place)) => write!(f, "{kind} number {}", place + 1),
                _ => f.write_str(kind),
            },
        }
    }
}

/// What an item of the settings is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ItemKind {
    /// The terrain's own settings, at the top level.
    Terrain,
    /// The water settings.
    Water,
    NoiseField,
    CueMap,
    ValueMap,
    /// A painted map of a kind a reader doesn't know.
    PaintedMap,
    MapCue,
    NoiseLayer,
    ErosionStep,
    /// An entry of the stack of a kind a reader doesn't know.
    StackEntry,
    SoilLayer,
    MaterialRule,
    CaveCarver,
    SourceGuide,
    PathGuide,
    LakeGuide,
    /// A water guide of a kind a reader doesn't know.
    WaterGuide,
}

impl ItemKind {
    /// Returns the kind in words, as a sentence names it.
    fn words(self) -> &'static str {
        match self {
            Self::Terrain => "terrain",
            Self::Water => "water",
            Self::NoiseField => "noise field",
            Self::CueMap => "cue map",
            Self::ValueMap => "value map",
            Self::PaintedMap => "painted map",
            Self::MapCue => "map cue",
            Self::NoiseLayer => "noise layer",
            Self::ErosionStep => "erosion step",
            Self::StackEntry => "stack entry",
            Self::SoilLayer => "soil layer",
            Self::MaterialRule => "material rule",
            Self::CaveCarver => "cave carver",
            Self::SourceGuide => "source guide",
            Self::PathGuide => "path guide",
            Self::LakeGuide => "lake guide",
            Self::WaterGuide => "water guide",
        }
    }

    /// Returns whether a reader knows what an item of this kind is, so a
    /// reference to it can be judged.
    pub(crate) fn is_known(self) -> bool {
        !matches!(self, Self::PaintedMap | Self::StackEntry | Self::WaterGuide)
    }
}

/// A problem in a terrain's settings: where it is, and what's wrong.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsProblem {
    /// The item the problem is in: the nearest item with a key that holds
    /// it, or the terrain or its water settings.
    pub item: SettingsItem,
    /// Where the problem is, from the top level of the settings. A missing
    /// field's path ends with its key.
    pub path: Vec<PathStep>,
    /// What's wrong.
    pub fault: SettingsFault,
}

/// What's wrong with a setting, or with the settings as a whole.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SettingsFault {
    /// The part isn't JSON.
    NotJson(JsonError),
    /// A field that the page requires is missing.
    Missing,
    /// The field holds something other than the page allows there.
    WrongType {
        found: FoundValue,
        expected: Expected,
    },
    /// An enumerated value a reader doesn't know, where it has to choose
    /// what to do, such as a style or a blend.
    UnknownValue {
        found: String,
        /// The values a reader knows there.
        known: &'static [&'static str],
    },
    /// A curve holds neither `points` nor `terraces`, or holds both, so a
    /// reader can't tell its form.
    CurveForm {
        /// Whether it holds both.
        both: bool,
    },
    /// An input that is neither a key nor a built-in input's name.
    UnknownInput(String),
    /// A built-in input that the setting can't follow, such as the surface
    /// below outside a noise layer. A reader takes it as an unknown value
    /// there.
    InputNotTaken(BuiltInInput),
    /// A number that isn't finite, in settings built in code.
    NotFinite(f64),
    /// A number out of its range.
    OutOfRange { value: Number, range: ValueRange },
    /// A pair whose `from` isn't below its `to`.
    NotBelow { from: f64, to: f64 },
    /// The terrain rectangle's `from` isn't below its `to` on this axis.
    EmptyRectangle {
        axis: &'static str,
        from: i64,
        to: i64,
    },
    /// The water's `min_width` is above its `max_width`.
    MinWidthAboveMax { min: f64, max: f64 },
    /// A curve with no points.
    NoPoints,
    /// A repeating curve with one point.
    OnePointRepeats,
    /// A curve's point whose input isn't above the one before it.
    NotRising {
        /// The point, from 0.
        point: usize,
        input: f64,
        previous: f64,
    },
    /// A repeating curve of two points whose period, the last point's input
    /// less the first's, isn't above 0. With more points, some point's input
    /// doesn't rise, which [`NotRising`](Self::NotRising) says.
    RepeatPeriod { period: f64 },
    /// A repeating curve, on a setting with a range, whose last value is
    /// its first plus `rise`. Each repeat rises by it, which carries the
    /// curve out of any range.
    RepeatRises { rise: f64, range: ValueRange },
    /// A repeating curve, on a setting with a range, whose first or last
    /// value is a curve and whose last value isn't the same setting as its
    /// first, so a repeat can rise out of the range.
    RepeatEndsApart { range: ValueRange },
    /// A terraces curve, on a setting with a range, whose steps climb
    /// without end and so out of the range.
    TerracesInRange { range: ValueRange },
    /// A path guide's points or a lake guide's outline with too few points.
    TooFewPoints { count: usize, least: usize },
    /// A lake guide's outline that crosses itself by repeating a point:
    /// these two points, from 0, are the same.
    OutlineRepeatsPoint { first: usize, second: usize },
    /// A lake guide's outline that crosses itself where these two edges
    /// meet, each named by the point it starts from, from 0.
    OutlineCrosses { first: usize, second: usize },
    /// A reference to a key that no item of the settings has.
    UnknownKey { key: Uuid, expected: Reference },
    /// A reference to a key whose item isn't what the reference names.
    WrongKind {
        key: Uuid,
        names: SettingsItem,
        expected: Reference,
    },
    /// A cue map's `outside` naming a cue that isn't its own, or `None`
    /// when it names no item.
    OutsideNotOwn {
        key: Uuid,
        names: Option<SettingsItem>,
    },
    /// A field steering's target or strength that follows the noise field
    /// it steers.
    SteersItself,
    /// A noise field that follows itself, through its settings or its field
    /// steerings, by way of these other noise fields, in the order of the
    /// list.
    Cycle { through: Vec<SettingsItem> },
    /// A slope-smoothed noise field from which `depth` slope-smoothed
    /// fields follow one another, deeper than `deepest`, the deepest chain
    /// whose derivatives a reader carries exactly, as the one checker
    /// counts them.
    SlopeSmoothedChain { depth: u32, deepest: u32 },
    /// A key that an earlier item has too.
    DuplicateKey { key: Uuid, first: SettingsItem },
    /// A map cue whose slot an earlier cue of its map has too.
    SlotTaken { slot: u8, first: SettingsItem },
    /// A material ID that the world file's material table doesn't hold,
    /// retired or never there.
    UnknownMaterial { id: u32, retired: bool },
}

/// What a field should hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Expected {
    /// A JSON number.
    Number,
    /// A JSON number or `null`.
    NumberOrNull,
    /// A JSON number written without a fraction or an exponent, below 2^53
    /// in magnitude.
    Integer,
    /// A seed number: an integer from 0 to 4294967295.
    SeedNumber,
    /// A material ID: an integer from 0 to 4294967295.
    MaterialId,
    /// `true` or `false`.
    Boolean,
    /// A JSON string.
    String,
    /// A JSON object.
    Object,
    /// A JSON array.
    Array,
    /// An array of three integers.
    ThreeIntegers,
    /// A key: a UUID written hyphenated and lowercase.
    Key,
    /// A key, or `null`.
    KeyOrNull,
    /// The terrain seed: 16 lowercase hex digits.
    TerrainSeed,
    /// A setting: a number, or a curve object.
    Setting,
    /// A setting, or `null`.
    SettingOrNull,
    /// An input: a string, or a cue reading object.
    Input,
}

impl fmt::Display for Expected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Number => "a number",
            Self::NumberOrNull => "a number or null",
            Self::Integer => "an integer below 2^53 in magnitude",
            Self::SeedNumber => "a seed number, an integer from 0 to 4294967295",
            Self::MaterialId => "a material ID, an integer from 0 to 4294967295",
            Self::Boolean => "true or false",
            Self::String => "a string",
            Self::Object => "a JSON object",
            Self::Array => "an array",
            Self::ThreeIntegers => "an array of three integers",
            Self::Key => "a key, a UUID written hyphenated and in lowercase",
            Self::KeyOrNull => "a key or null",
            Self::TerrainSeed => "16 lowercase hex digits",
            Self::Setting => "a number or a curve",
            Self::SettingOrNull => "a number, a curve or null",
            Self::Input => "an input: a key, an input's name or a cue reading",
        })
    }
}

/// The range a number must lie in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueRange {
    /// This or more.
    AtLeast(i32),
    /// Above this.
    Above(i32),
    /// From the first to the second, both included.
    Within(i32, i32),
}

impl ValueRange {
    /// Returns whether `value` lies in the range.
    pub(crate) fn holds(self, value: f64) -> bool {
        match self {
            Self::AtLeast(least) => value >= f64::from(least),
            Self::Above(bound) => value > f64::from(bound),
            Self::Within(least, most) => {
                value >= f64::from(least) && value <= f64::from(most)
            }
        }
    }
}

impl ValueRange {
    /// Says how a curve that climbs without end leaves the range, or `can`
    /// leave it, as "leaves 0..1" or "can fall below 0".
    fn left(self, can: bool) -> String {
        let (leave, fall) = match can {
            true => ("can leave", "can fall"),
            false => ("leaves", "falls"),
        };
        match self {
            Self::AtLeast(least) => format!("{fall} below {least}"),
            Self::Above(bound) => format!("{fall} to {bound} or below"),
            Self::Within(least, most) => format!("{leave} {least}..{most}"),
        }
    }
}

impl fmt::Display for ValueRange {
    /// Says what a value out of the range is, as "is below 0".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtLeast(least) => write!(f, "is below {least}"),
            Self::Above(bound) => write!(f, "isn't above {bound}"),
            Self::Within(least, most) => write!(f, "is outside {least}..{most}"),
        }
    }
}

/// What a key in the settings names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reference {
    /// An input's key: a noise field or a value map.
    FieldOrValueMap,
    /// A field steering's or a cue reading's `cue`: a map cue.
    MapCue,
    /// A soil layers condition's key: a soil layer.
    SoilLayer,
}

impl Reference {
    /// Says what the reference names, with no article.
    fn words(self) -> &'static str {
        match self {
            Self::FieldOrValueMap => "noise field or value map",
            Self::MapCue => "map cue",
            Self::SoilLayer => "soil layer",
        }
    }

    /// Says what the reference names, with an article.
    fn with_article(self) -> &'static str {
        match self {
            Self::FieldOrValueMap => "a noise field or a value map",
            Self::MapCue => "a map cue",
            Self::SoilLayer => "a soil layer",
        }
    }
}

impl fmt::Display for SettingsProblem {
    /// Says what's wrong as a sentence naming the item and the setting, such
    /// as "noise layer "Hills": opacity 1.4 is outside 0..1".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let SettingsFault::NotJson(error) = &self.fault {
            return write!(f, "the `bvw:terrain` part {error}");
        }
        let steps = self.path.get(self.item.path.len()..).unwrap_or_default();
        let place = Place::of(steps, self.item.kind == ItemKind::Terrain);
        let at = match place.phrase(None) {
            at if at.is_empty() => "the part".to_owned(),
            at => at,
        };
        let item = &self.item;
        let sentence = match &self.fault {
            SettingsFault::NotJson(_) => unreachable!(),
            SettingsFault::Missing => format!("{item}: {at} is missing"),
            SettingsFault::WrongType { found, expected } => {
                format!("{item}: {at} is `{found}`, which isn't {expected}")
            }
            SettingsFault::UnknownValue { found, known } => {
                format!("{item}: {at} {found:?} isn't {}", alternatives(known))
            }
            SettingsFault::CurveForm { both: true } => {
                format!("{item}: {at} holds both points and terraces")
            }
            SettingsFault::CurveForm { both: false } => {
                format!("{item}: {at} holds neither points nor terraces")
            }
            SettingsFault::UnknownInput(found) => format!(
                "{item}: {at} {found:?} is neither a key, written hyphenated and in \
                 lowercase, nor the name of an input"
            ),
            SettingsFault::InputNotTaken(input) => {
                format!("{item}: {at} can't be {}", input.name().replace('_', " "))
            }
            SettingsFault::NotFinite(value) => {
                format!(
                    "{item}: {} isn't finite",
                    place.phrase(Some(&number(*value)))
                )
            }
            SettingsFault::OutOfRange { value, range } => {
                format!("{item}: {} {range}", place.phrase(Some(&value.to_string())))
            }
            SettingsFault::NotBelow { from, to } => format!(
                "{item}: {} from {} isn't below its to {}",
                possessive(&at),
                number(*from),
                number(*to)
            ),
            SettingsFault::EmptyRectangle { axis, from, to } => format!(
                "{item}: {} from {from} isn't below its to {to} on {axis}",
                possessive(&at)
            ),
            SettingsFault::MinWidthAboveMax { min, max } => format!(
                "{item}: {} is above max width {}",
                place.phrase(Some(&number(*min))),
                number(*max)
            ),
            SettingsFault::NoPoints => format!("{item}: {at} has no points"),
            SettingsFault::OnePointRepeats => format!(
                "{item}: {at} repeats with one point, where a repeating curve needs at \
                 least 2"
            ),
            SettingsFault::NotRising {
                point,
                input,
                previous,
            } => format!(
                "{item}: {at}: point {}'s input {} isn't above point {}'s {}",
                point + 1,
                number(*input),
                point,
                number(*previous)
            ),
            SettingsFault::RepeatPeriod { period } => format!(
                "{item}: {at} repeats over a period of {}, which isn't above 0",
                number(*period)
            ),
            SettingsFault::RepeatRises { rise, range } => format!(
                "{item}: {} curve {} {} each repeat, so it {}",
                possessive(&at),
                if *rise > 0.0 { "rises" } else { "falls" },
                number(rise.abs()),
                range.left(false)
            ),
            SettingsFault::RepeatEndsApart { range } => format!(
                "{item}: {} curve doesn't end each repeat at the value it starts with, so it \
                 {}",
                possessive(&at),
                range.left(true)
            ),
            SettingsFault::TerracesInRange { range } => format!(
                "{item}: {} curve is terraces, whose steps climb without end, so it {}",
                possessive(&at),
                range.left(false)
            ),
            SettingsFault::TooFewPoints { count, least } => {
                let points = if *count == 1 { "point" } else { "points" };
                format!("{item}: {at} has {count} {points}, fewer than {least}")
            }
            SettingsFault::OutlineRepeatsPoint { first, second } => format!(
                "{item}: {at} crosses itself, since its points {} and {} are the same",
                first + 1,
                second + 1
            ),
            SettingsFault::OutlineCrosses { first, second } => format!(
                "{item}: {at} crosses itself, where its edges from point {} and from point \
                 {} meet",
                first + 1,
                second + 1
            ),
            SettingsFault::UnknownKey { key, expected } => {
                format!("{item}: {at} names no {}: {key}", expected.words())
            }
            SettingsFault::WrongKind {
                names, expected, ..
            } => format!(
                "{item}: {at} names {names}, which isn't {}",
                expected.with_article()
            ),
            SettingsFault::OutsideNotOwn {
                names: Some(names), ..
            } => format!("{item}: {at} names {names}, which isn't one of its own cues"),
            SettingsFault::OutsideNotOwn { key, names: None } => {
                format!("{item}: {at} names no cue of its own: {key}")
            }
            SettingsFault::SteersItself => {
                format!("{item}: {at} follows the noise field it steers")
            }
            SettingsFault::Cycle { through } if through.is_empty() => {
                format!("{item}: it follows itself")
            }
            SettingsFault::Cycle { through } => {
                let names: Vec<String> = through
                    .iter()
                    .map(|field| match field.name.as_deref() {
                        Some(name) if !name.is_empty() => format!("{name:?}"),
                        _ => field.to_string(),
                    })
                    .collect();
                let fields = if through.len() == 1 {
                    "noise field"
                } else {
                    "noise fields"
                };
                format!(
                    "{item}: it follows itself through {fields} {}",
                    alternatives_and(&names)
                )
            }
            SettingsFault::SlopeSmoothedChain { depth, deepest } => format!(
                "{item}: {depth} slope-smoothed fields follow one another, but a reader \
                 carries {deepest}"
            ),
            SettingsFault::DuplicateKey { key, first } => {
                format!("{item}: {at} {key} is also the key of {first}")
            }
            SettingsFault::SlotTaken { slot, first } => {
                format!("{item}: {at} {slot} is also the slot of {first}")
            }
            SettingsFault::UnknownMaterial { id, retired: true } => {
                format!("{item}: {} is retired", place.phrase(Some(&id.to_string())))
            }
            SettingsFault::UnknownMaterial { id, retired: false } => format!(
                "{item}: {} isn't in the material table",
                place.phrase(Some(&id.to_string()))
            ),
        };
        f.write_str(&sentence)
    }
}

/// Where a problem is within its item, in words: the settings and fields on
/// the way to it, and the points of the curves it's under.
struct Place {
    /// The settings and fields on the way, outermost first, as "gully
    /// filter" and "strength".
    words: Vec<String>,
    /// The points of the curves the problem is under, from 1, outermost
    /// first.
    points: Vec<usize>,
}

impl Place {
    /// Returns the place of the steps from an item to a problem. A field
    /// `seed` of the terrain itself is its terrain seed.
    fn of(steps: &[PathStep], in_terrain: bool) -> Self {
        let mut place = Self {
            words: Vec::new(),
            points: Vec::new(),
        };
        let mut i = 0;
        while i < steps.len() {
            match (steps[i], steps.get(i + 1), steps.get(i + 2)) {
                // A curve's point's value: the curve's value there.
                (
                    PathStep::Field("points"),
                    Some(PathStep::Index(point)),
                    Some(PathStep::Field("value")),
                ) => {
                    place.points.push(point + 1);
                    i += 3;
                }
                (PathStep::Field("colour"), Some(PathStep::Index(channel)), _) => {
                    let channel = ["red", "green", "blue"].get(*channel).copied();
                    place.words.push("colour".into());
                    place.words.push(channel.unwrap_or("channel").into());
                    i += 2;
                }
                (PathStep::Field("water"), Some(PathStep::Index(kind)), _) => {
                    place.words.push(format!("water kind {}", kind + 1));
                    i += 2;
                }
                (PathStep::Field(list), Some(PathStep::Index(index)), _) => {
                    place.words.push(format!("{} {}", one_of(list), index + 1));
                    i += 2;
                }
                // A terraces curve's settings are the curve's own.
                (PathStep::Field("terraces"), _, _) => i += 1,
                (PathStep::Field("seed"), _, _) if in_terrain && i == 0 => {
                    place.words.push("terrain seed".into());
                    i += 1;
                }
                (PathStep::Field(field), _, _) => {
                    place.words.push(field.replace('_', " "));
                    i += 1;
                }
                (PathStep::Index(index), _, _) => {
                    place.words.push(format!("number {}", index + 1));
                    i += 1;
                }
            }
        }
        place
    }

    /// Returns the place as a phrase, with `value` after the setting's name
    /// and before the points it's under, as "opacity 1.4 at point 2".
    fn phrase(&self, value: Option<&str>) -> String {
        let mut phrase = String::new();
        for (i, word) in self.words.iter().enumerate() {
            if i > 0 {
                phrase = possessive(&phrase);
                phrase.push(' ');
            }
            phrase.push_str(word);
        }
        if let Some(value) = value {
            if !phrase.is_empty() {
                phrase.push(' ');
            }
            phrase.push_str(value);
        }
        for (i, point) in self.points.iter().enumerate() {
            match i {
                0 => phrase.push_str(&format!(" at point {point}")),
                _ => phrase.push_str(&format!("'s point {point}")),
            }
        }
        phrase
    }
}

/// Returns the name of one item of the list of the key `list`, as "point"
/// for `points`.
fn one_of(list: &str) -> String {
    match list {
        "points" | "outline" => "point".into(),
        "stack" => "stack entry".into(),
        list => list.strip_suffix('s').unwrap_or(list).replace('_', " "),
    }
}

/// Returns `words` as a possessive, as "slopes'", "gully filter's" or
/// "thickness's". Every name of a setting that ends in a single s is a plural.
fn possessive(words: &str) -> String {
    match words.ends_with('s') && !words.ends_with("ss") {
        true => format!("{words}'"),
        false => format!("{words}'s"),
    }
}

/// Returns `number` as the settings write it, such as "1.4", "1.0" or
/// "1e-300", or as "NaN", "inf" or "-inf" when it isn't finite.
pub(crate) fn number(number: f64) -> String {
    match Number::from_f64(number) {
        Some(number) => number.to_string(),
        None if number.is_nan() => "NaN".into(),
        None if number > 0.0 => "inf".into(),
        None => "-inf".into(),
    }
}

/// Returns `values` as "a, b or c".
fn alternatives(values: &[&str]) -> String {
    let values: Vec<String> = values.iter().map(|value| value.to_string()).collect();
    join(&values, " or ")
}

/// Returns `values` as "a, b and c".
fn alternatives_and(values: &[String]) -> String {
    join(values, " and ")
}

fn join(values: &[String], last: &str) -> String {
    match values {
        [] => String::new(),
        [only] => only.clone(),
        [init @ .., tail] => format!("{}{last}{tail}", init.join(", ")),
    }
}

/// A painted map section of a world file, as the checker takes it: the
/// section's ID, the key its `painted_map` attribute names, and its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PaintedMapSection {
    /// The section's ID in its manifest.
    pub id: u64,
    /// The key of the painted map whose cells the section holds.
    pub painted_map: Uuid,
    /// The section's kind.
    pub kind: PaintedMapSectionKind,
}

/// The kind of a painted map section, which says what kind of painted map's
/// cells it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PaintedMapSectionKind {
    /// `bvw:terrain-cue-map`: a cue map's cells.
    CueMap,
    /// `bvw:terrain-value-map`: a value map's cells.
    ValueMap,
}

impl PaintedMapSectionKind {
    /// Returns the kind as a manifest names it.
    pub fn kind(self) -> &'static str {
        match self {
            Self::CueMap => "bvw:terrain-cue-map",
            Self::ValueMap => "bvw:terrain-value-map",
        }
    }

    /// Returns the painted map section kind a manifest names `kind`, if it
    /// is one.
    pub fn of_kind(kind: &str) -> Option<Self> {
        [Self::CueMap, Self::ValueMap]
            .into_iter()
            .find(|section| section.kind() == kind)
    }

    fn words(self) -> &'static str {
        match self {
            Self::CueMap => "a cue map's",
            Self::ValueMap => "a value map's",
        }
    }
}

/// A problem with the painted map sections of a world file. In a game it
/// refuses the file, and in an editor it fails the terrain, as malformed
/// settings do. Its `Display` starts in lowercase, as a settings problem's
/// does.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PaintedMapSectionProblem {
    /// The section names a painted map that the settings don't have.
    NoPaintedMap { section: u64, painted_map: Uuid },
    /// The section's kind isn't its painted map's.
    OtherKind {
        section: u64,
        kind: PaintedMapSectionKind,
        /// The painted map it names.
        map: SettingsItem,
    },
    /// Several sections name the same painted map. Each is in `sections`, in
    /// the manifest's order.
    SeveralSections {
        sections: Vec<u64>,
        painted_map: Uuid,
    },
    /// The file holds a painted map section, and no `bvw:terrain` section.
    NoTerrain { section: u64 },
}

impl fmt::Display for PaintedMapSectionProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPaintedMap {
                section,
                painted_map,
            } => write!(
                f,
                "section {section} holds the cells of painted map {painted_map}, which the \
                 terrain's settings don't have"
            ),
            Self::OtherKind { section, kind, map } => write!(
                f,
                "section {section} holds {} cells, but {map} isn't one",
                kind.words()
            ),
            Self::SeveralSections {
                sections,
                painted_map,
            } => {
                let sections: Vec<String> =
                    sections.iter().map(|section| section.to_string()).collect();
                write!(
                    f,
                    "sections {} hold the cells of the same painted map, {painted_map}",
                    alternatives_and(&sections)
                )
            }
            Self::NoTerrain { section } => write!(
                f,
                "section {section} holds a painted map's cells, but the file has no \
                 `bvw:terrain` section"
            ),
        }
    }
}
