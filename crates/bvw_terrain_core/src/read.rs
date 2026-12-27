//! Reading terrain settings
//!
//! This module reads JSON records into typed settings and checks each value
//! in the same pass. It reports missing or mistyped fields, unknown values
//! and numbers outside their ranges. It also checks curve points, allowed
//! inputs and lake outlines. Reading continues after each problem so the
//! caller can see the full list.
//!
//! The walk also gathers what the checks across the settings need, as
//! [`Facts`]: every key and the item that has it, every reference to a key,
//! which noise fields each noise field follows, and every material ID. The
//! [`check`](crate::check) module makes those checks once the walk is done.
//!
//! Settings built in code are checked by writing them to JSON and reading
//! that, so one walk checks every settings. JSON can't hold a number that
//! isn't finite, so such settings are written with each one as a string, and
//! read with [`Reader::from_code`] set, where a string in a number's place is
//! a number that isn't finite.

use std::rc::Rc;

use serde_json::{Map, Number, Value};
use uuid::Uuid;

use crate::curve::{
    BuiltInInput, CueReading, Curve, CurveForm, CurvePoint, Input, Reading, Setting,
    Terraces,
};
use crate::exact::{OutlineCrossing, outline_crossing};
use crate::problem::{
    Expected, ItemKind, PathStep, Reference, SettingsFault, SettingsItem,
    SettingsProblem, ValueRange,
};
use crate::settings::{
    AlgorithmVersion, Blend, CaveCarver, CaveShape, ColumnPosition, Condition,
    ConditionKind, CueMap, ErosionStep, FieldSteering, Fill, GullyFilter, MapCue,
    MaterialRule, NoiseField, NoiseLayer, PaintedMap, PaintedMapKind, Pair, Position,
    Rectangle, SoilLayer, StackEntry, StackEntryKind, StreamPower, Style, TerrainSeed,
    TerrainSettings, Water, WaterGuide, WaterGuideKind, WaterKind,
};

/// The largest integer the format writes, exclusive: 2^53.
const INTEGER_LIMIT: i64 = 1 << 53;

/// The walk over the JSON of a terrain's settings, with what it has found.
pub(crate) struct Reader {
    /// The problems found so far, in the order they were found.
    pub(crate) problems: Vec<SettingsProblem>,
    /// Whether the JSON was written from settings built in code, so that a
    /// string in a number's place is a number that isn't finite.
    from_code: bool,
    /// What the checks across the settings need.
    pub(crate) facts: Facts,
}

/// What the checks across the settings need, gathered by the walk.
#[derive(Default)]
pub(crate) struct Facts {
    /// Every item with a key that reads, in the order of the part.
    pub(crate) keyed: Vec<Keyed>,
    /// Whether some item's key doesn't read, so a reference to a key no item
    /// has might name it.
    pub(crate) key_unread: bool,
    /// Every reference to a key, in the order of the part.
    pub(crate) references: Vec<KeyReference>,
    /// Every cue map's `outside` that names none of the map's own cues.
    pub(crate) outsides: Vec<(At, Uuid)>,
    /// Every noise field, by its place in `noise_fields`.
    pub(crate) fields: Vec<FieldFacts>,
    /// Every material ID, where it is.
    pub(crate) materials: Vec<(At, u32)>,
}

/// An item with a key.
pub(crate) struct Keyed {
    pub(crate) key: Uuid,
    pub(crate) item: Rc<SettingsItem>,
    /// Where its key is.
    pub(crate) at: At,
}

/// A noise field, as the checks for cycles and for chains of slope-smoothed
/// fields need it.
pub(crate) struct FieldFacts {
    /// Its key, if it reads.
    pub(crate) key: Option<Uuid>,
    pub(crate) item: Rc<SettingsItem>,
    /// Whether its slope smoothing reads as anything but the number 0.
    pub(crate) slope_smoothed: bool,
}

/// A reference to a key.
pub(crate) struct KeyReference {
    /// Where the key is.
    pub(crate) at: At,
    pub(crate) key: Uuid,
    /// What it should name.
    pub(crate) expected: Reference,
    /// Which noise field follows what the key names, if any.
    pub(crate) follower: Follower,
}

/// Which noise field follows an input, if any.
#[derive(Clone)]
pub(crate) enum Follower {
    /// No noise field.
    Nothing,
    /// The noise field at this place in `noise_fields`, through its own
    /// settings. `in_sum` is whether the setting shapes the plain sum of its
    /// octaves, whose gradient its slope smoothing takes: its roughness or
    /// its warp strength.
    Field { field: usize, in_sum: bool },
    /// The noise field at this place in `noise_fields`, through the setting
    /// at `setting` of one of its field steerings.
    Steering { field: usize, setting: At },
}

/// A place in the settings: its path, and the item it's in.
#[derive(Clone)]
pub(crate) struct At {
    pub(crate) path: Vec<PathStep>,
    pub(crate) item: Rc<SettingsItem>,
}

impl At {
    /// The top level of the settings.
    fn top() -> Self {
        Self {
            path: Vec::new(),
            item: Rc::new(SettingsItem::terrain()),
        }
    }

    /// The field `key` of the object here.
    pub(crate) fn field(&self, key: &'static str) -> Self {
        self.then(PathStep::Field(key))
    }

    /// The item at `index` of the array here.
    fn index(&self, index: usize) -> Self {
        self.then(PathStep::Index(index))
    }

    fn then(&self, step: PathStep) -> Self {
        let mut path = self.path.clone();
        path.push(step);
        Self {
            path,
            item: self.item.clone(),
        }
    }

    /// The item of kind `kind` here, named by the `name` of `object`.
    fn item(&self, kind: ItemKind, object: &Map<String, Value>) -> Self {
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_owned);
        Self {
            path: self.path.clone(),
            item: Rc::new(SettingsItem {
                kind,
                name,
                path: self.path.clone(),
            }),
        }
    }

    /// Returns the place of the item here in its array, from 0.
    fn place(&self) -> usize {
        match self.path.last() {
            Some(PathStep::Index(place)) => *place,
            _ => 0,
        }
    }

    /// Returns the problem `fault` here.
    pub(crate) fn problem(&self, fault: SettingsFault) -> SettingsProblem {
        SettingsProblem {
            item: (*self.item).clone(),
            path: self.path.clone(),
            fault,
        }
    }
}

impl Reader {
    /// A walk over a part, or over settings built in code when `from_code`
    /// is set.
    pub(crate) fn new(from_code: bool) -> Self {
        Self {
            problems: Vec::new(),
            from_code,
            facts: Facts::default(),
        }
    }

    pub(crate) fn fault(&mut self, at: &At, fault: SettingsFault) {
        self.problems.push(at.problem(fault));
    }

    /// Records that `value` at `at` isn't what `expected` says.
    fn wrong(&mut self, at: &At, value: &Value, expected: Expected) {
        let found = bvw_world_file::field::FoundValue::new(value);
        self.fault(at, SettingsFault::WrongType { found, expected });
    }

    /// Records a reference to `key` at `at`.
    fn refer(&mut self, at: &At, key: Uuid, expected: Reference, follower: Follower) {
        self.facts.references.push(KeyReference {
            at: at.clone(),
            key,
            expected,
            follower,
        });
    }

    /// Reads the number `value`, which a number's place holds. A range is
    /// checked separately, since the value is still read when it's out of
    /// range.
    fn number(&mut self, at: &At, value: &Value, expected: Expected) -> Option<f64> {
        match value {
            Value::Number(number) => number.as_f64(),
            Value::String(text) if self.from_code => {
                let value = match text.as_str() {
                    "inf" => f64::INFINITY,
                    "-inf" => f64::NEG_INFINITY,
                    _ => f64::NAN,
                };
                self.fault(at, SettingsFault::NotFinite(value));
                None
            }
            other => {
                self.wrong(at, other, expected);
                None
            }
        }
    }

    /// Checks that `value`, read from `number`, lies in `range`.
    fn in_range(
        &mut self,
        at: &At,
        number: &Number,
        value: f64,
        range: Option<ValueRange>,
    ) {
        if let Some(range) = range
            && !range.holds(value)
        {
            let value = number.clone();
            self.fault(at, SettingsFault::OutOfRange { value, range });
        }
    }
}

/// A JSON object of the settings, and where it is.
struct Record<'v> {
    at: At,
    object: &'v Map<String, Value>,
}

impl<'v> Record<'v> {
    /// The record of `value` at `at`, which should be an object.
    fn of(r: &mut Reader, at: At, value: &'v Value) -> Option<Self> {
        match value {
            Value::Object(object) => Some(Self { at, object }),
            other => {
                r.wrong(&at, other, Expected::Object);
                None
            }
        }
    }

    /// The record of `value` at `at`, which should be an object: the item of
    /// kind `kind` there, whose `name` it reads.
    fn item(r: &mut Reader, at: At, value: &'v Value, kind: ItemKind) -> Option<Self> {
        if !value.is_object() && kind != ItemKind::Water {
            // Its key doesn't read, and a reference may name it.
            r.facts.key_unread = true;
        }
        let record = Self::of(r, at, value)?;
        Some(Self {
            at: record.at.item(kind, record.object),
            object: record.object,
        })
    }

    fn at(&self, key: &'static str) -> At {
        self.at.field(key)
    }

    /// Returns the field `key`, or records it as missing.
    fn get(&self, r: &mut Reader, key: &'static str) -> Option<&'v Value> {
        let value = self.object.get(key);
        if value.is_none() {
            r.fault(&self.at(key), SettingsFault::Missing);
        }
        value
    }

    /// Reads the number of the field `key`, which should lie in `range`.
    fn number(
        &self,
        r: &mut Reader,
        key: &'static str,
        range: Option<ValueRange>,
    ) -> Option<f64> {
        let at = self.at(key);
        let value = self.get(r, key)?;
        let number = r.number(&at, value, Expected::Number)?;
        if let Value::Number(written) = value {
            r.in_range(&at, written, number, range);
        }
        Some(number)
    }

    /// Reads the field `key`: a number, or `null` for none.
    fn number_or_null(&self, r: &mut Reader, key: &'static str) -> Option<Option<f64>> {
        match self.get(r, key)? {
            Value::Null => Some(None),
            value => r
                .number(&self.at(key), value, Expected::NumberOrNull)
                .map(Some),
        }
    }

    /// Reads the integer of the field `key`, which should lie in `range`.
    fn integer(
        &self,
        r: &mut Reader,
        key: &'static str,
        range: Option<ValueRange>,
    ) -> Option<i64> {
        let at = self.at(key);
        let value = self.get(r, key)?;
        integer(r, &at, value, range)
    }

    /// Reads the integer of the field `key`, 0 or more by its range, as a
    /// `u64`.
    fn count(&self, r: &mut Reader, key: &'static str, least: i32) -> Option<u64> {
        let count = self.integer(r, key, Some(ValueRange::AtLeast(least)))?;
        u64::try_from(count).ok()
    }

    fn boolean(&self, r: &mut Reader, key: &'static str) -> Option<bool> {
        match self.get(r, key)? {
            Value::Bool(value) => Some(*value),
            other => {
                r.wrong(&self.at(key), other, Expected::Boolean);
                None
            }
        }
    }

    fn string(&self, r: &mut Reader, key: &'static str) -> Option<String> {
        match self.get(r, key)? {
            Value::String(value) => Some(value.clone()),
            other => {
                r.wrong(&self.at(key), other, Expected::String);
                None
            }
        }
    }

    /// Reads the field `key`: an integer from 0 to 4294967295, of the type
    /// `expected`, a seed number or a material ID.
    fn u32(&self, r: &mut Reader, key: &'static str, expected: Expected) -> Option<u32> {
        let value = self.get(r, key)?;
        let read = match value {
            Value::Number(number) if !number.is_f64() => {
                number.as_u64().and_then(|n| u32::try_from(n).ok())
            }
            _ => None,
        };
        if read.is_none() {
            r.wrong(&self.at(key), value, expected);
        }
        read
    }

    /// Reads the material ID of the field `key`, and records it for the
    /// material table.
    fn material(&self, r: &mut Reader, key: &'static str) -> Option<u32> {
        let id = self.u32(r, key, Expected::MaterialId)?;
        r.facts.materials.push((self.at(key), id));
        Some(id)
    }

    /// Reads the key of the field `key`.
    fn key(&self, r: &mut Reader, key: &'static str) -> Option<Uuid> {
        let value = self.get(r, key)?;
        let read = value.as_str().and_then(lowercase_uuid);
        if read.is_none() {
            r.wrong(&self.at(key), value, Expected::Key);
        }
        read
    }

    /// Reads the item's own key, and records it.
    fn own_key(&self, r: &mut Reader) -> Option<Uuid> {
        let key = self.key(r, "key");
        match key {
            Some(key) => r.facts.keyed.push(Keyed {
                key,
                item: self.at.item.clone(),
                at: self.at("key"),
            }),
            None => r.facts.key_unread = true,
        }
        key
    }

    /// Reads the field `key` as a reference to a key, and records it.
    fn reference(
        &self,
        r: &mut Reader,
        key: &'static str,
        expected: Reference,
    ) -> Option<Uuid> {
        let read = self.key(r, key)?;
        r.refer(&self.at(key), read, expected, Follower::Nothing);
        Some(read)
    }

    /// Reads the enumerated value of the field `key`: one of `names`, read
    /// as the value at its place in `values`.
    fn choice<T: Copy>(
        &self,
        r: &mut Reader,
        key: &'static str,
        names: &'static [&'static str],
        values: &[T],
    ) -> Option<T> {
        let value = self.get(r, key)?;
        choice(r, &self.at(key), value, names, values)
    }

    /// Reads the setting of the field `key`, by `rule`.
    fn setting(&self, r: &mut Reader, key: &'static str, rule: &Rule) -> Option<Setting> {
        let value = self.get(r, key)?;
        setting(r, self.at(key), value, rule)
    }

    /// Reads the setting of the field `key`, or `null` for none, by `rule`.
    fn setting_or_null(
        &self,
        r: &mut Reader,
        key: &'static str,
        rule: &Rule,
    ) -> Option<Option<Setting>> {
        match self.get(r, key)? {
            Value::Null => Some(None),
            value => setting(r, self.at(key), value, rule).map(Some),
        }
    }

    /// Reads the array of the field `key`, each item by `read`. It reads
    /// every item, and gives `None` if any doesn't read.
    fn list<T>(
        &self,
        r: &mut Reader,
        key: &'static str,
        mut read: impl FnMut(&mut Reader, At, &'v Value) -> Option<T>,
    ) -> Option<Vec<T>> {
        let at = self.at(key);
        let items = match self.get(r, key)? {
            Value::Array(items) => items,
            other => {
                r.wrong(&at, other, Expected::Array);
                return None;
            }
        };
        let read: Vec<Option<T>> = items
            .iter()
            .enumerate()
            .map(|(i, item)| read(r, at.index(i), item))
            .collect();
        read.into_iter().collect()
    }

    /// Notes that the items of the list `key` don't read when it isn't an
    /// array, so their keys don't either.
    fn keyed_list(&self, r: &mut Reader, key: &str) {
        if !self.object.get(key).is_some_and(Value::is_array) {
            r.facts.key_unread = true;
        }
    }

    /// Returns the fields of the record other than `read`, the keys its
    /// reader reads.
    fn others(&self, read: &[&str]) -> Map<String, Value> {
        self.object
            .iter()
            .filter(|(key, _)| !read.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }
}

/// Reads the integer `value` at `at`, which should lie in `range`.
fn integer(
    r: &mut Reader,
    at: &At,
    value: &Value,
    range: Option<ValueRange>,
) -> Option<i64> {
    let read = match value {
        Value::Number(number) if !number.is_f64() => number
            .as_i64()
            .filter(|n| *n > -INTEGER_LIMIT && *n < INTEGER_LIMIT),
        _ => None,
    };
    let Some(integer) = read else {
        r.wrong(at, value, Expected::Integer);
        return None;
    };
    if let Value::Number(written) = value {
        // Every integer below 2^53 is an f64 exactly.
        r.in_range(at, written, integer as f64, range);
    }
    Some(integer)
}

/// Reads the enumerated value `value` at `at`: one of `names`, read as the
/// value at its place in `values`.
fn choice<T: Copy>(
    r: &mut Reader,
    at: &At,
    value: &Value,
    names: &'static [&'static str],
    values: &[T],
) -> Option<T> {
    let Value::String(name) = value else {
        r.wrong(at, value, Expected::String);
        return None;
    };
    match names.iter().position(|known| known == name) {
        Some(place) => Some(values[place]),
        None => {
            let fault = SettingsFault::UnknownValue {
                found: name.clone(),
                known: names,
            };
            r.fault(at, fault);
            None
        }
    }
}

/// Reads the UUID `text` names, if it is written hyphenated and lowercase,
/// the one form the format allows. `Uuid` itself also reads uppercase and
/// other forms.
pub(crate) fn lowercase_uuid(text: &str) -> Option<Uuid> {
    let id = Uuid::try_parse(text).ok()?;
    (id.hyphenated().to_string() == text).then_some(id)
}

/// The inputs a setting can follow, besides noise fields, value maps and
/// cue readings, which every setting can follow.
#[derive(Clone, Copy)]
enum Inputs {
    /// A noise layer's settings: the surface below.
    NoiseLayer,
    /// A noise field's settings, a field steering's and an erosion step's:
    /// no built-in input.
    Field,
    /// A soil layer's thickness, a range's ends and a chance: the inputs of
    /// a column.
    Column,
    /// A cave carver's openness and width: some inputs of a column, and the
    /// depth and the height of a voxel.
    Cave,
    /// A range's input: the inputs of a column and of a voxel.
    Range,
}

impl Inputs {
    fn takes(self, input: BuiltInInput) -> bool {
        use BuiltInInput::*;
        match self {
            Self::NoiseLayer => matches!(input, SurfaceBelow),
            Self::Field => false,
            Self::Column => matches!(
                input,
                SurfaceHeight
                    | Slope
                    | WaterDepth
                    | DistanceToWater
                    | HeightAboveWater
                    | Flow
            ),
            Self::Cave => matches!(input, SurfaceHeight | Slope | Depth | Height),
            Self::Range => !matches!(input, SurfaceBelow),
        }
    }
}

/// How a setting reads: the range of its every number, the inputs its
/// curves can follow, and which noise field follows them.
#[derive(Clone)]
struct Rule {
    range: Option<ValueRange>,
    inputs: Inputs,
    follower: Follower,
}

impl Rule {
    fn new(range: Option<ValueRange>, inputs: Inputs) -> Self {
        Self {
            range,
            inputs,
            follower: Follower::Nothing,
        }
    }

    /// The same rule with the range `range`.
    fn with_range(&self, range: ValueRange) -> Self {
        Self {
            range: Some(range),
            ..self.clone()
        }
    }
}

/// Reads the setting `value` at `at`, by `rule`.
fn setting(r: &mut Reader, at: At, value: &Value, rule: &Rule) -> Option<Setting> {
    match value {
        Value::Number(written) => {
            let number = written.as_f64()?;
            r.in_range(&at, written, number, rule.range);
            Some(Setting::Number(number))
        }
        Value::String(_) if r.from_code => {
            r.number(&at, value, Expected::Setting);
            None
        }
        Value::Object(object) => {
            let record = Record { at, object };
            curve(r, &record, rule).map(Setting::from)
        }
        other => {
            r.wrong(&at, other, Expected::Setting);
            None
        }
    }
}

/// Reads the curve `record`, by `rule`.
fn curve(r: &mut Reader, record: &Record, rule: &Rule) -> Option<Curve> {
    let input = record.get(r, "input").and_then(|value| {
        input(r, &record.at("input"), value, rule.inputs, &rule.follower)
    });
    let has = |key| record.object.contains_key(key);
    let (form, read): (Option<CurveForm>, &[&str]) =
        match (has("points"), has("terraces")) {
            (true, false) => (points(r, record, rule), &["input", "points", "repeat"]),
            (false, true) => {
                let at = record.at("terraces");
                let terraces =
                    Record::of(r, at, &record.object["terraces"]).and_then(|terraces| {
                        let step_height = terraces.setting(
                            r,
                            "step_height",
                            &rule.with_range(ValueRange::Above(0)),
                        );
                        let sharpness = terraces.setting(
                            r,
                            "sharpness",
                            &rule.with_range(ValueRange::Within(0, 1)),
                        );
                        Some(Terraces {
                            step_height: step_height?,
                            sharpness: sharpness?,
                            other_fields: terraces.others(&["step_height", "sharpness"]),
                        })
                    });
                (terraces.map(CurveForm::Terraces), &["input", "terraces"])
            }
            (both, _) => {
                r.fault(&record.at, SettingsFault::CurveForm { both });
                (None, &[])
            }
        };
    if let (Some(range), Some(form)) = (rule.range, &form) {
        climb(r, &record.at, form, range);
    }
    Some(Curve {
        input: input?,
        form: form?,
        other_fields: record.others(read),
    })
}

/// Refuses the curve `form` at `at`, on a setting with the range `range`,
/// if it climbs out of the range. Every number in it is in range, or has
/// its own problem, and a points curve never passes its points, so only a
/// repeating curve whose every repeat rises can, and terraces, whose steps
/// climb without end.
fn climb(r: &mut Reader, at: &At, form: &CurveForm, range: ValueRange) {
    let fault = match form {
        CurveForm::Points { repeat: false, .. } => return,
        CurveForm::Points {
            points,
            repeat: true,
        } => {
            let (Some(first), Some(last)) = (points.first(), points.last()) else {
                return;
            };
            match (&first.value, &last.value) {
                (Setting::Number(first), Setting::Number(last)) => {
                    let rise = last - first;
                    // A number that isn't finite is a problem of its own.
                    if rise == 0.0 || !rise.is_finite() {
                        return;
                    }
                    SettingsFault::RepeatRises { rise, range }
                }
                (first, last) if same_value(first, last) => return,
                _ => SettingsFault::RepeatEndsApart { range },
            }
        }
        CurveForm::Terraces(_) => SettingsFault::TerracesInRange { range },
    };
    r.fault(at, fault);
}

/// Returns whether the settings `a` and `b` give the same value for the
/// same inputs: the same number, or curves alike in all but the fields a
/// reader keeps without reading.
fn same_value(a: &Setting, b: &Setting) -> bool {
    let (Setting::Curve(a), Setting::Curve(b)) = (a, b) else {
        return matches!((a, b), (Setting::Number(a), Setting::Number(b)) if a == b);
    };
    let same_input = match (&a.input, &b.input) {
        (Input::Cue(a), Input::Cue(b)) => a.cue == b.cue && a.reading == b.reading,
        (a, b) => a == b,
    };
    same_input
        && match (&a.form, &b.form) {
            (
                CurveForm::Points {
                    points: a,
                    repeat: a_repeats,
                },
                CurveForm::Points {
                    points: b,
                    repeat: b_repeats,
                },
            ) => {
                a_repeats == b_repeats
                    && a.len() == b.len()
                    && a.iter().zip(b).all(|(a, b)| {
                        a.input == b.input && same_value(&a.value, &b.value)
                    })
            }
            (CurveForm::Terraces(a), CurveForm::Terraces(b)) => {
                same_value(&a.step_height, &b.step_height)
                    && same_value(&a.sharpness, &b.sharpness)
            }
            _ => false,
        }
}

/// Reads the points and `repeat` of the points curve `record`, by `rule`.
fn points(r: &mut Reader, record: &Record, rule: &Rule) -> Option<CurveForm> {
    let repeat = record.boolean(r, "repeat");
    let mut inputs = Vec::new();
    let points = record.list(r, "points", |r, at, value| {
        let point = Record::of(r, at, value);
        let input = point
            .as_ref()
            .and_then(|point| point.number(r, "input", None));
        inputs.push(input);
        let point = point?;
        let value = point.setting(r, "value", rule);
        Some(CurvePoint {
            input: input?,
            value: value?,
            other_fields: point.others(&["input", "value"]),
        })
    });
    if record.object["points"].is_array() {
        match inputs.len() {
            0 => r.fault(&record.at, SettingsFault::NoPoints),
            1 if repeat == Some(true) => {
                r.fault(&record.at, SettingsFault::OnePointRepeats)
            }
            _ => {}
        }
        for point in 1..inputs.len() {
            let (Some(previous), Some(input)) = (inputs[point - 1], inputs[point]) else {
                continue;
            };
            if input > previous {
                continue;
            }
            // With two points, the one pair is the repeat's period.
            let fault = match repeat == Some(true) && inputs.len() == 2 {
                true => SettingsFault::RepeatPeriod {
                    period: input - previous,
                },
                false => SettingsFault::NotRising {
                    point,
                    input,
                    previous,
                },
            };
            r.fault(&record.at, fault);
        }
    }
    Some(CurveForm::Points {
        points: points?,
        repeat: repeat?,
    })
}

/// Reads the input `value` at `at`, which may be one of `inputs`.
fn input(
    r: &mut Reader,
    at: &At,
    value: &Value,
    inputs: Inputs,
    follower: &Follower,
) -> Option<Input> {
    match value {
        Value::String(text) => {
            if let Some(key) = lowercase_uuid(text) {
                r.refer(at, key, Reference::FieldOrValueMap, follower.clone());
                return Some(Input::Key(key));
            }
            match BuiltInInput::named(text) {
                Some(input) if inputs.takes(input) => Some(Input::BuiltIn(input)),
                Some(input) => {
                    r.fault(at, SettingsFault::InputNotTaken(input));
                    None
                }
                None => {
                    r.fault(at, SettingsFault::UnknownInput(text.clone()));
                    None
                }
            }
        }
        Value::Object(_) => {
            let reading = Record::of(r, at.clone(), value)?;
            let cue = reading.reference(r, "cue", Reference::MapCue);
            let which = reading.choice(
                r,
                "reading",
                &["weight", "distance_in", "level"],
                &[Reading::Weight, Reading::DistanceIn, Reading::Level],
            );
            Some(Input::Cue(CueReading {
                cue: cue?,
                reading: which?,
                other_fields: reading.others(&["cue", "reading"]),
            }))
        }
        other => {
            r.wrong(at, other, Expected::Input);
            None
        }
    }
}

const STYLES: &[&str] = &["fbm", "ridged", "billow"];
const STYLE_VALUES: &[Style] = &[Style::Fbm, Style::Ridged, Style::Billow];

/// Reads the whole settings from `value`, at `version`.
pub(crate) fn settings(
    r: &mut Reader,
    value: &Value,
    version: AlgorithmVersion,
) -> Option<TerrainSettings> {
    let top = Record::of(r, At::top(), value)?;
    let base_height = top.number(r, "base_height", None);
    let base_material = top.material(r, "base_material");
    let seed = terrain_seed(r, &top);
    let sea_level = top.number(r, "sea_level", None);
    let rectangle = top
        .get(r, "rectangle")
        .and_then(|value| rectangle(r, top.at("rectangle"), value));
    let fill = top.choice(r, "fill", &["floor", "none"], &[Fill::Floor, Fill::None]);
    let fill_height = top.number(r, "fill_height", None);
    let fill_margin = top.number(r, "fill_margin", Some(ValueRange::AtLeast(0)));
    let water = top
        .get(r, "water")
        .and_then(|value| water(r, top.at("water"), value));
    for list in ["noise_fields", "painted_maps", "soil_layers"] {
        top.keyed_list(r, list);
    }
    let noise_fields = top.list(r, "noise_fields", noise_field);
    let painted_maps = top.list(r, "painted_maps", painted_map);
    let stack = top.list(r, "stack", stack_entry);
    let soil_layers = top.list(r, "soil_layers", soil_layer);
    let material_rules = top.list(r, "material_rules", material_rule);
    let cave_carvers = top.list(r, "cave_carvers", cave_carver);
    let water_guides = top.list(r, "water_guides", water_guide);
    Some(TerrainSettings {
        algorithm_version: version,
        base_height: base_height?,
        base_material: base_material?,
        seed: seed?,
        sea_level: sea_level?,
        rectangle: rectangle?,
        fill: fill?,
        fill_height: fill_height?,
        fill_margin: fill_margin?,
        water: water?,
        noise_fields: noise_fields?,
        painted_maps: painted_maps?,
        stack: stack?,
        soil_layers: soil_layers?,
        material_rules: material_rules?,
        cave_carvers: cave_carvers?,
        water_guides: water_guides?,
        other_fields: top.others(&[
            "base_height",
            "base_material",
            "seed",
            "sea_level",
            "rectangle",
            "fill",
            "fill_height",
            "fill_margin",
            "water",
            "noise_fields",
            "painted_maps",
            "stack",
            "soil_layers",
            "material_rules",
            "cave_carvers",
            "water_guides",
        ]),
    })
}

fn terrain_seed(r: &mut Reader, top: &Record) -> Option<TerrainSeed> {
    let value = top.get(r, "seed")?;
    let seed = value.as_str().and_then(TerrainSeed::parse);
    if seed.is_none() {
        r.wrong(&top.at("seed"), value, Expected::TerrainSeed);
    }
    seed
}

fn rectangle(r: &mut Reader, at: At, value: &Value) -> Option<Rectangle> {
    let rectangle = Record::of(r, at, value)?;
    let column = |r: &mut Reader, key| {
        let value = rectangle.get(r, key)?;
        let position = Record::of(r, rectangle.at(key), value)?;
        let x = position.integer(r, "x", None);
        let z = position.integer(r, "z", None);
        Some(ColumnPosition {
            x: x?,
            z: z?,
            other_fields: position.others(&["x", "z"]),
        })
    };
    let from = column(r, "from");
    let to = column(r, "to");
    let (from, to) = (from?, to?);
    for (axis, from, to) in [("x", from.x, to.x), ("z", from.z, to.z)] {
        if from >= to {
            r.fault(
                &rectangle.at,
                SettingsFault::EmptyRectangle { axis, from, to },
            );
        }
    }
    Some(Rectangle {
        from,
        to,
        other_fields: rectangle.others(&["from", "to"]),
    })
}

fn water(r: &mut Reader, at: At, value: &Value) -> Option<Water> {
    let water = Record::item(r, at, value, ItemKind::Water)?;
    let above_0 = Some(ValueRange::Above(0));
    let at_least_0 = Some(ValueRange::AtLeast(0));
    let enabled = water.boolean(r, "enabled");
    let material = water.material(r, "material");
    let river_start = water.number(r, "river_start", above_0);
    let river_width = water.number(r, "river_width", above_0);
    let width_exponent = water.number(r, "width_exponent", at_least_0);
    let river_depth = water.number(r, "river_depth", above_0);
    let depth_exponent = water.number(r, "depth_exponent", at_least_0);
    let min_width = water.number(r, "min_width", above_0);
    let max_width = water.number(r, "max_width", above_0);
    let freeboard = water.number(r, "freeboard", at_least_0);
    // Each round of corner cutting doubles a course's points, and rounds
    // past a few change nothing a half-voxel sampling sees.
    let smoothing = water
        .integer(r, "smoothing", Some(ValueRange::Within(0, 8)))
        .and_then(|rounds| u64::try_from(rounds).ok());
    let meander = water.number(r, "meander", at_least_0);
    let meander_length = water.number(r, "meander_length", at_least_0);
    let min_meander_length = water.number(r, "min_meander_length", at_least_0);
    let meander_slope = water.number(r, "meander_slope", at_least_0);
    let lake_min_depth = water.number(r, "lake_min_depth", at_least_0);
    let lake_min_area = water.number(r, "lake_min_area", at_least_0);
    // Compared only when each is in range, so that one setting out of range
    // is one problem.
    if let (Some(min), Some(max)) = (min_width, max_width)
        && min > 0.0
        && max > 0.0
        && min > max
    {
        r.fault(
            &water.at("min_width"),
            SettingsFault::MinWidthAboveMax { min, max },
        );
    }
    Some(Water {
        enabled: enabled?,
        material: material?,
        river_start: river_start?,
        river_width: river_width?,
        width_exponent: width_exponent?,
        river_depth: river_depth?,
        depth_exponent: depth_exponent?,
        min_width: min_width?,
        max_width: max_width?,
        freeboard: freeboard?,
        smoothing: smoothing?,
        meander: meander?,
        meander_length: meander_length?,
        min_meander_length: min_meander_length?,
        meander_slope: meander_slope?,
        lake_min_depth: lake_min_depth?,
        lake_min_area: lake_min_area?,
        other_fields: water.others(&[
            "enabled",
            "material",
            "river_start",
            "river_width",
            "width_exponent",
            "river_depth",
            "depth_exponent",
            "min_width",
            "max_width",
            "freeboard",
            "smoothing",
            "meander",
            "meander_length",
            "min_meander_length",
            "meander_slope",
            "lake_min_depth",
            "lake_min_area",
        ]),
    })
}

fn noise_field(r: &mut Reader, at: At, value: &Value) -> Option<NoiseField> {
    let place = at.place();
    let field = Record::item(r, at.clone(), value, ItemKind::NoiseField);
    let key = field.as_ref().and_then(|field| field.own_key(r));
    let item = match &field {
        Some(field) => field.at.item.clone(),
        None => at.item(ItemKind::NoiseField, &Map::new()).item,
    };
    r.facts.fields.push(FieldFacts {
        key,
        item,
        slope_smoothed: false,
    });
    let field = field?;
    let in_sum = |range| Rule {
        range,
        inputs: Inputs::Field,
        follower: Follower::Field {
            field: place,
            in_sum: true,
        },
    };
    let rule = |range| Rule {
        follower: Follower::Field {
            field: place,
            in_sum: false,
        },
        ..in_sum(range)
    };
    let name = field.string(r, "name");
    let seed = field.u32(r, "seed", Expected::SeedNumber);
    let style = field.choice(r, "style", STYLES, STYLE_VALUES);
    let feature_size = field.number(r, "feature_size", Some(ValueRange::Above(0)));
    let octaves = field.count(r, "octaves", 1);
    let roughness = field.setting(r, "roughness", &in_sum(Some(ValueRange::AtLeast(0))));
    let lacunarity = field.number(r, "lacunarity", Some(ValueRange::Above(1)));
    let valley_smoothing =
        field.setting(r, "valley_smoothing", &rule(Some(ValueRange::Within(0, 1))));
    let slope_smoothing =
        field.setting(r, "slope_smoothing", &rule(Some(ValueRange::AtLeast(0))));
    let warp_strength = field.setting(r, "warp_strength", &in_sum(None));
    let warp_size = field.number(r, "warp_size", Some(ValueRange::Above(0)));
    let warp_octaves = field.count(r, "warp_octaves", 1);
    let steerings =
        field.list(r, "steerings", |r, at, value| steering(r, at, value, place));
    if let Some(facts) = r.facts.fields.get_mut(place) {
        facts.slope_smoothed =
            matches!(&slope_smoothing, Some(setting) if *setting != Setting::Number(0.0));
    }
    Some(NoiseField {
        key: key?,
        name: name?,
        seed: seed?,
        style: style?,
        feature_size: feature_size?,
        octaves: octaves?,
        roughness: roughness?,
        lacunarity: lacunarity?,
        valley_smoothing: valley_smoothing?,
        slope_smoothing: slope_smoothing?,
        warp_strength: warp_strength?,
        warp_size: warp_size?,
        warp_octaves: warp_octaves?,
        steerings: steerings?,
        other_fields: field.others(&[
            "key",
            "name",
            "seed",
            "style",
            "feature_size",
            "octaves",
            "roughness",
            "lacunarity",
            "valley_smoothing",
            "slope_smoothing",
            "warp_strength",
            "warp_size",
            "warp_octaves",
            "steerings",
        ]),
    })
}

/// Reads a field steering of the noise field at `field` in `noise_fields`.
fn steering(
    r: &mut Reader,
    at: At,
    value: &Value,
    field: usize,
) -> Option<FieldSteering> {
    let steering = Record::of(r, at, value)?;
    let cue = steering.reference(r, "cue", Reference::MapCue);
    let rule = |key, range| Rule {
        range: Some(range),
        inputs: Inputs::Field,
        follower: Follower::Steering {
            field,
            setting: steering.at(key),
        },
    };
    let target =
        steering.setting(r, "target", &rule("target", ValueRange::Within(-1, 1)));
    let strength =
        steering.setting(r, "strength", &rule("strength", ValueRange::Within(0, 1)));
    Some(FieldSteering {
        cue: cue?,
        target: target?,
        strength: strength?,
        other_fields: steering.others(&["cue", "target", "strength"]),
    })
}

fn painted_map(r: &mut Reader, at: At, value: &Value) -> Option<PaintedMap> {
    let kind = match value.get("kind").and_then(Value::as_str) {
        Some("values") => ItemKind::ValueMap,
        Some("cues") => ItemKind::CueMap,
        _ => ItemKind::PaintedMap,
    };
    let map = Record::item(r, at, value, kind)?;
    let key = map.own_key(r);
    let name = map.string(r, "name");
    let enabled = map.boolean(r, "enabled");
    let is_cue_map = map.choice(r, "kind", &["values", "cues"], &[false, true]);
    let (kind, read): (Option<PaintedMapKind>, &[&str]) = match is_cue_map {
        Some(false) => (
            Some(PaintedMapKind::Values),
            &["key", "name", "enabled", "kind"],
        ),
        Some(true) => (
            cue_map(r, &map).map(PaintedMapKind::Cues),
            &[
                "key",
                "name",
                "enabled",
                "kind",
                "seed",
                "edge_softness",
                "wobble_strength",
                "wobble_size",
                "outside",
                "cues",
            ],
        ),
        None => {
            // Its cues' keys aren't read, and a reference may name one.
            r.facts.key_unread = true;
            (None, &[])
        }
    };
    Some(PaintedMap {
        key: key?,
        name: name?,
        enabled: enabled?,
        kind: kind?,
        other_fields: map.others(read),
    })
}

/// Reads the settings a cue map has besides a painted map's own.
fn cue_map(r: &mut Reader, map: &Record) -> Option<CueMap> {
    let seed = map.u32(r, "seed", Expected::SeedNumber);
    let edge_softness = map.number(r, "edge_softness", Some(ValueRange::Above(0)));
    let wobble_strength = map.number(r, "wobble_strength", Some(ValueRange::AtLeast(0)));
    let wobble_size = map.number(r, "wobble_size", Some(ValueRange::Above(0)));
    let outside = map.get(r, "outside").and_then(|value| match value {
        Value::Null => Some(None),
        value => {
            let key = value.as_str().and_then(lowercase_uuid);
            if key.is_none() {
                r.wrong(&map.at("outside"), value, Expected::KeyOrNull);
            }
            key.map(Some)
        }
    });
    map.keyed_list(r, "cues");
    // The cues' keys and slots, to check the slots and the outside.
    let mut keys = Vec::new();
    let mut slots: Vec<(u8, Rc<SettingsItem>)> = Vec::new();
    let mut every_key_reads = true;
    let cues = map.list(r, "cues", |r, at, value| {
        let cue = Record::item(r, at, value, ItemKind::MapCue);
        let key = cue.as_ref().and_then(|cue| cue.own_key(r));
        match key {
            Some(key) => keys.push(key),
            None => every_key_reads = false,
        }
        let cue = cue?;
        let name = cue.string(r, "name");
        let colour = colour(r, &cue);
        let slot = cue
            .integer(r, "slot", Some(ValueRange::Within(1, 255)))
            .and_then(|slot| u8::try_from(slot).ok().filter(|slot| *slot > 0));
        if let Some(slot) = slot {
            match slots.iter().find(|(taken, _)| *taken == slot) {
                Some((_, first)) => {
                    let first = (**first).clone();
                    r.fault(&cue.at("slot"), SettingsFault::SlotTaken { slot, first });
                }
                None => slots.push((slot, cue.at.item.clone())),
            }
        }
        Some(MapCue {
            key: key?,
            name: name?,
            colour: colour?,
            slot: slot?,
            other_fields: cue.others(&["key", "name", "colour", "slot"]),
        })
    });
    if let Some(Some(outside)) = outside
        && every_key_reads
        && cues.is_some()
        && !keys.contains(&outside)
    {
        r.facts.outsides.push((map.at("outside"), outside));
    }
    Some(CueMap {
        seed: seed?,
        edge_softness: edge_softness?,
        wobble_strength: wobble_strength?,
        wobble_size: wobble_size?,
        outside: outside?,
        cues: cues?,
    })
}

/// Reads a map cue's colour: three integers, each from 0 to 255.
fn colour(r: &mut Reader, cue: &Record) -> Option<[u8; 3]> {
    let at = cue.at("colour");
    let value = cue.get(r, "colour")?;
    let Some(channels) = value.as_array().filter(|channels| channels.len() == 3) else {
        r.wrong(&at, value, Expected::ThreeIntegers);
        return None;
    };
    let channels: Vec<Option<u8>> = channels
        .iter()
        .enumerate()
        .map(|(i, channel)| {
            let read =
                integer(r, &at.index(i), channel, Some(ValueRange::Within(0, 255)))?;
            u8::try_from(read).ok()
        })
        .collect();
    Some([channels[0]?, channels[1]?, channels[2]?])
}

fn stack_entry(r: &mut Reader, at: At, value: &Value) -> Option<StackEntry> {
    let kind = match value.get("entry").and_then(Value::as_str) {
        Some("noise_layer") => ItemKind::NoiseLayer,
        Some("erosion_step") => ItemKind::ErosionStep,
        _ => ItemKind::StackEntry,
    };
    let entry = Record::item(r, at, value, kind)?;
    let key = entry.own_key(r);
    let name = entry.string(r, "name");
    let enabled = entry.boolean(r, "enabled");
    let is_erosion_step =
        entry.choice(r, "entry", &["noise_layer", "erosion_step"], &[false, true]);
    let (kind, read): (Option<StackEntryKind>, &[&str]) = match is_erosion_step {
        Some(false) => (
            noise_layer(r, &entry).map(StackEntryKind::NoiseLayer),
            &[
                "entry",
                "key",
                "name",
                "enabled",
                "height",
                "blend",
                "smoothness",
                "opacity",
            ],
        ),
        Some(true) => (
            erosion_step(r, &entry)
                .map(|step| StackEntryKind::ErosionStep(Box::new(step))),
            &[
                "entry",
                "key",
                "name",
                "enabled",
                "seed",
                "stream_power",
                "gully_filter",
            ],
        ),
        None => (None, &[]),
    };
    Some(StackEntry {
        key: key?,
        name: name?,
        enabled: enabled?,
        kind: kind?,
        other_fields: entry.others(read),
    })
}

fn noise_layer(r: &mut Reader, layer: &Record) -> Option<NoiseLayer> {
    let rule = |range| Rule::new(range, Inputs::NoiseLayer);
    let height = layer.setting(r, "height", &rule(None));
    let blend = layer.choice(
        r,
        "blend",
        &["add", "max", "min", "replace"],
        &[Blend::Add, Blend::Max, Blend::Min, Blend::Replace],
    );
    let smoothness = layer.setting(r, "smoothness", &rule(Some(ValueRange::AtLeast(0))));
    let opacity = layer.setting(r, "opacity", &rule(Some(ValueRange::Within(0, 1))));
    Some(NoiseLayer {
        height: height?,
        blend: blend?,
        smoothness: smoothness?,
        opacity: opacity?,
    })
}

fn erosion_step(r: &mut Reader, step: &Record) -> Option<ErosionStep> {
    let seed = step.u32(r, "seed", Expected::SeedNumber);
    let stream_power = step
        .get(r, "stream_power")
        .and_then(|value| stream_power(r, step.at("stream_power"), value));
    let gully_filter = step
        .get(r, "gully_filter")
        .and_then(|value| gully_filter(r, step.at("gully_filter"), value));
    Some(ErosionStep {
        seed: seed?,
        stream_power: stream_power?,
        gully_filter: gully_filter?,
    })
}

fn stream_power(r: &mut Reader, at: At, value: &Value) -> Option<StreamPower> {
    let power = Record::of(r, at, value)?;
    let at_least_0 = Some(ValueRange::AtLeast(0));
    let enabled = power.boolean(r, "enabled");
    let node_spacing = power.number(r, "node_spacing", Some(ValueRange::Above(0)));
    let erodibility =
        power.setting(r, "erodibility", &Rule::new(at_least_0, Inputs::Field));
    let area_exponent = power.number(r, "area_exponent", at_least_0);
    let time_step = power.number(r, "time_step", Some(ValueRange::Above(0)));
    let steps = power.count(r, "steps", 1);
    let diffusivity = power.number(r, "diffusivity", at_least_0);
    let uplift = power.number(r, "uplift", at_least_0);
    Some(StreamPower {
        enabled: enabled?,
        node_spacing: node_spacing?,
        erodibility: erodibility?,
        area_exponent: area_exponent?,
        time_step: time_step?,
        steps: steps?,
        diffusivity: diffusivity?,
        uplift: uplift?,
        other_fields: power.others(&[
            "enabled",
            "node_spacing",
            "erodibility",
            "area_exponent",
            "time_step",
            "steps",
            "diffusivity",
            "uplift",
        ]),
    })
}

fn gully_filter(r: &mut Reader, at: At, value: &Value) -> Option<GullyFilter> {
    let filter = Record::of(r, at, value)?;
    let at_least_0 = Some(ValueRange::AtLeast(0));
    let within_0_1 = Some(ValueRange::Within(0, 1));
    let enabled = filter.boolean(r, "enabled");
    let gully_size = filter.number(r, "gully_size", Some(ValueRange::Above(0)));
    let octaves = filter.count(r, "octaves", 1);
    let lacunarity = filter.number(r, "lacunarity", Some(ValueRange::Above(1)));
    let gain = filter.number(r, "gain", at_least_0);
    let strength = filter.setting(
        r,
        "strength",
        &Rule::new(Some(ValueRange::Above(0)), Inputs::Field),
    );
    let weight = filter.setting(r, "weight", &Rule::new(at_least_0, Inputs::Field));
    let detail = filter.setting(r, "detail", &Rule::new(at_least_0, Inputs::Field));
    let slope_weight = filter.number(r, "slope_weight", at_least_0);
    let slopes = filter
        .get(r, "slopes")
        .and_then(|value| pair(r, filter.at("slopes"), value));
    let fade_amount = filter.number(r, "fade_amount", within_0_1);
    let crest_sharpness = filter.number(r, "crest_sharpness", at_least_0);
    let fade_heights = filter
        .get(r, "fade_heights")
        .and_then(|value| pair(r, filter.at("fade_heights"), value));
    let jitter = filter.number(r, "jitter", within_0_1);
    let wall_softness = filter.number(r, "wall_softness", within_0_1);
    Some(GullyFilter {
        enabled: enabled?,
        gully_size: gully_size?,
        octaves: octaves?,
        lacunarity: lacunarity?,
        gain: gain?,
        strength: strength?,
        weight: weight?,
        detail: detail?,
        slope_weight: slope_weight?,
        slopes: slopes?,
        fade_amount: fade_amount?,
        crest_sharpness: crest_sharpness?,
        fade_heights: fade_heights?,
        jitter: jitter?,
        wall_softness: wall_softness?,
        other_fields: filter.others(&[
            "enabled",
            "gully_size",
            "octaves",
            "lacunarity",
            "gain",
            "strength",
            "weight",
            "detail",
            "slope_weight",
            "slopes",
            "fade_amount",
            "crest_sharpness",
            "fade_heights",
            "jitter",
            "wall_softness",
        ]),
    })
}

/// Reads a pair of numbers, whose `from` must be below its `to`.
fn pair(r: &mut Reader, at: At, value: &Value) -> Option<Pair> {
    let pair = Record::of(r, at, value)?;
    let from = pair.number(r, "from", None);
    let to = pair.number(r, "to", None);
    let (from, to) = (from?, to?);
    if from >= to {
        r.fault(&pair.at, SettingsFault::NotBelow { from, to });
    }
    Some(Pair {
        from,
        to,
        other_fields: pair.others(&["from", "to"]),
    })
}

fn soil_layer(r: &mut Reader, at: At, value: &Value) -> Option<SoilLayer> {
    let layer = Record::item(r, at, value, ItemKind::SoilLayer)?;
    let key = layer.own_key(r);
    let name = layer.string(r, "name");
    let enabled = layer.boolean(r, "enabled");
    let material = layer.material(r, "material");
    let thickness = layer.setting(
        r,
        "thickness",
        &Rule::new(Some(ValueRange::AtLeast(0)), Inputs::Column),
    );
    Some(SoilLayer {
        key: key?,
        name: name?,
        enabled: enabled?,
        material: material?,
        thickness: thickness?,
        other_fields: layer.others(&["key", "name", "enabled", "material", "thickness"]),
    })
}

fn material_rule(r: &mut Reader, at: At, value: &Value) -> Option<MaterialRule> {
    let rule = Record::item(r, at, value, ItemKind::MaterialRule)?;
    let key = rule.own_key(r);
    let name = rule.string(r, "name");
    let enabled = rule.boolean(r, "enabled");
    let material = rule.material(r, "material");
    let conditions = rule.list(r, "conditions", condition);
    Some(MaterialRule {
        key: key?,
        name: name?,
        enabled: enabled?,
        material: material?,
        conditions: conditions?,
        other_fields: rule.others(&["key", "name", "enabled", "material", "conditions"]),
    })
}

/// The kinds of conditions, by the name `condition` gives each.
#[derive(Clone, Copy)]
enum ConditionName {
    Range,
    SoilLayers,
    NearestWater,
    Chance,
}

fn condition(r: &mut Reader, at: At, value: &Value) -> Option<Condition> {
    let condition = Record::of(r, at, value)?;
    let name = condition.choice(
        r,
        "condition",
        &["range", "soil_layers", "nearest_water", "chance"],
        &[
            ConditionName::Range,
            ConditionName::SoilLayers,
            ConditionName::NearestWater,
            ConditionName::Chance,
        ],
    );
    let column = Rule::new(None, Inputs::Column);
    let (kind, read): (Option<ConditionKind>, &[&str]) = match name {
        Some(ConditionName::Range) => {
            let input = condition.get(r, "input").and_then(|value| {
                input(
                    r,
                    &condition.at("input"),
                    value,
                    Inputs::Range,
                    &Follower::Nothing,
                )
            });
            let from = condition.setting_or_null(r, "from", &column);
            let to = condition.setting_or_null(r, "to", &column);
            let kind = input
                .zip(from)
                .zip(to)
                .map(|((input, from), to)| ConditionKind::Range { input, from, to });
            (kind, &["condition", "input", "from", "to"])
        }
        Some(ConditionName::SoilLayers) => {
            let soil_layers = condition.list(r, "soil_layers", |r, at, value| {
                let key = value.as_str().and_then(lowercase_uuid);
                match key {
                    Some(key) => {
                        r.refer(&at, key, Reference::SoilLayer, Follower::Nothing)
                    }
                    None => r.wrong(&at, value, Expected::Key),
                }
                key
            });
            let base = condition.boolean(r, "base");
            let kind = soil_layers.zip(base).map(|(soil_layers, base)| {
                ConditionKind::SoilLayers { soil_layers, base }
            });
            (kind, &["condition", "soil_layers", "base"])
        }
        Some(ConditionName::NearestWater) => {
            let water = condition.list(r, "water", |r, at, value| {
                choice(
                    r,
                    &at,
                    value,
                    &["sea", "lake", "river"],
                    &[WaterKind::Sea, WaterKind::Lake, WaterKind::River],
                )
            });
            let kind = water.map(|water| ConditionKind::NearestWater { water });
            (kind, &["condition", "water"])
        }
        Some(ConditionName::Chance) => {
            let rule = column.with_range(ValueRange::Within(0, 1));
            let chance = condition.setting(r, "chance", &rule);
            let kind = chance.map(|chance| ConditionKind::Chance { chance });
            (kind, &["condition", "chance"])
        }
        None => (None, &[]),
    };
    Some(Condition {
        kind: kind?,
        other_fields: condition.others(read),
    })
}

fn cave_carver(r: &mut Reader, at: At, value: &Value) -> Option<CaveCarver> {
    let carver = Record::item(r, at, value, ItemKind::CaveCarver)?;
    let key = carver.own_key(r);
    let name = carver.string(r, "name");
    let enabled = carver.boolean(r, "enabled");
    let shape = carver.choice(r, "shape", &["rooms", "tunnels", "fissures"], &[0, 1, 2]);
    let seed = carver.u32(r, "seed", Expected::SeedNumber);
    let feature_size = carver.number(r, "feature_size", Some(ValueRange::Above(0)));
    let vertical_stretch =
        carver.number(r, "vertical_stretch", Some(ValueRange::Above(0)));
    let octaves = carver.count(r, "octaves", 1);
    let roughness = carver.number(r, "roughness", Some(ValueRange::AtLeast(0)));
    let lacunarity = carver.number(r, "lacunarity", Some(ValueRange::Above(1)));
    let warp_strength = carver.number(r, "warp_strength", None);
    let warp_size = carver.number(r, "warp_size", Some(ValueRange::Above(0)));
    let warp_octaves = carver.count(r, "warp_octaves", 1);
    let width = Rule::new(Some(ValueRange::AtLeast(0)), Inputs::Cave);
    let (shape, own): (Option<CaveShape>, &[&str]) = match shape {
        Some(0) => {
            let style = carver.choice(r, "style", STYLES, STYLE_VALUES);
            let openness = carver.setting(
                r,
                "openness",
                &Rule::new(Some(ValueRange::Within(0, 1)), Inputs::Cave),
            );
            let shape = style
                .zip(openness)
                .map(|(style, openness)| CaveShape::Rooms { style, openness });
            (shape, &["style", "openness"])
        }
        Some(1) => {
            let width = carver.setting(r, "width", &width);
            (width.map(|width| CaveShape::Tunnels { width }), &["width"])
        }
        Some(_) => {
            let width = carver.setting(r, "width", &width);
            (width.map(|width| CaveShape::Fissures { width }), &["width"])
        }
        None => (None, &[]),
    };
    let mut read = vec![
        "key",
        "name",
        "enabled",
        "shape",
        "seed",
        "feature_size",
        "vertical_stretch",
        "octaves",
        "roughness",
        "lacunarity",
        "warp_strength",
        "warp_size",
        "warp_octaves",
    ];
    read.extend_from_slice(own);
    Some(CaveCarver {
        key: key?,
        name: name?,
        enabled: enabled?,
        shape: shape?,
        seed: seed?,
        feature_size: feature_size?,
        vertical_stretch: vertical_stretch?,
        octaves: octaves?,
        roughness: roughness?,
        lacunarity: lacunarity?,
        warp_strength: warp_strength?,
        warp_size: warp_size?,
        warp_octaves: warp_octaves?,
        other_fields: carver.others(&read),
    })
}

fn water_guide(r: &mut Reader, at: At, value: &Value) -> Option<WaterGuide> {
    let kind = match value.get("guide").and_then(Value::as_str) {
        Some("source") => ItemKind::SourceGuide,
        Some("path") => ItemKind::PathGuide,
        Some("lake") => ItemKind::LakeGuide,
        _ => ItemKind::WaterGuide,
    };
    let guide = Record::item(r, at, value, kind)?;
    let key = guide.own_key(r);
    let name = guide.string(r, "name");
    let enabled = guide.boolean(r, "enabled");
    let which = guide.choice(r, "guide", &["source", "path", "lake"], &[0, 1, 2]);
    let above_0 = Some(ValueRange::Above(0));
    let at_least_0 = Some(ValueRange::AtLeast(0));
    let (kind, own): (Option<WaterGuideKind>, &[&str]) = match which {
        Some(0) => {
            let position = guide
                .get(r, "position")
                .and_then(|value| position(r, guide.at("position"), value));
            let area = guide.number(r, "area", at_least_0);
            let kind = position
                .zip(area)
                .map(|(position, area)| WaterGuideKind::Source { position, area });
            (kind, &["position", "area"])
        }
        Some(1) => {
            let points = positions(r, &guide, "points", 2);
            let width = guide.number(r, "width", above_0);
            let depth = guide.number(r, "depth", above_0);
            let flow = guide.number(r, "flow", at_least_0);
            let kind = points.zip(width).zip(depth).zip(flow).map(
                |(((points, width), depth), flow)| WaterGuideKind::Path {
                    points,
                    width,
                    depth,
                    flow,
                },
            );
            (kind, &["points", "width", "depth", "flow"])
        }
        Some(_) => {
            let outline = positions(r, &guide, "outline", 3);
            if let Some(outline) = &outline
                && outline.len() >= 3
            {
                let points: Vec<(f64, f64)> =
                    outline.iter().map(|point| (point.x, point.z)).collect();
                let fault = match outline_crossing(&points) {
                    Some(OutlineCrossing::RepeatsPoint(first, second)) => {
                        Some(SettingsFault::OutlineRepeatsPoint { first, second })
                    }
                    Some(OutlineCrossing::Edges(first, second)) => {
                        Some(SettingsFault::OutlineCrosses { first, second })
                    }
                    None => None,
                };
                if let Some(fault) = fault {
                    r.fault(&guide.at("outline"), fault);
                }
            }
            let depth = guide.number(r, "depth", above_0);
            let level = guide.number_or_null(r, "level");
            let kind = outline
                .zip(depth)
                .zip(level)
                .map(|((outline, depth), level)| WaterGuideKind::Lake {
                    outline,
                    depth,
                    level,
                });
            (kind, &["outline", "depth", "level"])
        }
        None => (None, &[]),
    };
    let mut read = vec!["guide", "key", "name", "enabled"];
    read.extend_from_slice(own);
    Some(WaterGuide {
        key: key?,
        name: name?,
        enabled: enabled?,
        kind: kind?,
        other_fields: guide.others(&read),
    })
}

/// Reads the positions of the field `key` of `guide`, which should hold at
/// least `least`.
fn positions(
    r: &mut Reader,
    guide: &Record,
    key: &'static str,
    least: usize,
) -> Option<Vec<Position>> {
    let points = guide.list(r, key, position);
    if let Some(Value::Array(items)) = guide.object.get(key)
        && items.len() < least
    {
        let count = items.len();
        r.fault(&guide.at(key), SettingsFault::TooFewPoints { count, least });
    }
    points
}

fn position(r: &mut Reader, at: At, value: &Value) -> Option<Position> {
    let position = Record::of(r, at, value)?;
    let x = position.number(r, "x", None);
    let z = position.number(r, "z", None);
    Some(Position {
        x: x?,
        z: z?,
        other_fields: position.others(&["x", "z"]),
    })
}
