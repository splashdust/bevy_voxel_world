//! Writing terrain settings
//!
//! This module writes each record as JSON by updating the fields it
//! understands in the original record. Unknown fields survive a round trip.

use serde_json::{Map, Number, Value};

use crate::curve::{Curve, CurveForm, CurvePoint, Input, Setting, Terraces};
use crate::settings::{
    Blend, CaveCarver, CaveShape, ColumnPosition, Condition, ConditionKind, ErosionStep,
    FieldSteering, Fill, GullyFilter, MapCue, MaterialRule, NoiseField, NoiseLayer,
    PaintedMap, PaintedMapKind, Pair, Position, Rectangle, SoilLayer, StackEntry,
    StackEntryKind, StreamPower, Style, TerrainSettings, Water, WaterGuide,
    WaterGuideKind, WaterKind,
};

impl TerrainSettings {
    /// Returns the settings as the JSON object of a `bvw:terrain` part. The
    /// algorithm version isn't in it: in a world file, it's an attribute of
    /// the section's entry.
    ///
    /// JSON holds only finite numbers, so a number that isn't finite is
    /// written as `null`, which no reader takes for a number.
    /// [`check`](Self::check) refuses such settings.
    pub fn to_json(&self) -> Map<String, Value> {
        self.write(&Writer {
            mark_not_finite: false,
        })
    }

    /// Returns the bytes of the settings' `bvw:terrain` part, before
    /// compression: [`to_json`](Self::to_json), through `bvw_world_file`'s
    /// JSON part encoder, so the same settings always give the same bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        bvw_world_file::encode::json_part(&self.to_json())
    }

    /// Returns the settings as JSON, written by `w`.
    pub(crate) fn write(&self, w: &Writer) -> Map<String, Value> {
        let mut json = self.other_fields.clone();
        put(&mut json, "base_height", w.number(self.base_height));
        put(&mut json, "base_material", self.base_material.into());
        put(&mut json, "seed", self.seed.to_string().into());
        put(&mut json, "sea_level", w.number(self.sea_level));
        put(&mut json, "rectangle", rectangle(&self.rectangle));
        let fill = match self.fill {
            Fill::Floor => "floor",
            Fill::None => "none",
        };
        put(&mut json, "fill", fill.into());
        put(&mut json, "fill_height", w.number(self.fill_height));
        put(&mut json, "fill_margin", w.number(self.fill_margin));
        put(&mut json, "water", water(w, &self.water));
        put(
            &mut json,
            "noise_fields",
            list(w, &self.noise_fields, noise_field),
        );
        put(
            &mut json,
            "painted_maps",
            list(w, &self.painted_maps, painted_map),
        );
        put(&mut json, "stack", list(w, &self.stack, stack_entry));
        put(
            &mut json,
            "soil_layers",
            list(w, &self.soil_layers, soil_layer),
        );
        put(
            &mut json,
            "material_rules",
            list(w, &self.material_rules, material_rule),
        );
        put(
            &mut json,
            "cave_carvers",
            list(w, &self.cave_carvers, cave_carver),
        );
        put(
            &mut json,
            "water_guides",
            list(w, &self.water_guides, water_guide),
        );
        json
    }
}

/// How settings are written.
pub(crate) struct Writer {
    /// Whether a number that isn't finite is written as a string, `"NaN"`,
    /// `"inf"` or `"-inf"`, for the one checker to find, instead of `null`.
    pub(crate) mark_not_finite: bool,
}

impl Writer {
    fn number(&self, value: f64) -> Value {
        match Number::from_f64(value) {
            Some(number) => Value::Number(number),
            None if self.mark_not_finite => {
                let text = match value {
                    f64::INFINITY => "inf",
                    f64::NEG_INFINITY => "-inf",
                    _ => "NaN",
                };
                Value::String(text.to_owned())
            }
            None => Value::Null,
        }
    }

    fn number_or_null(&self, value: Option<f64>) -> Value {
        value.map_or(Value::Null, |value| self.number(value))
    }

    fn setting(&self, setting: &Setting) -> Value {
        match setting {
            Setting::Number(value) => self.number(*value),
            Setting::Curve(curve) => Value::Object(self.curve(curve)),
        }
    }

    fn setting_or_null(&self, setting: Option<&Setting>) -> Value {
        setting.map_or(Value::Null, |setting| self.setting(setting))
    }

    fn curve(&self, curve: &Curve) -> Map<String, Value> {
        let mut json = curve.other_fields.clone();
        put(&mut json, "input", input(&curve.input));
        match &curve.form {
            CurveForm::Points { points, repeat } => {
                put(&mut json, "points", list(self, points, point));
                put(&mut json, "repeat", (*repeat).into());
            }
            CurveForm::Terraces(terraces) => {
                put(&mut json, "terraces", self.terraces(terraces))
            }
        }
        json
    }

    fn terraces(&self, terraces: &Terraces) -> Value {
        let mut json = terraces.other_fields.clone();
        put(
            &mut json,
            "step_height",
            self.setting(&terraces.step_height),
        );
        put(&mut json, "sharpness", self.setting(&terraces.sharpness));
        Value::Object(json)
    }
}

/// Puts `value` at `key` of `json`, over any field kept there.
fn put(json: &mut Map<String, Value>, key: &str, value: Value) {
    json.insert(key.to_owned(), value);
}

/// Returns `items` as a JSON array, each written by `write`.
fn list<T>(w: &Writer, items: &[T], write: impl Fn(&Writer, &T) -> Value) -> Value {
    Value::Array(items.iter().map(|item| write(w, item)).collect())
}

fn point(w: &Writer, point: &CurvePoint) -> Value {
    let mut json = point.other_fields.clone();
    put(&mut json, "input", w.number(point.input));
    put(&mut json, "value", w.setting(&point.value));
    Value::Object(json)
}

fn input(input: &Input) -> Value {
    match input {
        Input::Key(key) => key.to_string().into(),
        Input::BuiltIn(input) => input.name().into(),
        Input::Cue(reading) => {
            let mut json = reading.other_fields.clone();
            put(&mut json, "cue", reading.cue.to_string().into());
            put(&mut json, "reading", reading.reading.name().into());
            Value::Object(json)
        }
    }
}

fn style(style: Style) -> Value {
    match style {
        Style::Fbm => "fbm",
        Style::Ridged => "ridged",
        Style::Billow => "billow",
    }
    .into()
}

fn rectangle(rectangle: &Rectangle) -> Value {
    let column = |position: &ColumnPosition| {
        let mut json = position.other_fields.clone();
        put(&mut json, "x", position.x.into());
        put(&mut json, "z", position.z.into());
        Value::Object(json)
    };
    let mut json = rectangle.other_fields.clone();
    put(&mut json, "from", column(&rectangle.from));
    put(&mut json, "to", column(&rectangle.to));
    Value::Object(json)
}

fn water(w: &Writer, water: &Water) -> Value {
    let mut json = water.other_fields.clone();
    put(&mut json, "enabled", water.enabled.into());
    put(&mut json, "material", water.material.into());
    put(&mut json, "river_start", w.number(water.river_start));
    put(&mut json, "river_width", w.number(water.river_width));
    put(&mut json, "width_exponent", w.number(water.width_exponent));
    put(&mut json, "river_depth", w.number(water.river_depth));
    put(&mut json, "depth_exponent", w.number(water.depth_exponent));
    put(&mut json, "min_width", w.number(water.min_width));
    put(&mut json, "max_width", w.number(water.max_width));
    put(&mut json, "freeboard", w.number(water.freeboard));
    put(&mut json, "smoothing", water.smoothing.into());
    put(&mut json, "meander", w.number(water.meander));
    put(&mut json, "meander_length", w.number(water.meander_length));
    put(
        &mut json,
        "min_meander_length",
        w.number(water.min_meander_length),
    );
    put(&mut json, "meander_slope", w.number(water.meander_slope));
    put(&mut json, "lake_min_depth", w.number(water.lake_min_depth));
    put(&mut json, "lake_min_area", w.number(water.lake_min_area));
    Value::Object(json)
}

fn noise_field(w: &Writer, field: &NoiseField) -> Value {
    let mut json = field.other_fields.clone();
    put(&mut json, "key", field.key.to_string().into());
    put(&mut json, "name", field.name.clone().into());
    put(&mut json, "seed", field.seed.into());
    put(&mut json, "style", style(field.style));
    put(&mut json, "feature_size", w.number(field.feature_size));
    put(&mut json, "octaves", field.octaves.into());
    put(&mut json, "roughness", w.setting(&field.roughness));
    put(&mut json, "lacunarity", w.number(field.lacunarity));
    put(
        &mut json,
        "valley_smoothing",
        w.setting(&field.valley_smoothing),
    );
    put(
        &mut json,
        "slope_smoothing",
        w.setting(&field.slope_smoothing),
    );
    put(&mut json, "warp_strength", w.setting(&field.warp_strength));
    put(&mut json, "warp_size", w.number(field.warp_size));
    put(&mut json, "warp_octaves", field.warp_octaves.into());
    put(&mut json, "steerings", list(w, &field.steerings, steering));
    Value::Object(json)
}

fn steering(w: &Writer, steering: &FieldSteering) -> Value {
    let mut json = steering.other_fields.clone();
    put(&mut json, "cue", steering.cue.to_string().into());
    put(&mut json, "target", w.setting(&steering.target));
    put(&mut json, "strength", w.setting(&steering.strength));
    Value::Object(json)
}

fn painted_map(w: &Writer, map: &PaintedMap) -> Value {
    let mut json = map.other_fields.clone();
    put(&mut json, "key", map.key.to_string().into());
    put(&mut json, "name", map.name.clone().into());
    put(&mut json, "enabled", map.enabled.into());
    match &map.kind {
        PaintedMapKind::Values => put(&mut json, "kind", "values".into()),
        PaintedMapKind::Cues(cues) => {
            put(&mut json, "kind", "cues".into());
            put(&mut json, "seed", cues.seed.into());
            put(&mut json, "edge_softness", w.number(cues.edge_softness));
            put(&mut json, "wobble_strength", w.number(cues.wobble_strength));
            put(&mut json, "wobble_size", w.number(cues.wobble_size));
            let outside = cues
                .outside
                .map_or(Value::Null, |key| key.to_string().into());
            put(&mut json, "outside", outside);
            put(&mut json, "cues", list(w, &cues.cues, map_cue));
        }
    }
    Value::Object(json)
}

fn map_cue(_: &Writer, cue: &MapCue) -> Value {
    let mut json = cue.other_fields.clone();
    put(&mut json, "key", cue.key.to_string().into());
    put(&mut json, "name", cue.name.clone().into());
    put(&mut json, "colour", cue.colour.to_vec().into());
    put(&mut json, "slot", cue.slot.into());
    Value::Object(json)
}

fn stack_entry(w: &Writer, entry: &StackEntry) -> Value {
    let mut json = entry.other_fields.clone();
    put(&mut json, "key", entry.key.to_string().into());
    put(&mut json, "name", entry.name.clone().into());
    put(&mut json, "enabled", entry.enabled.into());
    match &entry.kind {
        StackEntryKind::NoiseLayer(layer) => {
            put(&mut json, "entry", "noise_layer".into());
            noise_layer(w, layer, &mut json);
        }
        StackEntryKind::ErosionStep(step) => {
            put(&mut json, "entry", "erosion_step".into());
            erosion_step(w, step, &mut json);
        }
    }
    Value::Object(json)
}

fn noise_layer(w: &Writer, layer: &NoiseLayer, json: &mut Map<String, Value>) {
    put(json, "height", w.setting(&layer.height));
    let blend = match layer.blend {
        Blend::Add => "add",
        Blend::Max => "max",
        Blend::Min => "min",
        Blend::Replace => "replace",
    };
    put(json, "blend", blend.into());
    put(json, "smoothness", w.setting(&layer.smoothness));
    put(json, "opacity", w.setting(&layer.opacity));
}

fn erosion_step(w: &Writer, step: &ErosionStep, json: &mut Map<String, Value>) {
    put(json, "seed", step.seed.into());
    put(json, "stream_power", stream_power(w, &step.stream_power));
    put(json, "gully_filter", gully_filter(w, &step.gully_filter));
}

fn stream_power(w: &Writer, power: &StreamPower) -> Value {
    let mut json = power.other_fields.clone();
    put(&mut json, "enabled", power.enabled.into());
    put(&mut json, "node_spacing", w.number(power.node_spacing));
    put(&mut json, "erodibility", w.setting(&power.erodibility));
    put(&mut json, "area_exponent", w.number(power.area_exponent));
    put(&mut json, "time_step", w.number(power.time_step));
    put(&mut json, "steps", power.steps.into());
    put(&mut json, "diffusivity", w.number(power.diffusivity));
    put(&mut json, "uplift", w.number(power.uplift));
    Value::Object(json)
}

fn gully_filter(w: &Writer, filter: &GullyFilter) -> Value {
    let mut json = filter.other_fields.clone();
    put(&mut json, "enabled", filter.enabled.into());
    put(&mut json, "gully_size", w.number(filter.gully_size));
    put(&mut json, "octaves", filter.octaves.into());
    put(&mut json, "lacunarity", w.number(filter.lacunarity));
    put(&mut json, "gain", w.number(filter.gain));
    put(&mut json, "strength", w.setting(&filter.strength));
    put(&mut json, "weight", w.setting(&filter.weight));
    put(&mut json, "detail", w.setting(&filter.detail));
    put(&mut json, "slope_weight", w.number(filter.slope_weight));
    put(&mut json, "slopes", pair(w, &filter.slopes));
    put(&mut json, "fade_amount", w.number(filter.fade_amount));
    put(
        &mut json,
        "crest_sharpness",
        w.number(filter.crest_sharpness),
    );
    put(&mut json, "fade_heights", pair(w, &filter.fade_heights));
    put(&mut json, "jitter", w.number(filter.jitter));
    put(&mut json, "wall_softness", w.number(filter.wall_softness));
    Value::Object(json)
}

fn pair(w: &Writer, pair: &Pair) -> Value {
    let mut json = pair.other_fields.clone();
    put(&mut json, "from", w.number(pair.from));
    put(&mut json, "to", w.number(pair.to));
    Value::Object(json)
}

fn soil_layer(w: &Writer, layer: &SoilLayer) -> Value {
    let mut json = layer.other_fields.clone();
    put(&mut json, "key", layer.key.to_string().into());
    put(&mut json, "name", layer.name.clone().into());
    put(&mut json, "enabled", layer.enabled.into());
    put(&mut json, "material", layer.material.into());
    put(&mut json, "thickness", w.setting(&layer.thickness));
    Value::Object(json)
}

fn material_rule(w: &Writer, rule: &MaterialRule) -> Value {
    let mut json = rule.other_fields.clone();
    put(&mut json, "key", rule.key.to_string().into());
    put(&mut json, "name", rule.name.clone().into());
    put(&mut json, "enabled", rule.enabled.into());
    put(&mut json, "material", rule.material.into());
    put(
        &mut json,
        "conditions",
        list(w, &rule.conditions, condition),
    );
    Value::Object(json)
}

fn condition(w: &Writer, condition: &Condition) -> Value {
    let mut json = condition.other_fields.clone();
    match &condition.kind {
        ConditionKind::Range {
            input: of,
            from,
            to,
        } => {
            put(&mut json, "condition", "range".into());
            put(&mut json, "input", input(of));
            put(&mut json, "from", w.setting_or_null(from.as_ref()));
            put(&mut json, "to", w.setting_or_null(to.as_ref()));
        }
        ConditionKind::SoilLayers { soil_layers, base } => {
            put(&mut json, "condition", "soil_layers".into());
            let keys = soil_layers.iter().map(|key| key.to_string().into());
            put(&mut json, "soil_layers", Value::Array(keys.collect()));
            put(&mut json, "base", (*base).into());
        }
        ConditionKind::NearestWater { water } => {
            put(&mut json, "condition", "nearest_water".into());
            let kinds = water.iter().map(|kind| {
                match kind {
                    WaterKind::Sea => "sea",
                    WaterKind::Lake => "lake",
                    WaterKind::River => "river",
                }
                .into()
            });
            put(&mut json, "water", Value::Array(kinds.collect()));
        }
        ConditionKind::Chance { chance } => {
            put(&mut json, "condition", "chance".into());
            put(&mut json, "chance", w.setting(chance));
        }
    }
    Value::Object(json)
}

fn cave_carver(w: &Writer, carver: &CaveCarver) -> Value {
    let mut json = carver.other_fields.clone();
    put(&mut json, "key", carver.key.to_string().into());
    put(&mut json, "name", carver.name.clone().into());
    put(&mut json, "enabled", carver.enabled.into());
    match &carver.shape {
        CaveShape::Rooms {
            style: of,
            openness,
        } => {
            put(&mut json, "shape", "rooms".into());
            put(&mut json, "style", style(*of));
            put(&mut json, "openness", w.setting(openness));
        }
        CaveShape::Tunnels { width } => {
            put(&mut json, "shape", "tunnels".into());
            put(&mut json, "width", w.setting(width));
        }
        CaveShape::Fissures { width } => {
            put(&mut json, "shape", "fissures".into());
            put(&mut json, "width", w.setting(width));
        }
    }
    put(&mut json, "seed", carver.seed.into());
    put(&mut json, "feature_size", w.number(carver.feature_size));
    put(
        &mut json,
        "vertical_stretch",
        w.number(carver.vertical_stretch),
    );
    put(&mut json, "octaves", carver.octaves.into());
    put(&mut json, "roughness", w.number(carver.roughness));
    put(&mut json, "lacunarity", w.number(carver.lacunarity));
    put(&mut json, "warp_strength", w.number(carver.warp_strength));
    put(&mut json, "warp_size", w.number(carver.warp_size));
    put(&mut json, "warp_octaves", carver.warp_octaves.into());
    Value::Object(json)
}

fn water_guide(w: &Writer, guide: &WaterGuide) -> Value {
    let mut json = guide.other_fields.clone();
    put(&mut json, "key", guide.key.to_string().into());
    put(&mut json, "name", guide.name.clone().into());
    put(&mut json, "enabled", guide.enabled.into());
    match &guide.kind {
        WaterGuideKind::Source { position: at, area } => {
            put(&mut json, "guide", "source".into());
            put(&mut json, "position", position(w, at));
            put(&mut json, "area", w.number(*area));
        }
        WaterGuideKind::Path {
            points,
            width,
            depth,
            flow,
        } => {
            put(&mut json, "guide", "path".into());
            put(&mut json, "points", list(w, points, position));
            put(&mut json, "width", w.number(*width));
            put(&mut json, "depth", w.number(*depth));
            put(&mut json, "flow", w.number(*flow));
        }
        WaterGuideKind::Lake {
            outline,
            depth,
            level,
        } => {
            put(&mut json, "guide", "lake".into());
            put(&mut json, "outline", list(w, outline, position));
            put(&mut json, "depth", w.number(*depth));
            put(&mut json, "level", w.number_or_null(*level));
        }
    }
    Value::Object(json)
}

fn position(w: &Writer, position: &Position) -> Value {
    let mut json = position.other_fields.clone();
    put(&mut json, "x", w.number(position.x));
    put(&mut json, "z", w.number(position.z));
    Value::Object(json)
}
