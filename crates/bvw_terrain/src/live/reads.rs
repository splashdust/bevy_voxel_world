//! Settings that affect voxels
//!
//! This module compares the settings used to generate voxels so an edit that
//! leaves every voxel unchanged can reuse existing work.

use std::collections::BTreeSet;

use bvw_terrain_core::curve::{CurveForm, Input, Setting};
use bvw_terrain_core::settings::{
    CaveShape, ConditionKind, GullyFilter, NoiseField, PaintedMapKind, Pair,
    StackEntryKind, StreamPower, TerrainSettings, Water,
};
use serde_json::Map;
use uuid::Uuid;

/// Returns whether `old` and `new` give the same voxels as far as their
/// differences go: they differ in nothing but names, the order of the noise
/// fields, the cave carvers or the painted maps, and the settings of
/// disabled items and of noise fields that nothing enabled follows.
///
/// It errs toward a change: anything else that differs, unknown fields
/// included, counts. Numbers compare bit for bit, so −0 is not 0.
pub(crate) fn same(old: &TerrainSettings, new: &TerrainSettings) -> bool {
    let [old, new] = [old, new].map(read);
    old.algorithm_version == new.algorithm_version && old.to_bytes() == new.to_bytes()
}

/// Returns what of `settings` the voxels read: the settings with every name
/// blank, every disabled item and every noise field nothing enabled follows
/// left out, the noise fields, the cave carvers and the painted maps in the
/// order of their keys, and a disabled part of an item, such as an erosion
/// step's stream power or the water, blank.
fn read(settings: &TerrainSettings) -> TerrainSettings {
    let followed = followed(settings);
    let mut read = settings.clone();

    read.noise_fields
        .retain(|field| followed.contains(&field.key));
    read.noise_fields.sort_by_key(|field| field.key);
    for field in &mut read.noise_fields {
        field.name.clear();
    }

    read.painted_maps.retain(|map| map.enabled);
    read.painted_maps.sort_by_key(|map| map.key);
    for map in &mut read.painted_maps {
        map.name.clear();
        if let PaintedMapKind::Cues(cues) = &mut map.kind {
            // What the readings are worked out from, which they're worked
            // out again for apart: see `LiveColumns::set`.
            cues.edge_softness = 0.0;
            cues.outside = None;
            for cue in &mut cues.cues {
                cue.name.clear();
                cue.slot = 0;
            }
        }
    }

    read.stack.retain(|entry| entry.enabled);
    for entry in &mut read.stack {
        entry.name.clear();
        if let StackEntryKind::ErosionStep(step) = &mut entry.kind {
            if !step.stream_power.enabled {
                step.stream_power = blank_stream_power();
            }
            if !step.gully_filter.enabled {
                step.gully_filter = blank_gully_filter();
            }
        }
    }

    read.soil_layers.retain(|layer| layer.enabled);
    for layer in &mut read.soil_layers {
        layer.name.clear();
    }
    read.material_rules.retain(|rule| rule.enabled);
    for rule in &mut read.material_rules {
        rule.name.clear();
    }
    read.cave_carvers.retain(|carver| carver.enabled);
    read.cave_carvers.sort_by_key(|carver| carver.key);
    for carver in &mut read.cave_carvers {
        carver.name.clear();
    }
    read.water_guides.retain(|guide| guide.enabled);
    for guide in &mut read.water_guides {
        guide.name.clear();
    }
    if !read.water.enabled {
        read.water = blank_water();
    }
    read
}

/// Returns the keys of the noise fields that something enabled follows,
/// directly, through a curve at any depth, or through another followed
/// noise field.
fn followed(settings: &TerrainSettings) -> BTreeSet<Uuid> {
    let mut keys = Vec::new();
    for entry in settings.stack.iter().filter(|entry| entry.enabled) {
        match &entry.kind {
            StackEntryKind::NoiseLayer(layer) => {
                for setting in [&layer.height, &layer.smoothness, &layer.opacity] {
                    keys_of(setting, &mut keys);
                }
            }
            StackEntryKind::ErosionStep(step) => {
                if step.stream_power.enabled {
                    keys_of(&step.stream_power.erodibility, &mut keys);
                }
                let gullies = &step.gully_filter;
                if gullies.enabled {
                    for setting in [&gullies.strength, &gullies.weight, &gullies.detail] {
                        keys_of(setting, &mut keys);
                    }
                }
            }
        }
    }
    for layer in settings.soil_layers.iter().filter(|layer| layer.enabled) {
        keys_of(&layer.thickness, &mut keys);
    }
    for rule in settings.material_rules.iter().filter(|rule| rule.enabled) {
        for condition in &rule.conditions {
            match &condition.kind {
                ConditionKind::Range { input, from, to } => {
                    key_of(input, &mut keys);
                    for end in [from, to].into_iter().flatten() {
                        keys_of(end, &mut keys);
                    }
                }
                ConditionKind::Chance { chance } => keys_of(chance, &mut keys),
                ConditionKind::SoilLayers { .. } | ConditionKind::NearestWater { .. } => {
                }
            }
        }
    }
    for carver in settings.cave_carvers.iter().filter(|carver| carver.enabled) {
        match &carver.shape {
            CaveShape::Rooms { openness, .. } => keys_of(openness, &mut keys),
            CaveShape::Tunnels { width } | CaveShape::Fissures { width } => {
                keys_of(width, &mut keys);
            }
        }
    }

    // Each noise field followed follows the ones its own settings name.
    let mut followed = BTreeSet::new();
    while let Some(key) = keys.pop() {
        if !followed.insert(key) {
            continue;
        }
        if let Some(field) = settings.noise_fields.iter().find(|field| field.key == key) {
            field_keys(field, &mut keys);
        }
    }
    followed
}

/// Adds the keys every setting of `field` follows to `keys`.
fn field_keys(field: &NoiseField, keys: &mut Vec<Uuid>) {
    for setting in [
        &field.roughness,
        &field.valley_smoothing,
        &field.slope_smoothing,
        &field.warp_strength,
    ] {
        keys_of(setting, keys);
    }
    for steering in &field.steerings {
        keys_of(&steering.target, keys);
        keys_of(&steering.strength, keys);
    }
}

/// Adds the key of every curve's input in `setting`, at any depth, to
/// `keys`.
fn keys_of(setting: &Setting, keys: &mut Vec<Uuid>) {
    let Setting::Curve(curve) = setting else {
        return;
    };
    key_of(&curve.input, keys);
    match &curve.form {
        CurveForm::Points { points, .. } => {
            for point in points {
                keys_of(&point.value, keys);
            }
        }
        CurveForm::Terraces(terraces) => {
            keys_of(&terraces.step_height, keys);
            keys_of(&terraces.sharpness, keys);
        }
    }
}

/// Adds the key `input` names, if it names one, to `keys`.
fn key_of(input: &Input, keys: &mut Vec<Uuid>) {
    if let Input::Key(key) = input {
        keys.push(*key);
    }
}

/// A disabled stream power, all of whose settings are 0.
fn blank_stream_power() -> StreamPower {
    StreamPower {
        enabled: false,
        node_spacing: 0.0,
        erodibility: Setting::Number(0.0),
        area_exponent: 0.0,
        time_step: 0.0,
        steps: 0,
        diffusivity: 0.0,
        uplift: 0.0,
        other_fields: Map::new(),
    }
}

/// A disabled gully filter, all of whose settings are 0.
fn blank_gully_filter() -> GullyFilter {
    let pair = || Pair {
        from: 0.0,
        to: 0.0,
        other_fields: Map::new(),
    };
    GullyFilter {
        enabled: false,
        gully_size: 0.0,
        octaves: 0,
        lacunarity: 0.0,
        gain: 0.0,
        strength: Setting::Number(0.0),
        weight: Setting::Number(0.0),
        detail: Setting::Number(0.0),
        slope_weight: 0.0,
        slopes: pair(),
        fade_amount: 0.0,
        crest_sharpness: 0.0,
        fade_heights: pair(),
        jitter: 0.0,
        wall_softness: 0.0,
        other_fields: Map::new(),
    }
}

/// Disabled water, all of whose settings are 0.
fn blank_water() -> Water {
    Water {
        enabled: false,
        material: 0,
        river_start: 0.0,
        river_width: 0.0,
        width_exponent: 0.0,
        river_depth: 0.0,
        depth_exponent: 0.0,
        min_width: 0.0,
        max_width: 0.0,
        freeboard: 0.0,
        smoothing: 0,
        meander: 0.0,
        meander_length: 0.0,
        min_meander_length: 0.0,
        meander_slope: 0.0,
        lake_min_depth: 0.0,
        lake_min_area: 0.0,
        other_fields: Map::new(),
    }
}
