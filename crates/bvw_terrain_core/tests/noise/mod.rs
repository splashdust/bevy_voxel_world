//! Noise fields built for tests: plain ones to vary, and the fixture's.

#![allow(dead_code)]

use bvw_terrain_core::noise::NoiseFields;
use bvw_terrain_core::settings::{NoiseField, Style};
use bvw_terrain_core::{Curve, CurveForm, CurvePoint, Input, Setting};
use serde_json::Map;
use uuid::Uuid;

use crate::common;

/// Returns the key numbered `number`.
pub fn key(number: u128) -> Uuid {
    Uuid::from_u128(number)
}

/// Returns a plain field of `style`: 4 octaves from a feature size of 64,
/// roughness 0.5, lacunarity 2, no smoothing and no warp.
pub fn field(number: u128, seed: u32, style: Style) -> NoiseField {
    NoiseField {
        key: key(number),
        name: format!("Field {number}"),
        seed,
        style,
        feature_size: 64.0,
        octaves: 4,
        roughness: 0.5.into(),
        lacunarity: 2.0,
        valley_smoothing: 0.0.into(),
        slope_smoothing: 0.0.into(),
        warp_strength: 0.0.into(),
        warp_size: 50.0,
        warp_octaves: 2,
        steerings: Vec::new(),
        other_fields: Map::new(),
    }
}

/// Returns the noise fields `list` under the fixture's terrain seed.
pub fn fields(list: Vec<NoiseField>) -> NoiseFields {
    let mut settings = common::settings();
    settings.noise_fields = list;
    NoiseFields::new(&settings)
}

/// Returns a points curve over the field `key` through `pairs`.
pub fn over(key: Uuid, pairs: &[(f64, f64)]) -> Setting {
    Setting::from(Curve {
        input: Input::Key(key),
        form: CurveForm::Points {
            points: pairs
                .iter()
                .map(|&(input, value)| CurvePoint {
                    input,
                    value: value.into(),
                    other_fields: Map::new(),
                })
                .collect(),
            repeat: false,
        },
        other_fields: Map::new(),
    })
}

/// The fixture's noise fields, with the fixture's settings.
pub fn fixture() -> (NoiseFields, Vec<NoiseField>) {
    let settings = common::settings();
    (NoiseFields::new(&settings), settings.noise_fields.clone())
}

/// Returns `field`'s variants with every style, smoothing and warp, each
/// keyed from `number` up, and following `followed` where a setting
/// follows a field.
pub fn variants(number: u128, followed: Uuid) -> Vec<NoiseField> {
    let mut list = Vec::new();
    let mut next = number;
    for style in [Style::Fbm, Style::Ridged, Style::Billow] {
        for (valley, slope, warp) in [
            (0.0, 0.0, 0.0),
            (0.8, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (0.0, 0.0, 40.0),
            (0.5, 1.5, 25.0),
        ] {
            let mut f = field(next, next as u32, style);
            f.feature_size = 80.0;
            f.octaves = 5;
            f.valley_smoothing = valley.into();
            f.slope_smoothing = slope.into();
            f.warp_strength = warp.into();
            f.warp_size = 60.0;
            list.push(f);
            next += 1;
        }
    }
    // Settings that follow another field.
    let mut f = field(next, 7, Style::Fbm);
    f.roughness = over(followed, &[(-0.5, 0.3), (0.5, 0.7)]);
    f.valley_smoothing = over(followed, &[(-1.0, 0.0), (1.0, 1.0)]);
    f.slope_smoothing = over(followed, &[(-1.0, 0.5), (1.0, 3.0)]);
    f.warp_strength = over(followed, &[(-1.0, 10.0), (1.0, 50.0)]);
    list.push(f);
    list
}
