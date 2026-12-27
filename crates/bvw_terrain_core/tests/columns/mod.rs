//! The columns a set of settings is golden at, which the surface's and the
//! materials' per-column fixtures share.

#![allow(dead_code)]

use bvw_terrain_core::settings::{StackEntryKind, TerrainSettings};
use bvw_terrain_core::{Input, Setting};
use uuid::Uuid;

/// Returns the columns a set of settings is golden at: the origin and
/// negative coordinates, chunk borders, the first and the last octave's
/// lattice corners and half-way points nearest the origin of each field
/// the stack follows, columns across the rectangle's edges and corners,
/// and columns far out toward the `i32` limits.
pub fn golden_columns(settings: &TerrainSettings) -> Vec<(String, [i32; 2])> {
    let from = [settings.rectangle.from.x, settings.rectangle.from.z];
    let to = [settings.rectangle.to.x, settings.rectangle.to.z];
    let within = |c: i64| c.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let mut columns: Vec<(String, [i32; 2])> = [
        [0, 0],
        [-1, -1],
        [-1, 0],
        [0, -1],
        [-37, -1500],
        [31, 31],
        [32, 32],
        [-32, -33],
        [-33, 32],
        [63, -64],
        [-1999, 1777],
        [i32::MAX, i32::MAX],
        [i32::MIN, i32::MIN],
        [i32::MAX, i32::MIN],
        [2_000_000_000, -1_999_999_999],
        [-2_147_482_999, 2_147_483_647],
        [2_147_483_099, -100_000],
        [within(from[0]), within(from[1])],
        [within(from[0]) + 7, 0],
        [within(to[0] - 1), within(to[1] - 1)],
        [within(to[0] - 30), 5],
        [0, within(from[1]) + 31],
    ]
    .into_iter()
    .map(|column| (format!("{column:?}"), column))
    .collect();
    let fields = bvw_terrain_core::noise::NoiseFields::new(settings);
    let mut followed = Vec::new();
    for entry in &settings.stack {
        if let StackEntryKind::NoiseLayer(layer) = &entry.kind {
            for setting in [&layer.height, &layer.opacity, &layer.smoothness] {
                for key in noise_keys(setting) {
                    if !followed.contains(&key) {
                        followed.push(key);
                    }
                }
            }
        }
    }
    for key in followed {
        let Some(octaves) = fields.octaves(key) else {
            continue;
        };
        let octaves: Vec<_> = octaves.collect();
        for (which, octave) in
            [("first", octaves[0]), ("last", octaves[octaves.len() - 1])]
        {
            for (point, step) in [("corner", 0.0), ("half-way point", 0.5)] {
                let along = octave
                    .offset
                    .map(|offset| (offset.ceil() + step - offset) * octave.wavelength);
                let [c, s] = octave.rotation;
                let p = [c * along[0] + s * along[1], -s * along[0] + c * along[1]];
                let column = p.map(|p| p.floor() as i32);
                columns.push((
                    format!("{key}'s {which} octave's {point} {column:?}"),
                    column,
                ));
            }
        }
    }
    columns
}

/// Returns the keys `setting`'s curves follow, in order.
fn noise_keys(setting: &Setting) -> Vec<Uuid> {
    let mut keys = Vec::new();
    let Setting::Curve(curve) = setting else {
        return keys;
    };
    if let Input::Key(key) = curve.input {
        keys.push(key);
    }
    match &curve.form {
        bvw_terrain_core::CurveForm::Points { points, .. } => {
            for point in points {
                keys.extend(noise_keys(&point.value));
            }
        }
        bvw_terrain_core::CurveForm::Terraces(terraces) => {
            keys.extend(noise_keys(&terraces.step_height));
            keys.extend(noise_keys(&terraces.sharpness));
        }
    }
    keys
}
