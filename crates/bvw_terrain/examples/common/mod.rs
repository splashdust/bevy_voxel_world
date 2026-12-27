//! Terrain settings shared by the examples
//!
//! This module builds the same layers and cave carvers for live terrain,
//! precomputed terrain and terrain loaded from a world file.

use bvw_terrain::settings::{
    Blend, CaveCarver, CaveShape, NoiseLayer, SoilLayer, StackEntry, StackEntryKind,
    Style,
};
use bvw_terrain::{BuiltInInput, Curve, CurveForm, CurvePoint, Input, Setting};
use serde_json::Map;
use uuid::Uuid;

use super::{DIRT, GRASS, SNOW};

/// Returns warped rooms, tunnels that widen inland and fissures that
/// stay below the surface.
pub(super) fn cave_carvers(continents: Uuid) -> Vec<CaveCarver> {
    let carver =
        |number: u128, name: &str, shape, feature_size, vertical_stretch| CaveCarver {
            key: Uuid::from_u128(number),
            name: name.into(),
            enabled: true,
            shape,
            seed: number as u32,
            feature_size,
            vertical_stretch,
            octaves: 1,
            roughness: 0.5,
            lacunarity: 2.0,
            warp_strength: 0.0,
            warp_size: 32.0,
            warp_octaves: 1,
            other_fields: Map::new(),
        };
    let depth = |pairs: &[(f64, f64)]| curve(Input::BuiltIn(BuiltInInput::Depth), pairs);
    let mut caverns = carver(
        40,
        "Caverns",
        CaveShape::Rooms {
            style: Style::Fbm,
            openness: depth(&[(0.0, 0.0), (16.0, 0.35), (112.0, 0.35), (128.0, 0.0)]),
        },
        96.0,
        0.67,
    );
    caverns.octaves = 2;
    caverns.warp_strength = 8.0;
    let inland = over(continents, &[(-0.2, 0.0), (0.1, 3.0)]);
    let point = |input, value| CurvePoint {
        input,
        value,
        other_fields: Map::new(),
    };
    let tunnel_width = Setting::from(Curve {
        input: Input::BuiltIn(BuiltInInput::Depth),
        form: CurveForm::Points {
            points: vec![
                point(0.0, inland.clone()),
                point(112.0, inland),
                point(128.0, 0.0.into()),
            ],
            repeat: false,
        },
        other_fields: Map::new(),
    });
    let tunnels = carver(
        41,
        "Tunnels",
        CaveShape::Tunnels {
            width: tunnel_width,
        },
        48.0,
        0.67,
    );
    let fissures = carver(
        42,
        "Fissures",
        CaveShape::Fissures {
            width: depth(&[(24.0, 0.0), (40.0, 2.0), (96.0, 2.0), (128.0, 0.0)]),
        },
        64.0,
        3.0,
    );
    vec![caverns, tunnels, fissures]
}

/// Returns soil layers whose thickness follows height, slope and the
/// continents field.
pub(super) fn soil_layers(continents: Uuid) -> Vec<SoilLayer> {
    let soil_layer = |number: u128, name: &str, material, thickness| SoilLayer {
        key: Uuid::from_u128(number),
        name: name.into(),
        enabled: true,
        material,
        thickness,
        other_fields: Map::new(),
    };
    vec![
        soil_layer(
            20,
            "Snow",
            SNOW,
            curve(
                Input::BuiltIn(BuiltInInput::SurfaceHeight),
                &[(140.0, 0.0), (180.0, 2.0)],
            ),
        ),
        soil_layer(
            21,
            "Topsoil",
            GRASS,
            curve(
                Input::BuiltIn(BuiltInInput::Slope),
                &[(0.0, 3.0), (35.0, 2.0), (50.0, 0.0)],
            ),
        ),
        soil_layer(
            22,
            "Subsoil",
            DIRT,
            over(continents, &[(-1.0, 3.0), (1.0, 6.0)]),
        ),
    ]
}

/// Builds an enabled noise layer without smoothing.
pub(super) fn layer(
    number: u128,
    name: &str,
    blend: Blend,
    height: Setting,
    opacity: Setting,
) -> StackEntry {
    StackEntry {
        key: Uuid::from_u128(number),
        name: name.into(),
        enabled: true,
        kind: StackEntryKind::NoiseLayer(NoiseLayer {
            height,
            blend,
            smoothness: 0.0.into(),
            opacity,
        }),
        other_fields: Map::new(),
    }
}

/// Returns a curve over the noise field identified by `key`.
pub(super) fn over(key: Uuid, pairs: &[(f64, f64)]) -> Setting {
    curve(Input::Key(key), pairs)
}

/// Builds a curve through the given input and value pairs.
pub(super) fn curve(input: Input, pairs: &[(f64, f64)]) -> Setting {
    Setting::from(Curve {
        input,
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
