//! Streams a lit world over a terrain built in code, from live columns.
//!
//! The terrain covers a rectangle 2,048 voxels a side, with a floor beyond
//! it. Two noise fields shape it: continents, and ridged mountains, whose
//! warp bends them. Three noise layers build its surface: the continents
//! added to the base height, the mountains raised over them where they're
//! higher, and, where the continents dip, a flat sea floor put in place of
//! the surface below. Three soil layers cover it, snow over the peaks,
//! topsoil where it isn't steep and subsoil beneath, over a base of stone,
//! and seven material rules paint strata and granite into the rock, gravel
//! into the subsoil, sand on the shores, snow on high ground and gravel on
//! cave floors, those of the bar-weight reference terrain, and stone over
//! caves, the full reference terrain's, so that a cave mouth has a roof of
//! stone rather than soil. Its three cave carvers carve warped caverns,
//! tunnels whose width follows the continents, so that their mouths open
//! on land and not in the sea, and fissures that never reach the surface.
//! The camera
//! drifts across it as in `noise_terrain_lod`, with the same LOD levels,
//! out over the floor.
//!
//! `cargo run -p bvw_terrain --example live_terrain --features precompute,light_propagation`
//!
//! Bevy's camera maths isn't the terrain's, so the example allows the float
//! maths the crate's `clippy.toml` bans: it decides no voxel.

#![allow(
    clippy::disallowed_methods,
    reason = "the camera's rotation decides no voxel"
)]

use std::sync::Arc;

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    light::CascadeShadowConfigBuilder,
    pbr::{DistanceFog, FogFalloff},
    prelude::*,
    ui::{PositionType, Val},
};
use bevy_voxel_world::custom_meshing::CHUNK_SIZE_F;
use bevy_voxel_world::prelude::*;
use bvw_terrain::settings::{
    Blend, ColumnPosition, Condition, ConditionKind, Fill, MaterialRule, NoiseField,
    Rectangle, Style, Water,
};
use bvw_terrain::{
    AlgorithmVersion, BuiltInInput, Input, MaterialEntry, MaterialTable, Terrain,
    TerrainSeed, TerrainSettings,
};
use serde_json::Map;
use uuid::Uuid;

mod common;
use common::{cave_carvers, curve, layer, over, soil_layers};

/// The material IDs of the table: stone, the terrain's base material, and
/// the soil layers' and rules' materials. Each binds to the world's
/// material index of the same number.
const STONE: u32 = 0;
const SNOW: u32 = 1;
const GRASS: u32 = 2;
const DIRT: u32 = 3;
const STRATA: u32 = 4;
const GRANITE: u32 = 5;
const GRAVEL: u32 = 6;
const SAND: u32 = 7;

/// Each material's name, and its tiles of `assets/mountain_house_texture.png`
/// on its top, sides and bottom, by its ID. The texture has no sand or
/// granite, so sand shows as pale floor planks and granite as the hearth's
/// red brick.
const MATERIALS: [(&str, [u32; 3]); 8] = [
    ("stone", [3; 3]),
    ("snow", [4; 3]),
    ("grass", [0, 1, 2]),
    ("dirt", [2; 3]),
    ("strata", [6; 3]),
    ("granite", [17; 3]),
    ("gravel", [15; 3]),
    ("sand", [16; 3]),
];

/// The number of tiles in `assets/mountain_house_texture.png`.
const TILE_COUNT: u32 = 20;

#[derive(Component)]
struct FpsText;

#[derive(Resource, Clone, Default)]
struct LiveTerrain;

impl VoxelWorldConfig for LiveTerrain {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        500
    }

    fn min_despawn_distance(&self) -> u32 {
        1
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let mut materials = MaterialTable::default();
        for (id, (name, _)) in (0..).zip(MATERIALS) {
            materials
                .insert(MaterialEntry::new(id, name))
                .expect("the table takes each material");
        }
        let (terrain, _handle) = Terrain::live(settings(), materials, |material| {
            u8::try_from(material.id()).ok()
        })
        .unwrap_or_else(|refusals| panic!("the settings are refused: {refusals:?}"));
        terrain
    }

    fn texture_index_mapper(
        &self,
    ) -> Arc<dyn Fn(Self::MaterialIndex) -> [u32; 3] + Send + Sync> {
        Arc::new(|index| {
            MATERIALS
                .get(usize::from(index))
                .map_or([3; 3], |(_, tiles)| *tiles)
        })
    }

    fn voxel_texture(&self) -> Option<(String, u32)> {
        Some(("mountain_house_texture.png".into(), TILE_COUNT))
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / CHUNK_SIZE_F).floor();
        let distance = chunk_position.as_vec3().distance(camera_chunk);
        if distance < 30.0 {
            0
        } else if distance < 70.0 {
            1
        } else if distance < 150.0 {
            2
        } else if distance < 200.0 {
            3
        } else if distance < 300.0 {
            4
        } else {
            5
        }
    }

    fn attach_chunks_to_root(&self) -> bool {
        false
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }
}

/// The terrain's settings, built in code.
fn settings() -> TerrainSettings {
    let continents = NoiseField {
        key: Uuid::from_u128(1),
        name: "Continents".into(),
        seed: 1,
        style: Style::Fbm,
        feature_size: 1_200.0,
        octaves: 5,
        roughness: 0.5.into(),
        lacunarity: 2.0,
        valley_smoothing: 0.3.into(),
        slope_smoothing: 0.0.into(),
        warp_strength: 0.0.into(),
        warp_size: 400.0,
        warp_octaves: 2,
        steerings: Vec::new(),
        other_fields: Map::new(),
    };
    let mountains = NoiseField {
        key: Uuid::from_u128(2),
        name: "Mountains".into(),
        seed: 2,
        style: Style::Ridged,
        feature_size: 500.0,
        octaves: 5,
        roughness: 0.55.into(),
        lacunarity: 2.1,
        valley_smoothing: 0.0.into(),
        slope_smoothing: 0.0.into(),
        warp_strength: 120.0.into(),
        warp_size: 600.0,
        warp_octaves: 3,
        steerings: Vec::new(),
        other_fields: Map::new(),
    };
    let (continents_key, mountains_key) = (continents.key, mountains.key);
    let stack = vec![
        layer(
            10,
            "Continents",
            Blend::Add,
            over(continents.key, &[(-1.0, -50.0), (0.0, 10.0), (1.0, 60.0)]),
            1.0.into(),
        ),
        layer(
            11,
            "Mountains",
            Blend::Max,
            over(mountains.key, &[(0.0, -20.0), (0.6, 40.0), (1.0, 160.0)]),
            over(continents.key, &[(-0.1, 0.0), (0.3, 1.0)]),
        ),
        layer(
            12,
            "Sea floor",
            Blend::Replace,
            (-30.0).into(),
            over(continents.key, &[(-0.5, 1.0), (-0.3, 0.0)]),
        ),
    ];
    let corner = |x, z| ColumnPosition {
        x,
        z,
        other_fields: Map::new(),
    };
    TerrainSettings {
        algorithm_version: AlgorithmVersion::LATEST,
        base_height: 10.0,
        base_material: STONE,
        seed: TerrainSeed(0x5eed_1234_abcd_0001),
        sea_level: 0.0,
        rectangle: Rectangle {
            from: corner(-1_024, -1_024),
            to: corner(1_024, 1_024),
            other_fields: Map::new(),
        },
        fill: Fill::Floor,
        fill_height: -30.0,
        fill_margin: 128.0,
        water: no_water(),
        noise_fields: vec![continents, mountains],
        painted_maps: Vec::new(),
        stack,
        soil_layers: soil_layers(continents_key),
        material_rules: material_rules(continents_key, mountains_key),
        cave_carvers: cave_carvers(continents_key),
        water_guides: Vec::new(),
        other_fields: Map::new(),
    }
}

/// The bar-weight reference terrain's material rules, and the full
/// reference terrain's stone over caves, bottom first, so that a later one
/// wins: strata in the base over
/// a height range whose ends follow `continents`; granite in the base where
/// `mountains` is at least 0.4; gravel at chance 0.15 in the subsoil; beach
/// sand in the topsoil and subsoil below a height that follows
/// `continents`; snow in the topsoil above a height that follows
/// `mountains`, at a chance over the surface height; gravel on cave floors,
/// in the subsoil and the base where depth below a cave is below 1; and
/// stone in the topsoil and the subsoil where height above a cave is below
/// 3.
fn material_rules(continents: Uuid, mountains: Uuid) -> Vec<MaterialRule> {
    let rule = |number: u128, name: &str, material, conditions: Vec<ConditionKind>| {
        MaterialRule {
            key: Uuid::from_u128(number),
            name: name.into(),
            enabled: true,
            material,
            conditions: conditions
                .into_iter()
                .map(|kind| Condition {
                    kind,
                    other_fields: Map::new(),
                })
                .collect(),
            other_fields: Map::new(),
        }
    };
    let in_soil = |numbers: &[u128], base| ConditionKind::SoilLayers {
        soil_layers: numbers.iter().map(|n| Uuid::from_u128(*n)).collect(),
        base,
    };
    let height = |from, to| ConditionKind::Range {
        input: Input::BuiltIn(BuiltInInput::Height),
        from,
        to,
    };
    vec![
        rule(
            34,
            "Strata",
            STRATA,
            vec![
                in_soil(&[], true),
                height(
                    Some(over(continents, &[(-1.0, 20.0), (1.0, 60.0)])),
                    Some(over(continents, &[(-1.0, 28.0), (1.0, 68.0)])),
                ),
            ],
        ),
        rule(
            33,
            "Granite",
            GRANITE,
            vec![
                in_soil(&[], true),
                ConditionKind::Range {
                    input: Input::Key(mountains),
                    from: Some(0.4.into()),
                    to: None,
                },
            ],
        ),
        rule(
            32,
            "Gravel",
            GRAVEL,
            vec![
                in_soil(&[22], false),
                ConditionKind::Chance {
                    chance: 0.15.into(),
                },
            ],
        ),
        rule(
            31,
            "Beach sand",
            SAND,
            vec![
                in_soil(&[21, 22], false),
                height(None, Some(over(continents, &[(-1.0, 2.0), (1.0, 8.0)]))),
            ],
        ),
        rule(
            30,
            "Snow",
            SNOW,
            vec![
                in_soil(&[21], false),
                height(Some(over(mountains, &[(-1.0, 120.0), (1.0, 160.0)])), None),
                ConditionKind::Chance {
                    chance: curve(
                        Input::BuiltIn(BuiltInInput::SurfaceHeight),
                        &[(120.0, 0.1), (170.0, 0.9)],
                    ),
                },
            ],
        ),
        rule(
            29,
            "Gravel on cave floors",
            GRAVEL,
            vec![
                in_soil(&[22], true),
                ConditionKind::Range {
                    input: Input::BuiltIn(BuiltInInput::DepthBelowCave),
                    from: None,
                    to: Some(1.0.into()),
                },
            ],
        ),
        rule(
            28,
            "Stone over caves",
            STONE,
            vec![
                in_soil(&[21, 22], false),
                ConditionKind::Range {
                    input: Input::BuiltIn(BuiltInInput::HeightAboveCave),
                    from: None,
                    to: Some(3.0.into()),
                },
            ],
        ),
    ]
}

/// Disables water using a material already in the table.
fn no_water() -> Water {
    Water {
        enabled: false,
        material: STONE,
        river_start: 20_000.0,
        river_width: 16.0,
        width_exponent: 0.5,
        river_depth: 4.0,
        depth_exponent: 0.4,
        min_width: 1.0,
        max_width: 48.0,
        freeboard: 0.5,
        smoothing: 2,
        meander: 1.5,
        meander_length: 14.0,
        min_meander_length: 24.0,
        meander_slope: 0.02,
        lake_min_depth: 2.0,
        lake_min_area: 64.0,
        other_fields: Map::new(),
    }
}

fn main() {
    App::new()
        .add_plugins((
            // The workspace's assets, which hold the texture.
            DefaultPlugins.set(AssetPlugin {
                file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets").into(),
                ..default()
            }),
            FrameTimeDiagnosticsPlugin::default(),
        ))
        .add_plugins(VoxelWorldPlugin::with_config(LiveTerrain))
        .add_systems(Startup, setup)
        .add_systems(Update, (move_camera, update_fps_text))
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Camera {
            order: 0,
            ..default()
        },
        Transform::from_xyz(-200.0, 260.0, -200.0)
            .looking_at(Vec3::new(0.0, 170.0, 0.0), Vec3::Y),
        VoxelWorldCamera::<LiveTerrain>::default(),
        DistanceFog {
            color: *ClearColor::default(),
            falloff: FogFalloff::Linear {
                start: 125.0 * CHUNK_SIZE_F,
                end: 500.0 * CHUNK_SIZE_F,
            },
            ..default()
        },
    ));

    let cascade_shadow_config = CascadeShadowConfigBuilder {
        maximum_distance: 3000.0,
        first_cascade_far_bound: 200.0,
        ..default()
    }
    .build();
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0)
            .looking_at(Vec3::new(-0.15, -0.1, 0.15), Vec3::Y),
        cascade_shadow_config,
    ));

    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.98, 0.95, 0.82),
        brightness: 600.0,
        affects_lightmapped_meshes: true,
    });

    commands.spawn((
        Camera2d,
        Camera {
            order: 1,
            ..default()
        },
    ));
    commands.spawn((
        Text::new("FPS: -- (--)\nFrame: -- ms"),
        TextFont {
            font_size: FontSize::Px(18.0),
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            left: Val::Px(12.0),
            ..default()
        },
        FpsText,
    ));
}

/// Drifts the camera across the terrain and slowly turns it, as
/// `noise_terrain_lod` does.
fn move_camera(
    time: Res<Time>,
    mut cam_transform: Query<&mut Transform, With<VoxelWorldCamera<LiveTerrain>>>,
) {
    if let Ok(mut transform) = cam_transform.single_mut() {
        transform.translation.x += time.delta_secs() * 120.0;
        transform.translation.z += time.delta_secs() * 240.0;
        transform.rotate_y(time.delta_secs() * 0.01);
    }
}

fn update_fps_text(
    diagnostics: Res<DiagnosticsStore>,
    mut text_query: Query<&mut Text, With<FpsText>>,
) {
    let Some(mut text) = text_query.iter_mut().next() else {
        return;
    };
    let fps = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS);
    let line_one = match (fps.and_then(|d| d.value()), fps.and_then(|d| d.average())) {
        (Some(current), Some(average)) => {
            format!("FPS: {current:>5.1} (avg {average:>5.1})\n")
        }
        (Some(current), None) => format!("FPS: {current:>5.1} (--)\n"),
        _ => "FPS: -- (--)\n".to_string(),
    };
    let line_two = match diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.average())
    {
        Some(ms) => format!("Frame: {ms:>5.2} ms"),
        None => "Frame: -- ms".to_string(),
    };
    text.0 = format!("{line_one}{line_two}");
}
