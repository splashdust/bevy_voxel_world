//! Precomputes a terrain built in code, writes it into a world file, and
//! streams it lit from the file, as a game that keeps the terrain it
//! precomputes does.
//!
//! The settings are `precomputed_terrain`'s, over a rectangle 1,024 voxels
//! a side, with a floor beyond it: two noise fields, continents and warped
//! ridged mountains; three noise layers; three soil layers over a base of
//! stone; five material rules; and three cave carvers. The terrain
//! precompute works them out on all the machine's hardware threads,
//! printing each stage's progress. Then the example writes a world file
//! into a new directory under the system's temporary directory, with
//! `bvw_world_file`'s manifest, section and encoding pieces and its
//! directory module: the material table, the settings as their JSON part
//! with their `algorithm_version` attribute, and the precomputed columns and
//! hint bounds, stamped with the settings' section hash by
//! `PrecomputedTerrain::sections`. It prints the directory it wrote.
//!
//! The world then reads the file in the two steps, with no plugin: the
//! terrain's kind owner registered on the `WorldFileGenerator` with
//! `with_owner`, and the terrain beneath the file with `with_fallback`. The
//! terrain shows as `precomputed_terrain` shows it. The camera drifts across
//! it, and out over the floor, where the terrain's edge meets the fill.
//!
//! `cargo run -p bvw_terrain --example terrain_world_file --features precompute,light_propagation`
//!
//! It's native only: on the web, a game streams what it precomputes with
//! `Terrain::precomputed`, as it has no directory to write.
//!
//! Bevy's camera maths isn't the terrain's, so the example allows the float
//! maths the crate's `clippy.toml` bans: it decides no voxel.

#![allow(
    clippy::disallowed_methods,
    reason = "the camera's rotation decides no voxel"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::asset::io::AssetSourceBuilder;
use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    light::CascadeShadowConfigBuilder,
    pbr::{DistanceFog, FogFalloff},
    prelude::*,
    ui::{PositionType, Val},
};
use bevy_voxel_world::custom_meshing::CHUNK_SIZE_F;
use bevy_voxel_world::prelude::*;
use bevy_voxel_world::world_file::WorldFileGenerator;
use bvw_terrain::precompute::{Input as PrecomputeInput, Run};
use bvw_terrain::settings::{
    Blend, ColumnPosition, Condition, ConditionKind, Fill, MaterialRule, NoiseField,
    Rectangle, Style, Water,
};
use bvw_terrain::{
    AlgorithmVersion, BuiltInInput, Input, MaterialEntry, MaterialTable, Options,
    PrecomputedTerrain, Terrain, TerrainSeed, TerrainSettings,
};
use bvw_world_file::directory::WorldFileDirectory;
use bvw_world_file::manifest::{Manifest, SectionContent, SectionEntry};
use bvw_world_file::{Compression, ObjectHash, ObjectRef, TERRAIN_KIND};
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

/// The asset source over the directory the example writes the world file
/// into.
const SOURCE: &str = "terrain-world-file";

/// The world file's path: the directory `world` in [`SOURCE`].
const WORLD_FILE: &str = "terrain-world-file://world";

/// The world's config, whose generator reads [`WORLD_FILE`] in the two
/// steps.
#[derive(Resource, Clone, Default)]
struct PrecomputedWorld;

impl VoxelWorldConfig for PrecomputedWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        500
    }

    fn min_despawn_distance(&self) -> u32 {
        1
    }

    // The terrain's kind owner reads its sections from the file, and the
    // terrain answers beneath the file, which holds no voxels of its own.
    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let terrain = Terrain::new();
        WorldFileGenerator::new(WORLD_FILE, |material| u8::try_from(material.id()).ok())
            .with_owner(terrain.owner())
            .with_fallback(terrain)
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
            from: corner(-512, -512),
            to: corner(512, 512),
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

/// The bar-weight reference terrain's material rules but for its cave
/// floors, bottom first, so that a later one wins: strata in the base over
/// a height range whose ends follow `continents`; granite in the base where
/// `mountains` is at least 0.4; gravel at chance 0.15 in the subsoil; beach
/// sand in the topsoil and subsoil below a height that follows
/// `continents`; and snow in the topsoil above a height that follows
/// `mountains`, at a chance over the surface height.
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

/// The material table the settings name materials from.
fn materials() -> MaterialTable {
    let mut materials = MaterialTable::default();
    for (id, (name, _)) in (0..).zip(MATERIALS) {
        materials
            .insert(MaterialEntry::new(id, name))
            .expect("the table takes each material");
    }
    materials
}

/// Precomputes the settings on all the hardware threads, printing each
/// stage's progress while it runs.
fn precompute() -> PrecomputedTerrain {
    let options = Options::default();
    println!("Precomputing on {} threads", options.threads);
    let input = PrecomputeInput {
        settings: settings(),
        materials: materials(),
        painted_maps: Vec::new(),
        region_edge: 128,
    };
    let run: Run = bvw_terrain::precompute(input, options)
        .unwrap_or_else(|problems| panic!("the input is refused: {problems:?}"));
    let start = Instant::now();
    while !run.is_finished() {
        let progress = run.progress();
        println!(
            "{:?}: {:>5.1} %",
            run.stages()[progress.stage],
            progress.fraction * 100.0
        );
        std::thread::sleep(Duration::from_millis(250));
    }
    let result = run.wait();
    println!(
        "Precomputed in {:.2?}: {} regions of columns, {} distinct",
        start.elapsed(),
        result.columns().len(),
        result.objects().len()
    );
    result
}

/// Writes `bytes`, compressed with `compression`, as a part of the world
/// file `directory`, and returns how a manifest names it.
fn write_part(
    directory: &WorldFileDirectory,
    compression: Compression,
    bytes: Vec<u8>,
) -> ObjectRef {
    let bytes = compression.compress(bytes);
    let object = ObjectRef {
        hash: ObjectHash::of(&bytes),
        size: bytes.len() as u64,
    };
    directory
        .write_object(&object.part_path(), &bytes, &none_replaced())
        .expect("the part is written");
    object
}

/// Writes the world file of `result` into the directory `root`: its
/// material table, the settings it was made from as the `bvw:terrain`
/// section, and its precomputed columns and hint bounds, made from that
/// section.
fn write_world_file(root: &Path, result: &PrecomputedTerrain) {
    let directory = WorldFileDirectory::new(root);
    let mut manifest = Manifest::new(result.region_edge()).expect("a region edge");
    let table = write_part(&directory, Compression::None, result.materials().to_bytes());
    let materials = SectionEntry::new(
        1,
        bvw_world_file::materials::KIND,
        "application/json",
        "none",
        true,
        SectionContent::Unkeyed(table),
    );
    let settings = result.settings();
    let part = write_part(&directory, Compression::None, settings.to_bytes());
    let mut terrain = SectionEntry::new(
        2,
        TERRAIN_KIND,
        "application/json",
        "none",
        true,
        SectionContent::Unkeyed(part),
    );
    terrain.set_attributes(Map::from_iter([(
        AlgorithmVersion::ATTRIBUTE.into(),
        settings.algorithm_version.0.into(),
    )]));
    // The settings hold no painted maps, so the terrain section is the
    // derived sections' one source.
    let sections = result
        .sections(3, 4, [&terrain])
        .unwrap_or_else(|problem| panic!("the result gives no sections: {problem}"));
    for object in &sections.objects {
        directory
            .write_object(&object.path, &object.bytes, &none_replaced())
            .expect("the object is written");
    }
    for entry in [materials, terrain, sections.columns, sections.hint_bounds] {
        manifest
            .push_section(entry)
            .expect("the manifest takes the section");
    }
    directory
        .replace_manifest(&manifest.to_bytes("bvw_terrain's terrain_world_file example"))
        .expect("the manifest is written");
}

/// Returns a new directory under the system's temporary directory.
fn new_directory() -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    let root = std::env::temp_dir().join(format!(
        "bvw_terrain_world_file_{}_{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("the directory is made");
    root
}

fn main() {
    let result = precompute();
    let root = new_directory();
    write_world_file(&root.join("world"), &result);
    println!("Wrote the world file {}", root.join("world").display());
    let source = root.to_str().expect("a UTF-8 path").to_owned();
    App::new()
        .register_asset_source(
            SOURCE,
            AssetSourceBuilder::platform_default(&source, None),
        )
        .add_plugins((
            // The workspace's assets, which hold the texture.
            DefaultPlugins.set(AssetPlugin {
                file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets").into(),
                ..default()
            }),
            FrameTimeDiagnosticsPlugin::default(),
        ))
        .add_plugins(VoxelWorldPlugin::with_config(PrecomputedWorld))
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
        VoxelWorldCamera::<PrecomputedWorld>::default(),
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
    mut cam_transform: Query<&mut Transform, With<VoxelWorldCamera<PrecomputedWorld>>>,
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

/// Returns the objects that a manifest about to be replaced names, for
/// `WorldFileDirectory::write_object`: none, as every object is new or
/// needs no refreshing.
#[allow(
    clippy::disallowed_types,
    reason = "`write_object` takes a `HashSet`, which it only looks paths up in"
)]
fn none_replaced() -> std::collections::HashSet<String> {
    std::collections::HashSet::new()
}
