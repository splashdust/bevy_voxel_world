//! Streams a lit terrain from columns computed on demand by `Terrain::live`.
//!
//! The camera circles a 2,048-voxel square of continents and ridged
//! mountains. Soil layers and material rules give the peaks snow, the
//! slopes exposed rock and the shores sand.
//!
//! `cargo run --release -p bvw_terrain --example live_terrain --features precompute,light_propagation`

use std::sync::Arc;

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;
use bvw_terrain::settings::{
    Blend, ColumnPosition, Fill, NoiseField, Rectangle, Style, Water,
};
use bvw_terrain::{
    AlgorithmVersion, MaterialEntry, MaterialTable, Terrain, TerrainSeed, TerrainSettings,
};
use serde_json::Map;
use uuid::Uuid;

mod common;
use common::{flyover, layer, material_rules, over, soil_layers};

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

#[derive(Resource, Clone, Default)]
struct LiveTerrain;

impl VoxelWorldConfig for LiveTerrain {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        flyover::SPAWNING_DISTANCE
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
        flyover::chunk_lod(chunk_position, camera_position)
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
        fill: Fill::None,
        fill_height: -30.0,
        fill_margin: 128.0,
        water: no_water(),
        noise_fields: vec![continents, mountains],
        painted_maps: Vec::new(),
        stack,
        soil_layers: soil_layers(continents_key),
        material_rules: material_rules(continents_key, mountains_key),
        cave_carvers: Vec::new(),
        water_guides: Vec::new(),
        other_fields: Map::new(),
    }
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
        // The workspace's assets hold the texture.
        .add_plugins(DefaultPlugins.set(AssetPlugin {
            file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets").into(),
            ..default()
        }))
        .add_plugins(VoxelWorldPlugin::with_config(LiveTerrain))
        .add_plugins(flyover::plugin::<LiveTerrain>)
        .run();
}
