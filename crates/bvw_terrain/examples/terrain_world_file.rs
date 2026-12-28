//! Precomputes a terrain, writes it to a world file and streams it back
//! while the camera circles the mountains.
//!
//! The example prints the temporary directory containing the world file.
//! It stores the material table, terrain settings, precomputed columns and
//! hint bounds. The `WorldFileGenerator` registers the terrain's kind owner
//! with `with_owner` and reads the terrain through `with_fallback`.
//!
//! `cargo run --release -p bvw_terrain --example terrain_world_file --features precompute,light_propagation`
//!
//! It's native only: on the web, a game streams what it precomputes with
//! `Terrain::precomputed`, as it has no directory to write.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::asset::io::AssetSourceBuilder;
use bevy::prelude::*;
use bevy_voxel_world::prelude::*;
use bevy_voxel_world::world_file::WorldFileGenerator;
use bvw_terrain::precompute::{Input as PrecomputeInput, Run};
use bvw_terrain::settings::{
    Blend, ColumnPosition, Fill, NoiseField, Rectangle, Style, Water,
};
use bvw_terrain::{
    AlgorithmVersion, MaterialEntry, MaterialTable, Options, PrecomputedTerrain, Terrain,
    TerrainSeed, TerrainSettings,
};
use bvw_world_file::directory::WorldFileDirectory;
use bvw_world_file::manifest::{Manifest, SectionContent, SectionEntry};
use bvw_world_file::{Compression, ObjectHash, ObjectRef, TERRAIN_KIND};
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
        flyover::SPAWNING_DISTANCE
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
            from: corner(-512, -512),
            to: corner(512, 512),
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
        // The workspace's assets hold the texture.
        .add_plugins(DefaultPlugins.set(AssetPlugin {
            file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets").into(),
            ..default()
        }))
        .add_plugins(VoxelWorldPlugin::with_config(PrecomputedWorld))
        .add_plugins(flyover::plugin::<PrecomputedWorld>)
        .run();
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
