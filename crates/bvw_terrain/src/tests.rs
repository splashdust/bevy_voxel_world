//! The terrain's tests, over its generator and its handle
//!
//! They read the `terrain` fixture of `bvw_world_file`, which holds settings
//! with every feature on, or settings built from it.

mod cache;
mod changes;
mod fill;
mod hints;
mod materials;
mod painting;
mod precomputed_file;
mod proof;
mod queries;
mod refine;
mod reload;
mod skirts;
mod stored;
mod stored_live;
mod stored_streaming;
mod stream_power;
#[cfg(feature = "light_propagation")]
mod streaming;
mod voxels;
mod water;
mod world_file;

/// A voxel's cave inputs worked out alone or down a column, as
/// `bvw_terrain_core`'s tests work them out.
#[path = "../../bvw_terrain_core/tests/near/mod.rs"]
mod near;
/// The bar-weight reference terrain's stack, as `bvw_terrain_core`'s tests
/// build it, with their other stacks.
#[path = "../../bvw_terrain_core/tests/stacks/mod.rs"]
mod stacks;

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{
    ChunkAnswer, ChunkKey, VoxelLookupFn, VoxelWorldGenerator, WorldVoxel,
};
use bvw_terrain_core::settings::{
    Blend, ColumnPosition, Fill, NoiseField, NoiseLayer, Rectangle, StackEntry,
    StackEntryKind, Style,
};
use bvw_terrain_core::{
    AlgorithmVersion, Curve, CurveForm, CurvePoint, Input, Setting, TerrainSettings,
};
use bvw_world_file::materials::MaterialTable;
use serde_json::Map;
use uuid::Uuid;

use crate::hints::HintBounds;
use crate::{LiveColumns, Terrain};

/// Depth at a fixed water level after moving the ground.
fn expected_depth(level: f64, ground: f64) -> f64 {
    if level > ground { level - ground } else { 0.0 }
}

/// The bytes of the fixture's `bvw:terrain` part.
const SETTINGS: &[u8] = include_bytes!(
    "../../bvw_world_file/fixtures/terrain/objects/9cc682959ae44d03cd7470fccb2ffa5dc7b078e7bc1565ae42c52f2e5d1aaa37.bin"
);

/// The bytes of the fixture's material table.
const MATERIALS: &[u8] = include_bytes!(
    "../../bvw_world_file/fixtures/terrain/objects/e349fbec2ef114b43739c27f531732ec3196ac07c9c44dfda64737550f33f80d.bin"
);

/// Returns the fixture's material table: stone is 0, grass 10, and water
/// 20, among others.
fn materials() -> MaterialTable {
    MaterialTable::parse(MATERIALS).expect("the fixture's table reads")
}

/// Returns the fixture's settings, read at version 0, with its erosion
/// step's stream power and gully filter on.
fn fixture() -> TerrainSettings {
    let mut settings =
        TerrainSettings::parse(SETTINGS, AlgorithmVersion::LATEST, Some(&materials()))
            .expect("the fixture's settings read");
    // Water has its own tests: these read terrains without a sea, lakes or
    // rivers, so that a floor below the sea level isn't sea.
    settings.water.enabled = false;
    settings
}

/// Returns the fixture's settings with no noise fields, painted maps, soil
/// layers, material rules, cave carvers or water guides, the stack `stack`
/// over the base height `base`, the rectangle from `from` to `to`, no fill
/// margin, and a floor at −40.
fn plain(
    base: f64,
    stack: Vec<StackEntry>,
    from: [i64; 2],
    to: [i64; 2],
) -> TerrainSettings {
    let mut settings = fixture();
    settings.base_height = base;
    settings.noise_fields = Vec::new();
    settings.painted_maps = Vec::new();
    settings.soil_layers = Vec::new();
    settings.material_rules = Vec::new();
    settings.cave_carvers = Vec::new();
    settings.water_guides = Vec::new();
    settings.stack = stack;
    settings.rectangle = rectangle(from, to);
    settings.fill = Fill::Floor;
    settings.fill_height = -40.0;
    settings.fill_margin = 0.0;
    settings
}

/// Returns plain settings over a hilly surface: one noise field of two
/// octaves, 300 voxels across, added as heights from −60 to 60 over the
/// base height 0, within the rectangle from `from` to `to`.
fn hills(from: [i64; 2], to: [i64; 2]) -> TerrainSettings {
    let field = noise_field(1, 7);
    let height = over(field.key, &[(-1.0, -60.0), (1.0, 60.0)]);
    let mut settings = plain(0.0, vec![layer(2, Blend::Add, height)], from, to);
    settings.noise_fields = vec![field];
    settings
}

/// Returns the UUID of `number`.
fn key(number: u128) -> Uuid {
    Uuid::from_u128(number)
}

/// Returns a plain fBm noise field keyed `number`: 2 octaves from a feature
/// size of 300, with no smoothing and no warp.
fn noise_field(number: u128, seed: u32) -> NoiseField {
    NoiseField {
        key: key(number),
        name: format!("Field {number}"),
        seed,
        style: Style::Fbm,
        feature_size: 300.0,
        octaves: 2,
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

/// Returns an enabled noise layer keyed `number`, of `blend` and the height
/// `height`, at full opacity and no smoothness.
fn layer(number: u128, blend: Blend, height: Setting) -> StackEntry {
    StackEntry {
        key: key(number),
        name: format!("Layer {number}"),
        enabled: true,
        kind: StackEntryKind::NoiseLayer(NoiseLayer {
            height,
            blend,
            smoothness: 0.0.into(),
            opacity: 1.0.into(),
        }),
        other_fields: Map::new(),
    }
}

/// Returns a points curve over the noise field `key` through `pairs`.
fn over(key: Uuid, pairs: &[(f64, f64)]) -> Setting {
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

/// Returns the rectangle from `from` to `to`.
fn rectangle(from: [i64; 2], to: [i64; 2]) -> Rectangle {
    let corner = |[x, z]: [i64; 2]| ColumnPosition {
        x,
        z,
        other_fields: Map::new(),
    };
    Rectangle {
        from: corner(from),
        to: corner(to),
        other_fields: Map::new(),
    }
}

/// Returns a terrain over live columns of `settings`, binding each
/// material to its ID, with its handle, which holds every painted map the
/// settings list, unpainted, and with no invalidation to take.
fn live(settings: TerrainSettings) -> (Terrain<u32>, LiveColumns<u32>) {
    let (terrain, handle) = Terrain::live(settings.clone(), materials(), |material| {
        Some(material.id())
    })
    .expect("the settings are accepted");
    hand_unpainted(&handle, &settings);
    let _ = terrain.take_invalidations();
    (terrain, handle)
}

/// Hands `handle` every painted map `settings` list, each unpainted, and
/// waits for it to take them.
fn hand_unpainted<I: Copy + Send + Sync + 'static>(
    handle: &LiveColumns<I>,
    settings: &TerrainSettings,
) {
    for map in &settings.painted_maps {
        handle.set_painted_map(map.key, Vec::new());
    }
    handle.settle_painting();
}

/// Returns the terrain precompute's result for `settings`, with the
/// fixture's material table, no painted maps and the region edge `edge`,
/// on 4 threads.
fn precomputed(
    settings: TerrainSettings,
    edge: u32,
) -> bvw_terrain_core::precompute::PrecomputedTerrain {
    precomputed_with(settings, Vec::new(), edge)
}

/// Returns the terrain precompute's result for `settings`, with the
/// fixture's material table, the painted maps' cells `painted_maps` and the
/// region edge `edge`, on 4 threads.
fn precomputed_with(
    settings: TerrainSettings,
    painted_maps: Vec<bvw_terrain_core::precompute::PaintedMapCells>,
    edge: u32,
) -> bvw_terrain_core::precompute::PrecomputedTerrain {
    let input = bvw_terrain_core::precompute::Input {
        settings,
        materials: materials(),
        painted_maps,
        region_edge: edge,
    };
    let options = bvw_terrain_core::precompute::Options {
        threads: 4,
        on_thread_start: None,
        previous: None,
    };
    bvw_terrain_core::precompute::precompute(input, options)
        .expect("the input is accepted")
        .wait()
}

/// Returns the lookup of `key`.
fn lookup<I>(terrain: &impl VoxelWorldGenerator<I>, key: ChunkKey) -> VoxelLookupFn<I> {
    match terrain.chunk(key) {
        ChunkAnswer::Voxels(lookup) => lookup,
        ChunkAnswer::NotYet => panic!("the terrain answers {key:?} not yet"),
    }
}

/// Returns the key of the chunk at `level` whose minimum corner is the
/// level-0 chunk `position`.
fn chunk(position: [i32; 3], level: u8) -> ChunkKey {
    ChunkKey::new(IVec3::from_array(position), level)
}

/// Returns how many tiles `terrain` has had its source fill.
fn tiles_filled(terrain: &Terrain<u32>) -> usize {
    terrain.shared().tiles_filled.load(Ordering::Relaxed)
}

/// Level-0 lookups by key, made as they're first asked for, to read any
/// level-0 voxel of a terrain.
struct Level0<'a> {
    terrain: &'a Terrain<u32>,
    lookups: BTreeMap<[i32; 3], VoxelLookupFn<u32>>,
}

impl<'a> Level0<'a> {
    fn new(terrain: &'a Terrain<u32>) -> Self {
        Self {
            terrain,
            lookups: BTreeMap::new(),
        }
    }

    /// Returns the level-0 voxel at `position`.
    fn voxel(&mut self, position: IVec3) -> WorldVoxel<u32> {
        let key = ChunkKey::containing(position, 0);
        // Each lookup can hold a whole chunk's material choices. At level 5
        // every cell visits a different chunk, so keep at most one 32 × 32
        // layer of lookups as cells() walks up through the chunk.
        let chunk = key.position.to_array();
        if self.lookups.len() >= 32 * 32 && !self.lookups.contains_key(&chunk) {
            self.lookups.clear();
        }
        let lookup = self
            .lookups
            .entry(chunk)
            .or_insert_with(|| lookup(self.terrain, key));
        lookup(position)
    }
}

/// Returns every position of a sample of the chunk `key`: the minimum
/// corner of each of its cells.
fn cells(key: ChunkKey) -> impl Iterator<Item = IVec3> {
    let min = key.min_voxel();
    let step = 1 << key.lod_level;
    (0..32).flat_map(move |y| {
        (0..32).flat_map(move |z| (0..32).map(move |x| min + IVec3::new(x, y, z) * step))
    })
}

/// Returns the hint bounds `terrain` hints `key` from.
fn hint_bounds(terrain: &Terrain<u32>, key: ChunkKey) -> HintBounds {
    terrain.shared().with_hints(|hints| hints.bounds(key))
}

/// Returns how many hint slots `terrain` has filled under its current
/// settings.
fn filled_hint_slots(terrain: &Terrain<u32>) -> usize {
    terrain.shared().filled_hint_slots()
}
