use bevy::{asset::io::AssetSourceBuilder, ecs::system::SystemState, prelude::*};
use bevy_voxel_world::{
    lifecycle_bench::in_flight,
    light_bench::light_stats,
    prelude::*,
    world_file::{WorldFileError, WorldFileGenerator},
};
use bvw_terrain::Terrain;

use super::{
    harness::{self, CameraStart, Tracker},
    terrain_lod::{TERRAIN_LOD_CAMERA, TerrainLodWorld},
};

const SOURCE: &str = "reference-terrain";

#[derive(Clone, Copy)]
pub enum Setup {
    Example,
    Editor,
    Smoke,
}

impl Setup {
    pub fn title(self) -> &'static str {
        match self {
            Self::Example => "noise_terrain_lod",
            Self::Editor => "editor default",
            Self::Smoke => "smoke",
        }
    }
}

#[derive(Resource, Clone)]
pub struct WorldConfig<F: Send + Sync + 'static> {
    bar: TerrainLodWorld<true>,
    setup: Setup,
    generator: Option<F>,
}

impl<F: Send + Sync + 'static> Default for WorldConfig<F> {
    fn default() -> Self {
        Self {
            bar: TerrainLodWorld::default(),
            setup: Setup::Example,
            generator: None,
        }
    }
}

impl<F: Send + Sync + 'static> WorldConfig<F> {
    pub fn new(setup: Setup, generator: F) -> Self {
        Self {
            setup,
            generator: Some(generator),
            ..default()
        }
    }
}

impl<F, G> VoxelWorldConfig for WorldConfig<F>
where
    F: Fn() -> G + Clone + Send + Sync + 'static,
    G: VoxelWorldGenerator<u8>,
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        (self.generator.as_ref().expect("benchmark generator"))()
    }

    fn spawning_distance(&self) -> u32 {
        match self.setup {
            Setup::Example => self.bar.spawning_distance(),
            Setup::Editor => 120,
            Setup::Smoke => 2,
        }
    }

    fn chunk_lod(
        &self,
        chunk: IVec3,
        previous: Option<LodLevel>,
        camera: Vec3,
    ) -> LodLevel {
        match self.setup {
            Setup::Example => self.bar.chunk_lod(chunk, previous, camera),
            Setup::Editor => {
                let distance = chunk.as_vec3().distance((camera / 32.0).floor());
                [12.0, 24.0, 48.0, 96.0]
                    .iter()
                    .take_while(|&&start| distance >= start)
                    .count() as LodLevel
            }
            Setup::Smoke => 0,
        }
    }

    fn min_despawn_distance(&self) -> u32 {
        self.bar.min_despawn_distance()
    }

    fn attach_chunks_to_root(&self) -> bool {
        self.bar.attach_chunks_to_root()
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        self.bar.light_propagation()
    }
}

pub fn app<F, G>(setup: Setup, generator: F, source: AssetSourceBuilder) -> App
where
    F: Fn() -> G + Clone + Send + Sync + 'static,
    G: VoxelWorldGenerator<u8>,
{
    harness::build_app_with(WorldConfig::new(setup, generator), |app| {
        #[cfg(target_arch = "wasm32")]
        app.register_asset_source(
            bevy::asset::io::AssetSourceId::Default,
            AssetSourceBuilder::new(|| {
                Box::new(bevy::asset::io::memory::MemoryAssetReader::default())
            }),
        );
        app.register_asset_source(SOURCE, source);
        app.add_systems(Last, |mut errors: MessageReader<WorldFileError>| {
            if let Some(error) = errors.read().next() {
                panic!("{error:?}");
            }
        });
    })
}

pub fn file_generator(name: &'static str) -> impl VoxelWorldGenerator<u8> {
    let terrain = Terrain::new();
    WorldFileGenerator::new(format!("{SOURCE}://{name}"), |material| {
        u8::try_from(material.id()).ok()
    })
    .with_owner(terrain.owner())
    .with_fallback(terrain)
}

pub fn terrain_camera(top: f32, bar: &TerrainLodWorld<true>) -> CameraStart {
    let column = TERRAIN_LOD_CAMERA.at.as_ivec3();
    let delta = top - bar.surface_height(column.x, column.z) as f32;
    CameraStart {
        at: TERRAIN_LOD_CAMERA.at + Vec3::Y * delta,
        target: TERRAIN_LOD_CAMERA.target + Vec3::Y * delta,
    }
}

#[derive(Debug)]
pub struct Sample {
    pub time_ms: f64,
    pub chunks: u64,
    pub probes: u64,
    pub fill_probes: u64,
    pub walks: u64,
    pub walk_lookups: u64,
}

pub struct Progress<C: VoxelWorldConfig> {
    world: SystemState<VoxelWorld<'static, 'static, C>>,
    idle: u32,
}

impl<C: VoxelWorldConfig<MaterialIndex = u8>> Progress<C> {
    pub fn new(app: &mut App, camera: CameraStart) -> Self {
        app.insert_resource(camera);
        Self {
            world: SystemState::new(app.world_mut()),
            idle: 0,
        }
    }

    pub fn settled(&mut self, app: &App) -> bool {
        let tracker = app.world().resource::<Tracker>();
        self.idle = if tracker.publishes > 0 && in_flight::<C>(app.world()) == (0, 0) {
            self.idle + 1
        } else {
            0
        };
        self.idle >= 3 && self.world.get(app.world()).unwrap().light_is_settled()
    }

    pub fn sample(&self, app: &App, time_ms: f64) -> Sample {
        let light = light_stats::<C>(app.world()).expect("the benchmark world is lit");
        Sample {
            time_ms,
            chunks: app.world().resource::<Tracker>().publishes,
            probes: light.probes,
            fill_probes: light.fill_probes,
            walks: light.walks,
            walk_lookups: light.walk_lookups,
        }
    }
}
