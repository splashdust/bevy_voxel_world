//! Tests of streaming through translucent voxels: spawning rays see through
//! glass, water and any other translucent material, whatever its light
//! filter, and stop only at opaque voxels.

use bevy::camera::CameraProjection;
use bevy::prelude::*;

use super::{chunk_data, chunk_keys, chunk_status_of, meshing_app, update_until};
use crate::chunk_lifecycle::ChunkIndex;
use crate::prelude::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;
const WATER: u8 = 3;

/// Air, with a block of `material` across the view of a camera at the centre
/// of the chunk at the origin, and a chunk of stone past the block.
///
/// The block fills the chunks two and three away from the camera chunk, and
/// the stone fills the chunk four away. The camera looks along -z at a wall,
/// or down into a lake.
#[derive(Resource, Clone)]
struct BlockWorld {
    material: u8,
    /// The voxel the pocket in each chunk of the block holds instead of
    /// `material`, if there is a pocket.
    pocket: Option<WorldVoxel>,
    /// Whether the pocket is a tunnel along the view of the camera through
    /// each chunk of the block, and not one voxel.
    tunnel: bool,
    /// Whether the block lies below the camera, as a lake does, and not ahead
    /// of it, as a wall does.
    below: bool,
    /// Whether the chunks of the block are hinted to be `material`.
    hinted: bool,
    translucent: Vec<(u8, Translucency)>,
}

impl Default for BlockWorld {
    fn default() -> Self {
        Self {
            material: GLASS,
            pocket: None,
            tunnel: false,
            below: false,
            hinted: false,
            translucent: Vec::new(),
        }
    }
}

impl BlockWorld {
    /// The coordinate of `position` along the view of the camera: z for a
    /// wall, or y for a lake. It falls away from the camera.
    fn along_view(&self, position: IVec3) -> i32 {
        if self.below {
            position.y
        } else {
            position.z
        }
    }

    /// The level-0 chunk `distance` chunks along the view of the camera.
    fn chunk_at(&self, distance: i32) -> IVec3 {
        if self.below {
            IVec3::new(0, -distance, 0)
        } else {
            IVec3::new(0, 0, -distance)
        }
    }

    /// Whether `position` lies in the pocket of its chunk, at 5 along each
    /// axis in the chunk, or anywhere along the view for a tunnel.
    fn in_pocket(&self, position: IVec3) -> bool {
        let local = position.rem_euclid(IVec3::splat(32));
        let across = if self.below { local.xz() } else { local.xy() };
        across == IVec2::splat(5) && (self.tunnel || self.along_view(local) == 5)
    }

    fn voxel(&self, position: IVec3) -> WorldVoxel {
        match self.along_view(position).div_euclid(32) {
            -3..=-2 => match self.pocket {
                Some(pocket) if self.in_pocket(position) => pocket,
                _ => WorldVoxel::Solid(self.material),
            },
            -4 => WorldVoxel::Solid(STONE),
            _ => WorldVoxel::Air,
        }
    }
}

impl VoxelWorldConfig for BlockWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        6
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let (world, hints) = (self.clone(), self.clone());
        generator_fn(move |_key| {
            let world = world.clone();
            move |position| world.voxel(position)
        })
        .with_fill_hint(move |key| {
            let in_block = (-3..=-2).contains(&hints.along_view(key.position));
            if hints.hinted && key.lod_level == 0 && in_block {
                FillHint::Uniform(WorldVoxel::Solid(hints.material))
            } else {
                FillHint::Unknown
            }
        })
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        self.translucent.clone()
    }
}

/// An app of `world`, with a camera at the centre of the chunk at the origin
/// that has a viewport, so spawning rays are cast.
fn block_app(world: BlockWorld) -> App {
    let transform = if world.below {
        Transform::from_xyz(16.0, 16.0, 16.0).looking_to(Vec3::NEG_Y, Vec3::Z)
    } else {
        Transform::from_xyz(16.0, 16.0, 16.0).looking_to(Vec3::NEG_Z, Vec3::Y)
    };
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world))
        .add_systems(Startup, move |mut commands: Commands| {
            let projection = PerspectiveProjection {
                aspect_ratio: 1280.0 / 720.0,
                ..default()
            };
            // Without a render target nothing sets these, and no ray is cast.
            let mut camera = Camera::default();
            camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
                physical_size: UVec2::new(1280, 720),
                scale_factor: 1.0,
            });
            camera.computed.clip_from_view = projection.get_clip_from_view();
            commands.spawn((
                camera,
                Camera3d::default(),
                Projection::Perspective(projection),
                transform,
                GlobalTransform::from(transform),
                VoxelWorldCamera::<BlockWorld>::default(),
            ));
        });
    app
}

/// Runs `app` until every chunk it spawned is Ready and no chunk has spawned
/// for 30 frames.
fn settle(app: &mut App) {
    let mut count = 0;
    let mut still = 0;
    update_until(app, "streaming to settle", |app| {
        let keys = chunk_keys::<BlockWorld>(app);
        let ready = keys.iter().all(|key| {
            chunk_status_of::<BlockWorld>(app, *key) == Some(ChunkStatus::Ready)
        });
        if ready && keys.len() == count {
            still += 1;
        } else {
            still = 0;
            count = keys.len();
        }
        still >= 30
    });
}

/// Whether the chunk of stone past the block spawns once streaming in `world`
/// has settled.
fn stone_past_the_block_spawns(world: BlockWorld) -> bool {
    let stone = ChunkKey::new(world.chunk_at(4), 0);
    let mut app = block_app(world);
    settle(&mut app);
    chunk_keys::<BlockWorld>(&mut app).contains(&stone)
}

fn declaring(material: u8, translucency: Translucency) -> Vec<(u8, Translucency)> {
    vec![(material, translucency)]
}

#[test]
fn chunks_behind_a_glass_wall_spawn() {
    assert!(stone_past_the_block_spawns(BlockWorld {
        translucent: declaring(GLASS, Translucency::blended()),
        ..default()
    }));
}

#[test]
fn with_no_translucent_material_in_the_way_chunks_behind_a_wall_stay_unspawned() {
    assert!(!stone_past_the_block_spawns(BlockWorld::default()));
    assert!(!stone_past_the_block_spawns(BlockWorld {
        material: STONE,
        translucent: declaring(GLASS, Translucency::blended()),
        ..default()
    }));
}

#[test]
fn the_floor_of_a_deep_lake_spawns() {
    assert!(stone_past_the_block_spawns(BlockWorld {
        material: WATER,
        below: true,
        translucent: declaring(WATER, Translucency::blended()),
        ..default()
    }));
}

#[test]
fn chunks_behind_a_black_light_filter_spawn() {
    let black = LightFilter::dim(0.0).with_color(Color::BLACK);
    assert!(stone_past_the_block_spawns(BlockWorld {
        translucent: declaring(GLASS, Translucency::blended().with_light_filter(black)),
        ..default()
    }));
}

#[test]
fn a_tunnel_of_glass_through_stone_lets_rays_through_as_a_tunnel_of_air_does() {
    for pocket in [WorldVoxel::Solid(GLASS), WorldVoxel::Air] {
        assert!(
            stone_past_the_block_spawns(BlockWorld {
                material: STONE,
                pocket: Some(pocket),
                tunnel: true,
                translucent: declaring(GLASS, Translucency::blended()),
                ..default()
            }),
            "behind stone with a tunnel of {pocket:?}"
        );
    }
    // In a world that doesn't declare glass translucent, its tunnel is opaque.
    assert!(!stone_past_the_block_spawns(BlockWorld {
        material: STONE,
        pocket: Some(WorldVoxel::Solid(GLASS)),
        tunnel: true,
        ..default()
    }));
}

#[test]
fn a_stone_chunk_with_one_pocket_of_glass_or_air_hides_what_lies_past_it() {
    // The pocket touches no face of its chunk, so a ray sees nothing through
    // the chunk.
    for pocket in [WorldVoxel::Solid(GLASS), WorldVoxel::Air] {
        assert!(
            !stone_past_the_block_spawns(BlockWorld {
                material: STONE,
                pocket: Some(pocket),
                translucent: declaring(GLASS, Translucency::blended()),
                ..default()
            }),
            "behind stone with a pocket of {pocket:?}"
        );
    }
}

#[test]
fn chunks_hinted_uniform_water_let_rays_through_and_still_generate() {
    let world = BlockWorld {
        material: WATER,
        below: true,
        hinted: true,
        translucent: declaring(WATER, Translucency::blended()),
        ..default()
    };
    let hinted = [world.chunk_at(2), world.chunk_at(3)];
    let stone = ChunkKey::new(world.chunk_at(4), 0);
    let mut app = block_app(world);
    settle(&mut app);

    assert!(chunk_keys::<BlockWorld>(&mut app).contains(&stone));
    for chunk in hinted {
        assert!(
            chunk_data::<BlockWorld>(&mut app, chunk)
                .is_some_and(|data| data.has_generated()),
            "the hinted chunk {chunk} did not generate"
        );
    }
    assert_eq!(
        app.world()
            .resource::<ChunkIndex<BlockWorld>>()
            .hint_mismatches,
        0
    );
}
