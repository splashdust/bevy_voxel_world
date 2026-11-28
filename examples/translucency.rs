//! A small room with windows of stained glass and leaves, and a block of
//! clear glass on its floor.
//!
//! Shows `translucent_materials`, which declares each translucent material
//! with a `Translucency`: how its faces draw, which of its faces show, and
//! the `LightFilter` that dims and colours the light passing through it. Sky
//! light comes into the room through the windows in their colours.
//!
//! Run with `cargo run -r --example translucency --features light_propagation`.

use std::sync::Arc;

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

/// The materials of the world. Each one is the index of its tile in
/// `translucency_texture.png`.
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Default)]
enum Block {
    #[default]
    Sandstone = 5,
    Paving = 7,
    Leaves = 11,
    ClearGlass = 13,
    RedGlass = 14,
    BlueGlass = 15,
}

#[derive(Resource, Clone, Default)]
struct MyWorld;

impl VoxelWorldConfig for MyWorld {
    type MaterialIndex = Block;
    type ChunkUserBundle = ();

    fn translucent_materials(&self) -> Vec<(Block, Translucency)> {
        vec![
            // Cutout: each texel covers the face or leaves a hole. The light
            // filter drops light by one level for each voxel of leaves.
            (
                Block::Leaves,
                Translucency::cutout().with_light_filter(LightFilter::dim(1.0)),
            ),
            // Blended: texels let part of what is behind them show through.
            // Its inner faces show here, so the block on the floor shows a
            // grid inside it. Its back faces show by default, so it shows its
            // far sides through its near ones.
            (
                Block::ClearGlass,
                Translucency::blended().with_inner_faces(InnerFaces::Shown),
            ),
            // Multiplied: stained glass, which tints what is behind it. The
            // light filter tints the light passing through it too.
            (
                Block::RedGlass,
                Translucency::multiplied().with_light_filter(
                    LightFilter::dim(0.0).with_color(Color::srgb(1.0, 0.4, 0.4)),
                ),
            ),
            (
                Block::BlueGlass,
                Translucency::multiplied().with_light_filter(
                    LightFilter::dim(0.0).with_color(Color::srgb(0.4, 0.5, 1.0)),
                ),
            ),
        ]
    }

    // The settings every translucent face of the world shares. Mips keep far
    // leaves from shimmering.
    fn translucent_look(&self) -> TranslucentLook {
        TranslucentLook {
            mips: Some(Mips::KeepCoverage),
            ..default()
        }
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Block> {
        Box::new(|_chunk_position, _lod, _previous| {
            Box::new(|position, _previous| room(position))
        })
    }

    fn texture_index_mapper(&self) -> Arc<dyn Fn(Block) -> [u32; 3] + Send + Sync> {
        Arc::new(|block| [block as u32; 3])
    }

    fn voxel_texture(&self) -> Option<(String, u32)> {
        Some(("translucency_texture.png".into(), 24))
    }
}

/// The voxel at `p`: paving below y = 0, and a room of sandstone 9 voxels
/// across inside, with windows in its south and east walls.
fn room(p: IVec3) -> WorldVoxel<Block> {
    let (x, y, z) = (p.x, p.y, p.z);
    if y < 0 {
        return WorldVoxel::Solid(Block::Paving);
    }
    if x.abs() > 5 || z.abs() > 5 || y > 5 {
        return WorldVoxel::Air;
    }
    let window = (1..=3).contains(&y);
    let block = if z == 5 && window && (-3..=-1).contains(&x) {
        Block::RedGlass
    } else if z == 5 && window && (1..=3).contains(&x) {
        Block::Leaves
    } else if x == 5 && window && (-1..=1).contains(&z) {
        Block::BlueGlass
    } else if x.abs() == 5 || z.abs() == 5 || y == 5 {
        Block::Sandstone
    } else if (0..2).contains(&x) && y < 2 && (-1..1).contains(&z) {
        Block::ClearGlass
    } else {
        return WorldVoxel::Air;
    };
    WorldVoxel::Solid(block)
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(VoxelWorldPlugin::with_config(MyWorld))
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands) {
    // A camera inside the room, looking at the windows.
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(-3.5, 3.0, -3.5)
            .looking_at(Vec3::new(3.0, 1.0, 3.0), Vec3::Y),
        VoxelWorldCamera::<MyWorld>::default(),
    ));

    // The sun, from the south east, so it shines in through the windows.
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_at(Vec3::new(-1.0, -1.0, -1.0), Vec3::Y),
    ));

    // Each face gets a share of the ambient light, by its sky light level and
    // in its sky light colour.
    commands.insert_resource(GlobalAmbientLight {
        brightness: 1000.0,
        ..default()
    });
    commands.insert_resource(ClearColor(Color::srgb(0.6, 0.75, 0.95)));
}
