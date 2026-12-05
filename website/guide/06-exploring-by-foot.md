---
title: Exploring by foot
api:
  - VoxelWorldConfig
  - ChunkDespawnStrategy
  - Chunk
---

## Solid ground

We've only seen our world from above so far. It's hard to get a sense for how those noise caves actually look from that perspective, so it's time we go spelunking!

But before we can _go_ anywhere in this world, it needs solid ground. Otherwise we'll just fall straight through! For this we need physics. Physics are out of scope for `bevy_voxel_world`, but fortunately there are other plugins for that! In this chapter we'll use the [Avian physics engine](https://github.com/avianphysics/avian). Perhaps it's a bit overkill for what we're doing here, computationally at least, but it'll serve as an example of how to get physics colliders for your voxel chunks, so that other things can, ehrm, collide with them.

First add the Avian crate:

```bash
$ cargo add avian3d
```

And import and register it:
```rust
use avian3d::prelude::*;

// Add the PhysicsPlugin to the App
.add_plugins((DefaultPlugins, PhysicsPlugins::default()))
```

## Making colliders

Avian makes it super easy to generate colliders for our chunks. All it needs are Bevy meshes, which BVW already creates for each chunk. So we can simply let Avian use those!

Create a system to add the colliders:

```rust
/// Whenever a chunk gets a new mesh, we ask Avian to build a collider from it.
fn add_chunk_colliders(
    mut commands: Commands,
    chunks: Query<Entity, (With<Chunk<MyWorld>>, Changed<Mesh3d>)>,
) {
    for chunk in &chunks {
        commands
            .entity(chunk)
            // Throw away the collider from the chunk's old mesh, if it has one
            .remove::<Collider>()
            .insert((RigidBody::Static, ColliderConstructor::TrimeshFromMesh));
    }
}
```

Then register on the App:

```rust
.add_systems(
    Update,
    (
        add_chunk_colliders,
        // ... other Update systems
    )
)
```

And that's basically all we need for physics. Piece of cake!

This is not the most efficent way to do it, since each chunk mesh needs to be re-processed by Avian after it was meshed by BVW. The work also happens on the main thread here, which can cause stutters if a lot of new chunks spawn in a single frame.

We could make it more efficent by adding a custom mesher to BVW, and then process colliders alongside the meshing. Doing both at the same time means less shuffling of data back and forth between memory and CPU, and that shuffling is often a bottleneck in these kinds of operations. It would then also run off the main thread in the task pool, where BVW does its chunk processing. But that's out of scope for this chapter!

## First person controller

But to walk on the solid ground, we need something to actually do the walking. For this we'll pick two other great Bevy plugins: [Bevy Ahoy!](https://github.com/janhohenheim/bevy_ahoy) and [Bevy Enhanced Input](https://github.com/simgine/bevy_enhanced_input)

Just like Avian, these plugins make our task very simple. Bevy Ahoy combines Bevy Enhanced Input and Avian to create a very smooth-feeling character controller with very little code on our part. Just what we need!

First add the plugin crates:

```bash
$ cargo add bevy_ahoy bevy_enhanced_input
```

Import the `prelude` of each:

```rust
use bevy_ahoy::prelude::*;
use bevy_enhanced_input::prelude::*;
```

Now we can write a system to spawn our character controller:

```rust
fn spawn_player(
    mut commands: Commands,
    spatial_query: SpatialQuery,
    camera: Single<Entity, With<Camera3d>>,
    cursor: Single<&CursorOptions>,
) {
    // This system will run every frame until the character controller has been created
    
    // First, we need to wait for solid ground to exist. Both BVW and Avian need to
    // finish doing their things first.
    // So we can just cast an Avian ray straight down from high above until it hits
    // something. When it does, we know the world is ready for our character controller.
    let sky = Vec3::new(0.0, 100.0, 0.0);
    let Some(hit) = spatial_query.cast_ray(sky, Dir3::NEG_Y, 200.0, true, &default()) else {
        return;
    };

    // Then we also know where the gound is so we can spawn our player just above it.
    let ground = sky - Vec3::Y * hit.distance;

    // Spawn the player character controller
    let player = commands
        .spawn_scene(bsn! {
            CharacterController {
                // `bevy_ahoy` has built-in handling of stepped ground, like stairs, and
                // in our case, voxel terrain steps. Our voxels are 1 unit tall, so we
                // can set the size to 1.1 here.
                step_size: 1.1
            }
            Collider::cylinder(0.4, 1.8)
            Transform { translation: {ground + Vec3::Y} }
            // Bind keys and mouse to the actions the controller understands
            PlayerInput
            Actions<PlayerInput> [
                Action<Movement>::new()
                DeadZone
                Bindings [ {preset::cardinal::wasd_keys()} ]
                --
                Action<Jump>::new()
                Bindings [ Binding(KeyCode::Space) ]
            ]
            // Looking around gets its own input context, so we can switch it
            // on and off depending on whether the mouse is captured. We'll get
            // to that in a bit.
            MouseLook
            Actions<MouseLook> [
                Action<RotateCamera>::new()
                Bindings [ Binding::mouse_motion() ~Scale::splat(0.07) ]
            ]
        })
        .id();

    // Only look around if the mouse is already captured
    let captured = cursor.grab_mode == CursorGrabMode::Locked;
    commands
        .entity(player)
        .insert(ContextActivity::<MouseLook>::new(captured));

    // Attach the camera to the player
    commands
        .entity(*camera)
        .insert(CharacterControllerCameraOf::new(player));
}
```

We also need these two context components for BEI:

```rust
// The input context for walking and jumping
#[derive(Component, Default, Clone)]
struct PlayerInput;

// The input context for looking around with the mouse
#[derive(Component, Default, Clone)]
struct MouseLook;
```

As you may have noticed, there's some extra code in there to check for cursor capture. This is just so that mouse look is only active when the mouse cursor is captured by the Bevy window. There's a little bit of extra setup to make this work, so let's throw that in as well.

Import these from Bevy:

```rust
use bevy::input::common_conditions::input_just_pressed;
use bevy::window::{CursorGrabMode, CursorOptions};
```

And then add these two systems:

```rust
/// Click in the window to capture the mouse and start looking around
fn capture_cursor(
    mut commands: Commands,
    mut cursor: Single<&mut CursorOptions>,
    players: Query<Entity, With<MouseLook>>,
) {
    cursor.grab_mode = CursorGrabMode::Locked;
    cursor.visible = false;
    for player in &players {
        commands
            .entity(player)
            .insert(ContextActivity::<MouseLook>::ACTIVE);
    }
}

/// Press Escape to release the mouse and stop looking around
fn release_cursor(
    mut commands: Commands,
    mut cursor: Single<&mut CursorOptions>,
    players: Query<Entity, With<MouseLook>>,
) {
    cursor.grab_mode = CursorGrabMode::None;
    cursor.visible = true;
    for player in &players {
        commands
            .entity(player)
            .insert(ContextActivity::<MouseLook>::INACTIVE);
    }
}
```

No we can finally wire everything up in the App. Here is the full `main` function with the App setup:

```rust
fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins,
            // Physics
            PhysicsPlugins::default(),
            // Maps keys and mouse movement to "actions" like Movement and Jump
            EnhancedInputPlugin,
            // The first person character controller
            AhoyPlugins::default(),
        ))
        // Add the voxel world plugin with the MyWorld config
        .add_plugins(VoxelWorldPlugin::with_config(MyWorld))
        .add_input_context::<PlayerInput>()
        .add_input_context::<MouseLook>()
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                add_chunk_colliders,
                spawn_player.run_if(not(any_with_component::<CharacterController>)),
                capture_cursor.run_if(input_just_pressed(MouseButton::Left)),
                release_cursor.run_if(input_just_pressed(KeyCode::Escape)),
            ),
        )
        .run();
}
```

Behold, the world from ground level:

<img alt="Ground level" src="img/ground_level.png" />

Now go explore!

## Spawning config

By now, you've probably noticed that chunks can pop in and out near the camera sometimes, and maybe you've noticed som lag while turning the camera, as chunks spawn in. The default setting for BVW is to only spawn chunks that are in view, which can cause a bit of churn with a first person style camera.

Try adding this to the config:

```rust
fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
    ChunkDespawnStrategy::FarAway
}

fn min_despawn_distance(&self) -> u32 {
    3
}
```

`ChunkDespawnStrategy::FarAway` changes the behaviour so that no chunks are despawned unless they are further away than the spawning_distance (ie, chunks behind the camera are kept), and the `min_despawn_distance` makes it so that a radius of 3 chunks from the camera are always spawned regardless of their visibility.

These are two levers you can tweak to fine-tune performance. More chunks = more Bevy entities and heigher memory usage, but less visible churn.
