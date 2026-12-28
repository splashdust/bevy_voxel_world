---
title: Let there be dark
api:
  - VoxelWorldConfig
  - Emission
  - LightPropagation
  - LightRenderSettings
  - LightSmoothing
  - LevelCurve
---

## Light propagation

Cave diving is nice and all, but that uniform `GlobalAmbientLight` lighting is just so incredibly flat and boring. A cave is no differntly lit than the surface. That doesn't make any sense, an unlit cave should be dark.

So let there be dark!

To do this, we can turn on the `light_propagation` feature of `bevy_voxel_world`. In your `cargo.toml`, change the BVW dependency to:

```toml
bevy_voxel_world = { version = "0.21.0", features = ["light_propagation"] }
```

Then, in your `VoxelWorldConfig` implementation, add this to activate light propagation:

```rust
fn light_propagation(&self) -> Option<LightPropagation> {
    Some(LightPropagation::default())
}
```

There, that's better!

<img alt="A dark cave entrance" src="img/dark_cave.png" />

## Configuring light

Light propagation in BVW works by flood fill. The light is computed on the CPU and stored in a 3D texture which can then by read by the shader to render the light. Two sources of light propagate: Sky and voxel light. Sky light propagates from any columns that are open to the sky, and voxel light propagates from emissive voxels. We'll get to those in a bit!

Set `LightPropagation::rendering` to control how light appears on the faces of voxels. You can change these settings while the game runs without recalculating the light in any chunk.

```rust
fn light_propagation(&self) -> Option<LightPropagation> {
    Some(LightPropagation {
        sky_fill: None, // Controls how light spreads under overhangs. Turning it off makes less light enter the caves.
        rendering: LightRenderSettings {
            smoothing: LightSmoothing::Stepped, // Each voxel has a single shade.
            sky_falloff: LevelCurve::exponential(0.6), // Sets the brightness of each sky light level.
            minimum_brightness: 0.02, // Sets a minimum brightness. At 0.0, caves are pitch black beyond light reach.
            ..default()
        },
        ..default()
    })
}
```

There's a bunch more settings. A good way to explore them is to use the [`light_tuning` example](https://github.com/splashdust/bevy_voxel_world/tree/main/examples/light_tuning) from the [`bevy_voxel_world` repo](https://github.com/splashdust/bevy_voxel_world).

Clone the repo and run this from its root:

```rust
cargo run -r --example light_tuning --features=light_propagation,sub_grids
```

You can tweak the settings in the UI, then click "Print as Rust", and copy the settings struct from the terminal.

## Adding some atmosphere

The uniform grey sky still looks a bit dull though, so let's fix that while we're at it!

This look can be improved quite a bit by just changing the clear and ambient light color, and adding some fog.

First, pull in these from Bevy:

```rust
use bevy::pbr::{DistanceFog, FogFalloff};
```

Then, create a `ClearColor`:

```rust
const CLEAR_COLOR: ClearColor = ClearColor(Color::srgb(0.6, 0.7, 1.0));
```

And insert it on the App:

```rust
.insert_resource(CLEAR_COLOR)
```

And add a `DistanceFog` to the camera, using the same color:

```rust
DistanceFog {
    color: *CLEAR_COLOR,
    falloff: FogFalloff::Linear {
        start: 3.0 * 32.0, // Start 3 chunk-length from the camera
        end: 15.0 * 32.0, // And end at 15
    },
    ..default()
},
```

To get a slighty warmer scene, I also tweaked the `GlobalAmbientLight` slightly:

```rust
commands.insert_resource(GlobalAmbientLight {
    brightness: 1500.0,
    color: Color::srgb(1.0, 0.95, 0.85),
    ..default()
});
```

Better!

<img alt="Atmosphere" src="img/atmosphere.png" />

## Emissive voxels

Allright, so we got our dark caves. Now let's light em up!

Since we already have a lava material configured that we haven't used yet, let's make that one emissive.

To make a material emissive, add a `emissive_materials` in you `VoxelWorldConfig`:

```rust
fn emissive_materials(&self) -> Vec<(MyWorldMaterial, Emission)> {
    vec![(
        MyWorldMaterial::Lava,
        Emission::level(15.0).with_color(Color::srgb(1.0, 0.6, 0.4)),
    )]
}
```

This says how much light a material should emit, and which color it should have.

We also need a way to place the lava voxels. We can use `bevy_enhanced_input` again to set up a click action.

First, create an InputAction:

```rust
#[derive(InputAction)]
#[action_output(Vec3)]
struct PlaceLava;
```

Then add a group to the `Actions<PlayerInput>` on the player to bind it to left mouse click:

```rust
Action<PlaceLava>::new()
Bindings [ Binding(MouseButton::Left) ]
```

Then create the following observer to handle the lava placing action:

```rust
fn place_lava(
    _on: On<Complete<PlaceLava>>,
    camera: Single<&Transform, With<Camera3d>>,
    mut voxel_world: VoxelWorld<MyWorld>,
) {
    let transform = *camera;
    let eye = transform.translation;

    // Create a ray out from the center of the screen
    let ray = Ray3d::new(eye, transform.forward());

    // The we use the ray to find the voxel face it hit (position + normal)
    let Some(hit) = voxel_world.raycast(ray, &|_| true) else {
        return;
    };
    let Some(normal) = hit.normal else {
        return;
    };

    // And finally, call `set_voxel` to place a new voxel there.
    let at = hit.position + normal;
    voxel_world.set_voxel(at.as_ivec3(), WorldVoxel::Solid(MyWorldMaterial::Lava));
}
```

And register it on the app:

```rust
App::new()
    // ...
    .add_observer(place_lava)
    // ...
```

And behold, now you should be able to place glowing blocks of lava with the left mouse button!

<img alt="Glowing lava" src="img/lava.png" />

Now you can go explore the caves and place lava blocks to see where you go!

Try adding some `Bloom` to the camera to put a nice glow around the emissive voxels :)
