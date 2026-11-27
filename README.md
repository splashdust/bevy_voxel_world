# bevy_voxel_world

[![Crates.io](https://img.shields.io/crates/v/bevy_voxel_world.svg)](https://crates.io/crates/bevy_voxel_world)
[![License](https://img.shields.io/badge/license-MIT%2FApache-blue.svg)](https://github.com/bevyengine/bevy#license)
[![Bevy tracking](https://img.shields.io/badge/Bevy%20tracking-released%20version-lightblue)](https://github.com/bevyengine/bevy/blob/main/docs/plugins_guidelines.md#main-branch-tracking)

---

## What is `bevy_voxel_world`

This plugin makes it easy to generate and modify voxel terrains in Bevy. `bevy_voxel_world` handles multithreaded meshing, chunk spawning/despawning, texture mapping and provides an easy to use API that can be accessed from any system.

<img width="700" height="389" alt="" src="https://raw.githubusercontent.com/splashdust/bevy_voxel_world/main/assets/readme/bombs.webp" />

```bash
$ cargo run -r --example bombs
```

The world can be controlled in two main ways: through a terrain lookup function, and directly by `set_voxel` and `get_voxel` functions. The world has two "layers" of voxel information, one that is procedural and determined by the terrain lookup function, and one that is controlled by `set_voxel` and persisted in a `HashMap`. The persistent layer always overrides the procedural layer. This way, the world can be infinitely large, but we only need to store information about voxels that are deliberately changed. In the current implementation, the proceduaral layer is cached for spawned chunks, so it may still use a lot of memory if the spawning distance is large.

For an example on how to use a terrain lookup function, see [this example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/noise_terrain.rs).

## Basic setup

Create a configuration struct for your world:

```rust
#[derive(Resource, Clone, Default)]
struct MyWorld;

impl VoxelWorldConfig for MyWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    // All options have defaults, so you only need to add the ones you want to modify.
    // For a full list, see src/configuration.rs
    fn spawning_distance(&self) -> u32 {
        25
    }
}
```

Then add the plugin with your config:

```rust
.add_plugins(VoxelWorldPlugin::with_config(MyWorld))
```

The config struct does two things:

- It supplies the configuration values
- Its type also acts as a world instance identifier. This means that you can create multiple worlds by adding multiple instances of the plugin as long as each instance has a unique configuration struct. [Here's an example of two worlds using different materials](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/multiple_worlds.rs)

## Accessing the world

To access a voxel world instance in a system, you can use the `VoxelWorld` system param. `VoxelWorld` take one type parameter, which is the configuration struct for the world you want to access.

The `set_voxel` and `get_voxel` access functions can be used to manipulate the voxel data in the world.

```rust
fn my_system(mut voxel_world: VoxelWorld<MyWorld>) {
    voxel_world.set_voxel(IVec3 { ... }, WorldVoxel::Solid(0));
}
```

This will update the voxel value at the given location in the persisting `HashMap`, and cause `bevy_voxel_world` to queue the affected chunk for re-meshing.

Voxels are keyed by their XYZ coordinate in the world, specified by an `IVec3`. The type of voxel is specified by the `WorldVoxel` type. A voxel can be `Unset`, `Air` or `Solid`.

<img width="800" height="445" alt="" src="https://raw.githubusercontent.com/splashdust/bevy_voxel_world/main/assets/readme/voxel_animation.webp" />

## Voxel materials

`Solid` voxels holds a material type value. You can configure the type of the material index, but it's advisable to keep it small (like `u8`), since each voxel will hold one of these values. Material types can easily be mapped to indexes in a 2d texture array though a mapping callback. The mapping callback always returns a `[u32; 3]` which is passed along to the shader.

A custom array texture can be supplied in the config. It should be image with a size of `W x (W * n)`, where `n` is the number of indexes. So an array of 4 16x16 px textures would be 16x64 px in size. The number of indexes is specified in the second parameter.

Then, to map out which indexes belong to which material type, you can supply a `texture_index_mapper` callback:

```rust
impl VoxelWorldConfig for MyWorld {
    // In this example we use a `u8` for the index.
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn texture_index_mapper(&self) -> Arc<dyn Fn(u8) -> [u32; 3] + Send + Sync> {
        Arc::new(|vox_mat: u8| match vox_mat {
            SNOWY_BRICK => [0, 1, 2],
            FULL_BRICK => [2, 2, 2],
            GRASS | _ => [3, 3, 3],
        })
    }

    fn voxel_texture(&self) -> Option<(String, u32)> {
        Some(("example_voxel_texture.png".into(), 4)) // Array texture with 4 indexes
    }
}
```

The `texture_index_mapper` callback is supplied with a material type and should return an array with three values. The values indicate which texture index maps to `[top, sides, bottom]` of a voxel.

See the [textures example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/textures.rs) for a runnable example of this.

<img width="558" alt src="https://github.com/splashdust/bevy_voxel_world/assets/428824/382fdcf7-9d70-4432-b2ba-18479d34346f">

### Custom shader support

If you need to customize materials futher, you can use `.with_material(MyCustomVoxelMaterial)`, when adding the plugin, to register your own Bevy material. This allows you to use your own custom shader with `bevy_voxel_world`. See [this example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/custom_material.rs) for more details.

## Translucency

<img width="800" alt="" src="https://raw.githubusercontent.com/splashdust/bevy_voxel_world/main/examples/translucency.png" />

A world can declare some of its materials translucent, so the faces behind them show: leaves, grates, glass and water. Every other material stays opaque, and a world that declares none draws as before.

```rust
impl VoxelWorldConfig for MyWorld {
    // ...
    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        vec![
            (LEAVES, Translucency::cutout()),
            (GLASS, Translucency::blended()),
            (STAINED_GLASS, Translucency::multiplied()),
        ]
    }
}
```

There are two kinds of translucent material:

- A **cutout** material, such as leaves, is fully opaque or fully clear at each point of its faces, by the alpha of its texture.
- A **blended** material, such as glass or water, lets part of what's behind it show through. A blended material can also be drawn **multiplied**, as stained glass is: its faces darken and tint what's behind them, and add no light of their own.

Each `Translucency` also says whether the faces between two voxels of the same material show, whether each face beside air also shows from inside the voxel, and how the material takes part in ambient occlusion. A wall of glass hides those inner faces, so it reads as one pane, while a canopy of leaves shows them. A lone block of glass shows its back faces, so its far sides show through its near ones. `VoxelWorldConfig::translucent_look` holds the settings for every translucent face of a world: mips for the texture, alpha to coverage, the order blended faces draw in, and shadows from blended faces.

In a lit world, each translucent material also has a `LightFilter`, which dims light passing through it and can give the light a colour. Leaves at `LightFilter::dim(1.0)` shade the ground under a canopy, and red glass lays red light on the floor behind it. A filter never adds light. A filter with a colour makes the world compute light colours, as an emissive material with a colour does.

A world built with its own Bevy material gives that material its translucent variants through `VoxelWorldPlugin::with_translucent_variants`. A world that draws with the built-in material, or with `StandardMaterial`, needs nothing more.

The cost of translucency grows with the number of chunks that hold translucent voxels, and in a lit world with the number of light filters within light reach of each chunk. Light passing a coloured filter costs more than light passing a colourless one. Blended faces are sorted again as the camera moves, so they also cost time with each move, growing with the number of chunks around the camera that hold them. Every setting is documented on `Translucency`, `LightFilter` and `TranslucentLook`.

The [`translucency` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/translucency/main.rs) shows a Gothic cathedral by a river, with stained glass, clear glass, water and leaves. Its panel puts every setting beside the place in the world where it shows best. Built with `light_propagation`, light also passes through each material by its light filter.

```bash
$ cargo run -r --example translucency
$ cargo run -r --example translucency --features light_propagation
```

## Ray casting

To find a voxel location in the world from a pixel location on the screen, for example the mouse location, you can ray cast into the voxel world.

```rust
fn do_something_with_mouse_voxel_pos(
    voxel_world: VoxelWorld<MyWorld>,
    camera_info: Query<(&Camera, &GlobalTransform), With<VoxelWorldCamera<MyWorld>>>,
    mut cursor_evr: EventReader<CursorMoved>,
) {
    for ev in cursor_evr.read() {
        // Get a ray from the cursor position into the world
        let (camera, cam_gtf) = camera_info.single();
        let Some(ray) = camera.viewport_to_world(cam_gtf, ev.position) else {
            return;
        };

        if let Some(result) = voxel_world.raycast(ray, &|(_pos, _vox)| true) {
            // result.position will be the world location of the voxel as a Vec3
            // To get the empty location next to the voxel in the direction of the surface where the ray intersected you can use result.normal:
            // let empty_pos = result.position + result.normal;
        }
    }
}
```

See this [full example of ray casting](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/ray_cast.rs) for more details.

## Custom meshing

Custom meshing is supported through a delegate function that can be specified in the config. The delegate makes a meshing function for each chunk, which runs on a thread in the task pool. The meshing function gets a `MeshingInput`, holding the voxels of the chunk, its shapes, its LOD level, the texture index mapper and the face rules of the world, and returns the meshes of the chunk as `ChunkMeshes`. A mesher whose faces are all opaque returns `mesh.into()`. A mesher that only adds to the built-in one calls `generate_chunk_mesh(&input)`.

The meshing function can also return a Bevy component or bundle that will be inserted along with the mesh. This is useful for generating additional data based on the meshing data, such as nav meshes. It can be beneficial to do all such processing at once, while the voxel data is already hot in the caches.

The crate no longer builds in [block-mesh](https://crates.io/crates/block-mesh). A game that meshes with it wraps `WorldVoxel` in a type of its own and implements the block-mesh traits for that type, since Rust forbids implementing a trait of one crate for a type of another. The `custom_meshing` example shows the wrapper, `BlockVoxel`.

See this [full example of custom meshing](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/custom_meshing.rs) for more details.

<img width="558" src="https://github.com/user-attachments/assets/13f46fd6-81a8-4c93-943c-9c5fc7b9b38e"/>

### Other shapes

<img width="800" height="445" alt="" src="https://raw.githubusercontent.com/splashdust/bevy_voxel_world/main/assets/readme/marching_cubes.webp" />

The delegate doesn't have to produce cubical voxels. The [marching cubes example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/marching_cubes.rs) turns each chunk's voxels into a density field and extracts a smooth surface with the [transvoxel](https://crates.io/crates/transvoxel) crate, rendered with a `StandardMaterial` and vertex colours instead of the default voxel material.

## Level of Detail

<img width="800" height="445" alt="" src="https://raw.githubusercontent.com/splashdust/bevy_voxel_world/main/assets/readme/noise_terrain_lod.webp" />

Every chunk has a LOD level. A level-0 chunk is 32 voxels on a side and samples every voxel. A chunk at level `L` is `32 << L` voxels on a side and, by default, samples every `1 << L` voxels, so it holds as many samples as a level-0 chunk. Far regions therefore cost about as much as near ones, which lets a world stream out to a distant horizon.

To use LOD levels, override `VoxelWorldConfig::chunk_lod` and return the level wanted at a chunk position. The default returns `0` everywhere. The level must not get finer with distance. Check out the `noise_terrain_lod` example to see this in action.

When the level at a position changes, chunks at the new level spawn first, and the old ones are despawned once the new ones cover them, so no hole opens.

A chunk is addressed by a `ChunkKey`, which holds its position and its level. Chunk messages carry one, and `VoxelWorld::chunk_at` returns the key of the finest chunk covering a voxel.

Other `VoxelWorldConfig` methods that matter with LOD levels:

- `chunk_data_shape` and `chunk_meshing_shape` can be used for sampling a level more or less densely than the default.
- `voxel_lookup_delegate` is called with world positions, so it works unchanged at every level.
- `chunk_meshing_delegate` builds its mesh as for a level-0 chunk, and the crate scales it to the chunk's size. `generate_chunk_mesh` already scales its texture coordinates by the LOD level. A custom mesher that builds its own mesh should scale its texture coordinates with `scale_texture_coordinates`.
- `chunk_fill_hint` is an opt-in optimization that lets a world hint at the contents of a chunk. By hinting that a chunk is all air or all one material, the chunk streaming policy can decide to skip over it, or to stop at it when the material is opaque, thereby avoiding unnecessary work.

The consuming code is responsible for hiding seams between levels. `examples/noise_terrain_lod.rs` streams terrain 500 chunks out in six levels, uses fill hints, and hides cracks with skirts by returning `WorldVoxel::Unset` in the padding of its level-1 chunks.

## Light propagation

`bevy_voxel_world` supports voxel light propagation through an opt-in crate feature: `light_propagation`

```bash
$ cargo add bevy_voxel_world --features light_propagation
```

Two kinds of light propagates: Sky light and voxel light

- Sky light falls straight down from open sky and then spreads sideways under overhangs.
- Voxel light spreads out from emissive voxels.

### Enable light propagation

A world opts in on its own by returning a config:

```rust
impl VoxelWorldConfig for MyWorld {
    // ...
    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }

    fn emissive_materials(&self) -> Vec<(u8, Emission)> {
        vec![(LAMP, Emission::level(15.0))]
    }
}
```

By default, the `light_propagation` method returns `None`, which means no light computaion is done, and no performance cost is payed.

When Some config is returned, the light calculations are performed in the chunk tasks, and chunk computation will be slightly slower as a result.

Every setting is documented in [`LightPropagation`](https://docs.rs/bevy_voxel_world/latest/bevy_voxel_world/prelude/struct.LightPropagation.html), along with what light can't do. The [`light_tuning` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/light_tuning/main.rs) puts every setting in a panel that says what it does and where in its world to look for the change. Use the example to test out values interactiely to better understand the config options.

```bash
$ cargo run -r --example light_tuning --features light_propagation,sub_grids
```

### Light demo

The [`light_mountain_house` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/light_mountain_house.rs) demoes the `light_propagation` feature, with coloured light from its lanterns, hearth and crystals, together with Bevy's atmosphere and fog, and let's the player ad and remove regular and emissive voxels to see how lighting propagates. Its trees can be felled, which uses the `sub_grids` and `dislodged_fragments` features too.

<img width="800" height="445" alt="" src="https://raw.githubusercontent.com/splashdust/bevy_voxel_world/main/assets/readme/house.webp" />

```bash
$ cargo run -r --example light_mountain_house --features light_propagation,sub_grids,dislodged_fragments
```

## Syncing and saving voxel edits

Every commit of voxel edits writes an `EditsCommitted<C>` message for each level-0 chunk whose edits changed, carrying an `EditDelta`: the chunk's changed voxels and its edit sequence after them. This can be used to move edits to another world, over a network or into a save file.

```rust
// On the server: forward each committed delta to the clients that need it.
fn forward(mut committed: MessageReader<EditsCommitted<MyWorld>>) {
    for message in committed.read() {
        send_to_clients(&message.delta);
    }
}

// On a client: apply each delta that arrives.
fn receive(mut voxel_world: VoxelWorld<MyWorld>) {
    for delta in received_deltas() {
        if let Err(gap) = voxel_world.apply_delta(delta) {
            // A delta for this chunk went missing: ask the server for
            // `full_delta(gap.chunk)` and apply that.
            request_full_delta(gap.chunk);
        }
    }
}
```

A save is the `full_delta` of each chunk in `edited_chunks`, and a load is `forget_edits` followed by `apply_delta` for each saved delta. `clear_voxels_in` and `clear_edits` remove edits and reach other worlds as full deltas, and `regenerate_chunks` makes chunks look up their voxels again after the world's generator changes, for example to a new seed.

The opt-in `serde` feature serialises voxels and deltas in any format. The [`edits` module docs](https://docs.rs/bevy_voxel_world/latest/bevy_voxel_world/edits/index.html) describe the rule a delta is applied by, the channel it assumes, the join, gap and heartbeat flows, and the serialised layout.

The [`multiplayer_loopback` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/multiplayer_loopback.rs) runs a server and two clients in one app over a fake network, and the [`save_load` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/save_load.rs) saves edits and the terrain seed to a file and loads them back.

```bash
$ cargo run -r --example multiplayer_loopback --features serde,sub_grids
$ cargo run -r --example save_load --features serde,sub_grids
```

Both examples also lift and stamp sub-grids, so they need the `sub_grids` feature too.

## Sub-grids

A sub-grid is a set of voxels on a grid of its own, with its own transform, that moves freely against the world's grid: a ship, a vehicle, a falling piece of rock. It sits behind the opt-in `sub_grids` feature.

```bash
$ cargo add bevy_voxel_world --features sub_grids
```

Sub-grids can be created either from scratch, by creating an empty sub-grid and editing its voxels, or by 'lifting' a portion of the world out in to a sub-grid. En example of the latter would be an overhang being broken of a cliff, or a tree branching being severed and falling to the ground (see the `light_mountain_house` example)

In a lit world, sug-grids are lit by their own lights, the sky, and lights from the regular world. However, lights in sub-grids does not light the regular world or other sub-grids. Regular Bevy lights can be added to achive that instead.

Main ways to interact with sub-grids are:

- `VoxelWorld::spawn_sub_grid` creaes an empty sub-grid.
- `VoxelWorld::grid` and `VoxelWorld::grid_mut` returns an access object with `set_voxel` methods, so the grid can be edited the same way as the regular world.
- `VoxelWorld::lift` grabs a range of voxels from the world and make a sub-grid from them, leaving air behind in the parent world.
- `VoxelWorld::stamp` writes a sub-grid's voxels back into any other grid at the nearest pose that lines up with it.
- `VoxelWorld::raycast_grids` casts a ray through every grid, including the regular world.

A sub-grid has no generator, so every voxel it holds is a voxel edit. It has chunks of its own, built by the world's chunk tasks, mesher and material, and its chunks are children of its entity, so they move with it.

The [`sub_grids` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/sub_grids.rs) walks through and demos the feature.

```bash
$ cargo run -r --example sub_grids --features sub_grids,dislodged_fragments,light_propagation
```

## Dislodged fragments

Another off-by-default feature called `dislodged_fragments` finds the voxels an edit cuts off from the rest of their grid. A world opts in by returning `FragmentDetection` settings from `VoxelWorldConfig::detect_dislodged_fragments`.

When a dislodged fragment is detected, a `FragmentDislodged<C>` message is sent, with its bounding box, its voxel count and `contains`. The largest piece of a cut keeps its place (typically that's the world itself).

When sub-grids are also enabled, `FragmentDetection::auto_lift` can be set to automatically turn dislodged fragments into sub-grids.

The [`sub_grids` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/sub_grids.rs) lifts each piece you cut off a pillar or a rod, and the [`light_mountain_house` example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/light_mountain_house.rs) fells a tree when you cut through its trunk.

```bash
$ cargo run -r --example sub_grids --features sub_grids,dislodged_fragments,light_propagation
$ cargo run -r --example light_mountain_house --features light_propagation,sub_grids,dislodged_fragments
```

## AI Disclosure

From version 0.19.0 of `bevy_voxel_world`, AI has been used to implement new features, optimize existing ones and write some documentation (such as release notes). On prior versions, AI was used only sparingly for some of the upgrade work to keep up with Bevy versions.

Increased use of AI makes it possible for me to keep working on this crate, despite having very limited time to do so.

This note is here so that those who wish can steer clear of AI. Use versions prior to the one mentioned above, and feel free to fork or copy an earlier version if you wish to have a version of this crate untouched by AI.

## Contribution policy

AI written contributions are accepted. Code quality, such as maintainability, clarity, performance, and so on, still matter as much as they always have. It remains important to maintain sane abstractions and to understand how the code works. I may reject PRs that are hard to understand, are messy, or lack clear goal or architecture.

Please do disclose in the PR description where and how AI was used. It's also fine to let agents co-author commits. Doing so makes it clear which commits were written by AI.

It may sometimes take up to a month or so before I have a chance to process new PRs, especially during summer.

---

### Bevy compatibility

| bevy | bevy_voxel_world |
| ---- | ---------------- |
| 0.20 | ^0.18.0          |
| 0.19 | 0.17.0           |
| 0.18 | 0.15.0           |
| 0.17 | 0.13.0           |
| 0.16 | 0.12.0           |
| 0.15 | 0.10.0           |
| 0.14 | 0.8.0            |
| 0.13 | 0.4.0            |
| 0.12 | 0.3.6            |
| 0.11 | 0.2.2            |
