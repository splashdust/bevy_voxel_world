# Changelog

## 0.21.0

### Highlights

- The optional `world_file` feature supports loading and streaming authored worlds from [world files](https://github.com/splashdust/bevy_voxel_world/blob/main/README.md#world-files).
- [Voxel generators](https://github.com/splashdust/bevy_voxel_world/blob/main/website/guide/03-generation.md) now support asynchronous loading, fallback generators and updates to individual regions.
- [Material sets](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/materials.rs) let games change textures, colours, translucency and light emission at runtime.
- Orthographic cameras stream chunks across the full view. When cameras share a chunk, the finest requested level of detail wins.
- `ChunkSpawnStrategy::Close` reuses previous searches through uniform chunks to reduce work per frame.
- The default material supports configurable texture filtering and texture size limits.

### Fixes

- Chunks at the edge of the camera view stay visible. Blended faces sort correctly for each camera.
- Excess texture layers fall back to untextured faces on devices with lower limits.
- Lighting updates correctly after clearing many edits or editing air covered by a fill hint.

### Migrating from 0.20.0

The generator API replaces the voxel lookup delegate and separate fill hint hook. Material and light rendering now use `MaterialRenderSettings` and `LightRenderSettings`. Chunk meshes now pack ambient occlusion and the material slot into one vertex attribute.

See the [0.21 migration guide](https://github.com/splashdust/bevy_voxel_world/blob/main/docs/migrations/0.21.0.md) for breaking changes and before-and-after examples.

## 0.20.0

### Sub-grids

Add an off-by-default `sub_grids` feature.

A sub-grid is a set of voxels on a grid of its own, which a game moves freely against the world's grid: a ship, a vehicle, or a falling piece of rock.

Sub-grids can be created either from scratch, by creating an empty subgrid and editing its voxels, or by 'lifting' a portion of the world out in to a sub-grid. En example of the latter would be an overhang being broken of a cliff, or a tree branching being severed and falling to the ground (see the `light_mountain_house` example)

### Dislodged fragments

Another off-by-default feature called `dislodged_fragments` finds the voxels an edit cuts off from the rest of their grid. A world opts in by returning `FragmentDetection` settings from `VoxelWorldConfig::detect_dislodged_fragments`.

When a dislodged fragment is detected, a `FragmentDislodged<C>` message is sent, with its bounding box, its voxel count and `contains`. The largest piece of a cut keeps its place (typically that's the world itself).

When sub-grids are also enabled, `FragmentDetection::auto_lift` can be set to automatically turn dislodged fragments into sub-grids.

### Light colour

Voxel light can now take a colour. An emissive material declares it with `Emission::with_color`, and where light of several colours meets, the colours mix. A world whose emissive materials are all white does no colour computation, so performance should not be impacted unless colour is used.

The computational cost of coloured light grows mainly with these factors:

- The number of colours within propagation reach of each chunk (solving)
- The number of chunks where colours mix (memory)

### Translucent materials

A world can now declare some of its materials translucent, so the faces behind them show. It lists them from the new `VoxelWorldConfig::translucent_materials` hook, each with a `Translucency`:

- `Translucency::cutout()` for materials whose faces are fully opaque or fully clear at each point of the texture, like leaves and grates.
- `Translucency::blended()` for materials whose faces let part of what's behind them show through, like glass.
- `Translucency::multiplied()` for blended materials whose faces tint what's behind, for example stained glass.

In a world with `light_propagation`, a translucent material has a `LightFilter`, which dims the light passing through it, and can give that light a colour.

The cost of translucency grows with these factors:

- The number of chunks that hold translucent voxels (meshing and drawing)
- The number of chunks around the camera that hold blended faces, under `BlendedOrder::Sorted` (sorting as the camera moves)
- The number of light filters within light reach of each chunk, and whether they have a colour (solving)
- The number of loaded chunks, when the declaration changes (remeshing or relighting)

### One built-in mesher

The binary mesher is now the only built-in mesher, and block-mesh is no longer a dependency, so a game build no longer pulls in `ilattice`, `ndcopy` and a second `glam`. Every world whose meshing shape is at most a padded 64 voxels along each axis meshes and draws as before, with the same meshes.

A custom mesher now gets one `MeshingInput` and returns `ChunkMeshes`: see "Migrating from 0.19.3" below.

### Other changes

- A chunk meshing shape over a padded 64 voxels along an axis is resampled down to 64 by the built-in mesher, and the world warns once, naming the LOD level. A larger shape needs a custom mesher. Before, such shapes were meshed with block-mesh.
- `ChunkPublished` no longer fires for a remesh, which meshes the published voxels of a chunk again after a change of how a material draws, and publishes no voxel data. It still fires after every chunk task that publishes voxel data. `ChunkWillRemesh` fires before every chunk task, a remesh included.
- Spawning rays no longer pass through walls. A ray now leaves a chunk only through open space (air or translucent voxels) that connects to where it came in. So a world of caves spawns only the chunks the camera can see. Coarse chunks also stop waiting on finer chunks hidden behind walls before they retire. `VoxelWorldConfig::spawning_ray_passage` sets the rule: `RayPassage::FaceJoined` (default) for block meshes, `RayPassage::CornerJoined` for meshes drawn between voxel samples, and `RayPassage::AnyAir`, which passes any chunk that isn't fully opaque, as before.
- A chunk hinted as one translucent material spawns, and rays see through it.
- Voxel gizmos now draw in `PostUpdate`, after transform propagation, so a gizmo on a sub-grid stays on its voxel as the sub-grid moves.
- Spawning rays go through points spread evenly over each viewport rather than random ones.

### Bug fixes

- Fix: spawning rays visit every chunk they cross.
- Fix: spawning rays count only the chunks that can spawn.
- Fix: a voxel's top texture stays on its own top under a rotated `WorldRoot`. The default fragment shader now picks each face's top, side or bottom texture from `local_normal` instead of `world_normal`.
- Fix: all six circles of a voxel gizmo sit on the faces of the voxel it marks. Before, three sat at the centre of the diagonal neighbour and three at the voxel's centre.
- Fix: `debug_draw_chunks` puts each chunk's box through the chunk's whole transform, so the box stays on the chunk under a rotated or scaled `WorldRoot`.

### Migrating from 0.19.3

Only the cases below break.

#### 1. A custom vertex shader in an unlit world must write `local_position` and `local_normal`

This applies only to a custom vertex shader that feeds the crate's fragment shader. The outputs at locations 9 and 10 used to exist only in a lit world, and now exist in every world. A shader that declares them but never writes them still compiles, and shows the side texture on every face.

```wesl
// 0.19.3, unlit world: nothing to write

// now, in every world
out.local_position = vertex.position;
out.local_normal = vertex.normal;
```

#### 2. With `sub_grids`, a custom vertex shader in a lit world must write `world_grid_position`

A lit world's vertex shaders now also output `world_grid_position`, the centroid-sampled world position, at location 12 under the `SUB_GRIDS` shader def. The crate's fragment shaders read sub-grids' faces from it. A shader that declares the crate's output but never writes location 12 still compiles, and lights sub-grids' faces as if they were at the world's origin.

```wesl
// now, after out.world_position is set
@if(SUB_GRIDS)
out.world_grid_position = out.world_position.xyz;
```

#### 3. `LightPropagation` and `LightLook` have new fields

`LightPropagation` gains `skip_unreached_colors`, and with `sub_grids` also `sub_grid_sky`. `LightLook` gains `tinted_glow` and `tinted_reflections`. A `LightPropagation` or `LightLook` written out in full needs them, or `..default()`:

```rust
// now
LightPropagation {
    sky_reach: 15,
    ..default()
}
```

#### 4. The shader's `LightLevels` holds levels as `f32`, and light colours

A custom shader that builds a `LightLevels` or reads its levels as `vec3` must change. `voxel` and `own_voxel` are now `f32`, and `LightLevels` gains `voxel_color` and `own_voxel_color`, each with its brightest component 1, and white without `LIGHT_COLOR`. The shader's `voxel_falloff` takes and returns an `f32`.

```wesl
// 0.19.3: a vec3 of three equal levels
let around = voxel_falloff(levels.voxel);

// now: an f32 level, times its light colour
let around = voxel_falloff(levels.voxel) * levels.voxel_color;
```

#### 5. A meshing function takes `MeshingInput` and returns `ChunkMeshes`

`ChunkMeshingFn` takes one `MeshingInput` in place of four arguments, and returns `ChunkMeshes` in place of a `Mesh`. `MeshingInput` holds the voxels, the data and mesh shapes, the LOD level, the texture index mapper, and the face rules of the world in `MeshingMaterials`. A mesher whose faces are all opaque changes by one line:

```rust
// 0.19.3
Box::new(|voxels, data_shape, mesh_shape, texture_index_mapper| {
    (my_mesh(&voxels, &texture_index_mapper), None)
})

// now
Box::new(|input: MeshingInput<u8>| {
    (my_mesh(&input.voxels, &input.texture_index_mapper).into(), None)
})
```

#### 6. `generate_chunk_mesh` takes `&MeshingInput`

`generate_chunk_mesh` takes the input of the meshing function and returns `ChunkMeshes`. It resamples to the mesh shape, so `generate_chunk_mesh_for_shape` is gone. It also scales its texture coordinates by the LOD level, so a mesher that called `scale_texture_coordinates` after it must stop, or the texture shrinks on coarse chunks. `mesh_from_quads` is gone with block-mesh. `generate_chunk_mesh` and `default_chunk_meshing_delegate` now need a material index that is `Copy + Eq + Hash`, which every `MaterialIndex` already is.

```rust
// 0.19.3
let mut mesh = generate_chunk_mesh_for_shape(voxels, pos, data_shape, mesh_shape, mapper);
scale_texture_coordinates(&mut mesh, (1 << lod_level) as f32);

// now
let meshes = generate_chunk_mesh(&input);
```

#### 7. `WorldVoxel` no longer implements the traits of block-mesh

`WorldVoxel` no longer implements `Voxel` and `MergeVoxel` of block-mesh, which is no longer a dependency. A game that meshes with block-mesh depends on it itself, wraps `WorldVoxel` in a type of its own, and implements the traits for that type. The `custom_meshing` example shows the wrapper, `BlockVoxel`.

#### 8. The `LightLevels` of the shader gains `sky_color`

A custom shader that builds a `LightLevels` must pass `sky_color` as its last field: the colour sky light took from light filters, white without `SKY_COLOR`. A shader that only reads `LightLevels` doesn't change, and one that doesn't use Bevy PBR shows sky light as `sky_brightness(levels.sky) * levels.sky_color`. The shader functions `read_front`, `smoothed_read` and `eight_read` take a `sky_colors` argument, and the shader `LightLook` gains `tinted_reflections` as its last field, which breaks only a shader that declares its own copy of it.

```wesl
// before
LightLevels(sky, voxel, own_voxel, voxel_color, own_voxel_color)

// now
LightLevels(sky, voxel, own_voxel, voxel_color, own_voxel_color, vec3<f32>(1.0))
```

## 0.19.3

### Syncing and saving voxel edits

- Enable world sync for multiplayer use cases
- Make it easier to support save/load
- Support clearing the world
- Support batch edits, which improves performance when editing a larger volume of voxels in a single action

## 0.19.2

Add `light_propagation` feature

Light propagation sits behind the off-by-default `light_propagation` cargo feature, and a world can turn it on by returning settings from `VoxelWorldConfig::light_propagation`.

There are two kinds of light: Sky light and voxel light

- Sky light falls straight down from open sky and then spreads sideways under overhangs.
- Voxel light spreads out from emissive voxels.

Both kinds stop at solid voxels.

Each chunk works out its light in its own chunk task, then works it out again when neighbouring chunks or edits arrive, while chunks above LOD level 0 use a cheaper solve from their own cells. Shaders read the light from a 3D texture with one slot per chunk, so meshes stay shared.

For now only white light is supported, but regular colored Bevy lights can be used to add tint and glow. Colored light propagation in bevy_voxel_world may be added in a future update.

## 0.19.1

### Bug Fixes

- Each world's chunks now get that world's material and wait only for that world's voxel texture. Before, all worlds using the built-in voxel material, or the same custom material type, rendered with the material of the last `VoxelWorldPlugin` built, and shared its texture loading state.

- A world that lets the plugin create its custom material now always uses that material, so adding a `VoxelWorldMaterialHandle<M>` over the plugin's one no longer changes its chunks. To supply a handle yourself, return false from `VoxelWorldConfig::init_custom_materials`.

## 0.19

### Architecture

- Add `VoxelWorldSet<C>`, the system set in `PreUpdate` that runs world `C`. Order your systems after it to see this frame's chunks.

- Add `VoxelWorld::chunk_state`, which returns a chunk's `ChunkStatus`: `Pending`, `Generating`, `Ready` or `Retiring`.

- Add `ChunkPublished<C>`, fired whenever a chunk's voxel data is published, including after each remesh.

- `minimal()` worlds publish voxel data, so `get_voxel` and `ChunkWillSpawn` work without rendering.

- A chunk is despawned one frame after `ChunkWillDespawn`, so systems reading that message can still query it.

### LOD Updates

- Add `ChunkKey`, a chunk's position and LOD level. Chunk messages carry one, and `chunk_state` and `get_chunk_data` take one.

- Add `VoxelWorld::chunk_at`, which finds the finest spawned chunk covering a voxel.

- `LodLevel` is a level of detail: 0 is full detail, and a chunk at level `L` spans `CHUNK_SIZE << L` voxels on a side, contains the eight level `L - 1` chunks in that space, and by default samples every `1 << L` voxels.

- Chunks stream at the LOD level such that a far region needs no more chunks than a much smaller near one, and spawning rays cross far empty space in fewer steps. When a position’s level changes, chunks at the new level spawn first and the old ones retire once they’re covered (see the README’s Level of Detail section).

- Chunk tasks now start largest on screen first: chunks within min_despawn_distance of a camera, then the rest by distance divided by extent. Far coarse chunks therefore generate alongside near fine ones, and a world with only level 0 still generates nearest first.

- Added `VoxelWorldConfig::chunk_fill_hint` and `FillHint`, which let a world declare that a chunk is all one voxel type before it’s generated, so spawning rays pass through chunks hinted empty and stop at chunks hinted solid without spawning either.

- Voxel edits apply at every LOD level: a coarse chunk whose padded samples include an edited voxel regenerates with it.

- The default mesher scales its texture coordinates with the LOD level, so a texture keeps its size at every level.

### Optimizations

- Systems that use `VoxelWorld` can run in parallel, including ones that call `set_voxel`.

- Chunk data no longer waits for the voxel texture to load; only meshes do.

- Default mesher changed to a custom binary greedy mesher, about 1.5x faster than the old one. This also means bevy_voxel_world now uses greedy meshing by default, so flat faces are joined into larger quads.

- Chunks are generated nearest the camera first, and spawning rays stop at chunks that aren't generated yet instead of spawning everything behind them, so hidden chunks are less likely to spawn.

- Plus various minor optimizations here and there. Overall performance improvements of around 2.5x.

### Bug fixes

- Fix: a chunk edited every frame now publishes. Before, each edit cancelled its running task. See the `voxel_animation` example.

- Fix: when `set_voxel` sets a position more than once, the last voxel set wins, in `get_voxel` too. Setting an edited voxel to another voxel and back within a frame no longer remeshes its chunk.

- Fix: a voxel set to another material inside a chunk that is otherwise all one material stays in that chunk's data. Before, `get_chunk_data` reported the chunk's material there.

- Fix: spawning rays cover the whole viewport on high-DPI displays and with custom viewports.

- Fix: chunk positions round down at negative coordinates, so the right chunks spawn and stay around a camera there, and `ChunkData::has_voxel` works there.

- Fix: `ChunkSpawnStrategy::Close` with `FarAwayOrOutOfView` no longer spawns chunks that are despawned the next frame.

- Fix: with several cameras, a chunk's LOD level comes from the camera nearest the chunk.

### Migrating from 0.18

Go through these in order. `MyWorld` stands for your `VoxelWorldConfig` type.

#### 1. `VoxelWorld` has a second lifetime

```rust
// 0.18
fn my_system(voxel_world: VoxelWorld<'_, MyWorld>) {}

// 0.19
fn my_system(voxel_world: VoxelWorld<MyWorld>) {}
// or, with explicit lifetimes:
fn my_system(voxel_world: VoxelWorld<'_, '_, MyWorld>) {}
```

#### 2. `Chunk` fields are now methods

```rust
// 0.18
let position = chunk.position;
let lod_level = chunk.lod_level;

// 0.19
let position = chunk.position();
let lod_level = chunk.lod_level();
```

The same goes for `entity()`, `data_shape()` and `mesh_shape()`. The new `chunk.key()` returns the position and LOD level together as a `ChunkKey`.

#### 3. Chunk messages carry a `ChunkKey`, not an `IVec3`

This applies to `ChunkWillSpawn`, `ChunkWillDespawn`, `ChunkWillRemesh` and `ChunkWillUpdate`.

```rust
// 0.18
for msg in spawned.read() {
    let position: IVec3 = msg.chunk_key;
}

// 0.19
for msg in spawned.read() {
    let position: IVec3 = msg.chunk_key.position;
    let lod_level: LodLevel = msg.chunk_key.lod_level;
}
```

#### 4. `get_chunk_data` and `get_chunk_data_fn` take a `ChunkKey`

```rust
// 0.18
let data = voxel_world.get_chunk_data(chunk_pos);

// 0.19, for the level-0 chunk at a chunk position
let data = voxel_world.get_chunk_data(ChunkKey::new(chunk_pos, 0));

// 0.19, for whichever chunk covers a voxel, at any LOD level
let data = voxel_world
    .chunk_at(voxel_pos)
    .and_then(|key| voxel_world.get_chunk_data(key));
```

The closure returned by `get_chunk_data_fn` also takes a `ChunkKey` now.

#### 5. `get_chunk_data` returns `None` until a chunk's data is published

In 0.18 a chunk that had just spawned returned empty data. Now it returns `None` until its first chunk task has finished, and raycasts skip such chunks too. Read a new chunk's data when its `ChunkWillSpawn` arrives, since that message now fires once the data is published:

```rust
// 0.19
fn on_chunk_spawned(
    mut spawned: MessageReader<ChunkWillSpawn<MyWorld>>,
    voxel_world: VoxelWorld<MyWorld>,
) {
    for msg in spawned.read() {
        if let Some(data) = voxel_world.get_chunk_data(msg.chunk_key) {
            // ...
        }
    }
}
```

#### 6. `ChunkWillSpawn` fires once per chunk

In 0.18 `ChunkWillSpawn` also fired after every remesh. If your system relied on that, read `ChunkPublished` instead, which fires on the first publish and after every remesh:

```rust
// 0.18
fn on_chunk_changed(mut msgs: MessageReader<ChunkWillSpawn<MyWorld>>) {}

// 0.19
fn on_chunk_changed(mut msgs: MessageReader<ChunkPublished<MyWorld>>) {}
```

#### 7. `NeedsDespawn` is removed

Ask the voxel world for the chunk's state instead:

```rust
// 0.18
fn my_system(chunks: Query<&Chunk<MyWorld>, Without<NeedsDespawn>>) {
    for chunk in &chunks {
        // ...
    }
}

// 0.19
fn my_system(chunks: Query<&Chunk<MyWorld>>, voxel_world: VoxelWorld<MyWorld>) {
    for chunk in &chunks {
        if voxel_world.chunk_state(chunk.key()) == Some(ChunkStatus::Retiring) {
            continue;
        }
        // ...
    }
}
```

#### 8. `ChunkWillChangeLod` is removed

A chunk now keeps its LOD level for as long as it exists. When `chunk_lod` asks for another level, new chunks at that level spawn and the old chunk is despawned once they cover it.

#### 9. `ChunkRegenerateStrategy` is removed

Delete your `chunk_regenerate_strategy` override, if you have one:

```rust
// 0.18: delete this
fn chunk_regenerate_strategy(&self) -> ChunkRegenerateStrategy {
    ChunkRegenerateStrategy::Repopulate
}
```

A remesh after a voxel edit always reuses the chunk's generated voxels, as `ChunkRegenerateStrategy::Reuse` did.

#### 10. `chunk_lod` returns a LOD level, not a sample stride

In 0.18 you returned a stride and turned it into a smaller shape yourself. Now level `L` means a chunk `CHUNK_SIZE << L` voxels wide, sampled every `1 << L` voxels with the default shapes. Return `0, 1, 2, 3` where you returned strides of `1, 2, 4, 8`, and delete the shape overrides that divided by the stride:

```rust
// 0.18
fn chunk_lod(&self, chunk_position: IVec3, _previous_lod: Option<LodLevel>, camera_position: Vec3) -> LodLevel {
    let distance = chunk_position.as_vec3().distance((camera_position / CHUNK_SIZE_F).floor());
    if distance < 10.0 {
        1
    } else if distance < 25.0 {
        2
    } else {
        4
    }
}

fn chunk_data_shape(&self, lod_level: LodLevel) -> UVec3 {
    padded_chunk_shape_uniform(CHUNK_SIZE_U / lod_level.max(1) as u32)
}

fn chunk_meshing_shape(&self, lod_level: LodLevel) -> UVec3 {
    padded_chunk_shape_uniform(CHUNK_SIZE_U / lod_level.max(1) as u32)
}

// 0.19: no chunk_data_shape or chunk_meshing_shape overrides
fn chunk_lod(&self, chunk_position: IVec3, _previous_lod: Option<LodLevel>, camera_position: Vec3) -> LodLevel {
    let distance = chunk_position.as_vec3().distance((camera_position / CHUNK_SIZE_F).floor());
    if distance < 10.0 {
        0
    } else if distance < 25.0 {
        1
    } else {
        2
    }
}
```

#### 11. A custom mesher used with LOD levels should scale its texture coordinates

The mesh your `chunk_meshing_delegate` returns is built as for a level-0 chunk, and the crate scales it up to the size of a chunk above level 0. Only the positions are scaled. If your texture coordinates advance by one per voxel, scale them yourself so the texture keeps its size, as the default mesher does:

```rust
// 0.19, inside your chunk_meshing_delegate, where `lod_level` is the
// delegate's second argument
use bevy_voxel_world::custom_meshing::scale_texture_coordinates;

let mut mesh = build_my_mesh(voxels);
scale_texture_coordinates(&mut mesh, (1 << lod_level) as f32);
```

#### 12. A custom material needs a repeating texture sampler

The default mesher now merges flat faces into larger quads. Texture coordinates still advance by one per voxel, so on a quad they run from 0 to the quad's width and height, not from 0 to 1. The built-in material handles this. A custom material that samples a texture with these coordinates must set its sampler to repeat:

```rust
// 0.19
image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
    address_mode_u: ImageAddressMode::Repeat,
    address_mode_v: ImageAddressMode::Repeat,
    ..default()
});
```

#### 13. `ChunkDespawnStrategy::FarAwayOrOutOfView` now despawns chunks out of view

This is the default strategy. In 0.18 a bug kept every chunk within `spawning_distance`, in view or not. Now chunks out of view are despawned unless they are within `min_despawn_distance` of a camera. To keep the 0.18 behaviour:

```rust
// 0.19
fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
    ChunkDespawnStrategy::FarAway
}
```

## 0.18

- Update to Bevy 0.20

## 0.17

- Update to Bevy 0.19

## 0.16

- Fix: `set_voxel` now queues loaded neighboring chunks for remeshing when a changed voxel is part of their padded chunk data. This keeps meshes correct across chunk boundaries without requiring user code to manually mark adjacent chunks.
- Fix issue with voxel textures with a single texture index.
- Use minimal bevy features in cargo manifest
- Adds WASM support
- Add support for multiple voxelworld cameras (i.e, spawn chunks at multiple locations)

Thanks to @nathanaelneveux

## 0.15.1

- Fix: `set_voxel` no longer triggers a chunk remesh when the written value is identical to the current value. Previously, writing the same voxel value every frame would cause perpetual remesh cancellation — the in-progress async meshing task was dropped each frame before completion, preventing the chunk from ever rendering.

## 0.15.0

- Upgrade to Bevy 0.18

Thanks to @AndreRoelofs

## 0.14.0

- Introduce per-chunk level-of-detail and configurable chunk shapes
- Add `ChunkRegenerateStrategy`
- Add `max_active_chunk_threads()` and `attach_chunks_to_root()` knobs for better control over task-pool pressure and transform hierarchy costs.

Thanks to @nathanaelneveux

## 0.13.0

- Upgrade to Bevy 0.17
- Ensure Linux CI installs the required Wayland dependencies

Thanks to @nathanaelneveux

## 0.12.0

- Upgrade to Bevy 0.16 (thanks to @GabrielCarpr)

## 0.11.0

- Adds possibility of customizing the meshing step through a `chunk_meshing_delegate` function in the config.
- Add possibility to insert components bundles from meshing function.
- Makes various types and functions associated with meshing public.

Breaking Changes:

- `type ChunkUserBundle` now needs to be implemented for `VoxelWorldConfig`:

```rust
impl VoxelWorldConfig for MainWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();
    ...
}
```

## 0.10.2

- `ChunkData` is now public. You can get the data for a chunk by calling `voxel_world.get_chunk_data(chunk_pos)`
- `get_closest_surface_voxel`, `get_random_surface_voxel` and `get_surface_voxel_at_2d_pos` have been deprecated. It's better to use ray-casting instead to find voxels according to your needs.
- A system for debug-drawing chunks have been added. This can be used to visualize chunk boundaries in the world.
- Add `ChunkWillUpdate` event which is fired when `set_voxel` has been called
- Fix an error in the events that caused events to fire incorrectly.

## 0.10.1

Fix crash on macOS (#43)

## 0.10.0

Upgrade to Bevy 0.15

Thanks to @Touma-Kazusa2 for contributing this release

## 0.9.0

Use a generic type for voxel material index. See the `textures_custom_idx.rs` example for details on how this can be used.

Breaking Changes:

- `type MaterialIndex` now needs to be implemented for `VoxelWorldConfig`:

```rust
impl VoxelWorldConfig for MainWorld {
    type MaterialIndex = u8;
    ...
}
```

## 0.8.1

Add some debug drawing helpers

## 0.8.0

Upgrade to Bevy 0.14

Thanks to @JohnathanFL for contributing this release

## 0.7.0

New features:

- Added `voxel_line_traversal` and `voxel_cartesian_traversal` for versatile and fast traversal of the voxel grid (#24)
- Created a new bevy_voxel_world::traversal_alg module to make it easy for crate users to import those algorithms (#24)
- Rewrite of `raycast` using the traversal algorithm. (#25)

Breaking changes:

- `VoxelRaycastResult.normal` is now wrapped in an `Option<Vec3>`

Thanks to @dtaralla for contributing to this release!

## 0.6.0

New features:

- Add function that returns a sendable raycast function (3335f30)
- Add WorldConfig constraint to the Chunk events (ebbd03d)
- Add World Config type parameter to the VoxelWorldCamera and CameraInfo (0349632)
- Spawn chunks on a root node and add `init_root`callback (6e5df25, f1fc4c6, a0fc663)

Breaking changes:

- Move raycast functions to main VoxelWorld system param (262b124)

Thanks to @aligator for contributing to this release!

## 0.5.1

Fix lingering meshes when an existing chunk is emptied of voxels

## 0.5.0

Add support for multiple parallell world instances

**Breaking changes:**

Configuration is now supplied when adding the plugin

```rust
// First declare a config struct. It needs to derive `Resource`, `Clone` and `Default`
#[derive(Resource, Clone, Default)]
struct MyWorld;

// Then implement the `VoxelWorldConfig` trait for it:
impl VoxelWorldConfig for MyWorld {
    // All the trait methods have defaults, so you only need to add the ones you want to alter
    fn spawning_distance(&self) -> u32 {
       15
    }
}
```

Then when adding the plugin:

```rust
.add_plugins(VoxelWorldPlugin::with_config(MyWorld))
```

If you don't want to change any default config, you can simply do this:

```rust
.add_plugins(VoxelWorldPlugin::default())
```

Adding multiple worlds follows the same pattern. Just create different configuration structs and add a `VoxelWorldPlugin` for each.

```rust
.add_plugins(VoxelWorldPlugin::with_config(MyOtherWorld))
```

Each world instance can have it's own configuration and will keep track of it's own set of voxel data and chunks.

### The `VoxelWorld` system param now needs a type parameter to specify which world instance you want to select

The configuration struct adds the config values and its type also acts as a marker for the world instance.

```rust
fn my_system(
  my_voxel_world: VoxelWorld<MyWorld>,
  my_other_voxel_world: VoxelWorld<MyOtherWorld>
) {
  // Set a voxel in `my_voxel_world`
  my_voxel_world.set_voxel(pos, WorldVoxel::Solid(voxel_type))

  // Set a voxel in `my_other_voxel_world`
  my_other_voxel_world.set_voxel(pos, WorldVoxel::Solid(voxel_type))
}
```

If you initialized the plugin with `::default()`, you still need to explicitly specify the instance as `DefaultWorld`:

```rust
fn my_system(voxel_world: VoxelWorld<DefaultWorld>) { ... }
```

The `VoxelWorldRaycast` system param now also requires the same config type paramter as described above.

## 0.4.0

- Update to Bevy 0.13

## 0.3.6

- Fix some issues with ray casting

## 0.3.5

- Add support for using custom Bevy materials. This makes it easy to use custom shaders with `bevy_voxel_world`.
- Add a built-in method for ray casting into the world. Usefull if you want to know which voxe is under the mouse cursor for instance.

## 0.3.4

- Avoid issues with chuck entities that have already been despawned, by using `try_insert` instead of regular `insert`. #12 & #14

## 0.3.3

- Defer `ChunkWillSpawn` event until buffers are applied. Fixes issues caused by the event getting fired before the chunk data can actually be looked up.
- Fix texture bleeding issue on negative Y faces (#10)

## 0.3.2

- Performance improvements:
  - More granular resources for more parallelization opportunities.
  - Pre-calculate hash for voxels array for faster mesh cache lookups
  - Buffered iserts/updates and removes for ChunkMap, to reduce time spent waiting to aquire RwLock.

## 0.3.1

- Add lookup map for mesh handles. This allows `bevy_voxel_world` to re-use mesh handles for identical chunks and thereby utilising Bevy's automatic instancing while also avoiding redundant meshing.
- Change the default chunk discovery algorith to only use ray cating. This uses less CPU than the previous flood fill method, and also works with larger spawn distances. The flood fill method can still be used by setting `ChunkSpawnStrategy::Close`
- Add various config options for tuning spawning behaviour for different needs.

## 0.3.0

- Update to Bevy 0.12

## 0.2.2

- Fix an issue where filled underground chunks would never get meshed, even if they were modified
- `ChunkWillSpawn` event now only fire when actually meshed chunks spawn, preventing massive spam of this event.

## 0.2.1

- Move voxel data to `ChunkMap` instead of the `Chunk` component. This makes `get_voxel()` much faster, because we don't need to `collect()` all the `Chunk`s to find the correct voxel data.

## 0.2.0

- Rewrite spawning system\
   The old system would just spawn a cubic volume of chunks with a fixed height of 2 chunks. The new system spawns a spherical volume instead, and uses a combination of ray casting and flood fill to minimize the amount of work needed to find unspawned chunks within the volume.
- Add `ChunkDespawnStrategy` config option\
   Configure wheter chunks should despawned when not in view, or only when outside of `spawning_distance`

## 0.1.0

Initial release
