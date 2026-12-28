---
title: Texturing
api:
  - VoxelWorldConfig
  - VoxelMaterial
  - MaterialSet
  - MaterialImage
  - MaterialRenderSettings
---

## Texturing your world

Infinite green sine hills looses their appeal quite quickly, especially when they're all the same color. In this chapter we'll look at how you can bring different materials with their own unique textures into the world.

To do this, we'll declare a few different materials, and load up an array texture to represent them.

This is the texture we'll use:
<center><img alt="An array texture" src="img/texturing.png" /></center>

You can right click on the image and download it. Put it in the `assets/` directory, where the Bevy asset loader will find it by convention. This texture was generated from a Python script written by Claude Code, so feel free to use it how ever you like.

This is a fairly low-res texture, and it gives a pixelated style to the voxels. However, you can use any resolution you want for a texture. It will scale to fit automatically.

## Setting up materials

First, we'll declare an `enum` that holds our different materials:

```rust
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Default)]
enum MyWorldMaterial {
    #[default]
    Grass,
    Dirt,
    Stone,
    Snow,
    SnowyStone,
    Lava
}
```

This `enum` is how we'll distinguish which material a voxel is made of.

Then, we need to let our `VoxelWorldConfig` know the type of our material Enum:

```rust
impl VoxelWorldConfig for MyWorld {
    type MaterialIndex = MyWorldMaterial; // <- Like this
    type ChunkUserBundle = ();
    // ...
}
```

## Setting up and mapping the textures

Now that we have declared a material `enum`, we need to say which textures each material should use. So we need to load the PNG image for the texture and set up a `texture_index_mapper` function in our config.

### The texture image
```rust
fn voxel_texture(&self) -> Option<(String, u32)> {
    Some(("texturing.png".into(), 7)) // <- Our texture has 7 indexes
}
```
This tells BVW the name of our texture image file, and how many layers it has. Here we say 7, since the image contains seven different individual textures.

This information will be used by BVW to configure an array texture, very similarly to what this Bevy example does: https://bevy.org/examples/shaders/array-texture/

### The mapper function

Next, we need to say how those array texture indexes map to each voxel material. This is done through the `texture_index_mapper` function:

```rust
fn texture_index_mapper(
    &self,
) -> Arc<dyn Fn(Self::MaterialIndex) -> [u32; 3] + Send + Sync> {
    Arc::new(|vox_mat| match vox_mat {
        MyWorldMaterial::Grass      => [0,1,2],
        MyWorldMaterial::Dirt       => [2,2,2],
        MyWorldMaterial::Stone      => [3,3,3],
        MyWorldMaterial::Snow       => [4,4,4],
        MyWorldMaterial::SnowyStone => [4,5,3],
        MyWorldMaterial::Lava       => [6,6,6]
    })
}
```

If this looks complicated, with all the numbers and stuff, fear not! It's quite simple.

In BVW, each voxel has a combination of three textures: One on top, one on the sides, and one on the bottom. The array slice returned from the mapper says which index to use for each of those: `[top, sides, bottom]`

Take the `SnowyStone` material for instance:

<img alt src="img/voxel_textures_snowy_stone.svg" />

We point to index 4 for the top, 5 for the sides and 3 for the bottom.

So in other words, each material is textured through a composition of textures in the array texture, and any combination of those can be used.

Put both the texture image and the mapper in your config from the sine hills world from the previous chapter:

```rust
impl VoxelWorldConfig for MyWorld {
    type MaterialIndex = MyWorldMaterial; // <- Like this
    type ChunkUserBundle = ();

    fn voxel_texture(&self) -> Option<(String, u32)> {
        // ...
    }

    fn texture_index_mapper(
        &self,
    ) -> Arc<dyn Fn(Self::MaterialIndex) -> [u32; 3] + Send + Sync> {
        // ...
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        // ...
    }
}
```

## Using the materials

Now you'll notice that Rust complains about `WorldVoxel::Solid(0)`. That's because there is no longer a material `0`. Update the Voxel lookup closure to return `WorldVoxel::Solid(MyWorldMaterial::Grass)` instead. This is how you can now use the materials you created!

Try updating the generator to use a few of the materials:

```rust
// Nice wavy sine hills with snowy peaks!
if (pos.y as f32)
    < (pos.x as f32 / scale).sin() * scale + (pos.z as f32 / scale).sin() * scale
{
    if pos.y > 12 {
        return WorldVoxel::Solid(MyWorldMaterial::Snow);
    }
    if pos.y > 8 {
        return WorldVoxel::Solid(MyWorldMaterial::SnowyStone);
    }
    if pos.y > 5 {
        return WorldVoxel::Solid(MyWorldMaterial::Stone);
    }
    return WorldVoxel::Solid(MyWorldMaterial::Grass);
}
```

Behold, sine hills with snowy peaks!

<img alt="Snowy sine hills" src="img/snow_sine_hills.png" />

## Changing textures at runtime

For textures you generate in memory, use `MaterialImage::from_rgba8` with a square, power-of-two image. Add it to a `MaterialSet` and use the returned ID in a `VoxelMaterial`. You can assign images to individual faces or use `FaceImages::all` for the whole voxel.

Pass the set to `world.set_materials(Some(materials))`. The set replaces the textures, translucency and emission from your config. Pass `None` to restore them. In either case, `VoxelWorldConfig::material_render_settings` controls filtering and mipmaps for the whole world.

Try the [materials example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/materials.rs) to swap textures at runtime. To use your own shader, see the [custom Bevy material example](https://github.com/splashdust/bevy_voxel_world/blob/main/examples/custom_material.rs).
