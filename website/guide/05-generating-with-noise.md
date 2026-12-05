---
title: Generating with noise
api:
  - VoxelWorldConfig
  - WorldVoxel
  - CHUNK_SIZE_I
  - VoxelLookupDelegate
---

## Beyond sine hills

As nice and wavy as those sine hills are, they do feel just a tiny bit repetitive. I mean, it's literally the same thing over and over again, forever, end ever, end ever. So let's make it a bit more interesting by generating our terrain from a noise height map instead!

To make our noise, we'll use a crate called [`quick_noise`](https://github.com/Alysara/quick-noise). The `quick_noise` crate contains various highly optimized noise algorithms, which is super convenient in our case, because we can skip all the intricasies of generating noise performantly ourselves. Which is good, because this tutorial is not actually about _making_ noise, it's about _using_ noise.

Add the `quick_noise` crate:

```bash
$ cargo add quick_noise
```

And import this from it:

```rust
use quick_noise::{Fbm, Grid, Perlin};
```

We'll also need to get the chunk size from `bevy_woxel_world`. The size is 32, and we could juts hard code it, but as good practice, let's import the constant:

```rust
use bevy_voxel_world::custom_meshing::{CHUNK_SIZE_I}; // the I just means it's an i32.
```

## Making some noise!

With `quick_noise` installed and imported, let's configure some noise. First, we'll create a struct to hold our noise:

```rust
struct ChunkHeightmap {
    min: IVec2, // This will be set to the x/z position of the first column of the chunk
    heights: Vec<f32>, // And the y positions go in here. That's our noise.
}
```

Now we also need to generate the noise and provide a way to access it from the Voxel lookup closure:

```rust
// Chunks are sampled with a padding of one voxel on each side. That's
// required so that the mesher knows wheter to fill in the sides when
// a wall is right on the edge.
const PADDED_SIZE: u32 = CHUNK_SIZE_U + 2;

// We'll scale the y position by this value. This controls how high the
// mountains are, and how deep the valleys.
const TERRAIN_HEIGHT: f32 = 32.0;

impl ChunkHeightmap {
    fn new(chunk_pos: IVec3) -> Self {
        let min = chunk_pos.xz() * CHUNK_SIZE_I - 1;

        // quick_noise pre-generates a grid of noise upfront. We set the
        // grid to the padded size, so that there is enough to fill the
        // entire chunk plus the padding.
        let heights = Grid::<2>::new(PADDED_SIZE, PADDED_SIZE)
            // The world position of this chunk's corner
            .sample_position(min.x, min.y)

            // These params control the look of the noise.
            // Check the `quick_noise` docs for more info on what they do!
            .seed(1234)
            .builder::<Fbm, Perlin>()
            .octaves(5)
            .frequency(1.0 / 64.0)
            .build();

        Self { min, heights }
    }

    /// This is how we get the noise. It returns the y value
    /// for a given x and z
    fn height_at(&self, x: i32, z: i32) -> f32 {
        let gx = (x - self.min.x) as usize;
        let gz = (z - self.min.y) as usize;
        
        // The noise is built as a flat array, so we can index
        // a postion into it like this
        self.heights[gz * PADDED_SIZE + gx] * TERRAIN_HEIGHT
    }
}
```

## Sampling the noise

Now we can sample our noise in the voxel lookup closure:

```rust
fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
    Box::new(move |chunk_pos, _lod, _previous| {

        // Finally we have a use for the Chunk closure! We can build the
        // noise here. This is a lot faster than building noise for every
        // voxel. We do it once here, and then sample it 32768 times in
        // the Voxel closure.
        let heightmap = ChunkHeightmap::new(chunk_pos);

        Box::new(move |pos: IVec3, _previous| {
            
            // Similar to before, we make everything below the threshold
            // solid. Except now, the threshold is from the noise instead
            // of a sine function!
            if (pos.y as f32) < heightmap.height_at(pos.x, pos.z) {
                if pos.y > 12 {
                    return WorldVoxel::Solid(MyWorldMaterial::Snow);
                }
                if pos.y > 8 {
                    return WorldVoxel::Solid(MyWorldMaterial::SnowyStone);
                }
                if pos.y > 4 {
                    return WorldVoxel::Solid(MyWorldMaterial::Stone);
                }
                return WorldVoxel::Solid(MyWorldMaterial::Grass);
            }

            // Everything else is left unset
            WorldVoxel::Unset
        })
    })
}
```

Behold, noise hills with snowy peaks!

<img alt="Snowy noise hills" src="img/noise_hills.png" />

## Mixing noise

To make our landscape a little bit more interesting, we can mix multiple layers of noise. Let's add some caves!

To do this, we'll just set up another instance of noise in a separate struct:

```rust
struct ChunkCaveNoise {
    min: IVec3,        // The world position of the first voxel in the (padded) chunk
    density: Vec<f32>, // One noise value per voxel, PADDED_SIZE^3 of them
}

impl ChunkCaveNoise {
    fn new(chunk_pos: IVec3) -> Self {
        // Same padding trick as the heightmap, but in all three axes
        let min = chunk_pos * CHUNK_SIZE_I - 1;

        let density = Grid::<3>::new(PADDED_SIZE, PADDED_SIZE, PADDED_SIZE)
            .sample_position(min.x as f64, min.y as f64, min.z as f64)
            // Use a different seed than the heightmap, otherwise the caves
            // would line up suspiciously well with the hills
            .seed(5678)
            .builder::<Fbm, Perlin>()
            .octaves(3)
            .frequency(1.0 / 32.0) // Controls how big the caves become
            .build();

        Self { min, density }
    }

    fn is_cave(&self, pos: IVec3) -> bool {
        let g = (pos - self.min).as_uvec3();
        let (gx, gy, gz) = (g.x as usize, g.y as usize, g.z as usize);

        // The 3D grid is laid out with x changing fastest, then y, then z
        let index = (gz * PADDED_SIZE + gy) * PADDED_SIZE + gx;
        self.density[index] > 0.2 // The threshold for a cave. Higher = fewer caves, lower = swiss cheese
    }
}
```

Now we can use it in the lookup delegate:

```rust
// Create the cave noise in the same place as the heightmap
let caves = ChunkCaveNoise::new(chunk_pos);

// then, in the voxel closure:
if caves.is_cave(pos) {
    return WorldVoxel::Air;
}
// ... then rest of the cases as before
```

Now your landscape should be pocked with caves!

However, it still looks a bit off. The rocky "mountains" sit on top of the dirt, and the caves are pits in the dirt. That doesn't look very natural at all!

To improve slighty on this, let's add a third layer of noise: Bedrock.

The bedrock will be the hilly part of our terrain, so that the mountains continue downwards below the dirt line, and the dirt sit on top of the bedrock, like topsoil.

Since the bedrock is just another layer of heightmap, we can reuse the same implementation as before. We just need to make the instances a bit more configurable.

So let's add some parameters:

```rust
struct ChunkHeightmap {
    min: IVec2,
    heights: Vec<f32>,
    terrain_height: f32 // to control the height
}

// Then in the constructor:
fn new(chunk_pos: IVec3, freq: f32, terrain_height: f32) -> Self {
    // ...
    .frequency(freq) // Now we set frequency from the param
    // ...

    // And add the height value to the costructed struct
    Self { min, heights, terrain_height }
}

// And in the height_at function:
fn height_at(&self, x: i32, z: i32) -> f32 {
    // ...
    self.heights[gz * PADDED_SIZE + gx] * self.terrain_height
}
```

Allright, now we've got a more configurable heightmap noise. Let's use it to create a (somewhat) more natural looking world!

We'll set up three layers of noise now, the bedrock, the topsoil and the caves. Then we update the voxel closure to sample each to figure out what kind of voxel should be returned.

```rust
fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
    Box::new(move |chunk_pos, _lod, _previous| {
        // First layer: the bedrock. 48 voxels high
        let bedrock = ChunkHeightmap::new(chunk_pos, 1.0 / 128.0, 48.0);

        // Second layer: the topsoil. 16 voxels high, a lot flatter
        // than the bedrock. It's also using a lower frequency value, so
        // that it comes out smoother than the rocky hills.
        let topsoil = ChunkHeightmap::new(chunk_pos, 1.0 / 256.0, 16.0);

        // Third layer: 3D noise for caves.
        let caves = ChunkCaveNoise::new(chunk_pos);

        Box::new(move |pos: IVec3, _previous| {
            // Now we can collect samples from both height maps
            let bedrock_h = bedrock.height_at(pos.x, pos.z);
            let topsoil_h = topsoil.height_at(pos.x, pos.z) + 4.0; // Raise topsoil a bit
    
            // We also need slightly more complex logic to work out the terrain layers,
            // so we'll store the return value in a mutable variable along the way
            let mut return_voxel = WorldVoxel::Unset;

            // Then we'll handle each layer separately.
            
            // First, the bedrock. Everything below `bedrock_h` gets set to bedrock
            if (pos.y as f32) < bedrock_h {
                // Then we use the same logic as before to add the snow to the peaks.
                return_voxel = if pos.y > 16 {
                    WorldVoxel::Solid(MyWorldMaterial::Snow)
                } else if pos.y > 12 {
                    WorldVoxel::Solid(MyWorldMaterial::SnowyStone)
                } else {
                    WorldVoxel::Solid(MyWorldMaterial::Stone)
                }
            }

            // Second, the topsoil. Everything below `topsoil_h`, but only if it's
            // not already occupied by the bedrock.
            if (pos.y as f32) < topsoil_h && return_voxel.is_unset() {
                // This works out the surface layer by subtracting one
                // voxel from the sampled height.
                let is_sub_surface = (pos.y as f32) < topsoil_h - 1.0;

                // Then we can use that to put grass on top of the soil,
                // but not inside it.
                return_voxel = if is_sub_surface {
                    WorldVoxel::Solid(MyWorldMaterial::Dirt)
                } else {
                    WorldVoxel::Solid(MyWorldMaterial::Grass)
                }
            }

            // And finally, we carve the caves out.
            if caves.is_cave(pos) {
                return_voxel = WorldVoxel::Air;
            }

            // And finally return the voxel we worked out
            return_voxel
        })
    })
}
```

And behold, noise mountains peeking out of soft grassy plains, pocked with caves!

<img alt="Snowy bedrock hills on grassy plains" src="img/soil_hills.png" />

I'll leave it to you to figure out a good camera angule to view your nice noise landscape.

You can also try increasing the spawning distance. Put this in your config:

```rust
fn spawning_distance(&self) -> u32 {
    25 // this will spawn chunks up to a distance of 25 chunks, about 25 * 32 = 800 voxels
}
```

Really high values here will get slow, and if you need really huge viewing distance, you'll need to use LODs (Level of Detail). We'll cover that in a later chapter!
