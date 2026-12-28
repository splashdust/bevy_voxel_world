# `bvw:coarse-voxels`

Coarse copies of a grid's voxels: the voxels at LOD levels above 0, holding only the voxels a coarse chunk at each level samples. A reader can read far, coarse chunks from them without reading level 0.

| | |
|---|---|
| Keys | `region`, at the levels `levels` lists |
| Encoding | `bvw:paletted`, see [`encodings/bvw-paletted.md`](../encodings/bvw-paletted.md) |
| Attributes | `levels`, required |
| Required | Never: it's derived |
| Derived | Yes, from one level-0 `bvw:voxels` section |

## Attributes

- **`levels`**: an array of the LOD levels the section stores, each an integer at least 1. A writer may skip levels, so `[2, 4]` is valid.
- `grid` is ignored. The section's grid is its source's.

## Sources

Exactly one: a `bvw:voxels` section, with its section hash when the copies were built. Once that hash no longer matches the source's current section hash, the copies are stale, and a reader reads from finer data instead.

## Content

Each part holds one region at one of the stored levels, in `bvw:paletted` at that level, compressed as the section's `compression` says. Every part in the index is at a level `levels` lists.

A stored level-`L` copy is point-sampled: it holds, for every position that is a multiple of `2^L` on each axis, the voxel the source has there. It isn't averaged or filtered, so a level-`L` copy holds exactly what a level-`L` chunk read from level-0 data would hold. Each sample is `Unset`, `Air` or a material ID, as in `bvw:voxels`.

## Rules

- **Listing.** At a stored level `L`, a writer lists a level-`L` region whenever the source lists any level-0 region under it. So a region key that isn't listed at a stored level means every level-0 region under it is unlisted too, and it reads as all `Unset`.
- **Which level answers.** Any stored level at or below a chunk's LOD level answers it exactly. A chunk at level `K` reads the same voxels from every stored level `S ≤ K` and from the source at level 0, so a reader picks whichever it likes, typically the highest.
- **Positional lookup.** At stored level `S`, the voxel at position `pos` reads the stored sample at `pos` rounded down to a multiple of `2^S` on each axis. So a reader whose chunks sample more densely than `2^S` repeats samples, and one whose chunks sample more sparsely skips them.

## Example

A grid whose level-0 voxels fill the regions `[0, 0, 0]` and `[1, 0, 0]` at level 0, with `region_edge` 128 and `levels` `[1, 2]`, has these parts:

| Level | Regions |
|---|---|
| 1 | `[0, 0, 0]`, holding samples every 2 voxels over voxels 0 to 255 on each axis |
| 2 | `[0, 0, 0]`, holding samples every 4 voxels over voxels 0 to 511 on each axis |

Both level-0 regions lie under the level-1 region `[0, 0, 0]`, which spans 256 voxels. A level-1 region's chunks each span 64 voxels, so it holds `4³` chunks of 32³ samples, as every region in this file does.
