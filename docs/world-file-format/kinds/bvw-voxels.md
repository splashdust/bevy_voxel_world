# `bvw:voxels`

A grid's authored voxels, at LOD level 0, one part per region. It is source data: every other `bvw:` voxel section is derived from it.

| | |
|---|---|
| Keys | `region`, at level 0 only |
| Encoding | `bvw:paletted`, see [`encodings/bvw-paletted.md`](../encodings/bvw-paletted.md) |
| Attributes | `grid`, optional |
| Required | The writer's choice. BVW's writer writes `true`. |
| Derived | No |

## Content

Each part holds one level-0 region's voxels, in `bvw:paletted`, compressed as the section's `compression` says. Every part in the index is at level 0.

Each voxel is one of three things:

- **`Unset`**: unauthored. The file says nothing about this voxel, so whatever reads the world beneath the file, such as a game's own terrain, shows through.
- **`Air`**: authored emptiness. Nothing beneath the file shows through it.
- **A material**, by its material ID in the file's `bvw:materials` table. A material ID the table lacks makes the part fail.

A region the part index doesn't list is all `Unset`, so a file's voxels are bounded by the regions it lists.

## Rules

- A file with a `bvw:voxels` section must also have a `bvw:materials` section.
- At most one `bvw:voxels` section without `sources` per grid. Two on one grid refuse the file, whether they're required or optional.
- The `grid` attribute names the grid the voxels are on. Absent means the world's own grid.
- Voxels sit on their grid at their level-0 voxel positions. There's no apron: a region holds only its own voxels, and anything that needs a neighbouring voxel reads it from the neighbouring region.

## Derived sections

Two `bvw:` kinds derive from a level-0 `bvw:voxels` section, and a writer should ship both:

- [`bvw:coarse-voxels`](bvw-coarse-voxels.md), its coarse copies;
- [`bvw:fill-hints`](bvw-fill-hints.md), each of its level-0 chunks' fill hints.

Each names this section, and its section hash, in its `sources`. Any change to this section's parts, recompression included, makes them stale.
