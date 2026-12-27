# `bvw:terrain-hint-bounds`

The hint bounds of every chunk column that meets a terrain's rectangle, at each LOD level its precomputed columns keep: five heights a chunk column, from which a reader gives the terrain's chunks their fill hints before it reads any region of columns.

| | |
|---|---|
| Keys | None: one part |
| Encoding | `bvw:hint-bounds`, see [`encodings/bvw-hint-bounds.md`](../encodings/bvw-hint-bounds.md) |
| Attributes | `planes` and `made_by`, both required. `grid` is ignored: the section's grid is its `bvw:terrain` source's. |
| Required | Never: it's derived |
| Derived | Yes, from the file's `bvw:terrain` section and every painted map section in it |

## Attributes

- **`planes`**: an array of the names of the planes the part holds, in their order in the part. The names are on the [encoding's page](../encodings/bvw-hint-bounds.md#the-planes).
- **`made_by`**: the version of `bvw_terrain` that made the section, as a string such as `0.1.0`. A game ignores it. The editor reads it to tell another release's hint bounds, as it does the [precomputed columns'](bvw-terrain-columns.md#attributes).
- `grid` is ignored. The section's grid is its `bvw:terrain` source's.

A section whose `planes` is missing, isn't an array of strings, or names a plane twice has a part no reader can decode. A reader treats it as it treats a stale one.

## Sources

The same as [`bvw:terrain-columns`](bvw-terrain-columns.md#sources)': the precomputed terrain's [derived role](../envelope.md#required-optional-and-derived-sections) requires them to be:

- the file's one `bvw:terrain` section, a source section without `sources` of its own;
- every `bvw:terrain-cue-map` and `bvw:terrain-value-map` section in the file, each a source section;
- no other, and none named twice.

Each is named with its section hash when the hint bounds were made. A section whose sources are otherwise is in no role, and a reader skips it, fresh or not. The base top follows the soil layers and the material rules, so a change to either that leaves every column as it is still needs new hint bounds.

## Chunk columns

A chunk column is the column of chunks at one LOD level above a square of the ground. At level `L`, the chunk column at `(x, z)`, in chunk-column units at that level, covers the columns from `(x, z) · 32 · 2^L` up to, but not including, `32 · 2^L` more on each axis, at every height.

At each level the terrain's precomputed columns keep, from 0 up, the part holds every chunk column that meets the terrain rectangle: a rectangle of chunk columns. A chunk column that meets the rectangle's edge is bounded over its whole footprint, the fill beyond the edge included.

**Chunk columns that don't meet the rectangle take the fill column's bounds**: the same for every such chunk column, at every level, worked out from the [fill column](bvw-terrain-columns.md#lod-levels-and-cells).

## What the hint bounds bound

Each chunk column's hint bounds are five heights over its whole footprint at level 0, since BVW counts a coarse chunk as uniform only when its whole level-0 extent is:

- **`highest_surface`** and **`lowest_surface`**: the terrain surface's highest and lowest over the footprint.
- **`highest_water_top`** and **`lowest_water_top`**: the water level's highest and lowest over the footprint. The highest is absent where every column of the footprint is dry, and the lowest where any column is.
- **`base_top`**: the height below which soil layers and material rules leave only the base material, worked out per column, and the lowest over the footprint taken.

Each is in whole voxels, and may lie beyond its exact value, never short of it: the highest ones at or above theirs, the lowest ones and the base top at or below, rounded outward. A water top is absent unless the footprint's columns are known to be wet. Caves stay out of them: a reader applies the caves as it gives a hint. So a fill hint worked out from them is never wrong.

How a reader turns them into fill hints is `bvw_terrain`'s, at the `bvw:terrain` section's [algorithm version](bvw-terrain.md#the-algorithm-version).

## Content

One part, in `bvw:hint-bounds`, compressed as the section's `compression` says: for each level, from 0 up, its rectangle of chunk columns and a plane per bound `planes` names.

## A game and the precomputed terrain

- **A game can use the file's `bvw:terrain` section only when its precomputed terrain is fresh**: a [`bvw:terrain-columns`](bvw-terrain-columns.md) section and a `bvw:terrain-hint-bounds` section, each fresh in the role. Hint bounds whose `planes` lack a plane that the reader's release needs count as stale too.
- **Otherwise the section is one it can't use**, and a game without the terrain precompute refuses the file, as [`bvw:terrain-columns`](bvw-terrain-columns.md#a-game-and-the-precomputed-terrain) says.
- **`made_by`** is what the editor reads to tell another release's hint bounds. A game ignores it.

## Rules

- **Beside the settings.** A file holds such a section only beside a `bvw:terrain` section, in the role its sources give it.
- **Compression** is the writer's choice. BVW's writer writes `deflate`.
