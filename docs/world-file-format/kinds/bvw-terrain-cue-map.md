# `bvw:terrain-cue-map`

A cue map's cells: in each cell, one of the map's own map cues or none, and how strongly it's painted there. The cue map itself, its settings and its cues, is in the file's [`bvw:terrain`](bvw-terrain.md#painted-maps) section. This section holds only what the author painted, one cell every 8 columns on each axis.

| | |
|---|---|
| Keys | `columns`, at level 3 only |
| Encoding | `bvw:cue-cells`, see [`encodings/bvw-cue-cells.md`](../encodings/bvw-cue-cells.md) |
| Attributes | `painted_map`, required; `grid`, optional |
| Required | No. Writers write `false`. |
| Derived | No: it's an authored source section |

## Attributes

- **`painted_map`**: the key of the painted map in the file's `bvw:terrain` settings whose cells the section holds, as the settings write keys: a version 4 UUID, hyphenated and lowercase. A section with no `painted_map` names no painted map.
- `grid`, as on any `bvw:` section. A reader can't use a section on another grid than the world's own.

## Cells

- **A cell every 8 voxels on each axis**, anchored to the world: the cell at `(i, j)` covers the columns from `8i` to `8i + 7` on x and from `8j` to `8j + 7` on z, at every height.
- **A cell of level 3.** A level-3 region of columns holds `region_edge²` cells, a cell every `2^3` columns, as the envelope's [regions of columns](../envelope.md#conventions) hold them. So cell `(i, j)` of a part whose region of columns is at `R` has its minimum corner at the column `R · region_edge + (i, j) · 8`, and is the cell at `R · region_edge / 8 + (i, j)`. The order of a part's cells is on the encoding's page.

## Content

Each part holds one level-3 region of columns' cells, in `bvw:cue-cells`, compressed as the section's `compression` says. A cell holds two bytes:

- **a slot**: 1 to 255 for one of the map's cues, the cue whose `slot` in the settings it is, and 0 for unpainted. Removing a cue clears its cells, so a writer never leaves a slot that none of the map's cues has, and a reader reads a cell holding one as unpainted;
- **a level**: 0 to 255 for 0 to 1, how strongly its cue is painted. A writer writes level 0 in an unpainted cell, and a reader ignores the level there.

An unpainted cell is the noise's: there the map's cues read nothing. What a cue gives where it's painted, and what follows it, is `bvw_terrain`'s, at the `bvw:terrain` section's [algorithm version](bvw-terrain.md#the-algorithm-version).

## Rules

- **Parts.** A part is listed for each region of columns holding a painted cell, those beyond the terrain rectangle included, and writers list no other. Shrinking the rectangle keeps the cells it leaves outside, so that growing it back brings them back.
- **An unlisted region of columns is unpainted.**
- **Level 3.** Every part is at level 3, and a reader ignores a part at another level, as BVW ignores a `bvw:voxels` part above level 0.
- **`painted_map`** holds the key of the painted map in the file's `bvw:terrain` settings whose cells the section holds, as the settings write keys.
- **Beside the settings.** A file holds such sections only beside a `bvw:terrain` section, and at most one names each painted map, which must be a cue map: one whose `kind` is `cues`. A value map's cells are in [`bvw:terrain-value-map`](bvw-terrain-value-map.md).
- **Compression** is the writer's choice.

## Who checks the rules

The rules need the settings, which the manifest doesn't hold. So:

- A reader that reads painted maps, such as an editor or a game that precomputes the terrain, fails the terrain over a section that breaks them, as it fails [malformed settings](bvw-terrain.md#settings-a-reader-refuses).
- A reader that reads only the precomputed terrain skips these sections and refuses nothing over them.
- Nothing in the manifest refuses a file over them.

## The precomputed terrain

The precomputed terrain, the derived sections that hold the terrain's precomputed columns and their hint bounds, [`bvw:terrain-columns`](bvw-terrain-columns.md) and [`bvw:terrain-hint-bounds`](bvw-terrain-hint-bounds.md), names every painted map section among its sources, beside the `bvw:terrain` section. So a change to a section's cells, which changes its section hash, leaves the precomputed terrain stale.
