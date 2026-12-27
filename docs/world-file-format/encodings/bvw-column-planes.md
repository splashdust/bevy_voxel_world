# `bvw:column-planes`

One region of columns' precomputed columns at one LOD level: a plane of integers per value a precomputed column keeps. It is the encoding of [`bvw:terrain-columns`](../kinds/bvw-terrain-columns.md), whose parts it lays out. What each value means, and its fixed-point step, is on that page.

This page describes a part's bytes after decompression. The encoding has no fields and no version. Its planes are named by the section's attributes, so a release that keeps another value adds a plane's name to this page rather than making a new encoding. Any other change to it is a new encoding.

## Building blocks

**Unsigned LEB128 varints** and **zigzag varints**, as in [`bvw:hint-table`](bvw-hint-table.md#building-blocks): 7 bits to a byte, least significant group first, and a signed integer `v` mapped to `2·v` for `v ≥ 0` and `−2·v − 1` for `v < 0` before it's written. Writers write the shortest form. A varint longer than its value allows, one longer than its shortest form, such as `80 00` for 0, fails the part.

**Values.** Every value is a 32-bit signed integer: the kept value as a whole multiple of its step.

**Differences.** A plane writes each value as the zigzag varint of its difference from its left neighbour in its row. The first value of a row takes its difference from the first value of the row above, and the plane's first value is written as it is.

**Absent values.** A plane whose values can be absent writes them in another form: 0 for an absent value, and zigzag(delta) + 1 for a present one, where delta is its difference from the previous present value in its row, or from 0 for the row's first present value.

## Layout

With `n = region_edge`, a part holds one plane after another, and each plane holds a value for each of the region of columns' `n²` cells:

```text
part  = plane, plane, …
plane = n² values (varints), row by row, x fastest
```

Cell `(i, j)` is value `i + n·j` of each plane. Cell `(i, j)` of a part whose region of columns is at `R`, at level `L`, has its minimum corner at the column `R · region_edge + (i, j) · 2^L`.

The planes come in this order:

1. the built-in planes, in the order of the section's `planes` attribute;
2. a plane per noise field, in the order of the `fields` attribute;
3. a plane per cue reading, in the order of the `cue_readings` attribute;
4. a plane per value map, in the order of the `value_maps` attribute.

So a part is a reader's to decode only with all four lists.

## The built-in planes

Version 0 writes these ten, in this order. A level-`L` part's cells hold the values of their [source columns](../kinds/bvw-terrain-columns.md#lod-levels-and-cells).

| Name | Value | Unit | Range | Absent |
|---|---|---|---|---|
| `surface` | The terrain surface | 1/256 voxel | Any | Never |
| `slope` | The slope | 1/256 degree | 0 to 23,040, for 0 to 90 degrees | Never |
| `distance_to_water` | The distance to the nearest wet column | A third of a voxel | 0 to 24, and 25 beyond the cap of 8 voxels | Never |
| `water_kind` | The nearest water's kind | | 0 none, 1 sea, 2 lake, 3 river | Never |
| `water_level` | The nearest water's level | 1/256 voxel | Any | Beyond the cap |
| `flow` | The flow | Whole columns | 0 or more | Never |
| `cave_shield_from` | The bottom of the cave shield's range | 1/256 voxel | Any | Where the range is empty |
| `cave_shield_to` | The top of the cave shield's range | 1/256 voxel | Any | Where the range is empty |
| `river_offset_x` | Along x, the offset of the cell's river's column within the cell | Whole columns | 0 to `2^L − 1`, and 0 at level 0 | Never |
| `river_offset_z` | Along z, likewise | Whole columns | 0 to `2^L − 1`, and 0 at level 0 | Never |

The other planes are never absent:

| Plane | Unit | Range |
|---|---|---|
| A noise field | 2⁻¹⁵ | −32,768 to 32,768, for −1 to 1 |
| A cue reading's `weight` or `level` | 2⁻¹⁵ | 0 to 32,768, for 0 to 1 |
| A cue reading's `distance_in` | 1/256 voxel | 0 to 262,144, for 0 to 1,024 voxels |
| A value map | 2⁻¹⁵ | 0 to 32,768, for 0 to 1 |

## Rules

- **The form a plane is written in.** `water_level`, `cave_shield_from` and `cave_shield_to` are written with absent values, and every other plane with differences alone. Field, cue reading and value map planes are never absent.
- **An unknown plane.** A plane whose name `planes` lists and a reader doesn't know is read as `n²` varints and dropped. Each value is one varint in either form, so a reader skips it without knowing which.
- **A failed part.** A part fails, for good, when:
  - it ends before its last plane's last value, or has bytes left over after it;
  - a varint is longer than its value allows: longer than its shortest form, such as `80 00` for 0;
  - a value is outside a 32-bit signed integer, once its difference is added.
- **The same planes give the same bytes.** The layout leaves a writer no choice.
- **Compression** is the section's. BVW's writer writes `deflate`.

## Worked example

`region_edge` 32, so `n = 32`, and the section's `planes` is `["surface", "water_level"]`, with `fields`, `cue_readings` and `value_maps` empty. The part's region of columns is at `[-1, 0]` at level 0, so cell `(i, j)` is the column at x = −32 + i and z = j.

- The surface is 68 voxels at cell `(0, 0)`, falls by a quarter of a voxel a column along x, and rises by an eighth of a voxel a row along z: `17408 − 64·i + 32·j` in 1/256 voxel.
- The water level is absent in cells `(0, j)` to `(8, j)`, beyond the cap, and 64 voxels, 16,384, from cell `(9, j)` on, in every row.

| Cell | `surface` | `water_level` |
|---|---|---|
| `(0, 0)` | 17,408 (68 voxels) | Absent |
| `(1, 0)` | 17,344 | Absent |
| `(8, 0)` | 16,896 | Absent |
| `(9, 0)` | 16,832 | 16,384 (64 voxels) |
| `(31, 0)` | 15,424 | 16,384 |
| `(0, 1)` | 17,440 | Absent |
| `(31, 31)` | 16,416 | 16,384 |

**The surface's first row**, 34 bytes:

```text
80 90 02    cell (0, 0): 17408, as it is: zigzag 34816
7f          cell (1, 0): −64 from its left neighbour: zigzag 127
7f × 30     cells (2, 0) to (31, 0): −64 each
```

**Each of its 31 rows after**, 32 bytes:

```text
40          cell (0, j): +32 from cell (0, j − 1), the first of the row above: zigzag 64
7f × 31     cells (1, j) to (31, j): −64 each
```

So the surface's plane is 34 + 31 · 32 = 1,026 bytes.

**Each of the water level's 32 rows**, 34 bytes:

```text
00 × 9      cells (0, j) to (8, j): absent
81 80 02    cell (9, j): 16384, the row's first present value, from 0: zigzag 32768, plus 1
01 × 22     cells (10, j) to (31, j): 0 from the previous present value: zigzag 0, plus 1
```

So the water level's plane is 32 · 34 = 1,088 bytes, from byte 1,026 of the part.

**The whole part** is the surface's plane, then the water level's: 2,114 bytes. Its BLAKE3 hash is `c6c95c4d885183fb95c828637d458371e2bb99cc3935834853eac557655110fe`. Under `deflate` the section stores these bytes compressed with raw DEFLATE, and its hash is of the compressed bytes.
