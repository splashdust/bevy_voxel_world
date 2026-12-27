# `bvw:hint-bounds`

The hint bounds of every chunk column that meets a terrain's rectangle, level by level. It is the encoding of [`bvw:terrain-hint-bounds`](../kinds/bvw-terrain-hint-bounds.md), whose one part it lays out. What each bound means, and which chunk columns the part holds, is on that page.

This page describes the part's bytes after decompression. The encoding has no fields and no version. Its planes are named by the section's `planes` attribute, so a release that keeps another bound adds a plane's name to this page rather than making a new encoding. Any other change to it is a new encoding.

## Building blocks

**Unsigned LEB128 varints** and **zigzag varints**, as in [`bvw:hint-table`](bvw-hint-table.md#building-blocks). Writers write the shortest form. A varint longer than its value allows, one longer than its shortest form, such as `80 00` for 0, fails the part.

**Planes**, as in [`bvw:column-planes`](bvw-column-planes.md#building-blocks): every value a 32-bit signed integer, written as the zigzag varint of its difference from its left neighbour, the first value of a row from the first of the row above, and the plane's first as it is; and, in a plane whose values can be absent, 0 for an absent value and zigzag(delta) + 1 for a present one, delta from the previous present value in its row, or from 0 for the row's first.

## Layout

```text
part  = varint level count, then count levels
level = zigzag varint x, zigzag varint z, varint count_x, varint count_z, then each plane
plane = count_x · count_z values (varints), row by row, x fastest
```

| Piece | Layout |
|---|---|
| Level count | An unsigned varint: how many levels the part holds, from level 0 up. |
| First chunk column | Two zigzag varints, `x` and `z`: the position of the level's first chunk column, at the minimum corner of its rectangle of chunk columns, in chunk-column units at that level. |
| Counts | Two unsigned varints: the chunk columns along x, then along z. |
| Planes | The planes the section's `planes` attribute names, in its order, each a value per chunk column in row order, x fastest: chunk column `(x + i, z + j)` is value `i + count_x · j` of each plane. |

The levels come in order: level 0 first, then 1, and so on. A level-`L` chunk column at `(x, z)` covers the columns from `(x, z) · 32 · 2^L` up to, but not including, `32 · 2^L` more on each axis, at every height.

## The planes

Version 0 writes these five, in this order, each in whole voxels:

| Name | Bound | Rounded | Absent |
|---|---|---|---|
| `highest_surface` | The terrain surface's highest over the footprint | Up | Never |
| `lowest_surface` | The terrain surface's lowest | Down | Never |
| `highest_water_top` | The water level's highest | Up | Where every column of the footprint is dry |
| `lowest_water_top` | The water level's lowest | Down | Where any column of the footprint is dry |
| `base_top` | The lowest height below which only the base material lies | Down | Never |

## Rules

- **The form a plane is written in.** `highest_water_top` and `lowest_water_top` are written with absent values, and the other three with differences alone.
- **An unknown plane.** A plane whose name `planes` lists and a reader doesn't know is read as `count_x · count_z` varints at each level and dropped. Each value is one varint in either form, so a reader skips it without knowing which.
- **A failed part.** The part fails, for good, when:
  - it ends before its last level's last value, or has bytes left over after it;
  - a varint is longer than its value allows: longer than its shortest form, such as `80 00` for 0;
  - a value or a first chunk column's position is outside a 32-bit signed integer, a value once its difference is added;
  - its level count doesn't fit the part: more levels than the bytes after it could hold, at 4 bytes a level at least;
  - a level's extent doesn't fit the part: its last chunk column lies past a 32-bit signed integer on either axis, or its planes hold more values than the bytes left in the part.
- **The same hint bounds give the same bytes.** The layout leaves a writer no choice.
- **Compression** is the section's. BVW's writer writes `deflate`.

## Worked example

Two levels, and the section's `planes` is the five names above, in their order.

- **Level 0** holds two chunk columns, `[-2, 0]` and `[-1, 0]`, covering the columns from x = −64 to 0 and z = 0 to 32. Every column of the second is wet, and none of the first.
- **Level 1** holds one, `[-1, 0]`, covering the columns from x = −64 to 0 and z = 0 to 64.

| Plane | `[-2, 0]` at level 0 | `[-1, 0]` at level 0 | `[-1, 0]` at level 1 |
|---|---|---|---|
| `highest_surface` | 70 | 62 | 70 |
| `lowest_surface` | 61 | 58 | 58 |
| `highest_water_top` | Absent | 63 | 63 |
| `lowest_water_top` | Absent | 62 | Absent |
| `base_top` | 57 | 54 | 54 |

The part is these 26 bytes:

```text
02          level count: 2
03 00       level 0's first chunk column, [-2, 0]: zigzag 3, 0
02 01       2 by 1 chunk columns
8c 01 0f    highest_surface: 70, as it is: zigzag 140; then 62, −8 from 70: zigzag 15
7a 05       lowest_surface: 61: zigzag 122; then 58, −3: zigzag 5
00 7f       highest_water_top: absent; then 63, the row's first present value, from 0: zigzag 126, plus 1
00 7d       lowest_water_top: absent; then 62, from 0: zigzag 124, plus 1
72 05       base_top: 57: zigzag 114; then 54, −3: zigzag 5
01 00       level 1's first chunk column, [-1, 0]: zigzag 1, 0
01 01       1 by 1 chunk column
8c 01       highest_surface: 70
74          lowest_surface: 58: zigzag 116
7f          highest_water_top: 63, from 0: zigzag 126, plus 1
00          lowest_water_top: absent
6c          base_top: 54: zigzag 108
```

As one line: `02 03 00 02 01 8c 01 0f 7a 05 00 7f 00 7d 72 05 01 00 01 01 8c 01 74 7f 00 6c`.

Its BLAKE3 hash is `579d11156389e4856aac68f2001db0f4146c1f58124417f92adb1a15dc1e4a35`. Under `deflate` the section stores these bytes compressed with raw DEFLATE, and its hash is of the compressed bytes.
