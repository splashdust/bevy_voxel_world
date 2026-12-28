# `bvw:cue-cells`

One region of columns' cells of a cue map: a slot and a level a cell. It is the encoding of [`bvw:terrain-cue-map`](../kinds/bvw-terrain-cue-map.md), whose parts it lays out. What a slot and a level mean is on that page.

This page describes a part's bytes after decompression. The encoding has no fields and no version: any change to it is a new encoding.

## Layout

With `n = region_edge`, a part holds the `n²` cells of its region of columns as two planes of a byte a cell:

```text
part = n² slots, then n² levels
```

| Piece | Layout |
|---|---|
| Slots | `n²` bytes, one per cell, in row order, x fastest: cell `(i, j)`'s slot is byte `i + n·j`. |
| Levels | `n²` bytes, one per cell, in the same order: cell `(i, j)`'s level is byte `n² + i + n·j`. |

So a part is `2n²` bytes. Cell `(i, j)` of a part whose region of columns is at `R`, at level `L`, has its minimum corner at the column `R · region_edge + (i, j) · 2^L`. Every part of `bvw:terrain-cue-map` is at level 3, so its cells are 8 columns apart.

## Rules

- **A failed part.** A part fails, for good, when its length isn't `2n²`. That is the only failed part: any byte is a slot or a level.
- **A writer writes level 0 in an unpainted cell**, whose slot is 0, so the same cells always give the same bytes.

## Worked example

`region_edge` 32, so `n = 32`, and a part is 1,024 slots, then 1,024 levels: 2,048 bytes. Its region of columns is at `[-8, 8]` at level 3, so it covers the columns from x = −256 and z = 256 up to, but not including, x = 0 and z = 512. Three of its cells are painted, and every other cell is unpainted, slot 0 at level 0:

| Cell | Its columns | Slot | Level | Slot's byte | Level's byte |
|---|---|---|---|---|---|
| `(0, 0)` | x −256 to −249, z 256 to 263 | 1 | 128 | 0 (`0x000`) | 1,024 (`0x400`) |
| `(5, 2)` | x −216 to −209, z 272 to 279 | 3 | 255 | 69 (`0x045`) | 1,093 (`0x445`) |
| `(31, 31)` | x −8 to −1, z 504 to 511 | 255 | 64 | 1,023 (`0x3ff`) | 2,047 (`0x7ff`) |

Cell `(5, 2)`'s slot is byte `5 + 32·2 = 69`, and its level is byte `1024 + 69 = 1093`.

**The whole part**, 2,048 bytes:

```text
offset  bytes
000     01              cell (0, 0): slot 1
001     00 × 68
045     03              cell (5, 2): slot 3
046     00 × 953
3ff     ff              cell (31, 31): slot 255
400     80              cell (0, 0): level 128
401     00 × 68
445     ff              cell (5, 2): level 255
446     00 × 953
7ff     40              cell (31, 31): level 64
```

Its BLAKE3 hash is `8d2d27fc465b3da6a61451bf82ccfb9c00a9a9e0a5edd25480dcaf67d1b1e2c3`. Under `deflate` the section stores these bytes compressed with raw DEFLATE, and its hash is of the compressed bytes.
