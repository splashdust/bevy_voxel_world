# `bvw:value-cells`

One region of columns' cells of a value map: 16 bits a cell. It is the encoding of [`bvw:terrain-value-map`](../kinds/bvw-terrain-value-map.md), whose parts it lays out. What a cell's value means is on that page.

This page describes a part's bytes after decompression. The encoding has no fields and no version: any change to it is a new encoding.

## Layout

With `n = region_edge`, a part holds the `n²` cells of its region of columns as two planes of a byte a cell:

```text
part = n² high bytes, then n² low bytes
```

| Piece | Layout |
|---|---|
| High bytes | `n²` bytes, one per cell, in row order, x fastest: the high byte of cell `(i, j)`'s 16 bits is byte `i + n·j`. |
| Low bytes | `n²` bytes, one per cell, in the same order: the low byte of cell `(i, j)`'s 16 bits is byte `n² + i + n·j`. |

So a part is `2n²` bytes, and a cell's value is its high byte · 256 + its low byte. Cell `(i, j)` of a part whose region of columns is at `R`, at level `L`, has its minimum corner at the column `R · region_edge + (i, j) · 2^L`. Every part of `bvw:terrain-value-map` is at level 3, so its cells are 8 columns apart.

## Rules

- **A failed part.** A part fails, for good, when its length isn't `2n²`. That is the only failed part: any two bytes are a value.

## Worked example

`region_edge` 32, so `n = 32`, and a part is 1,024 high bytes, then 1,024 low bytes: 2,048 bytes. Its region of columns is at `[-8, 8]` at level 3, so it covers the columns from x = −256 and z = 256 up to, but not including, x = 0 and z = 512. Four of its cells are painted, and every other cell is 0, unpainted:

| Cell | Its columns | Value | High byte | Low byte |
|---|---|---|---|---|
| `(0, 0)` | x −256 to −249, z 256 to 263 | 1 | `00` at 0 (`0x000`) | `01` at 1,024 (`0x400`) |
| `(1, 0)` | x −248 to −241, z 256 to 263 | 256 | `01` at 1 (`0x001`) | `00` at 1,025 (`0x401`) |
| `(5, 2)` | x −216 to −209, z 272 to 279 | 4,660 | `12` at 69 (`0x045`) | `34` at 1,093 (`0x445`) |
| `(31, 31)` | x −8 to −1, z 504 to 511 | 65,535 | `ff` at 1,023 (`0x3ff`) | `ff` at 2,047 (`0x7ff`) |

Cell `(5, 2)`'s high byte is byte `5 + 32·2 = 69`, and its low byte is byte `1024 + 69 = 1093`. Its value is `0x12 · 256 + 0x34 = 4660`, which is 4,660 / 65,535 of the way from 0 to 1.

**The whole part**, 2,048 bytes:

```text
offset  bytes
000     00 01           cells (0, 0) and (1, 0): high bytes
002     00 × 67
045     12              cell (5, 2): high byte
046     00 × 953
3ff     ff              cell (31, 31): high byte
400     01 00           cells (0, 0) and (1, 0): low bytes
402     00 × 67
445     34              cell (5, 2): low byte
446     00 × 953
7ff     ff              cell (31, 31): low byte
```

Its BLAKE3 hash is `48c1a8db4bbf4086244fa7e2a66b82a2c7ebf980f59ff963406e5571beb18a3e`. Under `deflate` the section stores these bytes compressed with raw DEFLATE, and its hash is of the compressed bytes.
