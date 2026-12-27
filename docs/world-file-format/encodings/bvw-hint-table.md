# `bvw:hint-table`

Level-0 fill hints, region by region. It is the encoding of [`bvw:fill-hints`](../kinds/bvw-fill-hints.md), whose one part it lays out.

This page describes the part's bytes after decompression. The encoding has no fields and no version: any change to it is a new encoding.

## Building blocks

**Unsigned LEB128 varints**, as in [`bvw:paletted`](bvw-paletted.md#building-blocks): 7 bits to a byte, least significant group first, with the top bit set on every byte but the last. Writers write the shortest form.

**Zigzag varints.** A signed integer `v` is mapped to an unsigned one, `2·v` for `v ≥ 0` and `−2·v − 1` for `v < 0`, which is then written as an unsigned varint. So small values of either sign stay short:

| Value | Zigzag | Bytes |
|---|---|---|
| 0 | 0 | `00` |
| −1 | 1 | `01` |
| 1 | 2 | `02` |
| 2 | 4 | `04` |
| 64 | 128 | `80 01` |
| −65 | 129 | `81 01` |

## Layout

With `n = region_edge / 32`:

```text
table  = varint count, then count regions
region = zigzag varint x, zigzag varint y, zigzag varint z, then n³ hint entries (varints)
```

| Piece | Layout |
|---|---|
| Region count | An unsigned varint. |
| Region position | Three zigzag varints, `x`, `y` and `z`, giving a level-0 region's position in level-0 region units. |
| Hint entries | `n³` unsigned varints, one per level-0 chunk of the region, in chunk order `cx + n·cy + n²·cz`, as in `bvw:paletted`'s offset table. |

**A hint entry** is:

| Value | Hint |
|---|---|
| `0` | Mixed: the chunk isn't uniformly one voxel. |
| `1` | Uniformly `Unset`. |
| `2` | Uniformly `Air`. |
| `id + 3` | Uniformly the material with material ID `id`. |

That is, any value but 0 is one more than a `bvw:paletted` palette entry.

Chunk `(cx, cy, cz)` of the region at `R` spans the level-0 voxels from `R · region_edge + (cx, cy, cz) · 32` up to, but not including, 32 more on each axis. Regions may come in any order. The table holds level-0 regions only.

## Rules

- **A writer computes the table exactly from the voxels.** A chunk is listed as uniform only when every one of its 32³ voxels is that voxel, and as mixed otherwise.
- **A failed part.** The part fails, for good, when it has a region listed twice, a hint entry whose material ID exceeds `u32`, or ends before its last region's last entry.
- Which chunks a table's hints apply to, and what a chunk the table doesn't list hints, is on the [`bvw:fill-hints`](../kinds/bvw-fill-hints.md#reading-hints) page.

## Worked example

`region_edge` 64, so `n = 2`, with two regions.

- Region `[0, 0, 0]` is the region of the [`bvw:paletted` worked example](bvw-paletted.md#worked-example): chunk 0 is mixed, chunk 1 is all brass (material ID 300), chunks 2 to 6 are all air, and chunk 7 is all `Unset`.
- Region `[-1, 0, 2]` is all air.

The part is these 24 bytes:

```text
02                         region count: 2
00 00 00                   region [0, 0, 0]
00                         chunk 0: mixed
af 02                      chunk 1: 303 = 300 + 3, all brass
02 02 02 02 02             chunks 2–6: all air
01                         chunk 7: all Unset
01 00 04                   region [-1, 0, 2]: zigzag 1, 0, 4
02 02 02 02 02 02 02 02    chunks 0–7: all air
```

As one line: `02 00 00 00 00 af 02 02 02 02 02 02 01 01 00 04 02 02 02 02 02 02 02 02`.

A table holding only the first region is the 13 bytes `01 00 00 00 00 af 02 02 02 02 02 02 01`, whose BLAKE3 hash is `c33b2aa57688f4df46bcb9b49da27866d0ae19e076056387ba12fede67b64223`. That is the `bvw:fill-hints` part of the [envelope's worked example](../envelope.md#worked-example).
