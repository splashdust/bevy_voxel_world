# `bvw:paletted`

One region of voxels at one LOD level, stored chunk by chunk, each chunk with a palette of its own. It is the encoding of [`bvw:voxels`](../kinds/bvw-voxels.md) and [`bvw:coarse-voxels`](../kinds/bvw-coarse-voxels.md). A part's level is its region key's `level`.

This page describes a part's bytes after decompression. The encoding has no fields and no version: any change to it is a new encoding.

## Building blocks

**Unsigned LEB128 varints.** An unsigned integer stored 7 bits to a byte, least significant group first. Every byte but the last has its top bit (`0x80`) set. Writers write the shortest form.

| Value | Bytes |
|---|---|
| 0 | `00` |
| 1 | `01` |
| 127 | `7f` |
| 128 | `80 01` |
| 257 | `81 02` |
| 300 | `ac 02` |
| 302 | `ae 02` |
| 32768 | `80 80 02` |

**Little-endian `u32`.** Four bytes, least significant first: 4131 (`0x1023`) is `23 10 00 00`.

## Layout

With `n = region_edge / 32`, a part holds `n³` chunks of 32³ samples each. A level-`L` chunk's samples are one every `2^L` voxels, whatever size of chunk a reader shows.

```text
part   = offset table, then chunk records
offset table = n³ × u32 (little-endian)
record = varint p, then p palette entries (varints), then the indices
```

| Piece | Layout |
|---|---|
| Offset table | `n³` little-endian `u32`s, one per chunk, in chunk order `cx + n·cy + n²·cz`. Each is the byte offset of that chunk's record from the start of the part. |
| Chunk record | The palette length `p`, from 1 to 32768, as a varint. Then `p` palette entries. Then the indices. |
| Palette entry | A varint: `0` is `Unset`, `1` is `Air`, and `id + 2` is the material with material ID `id`. |
| Indices | `32768` indices of `w` bits each, in sample order `x + 32·y + 1024·z`, packed least-significant bit first. They take `4096 · w` bytes. |

**Chunk position.** Chunk `(cx, cy, cz)` of a level-`L` region at region position `R` starts at voxel `R · region_edge + (cx, cy, cz) · 32 · 2^L`. Its sample `(x, y, z)` is the voxel at that start plus `(x, y, z) · 2^L`.

**Index width.** `w` is the narrowest of 0, 1, 2, 4, 8 and 16 with `2^w ≥ p`:

| Palette length `p` | `w` | Index bytes |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 1 | 4096 |
| 3 to 4 | 2 | 8192 |
| 5 to 16 | 4 | 16384 |
| 17 to 256 | 8 | 32768 |
| 257 to 32768 | 16 | 65536 |

A one-entry palette has no indices: it's a uniform chunk, every sample of which is its one entry.

**Packing.** The indices form one stream of bits, where bit `k` of the stream is bit `k mod 8` of index byte `k / 8` (bit 0 being the least significant). Index `i` takes stream bits `i·w` to `i·w + w − 1`, with its least significant bit first. So:

- at `w = 1`, sample `i` is bit `i mod 8` of byte `i / 8`;
- at `w = 2`, the indices `3, 0, 1, 2` pack into the byte `0x93` (`0b10_01_00_11`);
- at `w = 4`, the indices `5, 10` pack into the byte `0xa5`, the first in the low nibble;
- at `w = 8`, each index is one byte;
- at `w = 16`, each index is a little-endian `u16`, so index 300 is `2c 01`.

Since `32768 · w` is a multiple of 8, a record's indices end on a byte boundary, with no padding.

## Rules

- **Records are self-delimiting.** A reader can decode only the chunks it needs, and can read packed indices in place.
- **Records may be shared.** Two offsets may point at the same record. A reader asks nothing else of where records sit: they need not follow the offset table in chunk order, and bytes no offset reaches are ignored.
- **A failed part.** A part fails, for good, when it has:
  - an offset past the part's end, or a record that runs past it;
  - a palette length outside 1 to 32768;
  - a palette entry whose material ID exceeds `u32`;
  - an index past the palette's end;
  - a material ID the file's material table lacks.
- **`Unset` is stored per sample**, and means unauthored. A region the part index doesn't list is all `Unset`.
- **There's no apron.** A part holds only its own region's samples.
- **BVW's writer** writes records in chunk order after the offset table, and writes each byte-identical record once, pointing every chunk that has it at that one copy. It's deterministic. Other writers needn't do the same.

## Worked example

A level-0 region at `[0, 0, 0]`, with `region_edge` 64, so `n = 2` and 8 chunks. The material table has `stone` at material ID 0 and `brass` at material ID 300.

| Chunk | `(cx, cy, cz)` | Contents |
|---|---|---|
| 0 | `(0, 0, 0)` | Stone below `y = 16`, air from `y = 16` up |
| 1 | `(1, 0, 0)` | All brass |
| 2 to 6 | | All air |
| 7 | `(1, 1, 1)` | All `Unset` |

**The records**, in chunk order, each byte-identical record written once:

| Record | Offset | Bytes | Length |
|---|---|---|---|
| Chunk 0 | `0x0020` (32) | `02` (p = 2), `02` (stone), `01` (air), then 4096 index bytes | 4099 |
| Chunk 1 | `0x1023` (4131) | `01` (p = 1), `ae 02` (300 + 2) | 3 |
| Chunks 2 to 6 | `0x1026` (4134) | `01` (p = 1), `01` (air) | 2 |
| Chunk 7 | `0x1028` (4136) | `01` (p = 1), `00` (`Unset`) | 2 |

Chunk 0's palette is stone then air, so `w = 1`, stone is index 0 and air is index 1. In sample order, each row of 32 samples along x is 4 bytes. For each `z`, the 16 rows with `y < 16` are 64 bytes of `00`, and the 16 rows with `y ≥ 16` are 64 bytes of `ff`. That 128-byte pattern repeats 32 times, once per `z`.

**The whole part**, 4138 bytes:

```text
offset  bytes
0000    20 00 00 00  23 10 00 00  26 10 00 00  26 10 00 00   offsets of chunks 0–3
0010    26 10 00 00  26 10 00 00  26 10 00 00  28 10 00 00   offsets of chunks 4–7
0020    02 02 01                                             chunk 0: p, stone, air
0023    00 × 64, ff × 64, repeated 32 times                  chunk 0: indices
1023    01 ae 02                                             chunk 1: all brass
1026    01 01                                                chunks 2–6: all air
1028    01 00                                                chunk 7: all Unset
```

Its BLAKE3 hash is `dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7`. The same region under `deflate` stores these bytes compressed with raw DEFLATE, and its hash is of the compressed bytes.

**Reading a voxel.** Voxel `[40, 3, 5]` is in chunk `(1, 0, 0)`, index 1, whose offset is `0x1023`. That record's palette length is 1, so the voxel is its one entry, `ae 02`, which is 302: brass. Voxel `[7, 20, 2]` is in chunk 0 at sample `7 + 32·20 + 1024·2 = 2695`, which is bit 7 of index byte 336, at part offset `0x23 + 336`. That byte is `ff`, so the index is 1: air.

**A 16-bit chunk.** A chunk with 300 distinct voxels has `p = 300`, written `ac 02`, then 300 palette entries, then 65536 index bytes, each index a little-endian `u16`. Its record is `2 + (its entries' bytes) + 65536` bytes long.
