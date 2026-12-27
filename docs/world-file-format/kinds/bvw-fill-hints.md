# `bvw:fill-hints`

Each level-0 chunk's fill hint: whether the chunk is uniformly one voxel, and which. A reader can tell from it which chunks hold nothing worth reading, before it reads any region.

| | |
|---|---|
| Keys | None: one part |
| Encoding | `bvw:hint-table`, see [`encodings/bvw-hint-table.md`](../encodings/bvw-hint-table.md) |
| Attributes | None. `grid` is ignored: the section's grid is its source's. |
| Required | Never: it's derived |
| Derived | Yes, from one level-0 `bvw:voxels` section |

## Sources

Exactly one: a `bvw:voxels` section, with its section hash when the hints were built.

## Content

One part, in `bvw:hint-table`, compressed as the section's `compression` says. It lists level-0 regions, and for each one the hint of each of its level-0 chunks: mixed, or uniformly `Unset`, `Air` or one material.

A writer computes the hints exactly from the source's voxels. A chunk is uniform only when every one of its 32³ voxels is the same.

## Reading hints

With a fresh `bvw:fill-hints`:

- A chunk in a region the table lists has the hint the table gives it.
- A chunk in a region the source lists but the table doesn't has no hint: it's unknown, and a reader reads the region to find out.
- A chunk in a region the source doesn't list is uniformly `Unset`, as the source says.
- A region the table lists but the source doesn't is ignored.

Without one, because the file has none or it's stale, every chunk in a listed region has no hint, and every chunk in an unlisted region is still uniformly `Unset`.

**Coarse hints are worked out, never stored.** A level-`L` chunk is uniform only when every level-0 chunk under it is uniform with the same voxel, counting the chunks of unlisted regions as uniformly `Unset`. Otherwise it has no hint.
