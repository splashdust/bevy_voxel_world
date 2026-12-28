# `bvw:markers`

Markers: pieces of user data an author placed on one grid of the world file, each at a voxel, a voxel range or a point, with a class and an ID that never names anything else. A reader keeps markers and hands them back, but never interprets them.

| | |
|---|---|
| Keys | None (one part), or `region` (a part per region, at any level) |
| Encoding | `application/json` |
| Attributes | `grid`, optional |
| Required | The writer's choice. BVW's writer writes `false`. |
| Derived | No |

A file may hold several `bvw:markers` sections, such as one per grid, or an unkeyed one beside a region-keyed one.

## Content

Each part is a JSON object with one field, `markers`, an array with one entry per marker:

```json
{ "markers": [
  { "id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "class": "spawn", "point": [10.5, 64.0, -3.5], "rotation": [0, 0.707, 0, 0.707] },
  { "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": "chest", "voxel": [12, 63, -4], "mygame:loot": ["rope", "lamp oil"] },
  { "id": "6fa459ea-ee8a-4ca4-894e-db77e160355e", "class": "trigger", "range": { "min": [0, 60, 0], "max": [16, 72, 8] }, "mygame:script": "open_gate" }
] }
```

| Field | Value |
|---|---|
| `id` | Required. A random (version 4) UUID, written hyphenated and lowercase. One UUID space covers markers and any other record these pages give a UUID, and an ID is never reused or redefined. |
| `class` | Required. A string naming what sort of thing the marker is, such as a spawn point or a chest. It's opaque, and many markers share one. |
| A location key | Exactly one of `voxel`, `range` and `point`, below. |
| `rotation` | Optional, with `point` only. |

The array's order means nothing. Namespaced fields, such as `"mygame:loot"`, are user data, and are how a marker carries what it's for. A reader ignores unknown un-prefixed fields, and an editor that understands markers keeps them.

The section's `grid` attribute gives every marker's grid, and absent means the world's own grid. Markers have no grid field of their own.

## Location keys

Every location is in the grid's level-0 voxel coordinates.

| Key | Value | Where it is |
|---|---|---|
| `voxel` | An array of three integers, `[x, y, z]` | The one voxel at that position. |
| `range` | An object `{ "min": [x, y, z], "max": [x, y, z] }` of integer arrays | The voxels from `min` up to, but not including, `max` on each axis, as a Rust `Range` is. `max` must exceed `min` on every axis. |
| `point` | An array of three numbers, `[x, y, z]` | A point in space, where voxel `[x, y, z]` spans `x` to `x + 1` on the x axis, and so on. |

`rotation` is a unit quaternion `[x, y, z, w]` giving the point's orientation. Absent means no rotation. It belongs to `point` only.

A location key never gains a field that changes how it's read. A new shape, such as a rotated box, is a new location key, which a reader that doesn't know it treats as below.

## Malformed markers

A marker is read on its own, so a malformed one never fails the part or the file.

- **No location key the reader knows.** The marker's location is unknown. It's kept and handed back, like any other, but has no place in the world. This is how an older reader treats a marker with a newer location key.
- **Skipped and reported.** A marker is skipped, and the reader reports it, when it has:
  - two or more location keys the reader knows;
  - a missing `id`, or one that isn't a hyphenated lowercase UUID;
  - a missing `class`, or one that isn't a string;
  - a location value of the wrong shape, such as a `voxel` with a fraction or two components;
  - an empty `range`, with `max` not above `min` on some axis;
  - a `rotation` that isn't four finite numbers.
- **A duplicate ID** within the sections a reader reads keeps the first copy it reads and reports the rest. In a region-keyed section, copies of one marker in different parts aren't duplicates, as below.

## Unkeyed and region-keyed sections

- An **unkeyed** section holds all its markers in one part, for markers a reader needs before anything else.
- A **region-keyed** section holds each marker in the part of every region its location overlaps, so a reader reads only the markers of the regions it reads. A point overlaps the region that contains it, a voxel the region that contains it, and a range every region it shares a voxel with. A marker with an unknown location sits wherever its writer put it.
  - A writer may key parts at any level. It keys a big range at a coarser level, so that it sits in fewer parts.
  - The copies of one marker in different parts must be identical. A reader keeps one copy per ID, and reports copies that differ, once per marker.

## References

References between markers, or from a marker to anything else with an ID, are plain UUIDs inside owners' namespaced fields. A reader never checks or rewrites them.
