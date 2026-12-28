# `bvw:terrain-columns`

A terrain's precomputed columns: what the terrain precompute keeps of each column of the terrain rectangle, at each LOD level, for a reader to work out the terrain's voxels from. A game reads them region of columns by region of columns as it streams, and reads neither the noise nor the painted maps that made them.

| | |
|---|---|
| Keys | `columns`, at every LOD level from 0 to `top_level` |
| Encoding | `bvw:column-planes`, see [`encodings/bvw-column-planes.md`](../encodings/bvw-column-planes.md) |
| Attributes | `planes`, `fields`, `cue_readings`, `value_maps`, `top_level` and `made_by`, all required. `grid` is ignored: the section's grid is its `bvw:terrain` source's. |
| Required | Never: it's derived |
| Derived | Yes, from the file's `bvw:terrain` section and every painted map section in it |

## Attributes

- **`planes`**: an array of the names of the built-in planes each part holds, in their order in each part. The names are on the [encoding's page](../encodings/bvw-column-planes.md#the-built-in-planes).
- **`fields`**: an array of the keys of the noise fields kept, sorted.
- **`cue_readings`**: an array of the cue readings kept, each an object `{ "cue": <key>, "reading": <reading> }`, as the settings name a [cue reading](bvw-terrain.md#inputs), sorted by cue key and then by the reading's name.
- **`value_maps`**: an array of the keys of the value maps kept, sorted.
- **`top_level`**: the highest LOD level kept, an integer from 0 to 15.
- **`made_by`**: the version of `bvw_terrain` that made the section, as a string such as `0.1.0`. A game ignores it. The editor reads it to tell another release's columns: version 0 of the algorithm changes between releases, so it treats any version but its own as another algorithm version.
- `grid` is ignored. The section's grid is its `bvw:terrain` source's.

A key is written as the settings write keys: hyphenated and lowercase. Writers sort `fields`, `cue_readings` and `value_maps` so that reordering noise fields or painted maps in an editor rewrites no part. A reader takes the planes in the order the lists give, sorted or not.

A section whose attributes are missing, aren't of these forms, or list a name, a key or a cue reading twice has parts no reader can decode. A reader treats it as it treats a stale one.

## Sources

The precomputed terrain's [derived role](../envelope.md#required-optional-and-derived-sections) requires its sources to be:

- the file's one `bvw:terrain` section, a source section without `sources` of its own;
- every `bvw:terrain-cue-map` and `bvw:terrain-value-map` section in the file, each a source section;
- no other, and none named twice.

Each is named with its section hash when the columns were made. So no painted map is left out of what the columns were made from, and freshness is known from the manifest alone: a change to the settings or to a painted map's cells leaves the section stale, and a painted map section added or removed takes it out of its role. A section whose sources are otherwise is in no role, and a reader skips it, fresh or not.

The section hash of `bvw:terrain` covers its `algorithm_version` attribute, so fresh columns were made under the version the settings name. A change to the settings that leaves every column as it is, such as a change to a material rule, needs no new part: a writer records the settings' new section hash among the sources, which rewrites only the section's entry.

## What a precomputed column holds

A precomputed column keeps the inputs a reader needs to work out the terrain's voxels, and nothing it derives from them:

- its terrain surface, after the rivers and lakes pass and the fill margin;
- its slope;
- its distance to water, the kind of its nearest water, and that water's level, which for a wet column is its own;
- its flow;
- the cave shield's range: the heights beside water that no cave carves;
- the value of each noise field that a soil layer, a material rule or a cave carver follows, directly or through a curve, at any depth of nesting, after its field steerings;
- likewise the value of each cue reading and each value map that one of them follows. So a reader reads no painted map.

A reader derives the rest. A wet column is one at distance 0 from water. Its water depth is its water level less its surface, and its height above water is its surface less its nearest water's level. Soil layers' thicknesses, range ends and chances aren't kept: a reader evaluates their curves over the kept inputs, as it evaluates cave carvers'. So a file doesn't grow with the number of rules. A noise field, cue reading or value map that nothing follows isn't kept.

What each value is, and how it's worked out, is `bvw_terrain`'s, at the `bvw:terrain` section's [algorithm version](bvw-terrain.md#the-algorithm-version).

## Fixed point

Every value is kept as an integer: a whole multiple of a step fixed under the algorithm version, rounded to the nearest, halves away from zero.

| Value | Step |
|---|---|
| Heights: the surface, the water level and the cave shield's range | 1/256 voxel |
| The slope | 1/256 degree |
| A noise field, a cue reading's `weight` or `level`, and a value map | 2⁻¹⁵ |
| A cue reading's `distance_in` | 1/256 voxel |
| The flow, and a river's offset within its cell | Whole columns |
| The distance to water | A third of a voxel, from 0 to 24 within its cap of 8 voxels |

Each value's range, and how the encoding writes it, is on the [encoding's page](../encodings/bvw-column-planes.md#the-built-in-planes).

## LOD levels and cells

- **Every LOD level from 0 to `top_level`** is kept, wherever a region of columns at that level meets the terrain rectangle. A writer lists a part for each such region of columns and no other. BVW's writer writes up to level 15, BVW's highest LOD level: past the rectangle's size a part holds fill, and compresses to almost nothing.
- **A chunk coarser than `top_level`** reads the columns of `top_level`.
- **A cell holds its source column's values.** A level-`L` region of columns holds `region_edge²` cells, a cell every `2^L` columns, as the envelope's [regions of columns](../envelope.md#conventions) hold them. Each cell holds the values of its source column: its minimum corner, or, for a cell a river runs through, the river's column, whose offset within the cell its `river_offset_x` and `river_offset_z` give, `(0, 0)` at the minimum corner. At level 0 a cell is one column, and its offset is `(0, 0)`.
- **An unlisted region of columns reads as the terrain fill.** With the settings' `fill` `floor`, every column in it is the fill column: its surface at the fill height; slope 0; flow 0; where the floor lies below the sea level and water is enabled, sea, with its water level at the sea level and distance to water 0, and elsewhere dry and beyond the distance to water's cap; and every noise field and value map at 0. With `none`, it holds no terrain.

## Content

Each part holds one region of columns at one LOD level, in `bvw:column-planes`, compressed as the section's `compression` says: a plane per value its columns keep, the built-in planes `planes` names, then a plane per noise field, cue reading and value map the other three lists name.

## A game and the precomputed terrain

- **A game can use the file's `bvw:terrain` section only when its precomputed terrain is fresh**: a `bvw:terrain-columns` section and a [`bvw:terrain-hint-bounds`](bvw-terrain-hint-bounds.md) section, each fresh in the role. Columns whose `planes` lack a plane that the reader's release needs count as stale too.
- **Otherwise the section is one it can't use.** It's required, so a game without the terrain precompute refuses the file, naming why, as in "the terrain's precomputed columns are stale: open the file in the editor to precompute them". A game that includes the terrain precompute can work them out itself instead.
- **A file with terrain settings and no precomputed terrain is valid.** An editor opens it, and a game with the terrain precompute can work out its terrain, from settings it may change first. Nothing in the manifest refuses it.
- **`made_by`** is what the editor reads to tell another release's columns. A game ignores it.

## Rules

- **Parts.** A part is listed for each region of columns at each level from 0 to `top_level` that meets the terrain rectangle.
- **Beside the settings.** A file holds such a section only beside a `bvw:terrain` section, in the role its sources give it.
- **Compression** is the writer's choice. BVW's writer writes `deflate`.
