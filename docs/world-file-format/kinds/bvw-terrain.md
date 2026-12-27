# `bvw:terrain`

A terrain's settings: everything a terrain's voxels are made from, in one copy. They hold the terrain's own settings, its noise fields, its painted maps' settings and cues, the stack of noise layers and erosion steps that builds its surface, its soil layers, material rules and cave carvers, and its water settings and water guides. Nothing that grows with the world's area is in this section: a painted map's cells are in sections of their own.

This page says what the section holds and what a reader refuses. What the settings make, the voxels themselves, belongs to `bvw_terrain` at the section's [algorithm version](#the-algorithm-version), and is documented with its code. The one-line meanings below say what each setting is for, not how it's worked out.

| | |
|---|---|
| Keys | None: one part |
| Encoding | `application/json` |
| Attributes | `algorithm_version`, required; `grid`, optional |
| Required | Always. Every writer writes `true`, and a reader goes by the flag. |
| Derived | No |

## Rules

- **At most one.** A file holds at most one `bvw:terrain` section without `sources`, whatever its grid. Two or more refuse the file, naming each of them, whether they're required or optional.
- **On the world's own grid.** A `grid` attribute naming another grid makes it a section the reader can't use, as it does any `bvw:` section.
- **A material table.** A file with a `bvw:terrain` section and no `bvw:materials` section is refused, since the settings always name a base material. The settings name materials by the material IDs of that table.
- **Always required.** Authored voxels sit on the terrain, so a reader that can't make the terrain mustn't show them floating. Every writer writes `required: true`, and a reader goes by the flag, as the envelope says.
- **Compression** is the writer's choice.

## The algorithm version

**`algorithm_version`** is an integer, 0 or more: the version of the algorithm that makes the settings' voxels. It's an attribute of the section's entry, not a field of its JSON, since it's part of the section's meaning, and a reader judges it from the manifest alone, as it judges `grid`:

```json
{ "id": 2, "kind": "bvw:terrain", "encoding": "application/json", "compression": "none",
  "required": true, "attributes": { "algorithm_version": 0 },
  "part": { "hash": "…", "size": 4120 } }
```

- A reader that doesn't make that version can't use the section, and nor can one that finds the attribute missing. The section is required, so the reader refuses the file, naming both numbers, such as "needs terrain algorithm version 1, this reader makes 0". An editor can't open the file, by the [editors' rule 4](../envelope.md#writing-a-world-file-the-editors-rules).
- Version 0 is the only version, and it's unstable: another release of BVW may give other voxels for the same settings. Within one release, the same settings and painted maps give the same voxels on every platform.

## Content

The part is a JSON object: the settings' [top level](#the-top-level). The records below make up the rest.

### Conventions

- **Field names** are snake_case, such as `feature_size`, and enumerated values are lowercase strings, such as `fbm` or `add`.
- **Every field on this page is required**, unless the page says a field belongs only to some kinds of its record, such as a cave carver's `style`. A reader refuses settings that lack a field, or hold one that isn't of the type the page gives it.
- **Lengths and heights** are in level-0 voxels, and heights are y coordinates on the world's grid.
- **Lists** keep the order the page gives each. Where the page gives none, the order changes no voxel: it's the order an editor shows them in.

The types:

| Type | Value |
|---|---|
| number | A JSON number, read as the nearest `f64`. A writer writes it in its shortest round-trip form, the fewest digits that read back to the same `f64`, as `serde_json` writes one, such as `0.1`, `64.0` or `1e-300`, so that it reads back to the bits it was written from. |
| integer | A JSON number written without a fraction or exponent, below 2^53 in magnitude. Each integer field gives its range. |
| boolean | `true` or `false`. |
| string | Free text, for a name, which needn't be unique. |
| key | A random version 4 UUID, written hyphenated and lowercase, as markers' IDs are, in the format's one UUID space. It's fixed when its item is created, unique within the terrain, and kept through renames, reorders and edits. A reference names an item by its key, never by its name. |
| seed number | An integer from 0 to 4294967295 (a `u32`), picked at random when its item is created. |
| material ID | An integer from 0 to 4294967295 (a `u32`), naming a material of the file's material table. |
| position | An object `{ "x", "z" }` of two numbers: a point in level-0 voxels on the world's grid, seen from above. |
| pair | An object `{ "from", "to" }`. |
| setting | A number, or a [curve](#curves) over an [input](#inputs), so that it can vary across the world. |

A number field takes any JSON number: `64` reads as `64.0`. The terrain seed is a 64-bit value, too large for the integers the format writes, so it's a string.

### The top level

| Field | Type | Range | Meaning |
|---|---|---|---|
| `base_height` | number | Any | The height the terrain surface starts from, beneath the stack. |
| `base_material` | material ID | In the material table, not retired | The material of solid voxels below the last soil layer, where no material rule gives another. |
| `seed` | string | 16 lowercase hex digits | The terrain seed, a 64-bit number. Every noise field, erosion step, cave carver and cue map mixes it with its own seed number. |
| `sea_level` | number | Any | The height of the sea, which covers the columns below it that are joined to the world's edge through columns below it. Stream power drains to it, with water or without. |
| `rectangle` | pair of positions | Integer coordinates, `from` below `to` on both axes | The terrain rectangle: the columns from `from` up to, but not including, `to`. |
| `fill` | string | `floor` or `none` | What lies beyond the rectangle: a flat floor, under the sea wherever it lies below the sea level and water is enabled, or nothing. |
| `fill_height` | number | Any | The height of the floor beyond the rectangle, which the surface blends toward inside its edge with either fill. |
| `fill_margin` | number | 0 or more | How far inside the rectangle's edge the surface blends toward the fill height. 0 turns the blend off. |
| `water` | [water settings](#water) | | The settings of the sea, lakes and rivers. |
| `noise_fields` | array of [noise fields](#noise-fields) | | Named noises that settings can follow. |
| `painted_maps` | array of [painted maps](#painted-maps) | | Maps painted cell by cell over the rectangle, that settings can follow. |
| `stack` | array of [stack entries](#the-stack) | | What builds the terrain surface, bottom first. |
| `soil_layers` | array of [soil layers](#soil-layers) | | What lies beneath the surface, from the surface down. |
| `material_rules` | array of [material rules](#material-rules) | | What picks solid voxels' materials over the soil layers, bottom first, so that a later rule wins. |
| `cave_carvers` | array of [cave carvers](#cave-carvers) | | What carves the caves. |
| `water_guides` | array of [water guides](#water-guides) | | What steers the water. Lake guides are carved first, then paths, each in the list's order. |

### Noise fields

A noise field is a named 2D noise that gives each column a value from −1 to 1. It means nothing until something follows it.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `key` | key | | Its key, by which inputs name the field. |
| `name` | string | | Its name, which an editor shows. |
| `seed` | seed number | | The field's own seed number. |
| `style` | string | `fbm`, `ridged` or `billow` | How each octave's noise is shaped: as it is, into sharp crests, or into rounded lumps. |
| `feature_size` | number | Above 0 | The wavelength of the first octave. |
| `octaves` | integer | 1 or more | How many octaves of noise it sums. |
| `roughness` | setting | 0 or more | Each octave's amplitude against the one before it. |
| `lacunarity` | number | Above 1 | What each octave's wavelength is divided by against the one before it. |
| `valley_smoothing` | setting | 0 to 1 | How much fine detail fades where the field is low. |
| `slope_smoothing` | setting | 0 or more | How much fine detail fades where the field is steep. |
| `warp_strength` | setting | Any | How far the warp moves the field. 0 is no warp. |
| `warp_size` | number | Above 0 | The wavelength of the warp's noise. |
| `warp_octaves` | integer | 1 or more | How many octaves the warp's noise sums. |
| `steerings` | array of [field steerings](#field-steerings) | | Map cues that move the field's value where they're painted. |

A noise field whose `slope_smoothing` is anything but the number 0 is *slope-smoothed*. A reader works out each field's gradient, the first derivative order, and carries derivatives to the fourth order at most. A field takes the fields its settings and field steerings follow to the order it's worked out to, but a slope-smoothed field takes those its `roughness` and `warp_strength` follow to one order more, since its smoothing takes the gradient of the sum of octaves that those two shape. A slope-smoothed field taken to the fourth order would need a fifth, so slope-smoothed fields can follow one another at most 3 deep: at most 3 in a chain where each follows the next through its `roughness` or `warp_strength`, with any fields between that are not slope-smoothed, or that follow the next through another setting or a field steering, counting for nothing.

### Field steerings

A field steering moves its noise field's value toward a target wherever its map cue is painted. The steerings of one cue map apply together, and those of different cue maps apply map by map, in the order the list first names each map.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `cue` | key | A map cue's | The map cue that steers the field, of any cue map. |
| `target` | setting | −1 to 1 | The value the field moves toward. |
| `strength` | setting | 0 to 1 | How far the field moves toward the target, times the cue's weight. |

### Painted maps

A painted map is a map the author paints cell by cell over the terrain rectangle: a value map, holding a value in each cell, or a cue map, holding one of its own map cues, or none, and a level. These are its settings, and its cells aren't in this section.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `key` | key | | Its key, by which inputs name a value map, and the sections of its cells name their map. |
| `name` | string | | Its name, which an editor shows. |
| `enabled` | boolean | | Whether the map counts. A disabled one reads as unpainted everywhere. |
| `kind` | string | `values` or `cues` | A value map or a cue map. |

A value map has no other field. A cue map has these too:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `seed` | seed number | | The map's own seed number, for the wobble of its borders. |
| `edge_softness` | number | Above 0 | How far its cues' weights blur over their edges. |
| `wobble_strength` | number | 0 or more | How far its borders wobble. |
| `wobble_size` | number | Above 0 | The wavelength of the wobble. |
| `outside` | key or `null` | One of the map's own cues | The cue that everything beyond the rectangle counts as, for a cue's distance in, or `null` for none. |
| `cues` | array of [map cues](#map-cues) | | The map's own cues. |

### Map cues

A map cue is one of a cue map's own entries, such as Mountains or Lake. It means what the field steerings and settings that read it make of it.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `key` | key | | Its key, by which field steerings, cue readings and its map's `outside` name the cue. |
| `name` | string | | Its name, which an editor shows. |
| `colour` | array of 3 integers | Each 0 to 255 | The colour an editor shows the cue in: red, green and blue, in sRGB. |
| `slot` | integer | 1 to 255, one cue to a slot within its map | The number its map's cells name it by. |

### The stack

`stack` holds the noise layers and erosion steps in one array, bottom first, since they interleave. Each entry names what it is in `entry`, and each starts from the surface the entries beneath it left, the base height for the first.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `entry` | string | `noise_layer` or `erosion_step` | What the entry is. |
| `key` | key | | Its key, which identifies the entry through renames and reorders. |
| `name` | string | | Its name, which an editor shows. |
| `enabled` | boolean | | Whether the entry counts. A disabled one is skipped. |

#### Noise layers

A noise layer combines its height with the surface below it. It has these besides `entry`, `key`, `name` and `enabled`:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `height` | setting | Any | The layer's height. |
| `blend` | string | `add`, `max`, `min` or `replace` | How it combines with the surface below: adds its height, raises the surface to it, cuts the surface down to it, or puts it in the surface's place. |
| `smoothness` | setting | 0 or more | How far `max` and `min` round off where the two meet. `add` and `replace` ignore it. |
| `opacity` | setting | 0 to 1 | How much of the blend's result the layer keeps, against the surface below. |

#### Erosion steps

An erosion step erodes the surface below it: stream power over the whole world, then the gully filter in every column. It has these besides `entry`, `key`, `name` and `enabled`:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `seed` | seed number | | The step's own seed number, for its gully filter's pivots. |
| `stream_power` | object | | Stream power's settings, below. |
| `gully_filter` | object | | The gully filter's settings, below. |

`stream_power`:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `enabled` | boolean | | Whether stream power runs. |
| `node_spacing` | number | Above 0 | The distance between its grid's nodes. |
| `erodibility` | setting | 0 or more | How readily the ground erodes. |
| `area_exponent` | number | 0 or more | How strongly the area draining through a node speeds its erosion. |
| `time_step` | number | Above 0 | Each step's length. |
| `steps` | integer | 1 or more | How many steps it runs. |
| `diffusivity` | number | 0 or more | How strongly slopes spread each step. |
| `uplift` | number | 0 or more | How much ground rises over the run, in proportion to its height above the sea level. |

`gully_filter`:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `enabled` | boolean | | Whether the gully filter runs. |
| `gully_size` | number | Above 0 | The spacing of the first octave's gullies. |
| `octaves` | integer | 1 or more | How many octaves of gullies it builds. |
| `lacunarity` | number | Above 1 | What each octave's spacing is divided by against the one before it. |
| `gain` | number | 0 or more | Each octave's amplitude against the one before it. |
| `strength` | setting | Above 0 | How deep gullies cut. |
| `weight` | setting | 0 or more | The gullies against the fade target. Below 1 keeps peaks pointed. |
| `detail` | setting | 0 or more | Above 1, finer gullies reach gentler ground. |
| `slope_weight` | number | 0 or more | The slope's weight in an octave's direction, against the bends of the gully walls before it. |
| `slopes` | pair of numbers | `from` below `to` | The slopes, in height per voxel, over which gullies grow from none to full strength. |
| `fade_amount` | number | 0 to 1 | How far the fade target reaches. |
| `crest_sharpness` | number | 0 or more | How sharply an octave's ridges and creases stop finer gullies. |
| `fade_heights` | pair of numbers | `from` below `to` | The surface heights that map to fade targets −1 and 1. |
| `jitter` | number | 0 to 1 | How far a pivot strays from its cell's centre. |
| `wall_softness` | number | 0 to 1 | How much the sign of the gully walls' bends softens. |

### Soil layers

A soil layer is a material and a thickness beneath the terrain surface. The first lies at the surface, and each starts where the one above it ends.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `key` | key | | Its key, by which a soil layers condition names it. |
| `name` | string | | Its name, which an editor shows. |
| `enabled` | boolean | | Whether the soil layer counts. A disabled one is skipped, and the ones below it move up. |
| `material` | material ID | In the material table, not retired | Its material. |
| `thickness` | setting | 0 or more | How thick it is. It may be fractional. |

### Material rules

A material rule picks the material of every solid voxel that meets all its conditions, over what the soil layers and the base material give.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `key` | key | | Its key, which a chance condition hashes with each voxel's position. |
| `name` | string | | Its name, which an editor shows. |
| `enabled` | boolean | | Whether the rule counts. A disabled one is skipped. |
| `material` | material ID | In the material table, not retired | The material it gives. |
| `conditions` | array of [conditions](#conditions) | | What a voxel must meet, all of it. An empty list matches every solid voxel. |

### Conditions

Each condition names what it is in `condition`.

**A range** matches a voxel whose input lies from `from` up to, but not including, `to`. Where the ends meet or cross, it's empty.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `condition` | string | `range` | What the condition is. |
| `input` | [input](#inputs) | | What the range is over. |
| `from` | setting or `null` | Any | The lowest value it matches, or `null` for no lower end. |
| `to` | setting or `null` | Any | The value its matches lie below, or `null` for no upper end. |

**Soil layers** match a voxel that lies in one of them. One that names no soil layer and not the base matches nothing.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `condition` | string | `soil_layers` | What the condition is. |
| `soil_layers` | array of keys | Soil layers' | The soil layers it matches. |
| `base` | boolean | | Whether it matches a voxel below every soil layer too. |

**Nearest water** matches a voxel whose column's nearest water, within the cap of `distance_to_water`, is of one of its kinds.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `condition` | string | `nearest_water` | What the condition is. |
| `water` | array of strings | Each `sea`, `lake` or `river` | The kinds of water it matches. |

**Chance** matches a share of voxels, picked by a hash of each voxel's position and the rule's key.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `condition` | string | `chance` | What the condition is. |
| `chance` | setting | 0 to 1 | The share it matches. |

### Cave carvers

A cave carver is a 3D noise shaped as rooms, tunnels or fissures, which carves air out of the solid below the terrain surface. Its noise settings are plain numbers. Only its openness or width can vary.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `key` | key | | Its key, which identifies the carver through renames and reorders. |
| `name` | string | | Its name, which an editor shows. |
| `enabled` | boolean | | Whether the carver counts. A disabled one carves nothing. |
| `shape` | string | `rooms`, `tunnels` or `fissures` | Blobs and galleries; tunnels that wind where two noises' zero surfaces cross; or thin sheets along one noise's zero surface. |
| `seed` | seed number | | The carver's own seed number. |
| `style` | string | `fbm`, `ridged` or `billow` | Rooms only. How each octave's noise is shaped, as a noise field's style. |
| `feature_size` | number | Above 0 | The horizontal wavelength of the first octave. |
| `vertical_stretch` | number | Above 0 | How much taller than wide the noise is. Below 1 is flatter. |
| `octaves` | integer | 1 or more | How many octaves of noise it sums. |
| `roughness` | number | 0 or more | Each octave's amplitude against the one before it. |
| `lacunarity` | number | Above 1 | What each octave's wavelength is divided by against the one before it. |
| `warp_strength` | number | Any | How far the warp moves the noise. 0 is no warp. |
| `warp_size` | number | Above 0 | The wavelength of the warp's noise. |
| `warp_octaves` | integer | 1 or more | How many octaves the warp's noise sums. |
| `openness` | setting | 0 to 1 | Rooms only. How much of the noise is air: 0 carves nothing, and 1 all of it. |
| `width` | setting | 0 or more | Tunnels and fissures only. Their typical width across. 0 carves nothing. |

### Water

The water settings are plain numbers: none of them can vary.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `enabled` | boolean | | Whether the terrain has a sea, lakes and rivers. |
| `material` | material ID | In the material table, not retired | The water material, for the sea, lakes and rivers alike. |
| `river_start` | number | Above 0 | The flow, in columns, at which a river starts. |
| `river_width` | number | Above 0 | A river's width where its flow is 1,000,000 columns. |
| `width_exponent` | number | 0 or more | How a river's width grows with its flow. |
| `river_depth` | number | Above 0 | A river's depth where its flow is 1,000,000 columns. |
| `depth_exponent` | number | 0 or more | How a river's depth grows with its flow. |
| `min_width` | number | Above 0, at most `max_width` | The narrowest a river is. |
| `max_width` | number | Above 0 | The widest a river is. |
| `freeboard` | number | 0 or more | How far a river's water stands below the surface it runs over. |
| `smoothing` | integer | 0 or more | How many rounds of corner cutting smooth a river's course. |
| `meander` | number | 0 or more | How far a river's course bends sideways, in river widths. |
| `meander_length` | number | 0 or more | The wavelength of the bends, in river widths. |
| `min_meander_length` | number | 0 or more | The shortest wavelength of the bends. |
| `meander_slope` | number | 0 or more | The steepness, in height per voxel, above which a course doesn't bend. |
| `lake_min_depth` | number | 0 or more | How deep a depression must be to be a lake. |
| `lake_min_area` | number | 0 or more | How many columns a depression must hold to be a lake. |

### Water guides

A water guide is a source, a path or a lake that steers the water. Each names what it is in `guide`. Its numbers are plain numbers.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `guide` | string | `source`, `path` or `lake` | What the guide is. |
| `key` | key | | Its key, which identifies the guide through renames and reorders. |
| `name` | string | | Its name, which an editor shows. |
| `enabled` | boolean | | Whether the guide counts. A disabled one is skipped. |

**A source** starts or grows a river where it stands:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `position` | position | | Where it stands. |
| `area` | number | 0 or more | The columns it adds to the flow there. |

**A path** carves a valley along a line, whose floor never climbs:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `points` | array of positions | At least 2 | The line, from its first point. |
| `width` | number | Above 0 | The valley's width. |
| `depth` | number | Above 0 | How far its floor lies below the lowest ground reached so far along the line. |
| `flow` | number | 0 or more | The columns it adds to the flow at its first point. |

**A lake** digs a bowl and holds water inside a shore:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `outline` | array of positions | At least 3, not crossing itself | The shore: a closed outline through its points in order, back to the first. |
| `depth` | number | Above 0 | How deep the bowl is dug below the water level. |
| `level` | number or `null` | Any | The water level, or `null` for the lowest ground along the outline. |

An outline crosses itself when two of its edges, the closing edge included, share any point other than the one end two neighbouring edges share. So an outline that touches itself at a point, doubles back along an edge or repeats a point crosses itself.

### Curves

A setting is a number, or a curve: an object holding `input`, what the curve is over, and exactly one of `points` and `terraces`, which says its form. Each value inside a curve is a setting of the same kind, so curves nest as deep as the author likes.

**Points** pass through control points by Steffen's monotone interpolation, and keep the first and last point's values beyond them.

| Field | Type | Range | Meaning |
|---|---|---|---|
| `input` | [input](#inputs) | | What the curve is over. |
| `points` | array of points | At least 1, and at least 2 when `repeat` is `true` | The control points, by rising input. |
| `repeat` | boolean | | Whether the points describe one period, from the first point's input to the last's, that repeats along the input, rising by the last value less the first each period. |

A point:

| Field | Type | Range | Meaning |
|---|---|---|---|
| `input` | number | Any, each point's above the one before it | Where the point stands on the curve's input. |
| `value` | setting | The setting's range | The curve's value there. |

**Terraces** turn the input into steps:

```json
{ "input": "surface_below", "terraces": { "step_height": 6.0, "sharpness": 0.6 } }
```

| Field | Type | Range | Meaning |
|---|---|---|---|
| `input` | [input](#inputs) | | What the curve is over. |
| `terraces` | object | | The terraces' settings: |
| `terraces.step_height` | setting | Above 0 | The height of each step. |
| `terraces.sharpness` | setting | 0 to 1 | How sharp each step is: 0 is a straight ramp, and 1 makes flat treads. |

```json
{ "input": "77ec40bc-ed38-4d49-b359-47b82eb1846c",
  "points": [ { "input": -1.0, "value": -40.0 },
              { "input": 0.0, "value": 8.0 },
              { "input": 1.0, "value": { "input": "340ae6e4-a87e-437f-acc3-a887c28a5ebd",
                                         "points": [ { "input": 0.0, "value": 70.0 } ], "repeat": false } } ],
  "repeat": false }
```

A range on this page applies to a setting's every number: where the setting is a curve, to each point's value, at every depth. A terraces curve's step height and sharpness keep their own ranges.

A points curve never passes its points, so where every point is in range, the curve is too, unless it repeats: each repeat rises by its last value less its first, which carries it past any bound. Terraces climb a step at a time without end. So on a setting with a range, bounded at either end, a repeating curve must end at the value it starts with, the same number or the same curve, and a terraces curve is refused. Terraces are for settings with no range: a noise layer's `height`, a noise field's `warp_strength`, and a range's `from` and `to`.

### Inputs

An input is a string, or an object naming a cue reading.

- **A noise field's key** reads the field's value in the column, from −1 to 1.
- **A value map's key** reads the map's value in the column, from 0 to 1, and 0 where it's unpainted, where the map is disabled and beyond the rectangle.
- **A built-in input's name**, below. A key is a UUID, so it's never a name.
- **A cue reading**, `{ "cue": <key>, "reading": <reading> }`, reads a map cue at the column. `cue` is a map cue's key, and `reading` is one of:
  - `weight`, from 0 to 1: how much of the cue is painted nearby;
  - `distance_in`, from 0 to 1,024 voxels: how far inside the cue's painted area the column lies;
  - `level`, from 0 to 1: the level painted in the cue's own cells nearby.

The built-in inputs:

| Name | What it reads |
|---|---|
| `surface_below` | The surface the stack's entries beneath the noise layer left. |
| `height` | The height of a voxel's centre, y + 0.5. |
| `depth` | How far a voxel's centre lies below its column's terrain surface. |
| `slope` | The terrain surface's slope at the column's centre, in degrees, from 0 for flat to 90 for vertical. |
| `surface_height` | The column's terrain surface. |
| `depth_below_cave` | How far a voxel lies below the nearest cave air above it in its column: 0.5 for the top voxel of a cave floor. Infinite with no cave air above. |
| `height_above_cave` | How far a voxel lies above the nearest cave air below it in its column: 0.5 for the bottom voxel of a cave ceiling. Infinite with no cave air below. |
| `water_depth` | The column's water level less its surface, and 0 where it's dry. |
| `distance_to_water` | How far the nearest wet column is, 0 in a wet one, capped at 8. |
| `height_above_water` | The column's surface less the nearest wet column's water level. Beyond the cap of `distance_to_water` it has no value: a range over it matches nothing, and a curve over it gives its last point's value. |
| `flow` | How many columns drain through the column, its own included. |

Each setting takes only some inputs, and a curve inside it takes the same:

| Settings | The inputs they take |
|---|---|
| A noise layer's `height`, `opacity` and `smoothness` | A noise field, a value map, a cue reading, `surface_below` |
| A noise field's `roughness`, `valley_smoothing`, `slope_smoothing` and `warp_strength`; a field steering's `target` and `strength`; an erosion step's `erodibility`, and its gully filter's `strength`, `weight` and `detail` | A noise field, a value map, a cue reading |
| A soil layer's `thickness`; a range's `from` and `to`; a chance's `chance` | A noise field, a value map, a cue reading, `surface_height`, `slope`, `water_depth`, `distance_to_water`, `height_above_water`, `flow` |
| A cave carver's `openness` and `width` | A noise field, a value map, a cue reading, `surface_height`, `slope`, `depth`, `height` |
| A range's `input` | A noise field, a value map, a cue reading, `height`, `depth`, `slope`, `surface_height`, `depth_below_cave`, `height_above_cave`, `water_depth`, `distance_to_water`, `height_above_water`, `flow` |

## Settings a reader refuses

A reader refuses settings that hold any of the following:

- a cycle between noise fields, through their settings or their field steerings; a reference to a key that doesn't exist, whether a noise field's, a value map's, a soil layer's or a map cue's; or an input whose key names anything but a noise field or a value map, such as a cue map;
- a field steering whose `target` or `strength` follows the field it steers;
- slope-smoothed noise fields that follow one another more than 3 deep, as [Noise fields](#noise-fields) says;
- two map cues of one cue map with one `slot`, or a cue map's `outside` naming a cue that isn't its own;
- a material ID that the file's material table doesn't hold, a retired one included;
- a missing field that this page requires, or one that isn't of the type the page gives it, such as an integer field holding `1.5`;
- an unknown value where a reader has to choose what to do: a `style`, a `blend`, a `shape`, a curve's form, a `condition`, an input, including one a setting doesn't take, an `entry` of the stack, a `guide`, a kind of water, a `fill`, a painted map's `kind` or a cue reading's `reading`;
- a curve with no points, a repeating curve with fewer than two, or points whose inputs don't strictly rise;
- on a setting with a range, a repeating curve that doesn't end at the value it starts with, or a terraces curve, as [Curves](#curves) says;
- a number that isn't finite;
- a value out of range:
  - `octaves`, `warp_octaves` or an erosion step's `steps` below 1;
  - `feature_size`, `warp_size`, `vertical_stretch`, `step_height`, a repeating curve's period, `node_spacing`, `time_step`, `gully_size` or a gully filter's `strength` at 0 or below;
  - `lacunarity` at 1 or below;
  - `roughness`, `smoothness`, `slope_smoothing`, `erodibility`, `area_exponent`, `diffusivity`, `uplift`, `gain`, a gully filter's `weight`, `detail`, `slope_weight` or `crest_sharpness` below 0;
  - `valley_smoothing`, `sharpness`, `opacity`, `chance`, `openness`, `fade_amount`, `jitter` or `wall_softness` outside 0 to 1;
  - a gully filter's `slopes` or `fade_heights` whose `from` isn't below its `to`;
  - `thickness` or a cave carver's `width` below 0;
  - a `rectangle` whose `from` isn't below its `to` on either axis, or a `fill_margin` below 0;
  - a `river_start`, `river_width`, `river_depth`, `min_width` or `max_width` at 0 or below, or a `min_width` above the `max_width`;
  - a `width_exponent`, `depth_exponent`, `freeboard`, `smoothing`, `meander`, `meander_length`, `min_meander_length`, `meander_slope`, `lake_min_depth` or `lake_min_area` below 0;
  - a source's `area` or a path's `flow` below 0, or a path's `width` or `depth`, or a lake's `depth`, at 0 or below;
  - a path with fewer than 2 `points`, or a lake's `outline` with fewer than 3 points or crossing itself;
  - a field steering's `target` outside −1 to 1, or its `strength` outside 0 to 1;
  - a map cue's `slot` outside 1 to 255, or a `colour` channel outside 0 to 255;
  - an `edge_softness` or a `wobble_size` at 0 or below, or a `wobble_strength` below 0.

For a setting that follows a field, every number in its curves must be in range, as [Curves](#curves) says.

Nothing else is capped, a range's ends included: a range over `slope` from 95 matches nothing. Nothing is clamped.

Settings that hold any of these are malformed. The section is required, so a reader refuses the file over them, as it refuses a malformed material table, listing every problem and where it is, such as "noise layer "Hills": opacity 1.4 is outside 0..1". A reader checks the whole of the settings, the settings it doesn't use included, so that every reader refuses the same settings.

## How the settings grow

- **Version 0 is unstable**, so a release may add fields and values to the settings.
- **The form is read forever.** BVW reads the settings' JSON form forever, as it reads every form. The `algorithm_version` attribute decides whether a reader can use the section, and what the settings make is `bvw_terrain`'s at that version.
- **Every JSON object in the settings is a record**, as the format's records are. A reader ignores an unknown un-prefixed field, and an editor keeps it. A namespaced field, such as `"mygame:note"`, is user data, which a reader keeps and hands back, and never interprets.
- **Every field on this page is required.** Only a field added later may be left out, and each such field has a default, its absence, that gives the voxels the settings gave before it existed.
- **An unknown value where a reader has to choose** what to do, such as a style, a blend or an input, is refused, as above.

So an older release that ignores a newer field gives other voxels without saying so. That's accepted, since version 0 promises nothing across releases. A frozen version will fix its fields.

## Example

A terrain of one noise field and one noise layer, a soil layer of grass over stone, and no water, caves or painted maps. Its material table holds stone as 0, grass as 1 and water as 2. The water is disabled, and still holds every field.

```json
{
  "base_height": 0.0,
  "base_material": 0,
  "seed": "5f3a9c0e12d4b876",
  "sea_level": -8.0,
  "rectangle": { "from": { "x": -512, "z": -512 }, "to": { "x": 512, "z": 512 } },
  "fill": "none",
  "fill_height": 0.0,
  "fill_margin": 0.0,
  "water": {
    "enabled": false, "material": 2,
    "river_start": 20000.0, "river_width": 16.0, "width_exponent": 0.5,
    "river_depth": 4.0, "depth_exponent": 0.4, "min_width": 1.0, "max_width": 48.0,
    "freeboard": 0.5, "smoothing": 2, "meander": 1.5, "meander_length": 14.0,
    "min_meander_length": 24.0, "meander_slope": 0.02,
    "lake_min_depth": 2.0, "lake_min_area": 64.0
  },
  "noise_fields": [
    { "key": "5f8ae87c-c845-435a-8df9-cb5613668254", "name": "Hills", "seed": 7,
      "style": "fbm", "feature_size": 256.0, "octaves": 4, "roughness": 0.5,
      "lacunarity": 2.0, "valley_smoothing": 0.0, "slope_smoothing": 0.0,
      "warp_strength": 0.0, "warp_size": 64.0, "warp_octaves": 1, "steerings": [] }
  ],
  "painted_maps": [],
  "stack": [
    { "entry": "noise_layer", "key": "ab9382a0-900f-4d59-9dc6-0ce7f867a966",
      "name": "Hills", "enabled": true,
      "height": { "input": "5f8ae87c-c845-435a-8df9-cb5613668254",
                  "points": [ { "input": -1.0, "value": 0.0 }, { "input": 1.0, "value": 48.0 } ],
                  "repeat": false },
      "blend": "add", "smoothness": 0.0, "opacity": 1.0 }
  ],
  "soil_layers": [
    { "key": "41d28b67-4c8e-4ab6-a070-9496c80e2b3b", "name": "Topsoil", "enabled": true,
      "material": 1, "thickness": 2.0 }
  ],
  "material_rules": [],
  "cave_carvers": [],
  "water_guides": []
}
```

The `terrain` fixture holds settings with every feature on.
