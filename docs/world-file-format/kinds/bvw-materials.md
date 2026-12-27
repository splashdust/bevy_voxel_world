# `bvw:materials`

The material table: the world file's list of its materials, giving each one's material ID, its name and any properties the file suggests for it. Voxels and other sections refer to a material by its material ID.

| | |
|---|---|
| Keys | None: one part |
| Encoding | `application/json` |
| Attributes | None |
| Required | Whenever the file has a `bvw:voxels` or a `bvw:terrain` section. A file with voxels or a terrain and no material table is refused. |
| Derived | No |

A file holds at most one source `bvw:materials` section. Every grid in the file shares it. A reader refuses a file with several source tables, naming their section IDs. A derived copy in another encoding does not count as a source table.

## Content

A JSON object with two fields:

- `materials`, required, an array with one entry per material;
- `retired`, optional, an array listing the [retired material IDs](#retired-material-ids).

An entry of `materials` looks like these:

```json
{ "materials": [
  { "id": 0, "name": "stone" },
  { "id": 7, "name": "lamp", "emission": 12, "light_color": [1.0, 0.6, 0.2], "mygame:flicker": true },
  { "id": 9, "name": "leaves", "texture": { "all": "leaves.png" }, "base_color": [0.6, 0.9, 0.5],
    "translucency": { "draw": "cutout", "light_filter": { "dim": 1 } } }
] }
```

| Field | Value |
|---|---|
| `id` | Required. The material ID, an integer from 0 to 4294967295 (a `u32`). |
| `name` | Required. A string, opaque, case-sensitive and unique within the table. |
| `emission` | Optional. A suggested light level for the voxel light the material gives off, a number from 0 to 15. |
| `light_color` | Optional. A suggested light colour, as `[r, g, b]` in linear RGB. |
| `texture` | Optional. The images of the material's faces, as an object naming images in the file's `bvw:images` section. |
| `base_color` | Optional. A colour that multiplies the material's texture, as `[r, g, b]` or `[r, g, b, a]` in linear RGB. |
| `translucency` | Optional. How the material's voxels let light and sight through, as an object. |

The array's order means nothing.

## Material IDs and names

- The editor assigns material IDs, in any order and with gaps.
- A material ID never changes meaning. Once its material is removed, the ID is retired: the table lists it in `retired`, and it's never given to another material.
- A reader binds each material to one of its own, typically by name. A material it can't bind refuses the file, and the refusal names it by name and material ID.
- Air and `Unset` aren't materials. The voxel encodings store them apart from material IDs.
- A duplicate material ID or a duplicate name makes the table malformed, which refuses the file. So does an entry whose `id` or `name` is missing or of the wrong type.

## Retired material IDs

`retired` lists the material IDs whose materials the table no longer holds, so that no editor gives one to another material. Data an editor keeps without understanding it, such as a namespaced field of a game that names a material ID, then never silently names the wrong material.

```json
{ "materials": [ { "id": 0, "name": "stone" } ],
  "retired": [ { "id": 1, "name": "mud", "mygame:footstep": "squelch" }, { "id": 5 } ] }
```

`retired` is an array, whose order means nothing, with an entry per retired material ID:

| Field | Value |
|---|---|
| `id` | Required. The retired material ID, an integer from 0 to 4294967295 (a `u32`). |
| `name` | Optional. A string: the name the material had when it was removed. It needn't be unique, and a reader never binds it. |

An entry takes namespaced fields, as every record does.

`retired` absent means nothing has been retired. A writer leaves it out when it's empty. Readers ignore it, so it never refuses a file or reports anything. It doesn't make a voxel of a retired material ID readable: such a voxel still fails its part, since the table lacks its material.

An ID listed twice, or an entry with no `name`, does no harm.

### What an editor keeps

An editor keeps these invariants. The rest, such as how it picks a new material's ID, is its own.

- An editor never gives a material an ID that's in `retired`.
- A revision an editor writes adds to `retired` every material ID that a revision it read or wrote held and the new one doesn't.
- An ID leaves `retired` only when its own material comes back, as when an undo past a save brings it back. That isn't giving the ID to another material.
- An ID in both `materials` and `retired` is live. An editor reports it, and drops it from `retired`.
- An entry an editor can't read, such as one whose `id` is missing, is reported and kept as written. A `retired` that isn't an array is reported, since the IDs it retired are lost, and replaced with a new array.

To report something here is to tell the editor's user, in whatever way the editor tells them things.

## Properties

Properties are suggestions the game may adopt. They describe the material, not any world that reads the file, and a reader doesn't have to apply them. Together they're the material's material look: how its voxels draw and light. A property never refuses a file: a value a reader can't read is ignored, with a warning, and takes only its own leaf with it. A bad field inside `texture`, `translucency` or `light_filter` is ignored on its own, and the rest of the object is read, except for `translucency`'s `draw`, below.

These are the settings of one material only. The settings of a whole world, such as whether blended faces cast shadows, the order they're drawn in, and how textures are filtered, stay out of the file.

- **`emission`** absent means the material doesn't emit. A value outside 0 to 15 is clamped into that range, with a warning.
- **`light_color`** absent means white. It means nothing without `emission`. Its components are read as follows: a negative component is read as 0, with a warning, and the colour is then scaled so that its brightest component is 1. A colour whose components are all 0 gives off no light. A value that isn't an array of three finite numbers is ignored, with a warning. The colour is linear, as glTF's `KHR_lights_punctual` writes a light's colour, not sRGB.

### `texture`

`texture` is an object whose fields each name an image in the file's [`bvw:images`](bvw-images.md) section, by its part's name. Each field is optional:

| Field | The faces it covers |
|---|---|
| `all` | Every face whose class has no image of its own. |
| `top` | The faces facing up, along +y. |
| `sides` | The four faces facing along x and z. |
| `bottom` | The faces facing down, along −y. |

- Each class of faces takes its own image, or `all`'s if it has none. With neither, its faces draw untextured, in `base_color` alone.
- A name the section lacks, or an image a texture can't use, is ignored with a warning, and the faces it covers draw untextured. So is a field that isn't a string. A file with no `bvw:images` section that a reader uses lacks every name.
- An image a texture uses is square, with a side that's a power of two. An image that isn't is one a texture can't use, though the `bvw:images` section may hold it for other uses.
- `texture` absent, or a value that isn't an object, means every face draws untextured. A value that isn't an object is ignored, with a warning.

There are three classes of faces, as a voxel has no orientation of its own that would tell its six faces apart.

### `base_color`

`base_color` is `[r, g, b]` or `[r, g, b, a]` in linear RGB, as glTF's `baseColorFactor` is, not sRGB. Alpha is linear too, and `[r, g, b]` means an alpha of 1.

- Each component runs from 0 to 1. A component outside that range is clamped into it, with a warning.
- Absent means white, `[1, 1, 1, 1]`. So does a value that isn't an array of three or four finite numbers, which is ignored, with a warning.
- It multiplies the texture's texels, alpha included. So an untextured face draws in the colour, and an untextured blended material is see-through by the colour's alpha.
- Its alpha is ignored on an opaque material.

### `translucency`

`translucency` is an object saying that the material's voxels let light and sight through, and how. Absent means the material is opaque, and so does a value that isn't an object, which is ignored, with a warning.

| Field | Value |
|---|---|
| `draw` | Required. How the material's faces draw: `cutout`, `blended` or `multiplied`. |
| `inner_faces` | Optional. A boolean: whether the faces where two voxels of the material meet show. `true` means shown. |
| `back_faces` | Optional. A boolean: whether a face beside air or `Unset` has a second face on its square, looking back into the voxel, so a lone block of glass shows its far sides through its near ones. `true` means shown. |
| `casts_ao` | Optional. A boolean: whether the material's voxels cast ambient occlusion on the faces around them. |
| `takes_ao` | Optional. A boolean: whether the material's faces take ambient occlusion from the voxels beside them. |
| `light_filter` | Optional. What light loses passing through the material's voxels, as `{ "dim", "color" }`, below. |

`draw` takes one of three values:

- **`cutout`**: each texel either covers the face, when its alpha is 0.5 or more, or leaves a hole in it, as leaves, a grate or a chain fence do.
- **`blended`**: each texel lets part of what's behind it show through, by its alpha, as glass, ice or still water do.
- **`multiplied`**: each texel multiplies what's behind it by `1 - alpha + alpha × colour`, as stained glass does. The face adds no light of its own.

The values of `draw` are fixed for good. A new way of drawing comes as a new optional field beside `draw`, which still names one of the three for readers that don't know the new field. A missing `draw`, or one a reader doesn't know, makes the reader ignore all of `translucency`, with a warning, and the material reads as opaque.

A field other than `draw` that isn't of its type is ignored, with a warning, and takes its default.

`light_filter` is an object of two optional fields:

- **`dim`** is the light levels every colour component drops by for each voxel of the material that light crosses, a number of 0 or more. Absent means 0. A negative one is read as 0, with a warning.
- **`color`** is `[r, g, b]` in linear RGB, as `light_color` is, and is read as `light_color` is: a negative component is read as 0, with a warning, and the colour is then scaled so that its brightest component is 1. Absent means white. A colour drops each component by more levels, the darker that component is. Black blocks all light, while still letting sight through.

A filter that is absent, or that isn't an object, is clear: it passes all light. A reader whose world doesn't propagate light ignores the filter.

#### Defaults by `draw`

Every field but `draw` defaults by `draw`. This table is normative, and its defaults are fixed for good: a reader that builds how a material draws from an entry sets every field, from the entry or from this table, and never from defaults of its own. A writer may leave out any field whose value is the default.

| Field | `cutout` | `blended` | `multiplied` |
|---|---|---|---|
| `inner_faces` | `true` | `false` | `false` |
| `back_faces` | `false` | `true` | `false` |
| `casts_ao` | `true` | `false` | `false` |
| `takes_ao` | `true` | `true` | `true` |
| `light_filter` | clear | clear | clear |

### Nested objects

`texture`, `translucency` and `light_filter` behave as records. A reader ignores unknown un-prefixed fields in them, and an editor that understands the table keeps them. Namespaced fields in them are user data, which a reader keeps and hands back. So more classes of faces, or new ways of drawing, can come later as optional fields.

## Extending the table and its entries

A reader ignores unknown un-prefixed fields on the table's top-level object, on an entry of `materials` and on an entry of `retired`, and an editor that understands the table keeps them. Namespaced fields on each of them, such as `"mygame:flicker"`, are user data that a reader keeps and hands back.

## Example

These 65 bytes, with no trailing newline, are a table of two materials with no properties:

```json
{"materials":[{"id":0,"name":"stone"},{"id":300,"name":"brass"}]}
```
