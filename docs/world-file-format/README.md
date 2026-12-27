# The world file format

A world file is a world's authored content as a world reads it: its voxels, its material table, its markers and any other sections, kept together in one directory. These pages say what a world file holds on disk, and what any reader or writer of one must do with it. They are the normative description of the format. Where they and an implementation disagree about a form that has shipped, the pages and that form's fixture win.

The pages are written for editor developers. An editor that writes world files will most likely be a Rust app built on Bevy, since it must render a world the way `bevy_voxel_world` (BVW) does. Nothing here needs BVW's API docs or its source, with one exception: what a `bvw:terrain` section's settings make belongs to `bvw_terrain`, at the section's algorithm version, and is documented with its code. What BVW does with a world file once it has read one is documented with BVW's code, not here.

## Reading order

1. [`envelope.md`](envelope.md): the container, the manifest, sections, part indexes, required, optional and derived sections, refusal, versioning and the editors' rules. Every reader and writer needs all of it.
2. The page of each kind a file holds, under [`kinds/`](kinds/).
3. The page of each binary encoding those kinds use, under [`encodings/`](encodings/).

## Conformance

**A conforming reader**:

- reads every format version up to the one it supports, and refuses a newer one on the version alone;
- refuses a file only for the reasons listed under Refusal in `envelope.md`, and lists them all at once;
- skips every optional section it can't use, and reads the rest of the file without it;
- ignores unknown un-prefixed fields and attributes on every record these pages define, and keeps namespaced ones for whoever owns them;
- treats an object whose bytes don't match the hash and size that name it as failed.

**A conforming writer**:

- writes only what these pages define, plus user data in the forms they allow: namespaced fields, sections of the owner's own kinds, and markers;
- follows the editors' rules in `envelope.md`, which cover writing a file from scratch as well as editing one;
- writes the lowest format version the file needs.

A file is valid when a conforming reader can read it without refusing it or reporting anything malformed.

## The pages only grow

A world file outlives any release of the code that wrote it, and BVW reads every form it ever wrote. So these pages are append-only:

- A kind's meaning never changes, and neither does an encoding's byte layout. A page only gains optional fields, which an older reader can safely ignore.
- A new kind, encoding, compression, key type or part index layout gets a page or an entry of its own, beside the old ones. The current pages always cover every older form, so there are no copies of the pages per format version.
- A page's file name is the form's name with `:` replaced by `-`, since `:` isn't allowed in Windows file names: `bvw:paletted` is `encodings/bvw-paletted.md`.

## Every form

Each form below is readable by every release of `bvw_world_file`, the format's one implementation, from the one that introduced it onwards, and so by every BVW release built on those. Each has a fixture: the smallest valid world file showing that form, committed under `crates/bvw_world_file/fixtures/<fixture>/` and shipped in `bvw_world_file`'s package. Fixtures are never deleted or rewritten. A new form adds its row, its page and its fixture together.

| Form | What it is | Page | Introduced in `bvw_world_file` | Fixture |
|---|---|---|---|---|
| Format version 1 | The manifest skeleton and the `blake3` hash algorithm | [`envelope.md`](envelope.md) | 0.1.0 | `format-1` |
| `flat` | Part index layout: one JSON array of entries | [`envelope.md`](envelope.md#layout-flat) | 0.1.0 | `paletted-none` |
| `region` | Key type: a part per region | [`envelope.md`](envelope.md) | 0.1.0 | `paletted-none` |
| `name` | Key type: a part per name | [`envelope.md`](envelope.md) | 0.1.0 | `name-keyed` |
| `columns` | Key type: a part per region of columns | [`envelope.md`](envelope.md) | 0.1.0 | `columns-keyed`, `terrain-columns` |
| `bvw:materials` | Kind: the material table | [`kinds/bvw-materials.md`](kinds/bvw-materials.md) | 0.1.0 | `materials`, `material-looks`, `materials-retired` |
| `bvw:voxels` | Kind: authored voxels | [`kinds/bvw-voxels.md`](kinds/bvw-voxels.md) | 0.1.0 | `paletted-none` |
| `bvw:coarse-voxels` | Kind: coarse copies of the voxels | [`kinds/bvw-coarse-voxels.md`](kinds/bvw-coarse-voxels.md) | 0.1.0 | `coarse-voxels` |
| `bvw:fill-hints` | Kind: each level-0 chunk's fill hint | [`kinds/bvw-fill-hints.md`](kinds/bvw-fill-hints.md) | 0.1.0 | `fill-hints` |
| `bvw:markers`, unkeyed | Kind: markers, in one part | [`kinds/bvw-markers.md`](kinds/bvw-markers.md) | 0.1.0 | `markers-unkeyed` |
| `bvw:markers`, region-keyed | Kind: markers, in a part per region | [`kinds/bvw-markers.md`](kinds/bvw-markers.md) | 0.1.0 | `markers-streamed` |
| `bvw:images` | Kind: images that sections name, such as a material's texture | [`kinds/bvw-images.md`](kinds/bvw-images.md) | 0.1.0 | `images` |
| `bvw:terrain` | Kind: a terrain's settings | [`kinds/bvw-terrain.md`](kinds/bvw-terrain.md) | 0.1.0 | `terrain` |
| `bvw:terrain-cue-map` | Kind: a cue map's cells | [`kinds/bvw-terrain-cue-map.md`](kinds/bvw-terrain-cue-map.md) | 0.1.0 | `terrain-cue-map` |
| `bvw:terrain-value-map` | Kind: a value map's cells | [`kinds/bvw-terrain-value-map.md`](kinds/bvw-terrain-value-map.md) | 0.1.0 | `terrain-value-map` |
| `bvw:terrain-columns` | Kind: a terrain's precomputed columns, at each LOD level | [`kinds/bvw-terrain-columns.md`](kinds/bvw-terrain-columns.md) | 0.1.0 | `terrain-columns` |
| `bvw:terrain-hint-bounds` | Kind: the hint bounds of every chunk column of a terrain's rectangle | [`kinds/bvw-terrain-hint-bounds.md`](kinds/bvw-terrain-hint-bounds.md) | 0.1.0 | `terrain-hint-bounds` |
| `application/json` | Encoding: UTF-8 JSON, laid out as the kind's page says | The pages of `bvw:materials`, `bvw:markers` and [`bvw:terrain`](kinds/bvw-terrain.md) | 0.1.0 | `materials` |
| `image/png` | Encoding: a PNG image | The page of [`bvw:images`](kinds/bvw-images.md#imagepng) | 0.1.0 | `images` |
| `bvw:paletted` | Encoding: a region of voxels, chunk by chunk, with a palette per chunk | [`encodings/bvw-paletted.md`](encodings/bvw-paletted.md) | 0.1.0 | `paletted-none` |
| `bvw:hint-table` | Encoding: level-0 fill hints, region by region | [`encodings/bvw-hint-table.md`](encodings/bvw-hint-table.md) | 0.1.0 | `fill-hints` |
| `bvw:cue-cells` | Encoding: a cue map's cells in a region of columns, a slot and a level a cell | [`encodings/bvw-cue-cells.md`](encodings/bvw-cue-cells.md) | 0.1.0 | `terrain-cue-map` |
| `bvw:value-cells` | Encoding: a value map's cells in a region of columns, 16 bits a cell | [`encodings/bvw-value-cells.md`](encodings/bvw-value-cells.md) | 0.1.0 | `terrain-value-map` |
| `bvw:column-planes` | Encoding: a region of columns' precomputed columns, as named planes of varint differences | [`encodings/bvw-column-planes.md`](encodings/bvw-column-planes.md) | 0.1.0 | `terrain-columns` |
| `bvw:hint-bounds` | Encoding: chunk columns' hint bounds, level by level, as named planes of varint differences | [`encodings/bvw-hint-bounds.md`](encodings/bvw-hint-bounds.md) | 0.1.0 | `terrain-hint-bounds` |
| `none` | Compression: the part's bytes as they are | [`envelope.md`](envelope.md#compression) | 0.1.0 | `paletted-none` |
| `deflate` | Compression: raw DEFLATE, RFC 1951 | [`envelope.md`](envelope.md#compression) | 0.1.0 | `paletted-deflate` |
