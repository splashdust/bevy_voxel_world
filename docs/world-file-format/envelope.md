# The envelope

The envelope is everything a world file holds apart from its sections' content: the container, the manifest, the part indexes, and the rules for reading and writing them. Every reader and writer needs all of this page. What each section's content means is on its kind's page, and how it's laid out as bytes is on its encoding's page.

## Conventions

- **JSON** is UTF-8, with no byte order mark. Every JSON document these pages define is an object at its top level.
- **Integers** in JSON are written without a fraction or exponent. Sizes and IDs are below 2^53.
- **Hashes** are written as lowercase hex. Format version 1 defines one hash algorithm, `blake3`: BLAKE3 with its default 32-byte digest, so 64 hex digits.
- **Field names.** A key with no `:` is *un-prefixed* and belongs to BVW. A key of the form `namespace:name` is *namespaced* and belongs to whoever owns that namespace. The namespace is everything before the first `:`. The `bvw` namespace is reserved. There's no registry of namespaces.
- **Coordinates** are level-0 voxel positions on a grid, as integers `[x, y, z]`, with y up as in Bevy. A position names a voxel only on the grid it's on.
- **Regions.** The manifest's `region_edge` sets the width of a level-0 region in voxels, and every section in the file shares it. A region key is a position on the region grid, in level-0 region units, and an LOD level `L`. The position is a multiple of `2^L` on each axis. A level-`L` region at position `[rx, ry, rz]` covers the voxels from `[rx, ry, rz] · region_edge` up to, but not including, `([rx, ry, rz] + 2^L) · region_edge`, so it spans `region_edge · 2^L` voxels on each axis.
- **Regions of columns.** A *column* is the voxels at one `[x, z]`, at every height. A region of columns is a square of the region grid seen from above. Its key is a position `[x, z]` on the region grid, in level-0 region units, and an LOD level `L`. The position is a multiple of `2^L` on each axis. A level-`L` region of columns at position `[x, z]` covers the columns from `[x, z] · region_edge` up to, but not including, `([x, z] + 2^L) · region_edge`, at every height, so it spans `region_edge · 2^L` columns on each axis.
- **Chunks.** In these pages a level-`L` chunk is always 32 samples on each axis, one sample every `2^L` voxels, so it spans `32 · 2^L` voxels. A level-`L` region holds `n³` level-`L` chunks, where `n = region_edge / 32`. A reader that shows chunks of another size reads the same positions from the stored samples.

## The container

A world file is a directory. Format version 1 defines no other container.

```text
<world file>/
├── manifest.json
└── objects/
    ├── 2ed962a5….json
    ├── dcb241cc….bin
    └── …
```

- `manifest.json` is at the root. It is the only file that ever changes.
- Every other file is an *object* in `objects/`, or a temporary. `objects/` is flat: it has no subdirectories. A part is stored as `objects/<hex>.bin` and a part index as `objects/<hex>.json`, where `<hex>` is the lowercase hex of the object's hash, computed under the manifest's hash algorithm over the object's bytes as stored, so after compression. The extension isn't part of the object's identity. A part is a `.bin` even when its encoding is JSON.
- An object whose bytes don't match the hash and size that name it is corrupt, and a reader treats it as failed.
- Two objects with the same hash are the same bytes. A file stores such an object once, however many sections or parts name it.
- The format prescribes no name or suffix for the directory. The game names it.
- `objects/` may hold objects that no manifest names, such as those of an earlier revision. A reader ignores them.
- A *temporary* is a file a writer is still writing, before it renames it into place under the [editors' rules](#writing-a-world-file-the-editors-rules). Its name ends in `.tmp` and holds a part unique to its writer, such as a random number, so two writers never write one temporary. An object's temporary sits in `objects/`, and a manifest's beside `manifest.json`. A temporary isn't an object, and a reader ignores it. One that a crash leaves behind stays until it's collected.

### Identity

A world file's identity is the hash of `manifest.json`'s bytes as stored, under the manifest's own hash algorithm. There's no canonical form: re-serialising an unchanged manifest gives a new identity, which is harmless. Since the manifest names every object by hash, the identity covers every byte of the file. The same bytes give the same identity in any container, so a later packed container can hold the same manifest and objects under the same identity.

## The manifest

`manifest.json` is a JSON object. A reader reads it before anything else, to decide what to read, skip or refuse.

```json
{
  "format_version": 1,
  "writer": "bvw x.y.z",
  "hash_algorithm": "blake3",
  "region_edge": 128,
  "mygame:title": "The Keep",
  "sections": [
    { "id": 1, "kind": "bvw:materials", "encoding": "application/json", "compression": "none",
      "required": true, "part": { "hash": "…", "size": 412 } },
    { "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted", "compression": "deflate",
      "required": true, "keys": "region", "index": { "layout": "flat", "hash": "…", "size": 9120 } },
    { "id": 3, "kind": "bvw:coarse-voxels", "encoding": "bvw:paletted", "compression": "deflate",
      "required": false, "attributes": { "levels": [2, 4] },
      "sources": [{ "section": 2, "hash": "…" }],
      "keys": "region", "index": { "layout": "flat", "hash": "…", "size": 2210 } },
    { "id": 4, "kind": "bvw:fill-hints", "encoding": "bvw:hint-table", "compression": "deflate",
      "required": false, "sources": [{ "section": 2, "hash": "…" }],
      "part": { "hash": "…", "size": 870 } },
    { "id": 5, "kind": "bvw:markers", "encoding": "application/json", "compression": "none",
      "required": false, "part": { "hash": "…", "size": 233 } }
  ]
}
```

### The skeleton

Format version 1's skeleton is the fields a reader must find before it can read anything else:

| Field | Value |
|---|---|
| `format_version` | The integer `1`. The lowest format version the file needs. A JSON document without it isn't a world file's manifest. |
| `hash_algorithm` | `"blake3"`. Names the algorithm for the identity, every object name, every `hash` field and the section hash. |
| `region_edge` | The width of a level-0 region in level-0 voxels: a power of two, at least 32. BVW's writer writes 128. |
| `sections` | An array of section entries, described below. Its order means nothing. |

Each section entry's skeleton is `id`, `kind`, `encoding`, `compression`, `required`, and either `part` or both `keys` and `index`. `attributes` and `sources` are optional. A manifest that isn't valid JSON, or that lacks a skeleton field, is refused. So is a torn manifest, which is how a reader meets a write that was interrupted without the rename the editors' rules require.

### The manifest's fields

The manifest's top level is the world file's own record, flat. Its un-prefixed fields are BVW's, and format version 1 defines only these:

- the skeleton fields above;
- `writer`, an optional string naming what wrote the file, such as `"bvw x.y.z"` or `"SomeEditor 2.3"`. It is for diagnostics only, and no reader may check it or act on it.

A reader ignores any other un-prefixed field. Namespaced fields, such as `"mygame:title"`, are user data: a reader keeps them and hands them back to their owner, and never interprets them. They're for small values.

Format version 1 defines no descriptive field, such as a title, an author or a licence, and the manifest carries no setting of the world that reads it, such as where its sky is. A game that wants one keeps it in a namespaced field.

These pages call these "the manifest's fields".

## Sections

A section is one unit of a world file's content, with one kind and one encoding. Each entry in `sections` describes one:

| Field | Value |
|---|---|
| `id` | An integer, unique within the file, that names the section. Kinds may repeat, and IDs tell their sections apart. |
| `kind` | What the section means, as `namespace:name`. The kinds BVW defines are under [`kinds/`](kinds/). |
| `encoding` | How the section's content is laid out as bytes: a namespaced name, such as `bvw:paletted`, or a media type, such as `application/json`. |
| `compression` | How each part's bytes are compressed. See [Compression](#compression). |
| `required` | `true` or `false`, chosen by the writer. See [Required, optional and derived sections](#required-optional-and-derived-sections). |
| `attributes` | Optional. An object of small values the kind defines, which are part of the section's meaning. |
| `sources` | Present only on a derived section: the sections it was built from. |
| `part` | For an unkeyed section: its one part, as `{ "hash", "size" }`. |
| `keys` | For a keyed section: its key type, `"region"`, `"columns"` or `"name"`. |
| `index` | For a keyed section: its part index, as `{ "layout", "hash", "size" }`. Format version 1 defines one layout, `"flat"`. |

`size` is the object's byte count as stored. A section has either `part`, or both `keys` and `index`, never both.

A reader ignores unknown un-prefixed fields on an entry. Namespaced fields on an entry are user data: a reader keeps them and never reads them, and they don't count towards the section hash.

### Parts

A part is a piece of a section stored and read on its own. All of a section's parts share its kind, encoding and compression.

- An **unkeyed** section has exactly one part, named by `part`, and no part index.
- A **keyed** section has a part index, named by `index`, which lists each part's key and hash. Key type `region` keys each part by a region key, so a section can keep a region's content as one part and a reader can read only the regions it needs. Key type `columns` keys each part by the key of a region of columns, so a section whose content is one value per column, such as a map painted over the ground, keeps a region of columns' content as one part. Key type `name` keys each part by a name, as an owner's kind might key its textures.

### Attributes

`attributes` holds values a reader needs to read the section's content correctly. Un-prefixed attribute keys are BVW's on every section, including sections of owners' kinds, and an owner's kind names its own attributes under its namespace. A reader ignores unknown un-prefixed attributes.

Format version 1 defines these:

- **`grid`**, on any section: the grid the section's content is on, as a hyphenated lowercase UUID. Absent means the world's own grid. A derived `bvw:` section takes its grid from its one source, or from its `bvw:terrain` source in the precomputed terrain's role, and ignores its own `grid`.
- **`levels`**, on `bvw:coarse-voxels` only: the array of LOD levels the section stores, each an integer at least 1. See [`kinds/bvw-coarse-voxels.md`](kinds/bvw-coarse-voxels.md).
- **`algorithm_version`**, on `bvw:terrain` only: the version of the algorithm that makes the terrain's voxels, an integer. See [`kinds/bvw-terrain.md`](kinds/bvw-terrain.md#the-algorithm-version).
- **`painted_map`**, on `bvw:terrain-cue-map` and `bvw:terrain-value-map`: the key of the painted map whose cells the section holds. See [`kinds/bvw-terrain-cue-map.md`](kinds/bvw-terrain-cue-map.md#attributes) and [`kinds/bvw-terrain-value-map.md`](kinds/bvw-terrain-value-map.md#attributes).
- **`planes`**, on `bvw:terrain-columns` and `bvw:terrain-hint-bounds`: the names of the built-in planes each part holds, in their order. See [`kinds/bvw-terrain-columns.md`](kinds/bvw-terrain-columns.md#attributes) and [`kinds/bvw-terrain-hint-bounds.md`](kinds/bvw-terrain-hint-bounds.md#attributes).
- **`fields`**, **`cue_readings`** and **`value_maps`**, on `bvw:terrain-columns` only: the noise fields, cue readings and value maps whose planes each part holds after the built-in ones. See [`kinds/bvw-terrain-columns.md`](kinds/bvw-terrain-columns.md#attributes).
- **`top_level`**, on `bvw:terrain-columns` only: the highest LOD level the section keeps. See [`kinds/bvw-terrain-columns.md`](kinds/bvw-terrain-columns.md#attributes).
- **`made_by`**, on `bvw:terrain-columns` and `bvw:terrain-hint-bounds`: the version of `bvw_terrain` that made the section. See [`kinds/bvw-terrain-columns.md`](kinds/bvw-terrain-columns.md#attributes) and [`kinds/bvw-terrain-hint-bounds.md`](kinds/bvw-terrain-hint-bounds.md#attributes).

### Sources

A section with `sources` is a derived section. `sources` is an array of `{ "section", "hash" }`, one per section it was built from, giving that section's `id` and its section hash at the time it was built.

### The section hash

A section's hash is the hash, under the manifest's hash algorithm, of the RFC 8785 (JSON Canonicalization Scheme) form of the section's entry with these keys removed from its top level:

- `id`;
- every namespaced key.

Everything else is kept as it is, including any namespaced keys inside `attributes`, which are part of the section's meaning.

Since the entry names its part or its part index by hash, and the part index names every part's key and hash, the section hash covers every byte of the section's content as stored. Recompressing a section, or storing it with another encoding, changes its hash. Its ID, its place in the array and its namespaced fields don't. RFC 8785 defines the canonical form independently of any JSON library: keys sorted by their UTF-16 code units, no whitespace, and numbers and strings in one fixed form. See the [worked example](#worked-example).

## Compression

`compression` applies to each part on its own. A part index is never compressed. A part's hash and size are of its bytes as stored, after compression. Format version 1's compressions are:

| Name | Meaning |
|---|---|
| `none` | The part's bytes are stored as they are. |
| `deflate` | The part's bytes are compressed with raw DEFLATE, as RFC 1951 defines it. There's no zlib (RFC 1950) or gzip (RFC 1952) header or trailer. |

The writer picks the DEFLATE level, and the file doesn't record it. This list can grow and never shrinks: a new compression gets a new name, and every reader keeps reading every name on it.

## Part indexes

A part index lists a keyed section's parts. A reader reads it whole before reading any of the section's parts. Format version 1 defines one layout.

### Layout `flat`

A JSON object with one field, `parts`, an array with one entry per part:

```json
{ "parts": [
  { "region": [0, 0, 0], "level": 0, "hash": "…", "size": 18342 },
  { "region": [-2, 0, 4], "level": 1, "hash": "…", "size": 9120 }
] }
```

```json
{ "parts": [
  { "columns": [0, 0], "level": 0, "hash": "…", "size": 2048 },
  { "columns": [-8, 0], "level": 3, "hash": "…", "size": 512 }
] }
```

```json
{ "parts": [
  { "name": "textures/stone.png", "hash": "…", "size": 5120 }
] }
```

- In a region-keyed index (`"keys": "region"`), each entry gives the part's region key as `region`, its position `[x, y, z]` in level-0 region units, and `level`, its LOD level. `region` is a multiple of `2^level` on each axis.
- In a `columns`-keyed index (`"keys": "columns"`), each entry gives the key of the part's region of columns as `columns`, its position `[x, z]` in level-0 region units, and `level`, its LOD level. `columns` is a multiple of `2^level` on each axis.
- In a name-keyed index (`"keys": "name"`), each entry gives the part's `name`.
- Each entry gives the part's `hash` and `size`. The part is stored as `objects/<hash>.bin`.
- The array's order means nothing. Two keys may name the same object.
- A reader ignores unknown un-prefixed fields on the index and on its entries.

**A name** is relative and `/`-separated. It keeps its file extension and is case-sensitive. It has no empty, `.` or `..` segments, so it neither starts nor ends with `/`, and it contains no `#`, no `\` and no `://`.

**A malformed index** is one that lists a key twice, gives a `region` or `columns` position that isn't a multiple of `2^level`, holds an entry with no key or with the key of another key type, or names an invalid name. An entry with the key of another key type is one that gives a `name` in a region-keyed index, a `region` in a name-keyed index, or a `region` or a `name` in a `columns`-keyed index. A malformed index of a required section fails the file. One of an optional section is reported, and the section is skipped.

## Required, optional and derived sections

- A **required section** is one a reader must be able to use to read the world file at all. A reader that can't use a required section refuses the file.
- An **optional section** is one a reader skips when it can't use it. It reads the rest of the file without it.
- A **derived section** is an optional section holding nothing that a reader understanding its kind couldn't rebuild from the file's other sections, such as coarse copies of the voxels. It names those sections in `sources`.

A reader *can't use* a section when it doesn't know its kind, encoding, compression, key type or index layout, or an attribute its kind's page says a reader judges, such as `algorithm_version`, or when it knows the kind but can't hold it where the section puts it. A format version 1 reader holds `bvw:` sections only on the world's own grid, so it can't use a `bvw:` section whose `grid` names another one. Nor can it use a required section whose derived sections it needs, can't rebuild, and finds stale or missing, as a game without the terrain precompute finds a `bvw:terrain` section whose [precomputed terrain](kinds/bvw-terrain-columns.md#a-game-and-the-precomputed-terrain) isn't fresh.

**Only `bvw:` kinds can be required**, and a derived section is always optional. A reader treats `required: true` on a section of any other kind, or on a derived section, as `false`, and may warn once. A game that can't run without a section of its own kind checks for it itself.

**Freshness.** A derived section is fresh while every source's current section hash equals the hash it recorded, and stale once any differs or a source is no longer in the manifest. Freshness is known from the manifest alone, before reading any part.

**Derived roles.** A format version 1 reader uses a derived section only in a role it defines, judged by its kind and its sources' kinds:

| Role | The derived section | Its sources |
|---|---|---|
| An alternative encoding | Any kind | One section of the same kind. A format version 1 reader always reads the source, since format version 1 has one encoding per kind. |
| Coarse copies | `bvw:coarse-voxels` | One level-0 `bvw:voxels` section. |
| Fill hints | `bvw:fill-hints` | One level-0 `bvw:voxels` section. |
| The precomputed terrain | `bvw:terrain-columns` or `bvw:terrain-hint-bounds` | The file's one `bvw:terrain` section and every `bvw:terrain-cue-map` and `bvw:terrain-value-map` section in it, each once, and no other. Each is a source section, without `sources` of its own. |

A reader skips any other derived section, fresh or not, and uses a stale one in no role.

**At most one source `bvw:voxels` per grid.** Two `bvw:voxels` sections without `sources` on one grid refuse the file, naming the grid, whether they're required or optional.

## Refusal

A reader refuses a world file only for the reasons below.

**A newer format version** is refused on the version alone, naming both numbers, such as "needs format 2, this reader reads up to 1". The reader doesn't look further, since it can't know what a newer manifest's fields mean.

**Every other reason** goes into one refusal that lists them all:

- an unknown hash algorithm;
- each required section the reader can't use, with the kind, encoding, compression, key type, index layout, attribute or grid that blocks it, or the derived sections it needs, can't rebuild, and finds stale or missing;
- two source `bvw:voxels` sections on one grid;
- two `bvw:terrain` sections;
- two source `bvw:materials` sections, even if one is optional;
- a `bvw:voxels` section with no `bvw:materials` section;
- a `bvw:terrain` section with no `bvw:materials` section;
- a malformed material table, such as one with a duplicate material ID or name;
- malformed `bvw:terrain` settings, for the reasons its page lists;
- each material the reader can't bind to one of its own, by name and material ID;
- a manifest that isn't valid JSON, or that lacks a skeleton field.

A malformed part index of a required section fails the file in the same way when the reader reads it. Malformed content of an optional section never refuses the file.

## Versioning and migration

- **One integer**, `format_version`, the lowest version the file needs. It covers only how the manifest and part indexes themselves are read: how sections are listed, how the identity and the section hash are worked out, and what an entry's fields mean. Each part index layout is named per section, by `index.layout`. It rises only for a change an older reader would misread. A reader reads every version up to its own. There's no separate write level.
- **Everything an entry names fails per section, by name, never by version**: kind, encoding, compression, key type, index layout and grid. A new kind, encoding, compression, key type or layout never raises the format version. A reader that doesn't know one refuses the file if the section is required and skips the section if it's optional.
- **Unknown fields.** Readers ignore unknown un-prefixed fields and attributes on every record these pages define. Editors that understand a record keep them. A field that would be unsafe to ignore raises the format version, or, in a section's content, makes a new kind.
- **No content-dependent fields.** A value an edit could make stale, such as the authored bounds, is never a field of a BVW record. If it is stored at all, it is a derived section, which editors already drop or rebuild when it goes stale.
- **Binary encodings have no fields**, so any change to `bvw:paletted` or `bvw:hint-table` makes a new encoding.
- **Kinds are never redefined.** A kind's meaning never changes. Content an older reader can ignore goes in new optional fields, or in a companion section keyed by IDs and positions that never change meaning. Content it would misread makes a new kind, such as `bvw:materials2`. Owners' kinds follow the same rule.
- **An encoding gets a transition.** While it lasts, the section in the old encoding stays the source, and the new encoding ships as a fresh derived section of the same kind beside it. Newer readers read the new one and older readers the old. It ends when a writer makes the new encoding the source and drops the old one, and from then on older readers refuse the file.
- **A replacement kind has no transition.** A file holds one kind or the other, since a kind that holds more can't be derived from the one it replaces.
- **Reading old forms.** A reader reads an older format version by transforming its manifest, and its part indexes where needed, one version at a time into the current form. Older kinds and encodings each decode straight into what the current ones mean.
- **A reader never writes.** A world file may be read-only, and writing would change its identity.
- **BVW reads every form it ever wrote, forever**: every format version, `bvw:` kind, encoding and compression. The fixtures listed in [`README.md`](README.md) enforce it.
- **Rewriting** a file in current forms follows the editors' rules below. It never narrows who can read the file unless the writer asks it to: old sources stay, new encodings arrive only as derived sections, and the format version stays the lowest the file needs.

## User data

A world file carries user data in three forms. A reader keeps all three and hands them back, but never interprets them.

- **Namespaced fields** on every JSON record these pages define: the manifest, section entries, the material table, its entries and its retired material IDs, and markers. They're for small values.
- **Sections of an owner's own kinds**, for anything else. A dense per-voxel layer is one of these. They're always optional.
- **Markers**, in `bvw:markers` sections. See [`kinds/bvw-markers.md`](kinds/bvw-markers.md).

BVW reserves no version slot for owners. An owner that wants a version of its own keeps it in a namespaced manifest field or inside its section's content.

## Writing a world file: the editors' rules

These rules hold for any program that writes a world file, whether from scratch or by editing one.

1. **Write objects first.** Write every object the new manifest names that isn't in `objects/` yet. An object whose name is already there is the same bytes, and is skipped.
   - Write each object under a temporary name, sync it, and rename it into place, so a name in `objects/` always holds the whole object. An object written under its own name and cut short by a crash would be skipped by every later write, and its part would fail for good. Checking its size isn't enough, since a power cut can leave a file at its full size, filled with zeros.
   - Refresh the modification time of each object you skip that the manifest you're replacing doesn't name. Such an object is left from another revision, and refreshing it stops a collector from deleting it while your new manifest is about to name it.
   - Sync `objects/` before rule 2's rename. A rename is recorded in its directory, and a power cut may otherwise keep the manifest's rename and lose an object's, leaving a manifest that names a missing object.
2. **Then replace the manifest by a rename.** Write the new manifest under a temporary name beside `manifest.json`, sync it, then rename it over `manifest.json`. A crash leaves the old revision or the new one, never a mix. You should sync the world file's directory after the rename, so the new revision survives a power cut.
3. **Collecting** is a separate, explicit step, never part of a write. It deletes the objects that no manifest names, and the temporaries in `objects/` and beside `manifest.json`. It keeps any of them that the file system says was modified within the last hour at least, by the file's modification time. Another writer may be between its rules 1 and 2, and deleting an object it has just put in place or refreshed would leave its next manifest naming a missing object. A longer period also absorbs a clock that differs between machines, as on a network drive.
4. **An editor that can't use a required section can't open the file.**
5. **Keep every optional section you don't understand**, byte for byte and with its ID, except a derived section whose sources changed, which you drop or rebuild.
6. **Keep unknown fields** on every record you understand, un-prefixed and namespaced alike.
7. **New sections take unused IDs.** Sections may be reordered.
8. **Keep every material ID, marker ID and section ID.** A moved or edited marker keeps its ID, and a copied one gets a new one. A removed material's ID is never given to another material, and the material table lists it in `retired` (see [`bvw:materials`](kinds/bvw-materials.md#retired-material-ids)).
9. **Write the lowest `format_version` the file needs.**
10. **Ship coarse copies, fill hints and a terrain's precomputed terrain.** Without a fresh `bvw:coarse-voxels`, a reader reads far chunks from level 0. Without a fresh `bvw:fill-hints`, it must read every region before it knows which chunks are uniform. Without a fresh `bvw:terrain-columns` and `bvw:terrain-hint-bounds` built from the file's `bvw:terrain` section, a game that can't run the terrain precompute refuses the file.

## Worked example

A world file holding a material table, one region of voxels and its fill hints, with `region_edge` 64 and no compression. The objects are the material table, the region part from the [`bvw:paletted` example](encodings/bvw-paletted.md#worked-example), its part index, and the first region of the [`bvw:hint-table` example](encodings/bvw-hint-table.md#worked-example) on its own.

The material table, 65 bytes with no trailing newline, stored as `objects/595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0.bin`:

```json
{"materials":[{"id":0,"name":"stone"},{"id":300,"name":"brass"}]}
```

The region part, 4138 bytes, stored as `objects/dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7.bin`.

Its part index, 126 bytes with no trailing newline, stored as `objects/2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460.json`:

```json
{"parts":[{"region":[0,0,0],"level":0,"hash":"dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7","size":4138}]}
```

The hint table, the 13 bytes `01 00 00 00 00 af 02 02 02 02 02 02 01`, stored as `objects/c33b2aa57688f4df46bcb9b49da27866d0ae19e076056387ba12fede67b64223.bin`.

The voxels section's entry carries a namespaced field:

```json
{ "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted", "compression": "none",
  "required": true, "keys": "region",
  "index": { "layout": "flat", "hash": "2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460", "size": 126 },
  "mygame:note": "hand-built" }
```

Removing `id` and `mygame:note` and canonicalising gives these bytes:

```json
{"compression":"none","encoding":"bvw:paletted","index":{"hash":"2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460","layout":"flat","size":126},"keys":"region","kind":"bvw:voxels","required":true}
```

Their BLAKE3 hash, `e80c31d2680d9892c25cf1dda839c1fdd271bb92199b07674ac2565adf1d40ed`, is the section's hash. The fill hints section records it as its source's hash, so the whole manifest reads:

```json
{
  "format_version": 1,
  "hash_algorithm": "blake3",
  "region_edge": 64,
  "sections": [
    { "id": 1, "kind": "bvw:materials", "encoding": "application/json", "compression": "none",
      "required": true,
      "part": { "hash": "595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0", "size": 65 } },
    { "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted", "compression": "none",
      "required": true, "keys": "region",
      "index": { "layout": "flat", "hash": "2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460", "size": 126 },
      "mygame:note": "hand-built" },
    { "id": 3, "kind": "bvw:fill-hints", "encoding": "bvw:hint-table", "compression": "none",
      "required": false,
      "sources": [{ "section": 2, "hash": "e80c31d2680d9892c25cf1dda839c1fdd271bb92199b07674ac2565adf1d40ed" }],
      "part": { "hash": "c33b2aa57688f4df46bcb9b49da27866d0ae19e076056387ba12fede67b64223", "size": 13 } }
  ]
}
```

The material table's section hash is `fe3a6f2cc3419df6c328fc9df27817bd95607d4b11db3354bedc9034601f65e4`, and the fill hints section's is `8e29f8b6d6e6b632d866890676720986595fb45e44a4e0ea142d1fb1605f51c9`. The identity is the BLAKE3 hash of `manifest.json`'s exact bytes, whitespace included.
