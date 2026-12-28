# bevy_voxel_world

A Bevy plugin that streams a chunked voxel world around one or more cameras, generating, meshing and despawning chunks as they come into and out of range.

## Language

### Chunks

**Chunk**:
A cubic region of the voxel world, addressed by its chunk key, that is generated, meshed and despawned as a unit. A chunk above LOD level 0 spans twice the width of a chunk one level below it and contains eight of them.

**Chunk key**:
The address of a chunk: its position and its LOD level. Two chunks at different LOD levels can share a position.
_Avoid_: chunk position (only half of the address), chunk id

**LOD level**:
How coarsely a chunk samples the voxel world. Level 0 samples every voxel; each level above it samples half as often along each axis and spans twice the width.
_Avoid_: stride, resolution, detail level

**Coarse chunk**:
A chunk above LOD level 0. Its light is plausible rather than exact. It changes only when its chunk task reruns, when the world's light precision changes, when a material it holds changes the light it gives off, or once the generator has the voxels above it that its sky light waited for. A level-0 chunk with a non-default `chunk_data_shape` takes the same light path.

**Chunk lifecycle**:
The sequence of states a chunk moves through from being requested to being despawned, and the rules for moving between them.
_Avoid_: chunk pipeline, remesh flow

**Chunk state**:
Where a single chunk currently is in the chunk lifecycle; a chunk is in exactly one chunk state at a time.
_Avoid_: chunk flags, chunk markers

**Pending**:
The chunk state of a chunk that exists in the world but is waiting for a chunk task to start.

**Waiting for data**:
A Pending chunk whose generator doesn't have its voxels yet. It starts no chunk task until the generator has them, and keeps no other chunk from starting. Only a chunk with no voxels of its own waits for data, and a chunk that regenerates is one. A chunk that has voxels of its own, such as one that updates after a voxel edit or one that remeshes, starts on them instead.
_Avoid_: stalled, blocked, loading

**Generating**:
The chunk state of a chunk whose chunk task is running.

**Ready**:
The chunk state of a chunk whose latest chunk task has been published; a Ready chunk may have no mesh (empty, opaque throughout, or nothing visible).

**Retiring**:
The chunk state of a chunk that has been chosen for despawning and will be removed on the next frame.
_Avoid_: despawning, dead

**Chunk task**:
The off-main-thread work that generates the voxel data of a chunk, or takes the voxels it has for a remesh, and builds its meshes.
_Avoid_: chunk thread

**Superseded task**:
A chunk task whose inputs went stale while it ran, because of a voxel edit, a clear or an invalidation; it still finishes and is published, and a fresh chunk task follows it.
_Avoid_: cancelled task

**Regenerate**:
To run the task of a chunk again from the generator alone, keeping none of its previous voxel data. A chunk regenerates when its voxel edits are cleared or forgotten, when its generator invalidates a voxel range that reaches it, when the world gets a new generator, or when a change to the translucent materials of its world changes which voxels are opaque.
_Avoid_: invalidate (what the generator does), refresh, remesh (meshing a chunk again from the voxels it has)

**Remesh**:
To mesh a chunk again from the voxels and light it has, without generating its voxels or solving its light. A chunk remeshes when a change to the translucent materials of its world changes how faces are drawn, but not which voxels are opaque, and when a change to its world's material set changes the texture layers of a material.
_Avoid_: rebuild, regenerate (which generates the voxels again)

**Publish**:
To make a finished chunk task's voxel data readable through the voxel world, independent of whether a mesh is ever shown.

**Face group**:
The faces of a chunk that are drawn together, in one way: opaque, cutout, blended or multiplied. A world names the face group of each material, so a mesher only sorts faces into the groups it's told.
_Avoid_: layer, pass, mesh kind

**Voxel material**:
The texture, colour, translucency and emission of one material index. A game can define these in code or adopt them from a world file.
_Avoid_: material alone (also Bevy's `Material`), appearance, style

**Material set**:
The voxel materials a world uses, indexed by the game's material indices, together with their images and a fallback material.
_Avoid_: material table (the table in a world file)

**Fallback material**:
The texture and colour for any material index missing from a material set. It is always opaque and emits no light.
_Avoid_: fallback generator, stand-in

**Material render settings**:
How a world draws textures, cutout faces and blended faces. The world keeps these settings when it changes materials.

**Material slot**:
The number a chunk's mesh carries for the material of each face, by which the default material finds that material's colour, so a change of colour shows with no remesh. A world hands slots out in order and keeps them for its life, so giving a material a slot changes no mesh. Slot 0 is kept for a material with none.
_Avoid_: slot (a chunk's room in the light texture), colour slot (a chunk's light colours)

### Voxels

**Generator**:
What makes a world's generated layer: the voxel at every position of a chunk, and, when it knows, that a chunk is uniformly one voxel. A generator that loads its data, as from a world file, can say it doesn't have a chunk's voxels yet. A world has one generator at a time, and giving it a new one regenerates every chunk that reads it.
_Avoid_: voxel source, lookup delegate, base

**Fallback**:
The generator another generator hands a position to when it has nothing there, such as a game's own terrain around an authored world.
_Avoid_: base generator, lower layer

**Invalidation**:
A generator's declaration that what it gives in a voxel range, voxels and fill hints alike, may have changed since it last gave it. The world regenerates the chunks the range reaches, and voxel edits stay.
_Avoid_: regenerate (what the world does in response), refresh, dirty

**Voxel range**:
A block of level-0 voxel positions that includes its minimum corner and stops short of its maximum one, as a Rust `Range` does. An invalidation names the voxels it covers with one.
_Avoid_: box (reads as Rust's heap `Box`), region (a world file's storage unit), area

**Not loaded**:
A voxel that the world's generator has no data for yet, at a position where no level-0 chunk is published. Lift and stamp refuse to read one, so they never build on voxels that aren't there. The fragment check counts one as carrying, so a piece never falls for want of data.
_Avoid_: missing, unknown (what a fill hint says), unset (a voxel no chunk has set)

**Material**:
What a solid voxel is made of, which a world names with the game's material index. Air and unset voxels have none. Not Bevy's `Material`, which shades a world's meshes.
_Avoid_: block type, block, texture

**Solid voxel**:
A voxel that holds a material, whether opaque or translucent. Air and unset voxels aren't solid.
_Avoid_: filled voxel, block

**Opaque voxel**:
A solid voxel that isn't translucent. It blocks light and sight, and hides the faces of the voxels beside it.
_Avoid_: solid (which a translucent voxel is too), occluder

**Translucent voxel**:
A solid voxel whose material a world declares translucent: it lets light and sight through it, so the faces of the voxels beside it show. It is either cutout or blended. In a lit world, its light filter may dim and colour the light passing through it.
_Avoid_: transparent voxel, see-through voxel, non-opaque voxel

**Cutout**:
A translucent voxel whose faces are, at each point, either fully opaque or fully clear, such as leaves or a grate.
_Avoid_: alpha-tested, masked

**Blended**:
A translucent voxel whose faces let part of what's behind them show through, such as glass or still water. A blended material can be drawn multiplied: its faces darken and tint what's behind them by their colour, and add no light of their own, as stained glass does.
_Avoid_: transparent, alpha-blended

**Inner face**:
A face of a translucent voxel that touches another voxel of the same material. A world shows or hides them for each translucent material: a wall of glass hides them, so it reads as one pane, and a canopy of leaves shows them.
_Avoid_: shared face, internal face

**Back face**:
A second face on the square of a face of a translucent voxel beside air or `Unset`, which looks back into the voxel. A world shows or hides them for each translucent material: a lone block of glass that shows them shows its far sides through its near ones.
_Avoid_: double-sided face, inward face

**Voxel layer**:
One of the stacked sources a world reads a voxel from, where an upper layer overrides the layers below it at the same position. A world has a generated layer and an edit layer.
_Avoid_: layer alone (too generic), grid

**Generated layer**:
The voxel layer the world's generator makes. A position with no voxel edit shows its generated voxel.
_Avoid_: procedural layer, base layer, terrain

**Edit layer**:
The voxel layer made of a world's voxel edits. It overrides the generated layer.
_Avoid_: persistent layer, override layer

**Voxel edit**:
A voxel set through the voxel world. It replaces the generated voxel at its position until it is cleared or forgotten, or the world is dropped, across chunk despawns and respawns.
_Avoid_: modified voxel, voxel write

**Edit delta**:
The voxel edits of one level-0 chunk that changed in one commit, with their new values and the chunk's edit sequence after it. The unit in which voxel edits travel between worlds and to disk.
_Avoid_: edit event, change set (the crate-internal commit output it is built from), snapshot

**Full delta**:
An edit delta carrying every voxel edit a chunk currently has. Applying it replaces the chunk's voxel edits with the ones it carries, so an empty one clears the chunk.
_Avoid_: chunk snapshot (a chunk's voxels, not its edits), bucket dump

**Edit sequence**:
A chunk's count of how many of its voxel edits have ever changed in a commit. It only moves forward, and an edit delta states the chunk's edit sequence after it, so a receiver can tell whether the delta continues from what it has.
_Avoid_: edit counter, version, revision

**Clear**:
Removing a voxel edit, so its position shows the generated voxel again. A chunk's clear reaches other worlds as a full delta, so the chunk's edit sequence keeps moving forward. In a sub-grid, which has no generator, a cleared voxel shows air and reaches other worlds as air.
_Avoid_: revert, delete edit, reset (the light's operation)

**Forget**:
A world dropping a chunk's voxel edits together with its edit sequence, as if it had never received them, so the next edit delta it receives reads as a gap. The receiver's way to drop edits before being sent them again; never a server's decision about the world.
_Avoid_: clear (which keeps the edit sequence), prune, evict

### Streaming

**Streaming policy**:
The rules that decide, from the cameras' positions and views, which chunks should exist, at which LOD level, and which should be retired.
_Avoid_: spawn policy, chunk spawner

**Protected radius**:
The distance around each camera within which chunks are spawned and never retired, whether or not they are in view.
_Avoid_: min despawn distance

**Split**:
Replacing a chunk with the eight chunks one LOD level below it. They spawn first; the chunk retires once they are Ready.
_Avoid_: refine, subdivide

**Merge**:
Replacing eight chunks with the chunk one LOD level above them. It spawns first; they retire once it is Ready.
_Avoid_: coarsen, collapse

**Fill hint**:
A generator's declaration that a chunk is uniformly one voxel, or that it doesn't know. An optional accelerator for the streaming policy; the world works fully without it.
_Avoid_: air hint, solid hint

**Wanted data**:
Every chunk key a world is waiting on its generator for, most wanted first: chunks waiting for data, then the chunk keys light needs, each at the LOD level of the chunk it lights. The world hands it to its generator, so the generator knows what to load and what it can drop.
_Avoid_: request queue, load list

**Streaming reach**:
Where the streaming policy wants chunks, and at which LOD level, going by distance from the cameras alone: fill hints, what hides what, the view and which chunks exist don't narrow it. An orthographic camera's reach grows with its width, since it spawns chunks across all it shows. While the world has no camera, it keeps the reach it last had, as it keeps its chunks. What a generator holds for places the world may soon show, such as a world file's markers, arrives and leaves by it.
_Avoid_: range (a voxel range), radius, view distance, area

### Sub-grids

**Sub-grid**:
A set of voxels on a grid of its own, with its own transform, that belongs to one voxel world and moves freely against the world's grid. A game spawns and despawns sub-grids as it plays. A sub-grid has no generator, so every voxel it holds is a voxel edit, and they go when it despawns. The world's streamed voxels are not a sub-grid.
_Avoid_: voxel body, contraption, child world

**Grid**:
Either a world's streamed voxels or one of its sub-grids: voxels laid out on one grid with one pose. A voxel position means something only on the grid it names.
_Avoid_: volume, layer, space

**Lift**:
Moving a set of voxels out of a grid into a new sub-grid that holds them at the pose they had, so nothing looks different until the sub-grid moves. Which voxels to lift is the game's choice.
_Avoid_: detach, sever, cut, split (a streaming term)

**Stamp**:
Writing a sub-grid's voxels into another grid at the nearest pose that lines up with it, and despawning the sub-grid.
_Avoid_: merge (a streaming term), settle, place, weld

**Handover**:
How voxels move from one grid to another without a frame that shows them twice or not at all. Every chunk the move touches, in every grid, keeps showing what it showed until all of them can show the result, and then all of them change in the same frame. Lift and stamp each end in a handover. So does any change that fills an empty sub-grid or empties one, which is how a lift or stamp received from another world lands.
_Avoid_: swap, transfer, transition

**Dislodged fragment**:
Voxels of one grid that an edit cut off from the rest of that grid, small enough that they count as no longer held up. Only connections within the grid count, so a fragment resting on a sub-grid is still dislodged. Of the fragments a cut leaves, the largest keeps its place and isn't dislodged.
_Avoid_: loose piece, island (a floating island the generator makes), debris, chunk

**Enclosure**:
How much sky the voxels of a sub-grid let through to a place on it, with the sky coming from every side. A place is open where a line along one of the axes of the sub-grid leaves it without meeting one of its opaque voxels: at full strength unless light filters on the line drop it, and in the colour of the coloured light filters it passes. Enclosure fades inward from there as sky light does. In a lit world it caps and tints the sky light and the voxel light of the world that the faces of a sub-grid show, so the inside of a cabin goes dark under an open sky and beside the lamps of the world, and takes the colour of its windows. It doesn't depend on which way up the sub-grid is.
_Avoid_: openness (sky openness is a way of working out sky fill), interior light, own sky

### World files

**World file**:
A world's authored content as a world reads it: a manifest and the sections it lists, kept together in one directory. Its identity is its manifest's content hash.
_Avoid_: world bundle (reads as Bevy's ECS `Bundle`), map, level, save

**Section**:
One unit of a world file's content, such as its voxels or its materials, with one kind and one encoding. A reader can skip a section without reading it, and a file can hold several sections of one kind, told apart by their section IDs.
_Avoid_: chunk (a world's unit of streaming), block, record (a format record is one object of a section, read whole)

**Section kind**:
What a section means, named as `namespace:name`, where a namespace belongs to whoever defines the kind. A kind's meaning never changes: a change an older reader would misread makes a new kind.
_Avoid_: type tag, tag (the light term), type

**Encoding**:
How a section's content is laid out as bytes, named apart from its kind, so the same content can be stored another way without changing what it means.
_Avoid_: format (the whole world file's), codec

**Part**:
A piece of a section stored and fetched on its own under a key, such as one region of a world's voxels. A section's parts share its kind and encoding.
_Avoid_: chunk, blob, entry

**Part index**:
The list of a section's parts, giving each part's key and content hash, that a reader reads before fetching any of them. A section with a single part has none.
_Avoid_: part list, directory, table of contents

**Region**:
One cube of a world file's region grid, whose width the file declares and which every section in the file shares. A section can keep a region's content as one part, so that everything the file stores about a region streams together. A region above LOD level 0 spans twice the width of one a level below it, as a chunk does.
_Avoid_: tile, cell, chunk (the world's unit, which a region usually holds many of)

**Region key**:
The address of a region: its position on the region grid and its LOD level.
_Avoid_: region position (only half of the address), region id

**Region of columns**:
One square of a world file's region grid seen from above, at an LOD level, covering every height of its columns. A section whose content is one value per column, such as a terrain's precomputed columns or a painted map, keeps a part per region of columns, where a section in three dimensions keeps a part per region.
_Avoid_: region alone (a cube), column region, tile

**Manifest**:
The list of a world file's sections that a reader reads before any of them, to decide what to read, skip or refuse. It also carries the world file's own user data, as namespaced fields.
_Avoid_: index (a section's list of parts is its part index), table of contents, header, world metadata

**Format version**:
The number a world file's manifest declares for how the manifest and part indexes themselves are read. It rises only for a change an older reader would misread, and a file declares the lowest one it needs, so it says nothing about the sections a file holds.
_Avoid_: file version, world version, revision (a world file's content at one identity)

**World file revision**:
A world file's content as one identity names it. Writing a world file makes a new revision in the same place, and their identities tell revisions apart.
_Avoid_: version (the format version's), snapshot

**World file reload**:
A loaded world file moving to another revision while worlds read it, so that what changed regenerates and the rest stays. The new revision is staged first, and the file then switches to it in one frame.
_Avoid_: hot reload (Bevy's asset reload, which world files don't use), refresh

**Staged revision**:
The newer revision of a loaded world file whose up-front pieces are loading while the file still answers from the revision it has. The file switches to it once they are all in, or gives it up with one error when it can't be used.
_Avoid_: pending revision, next revision

**Required section**:
A section a reader must be able to use to load the world file at all. A reader that can't use one refuses the file.
_Avoid_: critical, must-understand

**Refusal**:
A reader's decision not to read a world file at all, listing every reason it found at once, such as a section it must use and can't, a malformed manifest or material table, or a material the material binding leaves unbound. A file of a newer format version is refused for that reason alone.
_Avoid_: rejection, load error (a refusal is one of several errors a world file reports)

**Content report**:
A report that some content of an optional section, such as its part index, is malformed. The reader skips that content and loads the rest of the file, so a report never fails the file.
_Avoid_: warning (a log line), refusal

**Optional section**:
A section a reader skips when it can't use it, loading the world without it.
_Avoid_: ancillary, may-ignore

**Derived section**:
An optional section holding nothing that a reader who understands its kind couldn't rebuild from the file's other sections, such as coarse copies of the voxels. It names the sections it was built from with the section hash each had then. It is fresh while every one of them still has that hash, and stale once any has changed, which a reader knows from the manifest alone. A reader never reads a stale one.
_Avoid_: cache section, generated section (the generator makes the generated layer), outdated, dirty

**Section hash**:
The content hash of a section's entry in the manifest, leaving out its section ID and namespaced fields. The entry names its parts by their hashes, so the section hash changes whenever anything about how the section is stored changes, recompression included.
_Avoid_: section version, section identity (the identity is the whole world file's)

**Fill-hint index**:
A world file's fill hint for every level-0 chunk of the regions it lists, held in a derived section, so a reader knows which chunks are all one voxel before it fetches any region. A reader works out the hints of coarse chunks from it.
_Avoid_: hint cache, occupancy map

**Coarse copy**:
A world file's voxels at an LOD level above 0, holding only the voxels a coarse chunk at that level samples. Chunks at its level and above read it exactly. A chunk reads the coarsest stored level at or below its own, where the voxels themselves are level 0, so a file whose coarse copies are stale or missing still reads exactly, from finer levels, in many more fetches.
_Avoid_: mip, downsample, LOD (the level, not the copy)

**Unauthored**:
Said of a position a world file holds no voxel for. It reads as unset, so the fallback answers it, whereas authored air keeps the fallback out.
_Avoid_: empty (which is air), missing (a stored object that fails, which is an error), out of bounds

**Object failure**:
A stored object of a world file that couldn't be fetched or read. It is permanent when the object isn't there, or its bytes don't match their hash or don't decode, so it is never fetched again until a reload, even one to the same revision. It is transient when the source or the network failed, so it is retried while the world still wants it.
_Avoid_: missing (which is said of unauthored positions too), load error, network error (only one cause)

**Material table**:
A world file's list of its materials, giving each one's material ID, its name and any properties the file suggests for it, and listing its retired material IDs. A world file has at most one. Not the crate's own `MaterialTable`, which holds what a world declares of each of its material indexes, such as whether it is translucent or emissive.
_Avoid_: palette (a voxel part's own mapping to material IDs), material list

**Material ID**:
The number a world file gives one of its materials, by which its voxels and sections refer to it. It never changes meaning, and once its material is removed it is never given to another.
_Avoid_: material index (the game's own type), palette index

**Retired material ID**:
A material ID whose material a world file's material table no longer holds, which the table lists so that no editor gives it to another material.
_Avoid_: removed ID, tombstone, **Retiring** (the chunk state)

**Material binding**:
The game's choice of its own material index for each entry of a world file's material table, made once per entry when the table loads. It depends only on the entry, so every world and every run reads the file's voxels as the same materials.
_Avoid_: binding alone (an editor's input bindings), mapping, remap, material lookup

**Stand-in material**:
A material index a material binding gives to entries of a material table that the game has no material of its own for, so that the file loads instead of being refused.
_Avoid_: fallback (the generator answering where a world file is unauthored), placeholder, default material

**Format record**:
A JSON object of a world file that can grow, such as the manifest, a section entry, a part index, a material table entry or a marker, as `bvw_world_file` reads it: its typed fields, the value as written of a field a reader reads differently, and every other field kept, so that it writes itself back whole. Not a sky record, which is a world's own light bookkeeping.
_Avoid_: record alone (the sky record is the light term), entry (an item of a list), object (a stored file of a world file)

**User data**:
What a world file carries for a game or an editor, which BVW keeps and hands back but never interprets: markers, namespaced fields on BVW's records, and sections of kinds of the game.
_Avoid_: custom data, game data, metadata

**Marker**:
A piece of user data an author placed on one grid of a world file, at a voxel, a voxel range or a point, with a class and an ID that never names anything else.
_Avoid_: entity (Bevy's ECS `Entity`), object (a world file's stored objects), placement, thing

**Marker class**:
What sort of thing a marker is, such as a spawn point or a chest, as an opaque name that many markers share.
_Avoid_: kind (a section kind is what a section means), type

**Part delivery**:
A world file handing the game a region part of a section once the streaming reach first reaches the part's region at the part's level or a finer one, and taking it back once the reach no longer holds the region. It goes by distance alone, never by chunk states, so a part stays when a camera turns round. Region-keyed markers arrive and leave this way, and so do the region parts of a kind of the game that the game asks for, and its parts per region of columns, which the reach reaches at any height. The one part of an unkeyed section is delivered before the file is ready, and stays. BVW keeps the markers it delivers, and nothing of the parts of a kind of the game. At a reload, a delivered part whose content changed is delivered again, and the game hears only what changed: markers are compared by ID, and a changed part of a kind of the game leaves and arrives again.
_Avoid_: streaming (what chunks do), loading, spawning

**Resident world file**:
A world file that a generator asks to hold in full, for a world that streams no chunks but reads its generator, such as a headless server. A resident file fetches every listed level-0 region and never drops one, delivers every region part as if the streaming reach covered the whole file, and is ready only once all of them are in. A region that fails for good counts as in, so the file is ready while that region's chunks wait for data and show a hole, until a reload fetches it again. Coarse copies still stream by the wanted data and the reach.
_Avoid_: preloaded, pinned, cached

**Pull**:
A game reading one part of any section of a world file when it needs it, by the section ID and the part key, rather than waiting for delivery. A name-keyed part is only ever pulled.
_Avoid_: fetch (what the world file does for every object), load, request

**Kind owner**:
What a game registers on a world file's generator to read the sections of a kind itself, for that generator's world alone: it judges and checks them before the file answers any key, and takes each revision of them when the file is ready and inside every reload's swap. Problems in a section of a `bvw:` kind refuse the file, and problems in one of a kind of the game skip the section. BVW's terrain reads its own sections through one.
_Avoid_: owner alone (whoever owns a namespace), delivery (part delivery hands a game parts by distance), kind handler (the editor's)

### Light

**Light propagation**:
How light spreads from its sources through the voxels of a world that aren't opaque, so that a voxel with no path to a source is pitch black, however close it is to the surface. A world opts in to it.
_Avoid_: occlusion, lighting (which also covers Bevy's lights)

**Light level**:
How much light has reached a voxel through light propagation, on a scale from 0 (pitch black) to 15, whatever the world's light precision. A voxel has one for sky light and one for voxel light.
_Avoid_: lightness, brightness

**Sky light**:
Light that enters a world from the open sky, falling straight down. It doesn't depend on where the sun is, so the time of day changes how bright it is without moving it.
_Avoid_: sunlight (the world's directional light, which is a separate thing)

**Direct sky**:
What a voxel has when sky light falls straight down onto it with no opaque voxel in the way, or, where a world uses sky openness, when the voxel sees most of the sky. It's at full strength unless light filters in the way drop it, takes the colour of the coloured light filters it falls through, and falls any distance either way.
_Avoid_: skylit, exposed

**Sky fill**:
Sky light that goes beyond direct sky into open space, so the ground under something high stays lit while a narrow opening lets none of it through. A translucent voxel stops it, as an opaque one does. A world chooses how it's worked out: by the best path from the sky through openings, or by sky openness.
_Avoid_: ambient fill, bounce light

**Paths**:
The default way of working out sky fill: a level for each connected open region of 8-voxel cells, passed between regions through the openings between them, losing more through an opening that fills less of the region behind it.
_Avoid_: flood fill (the kernel's spreading, which is per voxel)

**Sky fill field**:
What a world keeps to work out sky fill: a level for each open 8-voxel cell of the chunk positions it has seen, kept current on the main thread under the world's model of sky fill. It counts against the sky record's cap.
_Avoid_: fill map, sky field

**Sky openness**:
How much of the sky a place sees, from none of it to all of it, as one way of working out sky fill. A place that sees most of the sky has direct sky.
_Avoid_: sky view factor, ambient occlusion

**Sky ceiling**:
One height a world declares, above which nothing casts a shadow. A voxel with no opaque voxel above it up to the sky ceiling has direct sky.
_Avoid_: world top, height limit

**Sky clearance**:
How many chunks straight above a chunk must hold no opaque voxel in a column for sky light to enter that column. It's for worlds with no known top, and a sealed space taller than this lights up on its floor.
_Avoid_: sky height

**Falloff**:
How a light level becomes a brightness when rendered. It's part of how a world chooses to look, and level 0 stays pitch black.
_Avoid_: attenuation (a light level dropping as it spreads, which falloff doesn't change)

**Light reach**:
How many voxels light spreads from a source before its light level reaches zero, fewer where it passes light filters. Sky light and voxel light each have their own, and a world chooses them. It doesn't apply to direct sky, which falls any distance.
_Avoid_: radius, range

**Light box**:
The voxels a chunk's solve reads: a cube centred on the chunk, reaching light reach past each of its faces, so every source whose light could reach the chunk is inside it. Sky light and voxel light each have their own, at their own reach.
_Avoid_: box (on its own), neighbourhood (the 27 chunks the box is cut from)

**Light precision**:
How finely sky light and voxel light each divide the scale of light levels, which a world chooses. 16 steps holds whole levels and 256 steps holds fractions of one. A format is named by what it holds: 4+4 is 16 steps each for sky light and voxel light, and 8+8 is 256 each.
_Avoid_: bit depth, light quality

**Provisional light**:
Light a chunk shows before everything that lights it is known: whether sky reaches its columns, or the chunks beside it. It can change later with no voxel changing.
_Avoid_: temporary light, fallback light

**Sky probe**:
Generating the voxels of a chunk position only to learn which of its columns hold an opaque voxel or a light filter. No chunk spawns from it.
_Avoid_: ghost chunk, hidden chunk

**Fill probe**:
A sky probe that sky fill asks for, at the lowest priority, at a chunk position whose voxels could still raise a level in a chunk that takes sky fill.
_Avoid_: fill lookup

**Sky record**:
What a world remembers about which columns hold an opaque voxel, and how much the light filters in each drop each colour component of sky light, at the chunk positions it has seen. Forgetting any of it costs only time, never different light.
_Avoid_: heightmap, top map

**Hinted air**:
A level-0 chunk position that a fill hint of air keeps from spawning. Light reads it as open voxels with its own direct sky, not as a neighbour that isn't loaded.
_Avoid_: empty chunk, skipped chunk

**Light entry**:
Light a world keeps for a chunk position that a fill hint keeps from spawning as air, where a loaded chunk's solid touches it, so the faces beside it read the right light. It has no voxels, entity or mesh, and goes once no solid touches it.
_Avoid_: ghost chunk, phantom chunk

**Relight**:
Working out a chunk's light again after something it depends on changed, without regenerating its voxels. The chunk stays visible throughout.
_Avoid_: light update, re-solve

**Relight ripple**:
A relight that starts at the chunks whose own voxels or direct sky changed, and goes on to a neighbour only where sky light, or the voxel light of some light colour, reached their shared face differently.
_Avoid_: wave, cascade, flood

**Settings relight**:
The relight a change of light settings starts: every chunk and light entry with an open voxel touching a solid, nearest the camera first, after chunk tasks. A change of light colours alone relights only the chunks and light entries whose light box holds an emissive voxel it recolours. Old light shows until the new light lands.
_Avoid_: full relight, rebuild

**World view**:
What a lit world shares with the tasks that solve light: the light of each loaded level-0 chunk and what the solves of its neighbours read of it, its occupancy, light filters and emissive voxels. Tasks read it off the main thread, the way chunk tasks read published chunks.
_Avoid_: light map, snapshot

**Occupancy**:
Which voxels of a chunk are opaque, and so block light, and nothing else about them.
_Avoid_: solid mask, opacity

**Solver**:
The one way a world works out the light of a chunk: from the occupancy, light filters, direct sky, emissive voxels and sky fill within light reach of the chunk, with no light from neighbouring chunks, so the order chunks arrive in can't change it. One run of it is a solve, whether the first of a chunk or a relight.
_Avoid_: propagator, light engine

**Kernel**:
The part of the solver that spreads light from its sources through open and translucent voxels: sky light or voxel light, one at a time, voxel light one light colour at a time, and each colour component on its own where light passes a coloured light filter. Sky light and voxel light, first solves and relights all use the same one.
_Avoid_: solver (which also gathers the inputs of the kernel), flood fill

**Voxel light**:
Light emitted by emissive voxels.
_Avoid_: block light, artificial light

**Emissive voxel**:
A voxel whose material a world declares to be a source of voxel light.
_Avoid_: light block, torch

**Light colour**:
The colour of voxel light or of sky light. An emissive voxel gives off the one declared with its material, white unless declared. Sky light starts out white, leaving the colour of the sky itself to the scene lighting of the game, until a coloured light filter colours it. The light at any voxel has the colour that the light colours reaching it mix to, after the light filters they passed.
_Avoid_: tint, hue

**Light filter**:
What a translucent voxel does, in a lit world, to the light passing through it: it drops each colour component by some number of levels. A colourless light filter drops them all alike, as leaves dim light; a coloured one drops some more than others, as red glass passes red and holds back green and blue. Each translucent voxel the light passes drops it again, and a light filter never adds light.
_Avoid_: tint (a light filter may only dim), absorption, opacity, transmittance

**Slot**:
Room for one chunk's light in the light texture of its world: a light level for each of the chunk's voxels and for each voxel just past its faces. A world has a fixed number of slots, and a chunk takes one only when its faces, or the faces of a sub-grid passing through it, see more than one sky light level, more than one voxel light level or more than one light colour.
_Avoid_: page, atlas entry

**Colour slot**:
Room for one chunk's light colours beside its slot: a light colour for each of the chunk's voxels and for each voxel just past its faces. A chunk takes one only when its faces see more than one light colour, so a world whose lamps are all white holds none.
_Avoid_: colour page, tint slot

**Tag**:
The value a chunk's mesh carries to tell the shader where its light is: which slot holds it or, for a chunk with no slot, the one sky light level, voxel light level and light colour that its faces all see. Above LOD level 0 it also holds the chunk's LOD level, and on a sub-grid's chunk it says the chunk is a sub-grid's.
_Avoid_: mesh tag (the Bevy component that carries it), light index

**Tag map**:
A world's map from a chunk position to that chunk's tag, held for the chunks around its sub-grids, so a sub-grid's face can read the world's light at its world position.
_Avoid_: light index, lookup table

**Shell**:
The layer one voxel deep around a chunk's voxels in its slot, and in its colour slot if it has one, holding copies of its face neighbours' border planes, so a face on the chunk's boundary reads the light in front of it. It's only for display and never feeds back into light.
_Avoid_: padding (the voxels a chunk's data holds past its faces)

**Light render settings**:
How a world draws propagated light on chunk faces. These settings control falloff, sunlight, smoothing, glow, reflections, ambient occlusion and brightness. Changes show on the next frame without relighting.
_Avoid_: light settings (which include what relights)

**Sun gate**:
Where the directional lights of Bevy shine on the chunks of a lit world. By default only on direct sky at full strength, because the shadow map of Bevy holds only spawned chunks and would let the sun into caves through rock that hasn't spawned. So a light filter that dims shuts the sun below it.
_Avoid_: sun mask, shadow gate

### Terrain

**Algorithm version**:
The number a terrain's settings name for the algorithm that makes their voxels. Within one BVW release, the same settings give the same voxels on every platform, in the editor and in a game alike. Version 0 is unstable: another release may give other voxels for the same settings.
_Avoid_: terrain version, generator version, version (the format version's)

**Terrain surface**:
The height of a terrain at each column, which its noise layers and the rest of its stack build up from its base height, and which the terrain precompute works out. Voxels below it are solid, except where cave carvers carve.
_Avoid_: surface alone, heightmap, ground

**Terrain rectangle**:
The rectangle of columns that a terrain covers, as large as its author likes, which the terrain precompute works out column by column. Beyond it lies the terrain fill.
_Avoid_: world size, map size, bounds, extent

**Terrain fill**:
What a terrain has beyond its terrain rectangle: a flat floor, under the sea where it lies below the sea level, or nothing at all, so that the terrain ends in a cut. The terrain surface blends into it over a margin inside the rectangle's edge.
_Avoid_: fill alone (a fill hint, sky fill and a fill probe are other things), border, skirt

**Terrain precompute**:
The work of turning a terrain's settings and painted maps into a precomputed column for every column of its terrain rectangle. The editor runs it as the author works and keeps the result in the world file, and a game may run it too, from settings it builds. Passes that need the whole world at once, such as an erosion step's stream power and the rivers and lakes pass, can only run here, and the same inputs give the same precomputed columns on every platform.
_Avoid_: bake (the editor's word for copying a fallback's voxels into a document), precompute alone, generation, build

**Precomputed column**:
What the terrain precompute keeps of one column at one LOD level for a terrain's voxels: its terrain surface, its slope and its terrain water, and the values of the noise fields, value maps and map cues that its soil layers, material rules and cave carvers follow. A game reads them region by region as it streams, and works out each voxel from them.
_Avoid_: heightmap, baked column, column alone

**Terrain column source**:
Where a terrain's generator gets its precomputed columns and the rest of what its voxels need: in a game, from a world file or from the game's own terrain precompute, and in the editor, columns it works out live until the terrain precompute has kept them.
_Avoid_: column source alone, heightmap source, column provider

**Live columns**:
The terrain column source that the editor uses: each column worked out as it's asked for, from the settings and painted maps as the author changes them, wherever the terrain precompute hasn't yet kept that column for them.
_Avoid_: preview, live terrain, draft columns

**Noise field**:
A named noise of a terrain, giving each column a value from −1 to 1, that the terrain's settings can follow: as a noise layer's height, as an opacity, or to vary another setting across the world. It means nothing until something follows it.
_Avoid_: noise (too general), mask (one use of a field), noise source, noise node

**Painted map**:
A map of a terrain that its author paints cell by cell over the terrain rectangle, beside its noise fields rather than in its stack: a value map or a cue map.
_Avoid_: map alone (a world file, as some games call one), mask (one use of a value map), splat map, texture

**Value map**:
A painted map holding a value from 0 to 1 in each cell, which a terrain's settings can follow as they follow a noise field.
_Avoid_: mask, weight map, heightmap

**Cue map**:
A painted map holding, in each cell, one of its own map cues or none, and how strongly it's painted there, from 0 to 1: a sketch of where mountains, lakes and plains go, which the terrain follows.
_Avoid_: sketch alone, legend, biome map, region map

**Map cue**:
One of a cue map's own entries, such as Mountains or Lake, with a name and a colour. It means what the field steerings and settings that follow it make of it: its weight nearby, how far inside its painted area a column lies, and how strongly it's painted.
_Avoid_: cue alone, biome, region, brush (a voxel brush is the editor's)

**Field steering**:
An entry on a noise field that moves the field's value toward a target wherever a map cue is painted, so everything that follows the field follows the painting.
_Avoid_: steering alone, override, mask

**Noise layer**:
One entry in a terrain's ordered stack, shaping its terrain surface: a height, usually following noise fields, combined with the surface below it by its blend and its opacity.
_Avoid_: layer alone (a voxel layer is one), height layer, terrain layer, filter

**Erosion step**:
An entry in a terrain's stack, among its noise layers, that erodes the surface below it: stream power over the whole world, then the gully filter in every column. The entries above it are left as they are.
_Avoid_: erosion alone, erosion layer, erosion filter (the gully filter is one of its parts), simulation

**Soil layer**:
One entry in a terrain's ordered list of what lies beneath its terrain surface: a material and a thickness that may vary across the world. Each starts where the one above it ends, so a thinner soil layer moves the ones below it up.
_Avoid_: layer alone (a voxel layer is one), stratum, surface layer, horizon

**Base material**:
The material of a terrain's solid voxels below its last soil layer, where no material rule gives another.
_Avoid_: bedrock, stone, fill material, default material (a stand-in material is the binding's)

**Material rule**:
One entry in a terrain's ordered stack that picks materials: conditions, and a material that every solid voxel meeting them takes, over what the soil layers and the base material give. Where two match, the higher in the stack wins.
_Avoid_: rule alone, surface rule, material layer, paint layer

**Cave carver**:
One entry in a terrain's list of what carves its caves: a 3D noise shaped as rooms, tunnels or fissures, and how much of it is air, which can vary with depth and across the world. A voxel below the terrain surface is air wherever any cave carver carves it.
_Avoid_: carver alone, worm (a cave that follows a path), cave layer, cave noise

**Terrain water**:
A terrain's sea, lakes and rivers: voxels of its water material from the terrain surface up to each column's water level, which the terrain precompute's rivers and lakes pass works out from the finished surface. It never flows.
_Avoid_: water alone, fluid, ocean, liquid

**Sea level**:
The height of a terrain's sea: columns below it that are joined to the world's edge through columns below it are sea. Erosion's stream power drains to it too.
_Avoid_: water level (each column's own), base height (where the terrain surface starts), sea alone

**Water guide**:
A source, a path or a lake outline that the author places in a terrain to steer its terrain water: where rivers start and run, and where lakes lie.
_Avoid_: guide alone, spline, river brush, water source (one kind of guide)

**Rivers and lakes pass**:
The terrain precompute's pass, after the whole stack, that makes a terrain's sea, lakes and rivers from the finished surface, steered by its water guides, and carves their beds.
_Avoid_: water simulation, hydrology, river generation, water pass
