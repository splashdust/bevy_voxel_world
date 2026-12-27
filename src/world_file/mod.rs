//! World files
//!
//! This module streams the authored voxels of a world file into a voxel world.
//! A world file is a directory holding the authored content of a world, as
//! the [format spec](https://github.com/splashdust/bevy_voxel_world/tree/main/docs/world-file-format)
//! describes it. A game returns a [`WorldFileGenerator`] from
//! [`VoxelWorldConfig::generator`], and the world reads the file through the
//! asset source of the game, with no loading code in the game:
//!
//! ```no_run
//! use bevy::prelude::*;
//! use bevy_voxel_world::prelude::*;
//! use bevy_voxel_world::world_file::WorldFileGenerator;
//!
//! #[derive(Resource, Clone, Default)]
//! struct Keep;
//!
//! impl VoxelWorldConfig for Keep {
//!     type MaterialIndex = u8;
//!     type ChunkUserBundle = ();
//!
//!     fn generator(&self) -> impl VoxelWorldGenerator<u8> {
//!         WorldFileGenerator::new("levels/keep", |material| match material.name() {
//!             "stone" => Some(0),
//!             "brass" => Some(1),
//!             _ => None,
//!         })
//!     }
//! }
//! ```
//!
//! The path names the directory of the world file in an asset source, so
//! `"levels/keep"` reads `assets/levels/keep/manifest.json` from the default
//! source, and `"levels://keep"` reads from a source the game registered as
//! `levels`. The world needs the `AssetPlugin` of Bevy.
//!
//! What a world file holds on disk, and the rules every tool that reads or
//! writes one follows, are in the
//! [format spec](https://github.com/splashdust/bevy_voxel_world/tree/main/docs/world-file-format),
//! which also ships in the `docs/world-file-format/` directory of the crate.
//! The crate reads world files through `bvw_world_file`, the one implementation
//! of the format. These docs say what the crate does with a world file, and
//! leave the format to the spec. The `world_file` example of the crate streams
//! an authored island over a noise terrain, and saves the edits made over it.
//!
//! # What the world reads
//!
//! The generator reads the manifest, the material table, the part index of
//! the voxels and their fill hints first. Until all of these are in, every
//! chunk waits for data. Chunks above LOD level 0 also wait for the part
//! index of the coarse copies. Then each chunk the world wants reads the
//! regions that hold it and the chunks beside it, and the generator fetches
//! each region once:
//!
//! - A region the file doesn't list is unauthored. It reads as
//!   [`WorldVoxel::Unset`](crate::prelude::WorldVoxel::Unset), and nothing is
//!   fetched for it.
//! - A chunk the fill hints give as all one voxel reads as that voxel, and
//!   nothing is fetched for it. A file whose fill hints are missing, or stale
//!   since its voxels changed, is read without them, so every listed region a
//!   chunk reads is fetched.
//! - A chunk above LOD level 0 reads the coarse copies of the file, which
//!   hold the voxels far chunks sample, in far fewer regions than the voxels
//!   themselves. Where the coarse copies are stale, missing, or lack a level
//!   the world reads, far chunks read finer levels, exactly but with many
//!   more fetches, and the file logs one warning saying why. Ship fresh
//!   coarse copies with a world file.
//! - A listed region is fetched once, however many chunks read it, and
//!   regions with identical content are fetched once between them.
//!
//! # Over a fallback
//!
//! `WorldFileGenerator::new(path, bind).with_fallback(terrain)` shows the
//! terrain of the game wherever the file is unauthored, inside and outside
//! [`WorldFile::bounds`]. Authored air keeps the terrain out. A region that
//! fails to load shows a hole rather than the terrain, and a file that fails
//! leaves the whole world waiting for data, since the file may hold anything
//! there.
//!
//! [`WorldFiles`] gives a system the [`WorldFile`] handle of a loaded file,
//! which tells its state, its identity, its bound material table and its
//! bounds. [`WorldFileReady`] arrives once the file is ready.
//!
//! Files are read straight from the asset source, so a world file sends no
//! `.meta` requests, and no range requests.
//!
//! # Fetching and memory
//!
//! A world file has at most eight fetches in flight, or the number set with
//! [`WorldFileGenerator::max_fetches`]. A fetch counts until its file is
//! checked and decoded. On the web, decoding runs on the main thread, so the
//! cap also keeps each burst of decoding short. The manifest, the material
//! table, the part indexes and the fill hints are fetched before any region,
//! and so are the unkeyed parts of the sections [kind owners](#kind-owners)
//! take, after the material table, and the part index of the precomputed
//! columns a kind owner takes. Regions are fetched in the order the world
//! wants their chunks, and [regions of columns](#regions-of-columns) take
//! the place of regions in that order. Nothing is fetched ahead of what the
//! world wants.
//!
//! A decoded region stays while a chunk waits for it, or while the cameras
//! are still near enough for the world to want the chunks that read it. It
//! is dropped once neither holds, so the memory the regions take follows the
//! cameras, with no setting to tune. A camera that comes back fetches the
//! region again.
//!
//! # Resident files
//!
//! A world that streams no chunks, such as a headless server built with
//! `minimal()` and no camera, still reads its generator through lift, stamp
//! and the check for dislodged fragments. Its world wants no chunks, so a
//! streamed world file would load nothing for it, and those reads would
//! find the voxels not loaded. [`WorldFileGenerator::resident`] loads the
//! whole file instead:
//!
//! - every region of authored voxels is fetched and kept, after the regions
//!   that cameras want, and so is every region of columns, kept as stored;
//! - every keyed part of a delivered section, markers included, arrives
//!   once, whatever the cameras reach, and leaves only at a reload;
//! - [`WorldFileReady`] waits for all of them, so from then on no read of
//!   the file waits for data, and a reload loads the changed regions before
//!   it switches revisions.
//!
//! One case still waits. A region or part that fails for good is reported
//! with a [`WorldFileError`], and counts as done, so it doesn't hold back
//! [`WorldFileReady`]. Its chunks then wait for data after ready, and show a
//! hole, as they would in a streamed file. A reload tries the region again.
//!
//! A client can hold a small level resident too, behind a loading screen,
//! so that it shows no holes once it shows. Coarse copies still load by what
//! the cameras reach. Worlds sharing a file hold it resident if any of them
//! asks.
//!
//! # Several worlds on one file
//!
//! Generators that open the same path with the same material index share one
//! loaded world file, even in different worlds. Each file is fetched and
//! decoded once between them, and [`WorldFiles`] gives them one handle.
//!
//! - The file serves the chunks the worlds want in turn: the chunk each world
//!   wants most, then the second chunk of each world, and so on.
//! - A decoded region stays while a chunk of any of the worlds waits for it,
//!   or while the cameras of any of them are near enough.
//! - The generator that opens the file first sets its binding and its cap on
//!   fetches. A later generator whose binding gives any material another
//!   index, or that sets another cap, is logged with a warning, and shares
//!   what the first one set.
//! - [Kind owners](#kind-owners) belong to the generator they are registered
//!   on, and so to its world. The file judges, checks and installs for the
//!   owners of each world, each running its own check, and each owner's
//!   invalidations go to its own world alone, in the frame the file's own do.
//! - A shared file has one state and one revision, so it has one refusal. A
//!   reason the owners of any world give refuses the file for every world on
//!   it, and so does a world with no owner for a required section. At a
//!   reload, such a reason gives up the staged revision for all of them. The
//!   generators on a file are numbered from 1 in the order they opened it,
//!   and each reason names the generator whose owners gave it. A game that
//!   shares a file between worlds gives each world the owners it needs.
//!
//! # Markers
//!
//! A world file can hold markers: spawn points, chests, triggers and
//! anything else an author placed, each with an ID, a class and a location,
//! as a [`WorldFileMarker`]. The world file reads them, keeps them for the
//! game, and never acts on them.
//!
//! - The markers of an unkeyed markers section are known before anything
//!   streams. They arrive with [`MarkersArrived`] before [`WorldFileReady`],
//!   and they never leave.
//! - A region-keyed markers section holds the markers of each region in a
//!   part of its own. A part arrives once the streaming reach of the world
//!   reaches its region, at the level of the part or a finer one, whatever
//!   state the chunks there are in. It leaves once the reach no longer
//!   holds the region, which happens only as the cameras move away, so the
//!   markers behind a camera that turns round stay. Its markers arrive with
//!   [`MarkersArrived`] and leave with [`MarkersLeft`].
//! - The parts nearest a camera are fetched first, and one fetch is kept
//!   for them whenever any wait, so markers keep arriving while the camera
//!   flies.
//! - A marker whose region part is fetched once its region left the reach is
//!   dropped, never delivered.
//!
//! [`WorldFile::marker`], [`WorldFile::markers`], [`WorldFile::markers_in`]
//! and [`WorldFile::markers_of_class`] search the markers the world file
//! holds: every unkeyed marker, and every streamed marker that has arrived
//! and not left. Markers on a grid other than the grid of the world are
//! neither delivered nor searched.
//!
//! A malformed marker, such as one with no class or with two locations, is
//! skipped, and a [`WorldFileError`] carries a [`ContentReport`] naming it.
//! It never fails the file. A marker with a location this version of the
//! crate doesn't know is kept, with a location of
//! [`MarkerLocation::Unknown`], and no search by range finds it. A
//! region-keyed section holds a copy of a marker in every region the marker
//! overlaps, so a marker arrives once, and leaves with the last part
//! holding a copy.
//!
//! A world that uses no markers calls [`WorldFileGenerator::without_markers`],
//! and fetches none. Worlds sharing a file get its markers unless every one
//! of them opts out.
//!
//! # Sections of the game
//!
//! A world file can hold sections of kinds of the game, such as
//! `"mygame:chests"`, for anything markers and namespaced fields don't fit.
//! The world file reads their bytes, and never what the bytes mean. A game
//! gets them in two ways:
//!
//! - [`WorldFileGenerator::deliver_kind`] delivers every section of a kind on
//!   the grid of the world by reach, as markers are delivered. The one part
//!   of an unkeyed section arrives with [`PartArrived`] before
//!   [`WorldFileReady`]. Each part of a region-keyed section arrives with
//!   [`PartArrived`] as the reach first reaches its region, and leaves with
//!   [`PartLeft`]. Each part of a section keyed by region of columns does
//!   the same, as the reach first reaches its columns at any height. Worlds
//!   sharing a file get a kind if any of them asks for it.
//! - [`WorldFile::read_part`] reads any part of any section, on any grid and
//!   of any kind, when the game needs it. A name-keyed section, such as one
//!   holding textures under names like `"textures/stone.png"`, is read only
//!   this way.
//!
//! The world file keeps nothing of the bytes it hands over. Each part is
//! checked against its hash and decompressed first.
//!
//! A kind of the game may have a [kind owner](#kind-owners) too, beside or
//! instead of being delivered, and both then work as if the other weren't
//! there. A section of a kind of the game is never required, so when its
//! owner judges it unusable, or its check finds problems, the section is
//! skipped for that owner: a [`WorldFileError`] carries a [`ContentReport`]
//! of [`ContentProblem::SkippedByOwner`] naming the section, its kind and
//! every problem, and the owner installs the revision without it.
//!
//! [`WorldFile::sections`] lists every section of the file, with its kind,
//! its form, whether it is required or derived, its attributes, and the key
//! and hash of each of its parts. [`WorldFile::region_range`] gives the
//! voxels a region key covers, and [`WorldFile::region_at`] the region that
//! holds a voxel, so a game places the parts of its own region-keyed
//! sections without knowing how wide a region is.
//! [`WorldFile::columns_range`] and [`WorldFile::columns_at`] do the same for
//! regions of columns.
//!
//! # Kind owners
//!
//! A [`KindOwner`] reads the sections of some kinds itself, for the world of
//! the generator it is registered on with [`WorldFileGenerator::with_owner`].
//! A game makes one from its own [`OwnedSections`]. The world file calls the
//! owner at three points:
//!
//! 1. **Judge.** As each manifest is read, the owner judges the entry of each
//!    section of its kinds that the file can hand it, as a
//!    [`WorldFileSection`] shows it, and answers whether it can use it.
//! 2. **Check.** The unkeyed part of each section it takes is fetched up
//!    front, after the material table. Once the part and the bound material
//!    table are both in, the owner checks the part's bytes on the IO pool,
//!    and answers its own checked value, or every problem it found.
//! 3. **Install.** When the file is about to be ready, and again inside each
//!    reload's swap, the owner gets every section of its kinds that the
//!    revision has and it took, each with its checked value, and the
//!    [`BoundMaterials`]. It returns the voxel ranges it invalidates. A
//!    section the revision no longer has comes as no section.
//!
//! [`WorldFileReady`] waits until every owned part is in and checked, and
//! every owner has installed. A revision answers `ChunkAnswer::NotYet` for
//! every key until all its owners have installed, so no chunk is built from
//! voxels the owners haven't taken in. Only answers wait: the file's fill
//! hints may still go from unknown to uniform before its first answer. A
//! file with no owners, or none that claims any of its sections, answers as
//! it would without them.
//!
//! An owner may claim a keyed kind. It judges the section's entry, and
//! install gets the entry with no part. Its parts come through
//! [`WorldFile::read_part`], but for the precomputed columns, which come
//! through a [`RegionsOfColumns`] handle.
//!
//! Each owner belongs to one generator. Registering an owner, or a clone of
//! it, on a second generator panics, and so do two owners on one generator
//! claiming one kind, and an owner claiming a kind the world file reads
//! itself: `bvw:voxels`, `bvw:coarse-voxels`, `bvw:fill-hints`,
//! `bvw:materials`, `bvw:markers` or `bvw:images`.
//!
//! The owners add five reasons to [refuse a file](#refused-files). The
//! format never gives them, since the editor reads its refusals and opens
//! files a game refuses:
//!
//! - a required section of a kind the world file doesn't read itself, that a
//!   generator has no owner for, as [`RefusalReason::NoKindOwner`]. One
//!   example is a required `bvw:terrain` section with no terrain owner;
//! - a required section its owner judges unusable, with the owner's
//!   sentence, as [`RefusalReason::JudgedUnusable`];
//! - a `bvw:terrain` section an owner claims whose precomputed columns or
//!   hint bounds are stale or missing, as
//!   [`RefusalReason::StalePrecomputedTerrain`]. Precomputed sections whose
//!   attributes don't read, or that their owner judges unusable, count as
//!   stale;
//! - a `bvw:terrain` section an owner claims whose fresh precomputed columns'
//!   part index, or fresh hint bounds' part, fails for good, naming which
//!   and the failure, as [`RefusalReason::UnreadablePrecomputedTerrain`];
//! - problems an owner's check found in a section of a `bvw:` kind, every
//!   one of them, as [`RefusalReason::CheckProblems`].
//!
//! An optional `bvw:` section that its owner judges unusable is skipped, as
//! a section of the game is. An owned part that fails for good fails the
//! file when its section is required, and is otherwise left out: its owner
//! installs the revision without it, unless it refuses the file as an
//! unreadable precomputed terrain.
//!
//! # Regions of columns
//!
//! The owner that claims `bvw:terrain-columns` gets, at each install, a
//! [`RegionsOfColumns`] handle in the [`OwnedSection`] of that section. The
//! handle is the same at every install, stays valid across reloads, and
//! answers from the revision the file answers from. It is cheap to clone,
//! and can go to a generator beneath the file, on any thread.
//!
//! The world file fetches no region of columns by itself. A generator
//! beneath it passes the keys the world wants to
//! [`RegionsOfColumns::want`], and its reach to
//! [`RegionsOfColumns::reach`]. Each wanted key reads the 3 × 3 regions of
//! columns around its chunk's column at its level, or at the section's top
//! level when the key is coarser, and those the section lists are fetched.
//! The file's own wanted keys and those of each handle take turns in the
//! fetch order, and a region of columns never takes the last free fetch
//! while a delivered part waits. A region of columns stays while a wanted
//! key of its handle reads it, or while the handle's reach still holds it,
//! and leaves when neither does; one that lands unkept is dropped
//! undecoded.
//!
//! A region of columns is decoded on the IO pool, in its fetch slot, and
//! [`RegionsOfColumns::region`] answers it as a [`RegionOfColumns`]:
//! resident, with its planes; encoded, in a resident file; not yet; failed;
//! or not listed. Identical regions of columns share one decoded copy, in
//! every world on the file. A resident file keeps every region of columns
//! as stored, undecoded, and answers each one encoded, never not yet once
//! it is ready.
//!
//! # Failures
//!
//! A fetch fails for good when the source has no such file, when its bytes
//! don't match the hash the manifest gives them, or when its bytes don't
//! decode. The file is then not fetched again, and a [`WorldFileError`]
//! carries an [`ObjectFailure`] that names it at once. In the browser,
//! the web reader of Bevy reports an HTTP 403 as a missing file too.
//!
//! Any other failure, such as an IO error or an HTTP error status, is
//! retried while the world still wants the file. The wait before each retry
//! starts at 1 s and doubles each time, up to 30 s. A short blip is retried
//! quietly, and the third failure in a row of a file is reported, once. When
//! the source comes back, the world goes on loading by itself, with no
//! message.
//!
//! What a failure for good does depends on the file that failed:
//!
//! - A missing manifest, such as from a wrong path, fails the world file at
//!   once: its state is [`WorldFileState::Failed`], and its chunks wait for
//!   data. A manifest that keeps failing in passing leaves the world file
//!   loading.
//! - A part index or a material table of a required section fails the world
//!   file too. One of an optional section is left out, and the world file
//!   loads without that section.
//! - A region is never read as unauthored. Its chunks keep waiting for data,
//!   so they show a hole rather than voxels the world file doesn't hold.
//! - A region of columns answers [`RegionOfColumns::Failed`] until a reload
//!   fetches it again. The part index of the columns fails as an owned part
//!   does, and the owner then installs the revision without the section.
//!
//! # Refused files
//!
//! A world file is refused when it loads, with every reason at once, rather
//! than minutes into play. It is refused for the reasons the Refusal part of
//! the format spec lists, such as a required section the generator can't
//! use, for each material the binding of the game leaves unbound, and for
//! the reasons its [kind owners](#kind-owners) give. A file that needs a
//! newer format version is refused for that reason alone. Sections the
//! generator can't use and that aren't required are skipped.
//!
//! A refusal waits for the checks of the kind owners, so that it lists every
//! problem they find with the rest.
//!
//! A refused file is [`WorldFileState::Failed`], and a [`WorldFileError`]
//! carries its [`Refusal`]. Its chunks wait for data, so the world never
//! shows anything the file may not hold.
//!
//! # Reloading
//!
//! A world file can change while a world reads it, as when an editor writes
//! over it. [`WorldFile::reload`] reads the manifest again. The file also
//! reads its manifest about once a second while the `AssetServer` watches for
//! changes, or always after [`WorldFileGenerator::poll_manifest`] with
//! `true`. With `false`, the file never polls. A manifest whose bytes are
//! unchanged does nothing.
//!
//! A new manifest makes a new revision of the file, and the file loads it
//! beside the revision it has:
//!
//! 1. The old revision answers every chunk, in full, while the material
//!    table, the part indexes and the fill hints of the new one load. Pieces
//!    both revisions name are fetched once. The [kind owners](#kind-owners)
//!    judge the sections of the new revision, and check its unkeyed parts
//!    that changed. A part that didn't change, under the same material
//!    table, keeps its checked value.
//! 2. In one frame, the file then switches to the new revision. Its
//!    identity, materials, fields, sections and bounds all change at once,
//!    every kind owner installs it, and [`WorldFileReloaded`] arrives. The
//!    owners' invalidations join the file's own.
//! 3. The world regenerates only the chunks whose voxels or fill hints
//!    changed, or whose regions of columns did. Those of the precomputed
//!    columns an owner takes are compared by hash, though the section is
//!    derived. Each one that changed, came or went invalidates its columns
//!    at every height, in the frame of the swap, in each world whose owner
//!    takes the section, and those that didn't change keep their decoded
//!    copy. A resident file fetches the changed ones before it swaps. They keep their meshes until the new voxels are in, and the
//!    voxel edits of the game stay where they are. Regions are fetched again
//!    only for the chunks that changed.
//!
//! A new revision that can't be used, such as one that is refused or whose
//! part index is missing, leaves the old one answering. The file stays
//! ready, and one [`WorldFileError`] says why. A reload while the file still
//! loads its first revision, before any chunk was answered, loads the new
//! revision in its place, with no [`WorldFileReloaded`]. Its kind owners
//! judge, check and install it before it answers.
//!
//! A reload also gives the file a fresh start: files that failed for good
//! are fetched again, so after fixing a missing region, a game calls
//! [`WorldFile::reload`] to load it.
//!
//! The world file never uses the asset watcher of Bevy to learn of a new
//! revision, for three reasons:
//!
//! - A tool replaces the manifest by a rename, as the rules for writers
//!   require, and the watcher drops the event a rename makes.
//! - Only the file and embedded asset sources watch at all, so a world file
//!   served over the web would never reload.
//! - The watcher sees only files loaded as Bevy assets, and an asset loaded
//!   that way fetches a `.meta` file beside it.
//!
//! Polling reads one small file a second, from any asset source.
//!
//! # Writing and hosting a world file
//!
//! A tool that writes over a world file a game is reading, such as an editor
//! beside a running game, follows the rules for writers in
//! [`envelope.md`](https://github.com/splashdust/bevy_voxel_world/blob/main/docs/world-file-format/envelope.md#writing-a-world-file-the-editors-rules)
//! of the format spec. A game that reads the manifest then reads the old
//! revision or the new one, never a mix. A manifest written in place can be
//! read half-written, and the world file refuses such a manifest.
//!
//! Only `manifest.json` changes from one revision to the next, so a host can
//! serve everything under `objects/` with caching on forever. A client that
//! holds an older revision fetches only the objects it lacks. A host that
//! serves a world file to the web must serve `manifest.json` with caching
//! off, or the browser answers each poll with the manifest it read before,
//! and the file never reloads.
//!
//! # What a world file leaves to the game
//!
//! A world file holds voxels, materials, markers and data of the game, and
//! no setting of the world. Nothing in it changes what a
//! [`VoxelWorldConfig`] returns. A game that wants a setting to follow the
//! file works it out from the handle. For example, a lit world that wants a
//! sky ceiling at the top of the authored voxels returns a `Sky::Ceiling` at
//! the top of [`WorldFile::bounds`] from its config.
//!
//! # The grid of the world
//!
//! A world file can hold sections on several grids, but a world reads only
//! those on the grid of the world. A world asks its generator for chunks
//! without naming a grid, and the generator answers with the voxels on the
//! grid of the world. In the same way, these answer only for the grid of the
//! world:
//!
//! - [`WorldFile::bounds`];
//! - the marker searches of [`WorldFile`], and [`MarkersArrived`] and
//!   [`MarkersLeft`];
//! - the delivery of [`PartArrived`] and [`PartLeft`].
//!
//! [`WorldFile::sections`] lists the sections of every grid, and
//! [`WorldFile::read_part`] reads a part of any of them.
//!
//! # Multiplayer
//!
//! A world file works in a networked game with no networking of its own:
//!
//! - **Shipping.** A world file reaches the clients through an asset source
//!   of the game, like any other asset, so the game decides how it travels.
//!   Objects can be cached forever by name, and a client holding an older
//!   revision fetches only what it lacks.
//! - **The handshake** belongs to the game, through [`WorldFile::identity`]
//!   and [`WorldFile::reload`]. A server sends its identity at join, and the
//!   client compares it once its manifest is in, before
//!   [`WorldFileReady`]. After the server reloads, the game tells its
//!   clients, and each calls [`WorldFile::reload`]. A client a revision
//!   behind still applies every edit delta correctly, and shows the old
//!   generated voxels until it catches up. The crate never acts on a
//!   mismatch.
//! - **The binding** of [`WorldFileGenerator::new`] is a pure function of
//!   the material entry. Every world then gives a material the same index,
//!   and an edit delta, which carries material indices, means the same in
//!   every world.
//! - **A headless authority**, such as a server built with `minimal()`,
//!   holds the world file with [`WorldFileGenerator::resident`], so that
//!   lift, stamp and the check for dislodged fragments read authored voxels.
//! - **Edits sync as they do without a world file**, as the `edits` module
//!   describes. A world file adds only the comparison of identities to a
//!   join.
//!
//! # Material properties and fields
//!
//! The material table of a file can suggest a material look for each
//! material: its texture, from the images the file holds, its base colour,
//! its translucency, and the light it gives off. A world draws with the looks
//! of its config, so the suggestions change nothing until the game adopts
//! them, in one call:
//!
//! ```no_run
//! # use bevy::prelude::*;
//! # use bevy_voxel_world::prelude::*;
//! # #[derive(Resource, Clone, Default)]
//! # struct Keep;
//! # impl VoxelWorldConfig for Keep {
//! #     type MaterialIndex = u8;
//! #     type ChunkUserBundle = ();
//! # }
//! fn adopt(mut world: VoxelWorld<Keep>) {
//!     world.adopt_looks("levels/keep", UnnamedLook::default());
//! }
//! ```
//!
//! [`VoxelWorld::adopt_looks`](crate::prelude::VoxelWorld::adopt_looks) says
//! what the world then draws. The looks of the file replace those of the world,
//! so a material of a fallback that the file doesn't name draws in the unnamed
//! look the game passes. The looks reach the world through the world, since a
//! generator never carries material properties. Without adopting them, a game
//! can still copy the light a file suggests into its config: with light
//! propagation on, `emissive_materials` on [`BoundMaterials`] gives the
//! suggestions in the form a config returns them. A property the generator
//! can't read never refuses a file: it is ignored, or corrected, with a
//! warning.
//!
//! The manifest and each material can carry namespaced fields, such as
//! `"mygame:title"`, for the game. The generator keeps them and never reads
//! them, and [`WorldFile::field`] and [`WorldFileMaterial::field`] read them
//! through serde.
//!
//! # Built from public parts
//!
//! The world-file generator uses only what the generator of any game can reach:
//! the prelude, the public modules and the generator API. A game can build a
//! generator that loads its data in the same way.
//!
//! Only the wiring of its systems differs. A generator adds no systems, so a
//! game that loads its data adds the systems that do the work each frame with
//! a plugin of its own. With the `world_file` feature on,
//! [`VoxelWorldPlugin`](crate::prelude::VoxelWorldPlugin) adds the systems
//! that serve world files, and registers their messages, so that a game
//! needs no second plugin.

use std::path::{Component, PathBuf};

use bevy::asset::AssetPath;
use bevy::prelude::*;

use crate::prelude::{VoxelWorldConfig, VoxelWorldSet};

mod columns;
mod delivery;
mod error;
mod generator;
mod handle;
mod hints;
mod loader;
mod looks;
mod markers;
mod messages;
mod owners;
mod refusal;
mod reload;
mod voxels;

/// The one implementation of the format, which the module reads world files
/// through.
pub(crate) use bvw_world_file as format;

pub use columns::{EncodedColumns, RegionOfColumns, RegionsOfColumns};
pub use error::{
    ContentProblem, ContentReport, ObjectFailure, ObjectFailureReason, ReadPartError,
    WorldFileProblem,
};
/// One entry of the material table of a world file: the record of it in the
/// format crate, as read.
///
/// The binding of a [`WorldFileGenerator`] reads it to pick the material index
/// of the game for the entry. A binding binds by the
/// [`name`](WorldFileMaterial::name) or the [`id`](WorldFileMaterial::id) of
/// the entry, never by the fields of its material look, since a material look
/// can change between revisions of the file while the material stays the same.
pub use format::materials::MaterialEntry as WorldFileMaterial;
pub use format::part_index::{ColumnsKey, PartKey, RegionKey};
/// The planes of a region of columns, as `bvw_world_file` decodes them, and
/// the names and lists of planes they hold.
pub use format::precomputed_terrain::{
    column_planes::{BuiltInPlane, ColumnPlanes, PlaneName},
    CueReading, Plane, PlaneLists,
};
pub use format::refusal::SectionBlocker;
/// The hash of the content of a part of a world file, as stored: the object
/// hash of the format crate.
///
/// Two parts with the same hash hold the same bytes. It displays as 64
/// lowercase hex digits, as the world file writes it.
pub use format::ObjectHash as ContentHash;
/// The identity of a world file: the hash of its `manifest.json`, which is
/// the object hash that the format crate gives it.
///
/// The manifest names every other file of the world file by its hash, so
/// the identity covers every byte of the world file. It displays, parses
/// and serialises as 64 lowercase hex digits.
pub use format::ObjectHash as WorldFileIdentity;
/// The error of parsing a [`WorldFileIdentity`] from a string that isn't 64
/// lowercase hex digits.
pub use format::ParseHashError as ParseIdentityError;
pub use generator::WorldFileGenerator;
pub use handle::{
    BoundMaterials, SectionPart, WorldFile, WorldFileSection, WorldFileState, WorldFiles,
};
pub use markers::{MarkerLocation, WorldFileMarker};
pub use messages::{
    MarkersArrived, MarkersLeft, PartArrived, PartLeft, WorldFileError, WorldFileReady,
    WorldFileReloaded,
};
pub use owners::{KindOwner, OwnedSection, OwnedSections};
pub use refusal::{PrecomputedSection, PrecomputedState, Refusal, RefusalReason};
/// The `serde` the world-file types work with.
pub use serde;
/// The `serde_json` the world-file types work with.
pub use serde_json;

use loader::WorldFileRegistry;
pub(crate) use looks::AdoptedLooks;

/// Adds what world `C` needs to read world files: the systems that serve
/// the loaded files of its material index, once per app, and the order that
/// puts them after the systems of the world.
pub(crate) fn build<C: VoxelWorldConfig>(app: &mut App) {
    if app
        .get_added_plugins::<WorldFilesPlugin<C::MaterialIndex>>()
        .is_empty()
    {
        app.add_plugins(WorldFilesPlugin::<C::MaterialIndex>::default());
    }
    // A world passes its wanted list to its generator in its own set, so
    // serving after the set of every world fetches what each world wants in
    // the same frame. The `Update` systems of the game then see the messages
    // of this frame.
    app.configure_sets(PreUpdate, WorldFileSet.after(VoxelWorldSet::<C>::default()))
        .init_resource::<AdoptedLooks<C>>()
        .add_systems(
            PreUpdate,
            AdoptedLooks::<C>::follow
                .in_set(WorldFileSet)
                .after(WorldFileRegistry::<C::MaterialIndex>::serve),
        );
}

/// The systems that serve every loaded world file of material index `I`.
struct WorldFilesPlugin<I>(std::marker::PhantomData<I>);

impl<I> Default for WorldFilesPlugin<I> {
    fn default() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<I> Plugin for WorldFilesPlugin<I>
where
    I: Copy + Eq + std::hash::Hash + Send + Sync + 'static,
{
    fn build(&self, app: &mut App) {
        app.init_resource::<WorldFileRegistry<I>>()
            .add_message::<WorldFileReady>()
            .add_message::<WorldFileReloaded>()
            .add_message::<WorldFileError>()
            .add_message::<MarkersArrived>()
            .add_message::<MarkersLeft>()
            .add_message::<PartArrived>()
            .add_message::<PartLeft>()
            .add_systems(
                PreUpdate,
                WorldFileRegistry::<I>::serve.in_set(WorldFileSet),
            );
    }
}

/// The set of the systems that serve loaded world files, which runs after
/// the [`VoxelWorldSet`] of every world.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
struct WorldFileSet;

/// Returns the path of a world file as the registry keys it.
///
/// The path of a world file names a directory, so it has no label, and `./keep`
/// names the same file as `keep`.
///
/// # Panics
///
/// Panics on a path with a label, after a `#`.
fn world_file_path(path: impl Into<AssetPath<'static>>) -> AssetPath<'static> {
    let path = path.into();
    assert!(
        path.label().is_none(),
        "the world file path {path} has a label, after `#`, and a world file's path names \
         a directory"
    );
    let directory: PathBuf = path
        .path()
        .components()
        .filter(|component| !matches!(component, Component::CurDir))
        .collect();
    AssetPath::from_path_buf(directory).with_source(path.source().clone_owned())
}
