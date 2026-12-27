//! Tests of a world adopting the material looks of a world file
//!
//! Each test serves the `material-looks` fixture, or a revision built from
//! its content, as `bvw-test://keep`, to a world that adopts its looks with
//! `VoxelWorld::adopt_looks`, or to one that doesn't. It observes the set of
//! material looks the world took, the reads the source counted, and the
//! voxel ranges a reload invalidated.

use super::super::scripted_source::ReadFailure;
use super::reload::Recorded;
use super::*;
use crate::material_looks::WorldLooks;
use crate::material_table::WorldMaterials;
use crate::translucency::{BackFaces, InnerFaces};
use crate::world_file::format::builder::WrittenFiles;
use crate::world_file::format::images::decode_png;
use crate::world_file::WorldFile;

/// The index of each material of the fixture, bound by name.
const STONE_LOOK: u8 = 1;
const GRASS_LOOK: u8 = 2;
const LEAVES_LOOK: u8 = 3;
const GLASS_LOOK: u8 = 4;
const STAINED_LOOK: u8 = 5;

/// The look of every index the looks of the file don't name, in these tests.
fn magenta() -> UnnamedLook {
    UnnamedLook {
        color: LinearRgba::new(1.0, 0.0, 1.0, 1.0),
        ..default()
    }
}

/// Binds the materials of `material-looks` by name, and every other name
/// to stone.
fn bind_looks(material: &WorldFileMaterial) -> Option<u8> {
    Some(match material.name() {
        "grass" => GRASS_LOOK,
        "leaves" => LEAVES_LOOK,
        "glass" => GLASS_LOOK,
        "stained glass" => STAINED_LOOK,
        _ => STONE_LOOK,
    })
}

/// A world over `bvw-test://keep` that binds with [`bind_looks`], and keeps
/// the voxel ranges its generator reports.
#[derive(Resource, Clone, Default)]
struct LooksWorld {
    ranges: Arc<Mutex<Vec<VoxelRange>>>,
}

impl VoxelWorldConfig for LooksWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        Recorded {
            generator: WorldFileGenerator::new("bvw-test://keep", bind_looks),
            ranges: self.ranges.clone(),
        }
    }
}

/// [`LooksWorld`], as a second world on the same file.
#[derive(Resource, Clone, Default)]
struct OtherWorld;

impl VoxelWorldConfig for OtherWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        WorldFileGenerator::new("bvw-test://keep", bind_looks)
    }
}

/// Returns the content of the `material-looks` fixture.
fn looks_content() -> WorldFileContent {
    let fixture = FIXTURES
        .iter()
        .find(|fixture| fixture.name == "material-looks")
        .unwrap();
    (fixture.content)()
}

/// Returns an app of [`LooksWorld`] reading `files`, which adopts their
/// looks from startup when `adopt` is set.
fn looks_app(files: WrittenFiles, adopt: bool) -> (App, ScriptedSource) {
    let (mut app, source) = app_serving::<LooksWorld, _>(files);
    if adopt {
        app.add_systems(Startup, |mut world: VoxelWorld<LooksWorld>| {
            world.adopt_looks("bvw-test://keep", magenta());
        });
    }
    (app, source)
}

/// Returns the set of material looks the world of `C` took last, if any.
fn taken<C: VoxelWorldConfig>(app: &App) -> Option<Arc<WorldLooks<C::MaterialIndex>>> {
    app.world().resource::<WorldMaterials<C>>().looks.clone()
}

/// Runs `app` until the world of `C` took a set of material looks for
/// which `done` holds.
fn until_taken<C: VoxelWorldConfig>(
    app: &mut App,
    what: &str,
    done: impl Fn(&WorldLooks<C::MaterialIndex>) -> bool,
) {
    update_until(app, what, |app| {
        taken::<C>(app).is_some_and(|looks| done(&looks))
    });
}

/// Returns the image the fixture names `name`, as a set holds it.
fn fixture_image(name: &str) -> LookImage {
    let images = looks_content().images.unwrap();
    let (_, bytes) = images.iter().find(|(image, _)| image == name).unwrap();
    let image = decode_png(name, bytes, 1 << 20).unwrap();
    LookImage::from_rgba8(image.width(), image.height(), image.into_texels()).unwrap()
}

/// Returns the paths, under the source, of the image parts of `files`.
fn image_parts(files: &WrittenFiles) -> Vec<String> {
    let manifest = format::manifest::Manifest::parse(&files["manifest.json"]).unwrap();
    let section = format::images::used_section(&manifest).unwrap().unwrap();
    let format::manifest::SectionContent::Keyed { index, .. } = section.content() else {
        panic!("the images are keyed by name");
    };
    let index =
        format::part_index::NameIndex::parse(&files[&index.index_path()]).unwrap();
    index
        .parts()
        .map(|(_, part)| format!("keep/{}", part.part_path()))
        .collect()
}

/// Returns the path, under the source, of the image part of `files` named
/// `name`.
fn image_part(files: &WrittenFiles, name: &str) -> String {
    let manifest = format::manifest::Manifest::parse(&files["manifest.json"]).unwrap();
    let section = format::images::used_section(&manifest).unwrap().unwrap();
    let format::manifest::SectionContent::Keyed { index, .. } = section.content() else {
        panic!("the images are keyed by name");
    };
    let index =
        format::part_index::NameIndex::parse(&files[&index.index_path()]).unwrap();
    let (_, part) = index.parts().find(|(key, _)| *key == name).unwrap();
    format!("keep/{}", part.part_path())
}

fn keep_file(app: &mut App) -> WorldFile<u8> {
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| files.get("bvw-test://keep").unwrap())
        .unwrap()
}

#[test]
fn a_world_that_adopts_looks_takes_the_files_looks_once_its_images_are_in() {
    let (mut app, _) = looks_app(read_fixture("material-looks"), true);
    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
    let looks = taken::<LooksWorld>(&app).unwrap();
    let set = &looks.set;

    assert_eq!(*set.unnamed(), magenta());
    let order: Vec<u8> = set.iter().map(|(index, _)| index).collect();
    assert_eq!(
        order,
        [
            STONE_LOOK,
            GRASS_LOOK,
            LEAVES_LOOK,
            GLASS_LOOK,
            STAINED_LOOK
        ],
        "the looks, by material ID"
    );

    let stone = set.get(STONE_LOOK).unwrap();
    assert_eq!(
        *stone,
        MaterialLook {
            color: LinearRgba::new(0.5, 0.5, 0.5, 1.0),
            ..default()
        }
    );

    let (grass, dirt, leaves) = (
        fixture_image("grass.png"),
        fixture_image("dirt.png"),
        fixture_image("leaves.png"),
    );
    assert_eq!(
        set.get(GRASS_LOOK).unwrap().texture,
        FaceImages {
            top: Some(grass.id()),
            sides: Some(dirt.id()),
            bottom: Some(dirt.id()),
        }
    );
    for image in [&grass, &dirt, &leaves] {
        let held = set.image(image.id()).expect("the set holds every image");
        assert_eq!(held.texels(), image.texels());
    }

    let leaves_look = set.get(LEAVES_LOOK).unwrap();
    assert_eq!(leaves_look.texture, FaceImages::all(leaves.id()));
    assert_eq!(leaves_look.color, LinearRgba::new(0.6, 0.9, 0.5, 1.0));
    assert_eq!(
        leaves_look.translucency,
        Some(Translucency::cutout().with_light_filter(LightFilter::dim(1.0)))
    );

    let glass = set.get(GLASS_LOOK).unwrap();
    assert_eq!(glass.color, LinearRgba::new(0.8, 0.9, 1.0, 0.25));
    assert_eq!(
        glass.translucency,
        Some(
            Translucency::blended()
                .with_back_faces(BackFaces::Hidden)
                .with_inner_faces(InnerFaces::Hidden)
                .with_light_filter(
                    LightFilter::dim(0.0).with_color(LinearRgba::rgb(0.8, 0.9, 1.0))
                )
        )
    );

    let stained = set.get(STAINED_LOOK).unwrap();
    assert_eq!(stained.color, LinearRgba::new(1.0, 0.2, 0.2, 0.8));
    assert_eq!(stained.translucency, Some(Translucency::multiplied()));
    assert_eq!(stained.emission, 6.0);
    assert_eq!(stained.light_color, LinearRgba::rgb(1.0, 0.2, 0.2));
}

/// Builds a revision of the `material-looks` content, with a grass floor
/// below y = 8 in the region at the origin, after `edit` changes it.
fn revision(edit: impl FnOnce(&mut WorldFileContent)) -> WrittenFiles {
    let mut content = looks_content();
    content.voxels = Some(VoxelsContent {
        compression: Compression::Deflate,
        regions: vec![IVec3::ZERO],
        voxel: Box::new(|position| match position.y < 8 {
            true => PaletteEntry::Material(1),
            false => PaletteEntry::Air,
        }),
    });
    edit(&mut content);
    builder::build(&content)
}

/// Sets the field `key` of the material entry `id` in `content`.
fn set_field(content: &mut WorldFileContent, id: u32, key: &'static str, value: Value) {
    let fields = match content.material_fields.iter_mut().find(|(at, _)| *at == id) {
        Some((_, fields)) => fields,
        None => {
            content.material_fields.push((id, Vec::new()));
            &mut content.material_fields.last_mut().unwrap().1
        }
    };
    fields.retain(|(field, _)| *field != key);
    fields.push((key, value));
}

#[test]
fn a_world_that_doesnt_adopt_looks_keeps_its_own_and_fetches_no_image() {
    let files = read_fixture("material-looks");
    let parts = image_parts(&files);
    let (mut app, source) = looks_app(files, false);
    let seen = record_ready(&mut app);
    update_until(&mut app, "the world file to be ready", |_| {
        !seen.lock().unwrap().is_empty()
    });
    for _ in 0..20 {
        app.update();
    }
    assert!(taken::<LooksWorld>(&app).is_none(), "the world took a set");
    assert_eq!(parts.len(), 3);
    for part in parts {
        assert_eq!(source.reads(&part), 0, "the reads of {part}");
    }
}

#[test]
fn only_the_world_that_adopts_looks_takes_them_and_each_image_is_read_once() {
    let files = read_fixture("material-looks");
    let parts = image_parts(&files);
    let (mut app, source) = looks_app(files, true);
    app.add_plugins(VoxelWorldPlugin::<OtherWorld>::minimal());
    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
    for _ in 0..20 {
        app.update();
    }
    assert!(
        taken::<OtherWorld>(&app).is_none(),
        "the other world took a set"
    );
    for part in parts {
        assert_eq!(source.reads(&part), 1, "the reads of {part}");
    }
}

#[test]
fn the_world_keeps_its_looks_until_every_image_is_in() {
    let files = read_fixture("material-looks");
    let parts = image_parts(&files);
    let (mut app, source) = looks_app(files, true);
    source.hold(&parts[0]);
    update_until(&mut app, "the held image to be asked for", |_| {
        source.held_reads() > 0
    });
    for _ in 0..20 {
        app.update();
    }
    assert!(
        taken::<LooksWorld>(&app).is_none(),
        "the world took a set early"
    );
    source.release(&parts[0]);
    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
}

#[test]
fn an_image_that_fails_for_good_or_is_missing_draws_untextured_and_holds_nothing_back() {
    let files = revision(|content| {
        set_field(
            content,
            0,
            "texture",
            serde_json::json!({ "all": "nowhere.png" }),
        );
    });
    let manifest = format::manifest::Manifest::parse(&files["manifest.json"]).unwrap();
    let section = format::images::used_section(&manifest).unwrap().unwrap();
    let format::manifest::SectionContent::Keyed { index, .. } = section.content() else {
        panic!("the images are keyed by name");
    };
    let index =
        format::part_index::NameIndex::parse(&files[&index.index_path()]).unwrap();
    let (_, grass) = index
        .parts()
        .find(|(name, _)| *name == "grass.png")
        .unwrap();
    let grass = format!("keep/{}", grass.part_path());
    let (mut app, source) = looks_app(files, true);
    source.fail(&grass, ReadFailure::NotFound);

    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
    let looks = taken::<LooksWorld>(&app).unwrap();
    let dirt = fixture_image("dirt.png");
    assert_eq!(
        looks.set.get(GRASS_LOOK).unwrap().texture,
        FaceImages {
            top: None,
            sides: Some(dirt.id()),
            bottom: Some(dirt.id()),
        },
        "grass's top, whose image failed, draws untextured"
    );
    assert_eq!(
        looks.set.get(STONE_LOOK).unwrap().texture,
        FaceImages::NONE,
        "stone's image is missing"
    );
}

#[test]
fn entries_bound_to_one_index_take_the_look_of_the_lowest_material_id() {
    // Glass (ID 3) and stained glass (ID 4) both bind to the index of stone,
    // and stone (ID 0) gives it its look.
    #[derive(Resource, Clone, Default)]
    struct Merged;

    impl VoxelWorldConfig for Merged {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();

        fn generator(&self) -> impl VoxelWorldGenerator<u8> {
            WorldFileGenerator::new("bvw-test://keep", |material| {
                Some(match material.name() {
                    "grass" => GRASS_LOOK,
                    "leaves" => LEAVES_LOOK,
                    _ => STONE_LOOK,
                })
            })
        }
    }

    let (mut app, _) = app_serving::<Merged, _>(read_fixture("material-looks"));
    app.add_systems(Startup, |mut world: VoxelWorld<Merged>| {
        world.adopt_looks("bvw-test://keep", magenta());
    });
    until_taken::<Merged>(&mut app, "the file's looks", |_| true);
    let looks = taken::<Merged>(&app).unwrap();
    let order: Vec<u8> = looks.set.iter().map(|(index, _)| index).collect();
    assert_eq!(order, [STONE_LOOK, GRASS_LOOK, LEAVES_LOOK]);
    assert_eq!(
        *looks.set.get(STONE_LOOK).unwrap(),
        MaterialLook {
            color: LinearRgba::new(0.5, 0.5, 0.5, 1.0),
            ..default()
        }
    );
}

#[test]
fn entries_bound_to_one_index_log_one_warning_naming_them_even_when_their_looks_agree() {
    // Glass (ID 3) binds to the index of stone (ID 0), and stone suggests the
    // look glass does.
    #[derive(Resource, Clone, Default)]
    struct Agreeing;

    impl VoxelWorldConfig for Agreeing {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();

        fn generator(&self) -> impl VoxelWorldGenerator<u8> {
            WorldFileGenerator::new("bvw-test://agreeing", |material| {
                match material.name() {
                    "glass" => Some(STONE_LOOK),
                    _ => bind_looks(material),
                }
            })
        }
    }

    crate::test::warnings::warnings();
    let files = revision(|content| {
        set_field(
            content,
            0,
            "base_color",
            serde_json::json!([0.8, 0.9, 1.0, 0.25]),
        );
        let glass = content
            .material_fields
            .iter()
            .find(|(id, _)| *id == 3)
            .unwrap()
            .1
            .clone();
        for (key, value) in glass {
            set_field(content, 0, key, value);
        }
    });
    let source = ScriptedSource::default();
    source.insert_world_file("agreeing", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<Agreeing>::minimal(),
    ))
    .add_systems(Startup, spawn_camera::<Agreeing>)
    .add_systems(Startup, |mut world: VoxelWorld<Agreeing>| {
        world.adopt_looks("bvw-test://agreeing", magenta());
    });
    until_taken::<Agreeing>(&mut app, "the file's looks", |_| true);

    let warned: Vec<String> = crate::test::warnings::warnings()
        .lock()
        .unwrap()
        .iter()
        .filter(|message| message.contains("bvw-test://agreeing"))
        .cloned()
        .collect();
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(
        warned[0].contains("\"glass\" (ID 3)") && warned[0].contains("\"stone\" (ID 0)"),
        "{warned:?}"
    );
}

#[test]
fn a_reload_that_changes_a_look_gives_the_world_the_new_looks_and_invalidates_nothing() {
    let (mut app, source) = looks_app(revision(|_| {}), true);
    until_ready::<LooksWorld>(&mut app, &[IVec3::ZERO]);
    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
    let first = taken::<LooksWorld>(&app).unwrap();
    let files = revision(|content| {
        set_field(
            content,
            0,
            "base_color",
            serde_json::json!([0.25, 0.5, 1.0]),
        );
    });
    let parts = image_parts(&files);
    source.insert_world_file("keep", files);
    keep_file(&mut app).reload();
    until_taken::<LooksWorld>(&mut app, "the new revision's looks", |looks| {
        looks.set.get(STONE_LOOK).unwrap().color == LinearRgba::new(0.25, 0.5, 1.0, 1.0)
    });
    let looks = taken::<LooksWorld>(&app).unwrap();
    for (index, look) in first.set.iter().filter(|(index, _)| *index != STONE_LOOK) {
        assert_eq!(looks.set.get(index), Some(look), "the look of {index}");
    }
    let ranges = app
        .world()
        .resource::<LooksWorld>()
        .ranges
        .lock()
        .unwrap()
        .clone();
    assert_eq!(ranges, [], "the reload invalidated voxels");
    for part in parts {
        assert_eq!(source.reads(&part), 1, "the reads of {part}");
    }
}

#[test]
fn an_image_no_texture_names_any_more_is_let_go_and_read_again_once_named_again() {
    let first = revision(|_| {});
    let leaves_part = image_part(&first, "leaves.png");
    let (mut app, source) = looks_app(first, true);
    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
    let (leaves, dirt) = (fixture_image("leaves.png"), fixture_image("dirt.png"));
    assert_eq!(source.reads(&leaves_part), 1);

    // Leaves take the image of dirt, so no texture names the image of leaves.
    source.insert_world_file(
        "keep",
        revision(|content| {
            set_field(
                content,
                2,
                "texture",
                serde_json::json!({ "all": "dirt.png" }),
            );
        }),
    );
    keep_file(&mut app).reload();
    until_taken::<LooksWorld>(&mut app, "leaves textured with dirt", |looks| {
        looks.set.get(LEAVES_LOOK).unwrap().texture == FaceImages::all(dirt.id())
    });
    let looks = taken::<LooksWorld>(&app).unwrap();
    assert!(looks.set.image(leaves.id()).is_none());

    // Named again, the image is read again, since the file let it go.
    source.insert_world_file("keep", revision(|_| {}));
    keep_file(&mut app).reload();
    until_taken::<LooksWorld>(&mut app, "leaves textured again", |looks| {
        looks.set.get(LEAVES_LOOK).unwrap().texture == FaceImages::all(leaves.id())
    });
    assert_eq!(source.reads(&leaves_part), 2);
}

/// A restored image or its index can complete the looks without a change
/// to the manifest. The world keeps the usable faces until then.
fn retry_grass_texture(files: WrittenFiles, missing: &str) {
    let (mut app, source) = looks_app(files, true);
    source.fail(missing, ReadFailure::NotFound);
    until_taken::<LooksWorld>(&mut app, "the file's looks", |_| true);
    let first = taken::<LooksWorld>(&app).unwrap();
    assert_eq!(first.set.get(GRASS_LOOK).unwrap().texture.top, None);

    source.stop_failing(missing);
    keep_file(&mut app).reload();
    let grass = fixture_image("grass.png").id();
    until_taken::<LooksWorld>(&mut app, "the restored grass texture", |looks| {
        looks.set.get(GRASS_LOOK).unwrap().texture.top == Some(grass)
    });
    assert_eq!(source.reads(missing), 2);
}

#[test]
fn a_reload_retries_a_missing_texture_of_adopted_looks() {
    let files = read_fixture("material-looks");
    let grass = image_part(&files, "grass.png");
    retry_grass_texture(files, &grass);
}

#[test]
fn a_reload_retries_a_missing_image_index_of_adopted_looks() {
    let files = read_fixture("material-looks");
    let manifest = format::manifest::Manifest::parse(&files["manifest.json"]).unwrap();
    let section = format::images::used_section(&manifest).unwrap().unwrap();
    let format::manifest::SectionContent::Keyed { index, .. } = section.content() else {
        panic!("the images are keyed by name");
    };
    retry_grass_texture(files, &format!("keep/{}", index.index_path()));
}
