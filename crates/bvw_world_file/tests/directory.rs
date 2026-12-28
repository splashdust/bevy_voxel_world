//! Tests of the directory module, each over a directory of its own under
//! the temporary directory that Cargo gives integration tests.

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, SystemTime};

use bvw_world_file::builder::{self, WrittenFiles};
use bvw_world_file::directory::{
    ObjectWrite, ReadObjectError, ReplaceManifestError, StoredFile, StoredKind,
    WorldFileDirectory, temporary_path,
};
use bvw_world_file::fixtures::FIXTURES;
use bvw_world_file::manifest::Manifest;
use bvw_world_file::{ObjectHash, ObjectMismatch, ObjectRef};

const HOUR: Duration = Duration::from_secs(60 * 60);

/// Returns a fresh, empty directory for one test.
fn scratch_dir(test: &str) -> PathBuf {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "directory-{test}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Returns the content of the fixture `name`, built by the builder.
fn fixture_files(name: &str) -> WrittenFiles {
    let fixture = FIXTURES
        .iter()
        .find(|fixture| fixture.name == name)
        .unwrap();
    builder::build(&(fixture.content)())
}

/// Writes `files` through rules 1 and 2, over a manifest that names
/// `replaced`.
fn save(dir: &WorldFileDirectory, files: &WrittenFiles, replaced: &HashSet<String>) {
    for (path, bytes) in files {
        if path != "manifest.json" {
            dir.write_object(path, bytes, replaced).unwrap();
        }
    }
    dir.replace_manifest(&files["manifest.json"]).unwrap();
}

/// Returns the paths of the objects `files` holds.
fn object_paths(files: &WrittenFiles) -> HashSet<String> {
    files
        .keys()
        .filter(|path| *path != "manifest.json")
        .cloned()
        .collect()
}

/// Reads the world file in `dir` through the crate, checking that its
/// manifest is `files`' and parses, and reading every object of `files` by
/// its hash and size, which verifies it.
fn read_back(dir: &WorldFileDirectory, files: &WrittenFiles) {
    let manifest = dir.read_manifest().unwrap();
    assert_eq!(manifest, files["manifest.json"]);
    Manifest::parse(&manifest).unwrap();
    for (path, bytes) in files {
        if path != "manifest.json" {
            let object = ObjectRef {
                hash: ObjectHash::of(bytes),
                size: bytes.len() as u64,
            };
            assert_eq!(&dir.read_object(path, &object).unwrap(), bytes, "{path}");
        }
    }
}

/// Sets the modification time of every file under `dir` to `age` ago.
fn age_everything(dir: &Path, age: Duration) {
    for place in [dir.to_owned(), dir.join("objects")] {
        for file in std::fs::read_dir(place).unwrap() {
            let path = file.unwrap().path();
            if path.is_file() {
                age_file(&path, age);
            }
        }
    }
}

fn age_file(path: &Path, age: Duration) {
    File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(SystemTime::now() - age)
        .unwrap();
}

#[test]
fn a_written_world_file_reads_back_with_every_object_verified() {
    for name in ["coarse-voxels", "markers-streamed", "name-keyed"] {
        let root = scratch_dir(name);
        let dir = WorldFileDirectory::new(&root);
        let files = fixture_files(name);
        save(&dir, &files, &HashSet::new());

        read_back(&dir, &files);
        let listed: HashSet<String> = dir
            .list()
            .unwrap()
            .into_iter()
            .map(|stored| stored.path)
            .collect();
        assert_eq!(listed, object_paths(&files), "no temporary is left: {name}");
    }
}

#[test]
fn a_temporary_left_by_a_crash_is_never_read_and_is_swept_once_past_the_grace_period() {
    let root = scratch_dir("crash");
    let dir = WorldFileDirectory::new(&root);
    let files = fixture_files("materials");
    save(&dir, &files, &HashSet::new());

    // A crash in the next save, after part of an object and part of a
    // manifest were written under their temporaries.
    let next = fixture_files("paletted-deflate");
    let (object, bytes) = next
        .iter()
        .find(|(path, _)| *path != "manifest.json" && !files.contains_key(*path))
        .unwrap();
    let object_temporary = temporary_path(object);
    let manifest_temporary = temporary_path("manifest.json");
    for (temporary, bytes) in [
        (&object_temporary, &bytes[..bytes.len() / 2]),
        (&manifest_temporary, &next["manifest.json"][..10]),
    ] {
        std::fs::write(root.join(temporary), bytes).unwrap();
    }

    read_back(&dir, &files);
    let listed = ObjectRef {
        hash: ObjectHash::of(bytes),
        size: bytes.len() as u64,
    };
    assert!(matches!(
        dir.read_object(object, &listed),
        Err(ReadObjectError::Missing)
    ));

    let temporaries: Vec<StoredFile> = dir
        .list()
        .unwrap()
        .into_iter()
        .filter(|stored| stored.kind == StoredKind::Temporary)
        .collect();
    let mut paths: Vec<&str> = temporaries
        .iter()
        .map(|stored| stored.path.as_str())
        .collect();
    paths.sort();
    let mut expected = [object_temporary.as_str(), manifest_temporary.as_str()];
    expected.sort();
    assert_eq!(paths, expected);

    let collected = dir.collect(paths.iter().copied(), HOUR);
    assert_eq!(
        (collected.deleted, collected.kept.len()),
        (0, 2),
        "within the hour"
    );

    for path in &paths {
        age_file(&root.join(path), 2 * HOUR);
    }
    let collected = dir.collect(paths.iter().copied(), HOUR);
    assert_eq!((collected.deleted, collected.kept.len()), (2, 0));
    assert!(collected.failed.is_empty());
    assert_eq!(collected.bytes, (bytes.len() / 2 + 10) as u64);
    assert_eq!(dir.list().unwrap().len(), object_paths(&files).len());
    read_back(&dir, &files);
}

#[test]
fn an_orphan_rule_1_skipped_and_refreshed_survives_collecting_with_an_hours_grace() {
    let root = scratch_dir("orphan");
    let dir = WorldFileDirectory::new(&root);
    let first = fixture_files("paletted-none");
    let second = fixture_files("fill-hints");
    save(&dir, &first, &HashSet::new());
    save(&dir, &second, &object_paths(&first));
    age_everything(&root, 2 * HOUR);

    // An undo back to the first content saves it again. Its objects are
    // there already, orphaned by the second manifest.
    let mut refreshed = 0;
    for (path, bytes) in first.iter().filter(|(path, _)| *path != "manifest.json") {
        let write = dir
            .write_object(path, bytes, &object_paths(&second))
            .unwrap();
        if second.contains_key(path) {
            assert_eq!(write, ObjectWrite::Skipped, "{path}");
        } else {
            assert_eq!(write, ObjectWrite::Refreshed, "{path}");
            refreshed += 1;
        }
    }
    assert!(refreshed > 0);

    // Meanwhile, a collector that read the second manifest collects every
    // object it doesn't name.
    let stored = dir.list().unwrap();
    let orphans = stored
        .iter()
        .filter(|stored| !second.contains_key(&stored.path))
        .map(|stored| stored.path.as_str());
    let collected = dir.collect(orphans, HOUR);
    assert_eq!(collected.deleted, 0);
    assert_eq!(collected.kept.len(), refreshed);

    dir.replace_manifest(&first["manifest.json"]).unwrap();
    read_back(&dir, &first);
}

#[test]
fn collecting_with_no_grace_deletes_what_it_is_handed_and_says_how_much() {
    let root = scratch_dir("collect");
    let dir = WorldFileDirectory::new(&root);
    let first = fixture_files("paletted-none");
    let second = fixture_files("markers-unkeyed");
    save(&dir, &first, &HashSet::new());
    save(&dir, &second, &object_paths(&first));

    let orphans: Vec<StoredFile> = dir
        .list()
        .unwrap()
        .into_iter()
        .filter(|stored| !second.contains_key(&stored.path))
        .collect();
    assert!(
        orphans
            .iter()
            .all(|stored| stored.kind == StoredKind::Object)
    );
    let collected = dir.collect(
        orphans.iter().map(|stored| stored.path.as_str()).chain([
            "manifest.json",
            "../elsewhere.tmp",
            "objects/sub/x.bin",
        ]),
        Duration::ZERO,
    );
    assert_eq!(collected.deleted, orphans.len());
    assert_eq!(
        collected.bytes,
        orphans.iter().map(|stored| stored.size).sum::<u64>()
    );
    assert_eq!(
        collected.failed.len(),
        3,
        "never the manifest, nor elsewhere"
    );
    let left: HashSet<String> = dir.list().unwrap().into_iter().map(|s| s.path).collect();
    assert_eq!(left, object_paths(&second));
    read_back(&dir, &second);
}

#[test]
fn reading_an_object_tells_missing_from_mismatched_from_other_io_errors() {
    let root = scratch_dir("read");
    let dir = WorldFileDirectory::new(&root);
    let files = fixture_files("materials");
    save(&dir, &files, &HashSet::new());
    let (path, bytes) = files
        .iter()
        .find(|(path, _)| *path != "manifest.json")
        .unwrap();
    let object = ObjectRef {
        hash: ObjectHash::of(bytes),
        size: bytes.len() as u64,
    };

    let other = ObjectRef {
        hash: ObjectHash::of(b"other"),
        size: 5,
    };
    assert!(matches!(
        dir.read_object(&other.part_path(), &other),
        Err(ReadObjectError::Missing)
    ));
    let longer = ObjectRef {
        size: object.size + 1,
        ..object
    };
    assert!(matches!(
        dir.read_object(path, &longer),
        Err(ReadObjectError::Mismatch(ObjectMismatch::Size { .. }))
    ));
    let rehashed = ObjectRef {
        hash: other.hash,
        ..object
    };
    assert!(matches!(
        dir.read_object(path, &rehashed),
        Err(ReadObjectError::Mismatch(ObjectMismatch::Hash { .. }))
    ));

    // A directory where the object should be is neither missing nor
    // mismatched.
    std::fs::create_dir(root.join(other.index_path())).unwrap();
    assert!(matches!(
        dir.read_object(&other.index_path(), &other),
        Err(ReadObjectError::Io(_))
    ));

    // A path that isn't that of an object in `objects/` never names one, so it
    // isn't an IO error that may pass.
    for path in [
        "manifest.json",
        "objects/../manifest.json",
        "objects/a.bin.1.tmp",
    ] {
        assert!(
            matches!(
                dir.read_object(path, &object),
                Err(ReadObjectError::NotAnObjectPath(_))
            ),
            "{path}"
        );
    }
}

#[test]
fn every_temporary_is_named_apart_beside_the_file_it_replaces() {
    let first = temporary_path("objects/abc.bin");
    let second = temporary_path("objects/abc.bin");
    assert_ne!(first, second);
    for temporary in [&first, &second] {
        assert!(temporary.starts_with("objects/abc.bin."), "{temporary}");
        assert!(temporary.ends_with(".tmp"), "{temporary}");
        assert!(!temporary["objects/".len()..].contains('/'), "{temporary}");
    }
    let manifest = temporary_path("manifest.json");
    assert!(!manifest.contains('/') && manifest.ends_with(".tmp"));
}

#[cfg(unix)]
#[test]
fn a_manifest_that_fails_before_its_rename_leaves_the_old_one() {
    use std::os::unix::fs::PermissionsExt;

    let root = scratch_dir("unwritable");
    let dir = WorldFileDirectory::new(&root);
    let files = fixture_files("materials");
    save(&dir, &files, &HashSet::new());

    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o555)).unwrap();
    let replaced = dir.replace_manifest(b"{}");
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
    // Root can write to a read-only directory, so there's nothing to check.
    if replaced.is_ok() {
        return;
    }
    assert!(matches!(
        replaced,
        Err(ReplaceManifestError::NotReplaced(_))
    ));
    read_back(&dir, &files);
    assert!(
        dir.list()
            .unwrap()
            .iter()
            .all(|stored| stored.kind == StoredKind::Object)
    );
}

#[test]
fn collecting_leaves_an_old_object_locked_for_refresh() {
    let root = scratch_dir("locked");
    let dir = WorldFileDirectory::new(&root);
    let bytes = b"orphan";
    let object = ObjectRef {
        hash: ObjectHash::of(bytes),
        size: bytes.len() as u64,
    };
    let path = object.part_path();
    dir.write_object(&path, bytes, &HashSet::new()).unwrap();
    age_file(&root.join(&path), 2 * HOUR);

    let writer = File::options().write(true).open(root.join(&path)).unwrap();
    writer.lock().unwrap();
    let collected = dir.collect([path.as_str()], HOUR);
    assert_eq!(collected.kept, std::slice::from_ref(&path));
    assert_eq!(collected.deleted, 0);
    writer.set_modified(SystemTime::now()).unwrap();
    drop(writer);
    assert_eq!(dir.collect([path.as_str()], HOUR).deleted, 0);
    assert_eq!(dir.read_object(&path, &object).unwrap(), bytes);
}
