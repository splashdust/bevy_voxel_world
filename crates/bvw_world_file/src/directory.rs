//! The directory of a world file on disk
//!
//! This module reads, writes, lists and deletes the files of a world file
//! through [`WorldFileDirectory`], which works over `std::fs`,
//! synchronously. It follows the
//! [rules for editors](https://github.com/splashdust/bevy_voxel_world/blob/main/docs/world-file-format/envelope.md#writing-a-world-file-the-editors-rules)
//! 1 to 3, so that a crash or a power cut never leaves a game a world file
//! it can't read. What a save writes, and what collecting keeps, are for
//! its caller to decide.
//!
//! A save writes each object with [`write_object`], then the manifest with
//! [`replace_manifest`]:
//!
//! - an object goes under a [temporary](temporary_path) in `objects/`, is
//!   synced and is renamed into place, unless its name is there already;
//! - an object it skips, which the manifest about to be replaced doesn't
//!   name, has its modification time refreshed, so that a collector keeps
//!   it;
//! - the manifest goes under a temporary beside `manifest.json`, after
//!   `objects/` is synced, is synced itself, and is renamed over
//!   `manifest.json`, after which the directory of the world file is
//!   synced.
//!
//! Collecting [`list`]s every object and temporary, and the caller hands
//! back those to [`collect`], which keeps any modified within the grace
//! period it's given. Writers and collectors coordinate through exclusive
//! file locks. While a writer refreshes an object, a collector leaves it
//! alone. An editor sharing a directory with other processes needs a file
//! system that supports these locks.
//!
//! Every file is named by its path relative to the directory of the world
//! file, as [`ObjectRef::part_path`](crate::ObjectRef::part_path) and
//! [`ObjectRef::index_path`](crate::ObjectRef::index_path) give it, such as
//! `objects/<hex>.bin`.
//!
//! # Directories are synced on Unix only
//!
//! Syncing a directory means opening it as a file, which `std` can do on
//! Unix but not on Windows, where `File::open` fails on a directory. So on
//! Windows the module syncs files but not directories, and a power cut just
//! after a save may lose a rename that the save reported done. A crash of the
//! editor alone loses nothing, since the operating system still holds the
//! rename.
//!
//! [`write_object`]: WorldFileDirectory::write_object
//! [`replace_manifest`]: WorldFileDirectory::replace_manifest
//! [`list`]: WorldFileDirectory::list
//! [`collect`]: WorldFileDirectory::collect

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, TryLockError};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use crate::{ObjectMismatch, ObjectRef};

/// The path of the manifest, relative to the directory of the world file.
pub const MANIFEST_PATH: &str = "manifest.json";

/// The directory that holds `objects/`, relative to the directory of the
/// world file.
const OBJECTS: &str = "objects";

/// The ending of the name of every temporary.
const TEMPORARY_ENDING: &str = ".tmp";

/// Returns the path of a new temporary for the file at `path`, relative to
/// the directory of the world file: `path` followed by a part unique to
/// this writer and `.tmp`, as the format pages name a temporary. It sits in
/// the same directory as `path`, so `objects/<hex>.bin` gives a temporary in
/// `objects/` and `manifest.json` one beside the manifest.
///
/// Every call gives a new name, so two writers, or two writes of one
/// writer, never share a temporary. A writer that puts any other file in
/// the directory of a world file, such as a probe of whether it can write,
/// names it with this function, so that collecting sweeps one a crash
/// leaves behind.
pub fn temporary_path(path: &str) -> String {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let mut unique = RandomState::new().build_hasher();
    unique.write_u32(std::process::id());
    unique.write_u64(WRITES.fetch_add(1, Ordering::Relaxed));
    if let Ok(now) = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) {
        unique.write_u128(now.as_nanos());
    }
    format!("{path}.{:016x}{TEMPORARY_ENDING}", unique.finish())
}

/// The directory of a world file, the one holding `manifest.json` and
/// `objects/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldFileDirectory {
    root: PathBuf,
}

/// What [`WorldFileDirectory::write_object`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectWrite {
    /// The object wasn't in `objects/`, and is now.
    Written,
    /// The object was in `objects/` already, and the manifest about to be
    /// replaced names it.
    Skipped,
    /// The object was in `objects/` already, and the manifest about to be
    /// replaced doesn't name it, so its modification time was refreshed.
    Refreshed,
}

/// A file [`WorldFileDirectory::list`] found, for collecting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredFile {
    /// The path of the file, relative to the directory of the world file.
    pub path: String,
    pub kind: StoredKind,
    /// The size of the file in bytes.
    pub size: u64,
    /// When the file was last modified, as the file system says.
    pub modified: SystemTime,
}

/// Whether a [`StoredFile`] is an object or a temporary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoredKind {
    /// A file in `objects/` that isn't a temporary.
    Object,
    /// A file whose name ends in `.tmp`, in `objects/` or beside
    /// `manifest.json`.
    Temporary,
}

/// What [`WorldFileDirectory::collect`] did.
#[derive(Debug, Default)]
pub struct Collected {
    /// How many files it deleted.
    pub deleted: usize,
    /// How many bytes the deleted files held.
    pub bytes: u64,
    /// The paths kept because they were recently modified or locked for a write.
    pub kept: Vec<String>,
    /// The files it couldn't delete. A file already gone is neither deleted
    /// nor failed.
    pub failed: Vec<IoFailure>,
}

/// A step of reading or writing the directory of a world file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    /// Making `objects/`.
    CreateDirectory,
    Read,
    /// Writing a temporary.
    Write,
    /// Syncing a temporary.
    Sync,
    /// Renaming a temporary into place.
    Rename,
    /// Refreshing the modification time of a skipped object.
    Refresh,
    /// Syncing `objects/` or the directory of the world file.
    SyncDirectory,
    List,
    Delete,
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CreateDirectory => "making the directory",
            Self::Read => "reading",
            Self::Write => "writing",
            Self::Sync => "syncing",
            Self::Rename => "renaming into place",
            Self::Refresh => "refreshing the modification time of",
            Self::SyncDirectory => "syncing the directory",
            Self::List => "listing",
            Self::Delete => "deleting",
        })
    }
}

/// An IO error, with the step and the path it happened at.
#[derive(Debug)]
pub struct IoFailure {
    pub step: Step,
    /// The full path of the file or directory.
    pub path: PathBuf,
    pub error: io::Error,
}

impl fmt::Display for IoFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Failed {} {}: {}",
            self.step,
            self.path.display(),
            self.error
        )
    }
}

impl std::error::Error for IoFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// Why [`WorldFileDirectory::read_object`] gave no object.
#[derive(Debug)]
pub enum ReadObjectError {
    /// The object isn't in `objects/`.
    Missing,
    /// The bytes of the object don't match the size or hash that name it.
    Mismatch(ObjectMismatch),
    /// The path isn't that of an object in `objects/`, such as
    /// `objects/<hex>.bin`, so no read of it can succeed.
    NotAnObjectPath(String),
    /// Any other IO error, which may pass, so a caller retries the read
    /// rather than count the object as failed.
    Io(IoFailure),
}

impl fmt::Display for ReadObjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("The object isn't in the world file's objects"),
            Self::Mismatch(mismatch) => mismatch.fmt(f),
            Self::NotAnObjectPath(path) => {
                write!(f, "{path:?} isn't the path of an object in `objects/`")
            }
            Self::Io(failure) => failure.fmt(f),
        }
    }
}

impl std::error::Error for ReadObjectError {}

/// Why [`WorldFileDirectory::replace_manifest`] didn't finish.
#[derive(Debug)]
pub enum ReplaceManifestError {
    /// It failed before the rename, so `manifest.json` is as it was.
    NotReplaced(IoFailure),
    /// The new manifest was renamed into place, but syncing the directory of
    /// the world file after it failed. The manifest counts as replaced,
    /// though a power cut may yet lose the rename.
    RootNotSynced(IoFailure),
}

impl fmt::Display for ReplaceManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotReplaced(failure) => failure.fmt(f),
            Self::RootNotSynced(failure) => write!(
                f,
                "The manifest was replaced, but may not survive a power cut. {failure}"
            ),
        }
    }
}

impl std::error::Error for ReplaceManifestError {}

impl WorldFileDirectory {
    /// The world file whose directory is `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The directory of the world file.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Reads the bytes of `manifest.json`.
    pub fn read_manifest(&self) -> Result<Vec<u8>, IoFailure> {
        let path = self.root.join(MANIFEST_PATH);
        fs::read(&path).map_err(|error| failure(Step::Read, &path, error))
    }

    /// Reads the object at `path`, such as `objects/<hex>.bin`, and checks
    /// it against `object`, the hash and size that name it.
    pub fn read_object(
        &self,
        path: &str,
        object: &ObjectRef,
    ) -> Result<Vec<u8>, ReadObjectError> {
        let full = self
            .object_path(path)
            .map_err(|_| ReadObjectError::NotAnObjectPath(path.to_owned()))?;
        let bytes = match fs::read(&full) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(ReadObjectError::Missing);
            }
            Err(error) => {
                return Err(ReadObjectError::Io(failure(Step::Read, &full, error)));
            }
        };
        object.verify(&bytes).map_err(ReadObjectError::Mismatch)?;
        Ok(bytes)
    }

    /// Writes `bytes` as the object at `path`, such as `objects/<hex>.bin`,
    /// unless `objects/` holds it already, by rule 1 for editors. It writes
    /// them under a temporary, syncs it and renames it into place, making
    /// `objects/` if there's none.
    ///
    /// `replaced` holds the paths of the objects that the manifest about to
    /// be replaced names, as a set of [`ObjectRef::part_path`] and
    /// [`ObjectRef::index_path`]. An object that is there already and that
    /// `replaced` doesn't hold has its modification time refreshed. A
    /// writer with no manifest to replace passes an empty set.
    ///
    /// The object isn't durable until [`replace_manifest`] syncs `objects/`.
    ///
    /// [`replace_manifest`]: Self::replace_manifest
    pub fn write_object(
        &self,
        path: &str,
        bytes: &[u8],
        replaced: &HashSet<String>,
    ) -> Result<ObjectWrite, IoFailure> {
        let full = self.object_path(path)?;
        let there = full
            .try_exists()
            .map_err(|error| failure(Step::Read, &full, error))?;
        if there {
            if replaced.contains(path) {
                return Ok(ObjectWrite::Skipped);
            }
            // A collector may have removed the name before we opened the
            // object or while we waited for its lock. In either case write
            // the object again. Touching an unlinked file wouldn't save it.
            let refresh = |error| failure(Step::Refresh, &full, error);
            match File::options().write(true).open(&full) {
                Ok(file) => {
                    file.lock().map_err(refresh)?;
                    if full.try_exists().map_err(refresh)? {
                        file.set_modified(SystemTime::now()).map_err(refresh)?;
                        return Ok(ObjectWrite::Refreshed);
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(refresh(error)),
            }
        }
        let objects = self.root.join(OBJECTS);
        fs::create_dir_all(&objects)
            .map_err(|error| failure(Step::CreateDirectory, &objects, error))?;
        self.write_by_rename(path, bytes)?;
        Ok(ObjectWrite::Written)
    }

    /// Replaces `manifest.json` with `bytes`, by rule 2 for editors. It syncs
    /// `objects/`, so that every object written before is durable, writes a
    /// temporary beside `manifest.json`, syncs it, renames it over
    /// `manifest.json` and syncs the directory of the world file.
    ///
    /// A failure before the rename leaves `manifest.json` as it was, and
    /// removes the temporary. A failed sync after the rename is told apart,
    /// as [`ReplaceManifestError::RootNotSynced`].
    pub fn replace_manifest(&self, bytes: &[u8]) -> Result<(), ReplaceManifestError> {
        let objects = self.root.join(OBJECTS);
        if objects.is_dir() {
            sync_directory(&objects).map_err(ReplaceManifestError::NotReplaced)?;
        }
        self.write_by_rename(MANIFEST_PATH, bytes)
            .map_err(ReplaceManifestError::NotReplaced)?;
        sync_directory(&self.root).map_err(ReplaceManifestError::RootNotSynced)
    }

    /// Lists every object and every temporary, in `objects/` and beside
    /// `manifest.json`, for collecting. A file whose name isn't UTF-8 is
    /// left out, and so kept.
    pub fn list(&self) -> Result<Vec<StoredFile>, IoFailure> {
        let mut stored = Vec::new();
        self.list_in(OBJECTS, &mut stored)?;
        self.list_in("", &mut stored)?;
        Ok(stored)
    }

    /// Deletes the files at `paths`, each an object or a temporary as
    /// [`list`](Self::list) gives it, except any the file system says was
    /// modified within `grace` of now. It skips locked files and holds an
    /// exclusive lock from the age check until each deletion. The format
    /// pages ask a collector of a world file
    /// others may write for a grace period of an hour at least.
    ///
    /// A path that is neither an object nor a temporary fails, so
    /// `manifest.json` is never deleted.
    pub fn collect<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a str>,
        grace: Duration,
    ) -> Collected {
        let mut collected = Collected::default();
        for path in paths {
            let full = match self.collectable_path(path) {
                Ok(full) => full,
                Err(failed) => {
                    collected.failed.push(failed);
                    continue;
                }
            };
            // Hold the same lock as write_object from the age check until
            // unlink. Read the metadata by path under the lock, since an
            // earlier collection may have removed the file we opened.
            let _guard = match File::open(&full) {
                Ok(file) => match file.try_lock() {
                    Ok(()) => file,
                    Err(TryLockError::WouldBlock) => {
                        collected.kept.push(path.to_owned());
                        continue;
                    }
                    Err(TryLockError::Error(error)) => {
                        collected.failed.push(failure(Step::Delete, &full, error));
                        continue;
                    }
                },
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => {
                    collected.failed.push(failure(Step::Delete, &full, error));
                    continue;
                }
            };
            let metadata = match fs::symlink_metadata(&full) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => {
                    collected.failed.push(failure(Step::Delete, &full, error));
                    continue;
                }
            };
            let recent = metadata
                .modified()
                .map_or(true, |modified| within(modified, grace));
            if recent {
                collected.kept.push(path.to_owned());
                continue;
            }
            match fs::remove_file(&full) {
                Ok(()) => {
                    collected.deleted += 1;
                    collected.bytes += metadata.len();
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => collected.failed.push(failure(Step::Delete, &full, error)),
            }
        }
        collected
    }

    /// Writes `bytes` under a temporary for `path`, syncs it and renames it
    /// to `path`. On a failure, it removes the temporary.
    fn write_by_rename(&self, path: &str, bytes: &[u8]) -> Result<(), IoFailure> {
        let temporary = self.root.join(temporary_path(path));
        let written = (|| {
            let mut file = File::create_new(&temporary)
                .map_err(|error| failure(Step::Write, &temporary, error))?;
            file.write_all(bytes)
                .map_err(|error| failure(Step::Write, &temporary, error))?;
            file.sync_all()
                .map_err(|error| failure(Step::Sync, &temporary, error))?;
            drop(file);
            let target = self.root.join(path);
            fs::rename(&temporary, &target)
                .map_err(|error| failure(Step::Rename, &target, error))
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        written
    }

    /// Lists the files of `directory` that [`list`](Self::list) lists:
    /// every file in `objects/`, and the temporaries of the root.
    fn list_in(
        &self,
        directory: &str,
        stored: &mut Vec<StoredFile>,
    ) -> Result<(), IoFailure> {
        let full = self.root.join(directory);
        let entries = match fs::read_dir(&full) {
            Ok(entries) => entries,
            Err(error)
                if error.kind() == io::ErrorKind::NotFound && !directory.is_empty() =>
            {
                return Ok(());
            }
            Err(error) => return Err(failure(Step::List, &full, error)),
        };
        for entry in entries {
            let entry = entry.map_err(|error| failure(Step::List, &full, error))?;
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let kind = if name.ends_with(TEMPORARY_ENDING) {
                StoredKind::Temporary
            } else if !directory.is_empty() {
                StoredKind::Object
            } else {
                continue;
            };
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(failure(Step::List, &entry.path(), error)),
            };
            if !metadata.is_file() {
                continue;
            }
            let modified = metadata
                .modified()
                .map_err(|error| failure(Step::List, &entry.path(), error))?;
            stored.push(StoredFile {
                path: if directory.is_empty() {
                    name
                } else {
                    format!("{directory}/{name}")
                },
                kind,
                size: metadata.len(),
                modified,
            });
        }
        Ok(())
    }

    /// Returns the full path of the object at `path`, which must be a file
    /// in `objects/` and not a temporary.
    fn object_path(&self, path: &str) -> Result<PathBuf, IoFailure> {
        match path.strip_prefix("objects/") {
            Some(name) if plain_name(name) && !name.ends_with(TEMPORARY_ENDING) => {
                Ok(self.root.join(path))
            }
            _ => Err(self.not_a_place(path, "isn't an object's path")),
        }
    }

    /// Returns the full path of the object or temporary at `path`.
    fn collectable_path(&self, path: &str) -> Result<PathBuf, IoFailure> {
        let collectable = match path.strip_prefix("objects/") {
            Some(name) => plain_name(name),
            None => plain_name(path) && path.ends_with(TEMPORARY_ENDING),
        };
        if collectable {
            Ok(self.root.join(path))
        } else {
            Err(self.not_a_place(path, "is neither an object nor a temporary"))
        }
    }

    fn not_a_place(&self, path: &str, what: &str) -> IoFailure {
        failure(
            Step::Read,
            &self.root.join(path),
            io::Error::new(io::ErrorKind::InvalidInput, format!("{path} {what}")),
        )
    }
}

/// Returns whether `name` names a file directly inside its directory.
fn plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\'])
}

/// Returns whether `modified` is within `grace` of now, or later than now.
fn within(modified: SystemTime, grace: Duration) -> bool {
    match SystemTime::now().duration_since(modified) {
        Ok(age) => age < grace,
        Err(_) => true,
    }
}

fn failure(step: Step, path: &Path, error: io::Error) -> IoFailure {
    IoFailure {
        step,
        path: path.to_owned(),
        error,
    }
}

/// Syncs `directory`, so the renames in it survive a power cut. On Unix
/// only: see the [module docs](self).
#[cfg(unix)]
fn sync_directory(directory: &Path) -> Result<(), IoFailure> {
    File::open(directory)
        .and_then(|directory| directory.sync_all())
        .map_err(|error| failure(Step::SyncDirectory, directory, error))
}

#[cfg(not(unix))]
fn sync_directory(_directory: &Path) -> Result<(), IoFailure> {
    Ok(())
}
