//! A scripted in-memory asset source
//!
//! This module holds [`ScriptedSource`], an asset source that serves world
//! files from memory under the source name `bvw-test`, so a world-file test
//! can load `bvw-test://<name>` without touching the disk. It counts the
//! reads of each path, and the `.meta` reads, which a world file never makes.
//!
//! A test can also script how the source answers a path: hold its reads
//! until released, fail them, or corrupt the bytes they give. A held read
//! waits on a waker rather than blocking a thread, since the IO task pool of
//! Bevy has only a few threads and every test in the process shares them.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use bevy::asset::io::{
    AssetReader, AssetReaderError, AssetSourceBuilder, PathStream, Reader, VecReader,
};
use bevy::prelude::*;

/// The source name a [`ScriptedSource`] is registered under.
pub(super) const SOURCE: &str = "bvw-test";

/// An asset source serving files from memory, and counting the reads.
///
/// Clones share one set of files, counts and scripts, so a test keeps one
/// clone and registers another.
#[derive(Clone, Default)]
pub(super) struct ScriptedSource {
    script: Arc<Mutex<Script>>,
}

/// How the source fails the reads of a path.
#[derive(Clone, Copy, Debug)]
pub(super) enum ReadFailure {
    /// The path isn't there, as a file reader or an HTTP 404 says.
    NotFound,
    /// The read fails in the operating system or the network.
    Io,
    /// The server answers with this HTTP status.
    Http(u16),
}

#[derive(Default)]
struct Script {
    files: HashMap<PathBuf, Vec<u8>>,
    reads: HashMap<PathBuf, usize>,
    /// Every path read, in the order the reads started.
    order: Vec<PathBuf>,
    meta_reads: usize,
    held: HashSet<PathBuf>,
    /// How many reads are waiting for a held path to be released.
    waiting: usize,
    /// The most reads that have waited at once.
    most_waiting: usize,
    wakers: Vec<Waker>,
    /// How the reads of each failing path fail, and how many more of them
    /// fail, or `None` for all of them.
    failing: HashMap<PathBuf, (ReadFailure, Option<usize>)>,
    corrupt: HashSet<PathBuf>,
}

impl ScriptedSource {
    /// Registers the source under [`SOURCE`]. It must run before
    /// `AssetPlugin` is added, since Bevy builds its sources then.
    pub fn register(&self, app: &mut App) {
        let source = self.clone();
        app.register_asset_source(
            SOURCE,
            AssetSourceBuilder::new(move || Box::new(source.clone())),
        );
    }

    /// Serves `files`, each a path relative to the directory `dir` and its
    /// bytes.
    pub fn insert_world_file<P: AsRef<str>>(
        &self,
        dir: &str,
        files: impl IntoIterator<Item = (P, Vec<u8>)>,
    ) {
        let mut script = self.script.lock().unwrap();
        for (path, bytes) in files {
            script
                .files
                .insert(Path::new(dir).join(path.as_ref()), bytes);
        }
    }

    /// Returns how many times `path` was read, where `path` is relative to
    /// the root of the source, such as `keep/manifest.json`.
    pub fn reads(&self, path: impl AsRef<Path>) -> usize {
        let script = self.script.lock().unwrap();
        script.reads.get(path.as_ref()).copied().unwrap_or(0)
    }

    /// Returns every path read, with how many times it was read.
    pub fn all_reads(&self) -> HashMap<PathBuf, usize> {
        self.script.lock().unwrap().reads.clone()
    }

    /// Returns every path read, in the order the reads started, with a path
    /// read twice listed twice.
    pub fn read_order(&self) -> Vec<PathBuf> {
        self.script.lock().unwrap().order.clone()
    }

    /// Returns how many `.meta` files were read.
    pub fn meta_reads(&self) -> usize {
        self.script.lock().unwrap().meta_reads
    }

    /// Holds every read of `path` until [`release`](Self::release) is
    /// called for it. A read that starts while the path is held counts at
    /// once, and gives its answer once released.
    pub fn hold(&self, path: impl AsRef<Path>) {
        let mut script = self.script.lock().unwrap();
        script.held.insert(path.as_ref().to_owned());
    }

    /// Lets the held reads of `path` give their answers, and the reads
    /// after them answer at once.
    pub fn release(&self, path: impl AsRef<Path>) {
        let mut script = self.script.lock().unwrap();
        script.held.remove(path.as_ref());
        for waker in script.wakers.drain(..) {
            waker.wake();
        }
    }

    /// Returns how many reads are waiting for a held path now.
    pub fn held_reads(&self) -> usize {
        self.script.lock().unwrap().waiting
    }

    /// Returns the most reads that have waited for held paths at once.
    pub fn most_held_reads(&self) -> usize {
        self.script.lock().unwrap().most_waiting
    }

    /// Fails every read of `path` with `failure` until
    /// [`stop_failing`](Self::stop_failing) is called for it.
    pub fn fail(&self, path: impl AsRef<Path>, failure: ReadFailure) {
        let mut script = self.script.lock().unwrap();
        script
            .failing
            .insert(path.as_ref().to_owned(), (failure, None));
    }

    /// Fails the next `reads` reads of `path` with `failure`, and lets the
    /// reads after them succeed.
    pub fn fail_next(&self, path: impl AsRef<Path>, failure: ReadFailure, reads: usize) {
        let mut script = self.script.lock().unwrap();
        script
            .failing
            .insert(path.as_ref().to_owned(), (failure, Some(reads)));
    }

    /// Lets the reads of `path` succeed again.
    pub fn stop_failing(&self, path: impl AsRef<Path>) {
        self.script.lock().unwrap().failing.remove(path.as_ref());
    }

    /// Flips one bit of the bytes every read of `path` gives, keeping their
    /// length, so they no longer match their hash.
    pub fn corrupt(&self, path: impl AsRef<Path>) {
        let mut script = self.script.lock().unwrap();
        script.corrupt.insert(path.as_ref().to_owned());
    }

    /// Returns the answer to a read of `path`, as the script stands now.
    fn answer(&self, path: &Path) -> Result<VecReader, AssetReaderError> {
        let mut script = self.script.lock().unwrap();
        let failure =
            script
                .failing
                .get_mut(path)
                .and_then(|(failure, left)| match left {
                    Some(0) => None,
                    Some(left) => {
                        *left -= 1;
                        Some(*failure)
                    }
                    None => Some(*failure),
                });
        match failure {
            Some(ReadFailure::NotFound) => {
                return Err(AssetReaderError::NotFound(path.to_owned()));
            }
            Some(ReadFailure::Io) => {
                return Err(AssetReaderError::Io(Arc::new(io::Error::other(
                    "the scripted source fails this read",
                ))));
            }
            Some(ReadFailure::Http(status)) => {
                return Err(AssetReaderError::HttpError(status));
            }
            None => {}
        }
        let Some(bytes) = script.files.get(path) else {
            return Err(AssetReaderError::NotFound(path.to_owned()));
        };
        let mut bytes = bytes.clone();
        if script.corrupt.contains(path) {
            if let Some(byte) = bytes.first_mut() {
                *byte ^= 1;
            }
        }
        Ok(VecReader::new(bytes))
    }
}

/// A read waiting for its path to be released.
///
/// It takes the lock of the script only inside `poll`, so the future of a
/// read holds no guard across an await and stays `Send`.
struct Released {
    script: Arc<Mutex<Script>>,
    path: PathBuf,
    waiting: bool,
}

impl Future for Released {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let script = self.script.clone();
        let mut script = script.lock().unwrap();
        let held = script.held.contains(&self.path);
        if held {
            script.wakers.push(cx.waker().clone());
        }
        if held != self.waiting {
            if held {
                script.waiting += 1;
                script.most_waiting = script.most_waiting.max(script.waiting);
            } else {
                script.waiting -= 1;
            }
            self.waiting = held;
        }
        if held {
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    }
}

impl Drop for Released {
    fn drop(&mut self) {
        if self.waiting {
            self.script.lock().unwrap().waiting -= 1;
        }
    }
}

impl AssetReader for ScriptedSource {
    async fn read<'a>(
        &'a self,
        path: &'a Path,
    ) -> Result<impl Reader + 'a, AssetReaderError> {
        {
            let mut script = self.script.lock().unwrap();
            *script.reads.entry(path.to_owned()).or_default() += 1;
            script.order.push(path.to_owned());
        }
        Released {
            script: self.script.clone(),
            path: path.to_owned(),
            waiting: false,
        }
        .await;
        self.answer(path)
    }

    async fn read_meta<'a>(
        &'a self,
        path: &'a Path,
    ) -> Result<impl Reader + 'a, AssetReaderError> {
        self.script.lock().unwrap().meta_reads += 1;
        Err::<VecReader, _>(AssetReaderError::NotFound(path.to_owned()))
    }

    async fn read_directory<'a>(
        &'a self,
        path: &'a Path,
    ) -> Result<Box<PathStream>, AssetReaderError> {
        Err(AssetReaderError::NotFound(path.to_owned()))
    }

    async fn is_directory<'a>(
        &'a self,
        _path: &'a Path,
    ) -> Result<bool, AssetReaderError> {
        Ok(false)
    }
}
