//! Releasing terrain data
//!
//! This module frees discarded results on a worker thread. A swap can
//! release large allocations such as the river and lake planes. Freeing
//! them on the main thread could stall the frame that installs the new data.

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// What the dropper drops.
type Dropped = Box<dyn Any + Send>;

/// A thread that drops what it's sent, started with the first thing sent.
/// Clones share it. It ends once every clone has gone and it has dropped
/// everything sent to it.
///
/// Where no thread can be started, as on `wasm32-unknown-unknown`, what
/// it's sent is dropped at once, on the sending thread.
#[derive(Clone, Default)]
pub(crate) struct Dropper(Arc<Inner>);

#[derive(Default)]
struct Inner {
    /// The thread's end of the channel, once started: none where it
    /// couldn't be.
    sender: OnceLock<Option<Mutex<Sender<Dropped>>>>,
    /// How many things the thread has dropped.
    dropped: Arc<AtomicUsize>,
}

impl Dropper {
    /// Has the thread drop `value`, if it holds anything.
    pub fn drop_later<T: Send + 'static>(&self, value: Option<T>) {
        let Some(value) = value else {
            return;
        };
        let sender = self.0.sender.get_or_init(|| {
            let (sender, receiver) = channel::<Dropped>();
            let dropped = Arc::clone(&self.0.dropped);
            std::thread::Builder::new()
                .name("bvw terrain drops".into())
                .spawn(move || {
                    for value in receiver {
                        drop(value);
                        dropped.fetch_add(1, Ordering::Release);
                    }
                })
                .ok()
                .map(|_| Mutex::new(sender))
        });
        let refused = match sender {
            Some(sender) => sender
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .send(Box::new(value))
                .err()
                .map(|refused| refused.0),
            None => Some(Box::new(value) as Dropped),
        };
        // With no thread, it's dropped here.
        drop(refused);
    }

    /// Returns how many things the thread has dropped, for the tests.
    #[cfg(test)]
    pub fn dropped(&self) -> usize {
        self.0.dropped.load(Ordering::Acquire)
    }
}
