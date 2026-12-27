//! One result shared by tasks
//!
//! This module lets the first task to poll for a value compute it. Other
//! tasks wait for that result and share it.

use std::future::poll_fn;
use std::sync::{Mutex, PoisonError};
use std::task::{Poll, Waker};

/// A value worked out once and shared: the first task that polls for it
/// works it out, on its own thread, and every other task waits for it.
///
/// Nothing runs until a task polls, so a task dropped before it's polled
/// leaves the value for the next one to work out. Working it out takes
/// one poll, so a task is never dropped halfway through it.
pub(crate) struct Once<T> {
    state: Mutex<State<T>>,
}

enum State<T> {
    /// Nobody has started on it.
    Idle,
    /// A task is working it out, and these wait for it.
    Running(Vec<Waker>),
    /// It's been worked out.
    Done(T),
}

impl<T: Clone> Once<T> {
    /// Returns a value not yet worked out.
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(State::Idle),
        }
    }

    /// Returns the value, worked out by `work_out` now if nobody has
    /// started on it, or by whoever has.
    pub async fn get(&self, work_out: impl FnOnce() -> T) -> T {
        let mut work_out = Some(work_out);
        poll_fn(|context| {
            {
                let mut state = self.lock();
                match &mut *state {
                    State::Done(value) => return Poll::Ready(value.clone()),
                    State::Running(waiting) => {
                        if !waiting.iter().any(|waker| waker.will_wake(context.waker())) {
                            waiting.push(context.waker().clone());
                        }
                        return Poll::Pending;
                    }
                    State::Idle => *state = State::Running(Vec::new()),
                }
            }
            // If working it out panics, the next task to ask starts again.
            let unwinding = Unwinding(self);
            let work_out = work_out.take().expect("a task works it out once");
            let value = work_out();
            std::mem::forget(unwinding);
            let before = std::mem::replace(&mut *self.lock(), State::Done(value.clone()));
            if let State::Running(waiting) = before {
                waiting.into_iter().for_each(Waker::wake);
            }
            Poll::Ready(value)
        })
        .await
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Puts a value back to nobody having started on it if it's dropped while
/// it's being worked out, as a panic does, and wakes whoever waits.
struct Unwinding<'a, T>(&'a Once<T>);

impl<T> Drop for Unwinding<'_, T> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let State::Running(waiting) = std::mem::replace(&mut *state, State::Idle) {
            waiting.into_iter().for_each(Waker::wake);
        }
    }
}
