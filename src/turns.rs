use std::collections::BTreeSet;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// How often a waiting scan checks its stop condition. Cancellation is an
/// atomic flag without a wake-up, so waiting re-checks it at this period.
const STOP_CHECK: Duration = Duration::from_millis(20);

pub(crate) struct Turns {
    count: usize,
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    free: usize,
    arrivals: u64,
    waiting: BTreeSet<(usize, u64)>,
}

/// Held turns. Dropping them, including during unwinding, returns them.
pub(crate) struct Turn<'a> {
    turns: &'a Turns,
    held: usize,
}

impl Turns {
    pub(crate) fn new(count: usize) -> Self {
        Self {
            count,
            state: Mutex::new(State {
                free: count,
                arrivals: 0,
                waiting: BTreeSet::new(),
            }),
            changed: Condvar::new(),
        }
    }

    pub(crate) fn take(&self, left: usize, stop: impl Fn() -> bool) -> Option<Turn<'_>> {
        let mut state = self.lock();
        state.arrivals += 1;
        let key = (left, state.arrivals);
        state.waiting.insert(key);
        loop {
            if stop() {
                state.waiting.remove(&key);
                drop(state);
                // This scan may have been first; the next one may now go.
                self.changed.notify_all();
                return None;
            }
            if state.free > 0 && state.waiting.first() == Some(&key) {
                state.waiting.remove(&key);
                let lone = left == 1 && state.free == self.count && state.waiting.is_empty();
                let held = if lone { self.count } else { 1 };
                state.free -= held;
                drop(state);
                // The next waiting scan may find another free turn.
                self.changed.notify_all();
                return Some(Turn { turns: self, held });
            }
            state = self
                .changed
                .wait_timeout(state, STOP_CHECK)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> (usize, usize) {
        let state = self.lock();
        (state.free, state.waiting.len())
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Turn<'_> {
    /// Whether the window may split over the pool: only when it holds every
    /// worker, and there is more than one.
    pub(crate) fn split(&self) -> bool {
        self.held > 1
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.turns.lock().free += self.held;
        self.turns.changed.notify_all();
    }
}
