//! CPU inference for the pinned AstrLink Guard model.

mod assets;
mod error;
mod net;
mod onnx;
mod scan;
mod tokenizer;
mod turns;

pub use error::Error;
pub use scan::{Category, Scan, Span};

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use scan::Predictions;
use turns::Turn;

/// Cooperative cancellation, checked between model layers and windows.
///
/// Observed cancellation returns an error after workers settle. Tokenization
/// and a running layer finish first. Cancellation racing with completion may
/// return success. Cancellation is permanent for this token.
#[derive(Clone, Default)]
pub struct Cancellation(Arc<AtomicBool>);

impl Cancellation {
    /// Request cancellation of scans using this token.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.0.load(Ordering::Relaxed) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Resource limits shared by all sessions of a model.
#[derive(Clone, Debug)]
pub struct Options {
    /// Compute threads (1..=64); waiting scans schedule fewest-windows-left first.
    pub workers: usize,
    /// Maximum concurrent scans (1..=64); excess calls return [`Error::Busy`].
    pub max_in_flight: usize,
    /// Maximum UTF-8 input bytes per scan, checked before tokenization.
    pub max_bytes: usize,
    /// Maximum content tokens per scan, checked after tokenization.
    pub max_tokens: usize,
}

impl Default for Options {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        Self {
            workers: (cores / 2).clamp(1, 4),
            max_in_flight: 4,
            max_bytes: 1_048_576,
            max_tokens: 262_144,
        }
    }
}

struct Inner {
    net: net::Net,
    tokenizer: tokenizer::Tokenizer,
    pool: rayon::ThreadPool,
    turns: turns::Turns,
    options: Options,
    active: AtomicUsize,
}

/// Immutable model weights and a shared compute budget.
#[derive(Clone)]
pub struct Model(Arc<Inner>);

impl Model {
    /// Load and integrity-verify the pinned assets from a local directory.
    pub fn load(directory: &Path, options: Options) -> Result<Self, Error> {
        if !(1..=64).contains(&options.workers) {
            return Err(Error::Configuration("workers must be between 1 and 64"));
        }
        if !(1..=64).contains(&options.max_in_flight) {
            return Err(Error::Configuration(
                "max_in_flight must be between 1 and 64",
            ));
        }
        if options.max_bytes == 0 || options.max_tokens == 0 {
            return Err(Error::Configuration("input limits must be positive"));
        }
        let assets = assets::load(directory)?;
        let tensors = onnx::parse(&assets.model, &assets.data, assets.data_file)?;
        drop((assets.model, assets.data));
        let net = net::Net::load(tensors)?;
        let tokenizer = tokenizer::Tokenizer::load(assets.tokenizer)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(options.workers)
            .thread_name(|i| format!("astrlink-{i}"))
            .build()
            .map_err(|e| Error::ComputePool(e.to_string()))?;
        Ok(Self(Arc::new(Inner {
            net,
            tokenizer,
            pool,
            turns: turns::Turns::new(options.workers),
            options,
            active: AtomicUsize::new(0),
        })))
    }

    /// Create a caller-owned session with a private FIFO window cache (0..=4096).
    pub fn session(&self, cache_windows: usize) -> Result<Session, Error> {
        if cache_windows > 4096 {
            return Err(Error::Configuration("cache_windows must be at most 4096"));
        }
        Ok(Session {
            model: self.clone(),
            cache: scan::Cache::new(cache_windows),
        })
    }
}

/// Caller-owned scan session with a bounded in-memory window cache.
pub struct Session {
    model: Model,
    cache: scan::Cache,
}

impl Session {
    /// Remove cached token IDs and predictions (does not zero allocator memory).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Synchronously detect spans in `text` at probability `threshold` in `[0, 1]`.
    pub fn scan(
        &mut self,
        text: &str,
        threshold: f32,
        cancel: &Cancellation,
    ) -> Result<Scan, Error> {
        cancel.check()?;
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(Error::Configuration(
                "threshold must be finite and between 0 and 1",
            ));
        }
        let inner = &self.model.0;
        let _permit = inner.admit()?;
        if text.len() > inner.options.max_bytes {
            return Err(Error::InputLimit {
                unit: "byte",
                limit: inner.options.max_bytes,
            });
        }
        let encoded = inner.tokenizer.encode(text)?;
        cancel.check()?;
        let ids = encoded.get_ids();
        if ids.len() > inner.options.max_tokens {
            return Err(Error::InputLimit {
                unit: "token",
                limit: inner.options.max_tokens,
            });
        }
        let ranges = scan::windows(ids.len());
        let keys = scan::window_keys(ids, &ranges);
        let mut unique_keys: Vec<Arc<[u32]>> = Vec::with_capacity(keys.len());
        let mut positions: Vec<usize> = Vec::with_capacity(keys.len());
        {
            let mut first: HashMap<&[u32], usize> = HashMap::new();
            for key in &keys {
                positions.push(match first.get(key.as_ref()) {
                    Some(&unique) => unique,
                    None => {
                        let unique = unique_keys.len();
                        first.insert(key.as_ref(), unique);
                        unique_keys.push(Arc::clone(key));
                        unique
                    }
                });
            }
        }
        let mut slots: Vec<Option<Predictions>> =
            unique_keys.iter().map(|key| self.cache.get(key)).collect();
        let cached_windows = positions
            .iter()
            .filter(|&&unique| slots[unique].is_some())
            .count();
        let missed: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter_map(|(unique, slot)| slot.is_none().then_some(unique))
            .collect();
        let computed_windows = missed.len();
        if computed_windows > 0 {
            compute(inner, &unique_keys, &mut slots, computed_windows, cancel)?;
        }
        cancel.check()?;
        let predictions: Vec<Predictions> = positions
            .iter()
            .map(|&unique| {
                slots[unique]
                    .as_ref()
                    .map(Arc::clone)
                    .ok_or_else(|| Error::Model("a window was not computed".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let selected = scan::stitch(ids.len(), &ranges, &predictions);
        let spans = scan::decode(encoded.get_offsets(), &selected, threshold);
        let mut was_missed = vec![false; unique_keys.len()];
        for &unique in &missed {
            was_missed[unique] = true;
        }
        for (i, &unique) in positions.iter().enumerate() {
            if !was_missed[unique] {
                continue;
            }
            if let Some(prediction) = slots[unique].as_ref() {
                self.cache
                    .insert(Arc::clone(&keys[i]), Arc::clone(prediction));
            }
        }
        Ok(Scan {
            spans,
            tokens: ids.len(),
            cached_windows,
            computed_windows,
        })
    }
}

fn compute(
    inner: &Inner,
    keys: &[Arc<[u32]>],
    slots: &mut [Option<Predictions>],
    mut left: usize,
    cancel: &Cancellation,
) -> Result<(), Error> {
    let failure: Mutex<Option<Error>> = Mutex::new(None);
    let failed = AtomicBool::new(false);
    let stop = || failed.load(Ordering::Relaxed) || cancel.check().is_err();
    inner.pool.in_place_scope(|scope| {
        for (key, slot) in keys.iter().zip(slots).filter(|(_, slot)| slot.is_none()) {
            let Some(turn) = inner.turns.take(left, stop) else {
                break;
            };
            left -= 1;
            let (failure, failed) = (&failure, &failed);
            let split = turn.split();
            scope.spawn(move |_| {
                let _running = Running {
                    _turn: turn,
                    failed,
                };
                let result = cancel
                    .check()
                    .and_then(|()| inner.net.logits(key, &cancel.0, split))
                    .and_then(|logits| scan::predictions_from_logits(&logits, key.len() - 2));
                match result {
                    Ok(predictions) => *slot = Some(predictions),
                    Err(error) => {
                        failure
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .get_or_insert(error);
                        failed.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    if let Some(error) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(error);
    }
    cancel.check()
}

// Mark failed before dropping the turn on unwind so no further windows start.
struct Running<'a> {
    _turn: Turn<'a>,
    failed: &'a AtomicBool,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.failed.store(true, Ordering::Relaxed);
        }
    }
}

struct Permit<'a>(&'a AtomicUsize);

impl Inner {
    fn admit(&self) -> Result<Permit<'_>, Error> {
        let mut active = self.active.load(Ordering::Relaxed);
        while active < self.options.max_in_flight {
            match self.active.compare_exchange_weak(
                active,
                active + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(Permit(&self.active)),
                Err(observed) => active = observed,
            }
        }
        Err(Error::Busy)
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests;
