//! CPU inference for the pinned AstrLink Guard model.

mod assets;
mod error;
mod net;
mod onnx;
mod scan;
mod simd;
mod tokenizer;
mod turns;

pub use error::Error;
pub use scan::{Category, Scan, Span};

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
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
        self.scan_batch(&[text], threshold, cancel)?
            .pop()
            .ok_or_else(|| Error::Model("missing scan result".into()))
    }

    /// Scan independent texts in order, with byte offsets relative to each text.
    ///
    /// The batch uses one admission slot. Byte and token limits apply to the
    /// combined input. Cache hits use the initial session cache. Each new
    /// window counts toward `computed_windows` in its first segment only.
    pub fn scan_batch(
        &mut self,
        texts: &[impl AsRef<str>],
        threshold: f32,
        cancel: &Cancellation,
    ) -> Result<Vec<Scan>, Error> {
        cancel.check()?;
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(Error::Configuration(
                "threshold must be finite and between 0 and 1",
            ));
        }
        let inner = &self.model.0;
        let _permit = inner.admit()?;
        let mut bytes_left = inner.options.max_bytes;
        let mut tokens_left = inner.options.max_tokens;
        let mut encodings = Vec::new();
        for text in texts {
            let text = text.as_ref();
            bytes_left = bytes_left
                .checked_sub(text.len())
                .ok_or(Error::InputLimit {
                    unit: "byte",
                    limit: inner.options.max_bytes,
                })?;
            let encoded = inner.tokenizer.encode(text)?;
            cancel.check()?;
            tokens_left = tokens_left
                .checked_sub(encoded.len())
                .ok_or(Error::InputLimit {
                    unit: "token",
                    limit: inner.options.max_tokens,
                })?;
            encodings.push(encoded);
        }
        let (keys, segments) = scan::window_keys(&encodings);
        let mut slots: Vec<_> = keys.iter().map(|key| self.cache.get(key)).collect();
        let was_missed: Vec<_> = slots.iter().map(Option::is_none).collect();
        let computed_windows = was_missed.iter().filter(|&&missing| missing).count();
        if computed_windows > 0 {
            compute(inner, &keys, &mut slots, computed_windows, cancel)?;
        }
        cancel.check()?;
        let mut scans = Vec::with_capacity(segments.len());
        for scan::Segment {
            offsets,
            ranges,
            positions,
            new_keys,
        } in segments
        {
            let computed_windows = was_missed[new_keys]
                .iter()
                .filter(|&&missing| missing)
                .count();
            let cached_windows = positions.iter().filter(|&&i| !was_missed[i]).count();
            let predictions: Vec<Predictions> = positions
                .iter()
                .map(|&unique| {
                    slots[unique]
                        .as_ref()
                        .map(Arc::clone)
                        .ok_or_else(|| Error::Model("a window was not computed".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let selected = scan::stitch(offsets.len(), &ranges, &predictions);
            let spans = scan::decode(offsets, &selected, threshold);
            for (i, prediction) in positions.into_iter().zip(predictions) {
                if was_missed[i] {
                    self.cache.insert(Arc::clone(&keys[i]), prediction);
                }
            }
            scans.push(Scan {
                spans,
                tokens: offsets.len(),
                cached_windows,
                computed_windows,
            });
        }
        Ok(scans)
    }
}

fn compute(
    inner: &Inner,
    keys: &[Arc<[u32]>],
    slots: &mut [Option<Predictions>],
    mut left: usize,
    cancel: &Cancellation,
) -> Result<(), Error> {
    let predict = |key: &[u32], split: bool| {
        cancel.check()?;
        let logits = inner.net.logits(key, &cancel.0, split)?;
        scan::predictions_from_logits(&logits, key.len() - 2)
    };
    if left > 1 && left < inner.options.workers {
        if let Some(_turn) = inner.turns.try_reserve_all() {
            return inner.pool.install(|| {
                keys.par_iter()
                    .zip(slots.par_iter_mut())
                    .filter(|(_, slot)| slot.is_none())
                    .try_for_each(|(key, slot)| {
                        *slot = Some(predict(key, true)?);
                        Ok(())
                    })
            });
        }
    }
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
                match predict(key, split) {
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
