// Window selection and BIO decoding derive from Magpie (MIT, Copyright 2026 yetone).
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use crate::error::Error;

const WINDOW: usize = 510;
const STRIDE: usize = WINDOW - 128;

/// AstrLink's entity categories, in model output order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    /// Email address.
    Email,
    /// Phone number.
    Phone,
    /// Account identifier.
    Account,
    /// Payment card number.
    PaymentCard,
    /// IP address.
    IpAddress,
    /// URL.
    Url,
    /// Secret, such as an access token.
    CommonSecret,
    /// Private postal address.
    PrivateAddress,
    /// Private date.
    PrivateDate,
    /// Person name.
    PrivatePerson,
}

const CATEGORIES: [Category; 10] = [
    Category::Email,
    Category::Phone,
    Category::Account,
    Category::PaymentCard,
    Category::IpAddress,
    Category::Url,
    Category::CommonSecret,
    Category::PrivateAddress,
    Category::PrivateDate,
    Category::PrivatePerson,
];

const LABELS: usize = 1 + 2 * CATEGORIES.len();

/// A detected range in the original input. Detection can miss or mislabel data.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    /// Half-open UTF-8 byte range, safe to slice from the original input.
    pub bytes: Range<usize>,
    /// Predicted entity category.
    pub category: Category,
    /// Minimum selected token probability in this span, between zero and one.
    pub confidence: f32,
}

/// A complete scan. Cancellation and other failures return no `Scan`.
#[derive(Debug, PartialEq)]
pub struct Scan {
    /// Detected spans that meet the requested threshold, in token order.
    pub spans: Vec<Span>,
    /// Number of content tokens, excluding added start and end tokens.
    pub tokens: usize,
    /// Number of windows whose predictions came from this session's cache.
    pub cached_windows: usize,
    /// Number of distinct windows evaluated during this call; repeated identical sequences count once.
    pub computed_windows: usize,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Prediction {
    pub(crate) tag: usize,
    pub(crate) probability: f32,
}

pub(crate) type Predictions = Arc<[Prediction]>;

pub(crate) struct Cache {
    capacity: usize,
    entries: HashMap<Arc<[u32]>, Predictions>,
    order: VecDeque<Arc<[u32]>>,
}

impl Cache {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    pub(crate) fn get(&self, key: &[u32]) -> Option<Predictions> {
        self.entries.get(key).cloned()
    }

    pub(crate) fn insert(&mut self, key: Arc<[u32]>, value: Predictions) {
        if self.capacity == 0 || self.entries.contains_key(&key) {
            return;
        }
        if self.entries.len() == self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            }
        }
        self.order.push_back(Arc::clone(&key));
        self.entries.insert(key, value);
    }
}

pub(crate) fn windows(tokens: usize) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < tokens {
        let end = start.saturating_add(WINDOW).min(tokens);
        ranges.push(start..end);
        if end == tokens {
            break;
        }
        start += STRIDE;
    }
    ranges
}

pub(crate) struct Segment<'a> {
    pub offsets: &'a [(usize, usize)],
    pub ranges: Vec<Range<usize>>,
    pub positions: Vec<usize>,
    pub new_keys: Range<usize>,
}

pub(crate) fn window_keys(
    encodings: &[tokenizers::Encoding],
) -> (Vec<Arc<[u32]>>, Vec<Segment<'_>>) {
    let mut indices = HashMap::new();
    let mut keys = Vec::new();
    let mut segments = Vec::with_capacity(encodings.len());
    for encoded in encodings {
        let ids = encoded.get_ids();
        let ranges = windows(ids.len());
        let first = keys.len();
        let positions = ranges
            .iter()
            .map(|range| {
                let tokens = &ids[range.clone()];
                *indices.entry(tokens).or_insert_with(|| {
                    let mut key = Vec::with_capacity(tokens.len() + 2);
                    key.push(0);
                    key.extend_from_slice(tokens);
                    key.push(2);
                    keys.push(Arc::from(key));
                    keys.len() - 1
                })
            })
            .collect();
        segments.push(Segment {
            offsets: encoded.get_offsets(),
            ranges,
            positions,
            new_keys: first..keys.len(),
        });
    }
    (keys, segments)
}

pub(crate) fn predictions_from_logits(
    logits: &[f32],
    content_tokens: usize,
) -> Result<Predictions, Error> {
    let predictions = logits
        .chunks_exact(LABELS)
        .skip(1)
        .take(content_tokens)
        .map(predict)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::from(predictions))
}

fn predict(row: &[f32]) -> Result<Prediction, Error> {
    if row.iter().any(|value| !value.is_finite()) {
        return Err(Error::Model("non-finite logits".into()));
    }
    let mut tag = 0;
    for i in 1..row.len() {
        if row[i] > row[tag] {
            tag = i;
        }
    }
    let sum: f64 = row
        .iter()
        .map(|value| f64::from(*value - row[tag]).exp())
        .sum();
    Ok(Prediction {
        tag,
        probability: (1.0 / sum) as f32,
    })
}

pub(crate) fn stitch(
    tokens: usize,
    ranges: &[Range<usize>],
    predictions: &[Predictions],
) -> Vec<Prediction> {
    let mut selected = vec![Prediction::default(); tokens];
    let mut margins = vec![None; tokens];
    for (range, prediction) in ranges.iter().zip(predictions) {
        for (i, value) in prediction.iter().enumerate() {
            let margin = i.min(range.len() - 1 - i);
            let at = range.start + i;
            if margins[at].is_none_or(|previous| margin > previous) {
                margins[at] = Some(margin);
                selected[at] = *value;
            }
        }
    }
    selected
}

pub(crate) fn decode(
    offsets: &[(usize, usize)],
    predictions: &[Prediction],
    threshold: f32,
) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    let mut current: Option<usize> = None;
    for (&(start, end), prediction) in offsets.iter().zip(predictions) {
        if start == end {
            continue;
        }
        if prediction.tag == 0 {
            current = None;
            continue;
        }
        let category = CATEGORIES[(prediction.tag - 1) / 2];
        match current {
            Some(index) if prediction.tag % 2 == 0 && spans[index].category == category => {
                spans[index].bytes.end = spans[index].bytes.end.max(end);
                spans[index].confidence = spans[index].confidence.min(prediction.probability);
            }
            _ => {
                spans.push(Span {
                    bytes: start..end,
                    category,
                    confidence: prediction.probability,
                });
                current = Some(spans.len() - 1);
            }
        }
    }
    spans.retain(|span| span.confidence >= threshold);
    spans
}
