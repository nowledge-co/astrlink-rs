use serde::Deserialize;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::ModelWrapper;
use tokenizers::normalizers::Precompiled;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{Encoding, NormalizedString, Normalizer, TokenizerImpl};
use unicode_segmentation::UnicodeSegmentation;

use crate::error::Error;

type InnerTokenizer = TokenizerImpl<
    ModelWrapper,
    GuardNormalizer,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

pub(crate) struct Tokenizer(InnerTokenizer);

impl Tokenizer {
    pub(crate) fn load(bytes: Vec<u8>) -> Result<Self, Error> {
        let mut inner = InnerTokenizer::from_bytes(bytes).map_err(|source| Error::Tokenizer {
            stage: "load",
            source: Some(source),
        })?;
        inner
            .with_truncation(None)
            .map_err(|source| Error::Tokenizer {
                stage: "configure truncation",
                source: Some(source),
            })?;
        inner.with_padding(None);
        // The shared tokenizer must not retain text across session owners.
        let mut model = inner.get_model().clone();
        model.resize_cache(0);
        inner.with_model(model);
        Ok(Self(inner))
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Encoding, Error> {
        let encoded = self
            .0
            .encode(text, false)
            .map_err(|source| Error::Tokenizer {
                stage: "encode",
                source: Some(source),
            })?;
        if encoded.get_offsets().iter().any(|&(start, end)| {
            start > end
                || end > text.len()
                || !text.is_char_boundary(start)
                || !text.is_char_boundary(end)
        }) {
            return Err(Error::Tokenizer {
                stage: "validate offsets",
                source: None,
            });
        }
        Ok(encoded)
    }
}

#[derive(Deserialize)]
struct GuardNormalizer {
    normalizers: [Precompiled; 1],
}

impl Normalizer for GuardNormalizer {
    fn normalize(&self, input: &mut NormalizedString) -> tokenizers::Result<()> {
        let map = &self.normalizers[0];
        // Most inputs are unchanged; avoid building both maps until a mapping differs.
        let mut changed = false;
        'scan: for cluster in input.get().graphemes(true) {
            if cluster.len() < 6 {
                if let Some(to) = map.transform(cluster) {
                    if to != cluster {
                        changed = true;
                        break 'scan;
                    }
                    continue;
                }
            }
            for (i, c) in cluster.char_indices() {
                let part = &cluster[i..i + c.len_utf8()];
                if let Some(to) = map.transform(part) {
                    if to != part {
                        changed = true;
                        break 'scan;
                    }
                }
            }
        }
        if !changed {
            return Ok(());
        }
        let mut retained = Vec::<(char, isize)>::new();
        let mut output = Vec::new();
        let mut leading = 0;
        let mut removed = false;
        let mut append = |source: &str, replacement: &str| {
            let mut original = source.chars();
            for c in replacement.chars() {
                if let Some(old) = original.next() {
                    retained.push((old, 0));
                    output.push((c, 0));
                } else {
                    output.push((c, 1));
                }
            }
            let skip = original.count();
            if skip != 0 {
                removed = true;
                if let Some((_, trailing)) = retained.last_mut() {
                    *trailing -= skip as isize;
                } else {
                    leading += skip;
                }
            }
        };
        for cluster in input.get().graphemes(true) {
            if cluster.len() < 6 {
                if let Some(to) = map.transform(cluster) {
                    append(cluster, to);
                    continue;
                }
            }
            for (i, c) in cluster.char_indices() {
                let part = &cluster[i..i + c.len_utf8()];
                append(part, map.transform(part).unwrap_or(part));
            }
        }
        // Deletions must precede expansion: an inserted character cannot also skip source bytes.
        if removed {
            input.transform(retained, leading);
        }
        input.transform(output, 0);
        Ok(())
    }
}
