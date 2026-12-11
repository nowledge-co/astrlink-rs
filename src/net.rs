//! Fixed AstrLink Guard INT8 BERT network (adapted from Magpie and ORT MLAS, MIT).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::error::Error;
use crate::onnx::Tensor;

const HIDDEN: usize = 384;
const HEADS: usize = 12;
const HEAD_DIM: usize = HIDDEN / HEADS;
const INTERMEDIATE: usize = 1536;
const LAYERS: usize = 12;
const MAX_POSITIONS: usize = 512;
const VOCABULARY: usize = 40003;
const LABELS: usize = 21;

const FLOAT: i32 = 1;
const UINT8: i32 = 2;
const INT8: i32 = 3;
const INT64: i32 = 7;

pub(crate) struct Net {
    word: Embedding,
    position: Vec<f32>,
    token_type: Vec<f32>,
    embedding_norm: LayerNorm,
    layers: Vec<Layer>,
    classifier: QuantizedMatrix,
    classifier_bias: Vec<f32>,
}

struct Embedding {
    values: Vec<u8>,
    scales: Vec<f32>,
    zero_points: Vec<i32>,
}

struct Layer {
    qkv: QuantizedMatrix,
    qkv_bias: Vec<f32>,
    attention_out: QuantizedMatrix,
    attention_bias: Vec<f32>,
    attention_norm: LayerNorm,
    up: QuantizedMatrix,
    up_bias: Vec<f32>,
    smooth: Vec<f32>,
    down: QuantizedMatrix,
    down_bias: Vec<f32>,
    output_norm: LayerNorm,
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

// Transposed from ONNX [input, output] so columns are contiguous for dot products.
struct QuantizedMatrix {
    input: usize,
    output: usize,
    weights: Vec<i8>,
    scales: Vec<f32>,
    zero_points: Vec<i32>,
    sums: Vec<i32>,
}

impl Net {
    pub(crate) fn load(mut t: HashMap<String, Tensor>) -> Result<Self, Error> {
        let word = Embedding::load(&mut t, "inner.bert.embeddings.word_embeddings", VOCABULARY)?;
        let raw_pos = Embedding::load(
            &mut t,
            "inner.bert.embeddings.position_embeddings",
            MAX_POSITIONS,
        )?
        .dequantize()?;
        let token_type = Embedding::load(&mut t, "inner.bert.embeddings.token_type_embeddings", 2)?
            .dequantize()?;
        let pos_ids = take(&mut t, "onnx::Slice_206", INT64, &[1, MAX_POSITIONS])?;
        let mut position = Vec::with_capacity(MAX_POSITIONS * HIDDEN);
        for bytes in pos_ids.raw.chunks_exact(8) {
            let id = i64::from_le_bytes(bytes.try_into().unwrap());
            let idx = usize::try_from(id)
                .ok()
                .filter(|&i| i < MAX_POSITIONS)
                .ok_or_else(|| Error::Model("position ID outside embedding table".into()))?;
            position.extend_from_slice(&raw_pos[idx * HIDDEN..(idx + 1) * HIDDEN]);
        }
        let embedding_norm = LayerNorm::load(&mut t, "inner.bert.embeddings.LayerNorm")?;
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("inner.bert.encoder.layer.{i}.");
            let m = 1299 + 16 * i;
            layers.push(Layer {
                qkv: qmat(
                    &mut t,
                    &format!("Attention_{i}_qkv_weight"),
                    HIDDEN,
                    3 * HIDDEN,
                )?,
                qkv_bias: floats(&mut t, &format!("Attention_{i}_qkv_bias"), 3 * HIDDEN)?,
                attention_out: qmat(&mut t, &format!("onnx::MatMul_{m}"), HIDDEN, HIDDEN)?,
                attention_bias: floats(&mut t, &format!("{p}attention.output.dense.bias"), HIDDEN)?,
                attention_norm: LayerNorm::load(&mut t, &format!("{p}attention.output.LayerNorm"))?,
                up: qmat(
                    &mut t,
                    &format!("onnx::MatMul_{}", m + 1),
                    HIDDEN,
                    INTERMEDIATE,
                )?,
                up_bias: floats(&mut t, &format!("{p}intermediate.dense.bias"), INTERMEDIATE)?,
                smooth: positive_floats(&mut t, &format!("r15_smooth_inv_s_{i}"), INTERMEDIATE)?,
                down: qmat(
                    &mut t,
                    &format!("onnx::MatMul_{}", m + 2),
                    INTERMEDIATE,
                    HIDDEN,
                )?,
                down_bias: floats(&mut t, &format!("{p}output.dense.bias"), HIDDEN)?,
                output_norm: LayerNorm::load(&mut t, &format!("{p}output.LayerNorm"))?,
            });
        }
        let classifier = qmat(&mut t, "onnx::MatMul_1478", HIDDEN, LABELS)?;
        let classifier_bias = floats(&mut t, "inner.classifier.bias", LABELS)?;
        Ok(Self {
            word,
            position,
            token_type,
            embedding_norm,
            layers,
            classifier,
            classifier_bias,
        })
    }

    // With `split`, caller must execute inside the model pool while holding every worker turn.
    pub(crate) fn logits(
        &self,
        ids: &[u32],
        cancelled: &AtomicBool,
        split: bool,
    ) -> Result<Vec<f32>, Error> {
        check_cancelled(cancelled)?;
        if ids.len() > MAX_POSITIONS {
            return Err(Error::Model("window exceeds 512 tokens".into()));
        }
        if ids.iter().any(|&id| id >= VOCABULARY as u32) {
            return Err(Error::Model("token ID outside embedding table".into()));
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let rows = ids.len();
        let mut x = vec![0.0; rows * HIDDEN];
        for (t, (&id, row)) in ids.iter().zip(x.chunks_exact_mut(HIDDEN)).enumerate() {
            let w = &self.word.values[id as usize * HIDDEN..(id as usize + 1) * HIDDEN];
            let pos = &self.position[t * HIDDEN..(t + 1) * HIDDEN];
            for c in 0..HIDDEN {
                // Keep separate additions to match ORT f32 rounding order.
                row[c] = (f32::from(w[c]) - self.word.zero_points[c] as f32) * self.word.scales[c]
                    + self.token_type[c];
                row[c] += pos[c];
            }
        }
        self.embedding_norm.apply(&mut x);
        for layer in &self.layers {
            check_cancelled(cancelled)?;
            let mut attended = {
                let mut qkv = layer.qkv.matmul(&x, split)?;
                add_bias(&mut qkv, &layer.qkv_bias);
                layer
                    .attention_out
                    .matmul(&attention(&qkv, rows, split), split)?
            };
            layer
                .attention_norm
                .skip(&mut attended, &x, &layer.attention_bias);
            let mut hidden = layer.up.matmul(&attended, split)?;
            let activate = |row: &mut [f32]| {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = gelu(*v + layer.up_bias[c]) * layer.smooth[c];
                }
            };
            if split {
                hidden.par_chunks_mut(INTERMEDIATE).for_each(activate);
            } else {
                hidden.chunks_mut(INTERMEDIATE).for_each(activate);
            }
            let mut out = layer.down.matmul(&hidden, split)?;
            layer
                .output_norm
                .skip(&mut out, &attended, &layer.down_bias);
            x = out;
        }
        check_cancelled(cancelled)?;
        let mut out = self.classifier.matmul(&x, split)?;
        add_bias(&mut out, &self.classifier_bias);
        ensure_finite(&out, "classifier output")?;
        check_cancelled(cancelled)?;
        Ok(out)
    }
}

fn take(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    dtype: i32,
    dims: &[usize],
) -> Result<Tensor, Error> {
    let t = tensors
        .remove(name)
        .ok_or_else(|| Error::Model(format!("missing tensor {name}")))?;
    if t.dtype != dtype || t.dims != dims {
        return Err(Error::Model(format!("incorrect type or shape for {name}")));
    }
    Ok(t)
}

fn floats(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, Error> {
    let values: Vec<f32> = take(tensors, name, FLOAT, &[len])?
        .raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    ensure_finite(&values, name)?;
    Ok(values)
}

fn positive_floats(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, Error> {
    let values = floats(tensors, name, len)?;
    if values.iter().any(|&v| v <= 0.0) {
        return Err(Error::Model(format!("nonpositive scale in {name}")));
    }
    Ok(values)
}

fn ensure_finite(values: &[f32], name: &str) -> Result<(), Error> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Model(format!("nonfinite value in {name}")));
    }
    Ok(())
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<(), Error> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

impl Embedding {
    fn load(t: &mut HashMap<String, Tensor>, name: &str, rows: usize) -> Result<Self, Error> {
        let values = take(
            t,
            &format!("{name}.weight_quantized"),
            UINT8,
            &[rows, HIDDEN],
        )?
        .raw;
        let scales = positive_floats(t, &format!("{name}.weight_scale"), HIDDEN)?;
        let zero_points = take(t, &format!("{name}.weight_zero_point"), UINT8, &[HIDDEN])?
            .raw
            .into_iter()
            .map(i32::from)
            .collect();
        Ok(Self {
            values,
            scales,
            zero_points,
        })
    }

    fn dequantize(self) -> Result<Vec<f32>, Error> {
        let values: Vec<f32> = self
            .values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let c = i % HIDDEN;
                (i32::from(v) - self.zero_points[c]) as f32 * self.scales[c]
            })
            .collect();
        ensure_finite(&values, "dequantized embedding")?;
        Ok(values)
    }
}

fn qmat(
    t: &mut HashMap<String, Tensor>,
    name: &str,
    input: usize,
    output: usize,
) -> Result<QuantizedMatrix, Error> {
    let q = take(t, &format!("{name}_quantized"), INT8, &[input, output])?;
    let scales = positive_floats(t, &format!("{name}_scale"), output)?;
    let zero_points = take(t, &format!("{name}_zero_point"), INT8, &[output])?
        .raw
        .into_iter()
        .map(|v| i32::from(v as i8))
        .collect();
    let mut weights = vec![0i8; input * output];
    let mut sums = vec![0i32; output];
    for (c, col) in weights.chunks_exact_mut(input).enumerate() {
        for (r, w) in col.iter_mut().enumerate() {
            *w = q.raw[r * output + c] as i8;
            sums[c] += i32::from(*w);
        }
    }
    Ok(QuantizedMatrix {
        input,
        output,
        weights,
        scales,
        zero_points,
        sums,
    })
}

impl QuantizedMatrix {
    fn matmul(&self, x: &[f32], split: bool) -> Result<Vec<f32>, Error> {
        let (quantized, scale, zp) = quantize(x)?;
        let mut out = vec![0.0; (x.len() / self.input) * self.output];
        let multiply = |(row, res): (&[u8], &mut [f32])| {
            let sum: i32 = row.iter().map(|&v| i32::from(v)).sum();
            for (c, col) in self.weights.chunks_exact(self.input).enumerate() {
                let wzp = self.zero_points[c];
                // Expanded Σ(q - xz)(w - wz) stays exact in i32 (input <= 1536).
                let val =
                    dot(row, col) - wzp * sum - zp * self.sums[c] + self.input as i32 * zp * wzp;
                res[c] = val as f32 * (scale * self.scales[c]);
            }
        };
        if split {
            quantized
                .par_chunks_exact(self.input)
                .zip(out.par_chunks_exact_mut(self.output))
                .for_each(multiply);
        } else {
            quantized
                .chunks_exact(self.input)
                .zip(out.chunks_exact_mut(self.output))
                .for_each(multiply);
        }
        Ok(out)
    }
}

// Per-tensor ONNX DynamicQuantizeLinear with ties-to-even rounding and zero included in range.
fn quantize(x: &[f32]) -> Result<(Vec<u8>, f32, i32), Error> {
    ensure_finite(x, "activation")?;
    let (lo, hi) = x
        .iter()
        .fold((0.0_f32, 0.0_f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::Model("activation range cannot be quantized".into()));
    }
    let zp = (-lo / scale).clamp(0.0, 255.0).round_ties_even() as i32;
    let values = x
        .iter()
        .map(|&v| ((v / scale).round_ties_even() as i32 + zp).clamp(0, 255) as u8)
        .collect();
    Ok((values, scale, zp))
}

// Widening to i32 avoids i16 saturation on extreme UINT8/INT8 pairs.
fn dot(a: &[u8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

impl LayerNorm {
    fn load(t: &mut HashMap<String, Tensor>, prefix: &str) -> Result<Self, Error> {
        Ok(Self {
            weight: floats(t, &format!("{prefix}.weight"), HIDDEN)?,
            bias: floats(t, &format!("{prefix}.bias"), HIDDEN)?,
        })
    }

    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(HIDDEN) {
            let mean = row.iter().sum::<f32>() / HIDDEN as f32;
            // Match ORT CPU E[x²] - E[x]² order; reassociation can shift quantized bins.
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / HIDDEN as f32;
            let dev = (mean_sq - mean * mean + 1e-12).sqrt();
            for (c, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) / dev * self.weight[c] + self.bias[c];
            }
        }
    }

    fn skip(&self, out: &mut [f32], residual: &[f32], bias: &[f32]) {
        for (i, (v, r)) in out.iter_mut().zip(residual).enumerate() {
            *v = *v + r + bias[i % HIDDEN];
        }
        self.apply(out);
    }
}

fn add_bias(x: &mut [f32], bias: &[f32]) {
    for row in x.chunks_exact_mut(bias.len()) {
        for (v, b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + mlas_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn attention(qkv: &[f32], tokens: usize, split: bool) -> Vec<f32> {
    let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
    let mut keys = vec![0.0; HIDDEN * tokens];
    let mut values = vec![0.0; HIDDEN * tokens];
    for (t, row) in qkv.chunks_exact(3 * HIDDEN).enumerate() {
        for h in 0..HEADS {
            let base = h * HEAD_DIM;
            for c in 0..HEAD_DIM {
                keys[(base + c) * tokens + t] = row[HIDDEN + base + c];
            }
            let start = base * tokens + t * HEAD_DIM;
            values[start..start + HEAD_DIM]
                .copy_from_slice(&row[2 * HIDDEN + base..2 * HIDDEN + base + HEAD_DIM]);
        }
    }
    let mut context = vec![0.0; tokens * HIDDEN];
    let attend = |probs: &mut Vec<f32>, (i, out): (usize, &mut [f32])| {
        let h = i % HEADS;
        let q_off = (i / HEADS) * 3 * HIDDEN + h * HEAD_DIM;
        let range = h * tokens * HEAD_DIM..(h + 1) * tokens * HEAD_DIM;
        probs.fill(0.0);
        for (&q, k_row) in qkv[q_off..q_off + HEAD_DIM]
            .iter()
            .zip(keys[range.clone()].chunks_exact(tokens))
        {
            for (s, &k) in probs.iter_mut().zip(k_row) {
                *s = q.mul_add(k, *s);
            }
        }
        for s in probs.iter_mut() {
            *s *= scale;
        }
        let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // Preserve ORT 16-lane reduction order; serial summation can shift quantized bins.
        let mut sums = [0.0_f32; 16];
        for (idx, s) in probs.iter_mut().enumerate() {
            *s = mlas_exp(*s - max);
            sums[idx % 16] += *s;
        }
        for idx in 0..8 {
            sums[idx] += sums[idx + 8];
        }
        let inv = 1.0
            / (((sums[0] + sums[1]) + (sums[2] + sums[3]))
                + ((sums[4] + sums[5]) + (sums[6] + sums[7])));
        for (&p, v_row) in probs.iter().zip(values[range].chunks_exact(HEAD_DIM)) {
            let w = p * inv;
            for (dst, &v) in out.iter_mut().zip(v_row) {
                *dst = w.mul_add(v, *dst);
            }
        }
    };
    if split {
        context
            .par_chunks_exact_mut(HEAD_DIM)
            .enumerate()
            .for_each_init(|| vec![0.0; tokens], attend);
    } else {
        let mut probs = vec![0.0; tokens];
        context
            .chunks_exact_mut(HEAD_DIM)
            .enumerate()
            .for_each(|item| attend(&mut probs, item));
    }
    context
}

fn horner(x: f32, init: f32, coeffs: &[f32]) -> f32 {
    coeffs.iter().fold(init, |acc, &c| acc.mul_add(x, c))
}

// ORT v1.23.2 MLAS erf polynomial; libm::erff rounding crosses INT8 bins after SmoothQuant.
fn mlas_erf(x: f32) -> f32 {
    let a = x.abs().min(3.925);
    let r = if a <= 0.921875 {
        let r = horner(
            a * a,
            -0.00059910497,
            &[
                0.004993396,
                -0.026766734,
                0.112818025,
                -0.37612486,
                0.12837915,
            ],
        );
        r.mul_add(a, a)
    } else {
        let r = horner(
            a,
            1.7294893e-05,
            &[
                -0.00038320868,
                0.0038839343,
                -0.02425456,
                0.10677785,
                0.6348467,
                0.12871751,
            ],
        );
        let e = -r.mul_add(a, a);
        let n = std::f32::consts::LOG2_E.mul_add(e, 12582912.0) - 12582912.0;
        let fx = n.mul_add(-1.4286068e-06, n.mul_add(-0.69314575, e));
        let y = horner(
            fx,
            0.0013831981,
            &[0.0083755, 0.04166895, 0.16666447, 0.49999985, 1.0, 1.0],
        );
        1.0 - y * f32::from_bits(((n as i32 + 127) as u32) << 23)
    };
    r.copysign(x)
}

// ORT v1.23.2 MLAS exp polynomial preserving f32 rounding and subnormal scaling via scalbnf.
fn mlas_exp(x: f32) -> f32 {
    let x = x.max(-103.972084);
    let n = std::f32::consts::LOG2_E.mul_add(x, 12582912.0) - 12582912.0;
    let x = n.mul_add(-1.4286068e-06, n.mul_add(-0.69314575, x));
    let p = [
        0x3c092f6e, 0x3d2aadad, 0x3e2aaa28, 0x3efffffb, 0x3f800000, 0x3f800000,
    ]
    .into_iter()
    .fold(f32::from_bits(0x3ab4a000), |p, bits| {
        p.mul_add(x, f32::from_bits(bits))
    });
    libm::scalbnf(p, n as i32)
}
