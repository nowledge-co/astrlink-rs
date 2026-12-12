//! Fixed AstrLink Guard INT8 BERT network (adapted from Magpie and ORT MLAS, MIT).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::error::Error;
use crate::onnx::Tensor;
use crate::simd::{self, Kernels};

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
    kernels: Kernels,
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

// Weights packed as [padded_output / 4, input / 16, 4, 16] for contiguous SIMD panel streaming.
struct QuantizedMatrix {
    input: usize,
    output: usize,
    weights: Vec<i8>,
    scales: Vec<f32>,
    zero_points: Vec<i32>,
    sums: Vec<i32>,
}

#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    buf_h: Vec<f32>,
    qkv: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    head_out: Vec<f32>,
    context: Vec<f32>,
    hidden: Vec<f32>,
    quantized: Vec<u8>,
    row_sums: Vec<i32>,
    col_bias: Vec<i32>,
    eff_scales: Vec<f32>,
}

impl Scratch {
    fn prepare(&mut self, rows: usize) {
        let ensure_f32 = |v: &mut Vec<f32>, n: usize| {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        };
        ensure_f32(&mut self.x, rows * HIDDEN);
        ensure_f32(&mut self.buf_h, rows * HIDDEN);
        ensure_f32(&mut self.qkv, rows * 3 * HIDDEN);
        ensure_f32(&mut self.keys, HIDDEN * rows);
        ensure_f32(&mut self.values, HIDDEN * rows);
        ensure_f32(&mut self.head_out, HIDDEN * rows);
        ensure_f32(&mut self.context, rows * HIDDEN);
        ensure_f32(&mut self.hidden, rows * INTERMEDIATE);
        if self.quantized.len() < rows * INTERMEDIATE {
            self.quantized.resize(rows * INTERMEDIATE, 0);
        }
        if self.row_sums.len() < rows {
            self.row_sums.resize(rows, 0);
        }
        if self.col_bias.len() < INTERMEDIATE {
            self.col_bias.resize(INTERMEDIATE, 0);
        }
        if self.eff_scales.len() < INTERMEDIATE {
            self.eff_scales.resize(INTERMEDIATE, 0.0);
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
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
            kernels: Kernels::new(),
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
        let workers = if split {
            rayon::current_num_threads().max(1)
        } else {
            1
        };
        SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            self.logits_with_scratch(ids, cancelled, workers, &mut s)
        })
    }

    fn logits_with_scratch(
        &self,
        ids: &[u32],
        cancelled: &AtomicBool,
        workers: usize,
        s: &mut Scratch,
    ) -> Result<Vec<f32>, Error> {
        let rows = ids.len();
        let kernels = self.kernels;
        let split = workers > 1;
        s.prepare(rows);

        let x = &mut s.x[..rows * HIDDEN];
        let buf_h = &mut s.buf_h[..rows * HIDDEN];
        let qkv = &mut s.qkv[..rows * 3 * HIDDEN];
        let keys = &mut s.keys[..HIDDEN * rows];
        let values = &mut s.values[..HIDDEN * rows];
        let head_out = &mut s.head_out[..HIDDEN * rows];
        let context = &mut s.context[..rows * HIDDEN];
        let hidden = &mut s.hidden[..rows * INTERMEDIATE];
        let quantized = &mut s.quantized[..rows * INTERMEDIATE];
        let row_sums = &mut s.row_sums[..rows];
        let col_bias = &mut s.col_bias[..INTERMEDIATE];
        let eff_scales = &mut s.eff_scales[..INTERMEDIATE];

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
        self.embedding_norm.apply(kernels, x, workers);
        for layer in &self.layers {
            check_cancelled(cancelled)?;
            layer.qkv.matmul_into(
                kernels,
                x,
                Some(&layer.qkv_bias),
                workers,
                &mut quantized[..rows * HIDDEN],
                row_sums,
                &mut col_bias[..3 * HIDDEN],
                &mut eff_scales[..3 * HIDDEN],
                qkv,
            )?;
            attention_into(kernels, qkv, rows, workers, keys, values, head_out, context);
            layer.attention_out.matmul_into(
                kernels,
                context,
                None,
                workers,
                &mut quantized[..rows * HIDDEN],
                row_sums,
                &mut col_bias[..HIDDEN],
                &mut eff_scales[..HIDDEN],
                buf_h,
            )?;
            layer
                .attention_norm
                .skip(kernels, buf_h, x, &layer.attention_bias, workers);
            layer.up.matmul_into(
                kernels,
                buf_h,
                None,
                workers,
                &mut quantized[..rows * HIDDEN],
                row_sums,
                &mut col_bias[..INTERMEDIATE],
                &mut eff_scales[..INTERMEDIATE],
                hidden,
            )?;
            if split && rows >= 8 {
                let chunk_rows = rows.div_ceil(workers).max(1);
                hidden
                    .par_chunks_mut(chunk_rows * INTERMEDIATE)
                    .for_each(|chunk| {
                        kernels.gelu_smooth_rows(chunk, &layer.up_bias, &layer.smooth);
                    });
            } else {
                kernels.gelu_smooth_rows(hidden, &layer.up_bias, &layer.smooth);
            }
            layer.down.matmul_into(
                kernels,
                hidden,
                None,
                workers,
                quantized,
                row_sums,
                &mut col_bias[..HIDDEN],
                &mut eff_scales[..HIDDEN],
                x,
            )?;
            layer
                .output_norm
                .skip(kernels, x, buf_h, &layer.down_bias, workers);
        }
        check_cancelled(cancelled)?;
        let mut out = vec![0.0; rows * LABELS];
        self.classifier.matmul_into(
            kernels,
            x,
            Some(&self.classifier_bias),
            workers,
            &mut quantized[..rows * HIDDEN],
            row_sums,
            &mut col_bias[..LABELS],
            &mut eff_scales[..LABELS],
            &mut out,
        )?;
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
    let zero_points: Vec<i32> = take(t, &format!("{name}_zero_point"), INT8, &[output])?
        .raw
        .into_iter()
        .map(|v| i32::from(v as i8))
        .collect();
    let (weights, sums) = simd::pack_weights(&q.raw, input, output);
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
    #[allow(clippy::too_many_arguments)]
    fn matmul_into(
        &self,
        kernels: Kernels,
        x: &[f32],
        add_bias: Option<&[f32]>,
        workers: usize,
        quantized: &mut [u8],
        row_sums: &mut [i32],
        col_bias: &mut [i32],
        eff_scales: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), Error> {
        let rows = x.len() / self.input;
        let (scale, zp) = quantize_into(kernels, x, self.input, quantized, row_sums, workers)?;
        for c in 0..self.output {
            let wzp = self.zero_points[c];
            col_bias[c] = (self.input as i32 * wzp - self.sums[c]) * zp;
            eff_scales[c] = scale * self.scales[c];
        }
        if workers > 1 && rows > 2 {
            // Round chunk height to multiples of 2 so AVX2 MR=2 stays aligned across tiles.
            let mc = rows.div_ceil(workers).div_ceil(2) * 2;
            quantized
                .par_chunks(mc * self.input)
                .zip(row_sums.par_chunks(mc))
                .zip(out.par_chunks_mut(mc * self.output))
                .for_each(|((a_chunk, rs_chunk), out_chunk)| {
                    kernels.matmul_rows(
                        a_chunk,
                        rs_chunk,
                        &self.weights,
                        self.input,
                        self.output,
                        &self.zero_points,
                        col_bias,
                        eff_scales,
                        add_bias,
                        out_chunk,
                    );
                });
        } else {
            kernels.matmul_rows(
                quantized,
                row_sums,
                &self.weights,
                self.input,
                self.output,
                &self.zero_points,
                col_bias,
                eff_scales,
                add_bias,
                out,
            );
        }
        Ok(())
    }
}

// Per-tensor ONNX DynamicQuantizeLinear with ties-to-even rounding and zero included in range.
fn quantize_into(
    kernels: Kernels,
    x: &[f32],
    input: usize,
    quantized: &mut [u8],
    row_sums: &mut [i32],
    workers: usize,
) -> Result<(f32, i32), Error> {
    let (lo, hi) = kernels.min_max_finite(x)?;
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::Model("activation range cannot be quantized".into()));
    }
    let zp = (-lo / scale).clamp(0.0, 255.0).round_ties_even() as i32;
    let rows = row_sums.len();
    if workers > 1 && rows >= 16 {
        let chunk_rows = rows.div_ceil(workers).max(1);
        x.par_chunks(chunk_rows * input)
            .zip(quantized.par_chunks_mut(chunk_rows * input))
            .zip(row_sums.par_chunks_mut(chunk_rows))
            .for_each(|((src, dst), sums)| {
                kernels.quantize_rows(src, input, scale, zp, dst, sums);
            });
    } else {
        kernels.quantize_rows(x, input, scale, zp, quantized, row_sums);
    }
    Ok((scale, zp))
}

impl LayerNorm {
    fn load(t: &mut HashMap<String, Tensor>, prefix: &str) -> Result<Self, Error> {
        Ok(Self {
            weight: floats(t, &format!("{prefix}.weight"), HIDDEN)?,
            bias: floats(t, &format!("{prefix}.bias"), HIDDEN)?,
        })
    }

    fn apply(&self, kernels: Kernels, x: &mut [f32], workers: usize) {
        let rows = x.len() / HIDDEN;
        if workers > 1 && rows >= 16 {
            let chunk_rows = rows.div_ceil(workers).max(1);
            x.par_chunks_mut(chunk_rows * HIDDEN).for_each(|chunk| {
                kernels.layer_norm_rows(chunk, None, None, &self.weight, &self.bias);
            });
        } else {
            kernels.layer_norm_rows(x, None, None, &self.weight, &self.bias);
        }
    }

    fn skip(
        &self,
        kernels: Kernels,
        out: &mut [f32],
        residual: &[f32],
        add_bias: &[f32],
        workers: usize,
    ) {
        let rows = out.len() / HIDDEN;
        if workers > 1 && rows >= 16 {
            let chunk_rows = rows.div_ceil(workers).max(1);
            out.par_chunks_mut(chunk_rows * HIDDEN)
                .zip(residual.par_chunks(chunk_rows * HIDDEN))
                .for_each(|(o_chunk, r_chunk)| {
                    kernels.layer_norm_rows(
                        o_chunk,
                        Some(r_chunk),
                        Some(add_bias),
                        &self.weight,
                        &self.bias,
                    );
                });
        } else {
            kernels.layer_norm_rows(
                out,
                Some(residual),
                Some(add_bias),
                &self.weight,
                &self.bias,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_into(
    kernels: Kernels,
    qkv: &[f32],
    tokens: usize,
    workers: usize,
    keys: &mut [f32],
    values: &mut [f32],
    head_out: &mut [f32],
    context: &mut [f32],
) {
    let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
    let head_stride = tokens * HEAD_DIM;

    // Pack K as [HEADS, HEAD_DIM, tokens] and V as [HEADS, tokens, HEAD_DIM], parallelized by head.
    let pack_head = |(h, (k_head, v_head)): (usize, (&mut [f32], &mut [f32]))| {
        let base = h * HEAD_DIM;
        for (t, row) in qkv.chunks_exact(3 * HIDDEN).enumerate() {
            let k_src = &row[HIDDEN + base..HIDDEN + base + HEAD_DIM];
            for c in 0..HEAD_DIM {
                k_head[c * tokens + t] = k_src[c];
            }
            let v_start = t * HEAD_DIM;
            v_head[v_start..v_start + HEAD_DIM]
                .copy_from_slice(&row[2 * HIDDEN + base..2 * HIDDEN + base + HEAD_DIM]);
        }
    };
    if workers > 1 {
        keys.par_chunks_exact_mut(head_stride)
            .zip(values.par_chunks_exact_mut(head_stride))
            .enumerate()
            .for_each(pack_head);
    } else {
        keys.chunks_exact_mut(head_stride)
            .zip(values.chunks_exact_mut(head_stride))
            .enumerate()
            .for_each(pack_head);
    }

    // Run attention grouped by head so keys_head & values_head stay L1/L2-hot across all tokens.
    if workers > 1 {
        let splits_per_head = if workers > HEADS && tokens >= 64 {
            workers.div_ceil(HEADS).min(4)
        } else {
            1
        };
        let chunk_t = tokens.div_ceil(splits_per_head).div_ceil(4) * 4;
        head_out
            .par_chunks_exact_mut(head_stride)
            .enumerate()
            .for_each(|(h, h_out)| {
                let k_head = &keys[h * head_stride..(h + 1) * head_stride];
                let v_head = &values[h * head_stride..(h + 1) * head_stride];
                if splits_per_head == 1 {
                    kernels
                        .attend_head_range(qkv, k_head, v_head, tokens, h, 0, tokens, scale, h_out);
                } else {
                    h_out
                        .par_chunks_mut(chunk_t * HEAD_DIM)
                        .enumerate()
                        .for_each(|(bi, sub)| {
                            let t_start = bi * chunk_t;
                            let t_end = (t_start + chunk_t).min(tokens);
                            kernels.attend_head_range(
                                qkv, k_head, v_head, tokens, h, t_start, t_end, scale, sub,
                            );
                        });
                }
            });
    } else {
        for (h, h_out) in head_out.chunks_exact_mut(head_stride).enumerate() {
            let k_head = &keys[h * head_stride..(h + 1) * head_stride];
            let v_head = &values[h * head_stride..(h + 1) * head_stride];
            kernels.attend_head_range(qkv, k_head, v_head, tokens, h, 0, tokens, scale, h_out);
        }
    }

    // Scatter [HEADS, tokens, HEAD_DIM] -> [tokens, HIDDEN].
    for (t, ctx_row) in context.chunks_exact_mut(HIDDEN).enumerate() {
        for h in 0..HEADS {
            let src = h * head_stride + t * HEAD_DIM;
            ctx_row[h * HEAD_DIM..(h + 1) * HEAD_DIM]
                .copy_from_slice(&head_out[src..src + HEAD_DIM]);
        }
    }
}
