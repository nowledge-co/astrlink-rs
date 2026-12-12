//! Safe runtime-dispatched SIMD kernels for AstrLink Guard inference.

use pulp::bytemuck::cast;
use pulp::{Arch, NullaryFnOnce, Simd, WithSimd, as_arrays, as_arrays_mut};

use crate::error::Error;

pub(crate) const NR: usize = 4;
pub(crate) const K_BLOCK: usize = 16;
const HEAD_DIM: usize = 32;
const MAX_POSITIONS: usize = 512;

#[derive(Clone, Copy)]
pub(crate) struct Kernels {
    arch: Arch,
}

impl Kernels {
    pub(crate) fn new() -> Self {
        Self { arch: Arch::new() }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_rows(
        self,
        a_rows: &[u8],
        row_sums: &[i32],
        b_packed: &[i8],
        input: usize,
        output: usize,
        w_zps: &[i32],
        col_bias: &[i32],
        eff_scales: &[f32],
        add_bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let rows = row_sums.len();
        debug_assert_eq!(a_rows.len(), rows * input);
        debug_assert_eq!(out.len(), rows * output);
        debug_assert_eq!(input % K_BLOCK, 0);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Arch::V3(simd) = self.arch {
            simd.vectorize(MatmulV3 {
                simd,
                a_rows,
                row_sums,
                b_packed,
                input,
                output,
                w_zps,
                col_bias,
                eff_scales,
                add_bias,
                out,
            });
            return;
        }

        #[cfg(target_arch = "aarch64")]
        if let Arch::Neon(simd) = self.arch {
            simd.vectorize(MatmulNeon {
                simd,
                a_rows,
                row_sums,
                b_packed,
                input,
                output,
                w_zps,
                col_bias,
                eff_scales,
                add_bias,
                out,
            });
            return;
        }

        matmul_scalar(
            a_rows, row_sums, b_packed, input, output, w_zps, col_bias, eff_scales, add_bias, out,
        );
    }

    pub(crate) fn min_max_finite(self, x: &[f32]) -> Result<(f32, f32), Error> {
        let (lo, hi, all_finite) = self.arch.dispatch(MinMaxFinite(x));
        if !all_finite {
            return Err(Error::Model("nonfinite value in activation".into()));
        }
        Ok((lo, hi))
    }

    pub(crate) fn quantize_rows(
        self,
        src: &[f32],
        input: usize,
        scale: f32,
        zp: i32,
        dst: &mut [u8],
        row_sums: &mut [i32],
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Arch::V3(simd) = self.arch {
            simd.vectorize(QuantizeRowsV3 {
                simd,
                src,
                input,
                scale,
                zp,
                dst,
                row_sums,
            });
            return;
        }
        for ((row, out_row), sum) in src
            .chunks_exact(input)
            .zip(dst.chunks_exact_mut(input))
            .zip(row_sums.iter_mut())
        {
            let mut acc = 0i32;
            for (&v, d) in row.iter().zip(out_row.iter_mut()) {
                let q = ((v / scale).round_ties_even() as i32 + zp).clamp(0, 255);
                *d = q as u8;
                acc += q;
            }
            *sum = acc;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_head_range(
        self,
        qkv: &[f32],
        keys_head: &[f32],
        values_head: &[f32],
        tokens: usize,
        head: usize,
        t_start: usize,
        t_end: usize,
        scale: f32,
        out_head_rows: &mut [f32],
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Arch::V3(simd) = self.arch {
            simd.vectorize(AttendHeadV3 {
                simd,
                qkv,
                keys_head,
                values_head,
                tokens,
                head,
                t_start,
                t_end,
                scale,
                out_head_rows,
            });
            return;
        }
        self.arch.dispatch(AttendHeadGeneric {
            qkv,
            keys_head,
            values_head,
            tokens,
            head,
            t_start,
            t_end,
            scale,
            out_head_rows,
        });
    }

    pub(crate) fn gelu_smooth_rows(self, rows: &mut [f32], bias: &[f32], smooth: &[f32]) {
        self.arch.dispatch(GeluSmoothRows { rows, bias, smooth });
    }

    pub(crate) fn layer_norm_rows(
        self,
        rows: &mut [f32],
        residual: Option<&[f32]>,
        add_bias: Option<&[f32]>,
        weight: &[f32],
        bias: &[f32],
    ) {
        self.arch.dispatch(LayerNormRows {
            rows,
            residual,
            add_bias,
            weight,
            bias,
        });
    }
}

/// Packs ONNX `[input, output]` INT8 weights into `[padded_output / 4, input / 16, 4, 16]`.
/// Each `[4, 16]` K-step is a single contiguous 64-byte cache line.
pub(crate) fn pack_weights(raw: &[u8], input: usize, output: usize) -> (Vec<i8>, Vec<i32>) {
    assert_eq!(input % K_BLOCK, 0);
    let panels = output.div_ceil(NR);
    let padded_output = panels * NR;
    let k_blocks = input / K_BLOCK;
    let mut packed = vec![0i8; padded_output * input];
    let mut sums = vec![0i32; padded_output];

    for p in 0..panels {
        let base_c = p * NR;
        let panel_off = p * k_blocks * NR * K_BLOCK;
        for lane in 0..NR {
            let c = base_c + lane;
            if c >= output {
                continue;
            }
            let mut sum = 0i32;
            for kb in 0..k_blocks {
                let dst_off = panel_off + kb * NR * K_BLOCK + lane * K_BLOCK;
                let k_base = kb * K_BLOCK;
                for j in 0..K_BLOCK {
                    let w = raw[(k_base + j) * output + c] as i8;
                    packed[dst_off + j] = w;
                    sum += i32::from(w);
                }
            }
            sums[c] = sum;
        }
    }
    (packed, sums)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_panel_row(
    dots: [i32; NR],
    row_sum: i32,
    base_c: usize,
    output: usize,
    w_zps: &[i32],
    col_bias: &[i32],
    eff_scales: &[f32],
    add_bias: Option<&[f32]>,
    out_row: &mut [f32],
) {
    let valid = (output - base_c).min(NR);
    if valid == NR {
        let wz = &w_zps[base_c..base_c + NR];
        let cb = &col_bias[base_c..base_c + NR];
        let es = &eff_scales[base_c..base_c + NR];
        let dst = &mut out_row[base_c..base_c + NR];
        if let Some(bias) = add_bias {
            let b = &bias[base_c..base_c + NR];
            for lane in 0..NR {
                let val = dots[lane] - wz[lane] * row_sum + cb[lane];
                dst[lane] = val as f32 * es[lane] + b[lane];
            }
        } else {
            for lane in 0..NR {
                let val = dots[lane] - wz[lane] * row_sum + cb[lane];
                dst[lane] = val as f32 * es[lane];
            }
        }
    } else if let Some(bias) = add_bias {
        for (lane, &dot) in dots.iter().enumerate().take(valid) {
            let c = base_c + lane;
            let val = dot - w_zps[c] * row_sum + col_bias[c];
            out_row[c] = val as f32 * eff_scales[c] + bias[c];
        }
    } else {
        for (lane, &dot) in dots.iter().enumerate().take(valid) {
            let c = base_c + lane;
            let val = dot - w_zps[c] * row_sum + col_bias[c];
            out_row[c] = val as f32 * eff_scales[c];
        }
    }
}

#[inline(always)]
fn nc_panels_for(input: usize) -> usize {
    // Keep packed B tile under ~24 KiB to remain L1-resident across row sweeps.
    if input <= 384 { 16 } else { 4 }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct MatmulV3<'a> {
    simd: pulp::x86::V3,
    a_rows: &'a [u8],
    row_sums: &'a [i32],
    b_packed: &'a [i8],
    input: usize,
    output: usize,
    w_zps: &'a [i32],
    col_bias: &'a [i32],
    eff_scales: &'a [f32],
    add_bias: Option<&'a [f32]>,
    out: &'a mut [f32],
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_panel_row_v3(
    s: pulp::x86::V3,
    c0: pulp::i32x8,
    c1: pulp::i32x8,
    c2: pulp::i32x8,
    c3: pulp::i32x8,
    row_sum: i32,
    base_c: usize,
    output: usize,
    w_zps: &[i32],
    col_bias: &[i32],
    eff_scales: &[f32],
    add_bias: Option<&[f32]>,
    out_row: &mut [f32],
) {
    let h01 = s.avx2._mm256_hadd_epi32(cast(c0), cast(c1));
    let h23 = s.avx2._mm256_hadd_epi32(cast(c2), cast(c3));
    let h0123 = s.avx2._mm256_hadd_epi32(h01, h23);
    let dots = s.sse2._mm_add_epi32(
        s.avx._mm256_castsi256_si128(h0123),
        s.avx2._mm256_extracti128_si256::<1>(h0123),
    );
    if base_c + NR <= output {
        let wz: [i32; 4] = w_zps[base_c..base_c + 4].try_into().unwrap();
        let cb: [i32; 4] = col_bias[base_c..base_c + 4].try_into().unwrap();
        let es: [f32; 4] = eff_scales[base_c..base_c + 4].try_into().unwrap();
        let rs = s.sse2._mm_set1_epi32(row_sum);
        let prod = s.sse4_1._mm_mullo_epi32(cast(wz), rs);
        let val = s
            .sse2
            ._mm_add_epi32(s.sse2._mm_sub_epi32(dots, prod), cast(cb));
        let scaled = s.sse._mm_mul_ps(s.sse2._mm_cvtepi32_ps(val), cast(es));
        let res: [f32; 4] = if let Some(bias) = add_bias {
            let b: [f32; 4] = bias[base_c..base_c + 4].try_into().unwrap();
            cast(s.sse._mm_add_ps(scaled, cast(b)))
        } else {
            cast(scaled)
        };
        out_row[base_c..base_c + 4].copy_from_slice(&res);
    } else {
        let dots_arr: [i32; 4] = cast(dots);
        store_panel_row(
            dots_arr, row_sum, base_c, output, w_zps, col_bias, eff_scales, add_bias, out_row,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn hsum_i32x8(s: pulp::x86::V3, v: pulp::i32x8) -> i32 {
    let lo = s.avx._mm256_castsi256_si128(cast(v));
    let hi = s.avx2._mm256_extracti128_si256::<1>(cast(v));
    let sum4: [i32; 4] = cast(s.sse2._mm_add_epi32(lo, hi));
    (sum4[0] + sum4[1]) + (sum4[2] + sum4[3])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl NullaryFnOnce for MatmulV3<'_> {
    type Output = ();

    #[inline(always)]
    fn call(self) {
        let s = self.simd;
        let rows = self.row_sums.len();
        let input = self.input;
        let output = self.output;
        let panels = output.div_ceil(NR);
        let k_blocks = input / K_BLOCK;
        let panel_k16 = k_blocks * NR;
        let nc = nc_panels_for(input);
        let zero = s.splat_i32x8(0);

        let (a_chunks, _) = as_arrays::<16, u8>(self.a_rows);
        let (b_chunks, _) = as_arrays::<16, i8>(self.b_packed);

        // MR = 2, NR = 4 uses 8 accumulators + 2 A + 1 B + 1 prod = 12 YMM registers (zero stack spills).
        let mut p_block = 0;
        while p_block < panels {
            let p_end = (p_block + nc).min(panels);
            let mut m = 0;
            while m + 2 <= rows {
                let a0_row = &a_chunks[m * k_blocks..(m + 1) * k_blocks];
                let a1_row = &a_chunks[(m + 1) * k_blocks..(m + 2) * k_blocks];
                let (rs0, rs1) = (self.row_sums[m], self.row_sums[m + 1]);

                for p in p_block..p_end {
                    let mut c00 = zero;
                    let mut c01 = zero;
                    let mut c02 = zero;
                    let mut c03 = zero;
                    let mut c10 = zero;
                    let mut c11 = zero;
                    let mut c12 = zero;
                    let mut c13 = zero;

                    let b_panel = &b_chunks[p * panel_k16..(p + 1) * panel_k16];
                    for ((&ak0, &ak1), bk) in a0_row
                        .iter()
                        .zip(a1_row.iter())
                        .zip(as_arrays::<NR, _>(b_panel).0)
                    {
                        let a0 = s.convert_u8x16_to_i16x16(cast(ak0));
                        let a1 = s.convert_u8x16_to_i16x16(cast(ak1));

                        let b0 = s.convert_i8x16_to_i16x16(cast(bk[0]));
                        c00 = s.wrapping_add_i32x8(
                            c00,
                            s.multiply_wrapping_add_adjacent_i16x16(a0, b0),
                        );
                        c10 = s.wrapping_add_i32x8(
                            c10,
                            s.multiply_wrapping_add_adjacent_i16x16(a1, b0),
                        );

                        let b1 = s.convert_i8x16_to_i16x16(cast(bk[1]));
                        c01 = s.wrapping_add_i32x8(
                            c01,
                            s.multiply_wrapping_add_adjacent_i16x16(a0, b1),
                        );
                        c11 = s.wrapping_add_i32x8(
                            c11,
                            s.multiply_wrapping_add_adjacent_i16x16(a1, b1),
                        );

                        let b2 = s.convert_i8x16_to_i16x16(cast(bk[2]));
                        c02 = s.wrapping_add_i32x8(
                            c02,
                            s.multiply_wrapping_add_adjacent_i16x16(a0, b2),
                        );
                        c12 = s.wrapping_add_i32x8(
                            c12,
                            s.multiply_wrapping_add_adjacent_i16x16(a1, b2),
                        );

                        let b3 = s.convert_i8x16_to_i16x16(cast(bk[3]));
                        c03 = s.wrapping_add_i32x8(
                            c03,
                            s.multiply_wrapping_add_adjacent_i16x16(a0, b3),
                        );
                        c13 = s.wrapping_add_i32x8(
                            c13,
                            s.multiply_wrapping_add_adjacent_i16x16(a1, b3),
                        );
                    }

                    let base_c = p * NR;
                    store_panel_row_v3(
                        s,
                        c00,
                        c01,
                        c02,
                        c03,
                        rs0,
                        base_c,
                        output,
                        self.w_zps,
                        self.col_bias,
                        self.eff_scales,
                        self.add_bias,
                        &mut self.out[m * output..(m + 1) * output],
                    );
                    store_panel_row_v3(
                        s,
                        c10,
                        c11,
                        c12,
                        c13,
                        rs1,
                        base_c,
                        output,
                        self.w_zps,
                        self.col_bias,
                        self.eff_scales,
                        self.add_bias,
                        &mut self.out[(m + 1) * output..(m + 2) * output],
                    );
                }
                m += 2;
            }
            if m < rows {
                let a0_row = &a_chunks[m * k_blocks..(m + 1) * k_blocks];
                let rs0 = self.row_sums[m];
                for p in p_block..p_end {
                    let mut c0 = zero;
                    let mut c1 = zero;
                    let mut c2 = zero;
                    let mut c3 = zero;
                    let b_panel = &b_chunks[p * panel_k16..(p + 1) * panel_k16];
                    for (&ak0, bk) in a0_row.iter().zip(as_arrays::<NR, _>(b_panel).0) {
                        let a = s.convert_u8x16_to_i16x16(cast(ak0));
                        c0 = s.wrapping_add_i32x8(
                            c0,
                            s.multiply_wrapping_add_adjacent_i16x16(
                                a,
                                s.convert_i8x16_to_i16x16(cast(bk[0])),
                            ),
                        );
                        c1 = s.wrapping_add_i32x8(
                            c1,
                            s.multiply_wrapping_add_adjacent_i16x16(
                                a,
                                s.convert_i8x16_to_i16x16(cast(bk[1])),
                            ),
                        );
                        c2 = s.wrapping_add_i32x8(
                            c2,
                            s.multiply_wrapping_add_adjacent_i16x16(
                                a,
                                s.convert_i8x16_to_i16x16(cast(bk[2])),
                            ),
                        );
                        c3 = s.wrapping_add_i32x8(
                            c3,
                            s.multiply_wrapping_add_adjacent_i16x16(
                                a,
                                s.convert_i8x16_to_i16x16(cast(bk[3])),
                            ),
                        );
                    }
                    store_panel_row_v3(
                        s,
                        c0,
                        c1,
                        c2,
                        c3,
                        rs0,
                        p * NR,
                        output,
                        self.w_zps,
                        self.col_bias,
                        self.eff_scales,
                        self.add_bias,
                        &mut self.out[m * output..(m + 1) * output],
                    );
                }
            }
            p_block = p_end;
        }
    }
}

#[cfg(target_arch = "aarch64")]
struct MatmulNeon<'a> {
    simd: pulp::aarch64::Neon,
    a_rows: &'a [u8],
    row_sums: &'a [i32],
    b_packed: &'a [i8],
    input: usize,
    output: usize,
    w_zps: &'a [i32],
    col_bias: &'a [i32],
    eff_scales: &'a [f32],
    add_bias: Option<&'a [f32]>,
    out: &'a mut [f32],
}

#[cfg(target_arch = "aarch64")]
impl NullaryFnOnce for MatmulNeon<'_> {
    type Output = ();

    #[inline(always)]
    fn call(self) {
        let n = self.simd.neon;
        let rows = self.row_sums.len();
        let input = self.input;
        let output = self.output;
        let panels = output.div_ceil(NR);
        let k_blocks = input / K_BLOCK;
        let row_k8 = input / 8;
        let panel_k8 = k_blocks * NR * 2;
        let nc = nc_panels_for(input);
        let zero = n.vdupq_n_s32(0);

        let (a_chunks, _) = as_arrays::<8, u8>(self.a_rows);
        let (b_chunks, _) = as_arrays::<8, i8>(self.b_packed);

        let mut p_block = 0;
        while p_block < panels {
            let p_end = (p_block + nc).min(panels);
            let mut m = 0;
            while m + 4 <= rows {
                let a_r = [
                    &a_chunks[m * row_k8..(m + 1) * row_k8],
                    &a_chunks[(m + 1) * row_k8..(m + 2) * row_k8],
                    &a_chunks[(m + 2) * row_k8..(m + 3) * row_k8],
                    &a_chunks[(m + 3) * row_k8..(m + 4) * row_k8],
                ];
                for p in p_block..p_end {
                    let mut c = [[zero; NR]; 4];
                    let b_panel = &b_chunks[p * panel_k8..(p + 1) * panel_k8];
                    for kb in 0..k_blocks {
                        let bk = kb * NR * 2;
                        for sub in 0..2 {
                            let k = kb * 2 + sub;
                            let a0 = n.vreinterpretq_s16_u16(n.vmovl_u8(cast(a_r[0][k])));
                            let a1 = n.vreinterpretq_s16_u16(n.vmovl_u8(cast(a_r[1][k])));
                            let a2 = n.vreinterpretq_s16_u16(n.vmovl_u8(cast(a_r[2][k])));
                            let a3 = n.vreinterpretq_s16_u16(n.vmovl_u8(cast(a_r[3][k])));
                            let (a0l, a0h) = (n.vget_low_s16(a0), n.vget_high_s16(a0));
                            let (a1l, a1h) = (n.vget_low_s16(a1), n.vget_high_s16(a1));
                            let (a2l, a2h) = (n.vget_low_s16(a2), n.vget_high_s16(a2));
                            let (a3l, a3h) = (n.vget_low_s16(a3), n.vget_high_s16(a3));
                            for lane in 0..NR {
                                let bv = n.vmovl_s8(cast(b_panel[bk + lane * 2 + sub]));
                                let (bl, bh) = (n.vget_low_s16(bv), n.vget_high_s16(bv));
                                c[0][lane] = n.vmlal_s16(n.vmlal_s16(c[0][lane], a0l, bl), a0h, bh);
                                c[1][lane] = n.vmlal_s16(n.vmlal_s16(c[1][lane], a1l, bl), a1h, bh);
                                c[2][lane] = n.vmlal_s16(n.vmlal_s16(c[2][lane], a2l, bl), a2h, bh);
                                c[3][lane] = n.vmlal_s16(n.vmlal_s16(c[3][lane], a3l, bl), a3h, bh);
                            }
                        }
                    }
                    let base_c = p * NR;
                    for r in 0..4 {
                        store_panel_row(
                            [
                                n.vaddvq_s32(c[r][0]),
                                n.vaddvq_s32(c[r][1]),
                                n.vaddvq_s32(c[r][2]),
                                n.vaddvq_s32(c[r][3]),
                            ],
                            self.row_sums[m + r],
                            base_c,
                            output,
                            self.w_zps,
                            self.col_bias,
                            self.eff_scales,
                            self.add_bias,
                            &mut self.out[(m + r) * output..(m + r + 1) * output],
                        );
                    }
                }
                m += 4;
            }
            while m < rows {
                let a0_row = &a_chunks[m * row_k8..(m + 1) * row_k8];
                let rs0 = self.row_sums[m];
                for p in p_block..p_end {
                    let mut c = [zero; NR];
                    let b_panel = &b_chunks[p * panel_k8..(p + 1) * panel_k8];
                    for kb in 0..k_blocks {
                        let bk = kb * NR * 2;
                        for sub in 0..2 {
                            let a0 =
                                n.vreinterpretq_s16_u16(n.vmovl_u8(cast(a0_row[kb * 2 + sub])));
                            let (a0l, a0h) = (n.vget_low_s16(a0), n.vget_high_s16(a0));
                            for lane in 0..NR {
                                let bv = n.vmovl_s8(cast(b_panel[bk + lane * 2 + sub]));
                                c[lane] = n.vmlal_s16(
                                    n.vmlal_s16(c[lane], a0l, n.vget_low_s16(bv)),
                                    a0h,
                                    n.vget_high_s16(bv),
                                );
                            }
                        }
                    }
                    store_panel_row(
                        [
                            n.vaddvq_s32(c[0]),
                            n.vaddvq_s32(c[1]),
                            n.vaddvq_s32(c[2]),
                            n.vaddvq_s32(c[3]),
                        ],
                        rs0,
                        p * NR,
                        output,
                        self.w_zps,
                        self.col_bias,
                        self.eff_scales,
                        self.add_bias,
                        &mut self.out[m * output..(m + 1) * output],
                    );
                }
                m += 1;
            }
            p_block = p_end;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_scalar(
    a_rows: &[u8],
    row_sums: &[i32],
    b_packed: &[i8],
    input: usize,
    output: usize,
    w_zps: &[i32],
    col_bias: &[i32],
    eff_scales: &[f32],
    add_bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let rows = row_sums.len();
    let panels = output.div_ceil(NR);
    let k_blocks = input / K_BLOCK;
    let panel_stride = k_blocks * NR * K_BLOCK;

    for m in 0..rows {
        let a = &a_rows[m * input..(m + 1) * input];
        let out_row = &mut out[m * output..(m + 1) * output];
        let rs = row_sums[m];
        for p in 0..panels {
            let b_panel = &b_packed[p * panel_stride..(p + 1) * panel_stride];
            let mut dots = [0i32; NR];
            for kb in 0..k_blocks {
                let a_blk = &a[kb * K_BLOCK..(kb + 1) * K_BLOCK];
                let b_blk = &b_panel[kb * NR * K_BLOCK..(kb + 1) * NR * K_BLOCK];
                for lane in 0..NR {
                    let b_col = &b_blk[lane * K_BLOCK..(lane + 1) * K_BLOCK];
                    let mut acc = 0i32;
                    for j in 0..K_BLOCK {
                        acc += i32::from(a_blk[j]) * i32::from(b_col[j]);
                    }
                    dots[lane] += acc;
                }
            }
            store_panel_row(
                dots,
                rs,
                p * NR,
                output,
                w_zps,
                col_bias,
                eff_scales,
                add_bias,
                out_row,
            );
        }
    }
}

struct MinMaxFinite<'a>(&'a [f32]);

impl WithSimd for MinMaxFinite<'_> {
    type Output = (f32, f32, bool);

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_f32s(self.0);
        let zero = simd.splat_f32s(0.0);
        let mut lo_v = zero;
        let mut hi_v = zero;
        let mut finite_v = simd.equal_f32s(zero, zero);
        for &v in head {
            let diff = simd.sub_f32s(v, v);
            finite_v = simd.and_m32s(finite_v, simd.equal_f32s(diff, zero));
            lo_v = simd.min_f32s(lo_v, v);
            hi_v = simd.max_f32s(hi_v, v);
        }
        let mut lo = simd.reduce_min_f32s(lo_v).min(0.0);
        let mut hi = simd.reduce_max_f32s(hi_v).max(0.0);
        let lanes = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
        let mut all_finite = simd.first_true_m32s(simd.not_m32s(finite_v)) >= lanes;
        for &v in tail {
            if !v.is_finite() {
                all_finite = false;
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi, all_finite)
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct QuantizeRowsV3<'a> {
    simd: pulp::x86::V3,
    src: &'a [f32],
    input: usize,
    scale: f32,
    zp: i32,
    dst: &'a mut [u8],
    row_sums: &'a mut [i32],
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl NullaryFnOnce for QuantizeRowsV3<'_> {
    type Output = ();

    #[inline(always)]
    fn call(self) {
        let s = self.simd;
        let v_scale = s.splat_f32x8(self.scale);
        let v_zp = s.splat_i32x8(self.zp);
        let v_lo = s.splat_i32x8(0);
        let v_hi = s.splat_i32x8(255);
        let zero = s.splat_i32x8(0);

        for ((row, out_row), row_sum) in self
            .src
            .chunks_exact(self.input)
            .zip(self.dst.chunks_exact_mut(self.input))
            .zip(self.row_sums.iter_mut())
        {
            let (src16, src_tail) = as_arrays::<16, f32>(row);
            let (dst16, dst_tail) = as_arrays_mut::<16, u8>(out_row);
            let mut v_sum = zero;

            for (x16, d16) in src16.iter().zip(dst16.iter_mut()) {
                let x_lo: [f32; 8] = [
                    x16[0], x16[1], x16[2], x16[3], x16[4], x16[5], x16[6], x16[7],
                ];
                let x_hi: [f32; 8] = [
                    x16[8], x16[9], x16[10], x16[11], x16[12], x16[13], x16[14], x16[15],
                ];
                // `_mm256_cvtps_epi32` uses IEEE-754 round-to-nearest-even (ties-to-even).
                let r_lo: pulp::i32x8 = cast(
                    s.avx
                        ._mm256_cvtps_epi32(cast(s.div_f32x8(cast(x_lo), v_scale))),
                );
                let r_hi: pulp::i32x8 = cast(
                    s.avx
                        ._mm256_cvtps_epi32(cast(s.div_f32x8(cast(x_hi), v_scale))),
                );
                let c_lo = s.min_i32x8(s.max_i32x8(s.wrapping_add_i32x8(r_lo, v_zp), v_lo), v_hi);
                let c_hi = s.min_i32x8(s.max_i32x8(s.wrapping_add_i32x8(r_hi, v_zp), v_lo), v_hi);
                v_sum = s.wrapping_add_i32x8(v_sum, s.wrapping_add_i32x8(c_lo, c_hi));

                // Pack 16 clamped i32s (in [0, 255]) into 16 contiguous u8s in 4 instructions.
                let p16 = s.avx2._mm256_packus_epi32(cast(c_lo), cast(c_hi));
                let p16_ordered = s.avx2._mm256_permute4x64_epi64::<0xD8>(p16);
                let lo128 = s.avx._mm256_castsi256_si128(p16_ordered);
                let hi128 = s.avx2._mm256_extracti128_si256::<1>(p16_ordered);
                let packed: [u8; 16] = cast(s.sse2._mm_packus_epi16(lo128, hi128));
                *d16 = packed;
            }
            let mut sum = hsum_i32x8(s, v_sum);
            for (&v, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
                let q = ((v / self.scale).round_ties_even() as i32 + self.zp).clamp(0, 255);
                *d = q as u8;
                sum += q;
            }
            *row_sum = sum;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
struct AttendHeadV3<'a> {
    simd: pulp::x86::V3,
    qkv: &'a [f32],
    keys_head: &'a [f32],
    values_head: &'a [f32],
    tokens: usize,
    head: usize,
    t_start: usize,
    t_end: usize,
    scale: f32,
    out_head_rows: &'a mut [f32],
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn softmax_row_v3(s: pulp::x86::V3, probs: &mut [f32], scale: f32) -> f32 {
    let v_scale = s.splat_f32x8(scale);
    let v_min_x = s.splat_f32x8(-103.972084);
    let v_log2e = s.splat_f32x8(std::f32::consts::LOG2_E);
    let v_magic = s.splat_f32x8(12582912.0);
    let v_magic_bits = s.splat_i32x8(12582912.0_f32.to_bits() as i32);
    let v_ln2_hi = s.splat_f32x8(-0.69314575);
    let v_ln2_lo = s.splat_f32x8(-1.4286068e-06);
    let c0 = s.splat_f32x8(f32::from_bits(0x3ab4a000));
    let c1 = s.splat_f32x8(f32::from_bits(0x3c092f6e));
    let c2 = s.splat_f32x8(f32::from_bits(0x3d2aadad));
    let c3 = s.splat_f32x8(f32::from_bits(0x3e2aaa28));
    let c4 = s.splat_f32x8(f32::from_bits(0x3efffffb));
    let c5 = s.splat_f32x8(f32::from_bits(0x3f800000));
    let v_neg126 = s.splat_i32x8(-126);
    let v_127 = s.splat_i32x8(127);
    let v_126 = s.splat_i32x8(126);
    let v_sub_scale = s.splat_f32x8(f32::from_bits(1u32 << 23));
    let v_one = s.splat_f32x8(1.0);
    let zero = s.splat_f32x8(0.0);

    let (p_head, p_tail) = as_arrays_mut::<8, f32>(probs);
    let mut v_max = s.splat_f32x8(f32::NEG_INFINITY);
    for p in p_head.iter_mut() {
        let pv = s.mul_f32x8(cast(*p), v_scale);
        *p = cast(pv);
        v_max = s.max_f32x8(v_max, pv);
    }
    let max_arr: [f32; 8] = cast(v_max);
    let mut max = max_arr[0]
        .max(max_arr[1])
        .max(max_arr[2].max(max_arr[3]))
        .max(max_arr[4].max(max_arr[5]).max(max_arr[6].max(max_arr[7])));
    for p in p_tail.iter_mut() {
        *p *= scale;
        max = max.max(*p);
    }

    let v_max_splat = s.splat_f32x8(max);
    let mut sum_lo = zero;
    let mut sum_hi = zero;
    let mut lane_flip = false;
    for p in p_head.iter_mut() {
        let x = s.max_f32x8(s.sub_f32x8(cast(*p), v_max_splat), v_min_x);
        let n_magic = s.mul_add_f32x8(v_log2e, x, v_magic);
        let n_f = s.sub_f32x8(n_magic, v_magic);
        let r = s.mul_add_f32x8(n_f, v_ln2_lo, s.mul_add_f32x8(n_f, v_ln2_hi, x));
        let mut poly = s.mul_add_f32x8(c0, r, c1);
        poly = s.mul_add_f32x8(poly, r, c2);
        poly = s.mul_add_f32x8(poly, r, c3);
        poly = s.mul_add_f32x8(poly, r, c4);
        poly = s.mul_add_f32x8(poly, r, c5);
        poly = s.mul_add_f32x8(poly, r, c5);
        let n_i = s.wrapping_sub_i32x8(cast(n_magic), v_magic_bits);
        let is_sub = s.cmp_lt_i32x8(n_i, v_neg126);
        let exp_adj = s.select_i32x8(is_sub, s.wrapping_add_i32x8(n_i, v_126), n_i);
        let pow2: pulp::f32x8 = cast(
            s.avx2
                ._mm256_slli_epi32::<23>(cast(s.wrapping_add_i32x8(exp_adj, v_127))),
        );
        let extra = s.select_f32x8(is_sub, v_sub_scale, v_one);
        let e = s.mul_f32x8(s.mul_f32x8(poly, pow2), extra);
        *p = cast(e);
        if lane_flip {
            sum_hi = s.add_f32x8(sum_hi, e);
        } else {
            sum_lo = s.add_f32x8(sum_lo, e);
        }
        lane_flip = !lane_flip;
    }
    let mut sums_lo: [f32; 8] = cast(sum_lo);
    let mut sums_hi: [f32; 8] = cast(sum_hi);
    for (idx, p) in p_tail.iter_mut().enumerate() {
        let e = mlas_exp_scalar(*p - max);
        *p = e;
        if lane_flip {
            sums_hi[idx] += e;
        } else {
            sums_lo[idx] += e;
        }
    }
    let mut sums = [0.0f32; 8];
    for i in 0..8 {
        sums[i] = sums_lo[i] + sums_hi[i];
    }
    1.0 / (((sums[0] + sums[1]) + (sums[2] + sums[3]))
        + ((sums[4] + sums[5]) + (sums[6] + sums[7])))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl NullaryFnOnce for AttendHeadV3<'_> {
    type Output = ();

    #[inline(always)]
    fn call(self) {
        let s = self.simd;
        let tokens = self.tokens;
        let q_stride = 3 * 384;
        let head_off = self.head * HEAD_DIM;
        let zero = s.splat_f32x8(0.0);

        let mut probs0 = [0.0f32; MAX_POSITIONS];
        let mut probs1 = [0.0f32; MAX_POSITIONS];
        let mut probs2 = [0.0f32; MAX_POSITIONS];
        let mut probs3 = [0.0f32; MAX_POSITIONS];
        let (v_chunks, _) = as_arrays::<8, f32>(self.values_head);

        // Process 4 queries for Q*K^T keeping 8 YMM accumulators (4 queries x 16 keys) in registers.
        let mut t = self.t_start;
        while t + 4 <= self.t_end {
            let p0 = &mut probs0[..tokens];
            let p1 = &mut probs1[..tokens];
            let p2 = &mut probs2[..tokens];
            let p3 = &mut probs3[..tokens];

            let q0 = &self.qkv[t * q_stride + head_off..t * q_stride + head_off + HEAD_DIM];
            let q1 =
                &self.qkv[(t + 1) * q_stride + head_off..(t + 1) * q_stride + head_off + HEAD_DIM];
            let q2 =
                &self.qkv[(t + 2) * q_stride + head_off..(t + 2) * q_stride + head_off + HEAD_DIM];
            let q3 =
                &self.qkv[(t + 3) * q_stride + head_off..(t + 3) * q_stride + head_off + HEAD_DIM];

            let mut j = 0;
            while j + 16 <= tokens {
                let (mut a00, mut a01) = (zero, zero);
                let (mut a10, mut a11) = (zero, zero);
                let (mut a20, mut a21) = (zero, zero);
                let (mut a30, mut a31) = (zero, zero);
                for c in 0..HEAD_DIM {
                    let k_off = c * tokens + j;
                    let k0: pulp::f32x8 =
                        cast::<[f32; 8], _>(self.keys_head[k_off..k_off + 8].try_into().unwrap());
                    let k1: pulp::f32x8 = cast::<[f32; 8], _>(
                        self.keys_head[k_off + 8..k_off + 16].try_into().unwrap(),
                    );
                    let qv0 = s.splat_f32x8(q0[c]);
                    a00 = s.mul_add_f32x8(qv0, k0, a00);
                    a01 = s.mul_add_f32x8(qv0, k1, a01);
                    let qv1 = s.splat_f32x8(q1[c]);
                    a10 = s.mul_add_f32x8(qv1, k0, a10);
                    a11 = s.mul_add_f32x8(qv1, k1, a11);
                    let qv2 = s.splat_f32x8(q2[c]);
                    a20 = s.mul_add_f32x8(qv2, k0, a20);
                    a21 = s.mul_add_f32x8(qv2, k1, a21);
                    let qv3 = s.splat_f32x8(q3[c]);
                    a30 = s.mul_add_f32x8(qv3, k0, a30);
                    a31 = s.mul_add_f32x8(qv3, k1, a31);
                }
                p0[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a00));
                p0[j + 8..j + 16].copy_from_slice(&cast::<_, [f32; 8]>(a01));
                p1[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a10));
                p1[j + 8..j + 16].copy_from_slice(&cast::<_, [f32; 8]>(a11));
                p2[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a20));
                p2[j + 8..j + 16].copy_from_slice(&cast::<_, [f32; 8]>(a21));
                p3[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a30));
                p3[j + 8..j + 16].copy_from_slice(&cast::<_, [f32; 8]>(a31));
                j += 16;
            }
            if j + 8 <= tokens {
                let (mut a00, mut a10, mut a20, mut a30) = (zero, zero, zero, zero);
                for c in 0..HEAD_DIM {
                    let k_off = c * tokens + j;
                    let k0: pulp::f32x8 =
                        cast::<[f32; 8], _>(self.keys_head[k_off..k_off + 8].try_into().unwrap());
                    a00 = s.mul_add_f32x8(s.splat_f32x8(q0[c]), k0, a00);
                    a10 = s.mul_add_f32x8(s.splat_f32x8(q1[c]), k0, a10);
                    a20 = s.mul_add_f32x8(s.splat_f32x8(q2[c]), k0, a20);
                    a30 = s.mul_add_f32x8(s.splat_f32x8(q3[c]), k0, a30);
                }
                p0[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a00));
                p1[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a10));
                p2[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a20));
                p3[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a30));
                j += 8;
            }
            while j < tokens {
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for c in 0..HEAD_DIM {
                    let k = self.keys_head[c * tokens + j];
                    a0 = q0[c].mul_add(k, a0);
                    a1 = q1[c].mul_add(k, a1);
                    a2 = q2[c].mul_add(k, a2);
                    a3 = q3[c].mul_add(k, a3);
                }
                p0[j] = a0;
                p1[j] = a1;
                p2[j] = a2;
                p3[j] = a3;
                j += 1;
            }

            let inv0 = softmax_row_v3(s, p0, self.scale);
            let inv1 = softmax_row_v3(s, p1, self.scale);
            let inv2 = softmax_row_v3(s, p2, self.scale);
            let inv3 = softmax_row_v3(s, p3, self.scale);

            // P * V in two 2-query pairs: 8 YMM accumulators + 2 w + 1 v = 11 YMMs (zero spills).
            for (pair_idx, (pa, pb, inva, invb)) in [
                (p0 as &[f32], p1 as &[f32], inv0, inv1),
                (p2 as &[f32], p3 as &[f32], inv2, inv3),
            ]
            .into_iter()
            .enumerate()
            {
                let (mut o00, mut o01, mut o02, mut o03) = (zero, zero, zero, zero);
                let (mut o10, mut o11, mut o12, mut o13) = (zero, zero, zero, zero);
                for ((&pra, &prb), v4) in
                    pa.iter().zip(pb.iter()).zip(as_arrays::<4, _>(v_chunks).0)
                {
                    let wa = s.splat_f32x8(pra * inva);
                    let wb = s.splat_f32x8(prb * invb);

                    let v0 = cast(v4[0]);
                    o00 = s.mul_add_f32x8(wa, v0, o00);
                    o10 = s.mul_add_f32x8(wb, v0, o10);

                    let v1 = cast(v4[1]);
                    o01 = s.mul_add_f32x8(wa, v1, o01);
                    o11 = s.mul_add_f32x8(wb, v1, o11);

                    let v2 = cast(v4[2]);
                    o02 = s.mul_add_f32x8(wa, v2, o02);
                    o12 = s.mul_add_f32x8(wb, v2, o12);

                    let v3 = cast(v4[3]);
                    o03 = s.mul_add_f32x8(wa, v3, o03);
                    o13 = s.mul_add_f32x8(wb, v3, o13);
                }

                let rel = (t - self.t_start) + pair_idx * 2;
                let (out0, _) = as_arrays_mut::<8, f32>(
                    &mut self.out_head_rows[rel * HEAD_DIM..(rel + 1) * HEAD_DIM],
                );
                out0[0] = cast(o00);
                out0[1] = cast(o01);
                out0[2] = cast(o02);
                out0[3] = cast(o03);
                let (out1, _) = as_arrays_mut::<8, f32>(
                    &mut self.out_head_rows[(rel + 1) * HEAD_DIM..(rel + 2) * HEAD_DIM],
                );
                out1[0] = cast(o10);
                out1[1] = cast(o11);
                out1[2] = cast(o12);
                out1[3] = cast(o13);
            }
            t += 4;
        }

        while t < self.t_end {
            let p0 = &mut probs0[..tokens];
            let q0 = &self.qkv[t * q_stride + head_off..t * q_stride + head_off + HEAD_DIM];
            let mut j = 0;
            while j + 8 <= tokens {
                let mut a0 = zero;
                for (c, &qc) in q0.iter().enumerate() {
                    let k_off = c * tokens + j;
                    let k0: pulp::f32x8 =
                        cast::<[f32; 8], _>(self.keys_head[k_off..k_off + 8].try_into().unwrap());
                    a0 = s.mul_add_f32x8(s.splat_f32x8(qc), k0, a0);
                }
                p0[j..j + 8].copy_from_slice(&cast::<_, [f32; 8]>(a0));
                j += 8;
            }
            while j < tokens {
                let mut a0 = 0.0f32;
                for (c, &qc) in q0.iter().enumerate() {
                    a0 = qc.mul_add(self.keys_head[c * tokens + j], a0);
                }
                p0[j] = a0;
                j += 1;
            }
            let inv0 = softmax_row_v3(s, p0, self.scale);
            let (mut o00, mut o01, mut o02, mut o03) = (zero, zero, zero, zero);
            for (&pr0, v4) in p0.iter().zip(as_arrays::<4, _>(v_chunks).0) {
                let w0 = s.splat_f32x8(pr0 * inv0);
                o00 = s.mul_add_f32x8(w0, cast(v4[0]), o00);
                o01 = s.mul_add_f32x8(w0, cast(v4[1]), o01);
                o02 = s.mul_add_f32x8(w0, cast(v4[2]), o02);
                o03 = s.mul_add_f32x8(w0, cast(v4[3]), o03);
            }
            let rel = t - self.t_start;
            let (out0, _) = as_arrays_mut::<8, f32>(
                &mut self.out_head_rows[rel * HEAD_DIM..(rel + 1) * HEAD_DIM],
            );
            out0[0] = cast(o00);
            out0[1] = cast(o01);
            out0[2] = cast(o02);
            out0[3] = cast(o03);
            t += 1;
        }
    }
}

struct AttendHeadGeneric<'a> {
    qkv: &'a [f32],
    keys_head: &'a [f32],
    values_head: &'a [f32],
    tokens: usize,
    head: usize,
    t_start: usize,
    t_end: usize,
    scale: f32,
    out_head_rows: &'a mut [f32],
}

impl WithSimd for AttendHeadGeneric<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let tokens = self.tokens;
        let q_stride = 3 * 384;
        let head_off = self.head * HEAD_DIM;
        let v_scale = simd.splat_f32s(self.scale);
        let mut probs_buf = [0.0f32; MAX_POSITIONS];

        for t in self.t_start..self.t_end {
            let probs = &mut probs_buf[..tokens];
            probs.fill(0.0);
            let q0 = &self.qkv[t * q_stride + head_off..t * q_stride + head_off + HEAD_DIM];
            for (&q, k_row) in q0.iter().zip(self.keys_head.chunks_exact(tokens)) {
                let qv = simd.splat_f32s(q);
                let (ph, pt) = S::as_mut_simd_f32s(probs);
                let (kh, kt) = S::as_simd_f32s(k_row);
                for (p, &k) in ph.iter_mut().zip(kh.iter()) {
                    *p = simd.mul_add_f32s(qv, k, *p);
                }
                for (p, &k) in pt.iter_mut().zip(kt.iter()) {
                    *p = q.mul_add(k, *p);
                }
            }
            let (ph, pt) = S::as_mut_simd_f32s(probs);
            let mut v_max = simd.splat_f32s(f32::NEG_INFINITY);
            for p in ph.iter_mut() {
                *p = simd.mul_f32s(*p, v_scale);
                v_max = simd.max_f32s(v_max, *p);
            }
            let mut max = simd.reduce_max_f32s(v_max);
            for p in pt.iter_mut() {
                *p *= self.scale;
                max = max.max(*p);
            }
            let mut sums = [0.0_f32; 16];
            for (idx, p) in probs.iter_mut().enumerate() {
                *p = mlas_exp_scalar(*p - max);
                sums[idx % 16] += *p;
            }
            for idx in 0..8 {
                sums[idx] += sums[idx + 8];
            }
            let inv = 1.0
                / (((sums[0] + sums[1]) + (sums[2] + sums[3]))
                    + ((sums[4] + sums[5]) + (sums[6] + sums[7])));

            let mut acc_buf = [0.0f32; HEAD_DIM];
            let (ah, at) = S::as_mut_simd_f32s(&mut acc_buf);
            for (&p, v_row) in probs.iter().zip(self.values_head.chunks_exact(HEAD_DIM)) {
                let w = p * inv;
                let wv = simd.splat_f32s(w);
                let (vh, vt) = S::as_simd_f32s(v_row);
                for (o, &v) in ah.iter_mut().zip(vh.iter()) {
                    *o = simd.mul_add_f32s(wv, v, *o);
                }
                for (o, &v) in at.iter_mut().zip(vt.iter()) {
                    *o = w.mul_add(v, *o);
                }
            }
            let rel = t - self.t_start;
            self.out_head_rows[rel * HEAD_DIM..(rel + 1) * HEAD_DIM].copy_from_slice(&acc_buf);
        }
    }
}

struct GeluSmoothRows<'a> {
    rows: &'a mut [f32],
    bias: &'a [f32],
    smooth: &'a [f32],
}

impl WithSimd for GeluSmoothRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let width = self.bias.len();
        let (b_head, b_tail) = S::as_simd_f32s(self.bias);
        let (s_head, s_tail) = S::as_simd_f32s(self.smooth);

        let v_half = simd.splat_f32s(0.5);
        let v_one = simd.splat_f32s(1.0);
        let v_inv_sqrt2 = simd.splat_f32s(std::f32::consts::FRAC_1_SQRT_2);
        let v_cap = simd.splat_f32s(3.925);
        let v_thresh = simd.splat_f32s(0.921875);
        let v_sign_mask = simd.splat_u32s(0x8000_0000);
        let v_abs_mask = simd.splat_u32s(0x7fff_ffff);
        let v_log2e = simd.splat_f32s(std::f32::consts::LOG2_E);
        let v_magic = simd.splat_f32s(12582912.0);
        let v_magic_bits = simd.splat_i32s(12582912.0_f32.to_bits() as i32);
        let v_shift23 = simd.splat_u32s(23);
        let v_ln2_hi = simd.splat_f32s(-0.69314575);
        let v_ln2_lo = simd.splat_f32s(-1.4286068e-06);
        let v_127 = simd.splat_i32s(127);

        let l0 = simd.splat_f32s(-0.00059910497);
        let l1 = simd.splat_f32s(0.004993396);
        let l2 = simd.splat_f32s(-0.026766734);
        let l3 = simd.splat_f32s(0.112818025);
        let l4 = simd.splat_f32s(-0.37612486);
        let l5 = simd.splat_f32s(0.12837915);

        let h0 = simd.splat_f32s(1.7294893e-05);
        let h1 = simd.splat_f32s(-0.00038320868);
        let h2 = simd.splat_f32s(0.0038839343);
        let h3 = simd.splat_f32s(-0.02425456);
        let h4 = simd.splat_f32s(0.10677785);
        let h5 = simd.splat_f32s(0.6348467);
        let h6 = simd.splat_f32s(0.12871751);

        let e0 = simd.splat_f32s(0.0013831981);
        let e1 = simd.splat_f32s(0.0083755);
        let e2 = simd.splat_f32s(0.04166895);
        let e3 = simd.splat_f32s(0.16666447);
        let e4 = simd.splat_f32s(0.49999985);

        for row in self.rows.chunks_exact_mut(width) {
            let (r_head, r_tail) = S::as_mut_simd_f32s(row);
            for ((r, &b), &sm) in r_head.iter_mut().zip(b_head.iter()).zip(s_head.iter()) {
                let x = simd.add_f32s(*r, b);
                let z = simd.mul_f32s(x, v_inv_sqrt2);
                let a = simd.min_f32s(simd.abs_f32s(z), v_cap);
                let is_lo = simd.less_than_or_equal_f32s(a, v_thresh);

                let a2 = simd.mul_f32s(a, a);
                let mut rl = simd.mul_add_f32s(l0, a2, l1);
                rl = simd.mul_add_f32s(rl, a2, l2);
                rl = simd.mul_add_f32s(rl, a2, l3);
                rl = simd.mul_add_f32s(rl, a2, l4);
                rl = simd.mul_add_f32s(rl, a2, l5);
                let erf_lo = simd.mul_add_f32s(rl, a, a);

                let mut rh = simd.mul_add_f32s(h0, a, h1);
                rh = simd.mul_add_f32s(rh, a, h2);
                rh = simd.mul_add_f32s(rh, a, h3);
                rh = simd.mul_add_f32s(rh, a, h4);
                rh = simd.mul_add_f32s(rh, a, h5);
                rh = simd.mul_add_f32s(rh, a, h6);
                let e = simd.neg_f32s(simd.mul_add_f32s(rh, a, a));
                let n_magic = simd.mul_add_f32s(v_log2e, e, v_magic);
                let n_f = simd.sub_f32s(n_magic, v_magic);
                let fx = simd.mul_add_f32s(n_f, v_ln2_lo, simd.mul_add_f32s(n_f, v_ln2_hi, e));
                let mut y = simd.mul_add_f32s(e0, fx, e1);
                y = simd.mul_add_f32s(y, fx, e2);
                y = simd.mul_add_f32s(y, fx, e3);
                y = simd.mul_add_f32s(y, fx, e4);
                y = simd.mul_add_f32s(y, fx, v_one);
                y = simd.mul_add_f32s(y, fx, v_one);
                let n_i = simd.sub_i32s(simd.transmute_i32s_f32s(n_magic), v_magic_bits);
                let pow2 = simd.transmute_f32s_u32s(simd.wrapping_dyn_shl_u32s(
                    simd.transmute_u32s_i32s(simd.add_i32s(n_i, v_127)),
                    v_shift23,
                ));
                let erf_hi = simd.sub_f32s(v_one, simd.mul_f32s(y, pow2));

                let erf_abs = simd.select_f32s(is_lo, erf_lo, erf_hi);
                let sign = simd.and_u32s(simd.transmute_u32s_f32s(z), v_sign_mask);
                let erf = simd.transmute_f32s_u32s(simd.or_u32s(
                    simd.and_u32s(v_abs_mask, simd.transmute_u32s_f32s(erf_abs)),
                    sign,
                ));
                let g = simd.mul_f32s(simd.mul_f32s(v_half, x), simd.add_f32s(v_one, erf));
                *r = simd.mul_f32s(g, sm);
            }

            for ((r, &b), &sm) in r_tail.iter_mut().zip(b_tail.iter()).zip(s_tail.iter()) {
                let x = *r + b;
                let g = 0.5 * x * (1.0 + mlas_erf_scalar(x * std::f32::consts::FRAC_1_SQRT_2));
                *r = g * sm;
            }
        }
    }
}

struct LayerNormRows<'a> {
    rows: &'a mut [f32],
    residual: Option<&'a [f32]>,
    add_bias: Option<&'a [f32]>,
    weight: &'a [f32],
    bias: &'a [f32],
}

impl WithSimd for LayerNormRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let width = self.weight.len();
        let inv_w = width as f32;
        let (w_head, w_tail) = S::as_simd_f32s(self.weight);
        let (b_head, b_tail) = S::as_simd_f32s(self.bias);

        for (idx, row) in self.rows.chunks_exact_mut(width).enumerate() {
            if let (Some(res), Some(ab)) = (self.residual, self.add_bias) {
                let r_slice = &res[idx * width..(idx + 1) * width];
                let (o_h, o_t) = S::as_mut_simd_f32s(row);
                let (r_h, r_t) = S::as_simd_f32s(r_slice);
                let (a_h, a_t) = S::as_simd_f32s(ab);
                for ((v, &r), &b) in o_h.iter_mut().zip(r_h.iter()).zip(a_h.iter()) {
                    *v = simd.add_f32s(simd.add_f32s(*v, r), b);
                }
                for ((v, &r), &b) in o_t.iter_mut().zip(r_t.iter()).zip(a_t.iter()) {
                    *v = *v + r + b;
                }
            }
            // Match ORT CPU E[x²] - E[x]² left-to-right reduction order; reassociation shifts bins.
            let mean = row.iter().sum::<f32>() / inv_w;
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / inv_w;
            let dev = (mean_sq - mean * mean + 1e-12).sqrt();
            let v_mean = simd.splat_f32s(mean);
            let v_dev = simd.splat_f32s(dev);
            let (o_h, o_t) = S::as_mut_simd_f32s(row);
            for ((v, &w), &b) in o_h.iter_mut().zip(w_head.iter()).zip(b_head.iter()) {
                let norm = simd.div_f32s(simd.sub_f32s(*v, v_mean), v_dev);
                *v = simd.add_f32s(simd.mul_f32s(norm, w), b);
            }
            for ((v, &w), &b) in o_t.iter_mut().zip(w_tail.iter()).zip(b_tail.iter()) {
                *v = (*v - mean) / dev * w + b;
            }
        }
    }
}

fn horner(x: f32, init: f32, coeffs: &[f32]) -> f32 {
    coeffs.iter().fold(init, |acc, &c| acc.mul_add(x, c))
}

fn mlas_erf_scalar(x: f32) -> f32 {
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

fn mlas_exp_scalar(x: f32) -> f32 {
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
