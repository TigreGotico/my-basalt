// src/models/nemotronh/kernels/ops.hpp - the nemotronh layers' own kernels: the Mamba-2 mixer (its causal conv, the
// selective scan, the gated group norm), attention over 128-wide heads with no positional encoding and relu^2; the expert
// block's kernels are basalt/kernels/expert_sum.hpp's.
//
// Every activation is fp32 and every pointer device memory unless said otherwise; `stream` orders the launches.
#pragma once

#include "basalt/kernels/expert_sum.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemotronh {

// ---- Mamba-2 ------------------------------------------------------------------------------------------------------

/// The causal conv of a window and SiLU: out[t][c] = silu(bias[c] + sum_k w[c][k] * x(t - (K-1) + k)), where x(j) is
/// row j of `in` (rows `ld` floats apart) for j >= 0 and history row (K-1) + j before the window. `hist` [K-1][C] holds
/// the K-1 inputs before the window; `conv_hist_update` moves it on.
void mamba_conv(const float* in, int ld, const float* w, const float* bias, const float* hist, float* out, int T, int C,
                int K, cudaStream_t stream);
/// `hist` [K-1][C] becomes the last K-1 inputs of [hist ; the window's rows].
void conv_hist_update(float* hist, const float* in, int ld, int T, int C, int K, cudaStream_t stream);

/// The selective scan over a window, one token after the other, the FP32 state carried in `state` [H][P][N]:
///   dt = softplus(dt_raw[t][h] + dt_bias[h]),  S = exp(dt A[h]) S + dt x[t][h] B[t][g]^T,
///   y[t][h][p] = sum_n S[p][n] C[t][g][n] + D[h] x[t][h][p],  g = h / (H / G).
/// `xbc` [T][H*P + 2*G*N] is the conv's output (x, then B, then C); `dt_raw` rows are `ld_dt` floats apart; `y` [T][H*P].
/// N is a multiple of 32 and P * N / 32 at most 1024.  With `next`, the state after the rows goes there and `state` stays as
/// it was (a drafted window, whose rejected rows are taken back by a scan of the kept ones from `state`).
void ssd_scan(const float* xbc, const float* dt_raw, int ld_dt, const float* A, const float* D, const float* dt_bias,
              float* state, float* y, int T, int H, int P, int G, int N, cudaStream_t stream, float* next = nullptr);

/// out[t][i] = w[i] * rmsnorm_group(y[t][i] * silu(z[t][i])), the RMS taken over each of `groups` equal runs of `n`.
/// `z` rows are `ld_z` floats apart.
void gated_group_norm(const float* y, const float* z, int ld_z, const float* w, float* out, int T, int n, int groups,
                      float eps, cudaStream_t stream);

// ---- attention ----------------------------------------------------------------------------------------------------

/// Rows t of `k` and `v` [T][n_kv][hd] into the fp16 cache [cell][n_kv][hd] at cell pos0 + t.
void kv_write(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int64_t pos0, int T, int n_kv, int hd,
              cudaStream_t stream);

/// For head counts the shared kernel does not take (attn128_heads_ok). Causal attention: row t (cell pos0 + t) of q [T][n_head][hd] over cells 0 .. pos0 + t of its KV head (head h reads
/// KV head h / (n_head / n_kv)), softmax at scale 1/sqrt(hd); out [T][n_head][hd]. hd is 128.
void attn128(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int64_t pos0, int T, int n_head, int n_kv,
             cudaStream_t stream);

// ---- the MLPs -----------------------------------------------------------------------------------------------------

/// x[i] = max(x[i], 0)^2.
void relu2(float* x, int64_t n, cudaStream_t stream);

// ---- the expert block and a prompt chunk's experts: the shared kernels -------------------------------------------

using kernels::ExpertPlan;
using kernels::kBlockTokens;
using kernels::kMaxExpertsPerToken;
using kernels::kMaxSumRows;
using kernels::kPlanWords;
using kernels::load_weighted_sum_block;
using kernels::put_words;
using kernels::relu2_rows;
using kernels::RowPtrs;
using kernels::scatter_rows_add;
using kernels::weighted_sum_block;

}  // namespace basalt::models::nemotronh
