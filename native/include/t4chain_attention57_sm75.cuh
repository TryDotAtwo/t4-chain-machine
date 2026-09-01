#pragma once

#include <cuda_fp16.h>
#include <mma.h>

namespace t4chain::e2e57 {

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return __shfl_sync(0xffffffff, value, 0);
}

// Exact 57-row causal GQA. Two four-warp groups evaluate two query heads at a
// time and share one K/V head. Padding exists only inside WMMA scratch.
template <int Width>
__global__ void causal_gqa57_two_groups(const half* qkv, half* context,
                                         int parents) {
  using namespace nvcuda;
  constexpr int Tokens = 57, Padded = 64, HeadDim = 32;
  constexpr int Heads = Width / HeadDim, QkvWidth = Width + 2 * HeadDim;
  constexpr int Groups = 2, WarpsPerGroup = 4;
  static_assert(Width % 64 == 0, "two-group GQA needs an even head count");
  __shared__ half sk[Padded * HeadDim];
  __shared__ half sv[Padded * HeadDim];
  __shared__ half score_prob[Groups][Padded * Padded];
  __shared__ half tail_pv[Groups][2][16 * 16];
  // Global QKV has exactly 57 rows. Only the final Q tile needs padding;
  // keep full tiles in global memory and preserve the two-group WMMA order.
  __shared__ __align__(32) half tail_q[Groups][16 * HeadDim];
  const int parent = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
  const int lane = tid & 31, group = warp / WarpsPerGroup;
  const int group_warp = warp % WarpsPerGroup;
  if (parent >= parents) return;
  const half* base = qkv + parent * Tokens * QkvWidth;
  for (int i = tid; i < Padded * HeadDim; i += blockDim.x) {
    const int token = i / HeadDim, dim = i % HeadDim;
    sk[i] = token < Tokens ? base[token * QkvWidth + Width + dim] : half(0);
    sv[i] = token < Tokens ? base[token * QkvWidth + Width + HeadDim + dim] : half(0);
  }
  for (int head_base = 0; head_base < Heads; head_base += Groups) {
    const int head = head_base + group;
    for (int i = group_warp * 32 + lane; i < 16 * HeadDim;
         i += WarpsPerGroup * 32) {
      const int token = 48 + i / HeadDim, dim = i % HeadDim;
      tail_q[group][i] = token < Tokens
          ? base[token * QkvWidth + head * HeadDim + dim] : half(0);
    }
    __syncthreads();
    constexpr int tiles[10] = {0, 4, 5, 8, 9, 10, 12, 13, 14, 15};
    for (int ti = group_warp; ti < 10; ti += WarpsPerGroup) {
      const int tile = tiles[ti], tm = tile >> 2, tn = tile & 3;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
      wmma::fragment<wmma::accumulator, 16, 16, 16, half> c;
      wmma::fill_fragment(c, 0.f);
      for (int kk = 0; kk < 2; ++kk) {
        if (tm == 3)
          wmma::load_matrix_sync(a, tail_q[group] + kk * 16, HeadDim);
        else
          wmma::load_matrix_sync(a, base + tm * 16 * QkvWidth + head * HeadDim + kk * 16, QkvWidth);
        wmma::load_matrix_sync(b, sk + tn * 16 * HeadDim + kk * 16, HeadDim);
        wmma::mma_sync(c, a, b, c);
      }
      for (int i = 0; i < c.num_elements; ++i) c.x[i] *= 0.1767766952966369f;
      wmma::store_matrix_sync(score_prob[group] + tm * 16 * Padded + tn * 16,
                              c, Padded, wmma::mem_row_major);
    }
    __syncthreads();
    for (int query = group_warp; query < Padded; query += WarpsPerGroup) {
      const float x0 = query < Tokens && lane <= query
                           ? __half2float(score_prob[group][query * Padded + lane]) : -3.4e38f;
      const float x1 = query < Tokens && lane + 32 <= query
                           ? __half2float(score_prob[group][query * Padded + lane + 32]) : -3.4e38f;
      float maximum = fmaxf(x0, x1);
      for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
      maximum = __shfl_sync(0xffffffff, maximum, 0);
      const float p0 = x0 < -1e30f ? 0.f : __expf(x0 - maximum);
      const float p1 = x1 < -1e30f ? 0.f : __expf(x1 - maximum);
      // Padded queries have p0=p1=0. Keep their probabilities zero instead
      // of forming 0/0; valid rows retain exactly the original normalization.
      const float denominator = query < Tokens ? warp_sum(p0 + p1) : 1.f;
      score_prob[group][query * Padded + lane] = __float2half_rn(p0 / denominator);
      score_prob[group][query * Padded + lane + 32] = __float2half_rn(p1 / denominator);
    }
    __syncthreads();
    for (int tile = group_warp; tile < 8; tile += WarpsPerGroup) {
      const int tm = tile >> 1, tn = tile & 1;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
      wmma::fragment<wmma::accumulator, 16, 16, 16, half> c;
      wmma::fill_fragment(c, 0.f);
      for (int kk = 0; kk < 4; ++kk) {
        wmma::load_matrix_sync(a, score_prob[group] + tm * 16 * Padded + kk * 16, Padded);
        wmma::load_matrix_sync(b, sv + kk * 16 * HeadDim + tn * 16, HeadDim);
        wmma::mma_sync(c, a, b, c);
      }
      if (tm < 3) {
        wmma::store_matrix_sync(context + (parent * Tokens + tm * 16) * Width +
                                    head * HeadDim + tn * 16,
                                c, Width, wmma::mem_row_major);
      } else {
        wmma::store_matrix_sync(tail_pv[group][tn], c, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < (Tokens - 48) * 16; i += 32) {
          const int row = i / 16, col = i % 16;
          context[(parent * Tokens + 48 + row) * Width + head * HeadDim + tn * 16 + col] =
              tail_pv[group][tn][i];
        }
      }
    }
    __syncthreads();
  }
}

// Alternative scheduling only: one CTA owns one (parent, query-head).  The
// arithmetic order matches the WMMA baseline, while the larger grid trades
// repeated K/V reads for more independent work on SM75.
template <int Width>
__global__ void causal_gqa57_parent_head(const half* qkv, half* context,
                                         int parents) {
  using namespace nvcuda;
  constexpr int Tokens = 57, Padded = 64, HeadDim = 32;
  constexpr int Heads = Width / HeadDim, QkvWidth = Width + 2 * HeadDim;
  __shared__ half sq[Padded * HeadDim];
  __shared__ half sk[Padded * HeadDim];
  __shared__ half sv[Padded * HeadDim];
  __shared__ half pv[Padded * HeadDim];
  __shared__ half score_prob[Padded * Padded];
  const int parent_head = blockIdx.x;
  const int parent = parent_head / Heads, head = parent_head % Heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (parent >= parents) return;
  const half* base = qkv + parent * Tokens * QkvWidth;
  for (int i = tid; i < Padded * HeadDim; i += blockDim.x) {
    const int token = i / HeadDim, dim = i % HeadDim;
    sq[i] = token < Tokens ? base[token * QkvWidth + head * HeadDim + dim] : half(0);
    sk[i] = token < Tokens ? base[token * QkvWidth + Width + dim] : half(0);
    sv[i] = token < Tokens ? base[token * QkvWidth + Width + HeadDim + dim] : half(0);
  }
  __syncthreads();
  constexpr int tiles[10] = {0, 4, 5, 8, 9, 10, 12, 13, 14, 15};
  for (int ti = warp; ti < 10; ti += 8) {
    const int tile = tiles[ti], tm = tile >> 2, tn = tile & 3;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c;
    wmma::fill_fragment(c, 0.f);
    for (int kk = 0; kk < 2; ++kk) {
      wmma::load_matrix_sync(a, sq + tm * 16 * HeadDim + kk * 16, HeadDim);
      wmma::load_matrix_sync(b, sk + tn * 16 * HeadDim + kk * 16, HeadDim);
      wmma::mma_sync(c, a, b, c);
    }
    for (int i = 0; i < c.num_elements; ++i) c.x[i] *= 0.1767766952966369f;
    wmma::store_matrix_sync(score_prob + tm * 16 * Padded + tn * 16,
                            c, Padded, wmma::mem_row_major);
  }
  __syncthreads();
  for (int query = warp; query < Padded; query += 8) {
    const float x0 = query < Tokens && lane <= query
                         ? __half2float(score_prob[query * Padded + lane]) : -3.4e38f;
    const float x1 = query < Tokens && lane + 32 <= query
                         ? __half2float(score_prob[query * Padded + lane + 32]) : -3.4e38f;
    float maximum = fmaxf(x0, x1);
    for (int offset = 16; offset; offset >>= 1)
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    const float p0 = x0 < -1e30f ? 0.f : __expf(x0 - maximum);
    const float p1 = x1 < -1e30f ? 0.f : __expf(x1 - maximum);
    const float denominator = warp_sum(p0 + p1);
    score_prob[query * Padded + lane] = __float2half_rn(p0 / denominator);
    score_prob[query * Padded + lane + 32] = __float2half_rn(p1 / denominator);
  }
  __syncthreads();
  {
    const int tm = warp >> 1, tn = warp & 1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c;
    wmma::fill_fragment(c, 0.f);
    for (int kk = 0; kk < 4; ++kk) {
      wmma::load_matrix_sync(a, score_prob + tm * 16 * Padded + kk * 16, Padded);
      wmma::load_matrix_sync(b, sv + kk * 16 * HeadDim + tn * 16, HeadDim);
      wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(pv + tm * 16 * HeadDim + tn * 16,
                            c, HeadDim, wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = tid; i < Tokens * HeadDim; i += blockDim.x) {
    const int token = i / HeadDim, dim = i % HeadDim;
    context[(parent * Tokens + token) * Width + head * HeadDim + dim] = pv[i];
  }
}

}  // namespace t4chain::e2e57
