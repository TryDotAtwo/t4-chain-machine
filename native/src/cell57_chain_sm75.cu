#include "t4chain_cell57_sm75.h"

#include <algorithm>
#include <cfloat>
#include <mma.h>

namespace t4chain::cell57 {
namespace {
using S = Sm75Shape;
using namespace nvcuda;

__device__ __forceinline__ float warp_sum(float x) {
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
  return __shfl_sync(0xffffffff, x, 0);
}

__device__ __forceinline__ float decode_mxfp4(const std::uint8_t* packed,
                                               const std::uint8_t* scales,
                                               int index) {
  constexpr float level[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const std::uint8_t byte = packed[index >> 1];
  const int code = (index & 1) ? byte >> 4 : byte & 15;
  const std::uint8_t exponent = scales[index >> 5];
  const float scale = __uint_as_float(exponent ? std::uint32_t(exponent) << 23
                                                : 0x00400000u);
  return (code & 8 ? -1.f : 1.f) * level[code & 7] * scale;
}

__device__ void normalize_tile(const half* hidden, const half* embedding,
                               const half* norm, half* tile, int row0) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int local_row = warp; local_row < S::kTokenTile; local_row += 8) {
    const int row = row0 + local_row;
    float values[8], square = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = lane + j * 32;
      values[j] = row < S::kTokens
                      ? __half2float(hidden[row * S::kWidth + col]) +
                            (embedding ? __half2float(embedding[col]) : 0.f)
                      : 0.f;
      square += values[j] * values[j];
    }
    const float inv = rsqrtf(warp_sum(square) / S::kWidth + 1e-5f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = lane + j * 32;
      tile[local_row * S::kWidth + col] =
          __float2half_rn(values[j] * inv * __half2float(norm[col]));
    }
  }
  __syncthreads();
}

__device__ void fp16_project(const half* a, const half* weights, float* output,
                             int columns, int leading_output) {
  const int warp = threadIdx.x >> 5;
  const int tiles = columns / 16;
  for (int output_tile = warp; output_tile < tiles; output_tile += 8) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    for (int k0 = 0; k0 < S::kWidth; k0 += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
      wmma::load_matrix_sync(af, a + k0, S::kWidth);
      wmma::load_matrix_sync(bf, weights + output_tile * 16 * S::kWidth + k0,
                             S::kWidth);
      wmma::mma_sync(c, af, bf, c);
    }
    wmma::store_matrix_sync(output + output_tile * 16, c, leading_output,
                            wmma::mem_row_major);
  }
  __syncthreads();
}

__device__ void decode_b_tile(const std::uint8_t* packed,
                              const std::uint8_t* scales, half* btiles,
                              int input_width, int input0, int output0) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  half* tile = btiles + warp * 16 * 16;
  for (int i = lane; i < 256; i += 32) {
    const int out = i / 16, in = i % 16;
    const int index = (output0 + warp * 16 + out) * input_width + input0 + in;
    tile[out * 16 + in] = __float2half_rn(decode_mxfp4(packed, scales, index));
  }
  __syncthreads();
}

__device__ void mxfp4_ffn(const half* normalized, half* activation,
                          half* btiles, float* output,
                          const std::uint8_t* gate_up_packed,
                          const std::uint8_t* gate_up_scales,
                          const std::uint8_t* down_packed,
                          const std::uint8_t* down_scales) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> down0, down1;
  wmma::fill_fragment(down0, 0.f);
  wmma::fill_fragment(down1, 0.f);

  for (int f0 = 0; f0 < S::kFfn; f0 += S::kFfnTile) {
    // Four warps produce gate[f0:f0+64], four produce up[f0:f0+64].
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> gu;
    wmma::fill_fragment(gu, 0.f);
    for (int k0 = 0; k0 < S::kWidth; k0 += 16) {
      const int output0 = warp < 4 ? f0 : S::kFfn + f0;
      const int local_warp = warp & 3;
      half* bt = btiles + warp * 256;
      for (int i = lane; i < 256; i += 32) {
        const int out = i / 16, in = i % 16;
        const int index = (output0 + local_warp * 16 + out) * S::kWidth + k0 + in;
        bt[out * 16 + in] =
            __float2half_rn(decode_mxfp4(gate_up_packed, gate_up_scales, index));
      }
      __syncthreads();
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
      wmma::load_matrix_sync(af, normalized + k0, S::kWidth);
      wmma::load_matrix_sync(bf, bt, 16);
      wmma::mma_sync(gu, af, bf, gu);
      __syncthreads();
    }
    wmma::store_matrix_sync(output + warp * 16, gu, 2 * S::kFfnTile,
                            wmma::mem_row_major);
    __syncthreads();

    for (int i = threadIdx.x; i < S::kTokenTile * S::kFfnTile;
         i += blockDim.x) {
      const int row = i / S::kFfnTile, col = i % S::kFfnTile;
      const float gate = output[row * (2 * S::kFfnTile) + col];
      const float up = output[row * (2 * S::kFfnTile) + S::kFfnTile + col];
      activation[i] = __float2half_rn((gate / (1.f + __expf(-gate))) * up);
    }
    __syncthreads();

    // Each warp owns two 16-column Down tiles. Accumulators live in registers
    // across all sixteen FFN chunks.
    for (int k_local = 0; k_local < S::kFfnTile; k_local += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
      wmma::load_matrix_sync(af, activation + k_local, S::kFfnTile);
      for (int pass = 0; pass < 2; ++pass) {
        decode_b_tile(down_packed, down_scales, btiles, S::kFfn,
                      f0 + k_local, pass * 128);
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
        wmma::load_matrix_sync(bf, btiles + warp * 256, 16);
        if (pass == 0)
          wmma::mma_sync(down0, af, bf, down0);
        else
          wmma::mma_sync(down1, af, bf, down1);
        __syncthreads();
      }
    }
  }
  wmma::store_matrix_sync(output + warp * 16, down0, S::kWidth,
                          wmma::mem_row_major);
  wmma::store_matrix_sync(output + (warp + 8) * 16, down1, S::kWidth,
                          wmma::mem_row_major);
  __syncthreads();
}

__global__ __launch_bounds__(S::kThreads, 1) void chain_kernel(ChainArgs args) {
  extern __shared__ __align__(16) unsigned char raw[];
  half* hidden = reinterpret_cast<half*>(raw);
  half* kv = hidden + S::kTokens * S::kWidth;
  float* accumulator = reinterpret_cast<float*>(kv + 2 * S::kTokens * S::kHeadDim);
  half* tile = reinterpret_cast<half*>(accumulator + S::kTokenTile * S::kWidth);
  float* logits = reinterpret_cast<float*>(tile + S::kTokenTile * S::kWidth);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  for (int parent = blockIdx.x; parent < args.parent_count; parent += gridDim.x) {
    for (int i = threadIdx.x; i < S::kTokens * S::kWidth; i += blockDim.x)
      hidden[i] = args.input[parent * S::kTokens * S::kWidth + i];
    __syncthreads();

    for (int step = 0; step < S::kSteps; ++step) {
      const int cell = step / S::kBaseRepeats;
      const half* embedding = args.step_embeddings + step * S::kWidth;
      const half* anorm = args.attention_norms + step * S::kWidth;
      const half* mnorm = args.mlp_norms + step * S::kWidth;
      const half* qkvw = args.qkv_weights + cell * (S::kWidth + 2 * S::kHeadDim) * S::kWidth;
      const half* ow = args.o_weights + cell * S::kWidth * S::kWidth;
      const std::size_t gu_values = 2ull * S::kFfn * S::kWidth;
      const std::size_t down_values = 1ull * S::kWidth * S::kFfn;
      const std::uint8_t* gup = args.gate_up_packed + cell * (gu_values / 2);
      const std::uint8_t* gus = args.gate_up_scales + cell * (gu_values / 32);
      const std::uint8_t* dp = args.down_packed + cell * (down_values / 2);
      const std::uint8_t* ds = args.down_scales + cell * (down_values / 32);

      // K/V are shared by all eight query heads and remain resident for attention.
      for (int row0 = 0; row0 < S::kTokens; row0 += S::kTokenTile) {
        normalize_tile(hidden, embedding, anorm, tile, row0);
        fp16_project(tile, qkvw + S::kWidth * S::kWidth, accumulator,
                     2 * S::kHeadDim, 2 * S::kHeadDim);
        for (int i = threadIdx.x; i < S::kTokenTile * 2 * S::kHeadDim;
             i += blockDim.x) {
          const int row = row0 + i / (2 * S::kHeadDim);
          if (row < S::kTokens) kv[row * 2 * S::kHeadDim + i % (2 * S::kHeadDim)] =
              __float2half_rn(accumulator[i]);
        }
        __syncthreads();
      }

      for (int row0 = 0; row0 < S::kTokens; row0 += S::kTokenTile) {
        normalize_tile(hidden, embedding, anorm, tile, row0);
        fp16_project(tile, qkvw, accumulator, S::kWidth, S::kWidth);
        for (int local = 0; local < S::kTokenTile; ++local) {
          const int query = row0 + local;
          if (query >= S::kTokens) break;
          float maximum = -FLT_MAX;
          for (int key = 0; key <= query; ++key) {
            float dot = accumulator[local * S::kWidth + warp * S::kHeadDim + lane] *
                        __half2float(kv[key * 2 * S::kHeadDim + lane]);
            dot = warp_sum(dot);
            if (lane == 0) {
              const float z = dot * 0.1767766952966369f;
              logits[warp * S::kTokens + key] = z;
              maximum = fmaxf(maximum, z);
            }
          }
          maximum = __shfl_sync(0xffffffff, maximum, 0);
          float denominator = 0.f;
          if (lane == 0)
            for (int key = 0; key <= query; ++key)
              denominator += __expf(logits[warp * S::kTokens + key] - maximum);
          denominator = __shfl_sync(0xffffffff, denominator, 0);
          float context = 0.f;
          for (int key = 0; key <= query; ++key) {
            float probability = lane == 0
                                    ? __expf(logits[warp * S::kTokens + key] - maximum) /
                                          denominator
                                    : 0.f;
            probability = __shfl_sync(0xffffffff, probability, 0);
            context += probability * __half2float(
                                         kv[key * 2 * S::kHeadDim + S::kHeadDim + lane]);
          }
          tile[local * S::kWidth + warp * S::kHeadDim + lane] =
              __float2half_rn(context);
        }
        __syncthreads();
        fp16_project(tile, ow, accumulator, S::kWidth, S::kWidth);
        for (int i = threadIdx.x; i < S::kTokenTile * S::kWidth; i += blockDim.x) {
          const int row = row0 + i / S::kWidth;
          if (row < S::kTokens) {
            const int index = row * S::kWidth + i % S::kWidth;
            hidden[index] = __float2half_rn(__half2float(hidden[index]) +
                                            args.attention_gates[step] * accumulator[i]);
          }
        }
        __syncthreads();

      }

      // K/V remains intact until every query tile has completed attention.
      // Only now may that region be reused as the FFN activation buffer.
      for (int row0 = 0; row0 < S::kTokens; row0 += S::kTokenTile) {
        normalize_tile(hidden, nullptr, mnorm, tile, row0);
        mxfp4_ffn(tile, kv, reinterpret_cast<half*>(logits), accumulator,
                  gup, gus, dp, ds);
        for (int i = threadIdx.x; i < S::kTokenTile * S::kWidth; i += blockDim.x) {
          const int row = row0 + i / S::kWidth;
          if (row < S::kTokens) {
            const int index = row * S::kWidth + i % S::kWidth;
            hidden[index] = __float2half_rn(__half2float(hidden[index]) +
                                            args.mlp_gates[step] * accumulator[i]);
          }
        }
        __syncthreads();
      }
    }

    for (int i = threadIdx.x; i < S::kTokens * S::kWidth; i += blockDim.x)
      args.output[parent * S::kTokens * S::kWidth + i] = hidden[i];
    __syncthreads();
  }
}
}  // namespace

cudaError_t configure_chain() {
  auto error = cudaFuncSetAttribute(chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    S::kDynamicSharedBytes);
  return error == cudaSuccess
             ? cudaFuncSetAttribute(chain_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100)
             : error;
}

cudaError_t launch_chain(const ChainArgs& args, cudaStream_t stream) {
  if (!args.input || !args.output || !args.step_embeddings ||
      !args.attention_norms || !args.mlp_norms || !args.qkv_weights ||
      !args.o_weights || !args.gate_up_packed || !args.gate_up_scales ||
      !args.down_packed || !args.down_scales || !args.attention_gates ||
      !args.mlp_gates || args.parent_count <= 0 || args.sm_count <= 0)
    return cudaErrorInvalidValue;
  const int blocks = std::min(args.parent_count, args.sm_count);
  chain_kernel<<<blocks, S::kThreads, S::kDynamicSharedBytes, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace t4chain::cell57
