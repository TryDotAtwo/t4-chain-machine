#include "t4chain_cuda.h"
#include "t4chain_persistent.h"

#include <algorithm>
#include <cfloat>
#include <mma.h>

namespace t4chain {
namespace {

constexpr int kParents = Sm75PersistentLayout::kParentsPerCta;
constexpr int kTokens = 4;
constexpr int kWidth = 64;
constexpr int kHeadDim = 32;
constexpr int kQElements = kParents * kTokens * kWidth;
constexpr int kKvElements = kParents * kTokens * kHeadDim;

__device__ void wmma_project_64(const half* input, const half* weight,
                                float* output, int output_width) {
  using namespace nvcuda;
  const int warp = threadIdx.x / warpSize;
  const int output_tiles = output_width / 16;
  if (warp >= 4 * output_tiles) return;
  const int tile_m = warp / output_tiles;
  const int tile_n = warp % output_tiles;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  for (int k0 = 0; k0 < kWidth; k0 += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::load_matrix_sync(a, input + tile_m * 16 * kWidth + k0, kWidth);
    // PyTorch weights are [out, in]. Reading them as column-major [in, out]
    // computes input * weight^T without transposing or moving the weights.
    wmma::load_matrix_sync(b, weight + tile_n * 16 * kWidth + k0, kWidth);
    wmma::mma_sync(accumulator, a, b, accumulator);
  }
  wmma::store_matrix_sync(output + tile_m * 16 * output_width + tile_n * 16,
                          accumulator, output_width, wmma::mem_row_major);
}

__global__ void gqa_attention_kernel(GqaAttentionArgs args) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  half* projection_input = reinterpret_cast<half*>(shared_raw);
  float* q = reinterpret_cast<float*>(projection_input + kQElements);
  float* k = q + kQElements;
  float* v = k + kKvElements;
  float* context = v + kKvElements;
  const int tile_count = (args.parent_count + kParents - 1) / kParents;
  for (int tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    for (int index = threadIdx.x; index < kQElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int parent = tile * kParents + local_parent;
      projection_input[index] = parent < args.parent_count
          ? args.hidden[(parent * kTokens * kWidth) + index % (kTokens * kWidth)]
          : __float2half(0.0f);
    }
    __syncthreads();
    wmma_project_64(projection_input, args.q_weight, q, kWidth);
    __syncthreads();
    wmma_project_64(projection_input, args.k_weight, k, kHeadDim);
    __syncthreads();
    wmma_project_64(projection_input, args.v_weight, v, kHeadDim);
    __syncthreads();

    for (int index = threadIdx.x; index < kQElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int token_column = index % (kTokens * kWidth);
      const int query = token_column / kWidth;
      const int out = token_column % kWidth;
      const int head = out / kHeadDim;
      const int dim = out % kHeadDim;
      const int parent = tile * kParents + local_parent;
      float result = 0.0f;
      if (parent < args.parent_count) {
        float logits[kTokens];
        float maximum = -FLT_MAX;
        for (int key = 0; key <= query; ++key) {
          float score = 0.0f;
          for (int inner = 0; inner < kHeadDim; ++inner) {
            const int q_index = (local_parent * kTokens + query) * kWidth + head * kHeadDim + inner;
            const int k_index = (local_parent * kTokens + key) * kHeadDim + inner;
            score += q[q_index] * k[k_index];
          }
          logits[key] = score * 0.1767766952966369f;
          maximum = fmaxf(maximum, logits[key]);
        }
        float denominator = 0.0f;
        for (int key = 0; key <= query; ++key)
          denominator += expf(logits[key] - maximum);
        for (int key = 0; key <= query; ++key) {
          const int v_index = (local_parent * kTokens + key) * kHeadDim + dim;
          result += expf(logits[key] - maximum) / denominator * v[v_index];
        }
      }
      context[index] = result;
    }
    __syncthreads();

    for (int index = threadIdx.x; index < kQElements; index += blockDim.x)
      projection_input[index] = __float2half_rn(context[index]);
    __syncthreads();
    wmma_project_64(projection_input, args.o_weight, q, kWidth);
    __syncthreads();
    for (int index = threadIdx.x; index < kQElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int parent = tile * kParents + local_parent;
      if (parent < args.parent_count)
        args.output[parent * kTokens * kWidth + index % (kTokens * kWidth)] =
            __float2half_rn(q[index]);
    }
    __syncthreads();
  }
}

}  // namespace

cudaError_t configure_gqa_attention() {
  return cudaFuncSetAttribute(
      gqa_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      Sm75PersistentLayout::kDynamicSharedBytes);
}

cudaError_t launch_gqa_attention(const GqaAttentionArgs& args, cudaStream_t stream) {
  if (!args.hidden || !args.q_weight || !args.k_weight || !args.v_weight ||
      !args.o_weight || !args.output || args.parent_count <= 0 || args.sm_count <= 0) {
    return cudaErrorInvalidValue;
  }
  const int tiles = (args.parent_count + kParents - 1) / kParents;
  const int blocks = std::min(args.sm_count, tiles);
  gqa_attention_kernel<<<blocks, Sm75PersistentLayout::kThreads,
                         Sm75PersistentLayout::kDynamicSharedBytes, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace t4chain
