#include "t4chain_cuda.h"
#include "t4chain_persistent.h"

#include <algorithm>
#include <cfloat>

namespace t4chain {
namespace {

constexpr int kParents = Sm75PersistentLayout::kParentsPerCta;
constexpr int kTokens = 4;
constexpr int kWidth = 64;
constexpr int kHeadDim = 32;
constexpr int kQElements = kParents * kTokens * kWidth;
constexpr int kKvElements = kParents * kTokens * kHeadDim;

__global__ void gqa_attention_kernel(GqaAttentionArgs args) {
  extern __shared__ float shared[];
  float* q = shared;
  float* k = q + kQElements;
  float* v = k + kKvElements;
  float* context = v + kKvElements;
  const int tile_count = (args.parent_count + kParents - 1) / kParents;
  for (int tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    for (int index = threadIdx.x; index < kQElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int token_column = index % (kTokens * kWidth);
      const int token = token_column / kWidth;
      const int out = token_column % kWidth;
      const int parent = tile * kParents + local_parent;
      float sum = 0.0f;
      if (parent < args.parent_count) {
        const int hidden_base = (parent * kTokens + token) * kWidth;
        for (int in = 0; in < kWidth; ++in)
          sum += __half2float(args.hidden[hidden_base + in]) *
                 __half2float(args.q_weight[out * kWidth + in]);
      }
      q[index] = sum;
    }
    for (int index = threadIdx.x; index < kKvElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kHeadDim);
      const int token_column = index % (kTokens * kHeadDim);
      const int token = token_column / kHeadDim;
      const int out = token_column % kHeadDim;
      const int parent = tile * kParents + local_parent;
      float k_sum = 0.0f, v_sum = 0.0f;
      if (parent < args.parent_count) {
        const int hidden_base = (parent * kTokens + token) * kWidth;
        for (int in = 0; in < kWidth; ++in) {
          const float hidden = __half2float(args.hidden[hidden_base + in]);
          k_sum += hidden * __half2float(args.k_weight[out * kWidth + in]);
          v_sum += hidden * __half2float(args.v_weight[out * kWidth + in]);
        }
      }
      k[index] = k_sum;
      v[index] = v_sum;
    }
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

    for (int index = threadIdx.x; index < kQElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int token_column = index % (kTokens * kWidth);
      const int token = token_column / kWidth;
      const int out = token_column % kWidth;
      const int parent = tile * kParents + local_parent;
      if (parent < args.parent_count) {
        float sum = 0.0f;
        const int context_base = (local_parent * kTokens + token) * kWidth;
        for (int in = 0; in < kWidth; ++in)
          sum += context[context_base + in] *
                 __half2float(args.o_weight[out * kWidth + in]);
        args.output[(parent * kTokens + token) * kWidth + out] = __float2half_rn(sum);
      }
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
