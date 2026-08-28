#include "t4chain_cuda.h"

#include <algorithm>
#include <mma.h>

namespace t4chain {
namespace {

constexpr int kParents = 16;
constexpr int kTokens = 4;
constexpr int kRows = kParents * kTokens;
constexpr int kWidth = 64;
constexpr int kFfn = 96;
constexpr int kThreads = 16 * 32;
constexpr int kHiddenElements = kRows * kWidth;
constexpr int kFfnElements = kRows * kFfn;
constexpr int kSharedBytes =
    (kHiddenElements + 2 * kFfnElements) * sizeof(half);

static_assert(kSharedBytes == 32 * 1024, "wavefront shared layout drift");
static_assert(kSharedBytes <= 64 * 1024, "wavefront exceeds SM75 shared capacity");

__device__ void linear_wmma(const half* input, const half* weight, half* output,
                            int inner, int columns) {
  using namespace nvcuda;
  const int warp = threadIdx.x / warpSize;
  const int tiles_n = columns / 16;
  const int tile_count = 4 * tiles_n;
  for (int tile = warp; tile < tile_count; tile += kThreads / warpSize) {
    const int tile_m = tile / tiles_n;
    const int tile_n = tile % tiles_n;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> accumulator;
    wmma::fill_fragment(accumulator, __float2half(0.0f));
    for (int k0 = 0; k0 < inner; k0 += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
      wmma::load_matrix_sync(a, input + tile_m * 16 * inner + k0, inner);
      // Weight storage is [out, in]. Interpreting it as column-major [in, out]
      // computes input * weight^T without a transpose buffer.
      wmma::load_matrix_sync(b, weight + tile_n * 16 * inner + k0, inner);
      wmma::mma_sync(accumulator, a, b, accumulator);
    }
    wmma::store_matrix_sync(output + tile_m * 16 * columns + tile_n * 16,
                            accumulator, columns, wmma::mem_row_major);
  }
}

__global__ void fp16_wavefront_kernel(Fp16WavefrontArgs args) {
  extern __shared__ __align__(16) unsigned char shared_raw[];
  half* hidden = reinterpret_cast<half*>(shared_raw);
  half* gate = hidden + kHiddenElements;
  half* intermediate = gate + kFfnElements;
  const int tile_count = (args.parent_count + kParents - 1) / kParents;

  for (int tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    for (int index = threadIdx.x; index < kHiddenElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int parent = tile * kParents + local_parent;
      hidden[index] = parent < args.parent_count
          ? args.hidden[parent * kTokens * kWidth + index % (kTokens * kWidth)]
          : __float2half(0.0f);
    }
    __syncthreads();

    for (int call = 0; call < args.calls; ++call) {
      linear_wmma(hidden, args.gate_weight, gate, kWidth, kFfn);
      __syncthreads();

      linear_wmma(hidden, args.up_weight, intermediate, kWidth, kFfn);
      __syncthreads();
      for (int index = threadIdx.x; index < kFfnElements; index += blockDim.x) {
        const float g = __half2float(gate[index]);
        intermediate[index] = __float2half_rn(
            (g / (1.0f + expf(-g))) * __half2float(intermediate[index]));
      }
      __syncthreads();

      half origin[kHiddenElements / kThreads];
      #pragma unroll
      for (int item = 0; item < kHiddenElements / kThreads; ++item)
        origin[item] = hidden[threadIdx.x + item * blockDim.x];
      linear_wmma(intermediate, args.down_weight, hidden, kFfn, kWidth);
      __syncthreads();
      #pragma unroll
      for (int item = 0; item < kHiddenElements / kThreads; ++item) {
        const int index = threadIdx.x + item * blockDim.x;
        hidden[index] = __hadd(hidden[index], origin[item]);
      }
      __syncthreads();
    }

    for (int index = threadIdx.x; index < kHiddenElements; index += blockDim.x) {
      const int local_parent = index / (kTokens * kWidth);
      const int parent = tile * kParents + local_parent;
      if (parent < args.parent_count)
        args.output[parent * kTokens * kWidth + index % (kTokens * kWidth)] = hidden[index];
    }
    __syncthreads();
  }
}

}  // namespace

cudaError_t configure_fp16_wavefront() {
  cudaError_t error = cudaFuncSetAttribute(
      fp16_wavefront_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
  if (error != cudaSuccess) return error;
  return cudaFuncSetAttribute(
      fp16_wavefront_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

cudaError_t launch_fp16_wavefront(const Fp16WavefrontArgs& args, cudaStream_t stream) {
  if (!args.hidden || !args.gate_weight || !args.up_weight || !args.down_weight ||
      !args.output || args.parent_count <= 0 || args.sm_count <= 0 || args.calls <= 0)
    return cudaErrorInvalidValue;
  const int tiles = (args.parent_count + kParents - 1) / kParents;
  // 32 KiB/CTA permits two resident CTAs on SM75's 64 KiB shared partition.
  const int blocks = std::min(2 * args.sm_count, tiles);
  fp16_wavefront_kernel<<<blocks, kThreads, kSharedBytes, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace t4chain
