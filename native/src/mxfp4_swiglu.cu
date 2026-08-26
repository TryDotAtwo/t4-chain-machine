#include "t4chain_cuda.h"
#include "t4chain_persistent.h"

#include <algorithm>

namespace t4chain {
namespace {

constexpr int kParents = Sm75PersistentLayout::kParentsPerCta;
constexpr int kRows = kParents * 4;
constexpr int kWidth = 64;
constexpr int kFfn = 96;

__device__ __forceinline__ float decode_mxfp4(
    const std::uint8_t* packed, const std::uint8_t* scales, int index) {
  constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const std::uint8_t byte = packed[index >> 1];
  const std::uint8_t code = (index & 1) ? byte >> 4 : byte & 0x0f;
  const float sign = (code & 0x08) ? -1.0f : 1.0f;
  return sign * levels[code & 0x07] *
         ldexpf(1.0f, static_cast<int>(scales[index >> 5]) - 127);
}

__global__ void mxfp4_swiglu_kernel(Mxfp4SwiGluArgs args) {
  extern __shared__ float intermediate[];
  const int tile_count = (args.parent_count + kParents - 1) / kParents;
  for (int tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    for (int index = threadIdx.x; index < kRows * kFfn; index += blockDim.x) {
      const int local_row = index / kFfn;
      const int out = index % kFfn;
      const int parent = tile * kParents + local_row / 4;
      float gate = 0.0f, up = 0.0f;
      if (parent < args.parent_count) {
        const int token = local_row % 4;
        const int hidden_base = (parent * 4 + token) * kWidth;
        const int weight_base = out * kWidth;
        for (int in = 0; in < kWidth; ++in) {
          const float hidden = __half2float(args.hidden[hidden_base + in]);
          gate += hidden * decode_mxfp4(args.gate_packed, args.gate_scales, weight_base + in);
          up += hidden * decode_mxfp4(args.up_packed, args.up_scales, weight_base + in);
        }
      }
      intermediate[index] = (gate / (1.0f + expf(-gate))) * up;
    }
    __syncthreads();
    for (int index = threadIdx.x; index < kRows * kWidth; index += blockDim.x) {
      const int local_row = index / kWidth;
      const int out = index % kWidth;
      const int parent = tile * kParents + local_row / 4;
      if (parent < args.parent_count) {
        float sum = 0.0f;
        const int weight_base = out * kFfn;
        for (int in = 0; in < kFfn; ++in)
          sum += intermediate[local_row * kFfn + in] *
                 decode_mxfp4(args.down_packed, args.down_scales, weight_base + in);
        const int token = local_row % 4;
        args.output[(parent * 4 + token) * kWidth + out] = __float2half_rn(sum);
      }
    }
    __syncthreads();
  }
}

}  // namespace

cudaError_t configure_mxfp4_swiglu() {
  return cudaFuncSetAttribute(
      mxfp4_swiglu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      Sm75PersistentLayout::kDynamicSharedBytes);
}

cudaError_t launch_mxfp4_swiglu(const Mxfp4SwiGluArgs& args, cudaStream_t stream) {
  if (!args.hidden || !args.gate_packed || !args.gate_scales || !args.up_packed ||
      !args.up_scales || !args.down_packed || !args.down_scales || !args.output ||
      args.parent_count <= 0 || args.sm_count <= 0) {
    return cudaErrorInvalidValue;
  }
  const int tiles = (args.parent_count + kParents - 1) / kParents;
  const int blocks = std::min(args.sm_count, tiles);
  mxfp4_swiglu_kernel<<<blocks, Sm75PersistentLayout::kThreads,
                        Sm75PersistentLayout::kDynamicSharedBytes, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace t4chain
