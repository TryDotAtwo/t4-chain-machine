#include "t4chain_cuda.h"
#include "t4chain_persistent.h"

#include <algorithm>

namespace t4chain {
namespace {

__global__ void route_finalize_kernel(RouteFinalizeArgs args) {
  constexpr int kGroupWidth = 8;
  constexpr int kVectorsPerTile = Sm75PersistentLayout::kParentsPerCta * 4;
  const int group = threadIdx.x / kGroupWidth;
  const int lane = threadIdx.x % kGroupWidth;
  const int tile_count = (args.parent_count + Sm75PersistentLayout::kParentsPerCta - 1) /
                         Sm75PersistentLayout::kParentsPerCta;
  for (int tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
    const int parent = tile * Sm75PersistentLayout::kParentsPerCta + group / 4;
    const int reg = group % 4;
    if (group >= kVectorsPerTile || parent >= args.parent_count) {
      continue;
    }
    const int base = (parent * 4 + reg) * 64;
    const float gate = 1.0f / (1.0f + expf(-args.route_gate_logits[parent]));
    float hidden_sq = 0.0f;
    float mixed_sq = 0.0f;
    for (int column = lane; column < 64; column += kGroupWidth) {
      const float hidden = __half2float(args.hidden[base + column]);
      const float candidate = __half2float(args.candidate[base + column]);
      const float mixed = hidden + gate * (candidate - hidden);
      hidden_sq += hidden * hidden;
      mixed_sq += mixed * mixed;
    }
    for (int offset = kGroupWidth / 2; offset > 0; offset >>= 1) {
      hidden_sq += __shfl_down_sync(0xffffffff, hidden_sq, offset, kGroupWidth);
      mixed_sq += __shfl_down_sync(0xffffffff, mixed_sq, offset, kGroupWidth);
    }
    float scale = sqrtf(hidden_sq / 64.0f + 1e-6f) /
                  sqrtf(mixed_sq / 64.0f + 1e-6f);
    scale = __shfl_sync(0xffffffff, scale, 0, kGroupWidth);
    for (int column = lane; column < 64; column += kGroupWidth) {
      const float hidden = __half2float(args.hidden[base + column]);
      const float candidate = __half2float(args.candidate[base + column]);
      const float mixed = hidden + gate * (candidate - hidden);
      args.output[base + column] = __float2half_rn(mixed * scale);
    }
  }
}

}  // namespace

cudaError_t configure_route_finalize() {
  return cudaFuncSetAttribute(
      route_finalize_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      Sm75PersistentLayout::kDynamicSharedBytes);
}

cudaError_t launch_route_finalize(const RouteFinalizeArgs& args, cudaStream_t stream) {
  if (!args.hidden || !args.candidate || !args.route_gate_logits || !args.output ||
      args.parent_count <= 0 || args.sm_count <= 0) {
    return cudaErrorInvalidValue;
  }
  const int tiles = (args.parent_count + Sm75PersistentLayout::kParentsPerCta - 1) /
                    Sm75PersistentLayout::kParentsPerCta;
  const int blocks = std::min(args.sm_count, tiles);
  route_finalize_kernel<<<blocks, Sm75PersistentLayout::kThreads,
                          Sm75PersistentLayout::kDynamicSharedBytes, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace t4chain
