#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace t4chain::cell57 {

struct Sm75Shape {
  static constexpr int kTokens = 57;
  static constexpr int kPaddedTokens = 64;
  static constexpr int kWidth = 256;
  static constexpr int kHeads = 8;
  static constexpr int kHeadDim = 32;
  static constexpr int kKvHeads = 1;
  static constexpr int kFfn = 1024;
  static constexpr int kCells = 6;
  static constexpr int kBaseRepeats = 4;
  static constexpr int kSteps = kCells * kBaseRepeats;
  static constexpr int kThreads = 256;
  static constexpr int kTokenTile = 16;
  static constexpr int kFfnTile = 64;

  // Only the 57 real rows are resident. Padding exists only inside WMMA tiles.
  static constexpr std::size_t kHiddenBytes = kTokens * kWidth * sizeof(half);
  static constexpr std::size_t kKvBytes =
      2 * kTokens * kHeadDim * sizeof(half);
  static constexpr std::size_t kAccumulatorBytes =
      kTokenTile * kWidth * sizeof(float);
  static constexpr std::size_t kProjectionTileBytes =
      kTokenTile * kWidth * sizeof(half);
  static constexpr std::size_t kFfnPairTileBytes =
      2 * kTokenTile * kFfnTile * sizeof(half);
  static constexpr std::size_t kSoftmaxBytes =
      kHeads * kTokens * sizeof(float);
  static constexpr std::size_t kDecodedBTilesBytes =
      8 * 16 * 16 * sizeof(half);
  static constexpr std::size_t kPhaseScratchBytes =
      kAccumulatorBytes + kProjectionTileBytes +
      (kSoftmaxBytes > kDecodedBTilesBytes ? kSoftmaxBytes
                                          : kDecodedBTilesBytes);
  static constexpr std::size_t kDynamicSharedBytes =
      kHiddenBytes + kKvBytes + kPhaseScratchBytes;
};

static_assert(Sm75Shape::kDynamicSharedBytes <= 64 * 1024,
              "exact cell57 kernel exceeds T4 shared-memory carveout");
static_assert(Sm75Shape::kWidth % 16 == 0 && Sm75Shape::kFfn % 16 == 0,
              "WMMA dimensions must be multiples of 16");

// Q/O use FP16 Tensor Cores. FFN matrices are MXFP4-packed and are decoded
// tile-by-tile directly into the shared WMMA operand; no dequantized global copy.
struct alignas(16) ChainArgs {
  const half* input;
  half* output;
  const half* step_embeddings;
  const half* attention_norms;
  const half* mlp_norms;
  const half* qkv_weights;
  const half* o_weights;
  const std::uint8_t* gate_up_packed;
  const std::uint8_t* gate_up_scales;
  const std::uint8_t* down_packed;
  const std::uint8_t* down_scales;
  const float* attention_gates;
  const float* mlp_gates;
  int parent_count;
  int sm_count;
};

static_assert(sizeof(ChainArgs) == 112, "cell57 chain ABI drift");

cudaError_t configure_chain();
cudaError_t launch_chain(const ChainArgs& args, cudaStream_t stream);

}  // namespace t4chain::cell57
