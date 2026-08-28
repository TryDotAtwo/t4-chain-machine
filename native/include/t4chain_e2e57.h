#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace t4chain::e2e57 {

constexpr int kTokens = 57;
constexpr int kStatePositions = 96;
constexpr int kActions = 24;
constexpr int kOuterWidth = 384;
constexpr int kMiddleWidth = 256;
constexpr int kCoreWidth = 256;
constexpr int kOuterFfn = 1024;
constexpr int kMiddleFfn = 768;
constexpr int kCoreFfn = 768;
constexpr int kOuterBlocks = 4;
constexpr int kMiddleBlocks = 2;
constexpr int kCoreCells = 3;
constexpr int kCoreRepeats = 8;
constexpr int kCoreCalls = kCoreCells * kCoreRepeats;

struct MatrixPair {
  const half* qkv;
  const half* output;
  const half* gate_up;
  const half* down;
  const half* attention_norm;
  const half* mlp_norm;
};

// Tensor pointers are device pointers. The small MatrixPair descriptor arrays
// themselves are host-resident and immutable while the graph is captured.
struct alignas(16) ModelArgs {
  const std::uint8_t* states;
  half* scores;
  int parents;
  const half* local_value_embedding;
  const half* piece_projection;
  const half* piece_position_embedding;
  const half* piece_type_embedding;
  const half* cls_token;
  const half* input_norm;
  const std::uint8_t* piece_positions;
  const std::uint8_t* piece_mask;
  const std::uint8_t* piece_types;
  const MatrixPair* outer_blocks;
  const MatrixPair* middle_blocks;
  const MatrixPair* core_cells;
  const half* core_step_embeddings;
  const half* core_attention_norms;
  const half* core_mlp_norms;
  // Host arrays of 24 scalar gates; captured kernel parameters receive values.
  const float* core_attention_gates;
  const float* core_mlp_gates;
  // Host-resident immutable route descriptors. Tensor payloads stay on device.
  const std::uint8_t* route_cell_ids;
  const std::uint8_t* route_step_flags;
  const half* route_position_embeddings;
  const half* route_embeddings;
  const half* route_attention_norms;
  const half* route_mlp_norms;
  const float* route_local_gates;
  const float* route_gates;
  int route_step_count;
  const half* down_outer_middle;
  const half* down_middle_core;
  const half* up_core_middle;
  const half* up_middle_outer;
  const half* final_norm;
  const half* output_head;
  float middle_skip_gate;
  float outer_skip_gate;
};

struct Workspace {
  half* piece_local;
  half* outer_ping;
  half* outer_pong;
  half* outer_skip;
  half* middle_ping;
  half* middle_pong;
  half* middle_skip;
  half* core_ping;
  half* core_pong;
  half* route_origin;
  half* normalized;
  half* qkv;
  half* context;
  half* gate_up;
  half* activation;
};

cudaError_t launch(ModelArgs const& model, Workspace const& workspace,
                   cudaStream_t stream);

}  // namespace t4chain::e2e57
