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

// Diagnostic-only synchronized breakdown of the 256-wide base and route core.
// Times are accumulated over one complete launch; total_ms includes stem/tail.
struct ProfileResult {
  float input_norm_ms;
  float qkv_ms;
  float attention_ms;
  float output_ms;
  float residual_norm_ms;
  float gate_ms;
  float up_swiglu_ms;
  float down_ms;
  float route_boundary_ms;
  float total_ms;
  int core_calls;
};

cudaError_t launch(ModelArgs const& model, Workspace const& workspace,
                   cudaStream_t stream);
cudaError_t launch_parent_head(ModelArgs const& model,
                               Workspace const& workspace,
                               cudaStream_t stream);
cudaError_t launch_tuned_mlp(ModelArgs const& model,
                             Workspace const& workspace,
                             cudaStream_t stream);
cudaError_t launch_half2_norm(ModelArgs const& model,
                              Workspace const& workspace,
                              cudaStream_t stream);
// Explicit full-batch half2 variant: ONLY core_cells[0..2].gate_up must be
// offline-packed Kx2F column-major with columns g0,u0,g1,u1,... . Outer and
// middle descriptors remain planar, even when middle has the same D/F.
// No allocation, repacking, descriptor mutation or fallback occurs at launch.
cudaError_t launch_packed_gateup(ModelArgs const& model,
                                Workspace const& workspace,
                                cudaStream_t stream);
// Same full-batch/packed-core contract, additionally fusing core Output GEMM
// with residual RMSNorm. Middle/outer Output and normalization stay separate.
cudaError_t launch_output_norm(ModelArgs const& model,
                              Workspace const& workspace,
                              cudaStream_t stream);
// Same packed/output-norm contract. On the 23 consecutive base transitions
// and 168 interior-route transitions, core Down also emits the following
// call's input RMSNorm(hidden + embedding). Route starts/mixes stay explicit.
cudaError_t launch_down_next_norm(ModelArgs const& model,
                                  Workspace const& workspace,
                                  cudaStream_t stream);
// Same full66 path, additionally replacing every route-end core Down plus the
// immediately following route_mix_rescale with one exact SM75 epilogue. All 66
// route endpoints qualify; route starts and all learned routes remain intact.
cudaError_t launch_down_route_mix(ModelArgs const& model,
                                  Workspace const& workspace,
                                  cudaStream_t stream);
// Same exact route-end fusion, additionally absorbing the immediately
// following route_start_rmsnorm at 65 inter-route boundaries. The restored
// half state is saved as the next origin while the normalized route-start
// state is emitted directly; the final route still uses launch_down_route_mix.
cudaError_t launch_down_route_mix_next_start(ModelArgs const& model,
                                             Workspace const& workspace,
                                             cudaStream_t stream);
// V24 semantics and graph topology with only the 258 core QKV GEMMs changed
// from CTA 128x256x32 to 128x128x32. No runtime selection or fallback.
cudaError_t launch_qkv_n128(ModelArgs const& model,
                            Workspace const& workspace,
                            cudaStream_t stream);
// Explicit K=16 SM75 Down geometry for the same 65 route-to-route fusions.
// It targets two resident CTAs/SM (<=128 registers/thread, <=32 KiB shared)
// and is kept separate because small batches may prefer the K=32 geometry.
cudaError_t launch_down_route_mix_next_start_k16(ModelArgs const& model,
                                                 Workspace const& workspace,
                                                 cudaStream_t stream);
// K=16 on all 191 ordinary fused Down->next-norm transitions and all 65
// route-to-next-start transitions. The final base Down and final route-mix
// Down remain K=32, so the exact experimental scope is 256/258 core calls.
cudaError_t launch_down_fused_k16_256(ModelArgs const& model,
                                      Workspace const& workspace,
                                      cudaStream_t stream);
// Exact full-chain schedule variants. Stem/tail retain the full batch; each
// independent parent tile traverses the complete core in descriptor order.
// Both use half2 arithmetic. Workspace keeps the existing full-batch capacity
// contract; scratch prefixes are reused on ONE stream, without allocations.
cudaError_t launch_core_tiled(ModelArgs const& model,
                              Workspace const& workspace, int tile_parents,
                              cudaStream_t stream);
cudaError_t launch_core_compact(ModelArgs const& model,
                                Workspace const& workspace, int tile_parents,
                                cudaStream_t stream);
// Same compact layout/order, with 64x64x32 CTA and 32x32x32 warp GEMMs only
// inside the core. Explicit experimental entrypoint; no automatic selection.
cudaError_t launch_core_compact64(ModelArgs const& model,
                                  Workspace const& workspace, int tile_parents,
                                  cudaStream_t stream);
cudaError_t profile(ModelArgs const& model, Workspace const& workspace,
                    ProfileResult* result, cudaStream_t stream);
cudaError_t profile_parent_head(ModelArgs const& model,
                                Workspace const& workspace,
                                ProfileResult* result, cudaStream_t stream);
cudaError_t profile_tuned_mlp(ModelArgs const& model,
                              Workspace const& workspace,
                              ProfileResult* result, cudaStream_t stream);
cudaError_t profile_half2_norm(ModelArgs const& model,
                               Workspace const& workspace,
                               ProfileResult* result, cudaStream_t stream);

}  // namespace t4chain::e2e57
