#include "t4chain_e2e57.h"
#include "t4chain_attention57_sm75.cuh"
#include "t4chain_cutlass_epilogues.h"
#include "t4chain_e2e57_kernels.cuh"
#include "t4chain_e2e57_stem.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

namespace t4chain::e2e57 {
namespace {

using Element = cutlass::half_t;
using Linear = cutlass::epilogue::thread::LinearCombination<Element, 8, Element, Element>;
using SwiGlu = t4chain::SwiGluCombination<Element, 8, Element, float>;
template <class Epilogue>
using TensorGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using Gemm = TensorGemm<Linear>;
using SwiGluGemm = TensorGemm<SwiGlu>;

template <class Operator>
cutlass::Status gemm(Operator& op, int m, int n, int k, const half* a,
                     const half* b, half* d, cudaStream_t stream) {
  typename Operator::Arguments args(
      {m, n, k},
      {reinterpret_cast<Element const*>(a), k},
      {reinterpret_cast<Element const*>(b), k},
      {reinterpret_cast<Element const*>(d), n},
      {reinterpret_cast<Element*>(d), n},
      typename Operator::EpilogueOutputOp::Params(Element(1), Element(0)));
  auto status = op.can_implement(args);
  return status == cutlass::Status::kSuccess ? op(args, nullptr, stream) : status;
}

cutlass::Status gemm_swiglu(SwiGluGemm& op, int m, int n, int k,
                            const half* a, const half* b, const half* gate,
                            half* d, cudaStream_t stream) {
  SwiGluGemm::Arguments args(
      {m, n, k},
      {reinterpret_cast<Element const*>(a), k},
      {reinterpret_cast<Element const*>(b), k},
      {reinterpret_cast<Element const*>(gate), n},
      {reinterpret_cast<Element*>(d), n}, SwiGlu::Params{});
  auto status = op.can_implement(args);
  return status == cutlass::Status::kSuccess ? op(args, nullptr, stream) : status;
}

template <int Width, int Ffn>
cudaError_t block(const MatrixPair& weights, const half* embedding,
                  float attention_gate, float mlp_gate, half* hidden,
                  half* residual_scratch, half* normalized, half* qkv,
                  half* context, half* gate_up, half* activation, int parents,
                  cudaStream_t stream, Gemm& linear, SwiGluGemm& swiglu_op) {
  constexpr int Qkv = Width + 64;
  const int rows = parents * kTokens;
  if (embedding)
    rmsnorm_add<Width><<<rows, 256, 0, stream>>>(hidden, embedding,
                                                weights.attention_norm,
                                                normalized, rows);
  else
    rmsnorm<Width><<<rows, 256, 0, stream>>>(hidden, weights.attention_norm,
                                            normalized, rows);
  if (gemm(linear, rows, Qkv, Width, normalized, weights.qkv, qkv, stream) !=
      cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  causal_gqa57_two_groups<Width><<<parents, 256, 0, stream>>>(qkv, context, parents);
  if (gemm(linear, rows, Width, Width, context, weights.output, normalized,
           stream) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  residual_rmsnorm<Width><<<rows, 256, 0, stream>>>(
      hidden, normalized, weights.mlp_norm, residual_scratch, normalized,
      attention_gate, rows);
  if (gemm(linear, rows, Ffn, Width, normalized, weights.gate_up, gate_up,
           stream) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  if (gemm_swiglu(swiglu_op, rows, Ffn, Width, normalized,
                  weights.gate_up + size_t(Ffn) * Width, gate_up, activation,
                  stream) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  if (t4chain::cutlass_down_residual(
          linear, rows, Width, Ffn, activation, weights.down, residual_scratch,
          hidden, mlp_gate, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  return cudaPeekAtLastError();
}

__global__ void final_norm_head(const half* hidden, const half* norm,
                                const half* head, half* scores, int parents) {
  constexpr int Width = kOuterWidth;
  const int parent = blockIdx.x, action = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (parent >= parents || action >= kActions) return;
  const half* cls = hidden + (parent * kTokens + kTokens - 1) * Width;
  float square = 0.f;
  for (int column = lane; column < Width; column += 32) {
    const float value = __half2float(cls[column]); square += value * value;
  }
  square = warp_sum(square);
  const float inverse = rsqrtf(square / Width + 1e-5f);
  float value = 0.f;
  for (int column = lane; column < Width; column += 32)
    value += __half2float(cls[column]) * inverse * __half2float(norm[column]) *
             __half2float(head[action * Width + column]);
  value = warp_sum(value);
  if (lane == 0) scores[parent * kActions + action] = __float2half_rn(value);
}

}  // namespace

cudaError_t launch(ModelArgs const& m, Workspace const& w, cudaStream_t stream) {
  if (!m.states || !m.scores || m.parents <= 0 || !w.piece_local ||
      !w.outer_ping || !w.outer_pong || !w.outer_skip || !w.middle_ping ||
      !w.middle_pong || !w.middle_skip || !w.core_ping || !w.core_pong ||
      !w.normalized || !w.qkv || !w.context || !w.gate_up || !w.activation)
    return cudaErrorInvalidValue;
  if (m.route_step_count < 0 ||
      (m.route_step_count > 0 &&
       (!m.route_cell_ids || !m.route_step_flags ||
        !m.route_position_embeddings || !m.route_embeddings ||
        !m.route_attention_norms || !m.route_mlp_norms ||
        !m.route_local_gates || !m.route_gates || !w.route_origin)))
    return cudaErrorInvalidValue;
  Gemm linear; SwiGluGemm swiglu_op;
  const int parents = m.parents, rows = parents * kTokens;
  const int local_values = parents * 56 * 3 * kOuterWidth;
  gather_piece_local<<<(local_values + 255) / 256, 256, 0, stream>>>(
      m.states, m.piece_positions, m.piece_mask, m.local_value_embedding,
      w.piece_local, parents);
  if (gemm(linear, parents * 56, kOuterWidth, 3 * kOuterWidth, w.piece_local,
           m.piece_projection, w.outer_pong, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  finish_piece_stem<<<(parents * kTokens * kOuterWidth + 255) / 256, 256, 0, stream>>>(
      w.outer_pong, m.piece_position_embedding, m.piece_type_embedding,
      m.piece_types, m.cls_token, w.outer_ping, parents);
  rmsnorm<kOuterWidth><<<rows, 256, 0, stream>>>(w.outer_ping, m.input_norm,
                                                w.outer_pong, rows);

  for (int i = 0; i < 2; ++i) {
    auto error = block<kOuterWidth, kOuterFfn>(
        m.outer_blocks[i], nullptr, 1.f, 1.f, w.outer_pong, w.outer_ping,
        w.normalized, w.qkv, w.context, w.gate_up, w.activation, parents,
        stream, linear, swiglu_op);
    if (error != cudaSuccess) return error;
  }
  cudaMemcpyAsync(w.outer_skip, w.outer_pong,
                  size_t(rows) * kOuterWidth * sizeof(half),
                  cudaMemcpyDeviceToDevice, stream);
  if (gemm(linear, rows, kMiddleWidth, kOuterWidth, w.outer_pong,
           m.down_outer_middle, w.middle_ping, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  auto error = block<kMiddleWidth, kMiddleFfn>(
      m.middle_blocks[0], nullptr, 1.f, 1.f, w.middle_ping, w.middle_pong,
      w.normalized, w.qkv, w.context, w.gate_up, w.activation, parents, stream,
      linear, swiglu_op);
  if (error != cudaSuccess) return error;
  cudaMemcpyAsync(w.middle_skip, w.middle_ping,
                  size_t(rows) * kMiddleWidth * sizeof(half),
                  cudaMemcpyDeviceToDevice, stream);
  if (gemm(linear, rows, kCoreWidth, kMiddleWidth, w.middle_ping,
           m.down_middle_core, w.core_ping, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  for (int cell = 0; cell < kCoreCells; ++cell)
    for (int step = 0; step < kCoreRepeats; ++step) {
      const int call = cell * kCoreRepeats + step;
      MatrixPair call_weights = m.core_cells[cell];
      call_weights.attention_norm = m.core_attention_norms + call * kCoreWidth;
      call_weights.mlp_norm = m.core_mlp_norms + call * kCoreWidth;
      error = block<kCoreWidth, kCoreFfn>(
          call_weights, m.core_step_embeddings + step * kCoreWidth,
          m.core_attention_gates[call], m.core_mlp_gates[call], w.core_ping,
          w.core_pong, w.normalized, w.qkv, w.context, w.gate_up, w.activation,
          parents, stream, linear, swiglu_op);
      if (error != cudaSuccess) return error;
    }
  for (int step = 0; step < m.route_step_count; ++step) {
    const int cell = m.route_cell_ids[step];
    const int flags = m.route_step_flags[step];
    if (cell < 0 || cell >= kCoreCells) return cudaErrorInvalidValue;
    const half* route_norm = m.route_attention_norms + size_t(step) * kCoreWidth;
    if (flags & 1) {
      route_start_rmsnorm<kCoreWidth><<<rows, 256, 0, stream>>>(
          w.core_ping, m.route_embeddings + size_t(step) * kCoreWidth,
          route_norm, w.core_ping, w.route_origin, rows);
    }
    MatrixPair call_weights = m.core_cells[cell];
    call_weights.attention_norm = route_norm;
    call_weights.mlp_norm = m.route_mlp_norms + size_t(step) * kCoreWidth;
    error = block<kCoreWidth, kCoreFfn>(
        call_weights,
        m.route_position_embeddings + size_t(step) * kCoreWidth,
        m.route_local_gates[step], m.route_local_gates[step], w.core_ping,
        w.core_pong, w.normalized, w.qkv, w.context, w.gate_up, w.activation,
        parents, stream, linear, swiglu_op);
    if (error != cudaSuccess) return error;
    if (flags & 2)
      route_mix_rescale<kCoreWidth><<<rows, 256, 0, stream>>>(
          w.core_ping, w.route_origin, w.core_ping, m.route_gates[step], rows);
  }
  if (gemm(linear, rows, kMiddleWidth, kCoreWidth, w.core_ping,
           m.up_core_middle, w.middle_pong, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  skip_rescale<kMiddleWidth><<<rows, 256, 0, stream>>>(
      w.middle_pong, w.middle_skip, w.middle_ping, m.middle_skip_gate, rows);
  error = block<kMiddleWidth, kMiddleFfn>(
      m.middle_blocks[1], nullptr, 1.f, 1.f, w.middle_ping, w.middle_pong,
      w.normalized, w.qkv, w.context, w.gate_up, w.activation, parents, stream,
      linear, swiglu_op);
  if (error != cudaSuccess) return error;
  if (gemm(linear, rows, kOuterWidth, kMiddleWidth, w.middle_ping,
           m.up_middle_outer, w.outer_ping, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  skip_rescale<kOuterWidth><<<rows, 256, 0, stream>>>(
      w.outer_ping, w.outer_skip, w.outer_pong, m.outer_skip_gate, rows);
  for (int i = 2; i < kOuterBlocks; ++i) {
    error = block<kOuterWidth, kOuterFfn>(
        m.outer_blocks[i], nullptr, 1.f, 1.f, w.outer_pong, w.outer_ping,
        w.normalized, w.qkv, w.context, w.gate_up, w.activation, parents,
        stream, linear, swiglu_op);
    if (error != cudaSuccess) return error;
  }
  final_norm_head<<<parents, 32 * kActions, 0, stream>>>(
      w.outer_pong, m.final_norm, m.output_head, m.scores, parents);
  return cudaPeekAtLastError();
}

}  // namespace t4chain::e2e57

#ifdef _WIN32
#define T4CHAIN_E2E_EXPORT __declspec(dllexport)
#else
#define T4CHAIN_E2E_EXPORT __attribute__((visibility("default")))
#endif

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch(*model, *workspace, stream);
}
