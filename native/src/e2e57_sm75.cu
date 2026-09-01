#include "t4chain_e2e57.h"
#include "t4chain_attention57_sm75.cuh"
#include "t4chain_cutlass_epilogues.h"
#include "t4chain_down_residual_route_mix_sm75.cuh"
#include "t4chain_down_residual_route_mix_next_start_sm75.cuh"
#include "t4chain_e2e57_kernels.cuh"
#include "t4chain_e2e57_stem.cuh"
#include "t4chain_down_residual_next_norm_sm75.cuh"
#include "t4chain_paired_swiglu_sm75.cuh"
#include "t4chain_output_residual_norm_sm75.cuh"
#include "t4chain_qkv_sm75.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#include <vector>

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
template <class Epilogue>
using TunedTensorGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using TunedGemm = TunedTensorGemm<Linear>;
using TunedSwiGluGemm = TunedTensorGemm<SwiGlu>;

// Small parent tiles need more independent CTAs than the large-batch kernel
// supplies. Keep K tiling, MMA precision and epilogues identical; change only
// the M/N decomposition for the core. Stem and tail retain TensorGemm.
template <class Epilogue>
using Compact64TensorGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using Compact64Gemm = Compact64TensorGemm<Linear>;
using Compact64SwiGluGemm = Compact64TensorGemm<SwiGlu>;

enum class ProfileStage : unsigned char {
  InputNorm, Qkv, Attention, Output, ResidualNorm, Gate, UpSwiGlu, Down,
  RouteBoundary
};

struct ProfileSample {
  ProfileStage stage;
  cudaEvent_t begin;
  cudaEvent_t end;
};

class Profiler {
 public:
  ~Profiler() {
    for (auto& sample : samples_) {
      if (sample.begin) cudaEventDestroy(sample.begin);
      if (sample.end) cudaEventDestroy(sample.end);
    }
  }

  cudaError_t begin(ProfileStage stage, cudaStream_t stream) {
    ProfileSample sample{stage, nullptr, nullptr};
    auto error = cudaEventCreate(&sample.begin);
    if (error != cudaSuccess) return error;
    error = cudaEventCreate(&sample.end);
    if (error != cudaSuccess) {
      cudaEventDestroy(sample.begin);
      return error;
    }
    samples_.push_back(sample);
    return cudaEventRecord(samples_.back().begin, stream);
  }

  cudaError_t end(cudaStream_t stream) {
    return cudaEventRecord(samples_.back().end, stream);
  }

  cudaError_t collect(ProfileResult* result) {
    for (const auto& sample : samples_) {
      float elapsed = 0.f;
      auto error = cudaEventElapsedTime(&elapsed, sample.begin, sample.end);
      if (error != cudaSuccess) return error;
      switch (sample.stage) {
        case ProfileStage::InputNorm: result->input_norm_ms += elapsed; break;
        case ProfileStage::Qkv: result->qkv_ms += elapsed; break;
        case ProfileStage::Attention: result->attention_ms += elapsed; break;
        case ProfileStage::Output: result->output_ms += elapsed; break;
        case ProfileStage::ResidualNorm: result->residual_norm_ms += elapsed; break;
        case ProfileStage::Gate: result->gate_ms += elapsed; break;
        case ProfileStage::UpSwiGlu: result->up_swiglu_ms += elapsed; break;
        case ProfileStage::Down: result->down_ms += elapsed; break;
        case ProfileStage::RouteBoundary: result->route_boundary_ms += elapsed; break;
      }
    }
    return cudaSuccess;
  }

 private:
  std::vector<ProfileSample> samples_;
};

cudaError_t profile_begin(Profiler* profiler, ProfileStage stage,
                          cudaStream_t stream) {
  return profiler ? profiler->begin(stage, stream) : cudaSuccess;
}

cudaError_t profile_end(Profiler* profiler, cudaStream_t stream) {
  return profiler ? profiler->end(stream) : cudaSuccess;
}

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

template <class Operator>
cutlass::Status gemm_swiglu(Operator& op, int m, int n, int k,
                            const half* a, const half* b, const half* gate,
                            half* d, cudaStream_t stream) {
  typename Operator::Arguments args(
      {m, n, k},
      {reinterpret_cast<Element const*>(a), k},
      {reinterpret_cast<Element const*>(b), k},
      {reinterpret_cast<Element const*>(gate), n},
      {reinterpret_cast<Element*>(d), n}, SwiGlu::Params{});
  auto status = op.can_implement(args);
  return status == cutlass::Status::kSuccess ? op(args, nullptr, stream) : status;
}

template <int Width, int Ffn, class LinearOperator, class SwiGluOperator>
cudaError_t block(const MatrixPair& weights, const half* embedding,
                  float attention_gate, float mlp_gate, half* hidden,
                  half* residual_scratch, half* normalized, half* qkv,
                  half* context, half* gate_up, half* activation, int parents,
                  cudaStream_t stream, LinearOperator& linear,
                  SwiGluOperator& swiglu_op,
                  Profiler* profiler = nullptr,
                  bool parent_head_attention = false,
                  bool tuned_mlp = false,
                  bool half2_norm = false,
                   bool packed_gateup = false,
                   bool output_norm = false,
                   bool qkv_n128 = false,
                   bool input_pre_normalized = false,
                  const half* next_embedding = nullptr,
                  const half* next_attention_norm = nullptr,
                  bool next_norm_k16 = false,
                  const half* route_origin = nullptr,
                   float route_gate = 0.f,
                   const half* next_route_start_embedding = nullptr,
                   const half* next_route_start_norm = nullptr,
                   half* next_route_origin = nullptr,
                   bool route_next_start_k16 = false) {
  constexpr int Qkv = Width + 64;
  const int rows = parents * kTokens;
  if (input_pre_normalized && Width != kCoreWidth) return cudaErrorInvalidValue;
  if (!input_pre_normalized) {
    if (auto error = profile_begin(profiler, ProfileStage::InputNorm, stream)) return error;
    if constexpr (Width == kCoreWidth) {
      if (half2_norm) {
        if (embedding)
          rmsnorm_add_half2<Width><<<rows, Width / 2, 0, stream>>>(
              hidden, embedding, weights.attention_norm, normalized, rows);
        else
          rmsnorm_half2<Width><<<rows, Width / 2, 0, stream>>>(
              hidden, weights.attention_norm, normalized, rows);
      } else if (embedding)
        rmsnorm_add<Width><<<rows, 256, 0, stream>>>(
            hidden, embedding, weights.attention_norm, normalized, rows);
      else
        rmsnorm<Width><<<rows, 256, 0, stream>>>(
            hidden, weights.attention_norm, normalized, rows);
    } else if (embedding)
      rmsnorm_add<Width><<<rows, 256, 0, stream>>>(
          hidden, embedding, weights.attention_norm, normalized, rows);
    else
      rmsnorm<Width><<<rows, 256, 0, stream>>>(
          hidden, weights.attention_norm, normalized, rows);
    if (auto error = profile_end(profiler, stream)) return error;
  }
  if (auto error = profile_begin(profiler, ProfileStage::Qkv, stream)) return error;
  if constexpr (Width == kCoreWidth) {
    if (qkv_n128) {
      const auto error = t4chain::qkv_sm75::launch_qkv_n128_sm75(
          normalized, weights.qkv, qkv, rows, stream);
      if (error != cudaSuccess) return error;
    } else if (gemm(linear, rows, Qkv, Width, normalized, weights.qkv, qkv,
                    stream) != cutlass::Status::kSuccess) {
      return cudaErrorInvalidValue;
    }
  } else {
    if (qkv_n128) return cudaErrorInvalidValue;
    if (gemm(linear, rows, Qkv, Width, normalized, weights.qkv, qkv, stream) !=
        cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  }
  if (auto error = profile_end(profiler, stream)) return error;
  if (auto error = profile_begin(profiler, ProfileStage::Attention, stream)) return error;
  if (parent_head_attention)
    causal_gqa57_parent_head<Width><<<parents * (Width / 32), 256, 0, stream>>>(
        qkv, context, parents);
  else
    causal_gqa57_two_groups<Width><<<parents, 256, 0, stream>>>(qkv, context, parents);
  if (auto error = profile_end(profiler, stream)) return error;
  if (auto error = profile_begin(profiler, ProfileStage::Output, stream)) return error;
  if (output_norm) {
    if constexpr (Width == kCoreWidth) {
      const auto error = t4chain::launch_output_residual_norm_sm75(
          context, weights.output, hidden, weights.mlp_norm,
          residual_scratch, normalized, rows, attention_gate, stream);
      if (error != cudaSuccess) return error;
    } else {
      return cudaErrorInvalidValue;
    }
    if (auto error = profile_end(profiler, stream)) return error;
  } else {
    if (gemm(linear, rows, Width, Width, context, weights.output, normalized,
             stream) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
    if (auto error = profile_end(profiler, stream)) return error;
    if (auto error = profile_begin(profiler, ProfileStage::ResidualNorm, stream)) return error;
    if constexpr (Width == kCoreWidth) {
      if (half2_norm)
        residual_rmsnorm_half2<Width><<<rows, Width / 2, 0, stream>>>(
            hidden, normalized, weights.mlp_norm, residual_scratch, normalized,
            attention_gate, rows);
      else
        residual_rmsnorm<Width><<<rows, 256, 0, stream>>>(
            hidden, normalized, weights.mlp_norm, residual_scratch, normalized,
            attention_gate, rows);
    } else
      residual_rmsnorm<Width><<<rows, 256, 0, stream>>>(
          hidden, normalized, weights.mlp_norm, residual_scratch, normalized,
          attention_gate, rows);
    if (auto error = profile_end(profiler, stream)) return error;
  }
  if (auto error = profile_begin(profiler, ProfileStage::Gate, stream)) return error;
  TunedGemm tuned_linear;
  TunedSwiGluGemm tuned_swiglu;
  if (packed_gateup) {
    if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
      const auto error = t4chain::launch_paired_swiglu_sm75(
          normalized, weights.gate_up, activation, rows, Width, Ffn, stream);
      if (error != cudaSuccess) return error;
    } else {
      return cudaErrorInvalidValue;
    }
    if (auto error = profile_end(profiler, stream)) return error;
  } else {
    if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
      if (tuned_mlp) {
        if (gemm(tuned_linear, rows, Ffn, Width, normalized, weights.gate_up,
                 gate_up, stream) != cutlass::Status::kSuccess)
          return cudaErrorInvalidValue;
      } else if (gemm(linear, rows, Ffn, Width, normalized, weights.gate_up,
                      gate_up, stream) != cutlass::Status::kSuccess)
        return cudaErrorInvalidValue;
    } else if (gemm(linear, rows, Ffn, Width, normalized, weights.gate_up,
                    gate_up, stream) != cutlass::Status::kSuccess)
      return cudaErrorInvalidValue;
    if (auto error = profile_end(profiler, stream)) return error;
    if (auto error = profile_begin(profiler, ProfileStage::UpSwiGlu, stream)) return error;
    if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
      if (tuned_mlp) {
        if (gemm_swiglu(tuned_swiglu, rows, Ffn, Width, normalized,
                        weights.gate_up + size_t(Ffn) * Width, gate_up,
                        activation, stream) != cutlass::Status::kSuccess)
          return cudaErrorInvalidValue;
      } else if (gemm_swiglu(swiglu_op, rows, Ffn, Width, normalized,
                             weights.gate_up + size_t(Ffn) * Width, gate_up,
                             activation, stream) != cutlass::Status::kSuccess)
        return cudaErrorInvalidValue;
    } else if (gemm_swiglu(swiglu_op, rows, Ffn, Width, normalized,
                           weights.gate_up + size_t(Ffn) * Width, gate_up,
                           activation, stream) != cutlass::Status::kSuccess)
      return cudaErrorInvalidValue;
    if (auto error = profile_end(profiler, stream)) return error;
  }
  if (auto error = profile_begin(profiler, ProfileStage::Down, stream)) return error;
  const bool route_next_start = next_route_start_embedding ||
                                next_route_start_norm || next_route_origin;
  if (route_origin && (next_embedding || next_attention_norm))
    return cudaErrorInvalidValue;
  if (route_next_start) {
    if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
      if (!route_origin || !next_route_start_embedding ||
          !next_route_start_norm || !next_route_origin || !half2_norm)
        return cudaErrorInvalidValue;
      const auto error = route_next_start_k16
          ? t4chain::launch_down_residual_route_mix_next_start_k16_sm75(
                activation, weights.down, residual_scratch, route_origin,
                next_route_start_embedding, next_route_start_norm, hidden,
                next_route_origin, rows, mlp_gate, route_gate, stream)
          : t4chain::launch_down_residual_route_mix_next_start_sm75(
                activation, weights.down, residual_scratch, route_origin,
                next_route_start_embedding, next_route_start_norm, hidden,
                next_route_origin, rows, mlp_gate, route_gate, stream);
      if (error != cudaSuccess) return error;
    } else {
      return cudaErrorInvalidValue;
    }
  } else if (route_origin) {
    if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
      if (!half2_norm) return cudaErrorInvalidValue;
      const auto error = t4chain::launch_down_residual_route_mix_sm75(
          activation, weights.down, residual_scratch, route_origin, hidden,
          rows, mlp_gate, route_gate, stream);
      if (error != cudaSuccess) return error;
    } else {
      return cudaErrorInvalidValue;
    }
  } else if (next_embedding || next_attention_norm) {
    if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
      if (!next_embedding || !next_attention_norm || !half2_norm)
        return cudaErrorInvalidValue;
      const auto error = next_norm_k16
          ? t4chain::launch_down_residual_next_norm_k16_sm75(
                activation, weights.down, residual_scratch, hidden,
                next_embedding, next_attention_norm, normalized, rows,
                mlp_gate, stream)
          : t4chain::launch_down_residual_next_norm_sm75(
                activation, weights.down, residual_scratch, hidden,
                next_embedding, next_attention_norm, normalized, rows,
                mlp_gate, stream);
      if (error != cudaSuccess) return error;
    } else {
      return cudaErrorInvalidValue;
    }
  } else if constexpr (Width == kCoreWidth && Ffn == kCoreFfn) {
    if (tuned_mlp) {
      if (t4chain::cutlass_down_residual(
              tuned_linear, rows, Width, Ffn, activation, weights.down,
              residual_scratch, hidden, mlp_gate, stream) !=
          cutlass::Status::kSuccess) return cudaErrorInvalidValue;
    } else if (t4chain::cutlass_down_residual(
                   linear, rows, Width, Ffn, activation, weights.down,
                   residual_scratch, hidden, mlp_gate, stream) !=
               cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  } else if (t4chain::cutlass_down_residual(
                 linear, rows, Width, Ffn, activation, weights.down,
                 residual_scratch, hidden, mlp_gate, stream) !=
             cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  if (auto error = profile_end(profiler, stream)) return error;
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

cudaError_t launch_impl(ModelArgs const& m, Workspace const& w,
                        cudaStream_t stream, Profiler* profiler,
                        bool parent_head_attention, bool tuned_mlp,
                         bool half2_norm, int core_tile_parents = 0,
                         bool compact_core = false, bool compact64_gemm = false,
                         bool core_packed_gateup = false,
                         bool core_output_norm = false,
                          bool core_down_next_norm = false,
                          bool core_down_route_mix = false,
                           bool core_down_route_mix_next_start = false,
                           bool core_down_route_mix_next_start_k16 = false,
                           bool core_down_next_norm_k16 = false,
                           bool core_qkv_n128 = false) {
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
  if (core_down_next_norm &&
      (!half2_norm || !core_packed_gateup || !core_output_norm ||
       core_tile_parents || compact_core || compact64_gemm))
    return cudaErrorInvalidValue;
  if (core_down_route_mix && !core_down_next_norm)
    return cudaErrorInvalidValue;
  if (core_down_route_mix_next_start && !core_down_route_mix)
    return cudaErrorInvalidValue;
  if (core_down_route_mix_next_start_k16 &&
      !core_down_route_mix_next_start)
    return cudaErrorInvalidValue;
  if (core_down_next_norm_k16 && !core_down_next_norm)
    return cudaErrorInvalidValue;
  if (core_qkv_n128 &&
      (!half2_norm || !core_packed_gateup || !core_output_norm ||
       !core_down_next_norm || !core_down_route_mix ||
       !core_down_route_mix_next_start ||
       core_down_route_mix_next_start_k16 || core_down_next_norm_k16 ||
       core_tile_parents || compact_core || compact64_gemm))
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
        stream, linear, swiglu_op, nullptr, parent_head_attention, tuned_mlp,
        half2_norm);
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
      linear, swiglu_op, nullptr, parent_head_attention, tuned_mlp, half2_norm);
  if (error != cudaSuccess) return error;
  cudaMemcpyAsync(w.middle_skip, w.middle_ping,
                  size_t(rows) * kMiddleWidth * sizeof(half),
                  cudaMemcpyDeviceToDevice, stream);
  if (gemm(linear, rows, kCoreWidth, kMiddleWidth, w.middle_ping,
           m.down_middle_core, w.core_ping, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  // Parent-independent traversal. Attention and normalization never reduce
  // across parents, so moving the tile loop outside the unchanged program is
  // legal. A single stream supplies every inter-kernel ownership boundary.
  const auto core_program = [&](Workspace const& w, int parents,
                               auto& core_linear, auto& core_swiglu) -> cudaError_t {
  const int rows = parents * kTokens;
  cudaError_t error = cudaSuccess;
  bool input_pre_normalized = false;
  for (int cell = 0; cell < kCoreCells; ++cell)
    for (int step = 0; step < kCoreRepeats; ++step) {
      const int call = cell * kCoreRepeats + step;
      const bool fuse_to_next = core_down_next_norm && call + 1 < kCoreCalls;
      const int next_step = (step + 1) % kCoreRepeats;
      MatrixPair call_weights = m.core_cells[cell];
      call_weights.attention_norm = m.core_attention_norms + call * kCoreWidth;
      call_weights.mlp_norm = m.core_mlp_norms + call * kCoreWidth;
      error = block<kCoreWidth, kCoreFfn>(
          call_weights, m.core_step_embeddings + step * kCoreWidth,
          m.core_attention_gates[call], m.core_mlp_gates[call], w.core_ping,
          w.core_pong, w.normalized, w.qkv, w.context, w.gate_up, w.activation,
           parents, stream, core_linear, core_swiglu, profiler, parent_head_attention,
           tuned_mlp, half2_norm, core_packed_gateup, core_output_norm,
           core_qkv_n128, input_pre_normalized,
           fuse_to_next ? m.core_step_embeddings + next_step * kCoreWidth : nullptr,
           fuse_to_next ? m.core_attention_norms + (call + 1) * kCoreWidth : nullptr,
           fuse_to_next && core_down_next_norm_k16);
      if (error != cudaSuccess) return error;
      input_pre_normalized = fuse_to_next;
    }
  input_pre_normalized = false;
  bool route_start_precomputed = false;
  for (int step = 0; step < m.route_step_count; ++step) {
    const int cell = m.route_cell_ids[step];
    const int flags = m.route_step_flags[step];
    if (cell < 0 || cell >= kCoreCells) return cudaErrorInvalidValue;
    const half* route_norm = m.route_attention_norms + size_t(step) * kCoreWidth;
    if (flags & 1) {
      input_pre_normalized = false;
      if (route_start_precomputed) {
        route_start_precomputed = false;
      } else {
        if (auto profile_error = profile_begin(profiler, ProfileStage::RouteBoundary, stream)) return profile_error;
        if (half2_norm)
          route_start_rmsnorm_half2<kCoreWidth>
              <<<rows, kCoreWidth / 2, 0, stream>>>(
                  w.core_ping, m.route_embeddings + size_t(step) * kCoreWidth,
                  route_norm, w.core_ping, w.route_origin, rows);
        else
          route_start_rmsnorm<kCoreWidth><<<rows, 256, 0, stream>>>(
              w.core_ping, m.route_embeddings + size_t(step) * kCoreWidth,
              route_norm, w.core_ping, w.route_origin, rows);
        if (auto profile_error = profile_end(profiler, stream)) return profile_error;
      }
    } else if (route_start_precomputed) {
      return cudaErrorInvalidValue;
    }
    MatrixPair call_weights = m.core_cells[cell];
    call_weights.attention_norm = route_norm;
    call_weights.mlp_norm = m.route_mlp_norms + size_t(step) * kCoreWidth;
    const bool has_next = step + 1 < m.route_step_count;
    const int next_flags = has_next ? m.route_step_flags[step + 1] : 0;
    const bool fuse_route_mix = core_down_route_mix && (flags & 2);
    const bool fuse_route_next_start = core_down_route_mix_next_start &&
                                       fuse_route_mix && has_next &&
                                       (next_flags & 1);
    const bool fuse_to_next = core_down_next_norm && !fuse_route_mix &&
                              !(flags & 2) && has_next &&
                              !(next_flags & 1);
    error = block<kCoreWidth, kCoreFfn>(
        call_weights,
        m.route_position_embeddings + size_t(step) * kCoreWidth,
        m.route_local_gates[step], m.route_local_gates[step], w.core_ping,
        w.core_pong, w.normalized, w.qkv, w.context, w.gate_up, w.activation,
         parents, stream, core_linear, core_swiglu, profiler, parent_head_attention,
         tuned_mlp, half2_norm, core_packed_gateup, core_output_norm,
         core_qkv_n128, input_pre_normalized,
         fuse_to_next ? m.route_position_embeddings + size_t(step + 1) * kCoreWidth : nullptr,
         fuse_to_next ? m.route_attention_norms + size_t(step + 1) * kCoreWidth : nullptr,
         fuse_to_next && core_down_next_norm_k16,
         fuse_route_mix ? w.route_origin : nullptr,
         fuse_route_mix ? m.route_gates[step] : 0.f,
         fuse_route_next_start
             ? m.route_embeddings + size_t(step + 1) * kCoreWidth : nullptr,
          fuse_route_next_start
              ? m.route_attention_norms + size_t(step + 1) * kCoreWidth : nullptr,
          fuse_route_next_start ? w.route_origin : nullptr,
          fuse_route_next_start && core_down_route_mix_next_start_k16);
    if (error != cudaSuccess) return error;
    input_pre_normalized = fuse_to_next;
    route_start_precomputed = fuse_route_next_start;
    if ((flags & 2) && !fuse_route_mix) {
      if (auto profile_error = profile_begin(profiler, ProfileStage::RouteBoundary, stream)) return profile_error;
      if (half2_norm)
        route_mix_rescale_half2<kCoreWidth>
            <<<rows, kCoreWidth / 2, 0, stream>>>(
                w.core_ping, w.route_origin, w.core_ping, m.route_gates[step],
                rows);
      else
        route_mix_rescale<kCoreWidth><<<rows, 256, 0, stream>>>(
            w.core_ping, w.route_origin, w.core_ping, m.route_gates[step], rows);
      if (auto profile_error = profile_end(profiler, stream)) return profile_error;
      input_pre_normalized = false;
    }
  }
  if (route_start_precomputed) return cudaErrorInvalidValue;
  return cudaSuccess;
  };
  const int tile_limit = core_tile_parents > 0 ? core_tile_parents : parents;
  for (int first = 0; first < parents;) {
    const int count = (parents - first < tile_limit) ? parents - first : tile_limit;
    Workspace tile = w;
    tile.core_ping = w.core_ping + size_t(first) * kTokens * kCoreWidth;
    if (compact_core) {
      // 1536 FP16 elements/token, including hidden and route origin:
      // hidden256 + origin256 + normalized256 + arena768.
      // QKV[320*M] and context[256*M] coexist in disjoint arena regions.
      // They die before Gate; Up reads source C and replaces it elementwise.
      // ResidualNorm stores hidden in place; Down likewise uses C == D.
      // No GEMM ever aliases its multiplicand A with destination D.
      tile.core_pong = tile.core_ping;
      tile.qkv = w.gate_up;
      tile.context = w.gate_up + size_t(count) * kTokens * (kCoreWidth + 64);
      tile.activation = w.gate_up;
    }
    if (compact64_gemm) {
      Compact64Gemm core_linear;
      Compact64SwiGluGemm core_swiglu;
      error = core_program(tile, count, core_linear, core_swiglu);
    } else {
      error = core_program(tile, count, linear, swiglu_op);
    }
    if (error != cudaSuccess) return error;
    first += count;
  }
  if (gemm(linear, rows, kMiddleWidth, kCoreWidth, w.core_ping,
           m.up_core_middle, w.middle_pong, stream) != cutlass::Status::kSuccess)
    return cudaErrorInvalidValue;
  skip_rescale<kMiddleWidth><<<rows, 256, 0, stream>>>(
      w.middle_pong, w.middle_skip, w.middle_ping, m.middle_skip_gate, rows);
  error = block<kMiddleWidth, kMiddleFfn>(
      m.middle_blocks[1], nullptr, 1.f, 1.f, w.middle_ping, w.middle_pong,
      w.normalized, w.qkv, w.context, w.gate_up, w.activation, parents, stream,
      linear, swiglu_op, nullptr, parent_head_attention, tuned_mlp, half2_norm);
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
        stream, linear, swiglu_op, nullptr, parent_head_attention, tuned_mlp,
        half2_norm);
    if (error != cudaSuccess) return error;
  }
  final_norm_head<<<parents, 32 * kActions, 0, stream>>>(
      w.outer_pong, m.final_norm, m.output_head, m.scores, parents);
  return cudaPeekAtLastError();
}

cudaError_t launch(ModelArgs const& m, Workspace const& w, cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, false);
}

cudaError_t launch_parent_head(ModelArgs const& m, Workspace const& w,
                               cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, true, false, false);
}

cudaError_t launch_tuned_mlp(ModelArgs const& m, Workspace const& w,
                             cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, true, false);
}

cudaError_t launch_half2_norm(ModelArgs const& m, Workspace const& w,
                              cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true);
}

cudaError_t launch_packed_gateup(ModelArgs const& m, Workspace const& w,
                                cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true);
}

cudaError_t launch_output_norm(ModelArgs const& m, Workspace const& w,
                              cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true, true);
}

cudaError_t launch_down_next_norm(ModelArgs const& m, Workspace const& w,
                                  cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true, true, true);
}

cudaError_t launch_down_route_mix(ModelArgs const& m, Workspace const& w,
                                  cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true, true, true, true);
}

cudaError_t launch_down_route_mix_next_start(ModelArgs const& m,
                                             Workspace const& w,
                                             cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                      0, false, false, true, true, true, true, true);
}

cudaError_t launch_qkv_n128(ModelArgs const& m, Workspace const& w,
                            cudaStream_t stream) {
  // V24 plus one explicit shape specialization: all 258 core QKV calls use
  // CTA 128x128x32. Stem, tail, chain order and fused epilogues are unchanged.
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true, true, true, true, true,
                     false, false, true);
}

cudaError_t launch_down_route_mix_next_start_k16(ModelArgs const& m,
                                                 Workspace const& w,
                                                 cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true, true, true, true, true, true);
}

cudaError_t launch_down_fused_k16_256(ModelArgs const& m,
                                      Workspace const& w,
                                      cudaStream_t stream) {
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     0, false, false, true, true, true, true, true, true, true);
}

cudaError_t launch_core_tiled(ModelArgs const& m, Workspace const& w,
                              int tile_parents, cudaStream_t stream) {
  if (tile_parents <= 0) return cudaErrorInvalidValue;
  return launch_impl(m, w, stream, nullptr, false, false, true, tile_parents, false);
}

cudaError_t launch_core_compact(ModelArgs const& m, Workspace const& w,
                                int tile_parents, cudaStream_t stream) {
  if (tile_parents <= 0) return cudaErrorInvalidValue;
  return launch_impl(m, w, stream, nullptr, false, false, true, tile_parents, true);
}

cudaError_t launch_core_compact64(ModelArgs const& m, Workspace const& w,
                                  int tile_parents, cudaStream_t stream) {
  if (tile_parents <= 0) return cudaErrorInvalidValue;
  return launch_impl(m, w, stream, nullptr, false, false, true,
                     tile_parents, true, true);
}

cudaError_t profile_impl(ModelArgs const& m, Workspace const& w,
                         ProfileResult* result, cudaStream_t stream,
                         bool parent_head_attention, bool tuned_mlp,
                         bool half2_norm) {
  if (!result) return cudaErrorInvalidValue;
  *result = {};
  cudaEvent_t begin = nullptr, end = nullptr;
  auto error = cudaEventCreate(&begin);
  if (error != cudaSuccess) return error;
  error = cudaEventCreate(&end);
  if (error != cudaSuccess) {
    cudaEventDestroy(begin);
    return error;
  }
  Profiler profiler;
  error = cudaEventRecord(begin, stream);
  if (error == cudaSuccess)
    error = launch_impl(m, w, stream, &profiler, parent_head_attention,
                        tuned_mlp, half2_norm);
  if (error == cudaSuccess) error = cudaEventRecord(end, stream);
  if (error == cudaSuccess) error = cudaEventSynchronize(end);
  if (error == cudaSuccess) error = cudaEventElapsedTime(&result->total_ms, begin, end);
  if (error == cudaSuccess) error = profiler.collect(result);
  result->core_calls = kCoreCalls + m.route_step_count;
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  return error;
}

cudaError_t profile(ModelArgs const& m, Workspace const& w,
                    ProfileResult* result, cudaStream_t stream) {
  return profile_impl(m, w, result, stream, false, false, false);
}

cudaError_t profile_parent_head(ModelArgs const& m, Workspace const& w,
                                ProfileResult* result, cudaStream_t stream) {
  return profile_impl(m, w, result, stream, true, false, false);
}

cudaError_t profile_tuned_mlp(ModelArgs const& m, Workspace const& w,
                              ProfileResult* result, cudaStream_t stream) {
  return profile_impl(m, w, result, stream, false, true, false);
}

cudaError_t profile_half2_norm(ModelArgs const& m, Workspace const& w,
                               ProfileResult* result, cudaStream_t stream) {
  return profile_impl(m, w, result, stream, false, false, true);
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

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_parent_head_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_parent_head(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_tuned_mlp_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_tuned_mlp(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_half2_norm_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_half2_norm(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_e2e57_launch_packed_gateup(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_packed_gateup(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_e2e57_launch_output_norm(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_output_norm(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_e2e57_launch_down_next_norm(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_down_next_norm(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_e2e57_launch_down_route_mix(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_down_route_mix(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t
t4chain_e2e57_launch_down_route_mix_next_start(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_down_route_mix_next_start(
      *model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_e2e57_launch_qkv_n128(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_qkv_n128(*model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t
t4chain_e2e57_launch_down_route_mix_next_start_k16(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_down_route_mix_next_start_k16(
      *model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t
t4chain_e2e57_launch_down_fused_k16_256(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_down_fused_k16_256(
      *model, *workspace, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_core_tiled_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, int tile_parents,
    cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_core_tiled(*model, *workspace, tile_parents, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_core_compact_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, int tile_parents,
    cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_core_compact(*model, *workspace, tile_parents, stream);
}

extern "C" T4CHAIN_E2E_EXPORT cudaError_t t4chain_launch_e2e57_core_compact64_abi(
    const t4chain::e2e57::ModelArgs* model,
    const t4chain::e2e57::Workspace* workspace, int tile_parents,
    cudaStream_t stream) {
  if (!model || !workspace) return cudaErrorInvalidValue;
  return t4chain::e2e57::launch_core_compact64(*model, *workspace, tile_parents, stream);
}
