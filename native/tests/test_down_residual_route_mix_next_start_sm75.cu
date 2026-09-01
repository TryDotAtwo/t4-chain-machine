#include "t4chain_cutlass_epilogues.h"
#include "t4chain_down_residual_route_mix_sm75.cuh"
#include "t4chain_e2e57_kernels.cuh"

#if __has_include("t4chain_down_residual_route_mix_next_start_sm75.cuh")
#include "t4chain_down_residual_route_mix_next_start_sm75.cuh"
#else
namespace t4chain {
inline cudaError_t launch_down_residual_route_mix_next_start_sm75(
    const half*, const half*, const half*, const half*, const half*,
    const half*, half*, half*, int, float, float, cudaStream_t) {
  return cudaErrorNotSupported;
}
}  // namespace t4chain
#endif

#include "cutlass/gemm/device/gemm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#ifdef T4CHAIN_TEST_DOWN_ROUTE_MIX_NEXT_START_K16
constexpr const char* kStageName = "down_route_mix_next_start_k16";
constexpr const char* kControlName = "down_route_mix_next_start_k32_control";
#else
constexpr const char* kStageName = "down_route_mix_next_start";
constexpr const char* kControlName = "down_route_mix_control";
#endif

#define CHECK(call) do { const auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "FAIL %s: %s at line %d\n", #call, cudaGetErrorString(e), __LINE__); \
  return 1; } } while (0)

using E = cutlass::half_t;
using Linear = cutlass::epilogue::thread::LinearCombination<E, 8, E, E>;
using Gemm = cutlass::gemm::device::Gemm<
    E, cutlass::layout::RowMajor, E, cutlass::layout::ColumnMajor,
    E, cutlass::layout::RowMajor, E, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75, cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 8>,
    Linear, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;

struct Buffer {
  half* p = nullptr;
  ~Buffer() { if (p) cudaFree(p); }
  cudaError_t allocate(size_t count) { return cudaMalloc(&p, count * sizeof(half)); }
};

uint32_t random_bits(uint32_t& state) {
  state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state;
}

int check_case(int rows, float mlp_gate, float route_gate,
               bool residual_alias, bool origin_alias, cudaStream_t stream,
               bool benchmark = false) {
  constexpr int D = 256, F = 768, Guard = 64;
  const size_t hidden_count = size_t(rows) * D;
  const size_t activation_count = size_t(rows) * F;
  uint32_t seed = 19777 + rows;
  std::vector<half> activation(activation_count), weight(size_t(F) * D),
      residual(hidden_count), origin(hidden_count), embedding(D), norm(D);
  for (auto& value : activation)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 1024.f);
  for (auto& value : weight)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 32768.f);
  for (auto& value : residual)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 256.f);
  for (auto& value : origin)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 256.f);
  for (auto& value : embedding)
    value = __float2half(float(int(random_bits(seed) % 1025) - 512) / 1024.f);
  for (auto& value : norm)
    value = __float2half(.75f + float(random_bits(seed) % 513) / 1024.f);

  Buffer a, w, r, o, embed, n, ref_candidate, ref_mixed, ref_hidden,
      ref_next_origin, cand_r, cand_o, cand_hidden, cand_next_origin;
  CHECK(a.allocate(activation_count)); CHECK(w.allocate(weight.size()));
  CHECK(r.allocate(hidden_count)); CHECK(o.allocate(hidden_count));
  CHECK(embed.allocate(D)); CHECK(n.allocate(D));
  CHECK(ref_candidate.allocate(hidden_count)); CHECK(ref_mixed.allocate(hidden_count));
  CHECK(ref_hidden.allocate(hidden_count)); CHECK(ref_next_origin.allocate(hidden_count));
  CHECK(cand_r.allocate(hidden_count + 2 * Guard));
  CHECK(cand_o.allocate(hidden_count + 2 * Guard));
  CHECK(cand_hidden.allocate(hidden_count + 2 * Guard));
  CHECK(cand_next_origin.allocate(hidden_count + 2 * Guard));
  CHECK(cudaMemcpy(a.p, activation.data(), activation_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(w.p, weight.data(), weight.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(r.p, residual.data(), hidden_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(o.p, origin.data(), hidden_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(embed.p, embedding.data(), D * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(n.p, norm.data(), D * sizeof(half), cudaMemcpyHostToDevice));

  Gemm gemm;
  if (t4chain::cutlass_down_residual(gemm, rows, D, F, a.p, w.p, r.p,
                                    ref_candidate.p, mlp_gate, stream) !=
      cutlass::Status::kSuccess) return 1;
  t4chain::e2e57::route_mix_rescale_half2<D><<<rows, D / 2, 0, stream>>>(
      ref_candidate.p, o.p, ref_mixed.p, route_gate, rows);
  t4chain::e2e57::route_start_rmsnorm_half2<D><<<rows, D / 2, 0, stream>>>(
      ref_mixed.p, embed.p, n.p, ref_hidden.p, ref_next_origin.p, rows);
  CHECK(cudaGetLastError()); CHECK(cudaStreamSynchronize(stream));
  std::vector<half> expected_hidden(hidden_count), expected_origin(hidden_count);
  CHECK(cudaMemcpy(expected_hidden.data(), ref_hidden.p,
                   hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(expected_origin.data(), ref_next_origin.p,
                   hidden_count * sizeof(half), cudaMemcpyDeviceToHost));

  const half sentinel = __float2half(-123.f);
  std::vector<half> guarded(hidden_count + 2 * Guard, sentinel);
  std::vector<half> residual_guarded = guarded, origin_guarded = guarded;
  std::memcpy(residual_guarded.data() + Guard, residual.data(), hidden_count * sizeof(half));
  std::memcpy(origin_guarded.data() + Guard, origin.data(), hidden_count * sizeof(half));
  auto reset = [&]() -> cudaError_t {
    auto status = cudaMemcpyAsync(cand_r.p, residual_guarded.data(),
                                  residual_guarded.size() * sizeof(half),
                                  cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(cand_o.p, origin_guarded.data(),
                             origin_guarded.size() * sizeof(half),
                             cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(cand_hidden.p, guarded.data(),
                             guarded.size() * sizeof(half),
                             cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    return cudaMemcpyAsync(cand_next_origin.p, guarded.data(),
                           guarded.size() * sizeof(half),
                           cudaMemcpyHostToDevice, stream);
  };
  half* hidden = (residual_alias ? cand_r.p : cand_hidden.p) + Guard;
  half* current_origin = cand_o.p + Guard;
  half* next_origin = origin_alias ? current_origin : cand_next_origin.p + Guard;
  auto candidate = [&]() {
#ifdef T4CHAIN_TEST_DOWN_ROUTE_MIX_NEXT_START_K16
    return t4chain::launch_down_residual_route_mix_next_start_k16_sm75(
#else
    return t4chain::launch_down_residual_route_mix_next_start_sm75(
#endif
        a.p, w.p, cand_r.p + Guard, current_origin, embed.p, n.p, hidden,
        next_origin, rows, mlp_gate, route_gate, stream);
  };
  auto validate = [&](const char* phase) {
    std::vector<half> output_hidden(guarded.size()), output_origin(guarded.size());
    if (cudaMemcpy(output_hidden.data(), hidden - Guard,
                   output_hidden.size() * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(output_origin.data(), next_origin - Guard,
                   output_origin.size() * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess)
      return false;
    size_t hidden_mismatch = 0, origin_mismatch = 0, bad_guard = 0, finite = 0;
    for (int i = 0; i < Guard; ++i) {
      bad_guard += std::memcmp(&output_hidden[i], &sentinel, sizeof(half)) != 0;
      bad_guard += std::memcmp(&output_hidden[Guard + hidden_count + i], &sentinel, sizeof(half)) != 0;
      bad_guard += std::memcmp(&output_origin[i], &sentinel, sizeof(half)) != 0;
      bad_guard += std::memcmp(&output_origin[Guard + hidden_count + i], &sentinel, sizeof(half)) != 0;
    }
    for (size_t i = 0; i < hidden_count; ++i) {
      hidden_mismatch += std::memcmp(&output_hidden[Guard + i], &expected_hidden[i], sizeof(half)) != 0;
      origin_mismatch += std::memcmp(&output_origin[Guard + i], &expected_origin[i], sizeof(half)) != 0;
      finite += std::isfinite(__half2float(output_hidden[Guard + i]));
      finite += std::isfinite(__half2float(output_origin[Guard + i]));
    }
    const bool pass = hidden_mismatch == 0 && origin_mismatch == 0 &&
                      bad_guard == 0 && finite == 2 * hidden_count;
    std::printf("%s rows=%d mlp_gate=%g route_gate=%g "
                "residual_alias=%d origin_alias=%d phase=%s hidden_mismatch=%zu "
                "origin_mismatch=%zu guards=%zu finite=%zu count=%zu %s\n",
                kStageName, rows, mlp_gate, route_gate, residual_alias,
                origin_alias, phase,
                hidden_mismatch, origin_mismatch, bad_guard, finite,
                2 * hidden_count, pass ? "PASS" : "FAIL");
    return pass;
  };

  for (int captured = 0; captured < 2; ++captured) {
    CHECK(reset()); CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    if (captured) CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const auto status = candidate();
    if (status != cudaSuccess) {
      std::fprintf(stderr, "FAIL candidate unavailable: %s\n", cudaGetErrorString(status));
      return 2;
    }
    if (captured) {
      CHECK(cudaStreamEndCapture(stream, &graph));
      size_t nodes = 0; CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
      if (nodes != 1) { std::fprintf(stderr, "FAIL expected1kernel, got%zu\n", nodes); return 2; }
      CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CHECK(cudaGraphLaunch(exec, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    if (!validate(captured ? "captured" : "eager")) return 2;
    if (captured) { CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(graph)); }
  }

  if (benchmark) {
    if (residual_alias || origin_alias) return 2;
    auto control = [&]() -> cudaError_t {
#ifdef T4CHAIN_TEST_DOWN_ROUTE_MIX_NEXT_START_K16
      return t4chain::launch_down_residual_route_mix_next_start_sm75(
          a.p, w.p, r.p, o.p, embed.p, n.p, ref_hidden.p,
          ref_next_origin.p, rows, mlp_gate, route_gate, stream);
#else
      auto status = t4chain::launch_down_residual_route_mix_sm75(
          a.p, w.p, r.p, o.p, ref_mixed.p, rows, mlp_gate, route_gate, stream);
      if (status != cudaSuccess) return status;
      t4chain::e2e57::route_start_rmsnorm_half2<D><<<rows, D / 2, 0, stream>>>(
          ref_mixed.p, embed.p, n.p, ref_hidden.p, ref_next_origin.p, rows);
      return cudaGetLastError();
#endif
    };
    CHECK(reset()); CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graphs[2] = {}; cudaGraphExec_t execs[2] = {};
    cudaEvent_t start, stop; CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      CHECK(variant ? candidate() : control());
      CHECK(cudaStreamEndCapture(stream, &graphs[variant]));
      size_t nodes = 0; CHECK(cudaGraphGetNodes(graphs[variant], nullptr, &nodes));
#ifdef T4CHAIN_TEST_DOWN_ROUTE_MIX_NEXT_START_K16
      const size_t expected_nodes = 1;
#else
      const size_t expected_nodes = size_t(variant ? 1 : 2);
#endif
      if (nodes != expected_nodes) {
        std::fprintf(stderr, "FAIL benchmark graph nodes variant=%d got=%zu\n", variant, nodes);
        return 2;
      }
      CHECK(cudaGraphInstantiate(&execs[variant], graphs[variant], nullptr, nullptr, 0));
    }
    for (int warm = 0; warm < 5; ++warm)
      for (int variant = 0; variant < 2; ++variant)
        CHECK(cudaGraphLaunch(execs[variant], stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int sample = 0; sample < 8; ++sample) for (int order = 0; order < 2; ++order) {
      const int variant = (sample + order) % 2;
      if (sample == 7) {
        CHECK(cudaMemsetAsync(variant ? hidden : ref_hidden.p, 0xff,
                              hidden_count * sizeof(half), stream));
        CHECK(cudaMemsetAsync(variant ? next_origin : ref_next_origin.p, 0xff,
                              hidden_count * sizeof(half), stream));
      }
      CHECK(cudaEventRecord(start, stream));
      for (int repeat = 0; repeat < 10; ++repeat)
        CHECK(cudaGraphLaunch(execs[variant], stream));
      CHECK(cudaEventRecord(stop, stream)); CHECK(cudaEventSynchronize(stop));
      float elapsed = 0; CHECK(cudaEventElapsedTime(&elapsed, start, stop));
      const double ms = elapsed / 10.0;
      const double flops = 2.0 * rows * D * F;
      if (!(ms > 0) || !std::isfinite(ms)) return 2;
      std::printf("{\"stage\":\"%s\",\"variant\":\"%s\","
                  "\"rows\":%d,\"sample\":%d,\"order\":%d,\"repeats\":10,"
                  "\"ms\":%.9f,\"gemm_flops\":%.0f,\"gemm_work_tflops\":%.9f}\n",
                  kStageName, variant ? kStageName : kControlName, rows,
                  sample, order, ms, flops, flops / (ms * 1e9));
      if (sample == 7) {
        if (variant) {
          if (!validate("final_timed")) return 2;
        } else {
          std::vector<half> output_hidden(hidden_count), output_origin(hidden_count);
          CHECK(cudaMemcpy(output_hidden.data(), ref_hidden.p,
                           hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
          CHECK(cudaMemcpy(output_origin.data(), ref_next_origin.p,
                           hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
          if (std::memcmp(output_hidden.data(), expected_hidden.data(),
                          hidden_count * sizeof(half)) ||
              std::memcmp(output_origin.data(), expected_origin.data(),
                          hidden_count * sizeof(half))) {
            std::fprintf(stderr, "FAIL control final timed output\n"); return 2;
          }
          std::printf("%s control_final_timed rows=%d PASS\n", kStageName, rows);
        }
      }
    }
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaGraphExecDestroy(execs[variant])); CHECK(cudaGraphDestroy(graphs[variant]));
    }
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
  }
  return 0;
}

int main(int argc, char** argv) {
  const bool quick = argc == 2 && std::strcmp(argv[1], "--quick") == 0;
  const bool benchmark = argc == 2 && std::strcmp(argv[1], "--benchmark") == 0;
  if (argc > 1 && !quick && !benchmark) return 2;
  cudaStream_t stream; CHECK(cudaStreamCreate(&stream));
  if (benchmark) {
    for (int batch : {64, 256, 4096})
      if (int status = check_case(batch * 57, .3f, .25f, false, false,
                                  stream, true))
        return status;
  } else {
    const std::vector<int> rows = quick ? std::vector<int>{1, 129, 1767} :
        std::vector<int>{1, 17, 57, 127, 128, 129, 456, 1767};
    const std::vector<std::pair<float, float>> gates =
        {{0.f, 0.f}, {.3f, .25f}, {1.1f, 1.f}, {-.75f, -.4f}};
    for (int row : rows) for (auto [mlp_gate, route_gate] : gates)
      for (bool residual_alias : {false, true})
        for (bool origin_alias : {false, true})
          if (int status = check_case(row, mlp_gate, route_gate,
                                      residual_alias, origin_alias, stream))
            return status;
  }
  CHECK(cudaStreamDestroy(stream));
  std::printf("%s all_cases=PASS\n", kStageName); return 0;
}
