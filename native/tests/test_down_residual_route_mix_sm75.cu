#include "t4chain_cutlass_epilogues.h"
#include "t4chain_e2e57_kernels.cuh"

#if __has_include("t4chain_down_residual_route_mix_sm75.cuh")
#include "t4chain_down_residual_route_mix_sm75.cuh"
#else
namespace t4chain {
inline cudaError_t launch_down_residual_route_mix_sm75(
    const half*, const half*, const half*, const half*, half*, int, float,
    float, cudaStream_t) {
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

int check_case(int rows, float mlp_gate, float route_gate, bool alias,
               cudaStream_t stream, bool benchmark = false) {
  constexpr int D = 256, F = 768, Guard = 64;
  const size_t hidden_count = size_t(rows) * D;
  const size_t activation_count = size_t(rows) * F;
  uint32_t seed = 9127 + rows;
  std::vector<half> activation(activation_count), weight(size_t(F) * D),
      residual(hidden_count), origin(hidden_count);
  for (auto& value : activation)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 1024.f);
  for (auto& value : weight)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 32768.f);
  for (auto& value : residual)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 256.f);
  for (auto& value : origin)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 256.f);

  Buffer a, w, r, o, ref_candidate, ref_hidden, cand_r, cand_hidden;
  CHECK(a.allocate(activation_count)); CHECK(w.allocate(weight.size()));
  CHECK(r.allocate(hidden_count)); CHECK(o.allocate(hidden_count));
  CHECK(ref_candidate.allocate(hidden_count)); CHECK(ref_hidden.allocate(hidden_count));
  CHECK(cand_r.allocate(hidden_count + 2 * Guard));
  CHECK(cand_hidden.allocate(hidden_count + 2 * Guard));
  CHECK(cudaMemcpy(a.p, activation.data(), activation_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(w.p, weight.data(), weight.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(r.p, residual.data(), hidden_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(o.p, origin.data(), hidden_count * sizeof(half), cudaMemcpyHostToDevice));

  Gemm gemm;
  auto reference = [&]() -> cudaError_t {
    if (t4chain::cutlass_down_residual(gemm, rows, D, F, a.p, w.p, r.p,
                                      ref_candidate.p, mlp_gate, stream) !=
        cutlass::Status::kSuccess)
      return cudaErrorInvalidValue;
    t4chain::e2e57::route_mix_rescale_half2<D><<<rows, D / 2, 0, stream>>>(
        ref_candidate.p, o.p, ref_hidden.p, route_gate, rows);
    return cudaGetLastError();
  };
  CHECK(reference()); CHECK(cudaStreamSynchronize(stream));
  std::vector<half> expected(hidden_count);
  CHECK(cudaMemcpy(expected.data(), ref_hidden.p, hidden_count * sizeof(half),
                   cudaMemcpyDeviceToHost));

  const half sentinel = __float2half(-123.f);
  std::vector<half> guarded(hidden_count + 2 * Guard, sentinel);
  std::vector<half> input_guarded = guarded;
  std::memcpy(input_guarded.data() + Guard, residual.data(), hidden_count * sizeof(half));
  auto reset = [&]() -> cudaError_t {
    auto status = cudaMemcpyAsync(cand_r.p, input_guarded.data(),
                                  input_guarded.size() * sizeof(half),
                                  cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    return cudaMemcpyAsync(cand_hidden.p, guarded.data(), guarded.size() * sizeof(half),
                           cudaMemcpyHostToDevice, stream);
  };
  half* hidden = (alias ? cand_r.p : cand_hidden.p) + Guard;
  auto candidate = [&]() {
    return t4chain::launch_down_residual_route_mix_sm75(
        a.p, w.p, cand_r.p + Guard, o.p, hidden, rows, mlp_gate, route_gate,
        stream);
  };
  auto validate = [&](const char* phase) {
    std::vector<half> output(guarded.size());
    if (cudaMemcpy(output.data(), hidden - Guard, output.size() * sizeof(half),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      return false;
    size_t mismatches = 0, bad_guard = 0, finite = 0;
    for (int i = 0; i < Guard; ++i) {
      bad_guard += std::memcmp(&output[i], &sentinel, sizeof(half)) != 0;
      bad_guard += std::memcmp(&output[Guard + hidden_count + i], &sentinel,
                               sizeof(half)) != 0;
    }
    for (size_t i = 0; i < hidden_count; ++i) {
      mismatches += std::memcmp(&output[Guard + i], &expected[i], sizeof(half)) != 0;
      finite += std::isfinite(__half2float(output[Guard + i]));
    }
    const bool pass = mismatches == 0 && bad_guard == 0 && finite == hidden_count;
    std::printf("down_route_mix rows=%d mlp_gate=%g route_gate=%g alias=%d "
                "phase=%s mismatch=%zu guards=%zu finite=%zu count=%zu %s\n",
                rows, mlp_gate, route_gate, alias, phase, mismatches, bad_guard,
                finite, hidden_count, pass ? "PASS" : "FAIL");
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
      if (nodes != 1) {
        std::fprintf(stderr, "FAIL expected1kernel, got%zu\n", nodes); return 2;
      }
      CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CHECK(cudaGraphLaunch(exec, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    if (!validate(captured ? "captured" : "eager")) return 2;
    if (captured) { CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(graph)); }
  }

  std::vector<half> check_a(activation_count), check_w(weight.size()),
      check_o(hidden_count), check_r(guarded.size());
  CHECK(cudaMemcpy(check_a.data(), a.p, activation_count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_w.data(), w.p, weight.size() * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_o.data(), o.p, hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_r.data(), cand_r.p, guarded.size() * sizeof(half), cudaMemcpyDeviceToHost));
  if (std::memcmp(check_a.data(), activation.data(), activation_count * sizeof(half)) ||
      std::memcmp(check_w.data(), weight.data(), weight.size() * sizeof(half)) ||
      std::memcmp(check_o.data(), origin.data(), hidden_count * sizeof(half)) ||
      (!alias && std::memcmp(check_r.data(), input_guarded.data(),
                             input_guarded.size() * sizeof(half)))) {
    std::fprintf(stderr, "FAIL modified immutable input\n"); return 2;
  }

  if (benchmark) {
    if (alias) return 2;
    cudaGraph_t graph[2] = {}; cudaGraphExec_t exec[2] = {};
    cudaEvent_t start, stop; CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      CHECK(variant ? candidate() : reference());
      CHECK(cudaStreamEndCapture(stream, &graph[variant]));
      CHECK(cudaGraphInstantiate(&exec[variant], graph[variant], nullptr, nullptr, 0));
    }
    for (int warm = 0; warm < 5; ++warm)
      for (int variant = 0; variant < 2; ++variant)
        CHECK(cudaGraphLaunch(exec[variant], stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int sample = 0; sample < 8; ++sample) for (int order = 0; order < 2; ++order) {
      const int variant = (sample + order) % 2;
      if (sample == 7)
        CHECK(cudaMemsetAsync(variant ? hidden : ref_hidden.p, 0xff,
                              hidden_count * sizeof(half), stream));
      CHECK(cudaEventRecord(start, stream));
      for (int repeat = 0; repeat < 10; ++repeat)
        CHECK(cudaGraphLaunch(exec[variant], stream));
      CHECK(cudaEventRecord(stop, stream)); CHECK(cudaEventSynchronize(stop));
      float elapsed = 0; CHECK(cudaEventElapsedTime(&elapsed, start, stop));
      const double ms = elapsed / 10.0;
      const double flops = 2.0 * rows * D * F;
      if (!(ms > 0) || !std::isfinite(ms)) return 2;
      std::printf("{\"stage\":\"down_route_mix\",\"variant\":\"%s\","
                  "\"rows\":%d,\"sample\":%d,\"order\":%d,\"repeats\":10,"
                  "\"ms\":%.9f,\"gemm_flops\":%.0f,\"gemm_work_tflops\":%.9f}\n",
                  variant ? "down_route_mix" : "down_next_norm_control", rows,
                  sample, order, ms, flops, flops / (ms * 1e9));
      if (sample == 7) {
        if (variant) {
          if (!validate("final_timed")) return 2;
        } else {
          std::vector<half> output(hidden_count);
          CHECK(cudaMemcpy(output.data(), ref_hidden.p, hidden_count * sizeof(half),
                           cudaMemcpyDeviceToHost));
          if (std::memcmp(output.data(), expected.data(), hidden_count * sizeof(half))) {
            std::fprintf(stderr, "FAIL reference final timed output\n"); return 2;
          }
          std::printf("down_route_mix reference_final_timed rows=%d PASS\n", rows);
        }
      }
    }
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaGraphExecDestroy(exec[variant])); CHECK(cudaGraphDestroy(graph[variant]));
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
      if (int status = check_case(batch * 57, .3f, .25f, false, stream, true))
        return status;
  } else {
    const std::vector<int> rows = quick ? std::vector<int>{1, 129, 1767} :
        std::vector<int>{1, 17, 57, 127, 128, 129, 456, 1767};
    const std::vector<std::pair<float, float>> gates =
        {{0.f, 0.f}, {.3f, .25f}, {1.1f, 1.f}, {-.75f, -.4f}};
    for (int row : rows) for (auto [mlp_gate, route_gate] : gates)
      for (bool alias : {false, true})
        if (int status = check_case(row, mlp_gate, route_gate, alias, stream))
          return status;
    Buffer dummy; CHECK(dummy.allocate(128));
    if (t4chain::launch_down_residual_route_mix_sm75(
            nullptr, dummy.p, dummy.p, dummy.p, dummy.p + 16, 1, .3f, .25f,
            stream) != cudaErrorInvalidValue ||
        t4chain::launch_down_residual_route_mix_sm75(
            dummy.p, dummy.p, dummy.p, dummy.p, dummy.p + 16, 0, .3f, .25f,
            stream) != cudaErrorInvalidValue ||
        t4chain::launch_down_residual_route_mix_sm75(
            dummy.p + 1, dummy.p, dummy.p, dummy.p, dummy.p + 16, 1, .3f,
            .25f, stream) != cudaErrorInvalidValue ||
        t4chain::launch_down_residual_route_mix_sm75(
            dummy.p, dummy.p, dummy.p, dummy.p + 16, dummy.p + 16, 1, .3f,
            .25f, stream) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "FAIL invalid contract\n"); return 2;
    }
  }
  CHECK(cudaStreamDestroy(stream));
  std::printf("down_route_mix all_cases=PASS\n"); return 0;
}
