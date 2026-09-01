#include "t4chain_cutlass_epilogues.h"
#include "t4chain_e2e57_kernels.cuh"

#if __has_include("t4chain_down_residual_next_norm_sm75.cuh")
#include "t4chain_down_residual_next_norm_sm75.cuh"
#else
namespace t4chain {
inline cudaError_t launch_down_residual_next_norm_sm75(
    const half*, const half*, const half*, half*, const half*, const half*,
    half*, int, float, cudaStream_t) {
  return cudaErrorNotSupported;
}
}  // namespace t4chain
#endif

#include "cutlass/gemm/device/gemm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef T4CHAIN_TEST_DOWN_NEXT_NORM_K16
#define T4CHAIN_TEST_DOWN_NEXT_NORM_K16 0
#endif

constexpr const char* kStageName = T4CHAIN_TEST_DOWN_NEXT_NORM_K16
    ? "down_next_norm_k16" : "down_next_norm";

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

int check_case(int rows, float gate, bool alias, cudaStream_t stream,
               bool benchmark = false) {
  constexpr int D = 256, F = 768, Guard = 64;
  const size_t hidden_count = size_t(rows) * D;
  const size_t activation_count = size_t(rows) * F;
  uint32_t seed = 1729 + rows;
  std::vector<half> activation(activation_count), weight(size_t(F) * D),
      residual(hidden_count), embedding(D), norm(D);
  for (auto& v : activation)
    v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 1024.f);
  for (auto& v : weight)
    v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 32768.f);
  for (auto& v : residual)
    v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 256.f);
  for (auto& v : embedding)
    v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 4096.f);
  for (auto& v : norm)
    v = __float2half(float(random_bits(seed) % 1025) / 1024.f + 0.5f);

  Buffer a, w, r, emb, gamma, ref_hidden, ref_norm;
  Buffer cand_r, cand_hidden, cand_norm;
  CHECK(a.allocate(activation_count)); CHECK(w.allocate(weight.size()));
  CHECK(r.allocate(hidden_count)); CHECK(emb.allocate(D)); CHECK(gamma.allocate(D));
  CHECK(ref_hidden.allocate(hidden_count)); CHECK(ref_norm.allocate(hidden_count));
  CHECK(cand_r.allocate(hidden_count + 2 * Guard));
  CHECK(cand_hidden.allocate(hidden_count + 2 * Guard));
  CHECK(cand_norm.allocate(hidden_count + 2 * Guard));
  CHECK(cudaMemcpy(a.p, activation.data(), activation_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(w.p, weight.data(), weight.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(r.p, residual.data(), hidden_count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(emb.p, embedding.data(), D * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(gamma.p, norm.data(), D * sizeof(half), cudaMemcpyHostToDevice));

  Gemm gemm;
  auto reference = [&]() -> cudaError_t {
    if (t4chain::cutlass_down_residual(gemm, rows, D, F, a.p, w.p, r.p,
                                      ref_hidden.p, gate, stream) !=
        cutlass::Status::kSuccess)
      return cudaErrorInvalidValue;
    t4chain::e2e57::rmsnorm_add_half2<D><<<rows, D / 2, 0, stream>>>(
        ref_hidden.p, emb.p, gamma.p, ref_norm.p, rows);
    return cudaGetLastError();
  };
  CHECK(reference()); CHECK(cudaStreamSynchronize(stream));
  std::vector<half> expected_hidden(hidden_count), expected_norm(hidden_count);
  CHECK(cudaMemcpy(expected_hidden.data(), ref_hidden.p, hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(expected_norm.data(), ref_norm.p, hidden_count * sizeof(half), cudaMemcpyDeviceToHost));

  const half sentinel = __float2half(-123.f);
  std::vector<half> guarded(hidden_count + 2 * Guard, sentinel);
  std::vector<half> input_guarded = guarded;
  std::memcpy(input_guarded.data() + Guard, residual.data(), hidden_count * sizeof(half));
  auto reset = [&]() -> cudaError_t {
    auto status = cudaMemcpyAsync(cand_r.p, input_guarded.data(),
                                  input_guarded.size() * sizeof(half),
                                  cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(cand_hidden.p, guarded.data(),
                             guarded.size() * sizeof(half),
                             cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    return cudaMemcpyAsync(cand_norm.p, guarded.data(),
                           guarded.size() * sizeof(half),
                           cudaMemcpyHostToDevice, stream);
  };
  half* hidden = (alias ? cand_r.p : cand_hidden.p) + Guard;
  auto candidate = [&]() {
#if T4CHAIN_TEST_DOWN_NEXT_NORM_K16
    return t4chain::launch_down_residual_next_norm_k16_sm75(
        a.p, w.p, cand_r.p + Guard, hidden, emb.p, gamma.p,
        cand_norm.p + Guard, rows, gate, stream);
#else
    return t4chain::launch_down_residual_next_norm_sm75(
        a.p, w.p, cand_r.p + Guard, hidden, emb.p, gamma.p,
        cand_norm.p + Guard, rows, gate, stream);
#endif
  };
  auto validate = [&](const char* phase) {
    std::vector<half> h(guarded.size()), n(guarded.size());
    if (cudaMemcpy(h.data(), hidden - Guard, h.size() * sizeof(half),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(n.data(), cand_norm.p, n.size() * sizeof(half),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      return false;
    size_t bad_hidden = 0, bad_norm = 0, bad_guard = 0, finite = 0;
    for (int i = 0; i < Guard; ++i) for (auto* data : {&h, &n}) {
      bad_guard += std::memcmp(&(*data)[i], &sentinel, sizeof(half)) != 0;
      bad_guard += std::memcmp(&(*data)[Guard + hidden_count + i],
                               &sentinel, sizeof(half)) != 0;
    }
    for (size_t i = 0; i < hidden_count; ++i) {
      bad_hidden += std::memcmp(&h[Guard + i], &expected_hidden[i], sizeof(half)) != 0;
      bad_norm += std::memcmp(&n[Guard + i], &expected_norm[i], sizeof(half)) != 0;
      finite += std::isfinite(__half2float(h[Guard + i])) &&
                std::isfinite(__half2float(n[Guard + i]));
    }
    const bool pass = bad_hidden == 0 && bad_norm == 0 && bad_guard == 0 &&
                      finite == hidden_count;
    std::printf("%s rows=%d gate=%g alias=%d phase=%s "
                "hidden_mismatch=%zu norm_mismatch=%zu guards=%zu "
                "finite=%zu count=%zu %s\n", kStageName, rows, gate, alias, phase,
                bad_hidden, bad_norm, bad_guard, finite, hidden_count,
                pass ? "PASS" : "FAIL");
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
      check_e(D), check_gamma(D), check_r(guarded.size());
  CHECK(cudaMemcpy(check_a.data(), a.p, activation_count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_w.data(), w.p, weight.size() * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_e.data(), emb.p, D * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_gamma.data(), gamma.p, D * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_r.data(), cand_r.p, guarded.size() * sizeof(half), cudaMemcpyDeviceToHost));
  if (std::memcmp(check_a.data(), activation.data(), activation_count * sizeof(half)) ||
      std::memcmp(check_w.data(), weight.data(), weight.size() * sizeof(half)) ||
      std::memcmp(check_e.data(), embedding.data(), D * sizeof(half)) ||
      std::memcmp(check_gamma.data(), norm.data(), D * sizeof(half)) ||
      (!alias && std::memcmp(check_r.data(), input_guarded.data(),
                             input_guarded.size() * sizeof(half)))) {
    std::fprintf(stderr, "FAIL modified immutable input\n"); return 2;
  }

  if (benchmark) {
    if (alias) return 2;
    auto benchmark_control = [&]() -> cudaError_t {
#if T4CHAIN_TEST_DOWN_NEXT_NORM_K16
      return t4chain::launch_down_residual_next_norm_sm75(
          a.p, w.p, r.p, ref_hidden.p, emb.p, gamma.p, ref_norm.p,
          rows, gate, stream);
#else
      return reference();
#endif
    };
    cudaGraph_t graph[2] = {}; cudaGraphExec_t exec[2] = {};
    cudaEvent_t start, stop; CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      CHECK(variant ? candidate() : benchmark_control());
      CHECK(cudaStreamEndCapture(stream, &graph[variant]));
      size_t nodes = 0; CHECK(cudaGraphGetNodes(graph[variant], nullptr, &nodes));
      const size_t expected_nodes =
          T4CHAIN_TEST_DOWN_NEXT_NORM_K16 ? 1 : (variant ? 1 : 2);
      if (nodes != expected_nodes) {
        std::fprintf(stderr, "FAIL benchmark graph nodes variant=%d got=%zu\n",
                     variant, nodes);
        return 2;
      }
      CHECK(cudaGraphInstantiate(&exec[variant], graph[variant], nullptr, nullptr, 0));
    }
    for (int warm = 0; warm < 5; ++warm)
      for (int variant = 0; variant < 2; ++variant)
        CHECK(cudaGraphLaunch(exec[variant], stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int sample = 0; sample < 8; ++sample) for (int order = 0; order < 2; ++order) {
      const int variant = (sample + order) % 2;
      if (sample == 7) {
        CHECK(cudaMemsetAsync(variant ? hidden : ref_hidden.p, 0xff,
                              hidden_count * sizeof(half), stream));
        CHECK(cudaMemsetAsync(variant ? cand_norm.p + Guard : ref_norm.p, 0xff,
                              hidden_count * sizeof(half), stream));
      }
      CHECK(cudaEventRecord(start, stream));
      for (int repeat = 0; repeat < 10; ++repeat)
        CHECK(cudaGraphLaunch(exec[variant], stream));
      CHECK(cudaEventRecord(stop, stream)); CHECK(cudaEventSynchronize(stop));
      float elapsed = 0; CHECK(cudaEventElapsedTime(&elapsed, start, stop));
      const double ms = elapsed / 10.0;
      const double flops = 2.0 * rows * D * F;
      if (!(ms > 0) || !std::isfinite(ms)) return 2;
      std::printf("{\"stage\":\"%s\",\"variant\":\"%s\","
                  "\"rows\":%d,\"sample\":%d,\"order\":%d,\"repeats\":10,"
                  "\"ms\":%.9f,\"gemm_flops\":%.0f,\"gemm_work_tflops\":%.9f}\n",
                  kStageName,
                  variant ? kStageName : (T4CHAIN_TEST_DOWN_NEXT_NORM_K16
                                               ? "down_next_norm_control"
                                               : "output_norm_control"), rows,
                  sample, order, ms, flops, flops / (ms * 1e9));
      if (sample == 7) {
        if (variant) {
          if (!validate("final_timed")) return 2;
        } else {
          std::vector<half> h(hidden_count), n(hidden_count);
          CHECK(cudaMemcpy(h.data(), ref_hidden.p, hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
          CHECK(cudaMemcpy(n.data(), ref_norm.p, hidden_count * sizeof(half), cudaMemcpyDeviceToHost));
          if (std::memcmp(h.data(), expected_hidden.data(), hidden_count * sizeof(half)) ||
              std::memcmp(n.data(), expected_norm.data(), hidden_count * sizeof(half))) {
            std::fprintf(stderr, "FAIL reference final timed output\n"); return 2;
          }
          std::printf("%s control_final_timed rows=%d PASS\n",
                      kStageName, rows);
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
      if (int status = check_case(batch * 57, .3f, false, stream, true)) return status;
  } else {
    const std::vector<int> rows = quick ? std::vector<int>{1, 129, 1767} :
        std::vector<int>{1, 17, 57, 127, 128, 129, 456, 1767};
    for (int row : rows) for (float gate : {0.f, .3f, 1.1f, -.75f})
      for (bool alias : {false, true})
        if (int status = check_case(row, gate, alias, stream)) return status;
    Buffer dummy; CHECK(dummy.allocate(128));
    auto invalid_launch = T4CHAIN_TEST_DOWN_NEXT_NORM_K16
        ? &t4chain::launch_down_residual_next_norm_k16_sm75
        : &t4chain::launch_down_residual_next_norm_sm75;
    if (invalid_launch(
            nullptr, dummy.p, dummy.p, dummy.p + 16, dummy.p + 32,
            dummy.p + 48, dummy.p + 64, 1, .3f, stream) != cudaErrorInvalidValue ||
        invalid_launch(
            dummy.p, dummy.p, dummy.p, dummy.p + 16, dummy.p + 32,
            dummy.p + 48, dummy.p + 64, 0, .3f, stream) != cudaErrorInvalidValue ||
        invalid_launch(
            dummy.p + 1, dummy.p, dummy.p, dummy.p + 16, dummy.p + 32,
            dummy.p + 48, dummy.p + 64, 1, .3f, stream) != cudaErrorInvalidValue ||
        invalid_launch(
            dummy.p, dummy.p, dummy.p, dummy.p + 16, dummy.p + 32,
            dummy.p + 48, dummy.p + 16, 1, .3f, stream) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "FAIL invalid contract\n"); return 2;
    }
  }
  CHECK(cudaStreamDestroy(stream));
  std::printf("%s all_cases=PASS\n", kStageName); return 0;
}
