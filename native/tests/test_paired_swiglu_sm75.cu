#include "t4chain_paired_swiglu_sm75.cuh"
#include "t4chain_cutlass_epilogues.h"
#include "cutlass/gemm/device/gemm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(call) do { const auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "FAIL %s: %s at line %d\n", #call, cudaGetErrorString(e), __LINE__); \
  return 1; } } while (0)

using E = cutlass::half_t;
using Linear = cutlass::epilogue::thread::LinearCombination<E, 8, E, E>;
using SwiGlu = t4chain::SwiGluCombination<E, 8, E, float>;
template <class Epilogue>
using Gemm = cutlass::gemm::device::Gemm<
    E, cutlass::layout::RowMajor, E, cutlass::layout::ColumnMajor,
    E, cutlass::layout::RowMajor, E, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75, cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 8>,
    Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;

struct Buffer {
  half* p = nullptr;
  ~Buffer() { if (p) cudaFree(p); }
  cudaError_t allocate(size_t count) { return cudaMalloc(&p, count * sizeof(half)); }
};

uint32_t random_bits(uint32_t& state) {
  state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state;
}

int check_case(int rows, float scale, cudaStream_t stream, bool benchmark = false) {
  constexpr int K = 256, F = 768;
  const int Guard = rows % 2 ? 68 : 64;  // Exercise both 8- and 16-byte output alignment.
  const size_t count = size_t(rows) * F;
  uint32_t seed = 1729 + rows;
  std::vector<half> a(size_t(rows) * K), w(size_t(2) * F * K), packed(w.size());
  for (auto& value : a)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 1024.f);
  for (auto& value : w)
    value = __float2half(float(int(random_bits(seed) % 2049) - 1024) * (scale / 1024.f));
  // Ordinary column-major weights: K contiguous elements per output column.
  for (int f = 0; f < F; ++f) for (int k = 0; k < K; ++k) {
    packed[(2 * f) * K + k] = w[f * K + k];
    packed[(2 * f + 1) * K + k] = w[(F + f) * K + k];
  }
  Buffer da, dw, dp, gate, reference, output;
  CHECK(da.allocate(a.size())); CHECK(dw.allocate(w.size())); CHECK(dp.allocate(w.size()));
  CHECK(gate.allocate(count)); CHECK(reference.allocate(count));
  CHECK(output.allocate(count + 2 * Guard));
  CHECK(cudaMemcpy(da.p, a.data(), a.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dp.p, packed.data(), packed.size() * sizeof(half), cudaMemcpyHostToDevice));
  const half sentinel = __float2half(-123.f);
  std::vector<half> guarded(count + 2 * Guard, sentinel), expected(count);
  CHECK(cudaMemcpy(output.p, guarded.data(), guarded.size() * sizeof(half), cudaMemcpyHostToDevice));

  Gemm<Linear> g;
  Gemm<SwiGlu> u;
  Gemm<Linear>::Arguments ga({rows, F, K}, {(E*)da.p, K}, {(E*)dw.p, K},
      {(E*)gate.p, F}, {(E*)gate.p, F}, Linear::Params(E(1), E(0)));
  Gemm<SwiGlu>::Arguments ua({rows, F, K}, {(E*)da.p, K}, {(E*)(dw.p + F * K), K},
      {(E*)gate.p, F}, {(E*)reference.p, F}, SwiGlu::Params{});
  if (g(ga, nullptr, stream) != cutlass::Status::kSuccess ||
      u(ua, nullptr, stream) != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "FAIL reference launch\n"); return 1;
  }
  CHECK(cudaStreamSynchronize(stream));
  CHECK(cudaMemcpy(expected.data(), reference.p, count * sizeof(half), cudaMemcpyDeviceToHost));

  for (int captured = 0; captured < 2; ++captured) {
    CHECK(cudaMemcpy(output.p, guarded.data(), guarded.size() * sizeof(half), cudaMemcpyHostToDevice));
    cudaGraph_t graph = nullptr; cudaGraphExec_t executable = nullptr;
    if (captured) CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK(t4chain::launch_paired_swiglu_sm75(da.p, dp.p, output.p + Guard, rows, K, F, stream));
    if (captured) {
      CHECK(cudaStreamEndCapture(stream, &graph));
      size_t nodes = 0; CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
      if (nodes != 1) { std::fprintf(stderr, "FAIL expected ONE kernel node, got %zu\n", nodes); return 2; }
      CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
      CHECK(cudaGraphLaunch(executable, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    std::vector<half> actual(guarded.size());
    CHECK(cudaMemcpy(actual.data(), output.p, actual.size() * sizeof(half), cudaMemcpyDeviceToHost));
    size_t mismatch = 0, guards = 0, finite = 0, nonzero = 0;
    float max_abs = 0.f;
    for (int i = 0; i < Guard; ++i) {
      guards += std::memcmp(&actual[i], &sentinel, sizeof(half)) != 0;
      guards += std::memcmp(&actual[Guard + count + i], &sentinel, sizeof(half)) != 0;
    }
    for (size_t i = 0; i < count; ++i) {
      const float v = __half2float(actual[Guard + i]);
      finite += std::isfinite(v); nonzero += v != 0.f;
      mismatch += std::memcmp(&actual[Guard + i], &expected[i], sizeof(half)) != 0;
      max_abs = std::fmax(max_abs, std::fabs(v - __half2float(expected[i])));
    }
    const bool passed = mismatch == 0 && guards == 0 && finite == count && nonzero > 0;
    std::printf("paired_swiglu rows=%d scale=%g captured=%d bit_mismatch=%zu guards=%zu "
                "finite=%zu count=%zu nonzero=%zu max_abs=%g %s\n",
                rows, scale, captured, mismatch, guards, finite, count, nonzero,
                max_abs, passed ? "PASS" : "FAIL");
    if (captured) { CHECK(cudaGraphExecDestroy(executable)); CHECK(cudaGraphDestroy(graph)); }
    if (!passed) return 2;
  }
  // The epilogue must not write into inputs or prepacked weights.
  std::vector<half> check_a(a.size()), check_w(packed.size());
  CHECK(cudaMemcpy(check_a.data(), da.p, a.size() * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_w.data(), dp.p, packed.size() * sizeof(half), cudaMemcpyDeviceToHost));
  if (std::memcmp(a.data(), check_a.data(), a.size() * sizeof(half)) ||
      std::memcmp(packed.data(), check_w.data(), packed.size() * sizeof(half))) {
    std::fprintf(stderr, "FAIL modified input/packed weight\n"); return 2;
  }
  if (benchmark) {
    cudaGraph_t graph[2]; cudaGraphExec_t executable[2];
    cudaEvent_t start, stop; CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      if (variant == 0) {
        if (g(ga, nullptr, stream) != cutlass::Status::kSuccess ||
            u(ua, nullptr, stream) != cutlass::Status::kSuccess) return 2;
      } else CHECK(t4chain::launch_paired_swiglu_sm75(
          da.p, dp.p, output.p + Guard, rows, K, F, stream));
      CHECK(cudaStreamEndCapture(stream, &graph[variant]));
      CHECK(cudaGraphInstantiate(&executable[variant], graph[variant], nullptr, nullptr, 0));
    }
    for (int warmup = 0; warmup < 5; ++warmup) for (int variant = 0; variant < 2; ++variant)
      CHECK(cudaGraphLaunch(executable[variant], stream));
    CHECK(cudaStreamSynchronize(stream));
    constexpr int Repeats = 10;
    for (int sample = 0; sample < 8; ++sample) for (int order = 0; order < 2; ++order) {
      const int variant = (sample + order) % 2;
      CHECK(cudaEventRecord(start, stream));
      for (int repeat = 0; repeat < Repeats; ++repeat) CHECK(cudaGraphLaunch(executable[variant], stream));
      CHECK(cudaEventRecord(stop, stream)); CHECK(cudaEventSynchronize(stop));
      float elapsed; CHECK(cudaEventElapsedTime(&elapsed, start, stop));
      const double ms = elapsed / Repeats;
      const double flops = double(rows) * 4 * K * F;
      if (!(ms > 0) || !std::isfinite(ms)) return 2;
      std::printf("{\"stage\":\"gateup\",\"variant\":\"%s\",\"rows\":%d,\"sample\":%d,"
                  "\"order\":%d,\"repeats\":%d,\"ms\":%.9f,\"useful_flops\":%.0f,"
                  "\"useful_tflops\":%.9f,\"packing_in_timed_region\":false}\n",
                  variant ? "packed_gateup" : "half2_control", rows, sample, order,
                  Repeats, ms, flops, flops / (ms * 1e9));
    }
    // Correctness after timing, not only before the graph was captured.
    std::vector<half> last(guarded.size()), last_reference(count);
    CHECK(cudaMemcpy(last.data(), output.p, last.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(last_reference.data(), reference.p, count * sizeof(half), cudaMemcpyDeviceToHost));
    bool final_pass = std::memcmp(last.data() + Guard, expected.data(), count * sizeof(half)) == 0 &&
        std::memcmp(last_reference.data(), expected.data(), count * sizeof(half)) == 0;
    for (int i = 0; i < Guard; ++i)
      final_pass = final_pass && std::memcmp(&last[i], &sentinel, sizeof(half)) == 0 &&
          std::memcmp(&last[Guard + count + i], &sentinel, sizeof(half)) == 0;
    for (int variant = 0; variant < 2; ++variant) {
      CHECK(cudaGraphExecDestroy(executable[variant])); CHECK(cudaGraphDestroy(graph[variant]));
    }
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    std::printf("paired_swiglu_benchmark rows=%d final=%s\n", rows, final_pass ? "PASS" : "FAIL");
    if (!final_pass) return 2;
  }
  return 0;
}

int main(int argc, char** argv) {
  const bool quick = argc == 2 && std::strcmp(argv[1], "--quick") == 0;
  const bool benchmark = argc == 2 && std::strcmp(argv[1], "--benchmark") == 0;
  if (argc > 1 && !quick && !benchmark) return 2;
  cudaStream_t stream; CHECK(cudaStreamCreate(&stream));
  if (benchmark) {
    for (int parents : {64, 256, 4096})
      if (const int status = check_case(parents * 57, 0.025f, stream, true)) return status;
    CHECK(cudaStreamDestroy(stream)); return 0;
  }
  const std::vector<int> rows = quick ? std::vector<int>{1, 129, 1767} :
      std::vector<int>{1, 2, 7, 17, 57, 64, 127, 128, 129, 456, 1767, 3648};
  for (int row : rows) for (float scale : {0.025f, 0.25f}) {
    if (const int status = check_case(row, scale, stream)) return status;
  }
  // Invalid layouts/shapes fail explicitly, without touching pointers or falling back.
  Buffer dummy; CHECK(dummy.allocate(16));
  if (t4chain::launch_paired_swiglu_sm75(nullptr, dummy.p, dummy.p, 1, 256, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, nullptr, dummy.p, 1, 256, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, dummy.p, nullptr, 1, 256, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, dummy.p, dummy.p, 0, 256, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, dummy.p, dummy.p, 1, 128, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, dummy.p, dummy.p, 1, 256, 764, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, dummy.p + 1, dummy.p, 1, 256, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p, dummy.p, dummy.p + 1, 1, 256, 768, stream) != cudaErrorInvalidValue ||
      t4chain::launch_paired_swiglu_sm75(dummy.p + 1, dummy.p, dummy.p, 1, 256, 768, stream) != cudaErrorInvalidValue) {
    std::fprintf(stderr, "FAIL invalid contract accepted\n"); return 2;
  }
  CHECK(cudaStreamDestroy(stream));
  std::printf("paired_swiglu all_cases=PASS\n");
  return 0;
}
