#include "t4chain_output_residual_norm_sm75.cuh"
#include "t4chain_e2e57_kernels.cuh"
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

int check_case(int rows, float gate, bool alias, bool fixture,
               cudaStream_t stream, bool benchmark = false) {
  constexpr int D = 256, Guard = 64;
  const size_t count = size_t(rows) * D;
  uint32_t seed = 1729 + rows;
  std::vector<half> context(count), weight(D * D), residual(count), norm(D);
  for (auto& v : context) v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 1024.f);
  for (auto& v : weight) v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 32768.f);
  for (auto& v : residual) v = __float2half(float(int(random_bits(seed) % 2049) - 1024) / 256.f);
  for (auto& v : norm) v = __float2half(float(random_bits(seed) % 1025) / 1024.f + 0.5f);
  if (fixture) {
    // Identity GEMM preserves update=half(.001). Residual stored as1, but
    // unrounded denominator yields half(.99951171875), not1.
    for (int n = 0; n < D; ++n) for (int k = 0; k < D; ++k)
      weight[n * D + k] = __float2half(n == k ? 1.f : 0.f);
    for (size_t i = 0; i < count; ++i) {
      const float sign = (i / D) % 2 ? -1.f : 1.f;
      context[i] = __float2half(sign * .001f);
      residual[i] = __float2half(sign);
    }
    for (auto& v : norm) v = __float2half(1.f);
  }
  Buffer a, w, r, gamma, update, ref_stored, ref_norm, cand_r, cand_stored, cand_norm;
  CHECK(a.allocate(count)); CHECK(w.allocate(weight.size())); CHECK(r.allocate(count));
  CHECK(gamma.allocate(D)); CHECK(update.allocate(count)); CHECK(ref_stored.allocate(count));
  CHECK(ref_norm.allocate(count)); CHECK(cand_r.allocate(count + 2 * Guard));
  CHECK(cand_stored.allocate(count + 2 * Guard)); CHECK(cand_norm.allocate(count + 2 * Guard));
  CHECK(cudaMemcpy(a.p, context.data(), count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(w.p, weight.data(), weight.size() * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(r.p, residual.data(), count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(gamma.p, norm.data(), D * sizeof(half), cudaMemcpyHostToDevice));
  const half sentinel = __float2half(-123.f);
  std::vector<half> guarded(count + 2 * Guard, sentinel), input_guarded(guarded);
  std::memcpy(input_guarded.data() + Guard, residual.data(), count * sizeof(half));
  Gemm gemm;
  Gemm::Arguments args({rows, D, D}, {(E*)a.p, D}, {(E*)w.p, D},
      {(E*)update.p, D}, {(E*)update.p, D}, Linear::Params(E(1), E(0)));
  auto reference = [&]() -> cudaError_t {
    if (gemm(args, nullptr, stream) != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
    t4chain::e2e57::residual_rmsnorm_half2<D><<<rows, D / 2, 0, stream>>>(
        r.p, update.p, gamma.p, ref_stored.p, ref_norm.p, gate, rows);
    return cudaGetLastError();
  };
  CHECK(reference()); CHECK(cudaStreamSynchronize(stream));
  std::vector<half> expected_stored(count), expected_norm(count);
  CHECK(cudaMemcpy(expected_stored.data(), ref_stored.p, count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(expected_norm.data(), ref_norm.p, count * sizeof(half), cudaMemcpyDeviceToHost));
  if (fixture) for (size_t i = 0; i < count; ++i) {
    const float sign = (i / D) % 2 ? -1.f : 1.f;
    if (__half2float(expected_stored[i]) != sign || __half2float(expected_norm[i]) != sign * .99951171875f) {
      std::fprintf(stderr, "FAIL rounding fixture oracle\n"); return 2;
    }
  }
  auto reset = [&]() -> cudaError_t {
    auto e = cudaMemcpyAsync(cand_r.p, input_guarded.data(), input_guarded.size() * sizeof(half), cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(cand_stored.p, guarded.data(), guarded.size() * sizeof(half), cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(cand_norm.p, guarded.data(), guarded.size() * sizeof(half), cudaMemcpyHostToDevice, stream);
  };
  half* stored = (alias ? cand_r.p : cand_stored.p) + Guard;
  auto candidate = [&]() { return t4chain::launch_output_residual_norm_sm75(
      a.p, w.p, cand_r.p + Guard, gamma.p, stored, cand_norm.p + Guard, rows, gate, stream); };
  auto validate = [&](const char* phase) {
    std::vector<half> s(guarded.size()), n(guarded.size());
    if (cudaMemcpy(s.data(), stored - Guard, s.size() * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(n.data(), cand_norm.p, n.size() * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    size_t bad_s = 0, bad_n = 0, bad_guard = 0, finite = 0;
    for (int i = 0; i < Guard; ++i) for (auto* data : {&s, &n}) {
      bad_guard += std::memcmp(&(*data)[i], &sentinel, sizeof(half)) != 0;
      bad_guard += std::memcmp(&(*data)[Guard + count + i], &sentinel, sizeof(half)) != 0;
    }
    for (size_t i = 0; i < count; ++i) {
      bad_s += std::memcmp(&s[Guard + i], &expected_stored[i], sizeof(half)) != 0;
      bad_n += std::memcmp(&n[Guard + i], &expected_norm[i], sizeof(half)) != 0;
      finite += std::isfinite(__half2float(s[Guard + i])) && std::isfinite(__half2float(n[Guard + i]));
    }
    const bool pass = bad_s == 0 && bad_n == 0 && bad_guard == 0 && finite == count;
    std::printf("output_norm rows=%d gate=%g alias=%d fixture=%d phase=%s stored_mismatch=%zu "
                "norm_mismatch=%zu guards=%zu finite=%zu count=%zu %s\n", rows, gate, alias, fixture,
                phase, bad_s, bad_n, bad_guard, finite, count, pass ? "PASS" : "FAIL");
    return pass;
  };
  for (int captured = 0; captured < 2; ++captured) {
    CHECK(reset()); CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph; cudaGraphExec_t exec;
    if (captured) CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK(candidate());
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
  std::vector<half> check_a(count), check_w(weight.size()), check_gamma(D), check_r(guarded.size());
  CHECK(cudaMemcpy(check_a.data(), a.p, count * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_w.data(), w.p, weight.size() * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_gamma.data(), gamma.p, D * sizeof(half), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(check_r.data(), cand_r.p, guarded.size() * sizeof(half), cudaMemcpyDeviceToHost));
  if (std::memcmp(check_a.data(), context.data(), count * sizeof(half)) ||
      std::memcmp(check_w.data(), weight.data(), weight.size() * sizeof(half)) ||
      std::memcmp(check_gamma.data(), norm.data(), D * sizeof(half)) ||
      (!alias && std::memcmp(check_r.data(), input_guarded.data(), guarded.size() * sizeof(half)))) {
    std::fprintf(stderr, "FAIL modified immutable input\n"); return 2;
  }
  if (benchmark) {
    if (alias) return 2;  // Replays must consume identical residuals.
    cudaGraph_t graph[2]; cudaGraphExec_t exec[2]; cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    for (int v = 0; v < 2; ++v) {
      CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      CHECK(v ? candidate() : reference());
      CHECK(cudaStreamEndCapture(stream, &graph[v]));
      CHECK(cudaGraphInstantiate(&exec[v], graph[v], nullptr, nullptr, 0));
    }
    for (int warm = 0; warm < 5; ++warm) for (int v = 0; v < 2; ++v) CHECK(cudaGraphLaunch(exec[v], stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int sample = 0; sample < 8; ++sample) for (int order = 0; order < 2; ++order) {
      const int v = (sample + order) % 2;
      if (sample == 7) {
        // Poison outside events; validate the final timed replay itself, not
        // a separate post-benchmark launch which could hide a skipped graph.
        CHECK(cudaMemsetAsync(v ? stored : ref_stored.p, 0xff, count * sizeof(half), stream));
        CHECK(cudaMemsetAsync(v ? cand_norm.p + Guard : ref_norm.p, 0xff, count * sizeof(half), stream));
      }
      CHECK(cudaEventRecord(start, stream));
      for (int repeat = 0; repeat < 10; ++repeat) CHECK(cudaGraphLaunch(exec[v], stream));
      CHECK(cudaEventRecord(stop, stream)); CHECK(cudaEventSynchronize(stop));
      float elapsed; CHECK(cudaEventElapsedTime(&elapsed, start, stop));
      const double ms = elapsed / 10, flops = 2.0 * rows * D * D;
      if (!(ms > 0) || !std::isfinite(ms)) return 2;
      std::printf("{\"stage\":\"output_norm\",\"variant\":\"%s\",\"rows\":%d,\"sample\":%d,"
                  "\"order\":%d,\"repeats\":10,\"ms\":%.9f,\"gemm_flops\":%.0f,\"gemm_work_tflops\":%.9f}\n",
                  v ? "output_norm" : "packed_control", rows, sample, order, ms, flops, flops / (ms * 1e9));
      if (sample == 7) {
        if (v) {
          if (!validate("final_timed")) return 2;
        } else {
          std::vector<half> s(count), n(count);
          CHECK(cudaMemcpy(s.data(), ref_stored.p, count * sizeof(half), cudaMemcpyDeviceToHost));
          CHECK(cudaMemcpy(n.data(), ref_norm.p, count * sizeof(half), cudaMemcpyDeviceToHost));
          if (std::memcmp(s.data(), expected_stored.data(), count * sizeof(half)) ||
              std::memcmp(n.data(), expected_norm.data(), count * sizeof(half))) {
            std::fprintf(stderr, "FAIL reference final timed output\n"); return 2;
          }
          std::printf("output_norm reference_final_timed rows=%d PASS\n", rows);
        }
      }
    }
    for (int v = 0; v < 2; ++v) { CHECK(cudaGraphExecDestroy(exec[v])); CHECK(cudaGraphDestroy(graph[v])); }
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
    for (int b : {64, 256, 4096}) if (int e = check_case(b * 57, .3f, false, false, stream, true)) return e;
  } else {
    const std::vector<int> rows = quick ? std::vector<int>{1, 129, 1767} :
        std::vector<int>{1, 17, 57, 127, 128, 129, 456, 1767};
    for (int row : rows) for (float gate : {0.f, .3f, 1.1f, -.75f}) for (bool alias : {false, true})
      if (int e = check_case(row, gate, alias, false, stream)) return e;
    for (bool alias : {false, true}) if (int e = check_case(57, .3f, alias, true, stream)) return e;
    Buffer dummy; CHECK(dummy.allocate(64));
    if (t4chain::launch_output_residual_norm_sm75(nullptr,dummy.p,dummy.p,dummy.p,dummy.p+16,dummy.p+32,1,.3f,stream) != cudaErrorInvalidValue ||
        t4chain::launch_output_residual_norm_sm75(dummy.p,dummy.p,dummy.p,dummy.p,dummy.p+16,dummy.p+32,0,.3f,stream) != cudaErrorInvalidValue ||
        t4chain::launch_output_residual_norm_sm75(dummy.p+1,dummy.p,dummy.p,dummy.p,dummy.p+16,dummy.p+32,1,.3f,stream) != cudaErrorInvalidValue ||
        t4chain::launch_output_residual_norm_sm75(dummy.p,dummy.p,dummy.p,dummy.p,dummy.p+16,dummy.p+16,1,.3f,stream) != cudaErrorInvalidValue) {
      std::fprintf(stderr, "FAIL invalid contract\n"); return 2;
    }
  }
  CHECK(cudaStreamDestroy(stream));
  std::printf("output_norm all_cases=PASS\n"); return 0;
}
