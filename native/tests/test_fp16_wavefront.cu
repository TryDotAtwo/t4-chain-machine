#include "t4chain_cuda.h"

#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t error = (call); if (error != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); return 1; \
} } while (0)

int main() {
  constexpr int parents = 16, rows = parents * 4, width = 64, ffn = 96, calls = 4;
  std::vector<half> hidden(rows * width), gate(ffn * width), up(ffn * width),
      down(width * ffn), output(rows * width);
  for (int i = 0; i < rows * width; ++i) hidden[i] = __float2half((i % 17 - 8) * 0.002f);
  for (int i = 0; i < ffn * width; ++i) {
    gate[i] = __float2half((i % 13 - 6) * 0.001f);
    up[i] = __float2half((i % 11 - 5) * 0.001f);
  }
  for (int i = 0; i < width * ffn; ++i) down[i] = __float2half((i % 7 - 3) * 0.001f);

  std::vector<float> reference(rows * width);
  for (int i = 0; i < rows * width; ++i) reference[i] = __half2float(hidden[i]);
  for (int call = 0; call < calls; ++call) {
    std::vector<float> intermediate(rows * ffn);
    for (int row = 0; row < rows; ++row) for (int out = 0; out < ffn; ++out) {
      float g = 0.0f, u = 0.0f;
      for (int in = 0; in < width; ++in) {
        g += reference[row * width + in] * __half2float(gate[out * width + in]);
        u += reference[row * width + in] * __half2float(up[out * width + in]);
      }
      intermediate[row * ffn + out] = g / (1.0f + std::exp(-g)) * u;
    }
    std::vector<float> next(reference);
    for (int row = 0; row < rows; ++row) for (int out = 0; out < width; ++out)
      for (int in = 0; in < ffn; ++in)
        next[row * width + out] += intermediate[row * ffn + in] * __half2float(down[out * ffn + in]);
    reference.swap(next);
  }

  half *d_hidden = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr, *d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hidden, hidden.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_gate, gate.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_up, up.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_down, down.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_output, output.size() * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_up, up.data(), up.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_down, down.data(), down.size() * sizeof(half), cudaMemcpyHostToDevice));
  t4chain::Fp16WavefrontArgs args{d_hidden, d_gate, d_up, d_down, d_output, parents, 40, calls};
  CUDA_CHECK(t4chain::configure_fp16_wavefront());
  CUDA_CHECK(t4chain::launch_fp16_wavefront(args, nullptr));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost));
  for (int i = 0; i < rows * width; ++i) {
    if (std::fabs(reference[i] - __half2float(output[i])) > 0.003f) {
      std::fprintf(stderr, "wavefront mismatch at %d expected=%f got=%f\n", i, reference[i], __half2float(output[i]));
      return 2;
    }
  }
  constexpr int benchmark_parents = 4096;
  constexpr int benchmark_iterations = 100;
  half *d_benchmark_hidden = nullptr, *d_benchmark_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_benchmark_hidden, benchmark_parents * 4 * width * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_benchmark_output, benchmark_parents * 4 * width * sizeof(half)));
  CUDA_CHECK(cudaMemset(d_benchmark_hidden, 0, benchmark_parents * 4 * width * sizeof(half)));
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  for (int segment_calls : {4, 8, 16, 32}) {
    t4chain::Fp16WavefrontArgs benchmark_args{
        d_benchmark_hidden, d_gate, d_up, d_down, d_benchmark_output,
        benchmark_parents, 40, segment_calls};
    for (int warmup = 0; warmup < 10; ++warmup)
      CUDA_CHECK(t4chain::launch_fp16_wavefront(benchmark_args, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int iteration = 0; iteration < benchmark_iterations; ++iteration)
      CUDA_CHECK(t4chain::launch_fp16_wavefront(benchmark_args, nullptr));
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    constexpr double flops_per_parent_call = 4.0 * 3.0 * 2.0 * width * ffn;
    const double tflops = benchmark_parents * static_cast<double>(segment_calls) *
        flops_per_parent_call * benchmark_iterations / (elapsed_ms * 1.0e9);
    const double states_per_second = benchmark_parents * benchmark_iterations * 1000.0 / elapsed_ms;
    std::printf("wavefront calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tflops=%.3f\n",
                segment_calls, elapsed_ms, states_per_second, tflops);
  }
  CUDA_CHECK(cudaEventDestroy(stop)); CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaFree(d_benchmark_output)); CUDA_CHECK(cudaFree(d_benchmark_hidden));
  CUDA_CHECK(cudaFree(d_output)); CUDA_CHECK(cudaFree(d_down)); CUDA_CHECK(cudaFree(d_up));
  CUDA_CHECK(cudaFree(d_gate)); CUDA_CHECK(cudaFree(d_hidden));
  std::puts("fp16_wavefront_parity_ok consecutive_reuse_ok");
  return 0;
}
