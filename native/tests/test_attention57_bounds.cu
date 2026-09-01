#include "t4chain_attention57_sm75.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Run under compute-sanitizer memcheck: exact-sized QKV makes a padded global
// Q load at rows 57..63 fail instead of borrowing another parent's allocation.
// The independent scalar oracle also catches wrong tail/head/parent indexing,
// noncausal attention, missing outputs, and NaN propagation on valid rows.
#define CUDA_REQUIRE(call) do { \
  const cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    std::fprintf(stderr, "%s at line %d: %s\n", #call, __LINE__, cudaGetErrorString(error)); \
    return false; \
  } \
} while (0)

template <int Width>
bool check_exact_57_rows(int parents) {
  constexpr int Tokens = 57, HeadDim = 32, QkvWidth = Width + 64;
  const size_t qkv_count = size_t(parents) * Tokens * QkvWidth;
  const size_t output_count = size_t(parents) * Tokens * Width;
  std::vector<half> input(qkv_count), output(output_count);
  for (size_t i = 0; i < qkv_count; ++i) {
    // Deterministic bounded nonzero input; values differ across parents and
    // heads. Quantize once so the CPU oracle consumes the exact GPU input.
    const int centered = int((i * 37 + i / 11 + 17) % 199) - 99;
    input[i] = __float2half_rn(float(centered) / 128.f);
  }
  half* device_input = nullptr;
  half* device_output = nullptr;
  CUDA_REQUIRE(cudaMalloc(&device_input, qkv_count * sizeof(half)));
  CUDA_REQUIRE(cudaMalloc(&device_output, output_count * sizeof(half)));
  CUDA_REQUIRE(cudaMemcpy(device_input, input.data(), qkv_count * sizeof(half),
                          cudaMemcpyHostToDevice));
  CUDA_REQUIRE(cudaMemset(device_output, 0xff, output_count * sizeof(half)));
  t4chain::e2e57::causal_gqa57_two_groups<Width><<<parents, 256>>>(
      device_input, device_output, parents);
  CUDA_REQUIRE(cudaGetLastError());
  CUDA_REQUIRE(cudaDeviceSynchronize());
  CUDA_REQUIRE(cudaMemcpy(output.data(), device_output,
                          output_count * sizeof(half), cudaMemcpyDeviceToHost));
  CUDA_REQUIRE(cudaFree(device_input));
  CUDA_REQUIRE(cudaFree(device_output));

  double maximum_error = 0.0, error_sum = 0.0;
  size_t bad_values = 0;
  for (int parent = 0; parent < parents; ++parent) {
    const half* source = input.data() + size_t(parent) * Tokens * QkvWidth;
    for (int query = 0; query < Tokens; ++query) {
      for (int head = 0; head < Width / HeadDim; ++head) {
        double probabilities[Tokens], maximum_score = -1e300;
        for (int key = 0; key <= query; ++key) {
          double score = 0.0;
          for (int dim = 0; dim < HeadDim; ++dim) {
            const float q = __half2float(source[query * QkvWidth + head * HeadDim + dim]);
            const float k = __half2float(source[key * QkvWidth + Width + dim]);
            score += double(q) * k;
          }
          probabilities[key] = score / std::sqrt(double(HeadDim));
          maximum_score = std::max(maximum_score, probabilities[key]);
        }
        double denominator = 0.0;
        for (int key = 0; key <= query; ++key) {
          probabilities[key] = std::exp(probabilities[key] - maximum_score);
          denominator += probabilities[key];
        }
        for (int dim = 0; dim < HeadDim; ++dim) {
          double expected = 0.0;
          for (int key = 0; key <= query; ++key)
            expected += probabilities[key] / denominator *
                        __half2float(source[key * QkvWidth + Width + HeadDim + dim]);
          const size_t index = (size_t(parent) * Tokens + query) * Width + head * HeadDim + dim;
          const double actual = __half2float(output[index]);
          const double error = std::abs(actual - expected);
          maximum_error = std::max(maximum_error, error);
          error_sum += error;
          // The runtime uses FP16 WMMA accumulation and FP16 probabilities;
          // allow rounding error, but not missing or corrupt tail/head rows.
          if (!std::isfinite(actual) || error > 0.003) ++bad_values;
        }
      }
    }
  }
  std::printf("attention57_exact_bounds width=%d parents=%d max_abs=%.9f mean_abs=%.9f bad_values=%zu\n",
              Width, parents, maximum_error, error_sum / output_count, bad_values);
  return bad_values == 0;
}

int main() {
  cudaDeviceProp device{};
  const cudaError_t error = cudaGetDeviceProperties(&device, 0);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "device query: %s\n", cudaGetErrorString(error));
    return 2;
  }
  std::printf("GPU=%s sm=%d%d\n", device.name, device.major, device.minor);
  if (!check_exact_57_rows<256>(1) || !check_exact_57_rows<256>(2) ||
      !check_exact_57_rows<384>(1) || !check_exact_57_rows<384>(2)) return 1;
  std::puts("PASS: exact 57-token allocations and CPU causal GQA parity");
  return 0;
}
