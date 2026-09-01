#include "t4chain_e2e57_kernels.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(call) do { \
  const cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at line %d\n", cudaGetErrorString(error), __LINE__); \
    return 1; \
  } \
} while (0)

// Catches normalization of an unrounded numerator after the residual stream
// has already been stored as FP16. Uniform columns make both reduction trees
// identical, so scalar/half2 equality is exact rather than tolerance-based.
int main() {
  constexpr int Width = 256, Rows = 57, Count = Width * Rows;
  constexpr float Gate = 0.3f;
  std::vector<half> residual(Count), update(Count), weight(Width, __float2half(1.f));
  for (int row = 0; row < Rows; ++row) {
    const float sign = row % 2 ? -1.f : 1.f;
    for (int col = 0; col < Width; ++col) {
      residual[row * Width + col] = __float2half(sign);
      update[row * Width + col] = __float2half(sign * 0.001f);
    }
  }
  half *d_residual, *d_update, *d_weight, *d_scalar_stored, *d_scalar_norm;
  half *d_half2_update, *d_half2_stored, *d_half2_norm;
  CHECK(cudaMalloc(&d_residual, Count * sizeof(half)));
  CHECK(cudaMalloc(&d_update, Count * sizeof(half)));
  CHECK(cudaMalloc(&d_weight, Width * sizeof(half)));
  CHECK(cudaMalloc(&d_scalar_stored, Count * sizeof(half)));
  CHECK(cudaMalloc(&d_scalar_norm, Count * sizeof(half)));
  CHECK(cudaMalloc(&d_half2_update, Count * sizeof(half)));
  CHECK(cudaMalloc(&d_half2_stored, Count * sizeof(half)));
  CHECK(cudaMalloc(&d_half2_norm, Count * sizeof(half)));
  CHECK(cudaMemcpy(d_residual, residual.data(), Count * sizeof(half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_weight, weight.data(), Width * sizeof(half), cudaMemcpyHostToDevice));

  std::vector<half> scalar_stored(Count), scalar_norm(Count);
  std::vector<half> half2_stored(Count), half2_norm(Count);
  bool passed = true;
  for (int alias = 0; alias < 2; ++alias) {
    CHECK(cudaMemcpy(d_update, update.data(), Count * sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_half2_update, update.data(), Count * sizeof(half), cudaMemcpyHostToDevice));
    half* scalar_output = alias ? d_update : d_scalar_norm;
    half* half2_output = alias ? d_half2_update : d_half2_norm;
    t4chain::e2e57::residual_rmsnorm<Width><<<Rows, 256>>>(
        d_residual, d_update, d_weight, d_scalar_stored, scalar_output, Gate, Rows);
    CHECK(cudaGetLastError());
    t4chain::e2e57::residual_rmsnorm_half2<Width><<<Rows, Width / 2>>>(
        d_residual, d_half2_update, d_weight, d_half2_stored, half2_output, Gate, Rows);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(scalar_stored.data(), d_scalar_stored, Count * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(scalar_norm.data(), scalar_output, Count * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(half2_stored.data(), d_half2_stored, Count * sizeof(half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(half2_norm.data(), half2_output, Count * sizeof(half), cudaMemcpyDeviceToHost));
    int stored_mismatches = 0, norm_mismatches = 0, reference_mismatches = 0;
    float max_abs = 0.f;
    for (int at = 0; at < Count; ++at) {
      const float sign = (at / Width) % 2 ? -1.f : 1.f;
      const float ss = __half2float(scalar_stored[at]);
      const float sn = __half2float(scalar_norm[at]);
      const float hs = __half2float(half2_stored[at]);
      const float hn = __half2float(half2_norm[at]);
      // 1 + .3 * half(.001) rounds to half(1); the RMS denominator
      // retains the unrounded sum, yielding half(.99951171875).
      reference_mismatches += ss != sign || sn != sign * 0.99951171875f;
      stored_mismatches += !std::isfinite(hs) || ss != hs;
      norm_mismatches += !std::isfinite(hn) || sn != hn;
      max_abs = std::fmax(max_abs, std::fabs(sn - hn));
    }
    const bool case_passed = stored_mismatches == 0 && norm_mismatches == 0 && reference_mismatches == 0;
    passed = passed && case_passed;
    std::printf("half2_residual_norm alias_update_output=%d stored_mismatches=%d "
                "norm_mismatches=%d reference_mismatches=%d max_abs=%.10f "
                "scalar_first=%.10f half2_first=%.10f %s\n",
                alias, stored_mismatches, norm_mismatches, reference_mismatches,
                max_abs, __half2float(scalar_norm[0]), __half2float(half2_norm[0]),
                case_passed ? "PASS" : "FAIL");
  }
  CHECK(cudaFree(d_residual));
  CHECK(cudaFree(d_update));
  CHECK(cudaFree(d_weight));
  CHECK(cudaFree(d_scalar_stored));
  CHECK(cudaFree(d_scalar_norm));
  CHECK(cudaFree(d_half2_update));
  CHECK(cudaFree(d_half2_stored));
  CHECK(cudaFree(d_half2_norm));
  return passed ? 0 : 2;
}
