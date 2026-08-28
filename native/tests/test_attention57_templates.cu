#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "t4chain_attention57_sm75.cuh"

int main() {
  half *qkv256 = nullptr, *out256 = nullptr, *qkv384 = nullptr, *out384 = nullptr;
  cudaMalloc(&qkv256, 57ull * (256 + 64) * sizeof(half));
  cudaMalloc(&out256, 57ull * 256 * sizeof(half));
  cudaMalloc(&qkv384, 57ull * (384 + 64) * sizeof(half));
  cudaMalloc(&out384, 57ull * 384 * sizeof(half));
  cudaMemset(qkv256, 0, 57ull * (256 + 64) * sizeof(half));
  cudaMemset(qkv384, 0, 57ull * (384 + 64) * sizeof(half));
  t4chain::e2e57::causal_gqa57_two_groups<256><<<1, 256>>>(qkv256, out256, 1);
  t4chain::e2e57::causal_gqa57_two_groups<384><<<1, 256>>>(qkv384, out384, 1);
  const cudaError_t error = cudaDeviceSynchronize();
  cudaFree(qkv256); cudaFree(out256); cudaFree(qkv384); cudaFree(out384);
  return error == cudaSuccess ? 0 : 1;
}
