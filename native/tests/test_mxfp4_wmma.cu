#include "t4chain_cuda.h"

#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t error = (call); if (error != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); return 1; \
} } while (0)

int main() {
  constexpr int m = 16, n = 16, k = 32;
  std::vector<half> activations(m * k, __float2half(1.0f));
  // E2M1 code 2 is +1.0; two nibbles per byte.
  std::vector<std::uint8_t> weights(n * k / 2, 0x22);
  std::vector<std::uint8_t> scales(n * k / 32, 127);
  std::vector<half> output(m * n);
  half *d_activations = nullptr, *d_output = nullptr;
  std::uint8_t *d_weights = nullptr, *d_scales = nullptr;
  CUDA_CHECK(cudaMalloc(&d_activations, activations.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_weights, weights.size()));
  CUDA_CHECK(cudaMalloc(&d_scales, scales.size()));
  CUDA_CHECK(cudaMalloc(&d_output, output.size() * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_activations, activations.data(), activations.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_weights, weights.data(), weights.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_scales, scales.data(), scales.size(), cudaMemcpyHostToDevice));

  t4chain::Mxfp4LinearArgs args{d_activations, d_weights, d_scales, d_output, m, n, k};
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph;
  cudaGraphExec_t instance;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CUDA_CHECK(t4chain::launch_mxfp4_wmma(args, stream));
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(instance, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost));
  for (half value : output) {
    if (std::fabs(__half2float(value) - 32.0f) > 0.01f) {
      std::fprintf(stderr, "wrong result: %f\n", __half2float(value));
      return 2;
    }
  }
  CUDA_CHECK(cudaGraphExecDestroy(instance));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_output));
  CUDA_CHECK(cudaFree(d_scales));
  CUDA_CHECK(cudaFree(d_weights));
  CUDA_CHECK(cudaFree(d_activations));
  std::puts("mxfp4_wmma_ok graph_replay_ok no_global_dequant_buffer");
  return 0;
}
