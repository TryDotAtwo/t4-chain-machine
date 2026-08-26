#include "t4chain_cuda.h"
#include "t4chain_persistent.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t error = (call); if (error != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); return 1; \
} } while (0)

int main() {
  using Layout = t4chain::Sm75PersistentLayout;
  static_assert(Layout::kParentsPerCta == 16);
  static_assert(Layout::kThreads == 512);
  static_assert(Layout::kStatePingPongBytes == 24576);
  static_assert(Layout::kStagedCellBytes == 34368);
  static_assert(Layout::kDynamicSharedBytes == 60992);
  static_assert(Layout::kDynamicSharedBytes <= 64 * 1024);
  static_assert(Layout::kRegistersPerThreadCeiling == 128);
  assert(t4chain::sm75_grid_blocks(40) == 40);
  assert(t4chain::parents_per_microtile(40) == 640);

  constexpr int parents = 17;
  constexpr int elements = parents * 4 * 64;
  std::vector<half> hidden(elements), candidate(elements), output(elements);
  std::vector<float> gates(parents);
  for (int parent = 0; parent < parents; ++parent) {
    gates[parent] = -1.0f + 0.1f * parent;
    for (int offset = 0; offset < 4 * 64; ++offset) {
      const int index = parent * 4 * 64 + offset;
      hidden[index] = __float2half(0.25f + 0.001f * offset);
      candidate[index] = __float2half(-0.1f + 0.002f * (offset % 64));
    }
  }
  half *d_hidden = nullptr, *d_candidate = nullptr, *d_output = nullptr;
  float* d_gates = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hidden, elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_candidate, elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_output, elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_gates, parents * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_hidden, hidden.data(), elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_candidate, candidate.data(), elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gates, gates.data(), parents * sizeof(float), cudaMemcpyHostToDevice));
  t4chain::RouteFinalizeArgs args{d_hidden, d_candidate, d_gates, d_output, parents, 40};
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(t4chain::configure_route_finalize());
  cudaGraph_t graph;
  cudaGraphExec_t instance;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CUDA_CHECK(t4chain::launch_route_finalize(args, stream));
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(instance, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(output.data(), d_output, elements * sizeof(half), cudaMemcpyDeviceToHost));
  for (int parent = 0; parent < parents; ++parent) {
    const float gate = 1.0f / (1.0f + std::exp(-gates[parent]));
    for (int reg = 0; reg < 4; ++reg) {
      float hidden_sq = 0.0f, mixed_sq = 0.0f;
      float mixed[64];
      for (int column = 0; column < 64; ++column) {
        const int index = (parent * 4 + reg) * 64 + column;
        const float h = __half2float(hidden[index]);
        const float c = __half2float(candidate[index]);
        mixed[column] = h + gate * (c - h);
        hidden_sq += h * h;
        mixed_sq += mixed[column] * mixed[column];
      }
      const float scale = std::sqrt(hidden_sq / 64.0f + 1e-6f) /
                          std::sqrt(mixed_sq / 64.0f + 1e-6f);
      for (int column = 0; column < 64; ++column) {
        const int index = (parent * 4 + reg) * 64 + column;
        if (std::fabs(__half2float(output[index]) - mixed[column] * scale) > 0.002f) {
          std::fprintf(stderr, "route finalize mismatch parent=%d reg=%d col=%d\n", parent, reg, column);
          return 2;
        }
      }
    }
  }
  CUDA_CHECK(cudaGraphExecDestroy(instance));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_gates));
  CUDA_CHECK(cudaFree(d_output));
  CUDA_CHECK(cudaFree(d_candidate));
  CUDA_CHECK(cudaFree(d_hidden));
  std::puts("persistent_route_finalize_parity_ok graph_replay_ok");
  return 0;
}
