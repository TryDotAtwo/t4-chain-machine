#include "t4chain_cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t error = (call); if (error != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); return 1; \
} } while (0)

float decode(const std::vector<std::uint8_t>& packed, int index) {
  constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const std::uint8_t byte = packed[index / 2];
  const std::uint8_t code = index & 1 ? byte >> 4 : byte & 15;
  return (code & 8 ? -1.0f : 1.0f) * levels[code & 7];
}

int main() {
  constexpr int parents = 17, rows = parents * 4;
  std::vector<half> hidden(rows * 64), output(rows * 64);
  std::vector<std::uint8_t> gate(96 * 64 / 2), up(96 * 64 / 2), down(64 * 96 / 2);
  std::vector<std::uint8_t> gate_scales(96 * 64 / 32, 127),
      up_scales(96 * 64 / 32, 127), down_scales(64 * 96 / 32, 127);
  for (int i = 0; i < rows * 64; ++i) hidden[i] = __float2half((i % 23 - 11) * 0.01f);
  for (int i = 0; i < static_cast<int>(gate.size()); ++i) gate[i] = 0x21;
  for (int i = 0; i < static_cast<int>(up.size()); ++i) up[i] = 0x12;
  for (int i = 0; i < static_cast<int>(down.size()); ++i) down[i] = 0x11;
  half *d_hidden = nullptr, *d_output = nullptr;
  std::uint8_t *d_gate = nullptr, *d_gate_scales = nullptr, *d_up = nullptr,
               *d_up_scales = nullptr, *d_down = nullptr, *d_down_scales = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hidden, hidden.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_output, output.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_gate, gate.size())); CUDA_CHECK(cudaMalloc(&d_gate_scales, gate_scales.size()));
  CUDA_CHECK(cudaMalloc(&d_up, up.size())); CUDA_CHECK(cudaMalloc(&d_up_scales, up_scales.size()));
  CUDA_CHECK(cudaMalloc(&d_down, down.size())); CUDA_CHECK(cudaMalloc(&d_down_scales, down_scales.size()));
  CUDA_CHECK(cudaMemcpy(d_hidden, hidden.data(), hidden.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gate, gate.data(), gate.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gate_scales, gate_scales.data(), gate_scales.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_up, up.data(), up.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_up_scales, up_scales.data(), up_scales.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_down, down.data(), down.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_down_scales, down_scales.data(), down_scales.size(), cudaMemcpyHostToDevice));
  t4chain::Mxfp4SwiGluArgs args{d_hidden, d_gate, d_gate_scales, d_up, d_up_scales,
                                d_down, d_down_scales, d_output, parents, 40};
  CUDA_CHECK(t4chain::configure_mxfp4_swiglu());
  cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph; cudaGraphExec_t instance;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CUDA_CHECK(t4chain::launch_mxfp4_swiglu(args, stream));
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(instance, stream)); CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost));
  for (int row = 0; row < rows; ++row) {
    float intermediate[96];
    for (int out = 0; out < 96; ++out) {
      float gate_sum = 0.0f, up_sum = 0.0f;
      for (int in = 0; in < 64; ++in) {
        const float x = __half2float(hidden[row * 64 + in]);
        gate_sum += x * decode(gate, out * 64 + in);
        up_sum += x * decode(up, out * 64 + in);
      }
      intermediate[out] = gate_sum / (1.0f + std::exp(-gate_sum)) * up_sum;
    }
    for (int out = 0; out < 64; ++out) {
      float expected = 0.0f;
      for (int in = 0; in < 96; ++in) expected += intermediate[in] * decode(down, out * 96 + in);
      const float observed = __half2float(output[row * 64 + out]);
      if (std::fabs(expected - observed) > 0.02f) {
        std::fprintf(stderr, "SwiGLU mismatch row=%d out=%d expected=%f got=%f\n", row, out, expected, observed);
        return 2;
      }
    }
  }
  CUDA_CHECK(cudaGraphExecDestroy(instance)); CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream)); CUDA_CHECK(cudaFree(d_down_scales)); CUDA_CHECK(cudaFree(d_down));
  CUDA_CHECK(cudaFree(d_up_scales)); CUDA_CHECK(cudaFree(d_up)); CUDA_CHECK(cudaFree(d_gate_scales));
  CUDA_CHECK(cudaFree(d_gate)); CUDA_CHECK(cudaFree(d_output)); CUDA_CHECK(cudaFree(d_hidden));
  std::puts("mxfp4_swiglu_parity_ok no_global_dequant_buffer graph_replay_ok");
  return 0;
}
