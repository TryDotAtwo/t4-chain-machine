#include "t4chain_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t error = (call); if (error != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); return 1; \
} } while (0)

int main() {
  constexpr int parents = 17;
  constexpr int hidden_elements = parents * 4 * 64;
  std::vector<half> hidden(hidden_elements), q(64 * 64), k(32 * 64),
      v(32 * 64), o(64 * 64), output(hidden_elements);
  for (int i = 0; i < hidden_elements; ++i) hidden[i] = __float2half((i % 29 - 14) * 0.01f);
  for (int i = 0; i < 64 * 64; ++i) {
    q[i] = __float2half((i % 17 - 8) * 0.005f);
    o[i] = __float2half((i % 19 - 9) * 0.004f);
  }
  for (int i = 0; i < 32 * 64; ++i) {
    k[i] = __float2half((i % 13 - 6) * 0.006f);
    v[i] = __float2half((i % 11 - 5) * 0.007f);
  }
  half *d_hidden = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr,
       *d_o = nullptr, *d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hidden, hidden_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, k.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, v.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o, o.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_output, output.size() * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_hidden, hidden.data(), hidden_elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, k.data(), k.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, v.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_o, o.data(), o.size() * sizeof(half), cudaMemcpyHostToDevice));
  t4chain::GqaAttentionArgs args{d_hidden, d_q, d_k, d_v, d_o, d_output, parents, 40};
  CUDA_CHECK(t4chain::configure_gqa_attention());
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph;
  cudaGraphExec_t instance;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CUDA_CHECK(t4chain::launch_gqa_attention(args, stream));
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(instance, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost));

  for (int parent = 0; parent < parents; ++parent) {
    float q_ref[4][64] = {}, k_ref[4][32] = {}, v_ref[4][32] = {}, context[4][64] = {};
    for (int token = 0; token < 4; ++token) {
      for (int out = 0; out < 64; ++out)
        for (int in = 0; in < 64; ++in)
          q_ref[token][out] += __half2float(hidden[(parent * 4 + token) * 64 + in]) * __half2float(q[out * 64 + in]);
      for (int out = 0; out < 32; ++out)
        for (int in = 0; in < 64; ++in) {
          const float x = __half2float(hidden[(parent * 4 + token) * 64 + in]);
          k_ref[token][out] += x * __half2float(k[out * 64 + in]);
          v_ref[token][out] += x * __half2float(v[out * 64 + in]);
        }
    }
    for (int head = 0; head < 2; ++head) for (int query = 0; query < 4; ++query) {
      float logits[4], maximum = -1e30f;
      for (int key = 0; key <= query; ++key) {
        logits[key] = 0.0f;
        for (int dim = 0; dim < 32; ++dim) logits[key] += q_ref[query][head * 32 + dim] * k_ref[key][dim];
        logits[key] /= std::sqrt(32.0f);
        maximum = std::max(maximum, logits[key]);
      }
      float denominator = 0.0f;
      for (int key = 0; key <= query; ++key) denominator += std::exp(logits[key] - maximum);
      for (int dim = 0; dim < 32; ++dim)
        for (int key = 0; key <= query; ++key)
          context[query][head * 32 + dim] += std::exp(logits[key] - maximum) / denominator * v_ref[key][dim];
    }
    for (int token = 0; token < 4; ++token) for (int out = 0; out < 64; ++out) {
      float expected = 0.0f;
      for (int in = 0; in < 64; ++in) expected += context[token][in] * __half2float(o[out * 64 + in]);
      const float observed = __half2float(output[(parent * 4 + token) * 64 + out]);
      if (std::fabs(expected - observed) > 0.002f) {
        std::fprintf(stderr, "GQA mismatch parent=%d token=%d out=%d expected=%f got=%f\n", parent, token, out, expected, observed);
        return 2;
      }
    }
  }

  constexpr int benchmark_parents = 640;
  constexpr int benchmark_elements = benchmark_parents * 4 * 64;
  half *d_benchmark_hidden = nullptr, *d_benchmark_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_benchmark_hidden, benchmark_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_benchmark_output, benchmark_elements * sizeof(half)));
  CUDA_CHECK(cudaMemset(d_benchmark_hidden, 0, benchmark_elements * sizeof(half)));
  t4chain::GqaAttentionArgs benchmark_args{
      d_benchmark_hidden, d_q, d_k, d_v, d_o, d_benchmark_output,
      benchmark_parents, 40};
  for (int iteration = 0; iteration < 10; ++iteration)
    CUDA_CHECK(t4chain::launch_gqa_attention(benchmark_args, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  constexpr int benchmark_iterations = 200;
  CUDA_CHECK(cudaEventRecord(start, stream));
  for (int iteration = 0; iteration < benchmark_iterations; ++iteration)
    CUDA_CHECK(t4chain::launch_gqa_attention(benchmark_args, stream));
  CUDA_CHECK(cudaEventRecord(stop, stream));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  const double parents_per_second =
      static_cast<double>(benchmark_parents) * benchmark_iterations * 1000.0 /
      elapsed_ms;
  std::printf("gqa_wmma_saturated_parents_per_second=%.1f elapsed_ms=%.3f\n",
              parents_per_second, elapsed_ms);
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaFree(d_benchmark_output));
  CUDA_CHECK(cudaFree(d_benchmark_hidden));
  CUDA_CHECK(cudaGraphExecDestroy(instance));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_output)); CUDA_CHECK(cudaFree(d_o)); CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_hidden));
  std::puts("gqa_attention_parity_ok causal_ok graph_replay_ok");
  return 0;
}
