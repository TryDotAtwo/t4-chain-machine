#include <cmath>
#include <cstdio>

#include "t4chain_cutlass_epilogues.h"

int main() {
  using Op = t4chain::SwiGluCombination<cutlass::half_t, 8, cutlass::half_t, float>;
  Op op(typename Op::Params{});
  typename Op::FragmentAccumulator up;
  typename Op::FragmentSource gate;
  float expected[8] = {-0.23840584f, -0.13447071f, 0.f, 0.46684450f,
                       1.46211716f, -0.44039854f, 3.92936587f, -0.13681987f};
  float gate_values[8] = {-2.f, -1.f, 0.f, 0.5f, 1.f, 2.f, 3.f, -0.25f};
  float up_values[8] = {1.f, 0.5f, -2.f, 1.5f, 2.f, -0.25f, 1.375f, 1.25f};
  for (int i = 0; i < 8; ++i) {
    gate[i] = cutlass::half_t(gate_values[i]);
    up[i] = cutlass::half_t(up_values[i]);
  }
  auto output = op(up, gate);
  float max_error = 0.f;
  for (int i = 0; i < 8; ++i)
    max_error = std::fmax(max_error, std::fabs(float(output[i]) - expected[i]));
  std::printf("cutlass_swiglu_epilogue max_abs_error=%.8f\n", max_error);
  return max_error <= 0.002f ? 0 : 1;
}
