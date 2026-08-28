#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"

namespace t4chain {
template <typename ElementOutput_, int Count, typename ElementAccumulator_, typename ElementCompute_>
class SwiGluCombination {
 public:
  using ElementOutput = ElementOutput_;
  using ElementSource = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;
  using ElementScalar = ElementCompute;
  using ElementC = ElementSource;
  using ElementD = ElementOutput;
  static int const kCount = Count;
  using FragmentOutput = cutlass::Array<ElementOutput, kCount>;
  using FragmentSource = cutlass::Array<ElementSource, kCount>;
  using FragmentAccumulator = cutlass::Array<ElementAccumulator, kCount>;
  using FragmentCompute = cutlass::Array<ElementCompute, kCount>;

  struct Params {};

  CUTLASS_HOST_DEVICE SwiGluCombination(Params const&, int = 0) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE FragmentOutput operator()(
      FragmentAccumulator const& up, FragmentSource const& gate) const {
    cutlass::NumericArrayConverter<ElementCompute, ElementAccumulator, kCount> up_converter;
    cutlass::NumericArrayConverter<ElementCompute, ElementSource, kCount> gate_converter;
    cutlass::NumericArrayConverter<ElementOutput, ElementCompute, kCount> output_converter;
    FragmentCompute converted_up = up_converter(up);
    FragmentCompute converted_gate = gate_converter(gate);
    FragmentCompute result;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      ElementCompute g = converted_gate[i];
      result[i] = (g / (ElementCompute(1) + expf(-g))) * converted_up[i];
    }
    return output_converter(result);
  }

  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& up) const {
    cutlass::NumericArrayConverter<ElementOutput, ElementAccumulator, kCount> output_converter;
    return output_converter(up);
  }
};

template<class Gemm>
cutlass::Status cutlass_down_residual(Gemm& op,int m,int n,int k,const half* activation,
                                      const half* weight,const half* residual,half* output,
                                      float residual_gate,cudaStream_t stream){
  using A=typename Gemm::ElementA;using B=typename Gemm::ElementB;using C=typename Gemm::ElementC;
  typename Gemm::Arguments args({m,n,k},{reinterpret_cast<A const*>(activation),k},
    {reinterpret_cast<B const*>(weight),k},{reinterpret_cast<C const*>(residual),n},
    {reinterpret_cast<C*>(output),n},typename Gemm::EpilogueOutputOp::Params(C(residual_gate),C(1)));
  auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess)return status;
  return op(args,nullptr,stream);
}
}
