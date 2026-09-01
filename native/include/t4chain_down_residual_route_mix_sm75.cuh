#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/threadblock/epilogue.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/kernel/gemm.h"

namespace t4chain {
namespace down_residual_route_mix_sm75 {

using Element = cutlass::half_t;
using Linear = cutlass::epilogue::thread::LinearCombination<
    Element, 8, Element, Element>;
using Original = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor, Element,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Linear,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using OriginalKernel = Original::GemmKernel;
using OriginalEpilogue = OriginalKernel::Epilogue;
using Inner = OriginalEpilogue::OutputTileIterator;

// The stock LinearCombination first creates the exact half-rounded Down
// candidate. Route mixing consumes that rounded value, computes its reduction
// against the saved route origin, and writes only the final RMS-restored state.
// The otherwise dead candidate and first mixed value never cross global memory.
class OutputIterator {
 public:
  using Element = down_residual_route_mix_sm75::Element;
  using ThreadMap = Inner::ThreadMap;
  using Shape = Inner::Shape;
  using Layout = Inner::Layout;
  using TensorRef = Inner::TensorRef;
  using ConstTensorRef = Inner::ConstTensorRef;
  using TensorCoord = Inner::TensorCoord;
  using Index = Inner::Index;
  using LongIndex = Inner::LongIndex;
  using Fragment = Inner::Fragment;
  using AccessType = Inner::AccessType;
  using Mask = Inner::Mask;
  static int const kElementsPerAccess = Inner::kElementsPerAccess;
  static int const kThreads = Inner::kThreads;
  static int const kIterations = Inner::kIterations;
  static_assert(Fragment::kElements == 16 && kElementsPerAccess == 8 &&
                    ThreadMap::Iterations::kColumn == 2 &&
                    ThreadMap::Delta::kColumn == 128,
                "route reduction requires two eight-half accesses per row owner");

  struct Params : Inner::Params {
    Element const* origin = nullptr;
    float route_gate = 0.f;
    CUTLASS_HOST_DEVICE Params() {}
    CUTLASS_HOST_DEVICE explicit Params(Layout const& layout)
        : Inner::Params(layout) {}
    CUTLASS_HOST_DEVICE Params(Layout const& layout, Element const* origin_,
                               float route_gate_)
        : Inner::Params(layout), origin(origin_), route_gate(route_gate_) {}
  };

  CUTLASS_DEVICE OutputIterator(Params const& params, Element* pointer,
      TensorCoord extent, int thread, TensorCoord offset = TensorCoord(),
      int const* indices = nullptr)
      : tensor_(params, pointer, extent, thread, offset, indices),
        origin_(params, const_cast<Element*>(params.origin), extent, thread,
                offset, indices),
        route_gate_(params.route_gate) {}

  CUTLASS_DEVICE void load(Fragment& fragment) const { tensor_.load(fragment); }

  CUTLASS_DEVICE void store(Fragment const& down_result) const {
    Fragment origin;
    origin_.load(origin);
    Fragment mixed;
    float current_leaf[2][4];
    float reference_leaf[2][4];
    CUTLASS_PRAGMA_UNROLL
    for (int access = 0; access < 2; ++access) {
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < 4; ++pair) {
        const int i = 2 * pair;
        const float c0 = float(down_result[8 * access + i]);
        const float c1 = float(down_result[8 * access + i + 1]);
        const float r0 = float(origin[8 * access + i]);
        const float r1 = float(origin[8 * access + i + 1]);
        const float x0 = r0 + route_gate_ * (c0 - r0);
        const float x1 = r1 + route_gate_ * (c1 - r1);
        mixed[8 * access + i] = Element(x0);
        mixed[8 * access + i + 1] = Element(x1);
        current_leaf[access][pair] = x0 * x0 + x1 * x1;
        reference_leaf[access][pair] = r0 * r0 + r1 * r1;
      }
    }

    // Match route_mix_rescale_half2<256>: the epilogue thread map distributes
    // one row over sixteen threads, each owning eight half2 leaves. The width-8
    // and width-16 shuffles reproduce the original four-warp reduction tree.
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 4; delta; delta >>= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int access = 0; access < 2; ++access) {
        CUTLASS_PRAGMA_UNROLL
        for (int pair = 0; pair < 4; ++pair) {
          current_leaf[access][pair] += __shfl_down_sync(
              0xffffffffu, current_leaf[access][pair], delta, 8);
          reference_leaf[access][pair] += __shfl_down_sync(
              0xffffffffu, reference_leaf[access][pair], delta, 8);
        }
      }
    }
    const float current0 =
        (current_leaf[0][0] + current_leaf[0][2]) +
        (current_leaf[0][1] + current_leaf[0][3]);
    const float current1 =
        (current_leaf[1][0] + current_leaf[1][2]) +
        (current_leaf[1][1] + current_leaf[1][3]);
    const float reference0 =
        (reference_leaf[0][0] + reference_leaf[0][2]) +
        (reference_leaf[0][1] + reference_leaf[0][3]);
    const float reference1 =
        (reference_leaf[1][0] + reference_leaf[1][2]) +
        (reference_leaf[1][1] + reference_leaf[1][3]);
    float current_sum = current0 + current1;
    float reference_sum = reference0 + reference1;
    current_sum += __shfl_down_sync(0xffffffffu, current_sum, 8, 16);
    reference_sum += __shfl_down_sync(0xffffffffu, reference_sum, 8, 16);
    current_sum = __shfl_sync(0xffffffffu, current_sum, 0, 16);
    reference_sum = __shfl_sync(0xffffffffu, reference_sum, 0, 16);
    const float scale = sqrtf((reference_sum / 256.f + 1e-6f) /
                              (current_sum / 256.f + 1e-6f));

    Fragment output;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Fragment::kElements; ++i)
      output[i] = Element(float(mixed[i]) * scale);
    tensor_.store(output);
  }

  CUTLASS_DEVICE OutputIterator& operator++() {
    ++tensor_; ++origin_; return *this;
  }
  CUTLASS_DEVICE OutputIterator& operator+=(int count) {
    tensor_ += count; origin_ += count; return *this;
  }
  CUTLASS_DEVICE void clear_mask() {
    tensor_.clear_mask(); origin_.clear_mask();
  }

 private:
  Inner tensor_;
  Inner origin_;
  float route_gate_;
};

using Epilogue = cutlass::epilogue::threadblock::Epilogue<
    OriginalEpilogue::Shape, OriginalEpilogue::WarpMmaOperator,
    OriginalEpilogue::kPartitionsK, OutputIterator,
    OriginalEpilogue::AccumulatorFragmentIterator,
    OriginalEpilogue::WarpTileIterator, OriginalEpilogue::SharedLoadIterator,
    Linear, OriginalEpilogue::Padding,
    OriginalEpilogue::Base::kFragmentsPerIteration>;
using Kernel = cutlass::gemm::kernel::Gemm<
    OriginalKernel::Mma, Epilogue, OriginalKernel::ThreadblockSwizzle, false>;
static_assert(sizeof(Kernel::SharedStorage) <= 48 * 1024,
              "capture-safe launch requires no dynamic-shared opt-in");
static_assert(Kernel::Mma::WarpCount::kK == 1 && !Kernel::kSplitKSerial,
              "route mix requires complete K and complete width");

}  // namespace down_residual_route_mix_sm75

// Fixed core Down: [rows,768] x [768,256], its existing FP16 residual
// epilogue, then the route highway mix and RMS restoration. residual may
// exactly alias hidden. origin is immutable and must be distinct from every
// output. Partial overlaps are unsupported. No fallback or global temporary.
inline cudaError_t launch_down_residual_route_mix_sm75(
    const half* activation, const half* down_weight, const half* residual,
    const half* origin, half* hidden, int rows, float mlp_gate,
    float route_gate, cudaStream_t stream) {
  using namespace down_residual_route_mix_sm75;
  if (!activation || !down_weight || !residual || !origin || !hidden ||
      rows <= 0 || (reinterpret_cast<uintptr_t>(activation) & 15) ||
      (reinterpret_cast<uintptr_t>(down_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual) & 15) ||
      (reinterpret_cast<uintptr_t>(origin) & 15) ||
      (reinterpret_cast<uintptr_t>(hidden) & 15) ||
      activation == hidden || down_weight == hidden || origin == hidden ||
      activation == residual || activation == origin ||
      down_weight == residual || down_weight == origin || residual == origin)
    return cudaErrorInvalidValue;

  cutlass::gemm::GemmCoord problem(rows, 256, 768);
  Kernel::ThreadblockSwizzle swizzle;
  const auto tiled = swizzle.get_tiled_shape(problem, {128, 256, 32}, 1);
  Kernel::Params params(
      problem, tiled,
      {reinterpret_cast<Element*>(const_cast<half*>(activation)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(down_weight)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(residual)), 256},
      {reinterpret_cast<Element*>(hidden), 256},
      Linear::Params(Element(mlp_gate), Element(1)));
  const OutputIterator::Params output_params(
      cutlass::layout::RowMajor(256),
      reinterpret_cast<Element const*>(origin), route_gate);
  params.params_C = output_params;
  params.params_D = output_params;
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiled), Kernel::kThreadCount,
                            sizeof(Kernel::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}

}  // namespace t4chain
