#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/threadblock/epilogue.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/kernel/gemm.h"

namespace t4chain {
namespace down_residual_route_mix_next_start_sm75 {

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
using OriginalK16 = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor, Element,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 256, 16>,
    cutlass::gemm::GemmShape<64, 64, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>, Linear,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using OriginalKernelK16 = OriginalK16::GemmKernel;
using OriginalEpilogueK16 = OriginalKernelK16::Epilogue;
using InnerK16 = OriginalEpilogueK16::OutputTileIterator;
static_assert(std::is_same<Inner, InnerK16>::value,
              "K16 must preserve the exact full-row epilogue thread map");

// Route i ends and route i+1 starts at the same state boundary. This epilogue
// keeps both transient FP16 states in registers: Down candidate -> highway
// mix/RMS restoration -> next route entry RMSNorm. Only the next route origin
// and its normalized starting state cross global memory.
class OutputIterator {
 public:
  using Element = down_residual_route_mix_next_start_sm75::Element;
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
                "two exact width-256 reductions require this thread map");

  struct Params : Inner::Params {
    Element const* current_origin = nullptr;
    Element* next_origin = nullptr;
    Element const* next_embedding = nullptr;
    Element const* next_norm = nullptr;
    float route_gate = 0.f;
    CUTLASS_HOST_DEVICE Params() {}
    CUTLASS_HOST_DEVICE explicit Params(Layout const& layout)
        : Inner::Params(layout) {}
    CUTLASS_HOST_DEVICE Params(Layout const& layout,
                               Element const* current_origin_,
                               Element* next_origin_,
                               Element const* next_embedding_,
                               Element const* next_norm_, float route_gate_)
        : Inner::Params(layout), current_origin(current_origin_),
          next_origin(next_origin_), next_embedding(next_embedding_),
          next_norm(next_norm_), route_gate(route_gate_) {}
  };

  CUTLASS_DEVICE OutputIterator(Params const& params, Element* pointer,
      TensorCoord extent, int thread, TensorCoord offset = TensorCoord(),
      int const* indices = nullptr)
      : tensor_(params, pointer, extent, thread, offset, indices),
        current_origin_(params,
                        const_cast<Element*>(params.current_origin), extent,
                        thread, offset, indices),
        next_origin_(params, params.next_origin, extent, thread, offset,
                     indices),
        next_embedding_(params.next_embedding), next_norm_(params.next_norm),
        route_gate_(params.route_gate),
        column_(ThreadMap::initial_offset(thread).column() + offset.column()) {}

  CUTLASS_DEVICE void load(Fragment& fragment) const { tensor_.load(fragment); }

  CUTLASS_DEVICE void store(Fragment const& down_result) const {
    Fragment origin;
    current_origin_.load(origin);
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
    const float restore_scale = sqrtf(
        (reference_sum / 256.f + 1e-6f) /
        (current_sum / 256.f + 1e-6f));

    Fragment restored;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Fragment::kElements; ++i)
      restored[i] = Element(float(mixed[i]) * restore_scale);
    next_origin_.store(restored);

    // Reproduce route_start_rmsnorm_half2<256>'s four-warp tree with the
    // epilogue's two-row-per-warp layout. Values are recomputed after the
    // reduction instead of retained as float registers.
    float start_leaf[2][4];
    CUTLASS_PRAGMA_UNROLL
    for (int access = 0; access < 2; ++access) {
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < 4; ++pair) {
        const int i = 2 * pair;
        const int col = column_ + access * 128 + i;
        const float x0 = float(restored[8 * access + i]) +
                         float(next_embedding_[col]);
        const float x1 = float(restored[8 * access + i + 1]) +
                         float(next_embedding_[col + 1]);
        start_leaf[access][pair] = x0 * x0 + x1 * x1;
      }
    }
    Fragment output;
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 4; delta; delta >>= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int access = 0; access < 2; ++access)
        CUTLASS_PRAGMA_UNROLL
        for (int pair = 0; pair < 4; ++pair)
          start_leaf[access][pair] += __shfl_down_sync(
              0xffffffffu, start_leaf[access][pair], delta, 8);
    }
    const float start0 = (start_leaf[0][0] + start_leaf[0][2]) +
                         (start_leaf[0][1] + start_leaf[0][3]);
    const float start1 = (start_leaf[1][0] + start_leaf[1][2]) +
                         (start_leaf[1][1] + start_leaf[1][3]);
    float start_sum = start0 + start1;
    start_sum += __shfl_down_sync(0xffffffffu, start_sum, 8, 16);
    start_sum = __shfl_sync(0xffffffffu, start_sum, 0, 16);
    const float start_scale = rsqrtf(start_sum / 256.f + 1e-5f);

    CUTLASS_PRAGMA_UNROLL
    for (int access = 0; access < 2; ++access) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) {
        const int col = column_ + access * 128 + i;
        const float value = float(restored[8 * access + i]) +
                            float(next_embedding_[col]);
        output[8 * access + i] =
            Element(value * start_scale * float(next_norm_[col]));
      }
    }
    tensor_.store(output);
  }

  CUTLASS_DEVICE OutputIterator& operator++() {
    ++tensor_; ++current_origin_; ++next_origin_; return *this;
  }
  CUTLASS_DEVICE OutputIterator& operator+=(int count) {
    tensor_ += count; current_origin_ += count; next_origin_ += count;
    return *this;
  }
  CUTLASS_DEVICE void clear_mask() {
    tensor_.clear_mask(); current_origin_.clear_mask(); next_origin_.clear_mask();
  }

 private:
  Inner tensor_;
  Inner current_origin_;
  Inner next_origin_;
  Element const* next_embedding_;
  Element const* next_norm_;
  float route_gate_;
  int column_;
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
using EpilogueK16 = cutlass::epilogue::threadblock::Epilogue<
    OriginalEpilogueK16::Shape, OriginalEpilogueK16::WarpMmaOperator,
    OriginalEpilogueK16::kPartitionsK, OutputIterator,
    OriginalEpilogueK16::AccumulatorFragmentIterator,
    OriginalEpilogueK16::WarpTileIterator,
    OriginalEpilogueK16::SharedLoadIterator, Linear,
    OriginalEpilogueK16::Padding,
    OriginalEpilogueK16::Base::kFragmentsPerIteration>;
using KernelK16 = cutlass::gemm::kernel::Gemm<
    OriginalKernelK16::Mma, EpilogueK16,
    OriginalKernelK16::ThreadblockSwizzle, false>;
static_assert(sizeof(Kernel::SharedStorage) <= 48 * 1024,
              "capture-safe launch requires no dynamic-shared opt-in");
static_assert(sizeof(KernelK16::SharedStorage) <= 48 * 1024,
              "K16 capture-safe launch requires no dynamic-shared opt-in");
static_assert(sizeof(KernelK16::SharedStorage) <= 32 * 1024,
              "K16 must permit two resident CTAs by shared-memory capacity");
static_assert(Kernel::Mma::WarpCount::kK == 1 && !Kernel::kSplitKSerial,
              "two row reductions require complete K and complete width");
static_assert(KernelK16::Mma::WarpCount::kK == 1 &&
                  !KernelK16::kSplitKSerial,
              "K16 row reductions require complete K and complete width");

__global__ __launch_bounds__(KernelK16::kThreadCount, 2)
void kernel_k16_two_cta(KernelK16::Params params) {
  extern __shared__ int shared_storage_base[];
  auto* shared_storage = reinterpret_cast<KernelK16::SharedStorage*>(
      shared_storage_base);
  KernelK16 op;
  op(params, *shared_storage);
}

}  // namespace down_residual_route_mix_next_start_sm75

inline cudaError_t launch_down_residual_route_mix_next_start_sm75(
    const half* activation, const half* down_weight, const half* residual,
    const half* current_origin, const half* next_embedding,
    const half* next_norm, half* hidden, half* next_origin, int rows,
    float mlp_gate, float route_gate, cudaStream_t stream) {
  using namespace down_residual_route_mix_next_start_sm75;
  if (!activation || !down_weight || !residual || !current_origin ||
      !next_embedding || !next_norm || !hidden || !next_origin || rows <= 0 ||
      (reinterpret_cast<uintptr_t>(activation) & 15) ||
      (reinterpret_cast<uintptr_t>(down_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual) & 15) ||
      (reinterpret_cast<uintptr_t>(current_origin) & 15) ||
      (reinterpret_cast<uintptr_t>(next_embedding) & 15) ||
      (reinterpret_cast<uintptr_t>(next_norm) & 15) ||
      (reinterpret_cast<uintptr_t>(hidden) & 15) ||
      (reinterpret_cast<uintptr_t>(next_origin) & 15) ||
      activation == hidden || down_weight == hidden ||
      current_origin == hidden || next_origin == hidden ||
      activation == current_origin || activation == next_origin ||
      down_weight == current_origin || down_weight == next_origin ||
      residual == current_origin || residual == next_origin)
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
      reinterpret_cast<Element const*>(current_origin),
      reinterpret_cast<Element*>(next_origin),
      reinterpret_cast<Element const*>(next_embedding),
      reinterpret_cast<Element const*>(next_norm), route_gate);
  params.params_C = output_params;
  params.params_D = output_params;
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiled), Kernel::kThreadCount,
                            sizeof(Kernel::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}

// Same byte-exact full-row epilogue with K=16 staging. On SM75 the smaller
// mainloop working set is intended to cross the two-CTA register/shared-memory
// residency threshold; it remains an explicit experiment until T4 timing.
inline cudaError_t launch_down_residual_route_mix_next_start_k16_sm75(
    const half* activation, const half* down_weight, const half* residual,
    const half* current_origin, const half* next_embedding,
    const half* next_norm, half* hidden, half* next_origin, int rows,
    float mlp_gate, float route_gate, cudaStream_t stream) {
  using namespace down_residual_route_mix_next_start_sm75;
  if (!activation || !down_weight || !residual || !current_origin ||
      !next_embedding || !next_norm || !hidden || !next_origin || rows <= 0 ||
      (reinterpret_cast<uintptr_t>(activation) & 15) ||
      (reinterpret_cast<uintptr_t>(down_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual) & 15) ||
      (reinterpret_cast<uintptr_t>(current_origin) & 15) ||
      (reinterpret_cast<uintptr_t>(next_embedding) & 15) ||
      (reinterpret_cast<uintptr_t>(next_norm) & 15) ||
      (reinterpret_cast<uintptr_t>(hidden) & 15) ||
      (reinterpret_cast<uintptr_t>(next_origin) & 15) ||
      activation == hidden || down_weight == hidden ||
      current_origin == hidden || next_origin == hidden ||
      activation == current_origin || activation == next_origin ||
      down_weight == current_origin || down_weight == next_origin ||
      residual == current_origin || residual == next_origin)
    return cudaErrorInvalidValue;

  cutlass::gemm::GemmCoord problem(rows, 256, 768);
  KernelK16::ThreadblockSwizzle swizzle;
  const auto tiled = swizzle.get_tiled_shape(problem, {128, 256, 16}, 1);
  KernelK16::Params params(
      problem, tiled,
      {reinterpret_cast<Element*>(const_cast<half*>(activation)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(down_weight)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(residual)), 256},
      {reinterpret_cast<Element*>(hidden), 256},
      Linear::Params(Element(mlp_gate), Element(1)));
  const OutputIterator::Params output_params(
      cutlass::layout::RowMajor(256),
      reinterpret_cast<Element const*>(current_origin),
      reinterpret_cast<Element*>(next_origin),
      reinterpret_cast<Element const*>(next_embedding),
      reinterpret_cast<Element const*>(next_norm), route_gate);
  params.params_C = output_params;
  params.params_D = output_params;
  kernel_k16_two_cta
      <<<swizzle.get_grid_shape(tiled), KernelK16::kThreadCount,
         sizeof(KernelK16::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}

}  // namespace t4chain
