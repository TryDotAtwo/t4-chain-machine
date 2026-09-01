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
namespace down_residual_next_norm_sm75 {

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

// The stock LinearCombination still performs Down's FP16 alpha*AB+C and
// therefore preserves its exact rounding. This iterator stores that FP16
// result as the next hidden state and simultaneously computes the following
// call's RMSNorm(hidden + embedding) without rereading hidden from global.
class OutputIterator {
 public:
  using Element = down_residual_next_norm_sm75::Element;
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
                "next RMS tree requires two eight-half accesses per row owner");

  struct Params : Inner::Params {
    Element* hidden = nullptr;
    Element const* embedding = nullptr;
    Element const* gamma = nullptr;
    CUTLASS_HOST_DEVICE Params() {}
    CUTLASS_HOST_DEVICE explicit Params(Layout const& layout)
        : Inner::Params(layout) {}
    CUTLASS_HOST_DEVICE Params(Layout const& layout, Element* hidden_,
                               Element const* embedding_,
                               Element const* gamma_)
        : Inner::Params(layout), hidden(hidden_), embedding(embedding_),
          gamma(gamma_) {}
  };

  CUTLASS_DEVICE OutputIterator(Params const& params, Element* pointer,
      TensorCoord extent, int thread, TensorCoord offset = TensorCoord(),
      int const* indices = nullptr)
      : tensor_(params, pointer, extent, thread, offset, indices),
        hidden_(params, params.hidden, extent, thread, offset, indices),
        embedding_(params.embedding), gamma_(params.gamma),
        column_(ThreadMap::initial_offset(thread).column()) {}

  // Source instances use this to load the old residual. Destination instances
  // use the same member to store normalized output.
  CUTLASS_DEVICE void load(Fragment& fragment) const { tensor_.load(fragment); }

  CUTLASS_DEVICE void store(Fragment const& down_result) const {
    float value[2][8];
    float leaf[2][4];
    CUTLASS_PRAGMA_UNROLL
    for (int access = 0; access < 2; ++access) {
      const AccessType embedded = *reinterpret_cast<AccessType const*>(
          embedding_ + column_ + 128 * access);
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < 4; ++pair) {
        const int i = 2 * pair;
        const float x0 = float(down_result[8 * access + i]) +
                         float(embedded[i]);
        const float x1 = float(down_result[8 * access + i + 1]) +
                         float(embedded[i + 1]);
        value[access][i] = x0;
        value[access][i + 1] = x1;
        leaf[access][pair] = x0 * x0 + x1 * x1;
      }
    }

    // Match rmsnorm_add_half2<256>: four 32-thread reductions over half2
    // leaves, followed by the final four-warp reduction in the same tree.
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 4; delta; delta >>= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int access = 0; access < 2; ++access) {
        CUTLASS_PRAGMA_UNROLL
        for (int pair = 0; pair < 4; ++pair)
          leaf[access][pair] +=
              __shfl_down_sync(0xffffffffu, leaf[access][pair], delta, 8);
      }
    }
    const float p0 = (leaf[0][0] + leaf[0][2]) +
                     (leaf[0][1] + leaf[0][3]);
    const float p1 = (leaf[1][0] + leaf[1][2]) +
                     (leaf[1][1] + leaf[1][3]);
    const float pair = p0 + p1;
    float row_sum = pair + __shfl_down_sync(0xffffffffu, pair, 8, 16);
    row_sum = __shfl_sync(0xffffffffu, row_sum, 0, 16);
    const float inverse = rsqrtf(row_sum / 256.f + 1e-5f);

    Fragment normalized;
    CUTLASS_PRAGMA_UNROLL
    for (int access = 0; access < 2; ++access) {
      const AccessType scale = *reinterpret_cast<AccessType const*>(
          gamma_ + column_ + 128 * access);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j)
        normalized[8 * access + j] =
            Element(value[access][j] * inverse * float(scale[j]));
    }
    // The source fragment was loaded before either destination write, so exact
    // residual==hidden in-place use remains legal.
    hidden_.store(down_result);
    tensor_.store(normalized);
  }

  CUTLASS_DEVICE OutputIterator& operator++() {
    ++tensor_; ++hidden_; return *this;
  }
  CUTLASS_DEVICE OutputIterator& operator+=(int count) {
    tensor_ += count; hidden_ += count; return *this;
  }
  CUTLASS_DEVICE void clear_mask() {
    tensor_.clear_mask(); hidden_.clear_mask();
  }

 private:
  Inner tensor_;
  Inner hidden_;
  Element const* embedding_;
  Element const* gamma_;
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
static_assert(sizeof(KernelK16::SharedStorage) <= 32 * 1024,
              "K16 must permit two resident CTAs by shared-memory capacity");
static_assert(Kernel::Mma::WarpCount::kK == 1 && !Kernel::kSplitKSerial,
              "next norm requires complete K and complete width");
static_assert(KernelK16::Mma::WarpCount::kK == 1 &&
                  !KernelK16::kSplitKSerial,
              "K16 next norm requires complete K and complete width");

__global__ __launch_bounds__(KernelK16::kThreadCount, 2)
void kernel_k16_two_cta(KernelK16::Params params) {
  extern __shared__ int shared_storage_base[];
  auto* shared_storage = reinterpret_cast<KernelK16::SharedStorage*>(
      shared_storage_base);
  KernelK16 op;
  op(params, *shared_storage);
}

}  // namespace down_residual_next_norm_sm75

// Fixed core Down: [rows,768] x [768,256], then its existing FP16 residual
// epilogue, then the following core call's input RMSNorm with a 256-vector
// embedding. residual may exactly alias hidden; all partial overlaps and every
// other input/output overlap are unsupported. No fallback or global temporary.
inline cudaError_t launch_down_residual_next_norm_sm75(
    const half* activation, const half* down_weight, const half* residual,
    half* hidden, const half* next_embedding, const half* next_norm_weight,
    half* normalized, int rows, float gate, cudaStream_t stream) {
  using namespace down_residual_next_norm_sm75;
  if (!activation || !down_weight || !residual || !hidden || !next_embedding ||
      !next_norm_weight || !normalized || rows <= 0 ||
      (reinterpret_cast<uintptr_t>(activation) & 15) ||
      (reinterpret_cast<uintptr_t>(down_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual) & 15) ||
      (reinterpret_cast<uintptr_t>(hidden) & 15) ||
      (reinterpret_cast<uintptr_t>(next_embedding) & 15) ||
      (reinterpret_cast<uintptr_t>(next_norm_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(normalized) & 15) ||
      hidden == normalized || activation == hidden || activation == normalized ||
      down_weight == hidden || down_weight == normalized ||
      next_embedding == hidden || next_embedding == normalized ||
      next_norm_weight == hidden || next_norm_weight == normalized ||
      residual == normalized)
    return cudaErrorInvalidValue;

  cutlass::gemm::GemmCoord problem(rows, 256, 768);
  Kernel::ThreadblockSwizzle swizzle;
  const auto tiled = swizzle.get_tiled_shape(problem, {128, 256, 32}, 1);
  Kernel::Params params(
      problem, tiled,
      {reinterpret_cast<Element*>(const_cast<half*>(activation)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(down_weight)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(residual)), 256},
      {reinterpret_cast<Element*>(normalized), 256},
      Linear::Params(Element(gate), Element(1)));
  const OutputIterator::Params output_params(
      cutlass::layout::RowMajor(256), reinterpret_cast<Element*>(hidden),
      reinterpret_cast<Element const*>(next_embedding),
      reinterpret_cast<Element const*>(next_norm_weight));
  params.params_C = output_params;
  params.params_D = output_params;
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiled), Kernel::kThreadCount,
                            sizeof(Kernel::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}

// Identical FP16 epilogue and row-reduction tree with K=16 staging. On SM75
// the 24-KiB mainloop plus launch bounds is designed for two resident CTAs.
inline cudaError_t launch_down_residual_next_norm_k16_sm75(
    const half* activation, const half* down_weight, const half* residual,
    half* hidden, const half* next_embedding, const half* next_norm_weight,
    half* normalized, int rows, float gate, cudaStream_t stream) {
  using namespace down_residual_next_norm_sm75;
  if (!activation || !down_weight || !residual || !hidden || !next_embedding ||
      !next_norm_weight || !normalized || rows <= 0 ||
      (reinterpret_cast<uintptr_t>(activation) & 15) ||
      (reinterpret_cast<uintptr_t>(down_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual) & 15) ||
      (reinterpret_cast<uintptr_t>(hidden) & 15) ||
      (reinterpret_cast<uintptr_t>(next_embedding) & 15) ||
      (reinterpret_cast<uintptr_t>(next_norm_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(normalized) & 15) ||
      hidden == normalized || activation == hidden || activation == normalized ||
      down_weight == hidden || down_weight == normalized ||
      next_embedding == hidden || next_embedding == normalized ||
      next_norm_weight == hidden || next_norm_weight == normalized ||
      residual == normalized)
    return cudaErrorInvalidValue;

  cutlass::gemm::GemmCoord problem(rows, 256, 768);
  KernelK16::ThreadblockSwizzle swizzle;
  const auto tiled = swizzle.get_tiled_shape(problem, {128, 256, 16}, 1);
  KernelK16::Params params(
      problem, tiled,
      {reinterpret_cast<Element*>(const_cast<half*>(activation)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(down_weight)), 768},
      {reinterpret_cast<Element*>(const_cast<half*>(residual)), 256},
      {reinterpret_cast<Element*>(normalized), 256},
      Linear::Params(Element(gate), Element(1)));
  const OutputIterator::Params output_params(
      cutlass::layout::RowMajor(256), reinterpret_cast<Element*>(hidden),
      reinterpret_cast<Element const*>(next_embedding),
      reinterpret_cast<Element const*>(next_norm_weight));
  params.params_C = output_params;
  params.params_D = output_params;
  kernel_k16_two_cta<<<swizzle.get_grid_shape(tiled), KernelK16::kThreadCount,
                        sizeof(KernelK16::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}

}  // namespace t4chain
