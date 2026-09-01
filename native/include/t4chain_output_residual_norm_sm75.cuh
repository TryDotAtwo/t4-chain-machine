#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "cutlass/gemm/device/gemm.h"

namespace t4chain {
namespace output_residual_norm_sm75 {
using Element = cutlass::half_t;

// Output GEMM keeps the stock FP16 MMA and accumulator-to-row shuffle. The
// iterator below consumes that rounded FP16 result, exactly like a separate
// GEMM followed by residual_rmsnorm_half2<256>.
struct Identity {
  using ElementOutput = Element;
  using ElementAccumulator = Element;
  using ElementCompute = Element;
  static int const kCount = 8;
  using FragmentOutput = cutlass::Array<Element, kCount>;
  using FragmentAccumulator = FragmentOutput;
  struct Params {};
  CUTLASS_HOST_DEVICE Identity(Params const&) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& a) const { return a; }
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const& a,
                                              FragmentOutput const&) const { return a; }
};
using Original = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor, Element, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75, cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 8>,
    Identity, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using OriginalKernel = Original::GemmKernel;
using OriginalEpilogue = OriginalKernel::Epilogue;
using Inner = OriginalEpilogue::OutputTileIterator;

class OutputIterator {
 public:
  using Element = output_residual_norm_sm75::Element;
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
                "RMS tree requires two eight-half accesses per row owner");

  struct Params : Inner::Params {
    Element const* residual = nullptr;
    Element* stored = nullptr;
    Element const* gamma = nullptr;
    float gate = 0;
    CUTLASS_HOST_DEVICE Params() {}
    CUTLASS_HOST_DEVICE Params(Layout const& layout) : Inner::Params(layout) {}
    CUTLASS_HOST_DEVICE Params(Layout const& layout, Element const* residual_,
        Element* stored_, Element const* gamma_, float gate_)
        : Inner::Params(layout), residual(residual_), stored(stored_),
          gamma(gamma_), gate(gate_) {}
  };

  CUTLASS_DEVICE OutputIterator(Params const& params, Element* pointer,
      TensorCoord extent, int thread, TensorCoord offset = TensorCoord(),
      int const* indices = nullptr)
      : residual_(params, const_cast<Element*>(params.residual), extent, thread, offset, indices),
        stored_(params, params.stored, extent, thread, offset, indices),
        normalized_(params, pointer, extent, thread, offset, indices),
        gamma_(params.gamma), gate_(params.gate),
        column_(ThreadMap::initial_offset(thread).column()) {}

  CUTLASS_DEVICE void store(Fragment const& update) const {
    Fragment residual;
    residual.clear();  // Invalid M-tail loads are predicated, not zero-filled.
    residual_.load(residual);
    Fragment rounded;
    float leaf[2][4];
    CUTLASS_PRAGMA_UNROLL
    for (int a = 0; a < 2; ++a) {
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) {
        const int i = 8 * a + 2 * j;
        const float x0 = float(residual[i]) + gate_ * float(update[i]);
        const float x1 = float(residual[i + 1]) + gate_ * float(update[i + 1]);
        rounded[i] = Element(x0);
        rounded[i + 1] = Element(x1);
        leaf[a][j] = x0 * x0 + x1 * x1;
      }
    }
    // Each row spans 16 physical lanes. Each eight-lane subgroup represents
    // a 32-thread warp of the separate half2 kernel (four leaves per lane).
    // Preserve that kernel's addition tree, not merely the mathematical sum.
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 4; delta; delta >>= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int a = 0; a < 2; ++a) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j)
          leaf[a][j] += __shfl_down_sync(0xffffffffu, leaf[a][j], delta, 8);
      }
    }
    const float p0 = (leaf[0][0] + leaf[0][2]) + (leaf[0][1] + leaf[0][3]);
    const float p1 = (leaf[1][0] + leaf[1][2]) + (leaf[1][1] + leaf[1][3]);
    const float pair = p0 + p1;
    float row_sum = pair + __shfl_down_sync(0xffffffffu, pair, 8, 16);
    row_sum = __shfl_sync(0xffffffffu, row_sum, 0, 16);
    const float inverse = rsqrtf(row_sum / 256.f + 1e-5f);
    Fragment normalized;
    CUTLASS_PRAGMA_UNROLL
    for (int a = 0; a < 2; ++a) {
      const AccessType scale = *reinterpret_cast<AccessType const*>(gamma_ + column_ + 128 * a);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j)
        normalized[8 * a + j] = Element(float(rounded[8 * a + j]) * inverse * float(scale[j]));
    }
    // Owner-local residual loads precede both stores, including in-place use.
    stored_.store(rounded);
    normalized_.store(normalized);
  }
  // The stock epilogue instantiates this branch, but Identity disables it.
  CUTLASS_DEVICE void load(Fragment& fragment) const { fragment.clear(); }
  CUTLASS_DEVICE OutputIterator& operator++() {
    ++residual_; ++stored_; ++normalized_; return *this;
  }
  CUTLASS_DEVICE OutputIterator& operator+=(int count) {
    residual_ += count; stored_ += count; normalized_ += count; return *this;
  }
  CUTLASS_DEVICE void clear_mask() {
    residual_.clear_mask(); stored_.clear_mask(); normalized_.clear_mask();
  }
 private:
  Inner residual_, stored_, normalized_;
  Element const* gamma_;
  float gate_;
  int column_;
};

using Epilogue = cutlass::epilogue::threadblock::Epilogue<
    OriginalEpilogue::Shape, OriginalEpilogue::WarpMmaOperator,
    OriginalEpilogue::kPartitionsK, OutputIterator,
    OriginalEpilogue::AccumulatorFragmentIterator,
    OriginalEpilogue::WarpTileIterator, OriginalEpilogue::SharedLoadIterator,
    Identity, OriginalEpilogue::Padding,
    OriginalEpilogue::Base::kFragmentsPerIteration>;
using Kernel = cutlass::gemm::kernel::Gemm<OriginalKernel::Mma, Epilogue,
                                         OriginalKernel::ThreadblockSwizzle, false>;
static_assert(sizeof(Kernel::SharedStorage) <= 48 * 1024,
              "capture-safe launch requires no dynamic-shared opt-in");
static_assert(Kernel::Mma::WarpCount::kK == 1 && !Kernel::kSplitKSerial,
              "row norm requires complete K and complete width");
}  // namespace output_residual_norm_sm75

// Fixed D=256 core Output. Weight stays ordinary ColumnMajor. Residual may
// exactly alias residual_output; all other input/output overlap is forbidden.
// No partial-overlap support, fallback, extra global temporary, or extra CTA
// synchronization beyond the stock CUTLASS accumulator shuffle.
inline cudaError_t launch_output_residual_norm_sm75(
    const half* context, const half* output_weight, const half* residual,
    const half* norm_weight, half* residual_output, half* normalized,
    int rows, float gate, cudaStream_t stream) {
  using namespace output_residual_norm_sm75;
  if (!context || !output_weight || !residual || !norm_weight ||
      !residual_output || !normalized || rows <= 0 ||
      (reinterpret_cast<uintptr_t>(context) & 15) ||
      (reinterpret_cast<uintptr_t>(output_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual) & 15) ||
      (reinterpret_cast<uintptr_t>(norm_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(residual_output) & 15) ||
      (reinterpret_cast<uintptr_t>(normalized) & 15) ||
      residual_output == normalized || context == residual_output || context == normalized ||
      output_weight == residual_output || output_weight == normalized ||
      norm_weight == residual_output || norm_weight == normalized || residual == normalized)
    return cudaErrorInvalidValue;
  cutlass::gemm::GemmCoord problem(rows, 256, 256);
  Kernel::ThreadblockSwizzle swizzle;
  auto tiled = swizzle.get_tiled_shape(problem, {128, 256, 32}, 1);
  Kernel::Params params(problem, tiled,
      {reinterpret_cast<Element*>(const_cast<half*>(context)), 256},
      {reinterpret_cast<Element*>(const_cast<half*>(output_weight)), 256},
      {reinterpret_cast<Element*>(normalized), 256},
      {reinterpret_cast<Element*>(normalized), 256}, Identity::Params{});
  params.params_D = OutputIterator::Params(cutlass::layout::RowMajor(256),
      reinterpret_cast<Element const*>(residual), reinterpret_cast<Element*>(residual_output),
      reinterpret_cast<Element const*>(norm_weight), gate);
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiled), Kernel::kThreadCount,
                            sizeof(Kernel::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}
}  // namespace t4chain
