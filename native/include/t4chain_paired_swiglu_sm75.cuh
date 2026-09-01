#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "cutlass/gemm/device/gemm.h"

namespace t4chain {
namespace paired_swiglu_sm75 {
using Element = cutlass::half_t;

// Keep the library MMA/accumulator shuffle unchanged. Pair reduction happens
// only after the accumulators are in canonical, adjacent output-column order.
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
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Identity,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 8, 8>;
using OriginalKernel = Original::GemmKernel;
using OriginalEpilogue = OriginalKernel::Epilogue;
using OriginalIterator = OriginalEpilogue::OutputTileIterator;

template <class Map>
struct CompactThreadMap {
  static int const kThreads = Map::kThreads;
  static int const kElementsPerAccess = Map::kElementsPerAccess / 2;
  using Shape = cutlass::epilogue::threadblock::OutputTileShape<
      Map::Shape::kColumn / 2, Map::Shape::kRow, Map::Shape::kGroup,
      Map::Shape::kCluster, Map::Shape::kTile>;
  using Delta = cutlass::epilogue::threadblock::OutputTileShape<
      Map::Delta::kColumn / 2, Map::Delta::kRow, Map::Delta::kGroup,
      Map::Delta::kCluster, Map::Delta::kTile>;
  using Iterations = typename Map::Iterations;
  using Count = typename Map::Count;
  CUTLASS_HOST_DEVICE static cutlass::MatrixCoord initial_offset(int thread) {
    auto offset = Map::initial_offset(thread);
    return {offset.row(), offset.column() / 2};
  }
};

class PairedOutputIterator {
 public:
  using Element = paired_swiglu_sm75::Element;
  using Inner = cutlass::epilogue::threadblock::PredicatedTileIterator<
      CompactThreadMap<OriginalIterator::ThreadMap>, Element>;
  using ThreadMap = OriginalIterator::ThreadMap;
  using Shape = OriginalIterator::Shape;
  using Layout = OriginalIterator::Layout;
  using TensorRef = OriginalIterator::TensorRef;
  using ConstTensorRef = OriginalIterator::ConstTensorRef;
  using TensorCoord = OriginalIterator::TensorCoord;
  using Index = OriginalIterator::Index;
  using LongIndex = OriginalIterator::LongIndex;
  // Fragment stays 16 halfs/thread here; eight is the access width, not the
  // entire fragment. The inner iterator writes two four-half accesses.
  using Fragment = OriginalIterator::Fragment;
  using AccessType = OriginalIterator::AccessType;
  using Params = Inner::Params;
  using Mask = Inner::Mask;
  static int const kElementsPerAccess = OriginalIterator::kElementsPerAccess;
  static int const kThreads = OriginalIterator::kThreads;
  static int const kIterations = OriginalIterator::kIterations;
  static_assert(Fragment::kElements == 2 * Inner::Fragment::kElements,
                "paired store must halve the fragment");
  static_assert(kElementsPerAccess == 8, "SM75 epilogue expects eight adjacent halfs");

  CUTLASS_DEVICE PairedOutputIterator(Params const& params, Element* pointer,
      TensorCoord extent, int thread, TensorCoord offset = TensorCoord(),
      int const* indices = nullptr)
      : inner_(params, pointer, {extent.row(), extent.column() / 2}, thread,
               {offset.row(), offset.column() / 2}, indices) {}

  CUTLASS_DEVICE void store(Fragment const& fragment) const {
    cutlass::Array<float, Fragment::kElements> values =
        cutlass::NumericArrayConverter<float, Element, Fragment::kElements>()(fragment);
    cutlass::Array<float, Inner::Fragment::kElements> reduced;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Inner::Fragment::kElements; ++i) {
      const float gate = values[2 * i];
      reduced[i] = (gate / (1.f + expf(-gate))) * values[2 * i + 1];
    }
    inner_.store(cutlass::NumericArrayConverter<
        Element, float, Inner::Fragment::kElements>()(reduced));
  }
  // Stock Epilogue instantiates its source-needed branch. Identity above
  // hard-disables it, and the launch API exposes no source/beta/split-K.
  CUTLASS_DEVICE void load(Fragment& fragment) const { fragment.clear(); }
  CUTLASS_DEVICE PairedOutputIterator& operator++() { ++inner_; return *this; }
  CUTLASS_DEVICE PairedOutputIterator& operator+=(int count) { inner_ += count; return *this; }
  CUTLASS_DEVICE void clear_mask() { inner_.clear_mask(); }
 private:
  Inner inner_;
};

using Epilogue = cutlass::epilogue::threadblock::Epilogue<
    OriginalEpilogue::Shape, OriginalEpilogue::WarpMmaOperator,
    OriginalEpilogue::kPartitionsK, PairedOutputIterator,
    OriginalEpilogue::AccumulatorFragmentIterator,
    OriginalEpilogue::WarpTileIterator, OriginalEpilogue::SharedLoadIterator,
    Identity, OriginalEpilogue::Padding,
    OriginalEpilogue::Base::kFragmentsPerIteration>;
using Kernel = cutlass::gemm::kernel::Gemm<OriginalKernel::Mma, Epilogue,
                                         OriginalKernel::ThreadblockSwizzle, false>;
static_assert(sizeof(Kernel::SharedStorage) <= 48 * 1024,
              "capture-safe launch requires no dynamic-shared opt-in");
static_assert(Kernel::Mma::WarpCount::kK == 1 && !Kernel::kSplitKSerial,
              "nonlinear epilogue cannot run on partial K sums");
}  // namespace paired_swiglu_sm75

// Fixed-shape core only. packed_weight is ordinary ColumnMajor with K=256
// contiguous values per column, ordered G0,U0,G1,U1,... . Output is compact
// RowMajor [rows,768]; no global Gate/Up buffer and no hidden fallback.
inline cudaError_t launch_paired_swiglu_sm75(
    const half* input, const half* packed_weight, half* activation,
    int rows, int width, int ffn, cudaStream_t stream) {
  using namespace paired_swiglu_sm75;
  if (!input || !packed_weight || !activation || rows <= 0 ||
      width != 256 || ffn != 768 ||
      (reinterpret_cast<uintptr_t>(input) & 15) ||
      (reinterpret_cast<uintptr_t>(packed_weight) & 15) ||
      (reinterpret_cast<uintptr_t>(activation) & 7)) return cudaErrorInvalidValue;
  cutlass::gemm::GemmCoord problem(rows, 2 * ffn, width);
  Kernel::ThreadblockSwizzle swizzle;
  auto tiled = swizzle.get_tiled_shape(problem, {128, 256, 32}, 1);
  Kernel::Params params(problem, tiled,
      {reinterpret_cast<Element*>(const_cast<half*>(input)), width},
      {reinterpret_cast<Element*>(const_cast<half*>(packed_weight)), width},
      {reinterpret_cast<Element*>(activation), ffn},
      {reinterpret_cast<Element*>(activation), ffn}, Identity::Params{});
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiled), Kernel::kThreadCount,
                            sizeof(Kernel::SharedStorage), stream>>>(params);
  return cudaPeekAtLastError();
}
}  // namespace t4chain
