#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

namespace t4chain::qkv_sm75 {

using Element = cutlass::half_t;
using Linear = cutlass::epilogue::thread::LinearCombination<
    Element, 8, Element, Element>;

template <int TileN>
using QkvGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, TileN, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, Linear,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2, 8, 8>;

using QkvN256 = QkvGemm<256>;
using QkvN128 = QkvGemm<128>;

template <class Operator>
inline cudaError_t launch(const half* input, const half* weight, half* output,
                          int rows, cudaStream_t stream) {
  if (!input || !weight || !output || rows <= 0 ||
      (reinterpret_cast<std::uintptr_t>(input) & 15) ||
      (reinterpret_cast<std::uintptr_t>(weight) & 15) ||
      (reinterpret_cast<std::uintptr_t>(output) & 15))
    return cudaErrorInvalidValue;
  typename Operator::Arguments args(
      {rows, 320, 256},
      {reinterpret_cast<Element const*>(input), 256},
      {reinterpret_cast<Element const*>(weight), 256},
      {reinterpret_cast<Element const*>(output), 320},
      {reinterpret_cast<Element*>(output), 320},
      typename Operator::EpilogueOutputOp::Params(Element(1), Element(0)));
  Operator op;
  const auto status = op.can_implement(args);
  if (status != cutlass::Status::kSuccess) return cudaErrorInvalidValue;
  return op(args, nullptr, stream) == cutlass::Status::kSuccess
      ? cudaSuccess : cudaErrorInvalidValue;
}

inline cudaError_t launch_qkv_n256_sm75(
    const half* input, const half* weight, half* output, int rows,
    cudaStream_t stream) {
  return launch<QkvN256>(input, weight, output, rows, stream);
}

inline cudaError_t launch_qkv_n128_sm75(
    const half* input, const half* weight, half* output, int rows,
    cudaStream_t stream) {
  return launch<QkvN128>(input, weight, output, rows, stream);
}

}  // namespace t4chain::qkv_sm75
