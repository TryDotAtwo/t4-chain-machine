#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace t4chain {

struct alignas(16) Mxfp4LinearArgs {
  const half* activations;
  const std::uint8_t* packed_weights;
  const std::uint8_t* scales_e8m0;
  half* output;
  int m;
  int n;
  int k;
};

static_assert(sizeof(Mxfp4LinearArgs) == 48, "host/device launch contract drift");

cudaError_t launch_mxfp4_wmma(const Mxfp4LinearArgs& args, cudaStream_t stream);

}  // namespace t4chain

