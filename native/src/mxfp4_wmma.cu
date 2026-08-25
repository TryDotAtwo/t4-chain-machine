#include "t4chain_cuda.h"

#include <mma.h>

namespace t4chain {
namespace {

using namespace nvcuda;

__device__ __forceinline__ half decode_e2m1(
    const std::uint8_t* packed, const std::uint8_t* scales, int index) {
  constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const std::uint8_t byte = packed[index >> 1];
  const std::uint8_t code = (index & 1) ? (byte >> 4) : (byte & 0x0f);
  const float magnitude = levels[code & 0x07];
  const float sign = (code & 0x08) ? -1.0f : 1.0f;
  const float scale = ldexpf(1.0f, static_cast<int>(scales[index >> 5]) - 127);
  return __float2half_rn(sign * magnitude * scale);
}

__global__ void mxfp4_wmma_kernel(Mxfp4LinearArgs args) {
  const int tile_m = blockIdx.y * 16;
  const int tile_n = blockIdx.x * 16;
  const int lane = threadIdx.x;
  __shared__ half a_tile[16 * 16];
  __shared__ half b_tile[16 * 16];
  __shared__ float c_tile[16 * 16];

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  for (int tile_k = 0; tile_k < args.k; tile_k += 16) {
    for (int offset = lane; offset < 256; offset += 32) {
      const int row = offset / 16;
      const int column = offset % 16;
      a_tile[offset] = args.activations[(tile_m + row) * args.k + tile_k + column];
      const int weight_index = (tile_n + column) * args.k + tile_k + row;
      b_tile[column * 16 + row] = decode_e2m1(
          args.packed_weights, args.scales_e8m0, weight_index);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::load_matrix_sync(a, a_tile, 16);
    wmma::load_matrix_sync(b, b_tile, 16);
    wmma::mma_sync(accumulator, a, b, accumulator);
    __syncthreads();
  }
  wmma::store_matrix_sync(c_tile, accumulator, 16, wmma::mem_row_major);
  __syncthreads();
  for (int offset = lane; offset < 256; offset += 32) {
    const int row = offset / 16;
    const int column = offset % 16;
    args.output[(tile_m + row) * args.n + tile_n + column] = __float2half_rn(c_tile[offset]);
  }
}

}  // namespace

cudaError_t launch_mxfp4_wmma(const Mxfp4LinearArgs& args, cudaStream_t stream) {
  if (!args.activations || !args.packed_weights || !args.scales_e8m0 || !args.output ||
      args.m <= 0 || args.n <= 0 || args.k <= 0 || args.m % 16 || args.n % 16 || args.k % 32) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(args.n / 16, args.m / 16);
  mxfp4_wmma_kernel<<<grid, 32, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace t4chain
