#pragma once

#include <cuda_fp16.h>

namespace t4chain::e2e57 {

template <int Width>
__global__ void rmsnorm(const half* input, const half* weight, half* output,
                        int rows) {
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (row >= rows) return;
  float sum = 0.f;
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const float value = __half2float(input[row * Width + col]);
    sum += value * value;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[16];
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < warps ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  for (int col = threadIdx.x; col < Width; col += blockDim.x)
    output[row * Width + col] = __float2half_rn(
        __half2float(input[row * Width + col]) * partial[0] *
        __half2float(weight[col]));
}

template <int Width>
__global__ void rmsnorm_add(const half* input, const half* embedding,
                            const half* weight, half* output, int rows) {
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (row >= rows) return;
  float sum = 0.f;
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const float value = __half2float(input[row * Width + col]) +
                        __half2float(embedding[col]);
    sum += value * value;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[16];
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < warps ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    const float value = __half2float(input[at]) + __half2float(embedding[col]);
    output[at] = __float2half_rn(value * partial[0] * __half2float(weight[col]));
  }
}

// Fixed 256-wide core fast paths: one thread owns one aligned half2.  This
// keeps global transactions vectorized and cuts the reduction CTA from eight
// warps to four without changing the FP32 accumulation/output semantics.
template <int Width>
__global__ void rmsnorm_half2(const half* input, const half* weight,
                              half* output, int rows) {
  static_assert((Width & 1) == 0);
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row >= rows) return;
  const half2 value = reinterpret_cast<const half2*>(input + row * Width)[tid];
  const float2 x = __half22float2(value);
  float sum = x.x * x.x + x.y * x.y;
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[8];
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < (Width / 64) ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  const float2 scale = __half22float2(reinterpret_cast<const half2*>(weight)[tid]);
  reinterpret_cast<half2*>(output + row * Width)[tid] =
      __floats2half2_rn(x.x * partial[0] * scale.x,
                        x.y * partial[0] * scale.y);
}

template <int Width>
__global__ void rmsnorm_add_half2(const half* input, const half* embedding,
                                  const half* weight, half* output, int rows) {
  static_assert((Width & 1) == 0);
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row >= rows) return;
  const float2 a = __half22float2(
      reinterpret_cast<const half2*>(input + row * Width)[tid]);
  const float2 e = __half22float2(reinterpret_cast<const half2*>(embedding)[tid]);
  const float x0 = a.x + e.x, x1 = a.y + e.y;
  float sum = x0 * x0 + x1 * x1;
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[8];
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < (Width / 64) ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  const float2 scale = __half22float2(reinterpret_cast<const half2*>(weight)[tid]);
  reinterpret_cast<half2*>(output + row * Width)[tid] =
      __floats2half2_rn(x0 * partial[0] * scale.x,
                        x1 * partial[0] * scale.y);
}

// Route entry owns the only required snapshot of the evolving state. Saving
// that snapshot while reading the RMS input removes a full extra HBM pass.
template <int Width>
__global__ void route_start_rmsnorm(const half* input, const half* embedding,
                                    const half* weight, half* candidate,
                                    half* origin, int rows) {
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (row >= rows) return;
  float sum = 0.f;
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    const half saved = input[at];
    origin[at] = saved;
    const float value = __half2float(saved) + __half2float(embedding[col]);
    sum += value * value;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[16];
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < warps ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    const float value = __half2float(origin[at]) + __half2float(embedding[col]);
    candidate[at] = __float2half_rn(value * partial[0] * __half2float(weight[col]));
  }
}

template <int Width>
__global__ void route_start_rmsnorm_half2(
    const half* input, const half* embedding, const half* weight,
    half* candidate, half* origin, int rows) {
  static_assert((Width & 1) == 0);
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row >= rows) return;
  const half2 saved = reinterpret_cast<const half2*>(input + row * Width)[tid];
  reinterpret_cast<half2*>(origin + row * Width)[tid] = saved;
  const float2 x = __half22float2(saved);
  const float2 e = __half22float2(reinterpret_cast<const half2*>(embedding)[tid]);
  const float x0 = x.x + e.x, x1 = x.y + e.y;
  float sum = x0 * x0 + x1 * x1;
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[8];
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < (Width / 64) ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  const float2 scale = __half22float2(reinterpret_cast<const half2*>(weight)[tid]);
  reinterpret_cast<half2*>(candidate + row * Width)[tid] =
      __floats2half2_rn(x0 * partial[0] * scale.x,
                        x1 * partial[0] * scale.y);
}

template <int Width>
__global__ void residual_rmsnorm(const half* residual, const half* update,
                                 const half* weight, half* stored,
                                 half* normalized, float update_gate, int rows) {
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (row >= rows) return;
  float sum = 0.f;
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    const float value = __half2float(residual[at]) +
                        update_gate * __half2float(update[at]);
    stored[at] = __float2half_rn(value);
    sum += value * value;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[16];
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < warps ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    normalized[at] = __float2half_rn(__half2float(stored[at]) * partial[0] *
                                      __half2float(weight[col]));
  }
}

template <int Width>
__global__ void residual_rmsnorm_half2(
    const half* residual, const half* update, const half* weight, half* stored,
    half* normalized, float update_gate, int rows) {
  static_assert((Width & 1) == 0);
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row >= rows) return;
  const float2 r = __half22float2(
      reinterpret_cast<const half2*>(residual + row * Width)[tid]);
  const float2 u = __half22float2(
      reinterpret_cast<const half2*>(update + row * Width)[tid]);
  const float x0 = r.x + update_gate * u.x;
  const float x1 = r.y + update_gate * u.y;
  const half2 rounded = __floats2half2_rn(x0, x1);
  reinterpret_cast<half2*>(stored + row * Width)[tid] = rounded;
  float sum = x0 * x0 + x1 * x1;
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[8];
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < (Width / 64) ? partial[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) partial[0] = rsqrtf(sum / Width + 1e-5f);
  }
  __syncthreads();
  const float2 scale = __half22float2(reinterpret_cast<const half2*>(weight)[tid]);
  // Match the scalar path: unrounded residual for RMS, stored FP16 for
  // the numerator. Keep that rounding boundary in registers, not an HBM read.
  const float2 numerator = __half22float2(rounded);
  reinterpret_cast<half2*>(normalized + row * Width)[tid] =
      __floats2half2_rn(numerator.x * partial[0] * scale.x,
                        numerator.y * partial[0] * scale.y);
}

__global__ void swiglu(const half* gate_up, half* activation, int rows,
                       int ffn) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rows * ffn) return;
  const float gate = __half2float(gate_up[index]);
  activation[index] = __float2half_rn(
      gate / (1.f + __expf(-gate)) * __half2float(gate_up[rows * ffn + index]));
}

template <int Width>
__global__ void add_residual(const half* residual, const half* update,
                             half* output, float update_gate, int rows) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * Width)
    output[index] = __float2half_rn(__half2float(residual[index]) +
                                    update_gate * __half2float(update[index]));
}

template <int Width>
__global__ void skip_rescale(const half* projected, const half* skip,
                             half* output, float skip_gate, int rows) {
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (row >= rows) return;
  float current = 0.f, reference = 0.f;
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    const float ref = __half2float(skip[at]);
    const float value = __half2float(projected[at]) + skip_gate * ref;
    output[at] = __float2half_rn(value);
    current += value * value; reference += ref * ref;
  }
  for (int offset = 16; offset; offset >>= 1) {
    current += __shfl_down_sync(0xffffffff, current, offset);
    reference += __shfl_down_sync(0xffffffff, reference, offset);
  }
  __shared__ float cur[16], ref[16];
  if (lane == 0) { cur[warp] = current; ref[warp] = reference; }
  __syncthreads();
  if (warp == 0) {
    current = lane < warps ? cur[lane] : 0.f;
    reference = lane < warps ? ref[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1) {
      current += __shfl_down_sync(0xffffffff, current, offset);
      reference += __shfl_down_sync(0xffffffff, reference, offset);
    }
    if (lane == 0) cur[0] = sqrtf((reference / Width + 1e-6f) /
                                   (current / Width + 1e-6f));
  }
  __syncthreads();
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    output[at] = __float2half_rn(__half2float(output[at]) * cur[0]);
  }
}

// Implements the route highway exactly: origin + gate * (candidate - origin),
// followed by per-token RMS restoration against the pre-route origin.
template <int Width>
__global__ void route_mix_rescale(const half* candidate, const half* origin,
                                  half* output, float route_gate, int rows) {
  const int row = blockIdx.x, lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  if (row >= rows) return;
  float current = 0.f, reference = 0.f;
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    const float ref = __half2float(origin[at]);
    const float value = ref + route_gate * (__half2float(candidate[at]) - ref);
    output[at] = __float2half_rn(value);
    current += value * value;
    reference += ref * ref;
  }
  for (int offset = 16; offset; offset >>= 1) {
    current += __shfl_down_sync(0xffffffff, current, offset);
    reference += __shfl_down_sync(0xffffffff, reference, offset);
  }
  __shared__ float cur[16], ref[16];
  if (lane == 0) { cur[warp] = current; ref[warp] = reference; }
  __syncthreads();
  if (warp == 0) {
    current = lane < warps ? cur[lane] : 0.f;
    reference = lane < warps ? ref[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1) {
      current += __shfl_down_sync(0xffffffff, current, offset);
      reference += __shfl_down_sync(0xffffffff, reference, offset);
    }
    if (lane == 0) cur[0] = sqrtf((reference / Width + 1e-6f) /
                                   (current / Width + 1e-6f));
  }
  __syncthreads();
  for (int col = threadIdx.x; col < Width; col += blockDim.x) {
    const int at = row * Width + col;
    output[at] = __float2half_rn(__half2float(output[at]) * cur[0]);
  }
}

template <int Width>
__global__ void route_mix_rescale_half2(const half* candidate,
                                        const half* origin, half* output,
                                        float route_gate, int rows) {
  static_assert((Width & 1) == 0);
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row >= rows) return;
  const float2 c = __half22float2(
      reinterpret_cast<const half2*>(candidate + row * Width)[tid]);
  const float2 r = __half22float2(
      reinterpret_cast<const half2*>(origin + row * Width)[tid]);
  const float x0 = r.x + route_gate * (c.x - r.x);
  const float x1 = r.y + route_gate * (c.y - r.y);
  reinterpret_cast<half2*>(output + row * Width)[tid] =
      __floats2half2_rn(x0, x1);
  float current = x0 * x0 + x1 * x1;
  float reference = r.x * r.x + r.y * r.y;
  for (int offset = 16; offset; offset >>= 1) {
    current += __shfl_down_sync(0xffffffff, current, offset);
    reference += __shfl_down_sync(0xffffffff, reference, offset);
  }
  __shared__ float cur[8], ref[8];
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) { cur[warp] = current; ref[warp] = reference; }
  __syncthreads();
  if (warp == 0) {
    current = lane < (Width / 64) ? cur[lane] : 0.f;
    reference = lane < (Width / 64) ? ref[lane] : 0.f;
    for (int offset = 16; offset; offset >>= 1) {
      current += __shfl_down_sync(0xffffffff, current, offset);
      reference += __shfl_down_sync(0xffffffff, reference, offset);
    }
    if (lane == 0)
      cur[0] = sqrtf((reference / Width + 1e-6f) /
                     (current / Width + 1e-6f));
  }
  __syncthreads();
  const half2 stored = reinterpret_cast<const half2*>(output + row * Width)[tid];
  const float2 y = __half22float2(stored);
  reinterpret_cast<half2*>(output + row * Width)[tid] =
      __floats2half2_rn(y.x * cur[0], y.y * cur[0]);
}

}  // namespace t4chain::e2e57
