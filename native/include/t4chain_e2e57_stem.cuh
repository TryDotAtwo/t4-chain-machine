#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace t4chain::e2e57 {

// Produces [parents*56, 3*384] directly in the GEMM-consumed row-major layout.
// Invalid sticker slots are zeroed exactly like Cube4PieceTokenizer.
__global__ void gather_piece_local(
    const std::uint8_t* states, const std::uint8_t* piece_positions,
    const std::uint8_t* piece_mask, const half* local_value_embedding,
    half* piece_local, int parents) {
  constexpr int Pieces = 56, Local = 3, Width = 384;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = parents * Pieces * Local * Width;
  if (index >= total) return;
  int value = index;
  const int column = value % Width; value /= Width;
  const int local = value % Local; value /= Local;
  const int piece = value % Pieces, parent = value / Pieces;
  const int map = piece * Local + local;
  half result = half(0);
  if (piece_mask[map]) {
    const int colour = states[parent * 96 + piece_positions[map]];
    result = local_value_embedding[(local * 6 + colour) * Width + column];
  }
  piece_local[index] = result;
}

// Adds learned position/type embeddings, appends terminal CLS, and leaves the
// packed 57-row tensor ready for one fused RMSNorm pass.
__global__ void finish_piece_stem(
    const half* projected, const half* position_embedding,
    const half* type_embedding, const std::uint8_t* piece_types,
    const half* cls_token, half* outer, int parents) {
  constexpr int Pieces = 56, Tokens = 57, Width = 384;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = parents * Tokens * Width;
  if (index >= total) return;
  const int column = index % Width;
  const int row = index / Width, token = row % Tokens, parent = row / Tokens;
  if (token == Pieces) {
    outer[index] = cls_token[column];
  } else {
    outer[index] = __hadd(
        projected[(parent * Pieces + token) * Width + column],
        __hadd(position_embedding[token * Width + column],
               type_embedding[piece_types[token] * Width + column]));
  }
}

}  // namespace t4chain::e2e57
