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

struct alignas(16) RouteFinalizeArgs {
  const half* hidden;
  const half* candidate;
  const float* route_gate_logits;
  half* output;
  int parent_count;
  int sm_count;
};

static_assert(sizeof(RouteFinalizeArgs) == 48, "route finalizer ABI drift");

struct alignas(16) GqaAttentionArgs {
  const half* hidden;
  const half* q_weight;
  const half* k_weight;
  const half* v_weight;
  const half* o_weight;
  half* output;
  int parent_count;
  int sm_count;
};

static_assert(sizeof(GqaAttentionArgs) == 64, "GQA attention ABI drift");

struct alignas(16) Mxfp4SwiGluArgs {
  const half* hidden;
  const std::uint8_t* gate_packed;
  const std::uint8_t* gate_scales;
  const std::uint8_t* up_packed;
  const std::uint8_t* up_scales;
  const std::uint8_t* down_packed;
  const std::uint8_t* down_scales;
  half* output;
  int parent_count;
  int sm_count;
};

static_assert(sizeof(Mxfp4SwiGluArgs) == 80, "MXFP4 SwiGLU ABI drift");

struct alignas(16) PhysicalCellArgs {
  const half* hidden; const half* step_embedding; const half* attention_norm;
  const half* q_weight; const half* k_weight; const half* v_weight; const half* o_weight;
  const half* mlp_norm;
  const std::uint8_t* gate_packed; const std::uint8_t* gate_scales;
  const std::uint8_t* up_packed; const std::uint8_t* up_scales;
  const std::uint8_t* down_packed; const std::uint8_t* down_scales;
  half* output;
  int parent_count; int sm_count; float attention_gate; float mlp_gate;
};

static_assert(sizeof(PhysicalCellArgs) == 144, "physical-cell ABI drift");

// A compiled learned chain. Weight libraries are contiguous in cell-major order;
// embeddings, norms, gates, and cell ids are step-major. One launch keeps the state in
// the CTA across every scheduled cell.
struct alignas(16) ChainCoreArgs {
  const half* hidden;
  const half* step_embeddings;
  const half* attention_norms;
  const half* q_weights;
  const half* k_weights;
  const half* v_weights;
  const half* o_weights;
  const half* mlp_norms;
  const std::uint8_t* gate_packed;
  const std::uint8_t* gate_scales;
  const std::uint8_t* up_packed;
  const std::uint8_t* up_scales;
  const std::uint8_t* down_packed;
  const std::uint8_t* down_scales;
  const std::uint8_t* cell_ids;
  const float* attention_gates;
  const float* mlp_gates;
  const half* route_embeddings;
  const std::uint8_t* step_flags;
  const float* route_gates;
  half* output;
  int parent_count;
  int sm_count;
  int step_count;
  int cell_count;
};

static_assert(sizeof(ChainCoreArgs) == 192, "chain-core ABI drift");

struct alignas(16) Fp16WavefrontArgs {
  const half* hidden;
  const half* gate_weight;
  const half* up_weight;
  const half* down_weight;
  half* output;
  int parent_count;
  int sm_count;
  int calls;
};

static_assert(sizeof(Fp16WavefrontArgs) == 64, "FP16 wavefront ABI drift");

cudaError_t launch_mxfp4_wmma(const Mxfp4LinearArgs& args, cudaStream_t stream);
cudaError_t configure_route_finalize();
cudaError_t launch_route_finalize(const RouteFinalizeArgs& args, cudaStream_t stream);
cudaError_t configure_gqa_attention();
cudaError_t launch_gqa_attention(const GqaAttentionArgs& args, cudaStream_t stream);
cudaError_t configure_mxfp4_swiglu();
cudaError_t launch_mxfp4_swiglu(const Mxfp4SwiGluArgs& args, cudaStream_t stream);
cudaError_t configure_physical_cell();
cudaError_t launch_physical_cell(const PhysicalCellArgs& args, cudaStream_t stream);
cudaError_t configure_chain_core();
cudaError_t launch_chain_core(const ChainCoreArgs& args, cudaStream_t stream);
cudaError_t configure_fp16_wavefront();
cudaError_t launch_fp16_wavefront(const Fp16WavefrontArgs& args, cudaStream_t stream);

}  // namespace t4chain
