#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace t4chain {
cudaError_t launch_recompute_mlp_sm75(const half* normalized,const half* residual,
                                      const half* gate_up_weight,const half* down_weight,
                                      half* output,int rows,float residual_gate,cudaStream_t stream);
}
