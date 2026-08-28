#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace t4chain { cudaError_t launch_rmsnorm256_sm75(const half* input,const half* scale,half* output,int rows,cudaStream_t stream); }
