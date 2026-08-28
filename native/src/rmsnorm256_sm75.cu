#include "t4chain_rmsnorm256_sm75.h"
namespace t4chain { namespace {
__device__ __forceinline__ float warp_sum(float x){for(int o=16;o;o>>=1)x+=__shfl_down_sync(0xffffffff,x,o);return __shfl_sync(0xffffffff,x,0);}
__global__ void rmsnorm256(const half* input,const half* scale,half* output,int rows){int row=blockIdx.x,col=threadIdx.x;if(row>=rows)return;float v=__half2float(input[row*256+col]);float s=warp_sum(v*v);__shared__ float sums[8];int lane=col&31,warp=col>>5;if(lane==0)sums[warp]=s;__syncthreads();if(warp==0){float total=lane<8?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();output[row*256+col]=__float2half_rn(v*rsqrtf(sums[0]/256.f+1e-5f)*__half2float(scale[col]));}
}
cudaError_t launch_rmsnorm256_sm75(const half* input,const half* scale,half* output,int rows,cudaStream_t stream){if(!input||!scale||!output||rows<=0)return cudaErrorInvalidValue;rmsnorm256<<<rows,256,0,stream>>>(input,scale,output,rows);return cudaGetLastError();}
}
