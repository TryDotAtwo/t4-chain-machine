#include "t4chain_recompute_mlp_sm75.h"
#include <mma.h>

namespace t4chain { namespace {
constexpr int W=256,F=1024,Rows=16,Out=128,FfnTiles=4;

__global__ void recompute_mlp(const half* x,const half* residual,const half* gu,const half* down,
                              half* output,int rows,float residual_gate){
  using namespace nvcuda;
  __shared__ half sx[Rows*W];
  __shared__ float projections[2*FfnTiles*Rows*16];
  __shared__ half activations[FfnTiles*Rows*16];
  const int tid=threadIdx.x,warp=tid>>5,row0=blockIdx.y*Rows,out0=blockIdx.x*Out;
  for(int i=tid;i<Rows*W;i+=blockDim.x){int row=row0+i/W;sx[i]=row<rows?x[row*W+i%W]:__float2half(0.f);}
  __syncthreads();
  wmma::fragment<wmma::accumulator,16,16,16,float> result;
  wmma::fill_fragment(result,0.f);
  for(int group=0;group<F/(FfnTiles*16);++group){
    int local=warp>>1,which=warp&1,ffn=(group*FfnTiles+local)*16;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
    wmma::fragment<wmma::accumulator,16,16,16,float> p;
    wmma::fill_fragment(p,0.f);
    for(int kk=0;kk<W/16;++kk){
      wmma::load_matrix_sync(a,sx+kk*16,W);
      wmma::load_matrix_sync(b,gu+(which*F+ffn)*W+kk*16,W);
      wmma::mma_sync(p,a,b,p);
    }
    wmma::store_matrix_sync(projections+(which*FfnTiles+local)*Rows*16,p,16,wmma::mem_row_major);
    __syncthreads();
    for(int i=tid;i<FfnTiles*Rows*16;i+=blockDim.x){float g=projections[i],u=projections[FfnTiles*Rows*16+i];activations[i]=__float2half_rn((g/(1.f+__expf(-g)))*u);}
    __syncthreads();
    for(int local_tile=0;local_tile<FfnTiles;++local_tile){
      int global_ffn=(group*FfnTiles+local_tile)*16;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a2;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b2;
      wmma::load_matrix_sync(a2,activations+local_tile*Rows*16,16);
      wmma::load_matrix_sync(b2,down+(out0+warp*16)*F+global_ffn,F);
      wmma::mma_sync(result,a2,b2,result);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(projections+warp*Rows*16,result,16,wmma::mem_row_major);
  __syncthreads();
  for(int i=tid;i<Rows*Out;i+=blockDim.x){int row=row0+i/Out,col=out0+i%Out;if(row<rows)output[row*W+col]=__float2half_rn(__half2float(residual[row*W+col])+residual_gate*projections[i]);}
}
}

cudaError_t launch_recompute_mlp_sm75(const half* normalized,const half* residual,
                                      const half* gate_up_weight,const half* down_weight,
                                      half* output,int rows,float residual_gate,cudaStream_t stream){
  if(!normalized||!residual||!gate_up_weight||!down_weight||!output||rows<=0)return cudaErrorInvalidValue;
  recompute_mlp<<<dim3(W/Out,(rows+Rows-1)/Rows),256,0,stream>>>(normalized,residual,gate_up_weight,down_weight,output,rows,residual_gate);
  return cudaGetLastError();
}
}
