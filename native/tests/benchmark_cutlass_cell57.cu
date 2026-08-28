#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "t4chain_recompute_mlp_sm75.h"
#include "t4chain_cutlass_epilogues.h"
#include "t4chain_rmsnorm256_sm75.h"

#define CUDA_CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)
#define CUTLASS_CHECK(x) do { auto e=(x); if(e!=cutlass::Status::kSuccess){std::fprintf(stderr,"CUTLASS %s line %d\n",cutlassGetStatusString(e),__LINE__);return 2;} } while(0)

namespace {
#ifndef CELL57_PARENTS
#define CELL57_PARENTS 4096
#endif
#ifndef CELL57_WIDTH
#define CELL57_WIDTH 256
#endif
#ifndef CELL57_FFN
#define CELL57_FFN 1024
#endif
#ifndef CELL57_PHYSICAL_CELLS
#define CELL57_PHYSICAL_CELLS 6
#endif
#ifndef CELL57_BASE_REPEATS
#define CELL57_BASE_REPEATS 4
#endif
#ifndef CELL57_CALLS
#define CELL57_CALLS 24
#endif
#ifndef CELL57_FUSED_MLP
#define CELL57_FUSED_MLP 0
#endif
#ifndef CELL57_DUAL_GATEUP
#define CELL57_DUAL_GATEUP 0
#endif
#ifndef CELL57_RECOMPUTE_MLP
#define CELL57_RECOMPUTE_MLP 0
#endif
#ifndef CELL57_SPLIT_SWIGLU
#define CELL57_SPLIT_SWIGLU 1
#endif
#ifndef CELL57_GATE_TILE
#define CELL57_GATE_TILE 0
#endif
#ifndef CELL57_UP_TILE
#define CELL57_UP_TILE 0
#endif
#ifndef CELL57_DOWN_TILE
#define CELL57_DOWN_TILE 0
#endif
#ifndef CELL57_QKV_TILE
#define CELL57_QKV_TILE 3
#endif
#ifndef CELL57_OUT_TILE
#define CELL57_OUT_TILE 2
#endif
#ifndef CELL57_NORM_VARIANT
#define CELL57_NORM_VARIANT 1
#endif
#ifndef CELL57_FUSED_OUT_RESIDUAL
#define CELL57_FUSED_OUT_RESIDUAL 1
#endif
#ifndef CELL57_BENCH_ITERATIONS
#define CELL57_BENCH_ITERATIONS 10
#endif
#ifndef CELL57_BENCH_DISTINCT
#define CELL57_BENCH_DISTINCT 1
#endif
#ifndef CELL57_ATTN_DEBUG
#define CELL57_ATTN_DEBUG 0
#endif
#ifndef CELL57_ATTN_VARIANT
#define CELL57_ATTN_VARIANT 1
#endif
#ifndef CELL57_FUSED_QKV_ATTN
#define CELL57_FUSED_QKV_ATTN 0
#endif
constexpr int kParents=CELL57_PARENTS,kTokens=57,kWidth=CELL57_WIDTH,kHeadDim=32,kHeads=kWidth/kHeadDim,kFfn=CELL57_FFN;
static_assert(kWidth%32==0&&kFfn%32==0,"T4 chain widths must preserve complete FP16 tensor-core heads and tiles");
constexpr int kRows=kParents*kTokens,kCalls=CELL57_CALLS,kSharedCells=CELL57_PHYSICAL_CELLS,kBaseRepeats=CELL57_BASE_REPEATS;
static_assert(kSharedCells*kBaseRepeats==kCalls,"physical cells times base repeats must equal configured calls");

using Element=cutlass::half_t;
using Epilogue=cutlass::epilogue::thread::LinearCombination<Element,8,Element,Element>;
using Gemm=cutlass::gemm::device::Gemm<
  Element,cutlass::layout::RowMajor,Element,cutlass::layout::ColumnMajor,
  Element,cutlass::layout::RowMajor,Element,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,
  cutlass::gemm::GemmShape<64,128,32>,cutlass::gemm::GemmShape<32,64,32>,
  cutlass::gemm::GemmShape<16,8,8>,Epilogue,
  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,8,8>;
using MlpGemm=cutlass::gemm::device::Gemm<
  Element,cutlass::layout::RowMajor,Element,cutlass::layout::ColumnMajor,
  Element,cutlass::layout::RowMajor,Element,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,
  cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>,
  cutlass::gemm::GemmShape<16,8,8>,Epilogue,
  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,8,8>;
using SwiGluEpilogue=t4chain::SwiGluCombination<Element,8,Element,float>;
template<class OutputOp,class TB,class Warp> using SplitGemm=cutlass::gemm::device::Gemm<
  Element,cutlass::layout::RowMajor,Element,cutlass::layout::ColumnMajor,
  Element,cutlass::layout::RowMajor,Element,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,
  TB,Warp,cutlass::gemm::GemmShape<16,8,8>,OutputOp,
  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,8,8>;
#if CELL57_GATE_TILE == 1
using GateGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<32,64,32>>;
#elif CELL57_GATE_TILE == 2
using GateGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<256,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_GATE_TILE == 3
using GateGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#else
using GateGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>>;
#endif
#if CELL57_UP_TILE == 1
using SwiGluGemm=SplitGemm<SwiGluEpilogue,cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<32,64,32>>;
#elif CELL57_UP_TILE == 2
using SwiGluGemm=SplitGemm<SwiGluEpilogue,cutlass::gemm::GemmShape<256,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_UP_TILE == 3
using SwiGluGemm=SplitGemm<SwiGluEpilogue,cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#else
using SwiGluGemm=SplitGemm<SwiGluEpilogue,cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>>;
#endif
#if CELL57_DOWN_TILE == 1
using DownGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_DOWN_TILE == 2
using DownGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<256,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_DOWN_TILE == 3
using DownGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<32,64,32>>;
#elif CELL57_DOWN_TILE == 4
using DownGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<256,64,32>,cutlass::gemm::GemmShape<64,32,32>>;
#elif CELL57_DOWN_TILE == 5
using DownGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,64,32>,cutlass::gemm::GemmShape<64,32,32>>;
#else
using DownGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>>;
#endif
#if CELL57_QKV_TILE == 1
using QkvGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_QKV_TILE == 2
using QkvGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<32,64,32>>;
#elif CELL57_QKV_TILE == 3
using QkvGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_QKV_TILE == 4
using QkvGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,64,32>,cutlass::gemm::GemmShape<64,32,32>>;
#elif CELL57_QKV_TILE == 5
using QkvGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<32,32,32>>;
#else
using QkvGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,128,32>,cutlass::gemm::GemmShape<32,64,32>>;
#endif
#if CELL57_OUT_TILE == 1
using OutGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_OUT_TILE == 2
using OutGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<32,64,32>>;
#elif CELL57_OUT_TILE == 3
using OutGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>>;
#elif CELL57_OUT_TILE == 4
using OutGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<128,64,32>,cutlass::gemm::GemmShape<64,32,32>>;
#elif CELL57_OUT_TILE == 5
using OutGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<32,32,32>>;
#else
using OutGemm=SplitGemm<Epilogue,cutlass::gemm::GemmShape<64,128,32>,cutlass::gemm::GemmShape<32,64,32>>;
#endif

__device__ __forceinline__ float warp_sum(float value){
  for(int offset=16;offset;offset>>=1)value+=__shfl_down_sync(0xffffffff,value,offset);
  return __shfl_sync(0xffffffff,value,0);
}

__global__ void rmsnorm_add(const half*input,const half*embedding,const half*norm,half*output,int rows){
  int row=blockIdx.x;if(row>=rows)return;float value=threadIdx.x<kWidth?__half2float(input[row*kWidth+threadIdx.x])+__half2float(embedding[threadIdx.x]):0.f;
  float square=warp_sum(value*value);
  __shared__ float warp_sums[16];int lane=threadIdx.x&31,warp=threadIdx.x>>5;if(lane==0)warp_sums[warp]=square;__syncthreads();
  if(warp==0){float total=lane<blockDim.x/32?warp_sums[lane]:0.f;total=warp_sum(total);if(lane==0)warp_sums[0]=total;}__syncthreads();
  if(threadIdx.x<kWidth)output[row*kWidth+threadIdx.x]=__float2half_rn(value*rsqrtf(warp_sums[0]/kWidth+1e-5f)*__half2float(norm[threadIdx.x]));
}

__global__ void rmsnorm_add_half2(const half*input,const half*embedding,const half*norm,half*output,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;int col=tid*2;
  half2 x=reinterpret_cast<const half2*>(input+row*kWidth)[tid],e=reinterpret_cast<const half2*>(embedding)[tid];float2 xf=__half22float2(x),ef=__half22float2(e);float v0=xf.x+ef.x,v1=xf.y+ef.y;
  float square=warp_sum(v0*v0+v1*v1);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();
  if(warp==0){float total=lane<blockDim.x/32?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);float2 sf=__half22float2(reinterpret_cast<const half2*>(norm)[tid]);
  reinterpret_cast<half2*>(output+row*kWidth)[tid]=__floats2half2_rn(v0*inv*sf.x,v1*inv*sf.y);
}

__global__ void rmsnorm_half2(const half*input,const half*norm,half*output,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;float2 vf=__half22float2(reinterpret_cast<const half2*>(input+row*kWidth)[tid]);float square=warp_sum(vf.x*vf.x+vf.y*vf.y);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();if(warp==0){float total=lane<blockDim.x/32?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);float2 sf=__half22float2(reinterpret_cast<const half2*>(norm)[tid]);reinterpret_cast<half2*>(output+row*kWidth)[tid]=__floats2half2_rn(vf.x*inv*sf.x,vf.y*inv*sf.y);
}

__global__ void rmsnorm_add_half4(const half*input,const half*embedding,const half*norm,half*output,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;const half2* x=reinterpret_cast<const half2*>(input+row*kWidth)+2*tid;const half2* e=reinterpret_cast<const half2*>(embedding)+2*tid;float2 x0=__half22float2(x[0]),x1=__half22float2(x[1]),e0=__half22float2(e[0]),e1=__half22float2(e[1]);float v0=x0.x+e0.x,v1=x0.y+e0.y,v2=x1.x+e1.x,v3=x1.y+e1.y;
  float square=warp_sum(v0*v0+v1*v1+v2*v2+v3*v3);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();if(warp==0){float total=lane<blockDim.x/32?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);const half2* s=reinterpret_cast<const half2*>(norm)+2*tid;float2 s0=__half22float2(s[0]),s1=__half22float2(s[1]);half2* y=reinterpret_cast<half2*>(output+row*kWidth)+2*tid;y[0]=__floats2half2_rn(v0*inv*s0.x,v1*inv*s0.y);y[1]=__floats2half2_rn(v2*inv*s1.x,v3*inv*s1.y);
}

__global__ void rmsnorm_add_generic256(const half*input,const half*embedding,const half*norm,half*output,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;float square=0.f;
  for(int col=tid;col<kWidth;col+=256){float v=__half2float(input[row*kWidth+col])+__half2float(embedding[col]);square+=v*v;}
  square=warp_sum(square);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();
  if(warp==0){float total=lane<8?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);
  for(int col=tid;col<kWidth;col+=256){float v=__half2float(input[row*kWidth+col])+__half2float(embedding[col]);output[row*kWidth+col]=__float2half_rn(v*inv*__half2float(norm[col]));}
}

__global__ void rmsnorm_generic256(const half*input,const half*norm,half*output,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;float square=0.f;for(int col=tid;col<kWidth;col+=256){float v=__half2float(input[row*kWidth+col]);square+=v*v;}
  square=warp_sum(square);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();if(warp==0){float total=lane<8?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);
  for(int col=tid;col<kWidth;col+=256){float v=__half2float(input[row*kWidth+col]);output[row*kWidth+col]=__float2half_rn(v*inv*__half2float(norm[col]));}
}

constexpr int kQkvWidth=kWidth+2*kHeadDim;
constexpr int kFusedQkvAttnSharedBytes=(64*kQkvWidth+64*64+64*kHeadDim+16*kWidth)*int(sizeof(half));
#if CELL57_ATTN_DEBUG
__device__ float g_attn_debug[4];
#endif

// One parent per CTA: project QKV with SM75 WMMA into shared memory, then
// consume it immediately for causal GQA. No QKV tensor is written to HBM.
__global__ void fused_qkv_causal_gqa57_wmma(const half*normalized,const half*qkv_weight,half*context){
  using namespace nvcuda;
  constexpr int PaddedTokens=64;
  extern __shared__ half storage[];
  half* projected=storage;
  half* score_prob=projected+PaddedTokens*kQkvWidth;
  half* pv=score_prob+PaddedTokens*PaddedTokens;
  half* tail_x=pv+PaddedTokens*kHeadDim;
  const int parent=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  if(parent>=kParents)return;
  const half*input=normalized+parent*kTokens*kWidth;
  for(int i=tid;i<16*kWidth;i+=blockDim.x){int row=i/kWidth,col=i%kWidth;tail_x[i]=row<kTokens-48?input[(48+row)*kWidth+col]:__float2half(0.f);}
  __syncthreads();
  constexpr int OutputTiles=kQkvWidth/16;
  for(int tile=warp;tile<4*OutputTiles;tile+=8){
    int tm=tile/OutputTiles,tn=tile%OutputTiles;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
    wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);
    for(int kk=0;kk<kWidth/16;++kk){
      const half*ap=tm<3?input+tm*16*kWidth+kk*16:tail_x+kk*16;
      wmma::load_matrix_sync(a,ap,kWidth);
      wmma::load_matrix_sync(b,qkv_weight+tn*16*kWidth+kk*16,kWidth);
      wmma::mma_sync(c,a,b,c);
    }
    wmma::store_matrix_sync(projected+tm*16*kQkvWidth+tn*16,c,kQkvWidth,wmma::mem_row_major);
  }
  __syncthreads();
  for(int head=0;head<kHeads;++head){
    constexpr int CausalTiles=10;constexpr int causal_tile[CausalTiles]={0,4,5,8,9,10,12,13,14,15};
    for(int tile_index=warp;tile_index<CausalTiles;tile_index+=8){
      int tile=causal_tile[tile_index],tm=tile>>2,tn=tile&3;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
      wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);
      for(int kk=0;kk<2;++kk){wmma::load_matrix_sync(a,projected+tm*16*kQkvWidth+head*kHeadDim+kk*16,kQkvWidth);wmma::load_matrix_sync(b,projected+tn*16*kQkvWidth+kWidth+kk*16,kQkvWidth);wmma::mma_sync(c,a,b,c);}
      for(int i=0;i<c.num_elements;++i)c.x[i]*=0.1767766952966369f;
      wmma::store_matrix_sync(score_prob+tm*16*PaddedTokens+tn*16,c,PaddedTokens,wmma::mem_row_major);
    }
    __syncthreads();
    for(int query=warp;query<PaddedTokens;query+=8){
      float x0=(query<kTokens&&lane<=query)?__half2float(score_prob[query*PaddedTokens+lane]):-3.4e38f;
      float x1=(query<kTokens&&lane+32<=query)?__half2float(score_prob[query*PaddedTokens+lane+32]):-3.4e38f;
      float maximum=fmaxf(x0,x1);for(int offset=16;offset;offset>>=1)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,offset));maximum=__shfl_sync(0xffffffff,maximum,0);
      float p0=x0<-1e30f?0.f:__expf(x0-maximum),p1=x1<-1e30f?0.f:__expf(x1-maximum),denominator=warp_sum(p0+p1);
      score_prob[query*PaddedTokens+lane]=__float2half_rn(p0/denominator);score_prob[query*PaddedTokens+lane+32]=__float2half_rn(p1/denominator);
    }
    __syncthreads();
    {int tm=warp>>1,tn=warp&1;wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major>b;wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);for(int kk=0;kk<4;++kk){wmma::load_matrix_sync(a,score_prob+tm*16*PaddedTokens+kk*16,PaddedTokens);wmma::load_matrix_sync(b,projected+kk*16*kQkvWidth+kWidth+kHeadDim+tn*16,kQkvWidth);wmma::mma_sync(c,a,b,c);}wmma::store_matrix_sync(pv+tm*16*kHeadDim+tn*16,c,kHeadDim,wmma::mem_row_major);}
    __syncthreads();
    for(int i=tid;i<kTokens*kHeadDim;i+=blockDim.x){int token=i/kHeadDim,dim=i%kHeadDim;context[(parent*kTokens+token)*kWidth+head*kHeadDim+dim]=pv[i];}
    __syncthreads();
  }
}
__global__ void causal_gqa57(const half*qkv,half*context){
  // One CTA owns a complete parent.  Its eight warps map one-to-one to the
  // eight query heads, so K/V are consumed by all heads without paying for
  // eight separate CTA dispatches.  Softmax and the partial PV result never
  // leave registers.
  int parent=blockIdx.x;if(parent>=kParents)return;int head=threadIdx.x>>5,lane=threadIdx.x&31;
  const half*base=qkv+parent*kTokens*kQkvWidth;
  for(int query=0;query<kTokens;++query){
    float maximum=-3.4e38f,denominator=0.f,result=0.f;
    for(int key=0;key<=query;++key){
      float dot=__half2float(base[query*kQkvWidth+head*kHeadDim+lane])*__half2float(base[key*kQkvWidth+kWidth+lane]);
      dot=warp_sum(dot);float alpha=0.f,beta=0.f;
      if(lane==0){float score=dot*0.1767766952966369f,new_max=fmaxf(maximum,score);alpha=maximum<-1e30f?0.f:__expf(maximum-new_max);beta=__expf(score-new_max);denominator=denominator*alpha+beta;maximum=new_max;}
      alpha=__shfl_sync(0xffffffff,alpha,0);beta=__shfl_sync(0xffffffff,beta,0);
      result=result*alpha+beta*__half2float(base[key*kQkvWidth+kWidth+kHeadDim+lane]);
    }
    denominator=__shfl_sync(0xffffffff,denominator,0);result/=denominator;
    context[(parent*kTokens+query)*kWidth+head*kHeadDim+lane]=__float2half_rn(result);
  }
}

__global__ void causal_gqa57_wmma(const half*qkv,half*context){
  using namespace nvcuda;
  constexpr int PaddedTokens=64;
  __shared__ half sq[PaddedTokens*kHeadDim];
  __shared__ half sk[PaddedTokens*kHeadDim];
  __shared__ half sv[PaddedTokens*kHeadDim];
  __shared__ half pv[PaddedTokens*kHeadDim];
  __shared__ half score_prob[PaddedTokens*PaddedTokens];
  const int parent=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  if(parent>=kParents)return;
  const half*base=qkv+parent*kTokens*kQkvWidth;
  for(int i=tid;i<PaddedTokens*kHeadDim;i+=blockDim.x){
    int token=i/kHeadDim,dim=i%kHeadDim;
    sk[i]=token<kTokens?base[token*kQkvWidth+kWidth+dim]:__float2half(0.f);
    sv[i]=token<kTokens?base[token*kQkvWidth+kWidth+kHeadDim+dim]:__float2half(0.f);
  }
  for(int head=0;head<kHeads;++head){
    for(int i=tid;i<PaddedTokens*kHeadDim;i+=blockDim.x){
      int token=i/kHeadDim,dim=i%kHeadDim;
      sq[i]=token<kTokens?base[token*kQkvWidth+head*kHeadDim+dim]:__float2half(0.f);
    }
    __syncthreads();
    // Only the ten 16x16 tiles intersecting the causal lower triangle are
    // useful. The six strictly upper-triangular tiles are never materialized.
    constexpr int CausalTiles=10;
    constexpr int causal_tile[CausalTiles]={0,4,5,8,9,10,12,13,14,15};
    for(int tile_index=warp;tile_index<CausalTiles;tile_index+=8){
      int tile=causal_tile[tile_index],tm=tile>>2,tn=tile&3;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
      wmma::fragment<wmma::accumulator,16,16,16,half> c;
      wmma::fill_fragment(c,0.f);
      for(int kk=0;kk<2;++kk){
        wmma::load_matrix_sync(a,sq+tm*16*kHeadDim+kk*16,kHeadDim);
        wmma::load_matrix_sync(b,sk+tn*16*kHeadDim+kk*16,kHeadDim);
        wmma::mma_sync(c,a,b,c);
      }
      for(int i=0;i<c.num_elements;++i)c.x[i]*=0.1767766952966369f;
      wmma::store_matrix_sync(score_prob+tm*16*PaddedTokens+tn*16,c,PaddedTokens,wmma::mem_row_major);
    }
    __syncthreads();
    for(int query=warp;query<PaddedTokens;query+=8){
      float x0=(query<kTokens&&lane<=query)?__half2float(score_prob[query*PaddedTokens+lane]):-3.4e38f;
      float x1=(query<kTokens&&lane+32<=query)?__half2float(score_prob[query*PaddedTokens+lane+32]):-3.4e38f;
      float maximum=fmaxf(x0,x1);
      for(int offset=16;offset;offset>>=1)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,offset));
      maximum=__shfl_sync(0xffffffff,maximum,0);
      float p0=x0<-1e30f?0.f:__expf(x0-maximum),p1=x1<-1e30f?0.f:__expf(x1-maximum);
      float denominator=warp_sum(p0+p1);
      score_prob[query*PaddedTokens+lane]=__float2half_rn(p0/denominator);
      score_prob[query*PaddedTokens+lane+32]=__float2half_rn(p1/denominator);
    }
    __syncthreads();
    {
      int tm=warp>>1,tn=warp&1;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
      wmma::fragment<wmma::accumulator,16,16,16,half> c;
      wmma::fill_fragment(c,0.f);
      for(int kk=0;kk<4;++kk){
        wmma::load_matrix_sync(a,score_prob+tm*16*PaddedTokens+kk*16,PaddedTokens);
        wmma::load_matrix_sync(b,sv+kk*16*kHeadDim+tn*16,kHeadDim);
        wmma::mma_sync(c,a,b,c);
      }
      wmma::store_matrix_sync(pv+tm*16*kHeadDim+tn*16,c,kHeadDim,wmma::mem_row_major);
    }
    __syncthreads();
#if CELL57_ATTN_DEBUG
    if(parent==0&&head==0&&tid==0){g_attn_debug[0]=__half2float(score_prob[0]);g_attn_debug[1]=__half2float(sv[1]);g_attn_debug[2]=__half2float(pv[1]);g_attn_debug[3]=__half2float(pv[0]);}
#endif
    // Never store the padded 64-row WMMA tile directly into the packed
    // 57-row parent output: rows 57..63 would race with the next parent's CTA.
    for(int i=tid;i<kTokens*kHeadDim;i+=blockDim.x){
      int token=i/kHeadDim,dim=i%kHeadDim;
      context[(parent*kTokens+token)*kWidth+head*kHeadDim+dim]=pv[i];
    }
    __syncthreads();
  }
}

// Two independent four-warp groups evaluate two query heads concurrently while
// sharing the single K/V head.  Any even query-head count is supported; this
// preserves the exact causal result and halves sequential head passes.
template<int Groups>
__global__ void causal_gqa57_wmma_head_groups(const half*qkv,half*context){
  using namespace nvcuda;
  constexpr int PaddedTokens=64,WarpsPerGroup=4;
  static_assert(Groups==2||Groups==4,"supported attention group counts are 2 and 4");
  __shared__ half sk[PaddedTokens*kHeadDim];
  __shared__ half sv[PaddedTokens*kHeadDim];
  __shared__ half score_prob[Groups][PaddedTokens*PaddedTokens];
  __shared__ half tail_pv[Groups][2][16*16];
  const int parent=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  const int group=warp/WarpsPerGroup,group_warp=warp%WarpsPerGroup;
  if(parent>=kParents)return;
  const half*base=qkv+parent*kTokens*kQkvWidth;
  for(int i=tid;i<PaddedTokens*kHeadDim;i+=blockDim.x){
    int token=i/kHeadDim,dim=i%kHeadDim;
    sk[i]=token<kTokens?base[token*kQkvWidth+kWidth+dim]:__float2half(0.f);
    sv[i]=token<kTokens?base[token*kQkvWidth+kWidth+kHeadDim+dim]:__float2half(0.f);
  }
  for(int head_base=0;head_base<kHeads;head_base+=Groups){
    const int head=head_base+group;
    __syncthreads();
    constexpr int CausalTiles=10;
    constexpr int causal_tile[CausalTiles]={0,4,5,8,9,10,12,13,14,15};
    for(int tile_index=group_warp;tile_index<CausalTiles;tile_index+=WarpsPerGroup){
      int tile=causal_tile[tile_index],tm=tile>>2,tn=tile&3;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
      wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);
      for(int kk=0;kk<2;++kk){wmma::load_matrix_sync(a,base+tm*16*kQkvWidth+head*kHeadDim+kk*16,kQkvWidth);wmma::load_matrix_sync(b,sk+tn*16*kHeadDim+kk*16,kHeadDim);wmma::mma_sync(c,a,b,c);}
      for(int i=0;i<c.num_elements;++i)c.x[i]*=0.1767766952966369f;
      wmma::store_matrix_sync(score_prob[group]+tm*16*PaddedTokens+tn*16,c,PaddedTokens,wmma::mem_row_major);
    }
    __syncthreads();
    for(int query=group_warp;query<PaddedTokens;query+=WarpsPerGroup){
      float x0=(query<kTokens&&lane<=query)?__half2float(score_prob[group][query*PaddedTokens+lane]):-3.4e38f;
      float x1=(query<kTokens&&lane+32<=query)?__half2float(score_prob[group][query*PaddedTokens+lane+32]):-3.4e38f;
      float maximum=fmaxf(x0,x1);for(int offset=16;offset;offset>>=1)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,offset));maximum=__shfl_sync(0xffffffff,maximum,0);
      float p0=x0<-1e30f?0.f:__expf(x0-maximum),p1=x1<-1e30f?0.f:__expf(x1-maximum);float denominator=warp_sum(p0+p1);
      score_prob[group][query*PaddedTokens+lane]=__float2half_rn(p0/denominator);score_prob[group][query*PaddedTokens+lane+32]=__float2half_rn(p1/denominator);
    }
    __syncthreads();
    for(int tile=group_warp;tile<8;tile+=WarpsPerGroup){
      int tm=tile>>1,tn=tile&1;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major>b;
      wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);
      for(int kk=0;kk<4;++kk){wmma::load_matrix_sync(a,score_prob[group]+tm*16*PaddedTokens+kk*16,PaddedTokens);wmma::load_matrix_sync(b,sv+kk*16*kHeadDim+tn*16,kHeadDim);wmma::mma_sync(c,a,b,c);}
      if(tm<3){
        wmma::store_matrix_sync(context+(parent*kTokens+tm*16)*kWidth+head*kHeadDim+tn*16,c,kWidth,wmma::mem_row_major);
      }else{
        wmma::store_matrix_sync(tail_pv[group][tn],c,16,wmma::mem_row_major);
        __syncwarp();
        for(int i=lane;i<(kTokens-48)*16;i+=32){
          int row=i/16,col=i%16;
          context[(parent*kTokens+48+row)*kWidth+head*kHeadDim+tn*16+col]=tail_pv[group][tn][i];
        }
      }
    }
    __syncthreads();
  }
}

// One CTA owns one (parent, query-head).  Re-reading the single K/V head is
// cheap at 57x32, while the 20 KiB footprint permits three resident CTAs per
// T4 SM and exposes four times more independent attention work.
__global__ void causal_gqa57_wmma_parent_head(const half*qkv,half*context){
  using namespace nvcuda;
  constexpr int PaddedTokens=64;
  __shared__ half sq[PaddedTokens*kHeadDim],sk[PaddedTokens*kHeadDim];
  __shared__ half sv[PaddedTokens*kHeadDim],pv[PaddedTokens*kHeadDim];
  __shared__ half score_prob[PaddedTokens*PaddedTokens];
  const int parent_head=blockIdx.x,parent=parent_head/kHeads,head=parent_head%kHeads;
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  if(parent>=kParents)return;
  const half*base=qkv+parent*kTokens*kQkvWidth;
  for(int i=tid;i<PaddedTokens*kHeadDim;i+=blockDim.x){int token=i/kHeadDim,dim=i%kHeadDim;sq[i]=token<kTokens?base[token*kQkvWidth+head*kHeadDim+dim]:__float2half(0.f);sk[i]=token<kTokens?base[token*kQkvWidth+kWidth+dim]:__float2half(0.f);sv[i]=token<kTokens?base[token*kQkvWidth+kWidth+kHeadDim+dim]:__float2half(0.f);}
  __syncthreads();
  constexpr int CausalTiles=10;constexpr int causal_tile[CausalTiles]={0,4,5,8,9,10,12,13,14,15};
  for(int tile_index=warp;tile_index<CausalTiles;tile_index+=8){int tile=causal_tile[tile_index],tm=tile>>2,tn=tile&3;wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);for(int kk=0;kk<2;++kk){wmma::load_matrix_sync(a,sq+tm*16*kHeadDim+kk*16,kHeadDim);wmma::load_matrix_sync(b,sk+tn*16*kHeadDim+kk*16,kHeadDim);wmma::mma_sync(c,a,b,c);}for(int i=0;i<c.num_elements;++i)c.x[i]*=0.1767766952966369f;wmma::store_matrix_sync(score_prob+tm*16*PaddedTokens+tn*16,c,PaddedTokens,wmma::mem_row_major);}
  __syncthreads();
  for(int query=warp;query<PaddedTokens;query+=8){float x0=(query<kTokens&&lane<=query)?__half2float(score_prob[query*PaddedTokens+lane]):-3.4e38f,x1=(query<kTokens&&lane+32<=query)?__half2float(score_prob[query*PaddedTokens+lane+32]):-3.4e38f;float maximum=fmaxf(x0,x1);for(int offset=16;offset;offset>>=1)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,offset));maximum=__shfl_sync(0xffffffff,maximum,0);float p0=x0<-1e30f?0.f:__expf(x0-maximum),p1=x1<-1e30f?0.f:__expf(x1-maximum),denominator=warp_sum(p0+p1);score_prob[query*PaddedTokens+lane]=__float2half_rn(p0/denominator);score_prob[query*PaddedTokens+lane+32]=__float2half_rn(p1/denominator);}
  __syncthreads();
  {int tm=warp>>1,tn=warp&1;wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major>b;wmma::fragment<wmma::accumulator,16,16,16,half>c;wmma::fill_fragment(c,0.f);for(int kk=0;kk<4;++kk){wmma::load_matrix_sync(a,score_prob+tm*16*PaddedTokens+kk*16,PaddedTokens);wmma::load_matrix_sync(b,sv+kk*16*kHeadDim+tn*16,kHeadDim);wmma::mma_sync(c,a,b,c);}wmma::store_matrix_sync(pv+tm*16*kHeadDim+tn*16,c,kHeadDim,wmma::mem_row_major);}
  __syncthreads();
  for(int i=tid;i<kTokens*kHeadDim;i+=blockDim.x){int token=i/kHeadDim,dim=i%kHeadDim;context[(parent*kTokens+token)*kWidth+head*kHeadDim+dim]=pv[i];}
}

__global__ void residual_rmsnorm(const half*hidden,const half*update,const half*norm,half*normalized,half*residual,float gate,int rows){
  int row=blockIdx.x;if(row>=rows)return;int column=threadIdx.x;float value=column<kWidth?__half2float(hidden[row*kWidth+column])+gate*__half2float(update[row*kWidth+column]):0.f;
  if(column<kWidth)residual[row*kWidth+column]=__float2half_rn(value);float square=warp_sum(value*value);
  __shared__ float sums[16];int lane=column&31,warp=column>>5;if(lane==0)sums[warp]=square;__syncthreads();if(warp==0){float total=lane<blockDim.x/32?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();
  if(column<kWidth)normalized[row*kWidth+column]=__float2half_rn(value*rsqrtf(sums[0]/kWidth+1e-5f)*__half2float(norm[column]));
}

__global__ void residual_rmsnorm_half2(const half*hidden,const half*update,const half*norm,half*normalized,half*residual,float gate,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;half2 h=reinterpret_cast<const half2*>(hidden+row*kWidth)[tid],u=reinterpret_cast<const half2*>(update+row*kWidth)[tid];float2 hf=__half22float2(h),uf=__half22float2(u);float v0=hf.x+gate*uf.x,v1=hf.y+gate*uf.y;
  reinterpret_cast<half2*>(residual+row*kWidth)[tid]=__floats2half2_rn(v0,v1);float square=warp_sum(v0*v0+v1*v1);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();
  if(warp==0){float total=lane<blockDim.x/32?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);float2 sf=__half22float2(reinterpret_cast<const half2*>(norm)[tid]);
  reinterpret_cast<half2*>(normalized+row*kWidth)[tid]=__floats2half2_rn(v0*inv*sf.x,v1*inv*sf.y);
}

__global__ void residual_rmsnorm_half4(const half*hidden,const half*update,const half*norm,half*normalized,half*residual,float gate,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;const half2* h=reinterpret_cast<const half2*>(hidden+row*kWidth)+2*tid;const half2* u=reinterpret_cast<const half2*>(update+row*kWidth)+2*tid;float2 h0=__half22float2(h[0]),h1=__half22float2(h[1]),u0=__half22float2(u[0]),u1=__half22float2(u[1]);float v0=h0.x+gate*u0.x,v1=h0.y+gate*u0.y,v2=h1.x+gate*u1.x,v3=h1.y+gate*u1.y;half2* r=reinterpret_cast<half2*>(residual+row*kWidth)+2*tid;r[0]=__floats2half2_rn(v0,v1);r[1]=__floats2half2_rn(v2,v3);
  float square=warp_sum(v0*v0+v1*v1+v2*v2+v3*v3);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();if(warp==0){float total=lane<blockDim.x/32?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);const half2* s=reinterpret_cast<const half2*>(norm)+2*tid;float2 s0=__half22float2(s[0]),s1=__half22float2(s[1]);half2* y=reinterpret_cast<half2*>(normalized+row*kWidth)+2*tid;y[0]=__floats2half2_rn(v0*inv*s0.x,v1*inv*s0.y);y[1]=__floats2half2_rn(v2*inv*s1.x,v3*inv*s1.y);
}

__global__ void residual_rmsnorm_generic256(const half*hidden,const half*update,const half*norm,half*normalized,half*residual,float gate,int rows){
  int row=blockIdx.x,tid=threadIdx.x;if(row>=rows)return;float square=0.f;for(int col=tid;col<kWidth;col+=256){float v=__half2float(hidden[row*kWidth+col])+gate*__half2float(update[row*kWidth+col]);residual[row*kWidth+col]=__float2half_rn(v);square+=v*v;}
  square=warp_sum(square);__shared__ float sums[8];int lane=tid&31,warp=tid>>5;if(lane==0)sums[warp]=square;__syncthreads();if(warp==0){float total=lane<8?sums[lane]:0.f;total=warp_sum(total);if(lane==0)sums[0]=total;}__syncthreads();float inv=rsqrtf(sums[0]/kWidth+1e-5f);
  for(int col=tid;col<kWidth;col+=256){float v=__half2float(residual[row*kWidth+col]);normalized[row*kWidth+col]=__float2half_rn(v*inv*__half2float(norm[col]));}
}

__global__ void swiglu(const half*gate_up,half*activation,int rows){
  int i=blockIdx.x*blockDim.x+threadIdx.x;int elements=rows*kFfn;if(i<elements){int row=i/kFfn,col=i%kFfn;float g=__half2float(gate_up[row*(2*kFfn)+col]);float u=__half2float(gate_up[row*(2*kFfn)+kFfn+col]);activation[i]=__float2half_rn((g/(1.f+__expf(-g)))*u);}
}

__global__ void residual_only(const half*hidden,const half*update,half*output,float gate,int elements){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<elements)output[i]=__float2half_rn(__half2float(hidden[i])+gate*__half2float(update[i]));
}

#if CELL57_WIDTH == 256
__global__ void dual_gateup_swiglu64(const half*normalized,const half*gate_up_weight,half*activation,int rows){
  using namespace nvcuda;
  constexpr int TileM=64,TileN=64;
  __shared__ half sx[TileM*kWidth];
  __shared__ float sout[TileM*TileN];
  const int row0=blockIdx.y*TileM,col0=blockIdx.x*TileN,tid=threadIdx.x,warp=tid>>5;
  for(int i=tid;i<TileM*kWidth;i+=blockDim.x){int row=row0+i/kWidth;sx[i]=row<rows?normalized[row*kWidth+i%kWidth]:__float2half(0.f);}
  __syncthreads();
  for(int tile=warp;tile<16;tile+=8){
    int tm=tile>>2,tn=tile&3;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bg,bu;
    wmma::fragment<wmma::accumulator,16,16,16,float> g,u;
    wmma::fill_fragment(g,0.f);wmma::fill_fragment(u,0.f);
    for(int kk=0;kk<kWidth/16;++kk){
      wmma::load_matrix_sync(a,sx+tm*16*kWidth+kk*16,kWidth);
      wmma::load_matrix_sync(bg,gate_up_weight+(col0+tn*16)*kWidth+kk*16,kWidth);
      wmma::load_matrix_sync(bu,gate_up_weight+(kFfn+col0+tn*16)*kWidth+kk*16,kWidth);
      wmma::mma_sync(g,a,bg,g);wmma::mma_sync(u,a,bu,u);
    }
    for(int i=0;i<g.num_elements;++i)g.x[i]=(g.x[i]/(1.f+__expf(-g.x[i])))*u.x[i];
    wmma::store_matrix_sync(sout+tm*16*TileN+tn*16,g,TileN,wmma::mem_row_major);
  }
  __syncthreads();
  for(int i=tid;i<TileM*TileN;i+=blockDim.x){int row=row0+i/TileN;if(row<rows)activation[row*kFfn+col0+i%TileN]=__float2half_rn(sout[i]);}
}

__global__ void fused_gateup_swiglu_down_residual(const half*normalized,const half*residual,
                                                   const half*gate_up_weight,const half*down_weight,
                                                   half*output,float residual_gate,int rows){
  using namespace nvcuda;
  constexpr int RowsPerCta=16,FfnTilesPerGroup=8,Warps=16;
  __shared__ half sx[RowsPerCta*kWidth];
  __shared__ float projections[2*FfnTilesPerGroup*RowsPerCta*16];
  __shared__ half activations[FfnTilesPerGroup*RowsPerCta*16];
  const int row0=blockIdx.x*RowsPerCta,tid=threadIdx.x,warp=tid>>5;
  for(int i=tid;i<RowsPerCta*kWidth;i+=blockDim.x){
    int row=row0+i/kWidth,col=i%kWidth;
    sx[i]=row<rows?normalized[row*kWidth+col]:__float2half(0.f);
  }
  __syncthreads();
  const int output_tile=warp;
  wmma::fragment<wmma::accumulator,16,16,16,float> down_acc;
  wmma::fill_fragment(down_acc,0.f);
  for(int group=0;group<kFfn/(FfnTilesPerGroup*16);++group){
    const int local_ffn_tile=warp>>1;
    const int projection=warp&1;
    const int ffn_col=(group*FfnTilesPerGroup+local_ffn_tile)*16;
    const int weight_col=projection*kFfn+ffn_col;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
    wmma::fragment<wmma::accumulator,16,16,16,float> gu_acc;
    wmma::fill_fragment(gu_acc,0.f);
    for(int kk=0;kk<kWidth/16;++kk){
      wmma::load_matrix_sync(a,sx+kk*16,kWidth);
      wmma::load_matrix_sync(b,gate_up_weight+weight_col*kWidth+kk*16,kWidth);
      wmma::mma_sync(gu_acc,a,b,gu_acc);
    }
    float*projection_out=projections+(projection*FfnTilesPerGroup+local_ffn_tile)*RowsPerCta*16;
    wmma::store_matrix_sync(projection_out,gu_acc,16,wmma::mem_row_major);
    __syncthreads();
    for(int i=tid;i<FfnTilesPerGroup*RowsPerCta*16;i+=blockDim.x){
      float g=projections[i],u=projections[FfnTilesPerGroup*RowsPerCta*16+i];
      activations[i]=__float2half_rn((g/(1.f+__expf(-g)))*u);
    }
    __syncthreads();
    for(int local=0;local<FfnTilesPerGroup;++local){
      const int global_ffn=(group*FfnTilesPerGroup+local)*16;
      wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> act;
      wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> dw;
      wmma::load_matrix_sync(act,activations+local*RowsPerCta*16,16);
      wmma::load_matrix_sync(dw,down_weight+output_tile*kFfn*16+global_ffn,kFfn);
      wmma::mma_sync(down_acc,act,dw,down_acc);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(projections+output_tile*RowsPerCta*16,down_acc,16,wmma::mem_row_major);
  __syncthreads();
  for(int i=tid;i<RowsPerCta*kWidth;i+=blockDim.x){
    int row=row0+i/kWidth;
    if(row<rows)output[row*kWidth+i%kWidth]=__float2half_rn(
      __half2float(residual[row*kWidth+i%kWidth])+residual_gate*projections[i]);
  }
}
#endif

struct Buffers{half *ping,*pong,*normed,*qkv,*context,*attn,*gate_up,*activation,*down;};
struct Weights{half *qkv,*o,*gate_up,*down,*step,*attn_norm,*mlp_norm;};

template<class G> cutlass::Status gemm(G&op,int m,int n,int k,const half*a,const half*b,half*d,cudaStream_t stream){
  auto*aa=reinterpret_cast<Element const*>(a);auto*bb=reinterpret_cast<Element const*>(b);auto*dd=reinterpret_cast<Element*>(d);
  typename G::Arguments args({m,n,k},{aa,k},{bb,k},{dd,n},{dd,n},typename Epilogue::Params(Element(1),Element(0)));
  auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess)return status;return op(args,nullptr,stream);
}

cutlass::Status gemm_swiglu(SwiGluGemm&op,int m,int n,int k,const half*a,const half*b,
                            const half*gate,half*d,cudaStream_t stream){
  auto*aa=reinterpret_cast<Element const*>(a);auto*bb=reinterpret_cast<Element const*>(b);
  auto*cc=reinterpret_cast<Element const*>(gate);auto*dd=reinterpret_cast<Element*>(d);
  SwiGluGemm::Arguments args({m,n,k},{aa,k},{bb,k},{cc,n},{dd,n},SwiGluEpilogue::Params{});
  auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess)return status;
  return op(args,nullptr,stream);
}

int invoke_cell(QkvGemm&qkv_op,OutGemm&out_op,MlpGemm&mlp_op,GateGemm&gate_op,SwiGluGemm&swiglu_op,DownGemm&down_op,const half*input,half*output,const Weights&w,int cell,cudaStream_t stream,Buffers&b,cudaEvent_t*marks=nullptr){
  const size_t qw=size_t(kWidth)*kWidth,qkvw=size_t(kWidth)*kQkvWidth,fw=size_t(kWidth)*kFfn,guw=2*fw;
#if CELL57_NORM_VARIANT == 3
  rmsnorm_add_generic256<<<kRows,256,0,stream>>>(input,w.step,w.attn_norm,b.normed,kRows);
#elif CELL57_NORM_VARIANT == 2
  rmsnorm_add_half4<<<kRows,kWidth/4,0,stream>>>(input,w.step,w.attn_norm,b.normed,kRows);
#elif CELL57_NORM_VARIANT == 1
  rmsnorm_add_half2<<<kRows,kWidth/2,0,stream>>>(input,w.step,w.attn_norm,b.normed,kRows);
#else
  rmsnorm_add<<<kRows,kWidth,0,stream>>>(input,w.step,w.attn_norm,b.normed,kRows);
#endif
 #if CELL57_FUSED_QKV_ATTN
  fused_qkv_causal_gqa57_wmma<<<kParents,256,kFusedQkvAttnSharedBytes,stream>>>(b.normed,w.qkv+cell*qkvw,b.context);
  if(marks){CUDA_CHECK(cudaEventRecord(marks[0],stream));CUDA_CHECK(cudaEventRecord(marks[1],stream));}
 #else
  CUTLASS_CHECK(gemm(qkv_op,kRows,kQkvWidth,kWidth,b.normed,w.qkv+cell*qkvw,b.qkv,stream));
  if(marks)CUDA_CHECK(cudaEventRecord(marks[0],stream));
#if CELL57_ATTN_VARIANT == 2
  causal_gqa57_wmma_parent_head<<<kParents*kHeads,256,0,stream>>>(b.qkv,b.context);
#elif CELL57_ATTN_VARIANT == 3
  static_assert(kHeads%4==0,"four-head-group attention requires a query-head count divisible by four");
  causal_gqa57_wmma_head_groups<4><<<kParents,512,0,stream>>>(b.qkv,b.context);
#elif CELL57_ATTN_VARIANT == 1
  static_assert(kHeads%2==0,"two-head-group attention requires an even query-head count");
  causal_gqa57_wmma_head_groups<2><<<kParents,256,0,stream>>>(b.qkv,b.context);
#else
  causal_gqa57_wmma<<<kParents,256,0,stream>>>(b.qkv,b.context);
#endif
  if(marks)CUDA_CHECK(cudaEventRecord(marks[1],stream));
 #endif
#if CELL57_FUSED_OUT_RESIDUAL
  CUTLASS_CHECK(t4chain::cutlass_down_residual(out_op,kRows,kWidth,kWidth,b.context,w.o+cell*qw,input,b.pong,.5f,stream));
#if CELL57_NORM_VARIANT == 3
  rmsnorm_generic256<<<kRows,256,0,stream>>>(b.pong,w.mlp_norm,b.normed,kRows);
#else
  rmsnorm_half2<<<kRows,kWidth/2,0,stream>>>(b.pong,w.mlp_norm,b.normed,kRows);
#endif
#else
  CUTLASS_CHECK(gemm(out_op,kRows,kWidth,kWidth,b.context,w.o+cell*qw,b.attn,stream));
#if CELL57_NORM_VARIANT == 3
  residual_rmsnorm_generic256<<<kRows,256,0,stream>>>(input,b.attn,w.mlp_norm,b.normed,b.pong,.5f,kRows);
#elif CELL57_NORM_VARIANT == 2
  residual_rmsnorm_half4<<<kRows,kWidth/4,0,stream>>>(input,b.attn,w.mlp_norm,b.normed,b.pong,.5f,kRows);
#elif CELL57_NORM_VARIANT == 1
  residual_rmsnorm_half2<<<kRows,kWidth/2,0,stream>>>(input,b.attn,w.mlp_norm,b.normed,b.pong,.5f,kRows);
#else
  residual_rmsnorm<<<kRows,kWidth,0,stream>>>(input,b.attn,w.mlp_norm,b.normed,b.pong,.5f,kRows);
#endif
#endif
  if(marks)CUDA_CHECK(cudaEventRecord(marks[2],stream));
#if CELL57_RECOMPUTE_MLP
  CUDA_CHECK(t4chain::launch_recompute_mlp_sm75(b.normed,b.pong,w.gate_up+cell*guw,w.down+cell*fw,output,kRows,.5f,stream));
  if(marks){CUDA_CHECK(cudaEventRecord(marks[3],stream));CUDA_CHECK(cudaEventRecord(marks[4],stream));CUDA_CHECK(cudaEventRecord(marks[5],stream));}
#elif CELL57_FUSED_MLP
  fused_gateup_swiglu_down_residual<<<(kRows+15)/16,512,0,stream>>>(b.normed,b.pong,w.gate_up+cell*guw,w.down+cell*fw,output,.5f,kRows);
  if(marks){CUDA_CHECK(cudaEventRecord(marks[3],stream));CUDA_CHECK(cudaEventRecord(marks[4],stream));CUDA_CHECK(cudaEventRecord(marks[5],stream));}
#else
#if CELL57_DUAL_GATEUP
  dual_gateup_swiglu64<<<dim3(kFfn/64,(kRows+63)/64),256,0,stream>>>(b.normed,w.gate_up+cell*guw,b.activation,kRows);
  if(marks){CUDA_CHECK(cudaEventRecord(marks[3],stream));CUDA_CHECK(cudaEventRecord(marks[4],stream));}
#else
#if CELL57_SPLIT_SWIGLU
  CUTLASS_CHECK(gemm(gate_op,kRows,kFfn,kWidth,b.normed,w.gate_up+cell*guw,b.gate_up,stream));
  if(marks)CUDA_CHECK(cudaEventRecord(marks[3],stream));
  CUTLASS_CHECK(gemm_swiglu(swiglu_op,kRows,kFfn,kWidth,b.normed,w.gate_up+cell*guw+fw,b.gate_up,b.activation,stream));
  if(marks)CUDA_CHECK(cudaEventRecord(marks[4],stream));
#else
  CUTLASS_CHECK(gemm(mlp_op,kRows,2*kFfn,kWidth,b.normed,w.gate_up+cell*guw,b.gate_up,stream));
  if(marks)CUDA_CHECK(cudaEventRecord(marks[3],stream));
  swiglu<<<(kRows*kFfn+255)/256,256,0,stream>>>(b.gate_up,b.activation,kRows);
  if(marks)CUDA_CHECK(cudaEventRecord(marks[4],stream));
#endif
#endif
  CUTLASS_CHECK(t4chain::cutlass_down_residual(down_op,kRows,kWidth,kFfn,b.activation,w.down+cell*fw,b.pong,output,.5f,stream));
  if(marks)CUDA_CHECK(cudaEventRecord(marks[5],stream));
#endif
  return 0;
}
}

int main(){
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));QkvGemm qkv_op;OutGemm out_op;MlpGemm mlp_op;GateGemm gate_op;SwiGluGemm swiglu_op;DownGemm down_op;Buffers b{};Weights w{};
  std::printf("cell57_config width=%d ffn=%d heads=%d qkv_width=%d physical_cells=%d repeats=%d\n",kWidth,kFfn,kHeads,kQkvWidth,kSharedCells,kBaseRepeats);
  if constexpr(kFusedQkvAttnSharedBytes<=64*1024)CUDA_CHECK(cudaFuncSetAttribute(fused_qkv_causal_gqa57_wmma,cudaFuncAttributeMaxDynamicSharedMemorySize,kFusedQkvAttnSharedBytes));
  auto alloc_half=[](half**p,size_t n){return cudaMalloc(p,n*sizeof(half));};
  const size_t hidden=size_t(kRows)*kWidth,qkv=size_t(kRows)*kQkvWidth,wide=size_t(kRows)*kFfn,gate_up=2*wide;
  CUDA_CHECK(alloc_half(&b.ping,hidden));CUDA_CHECK(alloc_half(&b.pong,hidden));CUDA_CHECK(alloc_half(&b.normed,hidden));CUDA_CHECK(alloc_half(&b.qkv,qkv));CUDA_CHECK(alloc_half(&b.context,hidden));CUDA_CHECK(alloc_half(&b.attn,hidden));CUDA_CHECK(alloc_half(&b.gate_up,gate_up));CUDA_CHECK(alloc_half(&b.activation,wide));CUDA_CHECK(alloc_half(&b.down,hidden));
  CUDA_CHECK(alloc_half(&w.qkv,size_t(kCalls)*kWidth*kQkvWidth));CUDA_CHECK(alloc_half(&w.o,size_t(kCalls)*kWidth*kWidth));CUDA_CHECK(alloc_half(&w.gate_up,size_t(kCalls)*kWidth*(2*kFfn)));CUDA_CHECK(alloc_half(&w.down,size_t(kCalls)*kWidth*kFfn));CUDA_CHECK(alloc_half(&w.step,kWidth));CUDA_CHECK(alloc_half(&w.attn_norm,kWidth));CUDA_CHECK(alloc_half(&w.mlp_norm,kWidth));
  CUDA_CHECK(cudaMemset(b.ping,0,hidden*2));CUDA_CHECK(cudaMemset(w.qkv,0,size_t(kCalls)*kWidth*kQkvWidth*2));CUDA_CHECK(cudaMemset(w.o,0,size_t(kCalls)*kWidth*kWidth*2));CUDA_CHECK(cudaMemset(w.gate_up,0,size_t(kCalls)*kWidth*(2*kFfn)*2));CUDA_CHECK(cudaMemset(w.down,0,size_t(kCalls)*kWidth*kFfn*2));CUDA_CHECK(cudaMemset(w.step,0,kWidth*2));
  std::uint16_t one=0x3c00;for(int i=0;i<kWidth;++i){CUDA_CHECK(cudaMemcpy(w.attn_norm+i,&one,2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(w.mlp_norm+i,&one,2,cudaMemcpyHostToDevice));}
  {
    std::vector<half> hx(kWidth),he(kWidth),hu(kWidth),hin(kWidth),hout(kWidth),hres(kWidth),hnormres(kWidth);for(int i=0;i<kWidth;++i){hx[i]=__float2half(float(i%17-8)/16.f);he[i]=__float2half(float(i%7-3)/64.f);hu[i]=__float2half(float(i%11-5)/32.f);}
    CUDA_CHECK(cudaMemcpy(b.ping,hx.data(),kWidth*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(w.step,he.data(),kWidth*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(b.attn,hu.data(),kWidth*2,cudaMemcpyHostToDevice));
#if CELL57_NORM_VARIANT == 3
    rmsnorm_add_generic256<<<1,256,0,stream>>>(b.ping,w.step,w.attn_norm,b.normed,1);residual_rmsnorm_generic256<<<1,256,0,stream>>>(b.ping,b.attn,w.mlp_norm,b.context,b.pong,.5f,1);
#elif CELL57_NORM_VARIANT == 2
    rmsnorm_add_half4<<<1,kWidth/4,0,stream>>>(b.ping,w.step,w.attn_norm,b.normed,1);residual_rmsnorm_half4<<<1,kWidth/4,0,stream>>>(b.ping,b.attn,w.mlp_norm,b.context,b.pong,.5f,1);
#elif CELL57_NORM_VARIANT == 1
    rmsnorm_add_half2<<<1,kWidth/2,0,stream>>>(b.ping,w.step,w.attn_norm,b.normed,1);residual_rmsnorm_half2<<<1,kWidth/2,0,stream>>>(b.ping,b.attn,w.mlp_norm,b.context,b.pong,.5f,1);
#else
    rmsnorm_add<<<1,kWidth,0,stream>>>(b.ping,w.step,w.attn_norm,b.normed,1);residual_rmsnorm<<<1,kWidth,0,stream>>>(b.ping,b.attn,w.mlp_norm,b.context,b.pong,.5f,1);
#endif
    CUDA_CHECK(cudaMemcpyAsync(hin.data(),b.ping,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaMemcpyAsync(hout.data(),b.normed,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaMemcpyAsync(hres.data(),b.pong,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaMemcpyAsync(hnormres.data(),b.context,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    float sum0=0.f,sum1=0.f;for(int i=0;i<kWidth;++i){float a=__half2float(hx[i])+__half2float(he[i]),r=__half2float(hx[i])+.5f*__half2float(hu[i]);sum0+=a*a;sum1+=r*r;}float inv0=1.f/sqrtf(sum0/kWidth+1e-5f),inv1=1.f/sqrtf(sum1/kWidth+1e-5f),err0=0.f,err1=0.f,err2=0.f;for(int i=0;i<kWidth;++i){float a=__half2float(hx[i])+__half2float(he[i]),r=__half2float(hx[i])+.5f*__half2float(hu[i]);err0=fmaxf(err0,fabsf(__half2float(hout[i])-__half2float(__float2half_rn(a*inv0))));err1=fmaxf(err1,fabsf(__half2float(hres[i])-__half2float(__float2half_rn(r))));err2=fmaxf(err2,fabsf(__half2float(hnormres[i])-__half2float(__float2half_rn(r*inv1))));}
    std::printf("rmsnorm_add_parity max_abs_error=%.8f residual_store_parity max_abs_error=%.8f residual_rmsnorm_parity max_abs_error=%.8f\n",err0,err1,err2);if(err0>0.002f||err1>0.002f||err2>0.002f){std::fprintf(stderr,"RMSNorm parity failed input255=%.6f input_tail=%.6f i255_norm=%.6f i256_norm=%.6f i255_res=%.6f i256_res=%.6f tail_res=%.6f expected_tail=%.6f\n",__half2float(hin[255]),__half2float(hin[kWidth-1]),__half2float(hout[255]),__half2float(hout[256]),__half2float(hres[255]),__half2float(hres[256]),__half2float(hres[kWidth-1]),__half2float(hx[kWidth-1])+.5f*__half2float(hu[kWidth-1]));return 7;}CUDA_CHECK(cudaMemset(b.ping,0,hidden*2));CUDA_CHECK(cudaMemset(w.step,0,kWidth*2));
  }
  {
    std::vector<half> hh(kWidth),hc(kWidth),hwo(size_t(kWidth)*kWidth),base_res(kWidth),base_norm(kWidth),fused_res(kWidth),fused_norm(kWidth);for(int i=0;i<kWidth;++i){hh[i]=__float2half(float(i%13-6)/32.f);hc[i]=__float2half(float(i%9-4)/32.f);}for(size_t i=0;i<hwo.size();++i)hwo[i]=__float2half(float(int(i%11)-5)/256.f);
    CUDA_CHECK(cudaMemcpy(b.ping,hh.data(),kWidth*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(b.context,hc.data(),kWidth*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(w.o,hwo.data(),hwo.size()*2,cudaMemcpyHostToDevice));CUTLASS_CHECK(gemm(out_op,1,kWidth,kWidth,b.context,w.o,b.attn,stream));
#if CELL57_NORM_VARIANT == 3
    residual_rmsnorm_generic256<<<1,256,0,stream>>>(b.ping,b.attn,w.mlp_norm,b.normed,b.pong,.5f,1);
#else
    residual_rmsnorm_half2<<<1,kWidth/2,0,stream>>>(b.ping,b.attn,w.mlp_norm,b.normed,b.pong,.5f,1);
#endif
    CUDA_CHECK(cudaMemcpyAsync(base_res.data(),b.pong,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaMemcpyAsync(base_norm.data(),b.normed,kWidth*2,cudaMemcpyDeviceToHost,stream));
    CUTLASS_CHECK(t4chain::cutlass_down_residual(out_op,1,kWidth,kWidth,b.context,w.o,b.ping,b.down,.5f,stream));
#if CELL57_NORM_VARIANT == 3
    rmsnorm_generic256<<<1,256,0,stream>>>(b.down,w.mlp_norm,b.qkv,1);
#else
    rmsnorm_half2<<<1,kWidth/2,0,stream>>>(b.down,w.mlp_norm,b.qkv,1);
#endif
    CUDA_CHECK(cudaMemcpyAsync(fused_res.data(),b.down,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaMemcpyAsync(fused_norm.data(),b.qkv,kWidth*2,cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaStreamSynchronize(stream));float er=0.f,en=0.f;for(int i=0;i<kWidth;++i){er=fmaxf(er,fabsf(__half2float(base_res[i])-__half2float(fused_res[i])));en=fmaxf(en,fabsf(__half2float(base_norm[i])-__half2float(fused_norm[i])));}std::printf("fused_out_residual_parity residual_max_abs_error=%.8f norm_max_abs_error=%.8f\n",er,en);if(er>0.002f||en>0.002f){std::fprintf(stderr,"fused Out residual parity failed\n");return 8;}CUDA_CHECK(cudaMemset(w.o,0,size_t(kCalls)*kWidth*kWidth*2));CUDA_CHECK(cudaMemset(b.ping,0,hidden*2));
  }
  {
    std::vector<half> hqkv(size_t(kTokens)*kQkvWidth),hout(size_t(kTokens)*kWidth);
    for(size_t i=0;i<hqkv.size();++i)hqkv[i]=__float2half(float(int(i%29)-14)/32.f);
    CUDA_CHECK(cudaMemcpy(b.qkv,hqkv.data(),hqkv.size()*sizeof(half),cudaMemcpyHostToDevice));
#if CELL57_ATTN_VARIANT == 2
    causal_gqa57_wmma_parent_head<<<kParents*kHeads,256,0,stream>>>(b.qkv,b.context);
#elif CELL57_ATTN_VARIANT == 3
    causal_gqa57_wmma_head_groups<4><<<kParents,512,0,stream>>>(b.qkv,b.context);
#elif CELL57_ATTN_VARIANT == 1
    causal_gqa57_wmma_head_groups<2><<<kParents,256,0,stream>>>(b.qkv,b.context);
#else
    causal_gqa57_wmma<<<kParents,256,0,stream>>>(b.qkv,b.context);
#endif
    CUDA_CHECK(cudaMemcpyAsync(hout.data(),b.context,hout.size()*sizeof(half),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
#if CELL57_ATTN_DEBUG
    float debug[4];CUDA_CHECK(cudaMemcpyFromSymbol(debug,g_attn_debug,sizeof(debug)));std::printf("attn_debug score00=%.8f v01=%.8f pv01=%.8f pv00=%.8f\n",debug[0],debug[1],debug[2],debug[3]);
#endif
    float max_error=0.f,max_reference=0.f,max_actual=0.f;int max_query=-1,max_head=-1,max_dim=-1;
    for(int query=0;query<kTokens;++query)for(int head=0;head<kHeads;++head)for(int dim=0;dim<kHeadDim;++dim){
      float maximum=-3.4e38f,denominator=0.f,result=0.f;
      for(int key=0;key<=query;++key){
        float dot=0.f;for(int d=0;d<kHeadDim;++d)dot+=__half2float(hqkv[query*kQkvWidth+head*kHeadDim+d])*__half2float(hqkv[key*kQkvWidth+kWidth+d]);
        float score=dot*0.1767766952966369f,new_max=fmaxf(maximum,score),alpha=maximum<-1e30f?0.f:expf(maximum-new_max),beta=expf(score-new_max);
        denominator=denominator*alpha+beta;result=result*alpha+beta*__half2float(hqkv[key*kQkvWidth+kWidth+kHeadDim+dim]);maximum=new_max;
      }
      float reference=result/denominator,actual=__half2float(hout[query*kWidth+head*kHeadDim+dim]);float error=fabsf(reference-actual);if(error>max_error){max_error=error;max_reference=reference;max_actual=actual;max_query=query;max_head=head;max_dim=dim;}
    }
    std::printf("attention_parent_cta_parity max_abs_error=%.8f\n",max_error);
    if(max_error>0.005f){std::fprintf(stderr,"attention parity failed max_abs_error=%.8f query=%d head=%d dim=%d reference=%.8f actual=%.8f\n",max_error,max_query,max_head,max_dim,max_reference,max_actual);return 3;}
  }
  if constexpr(kFusedQkvAttnSharedBytes<=64*1024){
    std::vector<half> hx(size_t(kTokens)*kWidth),hw(size_t(kQkvWidth)*kWidth),reference(size_t(kTokens)*kWidth),actual(size_t(kTokens)*kWidth);
    for(size_t i=0;i<hx.size();++i)hx[i]=__float2half(float(int(i%17)-8)/32.f);
    for(size_t i=0;i<hw.size();++i)hw[i]=__float2half(float(int(i%13)-6)/128.f);
    CUDA_CHECK(cudaMemset(b.normed,0,hidden*sizeof(half)));CUDA_CHECK(cudaMemset(b.qkv,0,qkv*sizeof(half)));
    CUDA_CHECK(cudaMemcpy(b.normed,hx.data(),hx.size()*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(w.qkv,hw.data(),hw.size()*sizeof(half),cudaMemcpyHostToDevice));
    CUTLASS_CHECK(gemm(qkv_op,kTokens,kQkvWidth,kWidth,b.normed,w.qkv,b.qkv,stream));
    causal_gqa57_wmma_head_groups<2><<<kParents,256,0,stream>>>(b.qkv,b.context);
    CUDA_CHECK(cudaMemcpyAsync(reference.data(),b.context,reference.size()*sizeof(half),cudaMemcpyDeviceToHost,stream));
    fused_qkv_causal_gqa57_wmma<<<kParents,256,kFusedQkvAttnSharedBytes,stream>>>(b.normed,w.qkv,b.attn);
    CUDA_CHECK(cudaMemcpyAsync(actual.data(),b.attn,actual.size()*sizeof(half),cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    float error=0.f;for(size_t i=0;i<actual.size();++i)error=fmaxf(error,fabsf(__half2float(reference[i])-__half2float(actual[i])));
    std::printf("fused_qkv_attention_parity max_abs_error=%.8f shared_bytes=%d\n",error,kFusedQkvAttnSharedBytes);
    if(error>0.005f){std::fprintf(stderr,"fused QKV attention parity failed\n");return 9;}
    CUDA_CHECK(cudaMemset(b.ping,0,hidden*sizeof(half)));CUDA_CHECK(cudaMemset(b.normed,0,hidden*sizeof(half)));CUDA_CHECK(cudaMemset(w.qkv,0,size_t(kCalls)*kWidth*kQkvWidth*sizeof(half)));
  }
#if CELL57_WIDTH == 256
  {
    std::vector<half> hx(kWidth),hr(kWidth),hgu(size_t(2*kFfn)*kWidth),hd(size_t(kWidth)*kFfn),hout(kWidth);
    for(int i=0;i<kWidth;++i){hx[i]=__float2half(float(i%13-6)/32.f);hr[i]=__float2half(float(i%7-3)/32.f);}
    for(size_t i=0;i<hgu.size();++i)hgu[i]=__float2half(float(int(i%11)-5)/256.f);
    for(size_t i=0;i<hd.size();++i)hd[i]=__float2half(float(int(i%9)-4)/256.f);
    CUDA_CHECK(cudaMemset(b.normed,0,16*kWidth*sizeof(half)));CUDA_CHECK(cudaMemset(b.pong,0,16*kWidth*sizeof(half)));
    CUDA_CHECK(cudaMemcpy(b.normed,hx.data(),kWidth*sizeof(half),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.pong,hr.data(),kWidth*sizeof(half),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.gate_up,hgu.data(),hgu.size()*sizeof(half),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.down,hd.data(),hd.size()*sizeof(half),cudaMemcpyHostToDevice));
    fused_gateup_swiglu_down_residual<<<(kRows+15)/16,512,0,stream>>>(b.normed,b.pong,w.gate_up,w.down,b.ping,.5f,kRows);
    CUDA_CHECK(cudaMemcpyAsync(hout.data(),b.ping,kWidth*sizeof(half),cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> activation(kFfn);float max_error=0.f;
    for(int f=0;f<kFfn;++f){float g=0.f,u=0.f;for(int d=0;d<kWidth;++d){float x=__half2float(hx[d]);g+=x*__half2float(hgu[f*kWidth+d]);u+=x*__half2float(hgu[(kFfn+f)*kWidth+d]);}activation[f]=__float2half_rn((g/(1.f+expf(-g)))*u);}
    CUTLASS_CHECK(gemm(gate_op,1,kFfn,kWidth,b.normed,w.gate_up,b.gate_up,stream));
    CUTLASS_CHECK(gemm_swiglu(swiglu_op,1,kFfn,kWidth,b.normed,w.gate_up+size_t(kWidth)*kFfn,b.gate_up,b.activation,stream));
    std::vector<half> actual_activation(kFfn);CUDA_CHECK(cudaMemcpyAsync(actual_activation.data(),b.activation,kFfn*sizeof(half),cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    float swiglu_error=0.f;for(int f=0;f<kFfn;++f)swiglu_error=fmaxf(swiglu_error,fabsf(__half2float(activation[f])-__half2float(actual_activation[f])));
    std::printf("split_cutlass_swiglu_parity max_abs_error=%.8f\n",swiglu_error);if(swiglu_error>0.002f){std::fprintf(stderr,"split CUTLASS SwiGLU parity failed\n");return 5;}
    CUTLASS_CHECK(t4chain::cutlass_down_residual(down_op,1,kWidth,kFfn,b.activation,w.down,b.pong,b.attn,.5f,stream));
    std::vector<half> actual_down(kWidth);CUDA_CHECK(cudaMemcpyAsync(actual_down.data(),b.attn,kWidth*sizeof(half),cudaMemcpyDeviceToHost,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    float down_error=0.f;for(int d=0;d<kWidth;++d){float down=0.f;for(int f=0;f<kFfn;++f)down+=__half2float(activation[f])*__half2float(hd[d*kFfn+f]);float reference=__half2float(__float2half_rn(__half2float(hr[d])+.5f*down));down_error=fmaxf(down_error,fabsf(reference-__half2float(actual_down[d])));}
    std::printf("cutlass_down_residual_parity max_abs_error=%.8f\n",down_error);if(down_error>0.01f){std::fprintf(stderr,"CUTLASS Down residual parity failed\n");return 6;}
    for(int d=0;d<kWidth;++d){float down=0.f;for(int f=0;f<kFfn;++f)down+=__half2float(activation[f])*__half2float(hd[d*kFfn+f]);float reference=__half2float(__float2half_rn(__half2float(hr[d])+.5f*down));max_error=fmaxf(max_error,fabsf(reference-__half2float(hout[d])));}
    std::printf("fused_mlp_parity max_abs_error=%.8f\n",max_error);if(max_error>0.01f){std::fprintf(stderr,"fused MLP parity failed\n");return 4;}
    CUDA_CHECK(cudaMemset(w.gate_up,0,size_t(kCalls)*kWidth*(2*kFfn)*sizeof(half)));CUDA_CHECK(cudaMemset(w.down,0,size_t(kCalls)*kWidth*kFfn*sizeof(half)));
  }
#endif
  auto run=[&](bool shared){half*src=b.ping,*dst=b.pong;for(int call=0;call<kCalls;++call){int cell=shared?call/kBaseRepeats:call;if(invoke_cell(qkv_op,out_op,mlp_op,gate_op,swiglu_op,down_op,src,dst,w,cell,stream,b))return 2;auto*t=src;src=dst;dst=t;}return 0;};
  {
    cudaEvent_t marks[6]; for(auto &mark:marks)CUDA_CHECK(cudaEventCreate(&mark));
    CUDA_CHECK(cudaStreamSynchronize(stream)); cudaEvent_t phase_start; CUDA_CHECK(cudaEventCreate(&phase_start));
    CUDA_CHECK(cudaEventRecord(phase_start,stream)); if(invoke_cell(qkv_op,out_op,mlp_op,gate_op,swiglu_op,down_op,b.ping,b.pong,w,0,stream,b,marks))return 2;
    CUDA_CHECK(cudaEventSynchronize(marks[5])); float phase[6],previous=0.f;
    for(int i=0;i<6;++i){float cumulative=0.f;CUDA_CHECK(cudaEventElapsedTime(&cumulative,phase_start,marks[i]));phase[i]=cumulative-previous;previous=cumulative;}
    std::printf("cell57_phase_ms qkv=%.3f attention=%.3f out_norm=%.3f gateup=%.3f swiglu=%.3f down=%.3f total=%.3f\n",phase[0],phase[1],phase[2],phase[3],phase[4],phase[5],previous);
    CUDA_CHECK(cudaEventDestroy(phase_start));for(auto &mark:marks)CUDA_CHECK(cudaEventDestroy(mark));
  }
  constexpr int BenchIterations=CELL57_BENCH_ITERATIONS;
  for(int mode=0;mode<(CELL57_BENCH_DISTINCT?2:1);++mode){bool shared=mode==0;for(int i=0;i<2;++i)if(run(shared))return 2;CUDA_CHECK(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));if(run(shared))return 2;CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<BenchIterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));double flops_per_parent=kCalls*(kTokens*2.0*(2.0*kWidth*kWidth+2.0*kWidth*kHeadDim+3.0*kWidth*kFfn)+4.0*kTokens*kTokens*kWidth);double tflops=flops_per_parent*kParents*BenchIterations/(ms*1e9);char shared_mode[32],distinct_mode[32];std::snprintf(shared_mode,sizeof(shared_mode),"shared_%dx%d",kSharedCells,kBaseRepeats);std::snprintf(distinct_mode,sizeof(distinct_mode),"distinct_%dx1",kCalls);std::printf("cutlass_cell57 mode=%s calls=%d elapsed_ms=%.3f ms_per_batch=%.3f useful_tflops=%.3f parents_per_second=%.1f\n",shared?shared_mode:distinct_mode,kCalls,ms,ms/BenchIterations,tflops,kParents*1000.0*BenchIterations/ms);cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaEventDestroy(start);cudaEventDestroy(stop);}
  return 0;
}
