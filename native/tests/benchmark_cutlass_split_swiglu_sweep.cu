#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "t4chain_cutlass_epilogues.h"

#define CUDA_CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)
#define CUTLASS_CHECK(x) do { auto e=(x); if(e!=cutlass::Status::kSuccess){std::fprintf(stderr,"CUTLASS %s line %d\n",cutlassGetStatusString(e),__LINE__);return 2;} } while(0)

using E=cutlass::half_t;
using Linear=cutlass::epilogue::thread::LinearCombination<E,8,E,E>;
using SwiGlu=t4chain::SwiGluCombination<E,8,E,float>;

template<class Epilogue,class TB,class Warp,int Stages> using Gemm=cutlass::gemm::device::Gemm<
  E,cutlass::layout::RowMajor,E,cutlass::layout::ColumnMajor,
  E,cutlass::layout::RowMajor,E,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,
  TB,Warp,cutlass::gemm::GemmShape<16,8,8>,Epilogue,
  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,Stages,8,8>;

template<class G> int measure_gate(const char*name,int m,const E*a,const E*b,E*d,cudaStream_t stream){
  constexpr int n=1024,k=256,iters=10;G op;
  typename G::Arguments args({m,n,k},{a,k},{b,k},{d,n},{d,n},typename G::EpilogueOutputOp::Params(E(1),E(0)));
  auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess){std::printf("split_sweep tile=%s phase=gate unsupported=1\n",name);return 0;}
  for(int i=0;i<2;++i)CUTLASS_CHECK(op(args,nullptr,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));
  for(int i=0;i<iters;++i)CUTLASS_CHECK(op(args,nullptr,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
  float total=0;CUDA_CHECK(cudaEventElapsedTime(&total,start,stop));double ms=total/iters,tflops=2.0*m*n*k/(ms*1e9);
  std::printf("split_sweep tile=%s phase=gate ms=%.4f tflops=%.3f\n",name,ms,tflops);return 0;
}

template<class G> int measure_up(const char*name,int m,const E*a,const E*b,const E*gate,E*d,cudaStream_t stream){
  constexpr int n=1024,k=256,iters=10;G op;
  typename G::Arguments args({m,n,k},{a,k},{b,k},{gate,n},{d,n},typename G::EpilogueOutputOp::Params{});
  auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess){std::printf("split_sweep tile=%s phase=up_swiglu unsupported=1\n",name);return 0;}
  for(int i=0;i<2;++i)CUTLASS_CHECK(op(args,nullptr,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));
  for(int i=0;i<iters;++i)CUTLASS_CHECK(op(args,nullptr,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
  float total=0;CUDA_CHECK(cudaEventElapsedTime(&total,start,stop));double ms=total/iters,tflops=2.0*m*n*k/(ms*1e9);
  std::printf("split_sweep tile=%s phase=up_swiglu ms=%.4f tflops=%.3f\n",name,ms,tflops);return 0;
}

template<class TB,class Warp,int Stages> int measure_pair(const char*name,int m,const E*a,const E*b,E*gate,E*out,cudaStream_t stream){
  using Gate=Gemm<Linear,TB,Warp,Stages>;using Up=Gemm<SwiGlu,TB,Warp,Stages>;
  if(measure_gate<Gate>(name,m,a,b,gate,stream))return 2;
  return measure_up<Up>(name,m,a,b,gate,out,stream);
}

int main(){
  constexpr int m=4096*57,n=1024,k=256;E *a,*b,*gate,*out;
  CUDA_CHECK(cudaMalloc(&a,size_t(m)*k*sizeof(E)));CUDA_CHECK(cudaMalloc(&b,size_t(n)*k*sizeof(E)));
  CUDA_CHECK(cudaMalloc(&gate,size_t(m)*n*sizeof(E)));CUDA_CHECK(cudaMalloc(&out,size_t(m)*n*sizeof(E)));
  CUDA_CHECK(cudaMemset(a,0,size_t(m)*k*sizeof(E)));CUDA_CHECK(cudaMemset(b,0,size_t(n)*k*sizeof(E)));CUDA_CHECK(cudaMemset(gate,0,size_t(m)*n*sizeof(E)));
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  using T128x256=cutlass::gemm::GemmShape<128,256,32>;using W64x64=cutlass::gemm::GemmShape<64,64,32>;
  using T64x256=cutlass::gemm::GemmShape<64,256,32>;using W32x64=cutlass::gemm::GemmShape<32,64,32>;
  using T256x128=cutlass::gemm::GemmShape<256,128,32>;
  using T128x128=cutlass::gemm::GemmShape<128,128,32>;
  if(measure_pair<T128x256,W64x64,2>("128x256_s2",m,a,b,gate,out,stream))return 2;
  if(measure_pair<T64x256,W32x64,2>("64x256_s2",m,a,b,gate,out,stream))return 2;
  if(measure_pair<T256x128,W64x64,2>("256x128_s2",m,a,b,gate,out,stream))return 2;
  if(measure_pair<T128x128,W64x64,2>("128x128_s2",m,a,b,gate,out,stream))return 2;
  return 0;
}
