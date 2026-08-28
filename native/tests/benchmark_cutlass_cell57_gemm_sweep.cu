#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#ifndef CELL57_WIDTH
#define CELL57_WIDTH 256
#endif
#ifndef CELL57_FFN
#define CELL57_FFN 768
#endif
#ifndef CELL57_PARENTS
#define CELL57_PARENTS 4096
#endif

#define CUDA_CHECK(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;}}while(0)

using E=cutlass::half_t;
using Epilogue=cutlass::epilogue::thread::LinearCombination<E,8,E,E>;
template<class TB,class W> using Gemm=cutlass::gemm::device::Gemm<
 E,cutlass::layout::RowMajor,E,cutlass::layout::ColumnMajor,E,cutlass::layout::RowMajor,
 E,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,TB,W,
 cutlass::gemm::GemmShape<16,8,8>,Epilogue,
 cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,8,8>;
using G128x128=Gemm<cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
using G64x128=Gemm<cutlass::gemm::GemmShape<64,128,32>,cutlass::gemm::GemmShape<32,64,32>>;
using G128x64=Gemm<cutlass::gemm::GemmShape<128,64,32>,cutlass::gemm::GemmShape<64,32,32>>;
using G64x64=Gemm<cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<32,32,32>>;
using G256x128=Gemm<cutlass::gemm::GemmShape<256,128,32>,cutlass::gemm::GemmShape<64,64,32>>;
using G128x256=Gemm<cutlass::gemm::GemmShape<128,256,32>,cutlass::gemm::GemmShape<64,64,32>>;
using G256x64=Gemm<cutlass::gemm::GemmShape<256,64,32>,cutlass::gemm::GemmShape<64,32,32>>;
using G64x256=Gemm<cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<32,64,32>>;

template<class G> int measure(const char*tile,const char*phase,int m,int n,int k,const half*a,const half*b,half*c,cudaStream_t stream){
  G op;typename G::Arguments args({m,n,k},{reinterpret_cast<const E*>(a),k},{reinterpret_cast<const E*>(b),k},{reinterpret_cast<E*>(c),n},{reinterpret_cast<E*>(c),n},typename Epilogue::Params(E(1),E(0)));
  auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess){std::printf("gemm_sweep tile=%s phase=%s unsupported=1\n",tile,phase);return 0;}
  status=op.initialize(args,nullptr,stream);if(status!=cutlass::Status::kSuccess)return 2;
  for(int i=0;i<2;++i)if(op.run(stream)!=cutlass::Status::kSuccess)return 2;CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));
  constexpr int iters=5;for(int i=0;i<iters;++i)if(op.run(stream)!=cutlass::Status::kSuccess)return 2;CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
  double each=ms/iters,tflops=2.0*m*n*k/(each*1e9);std::printf("gemm_sweep accum=fp16 tile=%s phase=%s m=%d n=%d k=%d ms=%.4f tflops=%.3f\n",tile,phase,m,n,k,each,tflops);return 0;
}
template<class G> int all(const char*name,int m,const half*a,const half*b,half*c,cudaStream_t s){
  if(measure<G>(name,"qkv",m,3*CELL57_WIDTH,CELL57_WIDTH,a,b,c,s))return 2;
  if(measure<G>(name,"o",m,CELL57_WIDTH,CELL57_WIDTH,a,b,c,s))return 2;
  if(measure<G>(name,"gate",m,CELL57_FFN,CELL57_WIDTH,a,b,c,s))return 2;
  if(measure<G>(name,"up",m,CELL57_FFN,CELL57_WIDTH,a,b,c,s))return 2;
  return measure<G>(name,"down",m,CELL57_WIDTH,CELL57_FFN,a,b,c,s);
}
int main(){constexpr int m=CELL57_PARENTS*57,max_n=3*CELL57_WIDTH>CELL57_FFN?3*CELL57_WIDTH:CELL57_FFN,max_k=CELL57_FFN>CELL57_WIDTH?CELL57_FFN:CELL57_WIDTH;half *a,*b,*c;CUDA_CHECK(cudaMalloc(&a,size_t(m)*max_k*2));CUDA_CHECK(cudaMalloc(&b,size_t(max_n)*max_k*2));CUDA_CHECK(cudaMalloc(&c,size_t(m)*max_n*2));CUDA_CHECK(cudaMemset(a,0,size_t(m)*max_k*2));CUDA_CHECK(cudaMemset(b,0,size_t(max_n)*max_k*2));cudaStream_t s;CUDA_CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));if(all<G128x128>("128x128",m,a,b,c,s))return 2;if(all<G64x128>("64x128",m,a,b,c,s))return 2;if(all<G128x64>("128x64",m,a,b,c,s))return 2;if(all<G64x64>("64x64",m,a,b,c,s))return 2;if(all<G256x128>("256x128",m,a,b,c,s))return 2;if(all<G128x256>("128x256",m,a,b,c,s))return 2;if(all<G256x64>("256x64",m,a,b,c,s))return 2;if(all<G64x256>("64x256",m,a,b,c,s))return 2;return 0;}
