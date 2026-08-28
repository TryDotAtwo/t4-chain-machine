#include <cuda_runtime.h>
#include <cstdio>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"

#define CUDA_CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)
#define CUTLASS_CHECK(x) do { auto e=(x); if(e!=cutlass::Status::kSuccess){std::fprintf(stderr,"CUTLASS %s line %d\n",cutlassGetStatusString(e),__LINE__);return 2;} } while(0)

using I4=cutlass::int4b_t;
using Epilogue=cutlass::epilogue::thread::LinearCombinationClamp<I4,8,int32_t,float>;
using Gemm=cutlass::gemm::device::Gemm<
  I4,cutlass::layout::RowMajor,I4,cutlass::layout::ColumnMajor,
  I4,cutlass::layout::RowMajor,int32_t,cutlass::arch::OpClassTensorOp,
  cutlass::arch::Sm75,cutlass::gemm::GemmShape<128,128,128>,
  cutlass::gemm::GemmShape<64,64,128>,cutlass::gemm::GemmShape<8,8,32>,
  Epilogue,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,
  32,32,false,cutlass::arch::OpMultiplyAddSaturate>;

int main(){
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=1280,iterations=5;
  I4 *ping=nullptr,*pong=nullptr,*weight=nullptr;
  CUDA_CHECK(cudaMalloc(&ping,size_t(m)*w/2)); CUDA_CHECK(cudaMalloc(&pong,size_t(m)*w/2));
  CUDA_CHECK(cudaMalloc(&weight,size_t(w)*w/2));
  CUDA_CHECK(cudaMemset(ping,0,size_t(m)*w/2)); CUDA_CHECK(cudaMemset(pong,0,size_t(m)*w/2));
  CUDA_CHECK(cudaMemset(weight,0,size_t(w)*w/2));
  cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream)); Gemm gemm;
  auto invoke=[&](I4*src,I4*dst){
    typename Gemm::Arguments args({m,w,w},{src,w},{weight,w},{src,w},{dst,w},{1.0f/128.0f,0.0f});
    auto status=gemm.can_implement(args); if(status!=cutlass::Status::kSuccess)return status;
    return gemm(args,nullptr,stream);
  };
  for(int calls:{4,8,16,32}){
    for(int warm=0;warm<3;++warm){I4*src=ping,*dst=pong;for(int i=0;i<calls;++i){CUTLASS_CHECK(invoke(src,dst));auto*t=src;src=dst;dst=t;}}
    CUDA_CHECK(cudaStreamSynchronize(stream)); cudaGraph_t graph; cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)); I4*src=ping,*dst=pong;
    for(int i=0;i<calls;++i){CUTLASS_CHECK(invoke(src,dst));auto*t=src;src=dst;dst=t;}
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph)); CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));
    CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
    double tops=double(m)*2*w*w*calls*iterations/(ms*1e9);double states=parents*iterations*1000.0/ms;
    std::printf("cutlass_int4_chain width=%d calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tops=%.3f\n",w,calls,ms,states,tops);
    cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaEventDestroy(start);cudaEventDestroy(stop);
  }
  return 0;
}
