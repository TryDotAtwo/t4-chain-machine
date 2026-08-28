#include "t4chain_cell57_sm75.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;}}while(0)

int main(){
  using S=t4chain::cell57::Sm75Shape;using A=t4chain::cell57::ChainArgs;
  constexpr int parents=4096,iterations=1;
  const size_t hidden_n=size_t(parents)*S::kTokens*S::kWidth,step_n=size_t(S::kSteps)*S::kWidth;
  const size_t qkv_n=size_t(S::kCells)*(S::kWidth+2*S::kHeadDim)*S::kWidth,o_n=size_t(S::kCells)*S::kWidth*S::kWidth;
  const size_t gu_n=size_t(S::kCells)*2*S::kFfn*S::kWidth,down_n=size_t(S::kCells)*S::kWidth*S::kFfn;
  half *input,*output,*step,*anorm,*mnorm,*qkv,*ow;std::uint8_t *gup,*gus,*dp,*ds;float *ag,*mg;
  auto ah=[](half**p,size_t n){return cudaMalloc(p,n*sizeof(half));};
  CUDA_CHECK(ah(&input,hidden_n));CUDA_CHECK(ah(&output,hidden_n));CUDA_CHECK(ah(&step,step_n));CUDA_CHECK(ah(&anorm,step_n));CUDA_CHECK(ah(&mnorm,step_n));CUDA_CHECK(ah(&qkv,qkv_n));CUDA_CHECK(ah(&ow,o_n));
  CUDA_CHECK(cudaMalloc(&gup,gu_n/2));CUDA_CHECK(cudaMalloc(&gus,gu_n/32));CUDA_CHECK(cudaMalloc(&dp,down_n/2));CUDA_CHECK(cudaMalloc(&ds,down_n/32));CUDA_CHECK(cudaMalloc(&ag,S::kSteps*sizeof(float)));CUDA_CHECK(cudaMalloc(&mg,S::kSteps*sizeof(float)));
  CUDA_CHECK(cudaMemset(input,0,hidden_n*sizeof(half)));CUDA_CHECK(cudaMemset(step,0,step_n*sizeof(half)));CUDA_CHECK(cudaMemset(qkv,0,qkv_n*sizeof(half)));CUDA_CHECK(cudaMemset(ow,0,o_n*sizeof(half)));CUDA_CHECK(cudaMemset(gup,0,gu_n/2));CUDA_CHECK(cudaMemset(gus,0,gu_n/32));CUDA_CHECK(cudaMemset(dp,0,down_n/2));CUDA_CHECK(cudaMemset(ds,0,down_n/32));
  std::vector<half> ones(step_n,__float2half(1.f));std::vector<float> gates(S::kSteps,.5f);CUDA_CHECK(cudaMemcpy(anorm,ones.data(),step_n*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(mnorm,ones.data(),step_n*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(ag,gates.data(),gates.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(mg,gates.data(),gates.size()*sizeof(float),cudaMemcpyHostToDevice));
  cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,0));A args{input,output,step,anorm,mnorm,qkv,ow,gup,gus,dp,ds,ag,mg,parents,prop.multiProcessorCount};cudaStream_t stream;CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  CUDA_CHECK(t4chain::cell57::configure_chain());CUDA_CHECK(t4chain::cell57::launch_chain(args,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));CUDA_CHECK(t4chain::cell57::launch_chain(args,stream));CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
  const double flops_parent=S::kSteps*(S::kTokens*2.0*(2.0*S::kWidth*S::kWidth+2.0*S::kWidth*S::kHeadDim+3.0*S::kWidth*S::kFfn)+4.0*S::kTokens*S::kTokens*S::kWidth);
  const double tflops=flops_parent*parents*iterations/(ms*1e9),batch_ms=ms/iterations;
  std::printf("cell57_persistent gpu=%s sm=%d parents=%d steps=%d shared_bytes=%zu ms_per_batch=%.3f useful_tflops=%.3f parents_per_second=%.1f\n",prop.name,prop.multiProcessorCount,parents,S::kSteps,S::kDynamicSharedBytes,batch_ms,tflops,parents*1000.0/batch_ms);return 0;
}
