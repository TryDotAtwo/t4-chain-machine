#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
#define BLAS_CHECK(call) do{cublasStatus_t e=(call);if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLAS %d line %d\n",int(e),__LINE__);return 2;}}while(0)
#ifndef CHAIN_WIDTH
#define CHAIN_WIDTH 1280
#endif
#ifndef CHAIN_ITERATIONS
#define CHAIN_ITERATIONS 5
#endif

__global__ void requant_programmed(std::int8_t* hidden,const std::int32_t* accum,
                                   const std::int8_t* bias,int width,int rows){
  int column=blockIdx.x*blockDim.x+threadIdx.x;if(column>=width)return;
  int b=int(bias[column]);
  for(int row=blockIdx.y;row<rows;row+=gridDim.y){int i=row*width+column;
    int value=(accum[i]>>7)+int(hidden[i])+b;value=value<-127?-127:(value>127?127:value);
    hidden[i]=static_cast<std::int8_t>(value);
  }
}

int main(){
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=CHAIN_WIDTH,iterations=CHAIN_ITERATIONS;
  std::int8_t *x=nullptr,*weight=nullptr,*biases=nullptr;std::int32_t*accum=nullptr;
  CUDA_CHECK(cudaMalloc(&x,m*w));CUDA_CHECK(cudaMalloc(&weight,w*w));CUDA_CHECK(cudaMalloc(&biases,32*w));CUDA_CHECK(cudaMalloc(&accum,m*w*sizeof(std::int32_t)));
  CUDA_CHECK(cudaMemset(x,0,m*w));CUDA_CHECK(cudaMemset(weight,0,w*w));CUDA_CHECK(cudaMemset(biases,0,32*w));
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));cublasHandle_t handle;BLAS_CHECK(cublasCreate(&handle));BLAS_CHECK(cublasSetStream(handle,stream));BLAS_CHECK(cublasSetMathMode(handle,CUBLAS_TENSOR_OP_MATH));
  const std::int32_t alpha=1,beta=0;dim3 grid((w+255)/256,256);
  auto call=[&](int step){BLAS_CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,w,m,w,&alpha,weight,CUDA_R_8I,w,x,CUDA_R_8I,w,&beta,accum,CUDA_R_32I,w,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));requant_programmed<<<grid,256,0,stream>>>(x,accum,biases+step*w,w,m);return 0;};
  for(int calls:{4,8,16,32}){
    for(int warm=0;warm<3;++warm)for(int c=0;c<calls;++c)if(call(c))return 2;CUDA_CHECK(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));for(int c=0;c<calls;++c)if(call(c))return 2;CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
    constexpr double ops_call=4.0*2.0*w*w;double tops=parents*calls*ops_call*iterations/(ms*1e9);double states=parents*iterations*1000.0/ms;
    std::printf("int8_chain width=%d calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tops=%.3f\n",w,calls,ms,states,tops);
    CUDA_CHECK(cudaEventDestroy(stop));CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));
  }
  BLAS_CHECK(cublasDestroy(handle));CUDA_CHECK(cudaStreamDestroy(stream));CUDA_CHECK(cudaFree(accum));CUDA_CHECK(cudaFree(biases));CUDA_CHECK(cudaFree(weight));CUDA_CHECK(cudaFree(x));return 0;
}
