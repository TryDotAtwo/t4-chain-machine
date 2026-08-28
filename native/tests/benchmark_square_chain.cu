#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
#define BLAS_CHECK(call) do{cublasStatus_t e=(call);if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLAS %d\n",int(e));return 2;}}while(0)
#ifndef CHAIN_WIDTH
#define CHAIN_WIDTH 512
#endif
#ifndef CHAIN_ITERATIONS
#define CHAIN_ITERATIONS 20
#endif

__global__ void residual_programmed(half* hidden,const half* mixed,const half* scale,
                                    const half* bias,const half* gate,int width,int rows){
  int column=blockIdx.x*blockDim.x+threadIdx.x;
  if(column>=width)return;
  const float s=__half2float(scale[column]),b=__half2float(bias[column]),g=__half2float(*gate);
  for(int row=blockIdx.y;row<rows;row+=gridDim.y){
    int i=row*width+column;
    float y=__half2float(mixed[i])*s+b;
    hidden[i]=__float2half_rn(__half2float(hidden[i])+g*y/(1.0f+expf(-y)));
  }
}

int main(){
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=CHAIN_WIDTH,iterations=CHAIN_ITERATIONS;
  half *x=nullptr,*weight=nullptr,*mixed=nullptr,*scales=nullptr,*biases=nullptr,*gates=nullptr;
  CUDA_CHECK(cudaMalloc(&x,m*w*sizeof(half)));CUDA_CHECK(cudaMalloc(&weight,w*w*sizeof(half)));CUDA_CHECK(cudaMalloc(&mixed,m*w*sizeof(half)));
  CUDA_CHECK(cudaMemset(x,0,m*w*sizeof(half)));CUDA_CHECK(cudaMemset(weight,0,w*w*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&scales,32*w*sizeof(half)));CUDA_CHECK(cudaMalloc(&biases,32*w*sizeof(half)));CUDA_CHECK(cudaMalloc(&gates,32*sizeof(half)));
  std::vector<half> host_scales(32*w,__float2half(1.0f)),host_biases(32*w,__float2half(0.0f)),host_gates(32,__float2half(1.0f));
  CUDA_CHECK(cudaMemcpy(scales,host_scales.data(),host_scales.size()*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(biases,host_biases.data(),host_biases.size()*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(gates,host_gates.data(),host_gates.size()*sizeof(half),cudaMemcpyHostToDevice));
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));cublasHandle_t handle;BLAS_CHECK(cublasCreate(&handle));BLAS_CHECK(cublasSetStream(handle,stream));BLAS_CHECK(cublasSetMathMode(handle,CUBLAS_TENSOR_OP_MATH));
  const float alpha=1.0f,beta=0.0f;
  dim3 epilogue_grid((w+255)/256,256);
  auto call=[&](int step){BLAS_CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,w,m,w,&alpha,weight,CUDA_R_16F,w,x,CUDA_R_16F,w,&beta,mixed,CUDA_R_16F,w,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_ALGO3_TENSOR_OP));residual_programmed<<<epilogue_grid,256,0,stream>>>(x,mixed,scales+step*w,biases+step*w,gates+step,w,m);return 0;};
  for(int calls:{4,8,16,32}){
    for(int warm=0;warm<3;++warm)for(int c=0;c<calls;++c)if(call(c))return 2;CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));for(int c=0;c<calls;++c)if(call(c))return 2;CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
    constexpr double flop_call=4.0*2.0*w*w;double tflops=parents*calls*flop_call*iterations/(ms*1e9);double states=parents*iterations*1000.0/ms;
    std::printf("square_chain width=%d calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tflops=%.3f\n",w,calls,ms,states,tflops);
    CUDA_CHECK(cudaEventDestroy(stop));CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));
  }
  BLAS_CHECK(cublasDestroy(handle));CUDA_CHECK(cudaStreamDestroy(stream));CUDA_CHECK(cudaFree(gates));CUDA_CHECK(cudaFree(biases));CUDA_CHECK(cudaFree(scales));CUDA_CHECK(cudaFree(mixed));CUDA_CHECK(cudaFree(weight));CUDA_CHECK(cudaFree(x));return 0;
}
