#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;} } while(0)
#define BLAS_CHECK(call) do { cublasStatus_t e=(call); if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLAS %d\n",int(e));return 2;} } while(0)

#ifndef WAVE_WIDTH
#define WAVE_WIDTH 64
#endif
#ifndef WAVE_FFN
#define WAVE_FFN 96
#endif
#ifndef WAVE_ITERATIONS
#define WAVE_ITERATIONS 100
#endif
#ifndef WAVE_FP16_ACCUM
#define WAVE_FP16_ACCUM 0
#endif
#ifndef WAVE_ALGO
#define WAVE_ALGO -1
#endif

__global__ void swiglu(half* gate, const half* up, int count) {
  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
    float g=__half2float(gate[i]);
    gate[i]=__float2half_rn((g/(1.0f+expf(-g)))*__half2float(up[i]));
  }
}
__global__ void residual(half* hidden,const half* update,int count) {
  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x)
    hidden[i]=__hadd(hidden[i],update[i]);
}

int main() {
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=WAVE_WIDTH,f=WAVE_FFN,
      iterations=WAVE_ITERATIONS;
  half *x=nullptr,*wg=nullptr,*wu=nullptr,*wd=nullptr,*g=nullptr,*u=nullptr,*d=nullptr;
  CUDA_CHECK(cudaMalloc(&x,m*w*sizeof(half))); CUDA_CHECK(cudaMalloc(&wg,f*w*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&wu,f*w*sizeof(half))); CUDA_CHECK(cudaMalloc(&wd,w*f*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&g,m*f*sizeof(half))); CUDA_CHECK(cudaMalloc(&u,m*f*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d,m*w*sizeof(half))); CUDA_CHECK(cudaMemset(x,0,m*w*sizeof(half)));
  CUDA_CHECK(cudaMemset(wg,0,f*w*sizeof(half))); CUDA_CHECK(cudaMemset(wu,0,f*w*sizeof(half)));
  CUDA_CHECK(cudaMemset(wd,0,w*f*sizeof(half)));
  cudaStream_t stream,aux_stream; CUDA_CHECK(cudaStreamCreate(&stream)); CUDA_CHECK(cudaStreamCreate(&aux_stream));
  cublasHandle_t handle,aux_handle; BLAS_CHECK(cublasCreate(&handle)); BLAS_CHECK(cublasCreate(&aux_handle));
  BLAS_CHECK(cublasSetStream(handle,stream)); BLAS_CHECK(cublasSetStream(aux_handle,aux_stream));
  BLAS_CHECK(cublasSetMathMode(handle,CUBLAS_TENSOR_OP_MATH)); BLAS_CHECK(cublasSetMathMode(aux_handle,CUBLAS_TENSOR_OP_MATH));
  cudaEvent_t input_ready,up_ready; CUDA_CHECK(cudaEventCreateWithFlags(&input_ready,cudaEventDisableTiming)); CUDA_CHECK(cudaEventCreateWithFlags(&up_ready,cudaEventDisableTiming));
#if WAVE_FP16_ACCUM
  const half alpha=__float2half(1.0f),beta=__float2half(0.0f);
  constexpr cublasComputeType_t compute_type=CUBLAS_COMPUTE_16F;
#else
  const float alpha=1.0f,beta=0.0f;
  constexpr cublasComputeType_t compute_type=CUBLAS_COMPUTE_32F;
#endif
  const cublasGemmAlgo_t algorithm = WAVE_ALGO < 0
      ? CUBLAS_GEMM_DEFAULT_TENSOR_OP
      : static_cast<cublasGemmAlgo_t>(static_cast<int>(CUBLAS_GEMM_ALGO0_TENSOR_OP) + WAVE_ALGO);
  auto linear=[&](cublasHandle_t selected,const half* input,const half* weight,half* output,int inner,int columns) {
    return cublasGemmEx(selected,CUBLAS_OP_T,CUBLAS_OP_N,columns,m,inner,&alpha,
        weight,CUDA_R_16F,inner,input,CUDA_R_16F,inner,&beta,output,CUDA_R_16F,columns,
        compute_type,algorithm);
  };
  for(int calls: {4,8,16,32}) {
    for(int warm=0;warm<3;++warm) {
      for(int c=0;c<calls;++c) { CUDA_CHECK(cudaEventRecord(input_ready,stream)); CUDA_CHECK(cudaStreamWaitEvent(aux_stream,input_ready));
        BLAS_CHECK(linear(handle,x,wg,g,w,f)); BLAS_CHECK(linear(aux_handle,x,wu,u,w,f)); CUDA_CHECK(cudaEventRecord(up_ready,aux_stream)); CUDA_CHECK(cudaStreamWaitEvent(stream,up_ready));
        swiglu<<<256,256,0,stream>>>(g,u,m*f); BLAS_CHECK(linear(handle,g,wd,d,f,w)); residual<<<256,256,0,stream>>>(x,d,m*w); }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph; cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for(int c=0;c<calls;++c) { CUDA_CHECK(cudaEventRecord(input_ready,stream)); CUDA_CHECK(cudaStreamWaitEvent(aux_stream,input_ready));
      BLAS_CHECK(linear(handle,x,wg,g,w,f)); BLAS_CHECK(linear(aux_handle,x,wu,u,w,f)); CUDA_CHECK(cudaEventRecord(up_ready,aux_stream)); CUDA_CHECK(cudaStreamWaitEvent(stream,up_ready));
      swiglu<<<256,256,0,stream>>>(g,u,m*f); BLAS_CHECK(linear(handle,g,wd,d,f,w)); residual<<<256,256,0,stream>>>(x,d,m*w); }
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph)); CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start,stream)); for(int i=0;i<iterations;++i) CUDA_CHECK(cudaGraphLaunch(exec,stream));
    CUDA_CHECK(cudaEventRecord(stop,stream)); CUDA_CHECK(cudaEventSynchronize(stop)); float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
    constexpr double flop_call=4.0*3.0*2.0*w*f;
    double tflops=parents*calls*flop_call*iterations/(ms*1e9);
    double states=parents*iterations*1000.0/ms;
    std::printf("cublas_wavefront_dual width=%d ffn=%d fp16_accum=%d algo=%d calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tflops=%.3f\n",w,f,WAVE_FP16_ACCUM,WAVE_ALGO,calls,ms,states,tflops);
    CUDA_CHECK(cudaEventDestroy(stop)); CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
  }
  CUDA_CHECK(cudaEventDestroy(up_ready)); CUDA_CHECK(cudaEventDestroy(input_ready));
  BLAS_CHECK(cublasDestroy(aux_handle)); BLAS_CHECK(cublasDestroy(handle)); CUDA_CHECK(cudaStreamDestroy(aux_stream)); CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d)); CUDA_CHECK(cudaFree(u)); CUDA_CHECK(cudaFree(g)); CUDA_CHECK(cudaFree(wd)); CUDA_CHECK(cudaFree(wu)); CUDA_CHECK(cudaFree(wg)); CUDA_CHECK(cudaFree(x));
  return 0;
}
