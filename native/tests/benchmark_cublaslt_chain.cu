#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>

#define CUDA_CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
#define BLAS_CHECK(call) do{cublasStatus_t e=(call);if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLASLt %d line %d\n",int(e),__LINE__);return 2;}}while(0)
#ifndef CHAIN_WIDTH
#define CHAIN_WIDTH 1280
#endif
#ifndef CHAIN_ITERATIONS
#define CHAIN_ITERATIONS 5
#endif
#ifndef CHAIN_FP16_ACCUM
#define CHAIN_FP16_ACCUM 0
#endif

int main(){
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=CHAIN_WIDTH,iterations=CHAIN_ITERATIONS;
  half *ping=nullptr,*pong=nullptr,*weight=nullptr,*biases=nullptr;void* workspace=nullptr;
  CUDA_CHECK(cudaMalloc(&ping,m*w*sizeof(half)));CUDA_CHECK(cudaMalloc(&pong,m*w*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&weight,w*w*sizeof(half)));CUDA_CHECK(cudaMalloc(&biases,32*w*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&workspace,64ull*1024*1024));CUDA_CHECK(cudaMemset(ping,0,m*w*sizeof(half)));
  CUDA_CHECK(cudaMemset(pong,0,m*w*sizeof(half)));CUDA_CHECK(cudaMemset(weight,0,w*w*sizeof(half)));CUDA_CHECK(cudaMemset(biases,0,32*w*sizeof(half)));
  cublasLtHandle_t lt;BLAS_CHECK(cublasLtCreate(&lt));cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));
  cublasLtMatmulDesc_t operation;cublasLtMatrixLayout_t a_layout,b_layout,c_layout;cublasLtMatmulPreference_t preference;
#if CHAIN_FP16_ACCUM
  BLAS_CHECK(cublasLtMatmulDescCreate(&operation,CUBLAS_COMPUTE_16F,CUDA_R_16F));
#else
  BLAS_CHECK(cublasLtMatmulDescCreate(&operation,CUBLAS_COMPUTE_32F,CUDA_R_32F));
#endif
  cublasOperation_t transpose=CUBLAS_OP_T;BLAS_CHECK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
  cublasLtEpilogue_t epilogue=CUBLASLT_EPILOGUE_GELU_BIAS;BLAS_CHECK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_EPILOGUE,&epilogue,sizeof(epilogue)));
  BLAS_CHECK(cublasLtMatrixLayoutCreate(&a_layout,CUDA_R_16F,w,w,w));BLAS_CHECK(cublasLtMatrixLayoutCreate(&b_layout,CUDA_R_16F,w,m,w));BLAS_CHECK(cublasLtMatrixLayoutCreate(&c_layout,CUDA_R_16F,w,m,w));
  BLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));size_t workspace_bytes=64ull*1024*1024;BLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof(workspace_bytes)));
  cublasLtMatmulHeuristicResult_t heuristic;int returned=0;BLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt,operation,a_layout,b_layout,c_layout,c_layout,preference,1,&heuristic,&returned));if(!returned)return 3;
#if CHAIN_FP16_ACCUM
  const half alpha=__float2half(1.0f),beta=__float2half(1.0f);
#else
  const float alpha=1.0f,beta=1.0f;
#endif
  auto invoke=[&](half* source,half* destination,int step){const void* bias=biases+step*w;BLAS_CHECK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)));BLAS_CHECK(cublasLtMatmul(lt,operation,&alpha,weight,a_layout,source,b_layout,&beta,source,c_layout,destination,c_layout,&heuristic.algo,workspace,workspace_bytes,stream));return 0;};
  for(int calls:{4,8,16,32}){
    for(int warm=0;warm<3;++warm){half*src=ping,*dst=pong;for(int c=0;c<calls;++c){if(invoke(src,dst,c))return 2;half*tmp=src;src=dst;dst=tmp;}}
    CUDA_CHECK(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));half*src=ping,*dst=pong;for(int c=0;c<calls;++c){if(invoke(src,dst,c))return 2;half*tmp=src;src=dst;dst=tmp;}CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
    constexpr double flop_call=4.0*2.0*w*w;double tflops=parents*calls*flop_call*iterations/(ms*1e9);double states=parents*iterations*1000.0/ms;
    std::printf("cublaslt_chain width=%d fp16_accum=%d calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tflops=%.3f\n",w,CHAIN_FP16_ACCUM,calls,ms,states,tflops);
    CUDA_CHECK(cudaEventDestroy(stop));CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));
  }
  BLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));BLAS_CHECK(cublasLtMatrixLayoutDestroy(c_layout));BLAS_CHECK(cublasLtMatrixLayoutDestroy(b_layout));BLAS_CHECK(cublasLtMatrixLayoutDestroy(a_layout));BLAS_CHECK(cublasLtMatmulDescDestroy(operation));BLAS_CHECK(cublasLtDestroy(lt));CUDA_CHECK(cudaStreamDestroy(stream));CUDA_CHECK(cudaFree(workspace));CUDA_CHECK(cudaFree(biases));CUDA_CHECK(cudaFree(weight));CUDA_CHECK(cudaFree(pong));CUDA_CHECK(cudaFree(ping));return 0;
}
