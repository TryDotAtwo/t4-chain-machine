#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
#define BLAS_CHECK(call) do{cublasStatus_t e=(call);if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLASLt %d line %d\n",int(e),__LINE__);return 2;}}while(0)
#ifndef CHAIN_WIDTH
#define CHAIN_WIDTH 1280
#endif
#ifndef CHAIN_ITERATIONS
#define CHAIN_ITERATIONS 5
#endif

int main(){
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=CHAIN_WIDTH,iterations=CHAIN_ITERATIONS;
  std::int8_t *ping=nullptr,*pong=nullptr,*weights=nullptr;void*workspace=nullptr;
  CUDA_CHECK(cudaMalloc(&ping,m*w));CUDA_CHECK(cudaMalloc(&pong,m*w));CUDA_CHECK(cudaMalloc(&weights,2*w*w));CUDA_CHECK(cudaMalloc(&workspace,64ull*1024*1024));
  CUDA_CHECK(cudaMemset(ping,0,m*w));CUDA_CHECK(cudaMemset(pong,0,m*w));CUDA_CHECK(cudaMemset(weights,0,2*w*w));
  cublasLtHandle_t lt;BLAS_CHECK(cublasLtCreate(&lt));cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));cublasLtMatmulDesc_t op;cublasLtMatrixLayout_t a,b,c;cublasLtMatmulPreference_t pref;
  BLAS_CHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32I,CUDA_R_32I));cublasOperation_t transpose=CUBLAS_OP_T;BLAS_CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
  BLAS_CHECK(cublasLtMatrixLayoutCreate(&a,CUDA_R_8I,w,w,w));BLAS_CHECK(cublasLtMatrixLayoutCreate(&b,CUDA_R_8I,w,m,w));BLAS_CHECK(cublasLtMatrixLayoutCreate(&c,CUDA_R_8I,w,m,w));BLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));size_t workspace_bytes=64ull*1024*1024;BLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof(workspace_bytes)));
  cublasLtMatmulHeuristicResult_t heuristic;int returned=0;BLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,c,c,pref,1,&heuristic,&returned));if(!returned){std::fprintf(stderr,"no int8 heuristic\n");return 3;}const std::int32_t alpha=1,beta=0;
  auto invoke=[&](const std::int8_t*src,std::int8_t*dst,int step){const std::int8_t*weight=weights+(step&1)*w*w;BLAS_CHECK(cublasLtMatmul(lt,op,&alpha,weight,a,src,b,&beta,src,c,dst,c,&heuristic.algo,workspace,workspace_bytes,stream));return 0;};
  for(int calls:{4,8,16,32}){for(int warm=0;warm<3;++warm){auto*src=ping,*dst=pong;for(int step=0;step<calls;++step){if(invoke(src,dst,step))return 2;auto*tmp=src;src=dst;dst=tmp;}}CUDA_CHECK(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));auto*src=ping,*dst=pong;for(int step=0;step<calls;++step){if(invoke(src,dst,step))return 2;auto*tmp=src;src=dst;dst=tmp;}CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));constexpr double ops_call=4.0*2.0*w*w;double tops=parents*calls*ops_call*iterations/(ms*1e9);double states=parents*iterations*1000.0/ms;std::printf("cublaslt_int8_chain width=%d cells=2 calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tops=%.3f\n",w,calls,ms,states,tops);CUDA_CHECK(cudaEventDestroy(stop));CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));}
  BLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));BLAS_CHECK(cublasLtMatrixLayoutDestroy(c));BLAS_CHECK(cublasLtMatrixLayoutDestroy(b));BLAS_CHECK(cublasLtMatrixLayoutDestroy(a));BLAS_CHECK(cublasLtMatmulDescDestroy(op));BLAS_CHECK(cublasLtDestroy(lt));CUDA_CHECK(cudaStreamDestroy(stream));CUDA_CHECK(cudaFree(workspace));CUDA_CHECK(cudaFree(weights));CUDA_CHECK(cudaFree(pong));CUDA_CHECK(cudaFree(ping));return 0;
}
