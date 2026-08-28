#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(call) do { auto e=(call); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)
#define BLAS_CHECK(call) do { auto e=(call); if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLASLt %d line %d\n",int(e),__LINE__);return 2;} } while(0)

int main() {
  constexpr int parents=4096,tokens=4,m=parents*tokens,w=1280,iterations=5;
  std::uint8_t *input=nullptr,*weight=nullptr;
  std::int32_t* output=nullptr;
  void* workspace=nullptr;
  CUDA_CHECK(cudaMalloc(&input,size_t(m)*w/2));
  CUDA_CHECK(cudaMalloc(&weight,size_t(w)*w/2));
  CUDA_CHECK(cudaMalloc(&output,size_t(m)*w*sizeof(*output)));
  CUDA_CHECK(cudaMalloc(&workspace,64ull<<20));
  CUDA_CHECK(cudaMemset(input,0,size_t(m)*w/2));
  CUDA_CHECK(cudaMemset(weight,0,size_t(w)*w/2));

  cublasLtHandle_t lt; cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a,b,c;
  cublasLtMatmulPreference_t pref;
  BLAS_CHECK(cublasLtCreate(&lt));
  BLAS_CHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32I,CUDA_R_32I));
  cublasOperation_t trans=CUBLAS_OP_T;
  BLAS_CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
  BLAS_CHECK(cublasLtMatrixLayoutCreate(&a,CUDA_R_4I,w,w,w));
  BLAS_CHECK(cublasLtMatrixLayoutCreate(&b,CUDA_R_4I,w,m,w));
  BLAS_CHECK(cublasLtMatrixLayoutCreate(&c,CUDA_R_32I,w,m,w));
  BLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  size_t workspace_bytes=64ull<<20;
  BLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof(workspace_bytes)));
  cublasLtMatmulHeuristicResult_t heuristic; int returned=0;
  BLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,c,c,pref,1,&heuristic,&returned));
  if(!returned){std::fprintf(stderr,"no int4 heuristic\n");return 3;}
  std::int32_t alpha=1,beta=0; cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
  for(int warm=0;warm<3;++warm) BLAS_CHECK(cublasLtMatmul(lt,op,&alpha,weight,a,input,b,&beta,output,c,output,c,&heuristic.algo,workspace,workspace_bytes,stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start,stream));
  for(int i=0;i<iterations;++i) BLAS_CHECK(cublasLtMatmul(lt,op,&alpha,weight,a,input,b,&beta,output,c,output,c,&heuristic.algo,workspace,workspace_bytes,stream));
  CUDA_CHECK(cudaEventRecord(stop,stream)); CUDA_CHECK(cudaEventSynchronize(stop));
  float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
  double tops=double(m)*2*w*w*iterations/(ms*1e9);
  std::printf("int4_gemm width=%d rows=%d elapsed_ms=%.3f useful_tops=%.3f\n",w,m,ms,tops);
  return 0;
}
