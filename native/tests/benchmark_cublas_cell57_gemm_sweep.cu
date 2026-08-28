#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#ifndef CELL57_PARENTS
#define CELL57_PARENTS 4096
#endif
#ifndef CELL57_WIDTH
#define CELL57_WIDTH 256
#endif
#ifndef CELL57_FFN
#define CELL57_FFN 1024
#endif
#define CUDA_CHECK(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
#define BLAS_CHECK(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLAS %d line %d\n",int(e),__LINE__);return 2;}}while(0)
int measure(cublasHandle_t h,const char*phase,int m,int n,int k,const half*a,const half*b,half*c,cudaStream_t s){
  const float alpha=1.f,beta=0.f;for(int i=0;i<2;++i)BLAS_CHECK(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,b,CUDA_R_16F,k,a,CUDA_R_16F,k,&beta,c,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));CUDA_CHECK(cudaStreamSynchronize(s));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,s));constexpr int iters=5;for(int i=0;i<iters;++i)BLAS_CHECK(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,b,CUDA_R_16F,k,a,CUDA_R_16F,k,&beta,c,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));CUDA_CHECK(cudaEventRecord(stop,s));CUDA_CHECK(cudaEventSynchronize(stop));float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));double each=ms/iters,tflops=2.0*m*n*k/(each*1e9);std::printf("cublas_roofline phase=%s m=%d n=%d k=%d ms=%.4f tflops=%.3f\n",phase,m,n,k,each,tflops);return 0;
}
int main(){constexpr int m=CELL57_PARENTS*57,w=CELL57_WIDTH,f=CELL57_FFN,max_n=2*f,max_k=f;half *a,*b,*c;CUDA_CHECK(cudaMalloc(&a,size_t(m)*max_k*2));CUDA_CHECK(cudaMalloc(&b,size_t(max_n)*max_k*2));CUDA_CHECK(cudaMalloc(&c,size_t(m)*max_n*2));CUDA_CHECK(cudaMemset(a,0,size_t(m)*max_k*2));CUDA_CHECK(cudaMemset(b,0,size_t(max_n)*max_k*2));cudaStream_t s;CUDA_CHECK(cudaStreamCreate(&s));cublasHandle_t h;BLAS_CHECK(cublasCreate(&h));BLAS_CHECK(cublasSetStream(h,s));BLAS_CHECK(cublasSetMathMode(h,CUBLAS_TENSOR_OP_MATH));if(measure(h,"qkv",m,w+64,w,a,b,c,s))return 2;if(measure(h,"o",m,w,w,a,b,c,s))return 2;if(measure(h,"gate_up",m,2*f,w,a,b,c,s))return 2;return measure(h,"down",m,w,f,a,b,c,s);}
