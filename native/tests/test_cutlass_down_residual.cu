#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "t4chain_cutlass_epilogues.h"

#define CUDA_CHECK(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
using E=cutlass::half_t;
using Op=cutlass::epilogue::thread::LinearCombination<E,8,E,E>;
using G=cutlass::gemm::device::Gemm<E,cutlass::layout::RowMajor,E,cutlass::layout::ColumnMajor,E,cutlass::layout::RowMajor,E,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm75,cutlass::gemm::GemmShape<64,128,32>,cutlass::gemm::GemmShape<32,64,32>,cutlass::gemm::GemmShape<16,8,8>,Op,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,8,8>;
int main(){constexpr int m=64,n=256,k=1024;std::vector<half>a(m*k,__float2half(.015625f)),b(n*k,__float2half(.0078125f)),r(m*n,__float2half(.25f)),o(m*n);half *da,*db,*dr,*dout;CUDA_CHECK(cudaMalloc(&da,a.size()*2));CUDA_CHECK(cudaMalloc(&db,b.size()*2));CUDA_CHECK(cudaMalloc(&dr,r.size()*2));CUDA_CHECK(cudaMalloc(&dout,o.size()*2));CUDA_CHECK(cudaMemcpy(da,a.data(),a.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(db,b.data(),b.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dr,r.data(),r.size()*2,cudaMemcpyHostToDevice));G op;auto s=t4chain::cutlass_down_residual(op,m,n,k,da,db,dr,dout,.5f,nullptr);if(s!=cutlass::Status::kSuccess)return 2;CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaMemcpy(o.data(),dout,o.size()*2,cudaMemcpyDeviceToHost));float expected=.25f+.5f*k*.015625f*.0078125f,max_error=0;for(auto v:o)max_error=fmaxf(max_error,fabsf(expected-__half2float(v)));std::printf("down_residual max_abs_error=%.8f\n",max_error);return max_error<.001f?0:3;}
