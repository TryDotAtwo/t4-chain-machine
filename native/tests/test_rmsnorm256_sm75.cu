#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "t4chain_rmsnorm256_sm75.h"
#define CUDA_CHECK(x) do{auto e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
int main(){constexpr int rows=3,w=256;std::vector<half>x(rows*w),scale(w),out(rows*w);for(size_t i=0;i<x.size();++i)x[i]=__float2half(float(int(i%17)-8)/16.f);for(int i=0;i<w;++i)scale[i]=__float2half(.5f+float(i%5)/8.f);half *dx,*ds,*dout;CUDA_CHECK(cudaMalloc(&dx,x.size()*2));CUDA_CHECK(cudaMalloc(&ds,scale.size()*2));CUDA_CHECK(cudaMalloc(&dout,out.size()*2));CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(ds,scale.data(),scale.size()*2,cudaMemcpyHostToDevice));CUDA_CHECK(t4chain::launch_rmsnorm256_sm75(dx,ds,dout,rows,nullptr));CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaMemcpy(out.data(),dout,out.size()*2,cudaMemcpyDeviceToHost));float err=0;for(int r=0;r<rows;++r){float ss=0;for(int d=0;d<w;++d){float v=__half2float(x[r*w+d]);ss+=v*v;}float inv=1.f/std::sqrt(ss/w+1e-5f);for(int d=0;d<w;++d){float ref=__half2float(__float2half_rn(__half2float(x[r*w+d])*inv*__half2float(scale[d])));err=fmaxf(err,fabsf(ref-__half2float(out[r*w+d])));}}std::printf("rmsnorm256 max_abs_error=%.8f\n",err);return err<.001f?0:2;}
