#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

#include "t4chain_recompute_mlp_sm75.h"

#define CUDA_CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)

int main(){
  constexpr int rows=1,width=256,ffn=1024;
  std::vector<half> x(rows*width),residual(rows*width),gate_up(2*ffn*width),down(width*ffn),actual(rows*width);
  for(size_t i=0;i<x.size();++i)x[i]=__float2half(float(int(i%13)-6)/32.f);
  for(size_t i=0;i<residual.size();++i)residual[i]=__float2half(float(int(i%7)-3)/32.f);
  for(size_t i=0;i<gate_up.size();++i)gate_up[i]=__float2half(float(int(i%11)-5)/256.f);
  for(size_t i=0;i<down.size();++i)down[i]=__float2half(float(int(i%9)-4)/256.f);
  half *dx,*dr,*dgu,*dd,*dout;
  CUDA_CHECK(cudaMalloc(&dx,x.size()*sizeof(half)));CUDA_CHECK(cudaMalloc(&dr,residual.size()*sizeof(half)));
  CUDA_CHECK(cudaMalloc(&dgu,gate_up.size()*sizeof(half)));CUDA_CHECK(cudaMalloc(&dd,down.size()*sizeof(half)));CUDA_CHECK(cudaMalloc(&dout,actual.size()*sizeof(half)));
  CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dr,residual.data(),residual.size()*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dgu,gate_up.data(),gate_up.size()*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dd,down.data(),down.size()*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(t4chain::launch_recompute_mlp_sm75(dx,dr,dgu,dd,dout,rows,.5f,nullptr));
  CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaMemcpy(actual.data(),dout,actual.size()*sizeof(half),cudaMemcpyDeviceToHost));
  float max_error=0.f;
  for(int row=0;row<rows;++row)for(int out=0;out<width;++out){float sum=0.f;for(int f=0;f<ffn;++f){float g=0.f,u=0.f;for(int d=0;d<width;++d){float value=__half2float(x[row*width+d]);g+=value*__half2float(gate_up[f*width+d]);u+=value*__half2float(gate_up[(ffn+f)*width+d]);}float a=__half2float(__float2half_rn((g/(1.f+std::exp(-g)))*u));sum+=a*__half2float(down[out*ffn+f]);}float ref=__half2float(__float2half_rn(__half2float(residual[row*width+out])+.5f*sum));max_error=fmaxf(max_error,fabsf(ref-__half2float(actual[row*width+out])));}
  std::printf("recompute_mlp_sm75 max_abs_error=%.8f\n",max_error);
  return max_error<=0.01f?0:2;
}
