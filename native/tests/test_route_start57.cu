#include "t4chain_e2e57_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;} } while(0)

int main() {
  constexpr int Width=256, Rows=3, Count=Width*Rows;
  std::vector<half> input(Count), embedding(Width), weight(Width);
  for(int i=0;i<Count;++i) input[i]=__float2half((i%19-9)*0.03125f);
  for(int i=0;i<Width;++i){embedding[i]=__float2half((i%7-3)*0.015625f);weight[i]=__float2half(0.75f+(i%5)*0.0625f);}
  half *d_input,*d_embedding,*d_weight,*d_candidate,*d_origin;
  CHECK(cudaMalloc(&d_input,Count*sizeof(half)));CHECK(cudaMalloc(&d_embedding,Width*sizeof(half)));
  CHECK(cudaMalloc(&d_weight,Width*sizeof(half)));CHECK(cudaMalloc(&d_candidate,Count*sizeof(half)));
  CHECK(cudaMalloc(&d_origin,Count*sizeof(half)));CHECK(cudaMemcpy(d_input,input.data(),Count*sizeof(half),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_embedding,embedding.data(),Width*sizeof(half),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(d_weight,weight.data(),Width*sizeof(half),cudaMemcpyHostToDevice));
  t4chain::e2e57::route_start_rmsnorm<Width><<<Rows,256>>>(d_input,d_embedding,d_weight,d_candidate,d_origin,Rows);
  CHECK(cudaDeviceSynchronize());
  std::vector<half> candidate(Count),origin(Count);CHECK(cudaMemcpy(candidate.data(),d_candidate,Count*sizeof(half),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(origin.data(),d_origin,Count*sizeof(half),cudaMemcpyDeviceToHost));
  for(int row=0;row<Rows;++row){float square=0.f;for(int col=0;col<Width;++col){float v=__half2float(input[row*Width+col])+__half2float(embedding[col]);square+=v*v;}float inv=rsqrtf(square/Width+1e-5f);for(int col=0;col<Width;++col){int at=row*Width+col;float want=(__half2float(input[at])+__half2float(embedding[col]))*inv*__half2float(weight[col]);if(__half2float(origin[at])!=__half2float(input[at])||fabsf(__half2float(candidate[at])-want)>0.002f){std::fprintf(stderr,"route start mismatch row=%d col=%d\n",row,col);return 2;}}}
  std::puts("route_start57_fused_parity_ok");return 0;
}
