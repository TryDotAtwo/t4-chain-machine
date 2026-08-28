#include "t4chain_cell57_sm75.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__); return 1; }} while(0)

int main() {
  using S=t4chain::cell57::Sm75Shape;
  using A=t4chain::cell57::ChainArgs;
  constexpr int parents=1;
  const size_t hidden_n=size_t(parents)*S::kTokens*S::kWidth;
  const size_t step_n=size_t(S::kSteps)*S::kWidth;
  const size_t qkv_n=size_t(S::kCells)*(S::kWidth+2*S::kHeadDim)*S::kWidth;
  const size_t o_n=size_t(S::kCells)*S::kWidth*S::kWidth;
  const size_t gu_n=size_t(S::kCells)*2*S::kFfn*S::kWidth;
  const size_t down_n=size_t(S::kCells)*S::kWidth*S::kFfn;
  half *input,*output,*step,*anorm,*mnorm,*qkv,*ow;
  std::uint8_t *gup,*gus,*dp,*ds; float *ag,*mg;
  auto ah=[](half**p,size_t n){return cudaMalloc(p,n*sizeof(half));};
  CUDA_CHECK(ah(&input,hidden_n));CUDA_CHECK(ah(&output,hidden_n));
  CUDA_CHECK(ah(&step,step_n));CUDA_CHECK(ah(&anorm,step_n));CUDA_CHECK(ah(&mnorm,step_n));
  CUDA_CHECK(ah(&qkv,qkv_n));CUDA_CHECK(ah(&ow,o_n));
  CUDA_CHECK(cudaMalloc(&gup,gu_n/2));CUDA_CHECK(cudaMalloc(&gus,gu_n/32));
  CUDA_CHECK(cudaMalloc(&dp,down_n/2));CUDA_CHECK(cudaMalloc(&ds,down_n/32));
  CUDA_CHECK(cudaMalloc(&ag,S::kSteps*sizeof(float)));CUDA_CHECK(cudaMalloc(&mg,S::kSteps*sizeof(float)));
  std::vector<half> host(hidden_n),ones(step_n,__float2half(1.f));
  for(size_t i=0;i<hidden_n;++i)host[i]=__float2half(float(int(i%31)-15)/16.f);
  CUDA_CHECK(cudaMemcpy(input,host.data(),hidden_n*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(step,0,step_n*sizeof(half)));CUDA_CHECK(cudaMemcpy(anorm,ones.data(),step_n*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(mnorm,ones.data(),step_n*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(qkv,0,qkv_n*sizeof(half)));CUDA_CHECK(cudaMemset(ow,0,o_n*sizeof(half)));
  CUDA_CHECK(cudaMemset(gup,0,gu_n/2));CUDA_CHECK(cudaMemset(gus,0,gu_n/32));CUDA_CHECK(cudaMemset(dp,0,down_n/2));CUDA_CHECK(cudaMemset(ds,0,down_n/32));
  CUDA_CHECK(cudaMemset(ag,0,S::kSteps*sizeof(float)));CUDA_CHECK(cudaMemset(mg,0,S::kSteps*sizeof(float)));
  A args{input,output,step,anorm,mnorm,qkv,ow,gup,gus,dp,ds,ag,mg,parents,1};
  CUDA_CHECK(t4chain::cell57::configure_chain());CUDA_CHECK(t4chain::cell57::launch_chain(args,0));CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<half> got(hidden_n);CUDA_CHECK(cudaMemcpy(got.data(),output,hidden_n*sizeof(half),cudaMemcpyDeviceToHost));
  for(size_t i=0;i<hidden_n;++i)if(__half2float(got[i])!=__half2float(host[i])){std::fprintf(stderr,"mismatch %zu\n",i);return 2;}
  // Non-zero sparse MXFP4 FFN: gate[j]=up[j]=x[j], down[j]=activation[j].
  std::vector<std::uint8_t> hgu(gu_n/2,0),hgs(gu_n/32,127),hdp(down_n/2,0),hds(down_n/32,127);
  auto set_code=[](std::vector<std::uint8_t>& packed,size_t index,std::uint8_t code){
    if(index&1)packed[index>>1]=(packed[index>>1]&0x0f)|(code<<4);
    else packed[index>>1]=(packed[index>>1]&0xf0)|code;
  };
  for(int cell=0;cell<S::kCells;++cell)for(int j=0;j<S::kWidth;++j){
    const size_t gu_base=size_t(cell)*2*S::kFfn*S::kWidth;
    set_code(hgu,gu_base+size_t(j)*S::kWidth+j,2);
    set_code(hgu,gu_base+size_t(S::kFfn+j)*S::kWidth+j,2);
    const size_t d_base=size_t(cell)*S::kWidth*S::kFfn;
    set_code(hdp,d_base+size_t(j)*S::kFfn+j,2);
  }
  std::vector<float> mlp_gates(S::kSteps,.03125f);
  CUDA_CHECK(cudaMemcpy(gup,hgu.data(),hgu.size(),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(gus,hgs.data(),hgs.size(),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dp,hdp.data(),hdp.size(),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(ds,hds.data(),hds.size(),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(mg,mlp_gates.data(),mlp_gates.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_CHECK(t4chain::cell57::launch_chain(args,0));CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got.data(),output,hidden_n*sizeof(half),cudaMemcpyDeviceToHost));
  std::vector<half> expected=host;
  for(int step_i=0;step_i<S::kSteps;++step_i)for(int row=0;row<S::kTokens;++row){
    float square=0.f;for(int col=0;col<S::kWidth;++col){float x=__half2float(expected[row*S::kWidth+col]);square+=x*x;}
    const float inv=1.f/std::sqrt(square/S::kWidth+1e-5f);
    for(int col=0;col<S::kWidth;++col){
      const float x=__half2float(expected[row*S::kWidth+col]);
      const half normalized=__float2half(x*inv);const float n=__half2float(normalized);
      const half activation=__float2half((n/(1.f+std::exp(-n)))*n);
      expected[row*S::kWidth+col]=__float2half(x+.03125f*__half2float(activation));
    }
  }
  float maximum=0.f;for(size_t i=0;i<hidden_n;++i)maximum=std::max(maximum,std::fabs(__half2float(got[i])-__half2float(expected[i])));
  if(maximum>.02f){std::fprintf(stderr,"mxfp4 ffn max error %.6f\n",maximum);return 3;}
  const float ffn_error=maximum;

  // Non-zero causal GQA: Q=K=0 makes the exact reference a prefix mean.
  std::vector<half> hqkv(qkv_n,__float2half(0.f)),how(o_n,__float2half(0.f));
  for(int cell=0;cell<S::kCells;++cell){
    const size_t qb=size_t(cell)*(S::kWidth+2*S::kHeadDim)*S::kWidth;
    const size_t ob=size_t(cell)*S::kWidth*S::kWidth;
    for(int d=0;d<S::kHeadDim;++d)hqkv[qb+size_t(S::kWidth+S::kHeadDim+d)*S::kWidth+d]=__float2half(1.f);
    for(int d=0;d<S::kWidth;++d)how[ob+size_t(d)*S::kWidth+d]=__float2half(1.f);
  }
  std::vector<float> attention_gates(S::kSteps,.015625f),zero_gates(S::kSteps,0.f);
  CUDA_CHECK(cudaMemcpy(input,host.data(),hidden_n*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qkv,hqkv.data(),qkv_n*sizeof(half),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(ow,how.data(),o_n*sizeof(half),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(gup,0,gu_n/2));CUDA_CHECK(cudaMemset(dp,0,down_n/2));
  CUDA_CHECK(cudaMemcpy(ag,attention_gates.data(),attention_gates.size()*sizeof(float),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(mg,zero_gates.data(),zero_gates.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_CHECK(t4chain::cell57::launch_chain(args,0));CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaMemcpy(got.data(),output,hidden_n*sizeof(half),cudaMemcpyDeviceToHost));
  expected=host;std::vector<half> normalized(hidden_n);
  for(int step_i=0;step_i<S::kSteps;++step_i){
    for(int row=0;row<S::kTokens;++row){float square=0.f;for(int col=0;col<S::kWidth;++col){float x=__half2float(expected[row*S::kWidth+col]);square+=x*x;}float inv=1.f/std::sqrt(square/S::kWidth+1e-5f);for(int col=0;col<S::kWidth;++col)normalized[row*S::kWidth+col]=__float2half(__half2float(expected[row*S::kWidth+col])*inv);}
    for(int query=0;query<S::kTokens;++query)for(int col=0;col<S::kWidth;++col){float sum=0.f;for(int key=0;key<=query;++key)sum+=__half2float(normalized[key*S::kWidth+(col%S::kHeadDim)]);half context=__float2half(sum/float(query+1));float x=__half2float(expected[query*S::kWidth+col]);expected[query*S::kWidth+col]=__float2half(x+.015625f*__half2float(context));}
  }
  maximum=0.f;size_t maximum_index=0;for(size_t i=0;i<hidden_n;++i){float error=std::fabs(__half2float(got[i])-__half2float(expected[i]));if(error>maximum){maximum=error;maximum_index=i;}}
  if(maximum>.025f){std::fprintf(stderr,"causal attention max error %.6f index=%zu token=%zu channel=%zu got=%.6f expected=%.6f\n",maximum,maximum_index,maximum_index/S::kWidth,maximum_index%S::kWidth,__half2float(got[maximum_index]),__half2float(expected[maximum_index]));return 4;}
  std::printf("cell57_chain_sm75_24step_identity_parity_ok mxfp4_ffn_parity_ok ffn_error=%.6f causal_attention_parity_ok attention_error=%.6f\n",ffn_error,maximum);return 0;
}
