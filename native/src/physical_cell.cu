#include "t4chain_cuda.h"
#include "t4chain_persistent.h"
#include <algorithm>

namespace t4chain { namespace {
constexpr int P=16,T=4,W=64,D=32,F=96,STRIDE=768;
__device__ __forceinline__ float dec(const std::uint8_t* p,const std::uint8_t* s,int i){
  constexpr float l[8]={0,.5f,1,1.5f,2,3,4,6}; auto b=p[i>>1]; int c=(i&1)?b>>4:b&15;
  return (c&8?-1.f:1.f)*l[c&7]*ldexpf(1.f,int(s[i>>5])-127);
}
__device__ __forceinline__ float warp_sum(float x){for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);return __shfl_sync(0xffffffff,x,0);}
__global__ void cell(PhysicalCellArgs a){extern __shared__ float mem[]; int lp=threadIdx.x>>5,lane=threadIdx.x&31;
  int tiles=(a.parent_count+P-1)/P;
  for(int tile=blockIdx.x;tile<tiles;tile+=gridDim.x){int parent=tile*P+lp;
    if(lp<P&&parent<a.parent_count){float* z=mem+lp*STRIDE; float* q=z;float* k=z+256;float* v=z+384;float* ctx=z+512;
      for(int t=0;t<T;++t){float x0=__half2float(a.hidden[(parent*T+t)*W+lane])+__half2float(a.step_embedding[lane]);float x1=__half2float(a.hidden[(parent*T+t)*W+lane+32])+__half2float(a.step_embedding[lane+32]);float inv=rsqrtf(warp_sum(x0*x0+x1*x1)/W+0.0009765625f);ctx[t*W+lane]=x0*inv*__half2float(a.attention_norm[lane]);ctx[t*W+lane+32]=x1*inv*__half2float(a.attention_norm[lane+32]);}
      for(int t=0;t<T;++t){for(int o=lane;o<W;o+=32){float sum=0;for(int i=0;i<W;++i)sum+=ctx[t*W+i]*__half2float(a.q_weight[o*W+i]);q[t*W+o]=sum;}float ks=0,vs=0;for(int i=0;i<W;++i){float x=ctx[t*W+i];ks+=x*__half2float(a.k_weight[lane*W+i]);vs+=x*__half2float(a.v_weight[lane*W+i]);}k[t*D+lane]=ks;v[t*D+lane]=vs;} __syncwarp();
      for(int h=0;h<2;++h)for(int t=0;t<T;++t){float logits[4],mx=-3.4e38f,den=0;for(int key=0;key<=t;++key){float s=0;for(int d=0;d<D;++d)s+=q[t*W+h*D+d]*k[key*D+d];logits[key]=s*.1767766953f;mx=fmaxf(mx,logits[key]);}for(int key=0;key<=t;++key)den+=expf(logits[key]-mx);float c=0;for(int key=0;key<=t;++key)c+=expf(logits[key]-mx)/den*v[key*D+lane];ctx[t*W+h*D+lane]=c;} __syncwarp();
      for(int t=0;t<T;++t)for(int o=lane;o<W;o+=32){float y=0;for(int i=0;i<W;++i)y+=ctx[t*W+i]*__half2float(a.o_weight[o*W+i]);q[t*W+o]=__half2float(a.hidden[(parent*T+t)*W+o])+a.attention_gate*y;} __syncwarp();
      float* mid=z+256;
      for(int t=0;t<T;++t){float inv=rsqrtf(warp_sum(q[t*W+lane]*q[t*W+lane]+q[t*W+lane+32]*q[t*W+lane+32])/W+0.0009765625f);for(int o=lane;o<F;o+=32){float g=0,u=0;for(int i=0;i<W;++i){float x=q[t*W+i]*inv*__half2float(a.mlp_norm[i]);g+=x*dec(a.gate_packed,a.gate_scales,o*W+i);u+=x*dec(a.up_packed,a.up_scales,o*W+i);}mid[t*F+o]=g/(1+expf(-g))*u;}} __syncwarp();
      for(int t=0;t<T;++t)for(int o=lane;o<W;o+=32){float y=0;for(int i=0;i<F;++i)y+=mid[t*F+i]*dec(a.down_packed,a.down_scales,o*F+i);a.output[(parent*T+t)*W+o]=__float2half_rn(q[t*W+o]+a.mlp_gate*y);}
    } __syncthreads();
  }
}
}
cudaError_t configure_physical_cell(){return cudaFuncSetAttribute(cell,cudaFuncAttributeMaxDynamicSharedMemorySize,Sm75PersistentLayout::kDynamicSharedBytes);}
cudaError_t launch_physical_cell(const PhysicalCellArgs&a,cudaStream_t s){
  if(!a.hidden||!a.step_embedding||!a.attention_norm||!a.q_weight||!a.k_weight||!a.v_weight||!a.o_weight||!a.mlp_norm||!a.gate_packed||!a.gate_scales||!a.up_packed||!a.up_scales||!a.down_packed||!a.down_scales||!a.output||a.parent_count<=0||a.sm_count<=0)return cudaErrorInvalidValue;
  int tiles=(a.parent_count+P-1)/P,blocks=std::min(a.sm_count,tiles);cell<<<blocks,Sm75PersistentLayout::kThreads,Sm75PersistentLayout::kDynamicSharedBytes,s>>>(a);return cudaGetLastError();
}
}
