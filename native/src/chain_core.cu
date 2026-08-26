#include "t4chain_cuda.h"
#include "t4chain_persistent.h"
#include <algorithm>
#include <cfloat>
#include <mma.h>
namespace t4chain { namespace {
constexpr int P=16,T=4,W=64,D=32,F=96,Q=P*T*W,KV=P*T*D;
__device__ __forceinline__ float dec(const std::uint8_t*p,const std::uint8_t*s,int i){constexpr float l[8]={0,.5f,1,1.5f,2,3,4,6};auto b=p[i>>1],e=s[i>>5];int c=(i&1)?b>>4:b&15;float scale=__uint_as_float(e?std::uint32_t(e)<<23:0x00400000u);return(c&8?-1.f:1.f)*l[c&7]*scale;}
__device__ __forceinline__ float ws(float x){for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);return __shfl_sync(0xffffffff,x,0);}
__device__ void proj(const half*x,const half*w,float*y,int n){using namespace nvcuda;int wp=threadIdx.x/32,nt=n/16;if(wp>=4*nt)return;int tm=wp/nt,tn=wp%nt;wmma::fragment<wmma::accumulator,16,16,16,float>c;wmma::fill_fragment(c,0.f);for(int z=0;z<W;z+=16){wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>aa;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>bb;wmma::load_matrix_sync(aa,x+tm*16*W+z,W);wmma::load_matrix_sync(bb,w+tn*16*W+z,W);wmma::mma_sync(c,aa,bb,c);}wmma::store_matrix_sync(y+tm*16*n+tn*16,c,n,wmma::mem_row_major);}
__device__ void tiles2(const half*x,const half*w,float*y,int width){using namespace nvcuda;int wp=threadIdx.x/32;if(wp>=8)return;int nt=wp/4,mt=wp%4;wmma::fragment<wmma::accumulator,16,16,16,float>c;wmma::fill_fragment(c,0.f);for(int z=0;z<width;z+=16){wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>aa;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>bb;wmma::load_matrix_sync(aa,x+mt*16*width+z,width);wmma::load_matrix_sync(bb,w+nt*width*16+z,width);wmma::mma_sync(c,aa,bb,c);}wmma::store_matrix_sync(y+nt*64*16+mt*16*16,c,16,wmma::mem_row_major);}
__global__ void chain(ChainCoreArgs a){extern __shared__ __align__(16) unsigned char raw[];half*x=reinterpret_cast<half*>(raw);float*q=reinterpret_cast<float*>(x+Q),*k=q+Q,*v=k+KV;half*saved=reinterpret_cast<half*>(v+KV);half origin[8];int lp=threadIdx.x/32,lane=threadIdx.x&31,tiles=(a.parent_count+P-1)/P;
 for(int group=blockIdx.x;group<tiles;group+=gridDim.x){for(int i=threadIdx.x;i<Q;i+=blockDim.x){int p=group*P+i/(T*W);x[i]=p<a.parent_count?a.hidden[p*T*W+i%(T*W)]:__float2half(0.f);}__syncthreads();
  for(int step=0;step<a.step_count;++step){int cid=a.cell_ids[step];const half*an=a.attention_norms+step*W,*qw=a.q_weights+cid*W*W,*kw=a.k_weights+cid*D*W,*vw=a.v_weights+cid*D*W,*ow=a.o_weights+cid*W*W,*mn=a.mlp_norms+step*W;const std::uint8_t*gp=a.gate_packed+cid*(F*W/2),*gs=a.gate_scales+cid*(F*W/32),*up=a.up_packed+cid*(F*W/2),*us=a.up_scales+cid*(F*W/32),*dp=a.down_packed+cid*(W*F/2),*ds=a.down_scales+cid*(W*F/32);const half*emb=a.step_embeddings+step*W;int flags=a.step_flags[step];
   if(flags&1){const half*re=a.route_embeddings+step*W;for(int t=0;t<T;++t){origin[t*2]=x[(lp*T+t)*W+lane];origin[t*2+1]=x[(lp*T+t)*W+lane+32];}for(int i=threadIdx.x;i<Q;i+=blockDim.x)q[i]=__half2float(x[i])+__half2float(re[i%W]);__syncthreads();if(group*P+lp<a.parent_count)for(int t=0;t<T;++t){int b=(lp*T+t)*W;float a0=q[b+lane],a1=q[b+lane+32],iv=rsqrtf(ws(a0*a0+a1*a1)/W+1e-6f);x[b+lane]=__float2half_rn(a0*iv*__half2float(an[lane]));x[b+lane+32]=__float2half_rn(a1*iv*__half2float(an[lane+32]));}__syncthreads();}
   for(int i=threadIdx.x;i<Q;i+=blockDim.x){saved[i]=x[i];q[i]=__half2float(x[i])+__half2float(emb[i%W]);}__syncthreads();
   if(group*P+lp<a.parent_count)for(int t=0;t<T;++t){int b=(lp*T+t)*W;float a0=q[b+lane],a1=q[b+lane+32],iv=rsqrtf(ws(a0*a0+a1*a1)/W+.0009765625f);x[b+lane]=__float2half_rn(a0*iv*__half2float(an[lane]));x[b+lane+32]=__float2half_rn(a1*iv*__half2float(an[lane+32]));}__syncthreads();
   proj(x,qw,q,W);__syncthreads();proj(x,kw,k,D);__syncthreads();proj(x,vw,v,D);__syncthreads();float*prob=reinterpret_cast<float*>(saved+Q);
   for(int i=threadIdx.x;i<P*2*T;i+=blockDim.x){int l=i/(2*T),h=(i/T)%2,query=i%T;float z[T],mx=-FLT_MAX,den=0;for(int key=0;key<=query;++key){float s=0;for(int j=0;j<D;++j)s+=q[(l*T+query)*W+h*D+j]*k[(l*T+key)*D+j];z[key]=s*.1767766952966369f;mx=fmaxf(mx,z[key]);}for(int key=0;key<=query;++key)den+=expf(z[key]-mx);for(int key=0;key<T;++key)prob[((l*2+h)*T+query)*T+key]=key<=query?expf(z[key]-mx)/den:0.f;}__syncthreads();
   for(int i=threadIdx.x;i<Q;i+=blockDim.x){int l=i/(T*W),tc=i%(T*W),query=tc/W,o=tc%W,h=o/D,d=o%D;float r=0;for(int key=0;key<=query;++key)r+=prob[((l*2+h)*T+query)*T+key]*v[(l*T+key)*D+d];x[i]=__float2half_rn(r);}__syncthreads();
   proj(x,ow,q,W);__syncthreads();for(int i=threadIdx.x;i<Q;i+=blockDim.x)x[i]=__float2half_rn(__half2float(saved[i])+a.attention_gates[step]*q[i]);__syncthreads();
   float*mid=reinterpret_cast<float*>(x+Q);half*act=reinterpret_cast<half*>(mid+P*T*F);half*bt=act+P*T*F;float*tmp=reinterpret_cast<float*>(bt+F*32);
   if(group*P+lp<a.parent_count)for(int t=0;t<T;++t){int b=(lp*T+t)*W;float a0=__half2float(x[b+lane]),a1=__half2float(x[b+lane+32]),iv=rsqrtf(ws(a0*a0+a1*a1)/W+.0009765625f);act[b+lane]=__float2half_rn(a0*iv*__half2float(mn[lane]));act[b+lane+32]=__float2half_rn(a1*iv*__half2float(mn[lane+32]));}__syncthreads();
   for(int pass=0;pass<2;++pass)for(int n0=0;n0<F;n0+=32){const std::uint8_t*pw=pass?up:gp,*ps=pass?us:gs;for(int i=threadIdx.x;i<W*32;i+=blockDim.x){int col=i/W,in=i%W;bt[col*W+in]=__float2half_rn(dec(pw,ps,(n0+col)*W+in));}__syncthreads();tiles2(act,bt,tmp,W);__syncthreads();for(int i=threadIdx.x;i<P*T*32;i+=blockDim.x){int row=(i%(P*T*16))/16,col=i%16+(i/(P*T*16))*16,at=row*F+n0+col;if(pass)mid[at]=mid[at]/(1+expf(-mid[at]))*tmp[i];else mid[at]=tmp[i];}__syncthreads();}
   for(int i=threadIdx.x;i<P*T*F;i+=blockDim.x)act[i]=__float2half_rn(mid[i]);__syncthreads();for(int n0=0;n0<W;n0+=32){for(int i=threadIdx.x;i<F*32;i+=blockDim.x){int col=i/F,in=i%F;bt[col*F+in]=__float2half_rn(dec(dp,ds,(n0+col)*F+in));}__syncthreads();tiles2(act,bt,tmp,F);__syncthreads();for(int i=threadIdx.x;i<P*T*32;i+=blockDim.x){int row=(i%(P*T*16))/16,col=i%16+(i/(P*T*16))*16,p=group*P+row/T;if(p<a.parent_count)x[row*W+n0+col]=__float2half_rn(__half2float(x[row*W+n0+col])+a.mlp_gates[step]*tmp[i]);}__syncthreads();}
   if(flags&2){float rg=a.route_gates[step];if(group*P+lp<a.parent_count)for(int t=0;t<T;++t){int b=(lp*T+t)*W;float o0=__half2float(origin[t*2]),o1=__half2float(origin[t*2+1]),m0=o0+rg*(__half2float(x[b+lane])-o0),m1=o1+rg*(__half2float(x[b+lane+32])-o1);float cur=ws(m0*m0+m1*m1)/W,ref=ws(o0*o0+o1*o1)/W,scale=sqrtf((ref+1e-6f)/(cur+1e-6f));x[b+lane]=__float2half_rn(m0*scale);x[b+lane+32]=__float2half_rn(m1*scale);}__syncthreads();}
  }
  for(int i=threadIdx.x;i<Q;i+=blockDim.x){int p=group*P+i/(T*W);if(p<a.parent_count)a.output[p*T*W+i%(T*W)]=x[i];}__syncthreads();
 }}
}
cudaError_t configure_chain_core(){auto e=cudaFuncSetAttribute(chain,cudaFuncAttributeMaxDynamicSharedMemorySize,Sm75PersistentLayout::kDynamicSharedBytes);return e==cudaSuccess?cudaFuncSetAttribute(chain,cudaFuncAttributePreferredSharedMemoryCarveout,100):e;}
cudaError_t launch_chain_core(const ChainCoreArgs&a,cudaStream_t s){if(!a.hidden||!a.step_embeddings||!a.attention_norms||!a.q_weights||!a.k_weights||!a.v_weights||!a.o_weights||!a.mlp_norms||!a.gate_packed||!a.gate_scales||!a.up_packed||!a.up_scales||!a.down_packed||!a.down_scales||!a.cell_ids||!a.attention_gates||!a.mlp_gates||!a.route_embeddings||!a.step_flags||!a.route_gates||!a.output||a.parent_count<=0||a.sm_count<=0||a.step_count<=0||a.cell_count<=0)return cudaErrorInvalidValue;int tiles=(a.parent_count+P-1)/P,blocks=std::min(a.sm_count,tiles);chain<<<blocks,Sm75PersistentLayout::kThreads,Sm75PersistentLayout::kDynamicSharedBytes,s>>>(a);return cudaGetLastError();}
}

#ifdef _WIN32
#define T4CHAIN_EXPORT __declspec(dllexport)
#else
#define T4CHAIN_EXPORT __attribute__((visibility("default")))
#endif
extern "C" T4CHAIN_EXPORT cudaError_t t4chain_launch_chain_core_abi(
    const t4chain::ChainCoreArgs* args, cudaStream_t stream) {
  if (!args) return cudaErrorInvalidValue;
  cudaError_t error = t4chain::configure_chain_core();
  return error == cudaSuccess ? t4chain::launch_chain_core(*args, stream) : error;
}
