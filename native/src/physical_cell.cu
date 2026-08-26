#include "t4chain_cuda.h"
#include "t4chain_persistent.h"
#include <algorithm>
#include <cfloat>
#include <mma.h>
namespace t4chain { namespace {
constexpr int P=16,T=4,W=64,D=32,F=96,Q=P*T*W,KV=P*T*D;
__device__ __forceinline__ float dec(const std::uint8_t*p,const std::uint8_t*s,int i){constexpr float l[8]={0,.5f,1,1.5f,2,3,4,6};auto b=p[i>>1],e=s[i>>5];int c=(i&1)?b>>4:b&15;float scale=__uint_as_float(e?std::uint32_t(e)<<23:0x00400000u);return(c&8?-1.f:1.f)*l[c&7]*scale;}
__device__ __forceinline__ float warp_sum(float x){for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);return __shfl_sync(0xffffffff,x,0);}
__device__ void project(const half*x,const half*w,float*y,int n){using namespace nvcuda;int warp=threadIdx.x/32,nt=n/16;if(warp>=4*nt)return;int tm=warp/nt,tn=warp%nt;wmma::fragment<wmma::accumulator,16,16,16,float> c;wmma::fill_fragment(c,0.f);for(int k=0;k<W;k+=16){wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;wmma::load_matrix_sync(a,x+tm*16*W+k,W);wmma::load_matrix_sync(b,w+tn*16*W+k,W);wmma::mma_sync(c,a,b,c);}wmma::store_matrix_sync(y+tm*16*n+tn*16,c,n,wmma::mem_row_major);}
__device__ void project_tiles2(const half*x,const half*w,float*y,int width){using namespace nvcuda;int warp=threadIdx.x/32;if(warp>=8)return;int nt=warp/4,mt=warp%4;wmma::fragment<wmma::accumulator,16,16,16,float> c;wmma::fill_fragment(c,0.f);for(int k0=0;k0<width;k0+=16){wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;wmma::load_matrix_sync(a,x+mt*16*width+k0,width);wmma::load_matrix_sync(b,w+nt*width*16+k0,width);wmma::mma_sync(c,a,b,c);}wmma::store_matrix_sync(y+nt*64*16+mt*16*16,c,16,wmma::mem_row_major);}
__global__ void cell(PhysicalCellArgs a){extern __shared__ __align__(16) unsigned char raw[];half*x=reinterpret_cast<half*>(raw);float*q=reinterpret_cast<float*>(x+Q),*k=q+Q,*v=k+KV;int lp=threadIdx.x/32,lane=threadIdx.x&31,tiles=(a.parent_count+P-1)/P;
 for(int tile=blockIdx.x;tile<tiles;tile+=gridDim.x){
  for(int i=threadIdx.x;i<Q;i+=blockDim.x){int p=tile*P+i/(T*W),f=i%W;q[i]=p<a.parent_count?__half2float(a.hidden[p*T*W+i%(T*W)])+__half2float(a.step_embedding[f]):0.f;}__syncthreads();
  if(tile*P+lp<a.parent_count)for(int t=0;t<T;++t){int b=(lp*T+t)*W;float x0=q[b+lane],x1=q[b+lane+32],inv=rsqrtf(warp_sum(x0*x0+x1*x1)/W+.0009765625f);x[b+lane]=__float2half_rn(x0*inv*__half2float(a.attention_norm[lane]));x[b+lane+32]=__float2half_rn(x1*inv*__half2float(a.attention_norm[lane+32]));}__syncthreads();
  project(x,a.q_weight,q,W);__syncthreads();project(x,a.k_weight,k,D);__syncthreads();project(x,a.v_weight,v,D);__syncthreads();float*prob=v+KV;
  for(int i=threadIdx.x;i<P*2*T;i+=blockDim.x){int l=i/(2*T),h=(i/T)%2,query=i%T;float z[T],mx=-FLT_MAX,den=0;for(int key=0;key<=query;++key){float s=0;for(int j=0;j<D;++j)s+=q[(l*T+query)*W+h*D+j]*k[(l*T+key)*D+j];z[key]=s*.1767766952966369f;mx=fmaxf(mx,z[key]);}for(int key=0;key<=query;++key)den+=expf(z[key]-mx);for(int key=0;key<T;++key)prob[((l*2+h)*T+query)*T+key]=key<=query?expf(z[key]-mx)/den:0.f;}__syncthreads();
  for(int i=threadIdx.x;i<Q;i+=blockDim.x){int l=i/(T*W),tc=i%(T*W),query=tc/W,o=tc%W,h=o/D,d=o%D;float r=0;for(int key=0;key<=query;++key)r+=prob[((l*2+h)*T+query)*T+key]*v[(l*T+key)*D+d];x[i]=__float2half_rn(r);}__syncthreads();
  project(x,a.o_weight,q,W);__syncthreads();
  for(int i=threadIdx.x;i<Q;i+=blockDim.x){int l=i/(T*W),p=tile*P+l;x[i]=p<a.parent_count?__float2half_rn(__half2float(a.hidden[p*T*W+i%(T*W)])+a.attention_gate*q[i]):__float2half(0.f);}__syncthreads();
  float*mid=reinterpret_cast<float*>(x+Q);half*act=reinterpret_cast<half*>(mid+P*T*F);half*bt=act+P*T*F;float*tmp=reinterpret_cast<float*>(bt+F*32);
  if(tile*P+lp<a.parent_count)for(int t=0;t<T;++t){int b=(lp*T+t)*W;float x0=__half2float(x[b+lane]),x1=__half2float(x[b+lane+32]),inv=rsqrtf(warp_sum(x0*x0+x1*x1)/W+.0009765625f);act[b+lane]=__float2half_rn(x0*inv*__half2float(a.mlp_norm[lane]));act[b+lane+32]=__float2half_rn(x1*inv*__half2float(a.mlp_norm[lane+32]));}__syncthreads();
  for(int pass=0;pass<2;++pass)for(int n0=0;n0<F;n0+=32){const std::uint8_t*pw=pass?a.up_packed:a.gate_packed;const std::uint8_t*ps=pass?a.up_scales:a.gate_scales;for(int i=threadIdx.x;i<W*32;i+=blockDim.x){int col=i/W,in=i%W;bt[col*W+in]=__float2half_rn(dec(pw,ps,(n0+col)*W+in));}__syncthreads();project_tiles2(act,bt,tmp,W);__syncthreads();for(int i=threadIdx.x;i<P*T*32;i+=blockDim.x){int row=(i%(P*T*16))/16,col=i%16+(i/(P*T*16))*16,at=row*F+n0+col;if(pass)mid[at]=mid[at]/(1.f+expf(-mid[at]))*tmp[i];else mid[at]=tmp[i];}__syncthreads();}
  for(int i=threadIdx.x;i<P*T*F;i+=blockDim.x)act[i]=__float2half_rn(mid[i]);__syncthreads();
  for(int n0=0;n0<W;n0+=32){for(int i=threadIdx.x;i<F*32;i+=blockDim.x){int col=i/F,in=i%F;bt[col*F+in]=__float2half_rn(dec(a.down_packed,a.down_scales,(n0+col)*F+in));}__syncthreads();project_tiles2(act,bt,tmp,F);__syncthreads();for(int i=threadIdx.x;i<P*T*32;i+=blockDim.x){int row=(i%(P*T*16))/16,col=i%16+(i/(P*T*16))*16,p=tile*P+row/T;if(p<a.parent_count)a.output[p*T*W+(row%T)*W+n0+col]=__float2half_rn(__half2float(x[row*W+n0+col])+a.mlp_gate*tmp[i]);}__syncthreads();}
  __syncthreads();
 }}
}
cudaError_t configure_physical_cell(){auto e=cudaFuncSetAttribute(cell,cudaFuncAttributeMaxDynamicSharedMemorySize,Sm75PersistentLayout::kDynamicSharedBytes);return e==cudaSuccess?cudaFuncSetAttribute(cell,cudaFuncAttributePreferredSharedMemoryCarveout,100):e;}
cudaError_t launch_physical_cell(const PhysicalCellArgs&a,cudaStream_t s){if(!a.hidden||!a.step_embedding||!a.attention_norm||!a.q_weight||!a.k_weight||!a.v_weight||!a.o_weight||!a.mlp_norm||!a.gate_packed||!a.gate_scales||!a.up_packed||!a.up_scales||!a.down_packed||!a.down_scales||!a.output||a.parent_count<=0||a.sm_count<=0)return cudaErrorInvalidValue;int tiles=(a.parent_count+P-1)/P,blocks=std::min(a.sm_count,tiles);cell<<<blocks,Sm75PersistentLayout::kThreads,Sm75PersistentLayout::kDynamicSharedBytes,s>>>(a);return cudaGetLastError();}
}
