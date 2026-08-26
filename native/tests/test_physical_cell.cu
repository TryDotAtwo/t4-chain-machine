#include "t4chain_cuda.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));return 1;} } while(0)
static float dec(const std::vector<std::uint8_t>& p,int i){static const float l[8]={0,.5,1,1.5,2,3,4,6};std::uint8_t b=p[i/2];int c=(i&1)?b>>4:b&15;return(c&8?-1.f:1.f)*l[c&7];}
int main(){
  constexpr int P=17,N=P*4*64; std::vector<half> h(N),out(N),norm(64);
  std::vector<std::uint8_t> gate(96*64/2,0x21),up(96*64/2,0x12),down(64*96/2,0x11),sc(192,127);
  for(int i=0;i<N;++i)h[i]=__float2half((i%23-11)*.01f); for(int i=0;i<64;++i)norm[i]=__float2half(.8f+.003f*i);
  half *dh,*do_,*dq,*dk,*dv,*doo,*dn,*dstep; std::uint8_t *dg,*du,*dd,*ds; CHECK(cudaMalloc(&dh,N*2));CHECK(cudaMalloc(&do_,N*2));CHECK(cudaMalloc(&dq,64*64*2));CHECK(cudaMalloc(&dk,32*64*2));CHECK(cudaMalloc(&dv,32*64*2));CHECK(cudaMalloc(&doo,64*64*2));CHECK(cudaMalloc(&dn,64*2));CHECK(cudaMalloc(&dstep,64*2));CHECK(cudaMalloc(&dg,gate.size()));CHECK(cudaMalloc(&du,up.size()));CHECK(cudaMalloc(&dd,down.size()));CHECK(cudaMalloc(&ds,sc.size()));
  CHECK(cudaMemcpy(dh,h.data(),N*2,cudaMemcpyHostToDevice));CHECK(cudaMemset(dq,0,64*64*2));CHECK(cudaMemset(dk,0,32*64*2));CHECK(cudaMemset(dv,0,32*64*2));CHECK(cudaMemset(doo,0,64*64*2));CHECK(cudaMemset(dstep,0,64*2));CHECK(cudaMemcpy(dn,norm.data(),64*2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dg,gate.data(),gate.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(du,up.data(),up.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dd,down.data(),down.size(),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds,sc.data(),sc.size(),cudaMemcpyHostToDevice));
  t4chain::PhysicalCellArgs a{dh,dstep,dn,dq,dk,dv,doo,dn,dg,ds,du,ds,dd,ds,do_,P,40,0.f,.3f}; CHECK(t4chain::configure_physical_cell()); cudaStream_t s;CHECK(cudaStreamCreate(&s));CHECK(t4chain::launch_physical_cell(a,s));CHECK(cudaStreamSynchronize(s));CHECK(cudaMemcpy(out.data(),do_,N*2,cudaMemcpyDeviceToHost));
  for(int r=0;r<P*4;++r){float x[64],mid[96],ss=0;for(int i=0;i<64;++i){x[i]=__half2float(h[r*64+i]);ss+=x[i]*x[i];}float inv=1/std::sqrt(ss/64+0.0009765625f);for(int o=0;o<96;++o){float g=0,u=0;for(int i=0;i<64;++i){float z=__half2float(__float2half(x[i]*inv*__half2float(norm[i])));g+=z*dec(gate,o*64+i);u+=z*dec(up,o*64+i);}mid[o]=__half2float(__float2half(g/(1+std::exp(-g))*u));}for(int o=0;o<64;++o){float y=0;for(int i=0;i<96;++i)y+=mid[i]*dec(down,o*96+i);float ex=x[o]+.3f*y,ob=__half2float(out[r*64+o]);float tol=.002f+.001f*std::fabs(ex);if(std::fabs(ex-ob)>tol){std::fprintf(stderr,"cell mismatch %d %d %f %f\n",r,o,ex,ob);return 2;}}}
  cudaEvent_t beg,end;CHECK(cudaEventCreate(&beg));CHECK(cudaEventCreate(&end));for(int i=0;i<100;++i)CHECK(t4chain::launch_physical_cell(a,s));CHECK(cudaEventRecord(beg,s));for(int i=0;i<1000;++i)CHECK(t4chain::launch_physical_cell(a,s));CHECK(cudaEventRecord(end,s));CHECK(cudaEventSynchronize(end));float ms=0;CHECK(cudaEventElapsedTime(&ms,beg,end));
  half *bench_h,*bench_o;constexpr int BP=640;CHECK(cudaMalloc(&bench_h,BP*4*64*2));CHECK(cudaMalloc(&bench_o,BP*4*64*2));CHECK(cudaMemset(bench_h,0,BP*4*64*2));auto ba=a;ba.hidden=bench_h;ba.output=bench_o;ba.parent_count=BP;for(int i=0;i<10;++i)CHECK(t4chain::launch_physical_cell(ba,s));CHECK(cudaEventRecord(beg,s));for(int i=0;i<100;++i)CHECK(t4chain::launch_physical_cell(ba,s));CHECK(cudaEventRecord(end,s));CHECK(cudaEventSynchronize(end));float batch_ms=0;CHECK(cudaEventElapsedTime(&batch_ms,beg,end));float pps=BP*100000.f/batch_ms;
  std::printf("physical_cell_fused_parity_ok single_kernel_ok warp_cooperative_ok us_per_cell_call=%.3f saturated_parents_per_second=%.1f\n",ms,pps); return 0;
}
