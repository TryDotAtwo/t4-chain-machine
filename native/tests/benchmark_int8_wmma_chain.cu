#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));return 1;}}while(0)
#ifndef CHAIN_WIDTH
#define CHAIN_WIDTH 1280
#endif
#ifndef CHAIN_ITERATIONS
#define CHAIN_ITERATIONS 5
#endif

__global__ void int8_wmma_step(const std::int8_t* input,const std::int8_t* weight,
                               const std::int8_t* bias,std::int8_t* output,int rows,int width){
  using namespace nvcuda;extern __shared__ std::int32_t tiles[];int warp=threadIdx.x/32;
  int row0=blockIdx.x*16,column0=(blockIdx.y*8+warp)*16;if(row0>=rows||column0>=width)return;
  wmma::fragment<wmma::accumulator,16,16,16,int> accumulator;wmma::fill_fragment(accumulator,0);
  for(int k0=0;k0<width;k0+=16){
    wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::col_major> b;
    wmma::load_matrix_sync(a,input+row0*width+k0,width);
    wmma::load_matrix_sync(b,weight+column0*width+k0,width);
    wmma::mma_sync(accumulator,a,b,accumulator);
  }
  wmma::store_matrix_sync(tiles+warp*16,accumulator,128,wmma::mem_row_major);__syncthreads();
  for(int i=threadIdx.x;i<16*128;i+=blockDim.x){int row=i/128,column=blockIdx.y*128+i%128;if(column<width){int value=(tiles[i]>>7)+int(bias[column]);value=value<-127?-127:(value>127?127:value);output[(row0+row)*width+column]=static_cast<std::int8_t>(value);}}
}

int main(){
  constexpr int parents=4096,tokens=4,rows=parents*tokens,w=CHAIN_WIDTH,iterations=CHAIN_ITERATIONS;
  std::int8_t *ping=nullptr,*pong=nullptr,*weights=nullptr,*biases=nullptr;CUDA_CHECK(cudaMalloc(&ping,rows*w));CUDA_CHECK(cudaMalloc(&pong,rows*w));CUDA_CHECK(cudaMalloc(&weights,2*w*w));CUDA_CHECK(cudaMalloc(&biases,32*w));CUDA_CHECK(cudaMemset(ping,0,rows*w));CUDA_CHECK(cudaMemset(pong,0,rows*w));CUDA_CHECK(cudaMemset(weights,0,2*w*w));CUDA_CHECK(cudaMemset(biases,0,32*w));
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));dim3 grid((rows+15)/16,(w+127)/128);
  auto invoke=[&](const std::int8_t*src,std::int8_t*dst,int step){int8_wmma_step<<<grid,256,16*128*sizeof(std::int32_t),stream>>>(src,weights+(step&1)*w*w,biases+step*w,dst,rows,w);return cudaGetLastError();};
  for(int calls:{4,8,16,32}){
    for(int warm=0;warm<3;++warm){std::int8_t*src=ping,*dst=pong;for(int c=0;c<calls;++c){CUDA_CHECK(invoke(src,dst,c));auto*tmp=src;src=dst;dst=tmp;}}CUDA_CHECK(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));std::int8_t*src=ping,*dst=pong;for(int c=0;c<calls;++c){CUDA_CHECK(invoke(src,dst,c));auto*tmp=src;src=dst;dst=tmp;}CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<iterations;++i)CUDA_CHECK(cudaGraphLaunch(exec,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));constexpr double ops_call=4.0*2.0*w*w;double tops=parents*calls*ops_call*iterations/(ms*1e9);double states=parents*iterations*1000.0/ms;std::printf("int8_wmma_chain width=%d cells=2 calls=%d elapsed_ms=%.3f states_per_second=%.1f useful_tops=%.3f\n",w,calls,ms,states,tops);CUDA_CHECK(cudaEventDestroy(stop));CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));
  }
  CUDA_CHECK(cudaStreamDestroy(stream));CUDA_CHECK(cudaFree(biases));CUDA_CHECK(cudaFree(weights));CUDA_CHECK(cudaFree(pong));CUDA_CHECK(cudaFree(ping));return 0;
}
