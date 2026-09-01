#include "t4chain_qkv_sm75.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(call) do { const auto error=(call); if(error!=cudaSuccess) { \
  std::fprintf(stderr,"FAIL %s: %s line=%d\n",#call,cudaGetErrorString(error),__LINE__); \
  return 1; } } while(0)

namespace {
constexpr int K=256,N=320,Guard=8;

struct Buffer {
  half* pointer=nullptr;
  ~Buffer() { if(pointer) cudaFree(pointer); }
  cudaError_t allocate(size_t count) { return cudaMalloc(&pointer,count*sizeof(half)); }
};

std::uint32_t random_u32(std::uint32_t& state) {
  state^=state<<13; state^=state>>17; state^=state<<5; return state;
}

int check_case(int rows,cudaStream_t stream,bool benchmark=false) {
  const size_t input_count=size_t(rows)*K,weight_count=size_t(N)*K;
  const size_t output_count=size_t(rows)*N;
  std::uint32_t seed=12345u+rows;
  std::vector<half> input(input_count),weight(weight_count);
  for(auto& value:input) value=__float2half_rn(
      (float(random_u32(seed)>>8)*(1.f/16777216.f)*2.f-1.f)*.2f);
  for(auto& value:weight) value=__float2half_rn(
      (float(random_u32(seed)>>8)*(1.f/16777216.f)*2.f-1.f)*.05f);
  const half sentinel=__ushort_as_half(0x7bff);
  std::vector<half> guarded(output_count+2*Guard,sentinel);
  Buffer d_input,d_weight,d_control,d_candidate;
  CHECK(d_input.allocate(input_count));CHECK(d_weight.allocate(weight_count));
  CHECK(d_control.allocate(output_count));CHECK(d_candidate.allocate(guarded.size()));
  CHECK(cudaMemcpyAsync(d_input.pointer,input.data(),input_count*sizeof(half),
                        cudaMemcpyHostToDevice,stream));
  CHECK(cudaMemcpyAsync(d_weight.pointer,weight.data(),weight_count*sizeof(half),
                        cudaMemcpyHostToDevice,stream));
  CHECK(cudaMemcpyAsync(d_candidate.pointer,guarded.data(),guarded.size()*sizeof(half),
                        cudaMemcpyHostToDevice,stream));
  half* candidate=d_candidate.pointer+Guard;
  CHECK(t4chain::qkv_sm75::launch_qkv_n256_sm75(
      d_input.pointer,d_weight.pointer,d_control.pointer,rows,stream));
  CHECK(cudaStreamSynchronize(stream));
  std::vector<half> expected(output_count);
  CHECK(cudaMemcpy(expected.data(),d_control.pointer,output_count*sizeof(half),
                   cudaMemcpyDeviceToHost));

  auto launch_candidate=[&] {
    return t4chain::qkv_sm75::launch_qkv_n128_sm75(
        d_input.pointer,d_weight.pointer,candidate,rows,stream);
  };
  cudaGraph_t candidate_graph{};cudaGraphExec_t candidate_exec{};
  CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  CHECK(launch_candidate());
  CHECK(cudaStreamEndCapture(stream,&candidate_graph));
  size_t nodes=0;CHECK(cudaGraphGetNodes(candidate_graph,nullptr,&nodes));
  if(nodes!=1) { std::fprintf(stderr,"FAIL candidate graph nodes=%zu\n",nodes);return 2; }
  CHECK(cudaGraphInstantiate(&candidate_exec,candidate_graph,nullptr,nullptr,0));

  for(int captured=0;captured<2;++captured) {
    CHECK(cudaMemcpyAsync(d_candidate.pointer,guarded.data(),guarded.size()*sizeof(half),
                          cudaMemcpyHostToDevice,stream));
    if(captured) CHECK(cudaGraphLaunch(candidate_exec,stream));
    else CHECK(launch_candidate());
    CHECK(cudaStreamSynchronize(stream));
    std::vector<half> output(guarded.size());
    CHECK(cudaMemcpy(output.data(),d_candidate.pointer,output.size()*sizeof(half),
                     cudaMemcpyDeviceToHost));
    const bool exact=std::memcmp(output.data()+Guard,expected.data(),
                                 output_count*sizeof(half))==0;
    bool guards=true,finite=true;
    for(int index=0;index<Guard;++index)
      guards=guards&&__half_as_ushort(output[index])==__half_as_ushort(sentinel)&&
             __half_as_ushort(output[Guard+output_count+index])==
                 __half_as_ushort(sentinel);
    for(size_t index=0;index<output_count;++index)
      finite=finite&&std::isfinite(__half2float(output[Guard+index]));
    std::printf("qkv_n128 rows=%d phase=%s byte_exact=%d guards=%d finite=%d %s\n",
                rows,captured?"captured":"eager",exact,guards,finite,
                exact&&guards&&finite?"PASS":"FAIL");
    if(!exact||!guards||!finite)return 2;
  }

  if(benchmark) {
    cudaGraph_t graphs[2]{};cudaGraphExec_t execs[2]{};
    auto launch_variant=[&](int variant) {
      return variant?t4chain::qkv_sm75::launch_qkv_n128_sm75(
          d_input.pointer,d_weight.pointer,candidate,rows,stream):
          t4chain::qkv_sm75::launch_qkv_n256_sm75(
          d_input.pointer,d_weight.pointer,d_control.pointer,rows,stream);
    };
    for(int variant=0;variant<2;++variant) {
      CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      CHECK(launch_variant(variant));
      CHECK(cudaStreamEndCapture(stream,&graphs[variant]));
      size_t graph_nodes=0;CHECK(cudaGraphGetNodes(graphs[variant],nullptr,&graph_nodes));
      if(graph_nodes!=1)return 2;
      CHECK(cudaGraphInstantiate(&execs[variant],graphs[variant],nullptr,nullptr,0));
    }
    for(int warm=0;warm<5;++warm)for(int variant=0;variant<2;++variant)
      CHECK(cudaGraphLaunch(execs[variant],stream));
    CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t begin{},end{};CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));
    constexpr int Repeats=10;
    const char* names[2]={"qkv_n256_control","qkv_n128"};
    for(int sample=0;sample<8;++sample)for(int order=0;order<2;++order) {
      const int variant=(sample+order)&1;
      CHECK(cudaEventRecord(begin,stream));
      for(int repeat=0;repeat<Repeats;++repeat)
        CHECK(cudaGraphLaunch(execs[variant],stream));
      CHECK(cudaEventRecord(end,stream));CHECK(cudaEventSynchronize(end));
      float elapsed=0;CHECK(cudaEventElapsedTime(&elapsed,begin,end));
      const double ms=elapsed/Repeats;
      const long long flops=2ll*rows*N*K;
      std::printf("{\"stage\":\"qkv_n128\",\"variant\":\"%s\","
                  "\"rows\":%d,\"sample\":%d,\"order\":%d,"
                  "\"repeats\":%d,\"ms\":%.9f,\"gemm_flops\":%lld,"
                  "\"gemm_work_tflops\":%.9f}\n",names[variant],rows,sample,
                  order,Repeats,ms,flops,flops/(ms*1e9));
    }
    CHECK(cudaEventDestroy(begin));CHECK(cudaEventDestroy(end));
    for(int variant=0;variant<2;++variant) {
      CHECK(cudaGraphExecDestroy(execs[variant]));CHECK(cudaGraphDestroy(graphs[variant]));
    }
  }
  CHECK(cudaGraphExecDestroy(candidate_exec));CHECK(cudaGraphDestroy(candidate_graph));
  return 0;
}
}  // namespace

int main(int argc,char** argv) {
  const bool benchmark=argc==2&&std::strcmp(argv[1],"--benchmark")==0;
  const bool quick=argc==2&&std::strcmp(argv[1],"--quick")==0;
  if(argc>1&&!benchmark&&!quick)return 2;
  cudaStream_t stream{};CHECK(cudaStreamCreate(&stream));
  if(benchmark) {
    for(int batch:{64,256,4096})
      if(const int status=check_case(batch*57,stream,true))return status;
  } else {
    const std::vector<int> rows=quick?std::vector<int>{1,129,1767}:
        std::vector<int>{1,17,57,127,128,129,456,1767};
    for(int row:rows)if(const int status=check_case(row,stream))return status;
    Buffer dummy;CHECK(dummy.allocate(1024));
    if(t4chain::qkv_sm75::launch_qkv_n128_sm75(
          nullptr,dummy.pointer,dummy.pointer,1,stream)!=cudaErrorInvalidValue||
       t4chain::qkv_sm75::launch_qkv_n128_sm75(
          dummy.pointer,dummy.pointer,dummy.pointer,0,stream)!=cudaErrorInvalidValue||
       t4chain::qkv_sm75::launch_qkv_n128_sm75(
          dummy.pointer+1,dummy.pointer,dummy.pointer,1,stream)!=cudaErrorInvalidValue) {
      std::fprintf(stderr,"FAIL invalid contract\n");return 2;
    }
  }
  CHECK(cudaStreamDestroy(stream));
  std::printf("qkv_n128 all_cases=PASS\n");
  return 0;
}
