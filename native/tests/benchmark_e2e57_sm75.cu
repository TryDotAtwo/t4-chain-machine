#include "t4chain_e2e57.h"
#include "t4chain_beam_step57.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)

using namespace t4chain::e2e57;
namespace {
template<class T> T* alloc(size_t count, bool zero=true) {
  T* pointer=nullptr; cudaMalloc(&pointer,count*sizeof(T));
  if(zero) cudaMemset(pointer,0,count*sizeof(T)); return pointer;
}
half* ones(int count) {
  std::vector<half> host(count,__float2half(1.f)); half* device=alloc<half>(count,false);
  cudaMemcpy(device,host.data(),count*sizeof(half),cudaMemcpyHostToDevice); return device;
}
MatrixPair make_block(int width,int ffn) {
  return {alloc<half>(size_t(width+64)*width),alloc<half>(size_t(width)*width),
          alloc<half>(size_t(2)*ffn*width),alloc<half>(size_t(width)*ffn),
          ones(width),ones(width)};
}
}

int main() {
  constexpr int Parents=4096,Rows=Parents*kTokens;
  std::uint8_t* states=alloc<std::uint8_t>(size_t(Parents)*kStatePositions);
  half* scores=alloc<half>(size_t(Parents)*kActions);
  auto* positions=alloc<std::uint8_t>(56*3,false);
  auto* mask=alloc<std::uint8_t>(56*3,false);
  auto* types=alloc<std::uint8_t>(56,false);
  std::vector<std::uint8_t> hp(56*3),hm(56*3,1),ht(56);
  for(int i=0;i<56*3;++i)hp[i]=i%96; for(int i=0;i<56;++i)ht[i]=i%3;
  CUDA_CHECK(cudaMemcpy(positions,hp.data(),hp.size(),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(mask,hm.data(),hm.size(),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(types,ht.data(),ht.size(),cudaMemcpyHostToDevice));
  MatrixPair outer[kOuterBlocks],middle[kMiddleBlocks],core[kCoreCells];
  for(auto& block:outer)block=make_block(kOuterWidth,kOuterFfn);
  for(auto& block:middle)block=make_block(kMiddleWidth,kMiddleFfn);
  for(auto& block:core)block=make_block(kCoreWidth,kCoreFfn);
  std::vector<float> gates(kCoreCalls,.5f);
  ModelArgs model{}; model.states=states;model.scores=scores;model.parents=Parents;
  model.local_value_embedding=alloc<half>(18*kOuterWidth);
  model.piece_projection=alloc<half>(size_t(kOuterWidth)*3*kOuterWidth);
  model.piece_position_embedding=alloc<half>(56*kOuterWidth);
  model.piece_type_embedding=alloc<half>(3*kOuterWidth);
  model.cls_token=alloc<half>(kOuterWidth);model.input_norm=ones(kOuterWidth);
  model.piece_positions=positions;model.piece_mask=mask;model.piece_types=types;
  model.outer_blocks=outer;model.middle_blocks=middle;model.core_cells=core;
  model.core_step_embeddings=alloc<half>(kCoreRepeats*kCoreWidth);
  model.core_attention_norms=ones(kCoreCalls*kCoreWidth);
  model.core_mlp_norms=ones(kCoreCalls*kCoreWidth);
  model.core_attention_gates=gates.data();model.core_mlp_gates=gates.data();
  std::vector<std::uint8_t> route_cells,route_flags;
  std::vector<float> route_local_gates,route_gates;
  constexpr int pairs[3][2]={{0,1},{0,2},{1,2}};
  int route_count=0;
  for(const auto& pair:pairs)for(int length=2;length<=4;++length)for(int mask=0;mask<(1<<length);++mask){
    if(mask==0||mask==(1<<length)-1)continue;
    ++route_count;
    for(int position=0;position<length;++position){
      route_cells.push_back(pair[(mask>>(length-1-position))&1]);
      route_flags.push_back((position==0?1:0)|(position+1==length?2:0));
      route_local_gates.push_back(.5f);route_gates.push_back(position+1==length?.02f:0.f);
    }
  }
  const int RouteCalls=static_cast<int>(route_cells.size());
  if(route_count!=66||RouteCalls!=234){std::fprintf(stderr,"full route catalog mismatch routes=%d calls=%d\n",route_count,RouteCalls);return 4;}
  model.route_cell_ids=route_cells.data();model.route_step_flags=route_flags.data();
  model.route_position_embeddings=alloc<half>(RouteCalls*kCoreWidth);
  model.route_embeddings=alloc<half>(RouteCalls*kCoreWidth);
  model.route_attention_norms=ones(RouteCalls*kCoreWidth);
  model.route_mlp_norms=ones(RouteCalls*kCoreWidth);
  model.route_local_gates=route_local_gates.data();model.route_gates=route_gates.data();
  model.route_step_count=RouteCalls;
  model.down_outer_middle=alloc<half>(size_t(kMiddleWidth)*kOuterWidth);
  model.down_middle_core=alloc<half>(size_t(kCoreWidth)*kMiddleWidth);
  model.up_core_middle=alloc<half>(size_t(kMiddleWidth)*kCoreWidth);
  model.up_middle_outer=alloc<half>(size_t(kOuterWidth)*kMiddleWidth);
  model.final_norm=ones(kOuterWidth);model.output_head=alloc<half>(kActions*kOuterWidth);
  model.middle_skip_gate=.5f;model.outer_skip_gate=.5f;
  Workspace work{};
  work.piece_local=alloc<half>(size_t(Parents)*56*3*kOuterWidth);
  work.outer_ping=alloc<half>(size_t(Rows)*kOuterWidth);work.outer_pong=alloc<half>(size_t(Rows)*kOuterWidth);work.outer_skip=alloc<half>(size_t(Rows)*kOuterWidth);
  work.middle_ping=alloc<half>(size_t(Rows)*kMiddleWidth);work.middle_pong=alloc<half>(size_t(Rows)*kMiddleWidth);work.middle_skip=alloc<half>(size_t(Rows)*kMiddleWidth);
  work.core_ping=alloc<half>(size_t(Rows)*kCoreWidth);work.core_pong=alloc<half>(size_t(Rows)*kCoreWidth);
  work.route_origin=alloc<half>(size_t(Rows)*kCoreWidth);
  work.normalized=alloc<half>(size_t(Rows)*kOuterWidth);work.qkv=alloc<half>(size_t(Rows)*(kOuterWidth+64));work.context=alloc<half>(size_t(Rows)*kOuterWidth);
  work.gate_up=alloc<half>(size_t(Rows)*kOuterFfn);work.activation=alloc<half>(size_t(Rows)*kOuterFfn);
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(launch(model,work,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t graph;cudaGraphExec_t executable;
  CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  CUDA_CHECK(launch(model,work,stream));
  CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
  for(int i=0;i<2;++i)CUDA_CHECK(cudaGraphLaunch(executable,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<5;++i)CUDA_CHECK(cudaGraphLaunch(executable,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
  float milliseconds=0;CUDA_CHECK(cudaEventElapsedTime(&milliseconds,start,stop));
  std::vector<half> output(size_t(Parents)*kActions);CUDA_CHECK(cudaMemcpy(output.data(),scores,output.size()*sizeof(half),cudaMemcpyDeviceToHost));
  float maximum=0.f;for(half value:output)maximum=fmaxf(maximum,fabsf(__half2float(value)));
  std::printf("e2e57 parents=%d base_calls=%d routes=%d route_calls=%d total_core_calls=%d ms_per_batch=%.3f parents_per_second=%.1f max_abs_score=%.8f\n",Parents,kCoreCalls,route_count,RouteCalls,kCoreCalls+RouteCalls,milliseconds/5,Parents*5000.0/milliseconds,maximum);
  auto* permutations=alloc<std::uint8_t>(24*96,false);std::vector<std::uint8_t> host_permutations(24*96);for(int action=0;action<24;++action)for(int position=0;position<96;++position)host_permutations[action*96+position]=position;CUDA_CHECK(cudaMemcpy(permutations,host_permutations.data(),host_permutations.size(),cudaMemcpyHostToDevice));
  auto* next_states=alloc<std::uint8_t>(size_t(Parents)*96);auto* selected_parent=alloc<std::uint32_t>(Parents);auto* selected_action=alloc<std::uint8_t>(Parents);
  t4chain::beam57::Workspace beam{};const int candidates=Parents*24;
  beam.keys_in=alloc<float>(candidates);beam.keys_out=alloc<float>(candidates);beam.ids_in=alloc<std::uint32_t>(candidates);beam.ids_out=alloc<std::uint32_t>(candidates);beam.sort_temp_bytes=t4chain::beam57::required_sort_temp_bytes(Parents);CUDA_CHECK(cudaMalloc(&beam.sort_temp,beam.sort_temp_bytes));
  CUDA_CHECK(t4chain::beam57::launch_step(states,scores,permutations,next_states,selected_parent,selected_action,Parents,beam,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t beam_graph;cudaGraphExec_t beam_executable;CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));CUDA_CHECK(launch(model,work,stream));CUDA_CHECK(t4chain::beam57::launch_step(states,scores,permutations,next_states,selected_parent,selected_action,Parents,beam,stream));CUDA_CHECK(cudaStreamEndCapture(stream,&beam_graph));CUDA_CHECK(cudaGraphInstantiate(&beam_executable,beam_graph,nullptr,nullptr,0));
  for(int i=0;i<2;++i)CUDA_CHECK(cudaGraphLaunch(beam_executable,stream));CUDA_CHECK(cudaStreamSynchronize(stream));CUDA_CHECK(cudaEventRecord(start,stream));for(int i=0;i<5;++i)CUDA_CHECK(cudaGraphLaunch(beam_executable,stream));CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));float beam_milliseconds=0;CUDA_CHECK(cudaEventElapsedTime(&beam_milliseconds,start,stop));
  std::printf("beam_step57 parents=%d ms_per_step=%.3f parents_per_second=%.1f selection_overhead_ms=%.3f\n",Parents,beam_milliseconds/5,Parents*5000.0/beam_milliseconds,(beam_milliseconds-milliseconds)/5);
  return maximum==0.f?0:3;
}
