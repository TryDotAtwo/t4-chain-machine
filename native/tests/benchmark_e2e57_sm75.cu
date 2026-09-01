#include "t4chain_e2e57.h"
#include "t4chain_beam_step57.h"

#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <limits>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;} } while(0)

using namespace t4chain::e2e57;
namespace {
bool nonzero_weights=false;
std::uint32_t weight_seed=1729;
size_t allocated_bytes=0;
void checked(cudaError_t result) {
  if(result!=cudaSuccess) {
    std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(result));
    std::exit(1);
  }
}
template<class T> T* alloc(size_t count, bool zero=true) {
  T* pointer=nullptr; checked(cudaMalloc(&pointer,count*sizeof(T)));
  allocated_bytes+=count*sizeof(T);
  if(zero) checked(cudaMemset(pointer,0,count*sizeof(T))); return pointer;
}
std::uint32_t random_u32(std::uint32_t& state) {
  state^=state<<13; state^=state>>17; state^=state<<5; return state;
}
half* weights(size_t count) {
  half* device=alloc<half>(count,!nonzero_weights);
  if(nonzero_weights) {
    std::vector<half> host(count);
    for(auto& value:host) {
      const float unit=float(random_u32(weight_seed)>>8)*(1.f/16777216.f);
      value=__float2half((unit*2.f-1.f)*.02f);
    }
    checked(cudaMemcpy(device,host.data(),count*sizeof(half),cudaMemcpyHostToDevice));
  }
  return device;
}
half* ones(int count) {
  std::vector<half> host(count,__float2half(1.f)); half* device=alloc<half>(count,false);
  checked(cudaMemcpy(device,host.data(),count*sizeof(half),cudaMemcpyHostToDevice)); return device;
}
MatrixPair make_block(int width,int ffn) {
  return {weights(size_t(width+64)*width),weights(size_t(width)*width),
          weights(size_t(2)*ffn*width),weights(size_t(width)*ffn),
          ones(width),ones(width)};
}
struct Options {
  bool sweep=false,locality=false,geometry=false,packed=false,output_norm=false,
       down_next_norm=false,down_route_mix=false,down_route_mix_next_start=false,
       down_route_mix_next_start_k16=false,down_fused_k16_256=false,
       qkv_n128=false,profile_once=false;
  int parents=4096,samples=6,warmup=2,tile_parents=0;
};
bool parse_options(int argc,char** argv,Options& options) {
  for(int i=1;i<argc;++i) {
    if(std::strcmp(argv[i],"--sweep")==0) { options.sweep=true;continue; }
    if(std::strcmp(argv[i],"--locality")==0) { options.locality=true;continue; }
    if(std::strcmp(argv[i],"--geometry")==0) { options.geometry=true;continue; }
    if(std::strcmp(argv[i],"--packed-gateup")==0||std::strcmp(argv[i],"--packed")==0) { options.packed=true;continue; }
    if(std::strcmp(argv[i],"--output-norm")==0) { options.output_norm=true;continue; }
    if(std::strcmp(argv[i],"--down-next-norm")==0) { options.down_next_norm=true;continue; }
    if(std::strcmp(argv[i],"--down-route-mix")==0) { options.down_route_mix=true;continue; }
    if(std::strcmp(argv[i],"--down-route-mix-next-start")==0) { options.down_route_mix_next_start=true;continue; }
    if(std::strcmp(argv[i],"--down-route-mix-next-start-k16")==0) { options.down_route_mix_next_start_k16=true;continue; }
    if(std::strcmp(argv[i],"--down-fused-k16-256")==0) { options.down_fused_k16_256=true;continue; }
    if(std::strcmp(argv[i],"--qkv-n128")==0) { options.qkv_n128=true;continue; }
    if(std::strcmp(argv[i],"--profile-once")==0) { options.profile_once=true;continue; }
    int* destination=nullptr;
    if(std::strcmp(argv[i],"--parents")==0)destination=&options.parents;
    if(std::strcmp(argv[i],"--samples")==0)destination=&options.samples;
    if(std::strcmp(argv[i],"--warmup")==0)destination=&options.warmup;
    if(std::strcmp(argv[i],"--tile-parents")==0)destination=&options.tile_parents;
    if(!destination||i+1==argc)return false;
    char* end=nullptr;const long value=std::strtol(argv[++i],&end,10);
    if(end==argv[i]||*end||value<0||value>65536)return false;
    *destination=int(value);
  }
  // Bound graph growth before allocating model/workspace. This experiment
  // does not silently switch to another schedule on an oversized request.
  if(int(options.sweep)+int(options.locality)+int(options.geometry)+int(options.packed)+
     int(options.output_norm)+int(options.down_next_norm)+int(options.down_route_mix)+
     int(options.down_route_mix_next_start)+
     int(options.down_route_mix_next_start_k16)+
     int(options.down_fused_k16_256)+int(options.qkv_n128)>1)return false;
  if((options.locality||options.geometry) && (options.tile_parents<=0||
      options.tile_parents>options.parents||
      (options.parents+options.tile_parents-1)/options.tile_parents>32))return false;
  if(!options.locality&&!options.geometry&&options.tile_parents)return false;
  if(options.profile_once&&!options.down_route_mix_next_start)return false;
  return (argc==1||options.sweep||options.locality||options.geometry||options.packed||
           options.output_norm||options.down_next_norm||options.down_route_mix||
           options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
           options.down_fused_k16_256||options.qkv_n128)&&
      options.parents>0&&options.parents<=4096&&
      options.samples>=2&&options.samples<=100&&options.warmup>=1&&options.warmup<=100;
}

int locality(ModelArgs const& model,Workspace const& work,cudaStream_t stream,
             Options const& options,size_t workspace_bytes) {
  const bool paired=options.packed||options.output_norm||options.down_next_norm||
                    options.down_route_mix||options.down_route_mix_next_start||
                    options.down_route_mix_next_start_k16||options.down_fused_k16_256||
                    options.qkv_n128;
  // Preserve the original planar model as the control. Copy/permutation is
  // setup work, before eager checks, graph capture, warmup, and CUDA events.
  MatrixPair packed_core[kCoreCells];
  ModelArgs packed_model=model;
  if(paired) {
    const size_t count=size_t(2)*kCoreFfn*kCoreWidth;
    std::vector<half> planar(count),interleaved(count);
    for(int cell=0;cell<kCoreCells;++cell) {
      packed_core[cell]=model.core_cells[cell];
      CUDA_CHECK(cudaMemcpy(planar.data(),model.core_cells[cell].gate_up,
                            count*sizeof(half),cudaMemcpyDeviceToHost));
      for(int f=0;f<kCoreFfn;++f)for(int branch=0;branch<2;++branch)
        std::memcpy(interleaved.data()+size_t(2*f+branch)*kCoreWidth,
                    planar.data()+size_t(branch*kCoreFfn+f)*kCoreWidth,
                    kCoreWidth*sizeof(half));
      half* packed=alloc<half>(count,false);
      CUDA_CHECK(cudaMemcpy(packed,interleaved.data(),count*sizeof(half),cudaMemcpyHostToDevice));
      packed_core[cell].gate_up=packed;
    }
    packed_model.core_cells=packed_core;
  }
  cudaDeviceProp device{};int ordinal=0,driver=0,runtime=0;
  CUDA_CHECK(cudaGetDevice(&ordinal));CUDA_CHECK(cudaGetDeviceProperties(&device,ordinal));
  CUDA_CHECK(cudaDriverGetVersion(&driver));CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  if(paired)std::printf("{\"type\":\"metadata\",\"gpu\":\"%s\",\"cc\":\"%d.%d\",\"parents\":%d,"
      "\"experiment\":\"%s\",\"fused_core_output_norm_calls\":%d,"
      "\"fused_core_down_next_norm_transitions\":%d,"
       "\"fused_core_down_next_norm_k16_transitions\":%d,"
       "\"fused_core_down_route_mix_endpoints\":%d,"
        "\"fused_core_down_route_mix_next_start_transitions\":%d,"
        "\"fused_core_down_route_mix_next_start_k16_transitions\":%d,"
        "\"core_qkv_n128_calls\":%d,"
      "\"tile_parents\":0,\"seed\":1729,"
      "\"weight_mode\":\"deterministic_nonzero\",\"state_mode\":\"synthetic_nonzero\","
      "\"weight_layout\":\"core_gate_up_interleaved_g_u\",\"packed_core_cells\":3,"
      "\"base_calls\":24,\"routes\":66,\"route_calls\":234,\"total_core_calls\":258,"
      "\"warmup\":%d,\"samples\":%d,\"workspace_bytes\":%llu,\"allocated_bytes\":%llu,"
      "\"l2_bytes\":%d,\"driver_version\":%d,\"runtime_version\":%d,"
      "\"packing_in_timed_region\":false,\"traffic_counters_measured\":false}\n",
      device.name,device.major,device.minor,model.parents,
      options.qkv_n128?"qkv_n128":
      (options.down_fused_k16_256?"down_fused_k16_256":
      (options.down_route_mix_next_start_k16?"down_route_mix_next_start_k16":
      (options.down_route_mix_next_start?"down_route_mix_next_start":
      (options.down_route_mix?"down_route_mix":
        (options.down_next_norm?"down_next_norm":(options.output_norm?"output_norm":"packed_gateup")))))),
      (options.output_norm||options.down_next_norm||options.down_route_mix||
       options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
       options.down_fused_k16_256||options.qkv_n128)?258:0,
      (options.down_next_norm||options.down_route_mix||
       options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
       options.down_fused_k16_256||options.qkv_n128)?191:0,
      options.down_fused_k16_256?191:0,
      (options.down_route_mix||options.down_route_mix_next_start||
       options.down_route_mix_next_start_k16||options.down_fused_k16_256||
       options.qkv_n128)?66:0,
      (options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
       options.down_fused_k16_256||options.qkv_n128)?65:0,
      (options.down_route_mix_next_start_k16||options.down_fused_k16_256)?65:0,
      options.qkv_n128?258:0,
      options.warmup,options.samples,
      static_cast<unsigned long long>(workspace_bytes),static_cast<unsigned long long>(allocated_bytes),
      device.l2CacheSize,driver,runtime);
  else std::printf("{\"type\":\"metadata\",\"gpu\":\"%s\",\"cc\":\"%d.%d\",\"parents\":%d,"
      "\"tile_parents\":%d,\"seed\":1729,\"weight_mode\":\"deterministic_nonzero\","
      "\"state_mode\":\"synthetic_nonzero\",\"base_calls\":24,\"routes\":66,"
      "\"route_calls\":234,\"total_core_calls\":258,\"warmup\":%d,\"samples\":%d,"
      "\"workspace_bytes\":%llu,\"allocated_bytes\":%llu,\"l2_bytes\":%d,"
      "\"driver_version\":%d,\"runtime_version\":%d,"
      "\"unaliased_core_address_bytes_per_parent\":357504,"
      "\"compact_core_address_bytes_per_parent\":175104,"
      "\"traffic_counters_measured\":false,\"experiment\":\"%s\","
      "\"candidate_cta\":%s,\"candidate_warp\":%s}\n",
      device.name,device.major,device.minor,model.parents,options.tile_parents,
      options.warmup,options.samples,static_cast<unsigned long long>(workspace_bytes),
      static_cast<unsigned long long>(allocated_bytes),device.l2CacheSize,driver,runtime,
      options.geometry?"geometry":"locality",
      options.geometry?"[64,64,32]":"[128,256,32]",
      options.geometry?"[32,32,32]":"[64,64,32]");
  const auto dispatch=[&](int variant) {
    if(options.qkv_n128) {
      if(variant==0)return launch_down_route_mix_next_start(packed_model,work,stream);
      return launch_qkv_n128(packed_model,work,stream);
    }
    if(options.down_fused_k16_256) {
      if(variant==0)return launch_down_route_mix_next_start(packed_model,work,stream);
      return launch_down_fused_k16_256(packed_model,work,stream);
    }
    if(options.down_route_mix_next_start_k16) {
      if(variant==0)return launch_down_route_mix_next_start(packed_model,work,stream);
      return launch_down_route_mix_next_start_k16(packed_model,work,stream);
    }
    if(options.down_route_mix_next_start) {
      if(variant==0)return launch_down_route_mix(packed_model,work,stream);
      return launch_down_route_mix_next_start(packed_model,work,stream);
    }
    if(options.down_route_mix) {
      if(variant==0)return launch_down_next_norm(packed_model,work,stream);
      return launch_down_route_mix(packed_model,work,stream);
    }
    if(options.down_next_norm) {
      if(variant==0)return launch_output_norm(packed_model,work,stream);
      return launch_down_next_norm(packed_model,work,stream);
    }
    if(options.output_norm) {
      if(variant==0)return launch_packed_gateup(packed_model,work,stream);
      return launch_output_norm(packed_model,work,stream);
    }
    if(variant==0)return launch_half2_norm(model,work,stream);
    if(options.packed)return launch_packed_gateup(packed_model,work,stream);
    if(options.geometry) {
      if(variant==1)return launch_core_compact(model,work,options.tile_parents,stream);
      return launch_core_compact64(model,work,options.tile_parents,stream);
    }
    if(variant==1)return launch_core_tiled(model,work,options.tile_parents,stream);
    return launch_core_compact(model,work,options.tile_parents,stream);
  };
  const int variant_count=paired?2:3;
  const char* names[3]={options.qkv_n128?"down_route_mix_next_start":
                        (options.down_fused_k16_256?"down_route_mix_next_start":
                        (options.down_route_mix_next_start_k16?"down_route_mix_next_start":
                        (options.down_route_mix_next_start?"down_route_mix":
                        (options.down_route_mix?"down_next_norm":
                         (options.down_next_norm?"output_norm":(options.output_norm?"packed_gateup":"half2")))))),
                         options.qkv_n128?"qkv_n128":
                         (options.down_fused_k16_256?"down_fused_k16_256":
                        (options.down_route_mix_next_start_k16?"down_route_mix_next_start_k16":
                        (options.down_route_mix_next_start?"down_route_mix_next_start":
                         (options.down_route_mix?"down_route_mix":
                          (options.down_next_norm?"down_next_norm":(options.output_norm?"output_norm":(options.packed?"packed_gateup":(options.geometry?"compact":"tiled")))))))),
                       options.geometry?"compact64":"compact"};
  cudaGraph_t graphs[3]{};cudaGraphExec_t executables[3]{};
  size_t graph_nodes[3]{},graph_kernel_nodes[3]{};
  std::vector<half> outputs[3];
  std::vector<half> eager_control;
  for(auto& output:outputs)output.resize(size_t(model.parents)*kActions);
  const auto output_check=[&](int variant,bool emit,const char* phase="final") {
    bool finite=true,nonzero_rows=true;double maximum=0,checksum=0;
    for(int parent=0;parent<model.parents;++parent) {
      bool row_nonzero=false;
      for(int action=0;action<kActions;++action) {
        const double value=__half2float(outputs[variant][size_t(parent)*kActions+action]);
        finite=finite&&std::isfinite(value);row_nonzero=row_nonzero||(value!=0);
        if(std::isfinite(value)){maximum=std::fmax(maximum,std::fabs(value));checksum+=value;}
      }
      nonzero_rows=nonzero_rows&&row_nonzero;
    }
    const auto& reference=paired?eager_control:outputs[0];
    const bool equal=reference.size()==outputs[variant].size()&&
        std::memcmp(reference.data(),outputs[variant].data(),
                                 outputs[0].size()*sizeof(half))==0;
    if(emit) {
      std::printf("{\"type\":\"check\",\"variant\":\"%s\",",names[variant]);
      if(paired)std::printf("\"phase\":\"%s\",",phase);
      if((options.output_norm||options.down_next_norm||options.down_route_mix||
          options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
          options.down_fused_k16_256||options.qkv_n128)&&
         std::strcmp(phase,"captured")==0)
        std::printf("\"graph_nodes\":%llu,\"graph_kernel_nodes\":%llu,",
          static_cast<unsigned long long>(graph_nodes[variant]),
          static_cast<unsigned long long>(graph_kernel_nodes[variant]));
      std::printf("\"finite\":%s,"
        "\"nonzero_rows\":%s,\"bitwise_equal_control\":%s,\"max_abs_score\":%.12g,"
        "\"checksum\":%.12g}\n",finite?"true":"false",
        nonzero_rows?"true":"false",equal?"true":"false",maximum,checksum);
    }
    return finite&&nonzero_rows&&maximum>0&&equal;
  };
  // Gate byte-exact schedule equivalence before collecting speed samples.
  for(int variant=0;variant<variant_count;++variant) {
    // 0xffff is an FP16 NaN: a no-op/partial writer must not inherit the
    // previous variant's valid scores and pass the output checks.
    CUDA_CHECK(cudaMemsetAsync(model.scores,0xff,size_t(model.parents)*kActions*sizeof(half),stream));
    CUDA_CHECK(dispatch(variant));CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(outputs[variant].data(),model.scores,
                          outputs[variant].size()*sizeof(half),cudaMemcpyDeviceToHost));
    if(paired&&variant==0)eager_control=outputs[0];
    if(!output_check(variant,paired,"eager")){
      if(!paired)output_check(variant,true);return 3;
    }
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    CUDA_CHECK(dispatch(variant));
    CUDA_CHECK(cudaStreamEndCapture(stream,&graphs[variant]));
    if(options.output_norm||options.down_next_norm||options.down_route_mix||
       options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
       options.down_fused_k16_256||options.qkv_n128) {
      CUDA_CHECK(cudaGraphGetNodes(graphs[variant],nullptr,&graph_nodes[variant]));
      std::vector<cudaGraphNode_t> nodes(graph_nodes[variant]);
      CUDA_CHECK(cudaGraphGetNodes(graphs[variant],nodes.data(),&graph_nodes[variant]));
      for(auto node:nodes) {
        cudaGraphNodeType type;CUDA_CHECK(cudaGraphNodeGetType(node,&type));
        if(type==cudaGraphNodeTypeKernel)++graph_kernel_nodes[variant];
      }
    }
    CUDA_CHECK(cudaGraphInstantiate(&executables[variant],graphs[variant],nullptr,nullptr,0));
    // Capture records work without executing it. Poison AFTER capture,
    // outside the graph, so the replay itself must write every score.
    CUDA_CHECK(cudaMemsetAsync(model.scores,0xff,size_t(model.parents)*kActions*sizeof(half),stream));
    CUDA_CHECK(cudaGraphLaunch(executables[variant],stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(outputs[variant].data(),model.scores,
                          outputs[variant].size()*sizeof(half),cudaMemcpyDeviceToHost));
    if(!output_check(variant,paired,"captured")){
      if(!paired)output_check(variant,true);return 3;
    }
  }
  const size_t expected_node_reduction=(options.down_route_mix_next_start_k16||
      options.down_fused_k16_256||options.qkv_n128)?0:
      (options.down_route_mix_next_start?65:
      (options.down_route_mix?66:
      (options.down_next_norm?191:(options.output_norm?258:0))));
  if(expected_node_reduction&&
     (graph_nodes[0]!=graph_nodes[1]+expected_node_reduction||
      graph_kernel_nodes[0]!=graph_kernel_nodes[1]+expected_node_reduction)) {
    std::fprintf(stderr,"Fused candidate must remove exactly %llu core graph/kernel nodes\n",
      static_cast<unsigned long long>(expected_node_reduction));return 3;
  }
  if(options.qkv_n128 &&
     (graph_nodes[0]!=graph_nodes[1]||
      graph_kernel_nodes[0]!=graph_kernel_nodes[1])) {
    std::fprintf(stderr,"QKV geometry must preserve graph topology\n");return 3;
  }
  if(options.profile_once) {
    // Bounded profiler range: correctness and graph construction happen before
    // this point; only one replay of the verified V24 candidate is captured.
    constexpr int variant=1;
    for(int i=0;i<options.warmup;++i)
      CUDA_CHECK(cudaGraphLaunch(executables[variant],stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemsetAsync(model.scores,0xff,
        size_t(model.parents)*kActions*sizeof(half),stream));
    CUDA_CHECK(cudaProfilerStart());
    CUDA_CHECK(cudaGraphLaunch(executables[variant],stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaProfilerStop());
    CUDA_CHECK(cudaMemcpy(outputs[variant].data(),model.scores,
                          outputs[variant].size()*sizeof(half),
                          cudaMemcpyDeviceToHost));
    const bool valid=output_check(variant,true,"profile");
    // Emits {"type":"profile_replay",...}; no timing claim is made under tracing.
    std::printf("{\"type\":\"profile_replay\",\"variant\":\"%s\","
                "\"parents\":%d,\"graph_nodes\":%llu,"
                "\"graph_kernel_nodes\":%llu,\"replays\":1,"
                "\"base_calls\":24,\"routes\":66,\"route_calls\":234,"
                "\"total_core_calls\":258,\"valid\":%s}\n",
                names[variant],model.parents,
                static_cast<unsigned long long>(graph_nodes[variant]),
                static_cast<unsigned long long>(graph_kernel_nodes[variant]),
                valid?"true":"false");
    for(int index=0;index<variant_count;++index) {
      CUDA_CHECK(cudaGraphExecDestroy(executables[index]));
      CUDA_CHECK(cudaGraphDestroy(graphs[index]));
    }
    if(paired)for(auto const& cell:packed_core)
      CUDA_CHECK(cudaFree(const_cast<half*>(cell.gate_up)));
    return valid?0:3;
  }
  for(int i=0;i<options.warmup;++i)for(int order=0;order<variant_count;++order)
    CUDA_CHECK(cudaGraphLaunch(executables[(i+order)%variant_count],stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
  const auto now=[] { return std::chrono::duration<double>(
      std::chrono::system_clock::now().time_since_epoch()).count(); };
  for(int sample=0;sample<options.samples;++sample)for(int order=0;order<variant_count;++order) {
    const int variant=(sample+order)%variant_count;
    if(sample+1==options.samples)
      CUDA_CHECK(cudaMemsetAsync(model.scores,0xff,size_t(model.parents)*kActions*sizeof(half),stream));
    const double begin=now();
    CUDA_CHECK(cudaEventRecord(start,stream));CUDA_CHECK(cudaGraphLaunch(executables[variant],stream));
    CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
    const double end=now();float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
    if(!std::isfinite(ms)||ms<=0)return 3;
    std::printf("{\"type\":\"sample\",\"variant\":\"%s\",\"sample\":%d,\"parents\":%d,"
        "\"ms\":%.9g,\"start_unix_seconds\":%.6f,\"end_unix_seconds\":%.6f}\n",
        names[variant],sample,model.parents,ms,begin,end);
    if(sample+1==options.samples)
      CUDA_CHECK(cudaMemcpy(outputs[variant].data(),model.scores,
                            outputs[variant].size()*sizeof(half),cudaMemcpyDeviceToHost));
  }
  bool valid=true;
  for(int variant=0;variant<variant_count;++variant) {
    valid=output_check(variant,true)&&valid;
    CUDA_CHECK(cudaGraphExecDestroy(executables[variant]));CUDA_CHECK(cudaGraphDestroy(graphs[variant]));
  }
  CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
  if(paired)for(auto const& cell:packed_core)CUDA_CHECK(cudaFree(const_cast<half*>(cell.gate_up)));
  return valid?0:3;
}

int sweep(ModelArgs const& model,Workspace const& work,cudaStream_t stream,
          Options const& options,size_t workspace_bytes) {
  cudaDeviceProp device{};int ordinal=0,driver=0,runtime=0;
  CUDA_CHECK(cudaGetDevice(&ordinal));CUDA_CHECK(cudaGetDeviceProperties(&device,ordinal));
  CUDA_CHECK(cudaDriverGetVersion(&driver));CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  std::printf("{\"type\":\"metadata\",\"gpu\":\"%s\",\"cc\":\"%d.%d\",\"parents\":%d,"
      "\"seed\":1729,\"weight_mode\":\"deterministic_nonzero\",\"state_mode\":\"synthetic_nonzero\","
      "\"base_calls\":24,\"routes\":66,\"route_calls\":234,\"total_core_calls\":258,"
      "\"warmup\":%d,\"samples\":%d,\"workspace_bytes\":%llu,\"allocated_bytes\":%llu,"
      "\"l2_bytes\":%d,\"driver_version\":%d,\"runtime_version\":%d,"
      "\"variant_detail\":\"half2_norm_and_route_boundaries\"}\n",
      device.name,device.major,device.minor,model.parents,options.warmup,options.samples,
      static_cast<unsigned long long>(workspace_bytes),static_cast<unsigned long long>(allocated_bytes),
      device.l2CacheSize,driver,runtime);
  using Launcher=cudaError_t(*)(ModelArgs const&,Workspace const&,cudaStream_t);
  const Launcher launchers[2]={launch,launch_half2_norm};
  const char* names[2]={"baseline","half2"};
  cudaGraph_t graphs[2]{};cudaGraphExec_t executables[2]{};
  for(int v=0;v<2;++v) {
    CUDA_CHECK(launchers[v](model,work,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    CUDA_CHECK(launchers[v](model,work,stream));
    CUDA_CHECK(cudaStreamEndCapture(stream,&graphs[v]));
    CUDA_CHECK(cudaGraphInstantiate(&executables[v],graphs[v],nullptr,nullptr,0));
  }
  for(int i=0;i<options.warmup;++i)for(int v=0;v<2;++v)
    CUDA_CHECK(cudaGraphLaunch(executables[(v+i)%2],stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<half> outputs[2];
  for(auto& output:outputs)output.resize(size_t(model.parents)*kActions);
  for(int sample=0;sample<options.samples;++sample) {
    // Alternating AB/BA pairs balance long-term clock/thermal drift.
    for(int order=0;order<2;++order) {
      const int v=(sample+order)%2;
      CUDA_CHECK(cudaEventRecord(start,stream));CUDA_CHECK(cudaGraphLaunch(executables[v],stream));
      CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
      float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
      if(!std::isfinite(ms)||ms<=0)return 3;
      std::printf("{\"type\":\"sample\",\"variant\":\"%s\",\"sample\":%d,\"parents\":%d,\"ms\":%.9g}\n",
          names[v],sample,model.parents,ms);
      if(sample+1==options.samples)
        CUDA_CHECK(cudaMemcpy(outputs[v].data(),model.scores,outputs[v].size()*sizeof(half),cudaMemcpyDeviceToHost));
    }
  }
  bool valid=true;double max_difference=0;
  for(int v=0;v<2;++v) {
    bool finite=true;double maximum=0,checksum=0;
    for(half value:outputs[v]) {
      const double x=__half2float(value);finite=finite&&std::isfinite(x);
      if(std::isfinite(x)) { maximum=std::fmax(maximum,std::fabs(x));checksum+=x; }
    }
    std::printf("{\"type\":\"check\",\"variant\":\"%s\",\"finite\":%s,\"max_abs_score\":%.12g,\"checksum\":%.12g}\n",
        names[v],finite?"true":"false",maximum,checksum);
    valid=valid&&finite&&maximum>0;
  }
  for(size_t i=0;i<outputs[0].size();++i)
    max_difference=std::fmax(max_difference,std::fabs(double(__half2float(outputs[0][i]))-__half2float(outputs[1][i])));
  std::fprintf(stderr,"baseline_half2_max_abs_difference=%.9g (diagnostic, not reference parity)\n",max_difference);
  for(int v=0;v<2;++v){CUDA_CHECK(cudaGraphExecDestroy(executables[v]));CUDA_CHECK(cudaGraphDestroy(graphs[v]));}
  CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
  return valid?0:3;
}
}

int main(int argc,char** argv) {
  Options options;
  if(!parse_options(argc,argv,options)) {
    std::fprintf(stderr,"Usage: %s [--sweep | --locality --tile-parents T | --geometry --tile-parents T | --packed-gateup | --output-norm | --down-next-norm | --down-route-mix | --down-route-mix-next-start [--profile-once] | --down-route-mix-next-start-k16 | --down-fused-k16-256 | --qkv-n128] --parents 1..4096 --samples 2..100 --warmup 1..100 (max 32 core tiles)\n",argv[0]);return 2;
  }
  // A zero-sized line buffer triggers MSVC's invalid-parameter handler.
  // Unbuffered JSONL is portable and keeps progress visible outside timings.
  std::setvbuf(stdout,nullptr,_IONBF,0);
  nonzero_weights=options.sweep||options.locality||options.geometry||options.packed||
                   options.output_norm||options.down_next_norm||options.down_route_mix||
                   options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
                    options.down_fused_k16_256||options.qkv_n128;
  const int Parents=options.parents,Rows=Parents*kTokens;
  std::uint8_t* states=alloc<std::uint8_t>(size_t(Parents)*kStatePositions);
  if(options.sweep||options.locality||options.geometry||options.packed||
     options.output_norm||options.down_next_norm||options.down_route_mix||
     options.down_route_mix_next_start||options.down_route_mix_next_start_k16||
     options.down_fused_k16_256||options.qkv_n128) {
    std::uint32_t state_seed=2718;std::vector<std::uint8_t> host_states(size_t(Parents)*kStatePositions);
    for(auto& value:host_states)value=random_u32(state_seed)%6;
    CUDA_CHECK(cudaMemcpy(states,host_states.data(),host_states.size(),cudaMemcpyHostToDevice));
  }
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
  model.local_value_embedding=weights(18*kOuterWidth);
  model.piece_projection=weights(size_t(kOuterWidth)*3*kOuterWidth);
  model.piece_position_embedding=weights(56*kOuterWidth);
  model.piece_type_embedding=weights(3*kOuterWidth);
  model.cls_token=weights(kOuterWidth);model.input_norm=ones(kOuterWidth);
  model.piece_positions=positions;model.piece_mask=mask;model.piece_types=types;
  model.outer_blocks=outer;model.middle_blocks=middle;model.core_cells=core;
  model.core_step_embeddings=weights(kCoreRepeats*kCoreWidth);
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
  model.route_position_embeddings=weights(RouteCalls*kCoreWidth);
  model.route_embeddings=weights(RouteCalls*kCoreWidth);
  model.route_attention_norms=ones(RouteCalls*kCoreWidth);
  model.route_mlp_norms=ones(RouteCalls*kCoreWidth);
  model.route_local_gates=route_local_gates.data();model.route_gates=route_gates.data();
  model.route_step_count=RouteCalls;
  model.down_outer_middle=weights(size_t(kMiddleWidth)*kOuterWidth);
  model.down_middle_core=weights(size_t(kCoreWidth)*kMiddleWidth);
  model.up_core_middle=weights(size_t(kMiddleWidth)*kCoreWidth);
  model.up_middle_outer=weights(size_t(kOuterWidth)*kMiddleWidth);
  model.final_norm=ones(kOuterWidth);model.output_head=weights(kActions*kOuterWidth);
  model.middle_skip_gate=.5f;model.outer_skip_gate=.5f;
  Workspace work{};
  const size_t before_workspace=allocated_bytes;
  work.piece_local=alloc<half>(size_t(Parents)*56*3*kOuterWidth);
  work.outer_ping=alloc<half>(size_t(Rows)*kOuterWidth);work.outer_pong=alloc<half>(size_t(Rows)*kOuterWidth);work.outer_skip=alloc<half>(size_t(Rows)*kOuterWidth);
  work.middle_ping=alloc<half>(size_t(Rows)*kMiddleWidth);work.middle_pong=alloc<half>(size_t(Rows)*kMiddleWidth);work.middle_skip=alloc<half>(size_t(Rows)*kMiddleWidth);
  work.core_ping=alloc<half>(size_t(Rows)*kCoreWidth);work.core_pong=alloc<half>(size_t(Rows)*kCoreWidth);
  work.route_origin=alloc<half>(size_t(Rows)*kCoreWidth);
  work.normalized=alloc<half>(size_t(Rows)*kOuterWidth);work.qkv=alloc<half>(size_t(Rows)*(kOuterWidth+64));work.context=alloc<half>(size_t(Rows)*kOuterWidth);
  work.gate_up=alloc<half>(size_t(Rows)*kOuterFfn);work.activation=alloc<half>(size_t(Rows)*kOuterFfn);
  cudaStream_t stream;CUDA_CHECK(cudaStreamCreate(&stream));
  if(options.locality||options.geometry||options.packed||options.output_norm||
     options.down_next_norm||options.down_route_mix||options.down_route_mix_next_start||
     options.down_route_mix_next_start_k16||options.down_fused_k16_256||
     options.qkv_n128)
    return locality(model,work,stream,options,allocated_bytes-before_workspace);
  if(options.sweep)return sweep(model,work,stream,options,allocated_bytes-before_workspace);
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
  ProfileResult profile_result{};
  CUDA_CHECK(profile(model,work,&profile_result,stream));
  const float staged=profile_result.input_norm_ms+profile_result.qkv_ms+
      profile_result.attention_ms+profile_result.output_ms+
      profile_result.residual_norm_ms+profile_result.gate_ms+
      profile_result.up_swiglu_ms+profile_result.down_ms+
      profile_result.route_boundary_ms;
  std::printf("e2e57_profile total_ms=%.3f core_calls=%d input_norm_ms=%.3f qkv_ms=%.3f attention_ms=%.3f output_ms=%.3f residual_norm_ms=%.3f gate_ms=%.3f up_swiglu_ms=%.3f down_ms=%.3f route_boundary_ms=%.3f other_ms=%.3f\n",
      profile_result.total_ms,profile_result.core_calls,
      profile_result.input_norm_ms,profile_result.qkv_ms,
      profile_result.attention_ms,profile_result.output_ms,
      profile_result.residual_norm_ms,profile_result.gate_ms,
      profile_result.up_swiglu_ms,profile_result.down_ms,
      profile_result.route_boundary_ms,profile_result.total_ms-staged);
  cudaGraph_t half2_norm_graph;cudaGraphExec_t half2_norm_executable;
  CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  CUDA_CHECK(launch_half2_norm(model,work,stream));
  CUDA_CHECK(cudaStreamEndCapture(stream,&half2_norm_graph));
  CUDA_CHECK(cudaGraphInstantiate(&half2_norm_executable,half2_norm_graph,nullptr,nullptr,0));
  for(int i=0;i<2;++i)CUDA_CHECK(cudaGraphLaunch(half2_norm_executable,stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaEventRecord(start,stream));
  for(int i=0;i<5;++i)CUDA_CHECK(cudaGraphLaunch(half2_norm_executable,stream));
  CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
  float half2_norm_milliseconds=0;CUDA_CHECK(cudaEventElapsedTime(&half2_norm_milliseconds,start,stop));
  ProfileResult half2_norm_profile{};CUDA_CHECK(profile_half2_norm(model,work,&half2_norm_profile,stream));
  std::printf("e2e57_ab variant=half2_norm ms_per_batch=%.3f parents_per_second=%.1f input_norm_ms=%.3f residual_norm_ms=%.3f profile_total_ms=%.3f\n",
      half2_norm_milliseconds/5,Parents*5000.0/half2_norm_milliseconds,
      half2_norm_profile.input_norm_ms,half2_norm_profile.residual_norm_ms,
      half2_norm_profile.total_ms);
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
