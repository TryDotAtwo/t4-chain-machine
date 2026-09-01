// Real benchmark regression with a test-only no-op candidate injection.
// Build with e2e57_sm75.cu and beam_step57.cu; no production fault switch.
#include "t4chain_e2e57.h"
#include <cstdio>
#include <cstring>

namespace {
const char* fault_phase="eager";
int graph_launches=0;
bool injected=false;
cudaError_t test_packed_launch(t4chain::e2e57::ModelArgs const& model,
    t4chain::e2e57::Workspace const& work,cudaStream_t stream) {
  if(std::strcmp(fault_phase,"eager")==0) {
    injected=true;
    return cudaSuccess;
  }
  return t4chain::e2e57::launch_packed_gateup(model,work,stream);
}
cudaError_t test_graph_launch(cudaGraphExec_t graph,cudaStream_t stream) {
  ++graph_launches;
  // Two prechecks + two warmup launches. AB sample0 is launches5,6;
  // BA sample1 is launches7,8. Skip only the candidate's selected replay.
  const int skipped=std::strcmp(fault_phase,"captured")==0?2:7;
  if(std::strcmp(fault_phase,"eager")!=0 && graph_launches==skipped) {
    injected=true;
    return cudaSuccess;
  }
  return cudaGraphLaunch(graph,stream);
}
}

#define launch_packed_gateup test_packed_launch
#define cudaGraphLaunch test_graph_launch
#define main benchmark_entry
#include "benchmark_e2e57_sm75.cu"
#undef main
#undef cudaGraphLaunch
#undef launch_packed_gateup

int main(int argc,char** argv) {
  if(argc==2)fault_phase=argv[1];
  if(std::strcmp(fault_phase,"eager")&&std::strcmp(fault_phase,"captured")&&
      std::strcmp(fault_phase,"final"))return 2;
  char a0[]="write_guard",a1[]="--packed-gateup",a2[]="--parents",a3[]="1";
  char a4[]="--samples",a5[]="2",a6[]="--warmup",a7[]="1";
  char* arguments[]={a0,a1,a2,a3,a4,a5,a6,a7};
  const int result=benchmark_entry(8,arguments);
  if(!injected||result!=3) {
    std::fprintf(stderr,"WRITE_GUARD_FAIL phase=%s injected=%d benchmark_exit=%d expected=3\n",
                 fault_phase,int(injected),result);
    return 1;
  }
  std::printf("WRITE_GUARD_PASS phase=%s benchmark_exit=3 (output gate rejected no-op)\n",fault_phase);
  return 0;
}
