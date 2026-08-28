#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace t4chain::beam57 {

struct Workspace {
  float* keys_in;
  float* keys_out;
  std::uint32_t* ids_in;
  std::uint32_t* ids_out;
  void* sort_temp;
  std::size_t sort_temp_bytes;
};

std::size_t required_sort_temp_bytes(int parents);

// Selects the globally cheapest `parents` of `parents*24` action candidates and
// materializes only the retained children. No full child tensor is written.
cudaError_t launch_step(const std::uint8_t* frontier, const half* action_costs,
                        const std::uint8_t* move_permutations,
                        std::uint8_t* next_frontier,
                        std::uint32_t* selected_parent,
                        std::uint8_t* selected_action, int parents,
                        Workspace const& workspace, cudaStream_t stream);

}  // namespace t4chain::beam57
