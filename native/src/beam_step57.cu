#include "t4chain_beam_step57.h"

#include <cub/device/device_radix_sort.cuh>

namespace t4chain::beam57 {
namespace {

__global__ void make_keys(const half* costs, float* keys,
                          std::uint32_t* ids, int candidates) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < candidates) {
    keys[index] = __half2float(costs[index]);
    ids[index] = static_cast<std::uint32_t>(index);
  }
}

__global__ void gather_selected(const std::uint8_t* frontier,
                                const std::uint8_t* permutations,
                                const std::uint32_t* sorted_ids,
                                std::uint8_t* next_frontier,
                                std::uint32_t* selected_parent,
                                std::uint8_t* selected_action, int parents) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = parents * 96;
  if (index >= total) return;
  const int selected = index / 96, position = index % 96;
  const std::uint32_t candidate = sorted_ids[selected];
  const std::uint32_t parent = candidate / 24;
  const std::uint8_t action = static_cast<std::uint8_t>(candidate % 24);
  next_frontier[index] = frontier[parent * 96 + permutations[action * 96 + position]];
  if (position == 0) {
    selected_parent[selected] = parent;
    selected_action[selected] = action;
  }
}

}  // namespace

std::size_t required_sort_temp_bytes(int parents) {
  if (parents <= 0) return 0;
  std::size_t bytes = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, bytes, static_cast<float*>(nullptr),
                                  static_cast<float*>(nullptr),
                                  static_cast<std::uint32_t*>(nullptr),
                                  static_cast<std::uint32_t*>(nullptr),
                                  parents * 24);
  return bytes;
}

cudaError_t launch_step(const std::uint8_t* frontier, const half* action_costs,
                        const std::uint8_t* move_permutations,
                        std::uint8_t* next_frontier,
                        std::uint32_t* selected_parent,
                        std::uint8_t* selected_action, int parents,
                        Workspace const& w, cudaStream_t stream) {
  if (!frontier || !action_costs || !move_permutations || !next_frontier ||
      !selected_parent || !selected_action || parents <= 0 || !w.keys_in ||
      !w.keys_out || !w.ids_in || !w.ids_out || !w.sort_temp)
    return cudaErrorInvalidValue;
  const int candidates = parents * 24;
  make_keys<<<(candidates + 255) / 256, 256, 0, stream>>>(
      action_costs, w.keys_in, w.ids_in, candidates);
  std::size_t required = 0;
  auto error = cub::DeviceRadixSort::SortPairs(
      nullptr, required, w.keys_in, w.keys_out, w.ids_in, w.ids_out,
      candidates, 0, sizeof(float) * 8, stream);
  if (error != cudaSuccess || w.sort_temp_bytes < required)
    return error == cudaSuccess ? cudaErrorInvalidValue : error;
  error = cub::DeviceRadixSort::SortPairs(
      w.sort_temp, required, w.keys_in, w.keys_out, w.ids_in, w.ids_out,
      candidates, 0, sizeof(float) * 8, stream);
  if (error != cudaSuccess) return error;
  gather_selected<<<(parents * 96 + 255) / 256, 256, 0, stream>>>(
      frontier, move_permutations, w.ids_out, next_frontier,
      selected_parent, selected_action, parents);
  return cudaPeekAtLastError();
}

}  // namespace t4chain::beam57
