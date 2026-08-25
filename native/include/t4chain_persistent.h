#pragma once

#include <cstddef>

namespace t4chain {

struct Sm75PersistentLayout {
  static constexpr int kParentsPerCta = 16;
  static constexpr int kRegisters = 4;
  static constexpr int kMaxWidth = 96;
  static constexpr int kThreads = 16 * 32;
  static constexpr int kStatePingPongBytes =
      2 * kParentsPerCta * kRegisters * kMaxWidth * sizeof(short);
  static constexpr int kStagedCellBytes = 34368;
  static constexpr int kScratchBytes = 2 * 1024;
  static constexpr int kDynamicSharedBytes =
      kStatePingPongBytes + kStagedCellBytes + kScratchBytes;
  static constexpr int kRegistersPerThreadCeiling = 65536 / kThreads;
};

static_assert(Sm75PersistentLayout::kDynamicSharedBytes <= 64 * 1024,
              "SM75 persistent CTA exceeds the 64 KiB shared carveout");

constexpr int sm75_grid_blocks(int sm_count) { return sm_count; }

constexpr int parents_per_microtile(int sm_count) {
  return sm75_grid_blocks(sm_count) * Sm75PersistentLayout::kParentsPerCta;
}

}  // namespace t4chain
