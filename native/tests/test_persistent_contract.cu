#include "t4chain_persistent.h"

#include <cassert>

int main() {
  using Layout = t4chain::Sm75PersistentLayout;
  static_assert(Layout::kParentsPerCta == 16);
  static_assert(Layout::kThreads == 512);
  static_assert(Layout::kStatePingPongBytes == 24576);
  static_assert(Layout::kStagedCellBytes == 34368);
  static_assert(Layout::kDynamicSharedBytes == 60992);
  static_assert(Layout::kDynamicSharedBytes <= 64 * 1024);
  static_assert(Layout::kRegistersPerThreadCeiling == 128);
  assert(t4chain::sm75_grid_blocks(40) == 40);
  assert(t4chain::parents_per_microtile(40) == 640);
  return 0;
}
