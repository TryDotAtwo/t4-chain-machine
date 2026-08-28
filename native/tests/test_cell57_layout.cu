#include "t4chain_cell57_sm75.h"

#include <cstdio>

int main() {
  using S = t4chain::cell57::Sm75Shape;
  static_assert(S::kTokens == 57);
  static_assert(S::kWidth == 256);
  static_assert(S::kFfn == 1024);
  static_assert(S::kCells == 6);
  static_assert(S::kSteps == 24);
  static_assert(S::kDynamicSharedBytes == 65152);
  std::printf("cell57_sm75_layout shared_bytes=%zu hidden_bytes=%zu kv_bytes=%zu steps=%d\n",
              S::kDynamicSharedBytes, S::kHiddenBytes, S::kKvBytes, S::kSteps);
  return 0;
}
