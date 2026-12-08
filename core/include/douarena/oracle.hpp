#pragma once

#include <cstddef>
#include "douarena/cards.hpp"

namespace douarena {

// Minimum moves to play out all cards in `hand` (PerfectDou Appendix E.1).
// Uses a thread-local direct-mapped cache so 384 threads scale lock-free.
int min_steps(PackedHand hand);

void clear_oracle_cache();
size_t oracle_cache_size();

}  // namespace douarena
