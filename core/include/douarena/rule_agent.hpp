#pragma once

#include <cstdint>
#include <vector>
#include "douarena/game.hpp"

namespace douarena {

// Heuristic rule agent (port of PerfectDouCPP::RuleAgent), returns index into legal_ids.
uint16_t rule_agent_select_index(const GameState& g, const std::vector<uint16_t>& legal_ids);

}  // namespace douarena
