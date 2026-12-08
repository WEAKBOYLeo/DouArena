#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>
#include "douarena/cards.hpp"
#include "douarena/rules.hpp"

namespace douarena {

constexpr int kSeatLandlord = 0;
constexpr int kSeatDown = 1;
constexpr int kSeatUp = 2;

enum class Phase : uint8_t {
    Bidding = 0,
    Play = 1,
    Terminal = 2,
};

enum class RewardMode : uint8_t {
    DouZeroADP = 0,
    DouZeroWP = 1,
    DouZeroLogADP = 2,
    PerfectDouADP = 3,
};

// Compact, trivially copyable GameState (no dynamic allocation; fast memcpy for search/MCTS).
struct GameState {
    PackedHand hand[3]{};
    PackedHand played[3]{};
    PackedHand bottom{};

    uint16_t last_move[3]{};      // last action_id played by each seat (0 = pass)
    uint16_t recent_history[30]{}; // chronological sliding window of last 30 action_ids
    uint16_t to_beat = 0;          // current action_id to beat (0 = free lead)
    uint16_t step_count = 0;
    uint32_t game_id = 0;

    uint8_t turn = 0;
    uint8_t last_player = 0;
    uint8_t bomb_count = 0;
    uint8_t n_left[3]{};
    uint8_t consecutive_passes = 0;
    Phase phase = Phase::Play;
    int8_t winner = -1;  // 0 = landlord, 1 = peasants
    RuleSet rules{};

    void deal(uint64_t seed, uint32_t gid, const RuleSet& rs = RuleSet{});
    void legal_action_ids(std::vector<uint16_t>& out) const;
    void step(uint16_t action_id);

    bool over() const { return phase == Phase::Terminal; }
    int prev_seat() const { return (turn + 2) % 3; }
    int next_seat() const { return (turn + 1) % 3; }

    PackedHand unplayed() const {
        PackedHand u;
        u.bits = hand[0].bits + hand[1].bits + hand[2].bits;
        return u;
    }

    // PerfectDou symmetric zero-sum ADP: ±2 * 2^bombs (landlord), ∓1 * 2^bombs (peasants).
    double payoff_adp(int seat) const;

    // DouZero payoff matching env.py:
    //   DouZeroWP: ±1.0
    //   DouZeroADP: ±2^bombs
    //   DouZeroLogADP: ±(bombs + 1)
    double payoff(int seat, RewardMode mode) const;
};

static_assert(std::is_trivially_copyable_v<GameState>,
              "GameState must stay trivially copyable for fast search cloning");

}  // namespace douarena
