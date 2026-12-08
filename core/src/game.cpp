#include "douarena/game.hpp"
#include "douarena/action_table.hpp"
#include "douarena/rng.hpp"

#include <algorithm>
#include <cstring>

namespace douarena {

void GameState::deal(uint64_t seed, uint32_t gid, const RuleSet& rs) {
    *this = GameState{};
    rules = rs;
    game_id = gid;
    PhiloxRng rng(seed, gid);
    auto deck = deal_deck(rng);

    // Same allocation as DouZero & PerfectDouCPP:
    //   landlord: [0, 20), bottom: [17, 20), landlord_up: [20, 37), landlord_down: [37, 54)
    for (int i = 0; i < 20; ++i) hand[kSeatLandlord].add_rank(deck[i], 1);
    for (int i = 17; i < 20; ++i) bottom.add_rank(deck[i], 1);
    for (int i = 20; i < 37; ++i) hand[kSeatUp].add_rank(deck[i], 1);
    for (int i = 37; i < 54; ++i) hand[kSeatDown].add_rank(deck[i], 1);

    n_left[kSeatLandlord] = 20;
    n_left[kSeatDown] = 17;
    n_left[kSeatUp] = 17;

    turn = kSeatLandlord;
    last_player = kSeatLandlord;
    phase = Phase::Play;
    winner = -1;
}

void GameState::legal_action_ids(std::vector<uint16_t>& out) const {
    gen_legal_action_ids(hand[turn], to_beat, out);
}

void GameState::step(uint16_t action_id) {
    if (phase == Phase::Terminal) return;
    const auto& tbl = ActionTable::instance();
    const ActionEntry& ae = tbl.entry(action_id);

    if (action_id != kActionPass) {
        last_player = turn;
        consecutive_passes = 0;
        to_beat = action_id;
        if (ae.flags & 1) ++bomb_count;

        hand[turn].sub(ae.hand);
        played[turn].add(ae.hand);
        n_left[turn] = static_cast<uint8_t>(n_left[turn] - ae.num_cards);

        if (turn == kSeatLandlord && !bottom.empty()) {
            for (int r = 0; r < kRanks; ++r) {
                int bc = bottom.count(r);
                int mc = ae.hand.count(r);
                if (bc > 0 && mc > 0) {
                    bottom.sub_rank(r, std::min(bc, mc));
                }
            }
        }

        if (n_left[turn] == 0) {
            phase = Phase::Terminal;
            winner = (turn == kSeatLandlord) ? 0 : 1;
        }
    } else {
        ++consecutive_passes;
        if (consecutive_passes >= 2) {
            to_beat = kActionPass;
        }
    }

    last_move[turn] = action_id;
    // Slide 30-step history window
    std::memmove(recent_history, recent_history + 1, 29 * sizeof(uint16_t));
    recent_history[29] = action_id;
    ++step_count;

    if (phase != Phase::Terminal) {
        turn = static_cast<uint8_t>((turn + 1) % 3);
    }
}

double GameState::payoff_adp(int seat) const {
    double mult = 1.0;
    for (int i = 0; i < bomb_count; ++i) mult *= 2.0;
    bool landlord_wins = (winner == 0);
    if (seat == kSeatLandlord) return landlord_wins ? 2.0 * mult : -2.0 * mult;
    return landlord_wins ? -mult : mult;
}

double GameState::payoff(int seat, RewardMode mode) const {
    if (mode == RewardMode::PerfectDouADP) {
        return payoff_adp(seat);
    }
    bool landlord_wins = (winner == 0);
    bool seat_won = (seat == kSeatLandlord) ? landlord_wins : !landlord_wins;
    double sign = seat_won ? 1.0 : -1.0;
    switch (mode) {
        case RewardMode::DouZeroWP:
            return sign;
        case RewardMode::DouZeroADP: {
            double mult = 1.0;
            for (int i = 0; i < bomb_count; ++i) mult *= 2.0;
            return sign * mult;
        }
        case RewardMode::DouZeroLogADP:
            return sign * static_cast<double>(bomb_count + 1);
        default:
            return payoff_adp(seat);
    }
}

}  // namespace douarena
