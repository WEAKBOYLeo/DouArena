#include "douarena/rule_agent.hpp"
#include "douarena/action_table.hpp"

#include <algorithm>

namespace douarena {

uint16_t rule_agent_select_index(const GameState& g,
                                 const std::vector<uint16_t>& legal_ids) {
    if (legal_ids.size() <= 1) return 0;
    const auto& tbl = ActionTable::instance();
    const int seat = g.turn;
    const bool is_leading = (g.to_beat == kActionPass) || (g.last_player == seat);

    if (is_leading) {
        int best_idx = -1;
        int best_score = 999999;
        for (size_t i = 0; i < legal_ids.size(); ++i) {
            const auto& e = tbl.entry(legal_ids[i]);
            if (legal_ids[i] == kActionPass || (e.flags & 1)) continue;
            int rank = (e.info.rank >= 0) ? e.info.rank : 0;
            int score = rank * 10 - static_cast<int>(e.num_cards);
            if (score < best_score) {
                best_score = score;
                best_idx = static_cast<int>(i);
            }
        }
        return (best_idx >= 0) ? static_cast<uint16_t>(best_idx) : 0;
    }

    const int rival_seat = g.last_player;
    const bool is_teammate = (seat != kSeatLandlord) && (rival_seat != kSeatLandlord);
    const auto& beat_e = tbl.entry(g.to_beat);

    int pass_idx = -1;
    for (size_t i = 0; i < legal_ids.size(); ++i) {
        if (legal_ids[i] == kActionPass) {
            pass_idx = static_cast<int>(i);
            break;
        }
    }

    if (is_teammate) {
        if (beat_e.info.rank >= 10 || (beat_e.flags & 1)) {
            if (pass_idx >= 0) return static_cast<uint16_t>(pass_idx);
        }
    }

    int min_enemy_hand = (seat == kSeatLandlord)
                             ? std::min(g.n_left[kSeatDown], g.n_left[kSeatUp])
                             : g.n_left[kSeatLandlord];

    int best_non_bomb = -1;
    int best_nb_score = 999999;
    int best_bomb = -1;
    int best_bomb_rank = 999;

    for (size_t i = 0; i < legal_ids.size(); ++i) {
        if (legal_ids[i] == kActionPass) continue;
        const auto& e = tbl.entry(legal_ids[i]);
        if (e.flags & 1) {
            int r = (e.info.type == MT_ROCKET) ? 15 : e.info.rank;
            if (r < best_bomb_rank) {
                best_bomb_rank = r;
                best_bomb = static_cast<int>(i);
            }
        } else {
            int r = (e.info.rank >= 0) ? e.info.rank : 0;
            int score = r * 10 - static_cast<int>(e.num_cards);
            if (score < best_nb_score) {
                best_nb_score = score;
                best_non_bomb = static_cast<int>(i);
            }
        }
    }

    if (best_non_bomb >= 0) {
        if (is_teammate && pass_idx >= 0) {
            const auto& cand_e = tbl.entry(legal_ids[best_non_bomb]);
            if (cand_e.info.rank >= 11 && min_enemy_hand > 4) {
                return static_cast<uint16_t>(pass_idx);
            }
        }
        return static_cast<uint16_t>(best_non_bomb);
    }

    if (best_bomb >= 0 && !is_teammate && (min_enemy_hand <= 5 || pass_idx < 0)) {
        return static_cast<uint16_t>(best_bomb);
    }

    if (pass_idx >= 0) return static_cast<uint16_t>(pass_idx);
    return 0;
}

}  // namespace douarena
