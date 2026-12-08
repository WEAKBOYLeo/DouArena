#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include "douarena/action_table.hpp"
#include "douarena/game.hpp"
#include "douarena/oracle.hpp"

namespace douarena {

// Compact 192-byte observation protocol sent from CPU workers to GPU featurizer/inference.
// Matches 3x64-byte cache lines; zero heap pointers; trivially copyable.
struct alignas(64) RawObs {
    uint64_t hand[3];         // 24 bytes: PackedHand per seat (0=L, 1=D, 2=U)
    uint64_t played[3];       // 24 bytes: PackedHand played per seat (0=L, 1=D, 2=U)
    uint64_t bottom;          //  8 bytes: remaining unplayed bottom cards (PackedHand)
    uint16_t last_move[3];    //  6 bytes: last action_id per seat (0=pass)
    uint16_t to_beat;         //  2 bytes: current action_id to beat (0=free lead)
    uint16_t history[30];     // 60 bytes: last 30 action_ids (front-padded with 0)
    uint8_t seat;             //  1 byte : acting seat (0=L, 1=D, 2=U)
    uint8_t last_player;      //  1 byte : last non-pass seat
    uint8_t bombs;            //  1 byte : bombs/rockets played so far
    uint8_t n_left[3];        //  3 bytes: remaining cards per seat (0=L, 1=D, 2=U)
    int8_t oracle_steps[3];   //  3 bytes: min_steps per seat (when compute_oracle=true, else -1)
    uint8_t flags;            //  1 byte : bit0=oracle_valid, bit1=is_free_lead
    uint16_t legal_n;         //  2 bytes: number of legal actions
    uint32_t legal_off;       //  4 bytes: offset into batch legal_ids / legal_oracle arrays
    uint32_t game_id;         //  4 bytes
    uint16_t step_idx;        //  2 bytes
    uint16_t policy_id;       //  2 bytes
    uint8_t _pad[44];         // 44 bytes -> total 192 bytes (3 cache lines)
};

static_assert(sizeof(RawObs) == 192, "RawObs must be exactly 192 bytes");
static_assert(alignof(RawObs) == 64, "RawObs must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<RawObs>, "RawObs must be trivially copyable");

inline void fill_raw_obs(const GameState& g, uint16_t policy_id, bool compute_oracle,
                         RawObs& out, std::vector<uint16_t>& legal_buf,
                         std::vector<int8_t>* legal_oracle_buf = nullptr,
                         uint32_t legal_offset = 0) {
    std::memset(&out, 0, sizeof(out));
    for (int s = 0; s < 3; ++s) {
        out.hand[s] = g.hand[s].bits;
        out.played[s] = g.played[s].bits;
        out.last_move[s] = g.last_move[s];
        out.n_left[s] = g.n_left[s];
    }
    out.bottom = g.bottom.bits;
    out.to_beat = g.to_beat;
    std::memcpy(out.history, g.recent_history, sizeof(out.history));
    out.seat = g.turn;
    out.last_player = g.last_player;
    out.bombs = g.bomb_count;

    g.legal_action_ids(legal_buf);
    out.legal_n = static_cast<uint16_t>(legal_buf.size());
    out.legal_off = legal_offset;
    out.game_id = g.game_id;
    out.step_idx = g.step_count;
    out.policy_id = policy_id;
    out.flags = (g.to_beat == 0 || g.last_player == g.turn) ? 2 : 0;

    if (compute_oracle) {
        out.flags |= 1;
        for (int s = 0; s < 3; ++s) {
            out.oracle_steps[s] = static_cast<int8_t>(min_steps(g.hand[s]));
        }
        if (legal_oracle_buf) {
            const auto& tbl = ActionTable::instance();
            legal_oracle_buf->resize(legal_buf.size());
            PackedHand cur_hand = g.hand[g.turn];
            for (size_t i = 0; i < legal_buf.size(); ++i) {
                PackedHand after = cur_hand;
                after.sub(tbl.entry(legal_buf[i]).hand);
                (*legal_oracle_buf)[i] = static_cast<int8_t>(min_steps(after));
            }
        }
    } else {
        out.oracle_steps[0] = -1;
        out.oracle_steps[1] = -1;
        out.oracle_steps[2] = -1;
    }
}

}  // namespace douarena
