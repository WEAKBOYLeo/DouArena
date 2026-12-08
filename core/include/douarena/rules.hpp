#pragma once

#include <cstdint>
#include <vector>
#include "douarena/cards.hpp"

namespace douarena {

struct RuleSet {
    bool allow_four_two_solo = true;
    bool allow_four_two_pair = true;
    bool allow_plane_wings = true;
    bool allow_rocket = true;
    bool bomb_doubles_score = true;
    bool enable_bidding = false;
};

enum MoveType : uint8_t {
    MT_PASS = 0,
    MT_SINGLE = 1,
    MT_PAIR = 2,
    MT_TRIPLE = 3,
    MT_BOMB = 4,
    MT_ROCKET = 5,
    MT_TRIPLE_ONE = 6,
    MT_TRIPLE_TWO = 7,
    MT_STRAIGHT = 8,
    MT_PAIR_STRAIGHT = 9,
    MT_PLANE = 10,
    MT_PLANE_SOLO = 11,
    MT_PLANE_PAIR = 12,
    MT_FOUR_TWO = 13,
    MT_FOUR_TWO_PAIR = 14,
    MT_WRONG = 15,
};

constexpr int kMinStraight = 5;
constexpr int kMinPairChain = 3;
constexpr int kMinPlane = 2;

struct MoveInfo {
    uint8_t type = MT_WRONG;
    int8_t rank = -1;
    uint8_t len = 1;
};

MoveInfo detect_move(PackedHand m);

inline bool is_bomb_like_info(MoveInfo info) {
    return info.type == MT_BOMB || info.type == MT_ROCKET;
}

inline bool is_bomb_like(PackedHand m) {
    return is_bomb_like_info(detect_move(m));
}

bool is_largest_move(MoveInfo info);

// Generates all valid moves from `hand` (written into `out`, clearing first).
void gen_all_moves(PackedHand hand, std::vector<PackedHand>& out);

// Generates legal concrete moves against `to_beat` (empty = free lead).
void gen_legal_moves(PackedHand hand, PackedHand to_beat, std::vector<PackedHand>& out);

// Generates legal global action IDs against `to_beat_id` (0 = free lead).
void gen_legal_action_ids(PackedHand hand, uint16_t to_beat_id, std::vector<uint16_t>& out);

}  // namespace douarena
