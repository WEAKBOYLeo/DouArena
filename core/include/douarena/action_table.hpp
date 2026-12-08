#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "douarena/cards.hpp"
#include "douarena/rules.hpp"

namespace douarena {

constexpr uint16_t kActionPass = 0;
constexpr uint16_t kInvalidAction = 0xFFFF;
constexpr int kNumAbstractActions = 621;

struct ActionEntry {
    PackedHand hand;
    uint64_t mask54 = 0;
    MoveInfo info{};
    uint8_t num_cards = 0;
    int16_t abstract_id = -1;
    uint8_t flags = 0;  // bit0: is_bomb_like, bit1: is_largest
};

struct AbstractAction {
    int id = -1;
    uint8_t kind = MT_WRONG;
    int8_t rank = -1;
    uint8_t len = 1;
    bool has_kicker = false;
    PackedHand main;
    std::string name;
};

class ActionTable {
public:
    static const ActionTable& instance();

    size_t size() const { return entries_.size(); }
    const ActionEntry& entry(uint16_t id) const { return entries_[id]; }
    const std::vector<ActionEntry>& entries() const { return entries_; }

    // Contiguous SoA tables for zero-copy upload to GPU.
    const uint64_t* mask54_data() const { return mask54_.data(); }
    const uint64_t* hand_bits_data() const { return hand_bits_.data(); }
    const uint8_t* move_type_data() const { return move_type_.data(); }
    const int8_t* move_rank_data() const { return move_rank_.data(); }
    const uint8_t* move_len_data() const { return move_len_.data(); }
    const uint8_t* num_cards_data() const { return num_cards_.data(); }
    const int16_t* abstract_id_data() const { return abstract_id_.data(); }
    const uint8_t* flags_data() const { return flags_.data(); }

    // O(1) lookup by PackedHand. Returns kInvalidAction if not in table.
    uint16_t lookup(PackedHand h) const;

    // Candidate action IDs grouped by MoveType (0..14) for fast filtering.
    const std::vector<uint16_t>& by_type(uint8_t move_type) const {
        return by_type_[move_type];
    }

    const std::vector<AbstractAction>& abstract_actions() const {
        return abstract_actions_;
    }

private:
    ActionTable();

    void build_abstract_table();
    void build_concrete_table();
    void insert_hash(uint64_t bits, uint16_t id);

    std::vector<ActionEntry> entries_;
    std::vector<uint64_t> mask54_;
    std::vector<uint64_t> hand_bits_;
    std::vector<uint8_t> move_type_;
    std::vector<int8_t> move_rank_;
    std::vector<uint8_t> move_len_;
    std::vector<uint8_t> num_cards_;
    std::vector<int16_t> abstract_id_;
    std::vector<uint8_t> flags_;

    std::vector<uint16_t> by_type_[16];
    std::vector<AbstractAction> abstract_actions_;

    // Open-addressing hash table: hand_bits -> action_id
    std::vector<uint64_t> ht_keys_;
    std::vector<uint16_t> ht_vals_;
    size_t ht_mask_ = 0;
};

int concrete_to_abstract(PackedHand concrete, MoveInfo info);
bool abstract_matches(const AbstractAction& action, PackedHand concrete);
uint16_t decode_concrete_id(int abstract_id,
                            const std::vector<uint16_t>& legal_ids,
                            PackedHand hand);

}  // namespace douarena
