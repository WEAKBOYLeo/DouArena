#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace douarena {

constexpr int kRanks = 15;
constexpr int kNormalRanks = 13;  // 3..2
constexpr int kDeckSize = 54;

// Ranks: 0=3 1=4 2=5 3=6 4=7 5=8 6=9 7=T 8=J 9=Q 10=K 11=A 12=2 13=B 14=R
// DouZero values: {3..14, 17, 20, 30}
int rank_value(int rank_index);
int value_to_rank(int value);
char rank_char(int rank_index);
int char_to_rank(char c);

// 64-bit nibble-packed multiset of 15 ranks.
// Rank r occupies bits [4*r .. 4*r+3], with value in [0, 4] (bit 3 is always 0).
struct PackedHand {
    uint64_t bits = 0;

    constexpr PackedHand() = default;
    constexpr explicit PackedHand(uint64_t b) : bits(b) {}

    constexpr int count(int r) const {
        return static_cast<int>((bits >> (4 * r)) & 0xFULL);
    }

    constexpr void set_count(int r, int n) {
        const uint64_t mask = 0xFULL << (4 * r);
        bits = (bits & ~mask) | (static_cast<uint64_t>(n) << (4 * r));
    }

    constexpr void add_rank(int r, int n = 1) {
        bits += static_cast<uint64_t>(n) << (4 * r);
    }

    constexpr void sub_rank(int r, int n = 1) {
        bits -= static_cast<uint64_t>(n) << (4 * r);
    }

    constexpr void add(PackedHand o) { bits += o.bits; }
    constexpr void sub(PackedHand o) { bits -= o.bits; }

    // Branchless O(1) multiset containment check.
    // Valid because each nibble in both operands is in [0, 4], so (8 + a_i) - b_i >= 4
    // never borrows across nibble boundaries; bit 3 remains 1 iff a_i >= b_i.
    constexpr bool contains(PackedHand o) const {
        constexpr uint64_t kHighBits = 0x8888888888888888ULL;
        return (((bits | kHighBits) - o.bits) & kHighBits) == kHighBits;
    }

    // Fast SWAR nibble sum (max total is 54 < 256).
    constexpr int total() const {
        uint64_t x = (bits & 0x0F0F0F0F0F0F0F0FULL) +
                     ((bits >> 4) & 0x0F0F0F0F0F0F0F0FULL);
        return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
    }

    constexpr bool empty() const { return bits == 0; }
    constexpr void clear() { bits = 0; }

    constexpr bool operator==(PackedHand o) const { return bits == o.bits; }
    constexpr bool operator!=(PackedHand o) const { return bits != o.bits; }

    // Bitboard representation matching DouZero's 54-bit _cards2array layout:
    // bits [4*r .. 4*r + count(r) - 1] = 1 for r in 0..12, bit 52 = B, bit 53 = R.
    uint64_t to_mask54() const;

    std::string str() const;
    static PackedHand parse(std::string_view s);
    static PackedHand from_douzero_values(const std::vector<int>& vals);
    std::vector<int> to_douzero_values() const;
};

}  // namespace douarena
