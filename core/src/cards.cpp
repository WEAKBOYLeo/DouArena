#include "douarena/cards.hpp"

#include <algorithm>

namespace douarena {

namespace {
constexpr int kValues[kRanks] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30};
constexpr char kChars[kRanks] = {'3', '4', '5', '6', '7', '8', '9', 'T',
                                 'J', 'Q', 'K', 'A', '2', 'B', 'R'};
}  // namespace

int rank_value(int rank_index) { return kValues[rank_index]; }

int value_to_rank(int value) {
    switch (value) {
        case 17: return 12;
        case 20: return 13;
        case 30: return 14;
        default: return value - 3;
    }
}

char rank_char(int rank_index) { return kChars[rank_index]; }

int char_to_rank(char c) {
    for (int r = 0; r < kRanks; ++r) {
        if (kChars[r] == c) return r;
    }
    return -1;
}

uint64_t PackedHand::to_mask54() const {
    uint64_t m = 0;
    for (int r = 0; r < kNormalRanks; ++r) {
        int cnt = count(r);
        if (cnt > 0) {
            uint64_t ones = (1ULL << cnt) - 1ULL;
            m |= ones << (4 * r);
        }
    }
    if (count(13)) m |= (1ULL << 52);
    if (count(14)) m |= (1ULL << 53);
    return m;
}

std::string PackedHand::str() const {
    std::string s;
    s.reserve(20);
    for (int r = 0; r < kRanks; ++r) {
        int cnt = count(r);
        if (cnt > 0) s.append(static_cast<size_t>(cnt), kChars[r]);
    }
    return s;
}

PackedHand PackedHand::parse(std::string_view s) {
    PackedHand h;
    for (char ch : s) {
        int r = char_to_rank(ch);
        if (r >= 0) h.add_rank(r, 1);
    }
    return h;
}

PackedHand PackedHand::from_douzero_values(const std::vector<int>& vals) {
    PackedHand h;
    for (int v : vals) {
        int r = value_to_rank(v);
        if (r >= 0 && r < kRanks) h.add_rank(r, 1);
    }
    return h;
}

std::vector<int> PackedHand::to_douzero_values() const {
    std::vector<int> out;
    out.reserve(total());
    for (int r = 0; r < kRanks; ++r) {
        int cnt = count(r);
        for (int k = 0; k < cnt; ++k) out.push_back(rank_value(r));
    }
    return out;
}

}  // namespace douarena
