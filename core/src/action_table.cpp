#include "douarena/action_table.hpp"

#include <algorithm>
#include <cassert>

namespace douarena {

namespace {

constexpr int kSolo0 = 0;
constexpr int kPair0 = 15;
constexpr int kTrio0 = 28;
constexpr int kTrioOne0 = 41;
constexpr int kTrioTwo0 = 223;
constexpr int kStraight0 = 379;
constexpr int kPairChain0 = 415;
constexpr int kPlane0 = 467;
constexpr int kPlaneSolo0 = 512;
constexpr int kPlanePair0 = 550;
constexpr int kFourTwo0 = 580;
constexpr int kFourTwoPair0 = 593;
constexpr int kBomb0 = 606;
constexpr int kRocketId = 619;
constexpr int kPassId = 620;

int chain_offset(int base, int len, int min_len) {
    int off = 0;
    for (int l = min_len; l < len; ++l) off += 13 - l;
    return base + off;
}

int chain_id(int base, int min_len, int start, int len) {
    return chain_offset(base, len, min_len) + start;
}

PackedHand make_chain_main(int start, int len, int repeat) {
    PackedHand m;
    for (int i = 0; i < len; ++i) m.add_rank(start + i, repeat);
    return m;
}

uint64_t mix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

template <class Fn>
void enum_kicker_multisets(int rank, int need, const int* max_cnt,
                           PackedHand cur, Fn&& fn) {
    if (need == 0) {
        fn(cur);
        return;
    }
    if (rank >= kRanks) return;
    int mx = std::min(max_cnt[rank], need);
    for (int take = 0; take <= mx; ++take) {
        PackedHand nxt = cur;
        if (take > 0) nxt.add_rank(rank, take);
        enum_kicker_multisets(rank + 1, need - take, max_cnt, nxt, fn);
    }
}

template <class Fn>
void enum_distinct_pairs(int start_rank, int need, const bool* allowed,
                         PackedHand cur, Fn&& fn) {
    if (need == 0) {
        fn(cur);
        return;
    }
    for (int r = start_rank; r < kNormalRanks; ++r) {
        if (!allowed[r]) continue;
        PackedHand nxt = cur;
        nxt.add_rank(r, 2);
        enum_distinct_pairs(r + 1, need - 1, allowed, nxt, fn);
    }
}

}  // namespace

const ActionTable& ActionTable::instance() {
    static const ActionTable inst;
    return inst;
}

ActionTable::ActionTable() {
    build_abstract_table();
    build_concrete_table();
}

void ActionTable::build_abstract_table() {
    abstract_actions_.reserve(kNumAbstractActions);
    auto push = [&](uint8_t kind, int rank, int len, bool kicker,
                    PackedHand main, std::string name) {
        AbstractAction a;
        a.id = static_cast<int>(abstract_actions_.size());
        a.kind = kind;
        a.rank = static_cast<int8_t>(rank);
        a.len = static_cast<uint8_t>(len);
        a.has_kicker = kicker;
        a.main = main;
        a.name = std::move(name);
        abstract_actions_.push_back(std::move(a));
    };

    for (int r = 0; r < kRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 1);
        push(MT_SINGLE, r, 1, false, m, std::string(1, rank_char(r)));
    }
    for (int r = 0; r < kNormalRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 2);
        push(MT_PAIR, r, 1, false, m, std::string(2, rank_char(r)));
    }
    for (int r = 0; r < kNormalRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 3);
        push(MT_TRIPLE, r, 1, false, m, std::string(3, rank_char(r)));
    }
    for (int t = 0; t < kNormalRanks; ++t) {
        for (int k = 0; k < kRanks; ++k) {
            if (k == t) continue;
            PackedHand m;
            m.add_rank(t, 3);
            m.add_rank(k, 1);
            push(MT_TRIPLE_ONE, t, 1, false, m,
                 std::string(3, rank_char(t)) + rank_char(k));
        }
    }
    for (int t = 0; t < kNormalRanks; ++t) {
        for (int p = 0; p < kNormalRanks; ++p) {
            if (p == t) continue;
            PackedHand m;
            m.add_rank(t, 3);
            m.add_rank(p, 2);
            push(MT_TRIPLE_TWO, t, 1, false, m,
                 std::string(3, rank_char(t)) + std::string(2, rank_char(p)));
        }
    }
    for (int len = 5; len <= 12; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            std::string nm;
            for (int i = 0; i < len; ++i) nm += rank_char(s + i);
            push(MT_STRAIGHT, s, len, false, make_chain_main(s, len, 1), nm);
        }
    }
    for (int len = 3; len <= 10; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            std::string nm;
            for (int i = 0; i < len; ++i) nm += std::string(2, rank_char(s + i));
            push(MT_PAIR_STRAIGHT, s, len, false, make_chain_main(s, len, 2), nm);
        }
    }
    for (int len = 2; len <= 6; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            std::string nm;
            for (int i = 0; i < len; ++i) nm += std::string(3, rank_char(s + i));
            push(MT_PLANE, s, len, false, make_chain_main(s, len, 3), nm);
        }
    }
    for (int len = 2; len <= 5; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            std::string nm;
            for (int i = 0; i < len; ++i) nm += std::string(3, rank_char(s + i));
            nm += std::string(static_cast<size_t>(len), '*');
            push(MT_PLANE_SOLO, s, len, true, make_chain_main(s, len, 3), nm);
        }
    }
    for (int len = 2; len <= 4; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            std::string nm;
            for (int i = 0; i < len; ++i) nm += std::string(3, rank_char(s + i));
            nm += std::string(static_cast<size_t>(2 * len), '*');
            push(MT_PLANE_PAIR, s, len, true, make_chain_main(s, len, 3), nm);
        }
    }
    for (int r = 0; r < kNormalRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 4);
        push(MT_FOUR_TWO, r, 1, true, m, std::string(4, rank_char(r)) + "**");
    }
    for (int r = 0; r < kNormalRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 4);
        push(MT_FOUR_TWO_PAIR, r, 1, true, m,
             std::string(4, rank_char(r)) + "****");
    }
    for (int r = 0; r < kNormalRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 4);
        push(MT_BOMB, r, 1, false, m, std::string(4, rank_char(r)));
    }
    {
        PackedHand m;
        m.add_rank(13, 1);
        m.add_rank(14, 1);
        push(MT_ROCKET, -1, 1, false, m, "BR");
    }
    push(MT_PASS, -1, 1, false, PackedHand{}, "pass");
}

void ActionTable::build_concrete_table() {
    std::vector<uint64_t> raw_hands;
    raw_hands.reserve(52000);
    raw_hands.push_back(0ULL);  // kActionPass = 0

    // Singles, pairs, triples, bombs, rocket
    for (int r = 0; r < kRanks; ++r) {
        PackedHand m;
        m.add_rank(r, 1);
        raw_hands.push_back(m.bits);
    }
    for (int r = 0; r < kNormalRanks; ++r) {
        for (int c = 2; c <= 4; ++c) {
            PackedHand m;
            m.add_rank(r, c);
            raw_hands.push_back(m.bits);
        }
    }
    {
        PackedHand m;
        m.add_rank(13, 1);
        m.add_rank(14, 1);
        raw_hands.push_back(m.bits);
    }

    // Trio + 1 & Trio + 2
    for (int t = 0; t < kNormalRanks; ++t) {
        for (int k = 0; k < kRanks; ++k) {
            if (k == t) continue;
            PackedHand m;
            m.add_rank(t, 3);
            m.add_rank(k, 1);
            raw_hands.push_back(m.bits);
        }
        for (int p = 0; p < kNormalRanks; ++p) {
            if (p == t) continue;
            PackedHand m;
            m.add_rank(t, 3);
            m.add_rank(p, 2);
            raw_hands.push_back(m.bits);
        }
    }

    // Straights, pair straights, planes without wings
    for (int len = 5; len <= 12; ++len)
        for (int s = 0; s + len <= 12; ++s)
            raw_hands.push_back(make_chain_main(s, len, 1).bits);
    for (int len = 3; len <= 10; ++len)
        for (int s = 0; s + len <= 12; ++s)
            raw_hands.push_back(make_chain_main(s, len, 2).bits);
    for (int len = 2; len <= 6; ++len)
        for (int s = 0; s + len <= 12; ++s)
            raw_hands.push_back(make_chain_main(s, len, 3).bits);

    // Plane + solos (len 2..5, total cards <= 20)
    for (int len = 2; len <= 5; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            PackedHand pl = make_chain_main(s, len, 3);
            int max_cnt[kRanks];
            for (int r = 0; r < kNormalRanks; ++r) max_cnt[r] = 4;
            max_cnt[13] = 1;
            max_cnt[14] = 1;
            for (int i = 0; i < len; ++i) max_cnt[s + i] = 0;
            enum_kicker_multisets(0, len, max_cnt, pl, [&](PackedHand m) {
                raw_hands.push_back(m.bits);
            });
        }
    }

    // Plane + pairs (len 2..4, total cards <= 20)
    for (int len = 2; len <= 4; ++len) {
        for (int s = 0; s + len <= 12; ++s) {
            PackedHand pl = make_chain_main(s, len, 3);
            bool allowed[kNormalRanks];
            for (int r = 0; r < kNormalRanks; ++r) allowed[r] = true;
            for (int i = 0; i < len; ++i) allowed[s + i] = false;
            enum_distinct_pairs(0, len, allowed, pl, [&](PackedHand m) {
                raw_hands.push_back(m.bits);
            });
        }
    }

    // Four + 2 solos
    for (int f = 0; f < kNormalRanks; ++f) {
        PackedHand base;
        base.add_rank(f, 4);
        int max_cnt[kRanks];
        for (int r = 0; r < kNormalRanks; ++r) max_cnt[r] = 4;
        max_cnt[13] = 1;
        max_cnt[14] = 1;
        max_cnt[f] = 0;
        enum_kicker_multisets(0, 2, max_cnt, base, [&](PackedHand m) {
            raw_hands.push_back(m.bits);
        });
    }

    // Four + 2 pairs
    for (int f = 0; f < kNormalRanks; ++f) {
        PackedHand base;
        base.add_rank(f, 4);
        bool allowed[kNormalRanks];
        for (int r = 0; r < kNormalRanks; ++r) allowed[r] = (r != f);
        enum_distinct_pairs(0, 2, allowed, base, [&](PackedHand m) {
            raw_hands.push_back(m.bits);
        });
    }

    // Deduplicate while keeping index 0 = pass (0ULL).
    std::sort(raw_hands.begin() + 1, raw_hands.end());
    raw_hands.erase(std::unique(raw_hands.begin() + 1, raw_hands.end()), raw_hands.end());

    assert(raw_hands.size() < kInvalidAction && "ActionTable exceeds uint16_t capacity");

    const size_t n = raw_hands.size();
    entries_.resize(n);
    mask54_.resize(n);
    hand_bits_.resize(n);
    move_type_.resize(n);
    move_rank_.resize(n);
    move_len_.resize(n);
    num_cards_.resize(n);
    abstract_id_.resize(n);
    flags_.resize(n);

    // Open addressing hash table: power-of-two size >= 2 * n
    size_t ht_cap = 1;
    while (ht_cap < n * 2) ht_cap <<= 1;
    ht_keys_.assign(ht_cap, ~0ULL);
    ht_vals_.assign(ht_cap, kInvalidAction);
    ht_mask_ = ht_cap - 1;

    for (size_t i = 0; i < n; ++i) {
        PackedHand h(raw_hands[i]);
        MoveInfo info = detect_move(h);
        uint8_t fl = 0;
        if (is_bomb_like_info(info)) fl |= 1;
        if (is_largest_move(info)) fl |= 2;

        int abs_id = concrete_to_abstract(h, info);
        uint64_t m54 = h.to_mask54();
        uint8_t nc = static_cast<uint8_t>(h.total());

        entries_[i] = ActionEntry{h, m54, info, nc, static_cast<int16_t>(abs_id), fl};
        mask54_[i] = m54;
        hand_bits_[i] = h.bits;
        move_type_[i] = info.type;
        move_rank_[i] = info.rank;
        move_len_[i] = info.len;
        num_cards_[i] = nc;
        abstract_id_[i] = static_cast<int16_t>(abs_id);
        flags_[i] = fl;

        if (info.type < 16) {
            by_type_[info.type].push_back(static_cast<uint16_t>(i));
        }
        insert_hash(h.bits, static_cast<uint16_t>(i));
    }
}

void ActionTable::insert_hash(uint64_t bits, uint16_t id) {
    size_t idx = static_cast<size_t>(mix64(bits)) & ht_mask_;
    while (ht_keys_[idx] != ~0ULL) {
        idx = (idx + 1) & ht_mask_;
    }
    ht_keys_[idx] = bits;
    ht_vals_[idx] = id;
}

uint16_t ActionTable::lookup(PackedHand h) const {
    size_t idx = static_cast<size_t>(mix64(h.bits)) & ht_mask_;
    while (true) {
        uint64_t k = ht_keys_[idx];
        if (k == h.bits) return ht_vals_[idx];
        if (k == ~0ULL) return kInvalidAction;
        idx = (idx + 1) & ht_mask_;
    }
}

int concrete_to_abstract(PackedHand concrete, MoveInfo info) {
    switch (info.type) {
        case MT_PASS: return kPassId;
        case MT_SINGLE: return kSolo0 + info.rank;
        case MT_PAIR: return kPair0 + info.rank;
        case MT_TRIPLE: return kTrio0 + info.rank;
        case MT_BOMB: return kBomb0 + info.rank;
        case MT_ROCKET: return kRocketId;
        case MT_TRIPLE_ONE: {
            int kicker = -1;
            for (int r = 0; r < kRanks; ++r) {
                if (r != info.rank && concrete.count(r) > 0) kicker = r;
            }
            int idx = 0;
            for (int k = 0; k < kRanks; ++k) {
                if (k == info.rank) continue;
                if (k == kicker) return kTrioOne0 + info.rank * 14 + idx;
                ++idx;
            }
            return -1;
        }
        case MT_TRIPLE_TWO: {
            int pair = -1;
            for (int r = 0; r < kNormalRanks; ++r) {
                if (r != info.rank && concrete.count(r) == 2) pair = r;
            }
            int idx = 0;
            for (int k = 0; k < kNormalRanks; ++k) {
                if (k == info.rank) continue;
                if (k == pair) return kTrioTwo0 + info.rank * 12 + idx;
                ++idx;
            }
            return -1;
        }
        case MT_STRAIGHT: return chain_id(kStraight0, 5, info.rank, info.len);
        case MT_PAIR_STRAIGHT: return chain_id(kPairChain0, 3, info.rank, info.len);
        case MT_PLANE: return chain_id(kPlane0, 2, info.rank, info.len);
        case MT_PLANE_SOLO: return chain_id(kPlaneSolo0, 2, info.rank, info.len);
        case MT_PLANE_PAIR: return chain_id(kPlanePair0, 2, info.rank, info.len);
        case MT_FOUR_TWO: return kFourTwo0 + info.rank;
        case MT_FOUR_TWO_PAIR: return kFourTwoPair0 + info.rank;
        default: return -1;
    }
}

bool abstract_matches(const AbstractAction& a, PackedHand concrete) {
    if (!concrete.contains(a.main)) return false;
    if (!a.has_kicker) return concrete == a.main;

    PackedHand wing = concrete;
    wing.sub(a.main);
    if (a.kind == MT_PLANE_SOLO) return wing.total() == a.len;
    if (a.kind == MT_PLANE_PAIR) {
        if (wing.total() != 2 * a.len) return false;
        int pairs = 0;
        for (int r = 0; r < kNormalRanks; ++r) {
            int c = wing.count(r);
            if (c == 2) ++pairs;
            else if (c != 0) return false;
        }
        return pairs == a.len && wing.count(13) == 0 && wing.count(14) == 0;
    }
    if (a.kind == MT_FOUR_TWO) return wing.total() == 2;
    if (a.kind == MT_FOUR_TWO_PAIR) {
        if (wing.total() != 4) return false;
        int pairs = 0;
        for (int r = 0; r < kNormalRanks; ++r) {
            int c = wing.count(r);
            if (c == 2) ++pairs;
            else if (c != 0) return false;
        }
        return pairs == 2 && wing.count(13) == 0 && wing.count(14) == 0;
    }
    return false;
}

uint16_t decode_concrete_id(int abstract_id,
                            const std::vector<uint16_t>& legal_ids,
                            PackedHand hand) {
    const auto& tbl = ActionTable::instance();
    const AbstractAction& a = tbl.abstract_actions()[abstract_id];
    if (!a.has_kicker) {
        for (uint16_t id : legal_ids) {
            if (tbl.entry(id).hand == a.main) return id;
        }
        return tbl.lookup(a.main);
    }

    struct Cand {
        uint16_t id;
        PackedHand kicker;
    };
    std::vector<Cand> candidates;
    for (uint16_t id : legal_ids) {
        PackedHand m = tbl.entry(id).hand;
        if (!abstract_matches(a, m)) continue;
        PackedHand k = m;
        k.sub(a.main);
        candidates.push_back({id, k});
    }
    if (candidates.empty()) return legal_ids.empty() ? kActionPass : legal_ids[0];
    if (candidates.size() == 1) return candidates.front().id;

    std::vector<PackedHand> playable;
    gen_all_moves(hand, playable);

    size_t best = 0;
    double best_score = 1e18;
    for (size_t i = 0; i < candidates.size(); ++i) {
        int n = 0;
        PackedHand kc = candidates[i].kicker;
        for (PackedHand p : playable) {
            if (p.contains(kc)) ++n;
        }
        double rank_sum = 0.0;
        for (int r = 0; r < kRanks; ++r) {
            rank_sum += static_cast<double>(kc.count(r) * r);
        }
        double score = static_cast<double>(n) + 0.1 * rank_sum;
        if (score < best_score) {
            best_score = score;
            best = i;
        }
    }
    return candidates[best].id;
}

}  // namespace douarena
