#include "douarena/rules.hpp"
#include "douarena/action_table.hpp"

#include <algorithm>
#include <array>

namespace douarena {

namespace {

inline bool is_continuous_values(const int* vals, int n) {
    for (int i = 1; i < n; ++i) {
        if (vals[i] - vals[i - 1] != 1) return false;
    }
    return true;
}

template <class Fn>
void for_each_combination(const int* vals, int n, int num, Fn&& fn) {
    if (num > n || num <= 0) return;
    int idx[20];
    for (int i = 0; i < num; ++i) idx[i] = i;
    while (true) {
        fn(idx);
        int i = num - 1;
        while (i >= 0 && idx[i] == i + n - num) --i;
        if (i < 0) break;
        ++idx[i];
        for (int j = i + 1; j < num; ++j) idx[j] = idx[j - 1] + 1;
    }
}

class MoveGenerator {
public:
    explicit MoveGenerator(PackedHand hand) : hand_(hand) {
        for (int r = 0; r < kRanks; ++r) {
            cnt_[r] = hand.count(r);
            if (cnt_[r] > 0) present_ranks_[present_n_++] = r;
        }
    }

    void gen_all(std::vector<PackedHand>& out) const {
        out.clear();
        gen_singles(out);
        gen_pairs(out);
        gen_triples(out);
        gen_bombs(out);
        gen_rocket(out);
        gen_triple_solo(out);
        gen_triple_pair(out);
        gen_serials(1, kMinStraight, 0, out);
        gen_serials(2, kMinPairChain, 0, out);
        gen_serials(3, kMinPlane, 0, out);
        gen_plane_solo(0, out);
        gen_plane_pair(0, out);
        gen_four_two(out);
        gen_four_two_pair(out);
        dedupe(out);
    }

    void gen_by_type(uint8_t type, int len, std::vector<PackedHand>& out) const {
        out.clear();
        switch (type) {
            case MT_SINGLE: gen_singles(out); break;
            case MT_PAIR: gen_pairs(out); break;
            case MT_TRIPLE: gen_triples(out); break;
            case MT_BOMB:
                gen_bombs(out);
                gen_rocket(out);
                break;
            case MT_TRIPLE_ONE: gen_triple_solo(out); break;
            case MT_TRIPLE_TWO: gen_triple_pair(out); break;
            case MT_STRAIGHT: gen_serials(1, kMinStraight, len, out); break;
            case MT_PAIR_STRAIGHT: gen_serials(2, kMinPairChain, len, out); break;
            case MT_PLANE: gen_serials(3, kMinPlane, len, out); break;
            case MT_PLANE_SOLO: gen_plane_solo(len, out); break;
            case MT_PLANE_PAIR: gen_plane_pair(len, out); break;
            case MT_FOUR_TWO: gen_four_two(out); break;
            case MT_FOUR_TWO_PAIR: gen_four_two_pair(out); break;
            default: break;
        }
        dedupe(out);
    }

private:
    PackedHand hand_;
    int cnt_[kRanks]{};
    int present_ranks_[kRanks]{};
    int present_n_ = 0;

    static void dedupe(std::vector<PackedHand>& moves) {
        if (moves.size() <= 1) return;
        std::sort(moves.begin(), moves.end(),
                  [](PackedHand a, PackedHand b) { return a.bits < b.bits; });
        moves.erase(std::unique(moves.begin(), moves.end()), moves.end());
    }

    void gen_singles(std::vector<PackedHand>& out) const {
        for (int i = 0; i < present_n_; ++i) {
            PackedHand m;
            m.add_rank(present_ranks_[i], 1);
            out.push_back(m);
        }
    }

    void gen_pairs(std::vector<PackedHand>& out) const {
        for (int r = 0; r < kNormalRanks; ++r) {
            if (cnt_[r] >= 2) {
                PackedHand m;
                m.add_rank(r, 2);
                out.push_back(m);
            }
        }
    }

    void gen_triples(std::vector<PackedHand>& out) const {
        for (int r = 0; r < kNormalRanks; ++r) {
            if (cnt_[r] >= 3) {
                PackedHand m;
                m.add_rank(r, 3);
                out.push_back(m);
            }
        }
    }

    void gen_bombs(std::vector<PackedHand>& out) const {
        for (int r = 0; r < kNormalRanks; ++r) {
            if (cnt_[r] == 4) {
                PackedHand m;
                m.add_rank(r, 4);
                out.push_back(m);
            }
        }
    }

    void gen_rocket(std::vector<PackedHand>& out) const {
        if (cnt_[13] && cnt_[14]) {
            PackedHand m;
            m.add_rank(13, 1);
            m.add_rank(14, 1);
            out.push_back(m);
        }
    }

    void gen_triple_solo(std::vector<PackedHand>& out) const {
        for (int t = 0; t < kNormalRanks; ++t) {
            if (cnt_[t] < 3) continue;
            for (int i = 0; i < present_n_; ++i) {
                int k = present_ranks_[i];
                if (k == t) continue;
                PackedHand m;
                m.add_rank(t, 3);
                m.add_rank(k, 1);
                out.push_back(m);
            }
        }
    }

    void gen_triple_pair(std::vector<PackedHand>& out) const {
        for (int t = 0; t < kNormalRanks; ++t) {
            if (cnt_[t] < 3) continue;
            for (int p = 0; p < kNormalRanks; ++p) {
                if (p == t || cnt_[p] < 2) continue;
                PackedHand m;
                m.add_rank(t, 3);
                m.add_rank(p, 2);
                out.push_back(m);
            }
        }
    }

    void gen_serials(int repeat, int min_len, int fixed_len,
                     std::vector<PackedHand>& out) const {
        int ranks[12];
        int nr = 0;
        for (int r = 0; r < 12; ++r) {  // 3..A only
            if (cnt_[r] >= repeat) ranks[nr++] = r;
        }
        int i = 0;
        while (i < nr) {
            int j = i;
            while (j + 1 < nr && ranks[j + 1] - ranks[j] == 1) ++j;
            int longest = j - i + 1;
            if (longest >= min_len) {
                if (fixed_len > 0) {
                    if (longest >= fixed_len) {
                        for (int idx = 0; idx + fixed_len <= longest; ++idx) {
                            PackedHand m;
                            for (int k = 0; k < fixed_len; ++k) {
                                m.add_rank(ranks[i + idx + k], repeat);
                            }
                            out.push_back(m);
                        }
                    }
                } else {
                    for (int len = min_len; len <= longest; ++len) {
                        for (int idx = 0; idx + len <= longest; ++idx) {
                            PackedHand m;
                            for (int k = 0; k < len; ++k) {
                                m.add_rank(ranks[i + idx + k], repeat);
                            }
                            out.push_back(m);
                        }
                    }
                }
            }
            i = j + 1;
        }
    }

    void gen_plane_solo(int fixed_len, std::vector<PackedHand>& out) const {
        std::vector<PackedHand> planes;
        gen_serials(3, kMinPlane, fixed_len, planes);
        int rest[20];
        for (PackedHand pl : planes) {
            int rn = 0;
            int chain_len = 0;
            for (int r = 0; r < kRanks; ++r) {
                if (pl.count(r) == 3) {
                    ++chain_len;
                    continue;
                }
                for (int k = 0; k < cnt_[r]; ++k) rest[rn++] = r;
            }
            for_each_combination(rest, rn, chain_len, [&](const int* idx) {
                PackedHand m = pl;
                for (int k = 0; k < chain_len; ++k) m.add_rank(rest[idx[k]], 1);
                out.push_back(m);
            });
        }
    }

    void gen_plane_pair(int fixed_len, std::vector<PackedHand>& out) const {
        std::vector<PackedHand> planes;
        gen_serials(3, kMinPlane, fixed_len, planes);
        int candidates[13];
        for (PackedHand pl : planes) {
            int cn = 0;
            int chain_len = 0;
            for (int r = 0; r < kRanks; ++r) {
                if (pl.count(r) == 3) {
                    ++chain_len;
                    continue;
                }
                if (r < kNormalRanks && cnt_[r] >= 2) candidates[cn++] = r;
            }
            for_each_combination(candidates, cn, chain_len, [&](const int* idx) {
                PackedHand m = pl;
                for (int k = 0; k < chain_len; ++k) m.add_rank(candidates[idx[k]], 2);
                out.push_back(m);
            });
        }
    }

    void gen_four_two(std::vector<PackedHand>& out) const {
        int rest[20];
        for (int f = 0; f < kNormalRanks; ++f) {
            if (cnt_[f] != 4) continue;
            int rn = 0;
            for (int r = 0; r < kRanks; ++r) {
                if (r == f) continue;
                for (int k = 0; k < cnt_[r]; ++k) rest[rn++] = r;
            }
            for_each_combination(rest, rn, 2, [&](const int* idx) {
                PackedHand m;
                m.add_rank(f, 4);
                m.add_rank(rest[idx[0]], 1);
                m.add_rank(rest[idx[1]], 1);
                out.push_back(m);
            });
        }
    }

    void gen_four_two_pair(std::vector<PackedHand>& out) const {
        int pair_ranks[13];
        for (int f = 0; f < kNormalRanks; ++f) {
            if (cnt_[f] != 4) continue;
            int pn = 0;
            for (int r = 0; r < kNormalRanks; ++r) {
                if (r != f && cnt_[r] >= 2) pair_ranks[pn++] = r;
            }
            for_each_combination(pair_ranks, pn, 2, [&](const int* idx) {
                PackedHand m;
                m.add_rank(f, 4);
                m.add_rank(pair_ranks[idx[0]], 2);
                m.add_rank(pair_ranks[idx[1]], 2);
                out.push_back(m);
            });
        }
    }
};

bool beats_move(PackedHand move, PackedHand rival, MoveInfo b) {
    MoveInfo a = detect_move(move);
    if (a.type == MT_ROCKET) return true;
    if (a.type == MT_BOMB && b.type != MT_BOMB) return true;
    switch (b.type) {
        case MT_SINGLE:
        case MT_PAIR:
        case MT_TRIPLE:
        case MT_BOMB:
        case MT_STRAIGHT:
        case MT_PAIR_STRAIGHT:
        case MT_PLANE:
            return a.type == b.type && a.len == b.len && a.rank > b.rank;
        case MT_TRIPLE_ONE:
        case MT_TRIPLE_TWO:
        case MT_FOUR_TWO:
        case MT_FOUR_TWO_PAIR:
            return a.type == b.type && a.rank > b.rank;
        case MT_PLANE_SOLO:
        case MT_PLANE_PAIR: {
            if (a.type != b.type || a.len != b.len) return false;
            int ra = -1, rb = -1;
            for (int r = 0; r < kRanks; ++r) {
                if (move.count(r) == 3) ra = r;
                if (rival.count(r) == 3) rb = r;
            }
            return ra > rb;
        }
        default:
            return false;
    }
}

}  // namespace

MoveInfo detect_move(PackedHand m) {
    MoveInfo info;
    int size = m.total();

    if (size == 0) {
        info.type = MT_PASS;
        return info;
    }
    if (size == 1) {
        for (int r = 0; r < kRanks; ++r) {
            if (m.count(r)) {
                info.type = MT_SINGLE;
                info.rank = static_cast<int8_t>(r);
                return info;
            }
        }
    }
    if (size == 2) {
        for (int r = 0; r < kNormalRanks; ++r) {
            if (m.count(r) == 2) {
                info.type = MT_PAIR;
                info.rank = static_cast<int8_t>(r);
                return info;
            }
        }
        if (m.count(13) == 1 && m.count(14) == 1) {
            info.type = MT_ROCKET;
            return info;
        }
        return info;
    }
    if (size == 3) {
        for (int r = 0; r < kNormalRanks; ++r) {
            if (m.count(r) == 3) {
                info.type = MT_TRIPLE;
                info.rank = static_cast<int8_t>(r);
                return info;
            }
        }
        return info;
    }
    if (size == 4) {
        for (int r = 0; r < kNormalRanks; ++r) {
            if (m.count(r) == 4) {
                info.type = MT_BOMB;
                info.rank = static_cast<int8_t>(r);
                return info;
            }
        }
        int distinct = 0, tri_rank = -1;
        for (int r = 0; r < kRanks; ++r) {
            int c = m.count(r);
            if (c == 3) { tri_rank = r; ++distinct; }
            else if (c == 1) { ++distinct; }
            else if (c != 0) return info;
        }
        if (distinct == 2 && tri_rank >= 0) {
            info.type = MT_TRIPLE_ONE;
            info.rank = static_cast<int8_t>(tri_rank);
            return info;
        }
        return info;
    }

    int vals[20];
    int vn = 0;
    for (int r = 0; r < kRanks; ++r) {
        int c = m.count(r);
        for (int k = 0; k < c; ++k) vals[vn++] = rank_value(r);
    }
    if (is_continuous_values(vals, vn)) {
        info.type = MT_STRAIGHT;
        info.rank = static_cast<int8_t>(value_to_rank(vals[0]));
        info.len = static_cast<uint8_t>(size);
        return info;
    }

    if (size == 5) {
        int distinct = 0, tri_rank = -1;
        for (int r = 0; r < kRanks; ++r) {
            int c = m.count(r);
            if (c == 3) { tri_rank = r; ++distinct; }
            else if (c == 2) ++distinct;
            else if (c != 0) return info;
        }
        if (distinct == 2 && tri_rank >= 0) {
            info.type = MT_TRIPLE_TWO;
            info.rank = static_cast<int8_t>(tri_rank);
            return info;
        }
        return info;
    }

    int by_count[5] = {0, 0, 0, 0, 0};
    int distinct = 0;
    int present[15];
    int pn = 0;
    for (int r = 0; r < kRanks; ++r) {
        int c = m.count(r);
        if (c > 0) {
            ++by_count[c];
            ++distinct;
            present[pn++] = r;
        }
    }

    if (size == 6) {
        bool shape = (distinct == 2 || distinct == 3) && by_count[4] == 1 &&
                     (by_count[2] == 1 || by_count[1] == 2);
        if (shape) {
            info.type = MT_FOUR_TWO;
            for (int r = 0; r < kRanks; ++r) {
                if (m.count(r) == 4) {
                    info.rank = static_cast<int8_t>(r);
                    break;
                }
            }
            return info;
        }
    }
    if (size == 8) {
        bool shape = ((distinct == 3 || distinct == 2) && by_count[4] == 1 &&
                      by_count[2] == 2) ||
                     by_count[4] == 2;
        if (shape) {
            info.type = MT_FOUR_TWO_PAIR;
            for (int r = kRanks - 1; r >= 0; --r) {
                if (m.count(r) == 4) {
                    info.rank = static_cast<int8_t>(r);
                    break;
                }
            }
            return info;
        }
    }

    if (distinct == by_count[2]) {
        int pvals[15];
        for (int i = 0; i < pn; ++i) pvals[i] = rank_value(present[i]);
        if (is_continuous_values(pvals, pn)) {
            info.type = MT_PAIR_STRAIGHT;
            info.rank = static_cast<int8_t>(present[0]);
            info.len = static_cast<uint8_t>(distinct);
            return info;
        }
    }

    if (distinct == by_count[3]) {
        int tvals[15];
        for (int i = 0; i < pn; ++i) tvals[i] = rank_value(present[i]);
        if (is_continuous_values(tvals, pn)) {
            info.type = MT_PLANE;
            info.rank = static_cast<int8_t>(present[0]);
            info.len = static_cast<uint8_t>(distinct);
            return info;
        }
    }

    if (by_count[3] >= kMinPlane) {
        int tri_ranks[15], tn = 0;
        int solo_cnt = 0, pair_cnt = 0;
        bool bad = false;
        for (int r = 0; r < kRanks; ++r) {
            int c = m.count(r);
            if (c == 3) tri_ranks[tn++] = r;
            else if (c == 1) ++solo_cnt;
            else if (c == 2) ++pair_cnt;
            else if (c != 0) { bad = true; break; }
        }
        if (!bad) {
            int tvals[15];
            for (int i = 0; i < tn; ++i) tvals[i] = rank_value(tri_ranks[i]);
            if (is_continuous_values(tvals, tn)) {
                if (tn == solo_cnt + 2 * pair_cnt) {
                    info.type = MT_PLANE_SOLO;
                    info.rank = static_cast<int8_t>(tri_ranks[0]);
                    info.len = static_cast<uint8_t>(tn);
                    return info;
                }
                if (tn == pair_cnt && distinct == 2 * tn) {
                    info.type = MT_PLANE_PAIR;
                    info.rank = static_cast<int8_t>(tri_ranks[0]);
                    info.len = static_cast<uint8_t>(tn);
                    return info;
                }
            }
            if (tn == 4) {
                auto check_sub = [&](int from) {
                    int sv[3] = {rank_value(tri_ranks[from]),
                                 rank_value(tri_ranks[from + 1]),
                                 rank_value(tri_ranks[from + 2])};
                    return is_continuous_values(sv, 3);
                };
                if (check_sub(1)) {
                    info.type = MT_PLANE_SOLO;
                    info.rank = static_cast<int8_t>(tri_ranks[1]);
                    info.len = 3;
                    return info;
                }
                if (check_sub(0)) {
                    info.type = MT_PLANE_SOLO;
                    info.rank = static_cast<int8_t>(tri_ranks[0]);
                    info.len = 3;
                    return info;
                }
            }
        }
    }

    return info;
}

bool is_largest_move(MoveInfo a) {
    switch (a.type) {
        case MT_ROCKET: return true;
        case MT_SINGLE: return a.rank == 14;
        case MT_BOMB:
        case MT_PAIR:
        case MT_TRIPLE:
        case MT_TRIPLE_ONE:
        case MT_TRIPLE_TWO:
        case MT_FOUR_TWO:
        case MT_FOUR_TWO_PAIR:
            return a.rank == 12;
        case MT_STRAIGHT:
        case MT_PAIR_STRAIGHT:
        case MT_PLANE:
        case MT_PLANE_SOLO:
        case MT_PLANE_PAIR:
            return a.rank + a.len - 1 == 11;
        default:
            return false;
    }
}

void gen_all_moves(PackedHand hand, std::vector<PackedHand>& out) {
    MoveGenerator(hand).gen_all(out);
}

void gen_legal_moves(PackedHand hand, PackedHand to_beat, std::vector<PackedHand>& out) {
    if (to_beat.empty()) {
        gen_all_moves(hand, out);
        return;
    }
    MoveInfo rival = detect_move(to_beat);
    if (rival.type == MT_ROCKET) {
        out.clear();
        out.push_back(PackedHand{});
        return;
    }
    MoveGenerator gen(hand);
    out.clear();
    thread_local std::vector<PackedHand> cand;
    if (rival.type == MT_BOMB) {
        gen.gen_by_type(MT_BOMB, 0, cand);
        for (PackedHand m : cand) {
            if (beats_move(m, to_beat, rival)) out.push_back(m);
        }
    } else {
        gen.gen_by_type(rival.type, rival.len, cand);
        for (PackedHand m : cand) {
            if (beats_move(m, to_beat, rival)) out.push_back(m);
        }
        gen.gen_by_type(MT_BOMB, 0, cand);
        for (PackedHand m : cand) {
            if (beats_move(m, to_beat, rival)) out.push_back(m);
        }
    }
    out.push_back(PackedHand{});  // pass
}

void gen_legal_action_ids(PackedHand hand, uint16_t to_beat_id,
                          std::vector<uint16_t>& out) {
    const auto& tbl = ActionTable::instance();
    PackedHand to_beat = (to_beat_id == kActionPass)
                             ? PackedHand{}
                             : tbl.entry(to_beat_id).hand;
    thread_local std::vector<PackedHand> moves;
    gen_legal_moves(hand, to_beat, moves);
    out.clear();
    out.reserve(moves.size());
    for (PackedHand m : moves) {
        uint16_t id = tbl.lookup(m);
        if (id != kInvalidAction) out.push_back(id);
    }
}

}  // namespace douarena
