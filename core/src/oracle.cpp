#include "douarena/oracle.hpp"
#include "douarena/rules.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>

namespace douarena {

namespace {

constexpr int kMaxA = 22;
constexpr int kMaxB = 15;
constexpr int kMaxC = 9;
constexpr int kMaxD = 6;
int8_t F[kMaxA][kMaxB][kMaxC][kMaxD];
bool g_f_ready = false;
std::once_flag g_f_flag;

template <class Fn>
void enum_loose_kickers(int a, int b, int c, int d, int need, Fn&& fn) {
    for (int s = 0; s <= std::min(need, a); ++s) {
        int r1 = need - s;
        if (r1 == 0) { fn(a - s, b, c, d); continue; }
        for (int bp = 0; bp <= std::min(b, r1); ++bp) {
            for (int pu = std::max(bp, 0); pu <= std::min(2 * bp, r1); ++pu) {
                int r2 = r1 - pu;
                int pair_left_singles = 2 * bp - pu;
                if (r2 == 0) {
                    fn(a - s + pair_left_singles, b - bp, c, d);
                    continue;
                }
                for (int bt = 0; bt <= std::min(c, r2); ++bt) {
                    for (int tu = bt; tu <= std::min(3 * bt, r2); ++tu) {
                        int r3 = r2 - tu;
                        for (int t2 = 0; t2 <= bt; ++t2) {
                            for (int t1 = 0; t1 + t2 <= bt; ++t1) {
                                int t3 = bt - t1 - t2;
                                if (t1 + 2 * t2 + 3 * t3 != tu) continue;
                                if (r3 == 0) {
                                    fn(a - s + pair_left_singles + t2,
                                       b - bp + t1, c - bt, d);
                                    continue;
                                }
                                for (int bd = 0; bd <= std::min(d, r3); ++bd) {
                                    for (int bu = bd; bu <= std::min(4 * bd, r3); ++bu) {
                                        if (bu != r3) continue;
                                        for (int u3 = 0; u3 <= bd; ++u3)
                                            for (int u2 = 0; u2 + u3 <= bd; ++u2)
                                                for (int u1 = 0; u1 + u2 + u3 <= bd; ++u1) {
                                                    int u4 = bd - u1 - u2 - u3;
                                                    if (u1 + 2 * u2 + 3 * u3 + 4 * u4 != bu)
                                                        continue;
                                                    fn(a - s + pair_left_singles + t2 + u3,
                                                       b - bp + t1 + u2,
                                                       c - bt + u1, d - bd);
                                                }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

inline int f_get(int a, int b, int c, int d) {
    if (a < 0 || b < 0 || c < 0 || d < 0) return 100;
    if (a >= kMaxA || b >= kMaxB || c >= kMaxC || d >= kMaxD)
        return a + b + c + d;
    int v = F[a][b][c][d];
    return v < 0 ? a + b + c + d : v;
}

void init_f_table() {
    std::memset(F, -1, sizeof(F));
    F[0][0][0][0] = 0;
    for (int total = 1; total <= 20; ++total) {
        for (int a = 0; a < kMaxA; ++a)
            for (int b = 0; b < kMaxB; ++b)
                for (int c = 0; c < kMaxC; ++c)
                    for (int d = 0; d < kMaxD; ++d) {
                        if (a + 2 * b + 3 * c + 4 * d != total) continue;
                        int best = a + b + c + d;
                        if (a >= 1) best = std::min(best, 1 + f_get(a - 1, b, c, d));
                        if (b >= 1) best = std::min(best, 1 + f_get(a, b - 1, c, d));
                        if (c >= 1) best = std::min(best, 1 + f_get(a, b, c - 1, d));
                        if (d >= 1) best = std::min(best, 1 + f_get(a, b, c, d - 1));
                        if (c >= 1) {
                            enum_loose_kickers(a, b, c - 1, d, 1,
                                               [&](int na, int nb, int nc, int nd) {
                                                   best = std::min(best, 1 + f_get(na, nb, nc, nd));
                                               });
                            if (b >= 1) best = std::min(best, 1 + f_get(a, b - 1, c - 1, d));
                            if (c >= 2) best = std::min(best, 1 + f_get(a + 1, b, c - 2, d));
                            if (d >= 1) best = std::min(best, 1 + f_get(a, b, c - 1, d - 1));
                        }
                        if (d >= 1) {
                            enum_loose_kickers(a, b, c, d - 1, 2,
                                               [&](int na, int nb, int nc, int nd) {
                                                   best = std::min(best, 1 + f_get(na, nb, nc, nd));
                                               });
                            if (b >= 2) best = std::min(best, 1 + f_get(a, b - 2, c, d - 1));
                            if (b >= 1 && c >= 1)
                                best = std::min(best, 1 + f_get(a + 1, b - 1, c - 1, d - 1));
                            if (c >= 2) best = std::min(best, 1 + f_get(a + 2, b, c - 2, d - 1));
                        }
                        F[a][b][c][d] = static_cast<int8_t>(best);
                    }
    }
    g_f_ready = true;
}

int f_dp(int a, int b, int c, int d) {
    if (a < 0 || b < 0 || c < 0 || d < 0) return 100;
    if (!g_f_ready) std::call_once(g_f_flag, init_f_table);
    if (a >= kMaxA || b >= kMaxB || c >= kMaxC || d >= kMaxD)
        return a + b + c + d;
    int v = F[a][b][c][d];
    return v < 0 ? a + b + c + d : v;
}

constexpr size_t kCacheSlots = 65536;
constexpr size_t kCacheMask = kCacheSlots - 1;

struct CacheEntry {
    uint64_t key = 0;
    int8_t val = 0;
};

struct Memo {
    std::vector<CacheEntry> table;
    size_t count = 0;
    Memo() : table(kCacheSlots) {}
};

Memo*& memo_ptr() {
    static thread_local Memo* p = nullptr;
    return p;
}

Memo& get_memo() {
    Memo*& p = memo_ptr();
    if (!p) p = new Memo;
    return *p;
}

void release_memo() {
    Memo*& p = memo_ptr();
    delete p;
    p = nullptr;
}

uint64_t pack_key(const std::array<int8_t, kRanks>& cnt) {
    uint64_t k = 0;
    for (int r = 0; r < kRanks; ++r) k |= uint64_t(cnt[r]) << (3 * r);
    return k;
}

inline size_t hash_key(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return static_cast<size_t>(k & kCacheMask);
}

inline bool has_potential_chain(const std::array<int8_t, kRanks>& cnt) {
    int max_c = 0, cur_c = 0;
    int max_p = 0, cur_p = 0;
    int max_t = 0, cur_t = 0;
    for (int r = 0; r < 12; ++r) {  // 3..A
        int c = cnt[r];
        if (c >= 1) { if (++cur_c > max_c) max_c = cur_c; } else cur_c = 0;
        if (c >= 2) { if (++cur_p > max_p) max_p = cur_p; } else cur_p = 0;
        if (c >= 3) { if (++cur_t > max_t) max_t = cur_t; } else cur_t = 0;
    }
    return max_c >= kMinStraight || max_p >= kMinPairChain || max_t >= kMinPlane;
}

int lower_bound(const std::array<int8_t, kRanks>& cnt) {
    int a = 0, b = 0, c = 0, d = 0;
    for (int r = 0; r < kNormalRanks; ++r) {
        if (cnt[r] == 1) ++a;
        else if (cnt[r] == 2) ++b;
        else if (cnt[r] == 3) ++c;
        else if (cnt[r] == 4) ++d;
    }
    int jokers = (cnt[13] ? 1 : 0) + (cnt[14] ? 1 : 0);
    if (cnt[13] && cnt[14]) jokers = 1;
    return f_dp(a, b, c, d) + jokers;
}

template <class Fn>
void enum_wing_multisets(const std::array<int8_t, kRanks>& cnt, int rank, int need,
                         std::array<int8_t, kRanks>& pick, Fn&& fn) {
    if (need == 0) { fn(pick); return; }
    if (rank == kRanks) return;
    int mx = std::min(int(cnt[rank]), need);
    for (int take = 0; take <= mx; ++take) {
        pick[rank] = static_cast<int8_t>(take);
        enum_wing_multisets(cnt, rank + 1, need - take, pick, fn);
    }
    pick[rank] = 0;
}

int solve(std::array<int8_t, kRanks> cnt) {
    uint64_t key = pack_key(cnt);
    if (key == 0) return 0;

    Memo& memo = get_memo();
    size_t h = hash_key(key);
    if (memo.table[h].key == key && memo.table[h].val > 0) {
        return memo.table[h].val;
    }

    if (!has_potential_chain(cnt)) {
        int ans = lower_bound(cnt);
        if (memo.table[h].key == 0) ++memo.count;
        memo.table[h].key = key;
        memo.table[h].val = static_cast<int8_t>(ans);
        return ans;
    }

    int best = 100;
    if (cnt[13] || cnt[14]) {
        auto rem = cnt;
        rem[13] = rem[14] = 0;
        best = std::min(best, 1 + solve(rem));
    }

    int a = 0, b = 0, c = 0, d = 0;
    for (int r = 0; r < kNormalRanks; ++r) {
        if (cnt[r] == 1) ++a;
        else if (cnt[r] == 2) ++b;
        else if (cnt[r] == 3) ++c;
        else if (cnt[r] == 4) ++d;
    }
    int joker_groups = (cnt[13] && cnt[14]) ? 1 : ((cnt[13] ? 1 : 0) + (cnt[14] ? 1 : 0));
    best = std::min(best, f_dp(a, b, c, d) + joker_groups);

    if (best > 1) {
        auto enum_chains = [&](int repeat, int min_len, bool trios) {
            int i = 0;
            while (i < 12) {
                if (cnt[i] < repeat) { ++i; continue; }
                int j = i;
                while (j + 1 < 12 && cnt[j + 1] >= repeat) ++j;
                int run_len = j - i + 1;
                for (int len = min_len; len <= run_len; ++len) {
                    for (int s = i; s + len <= j + 1; ++s) {
                        auto rem = cnt;
                        for (int x = 0; x < len; ++x) rem[s + x] -= repeat;
                        if (1 + lower_bound(rem) < best)
                            best = std::min(best, 1 + solve(rem));
                        if (trios) {
                            if (4 * len <= 20) {
                                std::array<int8_t, kRanks> pick{};
                                enum_wing_multisets(rem, 0, len, pick,
                                                    [&](const std::array<int8_t, kRanks>& w) {
                                                        auto after = rem;
                                                        for (int r = 0; r < kRanks; ++r)
                                                            after[r] -= w[r];
                                                        if (1 + lower_bound(after) < best)
                                                            best = std::min(best, 1 + solve(after));
                                                    });
                            }
                            if (5 * len <= 20) {
                                std::vector<int> pair_ranks;
                                for (int r = 0; r < kNormalRanks; ++r)
                                    if (rem[r] >= 2) pair_ranks.push_back(r);
                                int np = static_cast<int>(pair_ranks.size());
                                if (np >= len) {
                                    std::vector<int> sel(len);
                                    std::function<void(int, int)> combos = [&](int idx, int start) {
                                        if (idx == len) {
                                            auto after = rem;
                                            for (int r : sel) after[r] -= 2;
                                            if (1 + lower_bound(after) < best)
                                                best = std::min(best, 1 + solve(after));
                                            return;
                                        }
                                        for (int x = start; x + (len - idx - 1) < np; ++x) {
                                            sel[idx] = pair_ranks[x];
                                            combos(idx + 1, x + 1);
                                        }
                                    };
                                    combos(0, 0);
                                }
                            }
                        }
                    }
                }
                i = j + 1;
            }
        };
        enum_chains(1, kMinStraight, false);
        enum_chains(2, kMinPairChain, false);
        enum_chains(3, kMinPlane, true);
    }

    if (memo.table[h].key == 0) ++memo.count;
    memo.table[h].key = key;
    memo.table[h].val = static_cast<int8_t>(best);
    return best;
}

}  // namespace

int min_steps(PackedHand hand) {
    std::array<int8_t, kRanks> cnt{};
    for (int r = 0; r < kRanks; ++r) cnt[r] = static_cast<int8_t>(hand.count(r));
    return solve(cnt);
}

void clear_oracle_cache() { release_memo(); }

size_t oracle_cache_size() {
    Memo* p = memo_ptr();
    return p ? p->count : 0;
}

}  // namespace douarena
