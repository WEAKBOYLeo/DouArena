#pragma once

#include <array>
#include <cstdint>
#include "douarena/cards.hpp"

namespace douarena {

// Counter-based Philox4x32-10 PRNG keyed by (seed, game_id).
// Guarantees identical sequences for any (seed, game_id) regardless of thread scheduling.
class PhiloxRng {
public:
    explicit PhiloxRng(uint64_t seed = 1, uint64_t stream_id = 0)
        : key_{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)},
          ctr_{static_cast<uint32_t>(stream_id),
               static_cast<uint32_t>(stream_id >> 32), 0U, 0U} {}

    uint64_t next_u64() {
        if (idx_ >= 2) {
            refill();
        }
        uint64_t lo = out_[idx_ * 2];
        uint64_t hi = out_[idx_ * 2 + 1];
        ++idx_;
        return lo | (hi << 32);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }

    // Unbiased uniform integer in [0, n) using Lemire's method.
    int below(uint32_t n) {
        uint64_t m = static_cast<uint64_t>(next_u32()) * static_cast<uint64_t>(n);
        uint32_t l = static_cast<uint32_t>(m);
        if (l < n) {
            uint32_t t = -n % n;
            while (l < t) {
                m = static_cast<uint64_t>(next_u32()) * static_cast<uint64_t>(n);
                l = static_cast<uint32_t>(m);
            }
        }
        return static_cast<int>(m >> 32);
    }

private:
    static constexpr uint32_t kPhiloxM0 = 0xD2511F53U;
    static constexpr uint32_t kPhiloxM1 = 0xCD9E8D57U;
    static constexpr uint32_t kPhiloxW0 = 0x9E3779B9U;
    static constexpr uint32_t kPhiloxW1 = 0xBB67AE85U;

    void refill() {
        uint32_t c0 = ctr_[0], c1 = ctr_[1], c2 = ctr_[2], c3 = ctr_[3];
        uint32_t k0 = key_[0], k1 = key_[1];

        for (int round = 0; round < 10; ++round) {
            uint64_t p0 = static_cast<uint64_t>(kPhiloxM0) * c0;
            uint64_t p1 = static_cast<uint64_t>(kPhiloxM1) * c2;
            uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            uint32_t lo0 = static_cast<uint32_t>(p0);
            uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += kPhiloxW0;
            k1 += kPhiloxW1;
        }
        out_[0] = c0;
        out_[1] = c1;
        out_[2] = c2;
        out_[3] = c3;
        idx_ = 0;
        if (++ctr_[2] == 0) ++ctr_[3];
    }

    uint32_t key_[2];
    uint32_t ctr_[4];
    uint32_t out_[4]{};
    int idx_ = 2;
};

inline std::array<int, kDeckSize> deal_deck(PhiloxRng& rng) {
    std::array<int, kDeckSize> deck;
    for (int i = 0; i < kNormalRanks; ++i) {
        for (int k = 0; k < 4; ++k) deck[i * 4 + k] = i;
    }
    deck[52] = 13;
    deck[53] = 14;
    for (int i = kDeckSize - 1; i > 0; --i) {
        int j = rng.below(static_cast<uint32_t>(i + 1));
        int tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }
    return deck;
}

}  // namespace douarena
