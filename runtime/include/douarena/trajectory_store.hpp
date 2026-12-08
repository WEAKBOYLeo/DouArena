#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>
#include "douarena/raw_obs.hpp"

namespace douarena {

// Per-episode step data buffered locally by a worker before bulk-commit.
struct EpisodeStep {
    RawObs obs{};
    uint16_t chosen_local_idx = 0;
    uint16_t chosen_action_id = 0;
    float logp = 0.0f;
    float value = 0.0f;
    float reward = 0.0f;
    uint32_t model_version = 0;
    uint32_t episode_id = 0;
    uint8_t terminal = 0;
    std::vector<uint16_t> legal_ids;
    std::vector<int8_t> legal_oracle;
};

// Materialized contiguous SoA batch consumed by Python learners.
struct ConsumedBatch {
    size_t num_steps = 0;
    size_t total_legal = 0;
    std::vector<RawObs> obs;  // obs[i].legal_off is re-based to [0..total_legal)
    std::vector<uint16_t> chosen_local_idx;
    std::vector<uint16_t> chosen_action_id;
    std::vector<float> logp;
    std::vector<float> value;
    std::vector<float> reward;
    std::vector<uint32_t> model_version;
    std::vector<uint32_t> episode_id;
    std::vector<uint8_t> terminal;
    std::vector<uint16_t> legal_ids;
    std::vector<int8_t> legal_oracle;
};

// Hugepage-backed Structure-of-Arrays (SoA) per-seat trajectory store.
// Supports both bounded synchronous collection (PPO) and continuous ring-buffer
// consumption (DMC).
class TrajectoryStore {
public:
    TrajectoryStore(size_t capacity_per_seat = (1ULL << 18),
                    size_t avg_legal_per_step = 16,
                    int numa_node = -1);
    ~TrajectoryStore();

    TrajectoryStore(const TrajectoryStore&) = delete;
    TrajectoryStore& operator=(const TrajectoryStore&) = delete;

    // Bulk-commits a finished episode's steps for `seat` (0..2).
    void commit_episode(int seat, const std::vector<EpisodeStep>& steps);

    // Consumes up to `max_steps` unread steps for `seat` (or all if max_steps == 0).
    // Returns a contiguous batch with re-based legal_off into batch.legal_ids.
    ConsumedBatch consume_batch(int seat, size_t max_steps = 0);

    // Clears all seats (resets read/write cursors without freeing hugepages).
    void reset();

    size_t unread_steps(int seat) const;
    size_t total_committed(int seat) const;
    size_t capacity_per_seat() const { return cap_; }

private:
    struct SeatBuffer {
        RawObs* obs = nullptr;
        uint16_t* chosen_local_idx = nullptr;
        uint16_t* chosen_action_id = nullptr;
        float* logp = nullptr;
        float* value = nullptr;
        float* reward = nullptr;
        uint32_t* model_version = nullptr;
        uint32_t* episode_id = nullptr;
        uint8_t* terminal = nullptr;

        uint16_t* legal_ids = nullptr;
        int8_t* legal_oracle = nullptr;

        void* backing_mem = nullptr;
        size_t backing_bytes = 0;

        size_t write_pos = 0;
        size_t read_pos = 0;
        size_t legal_write_pos = 0;
        size_t total_written = 0;
        mutable std::mutex mtx;
    };

    size_t cap_;
    size_t legal_cap_;
    SeatBuffer seats_[3];
};

}  // namespace douarena
