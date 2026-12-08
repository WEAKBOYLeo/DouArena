#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>
#include "douarena/game.hpp"
#include "douarena/inference_backend.hpp"
#include "douarena/metrics.hpp"
#include "douarena/trajectory_store.hpp"

namespace douarena {

struct RuntimeConfig {
    int num_workers = 8;
    int games_per_worker = 64;
    int max_batch_states = 512;
    int max_wait_us = 200;
    uint64_t seed = 1;
    bool compute_oracle = false;
    bool skip_single_action_infer = true;
    bool pin_threads = true;
    bool use_smt = false;
    std::array<uint16_t, 3> seat_policy_ids{0, 0, 0};
    RewardMode reward_mode = RewardMode::DouZeroADP;
    float oracle_reward_coef = 0.0f;
    size_t trajectory_capacity_per_seat = (1ULL << 18);
    bool record_trajectories = true;
};

struct CollectionSummary {
    uint64_t games_completed = 0;
    uint64_t landlord_wins = 0;
    double landlord_score_sum = 0.0;
    uint64_t steps_total = 0;
    uint64_t bombs_total = 0;
    double wall_seconds = 0.0;
    RuntimeMetricsSnapshot metrics{};
};

class WorkerPool {
public:
    WorkerPool(RuntimeConfig cfg, std::shared_ptr<InferenceBackend> backend,
               std::shared_ptr<TrajectoryStore> store = nullptr);
    ~WorkerPool();

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    // Synchronous bounded episode collection (useful for PPO updates, eval, benchmarks).
    CollectionSummary collect_episodes(uint64_t target_episodes);

    // Continuous asynchronous rollout (useful for DMC / async training).
    void start();
    void stop();
    bool running() const;

    void set_seat_policies(uint16_t l_pol, uint16_t d_pol, uint16_t u_pol);
    void set_seed(uint64_t seed);

    TrajectoryStore& store() { return *store_; }
    const TrajectoryStore& store() const { return *store_; }
    RuntimeMetricsSnapshot metrics() const { return snapshot_metrics(metrics_); }
    const RuntimeConfig& config() const { return cfg_; }

private:
    struct Impl;
    RuntimeConfig cfg_;
    std::shared_ptr<InferenceBackend> backend_;
    std::shared_ptr<TrajectoryStore> store_;
    RuntimeMetrics metrics_{};
    std::unique_ptr<Impl> impl_;
};

}  // namespace douarena
