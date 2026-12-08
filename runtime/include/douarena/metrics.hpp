#pragma once

#include <atomic>
#include <cstdint>

namespace douarena {

struct alignas(64) RuntimeMetrics {
    std::atomic<uint64_t> games_completed{0};
    std::atomic<uint64_t> landlord_wins{0};
    std::atomic<uint64_t> steps_total{0};
    std::atomic<uint64_t> bombs_total{0};
    std::atomic<uint64_t> batches_dispatched{0};
    std::atomic<uint64_t> states_inferred{0};
    std::atomic<uint64_t> state_action_pairs{0};
    std::atomic<uint64_t> infer_time_ns{0};
    std::atomic<uint64_t> wait_time_ns{0};
    std::atomic<uint64_t> worker_stalls{0};
    std::atomic<uint64_t> single_action_skipped{0};
};

struct RuntimeMetricsSnapshot {
    uint64_t games_completed = 0;
    uint64_t landlord_wins = 0;
    uint64_t steps_total = 0;
    uint64_t bombs_total = 0;
    uint64_t batches_dispatched = 0;
    uint64_t states_inferred = 0;
    uint64_t state_action_pairs = 0;
    double infer_time_ms = 0.0;
    double wait_time_ms = 0.0;
    uint64_t worker_stalls = 0;
    uint64_t single_action_skipped = 0;
};

inline RuntimeMetricsSnapshot snapshot_metrics(const RuntimeMetrics& m) {
    RuntimeMetricsSnapshot s;
    s.games_completed = m.games_completed.load(std::memory_order_relaxed);
    s.landlord_wins = m.landlord_wins.load(std::memory_order_relaxed);
    s.steps_total = m.steps_total.load(std::memory_order_relaxed);
    s.bombs_total = m.bombs_total.load(std::memory_order_relaxed);
    s.batches_dispatched = m.batches_dispatched.load(std::memory_order_relaxed);
    s.states_inferred = m.states_inferred.load(std::memory_order_relaxed);
    s.state_action_pairs = m.state_action_pairs.load(std::memory_order_relaxed);
    s.infer_time_ms = static_cast<double>(m.infer_time_ns.load(std::memory_order_relaxed)) / 1e6;
    s.wait_time_ms = static_cast<double>(m.wait_time_ns.load(std::memory_order_relaxed)) / 1e6;
    s.worker_stalls = m.worker_stalls.load(std::memory_order_relaxed);
    s.single_action_skipped = m.single_action_skipped.load(std::memory_order_relaxed);
    return s;
}

}  // namespace douarena
