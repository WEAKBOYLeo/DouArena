#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#define REQUIRE(cond) do { if (!(cond)) { std::fprintf(stderr, "FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)

#include "douarena/inference_backend.hpp"
#include "douarena/numa.hpp"
#include "douarena/spsc_queue.hpp"
#include "douarena/trajectory_store.hpp"
#include "douarena/worker_pool.hpp"

using namespace douarena;

void test_spsc_queue() {
    SpscQueue<int> q(256);
    constexpr int N = 100000;
    std::thread prod([&] {
        for (int i = 0; i < N; ++i) {
            while (!q.try_push(i)) std::this_thread::yield();
        }
    });
    std::thread cons([&] {
        for (int i = 0; i < N; ++i) {
            int v = -1;
            while (!q.try_pop(v)) std::this_thread::yield();
            REQUIRE(v == i);
        }
    });
    prod.join();
    cons.join();
}

void test_numa_info() {
    const auto& topo = get_numa_topology();
    printf("[test_runtime] NUMA nodes=%d logical_cpus=%d\n",
           topo.num_nodes, topo.num_logical_cpus);
    REQUIRE(topo.num_nodes >= 1);
    REQUIRE(topo.num_logical_cpus >= 1);
    auto cmap = build_worker_cpu_map(16, false);
    REQUIRE(cmap.size() == 16);
}

void test_worker_pool_determinism() {
    RuntimeConfig cfg;
    cfg.num_workers = 4;
    cfg.games_per_worker = 16;
    cfg.max_batch_states = 32;
    cfg.max_wait_us = 100;
    cfg.seed = 4242;
    cfg.compute_oracle = true;
    cfg.oracle_reward_coef = 0.2f;
    cfg.reward_mode = RewardMode::PerfectDouADP;
    cfg.skip_single_action_infer = false;

    auto backend = std::make_shared<RuleInferenceBackend>();

    WorkerPool pool1(cfg, backend);
    auto sum1 = pool1.collect_episodes(200);
    REQUIRE(sum1.games_completed == 200);
    REQUIRE(sum1.steps_total > 2000);

    auto b0 = pool1.store().consume_batch(0);
    auto b1 = pool1.store().consume_batch(1);
    auto b2 = pool1.store().consume_batch(2);
    REQUIRE(b0.num_steps + b1.num_steps + b2.num_steps == sum1.steps_total);
    REQUIRE(b0.obs[0].oracle_steps[0] >= 0);

    // Repeat with identical config & seed -> exact same totals
    WorkerPool pool2(cfg, backend);
    auto sum2 = pool2.collect_episodes(200);
    REQUIRE(sum2.landlord_wins == sum1.landlord_wins);
    REQUIRE(sum2.steps_total == sum1.steps_total);
    REQUIRE(sum2.bombs_total == sum1.bombs_total);
    REQUIRE(sum2.landlord_score_sum == sum1.landlord_score_sum);
}

void test_async_start_stop() {
    RuntimeConfig cfg;
    cfg.num_workers = 4;
    cfg.games_per_worker = 16;
    cfg.max_batch_states = 64;
    cfg.seed = 99;
    cfg.seat_policy_ids = {0, 0, 0};

    auto backend = std::make_shared<RandomInferenceBackend>(123);
    WorkerPool pool(cfg, backend);
    pool.start();
    REQUIRE(pool.running());
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    pool.stop();
    REQUIRE(!pool.running());

    auto m = pool.metrics();
    printf("[test_runtime] Async 150ms: games=%llu steps=%llu batches=%llu\n",
           (unsigned long long)m.games_completed,
           (unsigned long long)m.steps_total,
           (unsigned long long)m.batches_dispatched);
    REQUIRE(m.games_completed > 0);
    REQUIRE(m.batches_dispatched > 0);
}

int main() {
    test_spsc_queue();
    test_numa_info();
    test_worker_pool_determinism();
    test_async_start_stop();
    printf("[test_runtime] ALL PASSED\n");
    return 0;
}
