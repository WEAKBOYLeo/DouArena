#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "douarena/action_table.hpp"
#include "douarena/game.hpp"
#include "douarena/numa.hpp"
#include "douarena/oracle.hpp"
#include "douarena/raw_obs.hpp"
#include "douarena/rng.hpp"

using namespace douarena;

struct BenchResult {
    long long games = 0;
    long long steps = 0;
    long long legal = 0;
};

BenchResult run_bench(int worker_id, int cpu_id, double secs, int mode) {
    if (cpu_id >= 0) pin_thread_to_cpu(cpu_id);
    BenchResult r;
    std::vector<uint16_t> lids;
    std::vector<int8_t> lora;
    RawObs ro{};
    PhiloxRng pick_rng(555, static_cast<uint64_t>(worker_id));
    uint32_t gid = static_cast<uint32_t>(worker_id);
    auto t0 = std::chrono::steady_clock::now();

    while (true) {
        GameState g;
        g.deal(1234, gid);
        gid += 1024;
        while (!g.over()) {
            if (mode == 0) {
                g.legal_action_ids(lids);
            } else {
                bool compute_oracle = (mode >= 2);
                fill_raw_obs(g, 0, compute_oracle, ro, lids,
                             compute_oracle ? &lora : nullptr, 0);
            }
            r.legal += static_cast<long long>(lids.size());
            uint16_t act = lids[pick_rng.below(static_cast<uint32_t>(lids.size()))];
            g.step(act);
            ++r.steps;
        }
        ++r.games;
        if ((r.games & 63) == 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= secs) {
            break;
        }
    }
    clear_oracle_cache();
    return r;
}

int main(int argc, char** argv) {
    int threads = argc > 1 ? std::atoi(argv[1]) : 1;
    int mode = argc > 2 ? std::atoi(argv[2]) : 0;  // 0=rules 1=+RawObs 2=+RawObs+Oracle
    double secs = argc > 3 ? std::atof(argv[3]) : 3.0;

    // Warm up ActionTable singleton before timing
    (void)ActionTable::instance().size();
    auto cpu_map = build_worker_cpu_map(threads, threads > 192);

    std::vector<BenchResult> res(threads);
    std::vector<std::thread> ts;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < threads; ++i) {
        ts.emplace_back([&, i] { res[i] = run_bench(i, cpu_map[i], secs, mode); });
    }
    for (auto& t : ts) t.join();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    BenchResult tot;
    for (const auto& r : res) {
        tot.games += r.games;
        tot.steps += r.steps;
        tot.legal += r.legal;
    }
    printf("threads=%d mode=%d games/s=%.0f steps/s=%.0f steps/game=%.1f legal/step=%.1f\n",
           threads, mode, tot.games / el, tot.steps / el,
           double(tot.steps) / tot.games, double(tot.legal) / tot.steps);
    return 0;
}
