#include "douarena/worker_pool.hpp"
#include "douarena/action_table.hpp"
#include "douarena/numa.hpp"
#include "douarena/oracle.hpp"
#include "douarena/rng.hpp"
#include "douarena/rule_agent.hpp"
#include "douarena/spsc_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace douarena {

namespace {

enum class SlotState : uint8_t {
    Idle = 0,
    Ready = 1,
    WaitingInfer = 2,
};

struct InferSlotRequest {
    uint16_t worker_id = 0;
    uint16_t slot_id = 0;
    const RawObs* obs_ptr = nullptr;
    const uint16_t* legal_ptr = nullptr;
    const int8_t* oracle_ptr = nullptr;
    uint16_t legal_n = 0;
};

struct InferSlotResponse {
    uint16_t slot_id = 0;
    uint16_t chosen_local_idx = 0;
    float logp = 0.0f;
    float value = 0.0f;
    uint32_t model_version = 0;
};

struct alignas(64) GameSlot {
    SlotState state = SlotState::Idle;
    GameState game{};
    RawObs obs{};
    std::vector<uint16_t> legal_ids;
    std::vector<int8_t> legal_oracle;
    std::array<std::vector<EpisodeStep>, 3> ep_steps;
    int last_adv = 0;
    uint32_t episode_id = 0;
};

inline int oracle_advantage(const GameState& g) {
    return min_steps(g.hand[0]) -
           std::min(min_steps(g.hand[1]), min_steps(g.hand[2]));
}

}  // namespace

struct WorkerPool::Impl {
    struct WorkerContext {
        int id = 0;
        int cpu_id = -1;
        std::vector<GameSlot> slots;
        SpscQueue<InferSlotRequest> req_q;
        SpscQueue<InferSlotResponse> resp_q;
        std::mutex wake_mtx;
        std::condition_variable wake_cv;
        std::atomic<bool> parked{false};
        std::atomic<bool> all_waiting{false};
        std::thread thread;

        WorkerContext(int idx, int cpu, int n_slots)
            : id(idx),
              cpu_id(cpu),
              slots(static_cast<size_t>(n_slots)),
              req_q(static_cast<size_t>(std::max(256, n_slots * 4))),
              resp_q(static_cast<size_t>(std::max(256, n_slots * 4))) {}
    };

    WorkerPool* owner = nullptr;
    std::vector<std::unique_ptr<WorkerContext>> workers;
    std::thread batcher_thread;

    std::atomic<bool> running{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<int> active_workers{0};
    std::atomic<int> workers_waiting{0};

    std::mutex batcher_mtx;
    std::condition_variable batcher_cv;

    std::atomic<uint64_t> games_completed{0};
    std::atomic<uint64_t> landlord_wins{0};
    std::atomic<int64_t> landlord_score_x1000{0};
    std::atomic<uint64_t> steps_total{0};
    std::atomic<uint64_t> bombs_total{0};

    explicit Impl(WorkerPool* o) : owner(o) {
        int W = std::max(1, owner->cfg_.num_workers);
        int G = std::max(1, owner->cfg_.games_per_worker);
        std::vector<int> cpu_map;
        if (owner->cfg_.pin_threads) {
            cpu_map = build_worker_cpu_map(W, owner->cfg_.use_smt);
        }
        workers.reserve(W);
        for (int w = 0; w < W; ++w) {
            int cpu = owner->cfg_.pin_threads ? cpu_map[w] : -1;
            workers.push_back(std::make_unique<WorkerContext>(w, cpu, G));
        }
    }

    void notify_worker(WorkerContext& wc) {
        if (wc.parked.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wc.wake_mtx);
            wc.wake_cv.notify_one();
        }
    }

    void finish_episode(GameSlot& slot) {
        const auto& cfg = owner->cfg_;
        const GameState& g = slot.game;

        if (cfg.record_trajectories) {
            for (int s = 0; s < 3; ++s) {
                auto& vec = slot.ep_steps[s];
                if (!vec.empty()) {
                    float term_r = static_cast<float>(g.payoff(s, cfg.reward_mode));
                    vec.back().reward += term_r;
                    vec.back().terminal = 1;
                    owner->store_->commit_episode(s, vec);
                    vec.clear();
                }
            }
        } else {
            for (int s = 0; s < 3; ++s) slot.ep_steps[s].clear();
        }

        games_completed.fetch_add(1, std::memory_order_relaxed);
        owner->metrics_.games_completed.fetch_add(1, std::memory_order_relaxed);
        if (g.winner == 0) {
            landlord_wins.fetch_add(1, std::memory_order_relaxed);
            owner->metrics_.landlord_wins.fetch_add(1, std::memory_order_relaxed);
        }
        double lscore = g.payoff(kSeatLandlord, cfg.reward_mode);
        landlord_score_x1000.fetch_add(
            static_cast<int64_t>(std::llround(lscore * 1000.0)),
            std::memory_order_relaxed);
    }

    void apply_action(GameSlot& slot, uint16_t chosen_local_idx, float logp,
                      float value, uint32_t model_version) {
        const auto& cfg = owner->cfg_;
        GameState& g = slot.game;
        const int seat = g.turn;
        const uint16_t action_id = slot.legal_ids[chosen_local_idx];

        if (cfg.record_trajectories) {
            EpisodeStep st;
            st.obs = slot.obs;
            st.chosen_local_idx = chosen_local_idx;
            st.chosen_action_id = action_id;
            st.logp = logp;
            st.value = value;
            st.reward = 0.0f;
            st.model_version = model_version;
            st.episode_id = slot.episode_id;
            st.terminal = 0;
            st.legal_ids = slot.legal_ids;
            if (cfg.compute_oracle) {
                st.legal_oracle = slot.legal_oracle;
            }
            slot.ep_steps[seat].push_back(std::move(st));
        }

        const auto& ae = ActionTable::instance().entry(action_id);
        g.step(action_id);
        steps_total.fetch_add(1, std::memory_order_relaxed);
        owner->metrics_.steps_total.fetch_add(1, std::memory_order_relaxed);
        if (ae.flags & 1) {
            bombs_total.fetch_add(1, std::memory_order_relaxed);
            owner->metrics_.bombs_total.fetch_add(1, std::memory_order_relaxed);
        }

        if (cfg.record_trajectories && cfg.oracle_reward_coef > 0.0f) {
            int cur_adv = oracle_advantage(g);
            int delta_adv = cur_adv - slot.last_adv;
            slot.last_adv = cur_adv;
            float step_r = (seat == kSeatLandlord)
                               ? (-static_cast<float>(delta_adv) * cfg.oracle_reward_coef)
                               : (0.5f * static_cast<float>(delta_adv) * cfg.oracle_reward_coef);
            slot.ep_steps[seat].back().reward += step_r;
        }
    }

    void run_worker(WorkerContext& wc, uint64_t quota_games) {
        if (wc.cpu_id >= 0) pin_thread_to_cpu(wc.cpu_id);

        struct OracleGuard {
            ~OracleGuard() { clear_oracle_cache(); }
        } oracle_guard;

        const auto& cfg = owner->cfg_;
        const uint64_t W = static_cast<uint64_t>(workers.size());
        uint64_t dealt_count = 0;
        const bool bounded = (quota_games > 0);
        PhiloxRng inline_rng(cfg.seed ^ 0x9e3779b97f4a7c15ULL,
                             static_cast<uint64_t>(wc.id) + 1);

        auto start_next_game = [&](GameSlot& slot) -> bool {
            if (stop_requested.load(std::memory_order_relaxed)) {
                slot.state = SlotState::Idle;
                return false;
            }
            if (bounded && dealt_count >= quota_games) {
                slot.state = SlotState::Idle;
                return false;
            }
            uint32_t gid = static_cast<uint32_t>(wc.id + dealt_count * W);
            ++dealt_count;
            slot.episode_id = gid;
            slot.game.deal(cfg.seed, gid);
            for (int s = 0; s < 3; ++s) slot.ep_steps[s].clear();
            if (cfg.oracle_reward_coef > 0.0f) {
                slot.last_adv = oracle_advantage(slot.game);
            }
            slot.state = SlotState::Ready;
            return true;
        };

        for (auto& slot : wc.slots) {
            start_next_game(slot);
        }

        while (true) {
            // 1. Drain responses from batcher
            InferSlotResponse resp;
            while (wc.resp_q.try_pop(resp)) {
                GameSlot& slot = wc.slots[resp.slot_id];
                apply_action(slot, resp.chosen_local_idx, resp.logp,
                             resp.value, resp.model_version);
                if (slot.game.over()) {
                    finish_episode(slot);
                    start_next_game(slot);
                } else {
                    slot.state = SlotState::Ready;
                }
            }

            // 2. Advance Ready slots until they finish or need NN inference
            int active_cnt = 0;
            int waiting_cnt = 0;
            bool pushed_any = false;

            for (uint16_t si = 0; si < static_cast<uint16_t>(wc.slots.size()); ++si) {
                GameSlot& slot = wc.slots[si];
                while (slot.state == SlotState::Ready) {
                    if (stop_requested.load(std::memory_order_relaxed)) {
                        slot.state = SlotState::Idle;
                        break;
                    }
                    uint16_t pol = cfg.seat_policy_ids[slot.game.turn];
                    fill_raw_obs(slot.game, pol, cfg.compute_oracle,
                                 slot.obs, slot.legal_ids,
                                 cfg.compute_oracle ? &slot.legal_oracle : nullptr,
                                 0);

                    const uint16_t ln = slot.obs.legal_n;
                    bool handled_inline = false;
                    uint16_t chosen_idx = 0;
                    float logp = 0.0f;

                    if (pol == kPolicyRule) {
                        chosen_idx = rule_agent_select_index(slot.game, slot.legal_ids);
                        handled_inline = true;
                    } else if (pol == kPolicyRandom) {
                        chosen_idx = (ln <= 1) ? 0
                                               : static_cast<uint16_t>(inline_rng.below(ln));
                        logp = (ln > 0) ? -std::log(static_cast<float>(ln)) : 0.0f;
                        handled_inline = true;
                    } else if (cfg.skip_single_action_infer && ln == 1) {
                        chosen_idx = 0;
                        logp = 0.0f;
                        handled_inline = true;
                        owner->metrics_.single_action_skipped.fetch_add(
                            1, std::memory_order_relaxed);
                    }

                    if (handled_inline) {
                        apply_action(slot, chosen_idx, logp, 0.0f, 0);
                        if (slot.game.over()) {
                            finish_episode(slot);
                            start_next_game(slot);
                        }
                        continue;
                    }

                    InferSlotRequest req;
                    req.worker_id = static_cast<uint16_t>(wc.id);
                    req.slot_id = si;
                    req.obs_ptr = &slot.obs;
                    req.legal_ptr = slot.legal_ids.data();
                    req.oracle_ptr =
                        cfg.compute_oracle ? slot.legal_oracle.data() : nullptr;
                    req.legal_n = ln;

                    if (wc.req_q.try_push(req)) {
                        slot.state = SlotState::WaitingInfer;
                        pushed_any = true;
                    } else {
                        owner->metrics_.worker_stalls.fetch_add(
                            1, std::memory_order_relaxed);
                        break;  // Wait for batcher to drain req_q
                    }
                }
                if (slot.state != SlotState::Idle) ++active_cnt;
                if (slot.state == SlotState::WaitingInfer) ++waiting_cnt;
            }

            if (pushed_any) {
                batcher_cv.notify_one();
            }

            // Done if all slots idle
            if (active_cnt == 0) {
                break;
            }

            // 3. Park briefly if all active slots are waiting on inference
            if (waiting_cnt == active_cnt) {
                if (!wc.all_waiting.exchange(true, std::memory_order_seq_cst)) {
                    workers_waiting.fetch_add(1, std::memory_order_seq_cst);
                }
                batcher_cv.notify_one();

                wc.parked.store(true, std::memory_order_seq_cst);
                if (wc.resp_q.empty() &&
                    !stop_requested.load(std::memory_order_seq_cst)) {
                    std::unique_lock<std::mutex> lk(wc.wake_mtx);
                    wc.wake_cv.wait_for(lk, std::chrono::microseconds(200), [&] {
                        return !wc.resp_q.empty() ||
                               stop_requested.load(std::memory_order_relaxed);
                    });
                }
                wc.parked.store(false, std::memory_order_seq_cst);
                if (wc.all_waiting.exchange(false, std::memory_order_seq_cst)) {
                    workers_waiting.fetch_sub(1, std::memory_order_seq_cst);
                }
            } else if (stop_requested.load(std::memory_order_relaxed) &&
                       waiting_cnt == 0) {
                break;
            }
        }

        if (wc.all_waiting.exchange(false, std::memory_order_seq_cst)) {
            workers_waiting.fetch_sub(1, std::memory_order_seq_cst);
        }
        active_workers.fetch_sub(1, std::memory_order_seq_cst);
        batcher_cv.notify_one();
    }

    void run_batcher() {
        const auto& cfg = owner->cfg_;
        const size_t max_states = static_cast<size_t>(std::max(1, cfg.max_batch_states));
        const int max_wait_us = std::max(0, cfg.max_wait_us);
        const int W = static_cast<int>(workers.size());

        std::vector<InferSlotRequest> batch_reqs;
        batch_reqs.reserve(max_states);

        std::vector<RawObs> obs_buf;
        std::vector<uint16_t> legal_buf;
        std::vector<int8_t> oracle_buf;

        std::vector<uint16_t> resp_idx;
        std::vector<float> resp_logp;
        std::vector<float> resp_val;
        std::vector<uint32_t> resp_ver;

        size_t rr_cursor = 0;

        while (true) {
            batch_reqs.clear();
            auto t_wait0 = std::chrono::steady_clock::now();

            auto drain_queues = [&]() {
                for (int k = 0; k < W && batch_reqs.size() < max_states; ++k) {
                    size_t wi = (rr_cursor + k) % W;
                    InferSlotRequest req;
                    while (batch_reqs.size() < max_states &&
                           workers[wi]->req_q.try_pop(req)) {
                        batch_reqs.push_back(req);
                    }
                }
                rr_cursor = (rr_cursor + 1) % W;
            };

            drain_queues();

            if (batch_reqs.empty()) {
                if (active_workers.load(std::memory_order_seq_cst) == 0) {
                    break;
                }
                std::unique_lock<std::mutex> lk(batcher_mtx);
                batcher_cv.wait_for(lk, std::chrono::microseconds(200), [&] {
                    if (active_workers.load(std::memory_order_relaxed) == 0) return true;
                    for (const auto& w : workers) {
                        if (!w->req_q.empty()) return true;
                    }
                    return false;
                });
                drain_queues();
                if (batch_reqs.empty()) {
                    if (active_workers.load(std::memory_order_seq_cst) == 0) break;
                    continue;
                }
            }

            // Accumulate until max_states, max_wait_us, or all active workers are waiting
            if (max_wait_us > 0 && batch_reqs.size() < max_states) {
                auto deadline =
                    t_wait0 + std::chrono::microseconds(max_wait_us);
                while (batch_reqs.size() < max_states) {
                    int aw = active_workers.load(std::memory_order_relaxed);
                    int ww = workers_waiting.load(std::memory_order_relaxed);
                    if (aw == 0 || ww >= aw) break;
                    if (std::chrono::steady_clock::now() >= deadline) break;
                    drain_queues();
                    if (batch_reqs.size() >= max_states) break;
                    std::this_thread::yield();
                }
                drain_queues();
            }

            auto t_wait1 = std::chrono::steady_clock::now();
            owner->metrics_.wait_time_ns.fetch_add(
                static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t_wait1 - t_wait0)
                        .count()),
                std::memory_order_relaxed);

            // Pack contiguous request arrays
            const size_t B = batch_reqs.size();
            obs_buf.resize(B);
            size_t total_legal = 0;
            for (size_t i = 0; i < B; ++i) total_legal += batch_reqs[i].legal_n;

            legal_buf.resize(total_legal);
            if (cfg.compute_oracle) oracle_buf.resize(total_legal);

            size_t loff = 0;
            for (size_t i = 0; i < B; ++i) {
                const auto& rq = batch_reqs[i];
                obs_buf[i] = *rq.obs_ptr;
                obs_buf[i].legal_off = static_cast<uint32_t>(loff);
                if (rq.legal_n > 0) {
                    std::memcpy(legal_buf.data() + loff, rq.legal_ptr,
                                rq.legal_n * sizeof(uint16_t));
                    if (cfg.compute_oracle && rq.oracle_ptr) {
                        std::memcpy(oracle_buf.data() + loff, rq.oracle_ptr,
                                    rq.legal_n * sizeof(int8_t));
                    }
                }
                loff += rq.legal_n;
            }

            resp_idx.resize(B);
            resp_logp.resize(B);
            resp_val.resize(B);
            resp_ver.resize(B);

            BatchRequestView req_view{
                obs_buf.data(), B, legal_buf.data(),
                cfg.compute_oracle ? oracle_buf.data() : nullptr, total_legal};
            BatchResponseView resp_view{resp_idx.data(), resp_logp.data(),
                                        resp_val.data(), resp_ver.data()};

            auto t_inf0 = std::chrono::steady_clock::now();
            owner->backend_->infer_batch(req_view, resp_view);
            auto t_inf1 = std::chrono::steady_clock::now();

            owner->metrics_.batches_dispatched.fetch_add(1, std::memory_order_relaxed);
            owner->metrics_.states_inferred.fetch_add(B, std::memory_order_relaxed);
            owner->metrics_.state_action_pairs.fetch_add(total_legal,
                                                         std::memory_order_relaxed);
            owner->metrics_.infer_time_ns.fetch_add(
                static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t_inf1 - t_inf0)
                        .count()),
                std::memory_order_relaxed);

            // Dispatch responses back to workers
            for (size_t i = 0; i < B; ++i) {
                const auto& rq = batch_reqs[i];
                InferSlotResponse rsp;
                rsp.slot_id = rq.slot_id;
                rsp.chosen_local_idx = resp_idx[i];
                rsp.logp = resp_logp[i];
                rsp.value = resp_val[i];
                rsp.model_version = resp_ver[i];

                WorkerContext& wc = *workers[rq.worker_id];
                while (!wc.resp_q.try_push(rsp)) {
                    std::this_thread::yield();
                }
            }
            for (auto& wp : workers) {
                notify_worker(*wp);
            }
        }
    }
};

WorkerPool::WorkerPool(RuntimeConfig cfg,
                       std::shared_ptr<InferenceBackend> backend,
                       std::shared_ptr<TrajectoryStore> store)
    : cfg_(std::move(cfg)),
      backend_(std::move(backend)),
      store_(store ? std::move(store)
                   : std::make_shared<TrajectoryStore>(
                         cfg_.trajectory_capacity_per_seat)),
      impl_(std::make_unique<Impl>(this)) {}

WorkerPool::~WorkerPool() { stop(); }

CollectionSummary WorkerPool::collect_episodes(uint64_t target_episodes) {
    stop();

    impl_->stop_requested.store(false, std::memory_order_seq_cst);
    impl_->games_completed.store(0, std::memory_order_relaxed);
    impl_->landlord_wins.store(0, std::memory_order_relaxed);
    impl_->landlord_score_x1000.store(0, std::memory_order_relaxed);
    impl_->steps_total.store(0, std::memory_order_relaxed);
    impl_->bombs_total.store(0, std::memory_order_relaxed);
    impl_->workers_waiting.store(0, std::memory_order_seq_cst);

    const int W = static_cast<int>(impl_->workers.size());
    impl_->active_workers.store(W, std::memory_order_seq_cst);

    auto t0 = std::chrono::steady_clock::now();
    impl_->running.store(true, std::memory_order_seq_cst);

    uint64_t base_q = target_episodes / static_cast<uint64_t>(W);
    uint64_t rem_q = target_episodes % static_cast<uint64_t>(W);

    for (int w = 0; w < W; ++w) {
        uint64_t q = base_q + (static_cast<uint64_t>(w) < rem_q ? 1ULL : 0ULL);
        auto* wc = impl_->workers[w].get();
        wc->thread = std::thread([this, wc, q]() { impl_->run_worker(*wc, q); });
    }
    impl_->batcher_thread = std::thread([this]() { impl_->run_batcher(); });

    for (auto& w : impl_->workers) {
        if (w->thread.joinable()) w->thread.join();
    }
    impl_->batcher_cv.notify_all();
    if (impl_->batcher_thread.joinable()) impl_->batcher_thread.join();
    impl_->running.store(false, std::memory_order_seq_cst);

    double wall = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t0)
                      .count();

    CollectionSummary sum;
    sum.games_completed = impl_->games_completed.load(std::memory_order_relaxed);
    sum.landlord_wins = impl_->landlord_wins.load(std::memory_order_relaxed);
    sum.landlord_score_sum =
        static_cast<double>(impl_->landlord_score_x1000.load(std::memory_order_relaxed)) /
        1000.0;
    sum.steps_total = impl_->steps_total.load(std::memory_order_relaxed);
    sum.bombs_total = impl_->bombs_total.load(std::memory_order_relaxed);
    sum.wall_seconds = wall;
    sum.metrics = metrics();
    return sum;
}

void WorkerPool::start() {
    if (impl_->running.load(std::memory_order_seq_cst)) return;

    impl_->stop_requested.store(false, std::memory_order_seq_cst);
    impl_->workers_waiting.store(0, std::memory_order_seq_cst);
    const int W = static_cast<int>(impl_->workers.size());
    impl_->active_workers.store(W, std::memory_order_seq_cst);
    impl_->running.store(true, std::memory_order_seq_cst);

    for (int w = 0; w < W; ++w) {
        auto* wc = impl_->workers[w].get();
        wc->thread = std::thread([this, wc]() { impl_->run_worker(*wc, 0); });
    }
    impl_->batcher_thread = std::thread([this]() { impl_->run_batcher(); });
}

void WorkerPool::stop() {
    if (!impl_->running.load(std::memory_order_seq_cst)) return;
    impl_->stop_requested.store(true, std::memory_order_seq_cst);
    for (auto& w : impl_->workers) {
        impl_->notify_worker(*w);
    }
    impl_->batcher_cv.notify_all();
    for (auto& w : impl_->workers) {
        if (w->thread.joinable()) w->thread.join();
    }
    impl_->batcher_cv.notify_all();
    if (impl_->batcher_thread.joinable()) impl_->batcher_thread.join();
    impl_->running.store(false, std::memory_order_seq_cst);
}

bool WorkerPool::running() const {
    return impl_->running.load(std::memory_order_seq_cst);
}

void WorkerPool::set_seat_policies(uint16_t l_pol, uint16_t d_pol, uint16_t u_pol) {
    cfg_.seat_policy_ids = {l_pol, d_pol, u_pol};
}

void WorkerPool::set_seed(uint64_t seed) { cfg_.seed = seed; }

}  // namespace douarena
