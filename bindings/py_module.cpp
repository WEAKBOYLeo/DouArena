#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <vector>

#include "douarena/action_table.hpp"
#include "douarena/cards.hpp"
#include "douarena/game.hpp"
#include "douarena/inference_backend.hpp"
#include "douarena/numa.hpp"
#include "douarena/oracle.hpp"
#include "douarena/raw_obs.hpp"
#include "douarena/rng.hpp"
#include "douarena/rule_agent.hpp"
#include "douarena/rules.hpp"
#include "douarena/trajectory_store.hpp"
#include "douarena/worker_pool.hpp"

namespace py = pybind11;
using namespace douarena;

namespace {

template <typename T>
py::array_t<T> make_readonly_view(const T* ptr, size_t n) {
    py::capsule dummy(ptr, [](void*) {});
    py::array_t<T> arr({static_cast<py::ssize_t>(n)}, {sizeof(T)}, ptr, dummy);
    py::detail::array_proxy(arr.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    return arr;
}

template <typename T>
py::array_t<T> make_mutable_view(T* ptr, size_t n) {
    py::capsule dummy(ptr, [](void*) {});
    return py::array_t<T>({static_cast<py::ssize_t>(n)}, {sizeof(T)}, ptr, dummy);
}

template <typename T>
py::array_t<T> vec_to_numpy_zero_copy(std::shared_ptr<ConsumedBatch> owner,
                                      const std::vector<T>& vec) {
    auto* cap = new std::shared_ptr<ConsumedBatch>(std::move(owner));
    py::capsule base(cap, [](void* p) {
        delete static_cast<std::shared_ptr<ConsumedBatch>*>(p);
    });
    return py::array_t<T>({static_cast<py::ssize_t>(vec.size())}, {sizeof(T)},
                          vec.data(), base);
}

py::dict consumed_batch_to_dict(ConsumedBatch&& batch) {
    auto sp = std::make_shared<ConsumedBatch>(std::move(batch));
    py::dict d;
    d["num_steps"] = sp->num_steps;
    d["total_legal"] = sp->total_legal;
    d["obs"] = vec_to_numpy_zero_copy(sp, sp->obs);
    d["chosen_local_idx"] = vec_to_numpy_zero_copy(sp, sp->chosen_local_idx);
    d["chosen_action_id"] = vec_to_numpy_zero_copy(sp, sp->chosen_action_id);
    d["logp"] = vec_to_numpy_zero_copy(sp, sp->logp);
    d["value"] = vec_to_numpy_zero_copy(sp, sp->value);
    d["reward"] = vec_to_numpy_zero_copy(sp, sp->reward);
    d["model_version"] = vec_to_numpy_zero_copy(sp, sp->model_version);
    d["episode_id"] = vec_to_numpy_zero_copy(sp, sp->episode_id);
    d["terminal"] = vec_to_numpy_zero_copy(sp, sp->terminal);
    d["legal_ids"] = vec_to_numpy_zero_copy(sp, sp->legal_ids);
    d["legal_oracle"] = vec_to_numpy_zero_copy(sp, sp->legal_oracle);
    return d;
}

class PyCallbackBackend final : public InferenceBackend {
public:
    explicit PyCallbackBackend(py::function fn) : fn_(std::move(fn)) {}

    ~PyCallbackBackend() override {
        py::gil_scoped_acquire gil;
        fn_ = py::object();
    }

    void infer_batch(const BatchRequestView& req,
                     BatchResponseView& resp) override {
        py::gil_scoped_acquire gil;

        auto obs_arr = make_readonly_view(req.obs, req.num_states);
        auto legal_arr = make_readonly_view(req.legal_ids, req.total_legal);
        py::object oracle_obj = py::none();
        if (req.legal_oracle != nullptr) {
            oracle_obj = make_readonly_view(req.legal_oracle, req.total_legal);
        }

        auto out_idx = make_mutable_view(resp.chosen_local_idx, req.num_states);
        auto out_logp = make_mutable_view(resp.logp, req.num_states);
        auto out_val = make_mutable_view(resp.value, req.num_states);
        auto out_ver = make_mutable_view(resp.model_version, req.num_states);

        fn_(obs_arr, legal_arr, oracle_obj, out_idx, out_logp, out_val, out_ver);
    }

private:
    py::function fn_;
};

}  // namespace

PYBIND11_MODULE(_douarena_ext, m) {
    m.doc() = "DouArena C++20 high-throughput DouDizhu core and self-play runtime";

    PYBIND11_NUMPY_DTYPE(RawObs, hand, played, bottom, last_move, to_beat,
                         history, seat, last_player, bombs, n_left,
                         oracle_steps, flags, legal_n, legal_off, game_id,
                         step_idx, policy_id, _pad);

    m.attr("ACTION_PASS") = kActionPass;
    m.attr("INVALID_ACTION") = kInvalidAction;
    m.attr("NUM_ABSTRACT_ACTIONS") = kNumAbstractActions;
    m.attr("POLICY_RANDOM") = kPolicyRandom;
    m.attr("POLICY_RULE") = kPolicyRule;
    m.attr("RAW_OBS_BYTES") = sizeof(RawObs);

    m.def("raw_obs_dtype", []() { return py::dtype::of<RawObs>(); });

    py::enum_<RewardMode>(m, "RewardMode")
        .value("DouZeroADP", RewardMode::DouZeroADP)
        .value("DouZeroWP", RewardMode::DouZeroWP)
        .value("DouZeroLogADP", RewardMode::DouZeroLogADP)
        .value("PerfectDouADP", RewardMode::PerfectDouADP);

    py::enum_<Phase>(m, "Phase")
        .value("Bidding", Phase::Bidding)
        .value("Play", Phase::Play)
        .value("Terminal", Phase::Terminal);

    py::class_<PackedHand>(m, "PackedHand")
        .def(py::init<>())
        .def(py::init<uint64_t>())
        .def_readwrite("bits", &PackedHand::bits)
        .def("count", &PackedHand::count)
        .def("total", &PackedHand::total)
        .def("empty", &PackedHand::empty)
        .def("contains", &PackedHand::contains)
        .def("to_mask54", &PackedHand::to_mask54)
        .def("str", &PackedHand::str)
        .def("to_douzero_values", &PackedHand::to_douzero_values)
        .def_static("parse", &PackedHand::parse)
        .def_static("from_douzero_values", &PackedHand::from_douzero_values);

    py::class_<GameState>(m, "GameState")
        .def(py::init<>())
        .def("deal", [](GameState& g, uint64_t seed, uint32_t gid) {
            g.deal(seed, gid);
        })
        .def("step", &GameState::step)
        .def("over", &GameState::over)
        .def("legal_action_ids", [](const GameState& g) {
            std::vector<uint16_t> out;
            g.legal_action_ids(out);
            return out;
        })
        .def("payoff", &GameState::payoff)
        .def("payoff_adp", &GameState::payoff_adp)
        .def("hand", [](const GameState& g, int s) { return g.hand[s]; })
        .def("played", [](const GameState& g, int s) { return g.played[s]; })
        .def("history", [](const GameState& g) {
            return std::vector<uint16_t>(g.recent_history, g.recent_history + 30);
        })
        .def_readonly("bottom", &GameState::bottom)
        .def_readonly("to_beat", &GameState::to_beat)
        .def_readonly("turn", &GameState::turn)
        .def_readonly("last_player", &GameState::last_player)
        .def_readonly("bomb_count", &GameState::bomb_count)
        .def_readonly("step_count", &GameState::step_count)
        .def_readonly("winner", &GameState::winner)
        .def_readonly("game_id", &GameState::game_id)
        .def("to_raw_obs", [](const GameState& g, uint16_t policy_id, bool compute_oracle) {
            RawObs ro{};
            std::vector<uint16_t> lids;
            std::vector<int8_t> lora;
            fill_raw_obs(g, policy_id, compute_oracle, ro, lids,
                         compute_oracle ? &lora : nullptr, 0);
            py::array_t<RawObs> obs_arr({1});
            *obs_arr.mutable_data() = ro;
            return py::make_tuple(obs_arr, lids, lora);
        });

    m.def("min_steps", &min_steps);
    m.def("clear_oracle_cache", &clear_oracle_cache);
    m.def("rule_agent_select_index", &rule_agent_select_index);
    m.def("gen_legal_action_ids", [](uint64_t hand_bits, uint16_t to_beat_id) {
        std::vector<uint16_t> out;
        gen_legal_action_ids(PackedHand(hand_bits), to_beat_id, out);
        return out;
    });

    m.def("action_table_size", []() { return ActionTable::instance().size(); });
    m.def("action_mask54_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.mask54_data(), t.size());
    });
    m.def("action_hand_bits_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.hand_bits_data(), t.size());
    });
    m.def("action_move_type_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.move_type_data(), t.size());
    });
    m.def("action_move_rank_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.move_rank_data(), t.size());
    });
    m.def("action_move_len_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.move_len_data(), t.size());
    });
    m.def("action_num_cards_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.num_cards_data(), t.size());
    });
    m.def("action_abstract_id_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.abstract_id_data(), t.size());
    });
    m.def("action_flags_table", []() {
        const auto& t = ActionTable::instance();
        return make_readonly_view(t.flags_data(), t.size());
    });
    m.def("lookup_action", [](std::string_view s) {
        return ActionTable::instance().lookup(PackedHand::parse(s));
    });
    m.def("lookup_action_bits", [](uint64_t bits) {
        return ActionTable::instance().lookup(PackedHand(bits));
    });
    m.def("action_str", [](uint16_t id) {
        return ActionTable::instance().entry(id).hand.str();
    });
    m.def("action_to_douzero_values", [](uint16_t id) {
        return ActionTable::instance().entry(id).hand.to_douzero_values();
    });
    m.def("decode_concrete_id", &decode_concrete_id);

    m.def("numa_topology", []() {
        const auto& topo = get_numa_topology();
        py::dict d;
        d["num_nodes"] = topo.num_nodes;
        d["num_logical_cpus"] = topo.num_logical_cpus;
        d["cpus_per_node"] = topo.cpus_per_node;
        return d;
    });

    py::class_<RuntimeConfig>(m, "RuntimeConfig")
        .def(py::init<>())
        .def_readwrite("num_workers", &RuntimeConfig::num_workers)
        .def_readwrite("games_per_worker", &RuntimeConfig::games_per_worker)
        .def_readwrite("max_batch_states", &RuntimeConfig::max_batch_states)
        .def_readwrite("max_wait_us", &RuntimeConfig::max_wait_us)
        .def_readwrite("seed", &RuntimeConfig::seed)
        .def_readwrite("compute_oracle", &RuntimeConfig::compute_oracle)
        .def_readwrite("skip_single_action_infer", &RuntimeConfig::skip_single_action_infer)
        .def_readwrite("pin_threads", &RuntimeConfig::pin_threads)
        .def_readwrite("use_smt", &RuntimeConfig::use_smt)
        .def_readwrite("seat_policy_ids", &RuntimeConfig::seat_policy_ids)
        .def_readwrite("reward_mode", &RuntimeConfig::reward_mode)
        .def_readwrite("oracle_reward_coef", &RuntimeConfig::oracle_reward_coef)
        .def_readwrite("trajectory_capacity_per_seat",
                       &RuntimeConfig::trajectory_capacity_per_seat)
        .def_readwrite("record_trajectories", &RuntimeConfig::record_trajectories);

    py::class_<RuntimeMetricsSnapshot>(m, "RuntimeMetricsSnapshot")
        .def_readonly("games_completed", &RuntimeMetricsSnapshot::games_completed)
        .def_readonly("landlord_wins", &RuntimeMetricsSnapshot::landlord_wins)
        .def_readonly("steps_total", &RuntimeMetricsSnapshot::steps_total)
        .def_readonly("bombs_total", &RuntimeMetricsSnapshot::bombs_total)
        .def_readonly("batches_dispatched", &RuntimeMetricsSnapshot::batches_dispatched)
        .def_readonly("states_inferred", &RuntimeMetricsSnapshot::states_inferred)
        .def_readonly("state_action_pairs", &RuntimeMetricsSnapshot::state_action_pairs)
        .def_readonly("infer_time_ms", &RuntimeMetricsSnapshot::infer_time_ms)
        .def_readonly("wait_time_ms", &RuntimeMetricsSnapshot::wait_time_ms)
        .def_readonly("worker_stalls", &RuntimeMetricsSnapshot::worker_stalls)
        .def_readonly("single_action_skipped", &RuntimeMetricsSnapshot::single_action_skipped);

    py::class_<CollectionSummary>(m, "CollectionSummary")
        .def_readonly("games_completed", &CollectionSummary::games_completed)
        .def_readonly("landlord_wins", &CollectionSummary::landlord_wins)
        .def_readonly("landlord_score_sum", &CollectionSummary::landlord_score_sum)
        .def_readonly("steps_total", &CollectionSummary::steps_total)
        .def_readonly("bombs_total", &CollectionSummary::bombs_total)
        .def_readonly("wall_seconds", &CollectionSummary::wall_seconds)
        .def_readonly("metrics", &CollectionSummary::metrics);

    py::class_<TrajectoryStore, std::shared_ptr<TrajectoryStore>>(m, "TrajectoryStore")
        .def(py::init<size_t, size_t, int>(),
             py::arg("capacity_per_seat") = (1ULL << 18),
             py::arg("avg_legal_per_step") = 16,
             py::arg("numa_node") = -1)
        .def("consume_batch", [](TrajectoryStore& ts, int seat, size_t max_steps) {
            return consumed_batch_to_dict(ts.consume_batch(seat, max_steps));
        }, py::arg("seat"), py::arg("max_steps") = 0)
        .def("reset", &TrajectoryStore::reset)
        .def("unread_steps", &TrajectoryStore::unread_steps)
        .def("total_committed", &TrajectoryStore::total_committed)
        .def("capacity_per_seat", &TrajectoryStore::capacity_per_seat);

    py::class_<InferenceBackend, std::shared_ptr<InferenceBackend>>(m, "InferenceBackend");
    py::class_<RandomInferenceBackend, InferenceBackend,
               std::shared_ptr<RandomInferenceBackend>>(m, "RandomInferenceBackend")
        .def(py::init<uint64_t>(), py::arg("seed") = 42);
    py::class_<RuleInferenceBackend, InferenceBackend,
               std::shared_ptr<RuleInferenceBackend>>(m, "RuleInferenceBackend")
        .def(py::init<>());

    m.def("make_callback_backend", [](py::function fn) -> std::shared_ptr<InferenceBackend> {
        return std::make_shared<PyCallbackBackend>(std::move(fn));
    });

    py::class_<WorkerPool>(m, "WorkerPool")
        .def(py::init<RuntimeConfig, std::shared_ptr<InferenceBackend>,
                      std::shared_ptr<TrajectoryStore>>(),
             py::arg("config"), py::arg("backend"), py::arg("store") = nullptr)
        .def("collect_episodes", [](WorkerPool& wp, uint64_t target_episodes) {
            py::gil_scoped_release rel;
            return wp.collect_episodes(target_episodes);
        })
        .def("start", &WorkerPool::start)
        .def("stop", [](WorkerPool& wp) {
            py::gil_scoped_release rel;
            wp.stop();
        })
        .def("running", &WorkerPool::running)
        .def("set_seat_policies", &WorkerPool::set_seat_policies)
        .def("set_seed", &WorkerPool::set_seed)
        .def("metrics", &WorkerPool::metrics)
        .def("store", py::overload_cast<>(&WorkerPool::store),
             py::return_value_policy::reference_internal);
}
