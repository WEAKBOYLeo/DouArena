#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include "douarena/raw_obs.hpp"

namespace douarena {

// Reserved policy IDs handled inline or natively without NN forward.
constexpr uint16_t kPolicyRandom = 0xFFFE;
constexpr uint16_t kPolicyRule = 0xFFFF;

struct BatchRequestView {
    const RawObs* obs = nullptr;          // [num_states], each obs[i].legal_off indexes legal_ids
    size_t num_states = 0;
    const uint16_t* legal_ids = nullptr;  // [total_legal]
    const int8_t* legal_oracle = nullptr; // [total_legal] or nullptr
    size_t total_legal = 0;
};

struct BatchResponseView {
    uint16_t* chosen_local_idx = nullptr; // [num_states] index in [0, obs[i].legal_n)
    float* logp = nullptr;                // [num_states]
    float* value = nullptr;               // [num_states]
    uint32_t* model_version = nullptr;    // [num_states]
};

class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;
    virtual void infer_batch(const BatchRequestView& req, BatchResponseView& resp) = 0;
};

// Built-in fast C++ backends (for testing, benchmarking, and baselines).
class RandomInferenceBackend final : public InferenceBackend {
public:
    explicit RandomInferenceBackend(uint64_t seed = 42) : seed_(seed) {}
    void infer_batch(const BatchRequestView& req, BatchResponseView& resp) override;

private:
    uint64_t seed_;
};

class RuleInferenceBackend final : public InferenceBackend {
public:
    void infer_batch(const BatchRequestView& req, BatchResponseView& resp) override;
};

class CallbackInferenceBackend final : public InferenceBackend {
public:
    using Callback = std::function<void(const BatchRequestView&, BatchResponseView&)>;
    explicit CallbackInferenceBackend(Callback cb) : cb_(std::move(cb)) {}
    void infer_batch(const BatchRequestView& req, BatchResponseView& resp) override {
        cb_(req, resp);
    }

private:
    Callback cb_;
};

}  // namespace douarena
