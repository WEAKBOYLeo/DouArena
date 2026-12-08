#include "douarena/inference_backend.hpp"
#include "douarena/rng.hpp"
#include "douarena/rule_agent.hpp"

#include <cmath>

namespace douarena {

void RandomInferenceBackend::infer_batch(const BatchRequestView& req,
                                         BatchResponseView& resp) {
    PhiloxRng rng(seed_, req.num_states);
    for (size_t i = 0; i < req.num_states; ++i) {
        uint16_t n = req.obs[i].legal_n;
        uint16_t idx = (n <= 1) ? 0 : static_cast<uint16_t>(rng.below(n));
        resp.chosen_local_idx[i] = idx;
        resp.logp[i] = (n > 0) ? -std::log(static_cast<float>(n)) : 0.0f;
        resp.value[i] = 0.0f;
        resp.model_version[i] = 0;
    }
}

void RuleInferenceBackend::infer_batch(const BatchRequestView& req,
                                       BatchResponseView& resp) {
    thread_local std::vector<uint16_t> lids;
    for (size_t i = 0; i < req.num_states; ++i) {
        const RawObs& ro = req.obs[i];
        GameState g;
        for (int s = 0; s < 3; ++s) {
            g.hand[s] = PackedHand(ro.hand[s]);
            g.played[s] = PackedHand(ro.played[s]);
            g.last_move[s] = ro.last_move[s];
            g.n_left[s] = ro.n_left[s];
        }
        g.bottom = PackedHand(ro.bottom);
        g.to_beat = ro.to_beat;
        g.turn = ro.seat;
        g.last_player = ro.last_player;
        g.bomb_count = ro.bombs;

        lids.assign(req.legal_ids + ro.legal_off,
                    req.legal_ids + ro.legal_off + ro.legal_n);
        resp.chosen_local_idx[i] = rule_agent_select_index(g, lids);
        resp.logp[i] = 0.0f;
        resp.value[i] = 0.0f;
        resp.model_version[i] = 0;
    }
}

}  // namespace douarena
