#include "douarena/trajectory_store.hpp"
#include "douarena/numa.hpp"

#include <algorithm>
#include <cstring>

namespace douarena {

namespace {
inline size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }
}  // namespace

TrajectoryStore::TrajectoryStore(size_t capacity_per_seat,
                                 size_t avg_legal_per_step,
                                 int numa_node)
    : cap_(std::max<size_t>(1024, capacity_per_seat)),
      legal_cap_(std::max<size_t>(16384, cap_ * avg_legal_per_step)) {
    const size_t obs_bytes = align64(cap_ * sizeof(RawObs));
    const size_t idx_bytes = align64(cap_ * sizeof(uint16_t));
    const size_t act_bytes = align64(cap_ * sizeof(uint16_t));
    const size_t logp_bytes = align64(cap_ * sizeof(float));
    const size_t val_bytes = align64(cap_ * sizeof(float));
    const size_t rew_bytes = align64(cap_ * sizeof(float));
    const size_t ver_bytes = align64(cap_ * sizeof(uint32_t));
    const size_t ep_bytes = align64(cap_ * sizeof(uint32_t));
    const size_t term_bytes = align64(cap_ * sizeof(uint8_t));
    const size_t lid_bytes = align64(legal_cap_ * sizeof(uint16_t));
    const size_t lora_bytes = align64(legal_cap_ * sizeof(int8_t));

    const size_t total = obs_bytes + idx_bytes + act_bytes + logp_bytes +
                         val_bytes + rew_bytes + ver_bytes + ep_bytes +
                         term_bytes + lid_bytes + lora_bytes;

    for (int s = 0; s < 3; ++s) {
        SeatBuffer& sb = seats_[s];
        sb.backing_bytes = total;
        sb.backing_mem = alloc_hugepage_aligned(total, numa_node);
        std::memset(sb.backing_mem, 0, total);

        uint8_t* p = static_cast<uint8_t*>(sb.backing_mem);
        sb.obs = reinterpret_cast<RawObs*>(p); p += obs_bytes;
        sb.chosen_local_idx = reinterpret_cast<uint16_t*>(p); p += idx_bytes;
        sb.chosen_action_id = reinterpret_cast<uint16_t*>(p); p += act_bytes;
        sb.logp = reinterpret_cast<float*>(p); p += logp_bytes;
        sb.value = reinterpret_cast<float*>(p); p += val_bytes;
        sb.reward = reinterpret_cast<float*>(p); p += rew_bytes;
        sb.model_version = reinterpret_cast<uint32_t*>(p); p += ver_bytes;
        sb.episode_id = reinterpret_cast<uint32_t*>(p); p += ep_bytes;
        sb.terminal = reinterpret_cast<uint8_t*>(p); p += term_bytes;
        sb.legal_ids = reinterpret_cast<uint16_t*>(p); p += lid_bytes;
        sb.legal_oracle = reinterpret_cast<int8_t*>(p); p += lora_bytes;
    }
}

TrajectoryStore::~TrajectoryStore() {
    for (int s = 0; s < 3; ++s) {
        free_hugepage_aligned(seats_[s].backing_mem, seats_[s].backing_bytes);
        seats_[s].backing_mem = nullptr;
    }
}

void TrajectoryStore::commit_episode(int seat, const std::vector<EpisodeStep>& steps) {
    if (seat < 0 || seat >= 3 || steps.empty()) return;
    SeatBuffer& sb = seats_[seat];
    std::lock_guard<std::mutex> lock(sb.mtx);

    for (const auto& st : steps) {
        size_t pos = sb.write_pos % cap_;
        size_t ln = st.legal_ids.size();

        // Ensure legal_ids of this step sit contiguously inside legal ring buffer.
        if (ln > legal_cap_) ln = legal_cap_;
        size_t lpos = sb.legal_write_pos % legal_cap_;
        if (lpos + ln > legal_cap_) {
            sb.legal_write_pos += (legal_cap_ - lpos);
            lpos = 0;
        }
        if (ln > 0) {
            std::memcpy(sb.legal_ids + lpos, st.legal_ids.data(), ln * sizeof(uint16_t));
            if (st.legal_oracle.size() >= ln) {
                std::memcpy(sb.legal_oracle + lpos, st.legal_oracle.data(), ln * sizeof(int8_t));
            } else {
                std::memset(sb.legal_oracle + lpos, -1, ln * sizeof(int8_t));
            }
        }
        sb.legal_write_pos += ln;

        sb.obs[pos] = st.obs;
        sb.obs[pos].legal_off = static_cast<uint32_t>(lpos);
        sb.obs[pos].legal_n = static_cast<uint16_t>(ln);
        sb.chosen_local_idx[pos] = st.chosen_local_idx;
        sb.chosen_action_id[pos] = st.chosen_action_id;
        sb.logp[pos] = st.logp;
        sb.value[pos] = st.value;
        sb.reward[pos] = st.reward;
        sb.model_version[pos] = st.model_version;
        sb.episode_id[pos] = st.episode_id;
        sb.terminal[pos] = st.terminal;

        ++sb.write_pos;
        ++sb.total_written;
    }

    // Drop oldest unread steps if ring buffer wrapped past read_pos.
    if (sb.write_pos - sb.read_pos > cap_) {
        sb.read_pos = sb.write_pos - cap_;
    }
}

ConsumedBatch TrajectoryStore::consume_batch(int seat, size_t max_steps) {
    ConsumedBatch out;
    if (seat < 0 || seat >= 3) return out;
    SeatBuffer& sb = seats_[seat];
    std::lock_guard<std::mutex> lock(sb.mtx);

    size_t avail = sb.write_pos - sb.read_pos;
    if (avail == 0) return out;
    size_t n = (max_steps == 0) ? avail : std::min(avail, max_steps);

    out.num_steps = n;
    out.obs.resize(n);
    out.chosen_local_idx.resize(n);
    out.chosen_action_id.resize(n);
    out.logp.resize(n);
    out.value.resize(n);
    out.reward.resize(n);
    out.model_version.resize(n);
    out.episode_id.resize(n);
    out.terminal.resize(n);

    size_t total_legal = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t pos = (sb.read_pos + i) % cap_;
        total_legal += sb.obs[pos].legal_n;
    }
    out.total_legal = total_legal;
    out.legal_ids.resize(total_legal);
    out.legal_oracle.resize(total_legal);

    size_t loff = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t pos = (sb.read_pos + i) % cap_;
        RawObs r = sb.obs[pos];
        uint32_t src_off = r.legal_off;
        uint16_t ln = r.legal_n;
        if (ln > 0) {
            std::memcpy(out.legal_ids.data() + loff, sb.legal_ids + src_off,
                        ln * sizeof(uint16_t));
            std::memcpy(out.legal_oracle.data() + loff, sb.legal_oracle + src_off,
                        ln * sizeof(int8_t));
        }
        r.legal_off = static_cast<uint32_t>(loff);
        out.obs[i] = r;
        out.chosen_local_idx[i] = sb.chosen_local_idx[pos];
        out.chosen_action_id[i] = sb.chosen_action_id[pos];
        out.logp[i] = sb.logp[pos];
        out.value[i] = sb.value[pos];
        out.reward[i] = sb.reward[pos];
        out.model_version[i] = sb.model_version[pos];
        out.episode_id[i] = sb.episode_id[pos];
        out.terminal[i] = sb.terminal[pos];
        loff += ln;
    }

    sb.read_pos += n;
    return out;
}

void TrajectoryStore::reset() {
    for (int s = 0; s < 3; ++s) {
        std::lock_guard<std::mutex> lock(seats_[s].mtx);
        seats_[s].write_pos = 0;
        seats_[s].read_pos = 0;
        seats_[s].legal_write_pos = 0;
        seats_[s].total_written = 0;
    }
}

size_t TrajectoryStore::unread_steps(int seat) const {
    if (seat < 0 || seat >= 3) return 0;
    std::lock_guard<std::mutex> lock(seats_[seat].mtx);
    return seats_[seat].write_pos - seats_[seat].read_pos;
}

size_t TrajectoryStore::total_committed(int seat) const {
    if (seat < 0 || seat >= 3) return 0;
    std::lock_guard<std::mutex> lock(seats_[seat].mtx);
    return seats_[seat].total_written;
}

}  // namespace douarena
