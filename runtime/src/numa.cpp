#include "douarena/numa.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unordered_set>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#ifdef DOUARENA_HAS_NUMA
#include <numa.h>
#include <numaif.h>
#endif

namespace douarena {

namespace {

std::vector<int> parse_cpulist(const std::string& spec) {
    std::vector<int> cpus;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        auto dash = item.find('-');
        if (dash == std::string::npos) {
            cpus.push_back(std::stoi(item));
        } else {
            int lo = std::stoi(item.substr(0, dash));
            int hi = std::stoi(item.substr(dash + 1));
            for (int c = lo; c <= hi; ++c) cpus.push_back(c);
        }
    }
    return cpus;
}

int read_first_int_in_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return -1;
    std::string line;
    if (!std::getline(f, line)) return -1;
    auto list = parse_cpulist(line);
    return list.empty() ? -1 : list.front();
}

// Reorders cpus so primary physical-core threads come first, SMT siblings second.
std::vector<int> order_physical_first(const std::vector<int>& cpus) {
    std::vector<int> primary;
    std::vector<int> secondary;
    std::unordered_set<int> seen_primary;
    for (int c : cpus) {
        std::string sib_path =
            "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        int first_sib = read_first_int_in_file(sib_path);
        if (first_sib < 0 || first_sib == c || seen_primary.count(first_sib) == 0) {
            primary.push_back(c);
            seen_primary.insert(first_sib < 0 ? c : first_sib);
        } else {
            secondary.push_back(c);
        }
    }
    primary.insert(primary.end(), secondary.begin(), secondary.end());
    return primary;
}

NumaTopology detect_topology() {
    NumaTopology topo;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    topo.num_logical_cpus = std::max(1, hw);

    std::vector<std::vector<int>> nodes;
    for (int n = 0; n < 256; ++n) {
        std::string path =
            "/sys/devices/system/node/node" + std::to_string(n) + "/cpulist";
        std::ifstream f(path);
        if (!f) {
            if (n == 0) break;
            continue;
        }
        std::string line;
        std::getline(f, line);
        auto cpus = parse_cpulist(line);
        if (!cpus.empty()) {
            nodes.push_back(order_physical_first(cpus));
        }
    }

    if (nodes.empty()) {
        std::vector<int> all_cpus(topo.num_logical_cpus);
        for (int i = 0; i < topo.num_logical_cpus; ++i) all_cpus[i] = i;
        nodes.push_back(order_physical_first(all_cpus));
    }

    topo.num_nodes = static_cast<int>(nodes.size());
    topo.cpus_per_node = std::move(nodes);
    return topo;
}

}  // namespace

const NumaTopology& get_numa_topology() {
    static const NumaTopology topo = detect_topology();
    return topo;
}

bool pin_thread_to_cpu(int cpu_id) {
#ifdef __linux__
    if (cpu_id < 0) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

std::vector<int> build_worker_cpu_map(int num_workers, bool use_smt) {
    const auto& topo = get_numa_topology();
    std::vector<int> pool;
    pool.reserve(topo.num_logical_cpus);

    // Round-robin across NUMA nodes, taking primary threads first.
    size_t max_len = 0;
    for (const auto& v : topo.cpus_per_node) {
        max_len = std::max(max_len, v.size());
    }
    // Separate primary vs SMT per node by checking sibling list or half split.
    std::vector<std::vector<int>> primaries(topo.num_nodes);
    std::vector<std::vector<int>> secondaries(topo.num_nodes);
    for (int n = 0; n < topo.num_nodes; ++n) {
        std::unordered_set<int> seen;
        for (int c : topo.cpus_per_node[n]) {
            std::string sib_path =
                "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
            int first_sib = read_first_int_in_file(sib_path);
            int key = (first_sib < 0) ? c : first_sib;
            if (seen.insert(key).second) {
                primaries[n].push_back(c);
            } else {
                secondaries[n].push_back(c);
            }
        }
    }

    size_t max_p = 0;
    for (const auto& v : primaries) max_p = std::max(max_p, v.size());
    for (size_t idx = 0; idx < max_p; ++idx) {
        for (int n = 0; n < topo.num_nodes; ++n) {
            if (idx < primaries[n].size()) pool.push_back(primaries[n][idx]);
        }
    }
    if (use_smt) {
        size_t max_s = 0;
        for (const auto& v : secondaries) max_s = std::max(max_s, v.size());
        for (size_t idx = 0; idx < max_s; ++idx) {
            for (int n = 0; n < topo.num_nodes; ++n) {
                if (idx < secondaries[n].size()) pool.push_back(secondaries[n][idx]);
            }
        }
    }

    if (pool.empty()) {
        for (int i = 0; i < topo.num_logical_cpus; ++i) pool.push_back(i);
    }

    std::vector<int> out(num_workers);
    for (int w = 0; w < num_workers; ++w) {
        out[w] = pool[static_cast<size_t>(w) % pool.size()];
    }
    return out;
}

void* alloc_hugepage_aligned(size_t bytes, int numa_node) {
    if (bytes == 0) return nullptr;
    constexpr size_t kAlign = 4096;
    size_t sz = (bytes + kAlign - 1) & ~(kAlign - 1);
    void* ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return std::aligned_alloc(64, ((bytes + 63) / 64) * 64);
    }
#ifdef MADV_HUGEPAGE
    madvise(ptr, sz, MADV_HUGEPAGE);
#endif
#ifdef DOUARENA_HAS_NUMA
    if (numa_node >= 0 && numa_available() >= 0) {
        numa_tonode_memory(ptr, sz, numa_node);
    }
#else
    (void)numa_node;
#endif
    return ptr;
}

void free_hugepage_aligned(void* ptr, size_t bytes) {
    if (!ptr) return;
    constexpr size_t kAlign = 4096;
    size_t sz = (bytes + kAlign - 1) & ~(kAlign - 1);
    if (munmap(ptr, sz) != 0) {
        std::free(ptr);
    }
}

}  // namespace douarena
