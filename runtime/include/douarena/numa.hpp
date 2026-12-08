#pragma once

#include <cstddef>
#include <vector>

namespace douarena {

struct NumaTopology {
    int num_nodes = 1;
    int num_logical_cpus = 1;
    // cpus_per_node[node] = list of logical CPU IDs on that NUMA node,
    // ordered with primary threads (one per physical core) first, SMT siblings after.
    std::vector<std::vector<int>> cpus_per_node;
};

const NumaTopology& get_numa_topology();

// Pins the calling thread to `cpu_id`. Returns true on success.
bool pin_thread_to_cpu(int cpu_id);

// Distributes `num_workers` evenly across NUMA nodes.
std::vector<int> build_worker_cpu_map(int num_workers, bool use_smt);

// Allocates `bytes` aligned to page size with MADV_HUGEPAGE and optional NUMA binding.
void* alloc_hugepage_aligned(size_t bytes, int numa_node = -1);
void free_hugepage_aligned(void* ptr, size_t bytes);

}  // namespace douarena
