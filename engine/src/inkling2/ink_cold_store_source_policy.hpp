#pragma once

#include <algorithm>
#include <cstddef>

namespace strata::inkling2 {

struct ColdStoreSourcePolicy {
    bool use_native_cold_store = false;
    size_t preload_cap_bytes = 0;
    size_t ring_bytes = 0;
};

// Native ColdStore descriptors are physical Section 4 offsets. Adapter-backed
// models must stay on read_expert_body(), even when SSD-only intent is explicit.
inline ColdStoreSourcePolicy make_cold_store_source_policy(
    bool native_strata,
    bool ssd_experts,
    double ram_experts_gb,
    size_t ram_cap_bytes,
    size_t total_expert_bytes) {
    constexpr size_t MiB = 1ULL << 20;
    constexpr size_t GiB = 1ULL << 30;

    ColdStoreSourcePolicy policy;
    policy.use_native_cold_store =
        native_strata && (ssd_experts || ram_cap_bytes < total_expert_bytes);
    policy.preload_cap_bytes = ram_cap_bytes;

    if (policy.use_native_cold_store) {
        if (ssd_experts && ram_experts_gb <= 0.0) {
            policy.preload_cap_bytes = 0;
            policy.ring_bytes = 512 * MiB;
        } else if (ram_cap_bytes == 0) {
            policy.preload_cap_bytes = 0;
            policy.ring_bytes = 256 * MiB;
        } else {
            policy.ring_bytes = std::min<size_t>(
                512 * MiB, std::max<size_t>(128 * MiB, ram_cap_bytes / 4));
            policy.preload_cap_bytes =
                ram_cap_bytes > policy.ring_bytes ? ram_cap_bytes - policy.ring_bytes : 0;
        }
    } else if (!native_strata && ssd_experts && ram_experts_gb <= 0.0) {
        // Preserve adapter-backed SSD-only intent without using native offsets.
        policy.preload_cap_bytes = 0;
    }

    (void)GiB;
    return policy;
}

}  // namespace strata::inkling2
