#include "ink_cold_store_source_policy.hpp"

#include <cassert>
#include <cstddef>

using strata::inkling2::make_cold_store_source_policy;

int main() {
    constexpr size_t MiB = 1ULL << 20;
    constexpr size_t GiB = 1ULL << 30;

    // Native .strata + explicit SSD-only uses native physical-offset ColdStore.
    {
        const auto p = make_cold_store_source_policy(true, true, 0.0, 0, 8 * GiB);
        assert(p.use_native_cold_store);
        assert(p.preload_cap_bytes == 0);
        assert(p.ring_bytes == 512 * MiB);
    }

    // Adapter-backed GGUF/Safetensors never use native physical offsets.
    // Explicit SSD-only intent is retained by setting preload capacity to zero.
    {
        const auto p = make_cold_store_source_policy(false, true, 0.0, 0, 8 * GiB);
        assert(!p.use_native_cold_store);
        assert(p.preload_cap_bytes == 0);
        assert(p.ring_bytes == 0);
    }

    // Adapter-backed formats with a RAM budget continue using adapter reads
    // and may preload within the requested/cgroup-adjusted budget.
    {
        const auto p = make_cold_store_source_policy(false, true, 2.0, 2 * GiB, 8 * GiB);
        assert(!p.use_native_cold_store);
        assert(p.preload_cap_bytes == 2 * GiB);
        assert(p.ring_bytes == 0);
    }

    // Native format with enough RAM keeps the resident-only path.
    {
        const auto p = make_cold_store_source_policy(true, false, 4.0, 4 * GiB, 2 * GiB);
        assert(!p.use_native_cold_store);
        assert(p.preload_cap_bytes == 4 * GiB);
        assert(p.ring_bytes == 0);
    }

    // Native format under a bounded RAM cap reserves a bounded ring.
    {
        const auto p = make_cold_store_source_policy(true, false, 2.0, 2 * GiB, 8 * GiB);
        assert(p.use_native_cold_store);
        assert(p.ring_bytes == 512 * MiB);
        assert(p.preload_cap_bytes == 2 * GiB - 512 * MiB);
    }

    return 0;
}
