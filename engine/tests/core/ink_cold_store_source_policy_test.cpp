#include "ink_cold_store_source_policy.hpp"

#include <cstdio>
#include <cstddef>

using strata::inkling2::make_cold_store_source_policy;

static bool check(bool condition, const char* description) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
    return condition;
}

int main() {
    constexpr size_t MiB = 1ULL << 20;
    constexpr size_t GiB = 1ULL << 30;
    bool ok = true;

    // Native .strata + explicit SSD-only uses native physical-offset ColdStore.
    {
        const auto p = make_cold_store_source_policy(true, true, 0.0, 0, 8 * GiB);
        ok &= check(p.use_native_cold_store, "native SSD-only must use native ColdStore");
        ok &= check(p.preload_cap_bytes == 0, "native SSD-only must not preload experts");
        ok &= check(p.ring_bytes == 512 * MiB, "native SSD-only must reserve a 512 MiB ring");
    }

    // Adapter-backed GGUF/Safetensors never use native physical offsets.
    // Explicit SSD-only intent is retained by setting preload capacity to zero.
    {
        const auto p = make_cold_store_source_policy(false, true, 0.0, 0, 8 * GiB);
        ok &= check(!p.use_native_cold_store, "adapter SSD-only must not use native ColdStore");
        ok &= check(p.preload_cap_bytes == 0, "adapter SSD-only must preserve zero preload");
        ok &= check(p.ring_bytes == 0, "adapter SSD-only must not allocate native ColdStore ring");
    }

    // Adapter-backed formats with a RAM budget continue using adapter reads
    // and may preload within the requested/cgroup-adjusted budget.
    {
        const auto p = make_cold_store_source_policy(false, true, 2.0, 2 * GiB, 8 * GiB);
        ok &= check(!p.use_native_cold_store, "adapter with RAM budget must not use native ColdStore");
        ok &= check(p.preload_cap_bytes == 2 * GiB, "adapter preload must respect RAM budget");
        ok &= check(p.ring_bytes == 0, "adapter path must not allocate native ring");
    }

    // Native format with enough RAM keeps the resident-only path.
    {
        const auto p = make_cold_store_source_policy(true, false, 4.0, 4 * GiB, 2 * GiB);
        ok &= check(!p.use_native_cold_store, "native resident-only must not open ColdStore");
        ok &= check(p.preload_cap_bytes == 4 * GiB, "native resident-only keeps RAM budget");
        ok &= check(p.ring_bytes == 0, "native resident-only has no ring");
    }

    // Native format under a bounded RAM cap reserves a bounded ring.
    {
        const auto p = make_cold_store_source_policy(true, false, 2.0, 2 * GiB, 8 * GiB);
        ok &= check(p.use_native_cold_store, "native RAM-constrained path must use ColdStore");
        ok &= check(p.ring_bytes == 512 * MiB, "native bounded ring must be capped at 512 MiB");
        ok &= check(p.preload_cap_bytes == 2 * GiB - 512 * MiB,
                    "native preload budget must exclude the ring reservation");
    }

    return ok ? 0 : 1;
}
