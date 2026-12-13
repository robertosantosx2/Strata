// Host-testable submission protocol shared by Verifier::fetch_dma and its fault-injection test.
#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::core {
template <typename Submit, typename Publish, typename Success>
Success submit_expert_copies(uint8_t* stage, const unsigned long long* dst2,
                             const uint8_t* const* src, int n, size_t bytes,
                             Success success, Submit&& submit, Publish&& publish) {
    for (int i = 0; i < n; ++i) {
        uint8_t* dst = (dst2 != nullptr && dst2[i] != 0)
            ? reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst2[i]))
            : stage + static_cast<size_t>(i) * bytes;
        const Success result = submit(dst, src[i], bytes);
        if (result != success) return result;
    }
    publish();
    return success;
}
} // namespace strata::core
