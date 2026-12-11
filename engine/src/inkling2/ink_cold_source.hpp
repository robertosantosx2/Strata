// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ink2 {

// A byte range in an immutable source (GGUF shard index + absolute file offset)
// and its destination range in the canonical GGUF_RAW expert body.
struct InkColdSourceSpan {
    uint32_t source_id = 0;
    uint64_t source_off = 0;
    size_t dst_off = 0;
    size_t bytes = 0;
};

// Three independently sourced projections. A fused gate+up tensor is represented
// by spans[0] covering the fused bytes and an empty spans[1]; down remains spans[2].
struct InkColdSourceDesc {
    std::array<InkColdSourceSpan, 3> spans{};
    size_t body_bytes = 0;
};

inline bool ink_cold_source_range_fits(uint64_t off, size_t bytes, uint64_t limit) noexcept {
    return off <= limit && static_cast<uint64_t>(bytes) <= limit - off;
}

// Validate before publishing a descriptor to an asynchronous reader. Source sizes
// are per-shard file sizes; destination gaps are allowed for the GGUF_RAW header
// and alignment padding, but non-empty destination ranges must be disjoint.
inline bool validate_ink_cold_source_desc(
    const InkColdSourceDesc& desc,
    const std::vector<uint64_t>& source_sizes,
    std::string* error = nullptr) {
    auto fail = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    if (desc.body_bytes == 0) return fail("empty expert body");
    if (source_sizes.empty()) return fail("no source shards");

    bool any = false;
    for (size_t i = 0; i < desc.spans.size(); ++i) {
        const auto& a = desc.spans[i];
        if (a.bytes == 0) continue;
        any = true;
        if (a.source_id >= source_sizes.size()) return fail("source id out of range");
        if (!ink_cold_source_range_fits(a.source_off, a.bytes, source_sizes[a.source_id]))
            return fail("source range out of bounds");
        if (a.dst_off > desc.body_bytes || a.bytes > desc.body_bytes - a.dst_off)
            return fail("destination range out of bounds");

        for (size_t j = 0; j < i; ++j) {
            const auto& b = desc.spans[j];
            if (b.bytes == 0) continue;
            const size_t a_end = a.dst_off + a.bytes;
            const size_t b_end = b.dst_off + b.bytes;
            if (a.dst_off < b_end && b.dst_off < a_end)
                return fail("overlapping destination ranges");
            if (a.source_id == b.source_id) {
                const uint64_t a_src_end = a.source_off + static_cast<uint64_t>(a.bytes);
                const uint64_t b_src_end = b.source_off + static_cast<uint64_t>(b.bytes);
                if (a.source_off < b_src_end && b.source_off < a_src_end)
                    return fail("overlapping source ranges");
            }
        }
    }
    if (!any) return fail("descriptor has no payload spans");
    if (error) error->clear();
    return true;
}

} // namespace ink2
