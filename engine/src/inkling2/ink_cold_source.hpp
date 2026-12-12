// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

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
    std::array<uint8_t, 32> header{}; // canonical GgufExpertHeader; source spans begin after this header
    std::array<InkColdSourceSpan, 3> spans{};
    size_t body_bytes = 0;
};

struct InkColdTensorSlice {
    InkColdSourceSpan span{};
    size_t tensor_payload_bytes = 0;
};

inline bool ink_cold_source_range_fits(uint64_t off, size_t bytes, uint64_t limit) noexcept;

// Derive one expert's contiguous byte slice from GGUF tensor metadata. GGUF stores
// dimension 0 fastest; the final dimension is the expert axis, so the stride is
// derived from the validated payload and expert count rather than caller input.
inline bool make_ink_cold_tensor_slice(
    const strata::TensorInfo& tensor,
    uint32_t source_id,
    uint64_t data_start,
    uint64_t file_size,
    size_t expert_index,
    size_t expected_experts,
    size_t dst_off,
    InkColdTensorSlice& out,
    std::string* error = nullptr) {
    auto fail = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    const uint64_t payload = strata::tensor_payload_bytes(tensor);
    if (payload == 0 || payload > (std::numeric_limits<size_t>::max)())
        return fail("invalid tensor payload geometry");
    if (expected_experts == 0 || tensor.shape.empty() ||
        tensor.shape.back() != expected_experts ||
        payload % expected_experts != 0)
        return fail("expert axis/count does not partition tensor payload");
    const uint64_t stride64 = payload / expected_experts;
    if (stride64 == 0 || stride64 > (std::numeric_limits<size_t>::max)())
        return fail("invalid per-expert tensor stride");
    const size_t expert_stride = static_cast<size_t>(stride64);
    if (expert_index >= expected_experts) return fail("expert index out of range");
    if (tensor.offset > (std::numeric_limits<uint64_t>::max)() - data_start)
        return fail("tensor absolute offset overflow");
    const uint64_t tensor_abs = data_start + tensor.offset;
    if (expert_index > (std::numeric_limits<uint64_t>::max)() / expert_stride)
        return fail("expert source offset overflow");
    const uint64_t relative = static_cast<uint64_t>(expert_index) * expert_stride;
    if (relative > (std::numeric_limits<uint64_t>::max)() - tensor_abs)
        return fail("expert source offset overflow");
    const uint64_t absolute = tensor_abs + relative;
    if (!ink_cold_source_range_fits(tensor_abs, static_cast<size_t>(payload), file_size) ||
        !ink_cold_source_range_fits(absolute, expert_stride, file_size))
        return fail("tensor payload outside shard");
    out.span = {source_id, absolute, dst_off, expert_stride};
    out.tensor_payload_bytes = static_cast<size_t>(payload);
    if (error) error->clear();
    return true;
}

inline bool ink_cold_source_range_fits(uint64_t off, size_t bytes, uint64_t limit) noexcept {
    return off <= limit && static_cast<uint64_t>(bytes) <= limit - off;
}

// Model-aware overload: resolve and verify the owning shard from GgufModel itself.
// This prevents callers from pairing a TensorInfo with the wrong shard's data_start/file_size.
inline bool make_ink_cold_tensor_slice(
    const strata::GgufModel& model,
    const strata::TensorInfo& tensor,
    size_t expert_index,
    size_t expected_experts,
    size_t dst_off,
    InkColdTensorSlice& out,
    std::string* error = nullptr) {
    auto fail = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    size_t shard_index = 0;
    const strata::TensorInfo* owned = model.find(tensor.name, &shard_index);
    if (owned != &tensor) return fail("tensor does not belong to GGUF model");
    if (shard_index > static_cast<size_t>((std::numeric_limits<uint32_t>::max)()))
        return fail("GGUF shard index exceeds source id range");
    const auto& shard = model.shard(shard_index);
    if (!model.in_bounds(tensor, shard_index))
        return fail("GGUF tensor is outside its owning shard");
    return make_ink_cold_tensor_slice(tensor, static_cast<uint32_t>(shard_index),
                                      shard.data_start(), shard.file_size(), expert_index,
                                      expected_experts, dst_off, out, error);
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
        if (a.source_id > static_cast<uint32_t>((std::numeric_limits<int>::max)()) ||
            a.source_id >= source_sizes.size()) return fail("source id out of range");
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

// Assemble source slices into the exact GGUF_RAW body layout emitted by
// InkGgufLoader::read_expert_body(): 32-byte header, gate/up payload, 32-byte
// aligned down offset, then down payload and tail padding.
inline bool make_ink_cold_gguf_raw_desc(
    const InkColdTensorSlice& gate_or_fused,
    const InkColdTensorSlice* up,
    const InkColdTensorSlice& down,
    bool fused_gu,
    size_t dn_offset,
    size_t body_bytes,
    const std::vector<uint64_t>& source_sizes,
    InkColdSourceDesc& out,
    std::string* error = nullptr) {
    auto fail = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    constexpr size_t header_bytes = 32;
    if (body_bytes < header_bytes || gate_or_fused.span.bytes == 0 || down.span.bytes == 0)
        return fail("empty GGUF_RAW projection");
    if (fused_gu != (up == nullptr))
        return fail("fused gate/up slice mismatch");
    if (gate_or_fused.span.dst_off != header_bytes)
        return fail("gate/up destination must follow GGUF_RAW header");

    const size_t gu_end = gate_or_fused.span.bytes > (std::numeric_limits<size_t>::max)() - header_bytes
        ? 0 : header_bytes + gate_or_fused.span.bytes;
    if (gu_end == 0) return fail("gate/up destination overflow");
    size_t gu_total = gate_or_fused.span.bytes;
    if (up) {
        if (up->span.bytes == 0 || up->span.dst_off != gu_end)
            return fail("up destination is not contiguous after gate");
        if (up->span.bytes > (std::numeric_limits<size_t>::max)() - gu_total)
            return fail("gate/up size overflow");
        gu_total += up->span.bytes;
    }
    if (gu_total > (std::numeric_limits<size_t>::max)() - header_bytes)
        return fail("gate/up destination overflow");
    if (gu_total > (std::numeric_limits<size_t>::max)() - header_bytes - 31u)
        return fail("down offset alignment overflow");
    const size_t expected_dn_offset = (header_bytes + gu_total + 31u) & ~size_t(31u);
    if (dn_offset != expected_dn_offset)
        return fail("down offset does not match canonical GGUF_RAW alignment");
    if (down.span.dst_off != dn_offset)
        return fail("down slice destination mismatch");
    if (dn_offset > (std::numeric_limits<size_t>::max)() - 31u ||
        down.span.bytes > (std::numeric_limits<size_t>::max)() - dn_offset - 31u)
        return fail("GGUF_RAW body size overflow");
    const size_t expected_body_bytes = (dn_offset + down.span.bytes + 31u) & ~size_t(31u);
    if (body_bytes != expected_body_bytes)
        return fail("body size does not match canonical GGUF_RAW tail alignment");

    InkColdSourceDesc candidate{};
    candidate.body_bytes = body_bytes;
    candidate.spans[0] = gate_or_fused.span;
    if (up) candidate.spans[1] = up->span;
    candidate.spans[2] = down.span;
    if (!validate_ink_cold_source_desc(candidate, source_sizes, error)) return false;
    out = candidate;
    return true;
}

} // namespace ink2
