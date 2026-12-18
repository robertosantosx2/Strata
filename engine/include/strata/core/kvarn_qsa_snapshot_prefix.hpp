#pragma once

// Host-only KVarN snapshot-prefix restore planner.
// This describes safe reconstruction boundaries; it is not the production
// snapshot adapter, packed-record decoder, or CUDA residency implementation.

#include <cstdint>
#include <limits>

namespace strata::core {

inline constexpr std::uint64_t kKvarnSnapshotSinkTokens = 128;
inline constexpr std::uint64_t kKvarnSnapshotTileTokens = 128;

struct KvarnSnapshotExtent {
    std::uint64_t visible_tokens = 0;
    std::uint64_t retained_lower_bound = 0;
    std::uint64_t canonical_tiles = 0;
    std::uint32_t fp16_tail_tokens = 0;
};

enum class KvarnPrefixPartialSource : std::uint8_t {
    none,
    compressed_tile,
    fp16_tail,
};

struct KvarnPrefixRestorePlan {
    std::uint64_t requested_tokens = 0;
    std::uint64_t sink_tokens = 0;
    std::uint64_t complete_tiles = 0;
    std::uint64_t partial_tile_index = 0;
    std::uint32_t partial_tokens = 0;
    KvarnPrefixPartialSource partial_source = KvarnPrefixPartialSource::none;
    bool valid = false;
};

// Derive the canonical representation from the visible sequence extent.
inline bool kvarn_snapshot_extent(std::uint64_t visible,
                                  std::uint64_t retained_lower_bound,
                                  KvarnSnapshotExtent& out) noexcept {
    if (retained_lower_bound > visible) return false;
    const std::uint64_t compressed = visible > kKvarnSnapshotSinkTokens
        ? visible - kKvarnSnapshotSinkTokens : 0;
    out = {visible, retained_lower_bound,
           compressed / kKvarnSnapshotTileTokens,
           static_cast<std::uint32_t>(compressed % kKvarnSnapshotTileTokens)};
    return true;
}

// Plan a prefix restore without ever truncating packed bytes. A prefix ending
// inside a sealed compressed tile must decode that tile's selected prefix to
// FP16 staging. A prefix ending in the live FP16 tail copies from that tail.
// Requests outside the snapshot or rewind horizon are clean cache misses.
inline bool kvarn_plan_prefix_restore(const KvarnSnapshotExtent& snapshot,
                                      std::uint64_t requested_tokens,
                                      KvarnPrefixRestorePlan& out) noexcept {
    KvarnPrefixRestorePlan plan{};
    plan.requested_tokens = requested_tokens;
    const std::uint64_t compressed_visible = snapshot.visible_tokens > kKvarnSnapshotSinkTokens
        ? snapshot.visible_tokens - kKvarnSnapshotSinkTokens : 0;
    if (snapshot.retained_lower_bound > snapshot.visible_tokens ||
        snapshot.canonical_tiles != compressed_visible / kKvarnSnapshotTileTokens ||
        snapshot.fp16_tail_tokens != compressed_visible % kKvarnSnapshotTileTokens ||
        requested_tokens < snapshot.retained_lower_bound ||
        requested_tokens > snapshot.visible_tokens) {
        out = plan;
        return false;
    }

    plan.sink_tokens = requested_tokens < kKvarnSnapshotSinkTokens
        ? requested_tokens : kKvarnSnapshotSinkTokens;
    if (requested_tokens <= kKvarnSnapshotSinkTokens) {
        plan.valid = true;
        out = plan;
        return true;
    }

    const std::uint64_t compressed_prefix = requested_tokens - kKvarnSnapshotSinkTokens;
    const std::uint64_t full_tiles = compressed_prefix / kKvarnSnapshotTileTokens;
    const std::uint32_t partial = static_cast<std::uint32_t>(
        compressed_prefix % kKvarnSnapshotTileTokens);
    if (full_tiles > snapshot.canonical_tiles) {
        out = plan;
        return false;
    }

    plan.complete_tiles = full_tiles;
    plan.partial_tokens = partial;
    if (partial) {
        if (full_tiles < snapshot.canonical_tiles) {
            // The requested prefix ends inside a complete compressed tile.
            plan.partial_tile_index = full_tiles;
            plan.partial_source = KvarnPrefixPartialSource::compressed_tile;
        } else if (full_tiles == snapshot.canonical_tiles &&
                   partial <= snapshot.fp16_tail_tokens) {
            // The requested prefix ends inside the snapshot's FP16 staging tail.
            plan.partial_tile_index = full_tiles;
            plan.partial_source = KvarnPrefixPartialSource::fp16_tail;
        } else {
            out = KvarnPrefixRestorePlan{};
            return false;
        }
    }

    plan.valid = true;
    out = plan;
    return true;
}

} // namespace strata::core
