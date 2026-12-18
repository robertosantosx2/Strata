#include "strata/core/kvarn_qsa_snapshot_prefix.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* label) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
}

int main() {
    KvarnSnapshotExtent snapshot{};
    KvarnPrefixRestorePlan plan{};

    check(kvarn_snapshot_extent(128, 0, snapshot), "derive sink-only snapshot");
    check(snapshot.canonical_tiles == 0 && snapshot.fp16_tail_tokens == 0,
          "sink-only representation");
    check(kvarn_plan_prefix_restore(snapshot, 127, plan) && plan.sink_tokens == 127 &&
          plan.complete_tiles == 0 && plan.partial_source == KvarnPrefixPartialSource::none,
          "prefix inside FP16 sink");
    check(kvarn_plan_prefix_restore(snapshot, 128, plan) && plan.sink_tokens == 128,
          "exact sink boundary");
    check(!kvarn_plan_prefix_restore(snapshot, 129, plan), "cannot restore beyond sink-only snapshot");

    check(kvarn_snapshot_extent(256, 0, snapshot), "derive one-tile snapshot");
    check(snapshot.canonical_tiles == 1 && snapshot.fp16_tail_tokens == 0,
          "one complete canonical tile");
    check(kvarn_plan_prefix_restore(snapshot, 129, plan) &&
          plan.complete_tiles == 0 && plan.partial_tokens == 1 &&
          plan.partial_tile_index == 0 &&
          plan.partial_source == KvarnPrefixPartialSource::compressed_tile,
          "one token into compressed tile decodes to FP16 staging");
    check(kvarn_plan_prefix_restore(snapshot, 255, plan) &&
          plan.partial_tokens == 127 &&
          plan.partial_source == KvarnPrefixPartialSource::compressed_tile,
          "127-token partial compressed tile");
    check(kvarn_plan_prefix_restore(snapshot, 256, plan) &&
          plan.complete_tiles == 1 && plan.partial_tokens == 0 &&
          plan.partial_source == KvarnPrefixPartialSource::none,
          "exact compressed tile boundary");

    check(kvarn_snapshot_extent(260, 0, snapshot), "derive tile plus FP16 tail");
    check(snapshot.canonical_tiles == 1 && snapshot.fp16_tail_tokens == 4,
          "four-token FP16 staging tail");
    check(kvarn_plan_prefix_restore(snapshot, 257, plan) &&
          plan.complete_tiles == 1 && plan.partial_tokens == 1 &&
          plan.partial_source == KvarnPrefixPartialSource::fp16_tail,
          "partial prefix inside FP16 tail");
    check(kvarn_plan_prefix_restore(snapshot, 260, plan) &&
          plan.complete_tiles == 1 && plan.partial_tokens == 4,
          "restore complete FP16 tail");
    check(!kvarn_plan_prefix_restore(snapshot, 261, plan),
          "reject prefix beyond visible snapshot");

    check(kvarn_snapshot_extent(512, 0, snapshot), "derive multi-tile snapshot");
    check(kvarn_plan_prefix_restore(snapshot, 385, plan) &&
          plan.complete_tiles == 2 && plan.partial_tokens == 1 &&
          plan.partial_tile_index == 2 &&
          plan.partial_source == KvarnPrefixPartialSource::compressed_tile,
          "partial lane in third compressed tile");
    check(kvarn_plan_prefix_restore(snapshot, 512, plan) &&
          plan.complete_tiles == 3 && plan.partial_tokens == 0,
          "restore all three compressed tiles");

    check(kvarn_snapshot_extent(512, 256, snapshot), "derive snapshot with rewind horizon");
    check(!kvarn_plan_prefix_restore(snapshot, 255, plan),
          "prefix before retained exact-row frontier is a clean miss");
    check(kvarn_plan_prefix_restore(snapshot, 256, plan),
          "prefix at retained frontier remains eligible");
    check(!kvarn_snapshot_extent(256, 257, snapshot),
          "reject malformed retained lower bound");
    KvarnSnapshotExtent inconsistent{};
    check(kvarn_snapshot_extent(512, 0, inconsistent), "derive consistent extent for corruption test");
    ++inconsistent.canonical_tiles;
    check(!kvarn_plan_prefix_restore(inconsistent, 385, plan),
          "reject inconsistent tile count instead of planning partial restore");

    // Reusing a plan object after a miss must not leak a previous valid plan.
    check(kvarn_snapshot_extent(260, 0, snapshot), "derive snapshot for plan reset");
    check(kvarn_plan_prefix_restore(snapshot, 259, plan) && plan.valid,
          "valid plan before miss");
    check(!kvarn_plan_prefix_restore(snapshot, 261, plan) && !plan.valid &&
          plan.partial_source == KvarnPrefixPartialSource::none,
          "miss clears prior plan state");

    std::printf("kvarn_qsa_snapshot_prefix_test: %d checks passed\n", checks);
    return 0;
}
