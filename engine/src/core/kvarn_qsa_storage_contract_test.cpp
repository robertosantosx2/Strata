#include "strata/core/kvarn_qsa_storage_contract.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>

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
    const auto sink = kvarn_storage_extent(128, 0);
    check(sink.canonical_tiles == 0 && sink.fp16_tail_tokens == 0, "128-token FP16 sink");
    const auto first_tail = kvarn_storage_extent(132, 0);
    check(first_tail.canonical_tiles == 0 && first_tail.fp16_tail_tokens == 4, "first QSA page is FP16 staging");
    const auto full_tile = kvarn_storage_extent(256, 0);
    check(full_tile.canonical_tiles == 1 && full_tile.fp16_tail_tokens == 0, "full 128-token canonical tile");
    const auto tile_and_tail = kvarn_storage_extent(260, 0);
    check(tile_and_tail.canonical_tiles == 1 && tile_and_tail.fp16_tail_tokens == 4, "tile plus partial FP16 tail");

    KvarnStorageLedger ledger(2, 128);
    KvarnStorageLedger::Append append;
    check(ledger.begin_append(132, append), "begin tile-crossing append");
    check(append.prepare_layer(0, 260), "prepare layer zero privately");
    check(!append.commit(132), "all layers must prepare before publication");
    check(ledger.layer(0)->visible_tokens == 128 && ledger.layer(0)->canonical_tiles == 0,
          "failed publication leaves layer zero unchanged");
    check(append.prepare_layer(1, 260), "prepare layer one privately");
    check(append.commit(132), "publish full tile and accepted tail");
    for (std::size_t i = 0; i < ledger.layer_count(); ++i) {
        check(ledger.layer(i)->visible_tokens == 260, "visible extent advances atomically");
        check(ledger.layer(i)->canonical_tiles == 1, "canonical tile count advances");
        check(ledger.layer(i)->fp16_tail_tokens == 4, "partial tile remains FP16 tail");
        check(ledger.layer(i)->generation == 1, "generation advances once");
    }

    KvarnStorageLedger::Append winner, stale;
    check(ledger.begin_append(8, winner) && ledger.begin_append(8, stale), "begin competing appends");
    for (std::size_t i = 0; i < ledger.layer_count(); ++i) {
        check(winner.prepare_layer(i, 268), "prepare winner");
        check(stale.prepare_layer(i, 268), "prepare stale");
    }
    check(winner.commit(8), "winner commits");
    check(!stale.commit(8), "stale generation is rejected");

    KvarnStorageLedger::Append aborted;
    check(ledger.begin_append(4, aborted), "begin abort");
    aborted.abort();
    check(!aborted.active(), "abort retires transaction");
    check(ledger.layer(0)->visible_tokens == 268 && ledger.layer(1)->visible_tokens == 268,
          "abort preserves visible extent");

    KvarnStorageLedger overflow(1, std::numeric_limits<std::uint64_t>::max() - 2);
    KvarnStorageLedger::Append impossible;
    check(!overflow.begin_append(4, impossible), "reject token extent overflow");

    std::printf("kvarn_qsa_storage_contract_test: %d checks passed\n", checks);
    return 0;
}
