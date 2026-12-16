#include "strata/core/kvarn_qsa_contract.hpp"

#include <cstdio>
#include <cstdlib>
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
    KvarnQsaPageAddress page{};
    check(kvarn_qsa_page_address(0, page) && page.region == KvarnPageRegion::sink &&
          page.token_offset == 0, "first sink page");
    check(kvarn_qsa_page_address(31, page) && page.region == KvarnPageRegion::sink &&
          page.token_offset == 124, "last sink page");
    check(kvarn_qsa_page_address(32, page) && page.region == KvarnPageRegion::tile &&
          page.tile_id == 0 && page.lane == 0 && page.token_offset == 0, "first compressed lane");
    check(kvarn_qsa_page_address(63, page) && page.tile_id == 0 && page.lane == 31 &&
          page.token_offset == 124, "last lane in tile");
    check(kvarn_qsa_page_address(64, page) && page.tile_id == 1 && page.lane == 0,
          "first lane in next tile");
    check(kvarn_qsa_page_address(std::numeric_limits<uint64_t>::max(), page),
          "large page indices do not overflow lane mapping");

    KvarnSequenceLedger ledger(3, 100);
    KvarnSequenceLedger::Append append;
    check(ledger.begin_append(128, append), "begin append");
    check(append.prepare_layer(0, 228), "prepare layer zero");
    check(append.prepare_layer(1, 228), "prepare layer one");
    check(!append.commit(96), "partial layer preparation cannot publish");
    for (size_t i = 0; i < ledger.layer_count(); ++i)
        check(ledger.layer(i)->visible_tokens == 100 && ledger.layer(i)->generation == 0,
              "failed commit leaves every layer unchanged");
    check(append.prepare_layer(2, 228), "prepare final layer");
    check(append.commit(96), "publish accepted prefix");
    for (size_t i = 0; i < ledger.layer_count(); ++i)
        check(ledger.layer(i)->visible_tokens == 196 && ledger.layer(i)->generation == 1,
              "accepted prefix published consistently");

    KvarnSequenceLedger::Append first, stale;
    check(ledger.begin_append(8, first) && ledger.begin_append(8, stale), "begin competing appends");
    for (size_t i = 0; i < ledger.layer_count(); ++i) {
        check(first.prepare_layer(i, 204), "prepare winning append");
        check(stale.prepare_layer(i, 204), "prepare stale append");
    }
    check(first.commit(8), "winning append commits");
    check(!stale.commit(8), "stale generation is rejected");
    for (size_t i = 0; i < ledger.layer_count(); ++i)
        check(ledger.layer(i)->visible_tokens == 204 && ledger.layer(i)->generation == 2,
              "stale append cannot alter committed state");

    KvarnSequenceLedger::Append aborted;
    check(ledger.begin_append(4, aborted), "begin abort case");
    aborted.abort();
    check(!aborted.active(), "abort retires transaction");
    for (size_t i = 0; i < ledger.layer_count(); ++i)
        check(ledger.layer(i)->visible_tokens == 204 && ledger.layer(i)->generation == 2,
              "abort leaves visible state unchanged");

    std::printf("kvarn_qsa_contract_test: %d checks passed\n", checks);
    return 0;
}
