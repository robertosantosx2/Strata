// SPDX-License-Identifier: Apache-2.0
#include "strata/core/kvarn_qsa_residency.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::core;

static void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
template <typename F> static void require_throws(F fn, const std::string& message) {
    bool threw = false;
    try { fn(); } catch (const std::exception&) { threw = true; }
    require(threw, message);
}

int main() {
    try {
        KvarnQsaResidencyModel model;
        const std::vector<std::uint8_t> encoded_v1{1, 2, 3, 4};
        const std::vector<std::uint8_t> encoded_v2{5, 6, 7, 8};
        const std::vector<std::uint8_t> lane_a{10, 11, 12};
        const std::vector<std::uint8_t> lane_b{20, 21, 22};

        require_throws([&] { (void)model.read(0, 0); }, "unpublished tile cannot be read");
        require(model.publish(0, encoded_v1), "first publication succeeds");
        require(model.generation(0) == 1, "first generation is one");
        require(model.refill(0, 0, 1, lane_a), "first lane refill succeeds");
        require(model.refill(0, 31, 1, lane_b), "last lane refill succeeds");
        require(model.read(0, 0) == lane_a && model.read(0, 31) == lane_b,
                "resident lanes read at current generation");
        require(model.resident_pages(0) == 2, "two pages resident");

        require(!model.publish(0, encoded_v2, false), "failed encode is rejected");
        require(model.generation(0) == 1 && model.canonical_record(0) == encoded_v1,
                "failed encode preserves canonical generation and bytes");
        require(model.read(0, 0) == lane_a, "old resident remains readable after failed encode");

        // A refill that completes after a newer publication must not be tagged
        // with the newer generation: its decode used the old canonical bytes.
        require(model.publish(0, encoded_v2), "second publication succeeds");
        require(model.generation(0) == 2 && model.canonical_record(0) == encoded_v2,
                "new canonical generation is visible");
        require(!model.is_current(0, 0) && !model.is_current(0, 31),
                "old resident lanes become stale");
        require(!model.refill(0, 7, 1, lane_a), "late stale refill is discarded");
        require(!model.is_current(0, 7), "stale refill did not become resident");
        require_throws([&] { (void)model.read(0, 0); }, "stale page cannot be read");
        require_throws([&] { (void)model.read(0, 31); }, "second stale page cannot be read");

        require(model.refill(0, 0, 2, lane_b), "selected current-generation lane refills");
        require(model.read(0, 0) == lane_b, "selected lane is readable");
        require_throws([&] { (void)model.read(0, 31); },
                       "unselected stale lane remains unreadable");

        model.evict(0, 0);
        require_throws([&] { (void)model.read(0, 0); }, "evicted page is absent");
        require(model.canonical_record(0) == encoded_v2, "eviction preserves canonical record");
        require(model.refill(0, 0, 2, lane_b), "evicted page refills at current generation");
        require(model.read(0, 0) == lane_b, "evicted page refills identically");

        require_throws([&] { (void)model.refill(0, 32, 2, lane_a); },
                       "page index 32 is outside one KVarN tile");
        require_throws([&] { (void)model.publish(1, {}); }, "empty canonical record rejected");
        require(model.publish(1, encoded_v1), "second tile publication succeeds");
        require(model.generation(1) == 1 && model.generation(0) == 2,
                "tile generations are independent");
        require(model.resident_pages(1) == 0, "new tile has no resident pages");

        model.invalidate_all();
        require(model.resident_pages(0) == 0 && model.resident_pages(1) == 0,
                "restore invalidates all resident pages");
        require(model.canonical_record(0) == encoded_v2,
                "restore invalidation preserves canonical storage");

        std::cout << "KVarN QSA residency coherence: PASS\n"
                  << "tile0_generation=" << model.generation(0) << "\n"
                  << "tile0_resident_pages=" << model.resident_pages(0) << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "KVarN QSA residency coherence: FAIL: " << error.what() << "\n";
        return 1;
    }
}
