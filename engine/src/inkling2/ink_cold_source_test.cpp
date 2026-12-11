// SPDX-License-Identifier: MIT
#include "ink_cold_source.hpp"

#include <cassert>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

int main() {
    using namespace ink2;
    const std::vector<uint64_t> shards{4096, 8192};

    // Separate gate/up/down spans across two shards; header bytes are reserved at [0,32).
    InkColdSourceDesc separate{};
    separate.body_bytes = 256;
    separate.spans[0] = {0, 512, 32, 64};
    separate.spans[1] = {1, 1024, 96, 64};
    separate.spans[2] = {1, 4096, 160, 96};
    std::string error;
    assert(validate_ink_cold_source_desc(separate, shards, &error));
    assert(error.empty());

    // Fused gate+up: span 1 intentionally empty, down remains independently readable.
    InkColdSourceDesc fused{};
    fused.body_bytes = 256;
    fused.spans[0] = {0, 512, 32, 128};
    fused.spans[2] = {1, 4096, 160, 96};
    assert(validate_ink_cold_source_desc(fused, shards, &error));

    auto invalid = separate;
    invalid.spans[2].source_id = 2;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "source id out of range");

    invalid = separate;
    invalid.spans[1].source_off = 8190;
    invalid.spans[1].bytes = 8;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "source range out of bounds");

    invalid = separate;
    invalid.spans[1].dst_off = 80;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "overlapping destination ranges");

    invalid = separate;
    invalid.spans[1].source_id = 0;
    invalid.spans[1].source_off = 540;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "overlapping source ranges");

    invalid = separate;
    invalid.spans[0].source_off = std::numeric_limits<uint64_t>::max() - 3;
    invalid.spans[0].bytes = 16;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "source range out of bounds");

    invalid = separate;
    invalid.body_bytes = 100;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "destination range out of bounds");

    invalid = {};
    invalid.body_bytes = 256;
    assert(!validate_ink_cold_source_desc(invalid, shards, &error));
    assert(error == "descriptor has no payload spans");
    return 0;
}
