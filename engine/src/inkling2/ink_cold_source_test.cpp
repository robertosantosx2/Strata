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

    // Tensor metadata -> absolute per-expert source range (Q4_K: 256 elems / 144 bytes per block).
    strata::TensorInfo tensor{};
    tensor.name = "blk.0.ffn_gate_exps.weight";
    tensor.shape = {256, 2, 4};
    tensor.type = 12;
    tensor.offset = 128;
    InkColdTensorSlice slice{};
    assert(make_ink_cold_tensor_slice(tensor, 1, 256, 8192, 2, 288, 32, slice, &error));
    assert(slice.span.source_id == 1);
    assert(slice.span.source_off == 256 + 128 + 576);
    assert(slice.span.dst_off == 32);
    assert(slice.span.bytes == 288);
    assert(slice.tensor_payload_bytes == 1152);

    auto bad_tensor = tensor;
    bad_tensor.type = 9999;
    assert(!make_ink_cold_tensor_slice(bad_tensor, 0, 0, 8192, 0, 288, 32, slice, &error));
    assert(error == "invalid tensor payload geometry");
    assert(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 4, 288, 32, slice, &error));
    assert(error == "expert index out of range");
    assert(!make_ink_cold_tensor_slice(tensor, 0, 0, 900, 0, 288, 32, slice, &error));
    assert(error == "tensor payload outside shard");
    assert(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 0, 300, 32, slice, &error));
    assert(error == "expert stride does not partition tensor payload");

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
