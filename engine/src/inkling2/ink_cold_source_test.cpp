// SPDX-License-Identifier: MIT
#include "ink_cold_source.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s", __LINE__, #expr); std::fputc(10, stderr); return 1; \
} } while (0)

int main() {
    using namespace ink2;
    const std::vector<uint64_t> shards{4096, 8192};
    std::string error;

    // Tensor metadata -> absolute per-expert source range (Q4_K: 256 elems / 144 bytes per block).
    strata::TensorInfo tensor{};
    tensor.name = "blk.0.ffn_gate_exps.weight";
    tensor.shape = {256, 2, 4};
    tensor.type = 12;
    tensor.offset = 128;
    InkColdTensorSlice slice{};
    CHECK(make_ink_cold_tensor_slice(tensor, 1, 256, 8192, 2, 4, 288, 32, slice, &error));
    CHECK(slice.span.source_id == 1);
    CHECK(slice.span.source_off == 256 + 128 + 576);
    CHECK(slice.span.dst_off == 32);
    CHECK(slice.span.bytes == 288);
    CHECK(slice.tensor_payload_bytes == 1152);

    auto bad_tensor = tensor;
    bad_tensor.type = 9999;
    CHECK(!make_ink_cold_tensor_slice(bad_tensor, 0, 0, 8192, 0, 4, 288, 32, slice, &error));
    CHECK(error == "invalid tensor payload geometry");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 4, 4, 288, 32, slice, &error));
    CHECK(error == "expert index out of range");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 900, 0, 4, 288, 32, slice, &error));
    CHECK(error == "tensor payload outside shard");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 0, 4, 300, 32, slice, &error));
    CHECK(error == "expert stride/count does not partition tensor payload");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 0, 8, 144, 32, slice, &error));
    CHECK(error == "expert stride/count does not partition tensor payload");

    // Separate gate/up/down spans across two shards; header bytes are reserved at [0,32).
    InkColdSourceDesc separate{};
    separate.body_bytes = 256;
    separate.spans[0] = {0, 512, 32, 64};
    separate.spans[1] = {1, 1024, 96, 64};
    separate.spans[2] = {1, 4096, 160, 96};
    CHECK(validate_ink_cold_source_desc(separate, shards, &error));
    CHECK(error.empty());

    // Fused gate+up: span 1 intentionally empty, down remains independently readable.
    InkColdSourceDesc fused{};
    fused.body_bytes = 256;
    fused.spans[0] = {0, 512, 32, 128};
    fused.spans[2] = {1, 4096, 160, 96};
    CHECK(validate_ink_cold_source_desc(fused, shards, &error));

    // Assemble the loader's exact GGUF_RAW layout from already-derived tensor slices.
    InkColdTensorSlice gate_slice{{0, 512, 32, 64}, 256};
    InkColdTensorSlice up_slice{{1, 1024, 96, 64}, 256};
    InkColdTensorSlice down_slice{{1, 4096, 160, 96}, 384};
    InkColdSourceDesc assembled{};
    CHECK(make_ink_cold_gguf_raw_desc(gate_slice, &up_slice, down_slice, false, 160, 256,
                                      shards, assembled, &error));
    CHECK(assembled.spans[0].dst_off == 32 && assembled.spans[1].dst_off == 96);
    CHECK(assembled.spans[2].dst_off == 160);

    InkColdTensorSlice fused_slice{{0, 512, 32, 128}, 512};
    down_slice.span.dst_off = 160;
    CHECK(make_ink_cold_gguf_raw_desc(fused_slice, nullptr, down_slice, true, 160, 256,
                                      shards, assembled, &error));
    CHECK(assembled.spans[0].bytes == 128 && assembled.spans[1].bytes == 0);
    CHECK(assembled.spans[2].dst_off == 160);
    CHECK(!make_ink_cold_gguf_raw_desc(fused_slice, nullptr, down_slice, true, 224, 320,
                                       shards, assembled, &error));
    CHECK(error == "down offset does not match canonical GGUF_RAW alignment");
    CHECK(!make_ink_cold_gguf_raw_desc(fused_slice, nullptr, down_slice, true, 160, 288,
                                       shards, assembled, &error));
    CHECK(error == "body size does not match canonical GGUF_RAW tail alignment");
    CHECK(!make_ink_cold_gguf_raw_desc(gate_slice, nullptr, down_slice, false, 224, 320,
                                       shards, assembled, &error));
    CHECK(error == "fused gate/up slice mismatch");

    auto invalid = separate;
    invalid.spans[2].source_id = 2;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "source id out of range");

    invalid = separate;
    invalid.spans[1].source_off = 8190;
    invalid.spans[1].bytes = 8;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "source range out of bounds");

    invalid = separate;
    invalid.spans[1].dst_off = 80;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "overlapping destination ranges");

    invalid = separate;
    invalid.spans[1].source_id = 0;
    invalid.spans[1].source_off = 540;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "overlapping source ranges");

    invalid = separate;
    invalid.spans[0].source_off = std::numeric_limits<uint64_t>::max() - 3;
    invalid.spans[0].bytes = 16;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "source range out of bounds");

    invalid = separate;
    invalid.body_bytes = 100;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "destination range out of bounds");

    invalid = {};
    invalid.body_bytes = 256;
    CHECK(!validate_ink_cold_source_desc(invalid, shards, &error));
    CHECK(error == "descriptor has no payload spans");
    return 0;
}
