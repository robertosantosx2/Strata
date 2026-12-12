// SPDX-License-Identifier: MIT
#include "ink_gguf_cold_store.hpp"

#include <cstdint>
#include <array>
#include <chrono>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    CHECK(make_ink_cold_tensor_slice(tensor, 1, 256, 8192, 2, 4, 32, slice, &error));
    CHECK(slice.span.source_id == 1);
    CHECK(slice.span.source_off == 256 + 128 + 576);
    CHECK(slice.span.dst_off == 32);
    CHECK(slice.span.bytes == 288);
    CHECK(slice.tensor_payload_bytes == 1152);

    auto bad_tensor = tensor;
    bad_tensor.type = 9999;
    CHECK(!make_ink_cold_tensor_slice(bad_tensor, 0, 0, 8192, 0, 4, 32, slice, &error));
    CHECK(error == "invalid tensor payload geometry");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 4, 4, 32, slice, &error));
    CHECK(error == "expert index out of range");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 900, 0, 4, 32, slice, &error));
    CHECK(error == "tensor payload outside shard");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 0, 4, 32, slice, &error));
    CHECK(error == "expert axis/count does not partition tensor payload");
    CHECK(!make_ink_cold_tensor_slice(tensor, 0, 0, 8192, 0, 8, 32, slice, &error));
    CHECK(error == "expert axis/count does not partition tensor payload");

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
    // End-to-end scheduler/ring check: three source spans (including two shards),
    // exact 32-byte header copy, duplicate-demand coalescing, and propagated I/O failure.
    std::vector<std::vector<uint8_t>> source_data(2, std::vector<uint8_t>(128));
    for (size_t shard = 0; shard < source_data.size(); ++shard)
        for (size_t i = 0; i < source_data[shard].size(); ++i)
            source_data[shard][i] = static_cast<uint8_t>((shard * 71 + i) & 0xff);
    InkColdSourceDesc runtime_desc{};
    runtime_desc.body_bytes = 96;
    for (size_t i = 0; i < runtime_desc.header.size(); ++i)
        runtime_desc.header[i] = static_cast<uint8_t>(0xa0 + i);
    runtime_desc.spans[0] = {0, 10, 32, 16};
    runtime_desc.spans[1] = {1, 20, 48, 16};
    runtime_desc.spans[2] = {1, 50, 64, 16};
    std::atomic<int> read_calls{0};
    auto reader = [&source_data, &read_calls](int source_id, uint64_t off, uint8_t* dst, size_t bytes) {
        if (source_id < 0 || static_cast<size_t>(source_id) >= source_data.size()) return false;
        const auto& src = source_data[static_cast<size_t>(source_id)];
        if (off > src.size() || bytes > src.size() - static_cast<size_t>(off)) return false;
        std::memcpy(dst, src.data() + static_cast<size_t>(off), bytes);
        read_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    };
    InkGgufColdStore runtime_store;
    std::string runtime_error;
    CHECK(runtime_store.open({InkColdSourceDesc{}, runtime_desc}, {128, 128}, 128, 8 * 128, 2, reader, runtime_error));
    int slot_a = -1, slot_b = -1;
    CHECK(runtime_store.demand_begin(0, 0, 1, slot_a) == nullptr); // resident/repack key is not streamable
    const uint8_t* body_a = runtime_store.demand_begin(1, 0, 1, slot_a);
    const uint8_t* body_b = runtime_store.demand_begin(1, 0, 1, slot_b);
    CHECK(body_a && body_b && body_a == body_b && slot_a == slot_b);
    CHECK(runtime_store.wait_all(slot_a));
    CHECK(std::memcmp(body_a, runtime_desc.header.data(), runtime_desc.header.size()) == 0);
    CHECK(std::memcmp(body_a + 32, source_data[0].data() + 10, 16) == 0);
    CHECK(std::memcmp(body_a + 48, source_data[1].data() + 20, 16) == 0);
    CHECK(std::memcmp(body_a + 64, source_data[1].data() + 50, 16) == 0);
    for (size_t i = 80; i < runtime_desc.body_bytes; ++i) CHECK(body_a[i] == 0);
    CHECK(read_calls.load(std::memory_order_relaxed) == 3);
    runtime_store.unpin_slot(slot_a);
    runtime_store.unpin_slot(slot_b);
    runtime_store.close();

    InkColdSourceDesc failing_desc = runtime_desc;
    failing_desc.spans[2].source_off = 100; // valid range; the injected reader reports an I/O failure
    InkGgufColdStore failing_store;
    auto failing_reader = [&source_data](int source_id, uint64_t off, uint8_t* dst, size_t bytes) {
        if (source_id == 1 && off == 100) return false;
        if (source_id < 0 || static_cast<size_t>(source_id) >= source_data.size()) return false;
        const auto& src = source_data[static_cast<size_t>(source_id)];
        if (off > src.size() || bytes > src.size() - static_cast<size_t>(off)) return false;
        std::memcpy(dst, src.data() + static_cast<size_t>(off), bytes);
        return true;
    };
    CHECK(failing_store.open({failing_desc}, {128, 128}, 128, 8 * 128, 2, failing_reader, runtime_error));
    int failing_slot = -1;
    CHECK(failing_store.demand_begin(0, 0, 1, failing_slot) != nullptr);
    CHECK(!failing_store.wait_all(failing_slot));
    failing_store.unpin_slot(failing_slot);
    failing_store.close();

    InkColdSourceDesc header_overlap = runtime_desc;
    header_overlap.spans[0].dst_off = 0;
    InkGgufColdStore invalid_header_store;
    CHECK(!invalid_header_store.open({header_overlap}, {128, 128}, 128, 8 * 128, 1, reader, runtime_error));

    InkGgufColdStore undersized_store;
    CHECK(!undersized_store.open({runtime_desc}, {128, 128}, 128, 7 * 128, 1, reader, runtime_error));

    // Parse a real minimal GGUF v3 file, derive three slices from its directory,
    // then stream the assembled expert through the real GgufFile::pread_at reader.
    std::vector<uint8_t> gguf_bytes;
    auto put_u32 = [&gguf_bytes](uint32_t value) {
        for (int i = 0; i < 4; ++i) gguf_bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
    };
    auto put_u64 = [&gguf_bytes](uint64_t value) {
        for (int i = 0; i < 8; ++i) gguf_bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
    };
    auto put_string = [&put_u64, &gguf_bytes](const std::string& value) {
        put_u64(static_cast<uint64_t>(value.size()));
        gguf_bytes.insert(gguf_bytes.end(), value.begin(), value.end());
    };
    put_u32(0x46554747u); put_u32(3); put_u64(3); put_u64(0);
    const std::array<std::string, 3> tensor_names{{
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"
    }};
    const std::array<uint64_t, 3> tensor_offsets{{0, 160, 320}};
    for (size_t t = 0; t < tensor_names.size(); ++t) {
        put_string(tensor_names[t]);
        put_u32(3); put_u64(256); put_u64(1); put_u64(1);
        put_u32(12); put_u64(tensor_offsets[t]); // Q4_K, one expert, 144-byte payload
    }
    while ((gguf_bytes.size() & 31u) != 0) gguf_bytes.push_back(0);
    const size_t fixture_data_start = gguf_bytes.size();
    for (size_t i = 0; i < 464; ++i) gguf_bytes.push_back(static_cast<uint8_t>((i * 13u + 7u) & 0xffu));
    const auto fixture_tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto fixture_path = std::filesystem::temp_directory_path() / ("strata-ink-cold-source-fixture-" + fixture_tag + ".gguf");
    {
        std::ofstream fixture_file(fixture_path, std::ios::binary | std::ios::trunc);
        CHECK(fixture_file.good());
        fixture_file.write(reinterpret_cast<const char*>(gguf_bytes.data()), static_cast<std::streamsize>(gguf_bytes.size()));
        CHECK(fixture_file.good());
    }
    {
        strata::GgufModel fixture(std::vector<std::string>{fixture_path.string()});
        std::vector<uint64_t> fixture_sizes{fixture.shard(0).file_size()};
        std::array<InkColdTensorSlice, 3> real_slices{};
        for (size_t t = 0; t < tensor_names.size(); ++t) {
            size_t source_id = 99;
            const auto* tensor_info = fixture.find(tensor_names[t], &source_id);
            CHECK(tensor_info != nullptr && source_id == 0);
            const size_t dst = (t == 0) ? 32 : (t == 1) ? 176 : 320;
            CHECK(make_ink_cold_tensor_slice(fixture, *tensor_info, 0, 1, dst, real_slices[t], &error));
            CHECK(real_slices[t].span.source_off == fixture_data_start + tensor_offsets[t]);
            CHECK(real_slices[t].span.bytes == 144);
            CHECK(real_slices[t].tensor_payload_bytes == 144);
            auto foreign_tensor = *tensor_info;
            CHECK(!make_ink_cold_tensor_slice(fixture, foreign_tensor, 0, 1, dst, real_slices[t], &error));
        }
        InkColdSourceDesc real_desc{};
        CHECK(make_ink_cold_gguf_raw_desc(real_slices[0], &real_slices[1], real_slices[2],
                                          false, 320, 480, fixture_sizes, real_desc, &error));
        for (size_t i = 0; i < real_desc.header.size(); ++i)
            real_desc.header[i] = static_cast<uint8_t>(0xd0u + i);
        auto real_reader = [&fixture](int source_id, uint64_t off, uint8_t* dst, size_t bytes) {
            if (source_id != 0 || off > fixture.shard(0).file_size() ||
                bytes > fixture.shard(0).file_size() - off) return false;
            return fixture.shard(0).pread_at(off, dst, bytes);
        };
        InkGgufColdStore real_store;
        CHECK(real_store.open({real_desc}, fixture_sizes, 480, 8 * 512, 2, real_reader, runtime_error));
        int real_slot = -1;
        const uint8_t* real_body = real_store.demand_begin(0, 0, 1, real_slot);
        CHECK(real_body != nullptr && real_store.wait_all(real_slot));
        CHECK(std::memcmp(real_body, real_desc.header.data(), 32) == 0);
        CHECK(std::memcmp(real_body + 32, gguf_bytes.data() + fixture_data_start, 144) == 0);
        CHECK(std::memcmp(real_body + 176, gguf_bytes.data() + fixture_data_start + 160, 144) == 0);
        CHECK(std::memcmp(real_body + 320, gguf_bytes.data() + fixture_data_start + 320, 144) == 0);
        for (size_t i = 464; i < real_desc.body_bytes; ++i) CHECK(real_body[i] == 0);
        real_store.unpin_slot(real_slot);
        real_store.close();
    }
    std::error_code fixture_ec;
    std::filesystem::remove(fixture_path, fixture_ec);
    CHECK(!fixture_ec);
    return 0;
