// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
#pragma once

#include "ink_cold_source.hpp"
#include "strata/core/ssd_stream_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ink2 {

// GGUF-specific bounded slot cache. It deliberately does not reuse InkColdStore's
// single-file/O_DIRECT path: GGUF spans are read by source_id through a caller-owned
// adapter (normally GgufAdapter::read_cold_source_chunk).
class InkGgufColdStore {
public:
    using AllocFn = std::function<uint8_t*(size_t)>;
    using FreeFn = std::function<void(uint8_t*)>;
    using ReadChunkFn = strata::core::TwoPriorityExpertScheduler::ReadChunkFn;

    InkGgufColdStore() = default;
    ~InkGgufColdStore() { close(); }
    InkGgufColdStore(const InkGgufColdStore&) = delete;
    InkGgufColdStore& operator=(const InkGgufColdStore&) = delete;

    // The reader and everything it captures must outlive this store and all queued reads.
    // GGUF demand-only MVP: no speculative prefetch is exposed by this class.
    bool open(std::vector<InkColdSourceDesc> descs,
              const std::vector<uint64_t>& source_sizes,
              size_t max_expert_bytes,
              size_t budget_bytes,
              int n_readers,
              ReadChunkFn read_fn,
              std::string& err,
              AllocFn alloc_fn = nullptr,
              FreeFn free_fn = nullptr) {
        close();
        if (!read_fn) { err = "InkGgufColdStore: missing source reader"; return false; }
        if (static_cast<bool>(alloc_fn) != static_cast<bool>(free_fn)) {
            err = "InkGgufColdStore: allocator and deallocator must be supplied together"; return false;
        }
        if (max_expert_bytes == 0 || budget_bytes == 0) {
            err = "InkGgufColdStore: zero expert or ring budget"; return false;
        }
        bool has_streamable_descriptor = false;
        for (const auto& d : descs) {
            if (d.body_bytes == 0) {
                for (const auto& span : d.spans) {
                    if (span.bytes != 0) { err = "InkGgufColdStore: empty key has non-empty spans"; return false; }
                }
                continue; // stable key reserved for an intentionally resident/repacked expert
            }
            has_streamable_descriptor = true;
            if (d.body_bytes > max_expert_bytes ||
                !validate_ink_cold_source_desc(d, source_sizes, &err)) {
                if (err.empty()) err = "InkGgufColdStore: invalid or oversized descriptor";
                return false;
            }
            for (const auto& span : d.spans) {
                if (span.bytes != 0 && span.dst_off < d.header.size()) {
                    err = "InkGgufColdStore: payload overlaps the GGUF expert header";
                    return false;
                }
            }
        }
        if (!has_streamable_descriptor) {
            err = "InkGgufColdStore: no streamable GGUF_RAW descriptors";
            return false;
        }
        constexpr size_t kSlotAlign = 64; // buffered pread: no O_DIRECT sector constraint
        if (max_expert_bytes > std::numeric_limits<size_t>::max() - (kSlotAlign - 1)) {
            err = "InkGgufColdStore: slot size overflow"; return false;
        }
        slot_stride_ = (max_expert_bytes + kSlotAlign - 1) & ~(kSlotAlign - 1);
        n_slots_ = static_cast<int>(std::min<size_t>(budget_bytes / slot_stride_,
                                                     static_cast<size_t>(std::numeric_limits<int>::max())));
        // Top-8 demand must be able to coexist; unlike the native ColdStore, never
        // silently exceed the caller's explicit RAM/pinned-memory budget.
        if (n_slots_ < 8) {
            slot_stride_ = 0;
            n_slots_ = 0;
            err = "InkGgufColdStore: budget cannot hold eight expert slots";
            return false;
        }
        pool_bytes_ = static_cast<size_t>(n_slots_) * slot_stride_;
        alloc_fn_ = std::move(alloc_fn);
        free_fn_ = std::move(free_fn);
        if (alloc_fn_) {
            pool_ = alloc_fn_(pool_bytes_);
            pool_custom_ = true;
        } else {
            pool_raw_.reset(new (std::nothrow) uint8_t[pool_bytes_]);
            pool_ = pool_raw_.get();
        }
        if (!pool_) {
            close();
            err = "InkGgufColdStore: ring allocation failed";
            return false;
        }

        descs_ = std::move(descs);
        slots_.assign(static_cast<size_t>(n_slots_), Slot{});
        read_fn_ = std::move(read_fn);
        sched_.start(
            std::max(1, std::min(8, n_readers > 0 ? n_readers : 4)), n_slots_,
            [this](int source_id, uint64_t off, uint8_t* dst, size_t bytes) {
                return read_fn_ && source_id >= 0 &&
                       read_fn_(source_id, off, dst, bytes);
            },
            nullptr,
            [this](const strata::core::StreamExpertReq& req, bool ok, bool) {
                if (req.slot < 0 || req.slot >= n_slots_) return;
                std::lock_guard<std::mutex> lock(mu_);
                auto& slot = slots_[static_cast<size_t>(req.slot)];
                if (slot.io_active > 0) --slot.io_active;
                if (!ok && slot.key == req.key) {
                    where_.erase(static_cast<int>(req.key));
                    slot.key = -1;
                }
            });
        open_ = true;
        err.clear();
        return true;
    }

    // Call only after all consumers have unpinned their slots. stop() joins every reader
    // before releasing the callback (and therefore before the caller may destroy its model).
    void close() {
        sched_.stop(); // join readers before releasing the callback, model, or ring
        {
            std::lock_guard<std::mutex> lock(mu_);
            where_.clear();
            slots_.clear();
            n_slots_ = 0;
        }
        if (pool_custom_ && pool_ && free_fn_) free_fn_(pool_);
        pool_ = nullptr;
        pool_custom_ = false;
        pool_raw_.reset();
        pool_bytes_ = 0;
        slot_stride_ = 0;
        descs_.clear();
        read_fn_ = nullptr;
        alloc_fn_ = nullptr;
        free_fn_ = nullptr;
        open_ = false;
    }

    bool is_open() const noexcept { return open_; }
    int num_slots() const noexcept { return n_slots_; }
    size_t pool_bytes() const noexcept { return pool_bytes_; }

    // Returned pointer is pinned until unpin_slot(). Concurrent demands for the
    // same expert share the same slot and in-flight read.
    const uint8_t* demand_begin(int key, int layer, uint64_t gen, int& out_slot) {
        out_slot = -1;
        if (!open_ || key < 0 || static_cast<size_t>(key) >= descs_.size()) return nullptr;
        const auto& desc = descs_[static_cast<size_t>(key)];
        if (desc.body_bytes == 0) return nullptr; // this expert remains on the resident/repack path
        int slot_index = -1;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto found = where_.find(key);
            if (found != where_.end()) {
                slot_index = found->second;
                auto& slot = slots_[static_cast<size_t>(slot_index)];
                ++slot.pin;
                slot.tick = ++tick_;
                out_slot = slot_index;
                hits_.fetch_add(1, std::memory_order_relaxed);
                return pool_ + static_cast<size_t>(slot_index) * slot_stride_;
            }
        }

        for (int attempt = 0; attempt < 200; ++attempt) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                // Recheck after reacquiring the lock: another thread may have claimed it.
                auto found = where_.find(key);
                if (found != where_.end()) {
                    slot_index = found->second;
                    auto& slot = slots_[static_cast<size_t>(slot_index)];
                    ++slot.pin;
                    slot.tick = ++tick_;
                    out_slot = slot_index;
                    hits_.fetch_add(1, std::memory_order_relaxed);
                    return pool_ + static_cast<size_t>(slot_index) * slot_stride_;
                }
                slot_index = evict_lru_locked();
                if (slot_index >= 0) {
                    auto& slot = slots_[static_cast<size_t>(slot_index)];
                    if (slot.key >= 0) where_.erase(slot.key);
                    slot.key = key;
                    slot.tick = ++tick_;
                    slot.pin = 1;
                    slot.io_active = 1;
                    uint8_t* slot_body = pool_ + static_cast<size_t>(slot_index) * slot_stride_;
                    // Match the resident GGUF_RAW assembler: alignment gaps and tail padding are zero-filled.
                    std::memset(slot_body, 0, desc.body_bytes);
                    std::memcpy(slot_body, desc.header.data(), desc.header.size());
                    if (auto* state = sched_.slot_state(slot_index)) state->reset_for_load(key);
                    where_[key] = slot_index;
                    out_slot = slot_index;
                    misses_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (slot_index >= 0) break;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (slot_index < 0) { out_slot = -1; return nullptr; }

        std::array<strata::core::ExpertProjSpan, 3> spans{};
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& src = desc.spans[i];
            if (src.source_id > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                fail_slot(key, slot_index);
                out_slot = -1;
                return nullptr;
            }
            spans[i] = {static_cast<int>(src.source_id), src.source_off, src.dst_off, src.bytes};
        }
        auto req = strata::core::StreamExpertReq::make_three_proj(
            key, layer, gen, slot_index,
            pool_ + static_cast<size_t>(slot_index) * slot_stride_, spans, desc.body_bytes);
        if (!sched_.enqueue_demand(std::move(req))) {
            // This should be unreachable: this wrapper serializes first submission per key.
            fail_slot(key, slot_index);
            out_slot = -1;
            return nullptr;
        }
        return pool_ + static_cast<size_t>(slot_index) * slot_stride_;
    }

    bool wait_gate_up(int slot) const noexcept {
        if (const auto* state = sched_.slot_state(slot)) return state->wait_gate_up();
        return false;
    }
    bool wait_down(int slot) const noexcept {
        if (const auto* state = sched_.slot_state(slot)) return state->wait_down();
        return false;
    }
    bool wait_all(int slot) const noexcept {
        if (const auto* state = sched_.slot_state(slot)) return state->wait_all();
        return false;
    }
    void unpin_slot(int slot) {
        if (slot < 0 || slot >= n_slots_) return;
        std::lock_guard<std::mutex> lock(mu_);
        auto& state = slots_[static_cast<size_t>(slot)];
        if (state.pin > 0) --state.pin;
    }
    void drop_stale(int layer, uint64_t gen) {
        if (open_) sched_.drop_stale(layer, gen);
    }
    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }
    strata::core::SsdSchedulerStats scheduler_stats() const { return sched_.stats(); }

private:
    struct Slot { int key = -1; uint64_t tick = 0; int pin = 0; int io_active = 0; };

    int evict_lru_locked() {
        int best = -1;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < n_slots_; ++i) {
            const auto& slot = slots_[static_cast<size_t>(i)];
            if (slot.pin > 0 || slot.io_active > 0) continue;
            if (slot.key < 0) return i;
            if (slot.tick < best_tick) { best_tick = slot.tick; best = i; }
        }
        return best;
    }
    void fail_slot(int key, int index) {
        if (auto* state = sched_.slot_state(index)) {
            state->proj_ready[0].store(strata::core::kProjError, std::memory_order_release);
            state->proj_ready[1].store(strata::core::kProjError, std::memory_order_release);
            state->proj_ready[2].store(strata::core::kProjError, std::memory_order_release);
        }
        std::lock_guard<std::mutex> lock(mu_);
        auto& slot = slots_[static_cast<size_t>(index)];
        if (slot.key == key) { where_.erase(key); slot.key = -1; }
        if (slot.io_active > 0) --slot.io_active;
        if (slot.pin > 0) --slot.pin; // this caller returns no pointer to unpin
    }

    bool open_ = false;
    bool pool_custom_ = false;
    size_t slot_stride_ = 0;
    size_t pool_bytes_ = 0;
    int n_slots_ = 0;
    uint8_t* pool_ = nullptr;
    std::unique_ptr<uint8_t[]> pool_raw_;
    AllocFn alloc_fn_;
    FreeFn free_fn_;
    ReadChunkFn read_fn_;
    std::vector<InkColdSourceDesc> descs_;
    mutable std::mutex mu_;
    std::vector<Slot> slots_;
    std::unordered_map<int, int> where_;
    uint64_t tick_ = 0;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    strata::core::TwoPriorityExpertScheduler sched_;
};

} // namespace ink2
