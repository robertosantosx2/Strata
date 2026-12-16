#pragma once

// Host-only lifecycle contract for KVarN canonical tiles and the FP16 staging tail.
// This is accounting/state validation, not a payload allocator or production resolver.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr std::uint64_t kKvarnStorageSinkTokens = 128;
inline constexpr std::uint64_t kKvarnStorageTileTokens = 128;

struct KvarnLayerStorageExtent {
    std::uint64_t visible_tokens = 0;
    std::uint64_t generation = 0;
    std::uint64_t canonical_tiles = 0;
    std::uint32_t fp16_tail_tokens = 0;
};

inline KvarnLayerStorageExtent kvarn_storage_extent(std::uint64_t visible,
                                                    std::uint64_t generation) noexcept {
    const std::uint64_t compressed = visible > kKvarnStorageSinkTokens
        ? visible - kKvarnStorageSinkTokens : 0;
    return {visible, generation,
            compressed / kKvarnStorageTileTokens,
            static_cast<std::uint32_t>(compressed % kKvarnStorageTileTokens)};
}

// Sequence-wide publication model. A layer may prepare a private FP16 extent,
// but canonical tile counts and visible tokens change only after all layers validate.
class KvarnStorageLedger {
public:
    class Append {
    public:
        Append() = default;
        Append(const Append&) = delete;
        Append& operator=(const Append&) = delete;
        Append(Append&& other) noexcept { move_from(other); }
        Append& operator=(Append&& other) noexcept {
            if (this != &other) {
                abort();
                move_from(other);
            }
            return *this;
        }
        ~Append() { abort(); }

        bool prepare_layer(std::size_t layer, std::uint64_t prepared_extent) {
            if (!active_ || layer >= base_.size() || prepared_[layer]) return false;
            if (prepared_extent < required_extent_) return false;
            prepared_[layer] = true;
            prepared_extents_[layer] = prepared_extent;
            return true;
        }

        bool commit(std::uint64_t accepted_tokens) {
            if (!active_ || accepted_tokens > proposed_) return false;
            if (accepted_tokens > std::numeric_limits<std::uint64_t>::max() - base_tokens_)
                return false;
            const auto next_visible = base_tokens_ + accepted_tokens;
            for (std::size_t i = 0; i < base_.size(); ++i) {
                if (!prepared_[i] || prepared_extents_[i] < next_visible) return false;
                const auto& current = owner_->layers_[i];
                if (current.visible_tokens != base_[i].visible_tokens ||
                    current.generation != base_[i].generation ||
                    current.canonical_tiles != base_[i].canonical_tiles ||
                    current.fp16_tail_tokens != base_[i].fp16_tail_tokens) return false;
                if (accepted_tokens && current.generation == std::numeric_limits<std::uint64_t>::max())
                    return false;
            }
            for (auto& layer : owner_->layers_) {
                if (accepted_tokens)
                    layer = kvarn_storage_extent(next_visible, layer.generation + 1);
            }
            active_ = false;
            owner_ = nullptr;
            return true;
        }

        void abort() noexcept { active_ = false; owner_ = nullptr; }
        bool active() const noexcept { return active_; }

    private:
        friend class KvarnStorageLedger;
        Append(KvarnStorageLedger* owner, std::uint64_t proposed)
            : owner_(owner), proposed_(proposed), active_(true), base_(owner->layers_),
              prepared_(base_.size(), false), prepared_extents_(base_.size(), 0),
              base_tokens_(base_.empty() ? 0 : base_.front().visible_tokens),
              required_extent_(base_tokens_ + proposed) {}

        void move_from(Append& other) noexcept {
            owner_ = other.owner_;
            proposed_ = other.proposed_;
            active_ = other.active_;
            base_ = std::move(other.base_);
            prepared_ = std::move(other.prepared_);
            prepared_extents_ = std::move(other.prepared_extents_);
            base_tokens_ = other.base_tokens_;
            required_extent_ = other.required_extent_;
            other.owner_ = nullptr;
            other.active_ = false;
        }

        KvarnStorageLedger* owner_ = nullptr;
        std::uint64_t proposed_ = 0;
        bool active_ = false;
        std::vector<KvarnLayerStorageExtent> base_;
        std::vector<bool> prepared_;
        std::vector<std::uint64_t> prepared_extents_;
        std::uint64_t base_tokens_ = 0;
        std::uint64_t required_extent_ = 0;
    };

    explicit KvarnStorageLedger(std::size_t layer_count, std::uint64_t initial_tokens = 0)
        : layers_(layer_count, kvarn_storage_extent(initial_tokens, 0)) {}

    bool begin_append(std::uint64_t proposed_tokens, Append& out) {
        if (!proposed_tokens || layers_.empty()) return false;
        const auto visible = layers_.front().visible_tokens;
        if (proposed_tokens > std::numeric_limits<std::uint64_t>::max() - visible)
            return false;
        for (const auto& layer : layers_)
            if (layer.visible_tokens != visible) return false;
        out = Append(this, proposed_tokens);
        return true;
    }

    const KvarnLayerStorageExtent* layer(std::size_t index) const noexcept {
        return index < layers_.size() ? &layers_[index] : nullptr;
    }
    std::size_t layer_count() const noexcept { return layers_.size(); }

private:
    std::vector<KvarnLayerStorageExtent> layers_;
};

} // namespace strata::core
