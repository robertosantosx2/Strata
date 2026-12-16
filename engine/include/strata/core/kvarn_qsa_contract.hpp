#pragma once

// Host-side contract model for KVarN's 128-token canonical tiles under QSA's
// four-token page table. This is deliberately independent of CUDA and does
// not claim to implement the production storage or resolver.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kKvarnTileTokens = 128;
inline constexpr uint64_t kQsaPageTokens = 4;
inline constexpr uint64_t kQsaPagesPerKvarnTile = kKvarnTileTokens / kQsaPageTokens;
inline constexpr uint64_t kKvarnSinkTokens = 128;
inline constexpr uint64_t kKvarnSinkPages = kKvarnSinkTokens / kQsaPageTokens;

static_assert(kKvarnTileTokens % kQsaPageTokens == 0);
static_assert(kKvarnSinkTokens % kQsaPageTokens == 0);

enum class KvarnPageRegion : uint8_t { sink, tile };

struct KvarnQsaPageAddress {
    KvarnPageRegion region = KvarnPageRegion::sink;
    uint64_t tile_id = 0;
    uint32_t lane = 0;
    uint32_t token_offset = 0;
};

// Maps a logical QSA page to the owning canonical KVarN tile and four-token
// lane. Sink pages remain FP16 and are not represented as compressed tiles.
inline bool kvarn_qsa_page_address(uint64_t page, KvarnQsaPageAddress& out) {
    KvarnQsaPageAddress next{};
    if (page < kKvarnSinkPages) {
        next.region = KvarnPageRegion::sink;
        next.token_offset = static_cast<uint32_t>(page * kQsaPageTokens);
        out = next;
        return true;
    }

    const uint64_t relative = page - kKvarnSinkPages;
    const uint64_t tile = relative / kQsaPagesPerKvarnTile;
    const uint64_t lane = relative % kQsaPagesPerKvarnTile;
    if (lane > std::numeric_limits<uint32_t>::max() / kQsaPageTokens) return false;
    next.region = KvarnPageRegion::tile;
    next.tile_id = tile;
    next.lane = static_cast<uint32_t>(lane);
    next.token_offset = static_cast<uint32_t>(lane * kQsaPageTokens);
    out = next;
    return true;
}

// CPU contract model for sequence-wide accepted-prefix publication. Every
// layer must prepare before any layer's visible extent changes. A stale,
// partial, or invalid transaction fails without publishing a prefix.
class KvarnSequenceLedger {
public:
    struct LayerState {
        uint64_t visible_tokens = 0;
        uint64_t generation = 0;
    };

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

        bool prepare_layer(size_t layer, uint64_t prepared_extent) {
            if (!active_ || layer >= base_.size() || prepared_[layer]) return false;
            if (prepared_extent < required_extent_) return false;
            prepared_[layer] = true;
            prepared_extents_[layer] = prepared_extent;
            return true;
        }

        bool commit(uint64_t accepted_tokens) {
            if (!active_ || accepted_tokens > proposed_) return false;
            if (accepted_tokens > std::numeric_limits<uint64_t>::max() - base_tokens_) return false;

            for (size_t i = 0; i < base_.size(); ++i) {
                if (!prepared_[i]) return false;
                const LayerState& current = owner_->layers_[i];
                if (current.visible_tokens != base_[i].visible_tokens ||
                    current.generation != base_[i].generation) return false;
                if (prepared_extents_[i] < base_tokens_ + accepted_tokens) return false;
                if (accepted_tokens && current.generation == std::numeric_limits<uint64_t>::max()) return false;
            }

            // Publication happens only after every layer has passed validation.
            for (LayerState& layer : owner_->layers_) {
                if (accepted_tokens) {
                    layer.visible_tokens = base_tokens_ + accepted_tokens;
                    ++layer.generation;
                }
            }
            active_ = false;
            owner_ = nullptr;
            return true;
        }

        void abort() noexcept {
            active_ = false;
            owner_ = nullptr;
        }

        bool active() const noexcept { return active_; }
        uint64_t proposed_tokens() const noexcept { return proposed_; }

    private:
        friend class KvarnSequenceLedger;
        Append(KvarnSequenceLedger* owner, uint64_t proposed)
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

        KvarnSequenceLedger* owner_ = nullptr;
        uint64_t proposed_ = 0;
        bool active_ = false;
        std::vector<LayerState> base_;
        std::vector<bool> prepared_;
        std::vector<uint64_t> prepared_extents_;
        uint64_t base_tokens_ = 0;
        uint64_t required_extent_ = 0;
    };

    KvarnSequenceLedger(size_t layer_count, uint64_t initial_tokens = 0)
        : layers_(layer_count, LayerState{initial_tokens, 0}) {}

    bool begin_append(uint64_t proposed_tokens, Append& out) {
        if (!proposed_tokens || layers_.empty()) return false;
        const uint64_t visible = layers_.front().visible_tokens;
        if (proposed_tokens > std::numeric_limits<uint64_t>::max() - visible) return false;
        for (const LayerState& layer : layers_) {
            if (layer.visible_tokens != visible) return false;
        }
        out = Append(this, proposed_tokens);
        return true;
    }

    const LayerState* layer(size_t index) const noexcept {
        return index < layers_.size() ? &layers_[index] : nullptr;
    }
    size_t layer_count() const noexcept { return layers_.size(); }

private:
    std::vector<LayerState> layers_;
};

}  // namespace strata::core
