// SPDX-License-Identifier: Apache-2.0
// Host-side model of canonical KVarN tile generations and QSA resident-page coherence.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr std::size_t kKvarnQsaPagesPerTile = 32;

class KvarnQsaResidencyModel {
public:
    struct Tile {
        std::uint64_t generation = 0;
        std::vector<std::uint8_t> canonical_record;
    };
    struct ResidentPage {
        std::uint64_t generation = 0;
        std::vector<std::uint8_t> decoded_lane;
    };

    // Publish is all-or-nothing. Failed encoding never changes canonical bytes
    // or the generation observed by resident-page readers.
    bool publish(std::size_t tile_id, const std::vector<std::uint8_t>& record,
                 bool encode_succeeded = true) {
        if (!encode_succeeded) return false;
        if (record.empty()) throw std::invalid_argument("empty KVarN canonical record");
        auto& tile = tiles_[tile_id];
        if (tile.generation == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("KVarN tile generation overflow");
        tile.canonical_record = record;
        ++tile.generation;
        return true;
    }

    std::uint64_t generation(std::size_t tile_id) const {
        return require_tile(tile_id).generation;
    }
    const std::vector<std::uint8_t>& canonical_record(std::size_t tile_id) const {
        return require_tile(tile_id).canonical_record;
    }

    // expected_generation fences an asynchronous decode that started before
    // a newer canonical record was published. Such a late refill is discarded.
    bool refill(std::size_t tile_id, std::size_t page_in_tile,
                std::uint64_t expected_generation,
                const std::vector<std::uint8_t>& decoded_lane) {
        check_page(page_in_tile);
        if (decoded_lane.empty()) throw std::invalid_argument("empty decoded KVarN lane");
        const auto& tile = require_tile(tile_id);
        if (expected_generation != tile.generation) return false;
        resident_[{tile_id, page_in_tile}] = ResidentPage{tile.generation, decoded_lane};
        return true;
    }

    const std::vector<std::uint8_t>& read(std::size_t tile_id,
                                          std::size_t page_in_tile) const {
        check_page(page_in_tile);
        const auto& tile = require_tile(tile_id);
        const auto it = resident_.find({tile_id, page_in_tile});
        if (it == resident_.end()) throw std::out_of_range("QSA page is not resident");
        if (it->second.generation != tile.generation)
            throw std::logic_error("stale QSA resident page generation");
        return it->second.decoded_lane;
    }

    bool is_current(std::size_t tile_id, std::size_t page_in_tile) const {
        if (page_in_tile >= kKvarnQsaPagesPerTile) return false;
        const auto tile_it = tiles_.find(tile_id);
        const auto page_it = resident_.find({tile_id, page_in_tile});
        return tile_it != tiles_.end() && page_it != resident_.end() &&
               tile_it->second.generation != 0 &&
               page_it->second.generation == tile_it->second.generation;
    }

    void evict(std::size_t tile_id, std::size_t page_in_tile) {
        check_page(page_in_tile);
        resident_.erase({tile_id, page_in_tile});
    }

    // Restore/reset invalidates VRAM residency but deliberately preserves
    // canonical packed tiles as the source of truth.
    void invalidate_all() noexcept { resident_.clear(); }

    std::size_t resident_pages(std::size_t tile_id) const {
        std::size_t count = 0;
        for (const auto& entry : resident_)
            if (entry.first.first == tile_id) ++count;
        return count;
    }

private:
    static void check_page(std::size_t page) {
        if (page >= kKvarnQsaPagesPerTile)
            throw std::out_of_range("QSA page index outside 128-token KVarN tile");
    }
    const Tile& require_tile(std::size_t tile_id) const {
        const auto it = tiles_.find(tile_id);
        if (it == tiles_.end() || it->second.generation == 0)
            throw std::out_of_range("KVarN tile has no published canonical generation");
        return it->second;
    }

    std::map<std::size_t, Tile> tiles_;
    std::map<std::pair<std::size_t, std::size_t>, ResidentPage> resident_;
};

} // namespace strata::core
