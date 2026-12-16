// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace gdn46 {
inline constexpr unsigned arena_count=3, image_count=18, layer_slots=40;
inline constexpr unsigned row_bytes=8192, history_bytes=98304, state_bytes=2097152;
enum Arena : uint8_t { weights, state, scratch };
struct View { uint64_t id{}, offset{}, bytes{}; };
struct Region { const char* role; uint8_t arena; uint32_t offset, bytes; };
struct Layer { uint8_t id, pd, shape; uint64_t base[arena_count]; };
struct Image {
    const char *role, *symbol, *sha256;
    uint32_t bytes, clusters, cores;
    bool sd;
    uint8_t count, kinds[17];
};

const Layer* get_layer(unsigned layer) noexcept;
const Region* regions(unsigned layer, std::size_t& count) noexcept;
const Image* image_specs() noexcept;
const uint64_t* arena_bytes(unsigned pd) noexcept;
View region_view(const View (&arena)[arena_count], unsigned layer, const char* role) noexcept;
} // namespace gdn46
