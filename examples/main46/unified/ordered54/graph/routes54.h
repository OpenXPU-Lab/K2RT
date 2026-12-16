// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "regroup53.h"

namespace k54 {
constexpr size_t slots = 8;
constexpr size_t experts = 256;
constexpr size_t limit = 4096;
constexpr size_t tile = 64;

// Each tile retains the verified MAIN53 stable selection. Preserve the
// original callback extent for native scheduling and output validation.
inline std::vector<size_t> permutation(const std::vector<int32_t>& ids) {
    if (ids.empty() || ids.size() % slots || ids.size() / slots > limit) {
        throw std::invalid_argument("K54 extent");
    }
    const size_t rows = ids.size() / slots;
    std::vector<size_t> order;
    order.reserve(rows);
    for (size_t start = 0; start < rows; start += tile) {
        const size_t end = std::min(start + tile, rows);
        const std::vector<int32_t> routes(ids.begin() + start * slots, ids.begin() + end * slots);
        for (size_t row : k53::permutation(routes)) {
            order.push_back(start + row);
        }
    }
    return order;
}

template<class T>
inline void pack(std::vector<T>& data, size_t stride, const std::vector<size_t>& order) {
    if (!stride || order.empty() || order.size() > limit || data.size() != stride * order.size()) {
        throw std::invalid_argument("K54 span");
    }
    for (size_t start = 0; start < order.size(); start += tile) {
        const size_t end = std::min(start + tile, order.size());
        std::array<bool, tile> seen{};
        bool moved = false;
        for (size_t row = start; row < end; ++row) {
            const size_t source = order[row];
            if (source < start || source >= end || seen[source - start]) {
                throw std::logic_error("K54 index");
            }
            seen[source - start] = true;
            moved |= source != row;
        }
        if (!moved) {
            continue;
        }
        std::vector<T> packed((end - start) * stride);
        for (size_t row = start; row < end; ++row) {
            std::copy_n(data.data() + order[row] * stride, stride, packed.data() + (row - start) * stride);
        }
        std::copy(packed.begin(), packed.end(), data.begin() + start * stride);
    }
}

struct Groups {
    uint32_t g4 = 0, g8 = 0, g16 = 0, g32 = 0;
    uint32_t total() const { return g4 + g8 + g16 + g32; }
};

inline Groups count(const std::vector<int32_t>& ids) {
    if (ids.empty() || ids.size() % slots || ids.size() / slots > limit) {
        throw std::invalid_argument("K54 extent");
    }
    const size_t rows = ids.size() / slots;
    Groups groups;
    for (size_t start = 0; start < rows;) {
        const size_t span = std::min<size_t>(32, rows - start);
        std::array<uint32_t, experts> low{}, high{};
        for (size_t i = 0; i < span * slots; ++i) {
            const auto id = uint32_t(ids[start * slots + i]);
            if (id >= experts) {
                throw std::invalid_argument("K54 route");
            }
            ++(i < 16 * slots ? low : high)[id];
        }
        bool join = false;
        if (span == 32) {
            for (size_t e = 0; e < experts; ++e) {
                join |= low[e] == 16 && high[e] == 16;
            }
        }
        for (size_t e = 0; e < experts; ++e) {
            const unsigned hits = low[e] + (join ? high[e] : 0);
            groups.g32 += hits / 32;
            groups.g16 += (hits % 32) / 16;
            groups.g8 += (hits % 16) / 8;
            groups.g4 += (hits % 8) / 4;
        }
        start += join ? 32 : std::min<size_t>(16, span);
    }
    return groups;
}
} // namespace k54
