// SPDX-License-Identifier: Apache-2.0
#ifndef MAIN43_GATHER_H
#define MAIN43_GATHER_H

#include "prefill.h"
#include <array>
#include <cstring>

namespace main43::prefill {

// Reference bridge for the offline MAC43 / Fold43-M4 image pair.
// The caller supplies validated M1 codes in [row] or [row,slot] order
// from one graph generation. Down passes 128 active AR bytes per 256-byte slot.
// This never changes the production M1 command graph.
struct CodeSpan {
    const std::uint8_t *q, *ar;
    std::size_t q_bytes, ar_bytes;
};
struct alignas(256) Tile4 {
    std::array<std::uint8_t, 65536> x;
    std::array<std::uint8_t, 1280> ar;
    std::size_t x_bytes, ar_bytes;
};

inline bool gather4(Phase phase, const Job& job, const std::int32_t* ids, std::uint32_t rows,
                    const CodeSpan* codes, std::size_t count, Tile4& out) noexcept {
    const bool gu = phase == Phase::gu;
    if ((!gu && phase != Phase::down) || job.width != 4 || job.expert >= 256 ||
        !ids || !codes || rows < 4 || rows > max_rows || count != rows * (gu ? 1 : slots)) return false;
    const unsigned groups = gu ? 64 : 16;
    const unsigned stride = gu ? 320 : 128;
    Tile4 tmp{};
    tmp.x_bytes = groups * 1024;
    tmp.ar_bytes = 4 * stride;
    for (unsigned lane = 0; lane < 4; ++lane) {
        const auto p = job.scatter[lane];
        if (p.row >= rows || p.slot >= slots || (lane && p.row <= job.scatter[lane-1].row)) return false;
        const auto idx = p.row * slots + p.slot;
        if (ids[idx] != static_cast<std::int32_t>(job.expert)) return false;
        const auto& src = codes[gu ? p.row : idx];
        if (!src.q || !src.ar || src.q_bytes != (gu ? 9216u : 3072u) || src.ar_bytes != stride) return false;
        for (unsigned g = 0; g < groups; ++g) {
            const auto *q = src.q + g * 64;
            int sum = 0;
            for (unsigned i = 0; i < 32; ++i) {
                if (q[i] == 128 || q[32+i]) return false;
                sum += q[i] < 128 ? q[i] : int(q[i]) - 256;
            }
            const float r = static_cast<float>(sum);
            if (std::memcmp(&r, src.ar + g * 4, 4) != 0) return false;
            std::memcpy(tmp.x.data() + g * 1024 + lane * 32, q, 32);
        }
        std::memcpy(tmp.ar.data() + lane * stride, src.ar, stride);
    }
    out = tmp;
    return true;
}
}
#endif
