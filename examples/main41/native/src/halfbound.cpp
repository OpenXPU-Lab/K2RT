// SPDX-License-Identifier: Apache-2.0
#include "halfbound.h"

extern "C" int k2rt_iq2s_halfbound(const uint8_t *panel, size_t bytes,
                                    const uint8_t *rom, size_t rom_bytes) {
    if (!panel || !rom || (bytes != 335872 && bytes != 671744) || rom_bytes != 8256) return -1;
    // The worst possible K128 bound is 128 * 43 * 31 * 127, within uint32.
    uint32_t magnitude[1024] = {};
    for (unsigned i = 0; i < 8192; ++i) {
        const auto v = rom[i];
        if (v != 8 && v != 25 && v != 43) return -1;
        magnitude[i / 8] += v * 127u;
    }
    const size_t tiles = bytes / (82 * 32);
    const auto *meta = panel + tiles * 2304;
    for (size_t t = 0; t < tiles; ++t, panel += 2304, meta += 320) {
        for (unsigned col = 0; col < 32; ++col) {
            if ((meta[col * 2 + 1] & 0x7c) == 0x7c) return -1;
            uint32_t bound[2] = {};
            for (unsigned g = 0; g < 4; ++g) {
                const auto *fields = panel + (g * 16 + col / 2) * 36 + (col % 2) * 10;
                for (unsigned j = 0; j < 2; ++j, fields += 5) {
                    uint64_t ids = 0;
                    for (unsigned b = 0; b < 5; ++b) ids |= uint64_t(fields[b]) << (b * 8);
                    const unsigned s = meta[64 + (2 * g + j) * 32 + col];
                    for (unsigned q = 0; q < 4; ++q, ids >>= 10)
                        bound[g / 2] += magnitude[ids & 1023] * (1 + 2 * ((s >> (4 * (q / 2))) & 15));
                }
            }
            if (bound[0] >= (1u << 24) || bound[1] >= (1u << 24)) return 1;
        }
    }
    return 0;
}
