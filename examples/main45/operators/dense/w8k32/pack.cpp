/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"
#include <cstdint>
#include <cstring>
namespace {
bool disjoint(const void *a, size_t na, const void *b, size_t nb) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x && y && na <= UINTPTR_MAX - x && nb <= UINTPTR_MAX - y &&
           (x < y ? y - x >= na : x - y >= nb);
}
}
int k2rt44_pack_w8_k32(unsigned k, unsigned n, const void *raw, size_t bytes,
                       void *w, size_t nw, void *d, size_t nd) {
    if ((k != 256 && k != 512 && k != 2048 && k != 8192) || !n || n > 8192) return -1;
    const size_t padded = (n + 31u) & ~31u;
    const unsigned groups = k / 32;
    if (bytes != size_t(n) * groups * 34 || nw != padded * k || nd != nw / 16 ||
        !disjoint(raw,bytes,w,nw) || !disjoint(raw,bytes,d,nd) || !disjoint(w,nw,d,nd)) return -1;
    auto x = static_cast<const unsigned char *>(raw);
    for (size_t i = 1; i < bytes; i += 34)
        if ((x[i] & 0x7c) == 0x7c) return -1;
    auto q = static_cast<unsigned char *>(w);
    auto s = static_cast<unsigned char *>(d);
    for (unsigned t = 0; t < padded; t += 32) {
        for (unsigned g = 0; g < groups; ++g) {
            for (unsigned r = 0; r < 32; ++r) {
                if (t+r < n) {
                    auto b = x + ((t+r)*groups + g)*34;
                    std::memcpy(s + r*2,b,2);
                    for (unsigned j = 0; j < 32; ++j) q[32*j+r] = b[2+j];
                } else {
                    s[r*2] = s[r*2+1] = 0;
                    for (unsigned j = 0; j < 32; ++j) q[32*j+r] = 0;
                }
            }
            s += 64;
            q += 1024;
        }
    }
    return 0;
}
