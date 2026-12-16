/* SPDX-License-Identifier: Apache-2.0 */
#include <cstddef>
#include <cstdint>
#include <cstring>

// Independent forward check after the existing Dense46 W8 pack and inverse.
extern "C" int gdn46_check_q5(unsigned k,unsigned n,const void *raw,size_t rn,
                              const void *w,size_t wn,const void *h,size_t hn) {
    if (!((k==2048&&n==12288)||(k==4096&&n==2048))) return -1;
    const unsigned blocks=k/256;
    if (!raw || !w || !h || rn!=n*blocks*176U || wn!=n*k || hn!=n*blocks*16U) return -1;
    const auto *a=static_cast<const uint8_t *>(raw);
    const auto *weights=static_cast<const uint8_t *>(w);
    const auto *headers=static_cast<const uint8_t *>(h);
    for (unsigned t=0;t<n;t+=32) {
        for (unsigned b=0;b<blocks;++b) {
            const size_t pack_index=size_t(t/32)*blocks+b;
            for (unsigned g=0;g<8;++g) for (unsigned q=0;q<32;++q) for (unsigned lane=0;lane<32;++lane) {
                const auto *src=a+(size_t(t+lane)*blocks+b)*176;
                const unsigned low=(src[48+(g/2)*32+q]>>((g%2)*4))&15;
                const unsigned high=(src[16+q]>>g)&1;
                if (weights[((pack_index*8+g)*32+q)*32+lane]!=(16*high+low)) return -2;
                if (g==0 && q==0 && std::memcmp(headers+(size_t(t+lane)*blocks+b)*16,src,16)) return -2;
            }
        }
    }
    return 0;
}
