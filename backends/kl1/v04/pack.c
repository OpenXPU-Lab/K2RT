/* Host-side immutable encoding, no numeric inference. Signed Q8 codes are
   exactly representable in the high half of IEEE binary32. Separate scales. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <float.h>

_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24, "binary32 required");

int k2rt_v04_pack_columns(const uint8_t *raw, size_t src_bytes, uint8_t *packed,
                          size_t dst_bytes, uint32_t k, uint32_t g, uint32_t wide) {
    const uint16_t le = 1;
    if (!raw || !packed || !src_bytes || !k || k%128 || (g!=16 && g!=32) ||
        wide>1 || *(const uint8_t *)&le!=1 || (wide && g!=32)) return -1;
    const size_t row_bytes = (size_t)k/32*34, unit = wide?66:34;
    if (src_bytes%(g*row_bytes) || src_bytes/34 > SIZE_MAX/unit ||
        dst_bytes != src_bytes/34*unit || (uintptr_t)raw>UINTPTR_MAX-src_bytes ||
        (uintptr_t)packed>UINTPTR_MAX-dst_bytes ||
        ((uintptr_t)raw < (uintptr_t)packed+dst_bytes && (uintptr_t)packed < (uintptr_t)raw+src_bytes))
        return -2;
    uint16_t table[256];
    for (int code=0; code<256; ++code) {
        float val = (float)(code<128 ? code:code-256);
        uint32_t bits;
        memcpy(&bits,&val,4);
        table[code]=(uint16_t)(bits>>16);
    }
    const size_t groups=src_bytes/(row_bytes*g);
    for (size_t block=0; block<groups; ++block) {
        for (size_t col=0; col<k/32; ++col) {
            const uint8_t *in = raw + block*g*row_bytes + col*34;
            uint8_t *out=packed + (block*(k/32)+col)*unit*g;
            const uint8_t *rows[32];
            for (unsigned r=0; r<g; ++r) {
                const uint8_t *v=in+r*row_bytes;
                if ((v[1]&124)==124) return -3;
                memcpy(out+2*r,v,2);
                rows[r]=v+2;
            }
            out+=2*g;
            for (unsigned i=0; i<32; ++i) {
                if (wide) {
                    for (unsigned r=0; r<g; ++r) {
                        uint16_t value=table[rows[r][i]];
                        memcpy(out+2*r,&value,2);
                    }
                } else {
                    for (unsigned r=0; r<g; ++r) out[r]=rows[r][i];
                }
                out+=g*(1+wide);
            }
        }
    }
    return 0;
}
