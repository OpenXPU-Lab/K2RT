#include "iq_grouped.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <array>
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace {
using byte = unsigned char;
constexpr unsigned S = 19, M = 29, XXS = 16, XS = 17;

template<class T> inline T load(const byte *p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

constexpr auto signs() {
    std::array<uint64_t,128> values{};
    for (unsigned i=0; i<128; ++i) {
        unsigned v = i | (__builtin_parity(i) << 7);
        for (unsigned k=0; k<8; ++k)
            values[i] |= uint64_t((v>>k)&1 ? 255 : 1) << (8*k);
    }
    return values;
}
constexpr auto sign = signs();

inline unsigned bytes(unsigned t) {
    switch (t) {
        case S: return 50;
        case M: return 56;
        case XXS: return 66;
        case XS: return 74;
        default: return 0;
    }
}

#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")

inline float horizontal(__m256 f) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(f), _mm256_extractf128_ps(f,1));
    __m128 b = _mm_add_ps(a, _mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b,b,0x55)));
}

template<unsigned T>
inline float scale(const byte *w) {
    if constexpr (T != M) return _cvtsh_ss(load<uint16_t>(w));
    unsigned h = 0;
    for (int i=0; i<4; ++i) h |= unsigned(w[49+2*i] >> 4) << (4*i);
    return _cvtsh_ss(h);
}

struct Group {
    __m256i magnitude, direction, factor, delta;
    int offset;
};

inline __m256i quad(const uint64_t *p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
}

template<unsigned T>
inline Group decode(const byte *w, unsigned g) {
    uint64_t grid[4], mask[4];
    Group z{};
    unsigned lo, hi;
    if constexpr (T == S || T == M) {
        const unsigned bits = load<uint16_t>(w + (T == S ? 34 : 32) + 2*g);
        for (unsigned j=0; j<4; ++j) {
            unsigned high = bits >> ((T == S ? 3 : 4)*j);
            unsigned low = w[(T == S ? 2 : 0) + 4*g+j];
            grid[j] = iq1s_grid[low | ((high & 7) << 8)];
            if constexpr (T == M) mask[j] = high & 8 ? UINT64_MAX : UINT64_C(0x0101010101010101);
        }
        z.direction = quad(grid);
        z.magnitude = _mm256_abs_epi8(z.direction);
        if constexpr (T == S) {
            lo = hi = 1 + 2*((bits >> 12) & 7);
            z.offset = (bits & 32768 ? -1 : 1)*int(lo);
        } else {
            const unsigned sc = load<uint16_t>(w+48+2*(g/2)) >> (6*(g%2));
            lo = 1 + 2*(sc & 7);
            hi = 1 + 2*((sc >> 3) & 7);
            z.delta = quad(mask);
        }
    } else {
        auto p = w+2+8*g;
        if constexpr (T == XXS) {
            const unsigned bits = load<uint32_t>(p+4);
            lo = hi = 1 + 2*(bits >> 28);
            for (unsigned j=0; j<4; ++j) {
                grid[j] = iq2xxs_grid[p[j]];
                mask[j] = sign[(bits >> (7*j)) & 127];
            }
        } else {
            lo = 1 + 2*(w[66+g] & 15);
            hi = 1 + 2*(w[66+g] >> 4);
            for (unsigned j=0; j<4; ++j) {
                unsigned bits = load<uint16_t>(p+2*j);
                grid[j] = iq2xs_grid[bits & 511];
                mask[j] = sign[bits >> 9];
            }
        }
        z.magnitude = quad(grid);
        z.direction = quad(mask);
    }
    z.factor = _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(lo));
    return z;
}

// Every Q8_K block consumes 8 groups. Decode the codebook, scale and sign
// once per group, then broadcast to up to four independently routed tokens.
// Magnitudes <= 43, so pairwise sums cannot saturate int16. The scaled
// four-term lanes and 8-group accumulation are both bounded by int32.
template<unsigned T, unsigned R>
int tile(unsigned n, unsigned blocks, const byte *weights, const void *const *x, float *const *y) {
    for (unsigned row=0; row<n; ++row) {
        __m256 acc[R]{}, bias[R]{};
        float correction[R]{};
        for (unsigned b=0; b<blocks; ++b, weights+=bytes(T)) {
            const float wd = scale<T>(weights);
            __m256i main[R]{}, delta[R]{};
            int offset[R]{};
            for (unsigned g=0; g<8; ++g) {
                const Group z = decode<T>(weights,g);
                for (unsigned r=0; r<R; ++r) {
                    const auto *p = static_cast<const byte *>(x[r])+292*b;
                    auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+4+32*g));
                    auto pair = _mm256_maddubs_epi16(z.magnitude, _mm256_sign_epi8(q,z.direction));
                    main[r] = _mm256_add_epi32(main[r], _mm256_madd_epi16(pair,z.factor));
                    if constexpr (T == S) {
                        const byte *s = p+260+4*g;
                        offset[r] += z.offset*(load<int16_t>(s)+load<int16_t>(s+2));
                    }
                    if constexpr (T == M) {
                        auto pair2 = _mm256_maddubs_epi16(_mm256_set1_epi8(1),_mm256_sign_epi8(q,z.delta));
                        delta[r] = _mm256_add_epi32(delta[r],_mm256_madd_epi16(pair2,z.factor));
                    }
                }
            }
            for (unsigned r=0; r<R; ++r) {
                const float d = wd*load<float>(static_cast<const byte *>(x[r])+292*b);
                auto dv = _mm256_set1_ps(d);
                acc[r] = _mm256_fmadd_ps(dv,_mm256_cvtepi32_ps(main[r]),acc[r]);
                if constexpr (T == S) correction[r] = std::fma(d,float(offset[r]),correction[r]);
                if constexpr (T == M) bias[r] = _mm256_fmadd_ps(dv,_mm256_cvtepi32_ps(delta[r]),bias[r]);
            }
        }
        for (unsigned r=0; r<R; ++r) {
            float result = horizontal(acc[r]);
            if constexpr (T == S) result += 0.125f*correction[r];
            if constexpr (T == M) result += 0.125f*horizontal(bias[r]);
            if constexpr (T == XXS || T == XS) result *= 0.125f;
            if (!std::isfinite(result)) return 3;
            y[r][row] = result;
        }
    }
    return 0;
}

template<unsigned T>
int project(unsigned m, unsigned n, unsigned blocks, const byte *w, const void *const *x, float *const *y) {
    for (; m>=4; m-=4, x+=4, y+=4) if (tile<T,4>(n,blocks,w,x,y)) return 3;
    if (m>=2) {
        if (tile<T,2>(n,blocks,w,x,y)) return 3;
        m-=2; x+=2; y+=2;
    }
    return m ? tile<T,1>(n,blocks,w,x,y) : 0;
}
#pragma GCC pop_options
}

extern "C" int k2rt_iq_group_v1(unsigned t, unsigned m, unsigned n, unsigned k,
                                 const void *w, uint64_t wb, const void *const *x,
                                 uint64_t xb, float *const *y, uint64_t yb) {
    if (!bytes(t) || !m || m>65536 || !n || n>1048576 || !k || k%256 || k>1048576 ||
        !w || !x || !y || wb != uint64_t(bytes(t))*n*(k/256) || xb != 292*(k/256) || yb != 4*n) return 1;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
        return 2;
    for (unsigned r=0; r<m; ++r) {
        if (!x[r] || !y[r]) return 1;
        for (unsigned b=0; b<k/256; ++b) {
            const byte *p = static_cast<const byte *>(x[r])+292*b;
            if (!std::isfinite(load<float>(p)) || std::memchr(p+4,128,256)) return 3;
            for (unsigned g=0; g<16; ++g) {
                int sum = 0;
                for (unsigned j=0; j<16; ++j) sum += load<int8_t>(p+4+16*g+j);
                if (sum != load<int16_t>(p+260+2*g)) return 3;
            }
        }
    }
    auto f = t == S ? project<S> : t == M ? project<M> : t == XS ? project<XS> : project<XXS>;
    return f(m,n,k/256,static_cast<const byte *>(w),x,y);
}
