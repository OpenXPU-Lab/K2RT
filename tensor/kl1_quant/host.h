#pragma once

#include <cstddef>

extern "C" {
void k2rt_v03_embed_q8(const unsigned char *, const int *, float *, unsigned, unsigned, unsigned);
void k2rt_v03_gemv_q8(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void k2rt_v03_gemm_q8(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void k2rt_v03_gemv_q4(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void k2rt_v03_gemm_q4(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void k2rt_v03_gemv_q8_full(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void k2rt_v03_gemm_q8_full(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
}

enum class K2rtQuantKernel { Embed8, Gemv8, Gemm8, Gemv4, Gemm4, Gemv8Full, Gemm8Full };

struct K2rtQuantGeometry {
    unsigned clusters;
    unsigned cores;
    unsigned cluster;
    unsigned core;
};

// The optional callback replaces memcpy so callers can check addresses before memory is touched.
using K2rtQuantCopy = void (*)(void *context, bool to_gm, void *dst, const void *src, std::size_t size);
void k2rt_quant_host_worker(K2rtQuantKernel kernel, const unsigned char *w, const void *input, float *y,
                            unsigned n, unsigned k, unsigned t, K2rtQuantGeometry geometry,
                            K2rtQuantCopy copy = nullptr, void *context = nullptr);
