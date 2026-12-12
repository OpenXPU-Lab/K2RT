#include "host.h"

#include <cstring>

#define K2RT_OFFLINE_MOCK
#define __device__
#define __global__
#define __local__
#define _global_ptr_

namespace {
thread_local K2rtQuantGeometry geometry;
thread_local K2rtQuantCopy copy_hook;
thread_local void *copy_context;

unsigned cluster_num() { return geometry.clusters; }
unsigned core_num() { return geometry.cores; }
unsigned cluster_id() { return geometry.cluster; }
unsigned core_id() { return geometry.core; }

void transfer(bool to_gm, void *dst, const void *src, std::size_t size) {
    if (copy_hook) copy_hook(copy_context, to_gm, dst, src, size);
    else std::memcpy(dst, src, size);
}

void GM2LM(const void *src, void *dst, std::size_t size) { transfer(false, dst, src, size); }
void LM2GM(const void *src, void *dst, std::size_t size) { transfer(true, dst, src, size); }
}

#define ENTRY embed8_worker
#include "embedding.xpu"
#undef ENTRY

#define QUANT 8
#define BATCHED 0
#define ENTRY gemv8_worker
#include "projection.xpu"
#undef ENTRY
#undef BATCHED
#define BATCHED 1
#define ENTRY gemm8_worker
#include "projection.xpu"
#undef ENTRY
#undef BATCHED
#undef QUANT
#undef K2RT_ACTIVE_CORES

#define K2RT_ACTIVE_CORES 16
#define QUANT 8
#define BATCHED 0
#define ENTRY gemv8_full_worker
#include "projection.xpu"
#undef ENTRY
#undef BATCHED
#define BATCHED 1
#define ENTRY gemm8_full_worker
#include "projection.xpu"
#undef ENTRY
#undef BATCHED
#undef QUANT
#undef K2RT_ACTIVE_CORES

#define QUANT 4
#define BATCHED 0
#define ENTRY gemv4_worker
#include "projection.xpu"
#undef ENTRY
#undef BATCHED
#define BATCHED 1
#define ENTRY gemm4_worker
#include "projection.xpu"
#undef ENTRY
#undef BATCHED
#undef QUANT
#undef K2RT_ACTIVE_CORES

void k2rt_quant_host_worker(K2rtQuantKernel kernel, const unsigned char *w, const void *input, float *y,
                            unsigned n, unsigned k, unsigned t, K2rtQuantGeometry launch,
                            K2rtQuantCopy copy, void *context) {
    geometry = launch;
    copy_hook = copy;
    copy_context = context;
    const float *x = static_cast<const float *>(input);
    switch (kernel) {
        case K2rtQuantKernel::Embed8: embed8_worker(w, static_cast<const int *>(input), y, n, k, t); break;
        case K2rtQuantKernel::Gemv8: gemv8_worker(w, x, y, n, k, t); break;
        case K2rtQuantKernel::Gemm8: gemm8_worker(w, x, y, n, k, t); break;
        case K2rtQuantKernel::Gemv4: gemv4_worker(w, x, y, n, k, t); break;
        case K2rtQuantKernel::Gemm4: gemm4_worker(w, x, y, n, k, t); break;
        case K2rtQuantKernel::Gemv8Full: gemv8_full_worker(w, x, y, n, k, t); break;
        case K2rtQuantKernel::Gemm8Full: gemm8_full_worker(w, x, y, n, k, t); break;
    }
    copy_hook = nullptr;
    copy_context = nullptr;
}

namespace {
void run(K2rtQuantKernel kernel, const unsigned char *w, const void *input, float *y,
         unsigned n, unsigned k, unsigned t, unsigned active_cores = 4) {
    const int count = static_cast<int>(4 * active_cores);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n >= 256)
#endif
    for (int i = 0; i < count; ++i) {
        unsigned worker = static_cast<unsigned>(i);
        k2rt_quant_host_worker(kernel, w, input, y, n, k, t,
                               {4, 16, worker / active_cores, worker % active_cores});
    }
}
}

extern "C" void k2rt_v03_embed_q8(
        const unsigned char *w, const int *ids, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Embed8, w, ids, y, n, k, t);
}

extern "C" void k2rt_v03_gemv_q8(
        const unsigned char *w, const float *x, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Gemv8, w, x, y, n, k, t);
}

extern "C" void k2rt_v03_gemm_q8(
        const unsigned char *w, const float *x, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Gemm8, w, x, y, n, k, t);
}

extern "C" void k2rt_v03_gemv_q4(
        const unsigned char *w, const float *x, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Gemv4, w, x, y, n, k, t);
}

extern "C" void k2rt_v03_gemm_q4(
        const unsigned char *w, const float *x, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Gemm4, w, x, y, n, k, t);
}

extern "C" void k2rt_v03_gemv_q8_full(
        const unsigned char *w, const float *x, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Gemv8Full, w, x, y, n, k, t, 16);
}

extern "C" void k2rt_v03_gemm_q8_full(
        const unsigned char *w, const float *x, float *y, unsigned n, unsigned k, unsigned t) {
    run(K2rtQuantKernel::Gemm8Full, w, x, y, n, k, t, 16);
}
