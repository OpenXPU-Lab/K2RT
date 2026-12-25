#include <cstddef>
#include <cstdint>
#include <cstring>

#define K2RT_V03_HOST 1
#define __device__
#define __local__
#define _global_ptr_

static thread_local unsigned host_worker;
static unsigned cluster_id() { return host_worker / 4; }
static unsigned core_id() { return host_worker % 4; }
static unsigned core_num() { return 16; }

#ifdef K2RT_V03_DMA_AUDIT
#include <cstdlib>
#include <cstdio>

namespace {
struct Span {
    const void *base;
    std::size_t bytes;
};
Span read_spans[3];
Span write_span;
std::size_t read_bytes, write_bytes, read_calls, write_calls;

bool contains(Span span, const void *address, std::size_t bytes) {
    const auto start = reinterpret_cast<std::uintptr_t>(span.base);
    const auto at = reinterpret_cast<std::uintptr_t>(address);
    return at >= start && bytes <= span.bytes && at - start <= span.bytes - bytes;
}

void audit(bool writing, const void *global, const void *local, std::size_t bytes) {
    const auto both = reinterpret_cast<std::uintptr_t>(global) | reinterpret_cast<std::uintptr_t>(local);
    const bool in_span = writing ? contains(write_span, global, bytes) :
                         contains(read_spans[0], global, bytes) ||
                         contains(read_spans[1], global, bytes) ||
                         contains(read_spans[2], global, bytes);
    if (!bytes || bytes > 1024 || ((both | bytes) & 63) || !in_span) {
        std::fprintf(stderr, "invalid mock DMA %s at %p from/to local %p for %zu bytes\n",
                     writing ? "store" : "load", global, local, bytes);
        std::abort();
    }
    if (writing) {
        write_bytes += bytes;
        ++write_calls;
    } else {
        read_bytes += bytes;
        ++read_calls;
    }
}
}

extern "C" void k2rt_v03_ops_dma_spans(
        const void *a, std::size_t a_bytes, const void *b, std::size_t b_bytes,
        const void *c, std::size_t c_bytes, const void *d, std::size_t d_bytes) {
    read_spans[0] = {a, a_bytes};
    read_spans[1] = {b, b_bytes};
    read_spans[2] = {c, c_bytes};
    write_span = {d, d_bytes};
    read_bytes = write_bytes = read_calls = write_calls = 0;
}

extern "C" void k2rt_v03_ops_dma_counts(std::size_t out[4]) {
    out[0] = read_calls;
    out[1] = read_bytes;
    out[2] = write_calls;
    out[3] = write_bytes;
}
#endif

static void GM2LM(const void *global, void *local, std::size_t bytes) {
#ifdef K2RT_V03_DMA_AUDIT
    audit(false, global, local, bytes);
#endif
    std::memcpy(local, global, bytes);
}

static void LM2GM(const void *local, void *global, std::size_t bytes) {
#ifdef K2RT_V03_DMA_AUDIT
    audit(true, global, local, bytes);
#endif
    std::memcpy(global, local, bytes);
}

#include "ops.xpu"

template <class Work>
static void dispatch(Work work) {
#if defined(_OPENMP) && !defined(K2RT_V03_DMA_AUDIT)
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < static_cast<int>(k2rt_ops::worker_count); ++i) {
        host_worker = static_cast<unsigned>(i);
        work();
    }
}

#define K2RT_WRAP_3_1(name) \
    extern "C" void k2rt_v03_##name(const float *x, const float *w, float *y, unsigned t) { \
        dispatch([&]{ work_##name(x, w, y, t); }); \
    }
#define K2RT_WRAP_3_2(name) \
    extern "C" void k2rt_v03_##name(const float *x, const float *w, float *y, unsigned t, unsigned p) { \
        dispatch([&]{ work_##name(x, w, y, t, p); }); \
    }

K2RT_WRAP_3_1(rms)
K2RT_WRAP_3_1(add)
K2RT_WRAP_3_1(silu_mul)
K2RT_WRAP_3_1(rope_q)
K2RT_WRAP_3_2(cache_append)
K2RT_WRAP_3_2(attention_scores)
K2RT_WRAP_3_2(attention_values)

extern "C" void k2rt_v03_rope_k_append(
        const float *past, const float *x, const float *coeff, float *y, unsigned t, unsigned p) {
    dispatch([&]{ work_rope_k_append(past, x, coeff, y, t, p); });
}

extern "C" void k2rt_v03_causal_softmax(const float *x, float *y, unsigned t, unsigned p) {
    dispatch([&]{ work_causal_softmax(x, y, t, p); });
}
