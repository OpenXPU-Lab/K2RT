#pragma once

#include <barrier>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#define __global__
#define __device__
#define __local__
#define __shared__ static
#define __64byte_aligned__ __attribute__((aligned(64)))
#define _global_ptr_

struct Isa8Lane {
    unsigned cluster, core, cluster_count, core_count;
    std::barrier<> *barrier;
    const unsigned *x;
    size_t x_words;
    unsigned *witness;
    size_t witness_words;
    size_t syncs, gm_loads, gm_words, gm_stores, sm_loads, sm_words, sm_stores, fences;
};
extern thread_local Isa8Lane lane;

inline unsigned cluster_id() { return lane.cluster; }
inline unsigned core_id() { return lane.core; }
inline unsigned cluster_num() { return lane.cluster_count; }
inline unsigned core_num() { return lane.core_count; }
inline void sync() { ++lane.syncs; lane.barrier->arrive_and_wait(); }
inline void mfence() { ++lane.fences; }

inline void dma(const unsigned *source, unsigned *target, size_t bytes) {
    assert(source && target && bytes && bytes % 64 == 0);
    assert(((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(target)) & 63U) == 0);
    std::memcpy(target, source, bytes);
}
inline void GM2LM(const unsigned *source, unsigned *target, size_t bytes) {
    assert(source >= lane.x && source + bytes / 4 <= lane.x + lane.x_words);
    ++lane.gm_loads;
    lane.gm_words += bytes / 4;
    dma(source, target, bytes);
}
inline void LM2GM(const unsigned *source, unsigned *target, size_t bytes) {
    assert(target >= lane.witness && target + bytes / 4 <= lane.witness + lane.witness_words);
    ++lane.gm_stores;
    dma(source, target, bytes);
}
inline void __builtin_xpu_lm2sm(unsigned *target, int offset, const unsigned *source, size_t bytes) {
    assert(offset == 0);
    ++lane.sm_stores;
    dma(source, target, bytes);
}
inline void __builtin_xpu_sm2lm(unsigned *target, const unsigned *source, int offset, size_t bytes) {
    assert(offset == 0);
    ++lane.sm_loads;
    lane.sm_words += bytes / 4;
    dma(source, target, bytes);
}
