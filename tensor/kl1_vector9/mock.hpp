#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>

#define __device__
#define __global__
#define __local__
#define _global_ptr_

extern unsigned mock_cluster, mock_core;
extern uint64_t mock_loads, mock_stores, mock_vectors;
extern uint64_t mock_overlap;
extern const void *mock_dma_source;
extern void *mock_dma_target;
extern size_t mock_dma_size;
extern uintptr_t mock_high;
void check_global(const void *pointer, size_t bytes);

inline unsigned cluster_id() { return mock_cluster; }
inline unsigned core_id() { return mock_core; }
inline unsigned cluster_num() { return 4; }
inline unsigned core_num() { return 16; }

inline void GM2LM(const void *source, void *destination, size_t bytes) {
    assert(!mock_dma_size);
    check_global(source, bytes);
    assert(!(reinterpret_cast<uintptr_t>(destination) % 64));
    std::memcpy(destination, source, bytes);
    ++mock_loads;
}

inline void LM2GM(const void *source, void *destination, size_t bytes) {
    assert(!mock_dma_size);
    check_global(destination, bytes);
    assert(!(reinterpret_cast<uintptr_t>(source) % 64));
    std::memcpy(destination, source, bytes);
    ++mock_stores;
}

inline uintptr_t highptr(const void *address) { return reinterpret_cast<uintptr_t>(address) >> 32; }

inline void cfg_haddr(uintptr_t high) {
    assert(!mock_dma_size);
    mock_high = high;
}

inline void GM2LM_ASYNC(const void *source, void *destination, size_t bytes) {
    check_global(source, bytes);
    assert(!mock_dma_size && mock_high == highptr(source) && !(reinterpret_cast<uintptr_t>(destination) % 64));
    mock_dma_source = source;
    mock_dma_target = destination;
    mock_dma_size = bytes;
    ++mock_loads;
}

inline void mfence() {
    if (mock_dma_size) std::memcpy(mock_dma_target, mock_dma_source, mock_dma_size);
    mock_dma_size = 0;
}

inline void check_local(const void *pointer, size_t bytes) {
    if (!mock_dma_size) return;
    const uintptr_t pos = reinterpret_cast<uintptr_t>(pointer), dma = reinterpret_cast<uintptr_t>(mock_dma_target);
    assert(pos + bytes <= dma || dma + mock_dma_size <= pos);
}

inline void _x256_vvadd_ls(const float *a, const float *b, float *y) {
    assert(a != y && b != y);
    check_local(a, 32);
    check_local(b, 32);
    check_local(y, 32);
    if (mock_dma_size) ++mock_overlap;
    for (unsigned i = 0; i < 8; ++i) y[i] = a[i] + b[i];
    ++mock_vectors;
}

inline void _x256_vvxor_ls(const int *a, const int *b, int *y) {
    assert(a != y && b != y);
    for (unsigned i = 0; i < 8; ++i) y[i] = a[i] ^ b[i];
    ++mock_vectors;
}
