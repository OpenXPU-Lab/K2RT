#pragma once
#include "../kl1_projection_simd/host.h"
#include <array>

#define GM2LM stacked_load
#define LM2GM stacked_store

struct StackedAudit {
    std::array<HostRegion, 3> inputs;
    HostRegion output;
    size_t loads, load_bytes, stores, store_bytes;
};
extern thread_local StackedAudit stacked_audit;

inline void stacked_load(const void *global, void *local, size_t bytes) {
    assert(bytes && bytes <= 1024 && bytes % 64 == 0);
    assert(((reinterpret_cast<uintptr_t>(global) | reinterpret_cast<uintptr_t>(local)) & 63) == 0);
    bool found = false;
    for (const auto &input : stacked_audit.inputs) found |= input.contains(global, bytes);
    assert(found);
    std::memcpy(local, global, bytes);
    ++stacked_audit.loads;
    stacked_audit.load_bytes += bytes;
}

inline void stacked_store(const void *local, void *global, size_t bytes) {
    assert(bytes && bytes <= 1024 && bytes % 64 == 0);
    assert(((reinterpret_cast<uintptr_t>(global) | reinterpret_cast<uintptr_t>(local)) & 63) == 0);
    assert(stacked_audit.output.contains(global, bytes));
    std::memcpy(global, local, bytes);
    ++stacked_audit.stores;
    stacked_audit.store_bytes += bytes;
}
