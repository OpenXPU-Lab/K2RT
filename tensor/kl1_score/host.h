#pragma once
#include "../kl1_projection_simd/host.h"
#include <array>

#define GM2LM score_load
#define LM2GM score_store

struct ScoreAudit {
    std::array<HostRegion, 2> inputs;
    HostRegion output;
    std::size_t loads, load_bytes, stores, store_bytes;
};
extern thread_local ScoreAudit score_audit;

inline void score_load(const void *source, void *target, std::size_t bytes) {
    assert(bytes && bytes <= 1024 && bytes % 64 == 0);
    assert(((reinterpret_cast<std::uintptr_t>(source) | reinterpret_cast<std::uintptr_t>(target)) & 63) == 0);
    assert(score_audit.inputs[0].contains(source, bytes) || score_audit.inputs[1].contains(source, bytes));
    std::memcpy(target, source, bytes);
    ++score_audit.loads;
    score_audit.load_bytes += bytes;
}

inline void score_store(const void *source, void *target, std::size_t bytes) {
    assert(bytes && bytes <= 1024 && bytes % 64 == 0);
    assert(((reinterpret_cast<std::uintptr_t>(source) | reinterpret_cast<std::uintptr_t>(target)) & 63) == 0);
    assert(score_audit.output.contains(target, bytes));
    std::memcpy(target, source, bytes);
    ++score_audit.stores;
    score_audit.store_bytes += bytes;
}
