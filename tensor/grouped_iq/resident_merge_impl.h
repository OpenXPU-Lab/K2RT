#ifndef K2RT_RESIDENT_EXPERT_MERGE_IMPL_H
#define K2RT_RESIDENT_EXPERT_MERGE_IMPL_H

#include "resident_merge.h"

#ifndef K2RT_EXPERT_MERGE_INLINE
#define K2RT_EXPERT_MERGE_INLINE static inline
#endif

static_assert(sizeof(float) == 4 && sizeof(uint32_t) == 4, "requires binary32-sized words");
static_assert(sizeof(k2rt_expert_merge_route_v1) == K2RT_EXPERT_MERGE_ROUTE_BYTES, "route ABI");
static_assert(sizeof(k2rt_expert_merge_receipt_v1) == 64, "receipt ABI");

K2RT_EXPERT_MERGE_INLINE bool merge_finite(uint32_t bits) {
    return (bits & 0x7f800000u) != 0x7f800000u;
}

K2RT_EXPERT_MERGE_INLINE bool merge_map(const k2rt_expert_merge_route_v1 &route,
                                        uint32_t planes[K2RT_EXPERT_MERGE_SLOTS]) {
    if (route.magic != K2RT_EXPERT_MERGE_MAGIC || route.version != K2RT_EXPERT_MERGE_VERSION ||
        !(route.generation_lo | route.generation_hi)) return false;
    for (unsigned i = 0; i < 4; ++i) {
        if (route.reserved[i]) return false;
    }
    uint32_t used = 0, nonzero = 0;
    for (unsigned slot = 0; slot < K2RT_EXPERT_MERGE_SLOTS; ++slot) {
        const uint32_t id = route.router_ids[slot], weight = route.weight_bits[slot];
        const uint32_t magnitude = weight & 0x7fffffffu;
        if (id >= K2RT_EXPERT_MERGE_EXPERTS || !merge_finite(weight) ||
            ((weight >> 31) && magnitude)) return false;
        nonzero |= magnitude;
        unsigned plane = 0;
        while (plane < K2RT_EXPERT_MERGE_SLOTS && route.physical_ids[plane] != id) ++plane;
        if (plane == K2RT_EXPERT_MERGE_SLOTS || (used & (1u << plane))) return false;
        used |= 1u << plane;
        planes[slot] = plane;
    }
    return nonzero != 0;
}

K2RT_EXPERT_MERGE_INLINE bool merge_receipts(uint64_t generation,
                                               const k2rt_expert_merge_receipt_v1 *receipts) {
    if (!generation) return false;
    for (unsigned worker = 0; worker < K2RT_EXPERT_MERGE_WORKERS; ++worker) {
        const auto &receipt = receipts[worker];
        if (receipt.magic != K2RT_EXPERT_MERGE_MAGIC || receipt.version != K2RT_EXPERT_MERGE_VERSION ||
            receipt.generation_lo != uint32_t(generation) || receipt.generation_hi != uint32_t(generation >> 32) ||
            receipt.worker != worker || receipt.status != K2RT_EXPERT_MERGE_COMPLETE) return false;
        for (unsigned i = 0; i < 10; ++i) {
            if (receipt.reserved[i]) return false;
        }
    }
    return true;
}

#endif
