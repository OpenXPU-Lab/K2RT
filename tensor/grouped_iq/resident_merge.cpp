#include "resident_merge_impl.h"
#include <string.h>

extern "C" k2rt_status k2rt_expert_merge_prepare_v1(uint64_t generation,
        const uint32_t *router_ids, const uint32_t *physical_ids, const float *weights,
        k2rt_expert_merge_route_v1 *out) {
    if (!router_ids || !physical_ids || !weights || !out) return K2RT_INVALID;
    k2rt_expert_merge_route_v1 route{};
    route.magic = K2RT_EXPERT_MERGE_MAGIC;
    route.version = K2RT_EXPERT_MERGE_VERSION;
    route.generation_lo = uint32_t(generation);
    route.generation_hi = uint32_t(generation >> 32);
    memcpy(route.router_ids, router_ids, sizeof(route.router_ids));
    memcpy(route.physical_ids, physical_ids, sizeof(route.physical_ids));
    memcpy(route.weight_bits, weights, sizeof(route.weight_bits));
    uint32_t planes[K2RT_EXPERT_MERGE_SLOTS];
    if (!merge_map(route, planes)) return K2RT_INVALID;
    *out = route;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_expert_merge_args_v1(const k2rt_native_range_v1 ranges[3], uint64_t args[3]) {
    if (!ranges || !args) return K2RT_INVALID;
    constexpr uint64_t lengths[] = {K2RT_EXPERT_MERGE_ROUTE_BYTES, K2RT_EXPERT_MERGE_DOWN_BYTES,
                                    K2RT_EXPERT_MERGE_RESULT_BYTES};
    for (unsigned i = 0; i < 3; ++i) {
        const auto &x = ranges[i];
        if (!x.address || x.address % 64 || x.bytes != lengths[i] || x.address > UINT64_MAX - x.bytes ||
            !x.owner || x.owner != ranges[0].owner || !x.id) return K2RT_INVALID;
        for (unsigned j = 0; j < i; ++j) {
            const auto &y = ranges[j];
            if (x.id == y.id || (x.address < y.address + y.bytes && y.address < x.address + x.bytes)) {
                return K2RT_INVALID;
            }
        }
    }
    for (unsigned i = 0; i < 3; ++i) args[i] = ranges[i].address;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_expert_merge_check_v1(uint64_t generation, const void *receipts,
                                                  uint32_t receipt_bytes) {
    if (!generation || !receipts || receipt_bytes != K2RT_EXPERT_MERGE_RECEIPT_BYTES) return K2RT_INVALID;
    k2rt_expert_merge_receipt_v1 lines[K2RT_EXPERT_MERGE_WORKERS];
    memcpy(lines, receipts, sizeof(lines));
    return merge_receipts(generation, lines) ? K2RT_OK : K2RT_BACKEND;
}
