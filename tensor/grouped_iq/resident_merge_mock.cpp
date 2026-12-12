#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define __device__
#define __global__
#define __local__
#define _global_ptr_
#define K2RT_HOST_TRANSPORT

namespace {
unsigned cluster, core, workers;
uint64_t moved[3];
struct Region { uintptr_t base; size_t size; };
Region region[3];
unsigned cluster_id() { return cluster; }
unsigned core_id() { return core; }
unsigned core_num() { return workers; }

void mock_copy(const void *src, void *dst, size_t size, bool write) {
    const auto s = reinterpret_cast<uintptr_t>(src), d = reinterpret_cast<uintptr_t>(dst);
    if (s % 64 || d % 64 || size % 64) abort();
    const unsigned i = write ? 2 : size == 128 ? 0 : 1;
    const auto address = write ? d : s;
    if (address < region[i].base || size > region[i].size ||
        address - region[i].base > region[i].size - size) abort();
    moved[i] += size;
    memcpy(dst, src, size);
}
} // namespace

#define GM2LM(src,dst,bytes) mock_copy(src,dst,bytes,false)
#define LM2GM(src,dst,bytes) mock_copy(src,dst,bytes,true)
#include "resident_merge.xpu"

#ifdef _WIN32
#define K2RT_MOCK_EXPORT __declspec(dllexport)
#else
#define K2RT_MOCK_EXPORT
#endif

extern "C" K2RT_MOCK_EXPORT int mock_prepare(uint64_t generation, const uint32_t *ids,
        const uint32_t *physical, const float *weight, k2rt_expert_merge_route_v1 *route) {
    return k2rt_expert_merge_prepare_v1(generation, ids, physical, weight, route);
}

extern "C" K2RT_MOCK_EXPORT int mock_args(const k2rt_native_range_v1 *ranges, uint64_t *args) {
    return k2rt_expert_merge_args_v1(ranges, args);
}

extern "C" K2RT_MOCK_EXPORT int mock_check(uint64_t generation, const void *receipts, uint32_t bytes) {
    return k2rt_expert_merge_check_v1(generation, receipts, bytes);
}

extern "C" K2RT_MOCK_EXPORT void mock_merge(const void *route, const void *down, void *result,
        uint64_t *transfers, unsigned topology, uint32_t worker_mask) {
    alignas(64) uint32_t gm_route[K2RT_EXPERT_MERGE_ROUTE_BYTES / 4];
    alignas(64) float gm_down[K2RT_EXPERT_MERGE_DOWN_BYTES / 4];
    struct alignas(64) {
        uint32_t before[16], payload[K2RT_EXPERT_MERGE_RESULT_BYTES / 4], after[16];
    } gm_result;
    memset(&gm_result, 0x5a, sizeof gm_result);
    memcpy(gm_route, route, sizeof gm_route);
    memcpy(gm_down, down, sizeof gm_down);
    memcpy(gm_result.payload, result, sizeof gm_result.payload);
    region[0] = {reinterpret_cast<uintptr_t>(gm_route), sizeof gm_route};
    region[1] = {reinterpret_cast<uintptr_t>(gm_down), sizeof gm_down};
    region[2] = {reinterpret_cast<uintptr_t>(gm_result.payload), sizeof gm_result.payload};
    memset(moved, 0, sizeof moved);
    workers = topology;
    for (cluster = 0; cluster < 4; ++cluster) {
        for (core = 0; core < 5; ++core) {
            if (core == 4 || (worker_mask & (1u << (cluster * 4 + core)))) {
                k2rt_expert_merge_f32_v1(gm_route, gm_down, gm_result.payload);
            }
        }
    }
    for (uint32_t word : gm_result.before) if (word != 0x5a5a5a5au) abort();
    for (uint32_t word : gm_result.after) if (word != 0x5a5a5a5au) abort();
    memcpy(result, gm_result.payload, sizeof gm_result.payload);
    memcpy(transfers, moved, sizeof moved);
}
