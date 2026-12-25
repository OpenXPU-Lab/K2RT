#ifndef K2RT_CORE_H
#define K2RT_CORE_H
#include "k2rt.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One negotiated directory per loaded runtime. Bits name available host
 * contracts, never installed hardware, models or qualified kernels.
 * A client requests exactly one table at a time. Use the matching v1
 * header for its size and type. The owner and ticket rules of that table
 * apply unchanged. Never mix tables from different runtime libraries. */
enum {
    K2RT_CORE_BUFFER = 1u << 0,
    K2RT_CORE_POOL = 1u << 1,
    K2RT_CORE_POOL_COMPUTE = 1u << 2,
    K2RT_CORE_POOL_BATCH = 1u << 3,
    K2RT_CORE_TENSOR_POOL = 1u << 4,
    K2RT_CORE_TENSOR_COPY = 1u << 5,
    K2RT_CORE_EXCHANGE = 1u << 6,
    K2RT_CORE_CARD_PLAN = 1u << 7,
    K2RT_CORE_DISPATCH = 1u << 8,
    K2RT_CORE_QUEUE = 1u << 9,
    K2RT_CORE_Q = 1u << 10
};
typedef struct {
    uint32_t major, minor, bytes, reserved;
    uint64_t capabilities;
    k2rt_status (*query)(uint32_t table, const k2rt_request *request,
                         void *destination, uint32_t *written);
} k2rt_core_api_v1;

/* A single known but unavailable bit returns K2RT_UNSUPPORTED. Zero and
 * multi-bit requests return K2RT_INVALID. Failure preserves destination,
 * and sets *written to zero if supplied. Use aligned, disjoint objects. */
k2rt_status k2rt_core_get_api(const k2rt_request*, void*, uint32_t*);

#ifdef __cplusplus
}
#endif
#endif
