#ifndef K2RT_EXCHANGE_H
#define K2RT_EXCHANGE_H
#include "k2rt_buffer.h"
#include "k2rt_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Independent tensor exchange table 1.0, using a non-graph Rust owner.
 * Tokens are process-local and unique to the opening context and thread.
 * Borrowing and retaining only pin storage. They issue no copies or kernels.
 * A consumer taking ownership calls retain to get its own token and releases
 * it before the owner closes. A live token makes buffer close return BUSY.
 * All inputs and outputs must be valid, aligned and non-overlapping. */
enum {
    K2RT_EXCHANGE_MAX_RANK = 8,
    K2RT_EXCHANGE_U8 = 1, K2RT_EXCHANGE_I8 = 2,
    K2RT_EXCHANGE_F16 = 3, K2RT_EXCHANGE_BF16 = 4,
    K2RT_EXCHANGE_F32 = 5, K2RT_EXCHANGE_I32 = 6, K2RT_EXCHANGE_I64 = 7
};
enum { K2RT_EXCHANGE_SOURCE_BUFFER = 1, K2RT_EXCHANGE_SOURCE_POOL = 2 };
enum {
    K2RT_EXCHANGE_CAP_BUFFER = 1,
    K2RT_EXCHANGE_CAP_POOL = 2,
    K2RT_EXCHANGE_CAP_SCOPED_ADDRESS = 4
};

typedef uint64_t k2rt_exchange_view;
typedef struct {
    uint32_t dtype, rank, reserved[2];
    /* Offset of logical element [0,...,0] from the source's first byte.
     * Offsets and strides use bytes. Negative and zero strides are allowed.
     * Set inactive axes and reserved fields to zero. Rank zero is scalar.
     * A zero dimension is empty and touches no bytes. */
    uint64_t offset, shape[K2RT_EXCHANGE_MAX_RANK];
    int64_t strides[K2RT_EXCHANGE_MAX_RANK];
} k2rt_exchange_layout_v1;

typedef struct {
    k2rt_exchange_layout_v1 layout;
    /* Bounding byte interval relative to the backing buffer or pool lease.
     * May include holes between touched elements. For empty layouts,
     * span_offset equals layout.offset and span_bytes is zero. */
    uint64_t owner, generation, stream, span_offset, span_bytes;
    uint32_t pd, source;
} k2rt_exchange_info_v1;

typedef struct {
    /* These flags describe runtime interfaces, not physical capabilities.
     * POOL is present after arena creation. SCOPED_ADDRESS is absent for
     * compute-provider owners. No flag implies peer access or events. */
    uint64_t owner, capabilities, live_views, peak_views, published_views, retired_views;
    k2rt_state_v1 state;
} k2rt_exchange_stats_v1;

/* Trusted callback. origin is a device address for element [0,...,0], or
 * zero for an empty view. info and address are borrowed only for the call.
 * Never dereference the address on the host, persist it, write through it,
 * initiate work that could retain it after return, reenter the runtime, or
 * unwind across this boundary. A callback that cannot satisfy these rules
 * uses only the opaque token and metadata API. */
typedef int32_t (*k2rt_exchange_visitor_v1)(void *user, uint64_t origin,
                                          const k2rt_exchange_info_v1 *info);

typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Producer guarantees validity of the ordinary buffer's contents.
     * For pooled storage, the arena must already mark the lease ready.
     * Managed write destinations overlapping the backing are blocked
     * conservatively at whole-buffer or whole-lease granularity. Legacy
     * addresses obtained outside this table remain a trusted alias boundary.
     * No out-of-band write may overlap a borrowed backing. */
    k2rt_status (*borrow_buffer)(k2rt_context*, uint64_t buffer_id,
                                const k2rt_exchange_layout_v1*, k2rt_exchange_view*);
    k2rt_status (*borrow_pool)(k2rt_context*, const k2rt_pool_lease_v1*,
                              const k2rt_exchange_layout_v1*, k2rt_exchange_view*);
    k2rt_status (*retain)(k2rt_context*, k2rt_exchange_view, k2rt_exchange_view*);
    /* Metadata remains queryable even if the owner is busy or faulted. */
    k2rt_status (*info)(k2rt_context*, k2rt_exchange_view, k2rt_exchange_info_v1*);
    /* Requires an idle, healthy owner. visitor_status is written only if
     * invoked. Its value is from the callback, separate from runtime status. */
    k2rt_status (*with_address)(k2rt_context*, k2rt_exchange_view,
                                k2rt_exchange_visitor_v1, void*, int32_t *visitor_status);
    /* Wait or drain in-flight work before releasing. On consuming release
     * the token is cleared, including if the backing's release fails. */
    k2rt_status (*release)(k2rt_context*, k2rt_exchange_view*);
    k2rt_status (*stats)(k2rt_context*, k2rt_exchange_stats_v1*);
} k2rt_exchange_api_v1;

k2rt_status k2rt_exchange_get_api(const k2rt_request*, void *destination, uint32_t *written);

#ifdef __cplusplus
}
#endif
#endif
