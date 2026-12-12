#ifndef K2RT_BUFFER_H
#define K2RT_BUFFER_H
#include "k2rt.h"
#ifdef __cplusplus
extern "C" {
#endif
/* General device buffers v1.0. Independent of the quantized graph table.
 * The same checked backend is used; setup/launch may be NULL here.
 * Up to 32 live, 64-byte aligned allocations per owner. Backend slots
 * 0..31 may be reused. Buffer ids are process-local, not device addresses.
 * All operations take the opening thread. Cross-owner ids are rejected.
 * Transfers are synchronous on success. Failure can require explicit drain.
 * A view borrows its allocation; retain a reference for its entire use.
 * Foreign device memory import and peer access are unsupported in 1.0.
 * Never enqueue external work using a borrowed address without independently
 * pinning all references until proven complete. */
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*open)(const k2rt_backend_v1*, k2rt_context**);
    k2rt_status (*alloc)(k2rt_context*, uint64_t bytes, uint64_t *id);
    k2rt_status (*retain)(k2rt_context*, uint64_t id);
    /* Clear the supplied reference when consumed, including on SDK failure. */
    k2rt_status (*release)(k2rt_context*, uint64_t *id);
    k2rt_status (*upload)(k2rt_context*, uint64_t id, uint64_t offset, const void*, uint64_t bytes);
    k2rt_status (*download)(k2rt_context*, uint64_t id, uint64_t offset, void*, uint64_t bytes);
    k2rt_status (*view)(k2rt_context*, uint64_t id, uint64_t offset, uint64_t bytes, uint64_t *addr);
    k2rt_status (*query)(k2rt_context*, k2rt_state_v1*);
    k2rt_status (*drain)(k2rt_context*);
    /* Consuming close revokes remaining buffer ids and legacy raw views.
     * Returns BUSY while checked tensor-exchange tokens are live. */
    k2rt_status (*close)(k2rt_context**, k2rt_state_v1*);
} k2rt_buffer_api_v1;
k2rt_status k2rt_buffer_get_api(const k2rt_request*, void *destination, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
