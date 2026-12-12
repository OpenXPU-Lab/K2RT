#ifndef K2RT_DISPATCH_H
#define K2RT_DISPATCH_H
#include "k2rt_buffer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Optional single-dispatch extension for a buffer owner. The backend must
 * validate the selected image, device capabilities, argument layout and
 * allocation sizes before launch (the runtime cannot infer kernel shapes).
 * Bind via a checked code view first. Keep that binding immutable. run pins
 * the entire owner before launch, then waits on its stream exactly once.
 * On any backend error inspect the buffer table's query/drain/close. */
/* Supplied once by the trusted backend after verifying and binding the
 * kernel. Exact physical lengths include any caller-initialized padding. */
typedef struct {
    uint64_t x_bytes, w_bytes, y_bytes, code_bytes, code_address;
} k2rt_binding_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*run)(k2rt_context*, uint64_t x_id, uint64_t w_id,
                        uint64_t y_id, uint64_t code_id);
    k2rt_status (*bind)(k2rt_context*, uint64_t x_id, uint64_t w_id,
                        uint64_t y_id, uint64_t code_id, const k2rt_binding_v1*);
} k2rt_dispatch_api_v1;
k2rt_status k2rt_dispatch_get_api(const k2rt_request*, void *destination, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
