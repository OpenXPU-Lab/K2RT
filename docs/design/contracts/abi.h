#ifndef K2RT_ABI_DESIGN_V1_H
#define K2RT_ABI_DESIGN_V1_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Design fixture. Status is a signed 32-bit ABI value; handles are opaque.
   Prefix size negotiation happens before any device or SDK operation. */
typedef struct k2rt_context k2rt_context;
typedef struct k2rt_list k2rt_list;
typedef struct k2rt_ticket k2rt_ticket;
typedef int32_t k2rt_status;
typedef struct {
    uint32_t major, minor_min, minor_max, reserved;
    uint32_t table_capacity;
} k2rt_request;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*submit)(k2rt_context*, const k2rt_list*, k2rt_ticket**);
    k2rt_status (*wait)(k2rt_ticket*, uint64_t timeout_ns);
    void (*ticket_release)(k2rt_ticket*);
    /* Added in minor 1; callers only read it if minor >= 1. */
    k2rt_status (*ticket_query)(const k2rt_ticket*, uint32_t* state);
} k2rt_api_v1;
/* Call with a live aligned destination of table_capacity bytes. On error
   destination stays untouched and *written is set to zero. Host ABI is LP64
   in this fixture. This declaration negotiates the table, not capabilities. */
k2rt_status k2rt_get_api(const k2rt_request*, void *destination, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif

