#ifndef K2RT_QUEUE_H
#define K2RT_QUEUE_H
#include "k2rt.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Extension table 1.0. Available with the dispatch feature. No implicit
 * open, stream creation, allocation, copies or host wait. Use the thread
 * and owner that originally allocated and registered the operands.
 * QUEUE_GRAPH: the five borrowed payload addresses in slot order.
 * QUEUE_REGISTERED: the four exact registered buffer IDs and a zero.
 * owner is the original opaque handle, even when two PDs reuse an address.
 * All pointers must be valid for the call and mutually non-overlapping. */
enum { K2RT_QUEUE_GRAPH=1, K2RT_QUEUE_REGISTERED=2, K2RT_QUEUE_MAX_LAUNCHES=128 };
typedef struct {
    k2rt_context *owner;
    uint32_t kind, reserved;
    uint64_t operands[5];
} k2rt_queue_command_v1;
typedef struct {
    uint64_t owner_token, generation, stream, serial;
    uint32_t pd, through;
} k2rt_queue_ticket_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Append one or more complete commands to the current stream batch.
     * The full list is validated before setup. The combined tail is bounded
     * in launches (2 per GRAPH, 1 per REGISTERED). No snapshots of results
     * are made. Repeated writes to an output leave only the last value.
     * Success replaces *tail. Failure leaves *tail unchanged. An SDK fault
     * may have issued a prefix or an ambiguous last launch. Query the owner
     * and drain it in this case. Never replay. */
    k2rt_status (*submit)(k2rt_context*, const k2rt_queue_command_v1*, uint32_t count,
                          k2rt_queue_ticket_v1 *tail);
    /* Only the latest successful tail can wait. Tickets are non-owning,
     * invalidated on append, completion, drain or close. Dropping a ticket
     * does not release any resources. No timeout or cancellation. */
    k2rt_status (*wait)(k2rt_context*, const k2rt_queue_ticket_v1 *tail);
    /* Same owner state and completion proof as the base ABI. Query is not
     * a polling primitive. Successful drain retires any failed owner. */
    k2rt_status (*query)(k2rt_context*, k2rt_state_v1*);
    k2rt_status (*drain)(k2rt_context*);
} k2rt_queue_api_v1;
k2rt_status k2rt_queue_get_api(const k2rt_request*, void *destination, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
