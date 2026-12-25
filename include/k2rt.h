#ifndef K2RT_H
#define K2RT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* K2RT 1.0, fixed two-dispatch profile. All calls use the opening thread.
 * Context handles are opaque tokens, never dereference or free them.
 * Callers supply valid, aligned, non-overlapping inputs and outputs.
 * No callback may unwind across the ABI, reenter, or unload either library. */
typedef struct k2rt_context k2rt_context;
typedef int32_t k2rt_status;
enum {
    K2RT_OK=0, K2RT_INVALID=-1, K2RT_VERSION=-2, K2RT_BUSY=-3,
    K2RT_OWNER=-4, K2RT_FAILED=-5, K2RT_BACKEND=-6, K2RT_RELEASE=-7,
    K2RT_NOMEM=-8, K2RT_UNSUPPORTED=-9, K2RT_ALREADY_OWNED=-10
};
enum { K2RT_IDLE=0, K2RT_UPLOAD=1, K2RT_STREAM=2, K2RT_DOWNLOAD=3 };
enum {
    K2RT_OP_NONE=0, K2RT_OP_CHECK=1, K2RT_OP_ALLOC=2, K2RT_OP_UPLOAD=3,
    K2RT_OP_SETUP=4, K2RT_OP_LAUNCH=5, K2RT_OP_WAIT=6,
    K2RT_OP_DOWNLOAD=7, K2RT_OP_BIND=8
};
typedef struct {
    uint32_t major, minor_min, minor_max, reserved, table_capacity;
} k2rt_request;

/* Provide a fresh live stream and nonzero generation. On successful open
 * Rust takes exclusive ownership through destroy(user); otherwise caller
 * retains them, except K2RT_ALREADY_OWNED: the prior owner still owns user.
 * Never destroy or reuse user on a duplicate open. An output handle is
 * written only on success. check must verify identity. Setup MUST NOT enqueue.
 * Successful download is synchronous. wait must prove completion for the
 * specified channel, including submissions whose acceptance was ambiguous.
 * Return a nonzero SDK status if this cannot be established. Failed alloc
 * transfers no allocation. release/destroy attempts are never retried. */
typedef struct {
    uint32_t major, bytes, pd, reserved;
    uint64_t generation, stream;
    void *user;
    int32_t (*check)(void*, uint32_t pd, uint64_t generation, uint64_t stream);
    int32_t (*alloc)(void*, uint32_t slot, uint64_t physical_bytes, uint64_t *base);
    int32_t (*release)(void*, uint32_t slot, uint64_t base);
    int32_t (*upload)(void*, uint64_t base, const void *src, uint64_t bytes);
    int32_t (*setup)(void*, uint32_t stage, uint64_t x, uint64_t w, uint64_t y);
    int32_t (*launch)(void*, uint32_t stage);
    int32_t (*wait)(void*, uint32_t channel);
    int32_t (*download)(void*, uint64_t src, void *dst, uint64_t bytes);
    int32_t (*destroy)(void*);
} k2rt_backend_v1;

/* accepted/ambiguous describe the current or last batch. A nonzero channel
 * always pins the owner. primary is sticky across drain/close. release_mask
 * bits 0..6 indicate uncertain releases, bit 7 indicates destroy failure. */
typedef struct {
    uint64_t generation, stream, serial;
    uint32_t pd, channel, accepted, ambiguous, failed, consumed;
    uint32_t operation, index;
    int32_t primary, drain_error, release_error;
    uint32_t release_mask, allocated_mask, uploaded_mask;
} k2rt_state_v1;

typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*open)(const k2rt_backend_v1*, k2rt_context**);
    /* 0..4 payload lengths 64,4160,64,2048,128. Guards are 64 B on each
     * side. Slots 5,6 are unguarded code. Returned addresses are borrowed. */
    k2rt_status (*alloc)(k2rt_context*, uint32_t slot, uint64_t bytes, uint64_t *payload);
    /* Upload full physical buffers, then wait once before binding functions. */
    k2rt_status (*upload)(k2rt_context*, uint32_t slot, const void *src, uint64_t bytes);
    k2rt_status (*launch)(k2rt_context*, uint32_t stage, uint64_t x, uint64_t w, uint64_t y);
    k2rt_status (*wait)(k2rt_context*);
    /* Offset is relative to physical base including guard. No caller memory
     * is retained. Output is copied only after synchronous success. */
    k2rt_status (*download)(k2rt_context*, uint32_t slot, uint64_t offset, void *dst, uint64_t bytes);
    k2rt_status (*query)(k2rt_context*, k2rt_state_v1*);
    /* Stop new submissions on external setup/bind failure. */
    k2rt_status (*fail)(k2rt_context*, int32_t sdk);
    /* Drain only existing work, never replay. An incomplete batch retires
     * the owner. Even a successful drain does not clear a previous fault. */
    k2rt_status (*drain)(k2rt_context*);
    /* Busy retains *ctx. On consumption (including K2RT_RELEASE), *ctx is
     * cleared and final state written. state is required, also on busy. */
    k2rt_status (*close)(k2rt_context **ctx, k2rt_state_v1 *state);
} k2rt_api_v1;

/* Negotiation writes only a complete known prefix. On rejection *written
 * is zero and destination is untouched. Currently the sole version is 1.0. */
k2rt_status k2rt_q_get_api(const k2rt_request*, void *destination, uint32_t *written);
/* Source alias only. Never load the old design fixture by its symbol. */
#define k2rt_get_api k2rt_q_get_api
#ifdef __cplusplus
}
#endif
#endif
