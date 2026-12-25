/* Test-only fixture. It links the Rust SDK and existing CPU mock, never a vendor library. */
#include "k2rt_exchange.h"
#include "mock.h"

#include <assert.h>
#include <stdlib.h>

typedef struct {
    Mock mock;
    k2rt_buffer_api_v1 buffers;
    k2rt_exchange_api_v1 exchange;
    k2rt_context *owner;
    uint64_t buffer;
} Fixture;

Fixture *fixture_open(uint32_t pd) {
    Fixture *f = calloc(1, sizeof(*f));
    assert(f);
    uint32_t written = 0;
    k2rt_request request = {1, 0, 0, 0, sizeof(f->buffers)};
    assert(k2rt_buffer_get_api(&request, &f->buffers, &written) == K2RT_OK);
    assert(written == sizeof(f->buffers));
    request.table_capacity = sizeof(f->exchange);
    assert(k2rt_exchange_get_api(&request, &f->exchange, &written) == K2RT_OK);
    assert(written == sizeof(f->exchange));
    k2rt_backend_v1 backend = mock_backend(&f->mock, pd);
    assert(f->buffers.open(&backend, &f->owner) == K2RT_OK);
    assert(f->buffers.alloc(f->owner, 64, &f->buffer) == K2RT_OK);
    const float values[] = {1.25f, -2.5f, 3.75f, 4.0f, -6.0f, 8.5f};
    assert(f->buffers.upload(f->owner, f->buffer, 8, values, sizeof(values)) == K2RT_OK);
    return f;
}

void *fixture_owner(Fixture *f) { return f->owner; }
uint64_t fixture_buffer(Fixture *f) { return f->buffer; }
k2rt_status fixture_drop_producer(Fixture *f) { return f->buffers.release(f->owner, &f->buffer); }

k2rt_status fixture_try_write(Fixture *f) {
    const float replacement = 100.0f;
    return f->buffers.upload(f->owner, f->buffer, 8, &replacement, sizeof(replacement));
}

k2rt_status fixture_close_owner(Fixture *f) {
    k2rt_state_v1 state;
    return f->buffers.close(&f->owner, &state);
}

void fixture_counts(Fixture *f, uint64_t out[12]) {
    Mock *mock = &f->mock;
    out[0] = mock->allocations;
    out[1] = mock->releases;
    out[2] = mock->destroys;
    out[3] = mock->uploads;
    out[4] = mock->downloads;
    out[5] = mock->launches;
    out[6] = mock->waits;
    if (f->owner) {
        k2rt_exchange_stats_v1 counts;
        assert(f->exchange.stats(f->owner, &counts) == K2RT_OK);
        out[7] = counts.live_views;
        out[8] = counts.peak_views;
        out[9] = counts.published_views;
        out[10] = counts.retired_views;
        out[11] = counts.capabilities;
    }
}

void fixture_free(Fixture *f) {
    assert(!f->owner && !f->buffer && f->mock.destroys == 1);
    free(f);
}
