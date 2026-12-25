#include "k2rt_dispatch.h"
#include "k2rt_exchange.h"
#include "k2rt_queue.h"
#include "k2rt_redistribute.h"
#include "k2rt_tensor_pool.h"
#include "../pool_compute/provider.h"
#include "mock.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(k2rt_exchange_api_v1) == 72, "Linux x86-64 exchange ABI");
_Static_assert(sizeof(k2rt_exchange_layout_v1) == 152, "layout ABI");
_Static_assert(sizeof(k2rt_exchange_info_v1) == 200, "info ABI");
_Static_assert(sizeof(k2rt_exchange_stats_v1) == 128, "stats ABI");
_Static_assert(offsetof(k2rt_exchange_layout_v1, strides) == 88, "strides ABI");
_Static_assert(offsetof(k2rt_exchange_info_v1, source) == 196, "source ABI");

static k2rt_buffer_api_v1 buffers;
static k2rt_pool_api_v1 pool;
static k2rt_exchange_api_v1 exchange;
static k2rt_dispatch_api_v1 dispatch;
static k2rt_queue_api_v1 queue;
static k2rt_pool_compute_api_v1 compute;
static k2rt_pool_batch_api_v1 batch;
static k2rt_tensor_pool_api_v1 tensors;
static k2rt_tensor_copy_api_v1 copy;

static const k2rt_exchange_layout_v1 vector = {
    .dtype = K2RT_EXCHANGE_U8, .rank = 1, .shape = {64}, .strides = {1},
};
static const k2rt_exchange_layout_v1 scalar = {.dtype = K2RT_EXCHANGE_F32};

typedef k2rt_status (*GetApi)(const k2rt_request*, void*, uint32_t*);

static void bind_api(GetApi get, void *out, uint32_t size) {
    k2rt_request request = {1, 0, 0, 0, size};
    uint32_t written = 0;
    assert(get(&request, out, &written) == K2RT_OK && written == size);
}

static void test_negotiation(void) {
    struct {
        k2rt_exchange_api_v1 api;
        uint64_t untouched;
    } destination;
    unsigned char initial[sizeof(destination)];
    memset(&destination, 0xa5, sizeof(destination));
    memcpy(initial, &destination, sizeof(initial));
    const k2rt_request rejected[] = {
        {2, 0, 0, 0, sizeof(destination)},
        {1, 1, 2, 0, sizeof(destination)},
        {1, 0, 3, 0, sizeof(exchange) - 1},
    };
    uint32_t written = UINT32_MAX;
    for (size_t i = 0; i < sizeof(rejected) / sizeof(rejected[0]); ++i) {
        assert(k2rt_exchange_get_api(&rejected[i], &destination, &written) == K2RT_VERSION);
        assert(written == 0 && memcmp(&destination, initial, sizeof(initial)) == 0);
    }
    const k2rt_request request = {1, 0, 3, 0, sizeof(destination)};
    assert(k2rt_exchange_get_api(&request, &destination, &written) == K2RT_OK);
    assert(written == sizeof(exchange) && destination.api.bytes == sizeof(exchange));
    assert(destination.api.major == 1 && destination.api.minor == 0 && destination.api.reserved == 0);
    assert(memcmp(&destination.untouched, initial + written, sizeof(destination.untouched)) == 0);
    exchange = destination.api;
    puts("PASS exchange ABI layout, version rejection, capacity, and caller-owned tail");
}

static k2rt_context *open_buffers(Mock *mock, uint32_t pd) {
    const k2rt_backend_v1 backend = mock_backend(mock, pd);
    k2rt_context *ctx = NULL;
    assert(buffers.open(&backend, &ctx) == K2RT_OK && ctx);
    return ctx;
}

static void close_buffers(k2rt_context **ctx) {
    k2rt_state_v1 state = {0};
    assert(buffers.close(ctx, &state) == K2RT_OK && !*ctx && state.consumed);
}

typedef struct {
    k2rt_context *ctx;
    k2rt_exchange_view view;
    Mock *mock;
    uint64_t expected;
    unsigned char byte;
    unsigned calls;
} Reader;

static int32_t read_mock(void *opaque, uint64_t address, const k2rt_exchange_info_v1 *info) {
    Reader *reader = opaque;
    ++reader->calls;
    assert(address == reader->expected);
    if (address) assert(*mock_bytes(reader->mock, address, 1) == reader->byte);
    else assert(info->span_bytes == 0);
    k2rt_exchange_stats_v1 snapshot;
    assert(exchange.stats(reader->ctx, &snapshot) == K2RT_BUSY);
    return -131;
}

static void *wrong_thread(void *opaque) {
    Reader *reader = opaque;
    k2rt_exchange_info_v1 info;
    k2rt_exchange_view token = reader->view;
    assert(exchange.info(reader->ctx, token, &info) == K2RT_OWNER);
    assert(exchange.release(reader->ctx, &token) == K2RT_OWNER && token == reader->view);
    return NULL;
}

static void test_buffer(void) {
    Mock first = {0}, second = {0};
    k2rt_context *ctx = open_buffers(&first, 0);
    k2rt_context *other = open_buffers(&second, 1);
    uint64_t buffer = 0, other_buffer = 0, raw = 0, other_raw = 0;
    unsigned char src[64];
    for (size_t i = 0; i < sizeof(src); ++i) src[i] = i;
    assert(buffers.alloc(ctx, sizeof(src), &buffer) == K2RT_OK);
    assert(buffers.alloc(other, sizeof(src), &other_buffer) == K2RT_OK);
    assert(buffers.upload(ctx, buffer, 0, src, sizeof(src)) == K2RT_OK);
    assert(buffers.view(ctx, buffer, 0, sizeof(src), &raw) == K2RT_OK);
    assert(buffers.view(other, other_buffer, 0, sizeof(src), &other_raw) == K2RT_OK);
    assert(raw == other_raw && buffer != other_buffer);

    k2rt_exchange_layout_v1 layout = {
        .dtype = K2RT_EXCHANGE_U8, .rank = 2, .offset = 20,
        .shape = {3, 4}, .strides = {-8, 2},
    };
    k2rt_exchange_view token = 0, retained = 0, empty = 0;
    assert(exchange.borrow_buffer(ctx, buffer, &layout, &token) == K2RT_OK && token);
    assert(exchange.retain(ctx, token, &retained) == K2RT_OK && retained != token);
    layout.shape[0] = 0;
    layout.offset = sizeof(src);
    assert(exchange.borrow_buffer(ctx, buffer, &layout, &empty) == K2RT_OK);
    layout.shape[0] = 3;
    const k2rt_exchange_view saved_empty = empty;
    assert(exchange.borrow_buffer(ctx, buffer, &layout, &empty) == K2RT_INVALID && empty == saved_empty);
    k2rt_exchange_info_v1 info;
    assert(exchange.info(other, token, &info) == K2RT_INVALID);
    assert(exchange.info(ctx, token, &info) == K2RT_OK);
    assert(info.pd == 0 && info.generation == 44 && info.stream == 92);
    assert(info.span_offset == 4 && info.span_bytes == 23);
    assert(info.source == K2RT_EXCHANGE_SOURCE_BUFFER);

    Reader reader = {ctx, token, &first, raw + 20, 20, 0};
    pthread_t thread[4];
    for (size_t i = 0; i < 4; ++i) assert(!pthread_create(&thread[i], NULL, wrong_thread, &reader));
    for (size_t i = 0; i < 4; ++i) assert(!pthread_join(thread[i], NULL));

    const uint64_t stale_buffer = buffer;
    assert(buffers.upload(ctx, buffer, 0, src, sizeof(src)) == K2RT_BUSY && first.uploads == 1);
    assert(buffers.release(ctx, &buffer) == K2RT_OK && !buffer && !first.releases);
    assert(buffers.view(ctx, stale_buffer, 0, 1, &other_raw) == K2RT_INVALID);
    uint64_t replacement = 0;
    assert(buffers.alloc(ctx, 64, &replacement) == K2RT_OK && replacement != stale_buffer);
    assert(buffers.view(ctx, replacement, 0, 1, &other_raw) == K2RT_OK && other_raw != raw);

    int32_t visitor_status = 1;
    assert(exchange.with_address(ctx, retained, read_mock, &reader, &visitor_status) == K2RT_OK);
    assert(visitor_status == -131 && reader.calls == 1 && first.downloads == 0 && first.uploads == 1);
    reader.expected = 0;
    assert(exchange.with_address(ctx, empty, read_mock, &reader, &visitor_status) == K2RT_OK);
    assert(visitor_status == -131 && reader.calls == 2);
    k2rt_state_v1 state;
    assert(buffers.close(&ctx, &state) == K2RT_BUSY && ctx && !state.consumed);

    k2rt_exchange_stats_v1 snapshot;
    assert(exchange.stats(ctx, &snapshot) == K2RT_OK && snapshot.owner == info.owner);
    assert(snapshot.capabilities == (K2RT_EXCHANGE_CAP_BUFFER | K2RT_EXCHANGE_CAP_SCOPED_ADDRESS));
    assert(snapshot.live_views == 3 && snapshot.peak_views == 3 && snapshot.published_views == 3);
    assert(exchange.release(ctx, &empty) == K2RT_OK && !empty);
    assert(exchange.release(ctx, &token) == K2RT_OK && !token && !first.releases);
    const uint64_t stale = retained;
    first.release_error = 1;
    assert(exchange.release(ctx, &retained) == K2RT_RELEASE && !retained && first.releases == 1);
    assert(exchange.info(ctx, stale, &info) == K2RT_INVALID);
    assert(exchange.stats(ctx, &snapshot) == K2RT_OK && !snapshot.live_views);
    assert(snapshot.retired_views == 3 && snapshot.state.failed && snapshot.state.release_error == -73);
    first.release_error = 0;
    assert(buffers.close(&ctx, &state) == K2RT_RELEASE && !ctx && state.consumed);
    assert(first.releases == 2 && first.destroys == 1);
    close_buffers(&other);
    puts("PASS buffer handoff, signed strides, empty view, owner isolation, and consuming free fault");
}

static void test_pool_and_fault(void) {
    Mock mock = {0};
    k2rt_context *ctx = open_buffers(&mock, 0);
    const unsigned char input[64] = {19};
    k2rt_pool_lease_v1 immutable = {0}, first = {0}, second = {0};
    k2rt_pool_ticket_v1 tail = {0};
    k2rt_exchange_view token = 0;
    assert(pool.create(ctx, 128) == K2RT_OK);
    assert(pool.acquire(ctx, 64, 64, 76, input, &immutable) == K2RT_OK);
    assert(exchange.borrow_pool(ctx, &immutable, &vector, &token) == K2RT_OK);
    assert(pool.release(ctx, &immutable) == K2RT_OK);
    assert(pool.acquire(ctx, 64, 64, 76, NULL, &immutable) == K2RT_BUSY);
    assert(pool.evict(ctx, 76) == K2RT_BUSY);
    assert(exchange.release(ctx, &token) == K2RT_OK);
    assert(pool.evict(ctx, 76) == K2RT_OK);

    assert(pool.acquire(ctx, 64, 64, 0, NULL, &first) == K2RT_OK);
    assert(exchange.borrow_pool(ctx, &first, &vector, &token) == K2RT_INVALID && !token);
    assert(pool.submit(ctx, &first, input, sizeof(input), &tail) == K2RT_OK);
    assert(exchange.borrow_pool(ctx, &first, &vector, &token) == K2RT_BUSY && !token);
    assert(pool.wait(ctx, &tail) == K2RT_OK);
    uint64_t address = 0;
    assert(pool.view(ctx, &first, 0, 64, &address) == K2RT_OK);
    assert(exchange.borrow_pool(ctx, &first, &vector, &token) == K2RT_OK);
    assert(pool.submit(ctx, &first, input, sizeof(input), &tail) == K2RT_BUSY);
    assert(pool.release(ctx, &first) == K2RT_OK && !first.id);
    k2rt_exchange_info_v1 info;
    assert(exchange.info(ctx, token, &info) == K2RT_OK && info.source == K2RT_EXCHANGE_SOURCE_POOL);
    Reader reader = {ctx, token, &mock, address, 19, 0};
    int32_t result = 0;
    assert(exchange.with_address(ctx, token, read_mock, &reader, &result) == K2RT_OK && result == -131);

    k2rt_pool_stats_v1 pool_stats;
    assert(pool.stats(ctx, &pool_stats) == K2RT_OK && pool_stats.free_bytes == 64);
    assert(pool.acquire(ctx, 128, 64, 0, NULL, &second) == K2RT_NOMEM);
    assert(pool.acquire(ctx, 64, 64, 0, NULL, &second) == K2RT_OK);
    uint64_t next_address = 0;
    assert(pool.view(ctx, &second, 0, 64, &next_address) == K2RT_OK && next_address == address + 64);
    assert(pool.submit(ctx, &second, input, sizeof(input), &tail) == K2RT_OK);
    mock.wait_error = 1;
    assert(pool.wait(ctx, &tail) == K2RT_BACKEND);
    assert(exchange.info(ctx, token, &info) == K2RT_OK);
    assert(exchange.release(ctx, &token) == K2RT_BUSY && token);
    assert(exchange.with_address(ctx, token, read_mock, &reader, &result) == K2RT_BUSY);
    assert(buffers.drain(ctx) == K2RT_BACKEND && !mock.releases);
    mock.wait_error = 0;
    assert(buffers.drain(ctx) == K2RT_OK);
    assert(exchange.with_address(ctx, token, read_mock, &reader, &result) == K2RT_FAILED);
    mock.bad_identity = 1;
    assert(exchange.release(ctx, &token) == K2RT_BACKEND && token);
    mock.bad_identity = 0;
    assert(exchange.release(ctx, &token) == K2RT_OK && !token);
    assert(pool.release(ctx, &second) == K2RT_OK);
    assert(pool.stats(ctx, &pool_stats) == K2RT_OK && pool_stats.free_bytes == 128 && pool_stats.failed);
    close_buffers(&ctx);
    assert(mock.allocations == 1 && mock.releases == 1 && mock.destroys == 1);
    puts("PASS pool lease retention, eviction/reuse guard, failed-wait quarantine, and identity retry");
}

static void test_queue(void) {
    Mock mock = {0};
    k2rt_context *ctx = open_buffers(&mock, 0);
    uint64_t ids[4] = {0}, code = 0;
    const unsigned char input[64] = {0};
    for (size_t i = 0; i < 4; ++i) {
        assert(buffers.alloc(ctx, 64, &ids[i]) == K2RT_OK);
        if (i != 2) assert(buffers.upload(ctx, ids[i], 0, input, 64) == K2RT_OK);
    }
    assert(buffers.view(ctx, ids[3], 0, 64, &code) == K2RT_OK);
    k2rt_binding_v1 binding = {64, 64, 64, 64, code};
    assert(dispatch.bind(ctx, ids[0], ids[1], ids[2], ids[3], &binding) == K2RT_OK);
    k2rt_queue_command_v1 cmd = {
        .owner = ctx, .kind = K2RT_QUEUE_REGISTERED,
        .operands = {ids[0], ids[1], ids[2], ids[3], 0},
    };
    k2rt_queue_ticket_v1 earlier = {0}, tail = {0};
    k2rt_exchange_view token = 0;
    assert(exchange.borrow_buffer(ctx, ids[2], &vector, &token) == K2RT_OK);
    assert(dispatch.run(ctx, ids[0], ids[1], ids[2], ids[3]) == K2RT_BUSY);
    assert(queue.submit(ctx, &cmd, 1, &tail) == K2RT_BUSY && !mock.setups && !mock.launches);
    assert(exchange.release(ctx, &token) == K2RT_OK);
    assert(exchange.borrow_buffer(ctx, ids[0], &vector, &token) == K2RT_OK);
    const uint32_t previous_waits = mock.waits;
    assert(queue.submit(ctx, &cmd, 1, &earlier) == K2RT_OK);
    assert(queue.submit(ctx, &cmd, 1, &tail) == K2RT_OK);
    assert(tail.through == 2 && mock.launches == 2 && mock.waits == previous_waits);
    assert(queue.wait(ctx, &earlier) == K2RT_INVALID);
    assert(exchange.release(ctx, &token) == K2RT_BUSY);
    assert(queue.wait(ctx, &tail) == K2RT_OK && mock.waits == previous_waits + 1);
    assert(exchange.release(ctx, &token) == K2RT_OK);
    close_buffers(&ctx);
    puts("PASS dispatch output rejected, borrowed input accepted, and only one tail wait");
}

/* Existing trusted-provider ABI. These callbacks operate on mock RAM only. */
struct k2rt_tensor_provider_v1 {
    uint32_t major, bytes;
    k2rt_backend_v1 backend;
    int32_t (*fc_i8)(void*, uint64_t, uint32_t, uint32_t, uint32_t, const uint64_t*);
    uint64_t caps;
    int32_t (*issue)(void*, uint64_t, const k2rt_tensor_pool_op_v1*, const uint64_t*);
};

static int32_t mock_fc(void *opaque, uint64_t stream, uint32_t m, uint32_t n, uint32_t k,
                       const uint64_t *address) {
    Mock *mock = opaque;
    assert(stream == mock->stream && m == 1 && n == 1 && k == 1);
    for (size_t i = 0; i < 6; ++i) mock_bytes(mock, address[i], 1);
    return mock_launch(mock, 0);
}

static int32_t mock_tensor(void *opaque, uint64_t stream, const k2rt_tensor_pool_op_v1 *op,
                           const uint64_t *address) {
    Mock *mock = opaque;
    assert(stream == mock->stream && (op->op == K2RT_TENSOR_RELU || op->op == K2RT_TENSOR_PACK));
    memcpy(mock_bytes(mock, address[2], 4), mock_bytes(mock, address[0], 4), 4);
    return mock_launch(mock, 0);
}

static void provision(k2rt_context *ctx, k2rt_pool_lease_v1 *lease, uint64_t n, uint64_t key) {
    const uint8_t data[16] = {17};
    assert(pool.acquire(ctx, n, 64, key, key ? data : NULL, lease) == K2RT_OK);
    if (key == 0) {
        k2rt_pool_ticket_v1 tail;
        assert(pool.submit(ctx, lease, data, n, &tail) == K2RT_OK);
        assert(pool.wait(ctx, &tail) == K2RT_OK);
    }
}

static void test_typed_writes(void) {
    Mock mock = {0};
    k2rt_context *ctx = NULL;
    const k2rt_tensor_provider_v1 provider = {
        .major = 1, .bytes = sizeof(provider), .backend = mock_backend(&mock, 0),
        .fc_i8 = mock_fc, .issue = mock_tensor,
        .caps = (UINT64_C(1) << K2RT_TENSOR_RELU) | (UINT64_C(1) << K2RT_TENSOR_PACK),
    };
    assert(tensors.open(&provider, &ctx) == K2RT_OK);
    assert(pool.create(ctx, 512) == K2RT_OK);
    k2rt_pool_fc_i8_v1 fc = {.m = 1, .n = 1, .k = 1};
    provision(ctx, &fc.x, 1, 0);
    provision(ctx, &fc.w, 1, 1);
    provision(ctx, &fc.y, 4, 0);
    provision(ctx, &fc.x_max, 16, 0);
    provision(ctx, &fc.w_max, 16, 2);
    provision(ctx, &fc.y_max, 16, 0);
    k2rt_exchange_stats_v1 report;
    assert(exchange.stats(ctx, &report) == K2RT_OK);
    assert(report.capabilities == (K2RT_EXCHANGE_CAP_BUFFER | K2RT_EXCHANGE_CAP_POOL));

    k2rt_exchange_view output = 0, scratch = 0;
    assert(exchange.borrow_pool(ctx, &fc.y, &scalar, &output) == K2RT_OK);
    Reader reader = {ctx, output, &mock, 0, 0, 0};
    int32_t visitor_status = 8;
    assert(exchange.with_address(ctx, output, read_mock, &reader, &visitor_status) == K2RT_UNSUPPORTED);
    assert(visitor_status == 8 && !reader.calls);
    assert(compute.fc_i8(ctx, &fc) == K2RT_BUSY);
    k2rt_batch_metrics_v1 metrics;
    assert(batch.fc_i8(ctx, &fc, 1, 0, &metrics) == K2RT_BUSY);
    uint32_t payload = 99;
    assert(tensors.upload(ctx, &fc.y, 0, &payload, sizeof(payload)) == K2RT_BUSY);
    assert(copy.copy(ctx, &fc.x_max, 0, &fc.y, 0, 4) == K2RT_BUSY);
    k2rt_tensor_pool_op_v1 op = {.op = K2RT_TENSOR_RELU, .shape = {1, 1}};
    op.leases[0] = fc.y_max;
    op.leases[2] = fc.y;
    assert(tensors.run(ctx, &op, 1, &metrics) == K2RT_BUSY);
    assert(exchange.release(ctx, &output) == K2RT_OK);
    assert(exchange.borrow_pool(ctx, &fc.y_max, &scalar, &scratch) == K2RT_OK);
    assert(compute.fc_i8(ctx, &fc) == K2RT_BUSY);
    assert(batch.fc_i8(ctx, &fc, 1, 0, &metrics) == K2RT_BUSY);
    assert(exchange.release(ctx, &scratch) == K2RT_OK && !mock.launches);
    assert(compute.fc_i8(ctx, &fc) == K2RT_OK && mock.launches == 1);
    assert(tensors.run(ctx, &op, 1, &metrics) == K2RT_OK && mock.launches == 2);
    close_buffers(&ctx);
    puts("PASS compute write guards, address capability gate, and writes after retirement");
}

static void test_alloc_error(void) {
    Mock mock = {.alloc_error = 1};
    k2rt_context *ctx = open_buffers(&mock, 0);
    uint64_t id = 123;
    assert(buffers.alloc(ctx, 64, &id) == K2RT_BACKEND && id == 123);
    k2rt_exchange_stats_v1 report;
    assert(exchange.stats(ctx, &report) == K2RT_OK && report.state.operation == K2RT_OP_ALLOC);
    assert(!report.live_views && report.state.primary == -72 && !report.state.allocated_mask);
    close_buffers(&ctx);
    assert(!mock.releases && mock.destroys == 1);
    puts("PASS allocation fault leaves output unchanged and creates no borrow");
}

int main(void) {
    puts("backend=CPU-MOCK; simulated addresses, no vendor library or device");
    test_negotiation();
    bind_api(k2rt_buffer_get_api, &buffers, sizeof(buffers));
    bind_api(k2rt_pool_get_api, &pool, sizeof(pool));
    bind_api(k2rt_dispatch_get_api, &dispatch, sizeof(dispatch));
    bind_api(k2rt_queue_get_api, &queue, sizeof(queue));
    bind_api(k2rt_pool_compute_get_api, &compute, sizeof(compute));
    bind_api(k2rt_pool_batch_get_api, &batch, sizeof(batch));
    bind_api(k2rt_tensor_pool_get_api, &tensors, sizeof(tensors));
    bind_api(k2rt_tensor_copy_get_api, &copy, sizeof(copy));
    test_buffer();
    test_pool_and_fault();
    test_queue();
    test_typed_writes();
    test_alloc_error();
    return 0;
}
