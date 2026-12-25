#include "mock.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

enum { ADDRESS_BASE = 0x100000, ADDRESS_PITCH = 0x10000 };

unsigned char *mock_bytes(Mock *mock, uint64_t address, uint64_t bytes) {
    assert(address >= ADDRESS_BASE);
    uint64_t slot = (address - ADDRESS_BASE) / ADDRESS_PITCH;
    uint64_t offset = (address - ADDRESS_BASE) % ADDRESS_PITCH;
    assert(slot < 32 && mock->slots[slot].data);
    assert(offset <= mock->slots[slot].size && bytes <= mock->slots[slot].size - offset);
    return mock->slots[slot].data + offset;
}

static int32_t check(void *user, uint32_t pd, uint64_t generation, uint64_t stream) {
    Mock *mock = user;
    return mock->bad_identity || mock->pd != pd ||
           mock->generation != generation || mock->stream != stream ? -71 : 0;
}

static int32_t alloc(void *user, uint32_t slot, uint64_t size, uint64_t *base) {
    Mock *mock = user;
    assert(slot < 32 && !mock->slots[slot].data && !mock->pending && size <= ADDRESS_PITCH);
    if (mock->alloc_error) return -72;
    mock->slots[slot] = (MockSlot){calloc(1, (size_t)size), (size_t)size};
    assert(mock->slots[slot].data);
    *base = ADDRESS_BASE + slot * ADDRESS_PITCH;
    ++mock->allocations;
    return 0;
}

static int32_t release(void *user, uint32_t slot, uint64_t base) {
    Mock *mock = user;
    assert(!mock->pending && slot < 32);
    assert(mock->slots[slot].data && base == ADDRESS_BASE + slot * ADDRESS_PITCH);
    free(mock->slots[slot].data);
    mock->slots[slot] = (MockSlot){0};
    ++mock->releases;
    return mock->release_error ? -73 : 0;
}

static int32_t destroy(void *user) {
    Mock *mock = user;
    assert(!mock->pending && mock->allocations == mock->releases && !mock->destroys);
    ++mock->destroys;
    return 0;
}

static int32_t upload(void *user, uint64_t address, const void *src, uint64_t bytes) {
    Mock *mock = user;
    assert(!mock->pending);
    mock->pending = K2RT_UPLOAD;
    mock->staged = src;
    mock->staged_address = address;
    mock->staged_bytes = bytes;
    ++mock->uploads;
    return 0;
}

static int32_t download(void *user, uint64_t address, void *dst, uint64_t bytes) {
    Mock *mock = user;
    assert(!mock->pending);
    memcpy(dst, mock_bytes(mock, address, bytes), bytes);
    ++mock->downloads;
    return 0;
}

static int32_t setup(void *user, uint32_t stage, uint64_t x, uint64_t w, uint64_t y) {
    Mock *mock = user;
    assert(stage == 0 && (!mock->pending || mock->pending == K2RT_STREAM));
    mock_bytes(mock, x, 1);
    mock_bytes(mock, w, 1);
    mock_bytes(mock, y, 1);
    ++mock->setups;
    return 0;
}

int32_t mock_launch(void *user, uint32_t stage) {
    Mock *mock = user;
    assert(stage == 0 && (!mock->pending || mock->pending == K2RT_STREAM));
    mock->pending = K2RT_STREAM;
    ++mock->launches;
    return 0;
}

static int32_t wait(void *user, uint32_t channel) {
    Mock *mock = user;
    assert(mock->pending && channel == mock->pending);
    ++mock->waits;
    if (mock->wait_error) return -74;
    if (channel == K2RT_UPLOAD) {
        memcpy(mock_bytes(mock, mock->staged_address, mock->staged_bytes),
               mock->staged, mock->staged_bytes);
        mock->staged = NULL;
    }
    mock->pending = K2RT_IDLE;
    return 0;
}

k2rt_backend_v1 mock_backend(Mock *mock, uint32_t pd) {
    mock->pd = pd;
    mock->generation = 44 + pd;
    mock->stream = 92 + pd;
    return (k2rt_backend_v1){
        .major = 1, .bytes = sizeof(k2rt_backend_v1), .pd = pd,
        .generation = mock->generation, .stream = mock->stream, .user = mock,
        .check = check, .alloc = alloc, .release = release, .upload = upload,
        .setup = setup, .launch = mock_launch, .wait = wait, .download = download,
        .destroy = destroy,
    };
}
