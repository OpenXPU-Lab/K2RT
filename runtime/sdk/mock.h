#ifndef K2RT_SDK_TEST_MOCK_H
#define K2RT_SDK_TEST_MOCK_H
#include "k2rt.h"
#include <stddef.h>

/* CPU-only. Identically numbered simulated addresses in each context are
 * deliberately unrelated. Only mock_bytes may translate them to host RAM. */
typedef struct {
    unsigned char *data;
    size_t size;
} MockSlot;

typedef struct {
    uint32_t pd, pending;
    uint64_t generation, stream;
    MockSlot slots[32];
    const void *staged;
    uint64_t staged_address, staged_bytes;
    uint32_t allocations, releases, destroys, uploads, downloads, setups, launches, waits;
    int bad_identity, alloc_error, wait_error, release_error;
} Mock;

k2rt_backend_v1 mock_backend(Mock *mock, uint32_t pd);
unsigned char *mock_bytes(Mock *mock, uint64_t address, uint64_t bytes);
int32_t mock_launch(void *user, uint32_t stage);
#endif
