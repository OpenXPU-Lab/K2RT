/* SPDX-License-Identifier: Apache-2.0 */
#include "k2rt_gqa.h"
#include <assert.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(k2rt_kv_config_v1) == 64, "config");
_Static_assert(sizeof(k2rt_kv_step_v1) == 24 + 4 * sizeof(k2rt_flash_view_v1), "step");
_Static_assert(sizeof(k2rt_kv_cursor_v1) == 40, "cursor");
_Static_assert(sizeof(k2rt_kv_api_v1) == 88, "v1 table");
_Static_assert(sizeof(k2rt_gqa_weight_v1) == 24, "uploaded handle");
_Static_assert(sizeof(k2rt_gqa_layer_v1) == 104, "role order and rotation");
_Static_assert(sizeof(k2rt_gqa_progress_v1) == 16, "progress");
_Static_assert(sizeof(k2rt_gqa_api_v1) == 40, "GQA v1 table");

#ifdef K2RT_TEST_STACK_MINOR
#include "k2rt_stack.h"
#include <stddef.h>

_Static_assert(offsetof(k2rt_stack_api_v1_1, run_program) == sizeof(k2rt_stack_api_v1), "1.0 prefix");
_Static_assert(offsetof(k2rt_stack_api_v1_2, run_capture) == sizeof(k2rt_stack_api_v1_1), "1.1 prefix");
_Static_assert(offsetof(k2rt_stack_api_v1_3, run_io) == sizeof(k2rt_stack_api_v1_2), "1.2 prefix");

/* Negotiate against the actual getter, without opening a context. */
static void check_stack_tables(void) {
    const uint32_t sizes[] = {sizeof(k2rt_stack_api_v1), sizeof(k2rt_stack_api_v1_1),
                              sizeof(k2rt_stack_api_v1_2), sizeof(k2rt_stack_api_v1_3)};
    const uint32_t ceiling = K2RT_TEST_STACK_MINOR;
    assert(ceiling == 0 || ceiling == 1 || ceiling == 3);
    k2rt_stack_api_v1_3 top = {0};
    k2rt_request req = {1, ceiling, ceiling, 0, sizeof(top)};
    uint32_t written = 0;
    assert(k2rt_stack_get_api(&req, &top, &written) == K2RT_OK && written == sizes[ceiling]);
    const k2rt_stack_api_v1 *first = &top.base.base.base;
    assert(first->plan && first->open && first->run);
    if (ceiling >= 1) assert(top.base.base.run_program);
    if (ceiling >= 2) assert(top.base.run_capture);
    if (ceiling >= 3) assert(top.run_io);

    /* One byte short at every boundary, both exact-minor and downgrade callers. */
    struct guarded { uint64_t left; k2rt_stack_api_v1_3 table; uint64_t right; } mem;
    unsigned char original[sizeof(mem)];
    for (uint32_t lo = 0; lo <= 4; ++lo) {
        for (uint32_t hi = 0; hi <= 4; ++hi) {
            for (uint32_t cap = 0; cap <= sizeof(top); ++cap) {
                memset(&mem, 0xa5, sizeof(mem));
                memcpy(original, &mem, sizeof(mem));
                req = (k2rt_request){1, lo, hi, 0, cap};
                int best = -1;
                for (uint32_t j = lo; j <= hi && j <= ceiling; ++j)
                    if (sizes[j] <= cap) best = (int)j;
                written = UINT32_MAX;
                k2rt_status rc = k2rt_stack_get_api(&req, &mem.table, &written);
                if (best < 0) {
                    assert(rc == (lo > hi ? K2RT_INVALID : K2RT_VERSION));
                    assert(written == 0 && memcmp(&mem, original, sizeof(mem)) == 0);
                    continue;
                }
                assert(rc == K2RT_OK && written == sizes[best]);
                const size_t start = offsetof(struct guarded, table);
                const size_t end = start + written;
                assert(memcmp(&mem, original, start) == 0);
                assert(memcmp((unsigned char *)&mem + end, original + end, sizeof(mem) - end) == 0);
                const k2rt_stack_api_v1 *base = &mem.table.base.base.base;
                assert(base->major == 1 && base->minor == (uint32_t)best);
                assert(base->bytes == written && !base->reserved);
                assert(base->plan == first->plan && base->open == first->open && base->run == first->run);
                if (best >= 1) assert(mem.table.base.base.run_program == top.base.base.run_program);
                if (best >= 2) assert(mem.table.base.run_capture == top.base.run_capture);
                if (best >= 3) assert(mem.table.run_io == top.run_io);
            }
        }
    }
    memset(&mem, 0xa5, sizeof(mem));
    memcpy(original, &mem, sizeof(mem));
    req = (k2rt_request){2, 0, 3, 0, sizeof(top)};
    written = UINT32_MAX;
    assert(k2rt_stack_get_api(&req, &mem.table, &written) == K2RT_VERSION && !written);
    req = (k2rt_request){1, 0, 3, 1, sizeof(top)};
    written = UINT32_MAX;
    assert(k2rt_stack_get_api(&req, &mem.table, &written) == K2RT_INVALID && !written);
    assert(memcmp(&mem, original, sizeof(mem)) == 0);
}
#endif

void check_kv_abi(void) {
#ifdef K2RT_TEST_STACK_MINOR
    check_stack_tables();
#endif
    k2rt_request req = {1, 0, 0, 0, sizeof(k2rt_kv_api_v1)};
    k2rt_kv_api_v1 table;
    unsigned char guard[sizeof(table)+8], copy[sizeof(guard)];
    memset(guard, 0x7c, sizeof(guard));
    memcpy(copy, guard, sizeof(guard));
    uint32_t size = 4;
    k2rt_request g = {1, 0, 0, 0, sizeof(k2rt_gqa_api_v1)-1};
    assert(k2rt_gqa_get_api(&g, guard, &size)==K2RT_VERSION && !size);
    assert(!memcmp(guard,copy,sizeof(guard)));
    g.table_capacity = sizeof(guard);
    assert(!k2rt_gqa_get_api(&g, guard, &size) && size==sizeof(k2rt_gqa_api_v1));
    assert(!memcmp(guard+size,copy+size,sizeof(guard)-size));
    memcpy(guard,copy,sizeof(guard));
    --req.table_capacity;
    assert(k2rt_kv_get_api(&req, guard, &size) == K2RT_VERSION && !size);
    assert(!memcmp(guard, copy, sizeof(guard)));
    req.table_capacity += 9;
    req.minor_min = req.minor_max = 1;
    assert(k2rt_kv_get_api(&req, guard, &size) == K2RT_VERSION && !size);
    req.minor_min = 0;
    assert(!k2rt_kv_get_api(&req, guard, &size) && size == sizeof(table));
    memcpy(&table, guard, sizeof(table));
    assert(table.major == 1 && !table.minor && table.bytes == sizeof(table) && !table.reserved);
    assert(!memcmp(guard+size, copy+size, 8));
    k2rt_kv_config_v1 cfg = {sizeof(cfg), 42, 512, 129, 128, 16, 2, K2RT_FLASH_F32, 0.125f, 0, 0, NULL, 0};
    k2rt_kv_plan_v1 plan;
    assert(!table.plan(&cfg, &plan));
    assert(plan.row_bytes == 512 && plan.plane_bytes == 262144 && plan.layer_bytes == 524288);
    assert(plan.index_offset == 42 * 524288 && plan.mask_offset == plan.index_offset + 2048);
    assert(plan.root_bytes == plan.mask_offset + 4096 * 129 && plan.reserved_bytes == plan.root_bytes+512);
    cfg.layers = UINT32_MAX; assert(table.plan(&cfg, &plan) != K2RT_OK); cfg.layers = 42;
    cfg.scale = INFINITY; assert(table.plan(&cfg, &plan) != K2RT_OK); cfg.scale = 1;
    cfg.max_rows = 130; assert(table.plan(&cfg, &plan) != K2RT_OK); cfg.max_rows = 1;
    cfg.capacity = 513; assert(table.plan(&cfg, &plan) != K2RT_OK); cfg.capacity = 256;
    cfg.kv_heads = 1; assert(table.plan(&cfg, &plan) != K2RT_OK);
}
