/* Independent caller of the exported C table, no KL1 dependency. */
#include "k2rt_card_plan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(k2rt_card_pd_v1) == 88, "pd ABI");
_Static_assert(sizeof(k2rt_card_info_v1) == 216, "info ABI");
_Static_assert(sizeof(k2rt_card_fc_v1) == 48, "fc ABI");
_Static_assert(sizeof(k2rt_card_plan_v1) == 288, "plan ABI");
_Static_assert(sizeof(k2rt_card_rows_v1) == 64, "rows ABI");
_Static_assert(sizeof(k2rt_card_row_plan_v1) == 160, "row plan ABI");

int main(void) {
    k2rt_card_plan_api_v1 api = {0};
    k2rt_request req = {1,0,0,0,sizeof api-1};
    uint32_t written = 1;
    assert(k2rt_card_plan_get_api(&req,&api,&written)==K2RT_VERSION);
    assert(!api.major && !written);
    assert(k2rt_card_planner_v1(&api)==K2RT_OK);
    const uint64_t cap = UINT64_C(8455716864);
    k2rt_card_pd_v1 pds[2] = {{
        .bdf="0000:01:00.0", .pd=1, .sku=K2RT_CARD_K200,
        .generation=45, .total_bytes=cap, .free_bytes=cap, .largest_free=cap
    }};
    pds[1] = pds[0];
    pds[1].pd=0;
    k2rt_card_info_v1 c;
    assert(api.discover(pds,2,0,&c)==K2RT_OK);
    assert(c.count==2 && c.card_count==1 && c.pds[0].pd==0);
    assert(c.free_bytes==cap*2 && c.shardable_bytes==cap*2 && c.largest_free==cap);
    assert(api.discover(pds,65,0,&c)==K2RT_INVALID);
    assert(api.discover(NULL,2,0,&c)==K2RT_INVALID);
    k2rt_card_fc_v1 q = {
        .m=1024,.n=4096,.k=4096,.pin_pd=K2RT_CARD_ANY_PD,
        .objective=K2RT_CARD_DEVICE,.max_abs_x=64,.max_abs_w=64
    };
    k2rt_card_plan_v1 p;
    assert(api.plan(&c,&q,&p)==K2RT_OK);
    assert(api.validate(&c,&q,&p)==K2RT_OK);
    assert(p.count==2 && p.generation==45 && !strcmp(p.bdf,"0000:01:00.0"));
    assert(p.shards[0].pd!=p.shards[1].pd && p.gather_bytes==UINT64_C(16777216));
    k2rt_card_plan_v1 original = p;
    q.transport=K2RT_CARD_P2P;
    assert(api.plan(&c,&q,&p)==K2RT_UNSUPPORTED);
    assert(!memcmp(&original,&p,sizeof p));
    q.transport=K2RT_CARD_HOST;
    pds[0].generation=pds[1].generation=46;
    assert(api.discover(pds,2,0,&c)==K2RT_OK);
    assert(api.validate(&c,&q,&p)==K2RT_OWNER);
    q.pin_pd=0;
    assert(api.plan(&c,&q,&p)==K2RT_OK && p.count==1 && p.shards[0].pd==0);
    k2rt_card_rows_v1 rows = {
        .budget_bytes=UINT64_C(128)*67126272, .rows=128*4096, .row_bytes=16384,
        .tile_rows=4096, .reserve_bytes=64*16896, .max_chunk_bytes=67109376,
        .overhead_bytes=512
    };
    k2rt_card_row_plan_v1 result;
    assert(api.plan_rows(&c,&rows,&result)==K2RT_OK);
    assert(result.count==2 && result.shards[0].chunks==64 && result.shards[1].chunks==64);
    assert(result.charged_bytes==rows.budget_bytes && result.payload_bytes==UINT64_C(8589934592));
    assert(result.shards[1].row0==64*4096 && result.generation==46);
    puts("PASS card topology, planning, ABI, stale generation and 8 GiB logical rows (CPU only)");
    return 0;
}
