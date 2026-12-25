#define _POSIX_C_SOURCE 200809L
#include "kl1.h"
#include "k2rt_buffer.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exercise the exported shared library with the test-only XRE. */
int main(void) {
    int8_t x[64]={1},w1[4096]={16},w2[2048]={7};
    uint8_t shifts[64];
    int32_t y[32];
    memset(shifts,4,sizeof(shifts));
    k2rt_state_v1 state={0};
    for (int hal=0;hal<2;hal++) {
        y[0]=-12345;
        assert(!setenv("K2RT_TEST_FAULT","first-arg",1));
        assert(k2rt_kl1_run_one(hal,x,w1,shifts,w2,y)==K2RT_BACKEND && y[0]==-12345);
        assert(k2rt_kl1_drain_last(&state)==K2RT_INVALID);
        assert(!setenv("K2RT_TEST_FAULT","second-arg",1));
        assert(k2rt_kl1_run_one(hal,x,w1,shifts,w2,y)==K2RT_BACKEND && y[0]==-12345);
        assert(k2rt_kl1_run_one(!hal,x,w1,shifts,w2,y)==K2RT_BUSY && y[0]==-12345);
        assert(!k2rt_kl1_drain_last(&state));
        assert(state.consumed && !state.channel && state.primary==80 && state.accepted==1);
        assert(k2rt_kl1_drain_last(&state)==K2RT_INVALID);
        assert(!unsetenv("K2RT_TEST_FAULT"));
        assert(!k2rt_kl1_run_one(hal,x,w1,shifts,w2,y) && y[0]==7);
    }

    k2rt_buffer_api_v1 buf={0};
    k2rt_request req={1,0,0,0,sizeof(buf)};
    uint32_t written=0;
    assert(!k2rt_buffer_get_api(&req,&buf,&written) && written==sizeof(buf));
    k2rt_context *ctx=NULL;
    uint64_t id=0,address=0;
    assert(!k2rt_kl1_open_buffers(&ctx));
    assert(!buf.alloc(ctx,73,&id) && id);
    assert(!buf.upload(ctx,id,9,x,sizeof(x)));
    int8_t copy[64]={0};
    assert(!buf.download(ctx,id,9,copy,sizeof(copy)) && !memcmp(copy,x,sizeof(x)));
    assert(buf.view(ctx,id,10,sizeof(copy),&address)==K2RT_INVALID);
    assert(!buf.release(ctx,&id) && !id);
    assert(!buf.close(&ctx,&state) && !ctx && state.consumed);
    puts("PASS shared library: preflight rollback, cross-route busy, original-thread drain, reuse, buffer range");
}
