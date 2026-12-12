/* Real VMFB, HAL, and command buffer. No SDK and no tensor computation. */
#include "fleet.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static unsigned calls,fail_at;
static int step(unsigned t,uint64_t x,uint64_t w,uint64_t y) {
    assert(t==calls && x==10 && w==11 && y==12);
    ++calls;
    return calls==fail_at ? 81:0;
}
static void *foreign(void *ctx) {
    assert(fleet_hal_run(ctx)==-108 && fleet_hal_close(ctx)==-102);
    return NULL;
}
int main(int argc,char **argv) {
    unsigned char data[1660];
    assert(argc==2);
    FILE *f=fopen(argv[1],"rb");
    assert(f && fread(data,1,sizeof(data),f)==sizeof(data) && fgetc(f)==EOF);
    assert(!fclose(f));
    fleet_bindings original={.image=data,.addr={0x10000,0x20000,0x30000},
        .id={10,11,12},.count=8,.step=step};
    for (unsigned k=0;k<8;k++) {
        void *ctx=NULL;
        fleet_bindings g=original;
        switch (k) {
        case 0: g.addr[2]=g.addr[1];break;
        case 1: g.addr[1]=g.addr[0]+5120+64;break;  // only guards overlap
        case 2: g.addr[1]=0xffffffc0;break;
        case 3: g.id[2]=g.id[1];break;
        case 4: g.addr[0]++;break;
        case 5: g.id[2]=0;break;
        case 6: g.count=545;break;
        case 7: data[45]^=1;break;
        }
        assert(fleet_hal_open(&ctx,&g)!=0 && !ctx && !calls);
        if (k==7) data[45]^=1;
    }
    for (unsigned k=0;k<6;k++) {
        fleet_bindings g=original;
        calls=fail_at=0;
        void *ctx=NULL;
        if (k==4) g.count=544;
        if (k==5) g.count=0;
        assert(!fleet_hal_open(&ctx,&g) && ctx);
        pthread_t thread;
        assert(!pthread_create(&thread,NULL,foreign,ctx) && !pthread_join(thread,NULL));
        if (!k) g.addr[0]+=64;
        if (k==1) g.id[0]++;
        if (k==2) fail_at=3;
        int rc=fleet_hal_run(ctx);
        assert((k<2 && rc && !calls) || (k==2 && rc==81 && calls==3) ||
               ((k==3 || k==4) && !rc && calls==g.count) || (k==5 && rc==-108 && !calls));
        unsigned prior=calls;
        assert(fleet_hal_run(ctx)!=0 && calls==prior);
        assert(!fleet_hal_close(ctx) && g.views_released==3 && g.matched==1 &&
            g.records==1 && g.queues==calls && g.completed==calls-(k==2));
    }
    puts("PASS VMFB: eight invalid opens; stale address, stale ID, partial failure, 8/544/0, foreign-thread and replay guards");
}
