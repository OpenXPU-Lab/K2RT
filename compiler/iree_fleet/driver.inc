/* Included before process() in the pinned native gate source. The HAL queue
 * controls tile count. The transfer and oracle code is common to both paths. */
#include "fleet.h"
static fleet_bindings fb;
static uint64_t record_ns,invoke_ns,release_ns;

static int tile_step(unsigned index,uint64_t x,uint64_t w,uint64_t y) {
    if (index!=j.submissions || index>=(j.limit?j.limit:1) ||
        x!=j.id[1] || w!=j.id[2] || y!=j.id[3]) return K2RT_INVALID;
    j.tile=index;
    /* TILE_BODY */
    return 0;
}
static int run_graph(void) {
    fb=(fleet_bindings){.image=data[0]+G,.step=tile_step,.count=j.limit};
    for (unsigned i=0;i<3;i++) {fb.addr[i]=j.ptr[i+1];fb.id[i]=j.id[i+1];}
    void *graph=NULL;
    uint64_t t=kl1_now();
    TRY(fleet_hal_open(&graph,&fb));
    record_ns=kl1_now()-t;
    t=kl1_now();
    int rc=j.limit ? fleet_hal_run(graph) : tile_step(0,j.id[1],j.id[2],j.id[3]);
    invoke_ns=kl1_now()-t;
    t=kl1_now();
    int close_rc=fleet_hal_close(graph);
    release_ns=kl1_now()-t;
    if (rc) return rc;
    if (close_rc || fb.matched!=1 || fb.records!=1 || fb.views_released!=3 ||
        fb.queues!=j.limit || fb.completed!=j.limit) return K2RT_FAILED;
    return 0;
}
static int graph_report(void) {
    FILE *f=fopen("hal.json","wx");
    if (!f) return 1;
    int ok=fprintf(f,"{\"record_ns\":%" PRIu64 ",\"invoke_ns\":%" PRIu64 ",\"release_ns\":%" PRIu64
        ",\"matched\":%u,\"dispatch_records\":%u,\"released\":%u,\"queue_calls\":%" PRIu64
        ",\"completed\":%" PRIu64 "}\n",record_ns,invoke_ns,release_ns,fb.matched,
        fb.records,fb.views_released,fb.queues,fb.completed)>0;
    return fclose(f) || !ok;
}
