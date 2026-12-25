// Fixed two-projection profile. All physical lifetimes go through the negotiated ABI.
#include "internal.h"
#include "qimages.h"
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

enum { GUARD=64, MAX_DATA=4160 };
// The VMFB still names the raw KERNEL bytes. Only device fetch extents are rounded.
#define FETCH_SIZE(n) (((n)+63u)&~63u)
#ifdef K2RT_ROWS16
_Static_assert(sizeof(q1_image)==892 && sizeof(q2_image)==772,"review rows16 images");
#else
_Static_assert(sizeof(q1_image)==500 && sizeof(q2_image)==340,"review new image sizes");
#endif
_Static_assert(FETCH_SIZE(sizeof(q1_image))==KL1_FIRST_EXTENT &&
               FETCH_SIZE(sizeof(q2_image))==KL1_SECOND_EXTENT,"incorrect fetch extent");
_Static_assert(FETCH_SIZE(sizeof(q1_image))<=16384 && FETCH_SIZE(sizeof(q2_image))<=16384,
               "KL1 image exceeds this profile");
static const uint64_t lengths[]={64,4160,KL1_T_BYTES,2048,KL1_Y_BYTES};
static atomic_flag lock=ATOMIC_FLAG_INIT;
// On an unconsumed close retain the handle even if the caller drops all its data.
// Only this runner's original thread can retry drain. Never replay a failed batch.
static kl1_graph graph;

int kl1_image(uint32_t stage,const uint8_t **bytes,uint64_t *length) {
    if (stage>1 || !bytes || !length) return K2RT_INVALID;
    *bytes=stage?q2_image:q1_image;
    *length=stage?sizeof(q2_image):sizeof(q1_image);
    return 0;
}
int32_t k2rt_kl1_drain_last(k2rt_state_v1 *state) {
    if (!state) return K2RT_INVALID;
    if (atomic_flag_test_and_set(&lock)) return K2RT_BUSY;
    int rc=K2RT_INVALID;
    if (graph.owner) {
        rc=graph.api.drain(graph.owner);
        if (!rc) rc=graph.api.close(&graph.owner,state);
        else graph.api.query(graph.owner,state);
    }
    atomic_flag_clear(&lock);
    return rc;
}
static int native_run(kl1_graph *g) {
    for (uint32_t s=0;s<2;s++) {
        uint64_t *args=g->data+2*s;
        int rc=g->api.launch(g->owner,s,args[0],args[1],args[2]);
        if (rc) return rc;
    }
    return g->api.wait(g->owner);
}
#ifdef K2RT_ROWS16
static int compact(const uint8_t *src,uint8_t *dst,unsigned width) {
    for (unsigned i=0;i<16;i++) {
        for (unsigned j=width;j<64;j++) if (src[64*i+j]) return K2RT_FAILED;
        memcpy(dst+width*i,src+64*i,width);
    }
    return 0;
}
#endif
static int audit(kl1_graph *g,kl1_report *r,uint8_t host[5][MAX_DATA+2*GUARD],unsigned n) {
    uint8_t actual[MAX_DATA+2*GUARD];
    for (unsigned i=0;i<5;i++) {
        size_t size=lengths[i];
        int rc=g->api.download(g->owner,i,0,actual,size+2*GUARD);
        if (rc) return rc;
        if (memcmp(actual,host[i],GUARD) ||
            memcmp(actual+GUARD+size,host[i]+GUARD+size,GUARD)) return K2RT_FAILED;
#ifdef K2RT_ROWS16
        if (i==2) {
            memcpy(r->tiled_tmp,actual+GUARD,size);
            if (compact(r->tiled_tmp,r->tmp,4)) return K2RT_FAILED;
        } else if (i==4) {
            uint8_t logical[128];
            if (memcmp(r->tiled_y,actual+GUARD,size) ||
                compact(actual+GUARD,logical,8) || memcmp(logical,r->rows[n-1].y,128)) return K2RT_FAILED;
        } else if (memcmp(actual+GUARD,host[i]+GUARD,size)) return K2RT_FAILED;
#else
        if (i==2) memcpy(r->tmp,actual+GUARD,size);
        else if (memcmp(actual+GUARD,i==4 ? r->rows[n-1].y : host[i]+GUARD,size))
            return K2RT_FAILED;
#endif
    }
    r->guards=1;
    return 0;
}
int kl1_execute(int hal,const int8_t *x,const int8_t *w1,const uint8_t *shifts,
                const int8_t *w2,kl1_report *r,unsigned n) {
    if ((hal!=0 && hal!=1) || !x || !w1 || !shifts || !w2 || !r || n>KL1_MAX_BATCH)
        return K2RT_INVALID;
#ifndef K2RT_CODE_AUDIT
    if (!n) return K2RT_INVALID;
#endif
    for (unsigned i=0;i<64;i++) if (shifts[i]<4 || shifts[i]>12) return K2RT_INVALID;
#ifdef K2RT_ROWS16
    if (k2rt_rows16_profile_v1()!=1024) return K2RT_VERSION;
#endif
    if (atomic_flag_test_and_set(&lock)) return K2RT_BUSY;
    kl1_graph *g=&graph;
    if (g->owner) {atomic_flag_clear(&lock); return K2RT_BUSY;}
    memset(g,0,sizeof(*g));
    k2rt_backend_v1 b={0};
    k2rt_request req={1,0,0,0,sizeof(g->api)};
    uint32_t written=0;
    uint64_t begin=kl1_now();
    uint8_t image1[FETCH_SIZE(sizeof(q1_image))]={0}, image2[FETCH_SIZE(sizeof(q2_image))]={0};
    memcpy(image1,q1_image,sizeof(q1_image));
    memcpy(image2,q2_image,sizeof(q2_image));
    const uint64_t sizes[2]={sizeof(image1),sizeof(image2)};
    const uint8_t *images[2]={image1,image2};
    void *vm=NULL;
    uint8_t host[5][MAX_DATA+2*GUARD];
    for (unsigned i=0;i<5;i++) memset(host[i],0xa1+i,sizeof(host[i]));
    memcpy(host[0]+GUARD,x,64);
    memcpy(host[1]+GUARD,w1,4096);
    memcpy(host[1]+GUARD+4096,shifts,64);
    memcpy(host[3]+GUARD,w2,2048);
    int rc=k2rt_q_get_api(&req,&g->api,&written);
    if (rc || written!=sizeof(g->api) || g->api.major!=1 || g->api.minor) {
        rc=K2RT_VERSION; goto done;
    }
    rc=kl1_open_xre(&b);
    if (rc) goto done;
    rc=g->api.open(&b,&g->owner);
    if (rc) {
        if (rc!=K2RT_ALREADY_OWNED) r->state.release_error=b.destroy(b.user);
        goto done;
    }
    // Register each physical extent with the owner before the first upload.
    // The owner keeps previous uploads alive while allocating subsequent slots.
    for (uint32_t i=0;!rc && i<2;i++) {
        rc=g->api.alloc(g->owner,5+i,sizes[i],&g->code[i]);
        if (!rc) rc=g->api.upload(g->owner,5+i,images[i],sizes[i]);
    }
    if (rc) goto close;
    if (hal) rc=kl1_hal_open(&vm,g);
    else for (uint32_t i=0;!rc && i<5;i++)
        rc=g->api.alloc(g->owner,i,lengths[i],&g->data[i]);
    if (rc) goto close;
    uint64_t up=kl1_now();
#ifdef K2RT_ROWS16
    for (unsigned i=0;i<5;i++) if (g->data[i]%64) {rc=K2RT_INVALID;goto close;}
#endif
    for (uint32_t i=0;!rc && i<5;i++) rc=g->api.upload(g->owner,i,host[i],lengths[i]+2*GUARD);
    if (!rc) rc=g->api.wait(g->owner);
    if (rc) goto close;
#ifdef K2RT_CODE_AUDIT
    for (uint32_t i=0;i<2;i++) {
        uint8_t actual[sizeof(image1)]={0};
        rc=g->api.download(g->owner,5+i,0,actual,sizes[i]);
        if (rc) goto close;
        if (memcmp(actual,images[i],sizes[i])) {
            fprintf(stderr,"KL1 image readback mismatch stage=%u\n",i);
            rc=K2RT_FAILED;
            goto close;
        }
        fprintf(stderr,"KL1 code stage=%u address=0x%" PRIx64 " payload=%zu extent=%" PRIu64
                       " readback=pass\n",i,g->code[i],i?sizeof(q2_image):sizeof(q1_image),sizes[i]);
    }
    r->code_verified=1;
#endif
    rc=kl1_bind(&b,g->code,sizes);
    if (rc) {g->api.fail(g->owner,rc); goto close;}
    r->upload=kl1_now()-up;
    r->setup=kl1_now()-begin;
    if (!n) goto close;
    for (unsigned i=0;i<n;i++) {
        kl1_sample *row=&r->rows[i];
        kl1_counters before=kl1_counts(&b);
        uint64_t start=kl1_now();
        rc=hal ? kl1_hal_run(vm) : native_run(g);
        row->run=kl1_now()-start;
        if (rc) goto close;
        kl1_counters after=kl1_counts(&b);
        row->launches=after.launches-before.launches;
        row->waits=after.stream_waits-before.stream_waits;
        row->submit=after.submit_ns-before.submit_ns;
        row->wait=after.wait_ns-before.wait_ns;
        if (row->launches!=2 || row->waits!=1) {rc=K2RT_FAILED; goto close;}
        uint64_t read=kl1_now();
#ifdef K2RT_ROWS16
        rc=g->api.download(g->owner,4,GUARD,r->tiled_y,sizeof(r->tiled_y));
        if (!rc) rc=compact(r->tiled_y,row->y,8);
#else
        rc=g->api.download(g->owner,4,GUARD,row->y,sizeof(row->y));
#endif
        row->d2h=kl1_now()-read;
        row->wall=kl1_now()-start;
        if (rc) goto close;
    }
    uint64_t check=kl1_now();
    rc=audit(g,r,host,n);
    r->audit=kl1_now()-check;
close:
    begin=kl1_now();
    if (vm) {
        int release=kl1_hal_close(vm);
        if (!rc) rc=release;
    }
    r->views_released=g->views_released;
    r->queues=g->queues;
    r->close_rc=kl1_close_owner(g,&b,&r->state,&r->counts);
    if (!rc) rc=r->close_rc;
    r->teardown=kl1_now()-begin;
done:
    if (rc) fprintf(stderr,"KL1 status=%d sdk=%d operation=%u accepted=%u ambiguous=%u channel=%u close=%d release=%d\n",
                    rc,r->state.primary,r->state.operation,r->state.accepted,r->state.ambiguous,
                    r->state.channel,r->close_rc,r->state.release_error);
    atomic_flag_clear(&lock);
    return rc;
}
int32_t k2rt_kl1_run_one(int hal,const int8_t *x,const int8_t *w1,const uint8_t *shifts,
                          const int8_t *w2,int32_t *y) {
    if (!y) return K2RT_INVALID;
    kl1_report r={0};
    int rc=kl1_execute(hal,x,w1,shifts,w2,&r,1);
    if (!rc) memcpy(y,r.rows[0].y,128);
    return rc;
}
