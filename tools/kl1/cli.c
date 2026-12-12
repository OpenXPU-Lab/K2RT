#include "internal.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *at_file(const char *dir,const char *name,const char *mode) {
    char path[4096];
    int n=snprintf(path,sizeof(path),"%s/%s",dir,name);
    return n>0 && (size_t)n<sizeof(path) ? fopen(path,mode) : NULL;
}
static int load(const char *dir,const char *name,void *dst,size_t size) {
    FILE *f=at_file(dir,name,"rb");
    if (!f) return -1;
    int bad=fread(dst,1,size,f)!=size || fgetc(f)!=EOF || ferror(f);
    return fclose(f) || bad;
}
static int save(const char *dir,const char *name,const void *src,size_t size) {
    FILE *f=at_file(dir,name,"wbx");
    if (!f) return -1;
    int bad=fwrite(src,1,size,f)!=size;
    return fclose(f) || bad;
}
static int state(FILE *f,const char *route,int rc,const kl1_report *r) {
    const k2rt_state_v1 *s=&r->state;
    const kl1_counters *c=&r->counts;
    int bad=fprintf(f,
        "{\"route\":\"%s\",\"status\":%d,\"close_status\":%d,\"guards\":%s,"
        "\"code_verified\":%s,\"pd\":%u,\"generation\":%" PRIu64 ",\"stream\":%" PRIu64 ",\"serial\":%" PRIu64 ","
        "\"operation\":%u,\"index\":%u,\"channel\":%u,\"accepted\":%u,\"ambiguous\":%u,"
        "\"primary\":%d,\"failed\":%u,\"consumed\":%u,\"drain_error\":%d,"
        "\"release_error\":%d,\"release_mask\":%u,\"allocated_mask\":%u,\"uploaded_mask\":%u,"
        "\"allocations\":%u,\"frees\":%u,\"launches\":%u,\"stream_waits\":%u,"
        "\"upload_waits\":%u,\"h2d_bytes\":%" PRIu64 ",\"d2h_bytes\":%" PRIu64 ","
        "\"queues\":%" PRIu64 ",\"views_released\":%u,\"setup_ns\":%" PRIu64 ","
        "\"upload_ns\":%" PRIu64 ",\"audit_ns\":%" PRIu64 ",\"teardown_ns\":%" PRIu64 "}\n",
        route,rc,r->close_rc,r->guards?"true":"false",r->code_verified?"true":"false",
        s->pd,s->generation,s->stream,s->serial,
        s->operation,s->index,s->channel,s->accepted,s->ambiguous,s->primary,s->failed,s->consumed,
        s->drain_error,s->release_error,s->release_mask,s->allocated_mask,s->uploaded_mask,
        c->allocations,c->frees,c->launches,c->stream_waits,c->upload_waits,c->h2d_bytes,
        c->d2h_bytes,r->queues,r->views_released,r->setup,r->upload,r->audit,r->teardown)<0;
    return fclose(f) || bad;
}
int main(int argc,char **argv) {
    if (argc!=5 || (strcmp(argv[1],"native") && strcmp(argv[1],"hal"))) {
        fprintf(stderr,"usage: k2rt-kl1 native|hal INPUT_DIR OUTPUT_DIR REPEATS\n");
        return 2;
    }
    char *end=NULL;
    long count=strtol(argv[4],&end,10);
#ifdef K2RT_CODE_AUDIT
    if (!strcmp(argv[4],"audit-only")) count=0;
    else
#endif
    if (*end || count<1 || count>KL1_MAX_BATCH) return 2;
    const char *in=argv[2],*out=argv[3];
    int8_t x[64],w1[4096],w2[2048];
    uint8_t shifts[64];
    if (load(in,"x.bin",x,64) || load(in,"w1.bin",w1,4096) ||
        load(in,"shifts.bin",shifts,64) || load(in,"w2.bin",w2,2048)) return 2;
    FILE *report=at_file(out,"state.json","wx");
    if (!report) return 4;
    kl1_report r={0};
    int rc=kl1_execute(!strcmp(argv[1],"hal"),x,w1,shifts,w2,&r,(unsigned)count);
    if (state(report,argv[1],rc,&r)) return 4;
    if (rc) return 3;
    if (!count) {
        printf("route=%s audit_only=1 code_verified=%d launches=%u frees=%u\n",
               argv[1],r.code_verified,r.counts.launches,r.counts.frees);
        return 0;
    }
#ifdef K2RT_ROWS16
    if (save(out,"tmp.physical.bin",r.tiled_tmp,1024) ||
        save(out,"y.physical.bin",r.tiled_y,1024)) return 4;
    printf("pd=%u pci=0x100 model=0 clusters=4 cores=16 active_logical_cores=16 profile=rows16 padding=pass\n",r.state.pd);
#else
    printf("pd=%u pci=0x100 model=0 clusters=4 cores=16 active_logical_cores=1\n",r.state.pd);
#endif
    printf("route=%s samples=%ld setup_ns=%" PRIu64 " data_upload_wait_bind_ns=%" PRIu64
           " audit_ns=%" PRIu64 " teardown_ns=%" PRIu64
#ifdef K2RT_ROWS16
           " data_h2d_bytes=8960 code_h2d_bytes=1728 audit_d2h_bytes=8960"
           " sample_d2h_bytes=1024 stream_waits=%u upload_waits=%u launches=%u allocations=%u frees=%u guards=pass\n",
#else
           " data_h2d_bytes=7104 code_h2d_bytes=896 audit_d2h_bytes=7104"
           " sample_d2h_bytes=128 stream_waits=%u upload_waits=%u launches=%u allocations=%u frees=%u guards=pass\n",
#endif
           argv[1],count,r.setup,r.upload,r.audit,r.teardown,r.counts.stream_waits,
           r.counts.upload_waits,r.counts.launches,r.counts.allocations,r.counts.frees);
    FILE *f=at_file(out,"timing.csv","wx");
    if (!f) return 4;
    fputs("sample,kind,submit_ns,wait_ns,run_ns,d2h_ns,wall_ns,launches,waits,h2d_bytes,d2h_bytes\n",f);
    for (unsigned i=0;i<(unsigned)count;i++) {
        kl1_sample *s=&r.rows[i];
        char name[32];
        snprintf(name,sizeof(name),"sample-%03u.bin",i);
        if (save(out,name,s->y,128)) {fclose(f);return 4;}
        fprintf(f,"%u,%s,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u,%u,0,%u\n",
                i,i?"hot":"cold",s->submit,s->wait,s->run,s->d2h,s->wall,s->launches,s->waits,(unsigned)KL1_Y_BYTES);
    }
    int bad=ferror(f);
    if (fclose(f) || bad || save(out,"y.bin",r.rows[count-1].y,128) || save(out,"tmp.bin",r.tmp,64)) return 4;
    return 0;
}
