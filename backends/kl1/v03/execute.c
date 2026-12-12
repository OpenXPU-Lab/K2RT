#include "v03.h"
#include "images.h"
#include "../../../runtime/admission/image_admission.h"
#include <pthread.h>
#include <stdlib.h>

_Static_assert(sizeof(uintptr_t)==8 && sizeof(int)==4,"XRE host ABI");
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error KL1 argument scalars require a little-endian host
#endif

enum { COPY_CHUNK=1024*1024, MAX_IMAGE=16384 };
extern int k2rt_v03_range_fits(const uint64_t*,k2rt_v03_range);

typedef struct { uint64_t id, base; } allocation;
typedef struct {
    k2rt_context *owner;
    k2rt_backend_v1 backend;
    allocation arenas[K2RT_V03_ARENAS];
    void *functions[K2RT_V03_ENTRIES];
} domain;
struct k2rt_v03_session {
    k2rt_v03_xre xre;
    k2rt_v03_domains provider;
    k2rt_buffer_api_v1 buffers;
    domain domains[K2RT_V03_PDS];
    k2rt_v03_arenas capacities;
    k2rt_v03_report report;
    pthread_t thread;
    bool busy, allocated, started, uncertain_function;
};

static int enter(k2rt_v03_session *s,bool active) {
    if (!s) return K2RT_INVALID;
    if (!pthread_equal(s->thread,pthread_self())) return K2RT_OWNER;
    if (s->busy) return K2RT_BUSY;
    if (active && (s->report.failed || s->report.closing)) return K2RT_FAILED;
    s->busy=true;
    return 0;
}

static int leave(k2rt_v03_session *s,int rc) {
    s->busy=false;
    return rc;
}

static int fault(k2rt_v03_session *s,uint32_t pd,uint32_t op,uint32_t i,int rc,int sdk) {
    if (!s->report.failed) {
        s->report.first_status=rc;
        s->report.sdk=sdk;
        s->report.pd=pd;
        s->report.operation=op;
        s->report.index=i;
    }
    s->report.failed=1;
    return rc;
}

static int buffer_fault(k2rt_v03_session *s,uint32_t pd,uint32_t op,uint32_t i,int rc) {
    k2rt_state_v1 state={0};
    if (s->domains[pd].owner) s->buffers.query(s->domains[pd].owner,&state);
    return fault(s,pd,op,i,rc,state.primary);
}

static int select_owner(k2rt_v03_session *s,uint32_t pd) {
    const domain *d=&s->domains[pd];
    if (!d->owner) return K2RT_OWNER;
    int rc=s->provider.select(s->provider.user,pd);
    if (!rc) rc=d->backend.check(d->backend.user,pd,d->backend.generation,d->backend.stream);
    return rc;
}

static bool aperture(uint64_t base,uint64_t bytes) {
    const uint64_t window=UINT64_C(1)<<32;
    return base && bytes && bytes<=window-(base&UINT32_MAX) && bytes<=UINT64_MAX-base;
}

k2rt_status k2rt_v03_session_create(const k2rt_v03_xre *xre,const k2rt_v03_domains *provider,
                                  k2rt_v03_session **out) {
    if (!out || *out || !xre || !provider) return K2RT_INVALID;
    if (xre->major!=K2RT_V03_MAJOR || xre->bytes!=sizeof(*xre) ||
        provider->major!=K2RT_V03_MAJOR || provider->bytes!=sizeof(*provider))
        return K2RT_VERSION;
    if (!xre->create_cl_func || !xre->launch_config || !xre->launch_argument_set ||
        !xre->launch_async || !xre->wait || !provider->select) return K2RT_INVALID;
    k2rt_v03_session *s=calloc(1,sizeof(*s));
    if (!s) return K2RT_NOMEM;
    const k2rt_request request={1,0,0,0,sizeof(s->buffers)};
    uint32_t written=0;
    int rc=k2rt_buffer_get_api(&request,&s->buffers,&written);
    if (rc || written!=sizeof(s->buffers) || s->buffers.bytes!=sizeof(s->buffers) ||
        s->buffers.major!=1 || s->buffers.minor || s->buffers.reserved) {
        free(s);
        return rc ? rc : K2RT_VERSION;
    }
    s->xre=*xre;
    s->provider=*provider;
    s->thread=pthread_self();
    s->report.index=UINT32_MAX;
    *out=s;
    return 0;
}

k2rt_status k2rt_v03_take_domain(k2rt_v03_session *s,const k2rt_backend_v1 *b) {
    int rc=enter(s,true);
    if (rc) return rc;
    if (!b || b->major!=1 || b->bytes!=sizeof(*b) || b->pd>=K2RT_V03_PDS ||
        s->domains[b->pd].owner || s->allocated || b->setup || b->launch)
        return leave(s,K2RT_INVALID);
    domain *d=&s->domains[b->pd];
    rc=s->provider.select(s->provider.user,b->pd);
    if (!rc) rc=s->buffers.open(b,&d->owner);
    if (!rc) d->backend=*b;
    return leave(s,rc);
}

static int allocate(k2rt_v03_session *s,uint32_t pd,uint64_t bytes,allocation *to) {
    const domain *d=&s->domains[pd];
    int rc=s->buffers.alloc(d->owner,bytes,&to->id);
    if (!rc) rc=s->buffers.view(d->owner,to->id,0,bytes,&to->base);
    if (!rc && (to->base%64 || !aperture(to->base,bytes))) rc=K2RT_UNSUPPORTED;
    return rc;
}

k2rt_status k2rt_v03_alloc(k2rt_v03_session *s,const k2rt_v03_arenas sizes) {
    int rc=enter(s,true);
    if (rc) return rc;
    if (!sizes || s->allocated) return leave(s,K2RT_INVALID);
    for (uint32_t pd=0;pd<K2RT_V03_PDS;pd++)
        for (uint32_t id=0;id<K2RT_V03_ARENAS;id++)
            if (sizes[pd][id] && (!s->domains[pd].owner || sizes[pd][id]>(UINT64_C(1)<<32)))
                return leave(s,K2RT_INVALID);
    memcpy(s->capacities,sizes,sizeof(s->capacities));
    for (uint32_t pd=0;pd<K2RT_V03_PDS;pd++) {
        if (!s->domains[pd].owner) continue;
        rc=select_owner(s,pd);
        if (rc) return leave(s,fault(s,pd,K2RT_V03_CHECK,UINT32_MAX,K2RT_OWNER,rc));
        for (uint32_t id=0;id<K2RT_V03_ARENAS;id++) {
            if (!sizes[pd][id]) continue;
            rc=allocate(s,pd,sizes[pd][id],&s->domains[pd].arenas[id]);
            if (rc) return leave(s,buffer_fault(s,pd,K2RT_V03_ALLOC,UINT32_MAX,rc));
        }
    }
    s->allocated=true;
    return leave(s,0);
}

k2rt_status k2rt_v03_bind(k2rt_v03_session *s,const k2rt_v03_image_policy *policy,
                        const unsigned char *payload,size_t bytes) {
    int rc=enter(s,true);
    if (rc) return rc;
    if (!policy || policy->pd>=K2RT_V03_PDS || !payload || !bytes || bytes>MAX_IMAGE ||
        bytes%4 || policy->payload_bytes!=bytes || policy->pc!=0 || s->started)
        return leave(s,K2RT_INVALID);
    domain *d=&s->domains[policy->pd];
    const k2rt_v03_entry *e=k2rt_v03_entry_info(policy->entry);
    if (!d->owner || !e || d->functions[policy->entry] || !s->allocated ||
        policy->generation!=d->backend.generation || policy->stream!=d->backend.stream)
        return leave(s,K2RT_INVALID);
    if (!policy->payload_sha || bytes!=v03_images[policy->entry].bytes ||
        strcmp(policy->payload_sha,v03_images[policy->entry].sha) ||
        !image_hash_matches_with(payload,bytes,v03_images[policy->entry].sha,SHA256))
        return leave(s,K2RT_FAILED);
    const uint32_t pd=policy->pd,extent=(uint32_t)((bytes+63)&~(size_t)63);
    unsigned char padded[MAX_IMAGE]={0},readback[MAX_IMAGE];
    memcpy(padded,payload,bytes);
    rc=select_owner(s,pd);
    if (rc) return leave(s,fault(s,pd,K2RT_V03_CHECK,UINT32_MAX,K2RT_OWNER,rc));
    // The Rust owner retains every successful code allocation until close.
    allocation code={0};
    rc=allocate(s,pd,extent,&code);
    if (!rc) {
        rc=s->buffers.upload(d->owner,code.id,0,padded,extent);
        if (!rc) {
            s->report.h2d_bytes+=extent;
            rc=s->buffers.download(d->owner,code.id,0,readback,extent);
            if (!rc) s->report.d2h_bytes+=extent;
        }
    }
    if (rc) return leave(s,buffer_fault(s,pd,K2RT_V03_BIND,UINT32_MAX,rc));
    if (memcmp(readback,padded,extent))
        return leave(s,fault(s,pd,K2RT_V03_BIND,UINT32_MAX,K2RT_FAILED,0));
    void *fn=NULL;
    rc=s->xre.create_cl_func(&fn,code.base,extent,policy->pc,e->words,0,e->symbol,true);
    if (rc || !fn) {
        s->uncertain_function=true;
        return leave(s,fault(s,pd,K2RT_V03_BIND,UINT32_MAX,K2RT_BACKEND,rc));
    }
    for (uint32_t i=0;i<K2RT_V03_ENTRIES;i++) {
        if (d->functions[i]==fn) {
            s->uncertain_function=true;
            return leave(s,fault(s,pd,K2RT_V03_BIND,UINT32_MAX,K2RT_BACKEND,0));
        }
    }
    d->functions[policy->entry]=fn;
    return leave(s,0);
}

static int transfer(k2rt_v03_session *s,uint32_t pd,k2rt_v03_range r,void *output,
                    const void *input,uint32_t i) {
    const domain *d=&s->domains[pd];
    const uint64_t id=d->arenas[r.arena].id;
    int rc=select_owner(s,pd);
    if (rc) return fault(s,pd,K2RT_V03_CHECK,i,K2RT_OWNER,rc);
    if (input) rc=s->buffers.upload(d->owner,id,r.offset,input,r.bytes);
    else rc=s->buffers.download(d->owner,id,r.offset,output,r.bytes);
    if (rc) return buffer_fault(s,pd,K2RT_V03_TRANSFER,i,rc);
    if (input) s->report.h2d_bytes+=r.bytes;
    else s->report.d2h_bytes+=r.bytes;
    return 0;
}

static int import_export(k2rt_v03_session *s,uint32_t pd,k2rt_v03_range r,void *out,
                         const void *in) {
    int rc=enter(s,true);
    if (rc) return rc;
    if (!s->allocated || (!out && !in) || pd>=K2RT_V03_PDS ||
        !k2rt_v03_range_fits(s->capacities[pd],r) ||
        (in && s->started && (r.arena==K2RT_V03_CONST || r.arena==K2RT_V03_HISTORY)))
        return leave(s,K2RT_INVALID);
    return leave(s,transfer(s,pd,r,out,in,UINT32_MAX));
}

k2rt_status k2rt_v03_upload(k2rt_v03_session *s,uint32_t pd,k2rt_v03_range r,const void *p) {
    return import_export(s,pd,r,NULL,p);
}

k2rt_status k2rt_v03_download(k2rt_v03_session *s,uint32_t pd,k2rt_v03_range r,void *p) {
    return import_export(s,pd,r,p,NULL);
}

typedef struct {
    void *function;
    uint64_t ptrs[4];
} resolved;

static int wait_tail(k2rt_v03_session *s,uint32_t pd,uint32_t i,bool reselect) {
    const uint32_t bit=1u<<pd;
    if (!(s->report.pending_pd_mask&bit)) return 0;
    if (reselect) {
        int rc=select_owner(s,pd);
        if (rc) return fault(s,pd,K2RT_V03_CHECK,i,K2RT_OWNER,rc);
    }
    int rc=s->xre.wait((void*)(uintptr_t)s->domains[pd].backend.stream);
    if (rc) return fault(s,pd,K2RT_V03_WAIT,i,K2RT_BACKEND,rc);
    s->report.waits++;
    s->report.pending_pd_mask&=~bit;
    s->report.launch_ambiguous=0;
    return 0;
}

static int launch(k2rt_v03_session *s,const k2rt_v03_command *k,const resolved *r,uint32_t i) {
    const uint32_t pd=k->pd;
    const k2rt_v03_entry *e=k2rt_v03_entry_info(k->kernel.entry);
    int rc=s->xre.launch_config(K2RT_V03_CLUSTERS,K2RT_V03_CORES,
                                (void*)(uintptr_t)s->domains[pd].backend.stream);
    if (rc) return fault(s,pd,K2RT_V03_CONFIG,i,K2RT_BACKEND,rc);
    for (uint32_t j=0;j<e->pointers && !rc;j++)
        rc=s->xre.launch_argument_set(&r->ptrs[j],sizeof(uint64_t),8*j);
    for (uint32_t j=0;j<e->scalars && !rc;j++)
        rc=s->xre.launch_argument_set(&k->kernel.scalars[j],sizeof(uint32_t),8*e->pointers+4*j);
    if (rc) return fault(s,pd,K2RT_V03_SET_ARG,i,K2RT_BACKEND,rc);
    s->report.pending_pd_mask|=1u<<pd;
    s->report.launch_ambiguous=1;
    s->report.launches_attempted++;
    rc=s->xre.launch_async(r->function);
    if (rc) return fault(s,pd,K2RT_V03_LAUNCH,i,K2RT_BACKEND,rc);
    s->report.accepted++;
    s->report.launch_ambiguous=0;
    return 0;
}

static int copy_range(k2rt_v03_session *s,const k2rt_v03_command *c,void *bounce,uint32_t i) {
    k2rt_v03_range a=c->copy.src,b=c->copy.dst;
    for (uint64_t pos=0;pos<a.bytes;) {
        const uint64_t n=a.bytes-pos>COPY_CHUNK ? COPY_CHUNK : a.bytes-pos;
        const k2rt_v03_range src={a.offset+pos,n,a.arena},dst={b.offset+pos,n,b.arena};
        int rc=transfer(s,c->pd,src,bounce,NULL,i);
        if (!rc) rc=transfer(s,c->copy.dst_pd,dst,NULL,bounce,i);
        if (rc) return rc;
        s->report.copy_bytes+=n;
        pos+=n;
    }
    return 0;
}

k2rt_status k2rt_v03_submit(k2rt_v03_session *s,const k2rt_v03_plan *plan) {
    int rc=enter(s,true);
    if (rc) return rc;
    const k2rt_v03_arenas *sizes=k2rt_v03_plan_arenas(plan);
    if (!s->allocated || !sizes || memcmp(*sizes,s->capacities,sizeof(s->capacities)))
        return leave(s,K2RT_INVALID);
    uint32_t count=0;
    const k2rt_v03_command *commands=k2rt_v03_plan_commands(plan,&count);
    rc=k2rt_v03_plan_check(*sizes,commands,count,NULL);
    if (rc) return leave(s,rc);
    resolved *packed=calloc(count,sizeof(*packed));
    if (!packed) return leave(s,K2RT_NOMEM);
    void *bounce=NULL;
    for (uint32_t i=0;i<count;i++) {
        const k2rt_v03_command *cmd=&commands[i];
        if (cmd->kind==K2RT_V03_COPY && !bounce) {
            bounce=malloc(COPY_CHUNK);
            if (!bounce) { rc=K2RT_NOMEM; goto done; }
        }
        if (cmd->kind!=K2RT_V03_KERNEL) continue;
        const domain *d=&s->domains[cmd->pd];
        packed[i].function=d->functions[cmd->kernel.entry];
        if (!packed[i].function) { rc=K2RT_INVALID; goto done; }
        const k2rt_v03_entry *e=k2rt_v03_entry_info(cmd->kernel.entry);
        for (uint32_t j=0;j<e->pointers;j++) {
            const k2rt_v03_range r=cmd->kernel.ptrs[j];
            const uint64_t base=d->arenas[r.arena].base;
            if (!base || r.offset>UINT64_MAX-base || !aperture(base+r.offset,r.bytes)) {
                rc=K2RT_UNSUPPORTED;
                goto done;
            }
            packed[i].ptrs[j]=base+r.offset;
        }
    }
    s->started=true;
    uint32_t active=K2RT_V03_PDS;
    for (uint32_t i=0;i<count;i++) {
        const k2rt_v03_command *cmd=&commands[i];
        if (active<K2RT_V03_PDS && (cmd->kind!=K2RT_V03_KERNEL || active!=cmd->pd)) {
            rc=wait_tail(s,active,i,false);
            if (rc) goto done;
            active=K2RT_V03_PDS;
        }
        if (cmd->kind==K2RT_V03_COPY) rc=copy_range(s,cmd,bounce,i);
        if (cmd->kind==K2RT_V03_KERNEL) {
            if (active!=cmd->pd) {
                int sdk=select_owner(s,cmd->pd);
                if (sdk) {
                    rc=fault(s,cmd->pd,K2RT_V03_CHECK,i,K2RT_OWNER,sdk);
                    goto done;
                }
                active=cmd->pd;
            }
            rc=launch(s,cmd,&packed[i],i);
        }
        if (rc) goto done;
    }
    if (active<K2RT_V03_PDS) rc=wait_tail(s,active,count,false);
done:
    free(bounce);  // Rust uses its own private stable staging on both copy legs.
    free(packed);  // XRE setter receives scalar bytes synchronously.
    return leave(s,rc);
}

k2rt_status k2rt_v03_report_state(k2rt_v03_session *s,k2rt_v03_report *out) {
    if (!out) return K2RT_INVALID;
    int rc=enter(s,false);
    if (rc) return rc;
    *out=s->report;
    return leave(s,0);
}

k2rt_status k2rt_v03_drain(k2rt_v03_session *s) {
    int rc=enter(s,false);
    if (rc) return rc;
    for (uint32_t pd=0;pd<K2RT_V03_PDS && !rc;pd++) {
        domain *d=&s->domains[pd];
        if (!d->owner) continue;
        rc=wait_tail(s,pd,s->report.index,true);
        if (rc) break;
        k2rt_state_v1 state={0};
        rc=s->buffers.query(d->owner,&state);
        if (rc || state.channel==K2RT_IDLE) continue;
        rc=select_owner(s,pd);
        if (!rc) rc=s->buffers.drain(d->owner);
    }
    if (!rc && s->uncertain_function) rc=K2RT_BUSY;
    s->report.drain_status=rc;
    return leave(s,rc);
}

k2rt_status k2rt_v03_close(k2rt_v03_session **handle) {
    if (!handle) return K2RT_INVALID;
    k2rt_v03_session *s=*handle;
    int rc=enter(s,false);
    if (rc) return rc;
    s->report.closing=1;
    if (s->uncertain_function || s->report.pending_pd_mask) return leave(s,K2RT_BUSY);
    for (uint32_t pd=0;pd<K2RT_V03_PDS;pd++) {
        domain *d=&s->domains[pd];
        if (!d->owner) continue;
        k2rt_state_v1 state={0};
        rc=s->buffers.query(d->owner,&state);
        if (rc || state.channel!=K2RT_IDLE) return leave(s,rc ? rc : K2RT_BUSY);
        if (!s->xre.retire_func) {
            for (uint32_t i=0;i<K2RT_V03_ENTRIES;i++)
                if (d->functions[i]) return leave(s,K2RT_BUSY);
        }
    }
    for (uint32_t pd=0;pd<K2RT_V03_PDS;pd++) {
        domain *d=&s->domains[pd];
        if (!d->owner) continue;
        rc=select_owner(s,pd);
        if (rc) return leave(s,fault(s,pd,K2RT_V03_CHECK,UINT32_MAX,K2RT_OWNER,rc));
        for (uint32_t i=0;i<K2RT_V03_ENTRIES;i++) {
            if (!d->functions[i]) continue;
            rc=s->xre.retire_func(d->functions[i]);
            d->functions[i]=NULL;
            if (rc) {
                s->uncertain_function=true;
                s->report.release_status=rc;
                return leave(s,fault(s,pd,K2RT_V03_RETIRE,UINT32_MAX,K2RT_RELEASE,rc));
            }
        }
    }
    for (uint32_t pd=0;pd<K2RT_V03_PDS;pd++) {
        domain *d=&s->domains[pd];
        if (!d->owner) continue;
        rc=select_owner(s,pd);
        if (rc) return leave(s,fault(s,pd,K2RT_V03_CHECK,UINT32_MAX,K2RT_OWNER,rc));
        k2rt_state_v1 state={0};
        rc=s->buffers.close(&d->owner,&state);
        if (rc && !s->report.release_status) s->report.release_status=rc;
        if (d->owner) return leave(s,rc ? rc : K2RT_BUSY);
    }
    rc=s->report.release_status;
    *handle=NULL;
    free(s);
    return rc;
}
