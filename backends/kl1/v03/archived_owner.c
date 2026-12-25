#include "archived_owner.h"

_Static_assert(sizeof(uintptr_t)==8,"archived XRE address width");

static bool usable(const k2rt_v03_archived_pd *d) {
    return d && d->available && pthread_equal(d->thread,pthread_self());
}

static int32_t select_domain(void *user,uint32_t pd) {
    k2rt_v03_archived_owner *owner=user;
    if (!owner || !owner->ready || pd>=K2RT_V03_PDS ||
        !pthread_equal(owner->thread,pthread_self()) || !usable(&owner->pd[pd]))
        return K2RT_OWNER;
    const int target=owner->pd[pd].grant.sdk_device;
    int current=-1;
    int rc=xpu_current_device(&current);
    if (!rc && current!=target) rc=xpu_set_device(target);
    return rc;
}

static int32_t check_domain(void *user,uint32_t pd,uint64_t generation,uint64_t stream) {
    const k2rt_v03_archived_pd *d=user;
    if (!usable(d) || d->grant.pd!=pd || d->grant.generation!=generation ||
        (uintptr_t)d->grant.stream!=stream) return K2RT_OWNER;
    if (d->allocation_uncertain) return K2RT_BUSY;
    int current=-1;
    int rc=xpu_current_device(&current);
    if (rc || current!=d->grant.sdk_device) return rc ? rc : K2RT_OWNER;
    uint64_t pci=0,model=0;
    rc=xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,current);
    if (!rc) rc=xpu_device_get_attr(&model,XPUATTR_MODEL,current);
    if (rc || pci!=d->grant.pci || model!=d->grant.model) return rc ? rc : K2RT_OWNER;
    return 0;
}

static int32_t allocate(void *user,uint32_t slot,uint64_t bytes,uint64_t *base) {
    (void)slot;
    k2rt_v03_archived_pd *d=user;
    if (!usable(d) || !base || !bytes) return K2RT_INVALID;
    *base=0;
    void *address=NULL;
#ifdef K2RT_ENABLE_TIER9
    int rc=xpu_malloc(&address,bytes,d->allocating_workspace ? XPU_MEM_L3 : XPU_MEM_MAIN);
#else
    int rc=xpu_malloc(&address,bytes,XPU_MEM_MAIN);
#endif
    if (rc) {
        /* An unexpected reported address cannot be handed to Rust or freed
         * unless the failed allocation's ownership can be resolved. */
        if (address) d->allocation_uncertain=true;
        return rc;
    }
    if (!address) return K2RT_BACKEND;
    *base=(uintptr_t)address;
    return 0;
}

static int32_t release(void *user,uint32_t slot,uint64_t base) {
    (void)slot;
    const k2rt_v03_archived_pd *d=user;
    if (!usable(d) || !base) return K2RT_INVALID;
    if (d->copy_uncertain || d->allocation_uncertain) return K2RT_BUSY;
    return xpu_free((void*)(uintptr_t)base);
}

static int32_t upload(void *user,uint64_t base,const void *src,uint64_t bytes) {
    k2rt_v03_archived_pd *d=user;
    if (!usable(d) || !base || !src || !bytes) return K2RT_INVALID;
    if (d->copy_uncertain || d->allocation_uncertain) return K2RT_BUSY;
    int rc=xpu_memcpy((void*)(uintptr_t)base,src,bytes,XPU_HOST_TO_DEVICE);
    if (rc) d->copy_uncertain=true;
    return rc;
}

static int32_t download(void *user,uint64_t base,void *dst,uint64_t bytes) {
    k2rt_v03_archived_pd *d=user;
    if (!usable(d) || !base || !dst || !bytes) return K2RT_INVALID;
    if (d->copy_uncertain || d->allocation_uncertain) return K2RT_BUSY;
    int rc=xpu_memcpy(dst,(const void*)(uintptr_t)base,bytes,XPU_DEVICE_TO_HOST);
    if (rc) d->copy_uncertain=true;
    return rc;
}

static int32_t complete(void *user,uint32_t channel) {
    const k2rt_v03_archived_pd *d=user;
    if (!usable(d)) return K2RT_OWNER;
    /* The archived ABI does not prove quiescence after a failed copy. */
    if (d->copy_uncertain || d->allocation_uncertain) return K2RT_BUSY;
    if (channel==K2RT_UPLOAD) return xpu_wait(NULL);
    if (channel==K2RT_STREAM) return xpu_wait(d->grant.stream);
    return K2RT_INVALID;
}

static int32_t destroy(void *user) {
    k2rt_v03_archived_pd *d=user;
    if (!usable(d)) return K2RT_OWNER;
    if (d->copy_uncertain || d->allocation_uncertain) return K2RT_BUSY;
    XPUStream stream=d->grant.stream;
    /* Rust close consumes this stream reference even if destruction fails. */
    d->available=false;
    d->grant.stream=NULL;
    return xpu_stream_destroy(stream);
}

k2rt_status k2rt_v03_archived_owner_init(k2rt_v03_archived_owner *owner,
                                      const k2rt_v03_archived_grant *grants,size_t count,
                                      k2rt_v03_domains *out) {
    if (!owner || owner->ready || !grants || !count || count>K2RT_V03_PDS || !out)
        return K2RT_INVALID;
    if (count==2 && (grants[0].pd==grants[1].pd ||
        grants[0].stream==grants[1].stream || grants[0].sdk_device==grants[1].sdk_device))
        return K2RT_INVALID;
    for (size_t i=0;i<count;i++)
        if (grants[i].pd>=K2RT_V03_PDS || grants[i].sdk_device<0 ||
            !grants[i].generation || !grants[i].stream) return K2RT_INVALID;
    owner->thread=pthread_self();
    for (size_t i=0;i<count;i++) {
        k2rt_v03_archived_pd *d=&owner->pd[grants[i].pd];
        *d=(k2rt_v03_archived_pd){
            .grant=grants[i],.thread=owner->thread,.available=true
        };
    }
    owner->ready=true;
    *out=(k2rt_v03_domains){
        .major=K2RT_V03_MAJOR,.bytes=sizeof(*out),.user=owner,.select=select_domain
    };
    return 0;
}

k2rt_status k2rt_v03_archived_owner_backend(k2rt_v03_archived_owner *owner,
                                         uint32_t pd,k2rt_backend_v1 *out) {
    if (!owner || !owner->ready || pd>=K2RT_V03_PDS || !out) return K2RT_INVALID;
    k2rt_v03_archived_pd *d=&owner->pd[pd];
    if (!usable(d)) return K2RT_OWNER;
    *out=(k2rt_backend_v1){
        .major=1,.bytes=sizeof(*out),.pd=pd,.generation=d->grant.generation,
        .stream=(uintptr_t)d->grant.stream,.user=d,.check=check_domain,
        .alloc=allocate,.release=release,.upload=upload,.wait=complete,
        .download=download,.destroy=destroy
    };
    return 0;
}
