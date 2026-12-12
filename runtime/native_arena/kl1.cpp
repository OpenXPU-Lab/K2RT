#include "k2rt_native_arena.h"
#include "../admission/gate.h"
#include <xpu/runtime.h>
#include <atomic>
#include <new>
#include <thread>

namespace {
struct Owner {
    uint32_t pd=0;
    uint64_t generation=0;
    XPUStream stream=nullptr;
    std::thread::id thread=std::this_thread::get_id();
};
int validate(void *p,uint32_t pd,uint64_t generation,uint64_t stream) noexcept {
    auto *o=static_cast<Owner*>(p);
    if(o->thread!=std::this_thread::get_id() || o->pd!=pd || o->generation!=generation ||
       uintptr_t(o->stream)!=stream)return K2RT_OWNER;
    int current=-1;
    int rc=xpu_current_device(&current);
    return rc?rc:current!=static_cast<int>(pd)?K2RT_OWNER:K2RT_OK;
}
int alloc(void*,uint32_t,uint64_t n,uint64_t *out) noexcept {
    void *p=nullptr;
    int rc=xpu_malloc(&p,n,XPU_MEM_MAIN);
    if(!rc)*out=uintptr_t(p);
    return rc;
}
int release(void*,uint32_t,uint64_t ptr) noexcept {return xpu_free(reinterpret_cast<void*>(ptr));}
int no_upload(void*,uint64_t,const void*,uint64_t) noexcept {return K2RT_UNSUPPORTED;}
int no_download(void*,uint64_t,void*,uint64_t) noexcept {return K2RT_UNSUPPORTED;}
int control_wait(void *user,uint32_t) noexcept {return xpu_wait(static_cast<Owner*>(user)->stream);}
int external_wait(void*) noexcept {return xpu_wait(nullptr);}
int destroy(void *p) noexcept {
    auto *o=static_cast<Owner*>(p);
    int rc=xpu_stream_destroy(o->stream);
    delete o;
    return rc;
}
}
extern "C" k2rt_status k2rt_native_arena_open_kl1(uint64_t bytes,k2rt_native_arena **out) {
    if(!out || *out || !bytes || (bytes&255))return K2RT_INVALID;
    int pd=-1,count=0;
    uint64_t pci=0,sku=0;
    if(xpu_device_count(&count) || xpu_current_device(&pd))return K2RT_BACKEND;
    if(count!=2 || pd<0 || pd>1)return K2RT_UNSUPPORTED;
    if(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd) ||
       xpu_device_get_attr(&sku,XPUATTR_MODEL,pd))return K2RT_BACKEND;
    if(pci!=0x100 || sku!=0)return K2RT_UNSUPPORTED;
    k2rt_admission::Gate gate;
    int rc=gate.acquire(k2rt_admission::profile_bdf);
    if(rc)return rc;
    auto *o=new(std::nothrow) Owner;
    if(!o)return K2RT_NOMEM;
    static std::atomic<uint64_t> generation{1};
    o->pd=static_cast<uint32_t>(pd);
    o->generation=generation.fetch_add(1);
    if(xpu_stream_create(&o->stream) || !o->stream){delete o;return K2RT_BACKEND;}
    k2rt_native_provider_v1 provider{{1,sizeof(k2rt_backend_v1),o->pd,0,o->generation,uintptr_t(o->stream),
        o,validate,alloc,release,no_upload,nullptr,nullptr,control_wait,no_download,destroy},external_wait};
    k2rt_native_arena_api_v1 api{};
    k2rt_request request{1,0,0,0,sizeof api};
    uint32_t written=0;
    rc=k2rt_native_arena_get_api(&request,&api,&written);
    if(!rc)rc=api.open(&provider,bytes,out);
    if(rc && !*out && rc!=K2RT_ALREADY_OWNED && destroy(o))return K2RT_RELEASE;
    return rc;
}
