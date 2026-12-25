#include "provider.h"
#include "../../tensor/xdnn/int8_fc.h"
#include <xpu/runtime.h>
#ifdef K2RT_POOL_PHYSICAL_RANK
#include "../../backends/kl1/xre_rank.h"
#endif
#include <atomic>
#include <new>
#include <thread>
#if defined(K2RT_WITH_W8A16) || defined(K2RT_WITH_TENSOR)
#include "../resident/provider.hpp"
#endif

namespace {
namespace xdnn = baidu::xpu::api;
static_assert(sizeof(uintptr_t)==8 && sizeof(float)==4);
struct Device {
    std::thread::id thread=std::this_thread::get_id();
    uint32_t pd;
#ifdef K2RT_POOL_PHYSICAL_RANK
    int slot;
#endif
    uint64_t generation;
    XPUStream stream=nullptr;
    xdnn::Context *ctx=nullptr;
    bool uncertain=false;
};
int check(void *user,uint32_t pd,uint64_t gen,uint64_t stream) noexcept {
    auto *d=static_cast<Device*>(user);
    if(d->thread!=std::this_thread::get_id() || d->generation!=gen || d->pd!=pd ||
       !stream || stream!=uintptr_t(d->stream) || d->ctx->get_stream()!=d->stream) return K2RT_OWNER;
    int current=-1;
    int rc=xpu_current_device(&current);
#ifdef K2RT_POOL_PHYSICAL_RANK
    return rc ? rc : current==d->slot ? 0 : K2RT_OWNER;
#else
    return rc ? rc : current==int(pd) ? 0 : K2RT_OWNER;
#endif
}
int allocate(void*,uint32_t,uint64_t bytes,uint64_t *base) noexcept {
    void *ptr=nullptr;
    int rc=xpu_malloc(&ptr,bytes,XPU_MEM_MAIN);
    if(!rc) *base=uintptr_t(ptr);
    return rc;
}
// Only Rust's allocation disposal path calls this callback. No sublease
// carries authority to call xpu_free, including on provider teardown.
int release(void*,uint32_t,uint64_t base) noexcept {
    return xpu_free(reinterpret_cast<void*>(base));
}
int upload(void *user,uint64_t addr,const void *src,uint64_t n) noexcept {
    int rc=xpu_memcpy(reinterpret_cast<void*>(addr),src,n,XPU_HOST_TO_DEVICE);
    if(rc) static_cast<Device*>(user)->uncertain=true;
    return rc;
}
int download(void *user,uint64_t addr,void *dst,uint64_t n) noexcept {
    int rc=xpu_memcpy(dst,reinterpret_cast<const void*>(addr),n,XPU_DEVICE_TO_HOST);
    if(!rc) rc=xpu_wait(nullptr);
    if(rc) static_cast<Device*>(user)->uncertain=true;
    return rc;
}
int submit(void *user,uint64_t stream,uint32_t m,uint32_t n,uint32_t k,const uint64_t *v) noexcept {
    auto *d=static_cast<Device*>(user);
    // No generic completion claim after an SDK error with unknown acceptance.
    d->uncertain=true;
    if(!stream || stream!=uintptr_t(d->stream) || d->ctx->get_stream()!=d->stream) return K2RT_OWNER;
    try {
        int rc=k2rt_xdnn_fc_i8(d->ctx,int(m),int(n),int(k),
            reinterpret_cast<const int8_t*>(v[0]),reinterpret_cast<const int8_t*>(v[1]),
            reinterpret_cast<float*>(v[2]),reinterpret_cast<const float*>(v[3]),
            reinterpret_cast<const float*>(v[4]),reinterpret_cast<float*>(v[5]));
        if(!rc && d->ctx->get_stream()!=d->stream) return K2RT_OWNER;
        if(!rc) d->uncertain=false;
        return rc;
    } catch(...) { return K2RT_BACKEND; }
}
int wait_for(void *user,uint32_t channel) noexcept {
    auto *d=static_cast<Device*>(user);
    if(d->uncertain) return K2RT_BUSY;
    // Blocking XRE transfers are separate from XDNN's non-default stream.
    if(channel==K2RT_UPLOAD) return xpu_wait(nullptr);
    if(channel!=K2RT_STREAM || !d->stream || d->ctx->get_stream()!=d->stream) return K2RT_OWNER;
    return xpu_wait(d->stream);
}
int destroy(void *user) noexcept {
    auto *d=static_cast<Device*>(user);
    // Context borrows the explicit stream, so destroy it first.
    try { if(d->ctx) xdnn::destroy_context(d->ctx); }
    catch(...) { return K2RT_RELEASE; }
    int rc=d->stream ? xpu_stream_destroy(d->stream) : 0;
    delete d;
    return rc;
}
int configure(Device *d) {
    int rc=xpu_stream_create(&d->stream);
    if(rc || !d->stream) return rc ? rc : K2RT_BACKEND;
    d->ctx=xdnn::create_context();
    if(!d->ctx) return K2RT_BACKEND;
    d->ctx->set_stream(d->stream,false);
    if(d->ctx->get_stream()!=d->stream || d->ctx->dev().type()!=xdnn::kXPU1 ||
       d->ctx->max_ptr_size()!=4 || d->ctx->set_ncluster(1) || d->ctx->set_nsdnn(4) ||
       d->ctx->ncluster()!=1 || d->ctx->nsdnn()!=4) return K2RT_UNSUPPORTED;
    return 0;
}
#if defined(K2RT_WITH_W8A16) || defined(K2RT_WITH_TENSOR)
int issue_tensor(void *user,uint64_t stream,const k2rt_tensor_pool_op_v1 *op,
                 const uint64_t *addresses) noexcept {
    auto *d=static_cast<Device*>(user);
    d->uncertain=true;
    try {
        if(!stream || stream!=uintptr_t(d->stream) || d->ctx->get_stream()!=d->stream)
            return K2RT_OWNER;
        int rc=k2rt_issue_tensor(d->ctx,*op,addresses);
        if(!rc && d->ctx->get_stream()!=d->stream) return K2RT_OWNER;
        if(!rc) d->uncertain=false;
        return rc;
    } catch(...) {return K2RT_BACKEND;}
}
#endif
}
extern "C" k2rt_status k2rt_pool_compute_open_kl1(uint32_t pd,k2rt_context **out) {
    if(pd>1 || !out) return K2RT_INVALID;
#if defined(K2RT_WITH_W8A16) || defined(K2RT_WITH_TENSOR)
    k2rt_tensor_pool_api_v1 api{};
    auto get=k2rt_tensor_pool_get_api;
#else
    k2rt_pool_compute_api_v1 api{};
    auto get=k2rt_pool_compute_get_api;
#endif
    k2rt_request request{1,0,0,0,sizeof api};
    uint32_t written=0;
    if(get(&request,&api,&written) || written!=sizeof api ||
       api.major!=1 || api.minor) return K2RT_VERSION;
#ifdef K2RT_POOL_PHYSICAL_RANK
    k2rt_xre_rank rank=k2rt_xre_select_rank(pd);
    if(rank.slot<0) return rank.sdk ? rank.sdk : K2RT_OWNER;
    int rc;
#else
    int current=-1;
    uint64_t pci=0,model=0;
    int rc=xpu_set_device(int(pd));
    if(!rc) rc=xpu_current_device(&current);
    if(!rc) rc=xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,int(pd));
    if(!rc) rc=xpu_device_get_attr(&model,XPUATTR_MODEL,int(pd));
    if(rc || current!=int(pd) || pci!=0x100 || model!=0) return rc ? rc : K2RT_OWNER;
#endif
    static std::atomic<uint64_t> seq{1};
    auto *d=new(std::nothrow) Device{};
    if(!d) return K2RT_NOMEM;
    d->generation=seq.fetch_add(1);
    d->pd=pd;
#ifdef K2RT_POOL_PHYSICAL_RANK
    d->slot=rank.slot;
#endif
    try { rc=configure(d); } catch(...) { rc=K2RT_BACKEND; }
    if(rc) return destroy(d) ? K2RT_RELEASE : rc;
    k2rt_pool_provider_v1 provider{1,sizeof provider,
        {1,sizeof provider.backend,pd,0,d->generation,uintptr_t(d->stream),d,
         check,allocate,release,upload,nullptr,nullptr,wait_for,download,destroy},submit};
#if defined(K2RT_WITH_W8A16) || defined(K2RT_WITH_TENSOR)
    k2rt_tensor_provider_v1 tensors{1,sizeof tensors,provider.backend,submit,k2rt_caps,issue_tensor};
    rc=api.open(&tensors,out);
#else
    rc=api.open(&provider,out);
#endif
    if(rc && rc!=K2RT_ALREADY_OWNED && destroy(d)) return K2RT_RELEASE;
    return rc;
}
