#pragma once
#include "wire.h"
#include "k2rt_pool_compute.h"
#include <xpu/runtime.h>
#include <sys/ioctl.h>
#include <vector>
namespace logical {
// Native codes overlap public admission statuses. Never expose them as
// retryable K2RT_BUSY or K2RT_NOMEM on a failed hardware session.
struct AdapterFailure {int code; const char *operation;};
inline void sdk_check(int code,const char *operation) {
    if(code) throw AdapterFailure{code,operation};
}
inline void inspect(uint32_t pd,k2rt_card_pd_v1& info) {
    int current=-1;
    uint64_t pci=0,model=0;
    sdk_check(xpu_current_device(&current),"current_device");
    sdk_check(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,int(pd)),"pci_address");
    sdk_check(xpu_device_get_attr(&model,XPUATTR_MODEL,int(pd)),"model");
    REQUIRE(current==int(pd) && pci==0x100 && model==0,K2RT_OWNER);
    info.pd=pd; info.sku=K2RT_CARD_K200;
    std::memcpy(info.bdf,"0000:01:00.0",13);
#ifdef K2RT_TEST_WORKER
    info.total_bytes=8ull<<30;
    uint64_t available=info.total_bytes;
#else
    // Same read-only memory telemetry as the machine window. /dev/xpuctrl
    // returns page size, number in use, total pages in this physical domain.
    struct Memory {uint32_t kind,bytes; uint64_t used,total,other;} value{3,pd,0,0,0};
    static_assert(sizeof value==32);
    int ctrl=open("/dev/xpuctrl",O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    REQUIRE(ctrl>=0,K2RT_BACKEND);
    constexpr unsigned request=(2u<<30)|(32u<<16)|(0x8eedceu<<8)|64u;
    int rc=ioctl(ctrl,request,&value);
    close(ctrl);
    REQUIRE(rc>=0 && value.bytes && value.total && value.used<=value.total &&
            value.total<=UINT64_MAX/value.bytes,K2RT_BACKEND);
    info.total_bytes=value.total*value.bytes;
    uint64_t available=(value.total-value.used)*value.bytes;
#endif
    // No contiguous-free query is available on this target. Retain headroom
    // for driver work and fail the load on any physical allocation failure.
    constexpr uint64_t reserve=256ull<<20;
    info.largest_free=info.free_bytes=available>reserve?available-reserve:0;
}
template<class T> void get(T& t,decltype(k2rt_pool_get_api)* fn) {
    k2rt_request req{1,0,0,0,sizeof t};
    uint32_t written=0;
    CHECK(fn(&req,&t,&written));
    REQUIRE(written==sizeof t && t.major==1 && !t.minor && t.bytes==written,K2RT_VERSION);
}
struct OwnerSession {
    k2rt_buffer_api_v1 buffer{};
    k2rt_pool_api_v1 pool{};
    k2rt_context *ctx=nullptr;
    k2rt_card_shard_v1 s{};
    int finish() {
        if(!ctx) return 0;
        k2rt_state_v1 state{};
        int q=buffer.query(ctx,&state);
        int drain=q || state.channel?buffer.drain(ctx):0;
        int rc=buffer.close(&ctx,&state);
        if(q || drain || rc || ctx || !state.consumed || state.channel ||
           state.failed || state.release_error || state.allocated_mask) {
            std::fprintf(stderr,"card close pd=%u sdk=%d channel=%u drain=%d close=%d release=%d consumed=%u\n",
                     s.pd,state.primary,state.channel,drain,rc,state.release_error,state.consumed);
            return K2RT_RELEASE;
        }
        return 0;
    }
};
}
