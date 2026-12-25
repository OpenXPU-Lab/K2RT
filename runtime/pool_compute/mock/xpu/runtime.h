#pragma once
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using XPUStream=void*;
constexpr int XPU_MEM_MAIN=1, XPU_HOST_TO_DEVICE=2, XPU_DEVICE_TO_HOST=3;
constexpr int XPUATTR_MODEL=4, XPUATTR_PCI_ADDRESS=5, XPUATTR_DEVID=1, XPUATTR_ONBOARDID=3;
inline int pd_value=-1, physical_pd=-1, token=0;
inline unsigned pending=0;
inline void *base=nullptr;
inline uint64_t size_bytes=0;
inline bool fault(const char *s) {
    const char *env=std::getenv("K2RT_MOCK_FAIL");
    return env && (!std::getenv("K2RT_MOCK_PD1_ONLY") || physical_pd==1) && !std::strcmp(env,s);
}
inline int mock_visible_pd() {
    const char *value=std::getenv("K2RT_TEST_VISIBLE_PD");
    if(!value) return -1;
    assert((value[0]=='0' || value[0]=='1') && value[1]=='\0');
    return value[0]-'0';
}
inline int xpu_device_count(int *count) {
    *count=mock_visible_pd()<0 ? 2 : 1;
    return 0;
}
inline int xpu_device_list(int *ids) {
    int visible=mock_visible_pd();
    if(visible>=0) ids[0]=visible;
    else {
        ids[0]=fault("ids-duplicate") ? 1 : 0;
        ids[1]=1;
    }
    return 0;
}
inline int xpu_set_device(int slot) {
    int visible=mock_visible_pd();
    assert(slot>=0 && slot<(visible<0 ? 2 : 1));
    pd_value=slot;
    physical_pd=visible<0 ? slot : visible;
    return 0;
}
inline int xpu_current_device(int *pd) {
    static int checks=0;
    if(++checks==2 && fault("probe_busy")) return -3;
    *pd=pd_value; return 0;
}
inline int xpu_device_get_attr(uint64_t *out,int attr,int slot) {
    static int checks=0;
    // Preserve the injected failure on the second topology probe.
    if((attr==XPUATTR_PCI_ADDRESS || attr==XPUATTR_MODEL) &&
       ++checks==3 && fault("probe_nomem")) return -8;
    assert(slot==pd_value);
    switch(attr) {
    case XPUATTR_PCI_ADDRESS: *out=256; break;
    case XPUATTR_MODEL: *out=0; break;
    case XPUATTR_DEVID: *out=fault("wrong-devid") ? 1-physical_pd : physical_pd; break;
    case XPUATTR_ONBOARDID: *out=fault("wrong-onboard") ? 1-physical_pd : physical_pd; break;
    default: assert(!"unexpected device attribute");
    }
    return 0;
}
inline int xpu_stream_create(XPUStream *s) {
    if(fault("open_busy")) return -3;
    if(fault("open_nomem")) return -8;
    *s=&token; return 0;
}
inline int xpu_stream_destroy(XPUStream s) {
    assert(s==&token && !pending && !base); std::puts("MOCK destroy"); return 0;
}
inline int xpu_malloc(void **p,uint64_t n,int kind) {
    assert(!base && kind==XPU_MEM_MAIN); size_bytes=n;
    *p=base=std::aligned_alloc(256,n); return !*p;
}
inline int xpu_free(void *p) {
    assert(!pending && p==base); std::free(p); base=nullptr; std::puts("MOCK free");
    return fault("free")?87:0;
}
inline int xpu_memcpy(void *dst,const void *src,uint64_t n,int kind) {
    assert(!pending);
    uintptr_t addr=(uintptr_t)(kind==XPU_HOST_TO_DEVICE?dst:src);
    assert(addr>=(uintptr_t)base && addr+n<=(uintptr_t)base+size_bytes);
    if(fault("copy")) return 86;
    std::memcpy(dst,src,n); return 0;
}
inline int xpu_wait(XPUStream s) {
    if(!s) { assert(!pending); return 0; }
    assert(s==&token && pending);
    if(fault("wait") || (pending==2 && fault("tail"))) return 85;
    pending=false; std::puts("MOCK wait explicit"); return 0;
}
