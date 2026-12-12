#pragma once
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

using XPUStream=void*;
constexpr int XPU_MEM_MAIN=1,XPU_HOST_TO_DEVICE=2,XPU_DEVICE_TO_HOST=3;
constexpr int XPUATTR_PCI_ADDRESS=0,XPUATTR_MODEL=4;
inline int current=-1;
inline std::map<uintptr_t,uint64_t> live;
inline void *pending=nullptr;
inline uintptr_t edge_address=0;
inline bool second_node=false;
inline bool fault(const char *s) {
    const char *env=std::getenv("INJECT");
    return current==0 && env && !std::strcmp(env,s);
}
inline int xpu_device_count(int *n) {*n=2; return 0;}
inline int xpu_set_device(int pd) {current=pd; return 0;}
inline int xpu_current_device(int *pd) {*pd=current; return 0;}
inline int xpu_device_get_attr(uint64_t *out,int attr,int pd) {
    assert(pd==current);
    *out=attr==XPUATTR_PCI_ADDRESS?(fault("bdf")?512:256):0;
    return 0;
}
inline uint64_t mock_used_pages(unsigned pd) {
    assert(int(pd)==current);
    static int queries=0;
    if(fault("stale") && queries++) return 1;
    if(fault("full")) return 40961;
    uint64_t n=0;
    for(auto item:live) n+=(item.second+131071)/131072;
    return fault("missing")?0:n;
}
inline int xpu_stream_create(XPUStream *s) {*s=new int(0); return 0;}
inline int xpu_stream_destroy(XPUStream s) {
    assert(!pending);
    std::fprintf(stderr,"destroy[%d]\n",current);
    delete static_cast<int*>(s);
    return 0;
}
inline int xpu_malloc(void **p,uint64_t n,int kind) {
    assert(!pending && kind==XPU_MEM_MAIN);
    if(fault("alloc") && !live.empty()) return 89;
    *p=std::aligned_alloc(256,n);
    assert(*p && live.emplace(uintptr_t(*p),n).second);
    return 0;
}
inline int xpu_free(void *p) {
    assert(!pending && live.erase(uintptr_t(p))==1);
    std::fprintf(stderr,"free[%d]\n",current);
    std::free(p);
    return fault("free")?88:0;
}
inline int xpu_memcpy(void *d,const void *s,uint64_t n,int kind) {
    assert(!pending && !edge_address && (kind==XPU_HOST_TO_DEVICE || kind==XPU_DEVICE_TO_HOST));
    uintptr_t addr=uintptr_t(kind==XPU_HOST_TO_DEVICE?d:s);
    auto it=live.upper_bound(addr);
    assert(it!=live.begin());
    --it;
    assert(addr+n<=it->first+it->second);
    if(fault("copy")) return 85;
    std::memcpy(d,s,n);
    return 0;
}
inline int xpu_wait(XPUStream stream) {
    assert(stream==pending);
    if(stream && (fault("wait") || (second_node && fault("scale_wait")))) return 87;
    if(second_node) { second_node=false; edge_address=0; }
    pending=nullptr;
    return 0;
}
