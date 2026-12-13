// Optional adapter for the historical vLLM W8A16 ABI. No legacy engine DSO.
#include "k2rt_w8a16.h"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

using S=k2rt_w8_session;
extern "C" int k200_w8a16_init(void **out,int pd) {
    if(!out || pd<0 || pd>1) return K2RT_INVALID;
    uint64_t arena_mib=3584;
    if(const char *budget=std::getenv("K2RT_W8_ARENA_MIB")) {
        const char *end=budget+std::strlen(budget);
        const auto parsed=std::from_chars(budget,end,arena_mib);
        if(parsed.ec!=std::errc{} || parsed.ptr!=end || arena_mib<128 || arena_mib>3584) return K2RT_INVALID;
    }
    S *s=nullptr;
    int rc=k2rt_w8_open_v1(&s,0,pd,arena_mib<<20);
    if(rc) return rc;
    // Two explicit FC warmups match the release initialization protocol.
    int8_t w[128*896]{};
    uint16_t x[896]{},y[128]{};
    float mx[128];
    for(auto &v:mx) v=1;
    rc=k2rt_w8_weight_v1(s,2147483647,w,mx,128,896);
    for(int j=0;!rc && j<2;++j)
        rc=k2rt_w8_linear_v1(s,2147483647,x,y,1,128,896);
    if(!rc) for(auto v:y) if(v&0x7fff) rc=K2RT_BACKEND;
    if(!rc) rc=k2rt_w8_evict_v1(s,2147483647);
    if(rc) {
        int close=k2rt_w8_close_v1(&s);
        return close ? close : rc;
    }
    std::fprintf(stderr,"K2RT_W8 initialized ordinal=0 pd=%d warmup=2 mixed=1 arena_mib=%lu\n",pd,arena_mib);
    *out=s;
    return 0;
}
extern "C" int k200_w8a16_ctx_info(S *s,int *ptr,int *cluster,int *sdnn) {
    if(!s || !ptr || !cluster || !sdnn) return K2RT_INVALID;
    // Provider.open rejects configurations other than these.
    *ptr=4; *cluster=1; *sdnn=4;
    return 0;
}
extern "C" int k200_w8a16_upload_weight(S *s,int id,const int8_t *w,const float *mx,int n,int k) {
    return k2rt_w8_weight_v1(s,id,w,mx,n,k);
}
extern "C" int k200_w8a16_free_weight(S *s,int id) {return k2rt_w8_evict_v1(s,id);}
extern "C" int k200_w8a16_fc(S *s,int id,const void *x,void *y,int m,int n,int k) {
    return k2rt_w8_linear_v1(s,id,x,y,m,n,k);
}
extern "C" int k200_w8a16_mlp_chain(S *s,int a,int b,const void *x,void *y,int m,int k,int n) {
    return k2rt_w8_gated_v1(s,a,b,x,y,m,k,n);
}
extern "C" int k2rt_vllm_w8_retire_v1(void **owner) {
    if(!owner) return K2RT_INVALID;
    if(!*owner) return 0;
    auto *session=static_cast<S*>(*owner);
    const int rc=k2rt_w8_close_v1(&session);
    *owner=session;
    return rc;
}
extern "C" void k200_w8a16_shutdown(S *s) {
    const int rc=k2rt_w8_close_v1(&s);
    if(rc) std::fprintf(stderr,"K2RT_W8 close_error=%d retained=%d\n",rc,int(s!=nullptr));
}
