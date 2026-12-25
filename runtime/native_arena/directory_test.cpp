// SPDX-License-Identifier: Apache-2.0
// Link with the real arena and a deliberately incompatible memory directory.
#include "k2rt_core.h"
#include "k2rt_native_arena.h"
#include <cassert>
#include <cstdlib>
static int fail, order;
static k2rt_status query(uint32_t bit, const k2rt_request *r, void *, uint32_t *written) {
    assert(bit==(order==0 ? K2RT_CORE_BUFFER : K2RT_CORE_POOL));
    ++order;
    *written = r->table_capacity - (fail==4 && bit==K2RT_CORE_POOL);
    return fail==3 || (fail==5 && bit==K2RT_CORE_POOL) ? K2RT_UNSUPPORTED : K2RT_OK;
}
extern "C" k2rt_status k2rt_core_get_api(const k2rt_request *r, void *p, uint32_t *n) {
    assert(r->major==1 && r->table_capacity==sizeof(k2rt_core_api_v1));
    *n=sizeof(k2rt_core_api_v1);
    *static_cast<k2rt_core_api_v1*>(p)={1,0,*n,0,fail==1 ? 1u : 3u,fail==2 ? nullptr : query};
    return fail==0 ? K2RT_VERSION : K2RT_OK;
}
extern "C" k2rt_status k2rt_buffer_get_api(const k2rt_request*,void*,uint32_t*){std::abort();}
extern "C" k2rt_status k2rt_pool_get_api(const k2rt_request*,void*,uint32_t*){std::abort();}
int main(){
    k2rt_native_arena_api_v1 api{};
    k2rt_request req{1,0,0,0,sizeof api};
    uint32_t n=0;
    assert(!k2rt_native_arena_get_api(&req,&api,&n));
    k2rt_native_provider_v1 provider{};
    provider.complete_external=[](void*)->int{return 0;};
    for(fail=0;fail<=5;++fail) {
        order=0;
        k2rt_native_arena *p=nullptr;
        assert(api.open(&provider,1024,&p)==K2RT_VERSION && p==nullptr);
        assert(order==(fail<3?0:fail==3?1:2));
    }
}
