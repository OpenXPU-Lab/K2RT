// SPDX-License-Identifier: Apache-2.0
#include "chain56.hpp"
#include <cassert>
#include <cstdio>
namespace c=k2rt::chain56;
// Keep a real link against both operators. Do not create an owner here.
int dispatch(const c::API& api,k2rt_dense_q4* ctx,kunlun::Kernel* k,const c::Group& g){
    return c::run(api,ctx,k,g);
}
int main(){
    c::API api{}; uint32_t bytes=0;
    k2rt_request req{1,1,1,0,sizeof api};
    assert(k2rt_dense_q4_get_api(&req,&api,&bytes)==0 && bytes==sizeof api);
    assert(api.base.major==1 && api.base.minor==1 && api.base.bytes==bytes && api.borrow_workspace);
    int n=0;
    for(unsigned m:{1,3,127,128,129,511,512}) for(auto s:{
        k2rt_dense_shape_v1{2048,2048,"blk.0.attn_q.weight"},
        {2048,256,"blk.0.attn_k.weight"},{2048,256,"blk.0.attn_v.weight"},
        {2048,6144,"blk.0.ffn_gate.weight"},{2048,5632,"blk.0.ffn_up.weight"},
        {6144,2048,"blk.0.ffn_down.weight"},{5632,2048,"blk.0.ffn_down.weight"}}){
        k2rt_dense_device_plan_v1 plan{};
        assert(!api.plan_device(&s,m,&plan));
        assert(plan.host_plan.input_bytes==4ULL*m*s.k && plan.host_plan.output_bytes==4ULL*m*s.n);
        ++n;
    }
    std::printf("K2RT real v1.1 DSO bytes=%u plan_device=%d device_open=0\n",bytes,n);
}
