// SPDX-License-Identifier: Apache-2.0
// Include once at the end of K2RT dense_q4.cpp. Same TU, owner and mutex.
#include "k2rt_dense_group56.h"
#include "ffn56.hpp"
namespace {
int group56_impl(k2rt_dense_q4* ctx,const k2rt_dense_group56* p) {
    namespace f=k2rt::ffn56;
    const int ready=live(ctx);
    if(ready)return ready;
    if(!ctx->device_only || !ctx->workspace || ctx->arena || !ctx->weights.empty() ||
       !f::detail::policy() || on("KUNLUN_Q4_ACT_PROFILE"))return K2RT_UNSUPPORTED;
    if(!p || p->reserved || !p->generation || !p->rows || p->rows>512)return K2RT_INVALID;
    const bool capture=p->op==K2RT_GROUP_CAPTURE56,gu=p->op==K2RT_GROUP_GU56;
    const bool kv=p->op==K2RT_GROUP_KV56;
    const auto n=p->columns,m=p->rows;
    if((!capture && !gu && !kv) || (!capture && m!=1) ||
       (kv ? n!=256 : !(n==5632 || n==6144 || (capture && n==2048))))return K2RT_UNSUPPORTED;
    if(bool(p->lease)==gu)return K2RT_INVALID;
    if(capture && (!empty_span(p->y[1]) || p->w[1].common || p->w[1].owned || p->w[1].generation ||
                    p->w[1].common_runtime || !empty_span(p->w[1].packed)))return K2RT_INVALID;
    DeviceInterval input{};
    int rc=interval(p->x,8192ULL*m,64,input);
    if(rc)return rc;
    f::detail::Ranges ranges;
    const auto* x=reinterpret_cast<const void*>(input.begin);
    if(!ranges.add(x,8192ULL*m,8192ULL*m))return K2RT_INVALID;
    const kunlun::CommonQ4Weight* w[2]{};
    void* y[2]{};
    const int count=capture?1:2;
    for(int i=0;i<count;++i){
        auto& r=p->w[i];
        if(r.owned || !r.common || !r.generation)return K2RT_INVALID;
        if(r.common_runtime!=&kunlun::runtime_mutex())return K2RT_OWNER;
        w[i]=static_cast<const kunlun::CommonQ4Weight*>(r.common);
        if(w[i]->generation()!=r.generation || !w[i]->statistics().uploads)return K2RT_OWNER;
        if(!f::detail::valid({w[i],r.generation},0,2048,int(n)))return K2RT_UNSUPPORTED;
        auto bytes=w[i]->info().payload_bytes;
        DeviceInterval weight{},output{};
        rc=interval(r.packed,bytes,guard_bytes,weight);
        if(rc)return rc;
        if(weight.begin!=uintptr_t(w[i]->data()))return K2RT_OWNER;
        rc=interval(p->y[i],4ULL*n*m,64,output);
        if(rc)return rc;
        y[i]=reinterpret_cast<void*>(output.begin);
        if(!ranges.add(y[i],4ULL*n*m,4ULL*n*m) ||
           !ranges.add(w[i]->data(),bytes,bytes,256) ||
           !ranges.add(w[i]->w8_scales_data(),4ULL*n,4ULL*n,64))return K2RT_INVALID;
    }
    auto l=static_cast<kunlun::CommonQ4ActivationLease*>(p->lease);
    if((capture && l->chunks()) || (kv && (!l->matches(0,2048,1,kunlun::InputType::f32,p->generation) ||
                                          l->chunks()!=1)))return K2RT_INVALID;
    auto& ws=*ctx->workspace;
    const bool ok=capture ?
        kunlun::common_q4_first56(ws,0,y[0],*w[0],x,int(m),p->generation,*l) :
        kunlun::common_q4_duo56(ws,0,y[0],y[1],*w[0],*w[1],l,x,p->generation);
    if(!ok)return failure(ctx,K2RT_BACKEND);
    ctx->info.submissions+=count; // logical projections, not queues or native launches
    return K2RT_OK;
}
int group56_run(k2rt_dense_q4* ctx,const k2rt_dense_group56* p) {
    if(!owns(ctx))return K2RT_OWNER;
    return controlled([&]{return group56_impl(ctx,p);},ctx);
}
}
extern "C" k2rt_status k2rt_dense_group56_get_api(const k2rt_request* r,void* out,uint32_t* written){
    if(!written)return K2RT_INVALID;
    *written=0;
    if(!r || !out || r->reserved || r->minor_min>r->minor_max)return K2RT_INVALID;
    if(r->major!=1 || r->minor_min!=0 || r->table_capacity<sizeof(k2rt_dense_group56_api))return K2RT_VERSION;
    const k2rt_dense_group56_api table{1,0,sizeof(table),0,group56_run};
    std::memcpy(out,&table,sizeof(table));*written=sizeof table;
    return K2RT_OK;
}
