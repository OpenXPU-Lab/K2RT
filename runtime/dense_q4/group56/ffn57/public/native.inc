// SPDX-License-Identifier: Apache-2.0
#include "k2rt_ffn57.h"
namespace {
int ffn57_checked(k2rt_dense_q4 *ctx,const k2rt_ffn57_view &v,k2rt_ffn57_result &r) {
    int rc=live(ctx);
    if(rc)return rc;
    if(!ctx->device_only || !ctx->workspace || !ctx->weights.empty())return K2RT_OWNER;
    if(!v.glu || v.reserved || v.segmented>1 || v.reuse_dead>1 ||
       !v.generation || (v.width!=6144 && v.width!=5632))return K2RT_INVALID;
    kunlun::QueueBranch56 b{};
    b.width=v.width;b.generation=v.generation;b.runtime=&kunlun::runtime_mutex();
    b.pair=true;b.segmented=v.segmented;
    auto view=[](const k2rt_dense_span_v1 &s){
        return kunlun::QueueView56{reinterpret_cast<void*>(s.base),size_t(s.bytes),size_t(s.offset)};
    };
    DeviceInterval io[5]{};
    bool alias=false;
    for(int i=0;i<5;i++){
        rc=interval(v.io[i],i==0 || i==4?8192ULL:4ULL*v.width,64,io[i]);
        if(rc)return rc;
        if(!group_view56(ctx,v.roots[i],v.io[i],io[i]))return K2RT_INVALID;
        for(int j=0;j<i;j++)if(overlaps(io[i],io[j])){
            if(v.io[i].base!=v.io[j].base || v.io[i].bytes!=v.io[j].bytes ||
               v.roots[i].owner!=v.roots[j].owner || v.roots[i].id!=v.roots[j].id)
                return K2RT_INVALID;
            if(!((i==3 && !j) || (i==4 && j<3)))return K2RT_INVALID;
            alias=true;
        }
    }
    b.x=view(v.io[0]);b.h=view(v.io[3]);
    for(int i=0;i<3;i++){
        const auto &w=v.weights[i];
        if(w.owned || !w.common || !w.generation || w.common_runtime!=b.runtime)return K2RT_OWNER;
        auto p=static_cast<const kunlun::CommonQ4Weight*>(w.common);
        if(p->generation()!=w.generation || !p->statistics().uploads)return K2RT_OWNER;
        DeviceInterval data{};
        rc=interval(w.packed,p->info().payload_bytes,guard_bytes,data);
        if(rc)return rc;
        if(data.begin!=uintptr_t(p->data()) || !group_view56(ctx,{},w.packed,data) ||
           !group_scales56(ctx,uintptr_t(p->w8_scales_data()),4ULL*(i==2?2048:v.width)))return K2RT_OWNER;
        b.w[i]=p;b.weight_generation[i]=w.generation;
        b.packed[i]=view(w.packed);b.y[i]=view(v.io[i==2?4:i+1]);
    }
    if((alias && !v.reuse_dead) || !k2rt::ffn56::detail::policy() || on("KUNLUN_Q4_ACT_PROFILE"))return K2RT_OK;
    auto queue=kunlun::common_q4_queue56;
#ifdef K2RT_KUNLUN_FFN57_LIVE
    if(v.reuse_dead)queue=kunlun::common_q4_queue57;
#else
    if(v.reuse_dead)return K2RT_OK;
#endif
    auto &ws=*ctx->workspace;
    auto before=ws.statistics().calls;
    kunlun::QueueReport56 out{};
    if(!queue(ws,*static_cast<kunlun::Kernel*>(v.glu),b,out)){
        if(out.generation || out.submitted || out.completed || out.waits || out.quant ||
           out.generic || out.wave || out.glu || ws.statistics().calls!=before)
            return failure(ctx,K2RT_BACKEND);
        return K2RT_OK;
    }
    if(out.generation!=v.generation || out.submitted!=5 || out.completed!=5 ||
       out.waits!=(v.segmented?3U:1U) || out.quant!=2 || out.generic!=1 ||
       out.wave!=1 || out.glu!=1 || ws.statistics().calls!=before+3)
        return failure(ctx,K2RT_BACKEND);
    ctx->info.submissions+=3;
    r={out.generation,1,out.submitted,out.completed,out.waits,out.quant,out.generic,out.wave,out.glu};
    return K2RT_OK;
}
}
extern "C" k2rt_status k2rt_dense_ffn57_run(k2rt_dense_q4* ctx,const k2rt_ffn57_view* v,
                                             k2rt_ffn57_result* out){
    if(!out)return K2RT_INVALID;
    *out={};
    if(!owns(ctx))return K2RT_OWNER;
    if(!v)return K2RT_INVALID;
    return controlled([&]{return ffn57_checked(ctx,*v,*out);},ctx);
}
