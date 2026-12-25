// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ffn56.hpp"

namespace k2rt::qkv56 {
namespace f=::k2rt::ffn56;
using f::Output;
using f::borrow;
struct Weights { f::WeightRef q,k,v; };
struct Call {
    int pd,rows;
    uint64_t generation;
    f::Input x;
    f::Output q,k,v;
    f::Mode mode=f::Mode::original;
};
enum class Status : int { ok=0,descriptor=1,policy=2,weight=3,range=4,
                          prepare=5,query=6,key=7,value=8 };
struct Size { size_t xq,kv; };
inline Size sizes(int m) {
    if(m<1 || m>512)return {};
    return {size_t(m)*2048*4,size_t(m)*256*4};
}
// These are projections only. K and V must be original Q4_0, not Q5_K etc.
// All activations are contiguous F32. No RoPE, bias, cast, cache write or FA.
inline Status run(kunlun::CommonQ4Workspace& work,const Weights& w,const Call& c) {
    std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
    const auto b=sizes(c.rows);
    if(c.pd<0 || c.pd>1 || !b.xq || !c.generation ||
       (c.mode!=f::Mode::original && c.mode!=f::Mode::shared))return Status::descriptor;
    if(!f::detail::policy())return Status::policy;
    const f::WeightRef refs[]={w.q,w.k,w.v};
    const f::Output dst[]={c.q,c.k,c.v};
    f::detail::Ranges ranges;
    if(!ranges.add(c.x.data,c.x.bytes,b.xq))return Status::range;
    for(int i=0;i<3;++i) {
        if(!f::detail::valid(refs[i],c.pd,2048,i?256:2048))return Status::weight;
        const auto& wt=*refs[i].ptr;
        const auto a=wt.info();
        if(!ranges.add(dst[i].data,dst[i].bytes,i?b.kv:b.xq) ||
           !ranges.add(wt.data(),a.payload_bytes,a.payload_bytes,256) ||
           !ranges.add(wt.w8_scales_data(),size_t(a.n)*4,size_t(a.n)*4,4))
            return Status::range;
    }
    constexpr auto f32=kunlun::InputType::f32;
    if(c.mode==f::Mode::original) {
        for(int i=0;i<3;++i)
            kunlun::common_q4_matmul(work,c.pd,dst[i].data,*refs[i].ptr,c.x.data,c.rows,f32);
    } else {
        kunlun::CommonQ4ActivationLease l;
        if(!kunlun::common_q4_prepare(work,c.pd,c.x.data,2048,c.rows,f32,c.generation,l) ||
           !l.matches(c.pd,2048,c.rows,f32,c.generation) || l.chunks()!=1)
            return Status::prepare;
        const Status failure[]={Status::query,Status::key,Status::value};
        for(int i=0;i<3;++i)
            if(!kunlun::common_q4_matmul_shared(work,c.pd,dst[i].data,*refs[i].ptr,l,c.generation))
                return failure[i];
    }
    return Status::ok;
}
} // namespace k2rt::qkv56
