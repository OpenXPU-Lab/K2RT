// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <kunlun/k200.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace k2rt::ffn56 {
using Weight = kunlun::CommonQ4Weight;
struct WeightRef {
    const Weight* ptr;
    uint64_t generation;
};
inline WeightRef borrow(const Weight& w) { return {&w,w.generation()}; }
struct Weights { WeightRef gate,up,down; };
struct Input { const void* data; size_t bytes; };
struct Output { void* data; size_t bytes; };
enum class Mode : unsigned { original=0, shared=1 };
struct Call {
    int pd,rows;
    uint64_t generation;
    Input x;
    Output y,gate,up,h;
    Mode mode=Mode::original;
};
enum class Status : int { ok=0, descriptor=1, policy=2, weight=3, range=4,
                           prepare=5, gate=6, up=7, glu=8 };
struct Size { size_t io,temp; };
inline Size sizes(int m,int f) {
    if(m<1 || m>512 || (f!=6144 && f!=5632)) return {};
    return {size_t(m)*2048*4,size_t(m)*f*4};
}
namespace detail {
inline bool on(const char* key,bool def=false) {
    const char* p=std::getenv(key);
    return p?std::strcmp(p,"0")!=0:def;
}
inline bool policy() {
    for(const char* s:{"KUNLUN_W8_PP","KUNLUN_V7_GEMV","KUNLUN_V7_WAVE102",
                       "KUNLUN_W8_PT","KUNLUN_W8_QUANT_SDNN"})
        if(!on(s,true)) return false;
    for(const char* s:{"KUNLUN_PP_W8","KUNLUN_PP_W4","KUNLUN_HPC55_LOW","KUNLUN_HPC55_M1",
                       "KUNLUN_HPC54","KUNLUN_HPC54_WIDE"})
        if(on(s)) return false;
    const char *v=std::getenv("KUNLUN_W8_PERROW");
    return !v || (std::strcmp(v,"none") && std::strcmp(v,"down"));
}
struct Ranges {
    struct Span { uintptr_t lo,hi; } spans[11]{};
    int count=0;
    bool add(const void* data,size_t capacity,size_t need,unsigned align=64) {
        const auto p=reinterpret_cast<uintptr_t>(data);
        if(!data || p%align || capacity<need || capacity>UINTPTR_MAX-p || count==11) return false;
        for(int i=0;i<count;++i) if(spans[i].lo<p+need && p<spans[i].hi) return false;
        spans[count++]={p,p+need};
        return true;
    }
};
inline bool valid(WeightRef w,int pd,int k,int n) {
    if(!w.ptr || !w.generation || w.generation!=w.ptr->generation() ||
       !w.ptr->v7_ready() || w.ptr->v7_wave60() || w.ptr->v7_super96() ||
       w.ptr->v7_wave102()!=(k!=2048) || w.ptr->pp_w8_ready() || w.ptr->pp_w4_ready())
        return false;
    const auto a=w.ptr->info();
    return a.device==pd && a.abi_version==1 && a.quant_type==2 && a.layout==1 && a.scale_order==1 &&
        a.k==k && a.n==n && a.payload_bytes>=size_t(k/32)*18*n && w.ptr->w8_scales_data();
}
} // namespace detail

// Caller holds a live owner, an idle matching workspace/kernel, and all device
// allocations on the opening thread. No other live lease may use the workspace.
// Failure after the first submission invalidates the entire output, no retry.
inline Status run(kunlun::CommonQ4Workspace& work,kunlun::Kernel& kernel,
                  const Weights& w,const Call& c) {
    std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
    if(c.pd<0 || c.pd>1 || !c.generation || !w.gate.ptr ||
       (c.mode!=Mode::original && c.mode!=Mode::shared)) return Status::descriptor;
    const int f=w.gate.ptr->info().n;
    const auto b=sizes(c.rows,f);
    if(!b.io) return Status::descriptor;
    if(!detail::policy()) return Status::policy;
    if(!detail::valid(w.gate,c.pd,2048,f) || !detail::valid(w.up,c.pd,2048,f) ||
       !detail::valid(w.down,c.pd,f,2048)) return Status::weight;
    detail::Ranges r;
    if(!r.add(c.x.data,c.x.bytes,b.io) || !r.add(c.y.data,c.y.bytes,b.io)) return Status::range;
    for(auto v:{c.gate,c.up,c.h}) if(!r.add(v.data,v.bytes,b.temp)) return Status::range;
    for(auto a:{w.gate,w.up,w.down}) {
        const auto z=a.ptr->info();
        if(!r.add(a.ptr->data(),z.payload_bytes,z.payload_bytes,256) ||
           !r.add(a.ptr->w8_scales_data(),size_t(z.n)*4,size_t(z.n)*4,4)) return Status::range;
    }
    constexpr auto f32=kunlun::InputType::f32;
    const kunlun::SwiGLULayout layout{f,c.rows,4*f,4*f,4*f,f32};
    if(*kunlun::swiglu_reason(layout)) return Status::descriptor;
    if(c.mode==Mode::original) {
        kunlun::common_q4_matmul(work,c.pd,c.gate.data,*w.gate.ptr,c.x.data,c.rows,f32);
        kunlun::common_q4_matmul(work,c.pd,c.up.data,*w.up.ptr,c.x.data,c.rows,f32);
    } else {
        kunlun::CommonQ4ActivationLease snapshot;
        if(!kunlun::common_q4_prepare(work,c.pd,c.x.data,2048,c.rows,f32,c.generation,snapshot) ||
           !snapshot.matches(c.pd,2048,c.rows,f32,c.generation) || snapshot.chunks()!=1)
            return Status::prepare;
        if(!kunlun::common_q4_matmul_shared(work,c.pd,c.gate.data,*w.gate.ptr,snapshot,c.generation))
            return Status::gate;
        if(!kunlun::common_q4_matmul_shared(work,c.pd,c.up.data,*w.up.ptr,snapshot,c.generation))
            return Status::up;
    }
    if(!kunlun::swiglu(kernel,c.pd,c.h.data,b.temp,c.gate.data,b.temp,c.up.data,b.temp,layout))
        return Status::glu;
    kunlun::common_q4_matmul(work,c.pd,c.y.data,*w.down.ptr,c.h.data,c.rows,f32);
    return Status::ok;
}
} // namespace k2rt::ffn56
