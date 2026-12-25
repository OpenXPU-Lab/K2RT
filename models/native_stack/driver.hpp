// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "k2rt_stack.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#ifdef K2RT_HOT_TEACHER
#include <utility>
#endif
#include <vector>

namespace stack_model {
using U=uint32_t;
using B=uint64_t;
using Floats=std::vector<float>;
using Root=k2rt_dense_root_v1;
constexpr U width=2048;
constexpr B row=4*width;
inline void require(bool ok,const char *s){if(!ok)throw std::runtime_error(s);}

// Non-owning. The parent opens, owns and closes every resource on this thread.
// The caller supplies exactly one fresh Stack session and three live root leases.
class Driver final {
    k2rt_dense_q4 *const ctx;
    const k2rt_stack_api_v1_3 stack;
    const k2rt_kv_api_v1 kv;
    k2rt_kv_cursor_v1 &cursor;
    const k2rt_kv_config_v1 cfg;
    const Root x,work,y;
    const B session,cold;
    const std::thread::id thread=std::this_thread::get_id();
    U pos=0;
    B revision=1;
    bool locked=false;
    B batches=0,rows=0,cuts=0,removed=0;
    k2rt_stack_io_report_v1 report{};
    void current() const {
        require(cursor.generation==cfg.generation && cursor.session==session &&
            cursor.revision==revision && cursor.committed==pos && !cursor.pending &&
            !cursor.reserved && !cursor.next_layer,"stale stack cursor");
    }
    void counters() const {
        current();
        k2rt_kv_stats_v1 z{};
        const B total=batches*cfg.layers;
        require(!kv.stats(ctx,&cursor,&z) && !z.first_error && !z.reserved &&
            z.cold_bytes==cold && z.k_writes==total && z.v_writes==total &&
            z.written_bytes==rows*cfg.layers*1024 && z.completed_layers==total &&
            z.committed_batches==batches && z.appended_rows==rows &&
            !z.discarded_batches && z.truncations==cuts && z.discarded_rows==removed &&
            rows==removed+pos,"KV ledger");
    }
    void enter(){
        require(thread==std::this_thread::get_id() && !locked,"thread or stopped");
        locked=true; // unrecoverable after the call starts, including downstream exceptions
        current();
    }
public:
    Driver(k2rt_dense_q4 *owner,const k2rt_stack_api_v1_3 &s,const k2rt_kv_api_v1 &k,
           k2rt_kv_cursor_v1 &c,const k2rt_kv_config_v1 &config,
           Root input,Root scratch,Root output,B private_bytes):
        ctx(owner),stack(s),kv(k),cursor(c),cfg(config),x(input),work(scratch),y(output),
        session(c.session),cold(private_bytes){
        const auto &api=s.base.base.base;
        require(ctx && api.major==1 && api.minor==3 && api.bytes==sizeof(s) &&
            s.run_io && k.stats && k.truncate && session && cold &&
            cfg.bytes==sizeof(cfg) && cfg.model_epoch && cfg.generation &&
            cfg.layers && cfg.layers<=64 && cfg.max_rows && cfg.max_rows<=129 &&
#ifdef K2RT_WIDE_LONG
            (cfg.capacity==256 || cfg.capacity==512 ||
             ((cfg.capacity==768 || cfg.capacity==1024) && (cfg.max_rows==128 || cfg.max_rows==129))) &&
            cfg.write_dtype==K2RT_FLASH_F32 &&
#else
            (cfg.capacity==256 || cfg.capacity==512) && cfg.write_dtype==K2RT_FLASH_F32 &&
#endif
            ((cfg.d==128 && cfg.heads==16 && cfg.kv_heads==2) ||
             (cfg.d==64 && cfg.heads==32 && cfg.kv_heads==4)) &&
            x.owner && x.owner==work.owner && x.owner==y.owner && x.id && work.id && y.id &&
            x.id!=work.id && x.id!=y.id && work.id!=y.id,"binding");
        counters();
    }
    Driver(const Driver&)=delete;
    Driver& operator=(const Driver&)=delete;
    const k2rt_stack_io_report_v1& last() const {return report;}
    U position() const {return pos;}
#ifdef K2RT_WIDE_LONG
    U capacity() const {return cfg.capacity;}
#endif
#ifdef K2RT_HOT_TEACHER
    // The isolated timing client checks cumulative stats after a complete
    // sequence. The ABI's submission, delivery and cursor checks remain local.
    void checkpoint(){
        enter();
        counters();
        locked=false;
    }
#endif
    void truncate(U keep){
        enter();
        require(keep<pos && revision<UINT64_MAX,"bad truncate");
        require(!kv.truncate(ctx,&cursor,keep),"truncate failed");
        removed+=pos-keep;pos=keep;++cuts;++revision;
        counters();
        locked=false;
    }
    template<class Consume>
    void append(U at,U m,U select,const Floats &input,Consume &&consume){
        enter();
        require(at==pos && m && m<=cfg.max_rows && m<=cfg.capacity-pos &&
            revision<=UINT64_MAX-cfg.layers-2 && select<=K2RT_STACK_NONE &&
            input.size()==B(width)*m,"batch");
        for(float f:input)require(std::isfinite(f) && std::abs(f)<=65504.f,"embedding");
        const U n=select==K2RT_STACK_ALL?m:U(select==K2RT_STACK_LAST);
        Floats output(B(n)*width,std::numeric_limits<float>::quiet_NaN());
        k2rt_stack_io_v1 io{};
        io.bytes=sizeof(io);io.execution.bytes=sizeof(io.execution);
        auto &p=io.execution.program;
        p.bytes=sizeof(p);p.layers=cfg.layers;p.generation=cfg.generation;
        p.session=session;p.revision=revision;
        p.request={sizeof(p.request),pos,m,select,cfg.model_epoch,{x,0},{work,0},{n?y:Root{},0}};
        io.input=input.data();io.input_bytes=m*row;
        io.output=n?output.data():nullptr;io.output_bytes=n*row;
        report={};
        const auto rc=stack.run_io(ctx,&cursor,&io,&report);
        const auto &r=report.execution.base;
        const auto &t=r.progress;
        require(!rc && report.upload_attempted==1 && report.delivered==1 &&
            report.download_attempted==U(n!=0) && report.uploaded_bytes==m*row &&
            report.downloaded_bytes==n*row && !report.reserved && t.started==1 &&
            t.committed==1 && t.layers==cfg.layers && t.projections==7*cfg.layers &&
            t.residuals==2*cfg.layers && t.norms==2*cfg.layers && t.swiglu==cfg.layers &&
            !t.reserved && t.final_norm==U(n!=0) && t.output_rows==n &&
            !r.failed_stage && !r.first_group_error,"stack delivery");
        for(U j=0;j<4;++j){
            const auto &a=r.lane[j];
            require(!report.execution.captured[j] && !a.attempts && !a.declined && !a.rejected &&
                !a.started && !a.prepared && !a.submitted && !a.committed && !a.failed,"unexpected group");
        }
        pos+=m;revision+=2+cfg.layers;rows+=m;++batches;
#ifdef K2RT_HOT_TEACHER
        current();
        for(float f:output)require(std::isfinite(f),"nonfinite hidden");
        if(n)consume(pos-n,n,std::move(output));
#else
        counters();
        for(float f:output)require(std::isfinite(f),"nonfinite hidden");
        if(n)consume(pos-n,n,output);
#endif
        locked=false;
    }
};

// Indices refer to the same token file. Dirty input uses the other six rows.
enum class Stage {prefill,teacher,replay,dirty,restore};
// Host output policy only. Never a value of k2rt_stack_request_v1.selection.
constexpr U full_last=3;

template<class Consumer>
void deliver_head(U selection,Stage stage,U first,U n,const Floats &h,Consumer consume){
    require(n && h.size()==B(n)*width,"hidden extent");
    if(selection==full_last && stage==Stage::prefill && n>1){
        const Floats tail(h.end()-width,h.end());
        consume(first+n-1,1u,tail);
    } else {
        consume(first,n,h);
    }
}

template<class Append,class Cut>
void walk(U prefix,U chunk,U capacity,U select,bool dirty,U tokens,Append append,Cut cut){
    require(prefix && chunk && chunk<=129 && prefix<=capacity && capacity-prefix>=6 &&
            select<=full_last && tokens>=prefix && tokens-prefix>=(dirty?12u:6u),"teacher span");
    for(U at=0;at<prefix;){
        const U m=std::min(chunk,prefix-at);
        U mode=select;
        if(select==full_last)mode=at+m==prefix?K2RT_STACK_ALL:K2RT_STACK_NONE;
        if(select==K2RT_STACK_LAST && at+m!=prefix)mode=K2RT_STACK_NONE;
        append(Stage::prefill,at,at,m,mode);at+=m;
    }
    for(auto s:{Stage::teacher,Stage::replay,Stage::dirty,Stage::restore}){
        if(!dirty && s==Stage::dirty)break;
        if(s!=Stage::teacher)cut(prefix);
        for(U k=0;k<6;++k)append(s,prefix+k,prefix+k+(s==Stage::dirty?6:0),1,K2RT_STACK_LAST);
    }
}

struct Score { U top; double nll; };
inline Score score(const float *z,U vocab,U target){
    require(z && vocab && target<vocab,"label");
    U best=0;
    for(U j=0;j<vocab;++j){
        require(std::isfinite(z[j]),"logit");
        if(z[j]>z[best])best=j;
    }
    double sum=0;
    for(U j=0;j<vocab;++j)sum+=std::exp(double(z[j])-z[best]);
    return {best,(double(z[best])-z[target])+std::log(sum)};
}
} // namespace stack_model
