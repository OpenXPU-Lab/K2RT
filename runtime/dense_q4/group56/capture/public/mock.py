# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual first56.inc inside the same typed group mock."""
from pathlib import Path
from adapt import edit
p=Path("mock.cpp")
s=p.read_text()
s=s[:s.index('CommonQ4Workspace::CommonQ4Workspace()')]+'#include "mock-state.inc"\n'+s[s.index('bool common_q4_prepare('):]
s=edit(s,'#include "ffn56.hpp"','#include <memory>\n#include "ffn56.hpp"')
s=edit(s,'*l.impl_={pd,k,m,gen,x};',"""*l.impl_={};l.impl_->id=pd;l.impl_->k=k;l.impl_->m=m;l.impl_->generation=gen;
    l.impl_->input=x;l.impl_->chunks.push_back({});""")
s=edit(s,"void common_q4_matmul(CommonQ4Workspace&,","void common_q4_matmul(CommonQ4Workspace& ws,")
s=edit(s,'auto a=w.info();int tag=',"""if(!consuming)test_quant(*ws.impl_,pd,m,w.info().k);
    if(reject!=15)++first56_counts.done;
    auto a=w.info();int tag=""")
s=edit(s,"common_q4_matmul(ws,pd,y,w,l.impl_->x,l.impl_->m,InputType::f32);","""if(l.impl_->storage){
        const auto& a=*l.impl_->storage;
        const auto& chunk=l.impl_->chunks.at(0);
        assert(a.valid && a.v7_m1==(l.impl_->m==1) && a.w8_pp==(l.impl_->m>1));
        assert(a.w8_quant_mode==(l.impl_->m==1?1:2) && chunk.kp==2048 && chunk.rows==l.impl_->m);
        assert(chunk.values==a.quant->data() && chunk.scales==a.scale->data());
        assert(chunk.values_bytes==a.quant->size() && chunk.scales_bytes==a.scale->size());
    }
    consuming=true;
    common_q4_matmul(ws,pd,y,w,l.impl_->input,l.impl_->m,InputType::f32);
    consuming=false;""")
p.write_text(s)
p=Path("test.cpp")
s=edit(p.read_text(),"++pass;",r"""order.clear();g.mode=f::Mode::capture;
            auto counts=first56_counts;
            assert(c::run(api,&ctx,k,g,&ev)==K2RT_OK && order==(ff?"GUHD":"GUD"));
            assert(ev.inner==0 && ev.shared==(ff?1:2) && ev.prepares==0 && ev.projections==3);
            assert(first56_counts.done==counts.done+3 && first56_counts.handoffs==counts.handoffs+1);
            assert(first56_counts.m1==counts.m1+(m==1)*(ff?2:1));
            assert(first56_counts.pp==counts.pp+(m>1)*(ff?2:1));
            offset=0;
            for(int i=0;i<(ff?4:3);i++){
                auto r=g.out[i].allocation;
                assert(!std::memcmp(golden.data()+offset,reinterpret_cast<void*>(uintptr_t(r.base)),r.bytes));
                offset+=r.bytes;
            }
            for(reject=11;reject<=15;++reject){
                order.clear();assert(c::run(api,&ctx,k,g,&ev)==K2RT_BACKEND && order=="G"); ++negative;
            }
            reject=0;g.mode=f::Mode::shared;
            ++pass;""")
p.write_text(s.replace("workspace mock: paired=","capture mock: triples="))
