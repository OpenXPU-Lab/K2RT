// SPDX-License-Identifier: Apache-2.0
#define K2RT_HOT_TEACHER 1
#include "fake.hpp"
#include "hot_teacher.hpp"

namespace {
struct FakeClock {
    U &calls;
    B operator()() const {
        ++calls;
        return B(calls)*100;
    }
};
U stats_calls=0;
int counted(k2rt_dense_q4 *c,const k2rt_kv_cursor_v1 *p,k2rt_kv_stats_v1 *s){
    ++stats_calls;
    return stats(c,p,s);
}
}

int main(){
    (void)&exercise;
    auto lookup=[](U pos,U count){
        Floats x(count*width);
        for (U j=0;j<count;++j) x[j*width]=float(pos+j+1);
        return x;
    };
    for (U fault=0;fault<=12;++fault) {
        Run r;
        stats_calls=0;
        r.k.stats=counted;
        auto d=r.start();
        U ticks=0,heads=0;
        auto head=[&](const Floats &x,U n){
            assert(n==1 && x.size()==width);
            ++heads;
            if (heads==8 && fault==10) throw std::runtime_error("head after commit");
            return Floats{1,2,x.front()+float(fault==11 && heads==14)};
        };
        if (!fault) {
            auto result=measure(d,17,3,3,lookup,head,FakeClock{ticks});
            assert(ticks==9 && result.heads==28 && result.ns.size()==3);
            for (const auto &t:result.ns) assert(t[0]==100 && t[1]==100);
            assert(result.last.scores.back().back()==276 && d.position()==23);
            assert(TeacherPass::join(result.last.hidden).size()==7*width);
            assert(r.m.calls==28 && r.m.ledger.discarded_rows==69 && stats_calls==8);
        } else {
            r.m.fault=fault;
            reject([&]{
                if (fault==12) (void)measure(d,17,3,3,lookup,head,[](){return B(9);});
                else (void)measure(d,17,3,3,lookup,head,FakeClock{ticks});
            });
            if (fault==10) assert(r.m.calls==8 && r.p.committed==17);
            if (fault==11 || fault==12) assert(r.m.calls==14);
        }
    }
    std::puts("host fixture: one warmup, three timed, twelve refusals");
}
