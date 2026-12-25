// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef K2RT_HOT_TEACHER
#error "Use the isolated teacher build"
#endif
#include <array>
#include <utility>
#include "driver.hpp"

namespace stack_model {
struct TeacherPass {
    std::array<Floats,7> hidden, scores;

    void same(const TeacherPass &baseline) const {
        for (U i=0;i<7;++i) {
            auto equal=[](const Floats &a,const Floats &b){
                return !a.empty() && a.size()==b.size() &&
                       !std::memcmp(a.data(),b.data(),a.size()*sizeof(float));
            };
            require(equal(hidden[i],baseline.hidden[i]),"hidden replay");
            require(equal(scores[i],baseline.scores[i]),"score replay");
        }
    }
    static Floats join(const std::array<Floats,7> &rows) {
        Floats bytes;
        bytes.reserve(7*rows[0].size());
        for (const auto &r:rows) bytes.insert(bytes.end(),r.begin(),r.end());
        return bytes;
    }
};

struct Timings {
    std::vector<std::array<B,2>> ns;
    B heads=0;
    TeacherPass last;
};

// No timers inside a call, no stats or comparisons between one-row calls.
// An exception is terminal, including a failure after a successful KV commit.
template<class Lookup, class HeadOp, class Now>
Timings measure(Driver &d,U prefix,U repeats,U vocab,Lookup &&lookup,HeadOp &head,Now now) {
    require(prefix>=1 && prefix<=64 && repeats>=1 && repeats<=32 &&
            vocab>=2 && vocab<=131072 && d.position()==0,"teacher geometry");
    Timings result;
    result.ns.resize(repeats);
    TeacherPass warm;
    for (U trial=0;trial<=repeats;++trial) {
        if (trial) d.truncate(0);
        TeacherPass pass;
        auto one=[&](U i){
            const U pos=i ? prefix+i-1 : 0;
            const U m=i ? 1 : prefix;
            auto x=lookup(pos,m);
            d.append(pos,m,K2RT_STACK_LAST,x,[&](U first,U n,Floats &&h){
                require(n==1 && first==pos+m-1 && h.size()==width,"last row");
                pass.scores[i]=head(h,n);
                pass.hidden[i]=std::move(h);
                require(pass.scores[i].size()==vocab,"vocabulary");
                ++result.heads;
            });
        };
        const B begin=trial ? now() : 0;
        one(0);
        const B split=trial ? now() : 0;
        for (U j=1;j<=6;++j) one(j);
        const B end=trial ? now() : 0;
        d.checkpoint();
        require(d.position()==prefix+6 && result.heads==7*(trial+1),"teacher delivery");
        if (!trial) warm=std::move(pass);
        else {
            require(begin<split && split<end,"invalid clock interval");
            pass.same(warm);
            result.ns[trial-1]={split-begin,end-split};
            if (trial==repeats) result.last=std::move(pass);
        }
    }
    return result;
}
} // namespace stack_model
