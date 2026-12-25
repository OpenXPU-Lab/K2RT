// SPDX-License-Identifier: Apache-2.0
#include "result_handoff.hpp"
#include <cassert>
#include <iostream>
#ifdef NDEBUG
#error Assertions required
#endif
using namespace k2rt::iq59host;
struct Slot {
    bool held, pending;
    unsigned resets=0;
    bool holds_experts59() const {return held;}
    void reset(){assert(!held || !pending);held=false;++resets;}
};
int main(){
    for(unsigned i=0;i<16;i++){
        bool same=i&1,present=i&2,held=i&4,target=i&8;
        Slot a{held,held},b{target,target};
        Slot* active=present?&a:nullptr;
        auto next=same?&a:&b;
        const bool sync=(present && held)||next->held;
        unsigned drained=0;
        before_rebuild(active,next,[&]{
            assert(!active);++drained;a.pending=b.pending=false;
        });
        assert(!active && drained==unsigned(sync) && next->resets==1);
        if(!same)assert(a.resets==unsigned(present && held));
    }
    for(bool owned:{false,true}){
        Slot a{owned,owned};Slot* active=&a;
        unsigned n=0;
        discard_failed(active,&a,[&]{assert(!active && n++==0);a.pending=false;},
            [&]{assert(n++==1 && !a.pending && !a.resets);});
        assert(n==(owned?2u:0u) && active==(owned?nullptr:&a) && a.resets==unsigned(owned));
    }
    // An adapter for a failed parent fence must stop without dropping
    // the retained state or allowing the old cache to be hit again.
    for(bool rebuild:{false,true}){
        Slot a{true,true},b{true,true};
        Slot* active=&a;
        bool forgot=false;
        auto unavailable=[](){throw 1;};
        try{
            if(rebuild)before_rebuild(active,&b,unavailable);
            else discard_failed(active,&a,unavailable,[&]{forgot=true;});
            assert(false);
        }catch(int code){
            assert(code==1 && !active && !forgot && a.held && b.held &&
                   !a.resets && !b.resets && a.pending && b.pending);
        }
    }
    std::cout<<"PASS 16 transitions, leased and ordinary failures, two failed fences\n";
}
