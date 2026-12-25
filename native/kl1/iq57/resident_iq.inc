// SPDX-License-Identifier: Apache-2.0
// Include at file scope after resident.cpp in the same translation unit.
// Internal owner API. Registration happens after verified weights and bindings.
#include "iq_owner.hpp"
namespace {
struct IQ57Slot final {
    Session* parent=nullptr;
    k2rt::iq57::Lease ticket{};
    std::unique_ptr<k2rt::iq57::Owner> op;
    int attach(Session& session,const k2rt::iq57::Spec& spec){
        return session.invoke([&]{
            auto& p=session.owner;
            check(!parent && !op && p.ready && p.s==spec.lease.session &&
                  p.generation==spec.lease.generation,"IQ57 lease");
            for(auto& l:plan::layers)check(l.id!=spec.layer,"IQ57 original layer");
            try {op=std::make_unique<k2rt::iq57::Owner>(spec);}
            catch(...){throw std::runtime_error("IQ57 invalid registration");}
            ticket=spec.lease;parent=&session;
            return 0;
        });
    }
    // Call before the old route decision. Never from inside an invoke.
    int rows(Session& session,unsigned layer,unsigned m,const int32_t* ids,
             const float* coeff,const float* x,float* y){
        return session.invoke([&]{
            check(!parent || parent==&session,"IQ57 parent");
            auto& p=session.owner;
            auto v=k2rt::iq57::offer(p,plan::layers,op.get(),ticket,layer,m,ids,coeff,x,y);
            check(v!=k2rt::iq57::error,"IQ57 rejected");
            if(v==k2rt::iq57::ok)p.counts[0]+=m;
            return int(v);
        });
    }
};
}
