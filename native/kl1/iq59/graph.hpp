// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "binding.hpp"

namespace k2rt::iq59host {
// Put this record in the parent's existing graph result. Never use a global cache.
// Clear only after its execution fence. No ownership of the parent's graph.
class Attachment {
    std::shared_ptr<Binding> binding;
    Wire descriptor{};
    unsigned layer=0,rows=0;
public:
    Attachment()=default;
    Attachment(const Attachment&)=delete;
    Attachment& operator=(const Attachment&)=delete;
    // The original cache compatibility predicate must also pass. The parent
    // rechecks its own plain-operator policy and protected set for every lookup.
    template<class Protected>
    bool reusable(bool parent_match,const std::shared_ptr<Binding>& candidate,
            const Wire& next,const Key::Ptr& live,unsigned il,unsigned m,
            const Weights& w,bool plain,Protected original) const {
        return parent_match && candidate && candidate==binding && next==descriptor &&
               il==layer && m==rows && candidate->matches(next,live,il,m,w,plain,original);
    }

    // On false the caller continues constructing the normal expert graph.
    // Build receives this attachment, not an eagerly calculated CPU output.
    template<class Protected,class Build>
    bool attach(const std::shared_ptr<Binding>& candidate,const Wire& request,
            const Key::Ptr& live,unsigned il,unsigned m,const Weights& w,
            bool plain,Protected original,Build build) {
        if(binding)throw std::logic_error("drain and reset before rebuilding");
        if(!candidate || !candidate->matches(request,live,il,m,w,plain,original))return false;
        binding=candidate;descriptor=request;layer=il;rows=m;
        try {build(*this);}
        catch(...){reset_after_drain();throw;}
        return true;
    }
    template<class Pieces,class Offer,class CPU>
    Result evaluate(const Batch& b,float* out,std::size_t words,Pieces check,Offer offer,CPU cpu) {
        const auto retained=binding;
        if(!retained || b.rows!=rows || b.layer!=layer)return Result::stop;
        return retained->dispatch(b,out,words,check,offer,cpu);
    }
    void reset_after_drain(){binding.reset();descriptor={};layer=rows=0;}
};
} // namespace k2rt::iq59host
