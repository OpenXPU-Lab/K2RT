// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "evidence.hpp"
#include <atomic>
#include <thread>

namespace k2rt::iq63 {
// Embedded exactly once in the original parent's approved record. This
// replaces the test stub's spent bit. No authority, map, issue or reset API.
enum class Phase { ready, claimed, retired, stopped };
class Use final {
    std::atomic<Phase> phase{Phase::ready};
public:
    Use()=default;
    Use(const Use&)=delete;
    Use& operator=(const Use&)=delete;
    bool at(Phase p) const noexcept { return phase.load()==p; }
    bool claim() noexcept {
        auto p=Phase::ready;
        return phase.compare_exchange_strong(p,Phase::claimed);
    }
    bool retire() noexcept {
        auto p=Phase::claimed;
        return phase.compare_exchange_strong(p,Phase::retired);
    }
    bool stop() noexcept {
        auto p=phase.load();
        while(p==Phase::ready || p==Phase::claimed)
            if(phase.compare_exchange_weak(p,Phase::stopped))return true;
        return false;
    }
};

// Ephemeral view of the parent's authenticated lookup. Only one scope may
// reference a given claim cell, including all adapters for the same request.
// The owner must keep the immutable ticket, references and live inputs pinned.
template<class ParentStore>
class Consumption final {
    ParentStore& store;
    using Ticket=typename ParentStore::Ticket;
    const Ticket* item=nullptr;
    template<class S,class P>
    bool valid(S& session,P& p,const Evidence& request,bool claimed) const {
        if(!item || !item->evidence.same(request) ||
           item->binding.thread!=std::this_thread::get_id() ||
           item->binding.parent!=&p || item->binding.session!=p.s ||
           item->binding.generation!=p.generation ||
           item->binding.sequence!=p.iq58.lease.sequence ||
           item->binding.allocation!=p.iq58.lease.reservation ||
           !store.current(session,p,*item,request))return false;
        return item->use.at(claimed?Phase::claimed:Phase::ready);
    }
public:
    explicit Consumption(ParentStore& parent):store(parent){}
    Consumption(const Consumption&)=delete;
    Consumption& operator=(const Consumption&)=delete;
    template<class S,class P,class... Args>
    const Ticket* lookup(S& s,P& p,const Evidence& req,Args... args) {
        if(item)throw std::logic_error("reentrant lookup");
        return item=store.lookup(s,p,req,args...);
    }
    template<class S,class P>
    bool current(S& s,P& p,const Evidence& req,bool claimed) const {
        return valid(s,p,req,claimed);
    }
    template<class S,class P>
    bool claim(S& s,P& p,const Ticket& t,const Evidence& req) {
        return item==&t && valid(s,p,req,false) && item->use.claim();
    }
    template<class S,class P>
    bool retire(S& s,P& p,const Evidence& req) {
        // Original offer advances the lease once before retirement.
        return item && item->evidence.same(req) && item->binding.thread==std::this_thread::get_id() &&
               item->binding.parent==&p && item->binding.session==p.s &&
               item->binding.generation==p.generation &&
               item->binding.allocation==p.iq58.lease.reservation &&
               item->binding.sequence+1==p.iq58.lease.sequence &&
               store.current(s,p,*item,req) && item->use.retire();
    }
    template<class S,class P>
    void poison(S&,P&,const Evidence& req) noexcept {
        if(item && item->evidence.same(req))item->use.stop();
    }
};
} // namespace k2rt::iq63
