// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "binding.hpp"
#include "owner.hpp"
namespace gguf_frontend {
using Owner=StackOwner<Api,Source>;

// The caller authenticates the plan and source before acquiring this scope.
// Destruction is ordered driver, borrowed resources, then the original lock.
struct BoundRun {
    static std::recursive_mutex &admit(){
#ifdef K2RT_ACCEPT78
        static_assert(std::is_void_v<decltype(::k2rt_accept78())>,"fail by exception or termination");
        ::k2rt_accept78();
#endif
        return kunlun::runtime_mutex();
    }
    static stack_model::Driver start(Owner &o,B bdf,B epoch){
        o.start(bdf,epoch);
        return stack_model::Driver(o.ctx,o.a.s,o.a.kv,o.cur,o.src.cfg,o.roots[0],o.roots[1],
                               o.roots[2],o.src.plan.private_bytes);
    }
    std::lock_guard<std::recursive_mutex> lock;
    Owner owner;
    stack_model::Driver driver;
    BoundRun(Api &a,Source &s,B bdf,B epoch):
        lock(admit()),owner(a,s),driver(start(owner,bdf,epoch)){}
    BoundRun(const BoundRun &)=delete;
};
} // namespace gguf_frontend
#include "meters.hpp"
