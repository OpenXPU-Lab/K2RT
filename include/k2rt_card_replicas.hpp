#pragma once
#include "k2rt_card.h"
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <exception>
#include <thread>
#include <chrono>
#include <utility>

namespace k2rt_replicas {
// The primary was already placed by AUTO. Only duplicate a single-domain FC
// onto a distinct member that can also fit that same physical arena.
inline uint32_t additional(const k2rt_card_info_v1& info,const k2rt_card_plan_v1& plan,
                           uint64_t per_member_cap) {
    if(plan.count==1 && info.count==2 && plan.ordinal==info.ordinal) {
        const auto& first=plan.shards[0];
        for(auto& p:info.pds) {
            if(p.pd!=first.pd && first.arena_bytes<=p.largest_free &&
               (!per_member_cap || first.arena_bytes<=per_member_cap)) return p.pd;
        }
    }
    return K2RT_CARD_ANY_PD;
}

// One queue per operator. Never retain the queue lock across a device call.
// Idle replicas alternate on ties, other requests wait for any free replica.
struct Growth {
    uint64_t episodes=0,trigger_ns=0,begin_ns=0,end_ns=0,status=0;
};
class Queue {
    std::mutex lock;
    std::condition_variable ready;
    unsigned count=1,next=0,active=0;
    bool busy[2]{},failed=false,lazy=false,congested=false;
    std::thread builder;
    std::exception_ptr error;
    Growth growth;
    static uint64_t clock_ns() {
        using namespace std::chrono;
        return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    }
    void check_error() const {
        if(error) std::rethrow_exception(error);
        if(failed) throw std::runtime_error("card replica set retired");
    }
    // The callable owns its captures. No submitted request buffers can be
    // borrowed here. The service must join before destroying its owner state.
    template<class Grow> void start(Grow grow) {
        lazy=false;
        growth.trigger_ns=clock_ns();
        try {
            builder=std::thread([this,grow=std::move(grow)] {
                auto begin=clock_ns();
                std::exception_ptr fault;
                bool created=false;
                try {created=grow();}
                catch(...) {fault=std::current_exception();}
                std::lock_guard<std::mutex> guard(lock);
                growth.begin_ns=begin;
                growth.end_ns=clock_ns();
                growth.status=fault?3:created?1:2;
                if(fault) {error=fault;failed=true;}
                else if(created) {count=2;next=1;}
                ready.notify_all();
            });
        } catch(...) {
            growth.status=3;
            failed=true;
            error=std::current_exception();
            ready.notify_all();
            throw;
        }
    }
public:
    ~Queue() {join();}
    Growth progress() {
        std::lock_guard<std::mutex> guard(lock);
        return growth;
    }
    Growth join() {
        if(builder.joinable()) builder.join();
        return growth;
    }
    void enable_second() {count=2;}
    void enable_lazy() {lazy=true;}
    template<class F,class Grow> void run(F submit,Grow grow) {
        std::unique_lock<std::mutex> guard(lock);
        check_error();
        if(lazy && active==count && !congested) {
            congested=true;
            if(++growth.episodes==2) start(std::move(grow));
        }
        ready.wait(guard,[&]{return failed || active<count;});
        check_error();
        unsigned lane=busy[next]?1-next:next;
        next=(lane+1)%count;
        busy[lane]=true;
        ++active;
        guard.unlock();
        try {submit(lane);}
        catch(...) {
            guard.lock();
            failed=true;
            --active;
            busy[lane]=false;
            ready.notify_all();
            throw;
        }
        guard.lock();
        --active;
        if(!active) congested=false;
        busy[lane]=false;
        ready.notify_one();
        check_error();
    }
    template<class F> void run(F submit) {run(submit,[]{return false;});}
};
}
