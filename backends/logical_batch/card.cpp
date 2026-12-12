#include "../logical/transport.hpp"
#include "common.hpp"
#include <vector>
using namespace logical;
namespace {
struct BatchCard: Transport {
    uint32_t count=0, mode=0;
    k2rt_batch_metrics_v1 metrics[2]{};
    bool readable=false;
    void dispatch(uint32_t op,int gate=-1) {
        const auto& p=r.plan;
        Command cmd[2]{};
        bool sent[2]{};
        r.operation=op;
        r.dispatch_ns=now();
        r.sequence=++seq;
        r.gather_ns=r.end_ns=0;
        r.output_ready=0;
        int error=0;
        for(unsigned i=0;i<p.count;i++) {
            const auto& s=p.shards[i];
            auto& c=cmd[i];
            c.op=op; c.pd=s.pd; c.seq=seq; c.shard=s; c.k=p.k; c.guard=p.guard_bytes;
            c.count=count; c.mode=mode;
            int fd=children[s.pd].fd;
            sent[i]=op==K2RT_CARD_LOAD?send_load(fd,c,gate):send_msg(fd,c);
            if(!sent[i]) {error=K2RT_BACKEND; break;}
        }
        for(unsigned i=0;i<p.count;i++) {
            Reply reply{};
            auto& prev=r.owners[i];
            auto& o=reply.owner;
            auto& timing=reply.metrics;
            const unsigned issued=op==K2RT_CARD_EXECUTE?count:0;
            const unsigned waits=mode==K2RT_BATCH_TAIL?unsigned(issued!=0):issued;
            if(!sent[i] || !children[cmd[i].pd].result(cmd[i],reply)) o.status=K2RT_BACKEND;
            else if(!o.status && (o.sdk || !o.stream || !o.generation || o.backing_allocs!=1 ||
                o.capacity!=p.shards[i].arena_bytes || o.launches!=prev.launches+issued ||
                timing.launches!=issued || timing.waits!=waits ||
                (op!=K2RT_CARD_LOAD && (o.generation!=prev.generation || o.stream!=prev.stream)) ||
                (issued && (o.serial!=prev.serial+waits || o.compute_begin<r.dispatch_ns ||
                    o.compute_end<=o.compute_begin || timing.submit_ns+timing.wait_ns>o.compute_end-o.compute_begin))))
                o.status=K2RT_OWNER;
            prev=o;
            metrics[i]=timing;
            if(o.status && !error) error=o.status;
        }
        r.gather_ns=now();
        CHECK(error);
    }
    void copy_in(const int8_t *x) {
        const auto& p=r.plan;
        for(unsigned i=0;i<p.count;i++) {
            const auto& s=p.shards[i];
            for(unsigned j=0;j<count;j++)
                std::memcpy(children[s.pd].area.x+j*s.x_bytes,
                    x+(uint64_t(j)*p.m+s.m0)*p.k,s.x_bytes);
        }
    }
    void copy_out(float *y) {
        const auto& p=r.plan;
        for(unsigned i=0;i<p.count;i++) {
            const auto& s=p.shards[i];
            for(unsigned j=0;j<count;j++) {
                auto *src=children[s.pd].area.y+j*s.y_bytes;
                auto *dst=y+(uint64_t(j)*p.m+s.m0)*p.n+s.n0;
                if(s.n==p.n) std::memcpy(dst,src,s.y_bytes);
                else for(size_t row=0;row<s.m;row++)
                    std::memcpy(dst+row*p.n,src+row*s.n*4,s.n*4);
            }
        }
    }
};
using Id=k2rt_card_batch*;
// Separate token range from the v1 synchronous interface.
std::atomic<uintptr_t> next_id{uintptr_t(1)<<62};
thread_local std::unordered_map<Id,std::unique_ptr<BatchCard>> handles;
BatchCard& find_card(Id id) {
    auto it=handles.find(id);
    REQUIRE(it!=handles.end() && it->second->host==getpid(),K2RT_OWNER);
    return *it->second;
}
int open_batch(uint32_t ordinal,Id *out) {
    return checked([&]{
        REQUIRE(!ordinal && out,K2RT_INVALID);
        auto c=std::make_unique<BatchCard>();
        c->start();
        auto token=reinterpret_cast<Id>(next_id.fetch_add(1));
        REQUIRE(token && handles.emplace(token,std::move(c)).second,K2RT_NOMEM);
        *out=token;
    });
}
int topology(Id id,k2rt_card_info_v1 *out) {
    return checked([&]{
        auto& c=find_card(id);
        REQUIRE(out,K2RT_INVALID);
        REQUIRE(!c.failed,K2RT_FAILED);
        hardware(c,[&]{*out=c.snapshot(nullptr);});
    });
}
int load_batch(Id id,uint32_t m,uint32_t n,uint32_t k,uint32_t count,
               const int8_t *w,uint64_t bytes,const k2rt_card_options_v1 *options) {
    return checked([&]{
        auto& c=find_card(id);
        REQUIRE(!c.failed,K2RT_FAILED);
        REQUIRE(!c.loaded,K2RT_BUSY);
        REQUIRE(count && count<=K2RT_BATCH_MAX && m && n && k && k<=4096 &&
            w && bytes==uint64_t(n)*k && bytes<=2ull*INT32_MAX &&
            uint64_t(m)*k<=2ull*INT32_MAX && uint64_t(m)*n<=2ull*INT32_MAX,K2RT_INVALID);
        auto opts=options?*options:k2rt_card_options_v1{K2RT_CARD_AUTO,K2RT_CARD_ANY_PD,0,K2RT_CARD_DEVICE,{}};
        auto& r=c.r;
        r.begin_ns=now();
        r.max_abs_w=std::max(1u,magnitude(w,bytes));
        REQUIRE(r.max_abs_w<=127,K2RT_INVALID);
        r.max_abs_x=std::min(127u,(1u<<24)/(k*r.max_abs_w));
        k2rt_card_fc_v1 req{m,n,k,opts.guard_bytes,opts.policy,opts.pin_pd,K2RT_CARD_HOST,
                             opts.objective,0,r.max_abs_x,r.max_abs_w};
        k2rt_admission::Gate admission;
        CHECK(admission.acquire(k2rt_admission::profile_bdf));
        k2rt_card_info_v1 info{};
        hardware(c,[&]{info=c.snapshot(opts.budgets);});
        REQUIRE(!std::memcmp(info.pds[0].bdf,k2rt_admission::profile_bdf,13),K2RT_OWNER);
        // The v1 planner accepts one per-PD workspace reservation. Use the
        // larger extra shard charge, and replan with this constraint.
        for(;;) {
            CHECK(c.planner.plan(&info,&req,&r.plan));
            uint64_t extra=0;
            for(unsigned i=0;i<r.plan.count;i++)
                extra=std::max(extra,extra_bytes(r.plan.shards[i],count,opts.guard_bytes));
            if(extra<=req.workspace_bytes) break;
            req.workspace_bytes=extra;
        }
        hardware(c,[&]{
            c.count=count;
            for(unsigned i=0;i<r.plan.count;i++) {
                const auto& s=r.plan.shards[i];
                auto& child=c.children[s.pd];
                child.area.map(child.mem,mapping(s,count),true);
                std::memcpy(child.area.w,w+uint64_t(s.n0)*k,s.w_bytes);
            }
            info=c.snapshot(opts.budgets);
            CHECK(c.planner.validate(&info,&req,&r.plan));
            c.dispatch(K2RT_CARD_LOAD,admission.fd());
            CHECK(admission.release());
            r.end_ns=now();
            c.loaded=true;
        });
    });
}
int perform(Id id,unsigned op,const int8_t *x,float *y,uint64_t bytes,unsigned mode) {
    return checked([&]{
        auto& c=find_card(id);
        REQUIRE(!c.failed,K2RT_FAILED);
        REQUIRE(c.loaded && mode<=K2RT_BATCH_EACH,K2RT_INVALID);
        auto& r=c.r;
        const auto& p=r.plan;
        const uint64_t rows=uint64_t(c.count)*p.m;
        auto start=now();
        if(op==K2RT_CARD_EXECUTE) REQUIRE(c.prepared && !c.readable,K2RT_INVALID);
        else if(op==K2RT_CARD_READ) REQUIRE(c.readable && y && bytes==rows*p.n*4,K2RT_INVALID);
        else {
            REQUIRE(!c.readable && (op!=K2RT_CARD_AUDIT || p.guard_bytes),K2RT_INVALID);
            REQUIRE(x && bytes==rows*p.k && magnitude(x,bytes)<=r.max_abs_x,K2RT_INVALID);
            c.copy_in(x);
        }
        r.begin_ns=start;
        c.mode=mode;
        hardware(c,[&]{
            c.dispatch(op);
            if(y) c.copy_out(y);
            c.prepared=op==K2RT_CARD_PREPARE;
            c.readable=op==K2RT_CARD_EXECUTE;
            r.output_ready=c.readable || op==K2RT_CARD_READ;
            r.end_ns=now();
        });
    });
}
int receipt(Id id,k2rt_card_batch_receipt_v1 *out) {
    return checked([&]{
        auto& c=find_card(id);
        REQUIRE(out && c.r.operation,K2RT_INVALID);
        *out={c.r,{c.metrics[0],c.metrics[1]},c.count,c.mode};
    });
}
int close_batch(Id *id) {
    return checked([&]{
        REQUIRE(id,K2RT_INVALID);
        auto& c=find_card(*id);
        bool ok=true;
        for(auto& child:c.children) ok&=child.finish();
        handles.erase(*id);
        *id=nullptr;
        REQUIRE(ok,K2RT_RELEASE);
    });
}
}
extern "C" k2rt_status k2rt_card_batch_get_api(const k2rt_request *req,void *out,uint32_t *written) {
    static const k2rt_card_batch_api_v1 api{
        1,0,sizeof api,0,open_batch,topology,load_batch,
        [](Id id,const int8_t *x,uint64_t n){return perform(id,K2RT_CARD_AUDIT,x,nullptr,n,0);},
        [](Id id,const int8_t *x,uint64_t n){return perform(id,K2RT_CARD_PREPARE,x,nullptr,n,0);},
        [](Id id,uint32_t mode){return perform(id,K2RT_CARD_EXECUTE,nullptr,nullptr,0,mode);},
        [](Id id,float *y,uint64_t n){return perform(id,K2RT_CARD_READ,nullptr,y,n,0);},
        receipt,close_batch
    };
    if(!written) return K2RT_INVALID;
    *written=0;
    if(!req || !out || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
    if(req->major!=1 || req->minor_min || req->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(out,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
