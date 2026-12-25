#include "transport.hpp"
using namespace logical;
namespace {
struct Card: Transport {
    void dispatch(uint32_t op,float *out=nullptr,int gate=-1) {
        auto& plan=r.plan;
        Command c[2]{};
        r.operation=op; r.sequence=++seq; r.dispatch_ns=now();
        r.gather_ns=r.end_ns=0;
        int error=0;
        bool sent[2]{};
        for(uint32_t i=0;i<plan.count;i++) {
            auto& s=plan.shards[i];
            c[i].op=op; c[i].pd=s.pd; c[i].seq=seq;
            c[i].shard=s; c[i].k=plan.k; c[i].guard=plan.guard_bytes;
            int fd=children[s.pd].fd;
            sent[i]=op==K2RT_CARD_LOAD ? send_load(fd,c[i],gate) : send_msg(fd,c[i]);
            if(!sent[i]) {error=K2RT_BACKEND; break;}
        }
        for(uint32_t i=0;i<plan.count;i++) {
            auto& owner=r.owners[i];
            Reply reply{};
            if(!sent[i] || !children[c[i].pd].result(c[i],reply)) {
                owner={}; owner.status=K2RT_BACKEND;
            } else {
                auto& t=reply.owner;
                bool compute=op==K2RT_CARD_RUN || op==K2RT_CARD_EXECUTE;
                if(!t.status && (!t.stream || !t.generation || t.sdk ||
                   t.launches!=owner.launches+compute || !t.backing_allocs ||
                   (op!=K2RT_CARD_LOAD && (t.stream!=owner.stream || t.generation!=owner.generation))))
                    t.status=K2RT_OWNER;
                owner=t;
            }
            if(owner.status && !error) error=owner.status;
        }
        r.gather_ns=now();
        CHECK(error);
        if(out) {
            for(uint32_t i=0;i<plan.count;i++) {
                auto& s=plan.shards[i];
                auto *y=children[s.pd].area.y;
                if(s.n==plan.n) std::memcpy(out+uint64_t(s.m0)*plan.n,y,s.y_bytes);
                else for(size_t row=0;row<s.m;row++)
                    std::memcpy(out+(s.m0+row)*plan.n+s.n0,y+row*s.n*4,s.n*4);
            }
        }
        r.end_ns=now();
    }
};
std::atomic<uintptr_t> next_token{1};
thread_local std::unordered_map<k2rt_card*,std::unique_ptr<Card>> active;
Card& lookup(k2rt_card *id) {
    auto it=active.find(id);
    REQUIRE(it!=active.end() && it->second->host==getpid(),K2RT_OWNER);
    return *it->second;
}
int open_card(uint32_t ordinal,k2rt_card **out) {
    return checked([&] {
        REQUIRE(!ordinal && out,K2RT_INVALID);
        auto card=std::make_unique<Card>();
        card->start();
        auto id=reinterpret_cast<k2rt_card*>(next_token.fetch_add(1));
        REQUIRE(id && active.emplace(id,std::move(card)).second,K2RT_NOMEM);
        *out=id;
    });
}
int card_info(k2rt_card *id,k2rt_card_info_v1 *out) {
    return checked([&] {
        auto& c=lookup(id);
        REQUIRE(out,K2RT_INVALID);
        REQUIRE(!c.failed,K2RT_FAILED);
        hardware(c,[&]{*out=c.snapshot(nullptr);});
    });
}
int load(k2rt_card *id,uint32_t m,uint32_t n,uint32_t k,const int8_t *w,uint64_t bytes,
         const k2rt_card_options_v1 *opts) {
    return checked([&] {
        auto& c=lookup(id);
        REQUIRE(!c.failed,K2RT_FAILED);
        REQUIRE(!c.loaded,K2RT_BUSY);
        REQUIRE(m && n && k && k<=4096 && w && bytes==uint64_t(n)*k &&
                bytes<=2ull*INT32_MAX && uint64_t(m)*k<=2ull*INT32_MAX &&
                uint64_t(m)*n<=2ull*INT32_MAX,K2RT_INVALID);
        auto o=opts?*opts:k2rt_card_options_v1{K2RT_CARD_AUTO,K2RT_CARD_ANY_PD,0,K2RT_CARD_RESIDENT,{}};
        REQUIRE(!o.guard_bytes || (o.guard_bytes==256 && o.objective!=K2RT_CARD_DEVICE),K2RT_INVALID);
        auto& r=c.r;
        r.begin_ns=now();
        r.max_abs_w=std::max(1u,magnitude(w,bytes));
        REQUIRE(r.max_abs_w<=127,K2RT_INVALID);
        r.max_abs_x=std::min(127u,(1u<<24)/(k*r.max_abs_w));
        k2rt_card_fc_v1 req{m,n,k,o.guard_bytes,o.policy,o.pin_pd,K2RT_CARD_HOST,o.objective,0,
                            r.max_abs_x,r.max_abs_w};
        k2rt_card_info_v1 info{};
        // Workers verify the fixed K200 profile on open and again at load.
        // Contention leaves this unloaded handle usable for an explicit retry.
        k2rt_admission::Gate admission;
        CHECK(admission.acquire(k2rt_admission::profile_bdf));
        hardware(c,[&]{info=c.snapshot(o.budgets);});
        REQUIRE(!std::memcmp(info.pds[0].bdf,k2rt_admission::profile_bdf,13),K2RT_OWNER);
        CHECK(c.planner.plan(&info,&req,&r.plan));
        hardware(c,[&]{
            for(uint32_t i=0;i<r.plan.count;i++) {
                auto& s=r.plan.shards[i];
                auto& child=c.children[s.pd];
                child.area.map(child.mem,s,true);
                std::memcpy(child.area.w,w+uint64_t(s.n0)*k,s.w_bytes);
            }
            info=c.snapshot(o.budgets);
            CHECK(c.planner.validate(&info,&req,&r.plan));
            c.dispatch(K2RT_CARD_LOAD,nullptr,admission.fd());
            CHECK(admission.release());
            c.loaded=true;
        });
    });
}
int perform(k2rt_card *id,uint32_t op,const int8_t *x,uint64_t xb,float *y,uint64_t yb) {
    return checked([&] {
        auto& c=lookup(id);
        REQUIRE(!c.failed,K2RT_FAILED);
        REQUIRE(c.loaded,K2RT_INVALID);
        auto& r=c.r;
        auto& plan=r.plan;
        bool upload=op==K2RT_CARD_RUN || op==K2RT_CARD_AUDIT || op==K2RT_CARD_PREPARE;
        bool download=op==K2RT_CARD_RUN || op==K2RT_CARD_READ;
        bool ready=r.output_ready;
        r.output_ready=0;
        if(upload) c.prepared=false;
        REQUIRE(op==K2RT_CARD_RUN || (op==K2RT_CARD_AUDIT)==bool(plan.guard_bytes),K2RT_INVALID);
        REQUIRE(op!=K2RT_CARD_READ || ready,K2RT_INVALID);
        REQUIRE(op!=K2RT_CARD_EXECUTE || c.prepared,K2RT_INVALID);
        REQUIRE(!download || (y && yb==uint64_t(plan.m)*plan.n*4),K2RT_INVALID);
        auto begin=now();
        if(upload) {
            REQUIRE(x && xb==uint64_t(plan.m)*plan.k && magnitude(x,xb)<=r.max_abs_x,K2RT_INVALID);
            for(uint32_t i=0;i<plan.count;i++) {
                auto& s=plan.shards[i];
                std::memcpy(c.children[s.pd].area.x,x+uint64_t(s.m0)*plan.k,s.x_bytes);
            }
        }
        r.begin_ns=begin;
        hardware(c,[&]{c.dispatch(op,y);});
        c.prepared=op!=K2RT_CARD_AUDIT;
        r.output_ready=download || op==K2RT_CARD_EXECUTE;
    });
}
int receipt(k2rt_card *id,k2rt_card_receipt_v1 *out) {
    return checked([&] {
        auto& c=lookup(id);
        REQUIRE(out && c.r.operation,K2RT_INVALID);
        *out=c.r;
    });
}
int close_card(k2rt_card **id) {
    return checked([&] {
        REQUIRE(id,K2RT_INVALID);
        auto& c=lookup(*id);
        bool ok=true;
        for(auto& child:c.children) ok&=child.finish();
        active.erase(*id);
        *id=nullptr;
        REQUIRE(ok,K2RT_RELEASE);
    });
}
}
extern "C" k2rt_status k2rt_card_get_api(const k2rt_request *req,void *out,uint32_t *written) {
    static const k2rt_card_api_v1 api{
        1,0,sizeof api,0,open_card,card_info,load,
        [](k2rt_card *id,const int8_t *x,uint64_t xb,float *y,uint64_t yb){return perform(id,K2RT_CARD_RUN,x,xb,y,yb);},
        receipt,close_card,
        [](k2rt_card *id,const int8_t *x,uint64_t n){return perform(id,K2RT_CARD_AUDIT,x,n,nullptr,0);},
        [](k2rt_card *id,const int8_t *x,uint64_t n){return perform(id,K2RT_CARD_PREPARE,x,n,nullptr,0);},
        [](k2rt_card *id){return perform(id,K2RT_CARD_EXECUTE,nullptr,0,nullptr,0);},
        [](k2rt_card *id,float *y,uint64_t n){return perform(id,K2RT_CARD_READ,nullptr,0,y,n);}
    };
    if(!written) return K2RT_INVALID;
    *written=0;
    if(!req || !out || req->reserved || req->minor_min>req->minor_max) return K2RT_INVALID;
    if(req->major!=1 || req->minor_min || req->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(out,&api,sizeof api);
    *written=sizeof api;
    return K2RT_OK;
}
