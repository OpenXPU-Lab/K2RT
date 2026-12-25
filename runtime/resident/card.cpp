#include "wire.hpp"
#include "../../backends/logical/transport.hpp"
#include <array>
#include <chrono>
#include <cmath>

namespace {
using namespace resident;
using Info=k2rt_tensor_info_v1;
using ID=k2rt_tensor;
using Context=k2rt_tensor_context;
using Options=k2rt_tensor_options_v1;
using Stats=k2rt_tensor_stats_v1;
using PD=k2rt_tensor_pd_v1;
using Pair=std::array<uint64_t,2>;
struct Storage {
    ID id;
    unsigned mask;
    bool ready=false;
};
struct Tensor {
    Info info;
    std::shared_ptr<Storage> storage;
    bool dense() const {
        return (info.cols==1 || info.col_stride==1) &&
               (info.rows==1 || info.row_stride==info.cols);
    }
};
static std::atomic<uint64_t> serial{1};
ID fresh() {
    auto old=serial.load();
    do { REQUIRE(old<UINT64_MAX,K2RT_NOMEM); } while(!serial.compare_exchange_weak(old,old+1));
    return old;
}
uint64_t elements(uint64_t rows,uint64_t cols) {
    REQUIRE(rows && cols && rows<=INT32_MAX*2ull/cols,K2RT_INVALID);
    return rows*cols;
}
uint32_t placement(unsigned mask,bool replicas) {
    if(mask==3) return replicas?K2RT_TENSOR_REPLICATE:K2RT_TENSOR_ROWS;
    return mask==1?K2RT_TENSOR_PD0:K2RT_TENSOR_PD1;
}
struct Card {
    pid_t parent=getpid();
    Child child[2];
    Mapping mapping[2];
    k2rt_card_plan_api_v1 planner{};
    k2rt_card_pd_v1 topology[2]{};
    Stats stats{};
    std::unordered_map<ID,Tensor> tensors;
    uint64_t seq=0;
    uint32_t policy=0;
    unsigned domains=0;
    Tensor& get(ID id) {
        auto it=tensors.find(id);
        REQUIRE(it!=tensors.end(),K2RT_INVALID);
        return it->second;
    }
    Mailbox& box(unsigned p) { return *mapping[p].box; }
    // Each side is submitted before collecting the first completion.
    // Even on one-sided errors the other reply is consumed. No subsequent
    // application operation may observe a partially completed graph.
    void request(unsigned mask,uint32_t action,int gate=-1) {
        Command c[2]{};
        REQUIRE(mask && !(mask&~3u) && seq<UINT64_MAX,K2RT_INVALID);
        ++seq;
        bool sent[2]{};
        std::atomic_thread_fence(std::memory_order_release);
        for(unsigned p=0;p<2;p++) if(mask&(1u<<p)) {
            c[p].op=action; c[p].k=version; c[p].pd=p; c[p].seq=seq;
            if(action==K2RT_CARD_LOAD) {
                c[p].shard.arena_bytes=stats.pd[p].capacity;
                sent[p]=send_load(child[p].fd,c[p],gate);
            } else sent[p]=send_msg(child[p].fd,c[p]);
            if(!sent[p]) break;
        }
        for(unsigned p=0;p<2;p++) if(mask&(1u<<p)) {
            Reply reply{};
            PD& old=stats.pd[p];
            if(!sent[p] || !child[p].result(c[p],reply)) old.status=K2RT_BACKEND;
            else if(reply.owner.status) {
                old.status=reply.owner.status;
                old.sdk=reply.owner.sdk;
            } else if(action==probe) {
                topology[p]=reply.info;
                topology[p].generation=seq;
                if(topology[p].pd!=p) old.status=K2RT_OWNER;
            } else {
                std::atomic_thread_fence(std::memory_order_acquire);
                auto& r=box(p).stats;
                if(r.pid!=uint32_t(child[p].pid) || r.pd!=p || r.status || r.sdk ||
                   !r.generation || !r.stream || r.capacity!=old.capacity ||
                   r.free_bytes>r.capacity || r.largest_free>r.free_bytes ||
                   (action!=K2RT_CARD_LOAD && (r.generation!=old.generation || r.stream!=old.stream)) ||
                   r.launches!=old.launches+(action==execute ? box(p).task.count:uint32_t(action==copy_region)) ||
                   r.waits!=old.waits+(action==execute || action==copy_region) ||
                   r.h2d_bytes!=old.h2d_bytes+(action==write_chunk ? box(p).task.bytes:0) ||
                   r.d2h_bytes!=old.d2h_bytes+(action==read_chunk ? box(p).task.bytes:0))
                    old.status=K2RT_OWNER;
                else old=r;
            }
            if(old.status) stats.failed=1;
        }
        REQUIRE(!stats.failed,K2RT_BACKEND);
    }
    void start(Options opts) {
        policy=opts.placement;
        REQUIRE(!opts.reserved && policy<=K2RT_TENSOR_ROWS,K2RT_INVALID);
        domains=policy==1 || policy==2 ? policy:3;
        CHECK(k2rt_card_planner_v1(&planner));
        Dl_info info{};
        REQUIRE(dladdr(reinterpret_cast<void*>(&k2rt_tensor_get_api),&info) && info.dli_fname,K2RT_BACKEND);
        std::unique_ptr<char,decltype(&free)> resolved(realpath(info.dli_fname,nullptr),free);
        REQUIRE(resolved,K2RT_BACKEND);
        std::string path=resolved.get();
        path.resize(path.rfind('/')+1);
        path+="k2rt-tensor-worker";
        for(unsigned p=0;p<2;p++) {
            stats.pd[p].pd=p;
            if(!(domains&(1u<<p))) continue;
            child[p].spawn(path,p);
            mapping[p].map(child[p].mem,true);
            auto bytes=opts.arena_bytes[p];
            REQUIRE(!(bytes%256),K2RT_INVALID);
            stats.pd[p].capacity=bytes?bytes:(64ull<<20);
        }
        k2rt_admission::Gate admission;
        CHECK(admission.acquire(k2rt_admission::profile_bdf));
        request(domains,probe);
        for(unsigned p=0;p<2;p++) if(domains&(1u<<p)) {
            REQUIRE(!std::memcmp(topology[p].bdf,k2rt_admission::profile_bdf,13),K2RT_OWNER);
            REQUIRE(stats.pd[p].capacity<=topology[p].largest_free,K2RT_NOMEM);
        }
        request(domains,K2RT_CARD_LOAD,admission.fd());
        CHECK(admission.release());
    }
    Pair plan(uint64_t m,uint64_t k,uint32_t mode) {
        elements(m,k);
        REQUIRE(mode<=K2RT_TENSOR_REPLICATE,K2RT_INVALID);
        if(!mode && !(policy==K2RT_TENSOR_ROWS && m==1)) mode=policy;
        if(mode==K2RT_TENSOR_PD0) return {m,0};
        if(mode==K2RT_TENSOR_PD1) return {0,m};
        if(mode==K2RT_TENSOR_REPLICATE) return {m,m};
        REQUIRE(domains==3 || mode==K2RT_TENSOR_AUTO,K2RT_UNSUPPORTED);
        if(domains!=3) return domains==1 ? Pair{m,0}:Pair{0,m};
        // One whole local lease per interval. Use the largest actual hole,
        // never the sum of fragments, as the available allocation bound.
        auto input=std::array{topology[0],topology[1]};
        for(unsigned p=0;p<2;p++) {
            auto bytes=std::min<uint64_t>(stats.pd[p].largest_free,4ull*INT32_MAX);
            input[p].free_bytes=input[p].largest_free=bytes;
            if(!mode && m*k*4<=bytes) return p ? Pair{0,m}:Pair{m,0};
        }
        k2rt_card_info_v1 info{};
        CHECK(planner.discover(input.data(),2,0,&info));
        k2rt_card_rows_v1 req{UINT64_MAX,m,4*k,1,0,4ull*INT32_MAX,0,mode,0};
        k2rt_card_row_plan_v1 rows{};
        CHECK(planner.plan_rows(&info,&req,&rows));
        Pair parts{};
        for(unsigned i=0;i<rows.count;i++) parts[rows.shards[i].pd]=rows.shards[i].rows;
        return parts;
    }
    void allocate(uint64_t m,uint64_t k,Pair parts,ID *out) {
        REQUIRE(out,K2RT_INVALID);
        elements(m,k);
        bool replicas=parts[0]==m && parts[1]==m;
        REQUIRE(replicas || parts[0]+parts[1]==m,K2RT_INVALID);
        ID id=fresh();
        Info i{};
        i.storage=id; i.rows=m; i.cols=k; i.row_stride=k; i.col_stride=1;
        unsigned mask=0;
        for(unsigned p=0;p<2;p++) if(parts[p]) {
            REQUIRE(domains&(1u<<p),K2RT_UNSUPPORTED);
            REQUIRE(parts[p]*k<=INT32_MAX && parts[p]*k*4<=stats.pd[p].largest_free,K2RT_NOMEM);
            mask|=1u<<p;
            i.row0[p]=p&&!replicas ? parts[0]:0;
            i.local_rows[p]=parts[p];
            auto& t=box(p).task;
            t.storage=id; t.bytes=parts[p]*k*4;
        }
        i.placement=placement(mask,replicas);
        auto storage=std::make_shared<Storage>(Storage{id,mask});
        REQUIRE(tensors.emplace(id,Tensor{i,storage}).second,K2RT_OWNER);
        try { request(mask,reserve); }
        catch(...) { tensors.erase(id); throw; }
        ++stats.storages;
        *out=id;
    }
    void alias(ID id,uint64_t off,uint64_t m,uint64_t k,uint64_t rs,uint64_t cs,ID *out) {
        auto& t=get(id);
        const Info& src=t.info;
        REQUIRE(out && t.dense() && rs<=INT32_MAX && cs<=INT32_MAX,K2RT_INVALID);
        elements(m,k);
        uint64_t end=src.rows*src.cols;
        REQUIRE(off<end && (m-1)*rs+(k-1)*cs<end-off,K2RT_INVALID);
        Info i{};
        i.storage=src.storage; i.rows=m; i.cols=k; i.is_view=1; i.offset=src.offset+off;
        i.row_stride=rs; i.col_stride=cs;
        unsigned mask=0;
        const bool replica=src.placement==K2RT_TENSOR_REPLICATE;
        uint64_t covered=0;
        for(unsigned p=0;p<2;p++) if(src.local_rows[p]) {
            uint64_t lo=src.row0[p]*src.cols, hi=lo+src.local_rows[p]*src.cols;
            // Whole rows only. A strided row spanning two PD domains needs
            // a device collective, and cannot be encoded as one local view.
            auto before=[&](uint64_t edge)->uint64_t {
                if(off>=edge) return 0;
                return rs ? std::min(m,(edge-off+rs-1)/rs):m;
            };
            uint64_t first=before(lo),past=before(hi);
            if(first==past) continue;
            REQUIRE(off+(past-1)*rs+(k-1)*cs<hi,K2RT_UNSUPPORTED);
            mask|=1u<<p;
            i.row0[p]=first;
            i.local_rows[p]=past-first;
            i.local_offset[p]=src.local_offset[p]+off+first*rs-lo;
            covered+=past-first;
        }
        REQUIRE(covered==m*(replica?2:1),K2RT_UNSUPPORTED);
        i.placement=placement(mask,replica);
        auto key=fresh();
        REQUIRE(tensors.emplace(key,Tensor{i,t.storage}).second,K2RT_OWNER);
        *out=key;
    }
    void transfer(ID id,const void *src,void *dst,uint64_t bytes) {
        auto& t=get(id);
        auto& i=t.info;
        REQUIRE(bytes==i.rows*i.cols*4 && (src || dst),K2RT_INVALID);
        if(src) REQUIRE(!i.is_view,K2RT_INVALID);
        else {
            REQUIRE(t.storage->ready,K2RT_INVALID);
            REQUIRE(t.dense(),K2RT_UNSUPPORTED);
        }
        for(unsigned p=0;p<2;p++) if(i.local_rows[p]) {
            auto& b=box(p);
            auto& task=b.task;
            task.storage=i.storage;
            uint64_t total=i.local_rows[p]*i.cols*4;
            for(uint64_t off=0;off<total;off+=chunk) {
                task.offset=i.local_offset[p]*4+off;
                task.bytes=std::min(total-off,uint64_t(chunk));
                uint64_t pos=i.row0[p]*i.cols*4+off;
                if(src) std::memcpy(b.data,static_cast<const unsigned char*>(src)+pos,task.bytes);
                request(1u<<p,src?write_chunk:read_chunk);
                if(dst) std::memcpy(static_cast<unsigned char*>(dst)+pos,b.data,task.bytes);
            }
            if(dst && i.placement==K2RT_TENSOR_REPLICATE) break;
        }
        if(src) t.storage->ready=true;
    }
    void graph(const k2rt_tensor_node_v1 *ops,uint32_t count);
};
#include "graph.inc"

thread_local std::unordered_map<Context*,std::unique_ptr<Card>> handles;
Card& context(Context *id,bool allow_failed=false) {
    auto it=handles.find(id);
    REQUIRE(it!=handles.end() && it->second->parent==getpid(),K2RT_OWNER);
    REQUIRE(allow_failed || !it->second->stats.failed,K2RT_FAILED);
    return *it->second;
}
int open_tensor(uint32_t ordinal,const Options *opts,Context **out) {
    return checked([&] {
        REQUIRE(!ordinal && out,K2RT_INVALID);
        auto card=std::make_unique<Card>();
        card->start(opts?*opts:Options{});
        auto id=reinterpret_cast<Context*>(fresh());
        REQUIRE(handles.emplace(id,std::move(card)).second,K2RT_OWNER);
        *out=id;
    });
}
int alloc(Context *id,uint64_t m,uint64_t k,uint32_t policy,ID *out) {
    return checked([&]{auto& c=context(id); c.allocate(m,k,c.plan(m,k,policy),out);});
}
int like(Context *id,ID src,uint64_t k,ID *out) {
    return checked([&]{
        auto& c=context(id);
        auto i=c.get(src).info;
        c.allocate(i.rows,k,{i.local_rows[0],i.local_rows[1]},out);
    });
}
int view(Context *id,ID src,uint64_t off,uint64_t m,uint64_t k,uint64_t rs,uint64_t cs,ID *out) {
    return checked([&]{context(id).alias(src,off,m,k,rs,cs,out);});
}
int upload(Context *id,ID x,const void *src,uint64_t n) {
    return checked([&]{context(id).transfer(x,src,nullptr,n);});
}
int download(Context *id,ID x,void *dst,uint64_t n) {
    return checked([&]{context(id).transfer(x,nullptr,dst,n);});
}
int graph(Context *id,const k2rt_tensor_node_v1 *ops,uint32_t count) {
    return checked([&]{context(id).graph(ops,count);});
}
int run(Context *id,uint32_t op,ID x,ID w,ID y,float alpha,float beta) {
    k2rt_tensor_node_v1 node{op,0,x,w,y,alpha,beta};
    return graph(id,&node,1);
}
int release(Context *id,ID *value) {
    return checked([&]{
        auto& c=context(id);
        REQUIRE(value,K2RT_INVALID);
        auto& t=c.get(*value);
        if(t.storage.use_count()==1) {
            for(unsigned p=0;p<2;p++) if(t.storage->mask&(1u<<p))
                c.box(p).task.storage=t.storage->id;
            c.request(t.storage->mask,retire);
            --c.stats.storages;
        }
        c.tensors.erase(*value);
        *value=0;
    });
}
#include "move.inc"
int info(Context *id,ID value,Info *out) {
    return checked([&]{
        auto& t=context(id).get(value);
        REQUIRE(out,K2RT_INVALID);
        *out=t.info;
        out->initialized=t.storage->ready;
        out->refs=t.storage.use_count();
    });
}
int stats(Context *id,Stats *out) {
    return checked([&]{
        auto& c=context(id,true);
        REQUIRE(out,K2RT_INVALID);
        *out=c.stats;
        out->handles=c.tensors.size();
    });
}
int close_tensor(Context **id) {
    return checked([&]{
        REQUIRE(id,K2RT_INVALID);
        auto& c=context(*id,true);
        bool ok=true;
        for(auto& child:c.child) ok&=child.finish();
        handles.erase(*id);
        *id=nullptr;
        REQUIRE(ok,K2RT_RELEASE);
    });
}
}
extern "C" int k2rt_tensor_get_api(const k2rt_request *r,void *out,uint32_t *written) {
    static const k2rt_tensor_api_v1 api{1,0,sizeof api,0,open_tensor,alloc,view,upload,
        download,run,release,info,stats,close_tensor,like,graph};
    if(!written) return K2RT_INVALID;
    *written=0;
    if(!r || !out || r->reserved || r->minor_min>r->minor_max) return K2RT_INVALID;
    if(r->major!=1 || r->minor_min || r->table_capacity<sizeof api) return K2RT_VERSION;
    std::memcpy(out,&api,sizeof api);
    *written=sizeof api;
    return 0;
}
extern "C" int k2rt_redistribute_get_api(const k2rt_request *r,void *out,uint32_t *written) {
    static const k2rt_redistribute_api_v1 api{1,0,sizeof api,0,move_tensor};
    if(!written)return K2RT_INVALID;
    *written=0;
    if(!r || !out || r->reserved || r->minor_min>r->minor_max)return K2RT_INVALID;
    if(r->major!=1 || r->minor_min || r->table_capacity<sizeof api)return K2RT_VERSION;
    std::memcpy(out,&api,sizeof api);*written=sizeof api;return 0;
}
