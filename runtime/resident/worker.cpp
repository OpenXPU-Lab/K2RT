#include "wire.hpp"
#include "../../backends/logical/owner_session.hpp"
#include <unordered_map>
using namespace resident;
namespace {
struct Worker : OwnerSession {
    k2rt_tensor_pool_api_v1 tensor{};
    k2rt_tensor_copy_api_v1 local_copy{};
    Mapping region;
    k2rt_tensor_pd_v1 stats{};
    std::unordered_map<uint64_t,k2rt_pool_lease_v1> leases;
    const k2rt_pool_lease_v1& lookup(uint64_t id) {
        auto it=leases.find(id);
        REQUIRE(it!=leases.end(),K2RT_INVALID);
        return it->second;
    }
    void open_session(uint32_t pd,uint64_t bytes) {
        REQUIRE(!ctx && bytes && !(bytes%256),K2RT_INVALID);
        s.pd=pd;
        region.map(backing,false);
        get(buffer,k2rt_buffer_get_api);
        get(pool,k2rt_pool_get_api);
        get(tensor,k2rt_tensor_pool_get_api);
        get(local_copy,k2rt_tensor_copy_get_api);
        sdk_check(k2rt_pool_compute_open_kl1(pd,&ctx),"open_kl1");
        k2rt_card_pd_v1 info{};
        inspect(pd,info);
        REQUIRE(info.largest_free>=bytes,K2RT_NOMEM);
        CHECK(pool.create(ctx,bytes));
        stats.pid=getpid();
        stats.pd=pd;
    }
    void snapshot() {
        k2rt_pool_stats_v1 p{};
        CHECK(pool.stats(ctx,&p));
        REQUIRE(p.pd==stats.pd && p.backing_allocs==1 && !p.failed,K2RT_OWNER);
        stats.generation=p.generation; stats.stream=p.stream;
        stats.capacity=p.capacity; stats.free_bytes=p.free_bytes;
        stats.largest_free=p.largest_free; stats.peak_bytes=p.peak_bytes;
        stats.granted=p.granted; stats.reused=p.reused;
        stats.h2d_bytes=p.h2d_bytes; stats.d2h_bytes=p.d2h_bytes;
        region.box->stats=stats;
    }
    void run(const Task& t) {
        REQUIRE(t.count && t.count<=K2RT_TENSOR_MAX_NODES,K2RT_INVALID);
        k2rt_tensor_pool_op_v1 ops[K2RT_TENSOR_MAX_NODES]{};
        for(uint32_t i=0;i<t.count;i++) {
            const auto& n=t.nodes[i];
            auto& d=ops[i];
            d.op=n.op;
            d.shape[0]=n.m; d.shape[1]=n.k; d.shape[2]=n.n;
            d.shape[3]=n.rs; d.shape[4]=n.cs;
            d.params[0]=n.alpha; d.params[1]=n.beta;
            d.leases[0]=lookup(n.id[0]); d.leases[2]=lookup(n.id[2]);
            if(n.id[1]) d.leases[1]=lookup(n.id[1]);
            d.offsets[0]=n.offset[0]; d.offsets[1]=n.offset[1];
        }
        k2rt_batch_metrics_v1 m{};
        stats.last_start_ns=now();
        CHECK(tensor.run(ctx,ops,t.count,&m));
        stats.last_end_ns=now();
        REQUIRE(m.launches==t.count && m.waits==1,K2RT_BACKEND);
        stats.launches+=m.launches; stats.waits+=m.waits;
        stats.submit_ns+=m.submit_ns; stats.wait_ns+=m.wait_ns;
    }
    void perform(uint32_t op) {
        REQUIRE(ctx && region.box,K2RT_OWNER);
        auto& box=*region.box;
        const auto t=box.task;
        if(op==reserve) {
            REQUIRE(t.storage && t.bytes && t.bytes<=uint64_t(INT32_MAX)*4,K2RT_INVALID);
            auto entry=leases.try_emplace(t.storage);
            REQUIRE(entry.second,K2RT_INVALID);
            int rc=pool.acquire(ctx,t.bytes,64,0,nullptr,&entry.first->second);
            if(rc) leases.erase(entry.first);
            CHECK(rc);
        } else if(op==retire) {
            auto it=leases.find(t.storage);
            REQUIRE(it!=leases.end(),K2RT_INVALID);
            CHECK(pool.release(ctx,&it->second));
            leases.erase(it);
        } else if(op==execute) {
            run(t);
        } else if(op==copy_region) {
            const auto& item=t.nodes[0];
            CHECK(local_copy.copy(ctx,&lookup(item.id[0]),item.offset[0],
                                   &lookup(item.id[2]),item.offset[1],t.bytes));
            ++stats.launches; ++stats.waits;
        } else {
            REQUIRE(t.bytes && t.bytes<=chunk,K2RT_INVALID);
            auto& l=lookup(t.storage);
            uint64_t start=now();
            if(op==write_chunk) {
                CHECK(tensor.upload(ctx,&l,t.offset,box.data,t.bytes));
                stats.h2d_ns+=now()-start; ++stats.h2d_calls;
            } else {
                REQUIRE(op==read_chunk,K2RT_INVALID);
                CHECK(pool.download(ctx,&l,t.offset,box.data,t.bytes));
                stats.d2h_ns+=now()-start; ++stats.d2h_calls;
            }
        }
    }
};
}
int main(int argc,char **argv) {
    if(argc!=2 || std::strlen(argv[1])!=1 || (argv[1][0]!='0' && argv[1][0]!='1')) return 2;
    const uint32_t pd=argv[1][0]-'0';
    Worker worker;
    bool failed=false,identified=false;
    uint64_t last=0;
    while(true) {
        Command c{};
        int gate=-1;
        if(!command(channel,c,gate)) break;
        Reply r{};
        r.op=c.op; r.seq=c.seq;
        r.owner.pid=getpid(); r.owner.pd=pd;
        if(c.op==stop) {
            r.owner.status=worker.finish();
            return !send_msg(channel,r) || r.owner.status ? 3:0;
        }
        try {
            REQUIRE(!failed && c.pd==pd && c.k==version && c.seq>last,K2RT_OWNER);
            last=c.seq;
            if(c.op==probe) {
                REQUIRE(!identified,K2RT_OWNER);
                sdk_check(xpu_set_device(pd),"set_device");
                inspect(pd,r.info);
                identified=true;
            } else {
                REQUIRE(identified,K2RT_OWNER);
                std::atomic_thread_fence(std::memory_order_acquire);
                if(c.op==K2RT_CARD_LOAD) worker.open_session(pd,c.shard.arena_bytes);
                else worker.perform(c.op);
                worker.snapshot();
                std::atomic_thread_fence(std::memory_order_release);
            }
        } catch(AdapterFailure e) { r.owner.status=K2RT_BACKEND; r.owner.sdk=e.code; }
          catch(Failure e) { r.owner.status=e.status; }
          catch(...) { r.owner.status=K2RT_BACKEND; }
        if(r.owner.status) {
            failed=true;
            k2rt_state_v1 s{};
            if(!r.owner.sdk && worker.ctx && !worker.buffer.query(worker.ctx,&s)) r.owner.sdk=s.primary;
            std::fprintf(stderr,"tensor worker pd=%u op=%u seq=%llu status=%d sdk=%d\n",pd,c.op,
                    static_cast<unsigned long long>(c.seq),r.owner.status,r.owner.sdk);
        }
        if(gate>=0 && close(gate)) break;
        if(!send_msg(channel,r)) break;
    }
    worker.finish();
    return 4;
}
