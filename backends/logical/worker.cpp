#include "owner_session.hpp"
#include "../logical_batch/session.hpp"
#ifndef K2RT_POOL_PHYSICAL_RANK
#error "The logical worker and pool provider must share physical rank selection"
#endif
using namespace logical;
namespace {
struct Session: OwnerSession {
    k2rt_pool_compute_api_v1 compute{};
    k2rt_pool_fc_i8_v1 fc{};
    k2rt_pool_stats_v1 stats{};
    uint64_t launches=0;
    Area area;
    using Bytes=std::vector<unsigned char>;
    struct Region {
        k2rt_pool_lease_v1 *lease;
        uint64_t len;
        Bytes image;
        const unsigned char *source;
    };
    Region regions[6]{};
    Bytes check;
    const float scale[4]={127,127,127,127};
    const float zeros[4]={};
    bool prepared=false,ready=false;
    void init(const Command& c,k2rt_card_owner_v1& rec) {
        s=c.shard;
        REQUIRE(!ctx && s.pd==c.pd && s.m && s.n && c.k && c.k<=4096 &&
                !(s.m%32) && !(s.n%128) && !(c.k%128) && (!c.guard || c.guard==256) &&
                s.x_bytes==uint64_t(s.m)*c.k && s.w_bytes==uint64_t(s.n)*c.k &&
                s.y_bytes==uint64_t(s.m)*s.n*4 &&
                s.arena_bytes==s.x_bytes+s.w_bytes+s.y_bytes+256+12*c.guard,K2RT_INVALID);
        area.map(backing,s,false);
        get(buffer,k2rt_buffer_get_api);
        get(pool,k2rt_pool_get_api);
        get(compute,k2rt_pool_compute_get_api);
        sdk_check(k2rt_pool_compute_open_kl1(c.pd,&ctx),"open_kl1");
        k2rt_card_pd_v1 info{};
        inspect(c.pd,info);
        REQUIRE(info.largest_free>=s.arena_bytes,K2RT_NOMEM);
        CHECK(pool.create(ctx,s.arena_bytes));
        fc.m=s.m; fc.n=s.n; fc.k=c.k; fc.guard_bytes=c.guard;
        k2rt_pool_lease_v1 *leases[]={&fc.x,&fc.w,&fc.y,&fc.x_max,&fc.w_max,&fc.y_max};
        const uint64_t sizes[]={s.x_bytes,s.w_bytes,s.y_bytes,16,16,16};
        auto *mx=reinterpret_cast<const unsigned char*>(scale);
        const unsigned char *payload[]={area.x,area.w,nullptr,mx,mx,
                                         reinterpret_cast<const unsigned char*>(zeros)};
        rec.upload_begin=now();
        for(unsigned i=0;i<6;i++) {
            auto& r=regions[i];
            r.lease=leases[i];
            r.len=sizes[i]+2*c.guard;
            r.source=payload[i];
            if(c.guard) {
                r.image.assign(r.len,0xa5);
                if(payload[i]) std::memcpy(r.image.data()+c.guard,payload[i],sizes[i]);
                else std::memset(r.image.data()+c.guard,0,sizes[i]);
                r.source=r.image.data();
                if(check.size()<r.len) check.resize(r.len);
            }
            bool immutable=i==1 || i==3 || i==4;
            CHECK(pool.acquire(ctx,r.len,64,immutable?i+1:0,immutable?r.source:nullptr,r.lease));
        }
        rec.upload_end=now();
    }
    void put(k2rt_card_owner_v1& rec) {
        rec.upload_begin=now();
        if(fc.guard_bytes) std::memcpy(regions[0].image.data()+fc.guard_bytes,area.x,s.x_bytes);
        for(unsigned i:{0u,2u,5u}) {
            if(i==2 && !fc.guard_bytes) continue;
            auto& r=regions[i];
            k2rt_pool_ticket_v1 t{};
            CHECK(pool.submit(ctx,r.lease,r.source,r.len,&t));
            CHECK(pool.wait(ctx,&t));
        }
        rec.upload_end=now();
        prepared=true; ready=false;
    }
    void retrieve(bool audit,k2rt_card_owner_v1& rec) {
        rec.download_begin=now();
        auto g=fc.guard_bytes;
        if(!g) {
            CHECK(pool.download(ctx,&fc.y,0,area.y,s.y_bytes));
        } else for(unsigned i=0;i<6;i++) {
            auto& r=regions[i];
            CHECK(pool.download(ctx,r.lease,0,check.data(),r.len));
            REQUIRE(!std::memcmp(check.data(),r.source,g) &&
                    !std::memcmp(check.data()+r.len-g,r.source+r.len-g,g),K2RT_FAILED);
            rec.guard_checks+=2;
            if(audit || (i!=2 && i!=5)) REQUIRE(!std::memcmp(check.data(),r.source,r.len),K2RT_FAILED);
            else if(i==2) std::memcpy(area.y,check.data()+g,s.y_bytes);
        }
        rec.download_end=now();
    }
    void execute(const Command& c,k2rt_card_owner_v1& rec) {
        bool load=c.op==K2RT_CARD_LOAD, audit=c.op==K2RT_CARD_AUDIT, run=c.op==K2RT_CARD_RUN;
        bool upload=run || audit || c.op==K2RT_CARD_PREPARE;
        bool launch=run || c.op==K2RT_CARD_EXECUTE;
        bool download=run || audit || c.op==K2RT_CARD_READ;
        REQUIRE(load || (ctx && c.k==fc.k && c.guard==fc.guard_bytes &&
                !std::memcmp(&c.shard,&s,sizeof s) && (upload || launch || download) &&
                (run || bool(fc.guard_bytes)==audit)),K2RT_INVALID);
        if(load) init(c,rec);
        if(upload) put(rec);
        if(launch) {
            REQUIRE(prepared,K2RT_INVALID);
            ready=false;
            rec.compute_begin=now();
            CHECK(compute.fc_i8(ctx,&fc));
            rec.compute_end=now();
            launches++; ready=true;
        }
        if(download) {
            REQUIRE(ready || audit,K2RT_INVALID);
            retrieve(audit,rec);
        }
        uint64_t prev_h=stats.h2d_bytes,prev_d=stats.d2h_bytes;
        CHECK(pool.stats(ctx,&stats));
        k2rt_state_v1 state{};
        CHECK(buffer.query(ctx,&state));
        rec.generation=state.generation; rec.stream=state.stream;
        rec.serial=state.serial; rec.launches=launches;
        rec.h2d_bytes=stats.h2d_bytes-prev_h; rec.d2h_bytes=stats.d2h_bytes-prev_d;
        rec.capacity=stats.capacity; rec.peak_bytes=stats.peak_bytes;
        rec.pinned_bytes=stats.pinned_bytes; rec.backing_allocs=stats.backing_allocs;
        REQUIRE(state.pd==c.pd && state.stream && state.generation && !state.failed &&
                !state.channel && state.allocated_mask==1 && stats.owner==uintptr_t(ctx) &&
                stats.stream==state.stream && stats.generation==state.generation &&
                stats.pd==c.pd && !stats.failed && !stats.deferred_bytes &&
                stats.backing_allocs==1 && stats.requests==6 && stats.granted==6 &&
                stats.capacity==s.arena_bytes && stats.peak_bytes+64==s.arena_bytes &&
                stats.pinned_bytes==s.w_bytes+128+6*c.guard &&
                rec.h2d_bytes==(load?s.cold_h2d_bytes-s.hot_h2d_bytes:upload?s.hot_h2d_bytes:0) &&
                rec.d2h_bytes==(download?s.d2h_bytes:0),K2RT_FAILED);
    }
};
}
int main(int argc,char **argv) {
    if(argc!=2 || (std::strcmp(argv[1],"0") && std::strcmp(argv[1],"1"))) return 2;
    uint32_t pd=argv[1][0]-'0';
    Session scalar;
    BatchSession batch;
    OwnerSession *session=nullptr;
    Command c{};
    bool failed=false;
    int gate=-1,slot=-1;
    while(command(channel,c,gate)) {
        Reply r{};
        r.seq=c.seq; r.op=c.op; r.owner.pid=getpid(); r.owner.pd=pd;
        if(c.op==stop) {
            r.owner.status=session?session->finish():0;
            return !send_msg(channel,r) || r.owner.status ? 3:0;
        }
        try {
            REQUIRE(!failed && pd==c.pd,K2RT_OWNER);
            if(c.op==probe) {
                slot=checked_rank_slot(slot<0 ? k2rt_xre_select_rank(pd) :
                                                k2rt_xre_check_rank_slot(pd,slot));
                inspect(pd,r.info);
            } else {
                REQUIRE(slot>=0,K2RT_OWNER);
                OwnerSession *target=c.count?static_cast<OwnerSession*>(&batch):&scalar;
                if(!session) {
                    REQUIRE(c.op==K2RT_CARD_LOAD,K2RT_INVALID);
                    session=target;
                }
                REQUIRE(target==session && (c.count || !c.mode),K2RT_INVALID);
                if(c.count) batch.execute(c,r);
                else scalar.execute(c,r.owner);
            }
        } catch(AdapterFailure e) {
            r.owner.status=K2RT_BACKEND;
            r.owner.sdk=e.code;
            std::fprintf(stderr,"card SDK pd=%u op=%u step=%s code=%d\n",pd,c.op,e.operation,e.code);
        } catch(Failure e) {
            r.owner.status=e.status;
            std::fprintf(stderr,"card worker error pd=%u op=%u line=%d rc=%d\n",pd,c.op,e.line,e.status);
        } catch(std::bad_alloc&) { r.owner.status=K2RT_NOMEM; }
          catch(...) { r.owner.status=K2RT_BACKEND; }
        if(r.owner.status) {
            failed=true;
            k2rt_state_v1 state{};
            if(!r.owner.sdk && session && session->ctx && !session->buffer.query(session->ctx,&state))
                r.owner.sdk=state.primary;
        }
        // No further allocation can occur for this LOAD. The host still
        // holds its own reference until it receives both worker receipts.
        if(gate>=0 && close(gate)) break;
        if(!send_msg(channel,r)) break;
    }
    if(session) session->finish();
    return 4;
}
