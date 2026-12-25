#pragma once
#include "../logical/owner_session.hpp"
#include "common.hpp"
namespace logical {
struct BatchSession: OwnerSession {
    k2rt_pool_batch_api_v1 batch{};
    k2rt_pool_stats_v1 stats{};
    k2rt_pool_fc_i8_v1 fc[K2RT_BATCH_MAX]{};
    uint64_t launches=0;
    unsigned count=0;
    Area area;
    bool prepared=false,ready=false;
    struct Block {
        k2rt_pool_lease_v1 lease{};
        uint64_t len=0;
        std::vector<unsigned char> guarded;
    };
    Block weight,mx,mw;
    struct Item {Block x,y,my;} items[K2RT_BATCH_MAX];
    std::vector<unsigned char> check;
    const float scale[4]={127,127,127,127};
    const float zeros[4]={};
    const void *image(Block& b,const void *src) {
        const auto g=fc[0].guard_bytes;
        if(!g) return src;
        b.guarded.assign(b.len,0xa5);
        if(src) std::memcpy(b.guarded.data()+g,src,b.len-2*g);
        else std::memset(b.guarded.data()+g,0,b.len-2*g);
        return b.guarded.data();
    }
    void acquire(Block& b,uint64_t n,uint64_t key=0,const void *src=nullptr) {
        b.len=n+2*fc[0].guard_bytes;
        CHECK(pool.acquire(ctx,b.len,64,key,key?image(b,src):nullptr,&b.lease));
    }
    void init(const Command& c,k2rt_card_owner_v1& rec) {
        s=c.shard;
        count=c.count;
        REQUIRE(!ctx && s.pd==c.pd && count && count<=K2RT_BATCH_MAX &&
                s.m && s.n && c.k && c.k<=4096 && !(s.m%32) && !(s.n%128) &&
                !(c.k%128) && (!c.guard || c.guard==256) &&
                s.x_bytes==uint64_t(s.m)*c.k && s.w_bytes==uint64_t(s.n)*c.k &&
                s.y_bytes==uint64_t(s.m)*s.n*4 && !(s.arena_bytes%256) &&
                s.arena_bytes>=s.w_bytes+128+6*c.guard+
                    count*(s.x_bytes+s.y_bytes+64+6*c.guard),K2RT_INVALID);
        area.map(backing,mapping(s,count),false);
        get(buffer,k2rt_buffer_get_api);
        get(pool,k2rt_pool_get_api);
        get(batch,k2rt_pool_batch_get_api);
        sdk_check(k2rt_pool_compute_open_kl1(c.pd,&ctx),"open_kl1");
        k2rt_card_pd_v1 info{};
        inspect(c.pd,info);
        REQUIRE(info.largest_free>=s.arena_bytes,K2RT_NOMEM);
        CHECK(pool.create(ctx,s.arena_bytes));
        fc[0].guard_bytes=c.guard;
        rec.upload_begin=now();
        acquire(weight,s.w_bytes,1,area.w);
        acquire(mx,16,2,scale);
        acquire(mw,16,3,scale);
        for(unsigned i=0;i<count;i++) {
            auto& a=items[i];
            acquire(a.x,s.x_bytes);
            acquire(a.y,s.y_bytes);
            acquire(a.my,16);
            fc[i]={s.m,s.n,c.k,c.guard,a.x.lease,weight.lease,a.y.lease,mx.lease,mw.lease,a.my.lease};
        }
        rec.upload_end=now();
    }
    void upload(Block& b,const void *src) {
        k2rt_pool_ticket_v1 ticket{};
        CHECK(pool.submit(ctx,&b.lease,image(b,src),b.len,&ticket));
        CHECK(pool.wait(ctx,&ticket));
    }
    void verify(Block& b,k2rt_card_owner_v1& rec,bool written=false,void *out=nullptr) {
        const auto g=fc[0].guard_bytes;
        check.resize(b.len);
        CHECK(pool.download(ctx,&b.lease,0,check.data(),b.len));
        REQUIRE(!std::memcmp(check.data(),b.guarded.data(),g) &&
                !std::memcmp(check.data()+b.len-g,b.guarded.data()+b.len-g,g),K2RT_FAILED);
        rec.guard_checks+=2;
        if(!written) REQUIRE(!std::memcmp(check.data(),b.guarded.data(),b.len),K2RT_FAILED);
        if(out) std::memcpy(out,check.data()+g,b.len-2*g);
    }
    void execute(const Command& c,Reply& r) {
        auto& rec=r.owner;
        const bool load=c.op==K2RT_CARD_LOAD,audit=c.op==K2RT_CARD_AUDIT;
        const bool put=audit || c.op==K2RT_CARD_PREPARE;
        const bool launch=c.op==K2RT_CARD_EXECUTE,read=audit || c.op==K2RT_CARD_READ;
        REQUIRE(c.mode<=K2RT_BATCH_EACH && (!audit || c.guard) &&
                (load || (ctx && c.count==count && c.k==fc[0].k && c.guard==fc[0].guard_bytes &&
                 !std::memcmp(&c.shard,&s,sizeof s) && (put || launch || read))),K2RT_INVALID);
        if(load) init(c,rec);
        if(put) {
            REQUIRE(!ready,K2RT_INVALID);
            rec.upload_begin=now();
            for(unsigned i=0;i<count;i++) {
                auto& a=items[i];
                upload(a.x,area.x+i*s.x_bytes);
                if(c.guard) upload(a.y,nullptr);
                upload(a.my,zeros);
            }
            rec.upload_end=now();
            prepared=!audit;
        }
        if(launch) {
            REQUIRE(prepared && !ready,K2RT_INVALID);
            prepared=false;
            rec.compute_begin=now();
            CHECK(batch.fc_i8(ctx,fc,count,c.mode,&r.metrics));
            rec.compute_end=now();
            launches+=count;
            ready=true;
        }
        if(read) {
            REQUIRE(audit || ready,K2RT_INVALID);
            rec.download_begin=now();
            if(c.guard) {
                verify(weight,rec);
                verify(mx,rec);
                verify(mw,rec);
            }
            for(unsigned i=0;i<count;i++) {
                auto& a=items[i];
                auto *dst=area.y+i*s.y_bytes;
                if(c.guard) {
                    verify(a.x,rec);
                    verify(a.my,rec,!audit);
                    verify(a.y,rec,!audit,audit?nullptr:dst);
                } else CHECK(pool.download(ctx,&a.y.lease,0,dst,s.y_bytes));
            }
            rec.download_end=now();
            ready=false;
        }
        auto prev_h=stats.h2d_bytes,prev_d=stats.d2h_bytes;
        CHECK(pool.stats(ctx,&stats));
        k2rt_state_v1 state{};
        CHECK(buffer.query(ctx,&state));
        rec.generation=state.generation; rec.stream=state.stream;
        rec.serial=state.serial; rec.launches=launches;
        rec.h2d_bytes=stats.h2d_bytes-prev_h; rec.d2h_bytes=stats.d2h_bytes-prev_d;
        rec.capacity=stats.capacity; rec.peak_bytes=stats.peak_bytes;
        rec.pinned_bytes=stats.pinned_bytes; rec.backing_allocs=stats.backing_allocs;
        auto setup=s.w_bytes+32+6*c.guard;
        auto up=count*(s.x_bytes+16+6*c.guard+(c.guard?s.y_bytes:0));
        auto down=c.guard?setup+up:count*s.y_bytes;
        REQUIRE(state.pd==c.pd && state.stream && state.generation && !state.failed &&
                !state.channel && !state.ambiguous && state.allocated_mask==1 &&
                (!launch || state.accepted==(c.mode==K2RT_BATCH_TAIL?count:1)) &&
                stats.owner==uintptr_t(ctx) && stats.stream==state.stream &&
                stats.generation==state.generation && stats.pd==c.pd && !stats.failed &&
                !stats.deferred_bytes && stats.backing_allocs==1 &&
                stats.requests==3+3*count && stats.granted==stats.requests &&
                stats.capacity==s.arena_bytes && stats.pinned_bytes==setup+96 &&
                stats.peak_bytes==stats.pinned_bytes+count*(s.x_bytes+s.y_bytes+64+6*c.guard) &&
                rec.h2d_bytes==(load?setup:put?up:0) && rec.d2h_bytes==(read?down:0),K2RT_FAILED);
    }
};
}
