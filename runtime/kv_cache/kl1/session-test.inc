// SPDX-License-Identifier: Apache-2.0
extern "C" void check_kv_abi(void);
extern "C" int check_kv_plan(void);
namespace {
struct Session : Harness {
    k2rt_kv_api_v1 api{};
    k2rt_kv_config_v1 cfg{};
    k2rt_kv_cursor_v1 cur{};
    k2rt_kv_step_v1 step{};
    k2rt_flash_result_v1 res{};
    uint64_t size=4u<<20;
    Session(unsigned cap, unsigned dtype, unsigned dim, uint64_t arena_size=16u<<20) {
        uint32_t written=0;
        const k2rt_request version{1,0,0,0,sizeof(api)};
        assert(k2rt_kv_get_api(&version,&api,&written)==0 && written==sizeof(api));
        k2rt_dense_config_v1 config{0,0,mock_pci,0,arena_size,0,0};
        assert(!dense.base.open_device(&config,&ctx));
        assert(!dense.root_acquire(ctx,size,0,&root));
        k2rt_dense_span_v1 span{};
        assert(!dense.root_view(ctx,&root,0,size,&span));
        base=span.base;
        std::memset(reinterpret_cast<void*>(base),0,size);
        cfg={sizeof(cfg),2,cap,129,dim,2048/dim,256/dim,dtype,0.125f,0,0,&kunlun::runtime_mutex(),17};
        assert(!flash.context(ctx,cfg.common_runtime,&cfg.generation));
        capacity=cap; source_size=dtype==K2RT_FLASH_F32?4:2;
        std::memset(expected,0,sizeof(expected));
    }
    void input(unsigned layer,unsigned salt=0) {
        const uint32_t rows=cur.pending,d=cfg.d,w=source_size;
        where=cur.committed; plane_index=layer;
        const uint32_t qpitch=8192, pitch=w*256;
        view(0,0,K2RT_FLASH_F32,{d,rows,cfg.heads,1},{4,qpitch,d*4,qpitch*rows});
        view(4,2u<<20,K2RT_FLASH_F32,{d,cfg.heads,rows,1},{4,d*4,qpitch,qpitch*rows});
        for(unsigned z=0;z<2;++z) {
            unsigned start=(z?14:12)<<17;
            view(z+1,start,cfg.write_dtype,{d,rows,cfg.kv_heads,1},{w,pitch,w*d,pitch*rows});
            for(unsigned row=0;row<rows;++row) {
                float val=float(1u<<((where+row+layer+2*z+salt)%4));
                expected[layer][z][where+row]=half_marker(val);
                if(w==2) std::fill_n(reinterpret_cast<uint16_t*>(base+start)+256*row,256,half_marker(val));
                else std::fill_n(reinterpret_cast<float*>(base+start)+256*row,256,val);
            }
        }
        step={sizeof(step),layer,where,rows,cfg.model_epoch,desc.views[0],desc.views[1],desc.views[2],desc.views[4]};
        std::memset(reinterpret_cast<void*>(base+step.y.offset),0xff,step.y.span_bytes);
    }
    void run() {
        const unsigned before=flash_calls;
        assert(!api.layer(ctx,&cur,&step,&res));
        assert(cur.next_layer==step.layer+1 && cur.committed==where && cur.pending==step.rows);
        assert(flash_calls==before+1 && res.plan.managed_views==5 && !res.plan.borrowed_views);
        assert(res.plan.query_rows==cur.pending && res.common_slices==(cur.pending+127)/128);
        assert(res.plan.key_blocks==res.common_slices*((where+cur.pending+511)/512));
        for(unsigned i=0;i<cur.pending*2048;++i)
            assert(reinterpret_cast<float*>(base+step.y.offset)[i]==float(expected[plane_index][1][where+i/2048]));
    }
    void append(unsigned rows,unsigned salt=0) {
        const unsigned pos=cur.committed;
        assert(!api.begin(ctx,&cur,pos,rows));
        for(unsigned i=0;i<cfg.layers;++i) { input(i,salt); run(); }
        assert(!api.commit(ctx,&cur));
        assert(cur.committed==pos+rows && !cur.pending && !cur.next_layer);
    }
    void finish(int rc=K2RT_OK) {
        auto old=cur;
        assert(!api.close(ctx,&cur) && !cur.session);
        assert(api.begin(ctx,&old,old.committed,1)!=K2RT_OK);
        retire();
        close(rc);
    }
};

void bad_steps(Session &s) {
    auto reject=[&](k2rt_kv_step_v1 v) {
        auto before=s.cur;
        auto started=set_calls, submitted=flash_calls, copied=copies;
        assert(s.api.layer(s.ctx,&s.cur,&v,&s.res)!=0);
        assert(!std::memcmp(&before,&s.cur,sizeof(before)));
        assert(started==set_calls && submitted==flash_calls && copied==copies);
    };
    auto v=s.step;
    ++v.position; reject(v);
    v=s.step; ++v.layer; reject(v);
    v=s.step; ++v.rows; reject(v);
    v=s.step; ++v.model_epoch; reject(v);
    v=s.step; ++v.q.root.id; reject(v);
    v=s.step; v.y.offset=v.q.offset; reject(v);
    v=s.step; v.k_new.offset=v.v_new.offset; reject(v);
    v=s.step; v.v_new.offset=v.y.offset; reject(v);
    v=s.step; v.v_new.offset=s.size-32; reject(v);
    v=s.step; v.k_new.storage=K2RT_FLASH_BORROWED; reject(v);
    v=s.step; v.v_new.dtype=3-v.v_new.dtype; reject(v);
    v=s.step; --v.v_new.span_bytes; reject(v);
    v=s.step; v.k_new.nb[1]+=32; reject(v);
    v=s.step; v.q.ne[2]*=2; v.q.ne[0]/=2; reject(v);
    v=s.step; v.y.offset+=2; reject(v);
    v=s.step; v.q.external.generation=42; reject(v);
    v=s.step; v.k_new.offset+=1; reject(v);
    v=s.step; ++v.k_new.root.owner; reject(v);
    v=s.step; v.v_new.offset=UINT64_MAX; reject(v);
    auto forged=s.cur;
    ++forged.revision;
    assert(s.api.layer(s.ctx,&forged,&s.step,&s.res)!=0);
    std::thread worker([&] { assert(s.api.layer(s.ctx,&s.cur,&s.step,&s.res)==K2RT_OWNER); });
    worker.join();
}

void sequence(unsigned cap,unsigned dtype,unsigned dim) {
    Session s(cap,dtype,dim);
    auto &a=s.api; auto &c=s.cur;
    auto wrong=s.cfg;
    ++wrong.generation;
    assert(a.open(s.ctx,&wrong,&c)==K2RT_OWNER && !c.session);
    wrong=s.cfg; wrong.model_epoch=0;
    assert(a.open(s.ctx,&wrong,&c)!=0 && !c.session);
    setenv("K2RT_KL1_TG58","1",1);
    assert(a.open(s.ctx,&s.cfg,&c)!=0 && !c.session);
    setenv("K2RT_KL1_TG58","0",1);
    assert(!a.open(s.ctx,&s.cfg,&c) && c.session && c.revision);
    k2rt_kv_cursor_v1 other{};
    assert(a.open(s.ctx,&s.cfg,&other)==K2RT_BUSY);
    assert(a.commit(s.ctx,&c)!=0 && a.cancel(s.ctx,&c)!=0);
    assert(a.begin(s.ctx,&c,1,1)!=0 && a.begin(s.ctx,&c,0,130)!=0 && a.begin(s.ctx,&c,0,0)!=0);
    auto initial=c;
    assert(!a.begin(s.ctx,&c,0,17));
    assert(a.begin(s.ctx,&initial,0,17)!=0 && a.truncate(s.ctx,&c,0)!=0);
    s.input(0);
    bad_steps(s);
    const auto before=s.cur;
    s.run();
    assert(a.commit(s.ctx,&c)!=0 && a.layer(s.ctx,&c,&s.step,&s.res)!=0);
    auto stale=before;
    assert(a.cancel(s.ctx,&stale)!=0);
    assert(!a.cancel(s.ctx,&c) && !c.committed);
    s.append(17,1);
    auto prefix=c;
    s.append(6,2);
    assert(!a.truncate(s.ctx,&c,17));
    assert(a.begin(s.ctx,&prefix,17,6)!=0);
    for(int i=0;i<6;++i) s.append(1,2);
    assert(!a.truncate(s.ctx,&c,16));
    assert(a.truncate(s.ctx,&c,17)!=0);
    s.append(129,3);
    if(cap>=512) {
        s.append(110);
        s.append(2);
        s.append(128);
        s.append(125);
        assert(c.committed==510);
        if(cap>=768) {
            s.append(3);
            assert(!a.truncate(s.ctx,&c,384));
            s.append(129);
            s.append(6);
            assert(!a.truncate(s.ctx,&c,510));
            s.append(2); s.append(1);
        }
    }
    while(c.committed<cap) s.append(std::min(129u,cap-c.committed));
    assert(a.begin(s.ctx,&c,cap,1)!=0);
    k2rt_kv_stats_v1 stats{};
    assert(!a.stats(s.ctx,&c,&stats) && stats.committed_batches>3 && stats.discarded_batches==1);
    assert(stats.appended_rows==cap+stats.discarded_rows);
    assert(stats.completed_layers==2*stats.committed_batches+1 && stats.completed_layers==stats.k_writes);
    assert(stats.v_writes==stats.k_writes && stats.written_bytes==(2*stats.appended_rows+17)*1024);
    k2rt_kv_plan_v1 plan{};
    assert(!a.plan(&s.cfg,&plan) && stats.cold_bytes==plan.root_bytes);
    k2rt_dense_root_stats_v1 roots{};
    assert(!s.dense.root_stats(s.ctx,&roots) && roots.live_roots==2 && roots.logical_live_bytes==plan.root_bytes+s.size);
    assert(!a.truncate(s.ctx,&c,0));
    auto expired=c;
    assert(!a.close(s.ctx,&c));
    assert(!s.dense.root_fence(s.ctx));
    assert(!a.open(s.ctx,&s.cfg,&c));
    assert(a.close(s.ctx,&expired)!=0 && c.session);
    s.finish();
}

void broken_session(unsigned arm) {
    Session s(512,arm==0?K2RT_FLASH_F16:K2RT_FLASH_F32,128);
    auto &a=s.api; auto &c=s.cur;
    assert(!a.open(s.ctx,&s.cfg,&c) && !a.begin(s.ctx,&c,0,3));
    s.input(0);
    if(!arm) bad_copy_once=true;
    if(arm==1 || arm==2) fail_set=set_calls+arm;
    if(arm>=3) flash_fault=arm-2;
    int result=a.layer(s.ctx,&c,&s.step,&s.res);
    assert(result!=0 && !c.committed && !c.next_layer);
    k2rt_kv_stats_v1 stats{};
    assert(!a.stats(s.ctx,&c,&stats) && stats.first_error==result);
    assert(!stats.completed_layers && stats.k_writes==unsigned(arm>=2) && stats.v_writes==unsigned(arm>=3));
    auto attempts=set_calls,copied=copies,submitted=flash_calls;
    assert(a.layer(s.ctx,&c,&s.step,&s.res)!=0 && a.commit(s.ctx,&c)!=0 && a.cancel(s.ctx,&c)!=0);
    assert(copies==copied && set_calls==attempts && flash_calls==submitted);
    flash_fault=0; fail_set=0;
    s.finish(result);
}

// Use an arena that fits exactly one private root, with no unrelated user.
// A second open must reclaim the retired lease without acquiring a new arena.
void tight_session(int fault) {
    Harness t;
    k2rt_kv_api_v1 kv{};
    uint32_t written=0;
    const k2rt_request ver{1,0,0,0,sizeof(kv)};
    assert(!k2rt_kv_get_api(&ver,&kv,&written) && written==sizeof(kv));
    k2rt_kv_config_v1 cfg{sizeof(cfg),1,256,1,128,16,2,K2RT_FLASH_F16,0.125f,0,0,
                          &kunlun::runtime_mutex(),17};
    k2rt_kv_plan_v1 p{};
    assert(!kv.plan(&cfg,&p) && p.reserved_bytes==265728);
    k2rt_dense_config_v1 base{0,0,mock_pci,0,p.reserved_bytes,0,0};
    assert(!t.dense.base.open_device(&base,&t.ctx));
    assert(!t.flash.context(t.ctx,cfg.common_runtime,&cfg.generation));
    k2rt_kv_cursor_v1 c{};
    auto oversized=cfg;
    ++oversized.layers;
    assert(kv.open(t.ctx,&oversized,&c)==K2RT_NOMEM && !c.session);
    // Two guard transfers precede the zero plane and the read-only table.
    if(fault==1 || fault==2) waits_until_error=fault+2;
    const int rc=kv.open(t.ctx,&cfg,&c);
    assert(c.session);
    k2rt_dense_root_stats_v1 roots{};
    k2rt_kv_stats_v1 stats{};
    if(fault==1 || fault==2) {
        assert(rc==K2RT_BACKEND && !kv.stats(t.ctx,&c,&stats));
        assert(stats.first_error==rc && stats.cold_bytes==(fault==1?0:p.index_offset));
        assert(kv.begin(t.ctx,&c,0,1)==K2RT_FAILED);
        assert(t.dense.base.base.close(&t.ctx)==K2RT_BUSY);
        assert(!kv.close(t.ctx,&c) && !c.session);
        t.close(K2RT_BACKEND);
        return;
    }
    assert(!rc);
    auto first=c;
    if(fault==3) {
        bad_wait=true;
        assert(kv.close(t.ctx,&c)==K2RT_BACKEND && c.session==first.session);
        bad_wait=false;
        assert(!t.dense.root_stats(t.ctx,&roots) && roots.live_roots==1 && !roots.arena_retired_bytes);
        assert(!kv.stats(t.ctx,&c,&stats) && stats.first_error==K2RT_BACKEND);
        assert(kv.begin(t.ctx,&c,0,1)==K2RT_FAILED);
        assert(!kv.close(t.ctx,&c) && !c.session);
        t.close(K2RT_BACKEND);
        return;
    }
    assert(!kv.close(t.ctx,&c) && !c.session);
    assert(!t.dense.root_stats(t.ctx,&roots) && roots.arena_retired_bytes==p.reserved_bytes);
    assert(!kv.open(t.ctx,&cfg,&c) && c.session!=first.session);
    assert(!t.dense.root_stats(t.ctx,&roots) && !roots.arena_retired_bytes && roots.arena_pressure_fences==1);
    assert(kv.begin(t.ctx,&first,0,1)==K2RT_OWNER && !kv.begin(t.ctx,&c,0,1));
    assert(!kv.close(t.ctx,&c) && !c.session);
    t.close(K2RT_OK);
}

void compiler_bindings() {
    // Feed the planner's actual Q/new K/new V/Y dimensions into the native
    // consumer. Resolve only the real leases and offsets in this process.
    size_t i=0;
    while(i<std::size(bindings)) {
        const auto &first=bindings[i];
        Session s(first.cap,first.type,first.d);
        assert(!s.api.open(s.ctx,&s.cfg,&s.cur));
        while(i<std::size(bindings)) {
            const auto &w=bindings[i];
            if(w.cap!=first.cap || w.d!=first.d || w.type!=first.type) break;
            if(w.pos<s.cur.committed) assert(!s.api.truncate(s.ctx,&s.cur,w.pos));
            while(s.cur.committed<w.pos) s.append(std::min(129u,w.pos-s.cur.committed));
            if(!w.layer) assert(!s.api.begin(s.ctx,&s.cur,w.pos,w.rows));
            s.input(w.layer);
            s.step.model_epoch=w.epoch;
            s.step.position=w.pos;
            s.step.rows=w.rows;
            w.source.bind(s.step.k_new);
            w.source.bind(s.step.v_new);
            w.views[0].bind(s.step.q);
            w.views[4].bind(s.step.y);
            active_binding=&w;
            s.run();
            active_binding=nullptr;
            if(w.layer+1==s.cfg.layers) assert(!s.api.commit(s.ctx,&s.cur));
            ++i;
        }
        s.finish();
    }
    assert(i==(K2RT_LONG59_V2?128u:64u));
    std::printf("PASS %zu compiler bindings exercised via KV.layer\n",i);
}

void test_sessions() {
    assert(!check_kv_plan());
    check_kv_abi();
    observing=true;
    for(unsigned cap:{256u,512u,768u,1024u}) {
        if(!k2rt_flash_row58_shape_v1(128,16,2,1,cap)) continue;
        for(unsigned kind:{K2RT_FLASH_F16,K2RT_FLASH_F32})
            for(unsigned d:{64u,128u}) sequence(cap,kind,d);
    }
    for(unsigned arm=0;arm<6;++arm) broken_session(arm);
    for(int fault:{1,2,3,0}) tight_session(fault);
    compiler_bindings();
    observing=false;
    std::printf("PASS KV sequences and sticky failures, %u row writes via SET_ROWS\n",set_calls);
}
}
