// SPDX-License-Identifier: Apache-2.0
// Insert after the parent mock's sticky-error test. No real SDK calls.
{
    k2rt_dense_q4_api_v12 api{};
    k2rt_dense_group56_api_v11 checked{};
    r={1,2,2,0,sizeof api};
    assert(!k2rt_dense_q4_get_api(&r,&api,&written));
    r={1,1,1,0,sizeof g};
    assert(k2rt_dense_group56_get_api(&r,&g,&written)==K2RT_VERSION&&!written);
    r.table_capacity=sizeof checked;
    assert(!k2rt_dense_group56_get_api(&r,&checked,&written) && written==sizeof checked &&
           checked.base.minor==1 && checked.run_roots);
    auto cfg=config; constexpr size_t bytes=20u<<20;
    assert(!api.root_plan(bytes,&cfg.arena_bytes));
    assert(!v.open_device(&cfg,&c));
    k2rt_dense_root_v1 root{};
    assert(!api.root_acquire(c,bytes,0,&root));
    k2rt_group_roots56 proof{root,{root,root}};
    auto view=[&](size_t off,size_t length){
        k2rt_dense_span_v1 out{};
        assert(!api.root_view(c,&root,off,length,&out));
        assert(out.offset==off && out.bytes==bytes);
        return out;
    };
    auto ptr32=[](k2rt_dense_span_v1 span){return reinterpret_cast<float*>(span.base+span.offset);};
    const auto run=checked.run_roots;
    auto z=gu;
    z.x=view(64,8192);
    z.y[0]=view(1<<20,6144*4);
    z.y[1]=view(bytes-6144*4,6144*4);
    ptr32(z.x)[0]=5.f;
    assert(g.run(c,&z)==K2RT_UNSUPPORTED);
    assert(run(c,&z,nullptr)==K2RT_INVALID);
    auto deny=[&](k2rt_dense_group56 arg,k2rt_group_roots56 tokens,int expected=K2RT_INVALID){
        const int before=entries;
        assert(run(c,&arg,&tokens)==expected && entries==before);
        ++reject;
    };
    const auto initial=reject;
    for(int j=0;j<13;++j){
        auto arg=z;auto tok=proof;int err=K2RT_INVALID;
        switch(j){
        case 0: ++tok.x.owner;break;
        case 1: ++tok.y[0].id;break;
        case 2: tok.y[1]={};break;
        case 3: arg.y[1].offset+=64;break;
        case 4: arg.y[0].bytes-=64;break;
        case 5: arg.x.base+=64;arg.x.offset=0;break;
        case 6: arg.x.base-=256;arg.x.offset+=256;break;
        case 7: arg.y[1]=arg.y[0];break;
        case 8: ++arg.w[1].generation;err=K2RT_OWNER;break;
        case 9: arg.x.pd=1;err=K2RT_OWNER;break;
        case 10: arg.x=gu.x;break;
        case 11: tok.x={};break;
        case 12: arg.y[1].offset=UINT64_MAX;break;
        }
        deny(arg,tok,err);
    }
    auto was_wait=waiting;auto was_copy=copies;
    assert(!run(c,&z,&proof) && ptr32(z.y[0])[6143]==5 && ptr32(z.y[1])[6143]==10);
    auto mixed=z;auto mp=proof;mixed.x=gu.x;mp.x={};
    assert(!run(c,&mixed,&mp)&&ptr32(z.y[1])[6143]==2);
    auto cq=cap;cq.x=z.x;cq.y[0]=z.y[0];
    auto cp=proof;cp.y[1]={};
    deny(cq,proof);
    assert(!run(c,&cq,&cp));
    auto pair=kv;pair.x=z.x;pair.y[0]=z.y[0];pair.y[1]=z.y[1];
    assert(!run(c,&pair,&proof)&&ptr32(pair.y[0])[255]==20&&ptr32(pair.y[1])[255]==25);
    lease.reset();
    auto pp=z;pp.op=K2RT_GROUP_CAPTURE56;pp.rows=512;pp.lease=&lease;
    pp.y[1]={};pp.w[1]={};pp.y[0]=view(bytes-512*6144*4,512*6144*4);
    for(int j=0;j<512;++j)ptr32(pp.x)[j*2048]=j+1;
    assert(!run(c,&pp,&cp)&&ptr32(pp.y[0])[512*6144-1]==512);
    lease.reset();
    assert(!v.run_device(c,&z.w[0],1,&z.x,&z.y[0]));
    assert(!v.base.stats(c,&stats)&&stats.submissions==9&&stats.arena_backings==1&&
           !stats.inputs&&!stats.weight_uploads&&!stats.readbacks);
    assert(waiting==was_wait && copies==was_copy);
#ifdef MODEL56_TEST
    k2rt_model_q4_api_v1 model{};
    k2rt_request mr{1,0,0,0,sizeof model};
    assert(!k2rt_dense_model_q4_get_api(&mr,&model,&written));
    k2rt_model_q4_config mc{mock_pci,&runtime_mutex(),0,0};
    k2rt_model_q4_token mt{};
    k2rt_dense_shape_v1 shape{2048,6144,"blk.0.ffn_gate.weight"};
    auto packed=span(53u<<20);
    size_t wc=common_q4_size(2048,6144,shape.name);
    auto* old=new CommonQ4Weight(0,2048,6144,ptr(53),wc,shape.name);
    assert(!model.attach(&shape,&mc,&packed,wc,old,&mt));
    std::vector<unsigned char> raw(size_t(2048/32)*6144*18,11);
    assert(!model.upload(&mt,raw.data(),raw.size()));
    void *borrow=nullptr;
    assert(!model.borrow_common(&mt,mc.common_runtime,&borrow)&&borrow==old);
    auto adopt=z;
    adopt.w[0]={nullptr,borrow,packed,old->generation(),mc.common_runtime};
    assert(!run(c,&adopt,&proof)&&ptr32(z.y[0])[6143]==3);
    assert(!model.upload(&mt,raw.data(),raw.size()));
    deny(adopt,proof,K2RT_OWNER);
    adopt.w[0].generation=old->generation();
    assert(!run(c,&adopt,&proof));
    auto detached=mt;assert(!model.detach(&mt)&&!mt.id);
    borrow=nullptr;assert(model.borrow_common(&detached,mc.common_runtime,&borrow)==K2RT_OWNER&&!borrow);
    puts("PASS model attach/borrow/repack/stale-generation/detach");
#endif
    assert(!api.root_retire(c,&root)&&!root.id);
    deny(z,proof);
    assert(!api.root_fence(c));
    assert(!api.root_acquire(c,bytes,0,&root)&&root.id!=proof.x.id);
    assert(view(64,8192).base==z.x.base);
    deny(z,proof);
    proof={root,{root,root}};
    ptr32(z.x)[0]=6;
    assert(!run(c,&z,&proof)&&ptr32(z.y[1])[6143]==12);
    assert(!api.root_retire(c,&root)&&!api.root_fence(c));
    k2rt_dense_root_stats_v1 rs{};
    assert(!api.root_stats(c,&rs)&&rs.guard_checks>=2&&!rs.guard_failures&&!rs.live_roots&&
           !rs.arena_retired_bytes && !rs.first_error);
    assert(!v.base.close(&c)&&!c&&allocations==frees&&!controls);
    printf("PASS group56 roots stale-address=1 GU/Q/KV/M512 mixed ordinary rejects=%d\n",reject-initial);
}
