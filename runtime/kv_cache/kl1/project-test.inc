// SPDX-License-Identifier: Apache-2.0
// Use the production C entry points, Rust leases and host-verified device spans.
// Synthetic Q4 and rotation markers expose stale positions and swapped roles.
#include "k2rt_gqa.h"
#include "gqa-bindings.inc"
namespace {
unsigned rotations=0, bad_rotate=0;
bool block_observer=false;
float activation(unsigned r) {
    if (block_observer) return 1.f+plane_index;
    return 1.f+((where+r+plane_index)&1);
}
}
namespace kunlun {
const char *attention_rope_reason(const Rope4Layout &p) {
    return (p.n_dims==128 || p.n_dims==64)?"":"dimension";
}
bool attention_rope(Kernel &,int pd,void *y,size_t yb,const void *x,size_t xb,
                    const int32_t *positions,size_t pb,const Rope4Layout &p) {
    const auto m=unsigned(p.x.ne[2]);
    const unsigned width=p.x.ne[0]*p.x.ne[1];
    assert(pd==0 && y==x && yb==xb && xb==m*width*4 && pb==4*m);
    assert(within(y,yb) && within(positions,pb) && p.x.nb[2]==int(width*4));
    assert(p.n_dims==p.x.ne[0] && p.mode==0 && p.n_offs==0 && p.freq_base>1 && p.freq_scale>0);
    assert(width==2048 || width==256);
    for(unsigned r=0;r<m;++r) {
        assert(positions[r]==int(where+r));
        float *row=static_cast<float*>(y)+width*r;
        for(unsigned j=0;j<width;++j) {
            assert(row[j]==activation(r)*(width==2048?1.f:2.f));
            row[j]=activation(r)*(width==2048?4.f:1.f);
        }
    }
    return ++rotations!=bad_rotate;
}
}

namespace {
struct Projected : Session {
    k2rt_gqa_api_v1 g{};
    k2rt_model_q4_api_v1 model{};
    k2rt_dense_weight *owned[3]{};
    k2rt_gqa_layer_v1 role[3]{};
    k2rt_gqa_request_v1 req{};
    k2rt_gqa_progress_v1 progress{};
    k2rt_dense_root_v1 x{};
    k2rt_model_q4_token token{};
    std::vector<unsigned char> raw;
    static constexpr uint64_t xoff=256;
    explicit Projected(unsigned dimension,bool registered=false,uint64_t arena_size=16u<<20) :
        Session(K2RT_LONG59_V2?1024:512,K2RT_FLASH_F32,dimension,arena_size) {
        uint32_t n=0;
        k2rt_request v{1,0,0,0,sizeof(g)};
        assert(!k2rt_gqa_get_api(&v,&g,&n) && n==sizeof(g));
        v.table_capacity=sizeof(model);
        assert(!k2rt_dense_model_q4_get_api(&v,&model,&n) && n==sizeof(model));
        role[0].rope={dimension,0,0,10000.f,1,1,0};
        const char *names[]={"q.weight","k.weight","v.weight"};
        for(unsigned z=0;z<3;++z) {
            k2rt_dense_shape_v1 shape{2048,z?256u:2048u,names[z]};
            raw.assign(uint64_t(shape.n)*64*18,0);
            for(size_t i=0;i<raw.size();i+=18) {
                raw[i+1]=0x3c;
                raw[i+2]=8+(1u<<z);
            }
            auto &b=role[0].weight[z];
            if(registered && z==2) {
                external_bytes=kunlun::common_q4_size(shape.k,shape.n,shape.name);
                assert(!external && !posix_memalign(&external,256,external_bytes));
                k2rt_dense_span_v1 packed{reinterpret_cast<uintptr_t>(external),external_bytes,0,0,0};
                const k2rt_model_q4_config opts{mock_pci,cfg.common_runtime,0,0};
                assert(!model.attach(&shape,&opts,&packed,external_bytes,nullptr,&token));
                assert(!model.upload(&token,raw.data(),raw.size()));
                k2rt_model_q4_state st{};
                assert(!model.state(&token,&st));
                b={token,nullptr,st.generation};
            } else {
                assert(!dense.base.base.load(ctx,&shape,raw.data(),raw.size(),&owned[z]));
                assert(!g.loaded(ctx,owned[z],&b));
            }
        }
        role[2]=role[1]=role[0];
        assert(!dense.root_acquire(ctx,xoff+129*8192,0,&x));
    }
    int open() {return g.open(ctx,&cfg,role,cfg.layers,&cur);}
    void request(unsigned layer) {
        input(layer);
        req={step,x,xoff};
        fill();
    }
    void fill() {
        const auto &t=req.step;
        plane_index=t.layer; where=t.position;
        k2rt_dense_span_v1 s{};
        assert(!dense.root_view(ctx,&req.x,req.offset,t.rows*8192,&s));
        auto *src=reinterpret_cast<float*>(s.base+s.offset);
        for(unsigned r=0;r<t.rows;++r) {
            std::fill_n(src+2048*r,2048,activation(r));
            expected[t.layer][0][where+r]=half_marker(activation(r));
            expected[t.layer][1][where+r]=half_marker(4*activation(r));
        }
        for(const auto *v:{&t.q,&t.k_new,&t.v_new,&t.y}) {
            assert(!dense.root_view(ctx,&v->root,v->offset,v->span_bytes,&s));
            std::memset(reinterpret_cast<void*>(s.base+s.offset),0xff,v->span_bytes);
        }
    }
    int project() {return g.project(ctx,&cur,&req,&res,&progress);}
    void check() {
        const auto &t=req.step;
        const auto before=rotations, writes=set_calls, flashes=flash_calls;
        assert(!project());
        assert(progress.started==1 && progress.dense==3 && progress.rope==2 && progress.layer==1);
        assert(rotations==before+2 && set_calls==writes+2 && flash_calls==flashes+1);
        assert(cur.next_layer==t.layer+1 && res.plan.query_rows==cur.pending);
        k2rt_dense_span_v1 s{};
        for(const auto *v:{&t.q,&t.y}) {
            assert(!dense.root_view(ctx,&v->root,v->offset,v->span_bytes,&s));
            const float *p=reinterpret_cast<const float*>(s.base+s.offset);
            for(unsigned j=0;j<2048*t.rows;++j)
                assert(p[j]==(v==&t.q ? activation(j/2048)*4 : float(expected[t.layer][1][where+j/2048])));
        }
    }
    void release(int status=K2RT_OK) {
        assert(!api.close(ctx,&cur));
        if(!status) for(auto &w:owned) if(w) assert(!dense.base.base.unload(ctx,&w));
        if(token.id) {
            assert(!model.upload(&token,raw.data(),raw.size()));
            assert(!model.detach(&token) && !token.id);
            std::free(external); external=nullptr; external_bytes=0;
        }
        assert(!dense.root_retire(ctx,&x));
        retire();
        close(status);
    }
};

void whole_gqa(unsigned dim,bool registered) {
    Projected s(dim,registered);
    auto &r=s.role[1];
    const auto saved=r;
    r.reserved=1; assert(s.open()==K2RT_INVALID); r=saved;
    r.rope.mode=2; assert(s.open()==K2RT_UNSUPPORTED); r=saved;
    r.rope.freq_scale=0; assert(s.open()==K2RT_UNSUPPORTED); r=saved;
    r.rope.ext_factor=1; assert(s.open()==K2RT_UNSUPPORTED); r=saved;
    r.weight[2]=r.weight[1]; assert(s.open()==K2RT_INVALID); r=saved;
    std::swap(r.weight[0],r.weight[1]); assert(s.open()==K2RT_UNSUPPORTED); r=saved;
    ++r.weight[0].generation; assert(s.open()==K2RT_OWNER); r=saved;
    assert(!s.cur.session);
    for(const char *v:{"down","none","typo"}) {
        setenv("KUNLUN_W8_PERROW",v,1);
        assert(s.open()==K2RT_UNSUPPORTED && !s.cur.session);
    }
    unsetenv("KUNLUN_W8_PERROW");
    const char *evo="KUNLUN_HPC55_EVO";
    k2rt_dense_shape_v1 shape68{2048,256,"v.weight"};
    k2rt_dense_plan_v1 plan68{};
    const int before68=launches;
    for (const char *route:{"2048x256x128:direct","2048x6144x128:stage"," ","","00"}) {
        setenv(evo,route,1);
        assert(s.dense.base.base.plan(&shape68,128,&plan68)==K2RT_UNSUPPORTED);
        assert(!plan68.packed_weight_bytes);
        k2rt_dense_weight *other=nullptr;
        assert(s.dense.base.base.load(s.ctx,&shape68,s.raw.data(),s.raw.size(),&other)==K2RT_UNSUPPORTED);
        assert(!other);
        if(registered)
            assert(s.model.upload(&s.token,s.raw.data(),s.raw.size())==K2RT_UNSUPPORTED);
        assert(s.open()==K2RT_UNSUPPORTED && !s.cur.session);
    }
    unsetenv(evo);
    for (int n:{256,2048}) {
        kunlun::smaller_plan_n68=n;
        assert(s.open()==K2RT_UNSUPPORTED && !s.cur.session);
        kunlun::smaller_plan_n68=0;
    }
    assert(launches==before68);
    setenv(evo,"0",1);
    assert(!s.dense.base.base.plan(&shape68,128,&plan68) && plan68.packed_weight_bytes);
    assert(!s.open());
    unsetenv(evo);
    r={}; // caller may release the role array after open
    assert(s.dense.base.base.unload(s.ctx,&s.owned[0])==K2RT_BUSY && s.owned[0]);
    {
        k2rt_dense_shape_v1 shape{2048,256,"external.weight"};
        const auto packed=kunlun::common_q4_size(shape.k,shape.n,shape.name);
        k2rt_model_q4_config opts{mock_pci,s.cfg.common_runtime,0,0};
        k2rt_model_q4_token other{};
        // The first acquisition was a 4 MiB root. Immediately after its
        // trailing guard, the mock arena holds the loaded Dense Q matrix.
        for (auto base:{s.base,s.base+s.size+512}) {
            k2rt_dense_span_v1 alias{base,packed,0,0,0};
            assert(s.model.attach(&shape,&opts,&alias,packed,nullptr,&other)==K2RT_ALREADY_OWNED);
            assert(!other.id);
        }
    }
    if(registered) {
        assert(s.model.upload(&s.token,s.raw.data(),s.raw.size())==K2RT_BUSY);
        assert(s.model.detach(&s.token)==K2RT_BUSY && s.token.id);
    }
    auto &c=s.cur;
    assert(!s.api.begin(s.ctx,&c,0,17));
    s.request(0);
    const auto stable=s.req;
    auto old=set_calls, flashed=flash_calls, turns=rotations;
    auto reject=[&]() {
        assert(s.project()!=0 && !s.progress.started);
        assert(set_calls==old && flash_calls==flashed && rotations==turns && !c.next_layer);
        s.req=stable;
    };
    for(const char *name:{"KUNLUN_W8_PERROW","KUNLUN_W8_PT","KUNLUN_W8_QUANT_SDNN","KUNLUN_V7_GEMV","KUNLUN_W8_PP"}) {
        setenv(name,"0",1); reject(); unsetenv(name);
    }
    setenv(evo,"2048x256x128:direct",1);
    reject();
    unsetenv(evo);
    kunlun::smaller_plan_n68=256;
    reject();
    kunlun::smaller_plan_n68=0;
    assert(s.api.layer(s.ctx,&c,&s.step,&s.res)==K2RT_INVALID);
    s.req.x=s.root; s.req.offset=0; reject();
    ++s.req.x.id; reject();
    ++s.req.step.layer; reject();
    ++s.req.step.model_epoch; reject();
    ++s.req.step.q.nb[1]; reject();
    s.req.step.k_new.offset=s.req.step.v_new.offset; reject();
    s.req.offset=UINT64_MAX; reject();
    std::thread worker([&] { assert(s.project()==K2RT_OWNER && !s.progress.started); });
    worker.join();
    s.check(); // layer zero writes both banks, transaction remains reversible
    assert(!s.api.cancel(s.ctx,&c) && !c.committed);
    for(unsigned rows:{1u,17u,64u,129u,129u,1u}) {
        assert(!s.api.begin(s.ctx,&c,c.committed,rows));
        for(unsigned layer=0;layer<2;++layer) { s.request(layer); s.check(); }
        assert(!s.api.commit(s.ctx,&c));
        if(rows==129 && c.committed>256) assert(!s.api.truncate(s.ctx,&c,17));
    }
    s.release();
}

void broken_gqa(unsigned arm) {
    Projected s(128);
    assert(!s.open());
    assert(!s.api.begin(s.ctx,&s.cur,0,1));
    s.request(0);
    fail_graph=arm==0;
    if(arm==1 || arm==2) bad_rotate=rotations+arm;
    if(arm==3 || arm==4) fail_set=set_calls+arm-2;
    if(arm==5) flash_fault=1;
    int rc=s.project();
    auto p=s.progress;
    assert(rc && p.started && !p.layer && !s.cur.next_layer);
    assert(p.dense==(arm?3u:0u) && p.rope==(arm==0?0u:std::min(2u,arm-1)));
    fail_graph=false; bad_rotate=fail_set=flash_fault=0;
    const auto old=set_calls, turn=rotations;
    assert(s.project()==K2RT_FAILED && !s.progress.started && s.api.cancel(s.ctx,&s.cur)!=0);
    assert(old==set_calls && turn==rotations);
    s.release(rc);
}

void reverse_alias() {
    Session s(512,K2RT_FLASH_F32,128);
    k2rt_model_q4_api_v1 model{};
    uint32_t written=0;
    k2rt_request request{1,0,0,0,sizeof(model)};
    assert(!k2rt_dense_model_q4_get_api(&request,&model,&written));
    k2rt_dense_shape_v1 shape{2048,256,"future.weight"};
    k2rt_model_q4_config cfg{mock_pci,s.cfg.common_runtime,0,0};
    const auto packed=kunlun::common_q4_size(shape.k,shape.n,shape.name);
    k2rt_dense_span_v1 alias{s.base+s.size+512,packed,0,0,0};
    k2rt_model_q4_token token{};
    assert(!model.attach(&shape,&cfg,&alias,packed,nullptr,&token));
    const auto before=copies;
    assert(s.api.open(s.ctx,&s.cfg,&s.cur)==K2RT_ALREADY_OWNED && !s.cur.session && before==copies);
    assert(!model.detach(&token));
    s.retire();
    s.close(K2RT_ALREADY_OWNED);
}

void compiler_projects() {
    unsigned actions=0;
    for(const auto &spec:gqa60_fixture::scenarios) {
        Projected s(spec.config.d);
        gqa60_fixture::Opening open{};
        assert(spec.scratch_bytes<=s.size && spec.config.layers==3);
        const k2rt_dense_weight *weights[]={s.owned[0],s.owned[1],s.owned[2]};
        assert(!gqa60_fixture::bind_open(spec,s.flash,s.g,s.ctx,s.cfg.common_runtime,22,weights,open));
        s.cfg=open.config;
        capacity=open.config.capacity;
        assert(!s.g.open(s.ctx,&open.config,open.layers,3,&s.cur));
        for(unsigned i=0;i<spec.batch_count;++i) {
            const auto &b=spec.batches[i];
            assert(!s.api.begin(s.ctx,&s.cur,b.position,b.rows));
            for(unsigned layer=0;layer<3;++layer) {
                assert(!gqa60_fixture::bind_project(b,open,s.dense,s.ctx,s.cur,s.root,s.req));
                assert(s.req.step.layer==layer);
                s.fill();
                s.check();
                assert(s.res.common_slices==b.query_slices && s.res.plan.key_blocks==b.key_blocks);
                ++actions;
            }
            assert(!s.api.commit(s.ctx,&s.cur));
        }
        s.release();
    }
    assert(actions==(K2RT_LONG59_V2?42u:30u));
    std::printf("PASS %u GQA compiler projections through native session\n",actions);
}

void test_projects() {
    observing=true;
    for(unsigned d:{64u,128u}) for(bool model:{false,true}) whole_gqa(d,model);
    for(unsigned arm=0;arm<6;++arm) broken_gqa(arm);
    reverse_alias();
    compiler_projects();
    observing=false;
    std::puts("PASS projected KV, model and Dense pins, two head geometries, six failure boundaries");
}
}
