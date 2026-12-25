// SPDX-License-Identifier: Apache-2.0
#include "k2rt_block.h"
namespace {
unsigned ew_calls=0, fault_ew=0;
bool fault_glu=false;
bool stack_observer=false;
std::vector<unsigned> glu_rows;
}
namespace kunlun {
void elementwise(Kernel &,int pd,void *y,const void *a,const void *b,int n,int w,int bn,
                 ElementwiseOp op,float scale) {
    assert(!pd && w==2048 && n%w==0 && a!=y && b!=y);
    assert(within(y,4*n) && within(a,4*n) && within(b,4*bn));
    if (++ew_calls==fault_ew) throw std::runtime_error("injected elementwise failure");
    auto *out=static_cast<float*>(y);
    auto *in=static_cast<const float*>(a);
    auto *rhs=static_cast<const float*>(b);
    if (op==ElementwiseOp::rms_norm) {
        assert(a==b && n==bn && scale>0);
        for (int off=0;off<n;off+=w) {
            double ss=0;
            for (int i=0;i<w;++i) ss+=double(in[off+i])*in[off+i];
            double denom=std::sqrt(ss/w+scale);
            for (int i=0;i<w;++i) out[off+i]=float(in[off+i]/denom);
        }
    } else if (op==ElementwiseOp::multiply) {
        assert(bn==w);
        for (int i=0;i<n;++i) out[i]=in[i]*rhs[i%w];
    } else if (op==ElementwiseOp::scale) {
        assert(a==b && n==bn);
        for (int i=0;i<n;++i) out[i]=in[i]*scale;
    } else {
        assert(op==ElementwiseOp::add && n==bn);
        for (int i=0;i<n;++i) out[i]=in[i]+rhs[i];
    }
}
bool swiglu(Kernel &,int pd,void *y,size_t yb,const void *gate,size_t gb,
            const void *up,size_t ub,const SwiGLULayout &p) {
    assert(!pd && p.type==InputType::f32 && p.rows>0 && p.width>0 && y!=gate && y!=up && gate!=up);
    assert(p.gate_stride==4*p.width && p.output_stride==p.gate_stride && p.up_stride==p.gate_stride);
    assert(yb==size_t(p.rows)*p.gate_stride && yb==gb && gb==ub);
    assert(within(y,yb) && within(gate,gb) && within(up,ub));
    glu_rows.push_back(p.rows);
    for (size_t i=0;i<yb/4;++i) {
        float g=static_cast<const float*>(gate)[i],u=static_cast<const float*>(up)[i];
        assert(g==2.f+plane_index && u==2*g);
        static_cast<float*>(y)[i]=g/(1.f+std::exp(-g))*u;
    }
    if (stack_observer) ++plane_index;
    return !fault_glu;
}
}
namespace {
struct Block : Projected {
    k2rt_block_api_v1 block{};
    k2rt_block_plan_v1 plan{};
    k2rt_block_layer_v1 l[2]{};
    k2rt_dense_weight *more[4]{};
    k2rt_dense_root_v1 scratch{};
    k2rt_block_progress_v1 done{};
    float norms[4][2048]{};
    bool scaled;
    explicit Block(unsigned dim,bool scale=false) : Projected(dim,true,56u<<20),scaled(scale) {
        k2rt_request v{1,0,0,0,sizeof(block)};
        uint32_t written=0;
        assert(!k2rt_block_get_api(&v,&block,&written) && written==sizeof(block));
        const unsigned f=dim==64?5632:6144;
        const char *names[]={"o.weight","gate.weight","up.weight","down.weight"};
        k2rt_gqa_weight_v1 *slots[]={&l[0].o,&l[0].gate,&l[0].up,&l[0].down};
        for (unsigned i=0;i<4;++i) {
            k2rt_dense_shape_v1 shape{i==3?f:2048u,(i==0 || i==3)?2048u:f,names[i]};
            std::vector<unsigned char> data(size_t(shape.n)*shape.k/32*18);
            for (size_t j=0;j<data.size();j+=18) { data[j+1]=0x3c; data[j+2]=i==2?10:9; }
            assert(!dense.base.base.load(ctx,&shape,data.data(),data.size(),&more[i]));
            assert(!g.loaded(ctx,more[i],slots[i]));
        }
        l[1]=l[0];
        for(unsigned i=0;i<2;++i) {
            std::fill_n(norms[2*i],2048,1.f+i);
            std::fill_n(norms[2*i+1],2048,2.f+i);
            l[i].attention=role[i];
            l[i].attention.rope.freq_base=dim==64?10000.f:5000000.f;
            l[i].attn_norm=norms[2*i]; l[i].ffn_norm=norms[2*i+1];
            l[i].norm_width=2048; l[i].ffn_width=f;
            l[i].attn_eps=l[i].ffn_eps=dim==64?1e-5f:1e-6f;
            if (scale) { l[i].attn_residual=0.25f; l[i].ffn_residual=2.f; }
        }
        assert(!block.plan(&cfg,l,2,&plan));
        assert(plan.private_bytes==plan.kv.root_bytes+32768);
        const uint64_t extra=stack_observer?2*plan.h:0;
        assert(!dense.root_acquire(ctx,plan.scratch_bytes+512+extra,0,&scratch));
    }
    int start() {return block.open(ctx,&cfg,l,2,&cur);}
    void init() {
        assert(!start());
        assert(dense.base.base.unload(ctx,&more[0])==K2RT_BUSY);
        for (auto &v:norms) std::fill_n(v,2048,-77.f);
        l[0]={}; l[1]={};
        k2rt_kv_stats_v1 stats{};
        assert(!api.stats(ctx,&cur,&stats) && stats.cold_bytes==plan.private_bytes);
    }
    k2rt_block_request_v1 bind(unsigned i,unsigned pick) {
        plane_index=i;
        where=cur.committed;
        for (unsigned j=0;j<cur.pending;++j) {
            expected[i][0][where+j]=half_marker(activation(j));
            expected[i][1][where+j]=half_marker(4*activation(j));
        }
        return {sizeof(k2rt_block_request_v1),i,where,cur.pending,pick,0,cfg.model_epoch,
                {root,i?2u<<20:0},{scratch,256},{root,i?0:2u<<20}};
    }
    int run(const k2rt_block_request_v1 &r) {return block.run(ctx,&cur,&r,&done);}
    void finish_block(int error=K2RT_OK) {
        assert(!api.close(ctx,&cur));
        if (!error) {
            for(auto &w:more) assert(!dense.base.base.unload(ctx,&w));
            for(auto &w:owned) if(w) assert(!dense.base.base.unload(ctx,&w));
        }
        assert(!model.detach(&token));
        std::free(external); external=nullptr; external_bytes=0;
        assert(!dense.root_retire(ctx,&scratch));
        assert(!dense.root_retire(ctx,&x));
        retire(); close(error);
    }
};

static void block_sequence(unsigned dim,bool scaling) {
    Block s(dim,scaling);
    auto &c=s.cur;
    const auto saved=s.l[1];
    for (int route:{1,2,3}) {
        kunlun::wave_fault=route;
        assert(s.start()==K2RT_UNSUPPORTED && !c.session);
    }
    kunlun::wave_fault=0;
    for (const char *name:{"KUNLUN_W8_SCRATCH_MB","KUNLUN_W8_SCRATCH_HBM","KUNLUN_FLASH_KV"}) {
        setenv(name,"12",1);
        assert(s.start()==K2RT_UNSUPPORTED && !c.session);
        unsetenv(name);
    }
    ++s.l[1].down.generation;
    assert(s.start()==K2RT_OWNER && !c.session);
    s.l[1]=saved; s.l[1].ffn_norm=nullptr;
    assert(s.start()==K2RT_INVALID && !c.session);
    s.l[1]=saved; s.norms[3][2047]=std::numeric_limits<float>::quiet_NaN();
    assert(s.start()==K2RT_INVALID && !c.session);
    s.norms[3][2047]=3;
    s.l[1].o=s.l[1].attention.weight[0];
    assert(s.start()==K2RT_INVALID && !c.session);
    s.l[1]=saved;
    s.init();
    unsigned batches=0;
    for(unsigned m:{1u,17u,64u,129u,129u,64u,129u,17u}) {
        if (c.committed+m>capacity) assert(!s.api.truncate(s.ctx,&c,17));
        assert(!s.api.begin(s.ctx,&c,c.committed,m));
        for (unsigned r=0;r<m;++r)
            std::fill_n(reinterpret_cast<float*>(s.base)+2048*r,2048,128.f+float(c.committed+r));
        for (unsigned layer=0;layer<2;++layer) {
            unsigned pick=layer && (batches%2==1 || batches==6);
            const unsigned n=pick?1:m;
            const auto req=s.bind(layer,pick);
            const auto before=ew_calls;
            if (!layer && batches==0) {
                auto reject=[&](k2rt_block_request_v1 r) {
                    assert(s.run(r)!=0 && !s.done.started && !c.next_layer && ew_calls==before);
                };
                auto bad=req; bad.selection=1; reject(bad);
                bad=req; bad.x=bad.y; reject(bad);
                bad=req; bad.y=bad.scratch; reject(bad);
                bad=req; bad.x=bad.scratch; reject(bad);
                bad=req; ++bad.scratch.root.id; reject(bad);
                bad=req; ++bad.scratch.offset; reject(bad);
                bad=req; ++bad.position; reject(bad);
                bad=req; ++bad.layer; reject(bad);
                bad=req; ++bad.model_epoch; reject(bad);
                setenv("KUNLUN_XDNN_SWIGLU","0",1); reject(req); unsetenv("KUNLUN_XDNN_SWIGLU");
                s.request(0);
                assert(s.project()==K2RT_INVALID && !s.progress.started);
                assert(s.api.layer(s.ctx,&c,&s.step,&s.res)==K2RT_INVALID);
                s.bind(0,pick);
                std::fill_n(reinterpret_cast<float*>(s.base),2048,128.f);
            }
            projected_rows={-1}; glu_rows.clear();
            assert(!s.run(req));
            assert(s.done.complete && s.done.norms==2 && s.done.projections==7 && s.done.residuals==2);
            assert(s.done.swiglu && s.done.output_rows==n && s.done.attention.dense==3);
            assert(s.done.attention.rope==2 && s.done.attention.layer && s.done.flash.plan.query_rows==m);
            assert(c.next_layer==layer+1 && c.pending==m && ew_calls-before==(scaling?8u:6u));
            assert((projected_rows==std::vector<int>{-1,int(m),int(m),int(m),int(m),int(n),int(n),int(n)}));
            assert(glu_rows==std::vector<unsigned>{n});
            for (unsigned r=0;r<n;++r) {
                const auto *out=reinterpret_cast<const float*>(s.base+req.y.offset)+r*2048;
                float value=128.f+float(c.committed+(m-n)+r);
                for (unsigned i=0;i<=layer;++i) {
                    float g=2.f+i;
                    value+=float(half_marker(4.f*(i+1)))*(scaling?0.25f:1.f);
                    value+=(g/(1.f+std::exp(-g))*(2*g))*(scaling?2.f:1.f);
                }
                for (unsigned j=0;j<2048;++j) assert(out[j]==value);
            }
        }
        assert(!s.api.commit(s.ctx,&c));
        if (batches==6) assert(!s.api.truncate(s.ctx,&c,17));
        ++batches;
    }
    s.finish_block();
}

static void broken_block(unsigned failure) {
    Block s(128,true);
    s.init();
    assert(!s.api.begin(s.ctx,&s.cur,0,1));
    auto req=s.bind(0,0);
    std::fill_n(reinterpret_cast<float*>(s.base),2048,128.f);
    projected_rows={-1};
    if (failure<=7) fail_projection=failure;
    else if (failure<=15) fault_ew=ew_calls+failure-7;
    else fault_glu=true;
    const int rc=s.run(req);
    assert(rc && s.done.started && !s.done.complete && s.cur.committed==0);
    fail_projection=fault_ew=0;
    fault_glu=false;
    auto calls=ew_calls;
    assert(s.run(req)==K2RT_FAILED && !s.done.started && ew_calls==calls);
    assert(s.api.commit(s.ctx,&s.cur)==K2RT_FAILED && s.api.cancel(s.ctx,&s.cur)==K2RT_FAILED);
    k2rt_kv_stats_v1 stats{};
    assert(!s.api.stats(s.ctx,&s.cur,&stats) && stats.first_error==rc && !stats.committed_batches);
    s.finish_block(rc);
}

static void test_blocks() {
    block_observer=observing=true;
    for (unsigned d:{64u,128u}) for(bool scale:{false,true}) block_sequence(d,scale);
    for (unsigned i=1;i<=16;++i) broken_block(i);
    projected_rows.clear();
    block_observer=observing=false;
    std::puts("PASS Block.run 64 layer calls, scratch reuse, last-row selection and 16 injected failures");
}
}
