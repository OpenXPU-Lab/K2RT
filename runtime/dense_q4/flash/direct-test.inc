// SPDX-License-Identifier: Apache-2.0
// Included after the original CPU Dense mock. Only the Flash math is a stub.
#include <array>
#include <new>

namespace {
unsigned flash_calls=0, flash_kernel_destroyed=0, flash_kernel_live=0;
int flash_fault=0;
}

namespace kunlun {
struct Kernel::Impl { FlashStatistics stats{}; };
Kernel::Kernel() : impl_(new Impl) { ++flash_kernel_live; }
Kernel::~Kernel() {
    assert(!flash_pending && allocation && controls==1);
    delete impl_;
    --flash_kernel_live;
    ++flash_kernel_destroyed;
}
FlashStatistics flash_statistics(const Kernel &kernel) { return kernel.impl_->stats; }
const char *tensor4_reason(const Tensor4Layout &t) {
    const int word=t.type==InputType::f16?2:4;
    if (t.nb[0]!=word) return "inner stride";
    int axes[]={0,1,2,3};
    std::sort(axes,axes+4,[&](int a,int b) { return t.nb[a]<t.nb[b]; });
    uint64_t end=word;
    for (int i : axes) if (t.ne[i]>1) {
        if (uint64_t(t.nb[i])<end) return "overlap";
        end+=uint64_t(t.ne[i]-1)*t.nb[i];
    }
    return "";
}
const char *flash_attention_reason(const Flash4Layout &f) {
    return f.has_mask && f.q.ne[1]==f.y.ne[2] && f.k.ne[1]==f.v.ne[1] &&
           f.k.ne[1]==f.mask.ne[0] && f.q.ne[1]==f.mask.ne[1] ? "" : "shape";
}
bool flash_attention(Kernel &kernel,int pd,void *y,size_t yb,const void *q,size_t qb,
                     const void *k,size_t kb,const void *v,size_t vb,const void *mask,size_t mb,const Flash4Layout &f) {
    assert(pd==0 && selected==0 && within(y,yb) && within(q,qb) && within(k,kb) && within(v,vb) && within(mask,mb));
    assert(f.mask.nb[1]==576 && f.q.nb[1]==8192 && f.q.ne[1]==17);
    ++flash_calls;
    std::fill_n(static_cast<float *>(y),yb/4,3.0f);
    if (flash_fault==1) {
        flash_pending=true;
        return false;
    }
    if (flash_fault==2) throw std::bad_alloc();
    auto &s=kernel.impl_->stats;
    if (flash_fault!=3) ++s.calls;
    s.block=256; s.query_tile=128; s.hbm_workspace_bytes=4096; s.l3_workspace_bytes=8192;
    return true;
}
}

namespace {
struct Harness {
    k2rt_flash_api_v1 flash{};
    k2rt_dense_q4_api_v12 dense{};
    k2rt_dense_q4 *ctx=nullptr;
    k2rt_dense_root_v1 root{};
    k2rt_flash_desc_v1 desc{};
    uint64_t base=0;
    static constexpr uint64_t usable=2<<20;
    static constexpr uint32_t m=17;

    Harness() {
        uint32_t bytes=0;
        const k2rt_request r{1,0,0,0,sizeof(flash)}, d{1,2,2,0,sizeof(dense)};
        assert(k2rt_flash_get_api(&r,&flash,&bytes)==K2RT_OK && bytes==sizeof(flash) && flash.minor==0);
        assert(k2rt_dense_q4_get_api(&d,&dense,&bytes)==K2RT_OK && bytes==sizeof(dense) && dense.base.base.minor==2);
    }

    void open(bool rooted=true) {
        uint64_t capacity=0;
        if (rooted) assert(dense.root_plan(usable,&capacity)==K2RT_OK);
        const k2rt_dense_config_v1 cfg{0,0,mock_pci,0,capacity,0,0};
        assert(dense.base.open_device(&cfg,&ctx)==K2RT_OK && ctx);
    }

    void view(unsigned i,uint64_t offset,uint32_t type,std::array<uint32_t,4> ne,std::array<uint32_t,4> nb) {
        auto &v=desc.views[i];
        v={};
        v.offset=offset; v.dtype=type; v.storage=K2RT_FLASH_MANAGED; v.root=root;
        v.span_bytes=type==K2RT_FLASH_F16?2:4;
        for (unsigned j=0;j<4;++j) { v.ne[j]=ne[j]; v.nb[j]=nb[j]; v.span_bytes+=uint64_t(ne[j]-1)*nb[j]; }
    }

    void lease() {
        assert(dense.root_acquire(ctx,usable,0,&root)==K2RT_OK);
        k2rt_dense_span_v1 span{};
        assert(dense.root_view(ctx,&root,0,usable,&span)==K2RT_OK);
        base=span.base;
        std::memset(reinterpret_cast<void *>(base),0,usable);
        desc={}; desc.bytes=sizeof(desc); desc.contract=K2RT_FLASH_ROW58;
        desc.common_runtime=&kunlun::runtime_mutex(); desc.scale=1.0f;
        assert(flash.context(ctx,desc.common_runtime,&desc.generation)==K2RT_OK);
        view(0,256,K2RT_FLASH_F32,{128,m,16,1},{4,8192,512,8192*m});
        view(1,1u<<18,K2RT_FLASH_F16,{128,256,2,1},{2,512,256,131072});
        view(2,1u<<19,K2RT_FLASH_F16,{128,256,2,1},{2,512,256,131072});
        view(3,3u<<18,K2RT_FLASH_F16,{256,m,1,1},{2,576,576*m,576*m});
        view(4,7u<<17,K2RT_FLASH_F32,{128,16,m,1},{4,512,8192,8192*m});
    }

    void retire() {
        assert(dense.root_retire(ctx,&root)==K2RT_OK && !root.owner && !root.id);
    }

    void close(int expected) {
        assert(dense.base.base.close(&ctx)==expected && !ctx && !allocation && !controls);
    }
};

void env59() {
    for (const auto *key : {"K2RT_KL1_FLASH_NATIVE","K2RT_KL1_ROW58","KUNLUN_LARGE_PP"}) setenv(key,"1",1);
    for (const auto *key : {"K2RT_KL1_KV57","K2RT_KL1_KV57_WHOLE","KUNLUN_M1_FAST","KUNLUN_PP_FAST",
                            "KUNLUN_FLASH_KV_DMA","KUNLUN_FLASH_KV_MAX","KUNLUN_FLASH_DECODING",
                            "KUNLUN_FLASH_PIPELINE","KUNLUN_FLASH_TG_GROUP"}) setenv(key,"0",1);
    unsetenv("KUNLUN_FLASH_DECODING_PROFILE"); unsetenv("KUNLUN_FLASH_TRACE");
    setenv("KUNLUN_FLASH_BLOCK","512",1); setenv("KUNLUN_FLASH_QUERY_TILE","128",1);
    setenv("KUNLUN_FLASH_KQ","reuse1024",1); setenv("KUNLUN_FLASH_PV","narrow",1);
    setenv("KUNLUN_FLASH_ONLINE","ordered",1);
}

int external_calls=0;
k2rt_status external_check(const void*, const k2rt_flash_external_v1*) { ++external_calls; return K2RT_OK; }

void test_lifecycle() {
    Harness t;
    const auto *runtime=&kunlun::runtime_mutex();
    uint64_t generation=0;
    t.open(false);
    assert(t.flash.context(t.ctx,runtime,&generation)==K2RT_OWNER && !generation);
    t.close(K2RT_OK);
    bad_alloc_once=true;
    uint64_t cap=0;
    assert(t.dense.root_plan(Harness::usable,&cap)==K2RT_OK);
    const k2rt_dense_config_v1 cfg{0,0,mock_pci,0,cap,0,0};
    assert(t.dense.base.open_device(&cfg,&t.ctx)==K2RT_BACKEND && t.ctx);
    assert(t.flash.context(t.ctx,runtime,&generation)==K2RT_OWNER && !generation);
    t.close(K2RT_BACKEND);

    t.open(); t.lease();
    const auto *ctx=t.ctx;
    k2rt_flash_plan_v1 p{};
    unsetenv("K2RT_KL1_FLASH_NATIVE");
    assert(t.flash.probe(t.ctx,&t.desc,&p)==K2RT_UNSUPPORTED);
    assert(!flash_calls && !flash_kernel_live);
    setenv("K2RT_KL1_FLASH_NATIVE","1",1);
    assert(t.flash.context(t.ctx,nullptr,&generation)==K2RT_OWNER);
    assert(t.flash.probe(t.ctx,&t.desc,&p)==K2RT_OK && p.managed_views==5 && p.query_rows==17 &&
           p.query_slices==1 && p.key_blocks==1 && p.block==256 && p.row_kernel_launches_expected==7 &&
           p.q_copies_expected==1 && p.q_cast_calls_expected==1);
    std::thread wrong_thread([&] { assert(t.flash.probe(t.ctx,&t.desc,&p)==K2RT_OWNER); }); wrong_thread.join();
    selected=1; assert(t.flash.probe(t.ctx,&t.desc,&p)==K2RT_OWNER); selected=0;
    auto bad=t.desc; ++bad.generation;
    assert(t.flash.probe(t.ctx,&bad,&p)==K2RT_OWNER);
    bad=t.desc; bad.views[4].offset=t.desc.views[0].offset;
    assert(t.flash.probe(t.ctx,&bad,&p)==K2RT_INVALID);
    bad=t.desc; --bad.views[3].span_bytes;
    assert(t.flash.probe(t.ctx,&bad,&p)==K2RT_INVALID);
    bad=t.desc; ++bad.views[0].offset;
    assert(t.flash.probe(t.ctx,&bad,&p)==K2RT_INVALID);
    bad=t.desc; bad.views[4].offset=Harness::usable;
    assert(t.flash.probe(t.ctx,&bad,&p)==K2RT_INVALID);
    bad=t.desc; bad.views[1].storage=K2RT_FLASH_BORROWED; bad.views[1].root={};
    bad.views[1].external={t.base,Harness::usable,10,0,0};
    bad.borrow_owner=&t; bad.validate_external=external_check;
    assert(t.flash.probe(t.ctx,&bad,&p)==K2RT_OWNER && !external_calls);
    assert(t.dense.base.base.close(&t.ctx)==K2RT_BUSY && t.ctx==ctx && !flash_calls);

    const auto stale=t.desc;
    const auto old_base=t.base;
    t.retire(); assert(t.dense.root_fence(t.ctx)==K2RT_OK);
    t.lease(); assert(t.base==old_base && t.desc.views[0].root.id!=stale.views[0].root.id);
    assert(t.flash.probe(t.ctx,&stale,&p)==K2RT_INVALID);
    k2rt_flash_result_v1 result{};
    const auto copies_before=copies;
    const auto waits_before=waiting;
    assert(t.flash.run(t.ctx,&t.desc,&result)==K2RT_OK && result.common_slices==1 && flash_calls==1 && flash_kernel_live==1);
    assert(copies==copies_before && waiting==waits_before && controls==1);
    const auto offset=t.desc.views[4].offset;
    const auto *y=reinterpret_cast<const float *>(t.base+offset);
    assert(std::all_of(y,y+t.desc.views[4].span_bytes/4,[](float x){return x==3.0f;}));
    assert(reinterpret_cast<const uint8_t *>(y)[-1]==0);
    assert(t.dense.root_check(t.ctx,&t.root)==K2RT_OK);
    t.retire();

    // The initial Dense fence succeeds, then the second arena-close fence fails.
    // The remaining handle is cleanup-only and no Flash call can be retried.
    waits_until_error=2;
    assert(t.dense.base.base.close(&t.ctx)==K2RT_BACKEND && t.ctx==ctx && allocation && controls==1);
    assert(!flash_kernel_live && flash_kernel_destroyed==1);
    k2rt_flash_stats_v1 stat{};
    assert(t.flash.stats(t.ctx,runtime,t.desc.generation,&stat)==K2RT_OWNER);
    assert(t.flash.probe(t.ctx,&t.desc,&p)==K2RT_OWNER && flash_calls==1);
    k2rt_dense_root_stats_v1 roots{};
    assert(t.dense.root_stats(t.ctx,&roots)==K2RT_OK && !roots.live_roots && !roots.arena_retired_bytes);
    t.close(K2RT_BACKEND);

    auto *old=const_cast<k2rt_dense_q4 *>(ctx);
    assert(t.flash.stats(old,runtime,stale.generation,&stat)==K2RT_OWNER);
    t.open(); t.lease();
    assert(t.desc.generation>stale.generation);
    assert(t.flash.stats(t.ctx,runtime,stale.generation,&stat)==K2RT_OWNER);
    assert(t.flash.stats(t.ctx,runtime,t.desc.generation,&stat)==K2RT_OK && !stat.attempted);
    t.retire(); t.close(K2RT_OK);
}

void test_sticky() {
    for (const int injected : {1,2,3}) {
        Harness t; t.open(); t.lease();
        const auto before=flash_calls, destroyed=flash_kernel_destroyed;
        k2rt_flash_result_v1 out{};
        flash_fault=injected;
        const int expected=injected==1?K2RT_BACKEND:injected==2?K2RT_NOMEM:K2RT_FAILED;
        assert(t.flash.run(t.ctx,&t.desc,&out)==expected && flash_calls==before+1 && flash_kernel_live==1);
        flash_fault=0;
        assert(t.flash.run(t.ctx,&t.desc,&out)==K2RT_FAILED && flash_calls==before+1);
        k2rt_flash_stats_v1 s{};
        assert(t.flash.stats(t.ctx,t.desc.common_runtime,t.desc.generation,&s)==K2RT_OK &&
               s.attempted==1 && !s.completed && s.failed==1 && s.first_error==expected);
        t.retire();
        bad_wait=true;
        assert(t.dense.base.base.close(&t.ctx)==K2RT_BACKEND && t.ctx && flash_kernel_live==1 && flash_kernel_destroyed==destroyed);
        assert(t.flash.run(t.ctx,&t.desc,&out)==K2RT_FAILED && flash_calls==before+1);
        bad_wait=false;
        t.close(K2RT_BACKEND);
        assert(!flash_kernel_live && flash_kernel_destroyed==destroyed+1);
    }
}
}

extern "C" int sealed_flash_c_probe();

int main() {
    assert(sealed_flash_c_probe()==0);
    dense_contract_test();
    env59();
    test_lifecycle();
    test_sticky();
    std::puts("PASS direct Flash 1.0 on real Dense/Rust roots, owner and reuse, failed open, both fences, three partial failures and no retry");
}
