// SPDX-License-Identifier: Apache-2.0
// Append to layer56's mock_test.cpp in a disposable copy. No SDK calls.
#include "k2rt_dense_group56.h"
namespace kunlun {
size_t common_q4_size(int k,int n){return common_q4_size(k,n,nullptr);}
bool CommonQ4Weight::v7_ready() const{return true;}
bool CommonQ4Weight::v7_super96() const{return false;}
bool CommonQ4Weight::v7_wave102() const{return false;}
bool CommonQ4Weight::v7_wave60() const{return false;}
bool CommonQ4Weight::pp_w8_ready() const{return false;}
bool CommonQ4Weight::pp_w4_ready() const{return false;}
const void *CommonQ4Weight::w8_scales_data() const{
    return static_cast<unsigned char*>(data())+info().payload_bytes;
}
struct CommonQ4ActivationLease::Impl{uint64_t gen=0;int m=0;const void* addr=nullptr;};
CommonQ4ActivationLease::CommonQ4ActivationLease():impl_(new Impl{}){}
CommonQ4ActivationLease::~CommonQ4ActivationLease(){delete impl_;}
void CommonQ4ActivationLease::reset(){*impl_={};}
bool CommonQ4ActivationLease::matches(int id,int k,int m,InputType t,uint64_t g) const{
    return !id && k==2048 && t==InputType::f32 && g && g==impl_->gen && m==impl_->m;
}
size_t CommonQ4ActivationLease::chunks()const{return !!impl_->gen;}
static int entries=0;
bool common_q4_first56(CommonQ4Workspace& s,int id,void* y,const CommonQ4Weight& w,
                       const void* x,int m,uint64_t g,CommonQ4ActivationLease& l){
    ++entries;
    common_q4_matmul(s,id,y,w,x,m,InputType::f32);
    *l.impl_={g,m,x};return true;
}
bool common_q4_duo56(CommonQ4Workspace& s,int id,void* y0,void* y1,
    const CommonQ4Weight& w0,const CommonQ4Weight& w1,
    const CommonQ4ActivationLease* l,const void* x,uint64_t g){
    ++entries;
    assert(!l || (l->matches(id,2048,1,InputType::f32,g)&&x==l->impl_->addr));
    common_q4_matmul(s,id,y0,w0,x,1,InputType::f32);
    common_q4_matmul(s,id,y1,w1,x,1,InputType::f32);
    return true;
}
}
int main(){
    base_tests();
    using namespace kunlun;
    selected=0;
    k2rt_dense_q4_api_v11 v{};
    k2rt_dense_group56_api g{};
    k2rt_request r{1,1,1,0,sizeof v};uint32_t written=0;
    assert(!k2rt_dense_q4_get_api(&r,&v,&written));
    r={1,0,0,0,sizeof g};assert(!k2rt_dense_group56_get_api(&r,&g,&written));
    const k2rt_dense_config_v1 config{0,0,mock_pci,0,0,0,0};
    k2rt_dense_q4* c=nullptr;
    assert(!v.open_device(&config,&c));
    external_bytes=64u<<20;
    assert(!posix_memalign(&external,256,external_bytes));
    {
        auto p=static_cast<unsigned char*>(external);
        auto span=[&](size_t off){return k2rt_dense_span_v1{uintptr_t(p),external_bytes,off,0,0};};
        auto weight=[&](CommonQ4Weight& w,int tag){
            auto i=w.info();
            std::vector<unsigned char> raw(size_t(i.k/32)*18*i.n,8+tag);
            w.upload(raw.data(),raw.size());
            return k2rt_dense_weight_ref_v1{nullptr,&w,span(static_cast<unsigned char*>(w.data())-p),
                w.generation(),&runtime_mutex()};
        };
        auto ptr=[&](size_t mb){return p+(mb<<20);};
        CommonQ4Weight a(0,2048,6144,ptr(1),common_q4_size(2048,6144),nullptr),
            b(0,2048,6144,ptr(9),common_q4_size(2048,6144),nullptr),
            q(0,2048,2048,ptr(17),common_q4_size(2048,2048),nullptr),
            k(0,2048,256,ptr(20),common_q4_size(2048,256),nullptr),
            t(0,2048,256,ptr(21),common_q4_size(2048,256),nullptr);
        CommonQ4ActivationLease lease;
        auto x=reinterpret_cast<float*>(ptr(22));
        auto y0=reinterpret_cast<float*>(ptr(27));
        auto y1=reinterpret_cast<float*>(ptr(40));
        for(int i=0;i<512;i++)x[i*2048]=i+1.f;
        k2rt_dense_group56 gu{K2RT_GROUP_GU56,1,6144,0,97,nullptr,span(22<<20),
                              {span(27<<20),span(40<<20)},{weight(a,1),weight(b,2)}};
        int reject=0;
        auto bad=[&](const auto& view,int rc){
            const int was=entries;
            assert(g.run(c,&view)==rc && entries==was);++reject;
        };
        std::thread foreign([&]{bad(gu,K2RT_OWNER);});foreign.join();
        for(int j=0;j<14;j++){
            auto z=gu;int rc=K2RT_INVALID;
            switch(j){
            case 0:z.w[0].generation++;rc=K2RT_OWNER;break;
            case 1:z.w[1].common_runtime=nullptr;rc=K2RT_OWNER;break;
            case 2:z.w[1].packed.offset+=256;rc=K2RT_OWNER;break;
            case 3:z.rows=2;rc=K2RT_UNSUPPORTED;break;
            case 4:z.x.pd=1;rc=K2RT_OWNER;break;
            case 5:z.x.offset+=4;break;
            case 6:z.y[1]=z.y[0];break;
            case 7:z.y[1]=z.w[1].packed;break;
            case 8:z.x=z.y[1];break;
            case 9:z.generation=0;break;
            case 10:z.y[0].bytes=UINT64_MAX;break;
            case 11:z.lease=&lease;break;
            case 12:z.y[0].offset=external_bytes-64;break;
            case 13:z.w[1]=z.w[0];break;
            }
            bad(z,rc);
        }
        assert(!g.run(c,&gu)&&y0[6143]==1.f&&y1[6143]==2.f);
        auto cap=gu;cap.lease=&lease;cap.op=K2RT_GROUP_CAPTURE56;cap.rows=512;
        bad(cap,K2RT_INVALID);cap.y[1]={};cap.w[1]={};
        assert(!g.run(c,&cap)&&y0[512*6144-1]==512.f);
        bad(cap,K2RT_INVALID);lease.reset();
        cap.w[0]=weight(q,3);cap.columns=2048;cap.rows=1;cap.generation=98;
        auto kv=gu;kv.op=K2RT_GROUP_KV56;kv.columns=256;kv.lease=&lease;
        kv.w[0]=weight(t,4);kv.w[1]=weight(k,5);
        bad(kv,K2RT_INVALID);assert(!g.run(c,&cap)&&y0[2047]==3.f);
        bad(kv,K2RT_INVALID);kv.generation=98;
        assert(!g.run(c,&kv)&&y0[255]==4.f&&y1[255]==5.f);lease.reset();
        k2rt_dense_stats_v1 stats{};
        assert(!v.base.stats(c,&stats)&&stats.submissions==6&&!stats.failed&&!stats.inputs&&
               !stats.weight_uploads&&!stats.readbacks&&!stats.arena_backings);
        fail_graph=true;
        assert(g.run(c,&gu)==K2RT_FAILED);fail_graph=false;
        bad(gu,K2RT_FAILED);
        assert(v.base.close(&c)==K2RT_FAILED&&!c);
        printf("GROUP56 mock-api grouped=4 projections=6 rejected=%d sticky_failure=1\n",reject);
    }
    free(external);external=nullptr;
}
