/* SPDX-License-Identifier: Apache-2.0 */
Pool hc46_pools[2]{};
struct HcLayer {
    std::array<std::array<Hc46View,HC46_COUNT>,2> hc;
    std::array<Shared46View,S46_COUNT> shared;
};
std::array<HcLayer,40> hc_layers{};
uint64_t hc46_handles[2][4]{}, shared46_handles[2][3]{};
unsigned hc46_bound_per_pd[2]{};
unsigned hc46_pool_count() const {return (hc46_pools[0].id!=0)+(hc46_pools[1].id!=0);}

void hc46_load() {
    const auto * enabled=std::getenv("K2RT46_HC_SHARED");
    if(!enabled || std::strcmp(enabled,"1")) return;
    for(unsigned pd=0;pd<2;++pd){
        const auto other=std::count_if(std::begin(pools),std::end(pools),
            [&](const Pool &p){return p.id && p.pd==pd;});
        check(other<32,"HC40 Native17 data slot cap");
        auto &p=hc46_pools[pd];
        p.pd=pd;
        p.size=hc46_plan::arena[pd]+hc46_plan::scratch;
        rc(k2rt_v04_alloc(s,pd,p.size,&p.id),"HC40 arena");
        rc(k2rt_v04_probe_aperture(s,pd,p.id,p.size,&p.base),"HC40 aperture");
        check(p.id && p.base && !(p.base%256) && p.size<(1ULL<<32) &&
              p.base<=(1ULL<<36)-p.size && (p.base&0xffffffffULL)+p.size<=(1ULL<<32),"HC40 address");
        for(const auto &prior:pools) if(prior.id && prior.pd==pd)
            check(prior.id!=p.id && (prior.base+prior.size<=p.base || p.base+p.size<=prior.base),"HC40 alias");
        std::fprintf(stderr,"K46 HC/shared arena pd=%u bytes=%llu\n",pd,U(p.size));
    }
    for(unsigned layer=0;layer<hc_layers.size();++layer) {
        const auto &plan=hc46_plan::layers[layer];
        const auto &pool=hc46_pools[plan.pd];
        auto &v=hc_layers[layer];
        auto constant=[&](auto &dst,const hc46_plan::Asset &a){
            check(a.offset%256==0 && a.offset>=256 && a.offset+a.bytes+256<=hc46_plan::arena[plan.pd],
                  "HC40 constant extent");
            dst={pool.id,a.offset,a.bytes};
            upload(plan.pd,{dst.id,dst.offset,dst.bytes},asset(a.file,a.bytes,a.sha));
        };
        for(unsigned role=0;role<2;++role)
            for(unsigned i=0;i<HC46_X;++i) constant(v.hc[role][i],plan.weight[role*4+i]);
        for(unsigned i=0;i<S46_X;++i) constant(v.shared[i],plan.weight[8+i]);
        for(unsigned i=HC46_X;i<HC46_COUNT;++i) {
            const auto &a=hc46_plan::hc_scratch[i-HC46_X];
            for(auto &b:v.hc) b[i]={pool.id,hc46_plan::arena[plan.pd]+a.offset,a.bytes};
        }
        for(unsigned i=S46_X;i<S46_COUNT;++i) {
            const auto &a=hc46_plan::shared_scratch[i-S46_X];
            v.shared[i]={pool.id,hc46_plan::arena[plan.pd]+a.offset,a.bytes};
        }
    }
}
void hc46_bind() {
    check(hc46_bound_per_pd[0]+hc46_bound_per_pd[1]==bound_count,"HC40 binding ledger");
    for(unsigned pd=0;pd<2;++pd) if(hc46_pools[pd].id){
        check(hc46_bound_per_pd[pd]+6<=hc46_plan::program_limit,"HC40 Native17 resident image cap");
        std::fprintf(stderr,"K46 HC40 bindings pd=%u base=%u final=%u cap=%u\n",pd,hc46_bound_per_pd[pd],
                     hc46_bound_per_pd[pd]+6,hc46_plan::program_limit);
        for(unsigned i=0;i<4;++i) hc46_handles[pd][i]=bind_image(pd,hc46_plan::image[i],i==1 || i==3);
        shared46_handles[pd][0]=bind_image(pd,hc46_plan::image[4],false);
        shared46_handles[pd][1]=hc46_handles[pd][1];
        shared46_handles[pd][2]=bind_image(pd,hc46_plan::image[5],false);
    }
}
int hc46_compute(unsigned layer,unsigned role) {
    const auto pd=hc46_plan::layers[layer].pd;
    auto &v=hc_layers[layer];
    if(role==2){
        Shared46Result report{};
        return k2rt46_shared_v1(s,pd,shared46_handles[pd],v.shared.data(),&report);
    }
    Hc46Result report{};
    return k2rt46_hc_v1(s,pd,hc46_handles[pd],v.hc[role].data(),&report);
}

int hc46_host(unsigned layer,unsigned role,const float *x,float *y) {
    if(!ready || layer>=hc_layers.size() || role>2 || !x || !y) return -1;
    const auto pd=hc46_plan::layers[layer].pd;
    if(!hc46_pools[pd].id) return -1;
    auto &v=hc_layers[layer];
    const auto finite=[](float v){return std::isfinite(v);};
    const auto upload_x=[&](const auto &v){
        check(std::all_of(x,x+v.bytes/4,[](float z){return std::isfinite(z) && std::abs(z)<=4096.0f;}),
              "HC/shared input domain");
        rc(k2rt_v04_upload(s,pd,v.id,v.offset,x,v.bytes),"HC/shared X");
        return v.bytes;
    };
    const auto download_y=[&](const auto &v,float *out){
        rc(k2rt_v04_download(s,pd,v.id,v.offset,out,v.bytes),"HC/shared Y");
        return v.bytes;
    };
    try {
        k2rt_v04_report before{},after{};
        rc(k2rt_v04_report_state(s,&before),"HC/shared before");
        check(idle(before,3),"HC/shared busy");
        const auto sent=role==2?upload_x(v.shared[S46_X]):upload_x(v.hc[role][HC46_X]);
        const auto started=ns();
        rc(hc46_compute(layer,role),"HC/shared command");
        std::array<float,2064> out{};
        uint64_t received=role==2?download_y(v.shared[S46_Y],out.data()):
             download_y(v.hc[role][HC46_Y],out.data())+
             download_y(v.hc[role][HC46_INJECT],out.data()+2048);
        const unsigned n=role==2?2048:2064;
        check(std::all_of(out.begin(),out.begin()+n,finite) &&
              std::all_of(out.begin()+2052,out.end(),[](float z){return z==0;}),"HC/shared output domain");
        rc(k2rt_v04_report_state(s,&after),"HC/shared after");
        check(idle(after,3) && after.launches==before.launches+6 &&
            after.launch_attempts==before.launch_attempts+6 && after.waits==before.waits+1 &&
            after.h2d_bytes==before.h2d_bytes+sent && after.d2h_bytes==before.d2h_bytes+received &&
            after.allocations==before.allocations && after.releases==before.releases &&
            after.bindings==before.bindings && after.copy_bytes==before.copy_bytes &&
            after.code_h2d_bytes==before.code_h2d_bytes && after.code_d2h_bytes==before.code_d2h_bytes,
            "HC/shared owner counters");
        expected_launches+=6; ++expected_waits;
        expected_h2d+=sent; expected_d2h+=received;
        hot_h2d[pd]+=sent; hot_d2h[pd]+=received;
        std::copy_n(out.data(),n,y);
        std::fprintf(stderr,"K46 HC/shared layer=%u role=%u pd=%u ns=%llu h2d=%llu d2h=%llu\n",
            layer,role,pd,U(ns()-started),U(sent),U(received));
        return 0;
    } catch(...) {
        ready=false;
        throw;
    }
}
