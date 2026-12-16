/* SPDX-License-Identifier: Apache-2.0 */
static constexpr unsigned hc_rows_tile=8, hc_rows_limit=4096;
static constexpr uint64_t hc_rows_x=hc_rows_tile*32768ULL;
static constexpr uint64_t hc_rows_y=hc_rows_tile*8192ULL;
static constexpr uint64_t hc_rows_i=hc_rows_tile*256ULL;
static constexpr uint64_t hc_rows_extra=hc_rows_x+hc_rows_y+hc_rows_i;
bool hc_rows_enabled=false;

struct HcRowsCommand {
    uint64_t kernel;
    unsigned count;
    std::array<k2rt_v04_arg,7> args;
};
using HcRowsChain=std::array<HcRowsCommand,6>;

HcRowsChain hc_rows_chain(unsigned layer,unsigned role,unsigned row) {
    const auto pd=hc46_plan::layers[layer].pd;
    const auto &p=hc46_pools[pd];
    const auto &v=hc_layers[layer];
    const auto base=p.size-hc_rows_extra;
    auto arg=[](const auto &a) {return k2rt_v04_arg{a.id,a.offset,a.bytes,K2RT_V04_PTR,0};};
    auto scalar=[](unsigned n) {return k2rt_v04_arg{n,0,0,K2RT_V04_U32,0};};
    auto span=[&](uint64_t at,uint64_t n) {return arg(View{p.id,base+at,n});};
    const auto y=span(hc_rows_x+row*8192ULL,8192);
    if(role==2) {
        const auto &k=shared46_handles[pd];
        const auto x=span(row*8192ULL,8192);
        auto a=[&](unsigned i){return arg(v.shared[i]);};
        return {{
            {k[0],4,{x,a(S46_QGU),a(S46_ASGU),scalar(2048)}},
            {k[1],7,{a(S46_GU),a(S46_WGU),a(S46_QGU),scalar(2048),scalar(1024),a(S46_DGU),a(S46_ASGU)}},
            {k[2],5,{a(S46_GU),x,a(S46_GATE),a(S46_H),scalar(0)}},
            {k[0],4,{a(S46_H),a(S46_QDOWN),a(S46_ASDOWN),scalar(512)}},
            {k[1],7,{a(S46_DOWN),a(S46_WDOWN),a(S46_QDOWN),scalar(512),scalar(2048),a(S46_DDOWN),a(S46_ASDOWN)}},
            {k[2],5,{a(S46_DOWN),x,a(S46_GATE),y,scalar(1)}}
        }};
    }
    const auto &k=hc46_handles[pd];
    const auto x=span(row*32768ULL,32768);
    const auto i=span(hc_rows_x+hc_rows_y+row*256ULL,64);
    auto a=[&](unsigned n){return arg(v.hc[role][n]);};
    return {{
        {k[0],4,{x,a(HC46_QHD),a(HC46_ASHD),scalar(8192)}},
        {k[3],7,{a(HC46_HD),a(HC46_WHD),a(HC46_QHD),scalar(8192),scalar(288),a(HC46_DHD),a(HC46_ASHD)}},
        {k[2],5,{a(HC46_HD),x,i,a(HC46_LO),scalar(0)}},
        {k[0],4,{a(HC46_LO),a(HC46_QHU),a(HC46_ASHU),scalar(256)}},
        {k[1],7,{a(HC46_HU),a(HC46_WHU),a(HC46_QHU),scalar(256),scalar(8192),a(HC46_DHU),a(HC46_ASHU)}},
        {k[2],5,{a(HC46_HU),x,i,y,scalar(1)}}
    }};
}

int hc_rows_run(unsigned layer,unsigned role,unsigned rows,const float *x,float *out) {
    if(!ready || !hc_rows_enabled || layer>=hc_layers.size() || role>2 ||
       rows<2 || rows>hc_rows_limit || !x || !out) return -1;
    const unsigned pd=hc46_plan::layers[layer].pd;
    const auto &p=hc46_pools[pd];
    if(!p.id || p.size<hc_rows_extra) return -1;
    const auto base=p.size-hc_rows_extra;
    const unsigned width=role==2?2048:8192;
    const unsigned inject=role==2?0:64;
    const unsigned output=rows*(2048+inject);
    const auto xb=rows*uint64_t(width)*sizeof(float), yb=output*uint64_t(sizeof(float));
    const auto xp=reinterpret_cast<uintptr_t>(x),yp=reinterpret_cast<uintptr_t>(out);
    if(xb>UINTPTR_MAX-xp || yb>UINTPTR_MAX-yp || (xp<yp ? xb>yp-xp : yb>xp-yp)) return -1;
    try {
        auto finite=[](float z){return std::isfinite(z);};
        check(std::all_of(x,x+rows*width,[](float z){return std::isfinite(z) && std::abs(z)<=4096.0f;}),
              "HC rows input domain");
        std::vector<float> y(output);
        k2rt_v04_report before{},after{};
        rc(k2rt_v04_report_state(s,&before),"HC rows before");
        check(idle(before,3),"HC rows owner busy");
        const auto started=ns();
        unsigned chunks=0;
        for(unsigned first=0;first<rows;first+=hc_rows_tile){
            const unsigned n=std::min(hc_rows_tile,rows-first);
            std::array<HcRowsCommand,6*hc_rows_tile> commands{};
            for(unsigned row=0;row<n;++row){
                auto chain=hc_rows_chain(layer,role,row);
                std::copy(chain.begin(),chain.end(),commands.begin()+6*row);
            }
            rc(k2rt_v04_upload(s,pd,p.id,base,x+first*width,n*width*sizeof(float)),"HC rows X");
            k2rt::kl1::StreamBatch batch(s);
            const int submit=batch.enqueue(pd,commands.data(),6*n);
            const int wait=batch.complete();
            rc(submit ? submit : wait,"HC rows dispatch");
            ++chunks;
            rc(k2rt_v04_download(s,pd,p.id,base+hc_rows_x,y.data()+first*2048,8192ULL*n),"HC rows Y");
            if(inject)
                rc(k2rt_v04_download(s,pd,p.id,base+hc_rows_x+hc_rows_y,
                    y.data()+rows*2048+first*inject,256ULL*n),"HC rows injection");
        }
        check(std::all_of(y.begin(),y.end(),finite),"HC rows output domain");
        if(inject) {
            const auto *padded=y.data()+rows*2048;
            for(unsigned r=0;r<rows;++r)
                for(unsigned j=4;j<inject;++j) {
                    uint32_t bits;
                    std::memcpy(&bits,padded+r*inject+j,sizeof(bits));
                    check(bits==0,"HC rows injection padding");
                }
        }
        rc(k2rt_v04_report_state(s,&after),"HC rows after");
        check(idle(after,3) && after.launches==before.launches+6*rows &&
            after.launch_attempts==before.launch_attempts+6*rows && after.waits==before.waits+chunks &&
            after.h2d_bytes==before.h2d_bytes+xb && after.d2h_bytes==before.d2h_bytes+yb &&
            after.allocations==before.allocations && after.releases==before.releases &&
            after.bindings==before.bindings && after.copy_bytes==before.copy_bytes &&
            after.code_h2d_bytes==before.code_h2d_bytes && after.code_d2h_bytes==before.code_d2h_bytes,
            "HC rows owner counters");
        expected_launches+=6*rows; expected_waits+=chunks;
        expected_h2d+=xb; expected_d2h+=yb;
        hot_h2d[pd]+=xb; hot_d2h[pd]+=yb;
        std::copy(y.begin(),y.end(),out);
        std::fprintf(stderr,"K46 HC rows layer=%u role=%u pd=%u rows=%u chunks=%u ns=%llu h2d=%llu d2h=%llu\n",
            layer,role,pd,rows,chunks,U(ns()-started),U(xb),U(yb));
        return 0;
    } catch(...) {
        ready=false;
        throw;
    }
}
