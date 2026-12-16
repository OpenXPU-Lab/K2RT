// SPDX-License-Identifier: Apache-2.0
// Included inside the existing Native17 Owner, after gdn46_native.h.
gdn46::Native gdn_native_[2]{};
uint64_t gdn_calls_[2]{}, gdn_rows_[2]{}, gdn_ns_[2]{};
bool gdn_bound_=false;

void gdn_load() {
    struct Asset { unsigned il; const char *role,*file; uint64_t bytes; const char *sha; };
    constexpr Asset assets[]={
#include "gdn_weights.inc"
    };
    static_assert(std::size(assets)==254);
    for (const auto& data : assets) {
        const auto* l=gdn46::get_layer(data.il);
        check(l && l->pd<2,"GDN asset layer");
        gdn46::View spans[gdn46::arena_count]{};
        for (unsigned a=0;a<gdn46::arena_count;++a) {
            const auto id=plan::gdn_pool_slots[l->pd][a];
            const auto span=view(l->pd,id,0,gdn46::arena_bytes(l->pd)[a]);
            spans[a]={span.id,span.offset,span.bytes};
        }
        const auto target=gdn46::region_view(spans,data.il,data.role);
        check(target.id==spans[gdn46::weights].id && target.bytes==data.bytes,"GDN asset view");
        upload(l->pd,{target.id,target.offset,target.bytes},asset(data.file,data.bytes,data.sha));
    }
}

void gdn_bind() {
    check(!gdn_bound_,"GDN already bound");
    const auto* images=gdn46::image_specs();
    for (unsigned pd=0;pd<2;++pd) {
        gdn46::View spans[gdn46::arena_count]{};
        uint64_t handles[gdn46::image_count]{};
        for (unsigned a=0;a<gdn46::arena_count;++a) {
            const auto slot=plan::gdn_pool_slots[pd][a];
            const auto span=view(pd,slot,0,gdn46::arena_bytes(pd)[a]);
            spans[a]={span.id,span.offset,span.bytes};
        }
        for (unsigned i=0;i<gdn46::image_count;++i) {
            const auto& image=images[i];
            
            if (std::strcmp(image.role,"d46quant")==0) {
                check(!std::strcmp(image.sha256,"594363b20fbe5917169e287248261e47401f0e5ad2ee038384a7a2fbace99f98") && heads[pd].quant, "shared quant");
                handles[i]=heads[pd].quant;
                continue;
            }
            if (std::strcmp(image.role,"d46out")==0) {
                check(!std::strcmp(image.sha256,"be4dbc097f3b8d0586033354fb3bff0af83aa4d0fc865fa95a27a31e2328f7cf") && heads[pd].mat, "shared onchip");
                handles[i]=heads[pd].mat;
                continue;
            }
            const auto file=std::string("gdn/images/")+image.role+".bin";
            const auto payload=asset(file.c_str(),image.bytes,image.sha256);
            check(image.clusters==4 && image.count<=K2RT_V04_ARGS,"GDN image ABI");
            k2rt_v04_image meta{image.symbol,image.sha256,0,image.clusters,image.cores,image.count,{}};
            std::copy_n(image.kinds,image.count,meta.kinds);
            rc((image.sd ? k2rt_v04_bind_sd : k2rt_v04_bind)(s,pd,&meta,payload.data(),payload.size(),&handles[i]),
               "GDN image bind");
            check(handles[i],"GDN image handle");
            ++bound_count;
            bound_bytes+=payload.size();
        }
        check(gdn_native_[pd].configure(s,pd,spans,handles),"GDN arena configuration");
    }
    gdn_bound_=true;
}

int gdn_run(unsigned il, uint32_t rows, const float* x, const float* history, const float* state,
            float* y, float* next_history, float* next_state) {
    const auto* l=gdn46::get_layer(il);
    check(ready && gdn_bound_ && l && rows && x && y && history && state && next_history && next_state
          && std::fegetround()==FE_TONEAREST && rows<=SIZE_MAX/gdn46::row_bytes,"GDN request");
    const auto pd=l->pd;
    auto& gdn=gdn_native_[pd];
    const uint64_t started=ns();
    // The caller can alias each destination to its original corresponding
    // buffer. Stage the complete result before writing any host destination.
    std::vector<float> output(static_cast<std::size_t>(rows)*2048);
    std::vector<float> hout(gdn46::history_bytes/sizeof(float)), sout(gdn46::state_bytes/sizeof(float));
    gdn46::Sequence sequence{};
    k2rt_v04_report prior{}, after{};
    uint64_t launches=0, waits=0, sent=gdn46::state_bytes+gdn46::history_bytes;
    uint64_t received=sent;
    rc(k2rt_v04_report_state(s,&prior),"GDN pre-state");
    try {
        auto scan46=[&](const char *name,const float* p,size_t count){
    unsigned bad=0, tiny=0;
    double hi=0,lo=1e100;
    for(size_t i=0;i<count;++i){
        const double u=std::fabs((double)p[i]);
        if(!std::isfinite(u))++bad;
        if(u>0 && u<0x1p-40)++tiny;
        if(u>hi)hi=u;
        if(u>0 && u<lo)lo=u;
    }
    if (bad || ((il==0 || tiny) && std::getenv("K2RT46_GDN_DIAGNOSTIC")))
        std::fprintf(stderr,"GDNdiag L%u n=%u %s bad=%u tiny=%u min=%g max=%g\n",il,rows,name,bad,tiny,lo,hi);
    return bad==0;
};
check(scan46("x",x,2048*rows)&&scan46("r",history,24576)&&scan46("s",state,524288),"invalid GDN argument");
auto inspect46=[&](){
    if (!std::getenv("K2RT46_GDN_DIAGNOSTIC")) return;
    for(auto name:{"qkvz","ba","raw","packet","core","mid","asc","y"}){
        const auto v=gdn.view(il,name);
        if(!v.id || v.bytes>65536 || v.bytes%4)continue;
        std::vector<float> buf(v.bytes/4);
        rc(k2rt_v04_download(s,pd,v.id,v.offset,buf.data(),v.bytes),"GDN diagnostic read");
        scan46(name,buf.data(),buf.size());
    }
};
rc(gdn.begin(il,history,state,sequence),"GDN initialize state");
        for (uint32_t row=0;row<rows;++row) {
            const auto offset=static_cast<std::size_t>(row)*2048;
            rc(gdn.upload_x(il,x+offset),"GDN X");
            gdn46::StepReport step;
            const auto status=gdn.step(sequence,step);
            if (status) {
                auto describe=[](const char* name,const float* p,size_t count){
                    size_t small=0,bad=0;
                    double top=0,low=1e100;
                    for(size_t i=0;i<count;++i){
                        double val=std::fabs(double(p[i]));
                        if(!std::isfinite(val))++bad;
                        if(val>0 && val<0x1p-40)++small;
                        if(val>top)top=val;
                        if(val>0 && val<low)low=val;
                    }
                    std::fprintf(stderr,"K46 operand=%s tiny=%zu bad=%zu max=%g min=%g\n",name,small,bad,top,low);
                };
                describe("x",x+offset,2048);
                describe("r",history,24576);
                describe("s",state,524288);
            }
            if (status)
                std::fprintf(stderr,"K46GDN status=%d layer=%u row=%u failed_command=%llu drain=%d retire=%u\n",
                    status,il,row,U(step.failed_command),step.drain_status,unsigned(step.retire_owner));
            rc(status,"GDN execute");
            check(step.waits==1 && step.launches && step.status_reads && !step.retire_owner,"GDN row receipt");
            rc(gdn.download_y(sequence,output.data()+offset),"GDN Y");
            if(!scan46("y",output.data()+offset,2048)){ inspect46(); check(false,"nonfinite GDN output"); } sent+=gdn46::row_bytes+step.status_upload_bytes;
            received+=gdn46::row_bytes+step.status_download_bytes;
            launches+=step.launches;
            waits+=step.waits;
        }
        rc(gdn.end(sequence,hout.data(),sout.data()),"GDN retrieve state");
        if(!scan46("sr",hout.data(),24576)||!scan46("ss",sout.data(),524288)){ inspect46(); check(false,"nonfinite state"); } rc(k2rt_v04_report_state(s,&after),"GDN post-state");
        check(!after.failed && !after.closing && !after.pending_mask && !after.ambiguous_mask
            && after.launches-prior.launches==launches && after.launch_attempts-prior.launch_attempts==launches
            && after.waits-prior.waits==waits && after.h2d_bytes-prior.h2d_bytes==sent
            && after.d2h_bytes-prior.d2h_bytes==received && after.allocations==prior.allocations
            && after.bindings==prior.bindings && after.releases==prior.releases
            && after.code_h2d_bytes==prior.code_h2d_bytes && after.code_d2h_bytes==prior.code_d2h_bytes
            && after.copy_bytes==prior.copy_bytes,"GDN physical receipt");
    } catch (...) {
        ready=false;
        throw;
    }
    std::copy(output.begin(),output.end(),y);
    std::copy(hout.begin(),hout.end(),next_history);
    std::copy(sout.begin(),sout.end(),next_state);
    expected_launches+=launches;
    expected_waits+=waits;
    expected_h2d+=sent;
    expected_d2h+=received;
    hot_h2d[pd]+=sent;
    hot_d2h[pd]+=received;
    ++gdn_calls_[pd];
    gdn_rows_[pd]+=rows;
    const auto elapsed=ns()-started;
    gdn_ns_[pd]+=elapsed;
            std::fprintf(stderr,"K46GDN layer=%u pd=%u rows=%u launches=%llu waits=%llu h2d=%llu d2h=%llu wall_ns=%llu\n",
                     il,pd,rows,U(launches),U(waits),U(sent),U(received),U(elapsed));
    return 0;
}
