// SPDX-License-Identifier: Apache-2.0
#include "../src/resident42.cpp"

#include <cassert>
#include <map>

struct k2rt_v04_session {
    k2rt_v04_report report{};
    std::map<std::pair<uint64_t,uint64_t>,Bytes> content;
    const plan::ExtraLayer *layer{};
    const main42::RoutedKernels *images{};
    std::array<uint32_t,8> ids{255,127,128,0,33,129,20,188};
    bool bad_status=false, partial_y=false;
    uint64_t next=100, split_reads=0;
};

extern "C" k2rt_status k2rt_v04_open(const k2rt_v04_grant*,size_t,k2rt_v04_session**){return K2RT_BACKEND;}
extern "C" k2rt_status k2rt_v04_alloc(k2rt_v04_session*,uint32_t,uint64_t,uint64_t*){return K2RT_BACKEND;}
extern "C" k2rt_status k2rt_v04_probe_aperture(k2rt_v04_session*,uint32_t,uint64_t,uint64_t,uint64_t*){return K2RT_BACKEND;}
extern "C" k2rt_status k2rt_v04_bind(k2rt_v04_session *s,uint32_t,const k2rt_v04_image*,const void*,size_t n,uint64_t *h){
    *h=++s->next; s->report.bindings++; s->report.allocations++;
    s->report.code_h2d_bytes+=n; s->report.code_d2h_bytes+=n;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_bind_sd(k2rt_v04_session *s,uint32_t p,const k2rt_v04_image *i,const void *b,size_t n,uint64_t *h){
    return k2rt_v04_bind(s,p,i,b,n,h);
}
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session *s,uint32_t,uint64_t id,uint64_t off,const void *data,uint64_t n){
    const auto *start=static_cast<const uint8_t *>(data);
    s->content[{id,off}]=Bytes(start,start+n);
    s->report.h2d_bytes+=n;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session *s,uint32_t,uint64_t id,uint64_t off,void *data,uint64_t n){
    const auto &payload=s->content.at({id,off});
    assert(payload.size()==n && !s->report.pending_mask);
    std::memcpy(data,payload.data(),n);
    s->report.d2h_bytes+=n;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s,k2rt_v04_report *out){*out=s->report;return K2RT_OK;}
extern "C" k2rt_status k2rt_v04_close(k2rt_v04_session **s){*s=nullptr;return K2RT_OK;}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s,uint32_t pd){
    assert(s->report.pending_mask==(1u<<pd));
    s->report.pending_mask=0; s->report.waits++; s->report.wait_ns+=2;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s,uint32_t pd,uint64_t image,const k2rt_v04_arg *args,size_t count){
    assert(s->layer && s->layer->pd==pd && count>=4 && count<=6);
    assert(std::any_of(s->images->begin(),s->images->end(),[image](auto &m){return m.binding==image;}));
    for(size_t i=0;i<count;i++) assert(args[i].kind==K2RT_V04_U32 || args[i].kind==K2RT_V04_PTR);
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s,uint32_t pd,uint64_t image,const k2rt_v04_arg *args,size_t count){
    k2rt_v04_validate_launch(s,pd,image,args,count);
    const auto i=s->report.launches%52;
    const auto phase=i%26;
    if (phase>=1 && phase<=24 && (phase-1)%3!=1){
        const bool gu=i<26;
        const auto expert=s->ids[(phase-1)/3];
        const auto &w=s->layer->src[gu?expert/128:2];
        const auto extent=w.size/(gu?128:256);
        assert(args[0].value==w.slot+1 && args[0].bytes==extent);
        assert(args[0].offset==w.offset+(gu?expert%128:expert)*extent);
        s->split_reads+=gu;
    }
    if (i==0 || i==26){
        auto &status=s->content.at({args[3].value,args[3].offset});
        assert(status.size()==(i==0?64:512));
        assert(std::all_of(status.begin(),status.end(),[](auto b){return b==0xff;}));
        std::fill(status.begin(),status.end(),0);
        for(size_t j=0;j<status.size();j+=64) status[j]=1;
        if(i==26 && s->bad_status) status[64]=0;
    }
    if (i==51){
        auto &output=s->content.at({args[2].value,args[2].offset});
        assert(output.size()==8192);
        assert(std::all_of(output.begin(),output.end(),[](auto b){return b==0xff;}));
        std::fill(output.begin(),output.end()-(s->partial_y?4:0),0);
    }
    s->report.pending_mask|=1u<<pd;
    s->report.launches++; s->report.launch_attempts++; s->report.launch_ns++;
    return K2RT_OK;
}

int main(){
    const auto exercise=[&](bool fast,bool bad_status,bool partial_y){
        Owner o;
        k2rt_v04_session mock;
        o.s=&mock; o.ready=true; o.generation=987; o.fold21=fast;
        for(const auto &pool:plan::pools) o.pools[pool.index]={pool.index+1,0,pool.bytes,pool.pd};
        for(const auto &l:plan::extra_layers){
            o.active_modes[l.pd][mode_index(l.mode)]=true;
            o.halfbound_layers[l.id]=fast && l.mode==plan::Mode::iq2s;
        }
        mock.report.pd_mask=3; mock.report.pinned_mask=3;
        const auto *layout=k2rt41_iq2s_view_specs_v1();
        for(unsigned pd=0;pd<2;pd++){
            uint64_t off=plan::mixed_workspace_offset;
            for(size_t i=0;i<o.scratch[pd].size();i++){
                if(i==K2RT41_IQ2S_GU_BANK || i==K2RT41_IQ2S_DOWN_BANK) continue;
                o.scratch[pd][i]=o.view(pd,plan::workspace[pd],off,layout[i].bytes);
                off=(off+layout[i].bytes+255)&~uint64_t(255);
            }
            o.rom_views[pd][0]=o.scratch[pd][K2RT41_IQ2S_ROM];
            o.rom_views[pd][1]=o.view(pd,plan::workspace[pd],off,1216);
            for(unsigned mode=0;mode<2;mode++){
                const auto *kernels=mode?k2rt41_iq3xxs_kernel_specs_v1():
                    (fast?k2rt41_iq2s_fast_specs_v1():k2rt41_iq2s_simd_specs_v1());
                std::copy_n(kernels,K2RT41_IQ2S_KERNELS,o.routed[pd][mode].begin());
                for(auto &kernel:o.routed[pd][mode]) kernel.binding=++mock.next;
            }
        }
        o.ready_report=mock.report;
        mock.bad_status=bad_status; mock.partial_y=partial_y;
        for(const auto &l:plan::extra_layers){
            mock.layer=&l;
            mock.images=&o.routed[l.pd][mode_index(l.mode)];
            std::array<float,2048> x{},y;
            x.fill(0.125f); y.fill(5.0f);
            std::array<float,8> coeff;
            coeff.fill(0.125f);
            const std::array<int32_t,8> ids{255,127,128,0,33,129,20,188};
            try {
                assert(o.run(l.id,ids.data(),coeff.data(),x.data(),y.data())==0);
                assert(!bad_status && !partial_y);
                assert(std::all_of(y.begin(),y.end(),[](float v){return v==0;}));
            } catch(const std::runtime_error&){
                assert(bad_status || partial_y);
                assert(std::all_of(y.begin(),y.end(),[](float v){return v==5.0f;}));
                assert(o.close()!=0);
                return;
            }
        }
        assert(mock.split_reads==plan::extra_layers.size()*16 && o.close()==0);
    };
    exercise(false,false,false);
    exercise(true,false,false);
    exercise(false,true,false);
    exercise(false,false,true);
    std::puts("MAIN42 owner mock PASS: both IQ2 folds and XXS, dual-bank dynamic routes, status and output poison");
}
