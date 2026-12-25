#include "q6.hpp"
#include "abi41.h"
#include "dispatch.h"
#include "moe45.h"
#include "rows46.h"
#if !defined(K2RT_MOE44_GU) || K2RT_MOE44_GU != 1
#error MAIN46 requires the measured GU Fold43E path
#endif
#include "halfbound.h"
#include "id18r.h"
#include "iq3xxs.h"
#include "pack.h"
#include "routed.h"
#include "wsd43.h"
#include "plan.inc"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/random.h>
namespace {
using namespace main41;
using Bytes = std::vector<uint8_t>;
using U = unsigned long long;
constexpr uint64_t IO_CHUNK=8ULL*1024*1024;
static_assert(plan::extra_layers.empty(),"MAIN42 WSD reuse permits only the original IQ3_S layers");
uint64_t ns(){
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
void check(bool ok, const char *msg){ if(!ok) throw std::runtime_error(msg); }
void rc(int n,const char *what){
    if(n) { std::fprintf(stderr,"K41 operation=%s rc=%d\n",what,n); throw std::runtime_error(what); }
}
struct evp_md_ctx_st;
struct evp_md_st;
struct engine_st;
struct Crypto {
    using Ctx=evp_md_ctx_st;
    void *lib=dlopen("libcrypto.so.3",RTLD_LOCAL|RTLD_NOW);
    template<class Fn> Fn fn(const char *symbol) const{
        auto p=lib?reinterpret_cast<Fn>(dlsym(lib,symbol)):nullptr;
        check(p,"OpenSSL 3 SHA-256 unavailable");
        return p;
    }
    Ctx* (*create)()=fn<decltype(create)>("EVP_MD_CTX_new");
    void (*free)(Ctx*)=fn<decltype(free)>("EVP_MD_CTX_free");
    const evp_md_st* (*md)()=fn<decltype(md)>("EVP_sha256");
    int (*init)(Ctx*,const evp_md_st*,engine_st*)=fn<decltype(init)>("EVP_DigestInit_ex");
    int (*update)(Ctx*,const void*,size_t)=fn<decltype(update)>("EVP_DigestUpdate");
    int (*finish)(Ctx*,unsigned char*,unsigned*)=fn<decltype(finish)>("EVP_DigestFinal_ex");
};
const Crypto &crypto(){static const Crypto functions;return functions;}
class Digest {
    const Crypto &api=crypto();
    std::unique_ptr<Crypto::Ctx,decltype(Crypto::free)> ctx{api.create(),api.free};
public:
    Digest(){check(ctx && api.init(ctx.get(),api.md(),nullptr)==1,"SHA-256 init");}
    void add(const void *src,size_t bytes){check(api.update(ctx.get(),src,bytes)==1,"SHA-256 update");}
    std::string finish(){
        unsigned char d[32];
        unsigned size=0;
        check(api.finish(ctx.get(),d,&size)==1 && size==sizeof(d),"SHA-256 final");
        const char *hex="0123456789abcdef";
        std::string text(sizeof(d)*2,'0');
        for(unsigned i=0;i<sizeof(d);i++){text[2*i]=hex[d[i]>>4];text[2*i+1]=hex[d[i]&15];}
        return text;
    }
};
std::string digest(const void *src,size_t bytes){Digest h;h.add(src,bytes);return h.finish();}
void verify(const Bytes &b,const char *expected){check(digest(b.data(),b.size())==expected,"SHA mismatch");}
Bytes read(std::ifstream &f,uint64_t at,uint64_t size,const char *sha){
    Bytes b(size);
    check(bool(f.seekg(at).read(reinterpret_cast<char*>(b.data()),size)),"read");
    verify(b,sha);
    return b;
}
struct Pool {uint64_t id,base,size; unsigned pd;};
struct WsdLayer {View gu,down; WsdCache cache;};
constexpr unsigned mode_index(plan::Mode mode){return mode==plan::Mode::iq2s?0:1;}
constexpr uint64_t native_deadline_ns=30'000'000'000ULL;
struct Owner {
    Pool pools[std::size(plan::pools)]{};
    Views views[2]{};
    Kernels kernels[2]{};
    main42::RoutedViews scratch[2]{};
    main42::RoutedKernels routed[2][2]{};
    std::array<WsdLayer,40> wsd{};
    View rom_views[2][2]{};
    Bytes rom_host[2];
    bool active_modes[2][2]{}, halfbound_layers[40]{}, fold21=false;
    k2rt_v04_session *s=nullptr;
    uint64_t counts[2]{},generation=0,serial_write=0,expected_launches=0,expected_waits=0,expected_h2d=0,expected_d2h=0;
    uint64_t bound_count=0,bound_bytes=0;
    uint64_t setup_h2d[2]{},setup_d2h[2]{},hot_h2d[2]{},hot_d2h[2]{};
    k2rt_v04_report ready_report{};
    bool ready=false,trace=false;
    std::string root;
#include "owner.inc"
    void clear_wsd() noexcept {for(auto &l:wsd) l.cache={};}
    View view(unsigned pd,size_t i,uint64_t at,uint64_t size){
        check(pd<2 && i<std::size(pools) && size,"slot");
        auto &p=pools[i];
        check(p.id && p.pd==pd && at<=p.size && size<=p.size-at,"view");
        return {p.id,at,size};
    }
    void upload(unsigned pd,View v,const uint8_t *src,size_t size){
        check(v.bytes==size,"upload extent");
        for(uint64_t pos=0;pos<v.bytes;){
            const auto chunk=std::min(IO_CHUNK,v.bytes-pos);
            rc(k2rt_v04_upload(s,pd,v.id,v.offset+pos,src+pos,chunk),"upload");
            setup_h2d[pd]+=chunk;
            pos+=chunk;
        }
    }
    void upload(unsigned pd,View v,const Bytes &b){upload(pd,v,b.data(),b.size());}
    Bytes asset(const char *name,size_t size,const char *sha){
        std::ifstream f(root+name,std::ios::binary);
        auto b=read(f,0,size,sha);
        check(f.peek()==EOF,"asset tail");
        return b;
    }
    uint64_t bind_image(unsigned pd,const plan::Image &im,bool sdnn){
        const auto b=asset(im.file,im.bytes,im.sha);
        k2rt_v04_image meta{im.symbol,im.sha,0,4,im.cores,im.count,{}};
        check(im.count<=K2RT_V04_ARGS,"argcount");
        std::copy_n(im.kinds,im.count,meta.kinds);
        uint64_t handle=0;
        rc((sdnn?k2rt_v04_bind_sd:k2rt_v04_bind)(s,pd,&meta,b.data(),b.size(),&handle),"bind");
        check(handle,"empty binding");
        bound_count++;
        bound_bytes+=b.size();
        return handle;
    }
    void load_constant(unsigned pd,View v,const Bytes &b){
        upload(pd,v,b);
        Bytes echo(v.bytes);
        rc(k2rt_v04_download(s,pd,v.id,v.offset,echo.data(),v.bytes),"constant");
        setup_d2h[pd]+=v.bytes;
        check(b==echo,"constant mismatch");
    }
    void bind(unsigned pd){
        uint64_t h[6]{};
        static_assert(std::size(plan::images)==6);
        for(unsigned i=0;i<6;i++){
            h[i]=bind_image(pd,plan::images[i],i==2);
            check(std::find(h,h+i,h[i])==h+i,"image alias");
        }
        kernels[pd]={h[0],h[1],h[2],h[3],h[4],h[5]};
#if defined(K2RT_MOE44_GU) && K2RT_MOE44_GU
        static_assert(plan::resident_wsd && K2RT_MOE44_GU==1, "full resident WSD only");
        constexpr plan::Image image{"fold43e.bin","k2rt_iq3s_fold43_m1",
            "5b94cd963cc2f7e5565538a26d42700975fc7573783f42ec7182cf5062913029",
            4096,16,6,{1,1,1,1,2,2}};
        const auto gu_handle=bind_image(pd,image,false);
        check(std::find(h,h+6,gu_handle)==h+6,"GU fold image alias");
        kernels[pd].gu_fold43e=gu_handle;
#endif
        uint64_t off=0;
        for(size_t i=0;i<slot_bytes.size();i++){
            if(plan::resident_wsd && (i==size_t(Slot::gu_wsd) || i==size_t(Slot::down_wsd))) continue;
            auto &v=views[pd][i];
            v=view(pd,plan::workspace[pd],off,slot_bytes[i]);
            off=(off+v.bytes+255)&~uint64_t(255);
        }
        for(const auto &layer:plan::layers){
            if(plan::resident_wsd || layer.pd!=pd) continue;
            check(layer.id<wsd.size() && !wsd[layer.id].gu.id,"WSD layer storage");
            auto &cache=wsd[layer.id];
            const auto gu_bytes=slot_bytes[size_t(Slot::gu_wsd)];
            const auto down_bytes=slot_bytes[size_t(Slot::down_wsd)];
            cache.gu=view(pd,plan::workspace[pd],off,gu_bytes);
            off+=gu_bytes;
            cache.down=view(pd,plan::workspace[pd],off,down_bytes);
            off+=down_bytes;
            check((off&255)==0,"WSD workspace alignment");
        }
        std::fprintf(stderr,"K42 wsd_workspace pd=%u reserved_end=%llu capacity=%llu\n",pd,U(off),
                     U(pools[plan::workspace[pd]].size));
        bind46(pd,off);
        for(unsigned i=0;i<std::size(plan::constants);i++){
            auto &a=plan::constants[i];
            auto v=views[pd][size_t(Slot::rom)+i];
            load_constant(pd,v,asset(a.file,v.bytes,a.sha));
        }
    }
    // MAIN46. Reuse row zero and the immutable constants of the M1 route.
    struct RowPlan {
        uint64_t handles[11]{};
        Moe45View endpoints[8*20]{}, work[16*8]{};
        bool initialized=false;
    } rows_plan[2]{};

    static Moe45View as_row(View v){return {v.id,v.offset,v.bytes};}
    void layout46(unsigned pd,uint64_t off,const uint64_t *extra){
        static_assert(plan::resident_wsd && std::size(plan::layers)==17);
        static_assert(slot_bytes.size()==20 && gu_wsd_expert==1196032 && down_wsd_expert==598016);
        auto &a=rows_plan[pd];
        auto &k=kernels[pd];
        const uint64_t handles[]={k.encode,0,k.sdnn,k.fold,k.combine,k.group13,k.gu_fold43e,
                                  extra[0],extra[1],extra[2],extra[3]};
        for(size_t i=0;i<std::size(handles);++i){
            check(i==1 ? !handles[i] : handles[i] && handles[i]!=k.decode12,"rows handle");
            check(std::find(handles,handles+i,handles[i])==handles+i,"rows kernel alias");
            a.handles[i]=handles[i];
        }
        auto take=[&](uint64_t bytes){
            auto v=view(pd,plan::workspace[pd],off,bytes);
            off=(off+bytes+255)&~uint64_t(255);
            return as_row(v);
        };
        check(off==3528448,"M1 layout changed");
        for(unsigned r=0;r<8;++r) for(size_t i=0;i<slot_bytes.size();++i){
            if(i==size_t(Slot::gu_wsd) || i==size_t(Slot::down_wsd)) continue;
            const bool shared=i>=size_t(Slot::rom) && i<=size_t(Slot::sdnn_params);
            a.endpoints[r*20+i]=!r || shared ? as_row(views[pd][i]) : take(slot_bytes[i]);
        }
        constexpr unsigned widths[]={65536,1280,1048576,16384,16384,512,524288,32768};
        for(size_t j=0;j<std::size(a.work);++j) a.work[j]=take(widths[j%8]);
        check(off==54117888 && !a.initialized,"rows workspace");
        a.initialized=true;
        std::fprintf(stderr,"K46 workspace pd=%u end=%llu bytes=%llu\n",pd,U(off),
                     U(pools[plan::workspace[pd]].size));
    }
    void bind46(unsigned pd,uint64_t off){
        constexpr plan::Image images[]={
            {"gather.bin","k2rt_moe45_gather","623ec4278e0a8457b8326aebc3e3be4095d5f82b525db296d042f5cbd8d98b32",
                8960,16,12,{1,1,1,1,1,1,1,1,1,1,2,2}},
            {"mac43.bin","k2rt_hpc_iq_mac43","d7817674944cdeeda7af335a223e8340ba7fbb626250814364725c79f9b3bc5f",
                3072,1,5,{1,1,1,2,2}},
            {"foldm4.bin","k2rt_iq3s_fold43_m4","4d9e1ffc6e526ea25740036a9c31f2cca9e58742a722274c0120aab0bcd42704",
                5632,16,6,{1,1,1,1,2,2}},
            {"scatter.bin","k2rt_moe45_scatter","881aa2bab11dd5a2689808542534e4db2b59f647f4dfa7deadba814f0f29d258",
                4608,16,7,{1,1,1,1,1,2,2}},
        };
        uint64_t h[4]{};
        for(size_t i=0;i<4;++i) h[i]=bind_image(pd,images[i],i==1);
        layout46(pd,off,h);
    }

    int run_rows(unsigned layer,uint32_t rows,const int32_t *ids,const float *coeff,const float *x,float *y){
        const auto *l=std::find_if(std::begin(plan::layers),std::end(plan::layers),
            [layer](const auto &p){return p.id==layer;});
        check(ready && l!=std::end(plan::layers) && rows && ids && coeff && x && y,"rows request");
        const auto pd=l->pd;
        check(pd<2 && rows_plan[pd].initialized && std::fegetround()==FE_TONEAREST,"rows state");
        const auto &a=rows_plan[pd];
        // Validate every route before issuing the first command. X and H
        // recovery and code checks stay in the measured MOE46 dispatcher.
        for(size_t r=0;r<rows;++r){
            bool seen[256]{};
            double sum=0;
            for(size_t i=8*r;i<8*r+8;++i){
                const auto id=uint32_t(ids[i]);
                check(id<256 && !seen[id] && std::isfinite(coeff[i]) &&
                      coeff[i]>=0 && coeff[i]<=1,"rows route");
                seen[id]=true;
                sum+=coeff[i];
            }
            check(std::abs(sum-1)<=0x1p-19,"rows router sum");
        }
        // Keep y untouched on any later chunk failure.
        std::vector<float> result(size_t(rows)*model_width);
        for(size_t first=0;first<rows;first+=8){
            const unsigned n=unsigned(std::min<size_t>(8,rows-first));
            uint32_t route[64]{};
            Moe45View experts[128]{};
            unsigned hits[256]{}, groups=0;
            for(unsigned j=0;j<n*8;++j){
                const auto id=route[j]=uint32_t(ids[8*first+j]);
                check(id<256,"rows ID");
                if(++hits[id]%4==0) ++groups;
                const auto &g=l->src[0], &d=l->src[2];
                experts[2*j]=as_row(view(pd,g.slot,g.offset+id*gu_wsd_expert,gu_wsd_expert));
                experts[2*j+1]=as_row(view(pd,d.slot,d.offset+id*down_wsd_expert,down_wsd_expert));
            }
            Moe45Result r{};
            const int status=k2rt_moe45_run(s,pd,layer,K2RT_MOE45_B,n,groups,a.handles,
                a.endpoints,experts,route,a.work,x+first*model_width,coeff+first*8,
                result.data()+first*model_width,&r);
            const uint64_t launches=36*n-8*groups;
            const bool valid=status==K2RT_MOE45_OK && !r.owner_must_retire && !r.dispatch_status &&
                !r.pending_mask && !r.ambiguous_mask && !r.invalid_h_rows && r.wsd_hits==8*n &&
                r.launches==launches && r.launch_attempts==launches && r.waits==4 &&
                r.h_repair_h2d_bytes<=16384*n && r.h_repair_h2d_bytes%16384==0 &&
                bool(r.h_repair_h2d_bytes)==bool(r.h_zero_words) &&
                r.h2d_bytes==8256*n+r.h_repair_h2d_bytes && r.d2h_bytes==60736*n;
            std::fprintf(stderr,"K46 batch layer=%u pd=%u rows=%u groups=%u launches=%llu waits=%llu status=%d "
                "first=%zu ns=%llu h2d=%llu d2h=%llu h_repair_h2d=%llu x_zero_words=%u h_zero_words=%u "
                "dispatch=%d invalid_h_rows=%u retire=%u stages=%llu,%llu,%llu,%llu\n",
                layer,pd,n,groups,U(r.launches),U(r.waits),valid?0:(status?status:-1),
                first,U(r.abi_elapsed_ns),U(r.h2d_bytes),U(r.d2h_bytes),U(r.h_repair_h2d_bytes),
                r.x_zero_words,r.h_zero_words,r.dispatch_status,r.invalid_h_rows,r.owner_must_retire,
                U(r.phase[0].submit_wait_ns),U(r.phase[1].submit_wait_ns),
                U(r.phase[2].submit_wait_ns),U(r.phase[3].submit_wait_ns));
            check(valid,"rows dispatch");
            expected_launches+=launches;
            expected_waits+=4;
            expected_h2d+=r.h2d_bytes;
            expected_d2h+=r.d2h_bytes;
            hot_h2d[pd]+=r.h2d_bytes;
            hot_d2h[pd]+=r.d2h_bytes;
            counts[pd]+=n;
        }
        std::copy(result.begin(),result.end(),y);
        return 0;
    }

    void bind_extra(unsigned pd){
        if(!active_modes[pd][0] && !active_modes[pd][1]) return;
        const auto *spec=k2rt41_iq2s_view_specs_v1();
        uint64_t off=plan::mixed_workspace_offset;
        for(size_t i=0;i<scratch[pd].size();i++){
            if(i==K2RT41_IQ2S_GU_BANK || i==K2RT41_IQ2S_DOWN_BANK) continue;
            scratch[pd][i]=view(pd,plan::workspace[pd],off,spec[i].bytes);
            off=(off+spec[i].bytes+255)&~uint64_t(255);
        }
        const auto alternate_rom=view(pd,plan::workspace[pd],off,1216);
        check(off+1280==plan::mixed_workspace_offset+plan::mixed_workspace_bytes,"mixed workspace contract");
        const auto xxs=mode_index(plan::Mode::xxs);
        std::array<uint64_t,9> used{};
        size_t next=0;
        used[next++]=kernels[pd].combine;
        for(unsigned mode=0;mode<2;mode++){
            if(!active_modes[pd][mode]) continue;
            const auto expected=mode==xxs?k2rt41_iq3xxs_kernel_specs_v1():
                (fold21?k2rt41_iq2s_fast_specs_v1():k2rt41_iq2s_simd_specs_v1());
            auto &target=routed[pd][mode];
            for(size_t i=0;i<target.size();i++){
                const auto &pin=expected[i];
                target[i]=pin;
                auto &handle=target[i].binding;
                if(i==K2RT41_IQ2S_COMBINE){
                    check(std::strcmp(pin.loader_sha256,plan::images[4].sha)==0,"combine pin");
                    handle=kernels[pd].combine;
                    continue;
                }
                const auto found=std::find_if(plan::extra_images.begin(),plan::extra_images.end(),[&](const auto &entry){
                    return std::strcmp(entry.image.sha,pin.loader_sha256)==0 && std::strcmp(entry.image.symbol,pin.symbol)==0;
                });
                check(found!=plan::extra_images.end() && found->engine==pin.engine && found->image.cores==pin.cores &&
                      found->image.bytes==pin.loader_bytes,"extension image pin");
                if(mode==xxs && active_modes[pd][0] && (i==K2RT41_IQ2S_ENCODE || i==K2RT41_IQ2S_MAC)){
                    check(std::strcmp(routed[pd][0][i].loader_sha256,pin.loader_sha256)==0,"common image pin");
                    handle=routed[pd][0][i].binding;
                }else{
                    handle=bind_image(pd,found->image,pin.engine==K2RT41_IQ2S_SDNN);
                    check(std::find(used.begin(),used.begin()+next,handle)==used.begin()+next,"extra image alias");
                    used[next++]=handle;
                }
            }
            rom_views[pd][mode]=mode==xxs?alternate_rom:scratch[pd][K2RT41_IQ2S_ROM];
            load_constant(pd,rom_views[pd][mode],rom_host[mode]);
        }
    }
    static constexpr uint64_t raw_expert=450560, gu_wsd_expert=1196032, down_wsd_expert=598016;
    void load_resident_wsd(std::ifstream &f,const plan::Layer &layer){
        Bytes gate(raw_expert), up(raw_expert), down(raw_expert);
        Bytes gu_wsd(gu_wsd_expert), down_wsd(down_wsd_expert);
        Digest gate_hash, up_hash, down_hash, gu_packed_hash, down_packed_hash;
        auto read_expert=[&](unsigned role,unsigned expert,Bytes &data,Digest &hash){
            const auto &w=layer.src[role];
            check(w.size==256*raw_expert,"WSD raw tensor length");
            check(bool(f.seekg(w.at+expert*raw_expert).read(
                reinterpret_cast<char*>(data.data()),data.size())),"WSD raw read");
            hash.add(data.data(),data.size());
        };
        const auto &g=layer.src[0];
        const auto &d=layer.src[2];
        for(unsigned expert=0;expert<256;expert++){
            read_expert(0,expert,gate,gate_hash);
            read_expert(1,expert,up,up_hash);
            read_expert(2,expert,down,down_hash);
            namespace kl=k2rt::kl1;
            check(kl::pack({kl::WeightLayout::iq3_s_wsd_gate_up,2048,1024},
                  {gate.data(),gate.size()},{up.data(),up.size()},
                  {gu_wsd.data(),gu_wsd.size()})==kl::WeightStatus::ok,"WSD GU pack");
            check(kl::pack({kl::WeightLayout::iq3_s_wsd_down,512,2048},
                  {down.data(),down.size()},{},{down_wsd.data(),down_wsd.size()})
                  ==kl::WeightStatus::ok,"WSD Down pack");
            gu_packed_hash.add(gu_wsd.data(),gu_wsd.size());
            down_packed_hash.add(down_wsd.data(),down_wsd.size());
            upload(layer.pd,view(layer.pd,g.slot,g.offset+expert*gu_wsd_expert,gu_wsd_expert),gu_wsd);
            upload(layer.pd,view(layer.pd,d.slot,d.offset+expert*down_wsd_expert,down_wsd_expert),down_wsd);
        }
        check(gate_hash.finish()==layer.src[0].sha && up_hash.finish()==layer.src[1].sha &&
              down_hash.finish()==layer.src[2].sha,"WSD raw SHA mismatch");
        std::fprintf(stderr,"K43 packed layer=%u pd=%u gu_sha256=%s down_sha256=%s\n",layer.id,layer.pd,
            gu_packed_hash.finish().c_str(),down_packed_hash.finish().c_str());
    }
    void load(std::ifstream &f,const plan::Layer &l){
        if(plan::resident_wsd) return load_resident_wsd(f,l);
        auto src=[&](unsigned j){
            auto &w=l.src[j];
            check(w.size==256*down_weight_bytes,"bank size");
            return read(f,w.at,w.size,w.sha);
        };
        Bytes packed(256*down_weight_bytes);
        for(unsigned first:{0u,2u}){
            auto a=src(first);
            auto b=first?Bytes():src(1);
            for(unsigned j=first;j<(first?3u:2u);j++){
                for(unsigned i=0;i<256;i++){
                    auto &raw=(!first && (i&1))?b:a;
                    auto in=raw.data()+(first?i:j*128+i/2)*down_weight_bytes;
                    check(pack13(in,packed.data()+i*down_weight_bytes,first?512:2048,first?2048:512),"ID13");
                }
                verify(packed,l.packed[j]);
                auto &w=l.src[j];
                upload(l.pd,view(l.pd,w.slot,w.offset,w.size),packed);
            }
        }
        std::fprintf(stderr,"K41 loaded=%u pd=%u\n",l.id,l.pd);
    }
    void load_extra(std::ifstream &model,const plan::ExtraLayer &layer){
        check(layer.id<std::size(halfbound_layers) && layer.pd<2,"extension layer");
        const bool is_xxs=layer.mode==plan::Mode::xxs;
        const size_t part=is_xxs?401408:335872;
        const auto mode=mode_index(layer.mode);
        const auto &rom=rom_host[mode];
        const bool prove_bound=!is_xxs && fold21;
        auto src=[&](unsigned role){
            const auto &w=layer.src[role];
            check(w.size==256*part,"extension bank size");
            return read(model,w.at,w.size,w.sha);
        };
        Bytes packed(256*part);
        {
            const auto gate=src(0);
            const auto up=src(1);
            Digest combined;
            for(unsigned half=0;half<2;half++){
                for(unsigned row=0;row<128;row++){
                    const auto input=(128*half+row)*part;
                    auto *out=packed.data()+2*row*part;
                    const auto pack=is_xxs?k2rt_iq3xxs_tile_pair:k2rt_iq2s_id18r_pair;
                    rc(pack(gate.data()+input,part,up.data()+input,part,out,2*part),"paired expert pack");
                    if(prove_bound) rc(k2rt_iq2s_halfbound(out,2*part,rom.data(),rom.size()),"GU halfbound");
                }
                combined.add(packed.data(),packed.size());
                const auto &w=layer.src[half];
                upload(layer.pd,view(layer.pd,w.slot,w.offset,w.size),packed);
            }
            check(combined.finish()==layer.packed[0],"packed GU identity");
        }
        const auto down=src(2);
        for(unsigned row=0;row<256;row++){
            auto *out=packed.data()+row*part;
            const auto pack=is_xxs?k2rt_iq3xxs_tile_pack:k2rt_iq2s_id18r_pack;
            rc(pack(down.data()+row*part,part,512,2048,out,part),"down expert pack");
            if(prove_bound) rc(k2rt_iq2s_halfbound(out,part,rom.data(),rom.size()),"Down halfbound");
        }
        verify(packed,layer.packed[1]);
        const auto &w=layer.src[2];
        upload(layer.pd,view(layer.pd,w.slot,w.offset,w.size),packed);
        halfbound_layers[layer.id]=prove_bound;
        std::fprintf(stderr,"K42 loaded=%u pd=%u format=%s fold=%u halfbound=%u\n",layer.id,layer.pd,
                     is_xxs?"IQ3_XXS":"IQ2_S",is_xxs||fold21?21u:20u,unsigned(prove_bound));
    }
    bool idle(const k2rt_v04_report &r,unsigned pinned) const{
        return r.pd_mask==3 && r.pinned_mask==pinned && !r.pending_mask && !r.ambiguous_mask &&
            !r.failed && !r.closing && !r.status && !r.sdk && !r.release_status && !r.release_sdk;
    }
    void open(const std::string &cfg){
        clear_wsd();
        uint64_t t=ns();
        root=cfg.substr(0,cfg.rfind('/')+1);
        std::ifstream config(cfg);
        std::string path;
        check(bool(std::getline(config,path)) && path.size() && path.front()=='/',"config");
        std::ifstream model(path,std::ios::binary);
        check(bool(model),"model");
        check(model.seekg(0,std::ios::end).tellg()==static_cast<std::streamoff>(plan::model_bytes),"GGUF extent");
        const auto *trace_value=std::getenv("K2RT41_TRACE");
        trace=trace_value && std::strcmp(trace_value,"1")==0;
        const auto *fold=std::getenv("K2RT42_IQ2_FOLD");
        check(!fold || std::strcmp(fold,"20")==0 || std::strcmp(fold,"21")==0,"K2RT42_IQ2_FOLD");
        fold21=fold && std::strcmp(fold,"21")==0;
        if(!plan::extra_layers.empty()){
            asset("extension.json",plan::extension_bytes,plan::extension_sha256);
            for(const auto &l:plan::extra_layers) active_modes[l.pd][mode_index(l.mode)]=true;
            for(const auto &r:plan::extra_roms){
                const auto expected=r.mode==plan::Mode::iq2s?K2RT41_IQ2S_ROM_SHA256:K2RT41_IQ3XXS_ROM_SHA256;
                check(std::strcmp(r.sha,expected)==0,"extension ROM pin");
                rom_host[mode_index(r.mode)]=asset(r.file,r.bytes,r.sha);
            }
        }
        check(getrandom(&generation,sizeof(generation),0)==sizeof(generation),"getrandom");
        generation=(generation>>2)+1;
        k2rt_v04_grant g[2]{};
        for(const auto &d:plan::devices)
            g[d.pd]={d.pd,d.ordinal,generation+d.pd,d.pci,d.model};
        rc(k2rt_v04_open(g,2,&s),"open");
        for(auto &r:plan::pools){
            auto &p=pools[r.index];
            check(!p.id,"duplicate allocation");
            p.size=r.bytes; p.pd=r.pd;
            rc(k2rt_v04_alloc(s,p.pd,p.size,&p.id),"alloc");
            rc(k2rt_v04_probe_aperture(s,p.pd,p.id,p.size,&p.base),"probe");
            check(p.id && p.base && !(p.base%256) && p.base<=(1ULL<<36)-p.size &&
                (p.base&0xffffffffULL)+p.size<=(1ULL<<32),"aperture");
            for(auto &q:pools) if(&p!=&q && q.id && q.pd==p.pd)
                check(q.id!=p.id && (q.base+q.size<=p.base || p.base+p.size<=q.base),"owner alias");
            std::fprintf(stderr,"K41 pool=%u pd=%u handle=%llu base=%llu bytes=%llu\n",r.index,p.pd,
                U(p.id),U(p.base),U(p.size));
        }
        head_load(model);
        for(auto &l:plan::layers) load(model,l);
        for(const auto &l:plan::extra_layers) load_extra(model,l);
        std::fprintf(stderr,"K43 resident_wsd=%u other_hbm=0\n",unsigned(plan::resident_wsd));
        std::fprintf(stderr,"K41 cached_upload_bytes=0\n");
        k2rt_v04_report data_report{};
        rc(k2rt_v04_report_state(s,&data_report),"data report");
        check(idle(data_report,0) && data_report.allocations==std::size(pools) && !data_report.releases &&
            !data_report.bindings && !data_report.launch_attempts && !data_report.launches && !data_report.waits &&
            !data_report.copy_bytes && !data_report.d2h_bytes && !data_report.code_h2d_bytes && !data_report.code_d2h_bytes &&
            data_report.h2d_bytes==setup_h2d[0]+setup_h2d[1],"resident data state");
        bind(0); bind(1);
        bind_extra(0); bind_extra(1); head_bind();
        rc(k2rt_v04_report_state(s,&ready_report),"resident report");
        check(idle(ready_report,3) && ready_report.allocations==std::size(pools)+bound_count &&
            ready_report.bindings==bound_count && !ready_report.releases &&
            !ready_report.launch_attempts && !ready_report.launches && !ready_report.waits && !ready_report.copy_bytes &&
            ready_report.h2d_bytes==setup_h2d[0]+setup_h2d[1] && ready_report.d2h_bytes==setup_d2h[0]+setup_d2h[1] &&
            ready_report.code_h2d_bytes==bound_bytes && ready_report.code_d2h_bytes==bound_bytes,"resident ready state");
        ready=true;
        std::fprintf(stderr,"K41 resident_ns=%llu generation=%llu upload=%llu\n",U(ns()-t),U(generation),U(ready_report.h2d_bytes));
        std::fprintf(stderr,"K41 plan_model_sha256=%s\n",plan::model_sha256);
        std::fprintf(stderr,"K42 extension_sha256=%s extra_layers=%zu\n",plan::extension_sha256,plan::extra_layers.size());
        std::fprintf(stderr,"K41 ready allocations=%llu bindings=%llu h2d_pd0=%llu h2d_pd1=%llu d2h=%llu code_h2d=%llu code_d2h=%llu pending=%u ambiguous=%u pinned=%u\n",
            U(ready_report.allocations),U(ready_report.bindings),U(setup_h2d[0]),U(setup_h2d[1]),U(ready_report.d2h_bytes),
            U(ready_report.code_h2d_bytes),U(ready_report.code_d2h_bytes),ready_report.pending_mask,ready_report.ambiguous_mask,ready_report.pinned_mask);
    }
    int run_extra(const plan::ExtraLayer &l,const int32_t *ids,const float *coeff,const float *x,float *y){
        const auto started=ns();
        check(ready && ids && coeff && x && y && std::fegetround()==FE_TONEAREST,"extension route");
        const auto pd=l.pd;
        const auto mode=mode_index(l.mode);
        const auto xxs=l.mode==plan::Mode::xxs;
        const auto &images=routed[pd][mode];
        auto physical=scratch[pd];
        physical[K2RT41_IQ2S_ROM]=rom_views[pd][mode];
        auto bank=[&](unsigned role){
            const auto &w=l.src[role];
            return view(pd,w.slot,w.offset,w.size);
        };
        physical[K2RT41_IQ2S_GU_BANK]=bank(0);
        physical[K2RT41_IQ2S_DOWN_BANK]=bank(2);
        std::array<uint32_t,K2RT41_IQ2S_TOP> route{};
        std::array<float,16> padded{};
        bool seen[256]{};
        double total=0;
        for(size_t i=0;i<route.size();i++){
            const auto id=static_cast<uint32_t>(ids[i]);
            check(id<256 && !seen[id] && std::isfinite(coeff[i]) && coeff[i]>=0,"extension router");
            seen[id]=true; route[i]=id; padded[i]=coeff[i]; total+=coeff[i];
        }
        check(std::abs(total-1)<=0x1p-19,"extension router sum");
        for(size_t i=0;i<model_width;i++){
            uint32_t word;
            std::memcpy(&word,x+i,sizeof(word));
            const auto value=word&0x7fffffffu;
            check(value==0 || (value>=K2RT41_IQ2S_MIN_NONZERO_BITS && value<=K2RT41_IQ2S_MAX_MAGNITUDE_BITS),
                  "extension X range");
        }
        k2rt_v04_report before{},after{};
        rc(k2rt_v04_report_state(s,&before),"extension initial report");
        check(idle(before,3),"extension owner not idle");
        uint64_t sent=0;
        auto stage=[&](size_t role,const void *src){
            const auto &v=physical[role];
            rc(k2rt_v04_upload(s,pd,v.id,v.offset,src,v.bytes),"extension input");
            sent+=v.bytes;
        };
        stage(K2RT41_IQ2S_X,x);
        stage(K2RT41_IQ2S_COEFF,padded.data());
        // Make stale status, skipped activation and partial output writes observable.
        std::array<uint8_t,16384> poison;
        poison.fill(0xff);
        for(auto role:{K2RT41_IQ2S_GU_STATUS,K2RT41_IQ2S_DOWN_STATUS,K2RT41_IQ2S_H,K2RT41_IQ2S_Y}){
            check(physical[role].bytes<=poison.size(),"extension poison size");
            stage(role,poison.data());
        }
        check(serial_write!=UINT64_MAX,"extension write identity exhausted");
        main42::RoutedContext ctx{physical,bank(1),{},&images,&route,plan::extension_sha256,generation,generation+pd,
                                  uint64_t(pd)+1,++serial_write,pd,halfbound_layers[l.id]};
        ctx.describe(xxs?k2rt41_iq3xxs_view_specs_v1():k2rt41_iq2s_view_specs_v1());
        const auto safe=ctx.halfbound;
        check(xxs || !fold21 || safe,"unproved Fold21 request");
        const char *impl=xxs?K2RT41_IQ3XXS_IMPLEMENTATION:
            (fold21?K2RT41_IQ2S_FAST_IMPLEMENTATION:K2RT41_IQ2S_SIMD_IMPLEMENTATION);
        const char *numeric=xxs?K2RT41_IQ3XXS_NUMERIC:(fold21?K2RT41_IQ2S_FAST_NUMERIC:K2RT41_IQ2S_SIMD_NUMERIC);
        main42::submit::Adapter adapter({s,pd,ctx.owner,ctx.generation,ctx.stream,started+native_deadline_ns,
            ctx.manifest,images.data(),{&ctx,main42::RoutedContext::verify,main42::RoutedContext::resolve,
                main42::RoutedContext::reserve,main42::RoutedContext::finish,[](void*){return ns();}},
            {{physical[K2RT41_IQ2S_GU_BANK],ctx.gu1}}});
        auto borrow=adapter.borrow();
        if(safe) borrow.capabilities|=K2RT41_IQ2S_CAP_HALFBOUND;
        k2rt41_request_v1 request{sizeof(k2rt41_request_v1),K2RT41_IQ2S_VIEWS,K2RT41_IQ2S_OPERATION,impl,numeric,
                                  ctx.manifest,ctx.descriptors.data(),route.data(),sizeof(route)};
        k2rt41_stats_v1 stats{}; stats.size=sizeof(stats);
        auto result=k2rt41_iq2s_top8_v1(&borrow,&request,&stats);
        const auto &ev=adapter.evidence();
        if(result || !ctx.publishable || adapter.quarantined()){
            std::fprintf(stderr,"K42 rejected layer=%u pd=%u status=%d failed_command=%u wait_rc=%d masks=%u,%u quarantined=%u\n",
                         l.id,pd,result,ev.failed_command,ev.wait_status,ev.gu_status_mask,ev.down_status_mask,
                         unsigned(adapter.quarantined()));
            check(false,"extension dispatch");
        }
        std::array<float,model_width> output;
        const auto &yv=physical[K2RT41_IQ2S_Y];
        rc(k2rt_v04_download(s,pd,yv.id,yv.offset,output.data(),yv.bytes),"extension Y");
        check(std::all_of(output.begin(),output.end(),[](float value){return std::isfinite(value);}),"extension output");
        rc(k2rt_v04_report_state(s,&after),"extension final report");
        const auto received=yv.bytes+stats.d2h_bytes;
        check(idle(after,3) && ns()-started<native_deadline_ns && after.launches==before.launches+52 &&
            after.launch_attempts==before.launch_attempts+52 && after.waits==before.waits+1 &&
            after.h2d_bytes==before.h2d_bytes+sent && after.d2h_bytes==before.d2h_bytes+received &&
            after.allocations==before.allocations && after.releases==before.releases && after.bindings==before.bindings &&
            after.copy_bytes==before.copy_bytes && after.code_h2d_bytes==before.code_h2d_bytes &&
            after.code_d2h_bytes==before.code_d2h_bytes,"extension counters");
        if(trace){
            std::fprintf(stderr,"K41 trace layer=%u pd=%u status=0 x=%s y=%s ids=%s coeff=%s\n",l.id,pd,
                digest(x,model_width*sizeof(float)).c_str(),digest(output.data(),output.size()*sizeof(float)).c_str(),
                digest(ids,route.size()*sizeof(*ids)).c_str(),digest(coeff,route.size()*sizeof(*coeff)).c_str());
        }
        std::copy(output.begin(),output.end(),y);
        hot_h2d[pd]+=sent; hot_d2h[pd]+=received;
        expected_h2d+=sent; expected_d2h+=received; expected_waits++;
        counts[pd]++;
        std::fprintf(stderr,"K41 layer=%u pd=%u status=0 launches=52 waits=1 ns=%llu copy_ns=%llu validation_ns=0 stages=0,0,0,0 h2d=%llu d2h=%llu\n",
            l.id,pd,U(ns()-started),U(after.upload_ns-before.upload_ns+after.download_ns-before.download_ns),U(sent),U(received));
        std::fprintf(stderr,"K42 route layer=%u pd=%u format=%s fold=%u status=0 submit_ns=%llu wait_ns=%llu status_bytes=%llu\n",
            l.id,pd,xxs?"IQ3_XXS":"IQ2_S",xxs||fold21?21u:20u,U(stats.submit_ns),U(stats.wait_ns),U(stats.d2h_bytes));
        return 0;
    }
    int run(unsigned layer,const int32_t *ids,const float *coeff,const float *x,float *y){
        struct InvalidateOnFailure {
            Owner &owner;
            bool complete=false;
            ~InvalidateOnFailure(){if(!complete) owner.clear_wsd();}
        } epoch{*this};
        const auto *l=std::find_if(std::begin(plan::layers),std::end(plan::layers),
            [layer](auto &p){return p.id==layer;});
        check(ready && l!=std::end(plan::layers) && layer<wsd.size() && ids && coeff && x && y,"route");
        auto pd=l->pd;
        Experts e{};
        bool seen[256]{};
        double total=0;
        for(size_t i=0;i<8;i++){
            unsigned id=ids[i];
            check(id<256 && !seen[id] && std::isfinite(coeff[i]) && coeff[i]>=0,"router");
            seen[id]=true; total+=coeff[i];
            if(plan::resident_wsd){
                const auto &g=l->src[0]; const auto &d=l->src[2];
                e[i]={view(pd,g.slot,g.offset+id*gu_wsd_expert,gu_wsd_expert),
                      view(pd,d.slot,d.offset+id*down_wsd_expert,down_wsd_expert)};
            }else{
                const auto &g=l->src[id/128]; const auto &d=l->src[2];
                e[i]={view(pd,g.slot,g.offset+(id%128)*gu_weight_bytes,gu_weight_bytes),
                      view(pd,d.slot,d.offset+id*down_weight_bytes,down_weight_bytes)};
            }
        }
        check(std::abs(total-1)<=0x1p-19,"router sum");
        DispatchReport r{};
        auto view=views[pd];
        auto &persist=wsd[layer];
        view[size_t(Slot::gu_wsd)]=persist.gu;
        view[size_t(Slot::down_wsd)]=persist.down;
        auto status=dispatch(s,pd,kernels[pd],view,e,x,coeff,y,r,
            plan::resident_wsd?nullptr:&persist.cache,layer,plan::resident_wsd);
        hot_h2d[pd]+=r.h2d_bytes;
        hot_d2h[pd]+=r.d2h_bytes;
        std::fprintf(stderr,"K41 layer=%u pd=%u status=%d launches=%llu waits=%llu ns=%llu copy_ns=%llu validation_ns=%llu stages=%llu,%llu,%llu,%llu h2d=%llu d2h=%llu\n",
            layer,pd,int(status),U(r.launches),U(r.waits),U(r.elapsed_ns),U(r.upload_ns+r.download_ns),U(r.validation_ns),
            U(r.phase[0].submit_wait_ns),U(r.phase[1].submit_wait_ns),U(r.phase[2].submit_wait_ns),U(r.phase[3].submit_wait_ns),
            U(r.h2d_bytes),U(r.d2h_bytes));
        std::fprintf(stderr,"K42 wsd layer=%u pd=%u hits=%u\n",layer,pd,r.wsd_hits);
        if(r.x_zero_words || r.h_zero_words || r.invalid_h_rows){
            std::fprintf(stderr,"K42 q8_domain layer=%u pd=%u status=%d x_zero_words=%u h_zero_words=%u h_repair_h2d=%llu invalid_h_rows=%u\n",
                layer,pd,int(status),r.x_zero_words,r.h_zero_words,U(r.h_repair_h2d_bytes),r.invalid_h_rows);
        }
        if(trace){
            const auto out=status==DispatchStatus::ok?digest(y,model_width*sizeof(float)):"-";
            std::fprintf(stderr,"K41 trace layer=%u pd=%u status=%d x=%s y=%s ids=%s coeff=%s\n",layer,pd,int(status),
                digest(x,model_width*sizeof(float)).c_str(),out.c_str(),digest(ids,expert_count*sizeof(*ids)).c_str(),
                digest(coeff,expert_count*sizeof(*coeff)).c_str());
        }
        check(plan::resident_wsd?r.wsd_hits==expert_count:r.wsd_hits<=expert_count,"WSD hit count");
        const std::uint64_t required_launches=52-2*r.wsd_hits;
        check(status==DispatchStatus::ok && !r.owner_must_retire && r.launch_attempts==required_launches &&
            r.launches==required_launches && r.waits==4 &&
            r.h2d_bytes==8256+r.h_repair_h2d_bytes && r.d2h_bytes==60736 &&
            r.h_repair_h2d_bytes==(r.h_zero_words?slot_bytes[size_t(Slot::h)]:0),"dispatch");
        expected_launches+=required_launches;
        expected_waits+=4; expected_h2d+=8256+r.h_repair_h2d_bytes; expected_d2h+=60736;
        counts[pd]++;
        epoch.complete=true;
        return 0;
    }
    int close() noexcept {
        clear_wsd();
        if(!s) return 0;
        k2rt_v04_report r{};
        const int observed=k2rt_v04_report_state(s,&r);
        bool good=ready && !observed && idle(r,3) && r.launch_attempts==expected_launches &&
            r.launches==expected_launches && r.waits==expected_waits && r.h2d_bytes==ready_report.h2d_bytes+hot_h2d[0]+hot_h2d[1] &&
            r.d2h_bytes==ready_report.d2h_bytes+hot_d2h[0]+hot_d2h[1] && hot_h2d[0]+hot_h2d[1]==expected_h2d &&
            hot_d2h[0]+hot_d2h[1]==expected_d2h && r.allocations==ready_report.allocations &&
            r.releases==ready_report.releases && r.bindings==ready_report.bindings && r.copy_bytes==ready_report.copy_bytes &&
            r.code_h2d_bytes==ready_report.code_h2d_bytes && r.code_d2h_bytes==ready_report.code_d2h_bytes;
        std::fprintf(stderr,"K41 before_close report_rc=%d attempts=%llu h2d=%llu d2h=%llu pending=%u ambiguous=%u pinned=%u failed=%u status=%d sdk=%d\n",
            observed,U(r.launch_attempts),U(r.h2d_bytes),U(r.d2h_bytes),r.pending_mask,r.ambiguous_mask,r.pinned_mask,r.failed,r.status,r.sdk);
        int result=k2rt_v04_close(&s);
        std::fprintf(stderr,"K41 closed=%d rc=%d pd0=%llu pd1=%llu launches=%llu waits=%llu\n",
                    int(good && !result && !s),result,U(counts[0]),U(counts[1]),U(r.launches),U(r.waits));
        return good && !result && !s?0:1;
    }
};
// Serialize the public synchronous calls on one XRE thread, including teardown.
struct Session {
    std::mutex serial,mu;
    std::condition_variable cv;
    Owner owner;
    bool stop=false,failed=false;
    int retired=1;
    std::packaged_task<int()> next;
    std::thread thread;
    Session():thread([this]{
        for(;;){
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock,[&]{return stop||next.valid();});
            if(stop) break;
            auto task=std::move(next);
            lock.unlock();
            task();
        }
        retired=owner.close();
    }){}
    template<class F> int invoke(F f){
        std::lock_guard<std::mutex> one(serial);
        if(failed) return -1;
        std::packaged_task<int()> task(f);
        auto out=task.get_future();
        {std::lock_guard<std::mutex> lock(mu); next=std::move(task);}
        cv.notify_one();
        try{return out.get();}
        catch(const std::exception &ex){std::fprintf(stderr,"K41 rejected=%s\n",ex.what());failed=true;return -1;}
    }
    int finish(){
        std::lock_guard<std::mutex> one(serial);
        {std::lock_guard<std::mutex> lock(mu); stop=true;}
        cv.notify_one();
        thread.join();
        return retired || failed;
    }
    ~Session(){ if(thread.joinable()) finish(); }
};
}
extern "C" int k2rt41_open_v1(const char *cfg,void **out) try {
    if(!cfg || !out || *out || cfg[0]!='/') return -1;
    auto p=std::make_unique<Session>();
    if(p->invoke([&]{p->owner.open(cfg);return 0;}))return -1;
    *out=p.release(); return 0;
} catch(...){return -1;}
extern "C" int k2rt41_top8_v1(void *ptr,uint32_t layer,const int32_t *ids,const float *coeff,const float *x,float *y) try {
    auto p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.run(layer,ids,coeff,x,y);}):-1;
} catch(...){return -1;}
extern "C" int k2rt41_close_v1(void *ptr) try {
    std::unique_ptr<Session> p(static_cast<Session*>(ptr));
    return p?p->finish():-1;
} catch(...){return -1;}

extern "C" int k2rt44_head_v1(void *ptr,const float *x,float *y) try {
    auto p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.head(x,y);}):-1;
} catch(...){return -1;}

extern "C" int k2rt46_top8_rows_v1(void *ptr,uint32_t layer,uint32_t rows,const int32_t *ids,
                                   const float *coeff,const float *x,float *y) try {
    auto p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.run_rows(layer,rows,ids,coeff,x,y);}):-1;
} catch(...){return -1;}
