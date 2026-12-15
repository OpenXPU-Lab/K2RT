#include "abi41.h"
#include "dispatch.h"
#include "pack.h"
#include "k2rt41-cache.h"
#include "plan.inc"
#include <algorithm>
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
k2rt41_cache::Plan cache_plan(const std::string &path){
    const auto *name=std::getenv("K2RT41_CACHE");
    if(!name)return {};
    auto cached=k2rt41_cache::parse(name);
    check(cached.source==path,"cache source path");
    cached.check_source(k2rt41_cache::File(path).info());
    return cached;
}
struct Pool {uint64_t id,base,size; unsigned pd;};
struct Owner {
    Pool pools[std::size(plan::pools)]{};
    Views views[2]{};
    Kernels kernels[2]{};
    k2rt_v04_session *s=nullptr;
    uint64_t counts[2]{},generation=0;
    uint64_t setup_h2d[2]{},setup_d2h[2]{},hot_h2d[2]{},hot_d2h[2]{};
    k2rt_v04_report ready_report{};
    bool ready=false,trace=false;
    std::string root;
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
    void bind(unsigned pd){
        uint64_t h[6]{};
        static_assert(std::size(plan::images)==6);
        for(unsigned i=0;i<6;i++){
            auto &im=plan::images[i];
            auto b=asset(im.file,im.bytes,im.sha);
            k2rt_v04_image meta{im.symbol,im.sha,0,4,im.cores,im.count,{}};
            check(im.count<=K2RT_V04_ARGS,"argcount");
            std::copy_n(im.kinds,im.count,meta.kinds);
            rc((i==2?k2rt_v04_bind_sd:k2rt_v04_bind)(s,pd,&meta,b.data(),b.size(),&h[i]),"bind");
            check(h[i] && std::find(h,h+i,h[i])==h+i,"image alias");
        }
        kernels[pd]={h[0],h[1],h[2],h[3],h[4],h[5]};
        uint64_t off=0;
        for(size_t i=0;i<slot_bytes.size();i++){
            auto &v=views[pd][i];
            v=view(pd,plan::workspace[pd],off,slot_bytes[i]);
            off=(off+v.bytes+255)&~uint64_t(255);
        }
        for(unsigned i=0;i<std::size(plan::constants);i++){
            auto &a=plan::constants[i];
            auto v=views[pd][size_t(Slot::rom)+i];
            auto b=asset(a.file,v.bytes,a.sha);
            upload(pd,v,b);
            Bytes echo(v.bytes);
            rc(k2rt_v04_download(s,pd,v.id,v.offset,echo.data(),v.bytes),"constant");
            setup_d2h[pd]+=v.bytes;
            check(b==echo,"constant mismatch");
        }
    }
    void load(std::ifstream &f,const plan::Layer &l){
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
    void load_other(std::ifstream &model,Bytes &buffer,const plan::Weight &w){
        const auto pd=pools[w.slot].pd;
        const auto dst=view(pd,w.slot,w.offset,w.size);
        check(bool(model.seekg(w.at)),"tensor seek");
        Digest sha;
        for(uint64_t pos=0;pos<dst.bytes;){
            const auto chunk=std::min(IO_CHUNK,dst.bytes-pos);
            check(bool(model.read(reinterpret_cast<char*>(buffer.data()),chunk)),"tensor read");
            sha.add(buffer.data(),chunk);
            upload(pd,{dst.id,dst.offset+pos,chunk},buffer.data(),chunk);
            pos+=chunk;
        }
        check(sha.finish()==w.sha,"tensor SHA mismatch");
    }
    uint64_t load_other_cached(std::ifstream &model,Bytes &buffer,const plan::Weight &w,
        const k2rt41_cache::Plan &cached){
        const auto loc=std::find_if(cached.extents.begin(),cached.extents.end(),[&](const auto &span){
            return span.original<=w.at && w.at+w.size<=span.original+span.length;
        });
        if(loc==cached.extents.end()){
            load_other(model,buffer,w);
            return 0;
        }
        const k2rt41_cache::File backing(loc->path);
        const auto &info=backing.info();
        check(uint64_t(info.st_dev)!=cached.device || uint64_t(info.st_ino)!=cached.inode,"cache points to source");
        const auto extent=uint64_t(info.st_size);
        check(loc->local<=extent && loc->length<=extent-loc->local,"cache extent beyond file");
        // Keep the checked descriptor alive so a replacement pathname cannot
        // redirect the subsequent stream open to another file.
        std::ifstream local("/proc/self/fd/"+std::to_string(backing.fd()),std::ios::binary);
        check(bool(local),"cache tensor stream");
        auto copy=w;
        copy.at=loc->local+(w.at-loc->original);
        load_other(local,buffer,copy);
        return copy.size;
    }
    bool idle(const k2rt_v04_report &r,unsigned pinned) const{
        return r.pd_mask==3 && r.pinned_mask==pinned && !r.pending_mask && !r.ambiguous_mask &&
            !r.failed && !r.closing && !r.status && !r.sdk && !r.release_status && !r.release_sdk;
    }
    void open(const std::string &cfg){
        uint64_t t=ns();
        root=cfg.substr(0,cfg.rfind('/')+1);
        std::ifstream config(cfg);
        std::string path;
        check(bool(std::getline(config,path)) && path.size() && path.front()=='/',"config");
        std::ifstream model(path,std::ios::binary);
        check(bool(model),"model");
        check(model.seekg(0,std::ios::end).tellg()==static_cast<std::streamoff>(plan::model_bytes),"GGUF extent");
        const auto cached=cache_plan(path);
        const auto *trace_value=std::getenv("K2RT41_TRACE");
        trace=trace_value && std::strcmp(trace_value,"1")==0;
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
        for(auto &l:plan::layers) load(model,l);
        Bytes buffer(IO_CHUNK);
        uint64_t local_bytes=0;
        for(auto &w:plan::other) local_bytes+=load_other_cached(model,buffer,w,cached);
        std::fprintf(stderr,"K41 cached_upload_bytes=%llu\n",U(local_bytes));
        k2rt_v04_report data_report{};
        rc(k2rt_v04_report_state(s,&data_report),"data report");
        check(idle(data_report,0) && data_report.allocations==std::size(pools) && !data_report.releases &&
            !data_report.bindings && !data_report.launch_attempts && !data_report.launches && !data_report.waits &&
            !data_report.copy_bytes && !data_report.d2h_bytes && !data_report.code_h2d_bytes && !data_report.code_d2h_bytes &&
            data_report.h2d_bytes==setup_h2d[0]+setup_h2d[1],"resident data state");
        bind(0); bind(1);
        rc(k2rt_v04_report_state(s,&ready_report),"resident report");
        uint64_t code_bytes=0;
        for(auto &image:plan::images) code_bytes+=2*image.bytes;
        check(idle(ready_report,3) && ready_report.allocations==std::size(pools)+2*std::size(plan::images) &&
            ready_report.bindings==2*std::size(plan::images) && !ready_report.releases &&
            !ready_report.launch_attempts && !ready_report.launches && !ready_report.waits && !ready_report.copy_bytes &&
            ready_report.h2d_bytes==setup_h2d[0]+setup_h2d[1] && ready_report.d2h_bytes==setup_d2h[0]+setup_d2h[1] &&
            ready_report.code_h2d_bytes==code_bytes && ready_report.code_d2h_bytes==code_bytes,"resident ready state");
        ready=true;
        std::fprintf(stderr,"K41 resident_ns=%llu generation=%llu upload=%llu\n",U(ns()-t),U(generation),U(ready_report.h2d_bytes));
        std::fprintf(stderr,"K41 plan_model_sha256=%s\n",plan::model_sha256);
        std::fprintf(stderr,"K41 ready allocations=%llu bindings=%llu h2d_pd0=%llu h2d_pd1=%llu d2h=%llu code_h2d=%llu code_d2h=%llu pending=%u ambiguous=%u pinned=%u\n",
            U(ready_report.allocations),U(ready_report.bindings),U(setup_h2d[0]),U(setup_h2d[1]),U(ready_report.d2h_bytes),
            U(ready_report.code_h2d_bytes),U(ready_report.code_d2h_bytes),ready_report.pending_mask,ready_report.ambiguous_mask,ready_report.pinned_mask);
    }
    int run(unsigned layer,const int32_t *ids,const float *coeff,const float *x,float *y){
        const auto *l=std::find_if(std::begin(plan::layers),std::end(plan::layers),
            [layer](auto &p){return p.id==layer;});
        check(ready && l!=std::end(plan::layers) && ids && coeff && x && y,"route");
        auto pd=l->pd;
        Experts e{};
        bool seen[256]{};
        double total=0;
        for(size_t i=0;i<8;i++){
            unsigned id=ids[i];
            check(id<256 && !seen[id] && std::isfinite(coeff[i]) && coeff[i]>=0,"router");
            seen[id]=true; total+=coeff[i];
            auto &g=l->src[id/128]; auto &d=l->src[2];
            e[i]={view(pd,g.slot,g.offset+(id%128)*gu_weight_bytes,gu_weight_bytes),
                  view(pd,d.slot,d.offset+id*down_weight_bytes,down_weight_bytes)};
        }
        check(std::abs(total-1)<=0x1p-19,"router sum");
        DispatchReport r{};
        auto status=dispatch(s,pd,kernels[pd],views[pd],e,x,coeff,y,r);
        hot_h2d[pd]+=r.h2d_bytes;
        hot_d2h[pd]+=r.d2h_bytes;
        std::fprintf(stderr,"K41 layer=%u pd=%u status=%d launches=%llu waits=%llu ns=%llu copy_ns=%llu validation_ns=%llu stages=%llu,%llu,%llu,%llu h2d=%llu d2h=%llu\n",
            layer,pd,int(status),U(r.launches),U(r.waits),U(r.elapsed_ns),U(r.upload_ns+r.download_ns),U(r.validation_ns),
            U(r.phase[0].submit_wait_ns),U(r.phase[1].submit_wait_ns),U(r.phase[2].submit_wait_ns),U(r.phase[3].submit_wait_ns),
            U(r.h2d_bytes),U(r.d2h_bytes));
        if(trace){
            const auto out=status==DispatchStatus::ok?digest(y,model_width*sizeof(float)):"-";
            std::fprintf(stderr,"K41 trace layer=%u pd=%u status=%d x=%s y=%s ids=%s coeff=%s\n",layer,pd,int(status),
                digest(x,model_width*sizeof(float)).c_str(),out.c_str(),digest(ids,expert_count*sizeof(*ids)).c_str(),
                digest(coeff,expert_count*sizeof(*coeff)).c_str());
        }
        check(status==DispatchStatus::ok && !r.owner_must_retire && r.launch_attempts==52 && r.launches==52 && r.waits==4 &&
            r.h2d_bytes==8256 && r.d2h_bytes==60736,"dispatch");
        counts[pd]++;
        return 0;
    }
    int close() noexcept {
        if(!s) return 0;
        k2rt_v04_report r{};
        const int observed=k2rt_v04_report_state(s,&r);
        const auto calls=counts[0]+counts[1];
        bool good=ready && !observed && idle(r,3) && r.launch_attempts==52*calls &&
            r.launches==52*calls && r.waits==4*calls && r.h2d_bytes==ready_report.h2d_bytes+hot_h2d[0]+hot_h2d[1] &&
            r.d2h_bytes==ready_report.d2h_bytes+hot_d2h[0]+hot_d2h[1] && hot_h2d[0]+hot_h2d[1]==8256*calls &&
            hot_d2h[0]+hot_d2h[1]==60736*calls && r.allocations==ready_report.allocations &&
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
