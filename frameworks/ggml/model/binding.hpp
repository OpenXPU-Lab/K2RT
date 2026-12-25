// SPDX-License-Identifier: Apache-2.0
// GGUF binding through the original public Stack tables and Common ABI.
// No controller, kernel loader override, raw device allocation or process retry.
#pragma once
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <kunlun/k200.h>
#include <array>
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <utility>
#include <vector>
#include <ggml.h>
#include <gguf.h>
#include "k2rt_stack.h"
#include "ops61.hpp"
#include "rope60.hpp"
#include "writer60.hpp"
// Same BDF parser, resolved DSO checks, decimal bounds and error conventions as probe59.
#include "objects.hpp"
#include "arena.hpp"

#include "driver.hpp"
#if defined(K2RT_WIDE_LONG) || defined(K2RT_CORPUS)
#include "wide.hpp"
#endif
#include <ggml-cpu.h>
#include "head.hpp"
namespace gguf_frontend {
using U=uint32_t;
using B=uint64_t;
using Root=k2rt_dense_root_v1;
using Span=k2rt_dense_span_v1;
using Layer=k2rt_block_layer_v1;
using Binding=k2rt_gqa_weight_v1;
using View=k2rt_flash_view_v1;
using Floats=std::vector<float>;
using Bytes=std::vector<unsigned char>;
constexpr U width=2048, narrow=256, row=8192;
static_assert(sizeof(void*)==8 && sizeof(float)==4 && sizeof(k2rt_stack_io_v1)==200 &&
              sizeof(k2rt_stack_io_report_v1)==368 && sizeof(k2rt_stack_api_v1_3)==64);
U bits(float f) { U x; std::memcpy(&x,&f,4); return x; }
void finite(const float *p,size_t n) {
    for (size_t i=0;i<n;++i) require(std::isfinite(p[i]),"nonfinite F32");
}
void fits_half(const float *p,size_t n) {
    finite(p,n);
    for (size_t i=0;i<n;++i) require(std::abs(p[i])<=65504.f,"outside finite half conversion domain");
}
const char *value(const char *key) {
    auto p=std::getenv(key); require(p && *p,key); return p;
}
void policy() {
    expect_runtime_dsos();
    expect_dso("STEP73_GGML_REALPATH");
    for (auto key:{"LD_PRELOAD","LD_AUDIT","KUNLUN_RMS_NORM","KUNLUN_FLASH_TRACE",
                   "KUNLUN_FLASH_DECODING_PROFILE","KUNLUN_FLASH_HBM","KUNLUN_HPC54",
                   "KUNLUN_HPC54_AUTO","KUNLUN_HPC54_WIDE","KUNLUN_HPC55_EVO",
                   "KUNLUN_PP_W4","KUNLUN_PP_W8","KUNLUN_HPC55_TRACE"})
        require(!std::getenv(key),key);
    for (auto key:{"K2RT_KL1_FLASH_NATIVE","K2RT_KL1_ROW58","KUNLUN_LARGE_PP","KUNLUN_W8_PP",
                   "KUNLUN_W8_PT","KUNLUN_W8_QUANT_SDNN","KUNLUN_V7_GEMV","KUNLUN_V7_WAVE102",
                   "KUNLUN_FLASH_KV","KUNLUN_XDNN_SWIGLU","GGML_KUNLUN_SWIGLU","KUNLUN_BROADCAST_VECTOR"})
        require(std::strcmp(value(key),"1")==0,key);
    for (auto key:{"K2RT_KL1_KV57","K2RT_KL1_KV57_WHOLE","K2RT_KL1_TG58","KUNLUN_M1_FAST",
                   "KUNLUN_PP_FAST","KUNLUN_FLASH_KV_DMA","KUNLUN_FLASH_KV_MAX",
                   "KUNLUN_FLASH_DECODING","KUNLUN_FLASH_PIPELINE","KUNLUN_FLASH_TG_GROUP",
                   "KUNLUN_W8_SCRATCH_HBM"}) require(std::strcmp(value(key),"0")==0,key);
    const std::pair<const char*,const char*> other[]={
        {"KUNLUN_FLASH_BLOCK","512"},{"KUNLUN_FLASH_QUERY_TILE","128"},
        {"KUNLUN_FLASH_KQ","reuse1024"},{"KUNLUN_FLASH_PV","narrow"},
        {"KUNLUN_FLASH_ONLINE","ordered"},{"KUNLUN_W8_PERROW","all"},{"KUNLUN_W8_SCRATCH_MB","8"}};
    for (auto item:other) require(!std::strcmp(value(item.first),item.second),item.first);
    require(*value("KUNLUN_KERNEL_DIR")=='/',"absolute kernel directory");
}

struct File {
    int fd=-1;
    struct stat st{};
    const unsigned char *data=nullptr;
    File(const char *path,B limit) {
        fd=::open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        require(fd>=0 && !::fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size>0 &&
                B(st.st_size)<=limit,"file");
        auto ptr=mmap(nullptr,size_t(st.st_size),PROT_READ,MAP_PRIVATE,fd,0);
        require(ptr!=MAP_FAILED,"read-only map");
        data=static_cast<const unsigned char*>(ptr);
    }
    File(const File&)=delete;
    ~File() { if (data) munmap(const_cast<unsigned char*>(data),st.st_size); if(fd>=0)::close(fd); }
    static std::string stamp(const struct stat &x) {
        std::ostringstream os;
        os<<"["<<x.st_dev<<","<<x.st_ino<<","<<x.st_size<<","<<x.st_mtim.tv_sec<<","
          <<x.st_mtim.tv_nsec<<","<<x.st_ctim.tv_sec<<","<<x.st_ctim.tv_nsec<<"]";
        return os.str();
    }
    std::string stamp() const {
        struct stat now{};
        require(!::fstat(fd,&now) && stamp(st)==stamp(now),"file changed");
        return stamp(st);
    }
};
struct Tensor {
    std::string name;
    B off=0,len=0;
    U k=0,n=0;
    ggml_type type=GGML_TYPE_F32;
};
struct Api {
    k2rt_dense_q4_api_v12 d{};
    k2rt_stack_api_v1_3 s{};
    k2rt_kv_api_v1 kv{};
    k2rt_gqa_api_v1 g{};
    k2rt_flash_api_v1 f{};
    template<class T,class Func> static void read(T &api,Func fn,U minor) {
        k2rt_request req{1,minor,minor,0,sizeof(api)};
        U bytes=0;
        check(fn(&req,&api,&bytes),"get_api");
        require(bytes==sizeof(api),"table short");
    }
    Api() {
        read(d,k2rt_dense_q4_get_api,2); read(s,k2rt_stack_get_api,3);
        read(kv,k2rt_kv_get_api,0); read(g,k2rt_gqa_get_api,0); read(f,k2rt_flash_get_api,0);
        require(s.run_io && s.base.base.base.minor==3 && s.base.base.base.bytes==sizeof(s) &&
                d.base.base.minor==2 && d.base.base.bytes==sizeof(d) && d.base.run_device &&
                g.loaded && f.probe && f.run && kv.stats && kv.close,"table identity");
    }
};
constexpr const char *projections[]={"attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down"};
struct Source {
    File model,input;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> meta{nullptr,ggml_free};
    std::unique_ptr<gguf_context,decltype(&gguf_free)> gguf{nullptr,gguf_free};
    U layer,m,d,h,hk,ff,layers,vocab;
    B header=0;
    bool ids;

    std::vector<Tensor> roles;
    std::vector<Layer> blocks;
    B arena=0;
    k2rt_stack_norm_v1 last{};
    k2rt_kv_config_v1 cfg{};
    k2rt_stack_plan_v1 plan{};
    B packed=0,reserved=0;
    int64_t key(const char *name,gguf_type t) const {
        auto id=gguf_find_key(gguf.get(),name);
        require(id>=0 && gguf_get_kv_type(gguf.get(),id)==t,"GGUF metadata");
        return id;
    }
    U u(const char *name) const {return gguf_get_val_u32(gguf.get(),key(name,GGUF_TYPE_UINT32));}
    float positive(const char *name) const {
        float r=gguf_get_val_f32(gguf.get(),key(name,GGUF_TYPE_FLOAT32));
        require(std::isfinite(r)&&r>0,"GGUF positive value"); return r;
    }
    Tensor get(const std::string &name,ggml_type type,U k,U n=1) const {
        auto i=gguf_find_tensor(gguf.get(),name.c_str());
        auto t=ggml_get_tensor(meta.get(),name.c_str());
        require(i>=0 && t && !t->data && t->type==type && gguf_get_tensor_type(gguf.get(),i)==type &&
                t->ne[0]==k && t->ne[1]==n && t->ne[2]==1 && t->ne[3]==1 &&
                ggml_is_contiguous(t),"role/type/shape");
        B rel=gguf_get_tensor_offset(gguf.get(),i), bytes=gguf_get_tensor_size(gguf.get(),i);
        const B expected=B(k)*n;
        const B size=type==GGML_TYPE_Q4_0?expected/32*18:
                     type==GGML_TYPE_Q6_K?expected/256*210:expected*4;
        require(rel%gguf_get_alignment(gguf.get())==0 && rel<=B(model.st.st_size)-header &&
                bytes==size && bytes==ggml_nbytes(t) && size<=B(model.st.st_size)-header-rel,
                "role extent");
        return {name,header+rel,bytes,k,n,type};
    }
    const unsigned char *raw(unsigned i) const {return model.data+roles.at(i).off;}
    const float *gamma(unsigned i) const {
        auto ptr=reinterpret_cast<const float*>(raw(i));
        require(!(uintptr_t(ptr)%4),"gamma alignment");
        finite(ptr,width);return ptr;
    }
    Source(Api &a,const char *file,U l,U rows,const char *in,bool by_id,U cap):
#ifdef K2RT_CORPUS
        model(file,8ull<<30),input(in,4*wide_model::extent*wide_model::max_blocks),layer(l),m(rows),ids(by_id) {
        require(cap==wide_model::extent && m==wide_model::wave && input.st.st_size%4==0,"corpus input");
        (void)wide_model::count_blocks(U(input.st.st_size/4));
#else
        model(file,8ull<<30),input(in,4*(cap+12)),layer(l),m(rows),ids(by_id) {
#endif
#ifdef K2RT_WIDE_LONG
        // Resolve the actual KV allocation from this mapping before parsing
        // context_length, planning scratch, or opening a device owner.
        require(cap==1024 && by_id && layer==0 && input.st.st_size%4==0,"input");
        const U length=U(input.st.st_size/4);
        require((m==128 || m==129) && wide_model::supported(length,m),"long wide input");
        cap=std::max(512u,length);
#else
        require((cap==256 || cap==512) && m && m<=129 && by_id && layer==0 && input.st.st_size%4==0,"input");
#endif
        ggml_context *tmp=nullptr;
        const std::string fd="/proc/self/fd/"+std::to_string(model.fd);
        gguf.reset(gguf_init_from_file(fd.c_str(),{true,&tmp})); meta.reset(tmp);
        auto *f=gguf.get();
        require(f && tmp && gguf_get_version(f)==3 && gguf_get_alignment(f)>=4 &&
                !std::strcmp(gguf_get_val_str(f,key("general.architecture",GGUF_TYPE_STRING)),"llama"),"plain llama GGUF v3");
        require(u("general.file_type")==2,"expected Q4_0 GGUF");
        header=gguf_get_data_offset(f);
        require(header>0 && header<B(model.st.st_size),"header extent");
        for (auto keyname:{"llama.rope.scaling.type","llama.rope.scaling.factor","llama.rope.scale_linear",
             "llama.rope.scaling.attn_factor","llama.rope.scaling.alpha","llama.residual_scale",
             "llama.embedding_scale","llama.attention.scale","llama.logit_scale","split.count"})
            require(gguf_find_key(f,keyname)<0,"unsupported scale, split or residual");
        for(auto k:{"llama.expert_count","llama.expert_used_count"})
            if(gguf_find_key(f,k)>=0) require(!u(k),"MoE");
        if(gguf_find_key(f,"llama.use_parallel_residual")>=0)
            require(!gguf_get_val_bool(f,key("llama.use_parallel_residual",GGUF_TYPE_BOOL)),"parallel residual");
        h=u("llama.attention.head_count"); hk=u("llama.attention.head_count_kv");
        d=u("llama.rope.dimension_count"); ff=u("llama.feed_forward_length"); layers=u("llama.block_count");
        require(layers && layers<=64 && layer<layers && u("llama.embedding_length")==width &&
                u("llama.context_length")>=cap && ((d==128 && h==16 && hk==2)||(d==64 && h==32 && hk==4)) &&
                (ff==6144 || ff==5632) && gguf_get_n_tensors(f)==3+9*layers,"GQA dimensions");
        for(auto k:{"llama.attention.key_length","llama.attention.value_length"})
            if(gguf_find_key(f,k)>=0) require(u(k)==d,"KV dimension");
        auto out=ggml_get_tensor(tmp,"output.weight");
        require(out && out->ne[1]>0 && out->ne[1]<(1<<20),"vocab");
        vocab=U(out->ne[1]);
        if(gguf_find_key(f,"llama.vocab_size")>=0) require(u("llama.vocab_size")==vocab,"vocab metadata");
        auto tokens=key("tokenizer.ggml.tokens",GGUF_TYPE_ARRAY);
        require(gguf_get_arr_n(f,tokens)==vocab && gguf_get_arr_type(f,tokens)==GGUF_TYPE_STRING,"tokenizer");
        std::vector<std::pair<B,B>> spans;
        auto bind=[&](Tensor r,bool selected){
            spans.emplace_back(r.off,r.off+r.len);
            if(selected) roles.push_back(std::move(r));
        };
        for(U i=0;i<layers;++i){
            auto prefix="blk."+std::to_string(i)+".";
            const U ks[]={width,width,width,width,width,width,ff},ns[]={width,narrow,narrow,width,ff,ff,width};
            for(U j=0;j<7;++j) bind(get(prefix+projections[j]+".weight",GGML_TYPE_Q4_0,ks[j],ns[j]),true);
            for(auto role:{"attn_norm","ffn_norm"}) bind(get(prefix+role+".weight",GGML_TYPE_F32,width),true);
        }
        bind(get("output_norm.weight",GGML_TYPE_F32,width),true);
        bind(get("token_embd.weight",GGML_TYPE_Q4_0,width,vocab),true);
        bind(get("output.weight",GGML_TYPE_Q6_K,width,vocab),true);
        std::sort(spans.begin(),spans.end());
        for(size_t j=1;j<spans.size();++j) require(spans[j-1].second<=spans[j].first,"overlap");
        for(U j=0;j<layers*9;++j) {
            if(j%9>=7)continue;
            const auto &r=roles[j];
            for(B i=1;i<r.len;i+=18) require((raw(j)[i]&0x7c)!=0x7c,"nonfinite Q4 scale");
            k2rt_dense_shape_v1 shape{r.k,r.n,r.name.c_str()};
            k2rt_dense_plan_v1 wp{};
            check(a.d.base.base.plan(&shape,m,&wp),"weight plan");
            require(wp.raw_q4_bytes==r.len && wp.packed_weight_bytes==r.len &&
                    wp.input_bytes==B(r.k)*m*4 && wp.output_bytes==B(r.n)*m*4,"online payload");
            packed+=wp.packed_weight_bytes;
            reserved+=wp.packed_weight_bytes+512;
        }
        require(vocab<=131072 && roles.size()==9*layers+3,"head extent");
        for(B i=209;i<roles.back().len;i+=210)
            require((raw(9*layers+2)[i]&0x7c)!=0x7c,"head scale");
        for(B j=0;j<B(input.st.st_size)/4;++j) require(token(j)<vocab,"token");
        blocks.resize(layers);
        float eps=positive("llama.attention.layer_norm_rms_epsilon");
        for(U i=0;i<layers;++i){auto &block=blocks[i];
        block.attention.rope={d,0,0,positive("llama.rope.freq_base"),1.f,1.f,0.f};
        block.attn_norm=gamma(9*i+7);block.ffn_norm=gamma(9*i+8);block.norm_width=width;
        block.ffn_width=ff;block.attn_eps=block.ffn_eps=eps;
        }
        last={gamma(9*layers),width,eps};
        cfg={sizeof(cfg),layers,cap,m,d,h,hk,K2RT_FLASH_F32,1.f/std::sqrt(float(d)),0,0,&kunlun::runtime_mutex(),1};
        check(a.s.base.base.base.plan(&cfg,blocks.data(),layers,&last,&plan),"stack plan");
        B xy=0;check(a.d.root_plan(B(m)*row,&xy),"xy plan");
        reserved+=plan.private_reserved+plan.scratch_reserved+2*xy;
        arena=(reserved+4095)&~B(4095);
        require(arena<=B(2)<<30 && plan.block.h==row*m && plan.block.j==1024*m && plan.block.w==4*ff*m &&
                plan.private_bytes==B(1024)*cap*layers+4*cap+8*cap*m+(2*layers+1)*row &&
                plan.scratch_bytes==B(m)*(3*row+12*ff) && reserved<=arena,"arena geometry");
    }
    U token(U i) const {
        require(B(i)*4+4<=B(input.st.st_size),"token position");
        U id;std::memcpy(&id,input.data+B(i)*4,4);return id;
    }
    Floats lookup(U i,U n) const {
        const auto *t=ggml_get_type_traits(GGML_TYPE_Q4_0);
        require(t && t->to_float,"lookup");
        Floats values(n*width);
        for(U j=0;j<n;++j){
            const U id=token(i+j);require(id<vocab,"id range");
            t->to_float(raw(9*layers+1)+B(id)*1152,values.data()+j*width,width);
        }
        fits_half(values.data(),values.size());return values;
    }
    std::string describe() const {
        std::ostringstream v;
        v<<"{\"v\":73,\"model\":"<<model.stamp()<<",\"input\":"<<input.stamp()
         <<",\"ids\":"<<int(ids)<<",\"layer\":"<<layer<<",\"layers\":"<<layers
         <<",\"m\":"<<m<<",\"d\":"<<d<<",\"h\":"<<h<<",\"hk\":"<<hk<<",\"ff\":"<<ff
         <<",\"eps\":"<<bits(last.eps)<<",\"base\":"<<bits(blocks.front().attention.rope.freq_base)
         <<",\"scale\":"<<bits(cfg.scale)<<",\"header\":"<<header<<",\"vocab\":"<<vocab
         <<",\"arena\":"<<arena<<",\"reserved\":"<<reserved<<",\"packed\":"<<packed
         <<",\"scratch\":"<<plan.scratch_bytes<<",\"private\":"<<plan.private_bytes<<",\"roles\":[";
        bool first=true;
        for(const auto &r:roles){
            if(!first) v<<',';
            first=false;
            v<<"[\""<<r.name<<"\","<<r.off<<","<<r.len<<","<<r.k<<","<<r.n<<","<<int(r.type)<<"]";
        }
        return v.str()+"]}";
    }
};

std::string asserted_digest(const char *key) {
    const std::string s=value(key);
    require(s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos &&
            s.find_first_not_of("0")!=std::string::npos,key);
    return s;
}

// Only publish under a new name after the normal resource closure. Any error,
// including a missing receipt, invalidates the output even if the file exists.
void save(const char *file,const Floats &y) {
    int fd=::open(file,O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW|O_WRONLY,0600);
    require(fd>=0,"exclusive output");
    const auto *p=reinterpret_cast<const unsigned char*>(y.data());
    size_t n=y.size()*sizeof(float);
    while (n) {
        ssize_t w=::write(fd,p,n);
        if (w<0 && errno==EINTR) continue;
        if (w<=0) {::close(fd); throw std::runtime_error("output write");}
        p+=w;n-=size_t(w);
    }
    int sync=::fsync(fd),closed=::close(fd);
    require(!sync && !closed,"sync output");
}

} // namespace gguf_frontend
