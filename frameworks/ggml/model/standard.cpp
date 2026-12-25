// SPDX-License-Identifier: Apache-2.0
// Application client for the upstream GGML graph. The bridge owns the
// accelerated projections. This client has no K2RT device or allocator API.
#include "standard.hpp"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#ifdef K2RT_HOT_TEACHER
#if K2RT_HOT_TEACHER != 1 || !defined(K2RT_ACCEPT78)
#error "Teacher timing requires the guarded build"
#endif
#include <time.h>
#endif

namespace {
using namespace k2rt::ggml_model;
using File=std::unique_ptr<FILE,decltype(&std::fclose)>;
int number(const char *s) {
    int n=0;
    const auto end=s+std::strlen(s);
    const auto r=std::from_chars(s,end,n);
    check(r.ec==std::errc{} && r.ptr==end && n>0,"positive integer");
    return n;
}
std::string env(const char *key) {
    const char *s=std::getenv(key);
    return s?s:"";
}
File open_file(const char *path,bool output=false) {
    const int flags=output?O_WRONLY|O_CREAT|O_EXCL:O_RDONLY;
    int fd=::open(path,flags|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK,0600);
    check(fd>=0,"file open");
    File fp(::fdopen(fd,output?"wb":"rb"),std::fclose);
    if(!fp) ::close(fd);
    struct stat st{};
    check(fp && !::fstat(fd,&st) && S_ISREG(st.st_mode),"regular file");
    return fp;
}
std::string stamp(FILE *fp) {
    struct stat s{};
    check(!::fstat(::fileno(fp),&s) && s.st_size>0,"input stamp");
    std::ostringstream o;
    o<<'['<<s.st_dev<<','<<s.st_ino<<','<<s.st_size<<','<<s.st_mtim.tv_sec<<','
     <<s.st_mtim.tv_nsec<<','<<s.st_ctim.tv_sec<<','<<s.st_ctim.tv_nsec<<']';
    return o.str();
}
struct Backend {
    Backend(){llama_backend_init();}
    ~Backend(){llama_backend_free();}
};
#ifdef K2RT_HOT_TEACHER
uint64_t ns_raw() {
    struct timespec t{};
    check(!::clock_gettime(CLOCK_MONOTONIC_RAW,&t) && t.tv_sec>=0 &&
          t.tv_nsec>=0 && t.tv_nsec<1000000000L,"monotonic clock");
    return uint64_t(t.tv_sec)*1000000000ull+uint64_t(t.tv_nsec);
}
#endif
bool bridge(const std::string &mode){
    return mode=="project" || mode=="capture" || mode=="duo";
}
void policy(const std::string &mode) {
    check(!std::getenv("LD_PRELOAD") && !std::getenv("LD_AUDIT"),"unexpected preload");
#ifdef K2RT_ACCEPT78
    check(mode=="plain" || bridge(mode),"accelerator mode");
#else
    check(mode=="cpu","CPU-only executable");
#endif
    if(bridge(mode)) {
        check(env("K2RT_KL1_GRAPH")=="1" && env("K2RT_KL1_MODEL_WEIGHTS")=="1" &&
              env("K2RT_KL1_GROUP")== (mode=="project"?"0":mode) &&
              env("GGML_KUNLUN_Q4_ACT_SHARE")=="1","bridge policy");
        const auto pci=env("K2RT_KL1_PCI");
        uint32_t value=0;
        const auto r=std::from_chars(pci.data(),pci.data()+pci.size(),value);
        check(pci.size()<=10 && r.ec==std::errc{} && r.ptr==pci.data()+pci.size(),"PD0 PCI");
        (void)number(env("K2RT_KL1_SCRATCH_MIB").c_str());
    } else {
        for(auto key:{"K2RT_KL1_GRAPH","K2RT_KL1_MODEL_WEIGHTS","K2RT_KL1_GROUP","K2RT_KL1_SCRATCH_MIB"})
            check(env(key).empty() || env(key)=="0","unexpected bridge");
    }
}
ggml_backend_dev_t device(const std::string &mode) {
    if(mode=="cpu") {
        check(ggml_backend_dev_count()==1 &&
              ggml_backend_dev_type(ggml_backend_dev_get(0))==GGML_BACKEND_DEVICE_TYPE_CPU,"CPU registry");
        return nullptr;
    }
    auto d=ggml_backend_dev_by_name("KUNLUN0");
    check(d && ggml_backend_dev_type(d)==GGML_BACKEND_DEVICE_TYPE_GPU,"PD0 registry");
    if(bridge(mode)) {
        const auto reg=ggml_backend_dev_backend_reg(d);
        check(reg && ggml_backend_reg_get_proc_address(reg,"ggml_backend_kunlun_mark_model_q4") &&
              ggml_backend_reg_get_proc_address(reg,"ggml_backend_kunlun_sched_scratch_type"),
              "bridge missing");
    }
    return d;
}
} // namespace

int main(int argc,char **argv) try {
    using namespace k2rt::ggml_model;
#ifdef K2RT_HOT_TEACHER
    check(argc==14 && !std::strcmp(argv[1],"plain"),
          "plain MODEL IDS SCORES CONTEXT BATCH WIDTH PREFIX last LAYERS HIDDEN VOCAB REPEATS");
    const int repeats=number(argv[13]);
    check(std::to_string(repeats)==argv[13],"repeat argument");
    for(auto key:{"K200_PROFILE_PHASE","GGML_KUNLUN_TP_TRACE","KUNLUN_1PD_M1_DEBUG",
                  "KUNLUN_1PD_PROFILE","KUNLUN_ATTENTION_PREP_TRACE","KUNLUN_ATTENTION_TIMING",
                  "KUNLUN_FLASH_DECODING_PROFILE","KUNLUN_FLASH_KV_DMA_TRACE",
                  "KUNLUN_FLASH_PIPELINE_PROFILE","KUNLUN_FLASH_TRACE","KUNLUN_PP_DEBUG",
                  "KUNLUN_PP_STEP_PROFILE","KUNLUN_Q4_ACT_PROFILE","KUNLUN_TP_ACCURACY_TRACE"})
        check(!std::getenv(key),"timing requires an uninstrumented process");
#else
    check(argc==13,"MODE MODEL IDS SCORES CONTEXT BATCH WIDTH PREFIX all|last|score LAYERS HIDDEN VOCAB");
#endif
    const std::string mode=argv[1];
    const Request req{number(argv[5]),number(argv[6]),number(argv[7]),number(argv[8]),argv[9]};
    const int layers=number(argv[10]),hidden=number(argv[11]),vocab=number(argv[12]);
    policy(mode);
    const uint32_t one=1;
    check(*reinterpret_cast<const unsigned char*>(&one)==1 && sizeof(llama_token)==4 &&
          sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"wire format");
    File model_file=open_file(argv[2]), input=open_file(argv[3]);
    const auto sm=stamp(model_file.get()),si=stamp(input.get());
    std::vector<llama_token> ids(1025);
    const size_t length=std::fread(ids.data(),1,ids.size()*4,input.get());
    check(length && length%4==0 && std::feof(input.get()) && !std::ferror(input.get()),"ID extent");
    ids.resize(length/4);
    req.validate(ids.size());
#ifdef K2RT_HOT_TEACHER
    teacher_request(req,ids.size(),vocab,repeats);
    std::ostringstream intervals,resets;
#endif
    check(vocab>=2 && std::all_of(ids.begin(),ids.end(),[vocab](int x){return x>=0 && x<vocab;}),"input ID");
    std::ostringstream plan;
    plan<<"[\""<<mode<<"\","<<req.capacity<<','<<req.batch<<','<<req.width<<','<<req.prefix
        <<",\""<<req.output<<"\","<<layers<<','<<hidden<<','<<vocab<<','<<sm<<','<<si<<']';
    check(plan.str()==env("K2RT_GGML_REQUEST"),"request drift");
    std::ostringstream calls;
    int written=0;
    {
#ifdef K2RT_ACCEPT78
        static_assert(std::is_void_v<decltype(::k2rt_accept78())>);
        ::k2rt_accept78();
#endif
        Backend backend;
        ggml_backend_dev_t devices[]={device(mode),nullptr};
        auto mp=llama_model_default_params();
        mp.devices=devices;
        mp.n_gpu_layers=devices[0]?-1:0;
        mp.split_mode=LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
            llama_model_load_from_file_ptr(model_file.get(),mp),llama_model_free);
        check(model && llama_model_has_decoder(model.get()) && !llama_model_has_encoder(model.get()) &&
              llama_model_n_ctx_train(model.get())>=req.capacity &&
              llama_model_n_embd(model.get())==hidden && llama_model_n_layer(model.get())==layers,"model");
        const auto *v=llama_model_get_vocab(model.get());
        check(v && llama_vocab_n_tokens(v)==vocab &&
              (!llama_vocab_get_add_bos(v) || ids.front()==llama_vocab_bos(v)),"vocab or BOS");
        auto cp=llama_context_default_params();
        cp.n_ctx=req.capacity;
        cp.n_batch=cp.n_ubatch=req.batch;
        cp.n_threads=cp.n_threads_batch=4;
        cp.n_seq_max=1;
        cp.kv_unified=false;
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        cp.offload_kqv=devices[0]!=nullptr;
#ifdef K2RT_HOT_TEACHER
        check(cp.no_perf,"context profiling enabled");
#endif
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        check(!cp.embeddings && !cp.samplers && !cp.n_samplers && !cp.cb_eval,"context defaults");
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(),cp),llama_free);
        auto scores=open_file(argv[4],true);
#ifdef K2RT_HOT_TEACHER
        const auto result=measure(ctx.get(),ids,req,vocab,repeats,ns_raw);
        for(const auto &call:result.calls){
            if(written)calls<<',';
            calls<<'['<<call[0]<<','<<call[1]<<','<<call[2]<<','<<call[3]<<']';
            ++written;
        }
        for(int i=0;i<repeats;++i){
            if(i){intervals<<',';resets<<',';}
            intervals<<'['<<result.ns[i][0]<<','<<result.ns[i][1]<<']';
            resets<<result.reset_ns[i];
        }
        check(calls.good() && intervals.good() && resets.good() &&
              std::fwrite(result.scores.data(),sizeof(float),result.scores.size(),scores.get())==
                  result.scores.size(),"teacher archive");
#else
        evaluate(ctx.get(),ids,req,vocab,[&](int at,const float *z,int n){
            check(at==written+req.first() && std::fwrite(z,sizeof(float),n,scores.get())==size_t(n),"output");
            ++written;
        },[&](int at,int rows,int skip,int total){
            if(at)calls<<',';
            calls<<'['<<at<<','<<rows<<','<<skip<<','<<total<<']';
        });
#endif
        struct stat st{};
        check(!std::fflush(scores.get()) && !::fsync(::fileno(scores.get())) &&
              !::fstat(::fileno(scores.get()),&st) && st.st_nlink==1 &&
              uint64_t(st.st_size)==uint64_t(written)*vocab*4,"logits extent");
        check(!std::fclose(scores.release()),"output close");
    }
    check(sm==stamp(model_file.get()) && si==stamp(input.get()),"source changed");
    std::cout<<"{\"request\":"<<plan.str()<<",\"calls\":["<<calls.str()<<"],\"rows\":"<<written
#ifdef K2RT_HOT_TEACHER
             <<",\"warmups\":1,\"repeats\":"<<repeats<<",\"matched_warmup\":true,\"pp_decode6_ns\":["
             <<intervals.str()<<"],\"kv_reset\":\"data\",\"reset_ns\":["<<resets.str()<<"]"
#endif
             <<",\"closed\":true}"<<std::endl;
    return std::cout?0:3;
} catch(const std::exception &e) {
    std::fprintf(stderr,"GGML model rejected: %s\n",e.what());
    return 2;
} catch(...) {return 3;}
