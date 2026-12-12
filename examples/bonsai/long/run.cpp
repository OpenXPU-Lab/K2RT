#include "llama.h"
#include "bridge.hpp"
#include <chrono>
#include <fstream>
#include <iterator>
#include <memory>
#include <cstdio>
#include <cstdlib>

using namespace bonsai;
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<llama_token>;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static void store(const std::string &name,const void *data,size_t n) {
    std::ofstream out(name,std::ios::binary);
    out.write(static_cast<const char*>(data),n);
    out.close();
    require(bool(out),"receipt write");
}
static void run(char **a) {
    const int n=std::stoi(a[3]), gen=std::stoi(a[4]), cap=std::stoi(a[5]);
    const int chunk=std::stoi(a[6]), prefix=std::stoi(a[7]);
    const std::string dir=a[8], route=a[9];
    const bool device=route=="r3", native=route=="native";
    require(device || native || route=="cpu","unknown route");
    require(chunk>=1 && chunk<=128 && prefix>0 && prefix<n && prefix%chunk==0 &&
            cap>0 && cap<=262144 && cap%256==0 && gen>=2 && gen<=128 && n<=cap-gen,
            "invalid extent");
    require(!device || (chunk==128 && n%128==0),"R3 shape");
    require(!std::getenv("GGML_K200_ATTN_CUSTOM") && !std::getenv("GGML_K200_ATTN_SKIP_CPU_FLASH")
            && !std::getenv("GGML_K200_ATTN_XDNN") && !std::getenv("GGML_K200_DECODE_FAST_V8B_T"),
            "incompatible attention or batch environment");
    const auto setup=Clock::now();
    llama_backend_init();
    ggml_backend_register(ggml_backend_cpu_reg());
    if (device) ggml_backend_load_all();
    auto mp=llama_model_default_params();
    if (!device) {
        mp.n_gpu_layers=0;
        for (size_t i=0;i<ggml_backend_dev_count();++i)
            require(ggml_backend_dev_type(ggml_backend_dev_get(i))==GGML_BACKEND_DEVICE_TYPE_CPU,
                    "non-CPU backend");
    }
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(a[1],mp),llama_model_free);
    require(bool(model),"model load");
    auto vocab=llama_model_get_vocab(model.get());
    const int V=llama_vocab_n_tokens(vocab);
    require(V==248320,"vocabulary");
    std::ifstream input(a[2],std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(input),{}};
    require(!text.empty() && text.size()<=16777216,"prompt file");
    int needed=-llama_tokenize(vocab,text.data(),text.size(),nullptr,0,false,true);
    require(needed>=n,"prompt too short");
    Tokens ids(needed);
    require(llama_tokenize(vocab,text.data(),text.size(),ids.data(),needed,false,true)==needed,"tokenizer");
    ids.resize(n);
    store(dir+"/input.i32",ids.data(),4*ids.size());
    Bridge bridge(cap);
    auto cp=llama_context_default_params();
    cp.n_ctx=cap; cp.n_batch=chunk; cp.n_ubatch=chunk;
    cp.n_threads=cp.n_threads_batch=2;
    cp.type_k=cp.type_v=GGML_TYPE_Q8_0;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (!native) { cp.cb_eval=Bridge::eval; cp.cb_eval_user_data=&bridge; }
    std::unique_ptr<llama_context,decltype(&llama_free)> owner(
        llama_init_from_model(model.get(),cp),llama_free);
    auto ctx=owner.get();
    require(ctx && int(llama_n_ctx(ctx))==cap,"context size");
    auto memory=llama_get_memory(ctx);
    auto decode=[&](const llama_token *x,int count,int pos) {
        auto b=llama_batch_init(count,0,1);
        b.n_tokens=count;
        for (int i=0;i<count;++i) {
            b.token[i]=x[i]; b.pos[i]=pos+i; b.n_seq_id[i]=1;
            b.seq_id[i][0]=0; b.logits[i]=1;
        }
        bridge.begin(pos,count);
        const int rc=llama_decode(ctx,b);
        if (!rc) llama_synchronize(ctx);
        llama_batch_free(b);
        if (!native) bridge.end();
        require(!rc && llama_memory_seq_pos_max(memory,0)==pos+count-1,"decode/sequence frontier");
    };
    std::fprintf(stderr,"K2_INIT ms=%.3f\n",ms(setup));
    constexpr auto flags=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    constexpr size_t gdn_bytes=48ull*4*(6144*128+3*(6144+2*16*128));
    std::vector<uint8_t> snap;
    std::vector<float> previous;
    std::ofstream log(dir+"/run.jsonl");
    log.exceptions(std::ios::badbit|std::ios::failbit);
    for (int replay=0;replay<2;++replay) {
        const auto t0=Clock::now();
        double save_ms=0, restore_ms=0;
        const uint64_t p0=bridge.pairs, w0=bridge.words;
        if (replay) {
            require(llama_state_seq_set_data_ext(ctx,snap.data(),snap.size(),0,flags)==snap.size(),
                    "restore recurrent snapshot");
            require(llama_memory_seq_rm(memory,0,prefix,-1) &&
                    llama_memory_seq_pos_max(memory,0)==prefix-1,"discard stale suffix");
            if (!native) bridge.truncate(prefix);
            restore_ms=ms(t0);
        }
        for (int pos=replay?prefix:0;pos<n;pos+=chunk) {
            int len=std::min(chunk,n-pos);
            decode(ids.data()+pos,len,pos);
            if (!replay && pos+len==prefix) {
                auto save=Clock::now();
                size_t bytes=llama_state_seq_get_size_ext(ctx,0,flags);
                require(bytes>=gdn_bytes && bytes<gdn_bytes+65536,"GDN snapshot extent");
                snap.resize(bytes);
                require(llama_state_seq_get_data_ext(ctx,snap.data(),bytes,0,flags)==bytes,"save recurrent snapshot");
                save_ms=ms(save);
            }
        }
        double prefill_ms=ms(t0), first_ms=0, last_ms=0;
        Tokens out;
        std::vector<float> logits;
        logits.reserve(size_t(V)*gen);
        std::string content;
        for (int i=0;i<gen;++i) {
            if (i) decode(&out.back(),1,n+i-1);
            auto x=llama_get_logits_ith(ctx,-1);
            require(x && std::all_of(x,x+V,[](float y){return std::isfinite(y);}),"bad logits");
            logits.insert(logits.end(),x,x+V);
            auto pick=llama_token(std::max_element(x,x+V)-x);
            if (llama_vocab_is_eog(vocab,pick)) break;
            out.push_back(pick);
            char piece[4096];
            int bytes=llama_token_to_piece(vocab,pick,piece,sizeof(piece),0,true);
            require(bytes>=0,"token bytes");
            content.append(piece,bytes);
            last_ms=ms(t0);
            if (!i) first_ms=last_ms;
        }
        const std::string path=dir+(replay?"/reuse":"/first");
        store(path+".f32",logits.data(),4*logits.size());
        store(path+".i32",out.data(),4*out.size());
        store(path+".txt",content.data(),content.size());
        log<<std::fixed<<"{\"route\":\""<<route<<"\",\"n\":"<<n<<",\"ctx\":"<<cap
            <<",\"chunk\":"<<chunk<<",\"reuse\":"<<(replay?prefix:0)<<",\"gdn_bytes\":"<<snap.size()
            <<",\"save_ms\":"<<save_ms<<",\"restore_ms\":"<<restore_ms<<",\"prefill_ms\":"<<prefill_ms
            <<",\"ttft_ms\":"<<first_ms<<",\"last_ms\":"<<last_ms<<",\"generated\":"<<out.size()
            <<",\"stop\":\""<<(int(out.size())==gen?"cap":"eog")<<"\",\"pairs\":"<<bridge.pairs-p0
            <<",\"words\":"<<bridge.words-w0<<",\"attention_max_abs\":"<<bridge.max_error<<"}"<<std::endl;
        require(int(out.size())==gen,"early stop, cannot validate requested length");
        if (replay) require(logits.size()==previous.size() &&
             !std::memcmp(logits.data(),previous.data(),4*logits.size()),"prefix logits differ");
        previous=std::move(logits);
    }
}
int main(int argc,char **argv) {
    if (argc!=10) return 2;
    try { run(argv); llama_backend_free(); return 0; }
    catch(const std::exception &e){ std::fprintf(stderr,"K2_FAIL %s\n",e.what()); return 1; }
}
