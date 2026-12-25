// SPDX-License-Identifier: Apache-2.0
#pragma once
// One normal f68 llama_context for a prefix and zero or more fixed teacher
// tokens. The calling process owns the library, the model and all outputs.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef K2RT_HOT_TEACHER
#include <array>
#include <charconv>
#include <cstring>
#endif

namespace k2rt::ggml_model {
inline void check(bool ok,const char *why) {
    if (!ok) throw std::runtime_error(why);
}

struct Request {
    int capacity, batch, width, prefix;
    std::string output;
    int first() const {
        if (output=="all") return 0;
        if (output=="last") return prefix-1;
        if (output=="score" && prefix==512) return 256;
        throw std::invalid_argument("return mask");
    }
    void validate(size_t tokens) const {
        check(capacity>=256 && capacity<=1024 && capacity%256==0 &&
              batch>=64 && batch<=capacity && width>=1 && width<=batch &&
              prefix>=1 && size_t(prefix)<=tokens && tokens<=size_t(capacity),"input geometry");
        (void)first();
    }
};

// Calls are kept in submission order. Negative or stale KV state is terminal.
// The last logit in an all-row scoring block is still archived, with no label.
template<class Emit,class Completed>
void evaluate(llama_context *ctx,const std::vector<llama_token> &ids,
              const Request &p,int vocab,Emit &&emit,Completed &&completed) {
    p.validate(ids.size());
    check(ctx && vocab>1 && llama_n_ctx(ctx)==uint32_t(p.capacity) &&
          llama_n_ctx_seq(ctx)==uint32_t(p.capacity) && llama_n_seq_max(ctx)==1 &&
          llama_n_batch(ctx)==uint32_t(p.batch) && llama_n_ubatch(ctx)==uint32_t(p.batch),
          "actual context");
    auto memory=llama_get_memory(ctx);
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)>
        b(llama_batch_ext_init(ctx),llama_batch_ext_free);
    check(memory && b,"batch or KV");
    const auto state=[&](int at){
        check(llama_memory_seq_pos_min(memory,0)==(at?0:-1) &&
              llama_memory_seq_pos_max(memory,0)==at-1,"KV position");
    };
    const int first=p.first();
    int at=0,rows=0;
#ifdef K2RT_HOT_TEACHER
    completed.begin();
#endif
    while (at<int(ids.size())) {
        const int m=at<p.prefix?std::min(p.width,p.prefix-at):1;
        const int skip=std::clamp(first-at,0,m);
        state(at);
        llama_batch_ext_clear(b.get());
        for(int i=0;i<m;++i) {
            const llama_pos pos=at+i;
            const int j=llama_batch_ext_add_token(b.get(),0,ids.at(pos));
            check(j==i && llama_batch_ext_set_pos(b.get(),i,&pos) &&
                  llama_batch_ext_set_output_logits(b.get(),i,i>=skip),"add token");
        }
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b.get())==0,"decode");
        llama_synchronize(ctx);
        state(at+m);
        for(int i=skip;i<m;++i) {
            // Use the original batch index. A sparse mask is not packed here.
            const auto *z=llama_get_logits_ith(ctx,i);
            check(z && std::all_of(z,z+vocab,[](float v){return std::isfinite(v);}),"logit");
            emit(at+i,z,vocab);
            ++rows;
        }
        completed(at,m,skip,rows);
        at+=m;
    }
    check(rows==int(ids.size())-first,"incomplete logits");
}

#ifdef K2RT_HOT_TEACHER
// Only the separate guarded plain client instantiates this variant.
inline void teacher_request(const Request &p,size_t tokens,int vocab,int repeats) {
    p.validate(tokens);
    check((p.capacity==256 || p.capacity==1024) && p.batch<=512 &&
          (p.prefix==17 || p.prefix==128 || p.prefix==512) && p.width>=p.prefix &&
          p.output=="last" && tokens==size_t(p.prefix+6) &&
          vocab>=2 && vocab<=131072 && repeats>=1 && repeats<=32,"teacher shape");
}

struct Measured {
    std::array<std::array<int,4>,7> calls{};
    std::vector<float> scores;
    std::vector<std::array<uint64_t,2>> ns;
    std::vector<uint64_t> reset_ns;
};

template<class Clock>
Measured measure(llama_context *ctx,const std::vector<llama_token> &ids,
                 const Request &p,int vocab,int repeats,Clock now) {
    teacher_request(p,ids.size(),vocab,repeats);
    check(ctx!=nullptr,"missing context");
    const auto memory=llama_get_memory(ctx);
    check(memory!=nullptr,"missing KV");
    Measured result;
    result.ns.resize(repeats);
    result.reset_ns.resize(repeats);
    result.scores.resize(7*size_t(vocab));
    std::vector<float> warm(result.scores.size());
    for (int trial=0;trial<=repeats;++trial) {
        const uint64_t reset_start=trial ? now() : 0;
        if (trial) {
            llama_synchronize(ctx);
            llama_memory_clear(memory,true);
            llama_synchronize(ctx);
        }
        check(llama_memory_seq_pos_min(memory,0)==-1 && llama_memory_seq_pos_max(memory,0)==-1,
              "nonempty KV");
        if (trial) {
            const uint64_t reset_end=now();
            check(reset_start<reset_end,"teacher reset clock");
            result.reset_ns[trial-1]=reset_end-reset_start;
        }
        auto &scores=trial ? result.scores : warm;
        // Boundary before the first batch fill and after each requested
        // interval. No individual decode timestamps or I/O in this loop.
        struct Observer {
            Clock &clock;
            Measured &result;
            int prefix;
            bool timed;
            int rows=0;
            uint64_t start=0,split=0,end=0;
            void begin() { if(timed)start=clock(); }
            void operator()(int at,int count,int skip,int total) {
                check(rows<7 && total==rows+1 && at==(rows ? prefix+rows-1 : 0) &&
                      count==(rows ? 1 : prefix) && skip==count-1,"teacher call");
                if (!timed) result.calls[rows]={at,count,skip,total};
                ++rows;
                if (timed && rows==1) split=clock();
                if (timed && rows==7) end=clock();
            }
        } observer{now,result,p.prefix,trial!=0};
        evaluate(ctx,ids,p,vocab,[&](int at,const float *z,int n){
            check(observer.rows<7 && at==p.prefix-1+observer.rows && n==vocab,"teacher output");
            // The next llama_process invalidates the upstream logits view.
            std::memcpy(scores.data()+size_t(observer.rows)*vocab,z,sizeof(float)*vocab);
        },observer);
        check(observer.rows==7 && llama_memory_seq_pos_min(memory,0)==0 &&
              llama_memory_seq_pos_max(memory,0)==p.prefix+5,"teacher final cursor");
        if (trial) {
            check(observer.start<observer.split && observer.split<observer.end,"teacher clock");
            if (std::memcmp(warm.data(),scores.data(),scores.size()*sizeof(float))) {
                int first_row=-1, different_rows=0;
                size_t different_words=0;
                double max_abs=0;
                for (int row=0;row<observer.rows;++row) {
                    const size_t offset=size_t(row)*vocab;
                    const size_t before=different_words;
                    for (int word=0;word<vocab;++word) {
                        const size_t index=offset+word;
                        if (!std::memcmp(&warm[index],&scores[index],sizeof(float))) continue;
                        ++different_words;
                        max_abs=std::max(max_abs,std::abs(double(warm[index])-double(scores[index])));
                    }
                    if (different_words!=before) {
                        if (first_row<0) first_row=row;
                        ++different_rows;
                    }
                }
                char magnitude[32];
                const auto formatted=std::to_chars(magnitude,magnitude+sizeof(magnitude),max_abs);
                check(formatted.ec==std::errc{},"teacher replay magnitude");
                throw std::runtime_error("teacher replay trial="+std::to_string(trial)+
                    " row="+std::to_string(first_row)+" position="+std::to_string(p.prefix-1+first_row)+
                    " words="+std::to_string(different_words)+" rows="+std::to_string(different_rows)+
                    " max_abs="+std::string(magnitude,formatted.ptr));
            }
            result.ns[trial-1]={observer.split-observer.start,observer.end-observer.split};
        }
    }
    return result;
}
#endif
} // namespace k2rt::ggml_model
