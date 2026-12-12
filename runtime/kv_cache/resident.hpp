#pragma once
#include "paged.hpp"
#include "k2rt_tensor.h"
#include <cstdio>
#include <string>

namespace k2rt::kv {
// Diagnostic lowering. Packed Q8_0 remains in the cache. Only one head and
// one 128-row tile are expanded for the resident FP32 operator provider.
class Resident {
    using Data=std::vector<float>;
    using Id=k2rt_tensor;
    static constexpr size_t m=128, n=128, d=256, packed=272;
    enum { Q,K,V,MASK,DOT,SCALED,MASKED,P,PV,TOTAL };
    Id ids[TOTAL]{};
    k2rt_tensor_api_v1 api{};
    k2rt_tensor_context *ctx=nullptr;
    Data host[TOTAL];
    uint64_t graphs=0, pairs=0;
    bool failed=false;
    std::string receipt;
    void status(int rc) {
        if (rc) {
            failed=true;
            throw std::runtime_error("resident API rc="+std::to_string(rc));
        }
    }
    void upload(int index) {
        status(api.upload(ctx,ids[index],host[index].data(),host[index].size()*4));
    }
    void download(int index) {
        status(api.download(ctx,ids[index],host[index].data(),host[index].size()*4));
    }
    void launch() {
        upload(K); upload(V); upload(MASK);
        k2rt_tensor_node_v1 ops[]={
            {K2RT_TENSOR_LINEAR,0,ids[Q],ids[K],ids[DOT],0,0},
            {K2RT_TENSOR_SCALE,0,ids[DOT],0,ids[SCALED],1.f/16,0},
            {K2RT_TENSOR_ADD,0,ids[SCALED],ids[MASK],ids[MASKED],0,0},
            {K2RT_TENSOR_SOFTMAX_LAST,0,ids[MASKED],0,ids[P],0,0},
            {K2RT_TENSOR_MM,0,ids[P],ids[V],ids[PV],0,0}
        };
        status(api.graph(ctx,ops,5));
        download(SCALED); download(P); download(PV);
        ++graphs;
    }
public:
    Resident()=default;
    Resident(const Resident&)=delete;
    Resident &operator=(const Resident&)=delete;
    ~Resident() {
        if(ctx) {
            const int rc=api.close(&ctx);
            std::fprintf(stderr,"KV_ABANDON close_rc=%d\n",rc);
        }
    }
    void open(const std::string &path) {
        require(!ctx && !failed && !graphs,"already opened");
        receipt=path;
        k2rt_request req{1,0,0,0,sizeof api};
        uint32_t written=0;
        status(k2rt_tensor_get_api(&req,&api,&written));
        require(written==sizeof api && api.bytes==written && api.major==1 && api.minor==0,"tensor ABI");
        k2rt_tensor_options_v1 options{{64ull<<20,64ull<<20},K2RT_TENSOR_PD0,0};
        status(api.open(0,&options,&ctx));
        for(int j=0;j<TOTAL;++j) {
            const size_t rows=(j==K || j==V)?n:m, cols=(j<=V || j==PV)?d:n;
            status(api.alloc(ctx,rows,cols,K2RT_TENSOR_PD0,&ids[j]));
            host[j].resize(rows*cols);
        }
    }
    void finish() {
        require(ctx && !failed && graphs && pairs,"incomplete submission");
        for(auto &id:ids) status(api.release(ctx,&id));
        k2rt_tensor_stats_v1 s{};
        status(api.stats(ctx,&s));
        const auto &pd=s.pd[0];
        const int rc=api.close(&ctx);
        FILE *f=std::fopen(receipt.c_str(),"wb");
        require(f,"open receipt");
        auto u=[](uint64_t x){return static_cast<unsigned long long>(x);};
        int count=std::fprintf(f,
           "{\"pd\":0,\"graphs\":%llu,\"nodes\":%llu,\"waits\":%llu,\"pairs\":%llu,"
           "\"h2d\":%llu,\"d2h\":%llu,\"peak\":%llu,\"free\":%llu,\"capacity\":%llu,"
           "\"submit_ns\":%llu,\"wait_ns\":%llu,\"h2d_ns\":%llu,\"d2h_ns\":%llu,"
           "\"pd1_launches\":%llu,\"close_rc\":%d}\n",
           u(s.graphs),u(s.nodes),u(pd.waits),u(pairs),u(pd.h2d_bytes),u(pd.d2h_bytes),
           u(pd.peak_bytes),u(pd.free_bytes),u(pd.capacity),u(pd.submit_ns),u(pd.wait_ns),
           u(pd.h2d_ns),u(pd.d2h_ns),u(s.pd[1].launches),rc);
        require(!std::fclose(f) && count>0,"receipt write");
        require(!rc && !ctx && !s.failed && !s.handles && !s.storages &&
                !s.pd[1].launches && s.graphs==graphs && s.nodes==5*graphs &&
                pd.launches==s.nodes && pd.waits==graphs && pd.free_bytes==pd.capacity &&
                pd.d2h_bytes==graphs*4*m*(2*n+d),"resident accounting");
    }
    static void unpack(const uint8_t *p,float *out) {
        for(int group=0;group<8;++group,p+=34) {
            uint16_t h=p[0]+256u*p[1];
            int e=h>>10;
            require(e<31 || h==0x8000,"nonfinite or negative Q8 scale");
            float scale=e ? std::ldexp(float(1024+(h&1023)),e-25) : std::ldexp(float(h),-24);
            if (h==0x8000) scale=-0.f;
            for(int j=0;j<32;++j) {
                const int value=p[2+j];
                require(value!=128,"invalid Q8 signed lane");
                *out++=scale*(value<128?value:value-256);
            }
        }
    }
    // Queries are [time,group_size,272]. Each key/value row has one or
    // more consecutive Q8 heads. Multiple pages merge by log-sum-exp.
    Data attend(const Table &table,size_t start,size_t tokens,size_t group_size,
                size_t head,const std::vector<uint8_t> &queries,size_t tile=n) {
        require(ctx && !failed && tokens && group_size && group_size<=m &&
                tokens<=m/group_size && queries.size()==tokens*group_size*packed &&
                table.row_bytes%packed==0 && head<table.row_bytes/packed &&
                table.used>=tokens && start==table.used-tokens &&
                table.page_size>0 && tile>0 && tile<=n,"query layout");
        const size_t rows=tokens*group_size;
        std::fill(host[Q].begin(),host[Q].end(),0);
        for(size_t i=0;i<rows;++i) unpack(queries.data()+i*packed,host[Q].data()+i*d);
        upload(Q);
        Data merged(rows*d,0);
        std::vector<double> logz(rows,-std::numeric_limits<double>::infinity());
        for(size_t base=0;base<table.used;) {
            const size_t within=base%table.page_size;
            const size_t valid=std::min({tile,table.page_size-within,table.used-base});
            const auto &page=table.pages.at(base/table.page_size);
            for(int j:{K,V}) {
                std::fill(host[j].begin(),host[j].end(),0);
                Span span=(j==K)?page.k:page.v;
                require(span.ptr && span.stride>=table.row_bytes && span.length>=table.row_bytes &&
                    within+valid-1<=(span.length-table.row_bytes)/span.stride,"device page span");
                for(size_t i=0;i<valid;++i)
                    unpack(span.ptr+(within+i)*span.stride+head*packed,host[j].data()+i*d);
            }
            std::fill(host[MASK].begin(),host[MASK].end(),0);
            auto active=[&](size_t i){
                size_t end=start+i/group_size+1;
                return end>base ? std::min(valid,end-base) : size_t(0);
            };
            for(size_t i=0;i<rows;++i) {
                size_t len=active(i);
                if(len) std::fill_n(host[MASK].data()+i*n+len,n-len,-1.e8f);
            }
            launch();
            for(size_t i=0;i<rows;++i) {
                size_t len=active(i);
                if(!len) continue;
                const float *s=host[SCALED].data()+i*n, *p=host[P].data()+i*n;
                double max=*std::max_element(s,s+len), sum=0, prob=0;
                for(size_t j=0;j<len;++j) {
                    require(std::isfinite(s[j]) && std::abs(s[j])<1.e6f && p[j]>=0,"invalid score");
                    sum+=std::exp(s[j]-max);
                    prob+=p[j];
                }
                for(size_t j=len;j<n;++j) require(p[j]==0,"causal leak");
                require(std::abs(prob-1)<0.0005,"probability sum");
                double z=max+std::log(sum), peak=std::max(z,logz[i]);
                double a=std::exp(logz[i]-peak),b=std::exp(z-peak);
                for(size_t j=i*d;j<(i+1)*d;++j) {
                    merged[j]=float((a*merged[j]+b*host[PV][j])/(a+b));
                    require(std::isfinite(merged[j]),"invalid PV");
                }
                logz[i]=peak+std::log(a+b);
                pairs+=len;
            }
            base+=valid;
        }
        return merged;
    }
};
} // namespace k2rt::kv
