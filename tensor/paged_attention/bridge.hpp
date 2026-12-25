#pragma once
#include "paged.hpp"
#include <memory>

namespace k2rt::paged_q8 {
// Diagnostic integration after GGML layout checks, mask audit and CPU oracle.
// One object per sequence. Owner methods are synchronous and throw on failure.
// Creation assigns an immutable page permutation per layer. All page bindings,
// stream ownership, admission and failure quarantine stay outside this helper.
template<class Owner,bool QueryTile=false>
class Bridge {
    Owner &owner;
    std::vector<std::unique_ptr<Cache>> layers;
    bool busy=false;
public:
    uint64_t words=0;
    float max_error=0;
    Bridge(Owner &owner,const std::vector<std::vector<uint32_t>> &slots,unsigned page=256)
        :owner(owner) {
        require(!slots.empty(),"missing layer map");
        for(const auto &map:slots) {
            auto cache=std::make_unique<Cache>(page,4,6,map);
            require(owner.capacity(layers.size())>=cache->arena_size(),"arena extent");
            layers.emplace_back(std::move(cache));
        }
    }
    // Uses the same argument order as examples/bonsai/device/tiled.hpp.
    template<class Tensor,class Pack>
    void apply(const kv::Table &table,size_t start,size_t count,size_t layer,
               Tensor *q,Tensor *out,Pack pack) {
        require(!busy && layer<layers.size() && table.used>=count && table.used-count==start &&
                count && count<=128 && q && out && q->data && out->data &&
                q->ne[0]==256 && size_t(q->ne[1])==count && q->ne[2]==24 &&
                q->nb[0]==4 && q->nb[1]>=1024 && q->nb[2]>=1024 &&
                out->ne[0]==256 && out->ne[1]==24 && size_t(out->ne[2])==count &&
                out->nb[0]==4 && out->nb[1]==1024 && out->nb[2]==24576,"sequence shape");
        busy=true;
        Cache &cache=*layers.at(layer);
        cache.truncate(start);
        cache.append(table,[&](size_t off,const uint8_t *src,size_t n){
            return owner.write(layer,off,src,n);
        });
        float *ref=static_cast<float*>(out->data);
        std::vector<float> staged(count*24*256);
        constexpr size_t chunk=QueryTile?128:8;
        for(size_t offset=0;offset<count;offset+=chunk) {
            size_t n=std::min(chunk,count-offset);
            Bytes q8(n*24*272);
            for(size_t t=0;t<n;++t) for(size_t h=0;h<24;++h) {
                auto p=static_cast<const uint8_t*>(q->data)+(offset+t)*q->nb[1]+h*q->nb[2];
                pack(reinterpret_cast<const float*>(p),q8.data()+(t*24+h)*272,256);
            }
            std::vector<float> y;
            if constexpr(QueryTile) {
                if(n>1) y=cache.attend_query_tile(start+offset,n,q8,[&](const Bytes &req,size_t words){
                    return owner.submit_query_tile(layer,req,words);
                });
            }
            if(y.empty()) y=cache.attend(start+offset,n,q8,[&](const Bytes &req,size_t words){
                return owner.submit(layer,req,words);
            });
            std::copy(y.begin(),y.end(),staged.begin()+offset*24*256);
        }
        for(size_t i=0;i<staged.size();++i) {
            float delta=std::abs(staged[i]-ref[i]);
            require(std::isfinite(ref[i]) && delta<=0.0005f*(1+std::abs(ref[i])),"PV mismatch");
            max_error=std::max(delta,max_error);
        }
        std::copy(staged.begin(),staged.end(),ref);
        words+=staged.size();
        busy=false;
    }
};
} // namespace k2rt::paged_q8
