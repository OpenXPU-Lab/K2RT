// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#ifdef __FAST_MATH__
#error IQ routing requires IEEE floating point
#endif

namespace k2rt::iq_route {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
using u64=std::uint64_t;
constexpr unsigned stride=82*(2048*512/256);
enum class Role { gate, up, down };
struct Tensor {
    Role role;
    unsigned layer, type, k, n, experts;
    u64 offset, bytes;
    const unsigned char* data;
};
using Weights=std::array<Tensor,3>;
struct Batch {
    unsigned layer, rows;
    u64 generation;
    const std::int32_t* ids;
    const float *coeff, *x;
    std::size_t id_count, coeff_count, x_count;
};
struct Block {
    unsigned row=0,m=0,wide=0;
    std::vector<std::int32_t> bank;
    std::array<u64,20> bytes{};
    u64 size=0;
    unsigned launches(bool scalar) const {
        return 43*m+2*unsigned(bank.size())-(scalar?0:6*wide);
    }
};
enum class Status { ok, miss, invalid };

class Registry {
    Weights w{};
    u64 gen=0;
    static bool valid(const Batch& b,unsigned experts){
        if(!b.ids || !b.coeff || !b.x || b.id_count!=8*b.rows ||
           b.coeff_count!=8*b.rows || b.x_count!=2048*b.rows ||
           (reinterpret_cast<std::uintptr_t>(b.ids)|reinterpret_cast<std::uintptr_t>(b.coeff)|
            reinterpret_cast<std::uintptr_t>(b.x))%4)return false;
        for(unsigned r=0;r<b.rows;r++){
            bool seen[256]={};double sum=0;
            for(unsigned j=8*r;j<8*r+8;j++){
                unsigned e=unsigned(b.ids[j]);
                if(e>=experts || seen[e] || !(b.coeff[j]>0 && b.coeff[j]<=1))return false;
                seen[e]=true;sum+=b.coeff[j];
            }
            if(std::abs(sum-1)>0x1p-19)return false;
            for(unsigned j=0;j<r;j++)if(!std::memcmp(b.x+2048*j,b.x+2048*r,8192))return false;
            for(unsigned j=2048*r;j<2048*(r+1);j++){
                std::uint32_t v;
                std::memcpy(&v,b.x+j,4);v&=0x7fffffff;
                if(v && (v<0x2b800000 || v>0x5f800000))return false;
            }
        }
        return true;
    }
    static constexpr u64 size_of(unsigned type){return type==22?stride:98*4096;}
    void layout(Block& b) const {
        auto g=w[0].type,d=w[2].type;
        u64 m=b.m,n=b.bank.size();
        b.bytes={m*8192,m*256,m*16384,m*8192,n*2*size_of(g),g==22?8256u:1216u,m*65536,m*256,m*256,
           2097152,m*4194304,m*32768,n*size_of(d),d==22?8256u:1216u,m*131072,m*2048,m*2048,1048576,m*2097152,m*65536};
        for(auto v:b.bytes)b.size+=(v+767)&~u64(255);
    }
public:
    Registry()=default;
    Registry(const Registry&)=delete;
    Registry& operator=(const Registry&)=delete;
    void clear(){gen=0;w={};}
    // Bind immutable, contiguous, borrowed views in one source. Check against a trusted
    // manifest supplied by the graph owner, never against identities inferred from the request.
    template<class Check>
    bool bind(u64 generation,u64 source_bytes,const Weights& views,Check verify,bool allow_xxs=false){
        clear();
        if(!generation || (views[0].type==18 && views[2].type!=18) ||
           (!allow_xxs && (views[0].type==18 || views[2].type==18)))return false;
        for(unsigned i=0;i<3;i++){
            auto& t=views[i];
            if(t.role!=Role(i) || t.layer!=views[0].layer || (t.type!=22 && t.type!=18) || (i==1 && t.type!=views[0].type) ||
               t.k!=(i==2?512u:2048u) || t.n!=(i==2?2048u:512u) ||
               t.experts!=views[0].experts || t.experts<8 || t.experts>256 ||
               t.bytes!=size_of(t.type)*t.experts || t.offset>source_bytes ||
               t.bytes>source_bytes-t.offset || !t.data)return false;
            for(unsigned j=0;j<i;j++){
                auto& v=views[j];
                if(t.offset<v.offset+v.bytes && v.offset<t.offset+t.bytes)return false;
            }
            if(!verify(t))return false;
            for(u64 j=1;j<t.bytes;j+=(t.type==22?82:98))if((t.data[j]&124)==124)return false;
        }
        w=views;gen=generation;return true;
    }
    // No partial coverage. Each block keeps the original row interval and has
    // a natural consecutive four-row reuse. The parent owns sequencing and fences.
    template<class Check>
    Status choose(const Batch& b,u64 available,Check verify_piece,std::vector<Block>& out) const {
        out.clear();
        if(!gen || b.generation!=gen)return Status::invalid;
        if(b.layer!=w[0].layer || b.rows<4 || b.rows>64 || !valid(b,w[0].experts))return Status::miss;
        struct Cost { unsigned blocks=100,ops=0; };
        std::vector<Block> best(b.rows);
        std::vector<Cost> costs(b.rows+1);costs[b.rows]={0,0};
        for(unsigned r=b.rows;r-->0;){
            unsigned last[256]={},run[256]={},wide=0;
            for(unsigned m=1;m<=32 && r+m<=b.rows;m++){
                for(unsigned i=8*(r+m-1);i<8*(r+m);i++){
                    unsigned e=unsigned(b.ids[i]);
                    run[e]=(last[e]+1==m?run[e]:0)+1;last[e]=m;
                    if(run[e]==4){++wide;run[e]=0;}
                }
                if(!wide || costs[r+m].blocks==100)continue;
                Block t;t.row=r;t.m=m;t.wide=wide;
                for(unsigned e=0;e<w[0].experts;e++)if(last[e])t.bank.push_back(int(e));
                layout(t);
                if(t.size>available || t.launches(true)>=2048)continue;
                Cost c{costs[r+m].blocks+1,costs[r+m].ops+t.launches(false)};
                auto prev=costs[r];
                if(c.blocks<prev.blocks || (c.blocks==prev.blocks && c.ops<prev.ops)){
                    best[r]=t;costs[r]=c;
                }
            }
        }
        if(costs[0].blocks==100)return Status::miss;
        std::vector<Block> plan;
        bool checked[256]={};
        for(unsigned r=0;r<b.rows;r+=best[r].m){
            for(unsigned e:best[r].bank)if(!checked[e]){
                for(auto& t:w)if(!verify_piece(t,e,t.data+u64(e)*size_of(t.type),size_of(t.type)))return Status::invalid;
                checked[e]=true;
            }
            plan.push_back(best[r]);
        }
        out.swap(plan);return Status::ok;
    }
};
} // namespace k2rt::iq_route
