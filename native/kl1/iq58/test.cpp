// SPDX-License-Identifier: Apache-2.0
#include "iq_route.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#ifdef NDEBUG
#error Tests require assertions
#endif
using namespace k2rt::iq_route;
int main(){
    constexpr unsigned e=16;
    constexpr u64 len=stride*e;
    std::vector<unsigned char> bytes(3*len,0);
    Weights w{};
    for(unsigned i=0;i<3;i++){
        for(unsigned j=0;j<e;j++)bytes[i*len+j*stride]=1+i*e+j;
        w[i]={Role(i),91,22,i==2?512u:2048u,i==2?2048u:512u,e,i*len,len,bytes.data()+i*len};
    }
    const auto reference=bytes;
    auto full=[&](const Tensor& t){
        return t.offset==unsigned(t.role)*len &&
            std::memcmp(t.data,reference.data()+t.offset,t.bytes)==0;
    };
    unsigned checks=0;
    auto part=[&](const Tensor& t,unsigned id,const unsigned char* p,u64 size){
        ++checks;
        return size==stride && std::memcmp(p,reference.data()+unsigned(t.role)*len+id*stride,size)==0;
    };
    Registry reg;
    auto bind=[&](Weights v){return reg.bind(12,bytes.size(),v,full);};
    auto v=w;
    std::swap(v[0],v[1]);assert(!bind(v));
    v=w;v[2].type=18;assert(!bind(v));
    v=w;v[0].offset=UINT64_MAX;assert(!bind(v));
    v=w;v[0].offset=v[1].offset;assert(!bind(v));
    v=w;v[2].layer++;assert(!bind(v));
    v=w;v[2].k=2048;assert(!bind(v));
    v=w;v[0].bytes--;assert(!bind(v));
    bytes[1]=124;assert(!reg.bind(12,bytes.size(),w,[](auto&){return true;}));bytes[1]=0;
    assert(bind(w));
    std::vector<float> x(64*2048),c(64*8,0.125f);
    std::vector<std::int32_t> ids(64*8);
    for(unsigned i=0;i<64;i++){
        x[2048*i]=float(i+1);
        for(unsigned j=0;j<8;j++)ids[8*i+j]=(i+j)%8;
    }
    std::vector<Block> plan;
    auto test=[&](unsigned n,u64 budget=105523456,u64 generation=12){
        checks=0;
        Batch b{w[0].layer,n,generation,ids.data(),c.data(),x.data(),n*8,n*8,n*2048};
        auto rc=reg.choose(b,budget,part,plan);
        if(rc!=Status::ok){assert(plan.empty());return rc;}
        unsigned r=0;
        for(const auto& t:plan){
            assert(t.row==r && t.m>=4 && t.m<=32 && t.size<=budget && t.wide);
            u64 size=0;for(auto z:t.bytes)size+=512+256*((z+255)/256);
            assert(size==t.size);
            std::array<unsigned,e> runs{};
            std::array<bool,e> seen{};
            unsigned wide=0;
            for(unsigned row=r;row<r+t.m;row++)for(unsigned j=0;j<e;j++){
                auto start=ids.begin()+8*row;
                if(std::find(start,start+8,int(j))==start+8){runs[j]=0;continue;}
                seen[j]=true;wide+=(++runs[j]%4==0);
            }
            std::vector<std::int32_t> bank;
            for(unsigned j=0;j<e;j++)if(seen[j])bank.push_back(j);
            assert(t.bank==bank && wide==t.wide && t.launches(false)+6*wide==t.launches(true));
            r+=t.m;
        }
        assert(r==n);
        return rc;
    };
    for(unsigned n=1;n<=64;n++){
        assert(test(n)==(n<4?Status::miss:Status::ok));
        if(n>=4)assert(plan.size()==(n+13)/14 && checks==24);
    }
    assert(test(5)==Status::ok);
    auto budget=plan[0].size;
    assert(test(5,budget-1)==Status::miss && !checks);
    assert(test(5,budget)==Status::ok);
    assert(test(64,budget)==Status::ok && plan.size()==13);
    assert(test(64,budget,13)==Status::invalid);
    bytes[2*len+4*stride+5]=1;
    assert(test(64)==Status::invalid);
    bytes[2*len+4*stride+5]=0;
    ids[1]=0;assert(test(5)==Status::miss);ids[1]=1;
    c[0]=0;assert(test(5)==Status::miss);c[0]=0.125f;
    x[1]=0x1p-41f;assert(test(5)==Status::miss);x[1]=0x1p-40f;assert(test(5)==Status::ok);
    x[1]=std::numeric_limits<float>::quiet_NaN();assert(test(5)==Status::miss);x[1]=0;
    x[2048]=1;assert(test(5)==Status::miss);x[2048]=2;
    for(unsigned i=0;i<ids.size();i++)ids[i]=i%e;
    assert(test(64)==Status::miss && !checks);
    for(auto& t:w)t.layer=202;
    assert(bind(w));
    for(unsigned i=0;i<ids.size();i++)ids[i]=i%8;
    assert(test(5)==Status::ok);
    reg.clear();assert(test(5)==Status::invalid);
    std::cout<<"host-only registry, identity, actual rows, capacity and negative controls passed\n";
}
