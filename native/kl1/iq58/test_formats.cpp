// SPDX-License-Identifier: Apache-2.0
#include "iq_route.hpp"
#include <cassert>
#include <iostream>
#ifdef NDEBUG
#error Assertions are required
#endif
using namespace k2rt::iq_route;
int main(){
    for(unsigned g:{22u,18u})for(unsigned d:{22u,18u}){
        Registry r; Weights w{};
        std::vector<unsigned char> raw[3];
        u64 off=0;
        for(unsigned j=0;j<3;j++){
            unsigned type=j==2?d:g;
            unsigned bytes=type==22?335872:401408;
            raw[j].resize(bytes*8);
            for(unsigned e=0;e<8;e++)raw[j][e*bytes]=8*j+e;
            w[j]={Role(j),14,type,j==2?512u:2048u,j==2?2048u:512u,8,off,
                    raw[j].size(),raw[j].data()};
            off+=raw[j].size();
        }
        auto check=[&](auto& v){return v.data==raw[unsigned(v.role)].data();};
        assert(r.bind(7,off,w,check)==(g==22 && d==22));
        bool legal=(g==22 || d==18);
        assert(r.bind(7,off,w,check,true)==legal);
        if(!legal)continue;
        std::vector<float> x(2048*64),c(8*64,0.125f);
        std::vector<int32_t> ids(8*64);
        for(unsigned i=0;i<64;i++){
            x[i*2048]=i+1;
            for(unsigned j=0;j<8;j++)ids[8*i+j]=int((j+i)%8);
        }
        std::vector<Block> out;
        auto run=[&](unsigned n,u64 cap){
            Batch b{14,n,7,ids.data(),c.data(),x.data(),8*n,8*n,2048*n};
            return r.choose(b,cap,[&](const Tensor& t,unsigned e,auto p,u64 size){
                return *p==8*unsigned(t.role)+e && size==t.bytes/8;
            },out);
        };
        assert(run(5,105523456)==Status::ok && out.size()==1);
        assert(out[0].bytes[4]==2*w[0].bytes && out[0].bytes[12]==w[2].bytes);
        assert(out[0].bytes[5]==(g==22?8256:1216) && out[0].bytes[13]==(d==22?8256:1216));
        auto cap=out[0].size;
        assert(run(5,cap-1)==Status::miss);
        assert(run(64,cap)==Status::ok && out.size()==13);
        raw[2][(d==22?82:98)+1]=124;
        assert(!r.bind(7,off,w,check,true));
    }
    std::cout<<"PASS host format contracts\n";
}
