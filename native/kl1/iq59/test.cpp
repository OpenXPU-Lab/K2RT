// SPDX-License-Identifier: Apache-2.0
#include "graph.hpp"
#include <cassert>
#include <fstream>
#include <iostream>
#include <set>
#ifdef NDEBUG
#error Assertions required
#endif
using namespace k2rt::iq59host;

struct Parent {
    unsigned refs=0;
    u64 epoch=7,slot=99,cap=64u<<20;
    bool active=true;
    Stamp key(){
        return {this,epoch,slot,cap,[](void* p){++static_cast<Parent*>(p)->refs;},
            [](void* p){--static_cast<Parent*>(p)->refs;},
            [](void* p,u64 e,u64 s,u64 c){
                auto& t=*static_cast<Parent*>(p);
                return t.active && t.epoch==e && t.slot==s && t.cap==c;
            }};
    }
};
void test(Wire wire){
    assert(field(wire,0)==31 && field(wire,1)==5 && field(wire,2)==8);
    Parent owner;
    Weights w{};
    std::array<std::vector<unsigned char>,3> data;
    u64 offset=0;
    for(unsigned j=0;j<3;j++){
        unsigned t=unsigned(field(wire,j==2?4:3));
        unsigned stride=t==22?335872:401408;
        data[j].resize(8*stride);
        for(unsigned e=0;e<8;e++)data[j][e*stride]=8*j+e;
        w[j]={Role(j),31,t,j==2?512u:2048u,j==2?2048u:512u,8,offset,data[j].size(),data[j].data()};
        offset+=data[j].size();
    }
    auto verify=[&](const Tensor& t){return t.data==data[unsigned(t.role)].data();};
    auto original=[](unsigned layer){return layer<17;};
    auto piece=[](const Tensor& t,unsigned e,const unsigned char* p,u64 n){
        return n*8==t.bytes && p==t.data+e*n && p[0]==8*unsigned(t.role)+e;
    };
    auto fresh=[&](Binding& b){
        return b.open(wire,wire,owner.key(),offset,w,verify,original);
    };
    Binding b;
    auto changed=wire;changed[64]^=1;
    assert(!b.open(changed,wire,owner.key(),offset,w,verify,original));
    assert(!b.open(wire,wire,owner.key(),offset,w,verify,[](unsigned){return true;}));
    assert(fresh(b) && owner.refs==1);
    auto current=std::make_shared<Key>(owner.key());
    assert(b.matches(wire,current,31,5,w,true,original));
    assert(!b.matches(wire,current,31,5,w,false,original));
    auto swapped=w;std::swap(swapped[0],swapped[1]);
    assert(!b.matches(wire,current,31,5,swapped,true,original));
    assert(!b.matches(wire,current,32,5,w,true,original));
    assert(!b.reusable(changed,current));
    std::array<int32_t,40> ids{};
    std::vector<float> x(5*2048),y(x.size(),-1),c(40,0.125f);
    for(unsigned r=0;r<5;r++){
        x[r*2048]=float(r+1);
        for(unsigned j=0;j<8;j++)ids[8*r+j]=(j+3*r)%8;
    }
    Batch input{31,5,7,ids.data(),c.data(),x.data(),40,40,x.size()};
    unsigned cpu_calls=0,offers=0;
    auto cpu=[&](const Batch&,float* dest){
        ++cpu_calls;std::fill_n(dest,y.size(),-2.0f);return true;
    };
    // Test-only markers. Each source slot is scattered back once before reducing.
    auto offer=[&](const Batch& a,const std::vector<Block>& plan,float* dest){
        ++offers;
        assert(plan.size()==1 && plan[0].wide==8 && plan[0].m==5);
        assert(plan[0].launches(true)==231 && plan[0].launches(false)==183);
        std::array<unsigned,40> values{};
        for(int e:plan[0].bank)for(unsigned j=0;j<40;j++)if(a.ids[j]==e){
            assert(!values[j]);values[j]=unsigned(e)+1;
        }
        for(unsigned r=0;r<5;r++){
            unsigned code=0;
            for(unsigned j=0;j<8;j++)code=(code*11+values[r*8+j])%65521;
            std::fill_n(dest+r*2048,2048,float(code));
        }
        return 0;
    };
    auto run=[&](Binding& r,auto fn){return r.dispatch(input,y.data(),y.size(),piece,fn,cpu);};
    for(int pass=0;pass<2;pass++){
        assert(run(b,offer)==Result::hit && !cpu_calls);
        for(unsigned r=0;r<5;r++){
            unsigned expected=0;
            for(unsigned j=0;j<8;j++)expected=(expected*11+ids[8*r+j]+1)%65521;
            assert(y[2048*r]==float(expected));
        }
        std::rotate(ids.begin(),ids.begin()+8,ids.end());
    }
    x[0]=x[2048];
    assert(run(b,offer)==Result::fallback && cpu_calls==1 && offers==2);
    x[0]=1;
    assert(run(b,[](auto&,auto&,float*){return 1;})==Result::fallback && cpu_calls==2);
    auto old=y;
    assert(run(b,[](auto&,auto&,float* out){out[0]=55;return -1;})==Result::stop);
    assert(y==old && cpu_calls==2 && run(b,offer)==Result::stop && offers==2);
    b.retire();current.reset();
    assert(!owner.refs && !fresh(b));
    for(int mode=0;mode<4;mode++){
        Parent prev=owner;
        Binding cached;assert(fresh(cached));
        auto live=std::make_shared<Key>(owner.key());
        if(mode==0)owner.cap--;
        if(mode==1)owner.epoch++;
        if(mode==2)owner.slot++;
        if(mode==3)owner.active=false;
        assert(!cached.reusable(wire,live) && run(cached,offer)==Result::stop);
        assert(cpu_calls==2 && offers==2);
        cached.retire();live.reset();assert(!owner.refs);
        owner=prev;
    }
    Binding rebuilt;assert(fresh(rebuilt));
    assert(run(rebuilt,offer)==Result::hit && offers==3 && cpu_calls==2);
    data[2][0]^=1;
    assert(run(rebuilt,offer)==Result::stop && offers==3);
    rebuilt.retire();assert(!owner.refs);
    data[2][0]^=1;
    // Simulate the parent's graph-result lifetime, including asymmetric
    // retention of the old graph while a new registration is created.
    Attachment graph;
    unsigned builds=0;
    auto make=[&](Attachment&){++builds;};
    auto reg=std::make_shared<Binding>();
    assert(fresh(*reg));
    auto token=std::make_shared<Key>(owner.key());
    assert(!graph.attach(reg,wire,token,31,5,w,false,original,make));
    assert(!graph.attach(reg,wire,token,31,5,w,true,[](unsigned){return true;},make));
    assert(graph.attach(reg,wire,token,31,5,w,true,original,make));
    assert(graph.reusable(true,reg,wire,token,31,5,w,true,original));
    assert(!graph.reusable(false,reg,wire,token,31,5,w,true,original));
    assert(!graph.reusable(true,reg,changed,token,31,5,w,true,original));
    assert(!graph.reusable(true,reg,wire,token,31,5,swapped,true,original));
    assert(graph.evaluate(input,y.data(),y.size(),piece,offer,cpu)==Result::hit);
    auto cold=std::make_shared<Binding>();assert(fresh(*cold));
    assert(!graph.reusable(true,cold,wire,token,31,5,w,true,original));
    reg.reset();assert(owner.refs==3);
    graph.reset_after_drain();assert(owner.refs==2);
    assert(graph.attach(cold,wire,token,31,5,w,true,original,make));
    x[0]=x[2048];
    assert(graph.evaluate(input,y.data(),y.size(),piece,offer,cpu)==Result::fallback);
    assert(builds==2 && cpu_calls==3 && offers==4);
    owner.cap--;
    assert(!graph.reusable(true,cold,wire,token,31,5,w,true,original));
    assert(graph.evaluate(input,y.data(),y.size(),piece,offer,cpu)==Result::stop);
    cold.reset();token.reset();graph.reset_after_drain();assert(!owner.refs);
    ++owner.cap;
    // A callback may see a cancellation before it returns. Never publish
    // a partially filled result or perform a second fallback in this case.
    x[0]=1;
    for(int mode=0; mode<8; ++mode){
        Binding active; assert(fresh(active));
        const auto snapshot=y;
        unsigned tries=0, retries=0;
        auto try_device=[&](const Batch&,const std::vector<Block>&,float* tmp){
            ++tries;
            if(mode==0){
                auto nested=active.dispatch(input,y.data(),y.size(),piece,offer,cpu);
                assert(nested==Result::stop);
            }
            if(mode==1)active.retire();
            if(mode==2)owner.active=false;
            if(mode==3)return 1;
            if(mode==4)throw std::runtime_error("submission");
            if(mode==5)return 0;
            if(mode==6)return 2;
            if(mode==7)return 1;
            std::fill_n(tmp,y.size(),12.f);
            return 0;
        };
        auto other=[&](const Batch&,float* tmp){
            ++retries;
            if(mode==3)active.retire();
            if(mode==7)return false;
            std::fill_n(tmp,y.size(),13.f);
            return true;
        };
        assert(active.dispatch(input,y.data(),y.size(),piece,try_device,other)==Result::stop);
        assert(tries==1 && retries==unsigned(mode==3 || mode==7));
        owner.active=true;
        assert(y==snapshot && run(active,offer)==Result::stop);
        active.retire();assert(owner.refs==0);
    }
}
int main(int argc,char** argv){
    assert(argc==2);
    std::ifstream f(argv[1],std::ios::binary);
    std::set<std::pair<u64,u64>> types;
    for(int i=0;i<3;i++){
        Wire w{};assert(f.read(reinterpret_cast<char*>(w.data()),w.size()));
        types.emplace(field(w,3),field(w,4));
        test(w);
    }
    assert(f.peek()==EOF && types.size()==3);
    std::cout<<"PASS 3 host shapes, Top8 scatter, reuse, miss, stop, cold rebuild\n";
}
