// SPDX-License-Identifier: Apache-2.0
// Offline Native17 ABI trace oracle with synthetic data and mocked device calls.
#include "moe45.h"
#include "dispatch.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <vector>
using V=Moe45View;
using A=k2rt_v04_arg;
using std::size_t;
constexpr uint32_t pd=0;
constexpr uint64_t handles[]={1,0,2,3,4,5,6,7,8,9,10};
using Blob=std::vector<unsigned char>;
static uint64_t end_offset=256;
static std::map<uint64_t,Blob> blobs;
static V reserve(uint64_t bytes) {
    V v{91,end_offset,bytes};
    blobs.emplace(v.offset,Blob(bytes));
    end_offset+=(bytes+255)/256*256+512;
    return v;
}
static V slice(V v,size_t slot,size_t bytes,size_t stride=0) {
    const auto off=slot*(stride?stride:bytes);
    assert(off+bytes<=v.bytes);
    return {v.id,v.offset+off,bytes};
}
static V views[5*20], weights[40*2], scratch[16];
static uint32_t ids[40];
static float x[5*2048],coef[40],y[5*2048],expected_y[5*2048];
constexpr size_t jobs[2][4]={{5,9,17,25},{15,16,24,32}};

static unsigned char* fixture_data(V view) {
    auto it=blobs.upper_bound(view.offset);
    assert(it!=blobs.begin());
    --it;
    const auto delta=view.offset-it->first;
    assert(delta+view.bytes<=it->second.size());
    return it->second.data()+delta;
}

static void put_float(unsigned char* out, size_t index, float value) {
    std::memcpy(out+index*sizeof(float),&value,sizeof(value));
}

// Use an exactly representable unit scale with a positive first peak of 127.
static void make_activation(unsigned char* activation,V q,V ar,size_t k,size_t seed) {
    for(size_t g=0;g<k/32;++g) {
        int sum=0;
        for(size_t i=0;i<32;++i) {
            const int value=(g%8==0 && i==0)?127:1+static_cast<int>((g+i+seed)%97);
            put_float(activation,g*32+i,static_cast<float>(value));
            fixture_data(q)[64*g+i]=static_cast<unsigned char>(-value);
            sum-=value;
        }
        put_float(fixture_data(ar),g,static_cast<float>(sum));
    }
    for(size_t b=0;b<k/256;++b)put_float(fixture_data(ar),k/32+b,-1.0f);
}

static void fixture() {
    std::map<uint32_t,std::array<V,2>> unique;
    for(size_t i=0;i<40;++i)ids[i]=static_cast<uint32_t>(i);
    for(auto i:jobs[0]) ids[i]=100;
    ids[36]=100; // Fifth occurrence exercises the M1 tail.
    for(auto i:jobs[1]) ids[i]=101;
    for(size_t r=0;r<5;++r) {
        auto v=views+20*r;
        for(size_t i=0;i<20;++i)
            if(i!=12 && i!=14) v[i]=(i>=2 && i<=5 && r)?views[i]:reserve(main41::slot_bytes[i]);
        make_activation(fixture_data(v[0]),v[6],v[7],2048,r);
        std::memcpy(x+r*2048,fixture_data(v[0]),8192);
        std::fill_n(coef+r*8,8,0.125f);
        std::memcpy(fixture_data(v[1]),coef+r*8,32);
        for(size_t j=0;j<2048;++j)expected_y[r*2048+j]=static_cast<float>(1+r*2048+j);
        std::memcpy(fixture_data(v[19]),expected_y+r*2048,8192);
        for(size_t s=0;s<8;++s) {
            const size_t i=r*8+s;
            if(!unique.count(ids[i])) unique[ids[i]]={reserve(1196032),reserve(598016)};
            std::copy_n(unique.at(ids[i]).begin(),2,weights+2*i);
            make_activation(fixture_data(v[17])+s*512*sizeof(float),
                            slice(v[9],s,3072),slice(v[10],s,128,256),512,i);
            for(size_t d=0;d<2;++d) {
                const size_t n=d?2048:1024,k=d?512:2048;
                const auto p=slice(v[d?15:13],s,k*n/8);
                std::fill_n(fixture_data(p),p.bytes,static_cast<unsigned char>(1+i));
                const auto o=slice(v[d?18:16],s,n*4);
                for(size_t j=0;j<n;++j)put_float(fixture_data(o),j,static_cast<float>(1+i+j));
            }
        }
    }
    for(size_t j=0;j<2;++j) for(size_t d=0;d<2;++d) {
        const size_t n=d?2048:1024,k=d?512:2048, ar_bytes=d?128:320;
        auto z=scratch+j*8+d*4;
        z[0]=reserve(k*32);z[1]=reserve(4*ar_bytes);z[2]=reserve(k*n/2);z[3]=reserve(n*16);
        for(size_t lane=0;lane<4;++lane) {
            const auto i=jobs[j][lane],s=i%8;
            const auto v=views+20*(i/8);
            const auto q=d?slice(v[9],s,3072):v[6];
            const auto ar=d?slice(v[10],s,128,256):v[7];
            const auto p=slice(v[d?15:13],s,k*n/8);
            const auto o=slice(v[d?18:16],s,n*4);
            std::memcpy(fixture_data(z[1])+ar_bytes*lane,fixture_data(ar),ar_bytes);
            for(size_t g=0;g<k/32;++g)
                std::memcpy(fixture_data(z[0])+1024*g+32*lane,fixture_data(q)+64*g,32);
            for(size_t panel=0;panel<p.bytes/128;++panel)
                std::memcpy(fixture_data(z[2])+512*panel+128*lane,fixture_data(p)+128*panel,128);
            std::memcpy(fixture_data(z[3])+4*n*lane,fixture_data(o),4*n);
        }
    }
}

struct Entry { uint64_t kernel; std::vector<A> args; };
struct k2rt_v04_session {
    k2rt_v04_report state{};
    std::vector<Entry> planned;
    size_t issued=0,groups=0,folds=0,posts=0;
    int fault=0;
    bool mixed=false;
    k2rt_v04_session(){state.pd_mask=state.pinned_mask=1;state.allocations=1;state.bindings=10;}
};
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session* s,k2rt_v04_report* state){
    *state=s->state;
    if(state->waits==4 && s->fault==2 && ++s->posts==3) ++state->bindings;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session* s,uint32_t domain,uint64_t kernel,
                                                 const A* a,size_t count){
    assert(domain==pd && !s->issued && !s->state.h2d_bytes && count<=17);
    s->planned.push_back({kernel,{a,a+count}});
    return K2RT_OK;
}
static void check(A a,V v) {
    assert(a.kind==K2RT_V04_PTR && !a.reserved && a.value==v.id && v.id==91 &&
           a.bytes==v.bytes && a.offset==v.offset && !(v.offset%256));
}
static void scalar(A a,uint32_t u){
    assert(a.kind==K2RT_V04_U32 && !a.reserved && !a.bytes && !a.offset && a.value==u);
}
static const unsigned char* data(V v){
    auto it=blobs.upper_bound(v.offset);assert(it!=blobs.begin());--it;
    const auto delta=v.offset-it->first;
    assert(delta+v.bytes<=it->second.size());
    return it->second.data()+delta;
}
// Verify all per-lane gather/scatter arguments and M4 physical transposition
// against the five synthetic rows. Device calls are simulated.
static void verify(k2rt_v04_session* s,uint64_t kernel,const A* a,size_t count) {
    const size_t stage=s->state.waits;
    const bool down=stage>=2;
    const size_t n=down?2048:1024,k=down?512:2048;
    const size_t count1=s->mixed?77:85;
    const size_t p=s->issued-(down?5+count1:0)-(stage%2?5:0);
    auto row=[](size_t i){return views+20*(i/8);};
    auto q=[&](size_t i){ return down?slice(row(i)[9],i%8,3072):row(i)[6]; };
    auto ar=[&](size_t i){ return down?slice(row(i)[10],i%8,128,256):row(i)[7]; };
    auto out=[&](size_t i){return slice(row(i)[down?18:16],i%8,n*4);};
    auto partial=[&](size_t i){return slice(row(i)[down?15:13],i%8,k*n/8);};
    if(stage%2==0){
        assert(p<5 && count==6 && kernel==(down?5u:1u));
        auto v=views+20*p;
        check(a[0],v[down?17:0]);
        for(size_t t=0;t<3;++t)check(a[1+t],v[(down?9:6)+t]);
        scalar(a[4],k);scalar(a[5],n);
    } else if(p>=count1-5){
        assert(count==4 && kernel==4);
        auto v=views+20*(p+5-count1);
        check(a[0],v[down?18:16]);check(a[1],v[1]);check(a[2],v[down?19:17]);scalar(a[3],down);
    } else if(s->mixed && p<8){
        const auto& j=jobs[p/4];auto z=scratch+8*(p/4)+4*down;
        const auto w=weights[2*j[0]+down];
        assert(kernel==7+p%4);
        scalar(a[count-2],k);scalar(a[count-1],n);
        if(p%4==0){
            assert(count==12);++s->groups;
            for(size_t t=0;t<4;++t) {
                auto i=j[t];
                check(a[t],q(i));check(a[4+t],ar(i));
                assert(!std::memcmp(data(z[1])+ar(i).bytes*t,data(ar(i)),ar(i).bytes));
                for(size_t g=0;g<k/32;++g) {
                    assert(!std::memcmp(data(z[0])+1024*g+32*t,data(q(i))+64*g,32));
                    for(size_t c=0; c<n/32; ++c) {
                        const auto offset=128*(c*(k/32)+g);
                        assert(!std::memcmp(data(z[2])+4*offset+t*128,data(partial(i))+offset,128));
                    }
                }
            }
            check(a[8],z[0]);check(a[9],z[1]);
        } else if(p%4==1){
            assert(count==5);check(a[0],z[0]);check(a[1],slice(w,0,k*n/2));check(a[2],z[2]);
        } else if(p%4==2){
            assert(count==6);check(a[0],z[2]);check(a[1],w);check(a[2],z[1]);check(a[3],z[3]);
        } else {
            assert(count==7);check(a[0],z[3]);
            for(size_t t=0;t<4;++t) {
                check(a[1+t],out(j[t]));
                assert(!std::memcmp(data(z[3])+4*n*t,data(out(j[t])),4*n));
            }
        }
    } else {
        size_t i=(p-(s->mixed?8:0))/2;
        if(s->mixed) for(size_t skip:{5,9,15,16,17,24,25,32}) if(i>=skip)++i;
        assert(i<40);
        const auto w=weights[2*i+down];
        check(a[0],partial(i));
        if(p%2==0){
            assert(count==17 && kernel==2);
            check(a[1],slice(w,0,k*n/2));check(a[2],q(i));
            const uint32_t s13[]={uint32_t(k),uint32_t(n),1,0,uint32_t(n),2,8,0x3f800000,0x3f800000,0x3f800000,1};
            for(size_t t=0;t<11;++t)scalar(a[3+t],s13[t]);
            check(a[14],row(i)[down?4:3]);scalar(a[15],0);check(a[16],row(i)[5]);
        }else{
            assert(count==6 && kernel==(down?3u:6u));++s->folds;
            check(a[1],w);check(a[2],ar(i));check(a[3],out(i));scalar(a[4],k);scalar(a[5],n);
        }
    }
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session* s,uint32_t domain,uint64_t kernel,
                                        const A* a,size_t count) {
    assert(domain==pd && s->planned.size()==(s->mixed?164:180));
    const auto& pre=s->planned.at(s->issued);
    assert(kernel==pre.kernel && pre.args.size()==count && !std::memcmp(pre.args.data(),a,count*sizeof(A)));
    verify(s,kernel,a,count);
    ++s->issued;
    ++s->state.launch_attempts;
    s->state.pending_mask=1;
    if(s->fault==1 && s->issued==7)return K2RT_BACKEND;
    ++s->state.launches;
    s->state.launch_ns+=5;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session* s,uint32_t domain) {
    assert(domain==pd && s->state.pending_mask==1 && s->state.waits<4);
    size_t ends[]={5,90,95,180};
    if(s->mixed){ends[1]=82;ends[2]=87;ends[3]=164;}
    if(s->fault!=1)assert(s->issued==ends[s->state.waits]);
    s->state.pending_mask=0;
    ++s->state.waits;
    s->state.wait_ns+=11;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session* s,uint32_t domain,uint64_t id,
                                        uint64_t off,const void* src,uint64_t bytes) {
    assert(domain==pd && !s->state.pending_mask && id==91);
    assert(bytes==blobs.at(off).size() && !std::memcmp(blobs.at(off).data(),src,bytes));
    s->state.h2d_bytes+=bytes;
    s->state.upload_ns+=7;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session* s,uint32_t domain,uint64_t id,
                                          uint64_t off,void* dst,uint64_t bytes) {
    assert(domain==pd && !s->state.pending_mask && id==91 && bytes==blobs.at(off).size());
    std::memcpy(dst,blobs.at(off).data(),bytes);
    if(s->fault==3 && off==views[4*20+17].offset) std::fill_n(static_cast<float*>(dst)+7*512,256,0x1p-61f);
    if(s->fault==4 && off==views[4*20+9].offset) static_cast<unsigned char*>(dst)[7*3072]=128;
    if(s->fault==5 && off==views[4*20+19].offset) static_cast<float*>(dst)[2047]=std::numeric_limits<float>::infinity();
    s->state.d2h_bytes+=bytes;
    s->state.download_ns+=9;
    return K2RT_OK;
}
int main() {
    fixture();
    Moe45Result out{};
    auto run=[&](uint32_t arm,int expected,int fault=0,uint32_t cap=2) {
        k2rt_v04_session s;
        s.fault=fault;s.mixed=arm;
        std::fill_n(y,5*2048,-123.0f);
        auto rc=k2rt_moe45_run(&s,pd,7,arm,5,cap,handles,views,weights,ids,scratch,x,coef,y,&out);
        if(rc!=expected)std::fprintf(stderr,"rc %d expected %d dispatch %d launches %lu repair %u/%u\n",
                    rc,expected,out.dispatch_status,out.launches,out.x_zero_words,out.h_zero_words);
        assert(rc==expected);
        if(!rc){
            assert(!std::memcmp(y,expected_y,sizeof(y)));
            assert(out.launches==(arm?164:180) && out.launch_attempts==out.launches && out.waits==4);
            assert(!out.owner_must_retire && out.wsd_hits==40 && out.h2d_bytes==41280 && out.d2h_bytes==303680);
            assert(s.groups==(arm?4:0) && s.folds==(arm?64:80));
            assert(out.abi_elapsed_ns>=out.dispatch_elapsed_ns && out.dispatch_elapsed_ns>=out.validation_ns);
            for(auto& phase:out.phase) assert(phase.waits==1 && phase.wait_ns==11 && phase.launch_ns==5*phase.launches);
        }else{
            assert(std::all_of(std::begin(y),std::end(y),[](float v){return v==-123.0f;}));
            if(expected==1)assert(s.planned.empty() && !s.issued && !s.state.h2d_bytes);
        }
    };
    for(uint32_t arm:{0,1,1,0}) run(arm,0);
    run(1,1,0,1);  // capacity
    const auto spare=scratch[0];scratch[0]=views[0];run(1,1);scratch[0]=spare;
    auto w=weights[10];weights[10]=weights[12];run(1,1);weights[10]=w;
    auto id=ids[0];ids[0]=ids[1];run(1,1);ids[0]=256;run(1,1);ids[0]=id;
    views[0].offset+=1;run(1,1);views[0].offset-=1;
    const auto alias=views[20];views[20]=views[0];run(1,1);views[20]=alias;
    const auto old=coef[39];coef[39]=-1.0f;run(1,3);assert(!out.launches && out.dispatch_status==1);coef[39]=old;
    run(1,4,1);assert(out.owner_must_retire && out.launch_attempts==7 && out.launches==6 && !out.pending_mask);
    run(1,4,2);assert(out.owner_must_retire && out.launches==164);
    run(1,3,3);assert(out.dispatch_status==3 && out.invalid_h_rows==128 && out.launches==82 && out.waits==2);
    run(1,4,4);assert(out.dispatch_status==4 && out.launches==87 && out.waits==3 && out.owner_must_retire);
    run(0,4,5);assert(out.dispatch_status==5 && out.launches==180 && out.owner_must_retire);
    std::puts("PASS Native17 synthetic five-row trace, 180/164 launches, four waits each, 13 failure controls");
    return 0;
}
