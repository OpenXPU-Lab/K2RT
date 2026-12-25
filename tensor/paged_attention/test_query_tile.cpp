#include "bridge.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>

#ifdef NDEBUG
#error test requires active assertions
#endif

#define __device__
#define __global__
#define __local__
#define _global_ptr_
static unsigned cluster,core,count=16;
static unsigned cluster_id() { return cluster; }
static unsigned core_id() { return core; }
static unsigned core_num() { return count; }
static void read_line(const void *,void *,size_t);
static void write_line(const void *,void *,size_t);
#define GM2LM(a,b,n) read_line(a,b,n)
#define LM2GM(a,b,n) write_line(a,b,n)
#include "attention.xpu"
#define pa_bits tile_bits
#define pa_float tile_float
#define pa_scale tile_scale
#define pa_lane tile_lane
#define pa_decay tile_decay
#define pa_inverse tile_inverse
#include "query_tile.xpu"

using namespace k2rt::paged_q8;

struct Guard {
    static constexpr uint8_t sentinel=0xcd;
    std::vector<uint8_t> storage;
    uint8_t *data;
    size_t bytes;
    explicit Guard(size_t n):storage(n+191,sentinel),
        data(reinterpret_cast<uint8_t *>((uintptr_t(storage.data())+127)&~uintptr_t(63))),
        bytes(n) {
        assert(n && n%64==0);
    }
    ~Guard() {
        for(int i=0;i<64;++i) assert(data[i-64]==sentinel && data[bytes+i]==sentinel);
    }
    bool load(size_t off,const uint8_t *source,size_t n) {
        assert(n && off%64==0 && n%64==0 && off<=bytes && n<=bytes-off);
        std::memcpy(data+off,source,n);
        return true;
    }
    bool contains(const void *p,size_t n) const {
        return uintptr_t(p)>=uintptr_t(data) && n<=bytes
            && uintptr_t(p)-uintptr_t(data)<=bytes-n;
    }
};

struct Traffic {
    size_t kv_bytes=0,map_bytes=0,request_bytes=0,spill_read=0,output_write=0;
};

static const Guard *request_buf,*arena_buf;
static Guard *output_buf;
static Traffic traffic;
static size_t table_bytes;
static std::vector<uint16_t> output_lines;

static void require_line(const void *src,const void *dest,size_t n) {
    assert(!(uintptr_t(src)%64 || uintptr_t(dest)%64 || n%64));
}
static void read_line(const void *src,void *dest,size_t n) {
    require_line(src,dest,n);
    if(request_buf->contains(src,n)) traffic.request_bytes+=n;
    else if(arena_buf->contains(src,n)) {
        const size_t offset=uintptr_t(src)-uintptr_t(arena_buf->data);
        if(offset<table_bytes) {
            assert(offset+n<=table_bytes);
            traffic.map_bytes+=n;
        } else traffic.kv_bytes+=n;
    } else {
        assert(output_buf->contains(src,n));
        size_t first=(uintptr_t(src)-uintptr_t(output_buf->data))/64;
        for(size_t i=first;i<first+n/64;++i) assert(output_lines.at(i)>0);
        traffic.spill_read+=n;
    }
    std::memcpy(dest,src,n);
}
static void write_line(const void *src,void *dest,size_t n) {
    require_line(src,dest,n);
    assert(output_buf->contains(dest,n));
    size_t first=(uintptr_t(dest)-uintptr_t(output_buf->data))/64;
    for(size_t i=first;i<first+n/64;++i) ++output_lines.at(i);
    traffic.output_write+=n;
    std::memcpy(dest,src,n);
}

static Bytes read(const std::string &path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    assert(f && f.tellg()>0);
    Bytes data(size_t(f.tellg()));
    f.seekg(0); f.read(reinterpret_cast<char *>(data.data()),data.size());
    assert(f);
    return data;
}
static void compare(const Bytes &expected,const std::vector<float> &actual) {
    assert(expected.size()==actual.size()*sizeof(float));
    assert(!std::memcmp(expected.data(),actual.data(),expected.size()));
}

static std::vector<float> run(const Bytes &req,const Guard &arena,size_t words,bool tiled) {
    Guard q(req.size()),out(words*4);
    q.load(0,req.data(),req.size());
    request_buf=&q;
    arena_buf=&arena;
    output_buf=&out;
    uint32_t desc[6];
    std::memcpy(desc,req.data(),sizeof(desc));
    table_bytes=((desc[5]+15)/16)*64;
    traffic={};
    output_lines.assign(out.bytes/64,0);
    const auto query=reinterpret_cast<const unsigned *>(q.data);
    const auto cached=reinterpret_cast<const unsigned *>(arena.data);
    const auto y=reinterpret_cast<float *>(out.data);
    for(cluster=0;cluster<4;++cluster) for(core=0;core<16;++core) {
        if(tiled) k2rt_paged_q8_query_tile(query,cached,y);
        else k2rt_paged_q8(query,cached,y);
    }
    assert(!std::memcmp(q.data,req.data(),req.size()));
    for(uint16_t written:output_lines) assert(written);
    for(unsigned t=0;t<desc[1];++t) {
        const unsigned pages=(desc[0]+t+desc[4])/desc[4];
        const size_t lines=desc[2]*desc[3]*32;
        for(size_t i=t*lines;i<(t+1)*lines;++i)
            assert(output_lines[i]==(tiled?pages:1));
    }
    return std::vector<float>(y,y+words);
}

struct HostOwner {
    Guard &arena;
    unsigned legacy=0,tiled=0;
    size_t capacity(size_t layer) const { assert(layer==0); return arena.bytes; }
    bool write(size_t layer,size_t off,const uint8_t *data,size_t n) {
        assert(layer==0);
        return arena.load(off,data,n);
    }
    std::vector<float> submit(size_t layer,const Bytes &req,size_t words) {
        assert(layer==0);
        ++legacy;
        return run(req,arena,words,false);
    }
    std::vector<float> submit_query_tile(size_t layer,const Bytes &req,size_t words) {
        assert(layer==0);
        ++tiled;
        return run(req,arena,words,true);
    }
};

static void real(const std::string &capture,const std::string &replay,const std::string &six) {
    const Bytes q=read(capture+"/q.q8"),k=read(capture+"/k.q8"),v=read(capture+"/v.q8");
    const Bytes pack=read(replay+"/request.bin"),pages=read(replay+"/arena.bin"),
        base=read(replay+"/result.bin"),other=read(six+"/actual.f32");
    k2rt::kv::Table table(16,1088,16);
    table.append(0,16,{{{k.data(),k.size(),1088},{v.data(),v.size(),1088}}});
    Cache cache(8,4,6,{1,0});
    Guard arena(cache.arena_size());
    cache.append(table,[&](size_t off,const uint8_t *src,size_t n){return arena.load(off,src,n);});
    assert(pages.size()==arena.bytes && !std::memcmp(pages.data(),arena.data,arena.bytes));
    auto result=cache.attend_query_tile(8,8,q,[&](const Bytes &req,size_t n){
        assert(req==pack);
        return run(req,arena,n,true);
    });
    compare(base,result);
    compare(other,result);
    assert(!std::memcmp(pages.data(),arena.data,arena.bytes));
    const auto actual=traffic;
    for(unsigned n=1;n<8;++n) {
        // All future positions in a partial page are invalid and must be invisible.
        for(unsigned h=0;h<4;++h)
            std::memset(arena.data+64+(h*8+n)*576,0xff,(8-n)*576);
        Bytes part(q.begin(),q.begin()+n*6528);
        auto partial=cache.attend_query_tile(8,n,part,[&](const Bytes &req,size_t words){
            return run(req,arena,words,true);
        });
        assert(!std::memcmp(result.data(),partial.data(),partial.size()*4));
        arena.load(0,pages.data(),pages.size());
    }
    Guard fresh(arena.bytes);
    HostOwner owner{fresh};
    Bridge<HostOwner,true> bridge(owner,{{1,0}},8);
    table.truncate(8);
    const k2rt::kv::Page packed{{k.data(),k.size(),1088},{v.data(),v.size(),1088}};
    auto first=cache.attend(0,8,q,[&](const Bytes &req,size_t words){
        return run(req,arena,words,false);
    });
    struct Tensor { void *data; size_t ne[3],nb[3]; };
    std::vector<float> query(8*24*256);
    for(unsigned i=0;i<8*24;++i) query[i*256]=float(i);
    Tensor src{query.data(),{256,8,24},{4,24576,1024}};
    Tensor dst{first.data(),{256,24,8},{4,1024,24576}};
    auto quantizer=[&](const float *a,uint8_t *b,int n) {
        assert(n==256 && *a>=0.f && *a<8*24);
        std::memcpy(b,q.data()+unsigned(*a)*272,272);
    };
    bridge.apply(table,0,8,0,&src,&dst,quantizer);
    table.append(8,8,{packed});
    dst.data=result.data();
    bridge.apply(table,8,8,0,&src,&dst,quantizer);
    compare(base,result);
    table.truncate(9);
    src.ne[1]=dst.ne[2]=1;
    bridge.apply(table,8,1,0,&src,&dst,quantizer);
    compare(base,result);
    assert(owner.tiled==2 && owner.legacy==1 && bridge.words==17*24*256);
    std::cout<<"real words="<<result.size()<<" bitwise=1 future_mutations=7"
        <<" bridge_tile_calls="<<owner.tiled<<" bridge_serial_calls="<<owner.legacy
        <<" kv_bytes="<<actual.kv_bytes<<" map_bytes="<<actual.map_bytes
        <<" request_bytes="<<actual.request_bytes<<" spill_read="<<actual.spill_read
        <<" output_write="<<actual.output_write<<"\n";
}

static void analytic(unsigned rows,const std::vector<std::pair<unsigned,unsigned>> &shapes) {
    constexpr size_t page=256;
    Bytes zeros(rows*272),values(rows*272);
    std::vector<double> prefix(rows+1);
    for(unsigned i=0;i<rows;++i) {
        const int value=int(i%127)-63;
        prefix[i+1]=prefix[i]+value;
        for(unsigned g=0;g<8;++g) {
            auto p=values.data()+i*272+g*34;
            p[1]=0x3c;
            std::memset(p+2,uint8_t(value),32);
        }
    }
    std::vector<uint32_t> map((rows+page-1)/page);
    std::iota(map.rbegin(),map.rend(),0);
    k2rt::kv::Table table(rows,272,rows);
    table.append(0,rows,{{{zeros.data(),zeros.size(),272},{values.data(),values.size(),272}}});
    Cache cache(page,1,2,map);
    Guard arena(cache.arena_size());
    cache.append(table,[&](size_t off,const uint8_t *src,size_t n){return arena.load(off,src,n);});
    for(auto [start,n]:shapes) {
        const Bytes q(n*2*272);
        auto actual=cache.attend_query_tile(start,n,q,[&](const Bytes &req,size_t words){
            return run(req,arena,words,true);
        });
        const auto actual_traffic=traffic;
        size_t reads=0;
        for(unsigned t=0;t<n;t+=4) reads+=start+std::min(t+4,n);
        assert(actual_traffic.kv_bytes==reads*576);
        for(unsigned t=0;t<n;++t)
            for(unsigned j=0;j<512;++j)
                assert(std::abs(actual[t*512+j]-prefix[start+t+1]/(start+t+1))<1.e-5);
        if(rows<200192) {
            for(unsigned t=0;t<n;t+=8) {
                const unsigned count=std::min(8u,n-t);
                auto legacy=cache.attend(start+t,count,Bytes(count*2*272),[&](const Bytes &req,size_t words){
                    return run(req,arena,words,false);
                });
                assert(!std::memcmp(legacy.data(),actual.data()+t*512,legacy.size()*4));
            }
        }
        std::cout<<"analytic start="<<start<<" queries="<<n<<" words="<<actual.size()
            <<" kv_bytes="<<actual_traffic.kv_bytes<<" spill_read="<<actual_traffic.spill_read<<"\n";
    }
}

int main(int argc,char **argv) {
    assert(argc==4);
    real(argv[1],argv[2],argv[3]);
    analytic(4352,{{0,1},{253,2},{254,3},{254,4},{253,5},{4094,9},{4090,127},{4090,128}});
    analytic(200192,{{200188,4}});
    std::cout<<"PASS native host query-tile transport\n";
}
