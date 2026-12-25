#include "kv.hpp"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using namespace k2rt::bf16_gqa;

struct Mock {
    unsigned char *mem=nullptr;
    uint64_t bytes=0, uploads=0, waits=0, downloads=0, released=0;
    uint64_t fail_copy=0, fail_wait=0;
    uint32_t pd;
    uint64_t generation, stream;
    bool pending=false;
};

static Mock& mock(void *user) { return *static_cast<Mock*>(user); }
static int32_t identity(void *user,uint32_t pd,uint64_t generation,uint64_t stream) {
    const auto& m=mock(user);
    return pd==m.pd && generation==m.generation && stream==m.stream?0:91;
}

static unsigned char *bounded(Mock& m,uint64_t addr,uint64_t bytes) {
    const uint64_t base=reinterpret_cast<uintptr_t>(m.mem);
    assert(base && addr>=base && addr-base<=m.bytes && bytes<=m.bytes-(addr-base));
    return m.mem+(addr-base);
}

static int32_t allocate(void *user,uint32_t slot,uint64_t bytes,uint64_t *addr) {
    auto& m=mock(user);
    assert(!slot && !m.mem && bytes && !(bytes%64));
    m.mem=static_cast<unsigned char*>(std::aligned_alloc(64,bytes));
    if(!m.mem)return 92;
    std::memset(m.mem,0xa5,bytes);
    m.bytes=bytes;
    *addr=reinterpret_cast<uintptr_t>(m.mem);
    return 0;
}

static int32_t release(void *user,uint32_t slot,uint64_t addr) {
    auto& m=mock(user);
    assert(!slot && !m.pending && addr==reinterpret_cast<uintptr_t>(m.mem));
    std::free(m.mem);
    m.mem=nullptr;
    ++m.released;
    return 0;
}

static int32_t upload(void *user,uint64_t addr,const void *source,uint64_t bytes) {
    auto& m=mock(user);
    assert(!m.pending);
    m.pending=true;
    auto *dst=bounded(m,addr,bytes);
    const bool fault=++m.uploads==m.fail_copy;
    std::memcpy(dst,source,fault?bytes/2:bytes);
    return fault?93:0;
}

static int32_t wait(void *user,uint32_t channel) {
    auto& m=mock(user);
    assert(channel==K2RT_UPLOAD && m.pending);
    if(++m.waits==m.fail_wait)return 94;
    m.pending=false;
    return 0;
}

static int32_t download(void *user,uint64_t addr,void *dst,uint64_t bytes) {
    auto& m=mock(user);
    assert(!m.pending);
    std::memcpy(dst,bounded(m,addr,bytes),bytes);
    ++m.downloads;
    return 0;
}

static int32_t destroy(void *user) {
    const auto& m=mock(user);
    assert(!m.mem && !m.pending);
    return 0;
}

static k2rt_context *open(const k2rt_buffer_api_v1& api,Mock& m) {
    k2rt_backend_v1 b{1,sizeof b,m.pd,0,m.generation,m.stream,&m,identity,allocate,release,upload,
                      nullptr,nullptr,wait,download,destroy};
    k2rt_context *owner=nullptr;
    assert(!api.open(&b,&owner) && owner);
    return owner;
}

static void close(const k2rt_buffer_api_v1& api,k2rt_context *&owner) {
    k2rt_state_v1 state{};
    assert(!api.close(&owner,&state) && !owner && state.consumed && !state.allocated_mask);
}

template<typename Fn>
static void rejected(Fn fn,k2rt_status expected) {
    try { fn(); }
    catch(const Error& error) {
        assert(error.status==expected);
        return;
    }
    assert(false);
}

static std::vector<uint16_t> values(size_t count,uint16_t seed) {
    // The raw patterns include signed zero, subnormals and NaN payloads.
    std::vector<uint16_t> out(count);
    for(size_t i=0;i<count;++i)out[i]=uint16_t(seed+i*541);
    out.at(0)=0x8000;
    out.at(1)=0x0001;
    out.at(2)=0x7fc5;
    out.at(3)=0xff83;
    return out;
}

static void append(Arena& arena,Sequence s,uint64_t start,uint64_t rows,unsigned heads,
                   uint16_t seed,std::vector<unsigned char>& expected,uint64_t base,unsigned slots,
                   const std::vector<uint32_t>& order) {
    const size_t stride=heads*128;
    const auto k=values(stride*rows,seed), v=values(stride*rows,seed^0x8000);
    arena.append(s,start,rows,{k.data(),k.size()},{v.data(),v.size()});
    for(uint64_t t=0;t<rows;++t) {
        const auto token=start+t;
        const auto physical=order.at(token/slots);
        const size_t plane=2*slots*stride;
        const size_t offset=base+2*physical*plane+2*(token%slots)*stride;
        std::memcpy(expected.data()+offset,k.data()+t*stride,2*stride);
        std::memcpy(expected.data()+offset+plane,v.data()+t*stride,2*stride);
    }
}

static void view_readback(const k2rt_buffer_api_v1& api,k2rt_context *owner,const PageView& page,
                          const std::vector<unsigned char>& expected) {
    assert(page.key.bytes==page.rows*page.row_bytes && page.value.bytes==page.key.bytes);
    for(ByteView plane:{page.key,page.value}) {
        std::vector<unsigned char> read(plane.bytes);
        assert(!api.download(owner,page.buffer,plane.offset,read.data(),read.size()));
        assert(std::equal(read.begin(),read.end(),expected.begin()+plane.offset));
    }
}

static void tables(const k2rt_buffer_api_v1& api) {
    Mock m{nullptr,0,0,0,0,0,0,0,0,81,5}, other{nullptr,0,0,0,0,0,0,0,1,82,6};
    auto *owner=open(api,m), *other_owner=open(api,other);
    Arena arena(api,owner,131072), foreign(api,other_owner,8192);
    const std::vector<uint32_t> pages_a{2,0,1}, pages_b{1,2,0};
    const uint64_t b_offset=3*2*4*8*128*2;
    auto first=arena.add({16,8,4,11},pages_a);
    auto second=arena.add({28,4,3,7},pages_b);
    auto different=foreign.add({28,4,3,3},{0});
    rejected([&]{arena.add({24,4,3,7},pages_b);},K2RT_UNSUPPORTED);
    rejected([&]{arena.add({28,4,3,7},{0,0,1});},K2RT_INVALID);
    rejected([&]{arena.add({28,4,3,7},{0,1,3});},K2RT_INVALID);
    rejected([&]{arena.add({28,4,3,7},{0,1});},K2RT_INVALID);
    rejected([&]{arena.add({28,4,256,256},{0});},K2RT_NOMEM);
    rejected([&]{arena.page(different,0);},K2RT_INVALID);
    rejected([&]{arena.page(first,0);},K2RT_INVALID);
    std::thread wrong_worker([&]{rejected([&]{arena.page(first,0);},K2RT_OWNER);});
    wrong_worker.join();
    assert(!m.uploads && !m.downloads);

    std::vector<unsigned char> expected(m.bytes,0xa5);
    append(arena,first,0,3,8,0x4240,expected,0,4,pages_a);
    append(arena,second,0,5,4,0x4310,expected,b_offset,3,pages_b);
    append(arena,first,3,6,8,0x4380,expected,0,4,pages_a);
    assert(arena.committed(first)==9 && arena.committed(second)==5);
    assert(m.uploads==12 && m.waits==12 && !m.downloads &&
           std::equal(expected.begin(),expected.end(),m.mem));
    auto a0=arena.page(first,0), a2=arena.page(first,2), b1=arena.page(second,1);
    assert(a0.key.offset==32768 && a0.value.offset==40960 && a0.rows==4 &&
           a0.pd==0 && a0.generation==m.generation && a0.stream==m.stream);
    assert(a2.first_token==8 && a2.rows==1 && b1.first_token==3 && b1.rows==2);
    view_readback(api,owner,a0,expected);
    view_readback(api,owner,a2,expected);
    view_readback(api,owner,b1,expected);
    assert(m.downloads==6);
    auto short_k=values(2*8*128-1,0x40aa), valid=values(2*8*128,0x4010);
    rejected([&]{arena.append(first,8,2,{valid.data(),valid.size()},{valid.data(),valid.size()});},K2RT_INVALID);
    rejected([&]{arena.append(first,9,2,{short_k.data(),short_k.size()},{valid.data(),valid.size()});},K2RT_INVALID);
    rejected([&]{arena.append(first,9,3,{valid.data(),valid.size()},{valid.data(),valid.size()});},K2RT_INVALID);
    rejected([&]{arena.append(first,9,2,{valid.data(),valid.size()},{nullptr,valid.size()});},K2RT_INVALID);
    assert(!arena.poisoned() && m.uploads==12);

    std::vector<unsigned char> foreign_expected(other.bytes,0xa5);
    append(foreign,different,0,1,4,0x4123,foreign_expected,0,3,{0});
    const auto pd1=foreign.page(different,0);
    assert(pd1.pd==1 && pd1.buffer!=first.buffer && foreign.committed(different)==1);
    view_readback(api,other_owner,pd1,foreign_expected);
    assert(!foreign.close() && other.released==1);
    close(api,other_owner);
    assert(!arena.close() && m.released==1);
    close(api,owner);
    std::cout<<"BF16 KV two GQA profiles, page permutations, two PD owners, source bytes and guards PASS\n";
}

static void partial(const k2rt_buffer_api_v1& api,bool wait_fault) {
    Mock m{nullptr,0,0,0,0,0,0,0,0,83,9};
    auto *owner=open(api,m);
    Arena arena(api,owner,32768);
    const std::vector<uint32_t> order{1,0};
    const auto s=arena.add({28,4,4,8},order);
    std::vector<unsigned char> expected(m.bytes,0xa5);
    append(arena,s,0,3,4,0x4010,expected,0,4,order);
    auto data=values(4*4*128,0x4321);
    // Finish one page, write K on the second, then fail V on the second.
    if(wait_fault)m.fail_wait=m.waits+4;
    else m.fail_copy=m.uploads+4;
    rejected([&]{arena.append(s,3,4,{data.data(),data.size()},{data.data(),data.size()});},K2RT_BACKEND);
    assert(arena.poisoned() && arena.committed(s)==3 && m.uploads==6 && m.pending);
    rejected([&]{arena.page(s,0);},K2RT_FAILED);
    rejected([&]{arena.append(s,3,4,{data.data(),data.size()},{data.data(),data.size()});},K2RT_FAILED);
    assert(m.uploads==6 && arena.close()==K2RT_BUSY && !m.released);
    assert(!api.drain(owner) && !m.pending);
    assert(!arena.close() && m.released==1);
    close(api,owner);
    std::cout<<"BF16 KV "<<(wait_fault?"wait":"partial copy")<<" fault held prefix and required drain PASS\n";
}

int main() {
    k2rt_buffer_api_v1 api{};
    const k2rt_request req{1,0,0,0,sizeof api};
    uint32_t written=0;
    assert(!k2rt_buffer_get_api(&req,&api,&written) && written==sizeof api);
    tables(api);
    partial(api,false);
    partial(api,true);
}
