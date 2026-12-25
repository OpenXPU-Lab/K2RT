#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

#define K2RT_HOST_TRANSPORT
#define __global__
#define __local__
#define _global_ptr_

static unsigned cluster,core,cores=16;
static unsigned cluster_id() { return cluster; }
static unsigned core_id() { return core; }
static unsigned core_num() { return cores; }
static void load(const void *,void *,size_t);
static void store(const void *,void *,size_t);
#define GM2LM(a,b,n) load(a,b,n)
#define LM2GM(a,b,n) store(a,b,n)
#include "append.xpu"

static constexpr unsigned words=2*256*8*64;
alignas(64) static std::array<unsigned,16> request;
alignas(64) static std::array<unsigned,words+32> input,output,expected;
static size_t input_words,output_words;
static unsigned args_reads,data_reads,writes;
static constexpr unsigned sentinel=0x55aacc33;

static uint64_t offset(const void *ptr,const void *base,size_t size,size_t bytes) {
    auto p=reinterpret_cast<uintptr_t>(ptr), b=reinterpret_cast<uintptr_t>(base);
    assert(p>=b && p-b<=size && bytes<=size-(p-b));
    assert(!(p%64) && !(bytes%64));
    return p-b;
}

static void load(const void *src,void *dst,size_t bytes) {
    if(src==request.data()) {
        assert(bytes==64);
        ++args_reads;
    } else {
        assert(bytes==256 && !(offset(src,input.data()+16,input_words*4,bytes)%256));
        ++data_reads;
    }
    assert(!(reinterpret_cast<uintptr_t>(dst)%64));
    std::memcpy(dst,src,bytes);
}

static void store(const void *src,void *dst,size_t bytes) {
    assert(bytes==256 && !(offset(dst,output.data()+16,output_words*4,bytes)%256));
    assert(!(reinterpret_cast<uintptr_t>(src)%64));
    ++writes;
    std::memcpy(dst,src,bytes);
}

static void run() {
    args_reads=data_reads=writes=0;
    for(cluster=0;cluster<4;++cluster)
        for(core=0;core<16;++core)
            k2rt_bf16_kv_append(request.data(),input.data()+16,output.data()+16);
}

static void valid(unsigned start,unsigned count,unsigned page,unsigned query,unsigned kv) {
    request={start,count,page,query,kv};
    input_words=2*count*kv*64;
    output_words=2*page*kv*64;
    input.fill(sentinel);
    output.fill(sentinel);
    expected=output;
    for(unsigned i=0;i<input_words;++i)input[i+16]=0x80007fc5u+(i*0x29101u);
    for(unsigned plane=0;plane<2;++plane)
        for(unsigned row=0;row<count;++row) {
            const size_t source=16+(plane*count+row)*kv*64;
            const size_t target=16+(plane*page+start+row)*kv*64;
            std::copy_n(input.data()+source,kv*64,expected.data()+target);
        }
    run();
    assert(output==expected && args_reads==64 && data_reads==2*count*kv && writes==data_reads);
}

int main() {
    for(unsigned query:{16u,28u}) {
        const unsigned kv=query==16?8:4;
        for(unsigned page=1;page<=8;++page)
            for(unsigned start=0;start<page;++start)
                for(unsigned count=1;count<=page-start;++count)
                    valid(start,count,page,query,kv);
        valid(1,254,256,query,kv);
    }
    for(const auto& wrong: {
            std::array<unsigned,16>{4,2,4,16,8},
            std::array<unsigned,16>{2,3,4,28,4},
            std::array<unsigned,16>{0,2,257,16,8},
            std::array<unsigned,16>{0,0,4,16,8},
            std::array<unsigned,16>{0,1,4,16,4},
            std::array<unsigned,16>{0,1,4,16,8,1}}) {
        request=wrong;
        output.fill(sentinel);
        expected=output;
        run();
        assert(args_reads==64 && !data_reads && !writes && output==expected);
    }
    request={0,1,4,16,8};
    cores=8;
    run();
    assert(!args_reads && !data_reads && !writes && output==expected);
    std::cout<<"BF16 KV KL1 source replay 242 valid page slices and 7 invalid cases PASS\n";
}
