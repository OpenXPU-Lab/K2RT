// The freestanding host harness uses the device source and bounded byte moves.
#define K2RT_HOST_TRANSPORT
#define __global__
#define _global_ptr_
#define __local__

using size_t=decltype(sizeof(1));
static unsigned cluster,core,cores_per_cluster;
static unsigned cluster_id() { return cluster; }
static unsigned core_id() { return core; }
static unsigned core_num() { return cores_per_cluster; }

static const float *arena;
static float *result;
static unsigned reads,writes;
static unsigned char read_lines[4096*4096/16], write_lines[4096/16];

static void copy_input(const float *src,float *dst,size_t n) {
    const unsigned start=reinterpret_cast<unsigned>(src),base=reinterpret_cast<unsigned>(arena);
    const unsigned local=reinterpret_cast<unsigned>(dst);
    if((start|local|n)&63 || start<base || n>4096u*4096*4 || start-base>4096u*4096*4-n)
        __builtin_trap();
    for(unsigned i=(start-base)/64;i<(start-base+n)/64;++i) {
        if(read_lines[i]) __builtin_trap();
        read_lines[i]=1;
    }
    for(unsigned i=0;i<n/4;++i) dst[i]=src[i];
    ++reads;
}
static void copy_output(const float *src,float *dst,size_t n) {
    const unsigned start=reinterpret_cast<unsigned>(dst),base=reinterpret_cast<unsigned>(result);
    const unsigned local=reinterpret_cast<unsigned>(src);
    if((start|local|n)&63 || start<base || n!=64 || start-base>4096*4-n) __builtin_trap();
    if(write_lines[(start-base)/64]) __builtin_trap();
    write_lines[(start-base)/64]=1;
    for(unsigned i=0;i<n/4;++i) dst[i]=src[i];
    ++writes;
}

#define GM2LM(a,b,n) copy_input(a,b,n)
#define LM2GM(a,b,n) copy_output(a,b,n)
#include "row_sum.xpu"

extern "C" unsigned run(const float *input,float *output,unsigned launch_cores) {
    arena=input;
    result=output;
    cores_per_cluster=launch_cores;
    reads=writes=0;
    for(auto &x:read_lines) x=0;
    for(auto &x:write_lines) x=0;
    for(cluster=0;cluster<4;++cluster) for(core=0;core<16;++core)
        k2rt_readband_row_sum(input,output);
    if(launch_cores==16) {
        for(auto x:read_lines) if(!x) __builtin_trap();
        for(auto x:write_lines) if(!x) __builtin_trap();
    }
    return reads;
}
extern "C" unsigned output_moves() { return writes; }
extern "C" unsigned sample_control() { return READBAND_SAMPLE_CONTROL; }
