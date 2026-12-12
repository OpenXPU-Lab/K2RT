// Exercise the generated SD arena and real Rust ownership through a host
// provider. No XRE or XDNN linked. Include the generated header from BUILD/tree.
#include <cassert>
#include <cstring>
#include <stdexcept>

static int selected_pd() { return 1; }
static void attest(const char *stage) { assert(std::strcmp(stage,"arena")==0); }
#define K2RT_SD_SCRATCH_BYTES 1024
#include "replica_arena.h"

namespace {
struct Fixture {
    alignas(256) unsigned char bytes[1024]{};
    int opens=0, allocations=0, completions=0, releases=0, destroys=0;
    bool fail_completion=false;
} host;
enum Case { retry, busy_handle, failed_backing, bad_release, timed_out, other_status } mode;
int owner(void *p,uint32_t pd,uint64_t generation,uint64_t stream) {
    return p==&host && pd==1 && generation==17 && stream==5 ? 0 : K2RT_OWNER;
}
int allocate(void*,uint32_t,uint64_t n,uint64_t *base) {
    assert(n==sizeof(host.bytes));
    ++host.allocations;
    if(mode==failed_backing) return -12;
    *base=uintptr_t(host.bytes);
    return 0;
}
int release(void*,uint32_t,uint64_t base) {
    assert(base==uintptr_t(host.bytes));
    ++host.releases;
    return mode==bad_release ? -1 : 0;
}
int upload(void*,uint64_t,const void*,uint64_t) {return K2RT_UNSUPPORTED;}
int download(void*,uint64_t,void*,uint64_t) {return K2RT_UNSUPPORTED;}
int wait_stream(void*,uint32_t) {return 0;}
int complete(void*) {++host.completions; return host.fail_completion ? -1 : 0;}
int destroy(void*) {++host.destroys; return 0;}
}

extern "C" k2rt_status k2rt_native_arena_open_kl1(uint64_t n,k2rt_native_arena **out) {
    assert(out && !*out);
    ++host.opens;
    if(mode==timed_out || (mode==retry && host.opens==1)) return K2RT_BUSY;
    if(mode==other_status) return K2RT_ALREADY_OWNED;
    k2rt_native_provider_v1 provider{{1,sizeof(k2rt_backend_v1),1,0,17,5,&host,
        owner,allocate,release,upload,nullptr,nullptr,wait_stream,download,destroy},complete};
    k2rt_native_arena_api_v1 api{};
    k2rt_request r{1,0,0,0,sizeof api};
    uint32_t written=0;
    assert(!k2rt_native_arena_get_api(&r,&api,&written) && written==sizeof api);
    int rc=api.open(&provider,n,out);
    assert(*out);
    if(mode==busy_handle) {assert(rc==0); return K2RT_BUSY;}
    return rc;
}

int main() {
    using clock=std::chrono::steady_clock;
    unsigned attempts=0;
    mode=timed_out;
    assert(k2rt::native_arena_open_until(1024,nullptr,clock::now(),attempts)==K2RT_INVALID);
    assert(!host.opens && !attempts);
    assert(k2rt::native_arena_open_until(1024,&scratch.pool,clock::now(),attempts)==K2RT_BUSY);
    assert(host.opens==1 && attempts==1 && !scratch.pool);
    for(auto test : {other_status, busy_handle, failed_backing}) {
        host={}; mode=test;
        Arena a;
        try {a.take(256); assert(false);} catch(const std::runtime_error&) {}
        assert(host.opens==1 && (a.pool!=nullptr)==(test!=other_status));
        a.unwind();
        a.unwind();
        assert(!a.pool && host.releases==(test==busy_handle) && host.destroys==(test!=other_status));
    }
    host={}; mode=retry;
    Arena a;
    void *p=a.take(256);
    assert(host.opens==2 && host.allocations==1 && a.pool);
    a.unwind();
    assert(a.pool && !host.completions && !host.releases && !host.destroys);
    a.put(p,256);
    host.fail_completion=true;
    a.unwind();
    assert(a.pool && host.completions==1 && !host.releases && !host.destroys);
    host.fail_completion=false;
    a.unwind();
    assert(!a.pool && host.completions==2 && host.releases==1 && host.destroys==1);
    host={}; mode=bad_release;
    Arena b;
    b.put(b.take(512),512);
    try {b.clear(); assert(false);} catch(const std::runtime_error&) {}
    b.unwind();
    assert(!b.pool && host.opens==1 && host.releases==1 && host.destroys==1);
    std::puts("PASS generated SD arena: deadline, non-BUSY, published BUSY, partial allocation, live range, failed fence, consumed release");
}
