/* SPDX-License-Identifier: Apache-2.0 */
#include "tensor/kl1_encoder/host.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

HostGeometry geometry{};
HostTraffic traffic{};
std::vector<HostRegion> readable, writable;
extern "C" void k2rt45_iq4_activation(const unsigned *, unsigned *, unsigned *, unsigned);
extern "C" void k2rt45_iq4_fold(const float *, const signed char *, const float *, const float *, float *,
                              unsigned, unsigned);

namespace {
namespace fs = std::filesystem;
void check(bool ok, const char *err) { if (!ok) throw std::runtime_error(err); }
struct Span {
    std::unique_ptr<void,decltype(&std::free)> memory;
    const std::size_t size;
    explicit Span(std::size_t n): memory(std::aligned_alloc(64,n),std::free),size(n) {
        check(bool(memory),"allocation");
        std::memset(memory.get(),0xc7,size);
    }
    Span(const fs::path &p, std::size_t n): Span(n) {
        std::ifstream input(p,std::ios::binary | std::ios::ate);
        check(input && input.tellg()==static_cast<std::streamoff>(size),"file extent");
        input.seekg(0);
        check(bool(input.read(static_cast<char *>(memory.get()),size)),"file read");
    }
    template<class T> T *ptr() const { return static_cast<T *>(memory.get()); }
    HostRegion region() const { return {memory.get(),size}; }
    void equal(const fs::path &p) const {
        const Span gold(p,size);
        check(!std::memcmp(memory.get(),gold.memory.get(),size),"golden body mismatch");
    }
};
}

int main(int argc, char **argv) try {
    check(argc==4,"usage: check-host CASE K N");
    const fs::path root(argv[1]);
    const unsigned k=std::stoul(argv[2]), n=std::stoul(argv[3]), b=k/256;
    check((k==2048 && n==12288)||(k==4096 && n==2048),"shape");
    const Span s(root/"s.bin",n*b*8), d(root/"d.bin",n*b*4);
    for (unsigned step=1; step<=3; ++step) {
        const auto row=root/("s"+std::to_string(step));
        const Span input(row/"x.bin",b*320), partial(row/"p.bin",n*b*32);
        Span q(k*32), gain(64), y(n*4);
        readable={input.region()};
        traffic={};
        for (unsigned tid=0; tid<64; ++tid) {
            geometry={tid%4,tid/4,4,16};
            writable.clear();
            if (tid < b) writable.push_back({q.ptr<unsigned>()+tid*2048,8192});
            if (tid==0) writable.push_back(gain.region());
            k2rt45_iq4_activation(input.ptr<unsigned>(),q.ptr<unsigned>(),gain.ptr<unsigned>(),k);
        }
        check(traffic.writes==b*8+1 && traffic.write_bytes==q.size+64 && traffic.reads==2*b-1,"encoder DMA");
        q.equal(row/"q.bin");
        gain.equal(row/"gain.bin");
        readable={partial.region(),s.region(),d.region(),gain.region()};
        traffic={};
        for (unsigned tid=0; tid<64; ++tid) {
            geometry={tid%4,tid/4,4,16};
            writable.clear();
            for (unsigned tile=tid; tile<n/32; tile+=64)
                writable.push_back({y.ptr<float>()+tile*32,128});
            k2rt45_iq4_fold(partial.ptr<float>(),s.ptr<signed char>(),d.ptr<float>(),gain.ptr<float>(),
                            y.ptr<float>(),k,n);
        }
        check(traffic.writes==n/32 && traffic.write_bytes==y.size && traffic.reads==64+3*(n/32)*b,"fold DMA");
        y.equal(row/"y.bin");
        std::cout << k << ' ' << n << ' ' << step << " activation/fold/full Y PASS\n";
    }
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
