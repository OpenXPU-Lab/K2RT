#include "stream_binding.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#define K2RT_HOST_TRANSPORT
#define __global__
#define __local__
#define _global_ptr_

namespace {
using namespace k2rt::readband_stream;
constexpr size_t bytes = K2RT_READBAND_STREAM_BYTES, tile = K2RT_READBAND_STREAM_TILE_BYTES;
constexpr size_t words = bytes / sizeof(unsigned), tiles = bytes / tile;
constexpr unsigned poison = 0xa5a5a5a5u;
unsigned cluster, core, geometry;
unsigned cluster_id() { return cluster; }
unsigned core_id() { return core; }
unsigned core_num() { return geometry; }

void require(bool ok, const char *where) {
    if (!ok) {
        std::fprintf(stderr, "host stream check failed: %s\n", where);
        std::abort();
    }
}

struct Range {
    std::unique_ptr<void, decltype(&std::free)> storage{std::aligned_alloc(guard, whole), &std::free};
    unsigned before, after;

    Range(unsigned before_word, unsigned after_word) : before(before_word), after(after_word) {
        require(storage != nullptr, "allocate guarded range");
        std::fill_n(payload() - guard/4, guard/4, before);
        std::fill_n(payload() + words, guard/4, after);
    }
    unsigned *payload() const { return static_cast<unsigned *>(storage.get()) + guard/4; }
    k2rt_native_range_v1 lease(uint64_t owner, uint64_t id) const {
        return {reinterpret_cast<uintptr_t>(storage.get()), whole, owner, id};
    }
    void verify_guards() const {
        const auto uniform = [](const unsigned *start, unsigned word) {
            return std::all_of(start, start + guard/4, [word](auto actual) { return actual == word; });
        };
        require(uniform(payload() - guard/4, before), "prefix guard");
        require(uniform(payload() + words, after), "suffix guard");
    }
};

struct Moves {
    const unsigned *source;
    unsigned *destination;
    std::vector<unsigned char> input_seen = std::vector<unsigned char>(tiles);
    std::vector<unsigned char> output_seen = std::vector<unsigned char>(tiles);
    unsigned reads = 0, writes = 0;
};
Moves *moves;

bool dma_range(uintptr_t addr, uintptr_t begin, size_t count) {
    return addr >= begin && count == tile && (addr - begin) % tile == 0 &&
           addr - begin <= bytes - tile;
}

void gm_lm(const unsigned *src, unsigned *dst, size_t count) {
    const auto address = reinterpret_cast<uintptr_t>(src), begin = reinterpret_cast<uintptr_t>(moves->source);
    require(moves->source && dma_range(address, begin, count) && reinterpret_cast<uintptr_t>(dst) % guard == 0,
            "GM2LM range, extent and alignment");
    require(!moves->input_seen[(address - begin) / tile]++, "duplicate input tile");
    ++moves->reads;
    std::memcpy(dst, src, count);
}

void lm_gm(const unsigned *src, unsigned *dst, size_t count) {
    const auto address = reinterpret_cast<uintptr_t>(dst), begin = reinterpret_cast<uintptr_t>(moves->destination);
    require(dma_range(address, begin, count) && reinterpret_cast<uintptr_t>(src) % guard == 0,
            "LM2GM range, extent and alignment");
    require(!moves->output_seen[(address - begin) / tile]++, "duplicate output tile");
    ++moves->writes;
    std::memcpy(dst, src, count);
}

unsigned source_word(unsigned index, unsigned seed) {
    const unsigned mixed = (index + seed) * 0x9e3779b1u;
    return (mixed ^ (mixed >> 11)) & 0x7fffffffu;
}

template<class Call>
void simulate(Moves &counts, unsigned lanes, Call submit) {
    moves = &counts;
    geometry = lanes;
    for (cluster = 0; cluster < 5; ++cluster) {
        for (core = 0; core < 16; ++core) submit();
    }
}
} // namespace

#define GM2LM(src,dst,len) gm_lm(src,dst,len)
#define LM2GM(src,dst,len) lm_gm(src,dst,len)
#define K2RT_READBAND_STREAM_COPY 1
#include "stream.xpu"
#undef K2RT_READBAND_STREAM_COPY
#define K2RT_READBAND_STREAM_COPY 0
#include "stream.xpu"

int main() {
    Range input(0x153f0b17u, 0xd133e111u), output(0x5a6c401bu, 0xc31e700fu);
    const auto src = input.lease(19, 1), dst = output.lease(19, 2);
    uint64_t pair[2] = {}, write_address = 0;
    require(copy(src, dst, pair) == K2RT_OK && write(dst, write_address) == K2RT_OK &&
            pair[0] == reinterpret_cast<uintptr_t>(input.payload()) && pair[1] == write_address,
            "guard offsets");
    const k2rt_native_range_v1 invalid[] = {{0, whole, 19, 2}, {dst.address+1, whole, 19, 2},
        {dst.address, whole-guard, 19, 2}, {UINT64_MAX-guard+1, whole, 19, 2},
        {dst.address, whole, 0, 2}, {dst.address, whole, 19, 0}};
    for (const auto &bad : invalid) {
        pair[0] = pair[1] = write_address = 7;
        require(copy(src, bad, pair) == K2RT_INVALID && write(bad, write_address) == K2RT_INVALID &&
                pair[0] == 7 && pair[1] == 7 && write_address == 7, "bad binding left unpublished");
    }
    auto bad = dst;
    bad.owner = 18;
    require(copy(src, bad, pair) == K2RT_OWNER, "cross owner");
    bad = dst;
    bad.id = src.id;
    require(copy(src, bad, pair) == K2RT_INVALID, "duplicate lease");
    bad = dst;
    bad.address = src.address + whole - guard;
    require(copy(src, bad, pair) == K2RT_INVALID, "guard-only overlap");

    auto copy_kernel = [&] { k2rt_readband_stream_copy(input.payload(), output.payload()); };
    for (unsigned seed : {0x0571c3cdu, 0xbf049905u}) {
        for (unsigned i = 0; i < words; ++i) input.payload()[i] = source_word(i, seed);
        std::fill_n(output.payload(), words, poison);
        Moves tracker{input.payload(), output.payload()};
        simulate(tracker, 15, copy_kernel);
        require(!tracker.reads && !tracker.writes && std::all_of(output.payload(), output.payload()+words,
                [](unsigned x) {return x == poison;}), "bad topology left full output untouched");
        simulate(tracker, 16, copy_kernel);
        require(tracker.reads == tiles && tracker.writes == tiles, "complete copy tile coverage");
        for (unsigned i = 0; i < words; ++i) {
            const unsigned expected = source_word(i, seed);
            require(input.payload()[i] == expected && output.payload()[i] == expected,
                    "copy byte oracle or source changed");
        }
        input.verify_guards();
        output.verify_guards();
    }

    std::fill_n(input.payload(), words, poison);
    for (unsigned seed : {0xcb2da5e8u, 0x7d702963u}) {
        std::fill_n(output.payload(), words, poison);
        auto write_kernel = [&] { k2rt_readband_stream_write(output.payload(), seed); };
        Moves tracker{nullptr, output.payload()};
        simulate(tracker, 0, write_kernel);
        require(!tracker.reads && !tracker.writes && std::all_of(output.payload(), output.payload()+words,
                [](unsigned x) {return x == poison;}), "bad topology left full output untouched");
        simulate(tracker, 16, write_kernel);
        require(!tracker.reads && tracker.writes == tiles, "write-only moves");
        for (unsigned i = 0; i < words; ++i) {
            require(output.payload()[i] == (seed ^ i) && input.payload()[i] == poison,
                    "write byte oracle or poisoned input changed");
        }
        input.verify_guards();
        output.verify_guards();
    }
    std::puts(R"({"executed_on":"host mock","extent_bytes":67108864,"tile_bytes":8192,"guards_checked":4,"payload_cases_per_operation":2,"write":{"GM2LM_requests":0,"LM2GM_requests":8192,"write_bytes":67108864},"copy":{"GM2LM_requests":8192,"LM2GM_requests":8192,"read_bytes":67108864,"write_bytes":67108864,"effective_payload_bytes":67108864},"rejected_binding_inputs":9,"bad_topologies":[0,15],"physical_timing_ns":null})");
}
