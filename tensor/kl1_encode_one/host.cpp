#include "../kl1_encoder/contract.h"
#include "../kl1_encoder/host.h"

using namespace k2rt_matrix;
HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" {
void encode_stock(const float *, unsigned char *, void *, unsigned, unsigned);
void encode_bits(const float *, unsigned char *, void *, unsigned, unsigned);
}

using Entry = decltype(&encode_stock);

static void replay(Entry entry, void *arena, std::size_t size, std::size_t input,
                   std::size_t codes, std::size_t metadata, unsigned k, unsigned chunk) {
    auto *base = static_cast<unsigned char *>(arena);
    assert(input % 64 == 0 && input <= size && k * 4 <= size - input);
    assert(codes % 64 == 0 && codes <= size && k * 3 <= size - codes);
    assert(metadata % 64 == 0 && metadata <= size && 256 <= size - metadata);
    auto *x = reinterpret_cast<float *>(base + input);
    auto *a = base + codes;
    auto *meta = base + metadata;
    readable = {{x, 4 * k}};
    for (unsigned worker = workers; worker > 0; --worker) {
        const unsigned physical = worker - 1;
        geometry = {physical / cores, physical % cores, clusters, cores};
        const unsigned index = geometry.core * clusters + geometry.cluster, first = index * chunk;
        writable.clear();
        if (first < k) {
            for (unsigned plane = 0; plane < 3; ++plane) writable.push_back({a + plane * k + first, chunk});
            if (index == 0) writable.push_back({meta, 256});
        }
        traffic = {};
        entry(x, a, meta, k, chunk);
        assert(traffic.reads == (first < k ? k / 2048 : 0));
        assert(traffic.read_bytes == (first < k ? k * 4 : 0));
        assert(traffic.writes == (first < k ? 3 + (index == 0) : 0));
        assert(traffic.write_bytes == (first < k ? 3 * chunk + (index == 0 ? 256 : 0) : 0));
    }
}

extern "C" void replay_stock(void *arena, std::size_t size, std::size_t input, std::size_t codes,
                             std::size_t metadata, std::size_t k, std::size_t chunk) {
    replay(encode_stock, arena, size, input, codes, metadata, k, chunk);
}

extern "C" void replay_bits(void *arena, std::size_t size, std::size_t input, std::size_t codes,
                            std::size_t metadata, std::size_t k, std::size_t chunk) {
    replay(encode_bits, arena, size, input, codes, metadata, k, chunk);
}

extern "C" void guard() {
    readable.clear();
    writable.clear();
    for (Entry entry : {encode_stock, encode_bits}) {
        for (const HostGeometry wrong : {HostGeometry{0, 0, 1, 16}, HostGeometry{0, 0, 4, 8},
                                        HostGeometry{0, 16, 4, 16}, HostGeometry{4, 0, 4, 16}}) {
            geometry = wrong;
            entry(nullptr, nullptr, nullptr, 2048, 256);
        }
        geometry = {0, 0, 4, 16};
        for (unsigned k : {0U, 64U, 2047U, 4096U, 6145U, 16384U}) entry(nullptr, nullptr, nullptr, k, 256);
        for (unsigned chunk : {0U, 64U, 127U, 192U, 1024U}) entry(nullptr, nullptr, nullptr, 2048, chunk);
    }
}
