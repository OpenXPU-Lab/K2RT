#include "activation_host.h"
#include "activation_reference.h"

#include <cstdio>
#include <random>

thread_local HostGeometry host_geometry;
thread_local std::vector<HostRegion> activation_reads, activation_writes;

extern "C" {
void aq_max(const float *, unsigned *, unsigned);
void aq_high(const float *, const unsigned *, unsigned char *, float *, unsigned *, float *, unsigned, unsigned);
void aq_low(const float *, const unsigned *, unsigned char *, float *, unsigned, unsigned);
}

template<class T> HostRegion span(const std::vector<T> &v) { return {v.data(), v.size() * sizeof(T)}; }

template<class F> void workers(F operation) {
    for (unsigned i = 0; i < 64; ++i) {
        host_geometry.cluster = i / 16;
        host_geometry.core = i % 16;
        operation();
    }
}

int main() {
    std::mt19937 rng(4013);
    for (unsigned length : {64u, 2048u, 16512u, 57344u}) {
        for (bool zeros : {false, true}) {
            const unsigned padded = (length + 1023) / 256 * 256;
            std::vector<float> x(length), residue(length), max_high(16), max_low(16);
            std::vector<unsigned> high_partials(1024), low_partials(1024);
            std::vector<unsigned char> high(padded), low(padded);
            for (auto &f : x) f = zeros ? 0.0f : float(int(rng() % 64014) - 32007) / 1379.0f;
            const auto expected = activation_fp32(x, padded);
            activation_reads = {span(x)};
            activation_writes = {span(high_partials)};
            workers([&] { aq_max(x.data(), high_partials.data(), length); });
            activation_reads = {span(x),span(high_partials)};
            activation_writes = {span(high),span(residue),span(low_partials),span(max_high)};
            workers([&] { aq_high(x.data(),high_partials.data(),high.data(),residue.data(),low_partials.data(),
                                  max_high.data(),length,padded); });
            activation_reads = {span(residue),span(low_partials)};
            activation_writes = {span(low),span(max_low)};
            workers([&] { aq_low(residue.data(),low_partials.data(),low.data(),max_low.data(),length,padded); });
            assert(std::memcmp(residue.data(),expected.residual.data(),length*sizeof(float)) == 0);
            assert(std::memcmp(high.data(),expected.codes[0].data(),padded) == 0);
            assert(std::memcmp(low.data(),expected.codes[1].data(),padded) == 0);
            for (unsigned i=0; i<16; ++i) {
                assert(max_high[i] == expected.maxima[0]);
                assert(max_low[i] == expected.maxima[1]);
            }
            std::printf("logical=%u padded=%u zeros=%d\n",length,padded,zeros);
        }
    }
}
