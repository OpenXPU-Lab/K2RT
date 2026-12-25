#include "reference.hpp"
#include "host.h"

#include <cstdio>

thread_local HostGeometry host_geometry;
thread_local ScoreAudit score_audit;

extern "C" void score_qk_host(const float *, const float *, float *, unsigned, unsigned,
                               unsigned, unsigned, unsigned, unsigned);
extern "C" void score_pv_host(const float *, const float *, float *, unsigned, unsigned,
                               unsigned, unsigned, unsigned);
extern "C" void k2rt_v03_attention_scores(const float *, const float *, float *, unsigned, unsigned);
extern "C" void k2rt_v03_attention_values(const float *, const float *, float *, unsigned, unsigned);
extern "C" void k2rt_v03_ops_dma_spans(const void *, size_t, const void *, size_t, const void *, size_t,
                                       const void *, size_t);
extern "C" void k2rt_v03_ops_dma_counts(size_t out[4]);

int main() {
    using namespace score_reference;
    const Geometry cases[]{{1, 0, 16, 2, 128}, {28, 0, 16, 2, 128}, {13, 85, 16, 2, 128},
                           {1, 511, 16, 2, 128}, {1, 8191, 16, 2, 128}, {28, 255, 16, 2, 128},
                           {7, 37, 24, 8, 80}, {5, 23, 12, 3, 64}, {3, 17, 4, 4, 256}, {32, 32, 32, 4, 128}};
    for (const auto &g : cases) {
        for (Op op : {Op::qk, Op::pv}) {
            const Fixture fixture(op, g);
            Floats actual(fixture.expected.count), stock(fixture.expected.count);
            score_audit = {{{{fixture.lhs.get(), fixture.lhs.bytes()}, {fixture.rhs.get(), fixture.rhs.bytes()}}},
                           {actual.get(), actual.bytes()}, 0, 0, 0, 0};
            if (g.production_layout()) {
                auto run = op == Op::qk ? k2rt_v03_attention_scores : k2rt_v03_attention_values;
                k2rt_v03_ops_dma_spans(fixture.lhs.get(), fixture.lhs.bytes(), fixture.rhs.get(), fixture.rhs.bytes(),
                                       nullptr, 0, stock.get(), stock.bytes());
                run(fixture.lhs.get(), fixture.rhs.get(), stock.get(), g.tokens, g.past);
                assert(std::memcmp(stock.get(), fixture.expected.get(), stock.bytes()) == 0);
            }
            for (unsigned i = 0; i < 64; ++i) {
                host_geometry.cluster = i / 16;
                host_geometry.core = i % 16;
                if (op == Op::qk)
                    score_qk_host(fixture.lhs.get(), fixture.rhs.get(), actual.get(), g.tokens, g.past,
                                  g.heads, g.kv_heads, g.dim, g.scale_bits());
                else
                    score_pv_host(fixture.lhs.get(), fixture.rhs.get(), actual.get(), g.tokens, g.past,
                                  g.heads, g.kv_heads, g.dim);
            }
            assert(std::memcmp(actual.get(), fixture.expected.get(), actual.bytes()) == 0);
            assert(score_audit.store_bytes == actual.bytes());
            size_t stock_dma[4]{};
            if (g.production_layout()) k2rt_v03_ops_dma_counts(stock_dma);
            if (g.production_layout() && g.tokens >= 4) assert(score_audit.load_bytes < stock_dma[1]);
            std::printf("op=%s T=%u past=%u heads=%u kv_heads=%u dim=%u words=%zu base_loads=%zu "
                        "base_bytes=%zu loads=%zu bytes=%zu stores=%zu\n", op == Op::qk ? "qk" : "pv", g.tokens,
                        g.past, g.heads, g.kv_heads, g.dim, actual.count, stock_dma[0], stock_dma[1],
                        score_audit.loads, score_audit.load_bytes, score_audit.stores);
        }
    }
}
