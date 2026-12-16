/* SPDX-License-Identifier: Apache-2.0 */
#include "gdn46_native.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

int main() {
    unsigned layers = 0;
    for (unsigned i = 0; i < 40; ++i) {
        auto *layer = gdn46::get_layer(i);
        assert((layer == nullptr) == (i % 4 == 3));
        if (!layer) continue;
        ++layers;
        const unsigned pd = i >= 22;
        assert(layer->id == i && layer->pd == pd);
        const auto *capacity = gdn46::arena_bytes(pd);
        const gdn46::View arenas[3] = {{1,0,capacity[0]},{2,0,capacity[1]},{3,0,capacity[2]}};
        std::size_t count = 0;
        const auto *roles = gdn46::regions(i,count);
        assert(roles && count > 0);
        for (std::size_t j = 0; j < count; ++j) {
            const auto &r = roles[j];
            const auto view = gdn46::region_view(arenas,i,r.role);
            assert(view.id == r.arena+1u && view.offset == layer->base[r.arena]+r.offset &&
                   view.bytes == r.bytes && view.offset+view.bytes <= capacity[r.arena]);
        }
        assert(!gdn46::region_view(arenas,i,"unknown").id);
        std::printf("layer %u %u %llu %llu %llu\n",i,pd,
                static_cast<unsigned long long>(layer->base[0]),
                static_cast<unsigned long long>(layer->base[1]),
                static_cast<unsigned long long>(layer->base[2]));
    }
    assert(layers == 30);
    for (unsigned pd=0; pd<2; ++pd) {
        const auto *capacity=gdn46::arena_bytes(pd);
        std::printf("arena %u %llu %llu %llu\n",pd,
                static_cast<unsigned long long>(capacity[0]),static_cast<unsigned long long>(capacity[1]),
                static_cast<unsigned long long>(capacity[2]));
    }
}
