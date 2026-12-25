// SPDX-License-Identifier: Apache-2.0
#include "ordered_chain.h"
#include <cassert>
#include <initializer_list>
int main() {
    using Chain = k2rt::kl1::OrderedChain<3>;
    for (unsigned pd : {0u,1u}) {
        Chain chain;
        k2rt_v04_graph_command op{};
        op.pd = pd;
        op.kind = K2RT_V04_GRAPH_LAUNCH;
        op.arg_count = 1;
        assert(!chain.data());
        for (unsigned i=0; i<3; ++i) {
            op.id = 12+i;
            assert(chain.append(op) && chain.size()==i+2);
            assert(chain.data()[i].id==op.id);
            const auto &tail=chain.data()[i+1];
            assert(tail.kind==K2RT_V04_GRAPH_WAIT && tail.pd==pd && !tail.id);
        }
        assert(!chain.append(op) && !chain.data());
        for (unsigned k=0;k<8;++k) {
            Chain bad;
            assert(bad.append(op));
            auto v=op;
            switch (k) {
            case 0: v.pd ^= 1; break;
            case 1: v.pd=2; break;
            case 2: v.kind=K2RT_V04_GRAPH_AUX; break;
            case 3: v.kind=K2RT_V04_GRAPH_WAIT; break;
            case 4: v.kind=K2RT_V04_GRAPH_COPY; break;
            case 5: v.offset=16; break;
            case 6: v.arg_count=18; break;
            case 7: v.id=0; break;
            }
            assert(!bad.append(v) && !bad.size() && !bad.append(op));
        }
    }
}
