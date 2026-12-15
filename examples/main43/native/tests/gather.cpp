// SPDX-License-Identifier: Apache-2.0
#include "gather.h"
#include <cassert>
#include <vector>
using namespace main43::prefill;

int main() {
    Job job{118,4,{{0,5},{1,1},{2,1},{3,1}}};
    std::int32_t ids[32]{};
    for (auto p:job.scatter) ids[p.row*slots+p.slot]=118;
    for (bool gu:{false,true}) {
        const std::size_t stride=gu?320:256, active=gu?320:128;
        const std::size_t qc=gu?9216:3072, count=gu?4:32, groups=gu?64:16;
        const auto phase=gu?Phase::gu:Phase::down;
        std::vector<CodeSpan> codes;
        std::vector<std::uint8_t> q(count*qc),a(count*stride,0xff);
        for (std::size_t i=0;i<count;++i) {
            auto *ptr=a.data()+i*stride;
            std::memset(ptr,0,active);
            for (unsigned g=0;g<groups;g++) {
                q[i*qc+g*64]=std::uint8_t(i+g);
                const float sum=float(i+g);
                std::memcpy(ptr+g*4,&sum,4);
            }
            codes.push_back({q.data()+i*qc,ptr,qc,active});
        }
        Tile4 out{};
        auto run=[&]{return gather4(phase,job,ids,4,codes.data(),codes.size(),out);};
        assert(run() && out.ar_bytes==4*active && out.x_bytes==groups*1024);
        for (unsigned lane=0;lane<4;lane++) {
            unsigned idx=gu?lane:lane*8+job.scatter[lane].slot;
            for (unsigned g=0;g<groups;g++) {
                assert(out.x[g*1024+lane*32]==idx+g);
                for (unsigned i=128;i<1024;i++) assert(!out.x[g*1024+i]);
            }
            assert(!std::memcmp(out.ar.data()+lane*active,a.data()+idx*stride,active));
        }
        const auto last=gu?3:25;
        out.x.fill(91);
        q[last*qc]=128;
        assert(!run() && out.x[0]==91);
        q[last*qc]=0;
        assert(!run());
        q[last*qc]=last;
        assert(run());
        codes[last].ar_bytes--;
        assert(!run());
        codes[last].ar_bytes++;
        job.scatter[3].row=2;
        assert(!run());
        job.scatter[3].row=3;
        ids[25]=14;
        assert(!run());
        ids[25]=118;
    }
}
