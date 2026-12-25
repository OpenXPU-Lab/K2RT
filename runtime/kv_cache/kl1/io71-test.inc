// SPDX-License-Identifier: Apache-2.0
// Host buffers are distinct from device roots even in the mock allocator.
#include "k2rt_stack.h"
namespace {
using API71=k2rt_stack_api_v1_3;
using IO71=k2rt_stack_io_v1;
using Log71=k2rt_stack_io_report_v1;
static_assert(sizeof(API71)==64 && sizeof(IO71)==200 && sizeof(Log71)==368);

static API71 acquire71() {
    API71 a{};
    k2rt_request ask{1,3,3,0,sizeof(a)};
    uint32_t n=0;
    assert(!k2rt_stack_get_api(&ask,&a,&n) && a.run_io && n==sizeof(a));
    assert(a.base.base.base.minor==3 && a.base.base.base.bytes==n &&
           a.base.base.base.run && a.base.base.run_program && a.base.run_capture);
    API71 b{};
    --ask.table_capacity;
    assert(k2rt_stack_get_api(&ask,&b,&n)==K2RT_VERSION && !n);
    ask.minor_min=0;
    assert(!k2rt_stack_get_api(&ask,&b,&n) && n==sizeof(API70) && !b.run_io);
    ask.minor_max=2;
    ask.table_capacity=sizeof(b);
    assert(!k2rt_stack_get_api(&ask,&b,&n) && n==sizeof(API70) && !b.run_io);
    return a;
}

struct Test71 : Test70 {
    using Test70::Test70;
    API71 a71=acquire71();
    Log71 report{};
    std::vector<float> hx,hy;
    IO71 request(unsigned m,unsigned mode,unsigned bits,unsigned cap) {
        auto p=make(m,mode,bits,cap);
        auto &r=p.program.request;
        unsigned out=mode==K2RT_STACK_NONE?0:(mode==K2RT_STACK_LAST?1:m);
        hx.assign(m*2048+2,-57.f);
        hy.assign(m*2048+2,-67.f);
        std::memcpy(hx.data()+1,reinterpret_cast<const void*>(base),8192*m);
        r.x.offset=256;
        io_input71=reinterpret_cast<void*>(base+r.x.offset);
        std::memset(io_input71,0,8192*m);
        if(out) r.y.offset+=512;
        io_output71=out?reinterpret_cast<void*>(base+r.y.offset):nullptr;
        if (out) std::memset(io_output71,0xff,8192*out);
        io_up71=io_down71=0;
        return {sizeof(IO71),0,p,hx.data()+1,8192ull*m,out?hy.data()+1:nullptr,8192ull*out};
    }
    int submit71(const IO71 &io) {
        return a71.run_io(ctx,&cur,&io,&report);
    }
    void leave(int rc=0) {
        io_input71=io_output71=nullptr;
        assert(!fault_io71 && !fail_wait71);
        finish_block(rc);
    }
    void paired71(unsigned m,unsigned mode,unsigned bits,unsigned cap) {
        const auto pos=cur.committed;
        auto regular=setup(m,mode);
        assert(!call(regular) && made.committed);
        const auto ref=made;
        auto project=projected_rows;
        auto glu=glu_rows;
        auto *y=reinterpret_cast<float*>(base+(2u<<20));
        std::vector<float> gold(y,y+made.output_rows*2048);
        assert(!api.truncate(ctx,&cur,pos));
        auto io=request(m,mode,bits,cap);
        const auto saved=hx;
        auto revision=cur.revision;
        assert(!submit71(io));
        assert(!memcmp(&report.execution.base.progress,&ref,sizeof(ref)));
        assert(cur.committed==pos+m && cur.revision==revision+cfg.layers+2);
        assert(project==projected_rows && glu==glu_rows && saved==hx);
        assert(io_up71==1 && io_down71==unsigned(!gold.empty()));
        assert(report.upload_attempted==1 && report.download_attempted==io_down71 &&
               report.uploaded_bytes==io.input_bytes && report.downloaded_bytes==io.output_bytes &&
               report.delivered==1 && report.reserved==0);
        if (!gold.empty()) assert(!memcmp(hy.data()+1,gold.data(),io.output_bytes));
        assert(hy.front()==-67.f);
        for (unsigned j=unsigned(gold.size())+1;j<hy.size();++j) assert(hy[j]==-67.f);
        assert(!memcmp(io_input71,io.input,io.input_bytes));
        for (unsigned i=0;i<4;++i) {
            uint64_t groups=io.execution.program.selected[i];
            assert(report.execution.base.lane[i].committed==groups);
            assert(report.execution.captured[i]==((io.execution.capture_mask>>i&1u)?groups:0u));
        }
        const unsigned calls=copies;
        assert(submit71(io) && !report.upload_attempted && !report.delivered && copies==calls);
    }
    void invalid71() {
        decltype(expected) previous{};
        std::memcpy(previous,expected,sizeof(expected));
        auto p=request(17,K2RT_STACK_LAST,15,15);
        auto cursor=cur;
        const auto start=copies;
        const auto old=launches;
        auto initial=hy;
        auto bad=[&](IO71 q) {
            assert(submit71(q) && !memcmp(&cursor,&cur,sizeof(cur)) && copies==start && old==launches);
            assert(!io_up71 && !io_down71 && initial==hy && !report.upload_attempted &&
                   !report.execution.base.progress.started && !report.delivered);
        };
        auto b=p; --b.bytes; bad(b);
        b=p; ++b.reserved; bad(b);
        b=p; b.input=nullptr; bad(b);
        b=p; --b.input_bytes; bad(b);
        b=p; b.input_bytes=UINT64_MAX; bad(b);
        b=p; b.input=reinterpret_cast<float*>(UINTPTR_MAX-3); bad(b);
        b=p; b.output=nullptr; bad(b);
        b=p; b.output_bytes+=8192; bad(b);
        b=p; b.output=hx.data()+2; bad(b);
        b=p; b.output=reinterpret_cast<float*>(&cur); bad(b);
        b=p; b.output=reinterpret_cast<float*>(&report); bad(b);
        b=p; b.output=reinterpret_cast<float*>(uintptr_t(b.output)+1); bad(b);
        b=p; ++b.execution.program.selected[1]; bad(b);
        b=p; ++b.execution.program.session; bad(b);
        b=p; b.execution.capture_mask=15; bad(b);
        b=p; b.execution.program.request.scratch=b.execution.program.request.x; bad(b);
        b=p; ++b.execution.program.request.y.root.owner; bad(b);
        b=p; b.execution.program.request.y.offset=UINT64_MAX-255; bad(b);
        b=p; b.execution.program.request.selection=K2RT_STACK_NONE; bad(b);
        hx[hx.size()-2]=std::numeric_limits<float>::infinity(); bad(p);
        hx[hx.size()-2]=std::numeric_limits<float>::quiet_NaN(); bad(p);
        std::memcpy(expected,previous,sizeof(expected));
    }
};

static void test_io71() {
    stack_observer=block_observer=observing=true;
    unsigned pairs=0,faults=0;
    for (unsigned d:{64u,128u}) for (unsigned layers:{1u,2u}) {
        Test71 s(d,layers);
        s.invalid71();
        for (unsigned m:{1u,2u,17u,64u,128u,129u}) for (unsigned mode:{0u,1u,2u}) {
            for (unsigned mask:{0u,3u,12u,15u}) {
                s.paired71(m,mode,15,mask);
                ++pairs;
                assert(!s.api.truncate(s.ctx,&s.cur,0));
            }
        }
        // Incremental calls keep their original physical rows through
        // two rewinds. Also exercise earlier tables on the same session.
        s.paired71(17,2,0,0);
        s.paired71(64,1,15,15);
        s.paired71(1,0,15,3);
        assert(!s.api.truncate(s.ctx,&s.cur,17));
        s.paired71(64,0,15,12);
        pairs+=4;
        s.paired(1,1,15);
        s.batch(1,1);
        s.leave();
    }
    for (unsigned f=1;f<=7;++f) {
        Test71 s(128,2);
        s.batch(1,1);
        auto io=s.request(17,K2RT_STACK_LAST,15,15);
        auto output=s.hy;
        auto before=s.cur;
        const auto fired=launches;
        if (f<=5) fault_io71=f;
        if (f==6) kunlun::fault66=11; // first projection writes and returns false
        if (f==7) fault_ew=ew_calls+13; // final norm
        const auto rc=s.submit71(io);
        kunlun::fault66=fault_ew=0;
        const auto &r=s.report;
        const auto &p=r.execution.base.progress;
        assert(rc && r.upload_attempted && !r.delivered && s.hy==output);
        if (f<=2) {
            assert(!r.download_attempted && !r.uploaded_bytes && !p.started && !p.committed);
            assert(!memcmp(&before,&s.cur,sizeof(before)) && launches==fired);
        } else if (f<=5) {
            assert(r.download_attempted && r.uploaded_bytes==io.input_bytes && p.started && p.committed);
            assert(r.downloaded_bytes==(f==5?io.output_bytes:0));
            assert(s.cur.committed==18 && s.cur.revision==before.revision+4 && !s.cur.pending);
        } else {
            assert(!r.download_attempted && r.uploaded_bytes==io.input_bytes && p.started && !p.committed);
            assert(s.cur.committed==1 && s.cur.pending==17 && launches>fired);
        }
        auto calls=copies;
        const auto issued=launches;
        assert(s.submit71(io)==K2RT_FAILED && !s.report.upload_attempted && !s.report.delivered);
        assert(s.submit(io.execution)==K2RT_FAILED && copies==calls && launches==issued);
        assert(s.hy==output);
        s.leave(rc);
        ++faults;
    }
    projected_rows.clear();
    stack_observer=block_observer=observing=false;
    std::printf("PASS Stack IO71 %u paired, %u faults, 21 invalid x 4, no partial delivery\n",pairs,faults);
}
}
