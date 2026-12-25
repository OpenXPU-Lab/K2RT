// SPDX-License-Identifier: Apache-2.0
// Included by stack62.inc inside k2rt62. All access is synchronous under
// the owner's existing lock. The local observation expires with the call.
using Program=k2rt_stack_program_v1;
using Report=k2rt_stack_report_v1;
using Lane=k2rt_stack_lane_v1;

struct Observation {
    uint32_t mask{};
#ifdef K2RT_STACK_GROUP66
    const Program *request{};
    Report *report{};
    k2rt66::Counts before[4]{};

    int start(const k2rt_dense_q4 *ctx,const Cursor60 &cursor) {
        if (!request) return K2RT_OK;
        const auto &p=*request;
        const auto &r=p.request;
        const auto &s=ctx->group66;
        if (p.bytes!=sizeof(p) || p.reserved || p.layers!=ctx->kv60.config.layers ||
            !p.layers || (p.mask&~15u)) return K2RT_INVALID;
        if (p.generation!=cursor.generation || p.session!=cursor.session ||
            p.revision!=cursor.revision) return K2RT_OWNER;
        const auto short_last=uint32_t(r.selection==K2RT_STACK_LAST && r.rows>1);
        const auto single=r.rows==1;
        const uint32_t possible[]={single?p.layers:0u,single?0u:p.layers,
                                   single?p.layers:short_last,single?0u:p.layers-short_last};
        if (p.mask && (s.busy || s.exposed)) return K2RT_BUSY;
        if (s.first_error) return K2RT_FAILED;
        if (s.serial>UINT64_MAX-uint64_t(2)*p.layers ||
            ctx->info.submissions>UINT64_MAX-uint64_t(7)*p.layers) return K2RT_INVALID;
        for (unsigned i=0;i<4;++i) {
            const bool requested=(p.mask&(1u<<i))!=0;
            if ((requested && !possible[i]) ||
                p.selected[i]!=(requested?possible[i]:0u)) return K2RT_INVALID;
            const auto &b=s.lane[i/2][i%2];
            const uint64_t room=UINT64_MAX-uint64_t(p.layers)*3;
            if (b.attempts>room || b.declined>room || b.rejected>room || b.started>room ||
                b.prepared>room || b.submitted>room || b.committed>room || b.failed>room)
                return K2RT_INVALID;
            before[i]=b;
        }
        mask=p.mask;
        return K2RT_OK;
    }

    bool snapshot(const k2rt_dense_q4 *ctx) {
        if (!request) return true;
        const auto &s=ctx->group66;
        report->first_group_error=s.first_error;
        report->failed_stage=s.failed_stage;
        bool ok=!s.busy && !s.first_error && !s.failed_stage;
        for (unsigned i=0;i<4;++i) {
            const auto &f=s.lane[i/2][i%2],&b=before[i];
            auto &d=report->lane[i];
            d=Lane{f.attempts-b.attempts,f.declined-b.declined,
                   f.rejected-b.rejected,f.started-b.started,
                   f.prepared-b.prepared,f.submitted-b.submitted,
                   f.committed-b.committed,f.failed-b.failed};
            if (d.attempts!=request->selected[i] || d.declined>d.attempts ||
                d.rejected || d.failed || d.started!=d.attempts-d.declined ||
                d.prepared!=d.started || d.committed!=d.started ||
                d.submitted!=d.committed*(i<2?3u:2u)) ok=false;
        }
        return ok;
    }
#else
    int start(const k2rt_dense_q4 *,const Cursor60 &) { return K2RT_OK; }
    bool snapshot(const k2rt_dense_q4 *) { return true; }
#endif
};
