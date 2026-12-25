// SPDX-License-Identifier: Apache-2.0
// Included inside k2rt62. Only the synchronous owner sees the CPU vectors.
// The session keeps both allocations through a failed copy or wait, up to
// the same close fence that protects the initial table and zero fills.
using HostIO=k2rt_stack_io_v1;
using IOReport=k2rt_stack_io_report_v1;

struct IOTransfer {
    const HostIO &request;
    IOReport &report;

    static bool interval_ok(const void *base,uint64_t length,DeviceInterval &interval) {
        const uintptr_t addr=reinterpret_cast<uintptr_t>(base);
        if (!addr || addr%alignof(float) || !length || length>UINTPTR_MAX-addr) return false;
        interval={addr,addr+length};
        return true;
    }

    static bool isolated(const Cursor60 *cursor,const HostIO *p,const IOReport *out) {
        // Control object aliasing is a caller error. In particular, never
        // initialize a report on top of the output or the real cursor.
        DeviceInterval spans[5]{};
        if (!interval_ok(cursor,sizeof(*cursor),spans[0]) ||
            !interval_ok(p,sizeof(*p),spans[1]) ||
            !interval_ok(out,sizeof(*out),spans[2])) return false;
        for (unsigned i=0;i<3;++i) for (unsigned j=0;j<i;++j)
            if (overlaps(spans[i],spans[j])) return false;
        for (unsigned j=3;j<5;++j) {
            const auto *addr=j==3?p->input:p->output;
            const auto bytes=j==3?p->input_bytes:p->output_bytes;
            if (addr && interval_ok(addr,bytes,spans[j]) &&
                (overlaps(spans[j],spans[2]) || overlaps(spans[j],spans[0]) ||
                 overlaps(spans[j],spans[1]))) return false;
        }
        return true;
    }

    int prepare(k2rt_dense_q4 *ctx,uint32_t rows,uint32_t outputs) {
        const auto &r=request;
        DeviceInterval in{},out{};
        if (r.bytes!=sizeof(r) || r.reserved || r.input_bytes!=row*rows ||
            r.output_bytes!=row*outputs || !interval_ok(r.input,r.input_bytes,in) ||
            (!outputs && r.output) || (outputs && (!interval_ok(r.output,r.output_bytes,out) ||
                                                   overlaps(in,out)))) return K2RT_INVALID;
        auto &s=ctx->kv60;
        // No allocations after the first copy for staging these two arrays.
        s.host_x.resize(size_t(rows)*width);
        s.host_y.assign(size_t(outputs)*width,std::numeric_limits<float>::quiet_NaN());
        std::memcpy(s.host_x.data(),r.input,r.input_bytes);
        for (const float value:s.host_x)
            if (!std::isfinite(value)) return K2RT_INVALID;
        return K2RT_OK;
    }

    int upload(k2rt_dense_q4 *ctx,const Span &x) {
        report.upload_attempted=1;
        const auto n=request.input_bytes;
        const int rc=transfer(ctx,ptr(x),ctx->kv60.host_x.data(),n,kunlun::host_to_device);
        if (rc) return kv60_fail(ctx,rc);
        report.uploaded_bytes=n;
        return K2RT_OK;
    }

    int publish(k2rt_dense_q4 *ctx,const Span &y) {
        const auto n=request.output_bytes;
        if (n) {
            auto &buf=ctx->kv60.host_y;
            report.download_attempted=1;
            const int rc=transfer(ctx,buf.data(),ptr(y),n,kunlun::device_to_host);
            if (rc) return kv60_fail(ctx,rc);
            report.downloaded_bytes=n;
            for (const float value:buf)
                if (!std::isfinite(value)) return kv60_fail(ctx,K2RT_FAILED);
            std::memcpy(request.output,buf.data(),n);
        }
        report.delivered=1;
        return K2RT_OK;
    }
};
