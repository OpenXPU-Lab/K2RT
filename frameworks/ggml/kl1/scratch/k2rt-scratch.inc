// SPDX-License-Identifier: Apache-2.0
// The scratch buffer type is private to a scheduler's PD0 backend.
struct K2Scratch {
    k2rt_dense_q4_api_v12 api{};
    ggml_backend_buffer_type buft{};
    type_context type{};
    uint64_t capacity = 0;
    int error = K2RT_OK;
    std::array<k2rt_dense_root_v1, 16> retained{};

    static uint64_t requested_capacity() {
        const char * raw = std::getenv("K2RT_KL1_SCRATCH_MIB");
        if (!raw || !std::strcmp(raw,"0")) return 0;
        GGML_ASSERT(*raw);
        uint64_t mib = 0;
        for (; *raw; ++raw) {
            GGML_ASSERT(*raw >= '0' && *raw <= '9');
            const unsigned digit = *raw - '0';
            GGML_ASSERT(mib <= ((UINT64_MAX >> 20) - digit) / 10);
            mib = 10 * mib + digit;
        }
        GGML_ASSERT(mib > 0);
        return mib << 20;
    }

    void fail(const char * op, int status) {
        if (!error) error = status;
        std::fprintf(stderr,"K2RT_SCRATCH56 error stage=%s status=%d first=%d\n",op,status,error);
    }

    void release(k2rt_dense_q4 * handle, k2rt_dense_root_v1 & token) {
        const uint64_t id = token.id;
        const int status = api.root_retire(handle,&token);
        std::fprintf(stderr,"K2RT_SCRATCH56 retire id=%llu cleared=%d status=%d\n",
            (unsigned long long)id,!token.id,status);
        if (status) fail("retire",status);
        if (!token.id) return;
        const auto slot = std::find_if(retained.begin(),retained.end(),[](const auto & v) { return !v.id; });
        GGML_ASSERT(slot != retained.end());
        *slot = token;
        token = {};
    }

    bool take(k2rt_dense_q4 * handle, size_t bytes, k2rt_dense_root_v1 & token, void * & address) {
        if (error) return false;
        uint64_t reserved = 0;
        int status = api.root_plan(bytes,&reserved);
        if (!status) status = api.root_acquire(handle,bytes,K2RT_DENSE_ROOT_PRESSURE_FENCE,&token);
        k2rt_dense_span_v1 span{};
        if (!status) status = api.root_view(handle,&token,0,bytes,&span);
        if (!status && (!span.base || span.base%256 || span.bytes != bytes || span.offset || span.pd || span.reserved))
            status = K2RT_FAILED;
        if (status) {
            fail("allocate",status);
            if (token.id) release(handle,token);
            return false;
        }
        address = reinterpret_cast<void *>(span.base);
        std::fprintf(stderr,"K2RT_SCRATCH56 acquire owner=%llu id=%llu logical=%zu reserved=%llu va=0x%llx align=256\n",
            (unsigned long long)token.owner,(unsigned long long)token.id,bytes,
            (unsigned long long)reserved,(unsigned long long)span.base);
        return true;
    }

    k2rt_dense_root_stats_v1 drain(k2rt_dense_q4 * handle) {
        for (auto & token : retained) if (token.id) {
            const int status = api.root_retire(handle,&token);
            if (status) fail("retire-retry",status);
        }
        k2rt_dense_root_stats_v1 stats{};
        int status = api.root_stats(handle,&stats);
        if (!status && stats.live_roots) status = K2RT_BUSY;
        if (!status) status = api.root_fence(handle);
        if (!status) status = api.root_stats(handle,&stats);
        if (!status && (stats.retirements != stats.acquisitions || stats.arena_retired_bytes)) status = K2RT_FAILED;
        if (status) fail("drain",status);
        if (stats.first_error) fail("sticky",stats.first_error);
        return stats;
    }

    void receipt(const k2rt_dense_root_stats_v1 & r, const k2rt_dense_stats_v1 & arena, int status, bool retained_handle) {
        std::fprintf(stderr,"K2RT_SCRATCH56 close capacity=%llu backings=%llu arena_peak=%llu acquired=%llu retired=%llu "
            "live=%llu peak_roots=%llu logical_peak=%llu pending=%llu unpublished=%llu guards=%llu "
            "guard_failures=%llu pressure_fences=%llu close=%d retained=%d first=%d\n",
            (unsigned long long)capacity,(unsigned long long)arena.arena_backings,(unsigned long long)arena.arena_peak,
            (unsigned long long)r.acquisitions,(unsigned long long)r.retirements,(unsigned long long)r.live_roots,
            (unsigned long long)r.peak_roots,(unsigned long long)r.logical_peak_bytes,
            (unsigned long long)r.arena_retired_bytes,(unsigned long long)r.retained_unpublished_bytes,
            (unsigned long long)r.guard_checks,(unsigned long long)r.guard_failures,
            (unsigned long long)r.arena_pressure_fences,status,retained_handle,error);
    }
};
