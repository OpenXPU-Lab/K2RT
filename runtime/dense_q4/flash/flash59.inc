// SPDX-License-Identifier: Apache-2.0
// Included in dense_q4.cpp beside its existing controlled C entry points.
namespace {
bool flash59_env(const char *key, const char *value) {
    const char *text = std::getenv(key);
    return text && !std::strcmp(text, value);
}

bool flash59_policy() {
    return
#if defined(K2RT_LONG59_V2) && K2RT_LONG59_V2 == 1
           flash59_env("K2RT_KL1_TG58","0") &&
#endif
           flash59_env("K2RT_KL1_FLASH_NATIVE", "1") && flash59_env("K2RT_KL1_ROW58", "1") &&
           flash59_env("K2RT_KL1_KV57", "0") && flash59_env("K2RT_KL1_KV57_WHOLE", "0") &&
           flash59_env("KUNLUN_M1_FAST", "0") && flash59_env("KUNLUN_PP_FAST", "0") &&
           flash59_env("KUNLUN_FLASH_KV_DMA", "0") && flash59_env("KUNLUN_FLASH_KV_MAX", "0") &&
           flash59_env("KUNLUN_FLASH_DECODING", "0") && flash59_env("KUNLUN_FLASH_PIPELINE", "0") &&
           flash59_env("KUNLUN_FLASH_TG_GROUP", "0") && flash59_env("KUNLUN_LARGE_PP", "1") &&
           flash59_env("KUNLUN_FLASH_BLOCK", "512") && flash59_env("KUNLUN_FLASH_QUERY_TILE", "128") &&
           flash59_env("KUNLUN_FLASH_KQ", "reuse1024") && flash59_env("KUNLUN_FLASH_PV", "narrow") &&
           flash59_env("KUNLUN_FLASH_ONLINE", "ordered") && !std::getenv("KUNLUN_FLASH_DECODING_PROFILE") &&
           !std::getenv("KUNLUN_FLASH_TRACE");
}

int flash59_identity(k2rt_dense_q4 *ctx, const void *runtime) {
    if (runtime != &kunlun::runtime_mutex() || !flash59_registered(ctx) || !owns(ctx)) return K2RT_OWNER;
    return pd_status();
}

struct Flash59Range {
    uint64_t base, bytes, ptr, span;
};

struct Flash59Prepared {
    kunlun::Flash4Layout layout{};
    Flash59Range ranges[5]{};
    k2rt_flash_plan_v1 plan{};
};

int flash59_layout(const k2rt_flash_view_v1 &v, kunlun::Tensor4Layout &layout) {
    if (v.dtype != K2RT_FLASH_F16 && v.dtype != K2RT_FLASH_F32) return K2RT_INVALID;
    const uint64_t word = v.dtype == K2RT_FLASH_F16 ? 2 : 4;
    uint64_t span = word;
    for (unsigned i = 0; i < 4; ++i) {
        if (!v.ne[i] || v.ne[i] > 65536 || !v.nb[i] || v.nb[i] > INT_MAX) return K2RT_INVALID;
        layout.ne[i] = static_cast<int>(v.ne[i]);
        layout.nb[i] = static_cast<int>(v.nb[i]);
        span += uint64_t(v.ne[i] - 1) * v.nb[i];
    }
    layout.type = word == 2 ? kunlun::InputType::f16 : kunlun::InputType::f32;
    return span > INT_MAX || span != v.span_bytes || *kunlun::tensor4_reason(layout) ? K2RT_INVALID : K2RT_OK;
}

bool flash59_overlap(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return a < b + m && b < a + n;
}

int flash59_range(k2rt_dense_q4 *ctx, const k2rt_flash_desc_v1 &d, unsigned i, Flash59Range &r) {
    const auto &v = d.views[i];
    const auto &e = v.external;
    if (v.storage == K2RT_FLASH_MANAGED) {
        if (e.base || e.bytes || e.generation || e.pd || e.reserved || !v.root.id || !v.root.owner) return K2RT_INVALID;
        k2rt_dense_span_v1 span{};
        const int status = root_view_impl(ctx, &v.root, v.offset, v.span_bytes, &span);
        if (status) return status;
        r = {span.base, span.bytes, span.base + span.offset, v.span_bytes};
    } else if (v.storage == K2RT_FLASH_BORROWED) {
        if (i == K2RT_FLASH_Y || v.root.id || v.root.owner || !e.base || !e.bytes || !e.generation ||
            e.pd || e.reserved || e.base > UINTPTR_MAX || e.bytes > UINTPTR_MAX - e.base ||
            v.offset > e.bytes || v.span_bytes > e.bytes - v.offset || !d.borrow_owner || !d.validate_external)
            return K2RT_INVALID;
        // Managed allocations, including guards, cannot be resupplied as foreign leases.
        for (auto *c = flash59_contexts; c; c = c->flash59_next)
            for (const auto &root : c->roots)
                if (root.range.address && flash59_overlap(e.base, e.bytes, root.range.address, root.range.bytes))
                    return K2RT_OWNER;
        const int status = d.validate_external(d.borrow_owner, &e);
        if (status) return status;
        r = {e.base, e.bytes, e.base + v.offset, v.span_bytes};
    } else {
        return K2RT_INVALID;
    }
    uint64_t alignment = i <= K2RT_FLASH_V ? 32 : 4;
    return r.ptr % alignment || ((r.ptr ^ (r.ptr+r.span-1)) >> 32) ? K2RT_INVALID : K2RT_OK;
}

bool flash59_dense(const kunlun::Tensor4Layout &layout, int rows) {
    uint64_t expected = layout.type == kunlun::InputType::f16 ? 2 : 4;
    for (unsigned i = 0; i < 4; ++i) {
        int count = i == 1 ? rows : layout.ne[i];
        if (count > 1 && uint64_t(layout.nb[i]) != expected) return false;
        expected *= count;
    }
    return true;
}

bool flash59_copy(const kunlun::Tensor4Layout &layout, int rows) {
    if (flash59_dense(layout, rows)) return false;
    if (layout.type == kunlun::InputType::f32) return true;
    uint64_t bytes = 2, span = 2;
    for (unsigned i = 0; i < 4; ++i) {
        const int count = i == 1 ? rows : layout.ne[i];
        bytes *= count;
        span += uint64_t(count-1)*layout.nb[i];
    }
    return bytes != span;
}

int flash59_prepare(k2rt_dense_q4 *ctx, const k2rt_flash_desc_v1 *d, Flash59Prepared &p) {
    if (!d || d->bytes != sizeof(*d) || d->reserved || !std::isfinite(d->scale)) return K2RT_INVALID;
    int status = flash59_identity(ctx, d->common_runtime);
    if (status) return status;
    if (d->generation != ctx->flash59_generation) return K2RT_OWNER;
    if (ctx->info.failed) return K2RT_FAILED;
    if (!flash59_policy() || !root_capable(ctx) || d->contract != K2RT_FLASH_ROW58) return K2RT_UNSUPPORTED;
    auto &f = p.layout;
    kunlun::Tensor4Layout *layouts[] = {&f.q, &f.k, &f.v, &f.mask, &f.y};
    for (unsigned i = 0; i < 5; ++i) {
        status = flash59_layout(d->views[i], *layouts[i]);
        if (status) return status;
    }
    f.has_mask = true;
    f.scale = d->scale;
    const int dim = f.q.ne[0], m = f.q.ne[1], heads = f.q.ne[2], kvh = f.k.ne[2], s = f.k.ne[1];
    if (!k2rt_flash_row58_shape_v1(dim, heads, kvh, m, s) || f.q.ne[3] != 1 || f.k.ne[3] != 1 || f.v.ne[3] != 1 ||
        f.mask.ne[2] != 1 || f.mask.ne[3] != 1 || f.mask.nb[1] % 4 || f.mask.nb[1] > (1 << 20) ||
        (m > 128 && f.q.nb[1] % 32) || *kunlun::flash_attention_reason(f)) return K2RT_UNSUPPORTED;
    for (unsigned i = 0; i < 5; ++i) {
        status = flash59_range(ctx, *d, i, p.ranges[i]);
        if (status) return status;
        if (d->views[i].storage == K2RT_FLASH_MANAGED) ++p.plan.managed_views;
        else ++p.plan.borrowed_views;
    }
    const auto &y = p.ranges[K2RT_FLASH_Y];
    for (unsigned i = 0; i < K2RT_FLASH_Y; ++i) {
        const auto &x = p.ranges[i];
        if (flash59_overlap(y.ptr, y.span, x.ptr, x.span)) return K2RT_INVALID;
    }
    const uint64_t slices = (m + 127) / 128, blocks = (s + 511) / 512;
    p.plan.query_rows = m;
    p.plan.query_slices = slices;
    p.plan.key_blocks = slices * blocks;
    p.plan.row_kernel_launches_expected = 4*slices + 3*p.plan.key_blocks;
    p.plan.block = static_cast<uint32_t>(std::min(s, 512));
    p.plan.query_tile = 128;
    p.plan.q_cast_calls_expected = f.q.type == kunlun::InputType::f32 ? slices : 0;
    p.plan.kv_copies_expected = slices*(flash59_copy(f.k, s) + flash59_copy(f.v, s));
    for (int first = 0; first < m; first += 128)
        p.plan.q_copies_expected += flash59_copy(f.q, std::min(128, m - first));
    return K2RT_OK;
}

int flash59_context(k2rt_dense_q4 *ctx, const void *runtime, uint64_t *generation) {
    return controlled([&]() -> int {
        if (!generation) return K2RT_INVALID;
        const int status = flash59_identity(ctx, runtime);
        if (status) return status;
        if (!flash59_policy() || !root_capable(ctx)) return K2RT_UNSUPPORTED;
        if (ctx->info.failed) return K2RT_FAILED;
        *generation = ctx->flash59_generation;
        return K2RT_OK;
    });
}

int flash59_probe(k2rt_dense_q4 *ctx, const k2rt_flash_desc_v1 *d, k2rt_flash_plan_v1 *out) {
    return controlled([&]() -> int {
        if (!out) return K2RT_INVALID;
        Flash59Prepared p;
        const int status = flash59_prepare(ctx, d, p);
        if (!status) *out = p.plan;
        return status;
    });
}

int flash59_failed(k2rt_dense_q4 *ctx, int status) {
    auto &s = ctx->flash59_stats;
    ++s.failed;
    if (!s.first_error) s.first_error = status;
    return failure(ctx, status);
}

int flash59_run(k2rt_dense_q4 *ctx, const k2rt_flash_desc_v1 *d, k2rt_flash_result_v1 *out) {
    // After entering Common, a false return can follow a partial multi-slice
    // operation. No path retries it; keep the context sticky and closable.
    return controlled([&]() -> int {
        if (!out) return K2RT_INVALID;
        Flash59Prepared p;
        const int status = flash59_prepare(ctx, d, p);
        if (status) return status;
        auto &stats = ctx->flash59_stats;
        ++stats.attempted;
        try {
            if (!ctx->flash59_kernel) ctx->flash59_kernel = std::make_unique<kunlun::Kernel>();
            auto &kernel = *ctx->flash59_kernel;
            const auto before = kunlun::flash_statistics(kernel);
            auto ptr = [&](unsigned i) { return reinterpret_cast<void *>(p.ranges[i].ptr); };
            auto span = [&](unsigned i) { return p.ranges[i].span; };
            if (!kunlun::flash_attention(kernel, 0, ptr(4), span(4), ptr(0), span(0), ptr(1), span(1),
                                         ptr(2), span(2), ptr(3), span(3), p.layout))
                return flash59_failed(ctx, K2RT_BACKEND);
            const auto after = kunlun::flash_statistics(kernel);
            if (after.calls < before.calls || after.calls - before.calls != p.plan.query_slices ||
                after.block != int(p.plan.block) || after.query_tile != int(p.plan.query_tile))
                return flash59_failed(ctx, K2RT_FAILED);
            ++stats.completed;
            stats.common_slices += after.calls - before.calls;
            stats.query_rows += p.plan.query_rows;
            stats.key_blocks += p.plan.key_blocks;
            stats.row_kernel_launches_expected += p.plan.row_kernel_launches_expected;
            stats.workspace_hbm = after.hbm_workspace_bytes;
            stats.workspace_l3 = after.l3_workspace_bytes;
            *out = {p.plan, after.calls-before.calls, stats.workspace_hbm, stats.workspace_l3};
            return K2RT_OK;
        } catch (const std::bad_alloc &) {
            return flash59_failed(ctx, K2RT_NOMEM);
        } catch (...) {
            return flash59_failed(ctx, K2RT_FAILED);
        }
    });
}

int flash59_stats(k2rt_dense_q4 *ctx, const void *runtime, uint64_t generation, k2rt_flash_stats_v1 *out) {
    return controlled([&]() -> int {
        if (!out) return K2RT_INVALID;
        const int status = flash59_identity(ctx, runtime);
        if (status) return status;
        if (generation != ctx->flash59_generation) return K2RT_OWNER;
        *out = ctx->flash59_stats;
        return K2RT_OK;
    });
}
} // namespace

extern "C" __attribute__((visibility("default")))
k2rt_status k2rt_flash_get_api(const k2rt_request *req, void *out, uint32_t *written) {
    if (written) *written = 0;
    if (!req || !out || !written || req->reserved || req->minor_min > req->minor_max) return K2RT_INVALID;
    if (req->major != 1 || req->minor_min != 0 || req->table_capacity < sizeof(k2rt_flash_api_v1)) return K2RT_VERSION;
    constexpr k2rt_flash_api_v1 table{1, 0, sizeof(table), 0, flash59_context, flash59_probe, flash59_run, flash59_stats};
    std::memcpy(out, &table, sizeof(table));
    *written = sizeof(table);
    return K2RT_OK;
}
