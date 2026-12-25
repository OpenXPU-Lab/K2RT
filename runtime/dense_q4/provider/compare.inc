// SPDX-License-Identifier: Apache-2.0
// Included inside the existing Dense mock's test_model after upload.
// The actual Dense, Model and Arena APIs run. Only Common and XRE are substitutes.
{
    std::lock_guard<std::recursive_mutex> guard(kunlun::runtime_mutex());
    const k2rt_dense_weight_ref_v1 ref{nullptr,native,packed,gen1,cfg.common_runtime};
    assert(native->info().k == int(shape.k) && native->info().n == int(shape.n));
    k2rt_dense_q4 * ctx = nullptr;
    assert(d.open_device(&device,&ctx) == 0);
    auto project = [&](const k2rt_dense_weight_ref_v1 &current, uint32_t rows) {
        return k2rt::q4::project(d,ctx,api,first,current,shape.k,shape.n,rows,x,y);
    };
    const auto before = launches;
    const auto copy_count = copies;
    const auto wait_count = waiting;
    auto old = ref;
    ++old.generation;
    const auto stale = project(old,1);
    assert(!stale.entered && stale.status == K2RT_OWNER && launches == before);

    for (uint32_t rows : {1,17,128,512}) {
        for (uint32_t i=0; i<rows; ++i) input[size_t(i)*shape.k] = float(i%4 + 1);
        const size_t words = size_t(shape.n)*rows;
        std::fill_n(output,words,-333.0f);
        assert(d.run_device(ctx,&ref,rows,&x,&y) == K2RT_OK);
        const std::vector<float> baseline(output,output+words);
        std::fill_n(output,words,444.0f);
        auto result = project(ref,rows);
        assert(result.completed() && result.route == state.route);
        assert(!std::memcmp(baseline.data(),output,words*sizeof(float)));
    }
    assert(copies == copy_count && waiting == wait_count && launches == before+8);
    k2rt_dense_stats_v1 observed{};
    assert(d.base.stats(ctx,&observed) == K2RT_OK && observed.submissions == 8);
    assert(!observed.inputs && !observed.readbacks && !observed.weight_uploads);
    fail_graph = true; // Common writes output, then throws. No retry or rescue.
    const auto error = project(ref,1);
    fail_graph = false;
    assert(error.entered && !error.completed() && error.status == K2RT_FAILED);
    assert(launches == before+9);
    assert(d.base.close(&ctx) == K2RT_FAILED && !ctx);
    std::puts("PASS registered Q4 provider: view/route, direct vs managed, failure after write");
}
