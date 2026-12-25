// SPDX-License-Identifier: Apache-2.0
#ifndef K2RT_DENSE_Q4_PROVIDER_MANAGED_HPP
#define K2RT_DENSE_Q4_PROVIDER_MANAGED_HPP

#include "k2rt_model_q4.h"

// Same-process C++17 adapter for one synchronous PD0 F32 x model Q4_0.
// No registration, device selection, allocator or independent workspace.
namespace k2rt::q4 {

enum class Reason : uint32_t {
    complete, api, argument, domain, model, generation, representation,
    plan, extent, binding, execution
};

struct Result {
    k2rt_status status;
    Reason reason;
    uint32_t route;  // model storage flags only. Not a kernel-hit observation.
    bool entered;    // run_device was called. Not an SDK submission count.
    bool completed() const noexcept {
        return entered && status == K2RT_OK && reason == Reason::complete;
    }
};

namespace detail {
inline bool fits(const k2rt_dense_span_v1 &span, uint64_t length, uint64_t alignment) noexcept {
    return span.base && !span.reserved && span.base <= UINTPTR_MAX &&
           span.bytes <= UINTPTR_MAX - span.base && span.offset <= span.bytes &&
           length && length <= span.bytes - span.offset &&
           (span.base + span.offset) % alignment == 0;
}
}  // namespace detail

// Caller checks actual native.info().k/n against the graph at the borrow site.
// Model v1 exposes byte capacity, not dimensions. Neither an equal byte count
// nor a route bit is a shape certificate. Keep all roots and the model alive,
// under the original Common runtime mutex on the opening thread, through return.
// Before entering this function select the ordinary, registered path only.
// No return value licenses a retry, a CPU rescue, or a second submission.
[[nodiscard]] inline Result project(
    const k2rt_dense_q4_api_v11 &api, k2rt_dense_q4 *ctx,
    const k2rt_model_q4_api_v1 &models, k2rt_model_q4_token token,
    const k2rt_dense_weight_ref_v1 &ref, uint32_t k, uint32_t n, uint32_t m,
    const k2rt_dense_span_v1 &x, const k2rt_dense_span_v1 &y) {
    const auto &v = api.base;
    if (v.major != 1 || v.reserved ||
        !((v.minor == 1 && v.bytes == sizeof(api)) ||
          (v.minor == 2 && v.bytes == sizeof(k2rt_dense_q4_api_v12))) ||
        !api.plan_device || !api.run_device ||
        models.major != 1 || models.minor || models.reserved ||
        models.bytes != sizeof(models) || !models.state || !models.borrow_common)
        return {K2RT_VERSION, Reason::api, 0, false};
    if (!ctx || !token.id || ref.owned || !ref.common || !ref.common_runtime ||
        !ref.generation || !k || k > 16384 || k % 32 || !n || n > 16384 ||
        n % 64 || !m || m > 4096)
        return {K2RT_INVALID, Reason::argument, 0, false};
    if (ref.packed.pd || x.pd || y.pd)
        return {K2RT_OWNER, Reason::domain, 0, false};

    k2rt_model_q4_state state{};
    auto rc = models.state(&token, &state);
    if (rc != K2RT_OK) return {rc, Reason::model, 0, false};
    const uint32_t route = state.route;
    if (state.failed || state.last_sdk)
        return {K2RT_FAILED, Reason::model, route, false};
    if (!state.uploads || state.generation != ref.generation)
        return {K2RT_OWNER, Reason::generation, route, false};
    constexpr uint32_t wave = K2RT_MODEL_Q4_WAVE102 | K2RT_MODEL_Q4_WAVE60;
    if (!(route & K2RT_MODEL_Q4_V7) || (route & ~(K2RT_MODEL_Q4_V7 | wave)) ||
        (route & wave) == wave || (state.flags & ~uint32_t(K2RT_MODEL_Q4_NEOX)) ||
        !state.written_primary_bytes || state.written_primary_bytes > state.packed_capacity)
        return {K2RT_UNSUPPORTED, Reason::representation, route, false};

    // The model policy excludes name-selected W4/W8 and HPC54 storage.
    // Ask the same Dense DSO for its current V7 size, including wave padding.
    const k2rt_dense_shape_v1 shape{k, n, nullptr};
    k2rt_dense_device_plan_v1 plan{};
    rc = api.plan_device(&shape, m, &plan);
    if (rc != K2RT_OK) return {rc, Reason::plan, route, false};
    const auto &p = plan.host_plan;
    if (p.packed_weight_bytes != state.packed_capacity ||
        p.raw_q4_bytes != uint64_t(k / 32) * n * 18 ||
        p.input_bytes != uint64_t(k) * m * 4 || p.output_bytes != uint64_t(n) * m * 4 ||
        !detail::fits(ref.packed, p.packed_weight_bytes, 256) ||
        !detail::fits(x, p.input_bytes, 4) || !detail::fits(y, p.output_bytes, 4))
        return {K2RT_INVALID, Reason::extent, route, false};

    void *alias = nullptr;
    rc = models.borrow_common(&token, ref.common_runtime, &alias);
    if (rc != K2RT_OK) return {rc, Reason::binding, route, false};
    if (alias != ref.common) return {K2RT_OWNER, Reason::binding, route, false};
    // Dense alone validates the actual native pointer, live roots, overlaps,
    // owner thread and workspace, and owns the synchronous call and its errors.
    rc = api.run_device(ctx, &ref, m, &x, &y);
    return {rc, rc == K2RT_OK ? Reason::complete : Reason::execution, route, true};
}

}  // namespace k2rt::q4
#endif
