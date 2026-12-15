#include "dispatch.h"

#include <array>
#include <cassert>
#include <cstring>
#include <limits>

using namespace main41;

struct k2rt_v04_session {
    k2rt_v04_report report{};
    Views views{};
    Experts experts{};
    unsigned validated = 0;
    bool fail_h;

    explicit k2rt_v04_session(bool fail) : fail_h(fail) {
        report.pd_mask = report.pinned_mask = 3;
        for (std::size_t i = 0; i != views.size(); ++i) views[i] = {1 + i, 0, slot_bytes[i]};
        for (std::size_t i = 0; i != experts.size(); ++i)
            experts[i] = {{40, i * gu_weight_bytes, gu_weight_bytes}, {41, i * down_weight_bytes, down_weight_bytes}};
    }
};

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session* s, k2rt_v04_report* r) {
    *r = s->report;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session* s, uint32_t pd, uint64_t h,
                                                 const k2rt_v04_arg* args, std::size_t count) {
    assert(pd == 1 && s->validated < 52 && s->report.h2d_bytes == 0);
    if (h == 3) assert(count == 17 && args[16].kind == K2RT_V04_PTR && args[16].bytes == 64);
    if (h == 6) assert(s->validated == 26 && count == 6);
    ++s->validated;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session* s, uint32_t pd, uint64_t,
                                        const k2rt_v04_arg*, std::size_t) {
    assert(pd == 1 && s->validated == 52);
    ++s->report.launch_attempts;
    ++s->report.launches;
    s->report.pending_mask = 2;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session* s, uint32_t pd) {
    constexpr std::array<unsigned, 4> boundary{1, 26, 27, 52};
    assert(pd == 1 && s->report.pending_mask == 2 && s->report.waits < boundary.size());
    assert(s->report.launches == boundary[s->report.waits]);
    ++s->report.waits;
    s->report.pending_mask = 0;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session* s, uint32_t pd, uint64_t, uint64_t,
                                        const void*, uint64_t bytes) {
    assert(pd == 1 && s->report.launches == 0);
    s->report.h2d_bytes += bytes;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session* s, uint32_t pd, uint64_t handle, uint64_t,
                                          void* data, uint64_t bytes) {
    assert(pd == 1 && !s->report.pending_mask);
    std::memset(data, 0, bytes);
    if (s->fail_h && handle == 1 + static_cast<std::size_t>(Slot::h)) {
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(data, &nan, sizeof(nan));
    }
    s->report.d2h_bytes += bytes;
    return K2RT_OK;
}

int main() {
    const Kernels kernels{1, 2, 3, 4, 5, 6};
    std::array<float, model_width> x{}, y{};
    std::array<float, expert_count> coefficients{};
    coefficients.fill(0.125f);
    for (bool fail : {false, true}) {
        k2rt_v04_session s(fail);
        DispatchReport out{};
        y.fill(-1.0f);
        const auto rc = dispatch(&s, 1, kernels, s.views, s.experts, x.data(), coefficients.data(), y.data(), out);
        assert(out.owner_must_retire == fail);
        if (fail) {
            assert(rc == DispatchStatus::output_invalid && out.launches == 26 && out.waits == 2 && y[0] == -1.0f);
        } else {
            assert(rc == DispatchStatus::ok && out.launches == 52 && out.waits == 4 && y[0] == 0.0f);
            assert(out.h2d_bytes == 8256 && out.d2h_bytes == 60736);
        }
    }
}
