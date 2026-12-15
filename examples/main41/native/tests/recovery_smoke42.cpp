#include "../src/dispatch42_recovery.cpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

using namespace main41;

struct k2rt_v04_session {
    k2rt_v04_report report{};
    Views views{};
    Experts experts{};
    unsigned validated = 0;
    enum Case { clean, nan, small, all_small, changes_code, over_limit, bad_q, bad_scale };
    Case kind;
    unsigned h_uploads=0;

    explicit k2rt_v04_session(Case value) : kind(value) {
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

extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session* s, uint32_t pd, uint64_t id, uint64_t,
                                        const void* source, uint64_t bytes) {
    assert(pd == 1 && !s->report.pending_mask);
    if(s->report.launches){
        assert(s->report.launches==26 && s->report.waits==2 && id==1+static_cast<size_t>(Slot::h) && bytes==16384);
        const auto *input=static_cast<const float *>(source);
        assert(input[0]==127*0x1p-40f && word(input[1])==0 && word(input[2])==0x80000000u && word(input[3])==0);
        s->h_uploads++;
    }
    s->report.h2d_bytes += bytes;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session* s, uint32_t pd, uint64_t handle, uint64_t,
                                          void* data, uint64_t bytes) {
    assert(pd == 1 && !s->report.pending_mask);
    std::memset(data, 0, bytes);
    if (handle==1+static_cast<size_t>(Slot::h) && s->kind!=k2rt_v04_session::clean){
        auto *row=static_cast<float *>(data);
        row[0]=127*0x1p-40f;
        row[1]=0x1p-41f;
        row[2]=-0.0f;
        row[3]=std::numeric_limits<float>::denorm_min();
        if(s->kind==k2rt_v04_session::nan) row[0]=std::numeric_limits<float>::quiet_NaN();
        if(s->kind==k2rt_v04_session::all_small) row[0]=0;
        if(s->kind==k2rt_v04_session::changes_code) row[1]=std::nextafter(row[1],1.0f);
        if(s->kind==k2rt_v04_session::over_limit) row[0]=0x1p65f;
    }
    if(s->h_uploads && handle==1+static_cast<size_t>(Slot::down_q)){
        auto *codes=static_cast<uint8_t *>(data);
        codes[0]=129;
        if(s->kind==k2rt_v04_session::bad_q) codes[1]=1;
    }
    if(s->h_uploads && handle==1+static_cast<size_t>(Slot::down_ar)){
        const float total=s->kind==k2rt_v04_session::bad_q?-126.0f:-127.0f;
        const float scale=s->kind==k2rt_v04_session::bad_scale?-0x1.01p-40f:-0x1p-40f;
        std::memcpy(data,&total,4);
        std::memcpy(static_cast<uint8_t *>(data)+64,&scale,4);
    }
    s->report.d2h_bytes += bytes;
    return K2RT_OK;
}

int main() {
    const Kernels kernels{1, 2, 3, 4, 5, 6};
    std::array<float, model_width> x{}, y{};
    std::array<float, expert_count> coefficients{};
    coefficients.fill(0.125f);
    for (auto kind : {k2rt_v04_session::clean,k2rt_v04_session::nan,k2rt_v04_session::small,
                      k2rt_v04_session::all_small,k2rt_v04_session::changes_code,k2rt_v04_session::over_limit,
                      k2rt_v04_session::bad_q,k2rt_v04_session::bad_scale}) {
        k2rt_v04_session s(kind);
        DispatchReport out{};
        y.fill(-1.0f);
        const auto rc = dispatch(&s, 1, kernels, s.views, s.experts, x.data(), coefficients.data(), y.data(), out);
        if (kind==k2rt_v04_session::nan) {
            assert(rc == DispatchStatus::output_invalid && out.launches == 26 && out.waits == 2 && y[0] == -1.0f);
            assert(out.owner_must_retire && out.invalid_h_rows==1 && !s.h_uploads);
        } else if(kind==k2rt_v04_session::clean || kind==k2rt_v04_session::small){
            assert(rc == DispatchStatus::ok && out.launches == 52 && out.waits == 4 && y[0] == 0.0f);
            const bool fixed=kind==k2rt_v04_session::small;
            assert(!out.owner_must_retire && out.h2d_bytes==8256+(fixed?16384:0) && out.d2h_bytes==60736);
            assert(out.h_zero_words==(fixed?2:0) && !out.x_zero_words && s.h_uploads==unsigned(fixed));
        } else if(kind==k2rt_v04_session::bad_q || kind==k2rt_v04_session::bad_scale){
            assert(rc==DispatchStatus::q8_invalid && out.launches==27 && out.waits==3 && y[0]==-1.0f);
            assert(out.owner_must_retire && out.h_zero_words==2 && s.h_uploads==1);
        } else {
            assert(rc==DispatchStatus::h_range && out.launches==26 && out.waits==2 && y[0]==-1.0f);
            assert(out.invalid_h_rows==1 && !s.h_uploads && !out.h_zero_words);
        }
    }
    std::array<float,256> input{}, copy{};
    input[0]=-(127*0x1p-40f);
    input[1]=-0x1p-41f;
    input[2]=-0.0f;
    input[3]=-std::numeric_limits<float>::denorm_min();
    copy=input;
    uint32_t words=0;
    assert(recover_q8(input.data(),input.size(),copy.data(),words) && words==2);
    assert(word(copy[0])==word(input[0]) && word(copy[1])==0 && word(copy[2])==0x80000000u && word(copy[3])==0);
    input[1]=std::nextafter(input[1],-1.0f);
    assert(!recover_q8(input.data(),input.size(),copy.data(),words));
    x[0]=0x1p-45f;
    k2rt_v04_session blocked(k2rt_v04_session::clean);
    DispatchReport out{};
    assert(dispatch(&blocked,1,kernels,blocked.views,blocked.experts,x.data(),coefficients.data(),y.data(),out)==DispatchStatus::x_range);
    assert(!blocked.report.h2d_bytes && !blocked.report.launches && !out.x_zero_words);
}
