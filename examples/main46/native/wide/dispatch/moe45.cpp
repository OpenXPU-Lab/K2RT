// SPDX-License-Identifier: Apache-2.0
// Native17 borrowed-session route. Q8_K gates and issue accounting from MOE44.
#include "moe45.h"
#include "dispatch.h"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace main41 {
namespace {

using Clock = std::chrono::steady_clock;
using Bytes = std::uint8_t;
constexpr std::uint32_t f32_one = 0x3f800000;
constexpr std::uint32_t f32_abs_mask = 0x7fffffffu;
constexpr std::uint32_t q8_min_nonzero = 0x2b800000u;
constexpr std::uint32_t q8_max_magnitude = 0x5f800000u;
constexpr std::size_t gu_k = 2048, gu_n = 1024, down_k = 512, down_n = 2048;
constexpr std::size_t sdnn_arguments = 17;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(model_width == gu_k && model_width == down_n);
static_assert(K2RT_V04_ARGS == sdnn_arguments, "use the admitted 17-argument provider header");

constexpr std::size_t index(Slot slot) { return static_cast<std::size_t>(slot); }
constexpr std::size_t size(Slot slot) { return slot_bytes[index(slot)]; }

struct Command {
    std::uint64_t kernel;
    std::size_t count;
    std::array<k2rt_v04_arg, sdnn_arguments> args;
};

std::uint64_t elapsed(Clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
}

std::uint32_t word(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

bool domain(const float* values, std::size_t count) {
    for (std::size_t i = 0; i != count; ++i) {
        const auto magnitude = word(values[i]) & f32_abs_mask;
        if (magnitude && (magnitude < q8_min_nonzero || magnitude > q8_max_magnitude)) return false;
    }
    return true;
}

bool finite(float value) {
    return (word(value) & 0x7f800000u) != 0x7f800000u;
}

bool below_domain(std::uint32_t bits) {
    const auto magnitude = bits & f32_abs_mask;
    return magnitude != 0 && magnitude < q8_min_nonzero;
}

double exact_f32_magnitude(std::uint32_t bits) {
    const auto exponent = (bits >> 23) & 255u;
    const auto significand = (bits & 0x7fffffu) | (exponent ? 0x800000u : 0u);
    return std::ldexp(static_cast<double>(significand), exponent ? static_cast<int>(exponent) - 150 : -149);
}

// Call only with round-to-nearest/even. Each modified value is strictly below
// the original legal principal magnitude, so the first signed peak and both
// binary32 divisions are unchanged. The exact product of the two binary32
// significands fits binary64. A magnitude at most 1/2 cannot round away from
// zero in the encoder's ties-to-even integer conversion. Decode from raw bits
// so host DAZ cannot turn a subnormal input into a false proof.
bool recover_q8(const float* original, std::size_t k, float* copy, std::uint32_t& changed) {
    changed = 0;
    for (std::size_t b = 0; b != k; b += 256) {
        auto* row = original + b;
        std::uint32_t peak = 0;
        bool has_small = false;
        for (std::size_t i = 0; i != 256; ++i) {
            const auto magnitude = word(row[i]) & f32_abs_mask;
            if (magnitude > q8_max_magnitude) return false;
            peak = std::max(peak, magnitude);
            has_small |= below_domain(magnitude);
        }
        if (!has_small) continue;
        if (peak < q8_min_nonzero) return false;
        float peak_value;
        std::memcpy(&peak_value, &peak, sizeof(peak));
        const volatile float scale = 127.0f / peak_value;
        const auto exact_scale = exact_f32_magnitude(word(scale));
        for (std::size_t i = 0; i != 256; ++i) {
            const auto bits = word(row[i]);
            if (!below_domain(bits)) continue;
            if (exact_f32_magnitude(bits) * exact_scale > 0.5) return false;
            copy[b + i] = 0.0f;
            ++changed;
        }
    }
    return true;
}

bool coefficients(const float* coeff) {
    double sum = 0;
    for (std::size_t i = 0; i != expert_count; ++i) {
        const auto v = coeff[i];
        if (!finite(v) || v < 0 || v > 1) return false;
        sum += v;
    }
    return std::abs(sum - 1.0) <= 0x1p-19;
}

View sub(View view, std::size_t offset, std::size_t bytes) {
    return {view.id, view.offset + offset, bytes};
}

k2rt_v04_arg ptr(View v) { return {v.id, v.offset, v.bytes, K2RT_V04_PTR, 0}; }
k2rt_v04_arg u32(std::uint32_t v) { return {v, 0, 0, K2RT_V04_U32, 0}; }

bool same_view(const View& a, const View& b) {
    return a.id == b.id && a.offset == b.offset && a.bytes == b.bytes;
}

bool zero_bytes(const Bytes* p, std::size_t count) {
    return std::all_of(p, p + count, [](Bytes v) { return v == 0; });
}

bool same_word(const Bytes* p, std::uint32_t expected) {
    for (std::size_t i = 0; i != 4; ++i) {
        if (p[i] != static_cast<Bytes>(expected >> (8 * i))) return false;
    }
    return true;
}

// Validate the Q and AR consumed by W13/fold. The first signed peak defines
// the block's scale sign and must code at -127. No activation is requantized.
bool check_codes(const float* x, std::size_t k, const Bytes* q, const Bytes* ar, bool check_recovered) {
    const std::size_t groups = k / 32;
    for (std::size_t block = 0; block != k / 256; ++block) {
        const auto* activation = x + block * 256;
        std::size_t pivot = 0;
        for (std::size_t i = 1; i != 256; ++i) {
            if ((word(activation[i]) & 0x7fffffffu) > (word(activation[pivot]) & 0x7fffffffu)) pivot = i;
        }
        const auto peak = word(activation[pivot]);
        const bool zero = !(peak & 0x7fffffffu);
        std::uint32_t scale;
        std::memcpy(&scale, ar + groups * 4 + block * 4, sizeof(scale));
        if (zero) {
            if (scale != 0 || !zero_bytes(q + block * 512, 512)) return false;
        } else {
            constexpr std::uint32_t sign = 0x80000000u;
            const auto magnitude = scale & ~sign;
            if (!magnitude || magnitude >= 0x7f800000u || ((scale ^ peak) & sign) != sign ||
                q[block * 512 + (pivot / 32) * 64 + pivot % 32] != 129) return false;
        }
        bool repaired = false;
        for (std::size_t group = block * 8; group != (block + 1) * 8; ++group) {
            const auto* row = q + group * 64;
            if (!zero_bytes(row + 32, 32)) return false;
            int sum = 0;
            for (std::size_t j = 0; j != 32; ++j) {
                const auto code = row[j];
                if (code == 128) return false;
                if (check_recovered && below_domain(word(activation[(group % 8) * 32 + j]))) {
                    if (code != 0) return false;
                    repaired = true;
                }
                sum += code < 128 ? code : static_cast<int>(code) - 256;
            }
            if (!same_word(ar + group * 4, word(static_cast<float>(sum)))) return false;
        }
        if (repaired) {
            const volatile float inverse = -127.0f / activation[pivot];
            const volatile float expected = 1.0f / inverse;
            if (scale != word(expected)) return false;
        }
    }
    const auto unused_scale_bytes = (16 - k / 256) * 4;
    return zero_bytes(q + 2 * k, 2 * k + 1024)
        && zero_bytes(ar + groups * 4 + k / 64, unused_scale_bytes);
}

bool idle(const k2rt_v04_report& state, std::uint32_t pd) {
    return (state.pd_mask & (1u << pd)) && !state.pending_mask && !state.ambiguous_mask &&
           !state.failed && !state.closing && !state.status && !state.sdk &&
           !state.release_status && !state.release_sdk;
}

bool clean_resources(const k2rt_v04_report& before, const k2rt_v04_report& after) {
    return before.allocations == after.allocations && before.releases == after.releases &&
           before.bindings == after.bindings && before.code_h2d_bytes == after.code_h2d_bytes &&
           before.code_d2h_bytes == after.code_d2h_bytes && before.copy_bytes == after.copy_bytes &&
           before.pd_mask == after.pd_mask && before.pinned_mask == after.pinned_mask;
}

constexpr size_t max_rows = 16, max_jobs = 32;
constexpr size_t scratch_size(size_t slot, size_t lanes) {
    constexpr size_t fixed_x[] = {65536,16384};
    constexpr size_t per_row[] = {0,320,262144,4096,0,128,131072,8192};
    return slot%4 == 0 ? fixed_x[slot/4] : lanes*per_row[slot];
}
struct Job {
    size_t lanes;
    std::array<size_t,16> positions;
};
struct Batch {
    size_t rows, jobs;
    std::array<Views,max_rows> views;
    std::array<Expert,max_rows * expert_count> weights;
    std::array<View,8 * max_jobs> scratch;
    std::array<Job,max_jobs> plan;
    size_t saved_per_projection;
    std::array<bool,max_rows * expert_count> grouped;
};

bool prepare(Batch& b, const uint64_t* handles, const Moe45View* views, const Moe45View* experts,
             const uint32_t* ids, const Moe45View* scratch, size_t capacity, bool mixed) {
    for (size_t i=0; i<K2RT_MOE45_HANDLE_COUNT; ++i) {
        if (i == 1 ? handles[i] != 0 : handles[i] == 0) return false;
        for (size_t j=0; j<i; ++j) if (handles[i] == handles[j]) return false;
    }
    // All aliases refer to whole identical read-only views. Only repetitions
    // of the same semantic role may overlap. Validate even unused scratch.
    std::array<View,max_rows*(slot_bytes.size()+2*expert_count)+max_jobs*8> spans;
    size_t used = 0;
    auto add = [&](View v, size_t expected) {
        if (!v.id || v.bytes != expected || v.offset % 256 || v.offset > UINT64_MAX-v.bytes) return false;
        for (size_t i=0; i<used; ++i) {
            const auto& p = spans[i];
            if (p.id == v.id && p.offset < v.offset + v.bytes && v.offset < p.offset + p.bytes) return false;
        }
        spans[used++] = v;
        return true;
    };
    auto convert = [](Moe45View v){ return View{v.id,v.offset,v.bytes}; };
    for (size_t r=0; r<b.rows; ++r) {
        for (size_t i=0; i<slot_bytes.size(); ++i) {
            const auto v = b.views[r][i] = convert(views[r*slot_bytes.size()+i]);
            if (i==index(Slot::gu_wsd) || i==index(Slot::down_wsd)) {
                if (v.id || v.bytes || v.offset) return false;
                continue;
            }
            bool shared = false;
            if (i>=index(Slot::rom) && i<=index(Slot::sdnn_params))
                for (size_t j=0; j<r; ++j) shared |= same_view(b.views[j][i],v);
            if (!shared && !add(v,slot_bytes[i])) return false;
        }
    }
    const size_t count = b.rows*expert_count;
    for (size_t i=0; i<count; ++i) {
        if (ids[i]>=256) return false;
        const auto w = b.weights[i] = {convert(experts[i*2]),convert(experts[i*2+1])};
        bool shared = false;
        for (size_t j=0; j<i; ++j) {
            if (ids[i]!=ids[j]) continue;
            if (i/expert_count==j/expert_count || !same_view(w.gu,b.weights[j].gu)
                || !same_view(w.down,b.weights[j].down)) return false;
            shared = true;
        }
        if (!shared && (!add(w.gu,gu_wsd_bytes) || !add(w.down,down_wsd_bytes))) return false;
    }
    if (!mixed) return capacity == 0;
    // In row-major order, take the widest group available for the first
    // unassigned occurrence of an expert. Rows keep their original result slots.
    for (size_t i=0; i<count; ++i) {
        if (b.grouped[i]) continue;
        std::array<size_t,16> positions{};
        size_t found = 0;
        for (size_t j=i; j<count && found<positions.size(); ++j)
            if (!b.grouped[j] && ids[i]==ids[j]) positions[found++] = j;
        const size_t lanes = found >= 16 ? 16 : found >= 8 ? 8 : found >= 4 ? 4 : 0;
        if (!lanes) continue;
        if (b.jobs == capacity) return false;
        const size_t job = b.jobs++;
        b.plan[job] = {lanes,positions};
        b.saved_per_projection += 2*lanes - (lanes/2 + 2);
        for (size_t j=0; j<lanes; ++j) b.grouped[positions[j]]=true;
        for (size_t slot=0; slot<8; ++slot) {
            auto& v = b.scratch[8*job+slot];
            v = convert(scratch[8*job+slot]);
            if (!add(v,scratch_size(slot,lanes))) return false;
        }
    }
    return b.jobs == capacity;
}

using Commands = std::array<Command,36*max_rows>;
size_t build(const Batch& b, const uint64_t* h, Commands& commands) {
    size_t next = 0;
    auto emit = [&](uint64_t kernel, std::initializer_list<k2rt_v04_arg> args) {
        auto& cmd = commands[next++];
        cmd.kernel = kernel;
        cmd.count = args.size();
        std::copy(args.begin(), args.end(), cmd.args.begin());
    };
    for (bool gu : {true,false}) {
        const auto k = gu ? gu_k : down_k;
        const auto n = gu ? gu_n : down_n;
        const Slot products = gu ? Slot::gu_p : Slot::down_p;
        const Slot outputs = gu ? Slot::pairs : Slot::down;
        for (size_t r=0; r<b.rows; ++r) {
            auto at = [&](Slot slot) {return ptr(b.views[r][index(slot)]);};
            if (gu) emit(h[0], {at(Slot::x),at(Slot::gu_q),at(Slot::gu_ar),at(Slot::gu_x2),u32(k),u32(n)});
            else emit(h[5], {at(Slot::h),at(Slot::down_q),at(Slot::down_ar),at(Slot::down_x2),u32(k),u32(n)});
        }
        auto at = [&](size_t pos, Slot slot){ return b.views[pos/expert_count][index(slot)]; };
        auto q = [&](size_t pos){ return ptr(gu ? at(pos,Slot::gu_q) :
                                     sub(at(pos,Slot::down_q),pos%expert_count*3072,3072)); };
        auto ar = [&](size_t pos){ return ptr(gu ? at(pos,Slot::gu_ar) :
                                     sub(at(pos,Slot::down_ar),pos%expert_count*256,128)); };
        auto output = [&](size_t pos){ return ptr(sub(at(pos,outputs),pos%expert_count*n*4,n*4)); };
        auto wsd = [&](size_t pos){ return gu ? b.weights[pos].gu : b.weights[pos].down; };
        for (size_t j=0; j<b.jobs; ++j) {
            const auto& job = b.plan[j];
            const auto& p = job.positions;
            const auto w = wsd(p[0]);
            const auto* s = &b.scratch[j*8+(gu?0:4)];
            const size_t stride = gu ? 320 : 128;
            for (size_t i=0; i<job.lanes; i+=4) {
                emit(h[i?11:7],{q(p[i]),q(p[i+1]),q(p[i+2]),q(p[i+3]),
                     ar(p[i]),ar(p[i+1]),ar(p[i+2]),ar(p[i+3]),
                     ptr(s[0]),ptr(sub(s[1],i*stride,4*stride)),u32(k),u32(i?i/4:n)});
            }
            const size_t mac = job.lanes == 16 ? 14 : job.lanes == 8 ? 12 : 8;
            const size_t fold = job.lanes == 16 ? 15 : job.lanes == 8 ? 13 : 9;
            emit(h[mac],{ptr(s[0]),ptr(sub(w,0,k*n/2)),ptr(s[2]),u32(k),u32(n)});
            emit(h[fold],{ptr(s[2]),ptr(w),ptr(s[1]),ptr(s[3]),u32(k),u32(n)});
            for (size_t i=0; i<job.lanes; i+=4) {
                emit(h[10],{ptr(sub(s[3],i*4*n,16*n)),output(p[i]),output(p[i+1]),
                     output(p[i+2]),output(p[i+3]),u32(k),u32(n)});
            }
        }
        for (size_t i=0; i<b.rows*expert_count; ++i) {
            if (b.grouped[i]) continue;
            const auto p = ptr(sub(at(i,products),i%expert_count*k*n/8,k*n/8));
            const auto unit = at(i,gu?Slot::sdnn_u_gu:Slot::sdnn_u_down);
            emit(h[2],{p,ptr(sub(wsd(i),0,k*n/2)),q(i),u32(k),u32(n),u32(1),u32(0),u32(n),u32(2),u32(8),
                       u32(f32_one),u32(f32_one),u32(f32_one),u32(1),ptr(unit),u32(0),ptr(at(i,Slot::sdnn_params))});
            emit(gu?h[6]:h[3],{p,ptr(wsd(i)),ar(i),output(i),u32(k),u32(n)});
        }
        for (size_t r=0; r<b.rows; ++r) {
            const auto& v = b.views[r];
            emit(h[4],{ptr(v[index(outputs)]),ptr(v[index(Slot::coeff)]),
                       ptr(v[index(gu?Slot::h:Slot::y)]),u32(gu?0:1)});
        }
    }
    return next;
}

DispatchStatus execute(k2rt_v04_session* session, uint32_t pd, const uint64_t* handles, const Batch& b,
                       const float* x, const float* coeff, float* output, DispatchReport& report) noexcept {
    const auto start = Clock::now();
    auto finish = [&](DispatchStatus status) {
        report.elapsed_ns = elapsed(start);
        return status;
    };
    std::array<float,max_rows*model_width> repaired_x;
    std::array<uint32_t,max_rows> changed{}, repaired_h_rows{};
    for (size_t r=0; r<b.rows; ++r) {
        if (!coefficients(coeff+r*expert_count)) return finish(DispatchStatus::invalid);
        auto from = x + r*model_width;
        auto to = repaired_x.data()+r*model_width;
        std::copy_n(from,model_width,to);
        if (!domain(from,model_width) && !recover_q8(from,model_width,to,changed[r]))
            return finish(DispatchStatus::x_range);
        report.x_zero_words += changed[r];
    }

    k2rt_v04_report initial{}, state{};
    bool reached_device = false;
    auto refresh = [&]() { return k2rt_v04_report_state(session, &state); };
    auto accounting = [&]() {
        report.pending_mask = state.pending_mask;
        report.ambiguous_mask = state.ambiguous_mask;
        report.h2d_bytes = state.h2d_bytes - initial.h2d_bytes;
        report.d2h_bytes = state.d2h_bytes - initial.d2h_bytes;
        report.upload_ns = state.upload_ns - initial.upload_ns;
        report.download_ns = state.download_ns - initial.download_ns;
        report.launch_attempts = state.launch_attempts - initial.launch_attempts;
        report.launches = state.launches - initial.launches;
        report.waits = state.waits - initial.waits;
    };
    auto stop = [&](DispatchStatus status) {
        const auto observed = refresh();
        if (observed) {
            if (!report.native_status) report.native_status = observed;
            report.owner_must_retire = true;
        } else {
            // Only drain work from this call on this PD. Never submit a retry.
            if (reached_device && ((state.pending_mask | state.ambiguous_mask) & (1u << pd))) {
                report.drain_status = k2rt_v04_wait(session, pd);
                const auto drained = refresh();
                if (drained && !report.drain_status) report.drain_status = drained;
                report.owner_must_retire = true;
            }
            accounting();
            if (!idle(state, pd)) report.owner_must_retire = true;
        }
        return finish(status);
    };
    auto native_failure = [&](k2rt_status status) {
        report.native_status = status;
        report.owner_must_retire = true;
        return stop(DispatchStatus::native_error);
    };
    auto state_failure = [&]() {
        report.owner_must_retire = true;
        return stop(DispatchStatus::state_error);
    };

    if (const auto rc = refresh()) {
        report.native_status = rc;
        report.owner_must_retire = true;
        return finish(DispatchStatus::native_error);
    }
    initial = state;
    if (!idle(state, pd)) return state_failure();
    report.wsd_hits = b.rows*expert_count;
    Commands commands;
    const auto total_commands = build(b,handles,commands);
    const size_t project = 17*b.rows-b.saved_per_projection;
    const std::array<size_t,4> phase_counts{b.rows,project,b.rows,project};
    if (total_commands != 2*(b.rows+project)) return state_failure();
    for (std::size_t i = 0; i != total_commands; ++i) {
        const auto& cmd = commands[i];
        const auto rc = k2rt_v04_validate_launch(session, pd, cmd.kernel, cmd.args.data(), cmd.count);
        if (rc) return native_failure(rc);
    }
    report.validation_ns = elapsed(start);

    auto upload = [&](size_t r, Slot slot, const void* content) {
        const auto v = b.views[r][index(slot)];
        return k2rt_v04_upload(session, pd, v.id, v.offset, content, v.bytes);
    };
    auto download = [&](size_t r, Slot slot, void* content) {
        const auto v = b.views[r][index(slot)];
        return k2rt_v04_download(session, pd, v.id, v.offset, content, v.bytes);
    };
    std::size_t next = 0;
    auto issue = [&](Phase phase) {
        const auto i = static_cast<std::size_t>(phase);
        auto& timing = report.phase[i];
        report.native_status = refresh();
        if (report.native_status || !idle(state, pd)) return false;
        const auto before = state;
        const auto submit = Clock::now();
        for (std::size_t j = 0; j != phase_counts[i]; ++j) {
            const auto& cmd = commands[next++];
            report.native_status = k2rt_v04_launch(session, pd, cmd.kernel, cmd.args.data(), cmd.count);
            if (report.native_status) return false;
        }
        report.native_status = k2rt_v04_wait(session, pd);
        timing.submit_wait_ns = elapsed(submit);
        if (report.native_status) return false;
        report.native_status = refresh();
        if (report.native_status) return false;
        timing.launches = state.launches - before.launches;
        timing.waits = state.waits - before.waits;
        timing.launch_ns = state.launch_ns - before.launch_ns;
        timing.wait_ns = state.wait_ns - before.wait_ns;
        return idle(state, pd) && clean_resources(before, state) && timing.launches == phase_counts[i] &&
               timing.waits == 1 && state.launch_attempts - before.launch_attempts == phase_counts[i] &&
               state.h2d_bytes == before.h2d_bytes && state.d2h_bytes == before.d2h_bytes;
    };
    auto issue_failure = [&]() {
        return report.native_status ? native_failure(report.native_status) : state_failure();
    };

    reached_device = true;
    for (size_t r=0; r<b.rows; ++r) {
        std::array<float, size(Slot::coeff) / sizeof(float)> padded_coeff{};
        std::copy_n(coeff + r*expert_count,expert_count,padded_coeff.begin());
        if (const auto rc = upload(r,Slot::x,repaired_x.data()+r*model_width)) return native_failure(rc);
        if (const auto rc = upload(r,Slot::coeff,padded_coeff.data())) return native_failure(rc);
    }
    if (!issue(Phase::gu_encode)) return issue_failure();
    for (size_t r=0; r<b.rows; ++r) {
        std::array<Bytes,size(Slot::gu_q)> q;
        std::array<Bytes,size(Slot::gu_ar)> ar;
        if (const auto rc=download(r,Slot::gu_q,q.data())) return native_failure(rc);
        if (const auto rc=download(r,Slot::gu_ar,ar.data())) return native_failure(rc);
        if (!check_codes(x+r*model_width,gu_k,q.data(),ar.data(),changed[r]!=0)) {
            report.owner_must_retire = true;
            return stop(DispatchStatus::q8_invalid);
        }
    }
    if (!issue(Phase::gu_project)) return issue_failure();
    std::array<std::array<float,size(Slot::h)/sizeof(float)>,max_rows> hidden;
    for (size_t r=0; r<b.rows; ++r) {
        auto& h = hidden[r];
        if (const auto rc=download(r,Slot::h,h.data())) return native_failure(rc);
        if (!domain(h.data(), h.size())) {
            auto repaired_h = h;
            bool h_nonfinite = false;
            std::uint32_t repaired_words = 0;
            for (std::size_t i = 0; i != expert_count; ++i) {
                const auto* row = h.data() + i * down_k;
                std::uint32_t changes = 0;
                if (!recover_q8(row, down_k, repaired_h.data() + i * down_k, changes)) {
                    report.invalid_h_rows |= 1u << i;
                    h_nonfinite |= !std::all_of(row, row + down_k, finite);
                } else {
                    repaired_words += changes;
                    if (changes) repaired_h_rows[r] |= 1u << i;
                }
            }
            if (h_nonfinite) {
                report.owner_must_retire = true;
                return stop(DispatchStatus::output_invalid);
            }
            if (report.invalid_h_rows) return stop(DispatchStatus::h_range);
            if (repaired_words) {
                if (const auto rc = upload(r,Slot::h, repaired_h.data())) return native_failure(rc);
                report.h_zero_words += repaired_words;
                report.h_repair_h2d_bytes += size(Slot::h);
            }
        }
    }
    if (!issue(Phase::down_encode)) return issue_failure();
    for (size_t r=0; r<b.rows; ++r) {
        const auto& h = hidden[r];
        std::array<Bytes, size(Slot::down_q)> down_q;
        std::array<Bytes, size(Slot::down_ar)> down_ar;
        if (const auto rc = download(r,Slot::down_q, down_q.data())) return native_failure(rc);
        if (const auto rc = download(r,Slot::down_ar, down_ar.data())) return native_failure(rc);
        for (std::size_t i = 0; i != expert_count; ++i) {
            if (!check_codes(h.data() + i * down_k, down_k, down_q.data() + i * 3072,
                             down_ar.data() + i * 256, (repaired_h_rows[r] & (1u << i)) != 0)) {
                report.owner_must_retire = true;
                return stop(DispatchStatus::q8_invalid);
            }
        }
    }
    if (!issue(Phase::down_project)) return issue_failure();
    for (size_t r=0; r<b.rows; ++r)
        if (const auto rc=download(r,Slot::y,output+r*model_width)) return native_failure(rc);
    const auto status = stop(DispatchStatus::ok);
    if (report.native_status) return finish(DispatchStatus::native_error);
    constexpr auto expected_d2h = size(Slot::gu_q) + size(Slot::gu_ar) + size(Slot::h) +
                                  size(Slot::down_q) + size(Slot::down_ar) + size(Slot::y);
    if (report.owner_must_retire || !clean_resources(initial, state) ||
        report.h2d_bytes != b.rows*(size(Slot::x) + size(Slot::coeff)) + report.h_repair_h2d_bytes ||
        report.d2h_bytes != b.rows*expected_d2h) {
        report.owner_must_retire = true;
        return finish(DispatchStatus::state_error);
    }
    if (!std::all_of(output,output+b.rows*model_width,finite)) {
        report.owner_must_retire = true;
        return finish(DispatchStatus::output_invalid);
    }
    return finish(status);
}

} // namespace
} // namespace main41

namespace {
using Clock = std::chrono::steady_clock;

static_assert(K2RT_V04_ARGS == 17);
static_assert(main41::slot_bytes.size() == K2RT_MOE45_VIEW_COUNT);
static_assert(main41::expert_count == K2RT_MOE45_EXPERT_COUNT);
static_assert(main41::model_width == K2RT_MOE45_WIDTH);
static_assert(sizeof(Moe45View)==24);
static_assert(sizeof(Moe45Phase) == 40 && sizeof(Moe45Result) == 304);
static_assert(offsetof(Moe45Result, abi_elapsed_ns) == 160 &&
              offsetof(Moe45Result, x_zero_words) == 256 &&
              offsetof(Moe45Result, dispatch_status) == 300);

bool idle(const k2rt_v04_report& report, std::uint32_t pd) {
    return (report.pd_mask & (1u << pd)) && report.pd_mask == report.pinned_mask &&
           !report.pending_mask && !report.ambiguous_mask && !report.failed && !report.closing &&
           !report.status && !report.sdk && !report.release_status && !report.release_sdk;
}

bool increased(std::uint64_t before, std::uint64_t after, std::uint64_t delta) {
    return after >= before && after - before == delta;
}

bool same_resources(const k2rt_v04_report& before, const k2rt_v04_report& after) {
    return before.pd_mask == after.pd_mask && before.pinned_mask == after.pinned_mask &&
           before.allocations == after.allocations && before.releases == after.releases &&
           before.bindings == after.bindings && before.code_h2d_bytes == after.code_h2d_bytes &&
           before.code_d2h_bytes == after.code_d2h_bytes && before.copy_bytes == after.copy_bytes;
}

bool closed_counts(const k2rt_v04_report& before, const k2rt_v04_report& after,
                   const main41::DispatchReport& report, const main41::Batch& b) {
    const size_t project = 17*b.rows-b.saved_per_projection;
    const std::array<size_t,4> launches_by_phase{b.rows,project,b.rows,project};
    const size_t total_launches = 2*(b.rows+project);
    if (report.wsd_hits != b.rows*K2RT_MOE45_EXPERT_COUNT || report.compressed_weight_bytes ||
        report.launch_attempts != total_launches || report.launches != total_launches ||
        report.waits != launches_by_phase.size() || report.invalid_h_rows || report.drain_status ||
        report.pending_mask || report.ambiguous_mask || report.native_status ||
        report.h_repair_h2d_bytes > b.rows*16384 || report.h_repair_h2d_bytes % 16384 ||
        bool(report.h_repair_h2d_bytes) != bool(report.h_zero_words) ||
        report.h2d_bytes != b.rows*8256 + report.h_repair_h2d_bytes || report.d2h_bytes != b.rows*60736)
        return false;
    for (std::size_t i = 0; i != launches_by_phase.size(); ++i) {
        if (report.phase[i].launches != launches_by_phase[i] || report.phase[i].waits != 1) return false;
    }
    return increased(before.launch_attempts, after.launch_attempts, report.launch_attempts) &&
           increased(before.launches, after.launches, report.launches) &&
           increased(before.waits, after.waits, report.waits) &&
           increased(before.h2d_bytes, after.h2d_bytes, report.h2d_bytes) &&
           increased(before.d2h_bytes, after.d2h_bytes, report.d2h_bytes) &&
           increased(before.upload_ns, after.upload_ns, report.upload_ns) &&
           increased(before.download_ns, after.download_ns, report.download_ns);
}

void copy_report(const main41::DispatchReport& from, Moe45Result& into) {
    for (std::size_t i = 0; i != from.phase.size(); ++i) {
        const auto& p = from.phase[i];
        into.phase[i] = {p.submit_wait_ns, p.launch_ns, p.wait_ns, p.launches, p.waits};
    }
    into.dispatch_elapsed_ns = from.elapsed_ns;
    into.validation_ns = from.validation_ns;
    into.h2d_bytes = from.h2d_bytes;
    into.d2h_bytes = from.d2h_bytes;
    into.upload_ns = from.upload_ns;
    into.download_ns = from.download_ns;
    into.compressed_weight_bytes = from.compressed_weight_bytes;
    into.launch_attempts = from.launch_attempts;
    into.launches = from.launches;
    into.waits = from.waits;
    into.h_repair_h2d_bytes = from.h_repair_h2d_bytes;
    into.x_zero_words = from.x_zero_words;
    into.h_zero_words = from.h_zero_words;
    into.wsd_hits = from.wsd_hits;
    into.invalid_h_rows = from.invalid_h_rows;
    into.pending_mask = from.pending_mask;
    into.ambiguous_mask = from.ambiguous_mask;
    into.owner_must_retire = from.owner_must_retire;
    into.native_status = from.native_status;
    into.drain_status = from.drain_status;
}

}  // namespace

int32_t k2rt_moe45_run(k2rt_v04_session* session, uint32_t pd, uint32_t layer, uint32_t arm,
                       uint32_t rows, uint32_t capacity, const uint64_t* handles,
                       const Moe45View* views, const Moe45View* experts, const uint32_t* ids,
                       const Moe45View* scratch, const float* x, const float* coeff,
                       float* y, Moe45Result* out) noexcept {
    const auto started = Clock::now();
    if (!out) return K2RT_MOE45_INVALID;
    *out = {};
    out->dispatch_status = -1;
    const auto finish = [&](int32_t status) {
        out->abi_elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
        return status;
    };

    main41::Batch batch{};
    batch.rows = rows;
    if (!session || pd>=K2RT_V04_PDS || layer==UINT32_MAX || arm>K2RT_MOE45_B ||
        !rows || rows>main41::max_rows || capacity>main41::max_jobs || (capacity && !scratch) ||
        !handles || !views || !experts || !ids || !x || !coeff || !y || std::fegetround()!=FE_TONEAREST ||
        !main41::prepare(batch,handles,views,experts,ids,scratch,capacity,arm==K2RT_MOE45_B))
        return finish(K2RT_MOE45_INVALID);

    k2rt_v04_report before{};
    out->precheck_status = k2rt_v04_report_state(session, &before);
    if (out->precheck_status || !idle(before, pd)) {
        out->pending_mask = before.pending_mask;
        out->ambiguous_mask = before.ambiguous_mask;
        out->owner_must_retire = 1;
        return finish(K2RT_MOE45_PREFLIGHT);
    }


    std::array<float,main41::max_rows*K2RT_MOE45_WIDTH> output;
    main41::DispatchReport report{};
    const auto status=main41::execute(session,pd,handles,batch,x,coeff,output.data(),report);
    copy_report(report, *out);
    out->dispatch_status = static_cast<int32_t>(status);

    k2rt_v04_report after{};
    out->postcheck_status = k2rt_v04_report_state(session, &after);
    if (!out->postcheck_status) {
        out->pending_mask |= after.pending_mask;
        out->ambiguous_mask |= after.ambiguous_mask;
    }
    if (out->postcheck_status || !idle(after, pd) || !same_resources(before, after) ||
        out->owner_must_retire) {
        out->owner_must_retire = 1;
        return finish(K2RT_MOE45_POSTFLIGHT);
    }
    if (status != main41::DispatchStatus::ok) return finish(K2RT_MOE45_DISPATCH);
    if (!closed_counts(before, after, report, batch)) {
        out->owner_must_retire = 1;
        return finish(K2RT_MOE45_POSTFLIGHT);
    }
    std::copy_n(output.begin(),rows*K2RT_MOE45_WIDTH,y);
    return finish(K2RT_MOE45_OK);
}
