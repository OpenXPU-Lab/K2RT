#include "stream_batch.h"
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
constexpr std::size_t launch_count = 52;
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
using Commands = std::array<Command, launch_count>;

struct WsdSlots {
    std::array<std::size_t, expert_count> physical{};
    std::array<bool, expert_count> hit{};
    unsigned hits=0;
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

bool good_kernels(const Kernels& k, bool resident_wsd) {
    std::array<std::uint64_t, 6> handles{k.encode, k.sdnn, k.fold, k.combine, k.group13, k.decode12};
    if (k.gu_fold43e && (!resident_wsd ||
        std::find(handles.begin(), handles.end(), k.gu_fold43e) != handles.end())) return false;
    const auto end = handles.end() - resident_wsd;
    std::sort(handles.begin(), end);
    return handles.front() && std::adjacent_find(handles.begin(), end) == end;
}

bool good_views(const Views& views, const Experts& experts, bool resident_wsd) {
    std::array<View, slot_bytes.size() + expert_count * 2> spans{};
    auto add = [&](View v, std::size_t bytes, std::size_t pos) {
        if (v.id == 0 || v.bytes != bytes || v.offset % 256 != 0 ||
            v.offset > std::numeric_limits<std::uint64_t>::max() - v.bytes) return false;
        for (std::size_t i = 0; i != pos; ++i) {
            const auto& p = spans[i];
            if (p.id == v.id && p.offset < v.offset + v.bytes && v.offset < p.offset + p.bytes) return false;
        }
        spans[pos] = v;
        return true;
    };
    for (std::size_t i = 0; i != views.size(); ++i) {
        if (resident_wsd && (i == index(Slot::gu_wsd) || i == index(Slot::down_wsd)) &&
            views[i].id == 0 && views[i].offset == 0 && views[i].bytes == 0) continue;
        if (!add(views[i], slot_bytes[i], i)) return false;
    }
    for (std::size_t i = 0; i != experts.size(); ++i) {
        const auto j = views.size() + 2 * i;
        if (!add(experts[i].gu, resident_wsd ? gu_wsd_bytes : gu_weight_bytes, j) ||
            !add(experts[i].down, resident_wsd ? down_wsd_bytes : down_weight_bytes, j + 1)) return false;
    }
    return true;
}

View sub(View view, std::size_t offset, std::size_t bytes) {
    return {view.id, view.offset + offset, bytes};
}

k2rt_v04_arg ptr(View v) { return {v.id, v.offset, v.bytes, K2RT_V04_PTR, 0}; }
k2rt_v04_arg u32(std::uint32_t v) { return {v, 0, 0, K2RT_V04_U32, 0}; }

bool same_view(const View& a, const View& b) {
    return a.id == b.id && a.offset == b.offset && a.bytes == b.bytes;
}

WsdSlots map_wsd(const WsdCache& prior, const k2rt_v04_session* owner, uint32_t pd, uint32_t layer,
                 const Views& views, const Experts& experts) {
    WsdSlots result;
    std::array<bool, expert_count> taken{};
    if (prior.owner == owner && prior.pd == pd && prior.layer == layer &&
        same_view(prior.gu_wsd, views[index(Slot::gu_wsd)]) &&
        same_view(prior.down_wsd, views[index(Slot::down_wsd)])) {
        for (std::size_t i = 0; i != experts.size(); ++i) {
            for (std::size_t slot = 0; slot != taken.size(); ++slot) {
                if (taken[slot] || !same_view(prior.slots[slot].gu, experts[i].gu) ||
                    !same_view(prior.slots[slot].down, experts[i].down)) continue;
                taken[slot] = result.hit[i] = true;
                result.physical[i] = slot;
                ++result.hits;
                break;
            }
        }
    }
    // Reserve all hits first. A miss can never overwrite a later hit.
    std::size_t next = 0;
    for (std::size_t i = 0; i != experts.size(); ++i) {
        if (result.hit[i]) continue;
        while (taken[next]) ++next;
        result.physical[i] = next++;
    }
    return result;
}

Commands build(const Kernels& kernels, const Views& views, const Experts& experts, const WsdSlots& slots,
               bool resident_wsd) {
    Commands commands{};
    std::size_t next = 0;
    auto emit = [&](std::uint64_t kernel, std::initializer_list<k2rt_v04_arg> args) {
        auto& cmd = commands[next++];
        cmd.kernel = kernel;
        cmd.count = args.size();
        std::copy(args.begin(), args.end(), cmd.args.begin());
    };
    auto at = [&](Slot slot) { return views[index(slot)]; };
    auto project = [&](bool gu) {
        const auto k = gu ? gu_k : down_k;
        const auto n = gu ? gu_n : down_n;
        const auto fold = gu && kernels.gu_fold43e ? kernels.gu_fold43e : kernels.fold;
        const auto wsd = at(gu ? Slot::gu_wsd : Slot::down_wsd);
        const auto products = at(gu ? Slot::gu_p : Slot::down_p);
        const auto unit = at(gu ? Slot::sdnn_u_gu : Slot::sdnn_u_down);
        const auto all_outputs = at(gu ? Slot::pairs : Slot::down);
        for (std::size_t i = 0; i != expert_count; ++i) {
            const auto source = gu ? experts[i].gu : experts[i].down;
            const auto decoded = resident_wsd ? source :
                sub(wsd, slots.physical[i] * (wsd.bytes / expert_count), wsd.bytes / expert_count);
            const auto p = sub(products, i * (products.bytes / expert_count), products.bytes / expert_count);
            const auto weights = sub(decoded, 0, k * n / 2);
            const auto q = gu ? at(Slot::gu_q) : sub(at(Slot::down_q), i * 3072, 3072);
            const auto ar = gu ? at(Slot::gu_ar) : sub(at(Slot::down_ar), i * 256, 128);
            const auto out = sub(all_outputs, i * n * sizeof(float), n * sizeof(float));
            if (!slots.hit[i]) emit(kernels.decode12, {ptr(source), ptr(at(Slot::rom)), ptr(decoded), u32(k), u32(n)});
            emit(kernels.sdnn, {ptr(p), ptr(weights), ptr(q), u32(k), u32(n), u32(1), u32(0), u32(n),
                                u32(2), u32(8), u32(f32_one), u32(f32_one), u32(f32_one), u32(1),
                                ptr(unit), u32(0), ptr(at(Slot::sdnn_params))});
            emit(fold, {ptr(p), ptr(decoded), ptr(ar), ptr(out), u32(k), u32(n)});
        }
        emit(kernels.combine, {ptr(all_outputs), ptr(at(Slot::coeff)),
                               ptr(at(gu ? Slot::h : Slot::y)), u32(gu ? 0 : 1)});
    };
    emit(kernels.encode, {ptr(at(Slot::x)), ptr(at(Slot::gu_q)), ptr(at(Slot::gu_ar)),
                          ptr(at(Slot::gu_x2)), u32(gu_k), u32(gu_n)});
    project(true);
    emit(kernels.group13, {ptr(at(Slot::h)), ptr(at(Slot::down_q)), ptr(at(Slot::down_ar)),
                           ptr(at(Slot::down_x2)), u32(down_k), u32(down_n)});
    project(false);
    return commands;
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

}  // namespace

DispatchStatus dispatch(k2rt_v04_session* session, std::uint32_t pd,
                        const Kernels& kernels, const Views& views, const Experts& experts,
                        const float* x, const float* coeff, float* y, DispatchReport& report,
                        WsdCache* cache, std::uint32_t layer, bool resident_wsd) noexcept {
    report = {};
    if (resident_wsd && cache) return DispatchStatus::invalid;
    WsdCache prior{};
    if (cache) {
        prior = *cache;
        *cache = {};
    }
    const auto start = Clock::now();
    auto finish = [&](DispatchStatus status) {
        report.elapsed_ns = elapsed(start);
        return status;
    };
    if (!session || pd >= K2RT_V04_PDS || !x || !coeff || !y ||
        std::fegetround() != FE_TONEAREST || !good_kernels(kernels, resident_wsd) ||
        !coefficients(coeff) || !good_views(views, experts, resident_wsd) ||
        ((cache || resident_wsd) && layer == UINT32_MAX)) {
        return finish(DispatchStatus::invalid);
    }
    std::array<float, model_width> repaired_x;
    const float* x_device = x;
    if (!domain(x, model_width)) {
        std::copy_n(x, model_width, repaired_x.begin());
        if (!recover_q8(x, model_width, repaired_x.data(), report.x_zero_words)) {
            report.x_zero_words = 0;
            return finish(DispatchStatus::x_range);
        }
        x_device = repaired_x.data();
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
    WsdSlots slots;
    if (resident_wsd) {
        slots.hit.fill(true);
        slots.hits = expert_count;
    } else {
        slots = map_wsd(prior, session, pd, layer, views, experts);
    }
    report.wsd_hits = slots.hits;
    const auto commands = build(kernels, views, experts, slots, resident_wsd);
    const std::array<std::size_t, 4> phase_counts{1, 25 - std::size_t(slots.hits), 1, 25 - std::size_t(slots.hits)};
    const std::size_t total_commands = launch_count - 2 * slots.hits;
    for (std::size_t i = 0; i != total_commands; ++i) {
        const auto& cmd = commands[i];
        const auto rc = k2rt_v04_validate_launch(session, pd, cmd.kernel, cmd.args.data(), cmd.count);
        if (rc) return native_failure(rc);
    }
    report.validation_ns = elapsed(start);

    auto upload = [&](Slot slot, const void* content) {
        const auto v = views[index(slot)];
        return k2rt_v04_upload(session, pd, v.id, v.offset, content, v.bytes);
    };
    auto download = [&](Slot slot, void* content) {
        const auto v = views[index(slot)];
        return k2rt_v04_download(session, pd, v.id, v.offset, content, v.bytes);
    };
    std::size_t next = 0;
    auto issue = [&](Phase phase) {
        const auto i = static_cast<std::size_t>(phase);
        auto& timing = report.phase[i];
        report.native_status = refresh();
        if (report.native_status || !idle(state, pd)) return false;
        const auto before = state;
        k2rt::kl1::StreamBatch stream(session);
        const auto submit = Clock::now();
        for (std::size_t j = 0; j != phase_counts[i]; ++j) {
            const auto& cmd = commands[next++];
            report.native_status = stream.enqueue_checked(pd, cmd.kernel, cmd.args.data(), cmd.count);
            if (report.native_status) return false;
        }
        report.native_status = stream.complete();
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

    std::array<float, size(Slot::coeff) / sizeof(float)> padded_coeff{};
    std::copy_n(coeff, expert_count, padded_coeff.begin());
    reached_device = true;
    if (const auto rc = upload(Slot::x, x_device)) return native_failure(rc);
    if (const auto rc = upload(Slot::coeff, padded_coeff.data())) return native_failure(rc);

    if (!issue(Phase::gu_encode)) return issue_failure();
    std::array<Bytes, size(Slot::gu_q)> gu_q;
    std::array<Bytes, size(Slot::gu_ar)> gu_ar;
    if (const auto rc = download(Slot::gu_q, gu_q.data())) return native_failure(rc);
    if (const auto rc = download(Slot::gu_ar, gu_ar.data())) return native_failure(rc);
    if (!check_codes(x, gu_k, gu_q.data(), gu_ar.data(), report.x_zero_words != 0)) {
        report.owner_must_retire = true;
        return stop(DispatchStatus::q8_invalid);
    }

    if (!issue(Phase::gu_project)) return issue_failure();
    std::array<float, size(Slot::h) / sizeof(float)> h;
    if (const auto rc = download(Slot::h, h.data())) return native_failure(rc);
    std::uint32_t repaired_h_rows = 0;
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
                if (changes) repaired_h_rows |= 1u << i;
            }
        }
        if (h_nonfinite) {
            report.owner_must_retire = true;
            return stop(DispatchStatus::output_invalid);
        }
        if (report.invalid_h_rows) return stop(DispatchStatus::h_range);
        if (repaired_words) {
            if (const auto rc = upload(Slot::h, repaired_h.data())) return native_failure(rc);
            report.h_zero_words = repaired_words;
            report.h_repair_h2d_bytes = size(Slot::h);
        }
    }

    if (!issue(Phase::down_encode)) return issue_failure();
    std::array<Bytes, size(Slot::down_q)> down_q;
    std::array<Bytes, size(Slot::down_ar)> down_ar;
    if (const auto rc = download(Slot::down_q, down_q.data())) return native_failure(rc);
    if (const auto rc = download(Slot::down_ar, down_ar.data())) return native_failure(rc);
    for (std::size_t i = 0; i != expert_count; ++i) {
        if (!check_codes(h.data() + i * down_k, down_k, down_q.data() + i * 3072,
                         down_ar.data() + i * 256, (repaired_h_rows & (1u << i)) != 0)) {
            report.owner_must_retire = true;
            return stop(DispatchStatus::q8_invalid);
        }
    }

    if (!issue(Phase::down_project)) return issue_failure();
    std::array<float, model_width> output;
    if (const auto rc = download(Slot::y, output.data())) return native_failure(rc);
    const auto status = stop(DispatchStatus::ok);
    if (report.native_status) return finish(DispatchStatus::native_error);
    constexpr auto expected_d2h = size(Slot::gu_q) + size(Slot::gu_ar) + size(Slot::h) +
                                  size(Slot::down_q) + size(Slot::down_ar) + size(Slot::y);
    if (report.owner_must_retire || !clean_resources(initial, state) ||
        report.h2d_bytes != size(Slot::x) + size(Slot::coeff) + report.h_repair_h2d_bytes ||
        report.d2h_bytes != expected_d2h) {
        report.owner_must_retire = true;
        return finish(DispatchStatus::state_error);
    }
    report.compressed_weight_bytes = (expert_count - slots.hits) * (gu_weight_bytes + down_weight_bytes);
    if (!std::all_of(output.begin(), output.end(), finite)) {
        report.owner_must_retire = true;
        return finish(DispatchStatus::output_invalid);
    }
    std::copy(output.begin(), output.end(), y);
    if (cache) {
        cache->owner = session;
        cache->pd = pd;
        cache->layer = layer;
        cache->gu_wsd = views[index(Slot::gu_wsd)];
        cache->down_wsd = views[index(Slot::down_wsd)];
        for (std::size_t i = 0; i != experts.size(); ++i) cache->slots[slots.physical[i]] = experts[i];
    }
    return finish(status);
}

}  // namespace main41
