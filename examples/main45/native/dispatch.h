#ifndef K2RT_MAIN41_MOE13_DISPATCH_H
#define K2RT_MAIN41_MOE13_DISPATCH_H

#include "provider.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace main41 {

struct View {
    std::uint64_t id, offset, bytes;
};

enum class Slot : std::size_t {
    x, coeff, rom, sdnn_u_gu, sdnn_u_down, sdnn_params,
    gu_q, gu_ar, gu_x2, down_q, down_ar, down_x2,
    gu_wsd, gu_p, down_wsd, down_p, pairs, h, down, y, count,
};

inline constexpr std::array<std::uint64_t, static_cast<std::size_t>(Slot::count)> slot_bytes{
    8192, 64, 3136, 131072, 65536, 64,
    9216, 320, 4416, 8 * 3072, 8 * 256, 8 * 1280,
    8 * 1196032, 8 * 262144, 8 * 598016, 8 * 131072, 32768, 16384, 65536, 8192,
};
inline constexpr std::uint64_t gu_weight_bytes = 901120;
inline constexpr std::uint64_t down_weight_bytes = 450560;
inline constexpr std::uint64_t gu_wsd_bytes = 1196032;
inline constexpr std::uint64_t down_wsd_bytes = 598016;
inline constexpr std::size_t expert_count = 8;
inline constexpr std::size_t model_width = 2048;

using Views = std::array<View, slot_bytes.size()>;
struct Kernels {
    std::uint64_t encode, decode12, sdnn, fold, combine, group13;
    std::uint64_t gu_fold43e = 0;
};
struct Expert { View gu, down; };
using Experts = std::array<Expert, expert_count>;

// Private to one resident owner and one layer's exclusive decoded-weight storage.
struct WsdCache {
    const k2rt_v04_session* owner;
    std::uint32_t pd, layer;
    View gu_wsd, down_wsd;
    Experts slots;
};

enum class DispatchStatus : std::int32_t {
    ok = 0, invalid = 1, x_range = 2, h_range = 3, q8_invalid = 4,
    output_invalid = 5, native_error = 6, state_error = 7,
};
enum class Phase : std::size_t { gu_encode, gu_project, down_encode, down_project, count };

struct PhaseReport {
    std::uint64_t submit_wait_ns, launch_ns, wait_ns, launches, waits;
};

struct DispatchReport {
    std::array<PhaseReport, static_cast<std::size_t>(Phase::count)> phase;
    std::uint64_t elapsed_ns, validation_ns, h2d_bytes, d2h_bytes, upload_ns, download_ns;
    std::uint64_t compressed_weight_bytes;
    std::uint64_t launch_attempts, launches, waits;
    std::uint64_t h_repair_h2d_bytes;
    std::uint32_t x_zero_words, h_zero_words, wsd_hits;
    std::uint32_t invalid_h_rows, pending_mask, ambiguous_mask;
    k2rt_status native_status, drain_status;
    bool owner_must_retire;
};

// All views and bindings belong to the same live session and PD. The caller
// supplies independently admitted handles, constants and 256-byte-aligned,
// exact views. Experts and coefficients follow one checked eight-ID route.
// Call on the session opening thread. Requires the 17-argument SDNN provider.
// The host vectors are valid aligned arrays of 2048, 8 and 2048 floats. y is
// written only after success. owner_must_retire forbids further dispatch.
// With resident_wsd, experts supply full decoded W/S/D views in route order.
// The caller supplies a valid layer, a null cache and immutable expert views.
// The decode handle and the two decoded scratch views are optional in this mode.
// A distinct gu_fold43e binding optionally replaces the eight GU folds in
// resident_wsd mode. The fold binding continues to serve all Down projections.
DispatchStatus dispatch(k2rt_v04_session* session, std::uint32_t pd,
                        const Kernels& kernels, const Views& views, const Experts& experts,
                        const float* x, const float* coeff, float* y, DispatchReport& report,
                        WsdCache* cache = nullptr, std::uint32_t layer = UINT32_MAX,
                        bool resident_wsd = false) noexcept;

}  // namespace main41

#endif
