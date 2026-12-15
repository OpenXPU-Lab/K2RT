// SPDX-License-Identifier: Apache-2.0
#ifndef K2RT_MAIN41_WSD43_H
#define K2RT_MAIN41_WSD43_H
#include <cstddef>
#include <cstdint>

namespace main41 {
namespace wsd43 {
inline constexpr std::size_t raw_bytes = 450560;
inline constexpr std::size_t down_w = 524288, down_s = 65536, down_d = 8192;
inline constexpr std::size_t down_bytes = down_w + down_s + down_d;
inline constexpr std::size_t gu_w = 2*down_w, gu_s = 2*down_s, gu_d = 2*down_d;
inline constexpr std::size_t gu_bytes = gu_w + gu_s + gu_d;
struct Input { const std::uint8_t* data; std::size_t bytes; };
struct Output { std::uint8_t* data; std::size_t bytes; };
// Exact spans. Reject wrong extents, source/output overlap and unsupported D
// before writing. The input spans must stay immutable throughout the call.
bool gate_up(Input gate, Input up, Output dst) noexcept;
bool down(Input weights, Output dst) noexcept;
} // namespace wsd43

// For callers with independently checked extents. Each source is one raw
// expert in GGUF order, exactly 450560 bytes. No ID13 intermediate.
// GU: K2048 N512 twice -> K2048 N1024, 1196032 B [WG WU SG SU DG DU].
// Down: K512 N2048 -> 598016 B [W S D].
bool pack43_gu(const std::uint8_t* gate, const std::uint8_t* up, std::uint8_t* dst) noexcept;
bool pack43_down(const std::uint8_t* weights, std::uint8_t* dst) noexcept;
} // namespace main41
#endif
