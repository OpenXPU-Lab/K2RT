/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_NATIVE_KL1_WEIGHT_H
#define K2RT_NATIVE_KL1_WEIGHT_H

#include <array>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace k2rt::kl1 {

enum class WeightLayout : std::uint8_t {
    q5_k_w8, iq4_xs_w8, q4_k_w13_ew, q8_0_w8_k32, q6_k_w8_k16,
    iq3_s_wsd_gate_up, iq3_s_wsd_down, q4_k_out_w8,
    q5_k_w13_normal10, q5_k_lane8_w8,
};

enum class ActivationContract : std::uint8_t {
    q8_k_k32, f32_to_q8_k_k32, q8_k_w13_ew, q8_0_stream_f16_as, f32_community_a8_k256, iq3_s_q8_k,
    f32_q5_k_w13_normal10, f32_q5_k_lane8_q8_k,
};

enum class PlaneKind : std::uint8_t {
    weight, header, scale, factor, minimum, minimum_factor, weight_low, weight_high,
};

enum class WeightStatus : std::uint8_t {
    ok, unsupported_shape, invalid_span, invalid_data, no_memory, not_reversible, digest_error,
};

struct WeightKey {
    WeightLayout layout{};
    std::uint32_t k{}, n{}; // Logical dimensions of the selected destination.
};

struct Bytes {
    const std::uint8_t *data{};
    std::size_t size{};
};
struct WritableBytes {
    std::uint8_t *data{};
    std::size_t size{};
};

struct WeightPlane {
    PlaneKind kind{};
    std::size_t offset{}, bytes{};
};

struct NativeWeight {
    WeightKey key{};
    ActivationContract activation{};
    std::uint32_t physical_n{}; // May exceed n only for Q8_0.
    std::uint32_t plane_count{}, source_count{};
    std::size_t packed_bytes{}, alignment{};
    std::array<std::size_t,2> source_bytes{};
    std::array<WeightPlane,5> planes{};
    bool reversible{};
};

// Describes the exact supported shape and contiguous destination planes.
// No allocations or device/session calls.
WeightStatus describe(WeightKey key, NativeWeight &out) noexcept;

// Selects whole row-major source rows, e.g. a Q6 vocabulary N shard.
// source_rows describes the logical rows in whole. The destination shape is
// key.n. IQ3_S paired Gate/Up accepts two separately scoped expert spans
// through pack, so its two-source layout is excluded from this helper.
// The two specialized Q5_K layouts require the complete selected source.
WeightStatus raw_shard(WeightKey key, std::uint32_t source_rows,
                       std::uint32_t first_row, Bytes whole, Bytes &out) noexcept;

// src0/src1 are exact GGUF bytes. Supply src1 only for paired IQ3_S Gate/Up.
// dst uses the relative plane offsets from describe. A rejected call does
// not modify dst. Device allocations must honor describe().alignment;
// the CPU staging address itself need not use that alignment.
WeightStatus pack(WeightKey key, Bytes src0, Bytes src1, WritableBytes dst) noexcept;

// For vocabulary shards, transfer the original packer's output vector.
// Preserve dst and all source bytes on failure. The owner does the upload.
WeightStatus pack_owned(WeightKey key, Bytes src0, Bytes src1, std::vector<std::uint8_t> &dst) noexcept;

// Byte-exact inverse for explicitly reversible layouts. The remainder use
// positive source/plane hash checks; they are not declared invertible.
WeightStatus unpack(WeightKey key, Bytes packed, WritableBytes raw) noexcept;

// Checks the provided original source against the three lane8 planes.
// Scale-zero digits are unobservable in the device format.
WeightStatus verify_lane8_source(WeightKey key, Bytes source, Bytes packed) noexcept;

using Digest = std::array<std::uint8_t,32>;
using Sha256 = bool (*)(Bytes, Digest &) noexcept;
struct WeightIdentity {
    Digest packed{};
    std::array<Digest,5> planes{}; // Ordered as in NativeWeight, unused entries zero.
};

// Uses the caller's existing SHA-256 implementation; canonical spans come
// from describe. Useful for checking exact startup and per-shard identity.
WeightStatus fingerprint(WeightKey key, Bytes packed, Sha256 sha256, WeightIdentity &out) noexcept;

} // namespace k2rt::kl1
#endif
