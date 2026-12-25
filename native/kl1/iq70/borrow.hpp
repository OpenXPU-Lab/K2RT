// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstring>

// Predicates for a pinned, immutable host template in one owner invocation.
// All identities and bounds must come from the original authenticated owner.
namespace k2rt::iq70 {

// Use the existing ordered blocks. A partial match keeps the copy path.
template<class Blocks, class Bank>
bool full_bank(bool enabled, const Blocks& blocks, std::uint64_t rows,
               std::uint64_t installed_rows, const Bank& bank,
               std::uint64_t peak, std::uint64_t arena) {
    return enabled && blocks.size()==1 && rows==installed_rows &&
           blocks.front().bank==bank && peak==arena;
}

// Addresses describe host spans. Adjacency is allowed in either order.
inline constexpr bool separate(std::uintptr_t output, std::uintptr_t output_bytes,
                               std::uintptr_t first, std::uintptr_t bytes) noexcept {
    if (!output || !first || !output_bytes || !bytes ||
        output>UINTPTR_MAX-output_bytes || first>UINTPTR_MAX-bytes) return false;
    return output<first ? first-output>=output_bytes : output-first>=bytes;
}

// The caller has already checked the complete guarded layout and aperture.
// at and bytes are unsigned byte quantities. base is the pool-relative origin.
template<class Area, class Mem>
bool same_region(const Area& v, const Area& src, const Mem& m,
                 std::uint64_t reservation, std::uint64_t base, std::uint64_t capacity) {
    if (!v.bytes || base>capacity || v.at>capacity-base ||
        v.bytes>capacity-base-v.at) return false;
    return v.at==src.at && v.bytes==src.bytes &&
           m.id==reservation && m.at==base+v.at &&
           m.bytes==v.bytes && m.capacity==capacity;
}

// Both gold fields are owner-validated NUL-terminated text. digest returns
// a string by value. Preserve exceptions and terminal failures in the owner.
template<class Bytes, class Area, class Digest>
bool same_body(const Bytes& initial, const Area& src, const Area& dst, Digest&& digest) {
    if (!src.bytes || !src.gold || !dst.gold) return false;
    return src.at<=initial.size() && src.bytes<=initial.size()-src.at &&
           src.at==dst.at && src.bytes==dst.bytes &&
           digest(initial.data()+dst.at,dst.bytes)==dst.gold &&
           !std::strcmp(src.gold,dst.gold);
}

// Compare the complete guarded image again before publishing staged results.
template<class Bytes, class Identity, class Digest>
bool unchanged(const Bytes& initial, const Identity& installed, Digest&& digest) {
    return digest(initial.data(),initial.size())==installed;
}
} // namespace k2rt::iq70
