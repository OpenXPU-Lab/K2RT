#ifndef K2RT_MAIN41_IQ3_PACK_H
#define K2RT_MAIN41_IQ3_PACK_H

#include <cstdint>

namespace main41 {

// Convert one 450560-byte IQ3_S matrix from GGUF row order to ID13.
// The caller supplies separate source and destination spans of that extent.
// Unsupported shapes, overlapping memory and scales outside the bridge domain
// return false with the destination untouched.
bool pack13(const std::uint8_t* src, std::uint8_t* dst, unsigned k, unsigned n) noexcept;

}  // namespace main41

#endif
