#include "pack.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

int main() {
    constexpr std::size_t bytes = 450560;
    std::vector<std::uint8_t> src(bytes), dst(bytes, 0xa5);
    src[1] = 0x80;  // Negative zero is copied as bits.
    src[2] = 0xef;
    src[66] = 1;
    src[74] = 15;
    src[106] = 0x42;
    assert(main41::pack13(src.data(), dst.data(), 2048, 512));
    assert(dst[0] == 0 && dst[1] == 0x80 && dst[64] == 0x42);
    assert(dst[192] == 0xef && dst[193] == 0x1f && dst[194] == 0);
    assert(main41::pack13(src.data(), dst.data(), 512, 2048));
    const auto old = dst;
    src[bytes - 109] = 0x54;
    assert(!main41::pack13(src.data(), dst.data(), 512, 2048) && dst == old);
    assert(!main41::pack13(src.data(), src.data(), 512, 2048));
}
