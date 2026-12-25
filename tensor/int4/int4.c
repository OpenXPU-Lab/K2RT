#include "int4.h"
#include "k2rt.h"
#include <stddef.h>

static int value_at(uint64_t i, uint32_t columns, uint32_t group,
                    uint64_t groups, int is_signed, const uint8_t *packed,
                    const uint8_t *scales, const int8_t *zeros, uint64_t params) {
    int code = (packed[i / 2] >> (4 * (i % 2))) & 15;
    if (is_signed && code >= 8) code -= 16;
    uint64_t pos = params == 1 ? 0 : (i / columns) * groups + (i % columns) / group;
    return (code - zeros[pos]) * scales[pos];
}

int32_t k2rt_unpack_i4(uint32_t rows, uint32_t columns, uint32_t group,
    int32_t signed_codes, const uint8_t *packed, uint64_t packed_bytes,
    const uint8_t *scales, const int8_t *zeros, uint64_t params,
    int8_t *dst, uint64_t dst_bytes) {
    if (!rows || !columns || !group || !packed || !scales || !zeros || !dst ||
        (signed_codes != 0 && signed_codes != 1)) return K2RT_INVALID;
    const uint64_t count = (uint64_t)rows * columns;
    const uint64_t groups = 1 + (columns - 1) / group;
    if (count != dst_bytes || count > PTRDIFF_MAX || packed_bytes != (count + 1) / 2 ||
        (params != 1 && params != rows * groups)) return K2RT_INVALID;
    if ((count & 1) && (packed[packed_bytes - 1] >> 4)) return K2RT_INVALID;
    int lo = signed_codes ? -8 : 0;
    for (uint64_t j = 0; j < params; ++j)
        if (!scales[j] || zeros[j] < lo || zeros[j] > lo + 15) return K2RT_INVALID;
    for (uint64_t i = 0; i < count; ++i) {
        int value = value_at(i, columns, group, groups, signed_codes, packed, scales, zeros, params);
        if (value < -128 || value > 127) return K2RT_UNSUPPORTED;
    }
    for (uint64_t i = 0; i < count; ++i)
        dst[i] = (int8_t)value_at(i, columns, group, groups, signed_codes, packed, scales, zeros, params);
    return K2RT_OK;
}
