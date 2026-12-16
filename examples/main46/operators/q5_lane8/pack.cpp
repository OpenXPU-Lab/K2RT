// SPDX-License-Identifier: Apache-2.0
#include "pack.h"
extern "C" int lane8_pack(const unsigned char* raw, unsigned char* lo,
    unsigned char* hi, unsigned char* headers) {
    return lane_producer::pack(raw,lo,hi,headers,2048,12288) ? 0 : 1;
}
