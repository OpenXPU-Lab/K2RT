#include "abi41.h"

#include <new>

int k2rt41_open_v1(const char *, void ** session) {
    *session = new (std::nothrow) unsigned(0);
    return *session ? 0 : 11;
}

int k2rt41_top8_v1(void * session, uint32_t layer, const int32_t * ids,
                  const float * coeff, const float * x, float * y) {
    const auto row = (*static_cast<unsigned *>(session))++;
    if (layer != 7 || row >= 4) {
        return 21;
    }
    for (unsigned i = 0; i < 8; ++i) {
        if (ids[i] != static_cast<int32_t>(32 * row + i * 3) ||
                coeff[i] != float(1 + (i + row) % 8) / 36.0f) {
            return 22;
        }
    }
    for (unsigned i = 0; i < 2048; ++i) {
        if (x[i] != static_cast<float>(i) / 64.0f + row) {
            return 23;
        }
        y[i] = 2.0f * x[i] + ids[0] - coeff[0];
    }
    return 0;
}

int k2rt41_close_v1(void * session) {
    delete static_cast<unsigned *>(session);
    return 0;
}
