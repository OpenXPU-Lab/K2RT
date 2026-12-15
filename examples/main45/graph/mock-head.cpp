#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace {
int session = 0;
}

extern "C" int k2rt41_open_v1(const char *, void ** result) {
    if (session) return 1;
    session = 1;
    *result = &session;
    return 0;
}
extern "C" int k2rt41_top8_v1(void * handle, uint32_t layer, const int32_t *, const float *,
                              const float * x, float * y) {
    if (handle != &session || session != 1 || layer != 7) return 1;
    std::memcpy(y, x, 2048 * sizeof(float));
    session = 2;
    return 0;
}
extern "C" int k2rt44_head_v1(void * handle, const float * x, float * y) {
    if (handle != &session || session != 2) return 1;
    const char * mode = std::getenv("MOCK_HEAD_MODE");
    if (mode && std::strcmp(mode, "fail") == 0) return 7;
    const int rows = 248320 - (mode && std::strcmp(mode, "partial") == 0);
    for (int row = 0; row < rows; ++row) {
        y[row] = static_cast<float>(row) + x[0];
    }
    return 0;
}
extern "C" int k2rt41_close_v1(void * handle) {
    if (handle != &session || session != 2) return 1;
    session = 0;
    std::fputs("MOCK_HEAD_RETIRED\n", stderr);
    return 0;
}
