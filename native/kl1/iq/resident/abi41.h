#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int k2rt41_open_v1(const char * config_path, void ** session);
int k2rt41_top8_v1(void * session, uint32_t layer, const int32_t * ids,
                  const float * coeff, const float * x, float * y);
int k2rt41_close_v1(void * session);

#ifdef __cplusplus
}
#endif
