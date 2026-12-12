#ifndef K2RT_FLEET_H
#define K2RT_FLEET_H
#include <stdint.h>
typedef struct {
    const uint8_t *image;
    uint64_t addr[3], id[3];
    unsigned count, records, matched, views_released;
    uint64_t queues, completed;
    int (*step)(unsigned, uint64_t, uint64_t, uint64_t);
} fleet_bindings;
int fleet_hal_open(void **ctx, fleet_bindings *bindings);
int fleet_hal_run(void *ctx);
int fleet_hal_close(void *ctx);
#endif
