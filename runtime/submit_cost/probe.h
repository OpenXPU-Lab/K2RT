#ifndef SUBMIT_PROBE_H
#define SUBMIT_PROBE_H
#include <stdint.h>

typedef struct {
    unsigned kind;
    uint64_t begin, end;
} sdk_span;

typedef struct {
    uint64_t start, end, waited, done, serial, setup_launch, sdk_wait;
    unsigned through, count;
    sdk_span sdk[12];
} submit_row;

extern _Thread_local submit_row *capture;
#endif
