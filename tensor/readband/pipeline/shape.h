#ifndef K2RT_READBAND_GEMV_SHAPE_H
#define K2RT_READBAND_GEMV_SHAPE_H

enum {
    rows = 16384,
    cols = 4096,
    bytes_per_tile = 2048,
    words_per_tile = bytes_per_tile / 4,
    words_per_row = cols / 4,
    rows_per_write = 16,
    active_workers = 16,
};

#endif
