#pragma once

constexpr unsigned worker_count = 16;
constexpr unsigned row_group = 16;
constexpr unsigned block_cols = 32;
constexpr unsigned tile_cols = 1024;
constexpr unsigned max_rows = 16384;
constexpr unsigned max_cols = 8192;
constexpr unsigned max_batch = 8;

static __device__ __attribute__((always_inline)) constexpr unsigned ceil_div(unsigned value, unsigned divisor) {
    return (value + divisor - 1) / divisor;
}

constexpr unsigned weight_tile_bytes(unsigned quant) {
    return quant == 0 ? tile_cols * 4 : (tile_cols / block_cols) * (quant == 4 ? 18 : 34);
}

static __device__ __attribute__((always_inline)) inline bool valid_quant_shape(
        unsigned rows, unsigned cols, unsigned batch) {
    return rows && rows <= max_rows && cols && cols <= max_cols && batch && batch <= max_batch;
}
