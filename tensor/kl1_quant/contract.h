#pragma once

namespace k2rt_quant {

constexpr unsigned clusters = 4;
constexpr unsigned launch_cores = 16;
constexpr unsigned active_cores = 4;
constexpr unsigned workers = clusters * active_cores;
constexpr unsigned max_rows = 130560;
constexpr unsigned max_cols = 6144;
constexpr unsigned max_tokens = 28;
constexpr unsigned group_rows = 16;
constexpr unsigned block_cols = 32;
constexpr unsigned weight_tile_cols = 1024;
constexpr unsigned gemv_cache_tiles = 3;
constexpr unsigned gemm_weight_rows = 8;
constexpr unsigned token_panel_cols = 32;

template<unsigned ActiveCores = active_cores>
static __device__ __attribute__((always_inline)) inline bool worker_index(unsigned &worker) {
    const unsigned cluster = cluster_id(), core = core_id();
    if (cluster_num() != clusters || core_num() != launch_cores ||
        cluster >= clusters || core >= ActiveCores) return false;
    worker = cluster * ActiveCores + core;
    return true;
}

static __device__ __attribute__((always_inline)) inline bool valid_width(unsigned cols) {
    return cols > 0 && cols <= max_cols && cols % weight_tile_cols == 0;
}

static __device__ __attribute__((always_inline)) inline bool valid_projection(
        unsigned rows, unsigned cols) {
    return rows > 0 && rows <= max_rows && rows % group_rows == 0 && valid_width(cols);
}

static __device__ __attribute__((always_inline)) inline float unpack_scale(const unsigned char *block) {
    const unsigned word = block[0] | (static_cast<unsigned>(block[1]) << 8);
    const unsigned exponent = (word >> 10) & 31;
    unsigned fraction = word & 1023;
    unsigned exp32 = exponent == 31 ? 255 : exponent + 112;
    if (exponent == 0) {
        exp32 = 0;
        if (fraction) {
            exp32 = 113;
            do {
                fraction <<= 1;
                --exp32;
            } while ((fraction & 1024) == 0);
            fraction &= 1023;
        }
    }
    const unsigned bits = ((word & 32768) << 16) | (exp32 << 23) | (fraction << 13);
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

template<unsigned Quant>
struct Format {
    static_assert(Quant == 4 || Quant == 8, "supported block formats");
    static constexpr unsigned block_bytes = Quant == 8 ? 34 : 18;
    static constexpr unsigned tile_bytes = weight_tile_cols / block_cols * block_bytes;
    static_assert(tile_bytes % 64 == 0, "GM weight tile alignment");

    static __device__ __attribute__((always_inline)) inline int quant(
            const unsigned char *data, unsigned col) {
        if (Quant == 4) {
            const unsigned byte = data[col & 15];
            const unsigned nibble = col < 16 ? byte & 15 : byte >> 4;
            return static_cast<int>(nibble) - 8;
        }
        const unsigned byte = data[col];
        return static_cast<int>(byte) - static_cast<int>((byte & 128) << 1);
    }
};

static_assert(sizeof(int) == 4 && sizeof(unsigned) == 4 && sizeof(float) == 4,
              "int32 and FP32 host and target ABI");

}  // namespace k2rt_quant
