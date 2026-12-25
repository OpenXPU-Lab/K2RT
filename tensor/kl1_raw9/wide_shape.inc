struct Shape {
    unsigned clusters, m, k, slots, repeats, mode, reload, launches;
    unsigned columns() const { return mode == 0 ? 16 : 32; }
    size_t a_bytes() const { return size_t(m) * k * (mode == 0 ? 2 : 1) / (mode == 19 ? 2 : 1); }
    size_t w_tile_bytes() const { return size_t(columns()) * k * (mode == 0 ? 2 : 1) / (mode >= 18 ? 2 : 1); }
    size_t w_bytes() const { return w_tile_bytes() * clusters * slots; }
    size_t y_bytes() const { return size_t(m) * columns() * slots * clusters * sizeof(float); }
    void check() const {
        need((clusters == 1 || clusters == 4) && (m == 32 || m == 64 || m == 128) && k >= 32 && k <= 1024 && k % 32 == 0 &&
             slots >= 1 && slots <= 8 && repeats >= 1 && repeats <= 4096 && (mode == 0 || mode == 16 || mode == 18 || mode == 19) &&
             reload == 0 && launches >= 1 && launches <= 32 && a_bytes() <= 65536 && slots * w_tile_bytes() <= 65536 &&
             size_t(m) * columns() * sizeof(float) <= 16384 && size_t(slots) * m * columns() * sizeof(float) <= 32768,
             "invalid raw9 geometry");
    }
};
