/* SPDX-License-Identifier: Apache-2.0 */
#include "host_mock.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

extern "C" void k2rt41_q6k_head_m1(const unsigned *, const unsigned *, float *, unsigned, unsigned);

namespace {
constexpr unsigned row_bytes = 1680, q8_bytes = 2336, raw_read_bytes = 2304;
constexpr unsigned tile_rows = 16, panel_rows = 4, panel_bytes = panel_rows * row_bytes;
constexpr unsigned full_rows = 248320, n_fixture = 128;
constexpr unsigned border = 256;
constexpr unsigned char marker = 0xa5;

class Buffer {
    std::unique_ptr<void, decltype(&std::free)> allocation{nullptr, &std::free};
    const std::size_t bytes;
public:
    explicit Buffer(std::size_t size): bytes(size) {
        void *p = nullptr;
        assert(posix_memalign(&p, border, size + 2 * border) == 0);
        allocation.reset(p);
        std::memset(allocation.get(), marker, border);
        std::memset(data() + bytes, marker, border);
    }
    unsigned char *data() { return static_cast<unsigned char *>(allocation.get()) + border; }
    std::size_t size() const { return bytes; }
    void check() {
        const auto sentinel = [](unsigned char byte) { return byte == marker; };
        assert(std::all_of(data() - border, data(), sentinel));
        assert(std::all_of(data() + bytes, data() + bytes + border, sentinel));
    }
    void load(const std::string &name, std::size_t offset = 0, bool exact = true) {
        std::ifstream in(name, std::ios::binary);
        assert(in.seekg(offset));
        assert(in.read(reinterpret_cast<char *>(data()), size()));
        if (exact) assert(in.peek() == std::ifstream::traits_type::eof());
    }
    void write(const std::string &name) {
        std::ofstream out(name, std::ios::binary);
        assert(out.write(reinterpret_cast<const char *>(data()), size()));
        out.close();
        assert(out);
    }
};

struct Audit {
    unsigned cl = 0, core = 0, clusters = 4, cores = 16;
    const unsigned char *w = nullptr, *x = nullptr;
    unsigned char *y = nullptr;
    unsigned tiles = 0, next_tile = 0, next_panel = 0;
    unsigned reads_x = 0, reads_w = 0, writes_y = 0;
    bool valid_x = true, copied_x = false;
    std::vector<unsigned char> *w_hits = nullptr, *y_hits = nullptr;
} audit;

bool aligned(const void *p) { return reinterpret_cast<std::uintptr_t>(p) % 64 == 0; }

void launch(const void *w, const void *x, void *out, unsigned k, unsigned n) {
    k2rt41_q6k_head_m1(static_cast<const unsigned *>(w), static_cast<const unsigned *>(x),
                       static_cast<float *>(out), k, n);
}

void invalid_requests(Buffer &weight, Buffer &activation, Buffer &out) {
    audit = Audit{};
    audit.tiles = n_fixture / tile_rows;
    launch(nullptr, activation.data(), out.data(), 2048, n_fixture);
    launch(weight.data(), nullptr, out.data(), 2048, n_fixture);
    launch(weight.data(), activation.data(), nullptr, 2048, n_fixture);
    launch(weight.data() + 64, activation.data(), out.data(), 2048, n_fixture);
    launch(weight.data(), activation.data() + 64, out.data(), 2048, n_fixture);
    launch(weight.data(), activation.data(), out.data() + 64, 2048, n_fixture);
    launch(weight.data(), weight.data() + 256, out.data(), 2048, n_fixture);
    launch(weight.data(), activation.data(), weight.data() + 256, 2048, n_fixture);
    launch(weight.data(), activation.data(), activation.data() + 256, 2048, n_fixture);
    launch(weight.data(), activation.data(), out.data(), 2047, n_fixture);
    launch(weight.data(), activation.data(), out.data(), 2048, 64);
    launch(weight.data(), activation.data(), out.data(), 2048, 248321);
    audit.clusters = 3;
    launch(weight.data(), activation.data(), out.data(), 2048, n_fixture);
    audit.clusters = 4;
    audit.cores = 8;
    launch(weight.data(), activation.data(), out.data(), 2048, n_fixture);
    audit.cores = 16;
    audit.cl = 4;
    launch(weight.data(), activation.data(), out.data(), 2048, n_fixture);
    audit.cl = 0;
    audit.core = 16;
    launch(weight.data(), activation.data(), out.data(), 2048, n_fixture);
    assert(!audit.reads_x && !audit.reads_w && !audit.writes_y);
    std::cout << "PASS reject-no-dma 16\n";
}

void run(const std::string &label, Buffer &w, Buffer &x, Buffer &out, unsigned n, bool valid_x = true) {
    const unsigned tiles = n / tile_rows;
    assert(n * row_bytes <= w.size() && n * 4 == out.size());
    std::memset(out.data(), marker, out.size());
    std::vector<unsigned char> w_hits(tiles * 4), y_hits(tiles);
    audit = Audit{};
    audit.w = w.data();
    audit.x = x.data();
    audit.y = out.data();
    audit.tiles = tiles;
    audit.valid_x = valid_x;
    audit.w_hits = &w_hits;
    audit.y_hits = &y_hits;
    unsigned x_reads = 0, w_reads = 0, y_writes = 0;
    unsigned min_tiles = tiles, max_tiles = 0;
    // Reverse execution makes a hidden dependence on the normal worker order visible.
    for (unsigned lane = 64; lane > 0; --lane) {
        const unsigned worker = lane - 1;
        audit.cl = worker % 4;
        audit.core = worker / 4;
        audit.next_tile = worker;
        audit.next_panel = 0;
        audit.reads_x = audit.reads_w = audit.writes_y = 0;
        audit.copied_x = false;
        launch(w.data(), x.data(), out.data(), 2048, n);
        const unsigned worker_tiles = worker < tiles ? 1 + (tiles - 1 - worker) / 64 : 0;
        assert(audit.reads_x == static_cast<unsigned>(worker_tiles > 0));
        assert(audit.reads_w == (valid_x ? worker_tiles * 4 : 0));
        assert(audit.writes_y == worker_tiles);
        min_tiles = std::min(min_tiles, worker_tiles);
        max_tiles = std::max(max_tiles, worker_tiles);
        x_reads += audit.reads_x;
        w_reads += audit.reads_w;
        y_writes += audit.writes_y;
    }
    assert(std::all_of(w_hits.begin(), w_hits.end(), [valid_x](unsigned char value) { return value == valid_x; }));
    assert(std::all_of(y_hits.begin(), y_hits.end(), [](unsigned char value) { return value == 1; }));
    w.check();
    x.check();
    out.check();
    std::cout << "PASS " << label << ' ' << n << ' ' << x_reads << ' ' << w_reads << ' ' << y_writes
              << ' ' << min_tiles << ' ' << max_tiles << '\n' << std::flush;
}
}  // namespace

unsigned cluster_id() { return audit.cl; }
unsigned core_id() { return audit.core; }
unsigned cluster_num() { return audit.clusters; }
unsigned core_num() { return audit.cores; }

void GM2LM(const void *global, void *local, std::size_t bytes) {
    assert(aligned(global) && aligned(local) && bytes % 64 == 0 && audit.next_tile < audit.tiles);
    if (global == audit.x) {
        assert(!audit.copied_x && bytes == raw_read_bytes);
        audit.copied_x = true;
        ++audit.reads_x;
    } else {
        assert(audit.copied_x && audit.valid_x && audit.next_panel < 4 && bytes == panel_bytes);
        const unsigned panel = audit.next_tile * 4 + audit.next_panel;
        assert(global == audit.w + panel * panel_bytes);
        assert((*audit.w_hits)[panel]++ == 0);
        ++audit.next_panel;
        ++audit.reads_w;
    }
    std::memcpy(local, global, bytes);
}

void LM2GM(const void *local, void *global, std::size_t bytes) {
    assert(aligned(global) && aligned(local) && bytes == tile_rows * 4);
    assert(audit.copied_x && audit.next_tile < audit.tiles && audit.next_panel == (audit.valid_x ? 4U : 0U));
    assert(global == audit.y + audit.next_tile * tile_rows * 4);
    assert((*audit.y_hits)[audit.next_tile]++ == 0);
    audit.next_panel = 0;
    audit.next_tile += 64;
    ++audit.writes_y;
    std::memcpy(global, local, bytes);
}

int main(int argc, char **argv) {
    assert(argc == 5);
    Buffer weights(full_rows * row_bytes), activation(q8_bytes), out_full(full_rows * 4);
    weights.load(argv[1], std::stoull(argv[2]), false);
    std::ifstream fixtures(argv[3]);
    assert(fixtures);
    const std::string out = argv[4];
    std::string label, x_path;
    while (fixtures >> label >> x_path) {
        activation.load(x_path);
        if (label == "t02-step1") {
            Buffer small(n_fixture * 4), midsize(4096 * 4);
            invalid_requests(weights, activation, small);
            run("n128", weights, activation, small, n_fixture);
            small.write(out + "/n128.bin");
            run("n4096", weights, activation, midsize, 4096);
            midsize.write(out + "/n4096.bin");

            Buffer bad_w(n_fixture * row_bytes), bad_x(q8_bytes), rejected(n_fixture * 4);
            std::memcpy(bad_w.data(), weights.data(), bad_w.size());
            std::memcpy(bad_x.data(), activation.data(), bad_x.size());
            bad_w.data()[208] = 0x00;
            bad_w.data()[209] = 0x7c;
            bad_x.data()[0] = 0x01;
            bad_x.data()[1] = bad_x.data()[2] = bad_x.data()[3] = 0;
            run("bad-w", bad_w, activation, rejected, n_fixture);
            rejected.write(out + "/bad-w.bin");
            run("bad-x", weights, bad_x, rejected, n_fixture, false);
            rejected.write(out + "/bad-x.bin");
        }
        run(label, weights, activation, out_full, full_rows);
        out_full.write(out + "/" + label + ".bin");
    }
    assert(fixtures.eof());
    weights.check();
}
