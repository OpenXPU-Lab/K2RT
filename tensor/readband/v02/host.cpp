#include "mock.h"
#include "contract.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void k2rt_v02_quant0(const float *, const float *, float *, unsigned, unsigned, unsigned);
extern "C" void k2rt_v02_quant4(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
extern "C" void k2rt_v02_quant8(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
extern "C" void k2rt_v02_hbm_cyclic(const float *, float *, unsigned);
extern "C" void k2rt_v02_hbm_contig(const float *, float *, unsigned);
extern "C" void k2rt_v02_hbm_chain(const float *, float *, unsigned);

namespace fs = std::filesystem;

static void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

class Guarded {
public:
    explicit Guarded(std::size_t bytes) : size(bytes) {
        const std::size_t needed = 4096 + bytes + 64;
        storage = static_cast<unsigned char *>(std::aligned_alloc(4096, (needed + 4095) / 4096 * 4096));
        check(storage != nullptr, "aligned host allocation failed");
        std::memset(data() - 64, fence, 64);
        std::memset(data() + size, fence, 64);
        std::memset(data(), 0xA5, size);
    }

    ~Guarded() { std::free(storage); }
    Guarded(const Guarded &) = delete;
    Guarded &operator=(const Guarded &) = delete;
    unsigned char *data() const { return storage + 4096; }
    float *floats() const { return reinterpret_cast<float *>(data()); }

    void read(const fs::path &path) const {
        std::ifstream file(path, std::ios::binary);
        check(file && fs::file_size(path) == size, "incorrect input length");
        check(static_cast<bool>(file.read(reinterpret_cast<char *>(data()), size)), "input read failed");
    }

    void write(const fs::path &path) const {
        std::ofstream file(path, std::ios::binary);
        check(static_cast<bool>(file.write(reinterpret_cast<const char *>(data()), size)), "output write failed");
    }

    void verify_guards() const {
        for (unsigned i = 0; i < 64; ++i) {
            check(storage[4096 - 64 + i] == fence && data()[size + i] == fence, "guard changed");
        }
    }

    const std::size_t size;

private:
    static constexpr unsigned char fence = 0xD9;
    unsigned char *storage;
};

enum class Port : unsigned { weight, input, output };
struct Transfer {
    Port port;
    std::size_t offset, bytes;
};
struct Count {
    std::size_t packets = 0, bytes = 0;
};

static std::array<const Guarded *, 3> arena;
static std::vector<Transfer> expected;
static unsigned active_cluster, active_core, reported_cores;
static std::size_t cursor;
static std::array<Count, 3> counts;
static std::uint64_t trace;

unsigned cluster_id() { return active_cluster; }
unsigned core_id() { return active_core; }
unsigned core_num() { return reported_cores; }

static void mix(std::uint64_t value) {
    trace = (trace ^ value) * UINT64_C(1099511628211);
}

static void verify_transfer(const void *global, const void *local, std::size_t bytes, bool write) {
    check(cursor < expected.size(), "unexpected DMA request");
    const Transfer &req = expected[cursor++];
    const unsigned port = static_cast<unsigned>(req.port);
    check((req.port == Port::output) == write, "DMA direction mismatch");
    const Guarded &memory = *arena[port];
    check(req.offset % 64 == 0 && req.bytes % 64 == 0 &&
          req.offset <= memory.size && req.bytes <= memory.size - req.offset, "invalid expected DMA span");
    check(bytes == req.bytes && global == memory.data() + req.offset, "DMA span mismatch");
    check(reinterpret_cast<std::uintptr_t>(local) % 64 == 0, "unaligned local DMA pointer");
    ++counts[port].packets;
    counts[port].bytes += bytes;
    mix(port);
    mix(req.offset);
    mix(bytes);
}

void GM2LM(const void *source, void *dest, std::size_t bytes) {
    verify_transfer(source, dest, bytes, false);
    std::memcpy(dest, source, bytes);
}

void LM2GM(const void *source, void *dest, std::size_t bytes) {
    verify_transfer(dest, source, bytes, true);
    std::memcpy(dest, source, bytes);
}

static void reset_receipt() {
    expected.clear();
    cursor = 0;
    counts = {};
    trace = UINT64_C(14695981039346656037);
}

static void worker_geometry(unsigned worker) {
    active_cluster = worker / 4;
    active_core = worker % 4;
    reported_cores = 16;
    cursor = 0;
    expected.clear();
    mix(worker);
}

static void print_receipt() {
    std::cout << ",\"weight_packets\":" << counts[0].packets << ",\"weight_bytes\":" << counts[0].bytes
              << ",\"input_packets\":" << counts[1].packets << ",\"input_bytes\":" << counts[1].bytes
              << ",\"output_packets\":" << counts[2].packets << ",\"output_bytes\":" << counts[2].bytes
              << ",\"address_trace_fnv64\":\"" << std::hex << std::setfill('0') << std::setw(16) << trace
              << std::dec << "\",\"guards\":true,\"invalid_calls_zero_packets\":true}\n";
}

template <class Invoke>
static void verify_invalid_geometry(Invoke run) {
    expected.clear();
    cursor = 0;
    active_cluster = 4;
    active_core = 0;
    run();
    active_cluster = 0;
    active_core = 4;
    run();
    active_core = 0;
    reported_cores = 15;
    run();
    reported_cores = 16;
}

static fs::path name(const fs::path &dir, unsigned index, const std::string &kind) {
    return dir / ((index < 10 ? "0" : "") + std::to_string(index) + "-" + kind + ".bin");
}

static void quant_case(const fs::path &fixtures, const fs::path &out, unsigned index,
                       unsigned quant, unsigned rows, unsigned cols, unsigned batch) {
    const unsigned tiles = (cols + 1023) / 1024;
    const unsigned groups = (rows + 15) / 16;
    const std::size_t tile_bytes = quant == 0 ? 4096 : quant == 4 ? 576 : 1088;
    Guarded weights(rows * tiles * tile_bytes), x(batch * tiles * 4096), y(batch * groups * 64);
    Guarded yref(y.size);
    const auto weight_path = name(fixtures, index, quant ? "packed" : "decoded");
    const auto x_path = name(fixtures, index, "x");
    weights.read(weight_path);
    x.read(x_path);
    yref.read(name(fixtures, index, "oracle"));
    arena = {&weights, &x, &y};
    auto run = [&](unsigned n, unsigned k, unsigned m) {
        if (quant == 0) k2rt_v02_quant0(weights.floats(), x.floats(), y.floats(), n, k, m);
        if (quant == 4) k2rt_v02_quant4(weights.data(), x.floats(), y.floats(), n, k, m);
        if (quant == 8) k2rt_v02_quant8(weights.data(), x.floats(), y.floats(), n, k, m);
    };
    reset_receipt();
    for (unsigned worker = 0; worker < 16; ++worker) {
        worker_geometry(worker);
        for (unsigned b = 0; b < batch; ++b) {
            for (unsigned g = worker; g < groups; g += 16) {
                for (unsigned t = 0; t < tiles; ++t) {
                    expected.push_back({Port::input, (b * tiles + t) * 4096, 4096});
                    for (unsigned row = g * 16; row < std::min(g * 16 + 16, rows); ++row) {
                        expected.push_back({Port::weight, (row * tiles + t) * tile_bytes, tile_bytes});
                    }
                }
                expected.push_back({Port::output, (b * groups + g) * 64, 64});
            }
        }
        run(rows, cols, batch);
        check(cursor == expected.size(), "missing quant DMA");
    }
    verify_invalid_geometry([&] { run(rows, cols, batch); });
    for (unsigned value : {0u, 16385u}) run(value, cols, batch);
    for (unsigned value : {0u, 8193u}) run(rows, value, batch);
    for (unsigned value : {0u, 9u}) run(rows, cols, value);
    y.verify_guards();
    weights.verify_guards();
    x.verify_guards();
    check(std::memcmp(y.data(), yref.data(), y.size) == 0, "quant output differs from independent FP32 oracle");
    Guarded original(std::max(weights.size, x.size));
    for (const auto &item : {std::pair{&weights, weight_path}, std::pair{&x, x_path}}) {
        std::ifstream file(item.second, std::ios::binary);
        check(static_cast<bool>(file.read(reinterpret_cast<char *>(original.data()), item.first->size)),
              "input replay failed");
        check(std::memcmp(original.data(), item.first->data(), item.first->size) == 0, "quant input changed");
    }
    y.write(name(out, index, "quant" + std::to_string(quant)));
    std::cout << "{\"kind\":\"quant\",\"case\":" << index << ",\"bits\":" << quant
              << ",\"words\":" << y.size / sizeof(float);
    print_receipt();
}

// Same deterministic unsigned coordinate fixture as the previous row-sum workload.
static unsigned hbm_value(std::uint32_t index) {
    std::uint32_t x = index + UINT32_C(0x9e3779b9);
    x = (x ^ (x >> 16)) * UINT32_C(0x7feb352d);
    x = (x ^ (x >> 15)) * UINT32_C(0x846ca68b);
    return ((x ^ (x >> 16)) & 127) + 1;
}

static void hbm_case(const fs::path &out, unsigned rows) {
    const unsigned elements = rows * 4096;
    Guarded x(elements * 4), y(rows * 4);
    arena = {nullptr, &x, &y};
    std::vector<std::uint32_t> exact(rows);
    for (unsigned i = 0; i < elements; ++i) {
        const unsigned value = hbm_value(i);
        x.floats()[i] = static_cast<float>(value);
        exact[i / 4096] += value;
    }
    using HbmKernel = void (*)(const float *, float *, unsigned);
    const std::array<std::pair<const char *, HbmKernel>, 3> kernels = {{
        {"cyclic", k2rt_v02_hbm_cyclic}, {"contig", k2rt_v02_hbm_contig}, {"chain", k2rt_v02_hbm_chain},
    }};
    for (unsigned arm = 0; arm < kernels.size(); ++arm) {
        const auto [label, run] = kernels[arm];
        std::memset(y.data(), 0xA5, y.size);
        reset_receipt();
        for (unsigned worker = 0; worker < 16; ++worker) {
            worker_geometry(worker);
            for (unsigned i = 0; i < rows / 256; ++i) {
                const unsigned g = arm == 1 ? worker * (rows / 256) + i : worker + 16 * i;
                for (unsigned row = g * 16; row < g * 16 + 16; ++row) {
                    expected.push_back({Port::input, row * 16384, 8192});
                    expected.push_back({Port::input, row * 16384 + 8192, 8192});
                }
                expected.push_back({Port::output, g * 64, 64});
            }
            run(x.floats(), y.floats(), rows);
            check(cursor == expected.size(), "missing HBM DMA");
        }
        verify_invalid_geometry([&] { run(x.floats(), y.floats(), rows); });
        for (unsigned bad : {0u, 4095u, 4097u, 32769u}) run(x.floats(), y.floats(), bad);
        x.verify_guards();
        y.verify_guards();
        for (unsigned row = 0; row < rows; ++row) {
            check(y.floats()[row] == static_cast<float>(exact[row]), "HBM output differs from exact integer oracle");
        }
        for (unsigned i = 0; i < elements; ++i) {
            check(x.floats()[i] == static_cast<float>(hbm_value(i)), "HBM input changed");
        }
        y.write(out / ("hbm-" + std::to_string(rows) + "-" + label + ".bin"));
        std::cout << "{\"kind\":\"hbm\",\"rows\":" << rows << ",\"variant\":\"" << label
                  << "\",\"words\":" << rows;
        print_receipt();
    }
}

int main(int argc, char **argv) try {
    check(argc == 3, "usage: host FIXTURES OUT");
    const fs::path fixtures(argv[1]), out(argv[2]);
    std::ifstream cases(fixtures / "cases.tsv");
    check(static_cast<bool>(cases), "missing fixture manifest");
    unsigned index, bits, rows, cols, batch, count = 0;
    while (cases >> index >> bits >> rows >> cols >> batch) {
        check(index == count && (bits == 4 || bits == 8) && valid_quant_shape(rows, cols, batch),
              "invalid fixture manifest");
        quant_case(fixtures, out, index, bits, rows, cols, batch);
        quant_case(fixtures, out, index, 0, rows, cols, batch);
        ++count;
    }
    check(cases.eof() && count == 8, "fixture count mismatch");
    for (unsigned hbm_rows : {4096u, 16384u, 32768u}) hbm_case(out, hbm_rows);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
