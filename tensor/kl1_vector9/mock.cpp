// Offline only. The launch queue reuses the actual kernel source as C++.
#include "mock.hpp"
#include <xpu/runtime.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string_view>
#include <vector>

unsigned mock_cluster = 0, mock_core = 0;
uint64_t mock_loads = 0, mock_stores = 0, mock_vectors = 0;
uint64_t mock_overlap = 0;
const void *mock_dma_source = nullptr;
void *mock_dma_target = nullptr;
size_t mock_dma_size = 0;
uintptr_t mock_high = 0;

#define MOCK_KERNEL(word, name) \
extern "C" void k2rt_vec9_##name(const word *, const word *, word *, unsigned, unsigned, unsigned, unsigned)
MOCK_KERNEL(unsigned, copy);
MOCK_KERNEL(float, fdep);
MOCK_KERNEL(float, fpar);
MOCK_KERNEL(int, xdep);
MOCK_KERNEL(int, xpar);
MOCK_KERNEL(float, mix);
MOCK_KERNEL(float, pseq);
MOCK_KERNEL(float, pasync);
#undef MOCK_KERNEL

namespace {
struct Launch {
    std::array<uint64_t, 3> views;
    std::array<uint32_t, 4> settings;
};
int selected = -1, stream_id = 0;
bool configured = false;
size_t offset = 0;
std::string_view registered;
std::array<unsigned char, 40> args{};
std::vector<Launch> pending;
std::map<uintptr_t, size_t> live;

bool fault(const char *name) {
    const char *selected_fault = std::getenv("VECTOR9_MOCK_FAULT");
    return selected_fault && !std::strcmp(name, selected_fault);
}

template<typename Word, typename Fn>
void go(Fn fn, const Launch &launch) {
    auto at = [&](unsigned i) { return reinterpret_cast<Word *>(launch.views[i]); };
    fn(at(0), at(1), at(2), launch.settings[0], launch.settings[1], launch.settings[2], launch.settings[3]);
}
}  // namespace

void check_global(const void *pointer, size_t bytes) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    auto match = live.upper_bound(address);
    assert(match != live.begin());
    --match;
    const auto [base, span] = *match;
    assert(address >= base + 256 && address + bytes <= base + span - 256);
}

int xpu_device_count(int *count) { *count = 2; return 0; }
int xpu_set_device(int pd) { selected = pd; return 0; }
int xpu_current_device(int *pd) { *pd = selected; return 0; }
int xpu_device_get_attr(uint64_t *value, XPUDeviceAttr kind, int pd) {
    assert(pd == selected);
    *value = kind == XPUATTR_PCI_ADDRESS ? 0x100 : 0;
    return 0;
}

int xpu_stream_create(XPUStream *stream) { *stream = &stream_id; return 0; }
int xpu_stream_destroy(XPUStream stream) {
    assert(stream == &stream_id && pending.empty());
    std::fprintf(stderr, "mock totals %llu %llu %llu %llu\n", static_cast<unsigned long long>(mock_loads),
                 static_cast<unsigned long long>(mock_stores), static_cast<unsigned long long>(mock_vectors),
                 static_cast<unsigned long long>(mock_overlap));
    return 0;
}

int xpu_malloc(void **memory, uint64_t bytes, XPUMemoryKind kind) {
    assert(kind == XPU_MEM_MAIN);
    *memory = std::aligned_alloc(64, (bytes + 63) & ~uint64_t{63});
    if (!*memory) return -20;
    live.emplace(reinterpret_cast<uintptr_t>(*memory), bytes);
    return 0;
}

int xpu_free(void *memory) {
    assert(pending.empty() && live.erase(reinterpret_cast<uintptr_t>(memory)) == 1);
    std::free(memory);
    std::fputs("mock free\n", stderr);
    return 0;
}

int xpu_memcpy(void *destination, const void *source, uint64_t bytes, XPUMemcpyKind kind) {
    assert(pending.empty() && (kind == XPU_HOST_TO_DEVICE || kind == XPU_DEVICE_TO_HOST));
    if (fault("copy") && kind == XPU_DEVICE_TO_HOST) return -21;
    std::memcpy(destination, source, bytes);
    return 0;
}

int xpu_create_cl_func(XPUFunc *out, uint64_t code, uint32_t bytes, uint32_t pc, uint32_t words,
                       uint64_t hash, const char *name, bool device) {
    assert(code % 64 == 0 && bytes && bytes % 64 == 0 && !pc && words == 10 && !hash && device);
    registered = name;
    *out = &registered;
    return 0;
}

int xpu_launch_config(int clusters, int cores, XPUStream stream) {
    assert(clusters == 4 && cores == 16 && stream == &stream_id && !configured);
    offset = 0;
    configured = true;
    return 0;
}

int xpu_launch_argument_set(const void *arg, size_t bytes, size_t start) {
    assert(configured && start == offset && start + bytes <= args.size() && bytes == (start < 24 ? 8u : 4u));
    std::memcpy(args.data() + start, arg, bytes);
    offset += bytes;
    return 0;
}

int xpu_launch_async(XPUFunc function) {
    assert(function == &registered && configured && offset == args.size());
    Launch launch{};
    std::memcpy(launch.views.data(), args.data(), 24);
    std::memcpy(launch.settings.data(), args.data() + 24, 16);
    pending.push_back(launch);
    configured = false;
    return fault("launch") ? -22 : 0;
}

int xpu_wait(XPUStream stream) {
    if (!stream) return 0;
    assert(stream == &stream_id && !pending.empty());
    if (fault("wait")) return -23;
    const char *pipe = std::getenv("VECTOR9_MOCK_PIPE");
    for (const auto &cmd : pending) {
        for (mock_cluster = 0; mock_cluster < 4; ++mock_cluster) for (mock_core = 0; mock_core < 16; ++mock_core) {
            if (registered == "k2rt_vec9_copy") go<unsigned>(k2rt_vec9_copy, cmd);
            else if (registered == "k2rt_vec9_fdep") go<float>(k2rt_vec9_fdep, cmd);
            else if (registered == "k2rt_vec9_fpar") {
                auto fn = k2rt_vec9_fpar;
                if (pipe && !std::strcmp(pipe, "pseq")) fn = k2rt_vec9_pseq;
                if (pipe && !std::strcmp(pipe, "pasync")) fn = k2rt_vec9_pasync;
                go<float>(fn, cmd);
            }
            else if (registered == "k2rt_vec9_xdep") go<int>(k2rt_vec9_xdep, cmd);
            else if (registered == "k2rt_vec9_xpar") go<int>(k2rt_vec9_xpar, cmd);
            else if (registered == "k2rt_vec9_mix") go<float>(k2rt_vec9_mix, cmd);
            else assert(false);
            assert(!mock_dma_size);
        }
        if (fault("guard")) *reinterpret_cast<unsigned char *>(cmd.views[2] - 1) ^= 1;
        if (fault("output")) *reinterpret_cast<unsigned char *>(cmd.views[2]) ^= 1;
    }
    pending.clear();
    return 0;
}
