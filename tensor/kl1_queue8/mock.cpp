// CPU-only XRE substitute. Work runs only when its explicit stream is waited.
#include <xpu/runtime.h>

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
struct Task { std::array<uint64_t, 3> address; uint32_t words; };
struct Stream { std::vector<Task> pending; bool active = false; };
Stream streams[2];
Stream *selected = nullptr;
int device = -1, pending = 0, command = 0, live = 0, function;
Task task{};

bool fault(const char *name) {
    const char *mode = std::getenv("K2RT_QUEUE8_MOCK_FAULT");
    return mode && !std::strcmp(mode, name);
}
}  // namespace

int xpu_device_count(int *out) { *out = 2; return 0; }
int xpu_set_device(int pd) { device = pd; return 0; }
int xpu_current_device(int *out) { *out = device; return 0; }
int xpu_device_get_attr(uint64_t *out, XPUDeviceAttr which, int pd) {
    assert(pd == device);
    *out = which == XPUATTR_PCI_ADDRESS ? 0x100 : 0;
    return 0;
}

int xpu_stream_create(XPUStream *out) {
    for (auto &stream : streams) if (!stream.active) {
        stream.active = true;
        *out = &stream;
        return 0;
    }
    return -10;
}

int xpu_stream_destroy(XPUStream handle) {
    auto *stream = static_cast<Stream *>(handle);
    assert(stream->active && stream->pending.empty());
    stream->active = false;
    std::fputs("mock stream destroy\n", stderr);
    return 0;
}

int xpu_malloc(void **out, uint64_t bytes, XPUMemoryKind kind) {
    assert(kind == XPU_MEM_MAIN);
    *out = std::aligned_alloc(64, (bytes + 63) & ~uint64_t{63});
    if (*out) ++live;
    return *out ? 0 : -11;
}

int xpu_free(void *p) {
    assert(live > 0 && !pending);
    --live;
    std::free(p);
    std::fputs("mock free\n", stderr);
    return 0;
}

int xpu_memcpy(void *dst, const void *src, uint64_t bytes, XPUMemcpyKind kind) {
    assert(!pending && (kind == XPU_HOST_TO_DEVICE || kind == XPU_DEVICE_TO_HOST));
    if (fault("copy") && kind == XPU_DEVICE_TO_HOST) return -12;
    std::memcpy(dst, src, bytes);
    if (fault("guard") && kind == XPU_DEVICE_TO_HOST && bytes > 320)
        *static_cast<unsigned char *>(dst) ^= 1;
    return 0;
}

int xpu_create_cl_func(XPUFunc *out, uint64_t address, uint32_t len, uint32_t pc, uint32_t words,
                       uint64_t lookup, const char *entry, bool use_memory) {
    assert(address % 64 == 0 && len == 308 && pc == 0 && words == 7 && !lookup && use_memory &&
           !std::strcmp(entry, "k2rt_u32_tile"));
    *out = &function;
    return 0;
}

int xpu_launch_config(int clusters, int cores, XPUStream stream) {
    assert(!selected && clusters == 4 && cores == 16 && stream);
    selected = static_cast<Stream *>(stream);
    assert(selected->active);
    command = 0;
    return 0;
}

int xpu_launch_argument_set(const void *data, size_t bytes, size_t offset) {
    assert(selected && offset == 8u * command && command >= 0 && command < 4);
    if (command == 3) {
        assert(bytes == 4);
        std::memcpy(&task.words, data, bytes);
    } else {
        assert(bytes == 8);
        std::memcpy(&task.address[command], data, bytes);
    }
    ++command;
    return 0;
}

int xpu_launch_async(XPUFunc func) {
    assert(selected && func == &function && command == 4 && task.words == 117);
    selected->pending.push_back(task);
    ++pending;
    selected = nullptr;
    return fault("launch") ? -13 : 0;
}

int xpu_wait(XPUStream handle) {
    if (!handle) return 0;
    auto *stream = static_cast<Stream *>(handle);
    assert(stream->active);
    if (fault("wait")) return -14;
    for (const auto &t : stream->pending) {
        const auto *a = reinterpret_cast<const uint32_t *>(t.address[0]);
        const auto *b = reinterpret_cast<const uint32_t *>(t.address[1]);
        auto *out = reinterpret_cast<uint32_t *>(t.address[2]);
        for (uint32_t i = 0; i < t.words; ++i) out[i] = a[i] + b[i];
        --pending;
    }
    stream->pending.clear();
    return 0;
}
