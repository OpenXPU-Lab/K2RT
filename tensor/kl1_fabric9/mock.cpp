// CPU-only XRE replacement. No device files are opened.
#include <xpu/runtime.h>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

namespace {
struct Buffer { uint64_t size; int pd; };
std::map<uintptr_t, Buffer> buffers;
std::mutex accounting;
std::array<std::mutex, 2> source_engine;
thread_local int active_pd = -1;

bool fault(const char *word) {
    const char *choice = std::getenv("FABRIC9_MOCK_FAULT");
    return choice && !std::strcmp(choice, word);
}

void view(const void *ptr, uint64_t size, int pd, bool peer = false) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    const std::lock_guard<std::mutex> lock(accounting);
    auto hit = buffers.upper_bound(address);
    assert(hit != buffers.begin());
    --hit;
    const auto [base, buffer] = *hit;
    assert(buffer.pd == pd && address >= base && address+size <= base+buffer.size);
    if (peer) assert(address == base+4096 && address+size == base+buffer.size-4096);
}
}

int xpu_device_count(int *count) { std::fputs("mock XRE entered\n", stderr); *count = 2; return 0; }
int xpu_set_device(int pd) { assert(pd >= 0 && pd < 2); active_pd = pd; return 0; }
int xpu_current_device(int *pd) { *pd = active_pd; return 0; }
int xpu_device_get_attr(uint64_t *value, XPUDeviceAttr attr, int pd) {
    assert(pd >= 0 && pd < 2);
    *value = attr == XPUATTR_PCI_ADDRESS ? 0x100 : 0;
    return 0;
}
int xpu_malloc(void **out, uint64_t size, XPUMemoryKind kind) {
    assert(active_pd >= 0 && kind == XPU_MEM_MAIN);
    if (posix_memalign(out, 4096, size)) return -12;
    const std::lock_guard<std::mutex> lock(accounting);
    assert(buffers.emplace(reinterpret_cast<uintptr_t>(*out), Buffer{size, active_pd}).second);
    return 0;
}
int xpu_free(void *buffer) {
    view(buffer, 1, active_pd);
    const std::lock_guard<std::mutex> lock(accounting);
    assert(buffers.erase(reinterpret_cast<uintptr_t>(buffer)) == 1);
    std::free(buffer);
    std::fputs("mock free\n", stderr);
    return 0;
}
int xpu_memcpy(void *dst, const void *src, uint64_t size, XPUMemcpyKind kind) {
    if (kind == XPU_HOST_TO_DEVICE) view(dst, size, active_pd);
    else { assert(kind == XPU_DEVICE_TO_HOST); view(src, size, active_pd); }
    std::memcpy(dst, src, size);
    return 0;
}
int xpu_wait(XPUStream stream) { assert(active_pd >= 0 && !stream); return 0; }

int xpu_memcpy_peer(int dp, void *dst, int sp, const void *src, uint64_t bytes) {
    assert(active_pd == sp && dp == 1-sp && bytes && bytes % 4096 == 0);
    view(src, bytes, sp, true);
    view(dst, bytes, dp, true);
    const std::lock_guard<std::mutex> lock(source_engine[sp]);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (fault("peer_sdk")) return -91;
    std::memcpy(dst, src, bytes);
    if (fault("guard")) static_cast<unsigned char *>(dst)[-1] ^= 1;
    if (fault("source")) static_cast<unsigned char *>(const_cast<void *>(src))[0] ^= 1;
    return 0;
}
