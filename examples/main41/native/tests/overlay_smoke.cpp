#include "../src/resident.cpp"

#include <array>
#include <cassert>

struct k2rt_v04_session {
    Bytes uploaded;
};

extern "C" k2rt_status k2rt_v04_open(const k2rt_v04_grant*, size_t, k2rt_v04_session**) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_alloc(k2rt_v04_session*, uint32_t, uint64_t, uint64_t*) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_probe_aperture(k2rt_v04_session*, uint32_t, uint64_t, uint64_t, uint64_t*) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_bind(k2rt_v04_session*, uint32_t, const k2rt_v04_image*, const void*, size_t, uint64_t*) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_bind_sd(k2rt_v04_session*, uint32_t, const k2rt_v04_image*, const void*, size_t, uint64_t*) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session*, uint32_t, uint64_t, uint64_t, void*, uint64_t) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session*, k2rt_v04_report*) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_close(k2rt_v04_session**) {
    return K2RT_BACKEND;
}
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session* s, uint32_t pd, uint64_t id, uint64_t offset,
                                         const void* data, uint64_t bytes) {
    assert(!pd && id == 1 && offset == s->uploaded.size() && bytes <= IO_CHUNK);
    const auto* start = static_cast<const uint8_t*>(data);
    s->uploaded.insert(s->uploaded.end(), start, start + bytes);
    return K2RT_OK;
}
DispatchStatus main41::dispatch(k2rt_v04_session*, uint32_t, const Kernels&, const Views&, const Experts&,
                                const float*, const float*, float*, DispatchReport&) noexcept {
    return DispatchStatus::invalid;
}

namespace {

void write_file(const std::string& name, const Bytes& contents) {
    std::ofstream out(name, std::ios::binary);
    assert(out.write(reinterpret_cast<const char*>(contents.data()), contents.size()));
}

void manifest(const std::string& name, const std::string& source, const std::string& backing,
              uint64_t local = 4096, uint64_t mtime_adjust = 0) {
    const auto info = k2rt41_cache::File(source).info();
    std::ofstream out(name);
    assert(out << source << '\n' << info.st_size << ' ' << (k2rt41_cache::modification_ns(info) + mtime_adjust) << ' '
               << info.st_dev << ' ' << info.st_ino << '\n' << backing << ' ' << local << " 0 4096\n");
}

template<class Fn> bool rejects(Fn fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

}  // namespace

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string tmp = argv[1];
    const auto source = tmp + "/model";
    const auto backing = tmp + "/cache file";
    const auto spec = tmp + "/overlay";
    const Bytes original(8192, 0x53), cached_bytes(8192, 0x9c);
    write_file(source, original);
    write_file(backing, cached_bytes);
    manifest(spec, source, backing);
    assert(setenv("K2RT41_CACHE", spec.c_str(), 1) == 0);
    const auto cached = cache_plan(source);
    assert(cached.extents.size() == 1 && cached.extents[0].local == 4096);

    Owner owner;
    k2rt_v04_session session;
    owner.s = &session;
    owner.pools[0] = {1, 256, 8192, 0};
    std::ifstream stream(source, std::ios::binary);
    Bytes buffer(IO_CHUNK);
    const auto cache_sha = digest(cached_bytes.data(), 2000);
    const auto source_sha = digest(original.data(), 2000);
    assert(owner.load_other_cached(stream, buffer, {1199, 2000, 0, 0, cache_sha.c_str()}, cached) == 2000);
    assert(session.uploaded == Bytes(2000, 0x9c));
    assert(owner.load_other_cached(stream, buffer, {3099, 2000, 0, 2000, source_sha.c_str()}, cached) == 0);
    assert(Bytes(session.uploaded.begin() + 2000, session.uploaded.end()) == Bytes(2000, 0x53));
    assert(owner.setup_h2d[0] == 4000);

    assert(unsetenv("K2RT41_CACHE") == 0 && cache_plan(source).extents.empty());
    assert(setenv("K2RT41_CACHE", spec.c_str(), 1) == 0 && rejects([&] { cache_plan(backing); }));
    manifest(spec, source, backing, 4096, 1);
    assert(rejects([&] { cache_plan(source); }));

    const plan::Weight whole{1199, 2000, 0, 4000, cache_sha.c_str()};
    manifest(spec, source, backing, 8192);
    assert(rejects([&] { owner.load_other_cached(stream, buffer, whole, cache_plan(source)); }));
    manifest(spec, source, source, 0);
    assert(rejects([&] { owner.load_other_cached(stream, buffer, whole, cache_plan(source)); }));
    assert(session.uploaded.size() == 4000);

    manifest(spec, source, backing);
    write_file(backing, original);
    assert(rejects([&] { owner.load_other_cached(stream, buffer, whole, cache_plan(source)); }));
    assert(!owner.ready && session.uploaded.size() == 6000);
}
