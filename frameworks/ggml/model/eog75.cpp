// SPDX-License-Identifier: Apache-2.0
// Offline only. The parent pins the four CPU libraries, model bytes and executable.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid CPU tokenizer, model, or output");
}
struct File {
    const int fd;
    File(const char *name, int flags) : fd(::open(name, flags|O_CLOEXEC|O_NOFOLLOW, 0600)) {
        require(fd >= 0);
    }
    File(const File &) = delete;
    ~File() { ::close(fd); }
};
struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};
bool stable(const struct stat &a, const struct stat &b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
           a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
           a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}
void silent(enum ggml_log_level, const char *, void *) {}
}

int main(int argc, char **argv) try {
    if (argc != 3) {
        std::fputs("usage: eog75 MODEL.gguf NEW_END.i32\n",stderr);
        return 2;
    }
    require(!std::getenv("LD_PRELOAD") && !std::getenv("LD_AUDIT") &&
            !std::getenv("GGML_BACKEND_PATH") && !std::getenv("LLAMA_TRACE"));
    const File src(argv[1],O_RDONLY|O_NONBLOCK);
    struct stat before{}, after{}, path{};
    require(!::fstat(src.fd,&before) && S_ISREG(before.st_mode) && before.st_size > 0 &&
            before.st_size <= (INT64_C(8)<<30));
    const auto bound = std::string("/proc/self/fd/") + std::to_string(src.fd);
    llama_log_set(silent,nullptr);
    const Backend backend;
    require(ggml_backend_dev_count() == 1 &&
            ggml_backend_dev_type(ggml_backend_dev_get(0)) == GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t no_devices[] = {nullptr};
    auto p = llama_model_default_params();
    p.vocab_only = true;
    p.n_gpu_layers = 0;
    p.devices = no_devices;
    p.no_alloc = true;
    p.use_extra_bufts = false;
    require(!p.kv_overrides);
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(
        llama_model_load_from_file(bound.c_str(),p),llama_model_free);
    require(bool(m));
    const auto *v = llama_model_get_vocab(m.get());
    require(v);
    const int32_t n = llama_vocab_n_tokens(v);
    require(n >= 2 && n <= 131072);
    std::vector<uint8_t> out;
    int32_t eos = llama_vocab_eos(v);
    require(eos >= 0 && eos < n && llama_vocab_is_eog(v,eos));
    for (int32_t i = 0; i < n; ++i) {
        if (!llama_vocab_is_eog(v,i)) continue;
        for (unsigned b = 0; b < 4; ++b) out.push_back(uint8_t(uint32_t(i) >> (8*b)));
        require(out.size() <= 256);
    }
    m.reset();
    require(!out.empty() && !::fstat(src.fd,&after) && !::lstat(argv[1],&path) &&
            stable(before,after) && stable(before,path) && S_ISREG(path.st_mode));
    const File dst(argv[2],O_WRONLY|O_CREAT|O_EXCL);
    require(::write(dst.fd,out.data(),out.size()) == static_cast<ssize_t>(out.size()) &&
            !::fsync(dst.fd));
    std::printf("{\"vocab\":%d,\"eog_count\":%zu,\"eos_included\":true}\n",n,out.size()/4);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"eog75: %s\n",e.what());
    return 1;
}
