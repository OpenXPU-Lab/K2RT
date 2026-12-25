// SPDX-License-Identifier: Apache-2.0
// Host-only counterfactual. No backend initialization, Stack session or device calls.
#include "head.hpp"
#include <charconv>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using namespace stack_model;

B number(const char *text, B lo, B hi) {
    B value = 0;
    const char *end = text + std::strlen(text);
    auto parsed = std::from_chars(text, end, value);
    require(parsed.ec == std::errc{} && parsed.ptr == end && value >= lo && value <= hi &&
            std::to_string(value) == text, "argument range");
    return value;
}

B attest(int fd, const char *expected) {
    struct stat s{};
    int flags = ::fcntl(fd, F_GETFL);
    require(flags >= 0 && (flags & O_ACCMODE) == O_RDONLY && !::fstat(fd, &s) &&
            S_ISREG(s.st_mode) && s.st_size > 0 && B(s.st_size) <= (8ull << 30), "GGUF descriptor");
    std::ostringstream os;
    os << "[" << s.st_dev << "," << s.st_ino << "," << s.st_size << ","
       << s.st_mtim.tv_sec << "," << s.st_mtim.tv_nsec << ","
       << s.st_ctim.tv_sec << "," << s.st_ctim.tv_nsec << "]";
    require(os.str() == expected, "GGUF stamp");
    return B(s.st_size);
}

Floats take(U count) {
    Floats x(B(count)*width);
    require(bool(std::cin.read(reinterpret_cast<char *>(x.data()), count*row)), "hidden extent");
    for (float f : x) require(std::isfinite(f), "hidden finite");
    return x;
}

Floats cross(const unsigned char *weights, U vocab, U count) {
    for (B i = 209; i < B(vocab)*1680; i += 210)
        require((weights[i] & 0x7c) != 0x7c, "nonfinite Q6_K scale");
    Floats batch = take(count);
    const Floats a(batch.end()-width, batch.end());
    const Floats b = take(1);
    require(std::cin.peek() == std::char_traits<char>::eof() &&
            std::cin.eof() && !std::cin.bad(), "trailing input");
    ggml_cpu_init();
    Head original(weights, B(vocab)*1680, vocab, count);
    const Floats aa = original(batch, count);
    const Floats a1 = original(a, 1);
    std::copy(b.begin(), b.end(), batch.end()-width);
    const Floats ba = original(batch, count);
    const Floats b1 = original(b, 1);
    require(!std::memcmp(aa.data(), ba.data(), B(count-1)*vocab*sizeof(float)),
            "changing last input affected a prior row");
    Floats result;
    result.reserve(4*vocab);
    for (const auto *table : {&aa, &a1, &ba, &b1})
        result.insert(result.end(), table->end()-vocab, table->end());
    return result;
}

int run(int argc, char **argv) {
    require(argc == 6, "READ_ONLY_FD HEAD_OFFSET VOCAB LAST_WAVE_ROWS STAMP");
    for (const char *k : {"LD_PRELOAD","LD_AUDIT","GGML_CPU_TILED_MM","GGML_CPU_TILED_MM_FORCE"})
        require(!std::getenv(k), k);
    const int fd = int(number(argv[1], 3, std::numeric_limits<int>::max()));
    const B size = attest(fd, argv[5]);
    const B offset = number(argv[2], 24, size);
    const U vocab = U(number(argv[3], 2, 131072));
    const U count = U(number(argv[4], 2, 64));
    require(!(offset % 4) && B(vocab)*1680 <= size-offset, "head range");
    void *map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    require(map != MAP_FAILED, "model map");
    Floats out;
    try {
        require(!std::memcmp(map, "GGUF\3\0\0\0", 8), "GGUF v3");
        out = cross(static_cast<const unsigned char *>(map)+offset, vocab, count);
        attest(fd, argv[5]);
    } catch (...) {
        ::munmap(map, size);
        throw;
    }
    require(!::munmap(map, size), "model unmap");
    std::cout.write(reinterpret_cast<const char *>(out.data()), out.size()*sizeof(float));
    std::cout.flush();
    return std::cout ? 0 : 3;
}
} // namespace

int main(int argc, char **argv) try {
    return run(argc,argv);
} catch (const std::exception &e) {
    std::cerr << "head cross rejected " << e.what() << std::endl;
    return 2;
} catch (...) { return 3; }
