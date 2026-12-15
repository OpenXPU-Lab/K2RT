#pragma once

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <limits.h>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace k2rt41_cache {

constexpr uint64_t page = 4096;

inline void require(bool condition, const char * reason) {
    if (!condition) {
        throw std::runtime_error(std::string("K2RT41_CACHE: ") + reason);
    }
}

[[noreturn]] inline void io_failure(const char * operation, const std::string & path) {
    const int error = errno;
    throw std::runtime_error(std::string("K2RT41_CACHE: ") + operation + " " + path + ": " + std::strerror(error));
}

inline void absolute(std::string_view path) {
    require(path.size() > 1 && path.front() == '/' && path.find('\0') == std::string_view::npos,
            "expected a nonempty absolute file path");
}

class File {
    int fd_;
    struct stat info_{};

public:
    explicit File(const std::string & path) : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)) {
        if (fd_ < 0) {
            io_failure("open", path);
        }
        if (::fstat(fd_, &info_) != 0) {
            const int error = errno;
            ::close(fd_);
            errno = error;
            io_failure("fstat", path);
        }
        if (!S_ISREG(info_.st_mode) || info_.st_size < 0) {
            ::close(fd_);
            require(false, "expected a regular file");
        }
    }
    ~File() { ::close(fd_); }
    File(const File &) = delete;
    File & operator=(const File &) = delete;
    int fd() const { return fd_; }
    const struct stat & info() const { return info_; }
};

inline std::string read_specification(const std::string & path) {
    const File file(path);
    std::string contents(static_cast<size_t>(file.info().st_size), '\0');
    size_t offset = 0;
    while (offset < contents.size()) {
        const auto count = ::read(file.fd(), contents.data() + offset, contents.size() - offset);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count < 0) {
            io_failure("read", path);
        }
        require(count > 0, "manifest truncated while reading");
        offset += static_cast<size_t>(count);
    }
    char tail;
    ssize_t count;
    do {
        count = ::read(file.fd(), &tail, 1);
    } while (count < 0 && errno == EINTR);
    if (count < 0) {
        io_failure("read", path);
    }
    require(count == 0 && contents.find('\0') == std::string::npos, "manifest changed or contains NUL");
    return contents;
}

inline uint64_t decimal(std::string_view field) {
    uint64_t value = 0;
    const auto result = std::from_chars(field.data(), field.data() + field.size(), value, 10);
    require(!field.empty() && result.ec == std::errc() && result.ptr == field.data() + field.size(),
            "invalid unsigned decimal field");
    return value;
}

inline uint64_t modification_ns(const struct stat & info) {
    constexpr uint64_t ns = 1000000000;
    require(info.st_mtim.tv_sec >= 0 && info.st_mtim.tv_nsec >= 0 &&
            static_cast<uint64_t>(info.st_mtim.tv_nsec) < ns, "invalid source modification time");
    const auto seconds = static_cast<uint64_t>(info.st_mtim.tv_sec);
    const auto fraction = static_cast<uint64_t>(info.st_mtim.tv_nsec);
    require(seconds <= (std::numeric_limits<uint64_t>::max() - fraction) / ns,
            "source modification time overflow");
    return seconds * ns + fraction;
}

struct Extent {
    std::string path;
    uint64_t local;
    uint64_t original;
    uint64_t length;
};

struct Plan {
    std::string source;
    uint64_t size = 0;
    uint64_t mtime = 0;
    uint64_t device = 0;
    uint64_t inode = 0;
    std::vector<Extent> extents;

    void check_source(const struct stat & info) const {
        require(S_ISREG(info.st_mode) && info.st_size >= 0 &&
                size == static_cast<uint64_t>(info.st_size) && mtime == modification_ns(info) &&
                device == static_cast<uint64_t>(info.st_dev) && inode == static_cast<uint64_t>(info.st_ino),
                "original file identity does not match manifest");
    }
};

inline std::string_view pop_field(std::string_view & text) {
    const auto end = text.find_last_not_of(" \t");
    require(end != std::string_view::npos, "missing extent field");
    text = text.substr(0, end + 1);
    const auto begin = text.find_last_of(" \t");
    require(begin != std::string_view::npos, "missing extent path or field");
    auto value = text.substr(begin + 1);
    const auto old_end = text.substr(0, begin).find_last_not_of(" \t");
    require(old_end != std::string_view::npos, "missing extent path");
    text = text.substr(0, old_end + 1);
    return value;
}

inline Plan parse(const std::string & path) {
    absolute(path);
    std::istringstream input(read_specification(path));
    Plan plan;
    std::string line;
    require(bool(std::getline(input, plan.source)) && bool(std::getline(input, line)),
            "manifest must contain source and identity lines");
    absolute(plan.source);
    std::istringstream identity(line);
    std::string size, mtime, device, inode, extra;
    require(bool(identity >> size >> mtime >> device >> inode) && !(identity >> extra),
            "expected size mtime_ns dev ino");
    plan.size = decimal(size);
    plan.mtime = decimal(mtime);
    plan.device = decimal(device);
    plan.inode = decimal(inode);
    plan.check_source(File(plan.source).info());

    while (std::getline(input, line)) {
        std::string_view path_field(line);
        const uint64_t length = decimal(pop_field(path_field));
        const uint64_t original = decimal(pop_field(path_field));
        const uint64_t local = decimal(pop_field(path_field));
        absolute(path_field);
        require(length != 0 && length % page == 0 && original % page == 0 && local % page == 0,
                "extent length and offsets must align to 4096 bytes");
        require(original <= plan.size && length <= plan.size - original, "extent beyond original file");
        plan.extents.push_back({std::string(path_field), local, original, length});
    }
    require(input.eof(), "cannot read extent lines");
    std::sort(plan.extents.begin(), plan.extents.end(), [](const Extent & a, const Extent & b) {
        return a.original < b.original;
    });
    uint64_t end = 0;
    for (const auto & extent : plan.extents) {
        require(extent.original >= end, "original extents overlap");
        end = extent.original + extent.length;
    }
    return plan;
}

inline std::string fd_path(int fd) {
    const std::string link = "/proc/self/fd/" + std::to_string(fd);
    char resolved[PATH_MAX];
    const auto length = ::readlink(link.c_str(), resolved, sizeof(resolved));
    if (length < 0) {
        io_failure("readlink", link);
    }
    require(static_cast<size_t>(length) < sizeof(resolved), "original pathname too long");
    return std::string(resolved, static_cast<size_t>(length));
}

struct Applied {
    bool matched = false;
    size_t extents = 0;
    uint64_t bytes = 0;
};

inline Applied apply(int source_fd, void * address, size_t size) {
    static const Plan plan = [] {
        const char * path = std::getenv("K2RT41_CACHE");
        return path ? parse(path) : Plan{};
    }();
    if (plan.source.empty()) {
        return {};
    }
    struct stat source_info {};
    if (::fstat(source_fd, &source_info) != 0) {
        io_failure("fstat", "mapped source");
    }
    // Identify the main shard by its planned path. Other mappings, including PLE,
    // retain their normal lazy advice; a replaced main shard must fail identity.
    const auto actual_path = fd_path(source_fd);
    if (actual_path != plan.source) {
        require(static_cast<uint64_t>(source_info.st_dev) != plan.device ||
                static_cast<uint64_t>(source_info.st_ino) != plan.inode,
                "original file path differs from manifest; use its canonical absolute path");
        return {};
    }
    plan.check_source(source_info);
    require(size == plan.size && ::sysconf(_SC_PAGESIZE) == static_cast<long>(page) &&
            reinterpret_cast<uintptr_t>(address) % page == 0, "unexpected mapping size or alignment");

    // Keep every validated descriptor open until the last replacement is mapped.
    std::map<std::string, File> files;
    for (const auto & extent : plan.extents) {
        const auto & info = files.try_emplace(extent.path, extent.path).first->second.info();
        require(info.st_dev != source_info.st_dev || info.st_ino != source_info.st_ino,
                "cache extent points to the original file");
        const auto backing = static_cast<uint64_t>(info.st_size);
        require(extent.local <= backing && extent.length <= backing - extent.local, "extent beyond cache file");
    }
    Applied applied{true, 0, 0};
    for (const auto & extent : plan.extents) {
        auto * target = static_cast<char *>(address) + extent.original;
        const auto fd = files.at(extent.path).fd();
        const auto result = ::mmap(target, extent.length, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd, extent.local);
        if (result == MAP_FAILED) {
            io_failure("mmap cache extent", extent.path);
        }
        require(result == target, "mmap did not return the owned target address");
        ++applied.extents;
        applied.bytes += extent.length;
    }
    return applied;
}

} // namespace k2rt41_cache
