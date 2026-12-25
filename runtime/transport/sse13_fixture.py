# SPDX-License-Identifier: Apache-2.0
"""Generate the resident-worker control with independent host preparation."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path


def replace_once(data, old, new):
    if data.count(old) != 1:
        raise ValueError(f'unexpected reviewed source at {old!r}')
    return data.replace(old, new)


def prepare_checksum():
    result = 14695981039346656037
    for i in range(65536):
        result = ((result ^ ((i * 17 + i // 251 + 3) & 255)) * 1099511628211) % (1 << 64)
    return result


def worker(source):
    source = replace_once(source, '#include <string>\n', '#include <string>\n#include <time.h>\n')
    source = replace_once(source, 'struct TransferCall {', r'''
struct Preparation13 {
    uint64_t begin, end, cpu_ns, checksum;
};

uint64_t preparation_cpu13() {
    timespec value{};
    check(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0, "host preparation CPU clock");
    return uint64_t(value.tv_sec)*UINT64_C(1000000000) + uint64_t(value.tv_nsec);
}

Preparation13 prepare13(const volatile unsigned char *input, size_t size) {
    const uint64_t begin = stamp(), cpu = preparation_cpu13();
    uint64_t checksum = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) checksum = (checksum ^ input[i])*UINT64_C(1099511628211);
    const uint64_t elapsed_cpu = preparation_cpu13()-cpu;
    return {begin, stamp(), elapsed_cpu, checksum};
}

struct TransferCall {''')
    source = replace_once(source, '    std::mutex mutex;\n', '''    std::array<unsigned char,65536> independent_input{};
    for (size_t i = 0; i < independent_input.size(); ++i) independent_input[i] = (i*17 + i/251 + 3) & 255;

    std::mutex mutex;
''')
    old = '''        changed.notify_all();
        changed.wait(lock, [&] { return finished == lanes.size(); });
        const auto returned = stamp();
        lock.unlock();'''
    source = replace_once(source, old, '''        changed.notify_all();
        const bool overlap = (round%4 == 1 || round%4 == 2) != (shape.flow == "10");
        Preparation13 preparation{};
        if (overlap) {
            lock.unlock();
            preparation = prepare13(independent_input.data(), independent_input.size());
            lock.lock();
        }
        changed.wait(lock, [&] { return finished == lanes.size(); });
        const auto returned = stamp();
        lock.unlock();
        if (!overlap) preparation = prepare13(independent_input.data(), independent_input.size());''')
    old = r'''",\"last_ns\":%" PRIu64 ",\"joined_ns\":%" PRIu64 "}\n",
                    static_cast<long>(getpid()), shape.generation, round, dispatch, first, last, returned);'''
    new = r'''",\"last_ns\":%" PRIu64 ",\"joined_ns\":%" PRIu64
                    ",\"overlap13\":%u,\"prepare_begin_ns\":%" PRIu64 ",\"prepare_end_ns\":%" PRIu64
                    ",\"prepare_cpu_ns\":%" PRIu64 ",\"prepare_checksum\":%" PRIu64 "}\n",
                    static_cast<long>(getpid()), shape.generation, round, dispatch, first, last, returned,
                    unsigned(overlap), preparation.begin, preparation.end, preparation.cpu_ns, preparation.checksum);'''
    return replace_once(source, old, new)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("latency10.cpp"))
    args = parser.parse_args()
    result = worker(args.source.read_text(encoding="utf-8")).encode()
    with args.output.open("xb") as stream:
        stream.write(result)
    print(sha256(result).hexdigest())
