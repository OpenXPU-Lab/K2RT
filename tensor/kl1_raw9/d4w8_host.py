"""Build the mode 17 host from the sealed raw9 single-domain protocol."""

from pathlib import Path
import sys


def generate(source):
    raw = (source / "host.cpp").read_bytes()
    changes = ((b"return size_t{32} * k * (mode == 0 ? 2 : 1) / (mode == 19 ? 2 : 1);", b"return size_t{32} * k / 2;"),
               (b"return size_t(columns()) * k * (mode == 0 ? 2 : 1) / (mode >= 18 ? 2 : 1);", b"return size_t{32} * k;"),
               (b"(mode == 0 || mode == 16 || mode == 18 || mode == 19)", b"mode == 17"),
               (b"reload <= 1 && launches", b"reload == 0 && launches"),
               (b'"k2rt_raw9", true', b'"k2rt_raw9_d4w8", true'))
    for archived, adapted in changes:
        if raw.count(archived) != 1:
            raise ValueError("archived raw9 host contract changed")
        raw = raw.replace(archived, adapted, 1)
    return raw


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    target.write_bytes(generate(source))
