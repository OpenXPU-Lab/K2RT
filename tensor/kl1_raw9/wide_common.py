"""Generate the wide host ABI guard with the archived raw9 helpers."""

from pathlib import Path
import sys


def generate(source):
    archival = (source / "host.cpp").read_bytes()
    markers = (b"\nstruct Shape {", b"\nstd::vector<uint8_t> load(", b"\nint main(")
    if any(archival.count(marker) != 1 for marker in markers):
        raise ValueError("unique archived host boundaries required")
    start, end, stop = (archival.index(marker) for marker in markers)
    if not 0 < start < end < stop:
        raise ValueError("archived host contract order")
    shape = (source / "wide_shape.inc").read_bytes()
    return archival[:start] + b"\n" + shape + archival[end:stop] + b"\n"


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    destination.write_bytes(generate(source))
