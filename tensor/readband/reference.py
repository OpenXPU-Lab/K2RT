"""Offline Python reference for the fixed device transfer and reduction cases."""
import hashlib
import json
import struct
from functools import lru_cache

ROWS = {"small": 32, "medium": 1024, "large": 4096}
COLS = 4096


def value(index):
    x = (index + 0x9e3779b9) & 0xffffffff
    x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return ((x ^ (x >> 16)) & 127) + 1


@lru_cache(maxsize=3)
def reference(profile):
    expected = bytearray()
    for row in range(ROWS[profile]):
        total = sum(map(value, range(row * COLS, (row + 1) * COLS)))
        expected.extend(struct.pack("<f", total))
    return bytes(expected) * (1 if profile == "small" else 6)


if __name__ == "__main__":
    for profile in ROWS:
        payload = reference(profile)
        print(json.dumps(dict(profile=profile, bytes=len(payload),
                              sha256=hashlib.sha256(payload).hexdigest())))
