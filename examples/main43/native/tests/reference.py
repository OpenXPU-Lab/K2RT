# SPDX-License-Identifier: Apache-2.0 AND MIT
"""Generate the WSD reference fixtures without model files. See GGML-LICENSE for grid.hex."""
import hashlib
import struct
from pathlib import Path

grid = bytes.fromhex(Path(__file__).with_name("grid.hex").read_text())
assert hashlib.sha256(grid).hexdigest() == "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"
Path("grid").write_bytes(grid)
Path("odd").write_bytes(struct.pack("<16e", *range(1, 32, 2)))
with Path("scales").open("xb") as out:
    for bits in range(65536):
        if bits & 32767 <= 0x53ff:
            value, = struct.unpack("<e", struct.pack("<H", bits))
            out.write(struct.pack("<He", bits, value * 1024))
