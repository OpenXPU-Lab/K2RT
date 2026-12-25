from pathlib import Path
import hashlib
import sys

out = Path(sys.argv[1])
images = [(out / f"q{i}.bin").read_bytes() for i in (1, 2)]
if images[0] == images[1]:
    raise ValueError("aliased images")
with (out / "qimages.h").open("w", encoding="ascii") as f:
    for i, data in enumerate(images, 1):
        if not 0 < len(data) <= 16384 or len(data) % 4:
            raise ValueError("bad KERNEL size")
        print(f"q{i}", len(data), hashlib.sha256(data).hexdigest())
        f.write(f"static const unsigned char q{i}_image[] = {{\n")
        for j in range(0, len(data), 16):
            f.write(", ".join(f"0x{b:02x}" for b in data[j:j+16]) + ",\n")
        f.write("};\n")
