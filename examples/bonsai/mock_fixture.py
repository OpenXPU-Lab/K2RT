"""Private CPU fixture. Alter only test identity pins, never the hardware executable."""
from hashlib import sha256
from pathlib import Path
import sys

sample, model, folder = map(Path, sys.argv[1:])
tile = sample.read_bytes()
header = bytes(11120992)
h = sha256()
with model.open("xb") as f:
    f.truncate(5993834848)
    f.seek(605245792)
    for i in range(544):
        w = bytearray(tile)
        w[0] ^= i & 255
        w[1] ^= i >> 8
        f.write(w)
        h.update(w)
(folder/"pins.h").write_text('#define HEADER_SHA "'+sha256(header).hexdigest()+'"\n'
                            '#define WEIGHT_SHA "'+h.hexdigest()+'"\n')
